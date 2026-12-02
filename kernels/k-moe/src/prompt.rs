//! The MoE for prompt passes (hundreds to thousands of rows): tensor-core GEMMs with the trellis decoded straight
//! into B fragments (k-exl3 prompt.rs's scheme), each expert's weights decoded once per 64 of its rows.
//!
//!   moe_proute_count / _scan / _place  route by counting: places in expert id order (the shared expert last), each
//!                     (row, slot) a position inside its place (atomics: the order inside a place is arbitrary, and no
//!                     row's bits depend on its pass-mates), the work list of (place, 64-row tile)
//!   moe_rot           (grouped.rs) gate / up inputs rotated per position
//!   moe_pgu_*         gate and up of a (place, 64-row tile, 128 columns) in one block, SwiGLU, down's rotated input
//!   moe_pdn_*         down of a (place, 64-row tile, 128 columns), finished per position as f32, or bf16 with
//!                     `ybf16` (the oracle's rounding of an expert output; half the bytes of the pass's biggest buffer;
//!                     the combine then differs from the f32 one by bf16 noise: max/rms 4.7e-2, rms 1.6e-3)
//!   moe_pcombine      out[r] = sum of the routed slots in order (weighted) + the shared slot (moe_combine's order)
//! Sums are in a different order than the decode kernels' (fp32 tolerance, not their bits).
//!
//! The expert GEMMs run k-exl3's prompt tile (ptile.rs: exllamav3's EXL3 decode, MIT); see lib.rs and NOTICE.

use crate::body::*;
use crate::grouped::{Route, HDR};
use crate::moe::{act_fn, rot4_store, swiglu};
use crate::width::by_code;
use crate::util::*;
use kcommon::mma::*;
use kcommon::smem::{dyn_base, Shared};
use kcommon::{bdim_x, bid_x, bid_y, gdim_x, lane, sync_threads, tid_x, warp_id};

const BM: u32 = 64;
const BK: u32 = 32;
const STAGES: u32 = 3;
const A_TILE: u32 = BM * BK * 2; // 4 KB
const EPI_LD: u32 = 136;
/// k32 steps a partial sum runs before it joins the total (k-exl3 prompt.rs FLUSH: short fp32 chains); 0 = one chain
/// over K (the default: the totals cost 64 registers and a block a SM; the chain's fp32 error is 2-5e-5 of rms)
const FLUSH: u32 = 0;
/// gate / up: one epilogue tile of 64 x 136 f32 (34,816 bytes; gate's then up's; the A rings, 24 KB, live in the same
/// bytes): two blocks fit a SM
pub const PGU_SMEM: u32 = BM * EPI_LD * 4;
pub const PDN_SMEM: u32 = BM * EPI_LD * 4;

#[inline(always)]
unsafe fn atomic_add(p: *mut u32, v: u32) -> u32 {
    let r: u32;
    core::arch::asm!("atom.global.add.u32 {0}, [{1}], {2};", out(reg32) r, in(reg64) p, in(reg32) v, options(nostack));
    r
}

/// Extra words: [0] work items, cnt [E] at 1, estart [E], fill [E], work [2 n] after them.
#[inline(always)]
unsafe fn cnt(rt: &Route) -> *mut u32 {
    rt.extra().add(1)
}
#[inline(always)]
unsafe fn estart(rt: &Route, experts: u32) -> *mut u32 {
    rt.extra().add(1 + experts as usize)
}
#[inline(always)]
unsafe fn fill(rt: &Route, experts: u32) -> *mut u32 {
    rt.extra().add(1 + 2 * experts as usize)
}
#[inline(always)]
unsafe fn work(rt: &Route, experts: u32) -> *mut u32 {
    rt.extra().add(1 + 3 * experts as usize)
}

/// Header + per-expert counts. grid (ceil(rows topk / 256)), 256 threads; cnt and fill zeroed by the host first.
/// cap = experts + 1.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_proute_count(ids: *const i32, rows: u32, topk: u32, experts: u32, route: *mut u32, cap: u32) {
    pdl_trigger();
    pdl_wait();
    let rt = Route { base: route, rows, topk, cap, items: rows * (topk + 1) };
    let j = bid_x() * bdim_x() + tid_x();
    if j == 0 {
        *route.add(2) = rows;
        *route.add(3) = topk;
        *route.add(4) = cap;
    }
    if j < rows * topk {
        let e = *ids.add(j as usize);
        if e >= 0 && (e as u32) < experts {
            atomic_add(cnt(&rt).add(e as usize), 1);
        }
    }
}

/// Places, starts, the work list of (place, `bm`-row tile), each row's slot count. grid 1, 1024 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_proute_scan(ids: *const i32, route: *mut u32, experts: u32, bm: u32) {
    scan_body::<true>(ids, route, experts, bm);
}

/// `moe_proute_scan` without a shared place (Inkling): positions used = the valid routed items, want = valid slots.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_proute_scan_ns(ids: *const i32, route: *mut u32, experts: u32, bm: u32) {
    scan_body::<false>(ids, route, experts, bm);
}

#[inline(always)]
unsafe fn scan_body<const SH: bool>(ids: *const i32, route: *mut u32, experts: u32, bm: u32) {
    pdl_trigger();
    pdl_wait();
    let rt = Route::read(route);
    let (rows, topk) = (rt.rows, rt.topk);
    if tid_x() == 0 {
        let (mut places, mut at, mut nw) = (0u32, 0u32, 0u32);
        let w = work(&rt, experts);
        let mut e = 0;
        while e < experts {
            let c = *cnt(&rt).add(e as usize);
            *estart(&rt, experts).add(e as usize) = at;
            if c > 0 {
                *rt.place_e().add(places as usize) = e;
                *rt.place_start().add(places as usize) = at;
                *rt.place_cnt().add(places as usize) = c;
                let mut t = 0;
                while t * bm < c {
                    *w.add((2 * nw) as usize) = places;
                    *w.add((2 * nw + 1) as usize) = t;
                    nw += 1;
                    t += 1;
                }
                places += 1;
                at += c;
            }
            e += 1;
        }
        if SH {
            // the shared place: every row
            *rt.place_e().add(places as usize) = u32::MAX;
            *rt.place_start().add(places as usize) = at;
            *rt.place_cnt().add(places as usize) = rows;
            let mut t = 0;
            while t * bm < rows {
                *w.add((2 * nw) as usize) = places;
                *w.add((2 * nw + 1) as usize) = t;
                nw += 1;
                t += 1;
            }
        }
        *rt.base = places;
        *rt.base.add(1) = if SH { at + rows } else { at };
        *rt.extra() = nw;
    }
    // want: valid slots + the shared one, per row
    let mut r = tid_x();
    while r < rows {
        let mut v = SH as u32;
        let mut s = 0;
        while s < topk {
            let e = *ids.add((r * topk + s) as usize);
            if e >= 0 && (e as u32) < experts {
                v += 1;
            }
            s += 1;
        }
        *rt.want().add(r as usize) = v;
        r += 1024;
    }
}

/// Each item's position. grid (ceil(rows (topk + 1) / 256)), 256 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_proute_place(ids: *const i32, route: *mut u32, experts: u32) {
    place_body::<true>(ids, route, experts);
}

/// `moe_proute_place` without a shared slot position (its pos entry is u32::MAX).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_proute_place_ns(ids: *const i32, route: *mut u32, experts: u32) {
    place_body::<false>(ids, route, experts);
}

#[inline(always)]
unsafe fn place_body<const SH: bool>(ids: *const i32, route: *mut u32, experts: u32) {
    pdl_trigger();
    pdl_wait();
    let rt = Route::read(route);
    let (rows, topk) = (rt.rows, rt.topk);
    let slots = topk + 1;
    let i = bid_x() * bdim_x() + tid_x();
    if i >= rows * slots {
        return;
    }
    let (r, s) = (i / slots, i % slots);
    let (q, e) = if s < topk {
        let e = *ids.add((r * topk + s) as usize);
        if e < 0 || e as u32 >= experts {
            *rt.pos().add(i as usize) = u32::MAX;
            return;
        }
        let e = e as u32;
        (*estart(&rt, experts).add(e as usize) + atomic_add(fill(&rt, experts).add(e as usize), 1), e)
    } else {
        if !SH {
            *rt.pos().add(i as usize) = u32::MAX;
            return;
        }
        (*rt.place_start().add(rt.places() as usize) + r, u32::MAX)
    };
    *rt.pos().add(i as usize) = q;
    *rt.row_of().add(q as usize) = r;
    *rt.exp_of().add(q as usize) = e;
}

#[inline(always)]
fn swz(r: u32, c: u32) -> u32 {
    r * 64 + ((c ^ ((r >> 1) & 3)) << 4)
}

/// `rows` (<= 64) rotated rows from `base` (k fp16 each), k columns k0..k0+32, into a 64-row stage; 256 chunks over
/// 256 threads, rows past `rows` zero-filled.
#[inline(always)]
unsafe fn load_a(dst: Shared<u8>, base: *const u16, k: u32, rows: u32, k0: u32) {
    let i = tid_x();
    let (r, c) = (i >> 2, i & 3);
    let d = dst.byte_add(swz(r, c)).addr();
    if r < rows {
        cp_async_16(d, base.add(r as usize * k as usize + (k0 + c * 8) as usize) as *const u8);
    } else {
        cp_async_16_zfill(d, base as *const u8, 0);
    }
}

#[inline(always)]
unsafe fn tile_words<const BITS: u32, const LW: usize>(tiles: *const u32, kt: u32, warp: u32, word: u32) -> [u32; 3] {
    let tw = 8 * BITS;
    let p = tiles.add(((kt * 8 + warp) * tw) as usize);
    let mut w = [0u32; 3];
    unroll!(3, q, {
        if q < LW {
            w[q] = ldg_u32(p.add(((word + q as u32) % tw) as usize));
        }
    });
    w
}

/// MATS (1 or 2) matrices' 64-row x 128-column tiles: warp w's 16 columns of each, the A rows of matrix m from xa[m]
/// (k fp16 a row), the trellis of matrix m's 128-column block at tiles[m] (strips). acc[m][i][h]: m16 tile i, n8 h.
#[inline(always)]
unsafe fn mma_tiles<const BITS: u32, const LW: usize, const MATS: usize>(
    xa: [*const u16; 2],
    tiles: [*const u32; 2],
    rows: u32,
    k: u32,
) -> [[[[f32; 4]; 2]; 4]; 2] {
    let smem: Shared<u8> = dyn_base();
    let warp = warp_id();
    let ln = lane();
    let tw = 8 * BITS;
    let first = (8 * ln + 1) * BITS + 256 * BITS - 16;
    let word = (first >> 5) % tw;
    let off = first & 31;
    let steps = k / BK;
    let stage = (MATS as u32) * A_TILE;
    let mut wcur = [[[0u32; 3]; 2]; 2];
    unroll!(2, mi, {
        if mi < MATS {
            wcur[mi] = [tile_words::<BITS, LW>(tiles[mi], 0, warp, word), tile_words::<BITS, LW>(tiles[mi], 1, warp, word)];
        }
    });
    pdl_wait();
    let mut s = 0;
    while s < STAGES - 1 {
        if s < steps {
            unroll!(2, mi, {
                if mi < MATS {
                    load_a(smem.byte_add(s * stage + mi as u32 * A_TILE), xa[mi], k, rows, s * BK);
                }
            });
        }
        cp_async_commit();
        s += 1;
    }
    let mut acc = [[[[0f32; 4]; 2]; 4]; 2];
    let mut tot = [[[[0f32; 4]; 2]; 4]; 2];
    let mut st = 0;
    while st < steps {
        cp_async_wait::<{ STAGES - 2 }>();
        sync_threads();
        let pf = st + STAGES - 1;
        if pf < steps {
            unroll!(2, mi, {
                if mi < MATS {
                    load_a(smem.byte_add((pf % STAGES) * stage + mi as u32 * A_TILE), xa[mi], k, rows, pf * BK);
                }
            });
        }
        cp_async_commit();
        let mut wnext = wcur;
        if st + 1 < steps {
            unroll!(2, mi, {
                if mi < MATS {
                    wnext[mi] = [
                        tile_words::<BITS, LW>(tiles[mi], 2 * st + 2, warp, word),
                        tile_words::<BITS, LW>(tiles[mi], 2 * st + 3, warp, word),
                    ];
                }
            });
        }
        unroll!(2, mi, {
            if mi < MATS {
                let a_st = smem.byte_add((st % STAGES) * stage + mi as u32 * A_TILE);
                unroll!(2, h, {
                    let (b0, b1) = decode_lane::<BITS, LW>(&wcur[mi][h], off);
                    unroll!(4, i, {
                        let r = 16 * i as u32 + (ln & 15);
                        let a = ldmatrix_x4(a_st.byte_add(swz(r, 2 * h as u32 + (ln >> 4))).addr());
                        mma_f16_16816(&mut acc[mi][i][0], a, b0);
                        mma_f16_16816(&mut acc[mi][i][1], a, b1);
                    });
                });
            }
        });
        wcur = wnext;
        st += 1;
        if FLUSH > 0 && (st % FLUSH == 0 || st == steps) {
            unroll!(2, mi, {
                if mi < MATS {
                    unroll!(4, i, {
                        unroll!(2, h, {
                            unroll!(4, q, {
                                tot[mi][i][h][q] += acc[mi][i][h][q];
                                acc[mi][i][h][q] = 0.0;
                            });
                        });
                    });
                }
            });
        }
    }
    pdl_trigger();
    cp_async_wait_all();
    sync_threads();
    if FLUSH > 0 { tot } else { acc }
}

/// Park matrix m's accumulators in epilogue tile m (f32 [64][EPI_LD]).
#[inline(always)]
unsafe fn park(acc: &[[[f32; 4]; 2]; 4], epi: Shared<f32>) {
    let warp = warp_id();
    let ln = lane();
    let (g, t) = (ln >> 2, ln & 3);
    unroll!(4, i, {
        unroll!(2, hh, {
            let c = 16 * warp + 8 * hh as u32 + 2 * t;
            let r = 16 * i as u32 + g;
            epi.add(r * EPI_LD + c).cast::<[u32; 2]>().st([acc[i][hh][0].to_bits(), acc[i][hh][1].to_bits()]);
            epi.add((r + 8) * EPI_LD + c).cast::<[u32; 2]>().st([acc[i][hh][2].to_bits(), acc[i][hh][3].to_bits()]);
        });
    });
}

#[inline(always)]
unsafe fn finish_v(mut v: [f32; 4], ln: u32, svh: *const u16, col: u32) -> [f32; 4] {
    fwht128(&mut v, ln);
    let (s0, s1) = ldg_v2u(svh.add(col as usize) as *const u32);
    let (a, b) = h2_to_f32(s0);
    let (c, d) = h2_to_f32(s1);
    [v[0] * HAD_SCALE * a, v[1] * HAD_SCALE * b, v[2] * HAD_SCALE * c, v[3] * HAD_SCALE * d]
}

/// The work item of block bx: (place, start position, rows, expert) or None; `bm` rows a tile (the scan's).
#[inline(always)]
unsafe fn item(rt: &Route, experts: u32, bx: u32, bm: u32) -> Option<(u32, u32, u32, u32)> {
    if bx >= *rt.extra() {
        return None;
    }
    let w = work(rt, experts);
    let (p, t) = (*w.add((2 * bx) as usize), *w.add((2 * bx + 1) as usize));
    let start = *rt.place_start().add(p as usize) + t * bm;
    let rows = min_u(bm, *rt.place_cnt().add(p as usize) - t * bm);
    Some((p, start, rows, *rt.place_e().add(p as usize)))
}

/// Gate / up + SwiGLU of one (place, 64-row tile, 128 columns): grid (width / 128, work items max), 256 threads,
/// PGU_SMEM. xd fp16 [positions][width].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pgu_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize>(
    xg: *const u16,
    xu: *const u16,
    route: *const u32,
    experts: u32,
    w1: *const u32,
    w3: *const u32,
    svh1: *const u16,
    svh3: *const u16,
    sh_w1: *const u32,
    sh_w3: *const u32,
    sh_svh1: *const u16,
    sh_svh3: *const u16,
    suh_d: *const u16,
    sh_suh_d: *const u16,
    xd: *mut u16,
    dims: u32,
    width: u32,
    limit: f32,
) {
    let rt = Route::read(route);
    let Some((_, start, rows, e)) = item(&rt, experts, bid_y(), BM) else { return };
    let nb = bid_x();
    let (k, n) = (dims, width);
    let xa = [xg.add((start * k) as usize), xu.add((start * k) as usize)];
    let acc;
    let (s1, s3, sd);
    if e == u32::MAX {
        let blk = (nb * (k / 16) * 8 * 8 * BS) as usize;
        acc = mma_tiles::<BS, LS, 2>(xa, [sh_w1.add(blk), sh_w3.add(blk)], rows, k);
        (s1, s3, sd) = (sh_svh1, sh_svh3, sh_suh_d);
    } else {
        let words = (k / 16) * (n / 16) * 8 * BR;
        let blk = (e * words + nb * (k / 16) * 8 * 8 * BR) as usize;
        acc = mma_tiles::<BR, LR, 2>(xa, [w1.add(blk), w3.add(blk)], rows, k);
        (s1, s3, sd) = (svh1.add((e * n) as usize), svh3.add((e * n) as usize), suh_d.add((e * n) as usize));
    }
    // one 64-row tile of shared memory: gate's rows are finished into registers (8 rows a warp, 4 values a lane),
    // then up's tile takes the same bytes
    let epi: Shared<f32> = dyn_base::<u8>().cast::<f32>();
    let ln = lane();
    let warp = warp_id();
    let c = nb * 128 + 4 * ln;
    park(&acc[0], epi);
    sync_threads();
    let mut gf = [[0f32; 4]; 8];
    unroll!(8, q, {
        let r = warp + 8 * q as u32;
        if r < rows {
            gf[q] = finish_v(epi.add(r * EPI_LD + 4 * ln).cast::<[f32; 4]>().ld(), ln, s1, c);
        }
    });
    sync_threads();
    park(&acc[1], epi);
    sync_threads();
    unroll!(8, q, {
        let r = warp + 8 * q as u32;
        if r < rows {
            let g = gf[q];
            let u = finish_v(epi.add(r * EPI_LD + 4 * ln).cast::<[f32; 4]>().ld(), ln, s3, c);
            let h = [swiglu(g[0], u[0], limit), swiglu(g[1], u[1], limit), swiglu(g[2], u[2], limit), swiglu(g[3], u[3], limit)];
            rot4_store(h, sd, c, ln, xd, ((start + r) * width + c) as usize);
        }
    });
}

/// Down of one (place, 64-row tile, 128 columns), finished into yd [positions][dims] (f32, or bf16 with ybf16): grid
/// (dims / 128, work items max), 256 threads, PDN_SMEM.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pdn_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize>(
    xd: *const u16,
    route: *const u32,
    experts: u32,
    w2: *const u32,
    svh2: *const u16,
    sh_w2: *const u32,
    sh_svh2: *const u16,
    yd: *mut u8,
    dims: u32,
    width: u32,
    ybf16: u32,
) {
    let rt = Route::read(route);
    let Some((_, start, rows, e)) = item(&rt, experts, bid_y(), BM) else { return };
    let nb = bid_x();
    let (k, n) = (width, dims);
    let xa = [xd.add((start * k) as usize), xd];
    let acc;
    let sv;
    if e == u32::MAX {
        let blk = (nb * (k / 16) * 8 * 8 * BS) as usize;
        acc = mma_tiles::<BS, LS, 1>(xa, [sh_w2.add(blk), sh_w2], rows, k);
        sv = sh_svh2;
    } else {
        let words = (k / 16) * (n / 16) * 8 * BR;
        let blk = (e * words + nb * (k / 16) * 8 * 8 * BR) as usize;
        acc = mma_tiles::<BR, LR, 1>(xa, [w2.add(blk), w2], rows, k);
        sv = svh2.add((e * n) as usize);
    }
    let epi: Shared<f32> = dyn_base::<u8>().cast::<f32>();
    park(&acc[0], epi);
    sync_threads();
    let ln = lane();
    let c = nb * 128 + 4 * ln;
    let mut r = warp_id();
    while r < rows {
        let v = epi.add(r * EPI_LD + 4 * ln).cast::<[f32; 4]>().ld();
        finish(v, ln, sv, c, yd, if ybf16 != 0 { 0 } else { 1 }, ((start + r) * n + c) as usize);
        r += 8;
    }
}

/// out[r] = sum over the routed slots in order of wts * yd[pos] + yd[pos of the shared slot] (yd bf16): grid (dims / 512,
/// rows), 128 threads (moe_combine's arithmetic).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_pcombine(yd: *const u8, route: *const u32, wts: *const f32, out: *mut f32, dims: u32, ybf16: u32) {
    combine_body::<true>(yd, route, wts, out, dims, ybf16);
}

/// `moe_pcombine` over the routed slots only (no shared slot; a row without a valid slot gets zeros).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_pcombine_ns(yd: *const u8, route: *const u32, wts: *const f32, out: *mut f32, dims: u32, ybf16: u32) {
    combine_body::<false>(yd, route, wts, out, dims, ybf16);
}

#[inline(always)]
unsafe fn combine_body<const SH: bool>(yd: *const u8, route: *const u32, wts: *const f32, out: *mut f32, dims: u32, ybf16: u32) {
    pdl_trigger();
    pdl_wait();
    let rt = Route::read(route);
    let c = (bid_x() * 128 + tid_x()) * 4;
    let r = bid_y();
    if c >= dims || r >= rt.rows {
        return;
    }
    let (topk, slots) = (rt.topk, rt.topk + 1);
    let mut acc = [0f32; 4];
    let mut s = 0;
    while s < topk {
        let q = *rt.pos().add((r * slots + s) as usize);
        if q != u32::MAX {
            let w = *wts.add((r * topk + s) as usize);
            let y = y4(yd, ybf16, (q * dims + c) as usize);
            acc = [acc[0] + w * y[0], acc[1] + w * y[1], acc[2] + w * y[2], acc[3] + w * y[3]];
        }
        s += 1;
    }
    if SH {
        let q = *rt.pos().add((r * slots + topk) as usize);
        let y = y4(yd, ybf16, (q * dims + c) as usize);
        acc = [acc[0] + y[0], acc[1] + y[1], acc[2] + y[2], acc[3] + y[3]];
    }
    stg_v4f(out.add((r * dims + c) as usize), acc);
    let _ = (gdim_x(), HDR);
}

/// 4 consecutive slot outputs as f32 (element i of a bf16 or an f32 array).
#[inline(always)]
unsafe fn y4(yd: *const u8, ybf16: u32, i: usize) -> [f32; 4] {
    if ybf16 != 0 {
        let (a, b) = ldg_v2u((yd as *const u16).add(i) as *const u32);
        [f32::from_bits(a << 16), f32::from_bits(a & 0xffff_0000), f32::from_bits(b << 16), f32::from_bits(b & 0xffff_0000)]
    } else {
        let p = (yd as *const f32).add(i);
        [*p, *p.add(1), *p.add(2), *p.add(3)]
    }
}

macro_rules! moe_prompt {
    ($gu:ident, $dn:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $gu(
            xg: *const u16,
            xu: *const u16,
            route: *const u32,
            experts: u32,
            w1: *const u32,
            w3: *const u32,
            svh1: *const u16,
            svh3: *const u16,
            sh_w1: *const u32,
            sh_w3: *const u32,
            sh_svh1: *const u16,
            sh_svh3: *const u16,
            suh_d: *const u16,
            sh_suh_d: *const u16,
            xd: *mut u16,
            dims: u32,
            width: u32,
            limit: f32,
        ) {
            pgu_body::<$br, $lr, $bs, $ls>(
                xg, xu, route, experts, w1, w3, svh1, svh3, sh_w1, sh_w3, sh_svh1, sh_svh3, suh_d, sh_suh_d, xd, dims,
                width, limit,
            );
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $dn(
            xd: *const u16,
            route: *const u32,
            experts: u32,
            w2: *const u32,
            svh2: *const u16,
            sh_w2: *const u32,
            sh_svh2: *const u16,
            yd: *mut u8,
            dims: u32,
            width: u32,
            ybf16: u32,
        ) {
            pdn_body::<$br, $lr, $bs, $ls>(xd, route, experts, w2, svh2, sh_w2, sh_svh2, yd, dims, width, ybf16);
        }
    };
}

moe_prompt!(moe_pgu_r2s4, moe_pdn_r2s4, 2, 2, 4, 2);
moe_prompt!(moe_pgu_r2s5, moe_pdn_r2s5, 2, 2, 5, 3);
moe_prompt!(moe_pgu_r2s6, moe_pdn_r2s6, 2, 2, 6, 3);
moe_prompt!(moe_pgu_r3s4, moe_pdn_r3s4, 3, 2, 4, 2);
moe_prompt!(moe_pgu_r3s5, moe_pdn_r3s5, 3, 2, 5, 3);
moe_prompt!(moe_pgu_r3s6, moe_pdn_r3s6, 3, 2, 6, 3);
moe_prompt!(moe_pgu_r4s4, moe_pdn_r4s4, 4, 2, 4, 2);
moe_prompt!(moe_pgu_r4s5, moe_pdn_r4s5, 4, 2, 5, 3);
moe_prompt!(moe_pgu_r4s6, moe_pdn_r4s6, 4, 2, 6, 3);
// launch-bounded copies (two blocks a SM: <= 128 registers; fe-moe's build.rs writes the bounds into the PTX)
moe_prompt!(moe_pgu_r2s4_w8_o2, moe_pdn_r2s4_w8_o2, 2, 2, 4, 2);
moe_prompt!(moe_pgu_r2s5_w8_o2, moe_pdn_r2s5_w8_o2, 2, 2, 5, 3);
moe_prompt!(moe_pgu_r2s6_w8_o2, moe_pdn_r2s6_w8_o2, 2, 2, 6, 3);
moe_prompt!(moe_pgu_r3s4_w8_o2, moe_pdn_r3s4_w8_o2, 3, 2, 4, 2);
moe_prompt!(moe_pgu_r3s5_w8_o2, moe_pdn_r3s5_w8_o2, 3, 2, 5, 3);
moe_prompt!(moe_pgu_r3s6_w8_o2, moe_pdn_r3s6_w8_o2, 3, 2, 6, 3);
moe_prompt!(moe_pgu_r4s4_w8_o2, moe_pdn_r4s4_w8_o2, 4, 2, 4, 2);
moe_prompt!(moe_pgu_r4s5_w8_o2, moe_pdn_r4s5_w8_o2, 4, 2, 5, 3);
moe_prompt!(moe_pgu_r4s6_w8_o2, moe_pdn_r4s6_w8_o2, 4, 2, 6, 3);

/// The split prompt path's expert GEMM: one matrix (bid_z picks a or b) of a (place, 128-row tile, 128 columns), k-exl3's
/// prompt tile (`pgemm_tile`: each weight value decoded once for the tile's rows), finished per position into y
/// [positions][n] (y_mode as the GEMV's: 0 bf16, 1 f32). grid (n / 128, work items max x matrices), 256 threads,
/// PGEMM_SMEM. The route's work list must be built with 128-row tiles.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pmm_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize, const PF: u32>(
    xh_a: *const u16,
    xh_b: *const u16,
    route: *const u32,
    experts: u32,
    w_a: *const u32,
    w_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    sh_a: *const u32,
    sh_b: *const u32,
    sh_svh_a: *const u16,
    sh_svh_b: *const u16,
    y_a: *mut u8,
    y_b: *mut u8,
    n: u32,
    k: u32,
    y_mode: u32,
) {
    let rt = Route::read(route);
    // matrices interleaved in grid y: (work item, matrix) = (bid_y / mats, bid_y % mats); xh_b null: one matrix
    let mats = if xh_b.is_null() { 1 } else { 2 };
    let Some((_, start, rows, e)) = item(&rt, experts, bid_y() / mats, crate::ptile::BM) else { return };
    let nb = bid_x();
    let b = bid_y() % mats != 0;
    let xh = if b { xh_b } else { xh_a }.add((start * k) as usize);
    let esz = if y_mode & 1 != 0 { 4 } else { 2 };
    let y = if b { y_b } else { y_a }.add((start * n * esz) as usize);
    let strip = (nb * (k / 16) * 8 * 8) as usize;
    if e == u32::MAX {
        let tiles = if b { sh_b } else { sh_a }.add(strip * BS as usize);
        crate::ptile::pgemm_tile::<BS, LS, 0, PF>(xh, rows, k, tiles, if b { sh_svh_b } else { sh_svh_a }, nb * 128, y, n, y_mode);
    } else {
        let words = ((k / 16) * (n / 16) * 8 * BR) as usize;
        let tiles = if b { w_b } else { w_a }.add(e as usize * words + strip * BR as usize);
        let svh = if b { svh_b } else { svh_a }.add((e * n) as usize);
        crate::ptile::pgemm_tile::<BR, LR, 0, PF>(xh, rows, k, tiles, svh, nb * 128, y, n, y_mode);
    }
}

/// Down's rotated input of every position from the split path's gate / up outputs (f32 [positions][width]): moe_act's
/// math with the position's expert. grid (width / 512 rounded up, positions), 128 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_pact(
    yg: *const f32,
    yu: *const f32,
    route: *const u32,
    suh_d: *const u16,
    sh_suh_d: *const u16,
    xd: *mut u16,
    width: u32,
    limit: f32,
) {
    pdl_wait();
    pdl_trigger();
    let rt = Route::read(route);
    let blk = bid_x() * 4 + warp_id();
    let q = bid_y();
    if blk * 128 >= width || q >= rt.used() {
        return;
    }
    let e = *rt.exp_of().add(q as usize);
    let sd = if e == u32::MAX { sh_suh_d } else { suh_d.add((e * width) as usize) };
    let ln = lane();
    let c = blk * 128 + 4 * ln;
    let at = (q * width + c) as usize;
    let g = [*yg.add(at), *yg.add(at + 1), *yg.add(at + 2), *yg.add(at + 3)];
    let u = [*yu.add(at), *yu.add(at + 1), *yu.add(at + 2), *yu.add(at + 3)];
    let h = [swiglu(g[0], u[0], limit), swiglu(g[1], u[1], limit), swiglu(g[2], u[2], limit), swiglu(g[3], u[3], limit)];
    rot4_store(h, sd, c, ln, xd, at);
}

macro_rules! moe_pmm {
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal) => {
        moe_pmm!($name, $br, $lr, $bs, $ls, 0);
    };
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $pf:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh_a: *const u16,
            xh_b: *const u16,
            route: *const u32,
            experts: u32,
            w_a: *const u32,
            w_b: *const u32,
            svh_a: *const u16,
            svh_b: *const u16,
            sh_a: *const u32,
            sh_b: *const u32,
            sh_svh_a: *const u16,
            sh_svh_b: *const u16,
            y_a: *mut u8,
            y_b: *mut u8,
            n: u32,
            k: u32,
            y_mode: u32,
        ) {
            pmm_body::<$br, $lr, $bs, $ls, $pf>(
                xh_a, xh_b, route, experts, w_a, w_b, svh_a, svh_b, sh_a, sh_b, sh_svh_a, sh_svh_b, y_a, y_b, n, k, y_mode,
            );
        }
    };
}

// moe_pmm_r{routed}s{shared}_w8_o2 (launch-bounded: two blocks a SM, as exl3_pgemmc)
moe_pmm!(moe_pmm_r2s4_w8_o2, 2, 2, 4, 2);
moe_pmm!(moe_pmmpf_r2s4_w8_o2, 2, 2, 4, 2, 16);
moe_pmm!(moe_pmm_r2s5_w8_o2, 2, 2, 5, 3);
moe_pmm!(moe_pmmpf_r2s5_w8_o2, 2, 2, 5, 3, 16);
moe_pmm!(moe_pmm_r2s6_w8_o2, 2, 2, 6, 3);
moe_pmm!(moe_pmmpf_r2s6_w8_o2, 2, 2, 6, 3, 16);
moe_pmm!(moe_pmm_r3s4_w8_o2, 3, 2, 4, 2);
moe_pmm!(moe_pmmpf_r3s4_w8_o2, 3, 2, 4, 2, 16);
moe_pmm!(moe_pmm_r3s5_w8_o2, 3, 2, 5, 3);
moe_pmm!(moe_pmmpf_r3s5_w8_o2, 3, 2, 5, 3, 16);
moe_pmm!(moe_pmm_r3s6_w8_o2, 3, 2, 6, 3);
moe_pmm!(moe_pmmpf_r3s6_w8_o2, 3, 2, 6, 3, 16);
moe_pmm!(moe_pmm_r4s4_w8_o2, 4, 2, 4, 2);
moe_pmm!(moe_pmmpf_r4s4_w8_o2, 4, 2, 4, 2, 16);
moe_pmm!(moe_pmm_r4s5_w8_o2, 4, 2, 5, 3);
moe_pmm!(moe_pmmpf_r4s5_w8_o2, 4, 2, 5, 3, 16);
moe_pmm!(moe_pmm_r4s6_w8_o2, 4, 2, 6, 3);
moe_pmm!(moe_pmmpf_r4s6_w8_o2, 4, 2, 6, 3, 16);

/// The prompt path's gate / up input rotation, a block a position: moe_rot's arithmetic (x * suh, the 128-point
/// Hadamard, / sqrt(128), fp16) for both matrices, 4 warps over the position's k / 128 blocks with each warp's loads
/// for 4 blocks issued together. grid (positions max), 128 threads. moe_rot (a block per 512 columns of a position)
/// launches 10x the blocks for the same work.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_prot(
    x: *const u8,
    x_f32: u32,
    x_stride: u32,
    route: *const u32,
    suh_g: *const u16,
    suh_u: *const u16,
    sh_suh_g: *const u16,
    sh_suh_u: *const u16,
    xg: *mut u16,
    xu: *mut u16,
    k: u32,
) {
    pdl_wait();
    pdl_trigger();
    let q = bid_x();
    let rt = Route::read(route);
    if q >= rt.used() {
        return;
    }
    let e = *rt.exp_of().add(q as usize);
    let (sg, su) = if e == u32::MAX { (sh_suh_g, sh_suh_u) } else { (suh_g.add((e * k) as usize), suh_u.add((e * k) as usize)) };
    let r = *rt.row_of().add(q as usize);
    let ln = lane();
    let blocks = k / 128;
    let mut b0 = warp_id();
    while b0 < blocks {
        let mut v = [[0f32; 4]; 4];
        unroll!(4, i, {
            let b = b0 + 4 * i as u32;
            if b < blocks {
                v[i] = load4(x, x_f32, (r * x_stride + b * 128 + 4 * ln) as usize);
            }
        });
        unroll!(4, i, {
            let b = b0 + 4 * i as u32;
            if b < blocks {
                let c = b * 128 + 4 * ln;
                let at = (q * k + c) as usize;
                rot4_store(v[i], sg, c, ln, xg, at);
                rot4_store(v[i], su, c, ln, xu, at);
            }
        });
        b0 += 16;
    }
}

/// The split path's gate / up GEMM with moe_pact in its epilogue: `pmm_body` for both matrices (f32 outputs y_a / y_b
/// [positions][n]), then the second of a (work item, 128-column block)'s two blocks to finish computes the item's rows'
/// SwiGLU over those columns from both outputs and stores down's rotated input xd [positions][n] (moe_pact's arithmetic
/// on the same f32 values: the same bits). nk = n | k << 16; cnt [work items max][16] zero at rest. grid (n / 128, 2 x
/// work items max), 256 threads, PGEMM_SMEM.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pmmgu_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize, const PF: u32>(
    xh_a: *const u16,
    xh_b: *const u16,
    route: *const u32,
    experts: u32,
    w_a: *const u32,
    w_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    sh_a: *const u32,
    sh_b: *const u32,
    sh_svh_a: *const u16,
    sh_svh_b: *const u16,
    y_a: *mut u8,
    y_b: *mut u8,
    nk: u32,
    cnt: *mut u32,
    suh_d: *const u16,
    sh_suh_d: *const u16,
    xd: *mut u16,
    limit: f32,
) {
    let (n, k) = (nk & 0xffff, nk >> 16);
    let rt = Route::read(route);
    let wi = bid_y() / 2;
    let Some((_, start, rows, e)) = item(&rt, experts, wi, crate::ptile::BM) else { return };
    pmm_body::<BR, LR, BS, LS, PF>(xh_a, xh_b, route, experts, w_a, w_b, svh_a, svh_b, sh_a, sh_b, sh_svh_a, sh_svh_b, y_a, y_b, n, k, 1);
    let nb = bid_x();
    let last = kcommon::static_shared!(pmmgu_last, u32, 4);
    fence_gpu();
    sync_threads();
    let ci = (wi * 16 + nb) as usize;
    if tid_x() == 0 {
        let old = atomic_add_u32(cnt.add(ci), 1);
        last.st((old == 1) as u32);
    }
    sync_threads();
    if last.ld() == 0 {
        return;
    }
    fence_gpu();
    let sd = if e == u32::MAX { sh_suh_d } else { suh_d.add((e * n) as usize) };
    let (ya, yb) = (y_a as *const f32, y_b as *const f32);
    let ln = lane();
    let c = nb * 128 + 4 * ln;
    let mut r = warp_id();
    while r < rows {
        let at = ((start + r) * n + c) as usize;
        let g = ldcg_v4(ya.add(at));
        let u = ldcg_v4(yb.add(at));
        let h = [swiglu(g[0], u[0], limit), swiglu(g[1], u[1], limit), swiglu(g[2], u[2], limit), swiglu(g[3], u[3], limit)];
        rot4_store(h, sd, c, ln, xd, at);
        r += 8;
    }
    if tid_x() == 0 {
        *cnt.add(ci) = 0;
    }
}

macro_rules! moe_pmmgu {
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $pf:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh_a: *const u16,
            xh_b: *const u16,
            route: *const u32,
            experts: u32,
            w_a: *const u32,
            w_b: *const u32,
            svh_a: *const u16,
            svh_b: *const u16,
            sh_a: *const u32,
            sh_b: *const u32,
            sh_svh_a: *const u16,
            sh_svh_b: *const u16,
            y_a: *mut u8,
            y_b: *mut u8,
            nk: u32,
            cnt: *mut u32,
            suh_d: *const u16,
            sh_suh_d: *const u16,
            xd: *mut u16,
            limit: f32,
        ) {
            pmmgu_body::<$br, $lr, $bs, $ls, $pf>(
                xh_a, xh_b, route, experts, w_a, w_b, svh_a, svh_b, sh_a, sh_b, sh_svh_a, sh_svh_b, y_a, y_b, nk, cnt, suh_d,
                sh_suh_d, xd, limit,
            );
        }
    };
}

// moe_pmmgu_r{routed}s{shared}_w8_o2 (launch-bounded as moe_pmm)
moe_pmmgu!(moe_pmmgu_r2s4_w8_o2, 2, 2, 4, 2, 0);
moe_pmmgu!(moe_pmmgupf_r2s4_w8_o2, 2, 2, 4, 2, 16);
moe_pmmgu!(moe_pmmgu_r2s5_w8_o2, 2, 2, 5, 3, 0);
moe_pmmgu!(moe_pmmgupf_r2s5_w8_o2, 2, 2, 5, 3, 16);
moe_pmmgu!(moe_pmmgu_r2s6_w8_o2, 2, 2, 6, 3, 0);
moe_pmmgu!(moe_pmmgupf_r2s6_w8_o2, 2, 2, 6, 3, 16);
moe_pmmgu!(moe_pmmgu_r3s4_w8_o2, 3, 2, 4, 2, 0);
moe_pmmgu!(moe_pmmgupf_r3s4_w8_o2, 3, 2, 4, 2, 16);
moe_pmmgu!(moe_pmmgu_r3s5_w8_o2, 3, 2, 5, 3, 0);
moe_pmmgu!(moe_pmmgupf_r3s5_w8_o2, 3, 2, 5, 3, 16);
moe_pmmgu!(moe_pmmgu_r3s6_w8_o2, 3, 2, 6, 3, 0);
moe_pmmgu!(moe_pmmgupf_r3s6_w8_o2, 3, 2, 6, 3, 16);
moe_pmmgu!(moe_pmmgu_r4s4_w8_o2, 4, 2, 4, 2, 0);
moe_pmmgu!(moe_pmmgupf_r4s4_w8_o2, 4, 2, 4, 2, 16);
moe_pmmgu!(moe_pmmgu_r4s5_w8_o2, 4, 2, 5, 3, 0);
moe_pmmgu!(moe_pmmgupf_r4s5_w8_o2, 4, 2, 5, 3, 16);
moe_pmmgu!(moe_pmmgu_r4s6_w8_o2, 4, 2, 6, 3, 0);
moe_pmmgu!(moe_pmmgupf_r4s6_w8_o2, 4, 2, 6, 3, 16);

// diagnostic forms of moe_pmm_r3s5 (timing only: wrong results): moe_pmmd{mask}_r3s5_w8_o2, PF mask << 8 (ptile's
// diagnostic bits: 1 no mma, 2 no decode, 4 no activation loads, 8 no epilogue stores)
moe_pmm!(moe_pmmd1_r3s5_w8_o2, 3, 2, 5, 3, 256);
moe_pmm!(moe_pmmd2_r3s5_w8_o2, 3, 2, 5, 3, 512);
moe_pmm!(moe_pmmd3_r3s5_w8_o2, 3, 2, 5, 3, 768);
moe_pmm!(moe_pmmd4_r3s5_w8_o2, 3, 2, 5, 3, 1024);
moe_pmm!(moe_pmmd7_r3s5_w8_o2, 3, 2, 5, 3, 1792);
moe_pmm!(moe_pmmd8_r3s5_w8_o2, 3, 2, 5, 3, 2048);
// the bare weight stream (mask 7) with the L2 bulk prefetch (PF 16) and with the weight ring (4 stages; PGEMM_SMEM_R)
moe_pmm!(moe_pmmd7p_r3s5_w8_o2, 3, 2, 5, 3, 1808);
moe_pmm!(moe_pmmd7r_r3s5_w8_o2, 3, 2, 5, 3, 263936);
moe_pmm!(moe_pmmr_r3s5_w8_o2, 3, 2, 5, 3, 262144);

/// pmm_body with the small-row tile: an item of up to 64 rows takes pgemm_tile_w64 over strips (bid_x, bid_x + 1) from
/// an even bid_x (odd ones have nothing to do), a larger one pgemm_tile on strip bid_x. The same bits as pmm_body.
/// Returns the item's (start, rows, expert) and the strips this block finished (0: none).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pmmw_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize, const PF: u32, const BMW: u32>(
    xh_a: *const u16,
    xh_b: *const u16,
    route: *const u32,
    experts: u32,
    w_a: *const u32,
    w_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    sh_a: *const u32,
    sh_b: *const u32,
    sh_svh_a: *const u16,
    sh_svh_b: *const u16,
    y_a: *mut u8,
    y_b: *mut u8,
    n: u32,
    k: u32,
    y_mode: u32,
) -> (u32, u32, u32, u32) {
    let rt = Route::read(route);
    let mats = if xh_b.is_null() { 1 } else { 2 };
    let Some((_, start, rows, e)) = item(&rt, experts, bid_y() / mats, BMW) else { return (0, 0, 0, 0) };
    let nb = bid_x();
    let nbs = n / 128;
    let wide = rows <= 64;
    if wide && nb % 2 == 1 {
        return (start, rows, e, 0);
    }
    let b = bid_y() % mats != 0;
    let xh = if b { xh_b } else { xh_a }.add((start * k) as usize);
    let esz = if y_mode & 1 != 0 { 4 } else { 2 };
    let y = if b { y_b } else { y_a }.add((start * n * esz) as usize);
    let strip = |s: u32| (s * (k / 16) * 8 * 8) as usize;
    let two = nb + 1 < nbs;
    if e == u32::MAX {
        let base = if b { sh_b } else { sh_a };
        let svh = if b { sh_svh_b } else { sh_svh_a };
        if wide {
            let t1 = if two { base.add(strip(nb + 1) * BS as usize) } else { core::ptr::null() };
            crate::ptile::pgemm_tile_w64::<BS, LS, PF>(xh, rows, k, base.add(strip(nb) * BS as usize), t1, svh, nb * 128, y, n, y_mode);
        } else {
            crate::ptile::pgemm_tile::<BS, LS, 0, PF>(xh, rows, k, base.add(strip(nb) * BS as usize), svh, nb * 128, y, n, y_mode);
        }
    } else {
        let words = ((k / 16) * (n / 16) * 8 * BR) as usize;
        let base = if b { w_b } else { w_a }.add(e as usize * words);
        let svh = if b { svh_b } else { svh_a }.add((e * n) as usize);
        if wide {
            let t1 = if two { base.add(strip(nb + 1) * BR as usize) } else { core::ptr::null() };
            crate::ptile::pgemm_tile_w64::<BR, LR, PF>(xh, rows, k, base.add(strip(nb) * BR as usize), t1, svh, nb * 128, y, n, y_mode);
        } else {
            crate::ptile::pgemm_tile::<BR, LR, 0, PF>(xh, rows, k, base.add(strip(nb) * BR as usize), svh, nb * 128, y, n, y_mode);
        }
    }
    (start, rows, e, if wide && two { 2 } else { 1 })
}

macro_rules! moe_pmmw {
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $pf:literal) => {
        moe_pmmw!($name, $br, $lr, $bs, $ls, $pf, 128);
    };
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $pf:literal, $bm:literal) => {
        /// moe_pmm with the small-row tile (`pmmw_body`); the same grid, smem and bits.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh_a: *const u16,
            xh_b: *const u16,
            route: *const u32,
            experts: u32,
            w_a: *const u32,
            w_b: *const u32,
            svh_a: *const u16,
            svh_b: *const u16,
            sh_a: *const u32,
            sh_b: *const u32,
            sh_svh_a: *const u16,
            sh_svh_b: *const u16,
            y_a: *mut u8,
            y_b: *mut u8,
            n: u32,
            k: u32,
            y_mode: u32,
        ) {
            pmmw_body::<$br, $lr, $bs, $ls, $pf, $bm>(
                xh_a, xh_b, route, experts, w_a, w_b, svh_a, svh_b, sh_a, sh_b, sh_svh_a, sh_svh_b, y_a, y_b, n, k, y_mode,
            );
        }
    };
}

/// pmmgu_body over `pmmw_body`: the epilogue's SwiGLU + down rotation covers every strip the block finished.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pmmguw_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize, const PF: u32, const BMW: u32>(
    xh_a: *const u16,
    xh_b: *const u16,
    route: *const u32,
    experts: u32,
    w_a: *const u32,
    w_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    sh_a: *const u32,
    sh_b: *const u32,
    sh_svh_a: *const u16,
    sh_svh_b: *const u16,
    y_a: *mut u8,
    y_b: *mut u8,
    nk: u32,
    cnt: *mut u32,
    suh_d: *const u16,
    sh_suh_d: *const u16,
    xd: *mut u16,
    limit: f32,
) {
    let (n, k) = (nk & 0xffff, nk >> 16);
    let (start, rows, e, strips) =
        pmmw_body::<BR, LR, BS, LS, PF, BMW>(xh_a, xh_b, route, experts, w_a, w_b, svh_a, svh_b, sh_a, sh_b, sh_svh_a, sh_svh_b, y_a, y_b, n, k, 1);
    if strips == 0 {
        return;
    }
    let wi = bid_y() / 2;
    let nb = bid_x();
    let last = kcommon::static_shared!(pmmguw_last, u32, 4);
    fence_gpu();
    sync_threads();
    let ci = (wi * 16 + nb) as usize;
    if tid_x() == 0 {
        let old = atomic_add_u32(cnt.add(ci), 1);
        last.st((old == 1) as u32);
    }
    sync_threads();
    if last.ld() == 0 {
        return;
    }
    fence_gpu();
    let sd = if e == u32::MAX { sh_suh_d } else { suh_d.add((e * n) as usize) };
    let (ya, yb) = (y_a as *const f32, y_b as *const f32);
    let ln = lane();
    let mut sp = 0;
    while sp < strips {
        let c = (nb + sp) * 128 + 4 * ln;
        let mut r = warp_id();
        while r < rows {
            let at = ((start + r) * n + c) as usize;
            let g = ldcg_v4(ya.add(at));
            let u = ldcg_v4(yb.add(at));
            let h = [swiglu(g[0], u[0], limit), swiglu(g[1], u[1], limit), swiglu(g[2], u[2], limit), swiglu(g[3], u[3], limit)];
            rot4_store(h, sd, c, ln, xd, at);
            r += 8;
        }
        sp += 1;
    }
    if tid_x() == 0 {
        *cnt.add(ci) = 0;
    }
}

macro_rules! moe_pmmguw {
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $pf:literal) => {
        moe_pmmguw!($name, $br, $lr, $bs, $ls, $pf, 128);
    };
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $pf:literal, $bm:literal) => {
        /// moe_pmmgu with the small-row tile; the same grid, smem and bits.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh_a: *const u16,
            xh_b: *const u16,
            route: *const u32,
            experts: u32,
            w_a: *const u32,
            w_b: *const u32,
            svh_a: *const u16,
            svh_b: *const u16,
            sh_a: *const u32,
            sh_b: *const u32,
            sh_svh_a: *const u16,
            sh_svh_b: *const u16,
            y_a: *mut u8,
            y_b: *mut u8,
            nk: u32,
            cnt: *mut u32,
            suh_d: *const u16,
            sh_suh_d: *const u16,
            xd: *mut u16,
            limit: f32,
        ) {
            pmmguw_body::<$br, $lr, $bs, $ls, $pf, $bm>(
                xh_a, xh_b, route, experts, w_a, w_b, svh_a, svh_b, sh_a, sh_b, sh_svh_a, sh_svh_b, y_a, y_b, nk, cnt, suh_d,
                sh_suh_d, xd, limit,
            );
        }
    };
}

// the small-row tile forms: moe_pmmw_* (down, or gate / up with pact separate), moe_pmmguw_*; *pf_*: with the L2 prefetch
moe_pmmw!(moe_pmmw_r2s4_w8_o2, 2, 2, 4, 2, 0);
moe_pmmw!(moe_pmmwpf_r2s4_w8_o2, 2, 2, 4, 2, 16);
moe_pmmw!(moe_pmmw_r2s5_w8_o2, 2, 2, 5, 3, 0);
moe_pmmw!(moe_pmmwpf_r2s5_w8_o2, 2, 2, 5, 3, 16);
moe_pmmw!(moe_pmmw_r2s6_w8_o2, 2, 2, 6, 3, 0);
moe_pmmw!(moe_pmmwpf_r2s6_w8_o2, 2, 2, 6, 3, 16);
moe_pmmw!(moe_pmmw_r3s4_w8_o2, 3, 2, 4, 2, 0);
moe_pmmw!(moe_pmmwpf_r3s4_w8_o2, 3, 2, 4, 2, 16);
moe_pmmw!(moe_pmmw_r3s5_w8_o2, 3, 2, 5, 3, 0);
moe_pmmw!(moe_pmmwpf_r3s5_w8_o2, 3, 2, 5, 3, 16);
moe_pmmw!(moe_pmmw_r3s6_w8_o2, 3, 2, 6, 3, 0);
moe_pmmw!(moe_pmmwpf_r3s6_w8_o2, 3, 2, 6, 3, 16);
moe_pmmw!(moe_pmmw_r4s4_w8_o2, 4, 2, 4, 2, 0);
moe_pmmw!(moe_pmmwpf_r4s4_w8_o2, 4, 2, 4, 2, 16);
moe_pmmw!(moe_pmmw_r4s5_w8_o2, 4, 2, 5, 3, 0);
moe_pmmw!(moe_pmmwpf_r4s5_w8_o2, 4, 2, 5, 3, 16);
moe_pmmw!(moe_pmmw_r4s6_w8_o2, 4, 2, 6, 3, 0);
moe_pmmw!(moe_pmmwpf_r4s6_w8_o2, 4, 2, 6, 3, 16);
moe_pmmguw!(moe_pmmguw_r2s4_w8_o2, 2, 2, 4, 2, 0);
moe_pmmguw!(moe_pmmguwpf_r2s4_w8_o2, 2, 2, 4, 2, 16);
moe_pmmguw!(moe_pmmguw_r2s5_w8_o2, 2, 2, 5, 3, 0);
moe_pmmguw!(moe_pmmguwpf_r2s5_w8_o2, 2, 2, 5, 3, 16);
moe_pmmguw!(moe_pmmguw_r2s6_w8_o2, 2, 2, 6, 3, 0);
moe_pmmguw!(moe_pmmguwpf_r2s6_w8_o2, 2, 2, 6, 3, 16);
moe_pmmguw!(moe_pmmguw_r3s4_w8_o2, 3, 2, 4, 2, 0);
moe_pmmguw!(moe_pmmguwpf_r3s4_w8_o2, 3, 2, 4, 2, 16);
moe_pmmguw!(moe_pmmguw_r3s5_w8_o2, 3, 2, 5, 3, 0);
moe_pmmguw!(moe_pmmguwpf_r3s5_w8_o2, 3, 2, 5, 3, 16);
moe_pmmguw!(moe_pmmguw_r3s6_w8_o2, 3, 2, 6, 3, 0);
moe_pmmguw!(moe_pmmguwpf_r3s6_w8_o2, 3, 2, 6, 3, 16);
moe_pmmguw!(moe_pmmguw_r4s4_w8_o2, 4, 2, 4, 2, 0);
moe_pmmguw!(moe_pmmguwpf_r4s4_w8_o2, 4, 2, 4, 2, 16);
moe_pmmguw!(moe_pmmguw_r4s5_w8_o2, 4, 2, 5, 3, 0);
moe_pmmguw!(moe_pmmguwpf_r4s5_w8_o2, 4, 2, 5, 3, 16);
moe_pmmguw!(moe_pmmguw_r4s6_w8_o2, 4, 2, 6, 3, 0);
moe_pmmguw!(moe_pmmguwpf_r4s6_w8_o2, 4, 2, 6, 3, 16);

// ---- the lean split path (MoePromptWorkspace::lean): gate and up one after the other over one rotated buffer, the
// SwiGLU and down's rotation in up's epilogue (no up outputs stored) ----

/// One matrix's rotated inputs of every position (moe_rot's arithmetic for that matrix's suh): grid (k / 512,
/// positions max), 128 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_rot1(
    x: *const u8,
    x_f32: u32,
    x_stride: u32,
    route: *const u32,
    suh: *const u16,
    sh_suh: *const u16,
    xo: *mut u16,
    k: u32,
) {
    pdl_wait();
    pdl_trigger();
    let blk = bid_x() * 4 + warp_id();
    let q = bid_y();
    let rt = Route::read(route);
    if blk * 128 >= k || q >= rt.used() {
        return;
    }
    let e = *rt.exp_of().add(q as usize);
    let su = if e == u32::MAX { sh_suh } else { suh.add((e * k) as usize) };
    let ln = lane();
    let c = blk * 128 + 4 * ln;
    let r = *rt.row_of().add(q as usize);
    let v = load4(x, x_f32, (r * x_stride + c) as usize);
    rot4_store(v, su, c, ln, xo, (q * k + c) as usize);
}

/// up's tile output: u = the finished up value (finish's arithmetic, not stored), h = SwiGLU(gate's stored f32 output,
/// u), down's rotated input from h (moe_pact's arithmetic on the same values: the same bits). Pointers start at the
/// item's first position.
struct SwigluOut {
    svh: *const u16,
    yg: *const f32,
    sd: *const u16,
    xd: *mut u16,
    n: u32,
    limit: f32,
}

impl crate::ptile::TileOut for SwigluOut {
    #[inline(always)]
    unsafe fn out(&self, v: [f32; 4], ln: u32, row: u32, col: u32) {
        let u = finish_vals(v, ln, self.svh, col);
        let at = (row * self.n + col) as usize;
        let g = ldcg_v4(self.yg.add(at));
        let l = self.limit;
        let h = [swiglu(g[0], u[0], l), swiglu(g[1], u[1], l), swiglu(g[2], u[2], l), swiglu(g[3], u[3], l)];
        rot4_store(h, self.sd, col, ln, self.xd, at);
    }
}

/// finish's values (H over the 128 columns, * svh / sqrt(128)) without the store.
#[inline(always)]
unsafe fn finish_vals(mut v: [f32; 4], ln: u32, svh: *const u16, col: u32) -> [f32; 4] {
    fwht128(&mut v, ln);
    let (s0, s1) = ldg_v2u(svh.add(col as usize) as *const u32);
    let (a, b) = h2_to_f32(s0);
    let (c, d) = h2_to_f32(s1);
    [v[0] * HAD_SCALE * a, v[1] * HAD_SCALE * b, v[2] * HAD_SCALE * c, v[3] * HAD_SCALE * d]
}

/// The lean path's up GEMM: as pmm_body / pmmw_body (WIDE: items of up to 64 rows on the 64 x 256 tile) for the up
/// matrix, its output through SwigluOut into xd. nk = n | k << 16. grid (n / 128, work items max), 256 threads,
/// PGEMM_SMEM.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pmmup_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize, const PF: u32, const WIDE: bool, const BMW: u32>(
    xh: *const u16,
    route: *const u32,
    experts: u32,
    w: *const u32,
    svh: *const u16,
    sh_w: *const u32,
    sh_svh: *const u16,
    yg: *const f32,
    suh_d: *const u16,
    sh_suh_d: *const u16,
    xd: *mut u16,
    nk: u32,
    limit: f32,
) {
    let (n, k) = (nk & 0xffff, nk >> 16);
    let rt = Route::read(route);
    let Some((_, start, rows, e)) = item(&rt, experts, bid_y(), BMW) else { return };
    let nb = bid_x();
    let nbs = n / 128;
    let wide = WIDE && rows <= 64;
    if wide && nb % 2 == 1 {
        return;
    }
    let xh = xh.add((start * k) as usize);
    let strip = |s: u32| (s * (k / 16) * 8 * 8) as usize;
    let two = nb + 1 < nbs;
    let shared = e == u32::MAX;
    let o = SwigluOut {
        svh: if shared { sh_svh } else { svh.add((e * n) as usize) },
        yg: yg.add((start * n) as usize),
        sd: if shared { sh_suh_d } else { suh_d.add((e * n) as usize) },
        xd: xd.add((start * n) as usize),
        n,
        limit,
    };
    if shared {
        if wide {
            let t1 = if two { sh_w.add(strip(nb + 1) * BS as usize) } else { core::ptr::null() };
            crate::ptile::pgemm_tile_w64_o::<BS, LS, PF, SwigluOut>(xh, rows, k, sh_w.add(strip(nb) * BS as usize), t1, nb * 128, &o);
        } else {
            crate::ptile::pgemm_tile_o::<BS, LS, 0, PF, SwigluOut>(xh, rows, k, sh_w.add(strip(nb) * BS as usize), nb * 128, &o);
        }
    } else {
        let words = ((k / 16) * (n / 16) * 8 * BR) as usize;
        let base = w.add(e as usize * words);
        if wide {
            let t1 = if two { base.add(strip(nb + 1) * BR as usize) } else { core::ptr::null() };
            crate::ptile::pgemm_tile_w64_o::<BR, LR, PF, SwigluOut>(xh, rows, k, base.add(strip(nb) * BR as usize), t1, nb * 128, &o);
        } else {
            crate::ptile::pgemm_tile_o::<BR, LR, 0, PF, SwigluOut>(xh, rows, k, base.add(strip(nb) * BR as usize), nb * 128, &o);
        }
    }
}

macro_rules! moe_pmmup {
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $wide:literal) => {
        moe_pmmup!($name, $br, $lr, $bs, $ls, $wide, 0);
    };
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $wide:literal, $pf:literal) => {
        moe_pmmup!($name, $br, $lr, $bs, $ls, $wide, $pf, 128);
    };
    ($name:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $wide:literal, $pf:literal, $bm:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh: *const u16,
            route: *const u32,
            experts: u32,
            w: *const u32,
            svh: *const u16,
            sh_w: *const u32,
            sh_svh: *const u16,
            yg: *const f32,
            suh_d: *const u16,
            sh_suh_d: *const u16,
            xd: *mut u16,
            nk: u32,
            limit: f32,
        ) {
            pmmup_body::<$br, $lr, $bs, $ls, $pf, $wide, $bm>(xh, route, experts, w, svh, sh_w, sh_svh, yg, suh_d, sh_suh_d, xd, nk, limit);
        }
    };
}

// moe_pmmup_* (128-row tile) and moe_pmmupw_* (small-row tile for items of up to 64 rows), no prefetch
moe_pmmup!(moe_pmmup_r2s4_w8_o2, 2, 2, 4, 2, false);
moe_pmmup!(moe_pmmup_r2s5_w8_o2, 2, 2, 5, 3, false);
moe_pmmup!(moe_pmmup_r2s6_w8_o2, 2, 2, 6, 3, false);
moe_pmmup!(moe_pmmup_r3s4_w8_o2, 3, 2, 4, 2, false);
moe_pmmup!(moe_pmmup_r3s5_w8_o2, 3, 2, 5, 3, false);
moe_pmmup!(moe_pmmup_r3s6_w8_o2, 3, 2, 6, 3, false);
moe_pmmup!(moe_pmmup_r4s4_w8_o2, 4, 2, 4, 2, false);
moe_pmmup!(moe_pmmup_r4s5_w8_o2, 4, 2, 5, 3, false);
moe_pmmup!(moe_pmmup_r4s6_w8_o2, 4, 2, 6, 3, false);
moe_pmmup!(moe_pmmupw_r2s4_w8_o2, 2, 2, 4, 2, true);
moe_pmmup!(moe_pmmupw_r2s5_w8_o2, 2, 2, 5, 3, true);
moe_pmmup!(moe_pmmupw_r2s6_w8_o2, 2, 2, 6, 3, true);
moe_pmmup!(moe_pmmupw_r3s4_w8_o2, 3, 2, 4, 2, true);
moe_pmmup!(moe_pmmupw_r3s5_w8_o2, 3, 2, 5, 3, true);
moe_pmmup!(moe_pmmupw_r3s6_w8_o2, 3, 2, 6, 3, true);
moe_pmmup!(moe_pmmupw_r4s4_w8_o2, 4, 2, 4, 2, true);
moe_pmmup!(moe_pmmupw_r4s5_w8_o2, 4, 2, 5, 3, true);
moe_pmmup!(moe_pmmupw_r4s6_w8_o2, 4, 2, 6, 3, true);

// the weight-ring forms (4 TMA stages, no prefetch; dynamic smem PGEMM_SMEM_R): moe_pmmwr_*, moe_pmmguwr_*, moe_pmmupwr_*
moe_pmmw!(moe_pmmwr_r2s4_w8_o2, 2, 2, 4, 2, 262144);
moe_pmmguw!(moe_pmmguwr_r2s4_w8_o2, 2, 2, 4, 2, 262144);
moe_pmmup!(moe_pmmupwr_r2s4_w8_o2, 2, 2, 4, 2, true, 262144);
moe_pmmw!(moe_pmmwr_r2s5_w8_o2, 2, 2, 5, 3, 262144);
moe_pmmguw!(moe_pmmguwr_r2s5_w8_o2, 2, 2, 5, 3, 262144);
moe_pmmup!(moe_pmmupwr_r2s5_w8_o2, 2, 2, 5, 3, true, 262144);
moe_pmmw!(moe_pmmwr_r2s6_w8_o2, 2, 2, 6, 3, 262144);
moe_pmmguw!(moe_pmmguwr_r2s6_w8_o2, 2, 2, 6, 3, 262144);
moe_pmmup!(moe_pmmupwr_r2s6_w8_o2, 2, 2, 6, 3, true, 262144);
moe_pmmw!(moe_pmmwr_r3s4_w8_o2, 3, 2, 4, 2, 262144);
moe_pmmguw!(moe_pmmguwr_r3s4_w8_o2, 3, 2, 4, 2, 262144);
moe_pmmup!(moe_pmmupwr_r3s4_w8_o2, 3, 2, 4, 2, true, 262144);
moe_pmmw!(moe_pmmwr_r3s5_w8_o2, 3, 2, 5, 3, 262144);
moe_pmmguw!(moe_pmmguwr_r3s5_w8_o2, 3, 2, 5, 3, 262144);
moe_pmmup!(moe_pmmupwr_r3s5_w8_o2, 3, 2, 5, 3, true, 262144);
moe_pmmw!(moe_pmmwr_r3s6_w8_o2, 3, 2, 6, 3, 262144);
moe_pmmguw!(moe_pmmguwr_r3s6_w8_o2, 3, 2, 6, 3, 262144);
moe_pmmup!(moe_pmmupwr_r3s6_w8_o2, 3, 2, 6, 3, true, 262144);
moe_pmmw!(moe_pmmwr_r4s4_w8_o2, 4, 2, 4, 2, 262144);
moe_pmmguw!(moe_pmmguwr_r4s4_w8_o2, 4, 2, 4, 2, 262144);
moe_pmmup!(moe_pmmupwr_r4s4_w8_o2, 4, 2, 4, 2, true, 262144);
moe_pmmw!(moe_pmmwr_r4s5_w8_o2, 4, 2, 5, 3, 262144);
moe_pmmguw!(moe_pmmguwr_r4s5_w8_o2, 4, 2, 5, 3, 262144);
moe_pmmup!(moe_pmmupwr_r4s5_w8_o2, 4, 2, 5, 3, true, 262144);
moe_pmmw!(moe_pmmwr_r4s6_w8_o2, 4, 2, 6, 3, 262144);
moe_pmmguw!(moe_pmmguwr_r4s6_w8_o2, 4, 2, 6, 3, 262144);
moe_pmmup!(moe_pmmupwr_r4s6_w8_o2, 4, 2, 6, 3, true, 262144);

// the cp.async weight-ring forms (PF 1 << 24; dynamic smem PGEMM_SMEM_C): moe_pmmwc_*, moe_pmmguwc_*, moe_pmmupwc_*
moe_pmmw!(moe_pmmwc_r2s4_w8_o2, 2, 2, 4, 2, 16777216);
moe_pmmguw!(moe_pmmguwc_r2s4_w8_o2, 2, 2, 4, 2, 16777216);
moe_pmmup!(moe_pmmupwc_r2s4_w8_o2, 2, 2, 4, 2, true, 16777216);
moe_pmmw!(moe_pmmwc_r2s5_w8_o2, 2, 2, 5, 3, 16777216);
moe_pmmguw!(moe_pmmguwc_r2s5_w8_o2, 2, 2, 5, 3, 16777216);
moe_pmmup!(moe_pmmupwc_r2s5_w8_o2, 2, 2, 5, 3, true, 16777216);
moe_pmmw!(moe_pmmwc_r2s6_w8_o2, 2, 2, 6, 3, 16777216);
moe_pmmguw!(moe_pmmguwc_r2s6_w8_o2, 2, 2, 6, 3, 16777216);
moe_pmmup!(moe_pmmupwc_r2s6_w8_o2, 2, 2, 6, 3, true, 16777216);
moe_pmmw!(moe_pmmwc_r3s4_w8_o2, 3, 2, 4, 2, 16777216);
moe_pmmguw!(moe_pmmguwc_r3s4_w8_o2, 3, 2, 4, 2, 16777216);
moe_pmmup!(moe_pmmupwc_r3s4_w8_o2, 3, 2, 4, 2, true, 16777216);
moe_pmmw!(moe_pmmwc_r3s5_w8_o2, 3, 2, 5, 3, 16777216);
moe_pmmguw!(moe_pmmguwc_r3s5_w8_o2, 3, 2, 5, 3, 16777216);
moe_pmmup!(moe_pmmupwc_r3s5_w8_o2, 3, 2, 5, 3, true, 16777216);
moe_pmmw!(moe_pmmwc_r3s6_w8_o2, 3, 2, 6, 3, 16777216);
moe_pmmguw!(moe_pmmguwc_r3s6_w8_o2, 3, 2, 6, 3, 16777216);
moe_pmmup!(moe_pmmupwc_r3s6_w8_o2, 3, 2, 6, 3, true, 16777216);
moe_pmmw!(moe_pmmwc_r4s4_w8_o2, 4, 2, 4, 2, 16777216);
moe_pmmguw!(moe_pmmguwc_r4s4_w8_o2, 4, 2, 4, 2, 16777216);
moe_pmmup!(moe_pmmupwc_r4s4_w8_o2, 4, 2, 4, 2, true, 16777216);
moe_pmmw!(moe_pmmwc_r4s5_w8_o2, 4, 2, 5, 3, 16777216);
moe_pmmguw!(moe_pmmguwc_r4s5_w8_o2, 4, 2, 5, 3, 16777216);
moe_pmmup!(moe_pmmupwc_r4s5_w8_o2, 4, 2, 5, 3, true, 16777216);
moe_pmmw!(moe_pmmwc_r4s6_w8_o2, 4, 2, 6, 3, 16777216);
moe_pmmguw!(moe_pmmguwc_r4s6_w8_o2, 4, 2, 6, 3, 16777216);
moe_pmmup!(moe_pmmupwc_r4s6_w8_o2, 4, 2, 6, 3, true, 16777216);
moe_pmm!(moe_pmmc_r3s5_w8_o2, 3, 2, 5, 3, 16777216);
moe_pmm!(moe_pmmd7c_r3s5_w8_o2, 3, 2, 5, 3, 16779008);

// 64-row work items (every item on the small-row tile), with the cp.async ring: moe_pmmw64c_*, moe_pmmguw64c_*, moe_pmmupw64c_*
moe_pmmw!(moe_pmmw64c_r2s4_w8_o2, 2, 2, 4, 2, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r2s4_w8_o2, 2, 2, 4, 2, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r2s4_w8_o2, 2, 2, 4, 2, true, 16777216, 64);
moe_pmmw!(moe_pmmw64c_r2s5_w8_o2, 2, 2, 5, 3, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r2s5_w8_o2, 2, 2, 5, 3, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r2s5_w8_o2, 2, 2, 5, 3, true, 16777216, 64);
moe_pmmw!(moe_pmmw64c_r2s6_w8_o2, 2, 2, 6, 3, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r2s6_w8_o2, 2, 2, 6, 3, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r2s6_w8_o2, 2, 2, 6, 3, true, 16777216, 64);
moe_pmmw!(moe_pmmw64c_r3s4_w8_o2, 3, 2, 4, 2, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r3s4_w8_o2, 3, 2, 4, 2, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r3s4_w8_o2, 3, 2, 4, 2, true, 16777216, 64);
moe_pmmw!(moe_pmmw64c_r3s5_w8_o2, 3, 2, 5, 3, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r3s5_w8_o2, 3, 2, 5, 3, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r3s5_w8_o2, 3, 2, 5, 3, true, 16777216, 64);
moe_pmmw!(moe_pmmw64c_r3s6_w8_o2, 3, 2, 6, 3, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r3s6_w8_o2, 3, 2, 6, 3, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r3s6_w8_o2, 3, 2, 6, 3, true, 16777216, 64);
moe_pmmw!(moe_pmmw64c_r4s4_w8_o2, 4, 2, 4, 2, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r4s4_w8_o2, 4, 2, 4, 2, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r4s4_w8_o2, 4, 2, 4, 2, true, 16777216, 64);
moe_pmmw!(moe_pmmw64c_r4s5_w8_o2, 4, 2, 5, 3, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r4s5_w8_o2, 4, 2, 5, 3, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r4s5_w8_o2, 4, 2, 5, 3, true, 16777216, 64);
moe_pmmw!(moe_pmmw64c_r4s6_w8_o2, 4, 2, 6, 3, 16777216, 64);
moe_pmmguw!(moe_pmmguw64c_r4s6_w8_o2, 4, 2, 6, 3, 16777216, 64);
moe_pmmup!(moe_pmmupw64c_r4s6_w8_o2, 4, 2, 6, 3, true, 16777216, 64);

// ---- the lean path with the rotation inside the gate / up GEMMs (64-row work items, the rotating small-row tile): no
// moe_rot1, no rotated activations in memory ----

/// The rotating tile for a (work item, 256 columns): the item's rows are positions start.. of the route; their token
/// rows (row_of) of the bf16 activations x are rotated with the matrix's suh inside the tile. Returns false for blocks
/// with nothing to do. `wait_first`: wait for the previous kernel before reading the route (the gate GEMM: the route's
/// last writer runs right before it).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pmmx_tile<const BR: u32, const LR: usize, const BS: u32, const LS: usize, O: crate::ptile::TileOut>(
    x: *const u16,
    x_stride: u32,
    rt: &Route,
    start: u32,
    rows: u32,
    e: u32,
    w: *const u32,
    suh: *const u16,
    sh_w: *const u32,
    sh_suh: *const u16,
    n: u32,
    k: u32,
    o: &O,
) {
    let nb = bid_x();
    let nbs = n / 128;
    let strip = |s: u32| (s * (k / 16) * 8 * 8) as usize;
    let two = nb + 1 < nbs;
    let row_of = rt.row_of().add(start as usize);
    if e == u32::MAX {
        let t1 = if two { sh_w.add(strip(nb + 1) * BS as usize) } else { core::ptr::null() };
        crate::ptile::pgemm_tile_w64x_o::<BS, LS, O>(x, x_stride, row_of, sh_suh, rows, k, sh_w.add(strip(nb) * BS as usize), t1, nb * 128, o);
    } else {
        let words = ((k / 16) * (n / 16) * 8 * BR) as usize;
        let base = w.add(e as usize * words);
        let t1 = if two { base.add(strip(nb + 1) * BR as usize) } else { core::ptr::null() };
        crate::ptile::pgemm_tile_w64x_o::<BR, LR, O>(x, x_stride, row_of, suh.add((e * k) as usize), rows, k, base.add(strip(nb) * BR as usize), t1, nb * 128, o);
    }
}

macro_rules! moe_pmmx {
    ($gate:ident, $up:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal) => {
        /// The lean path's gate GEMM with the rotation inside: y (f32 [positions][n]) = gate(x rows); 64-row work items,
        /// grid (n / 128, work items max), 256 threads, dynamic smem pgemm_smem_x(max bits). nk = n | k << 16.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $gate(
            x: *const u16,
            x_stride: u32,
            route: *const u32,
            experts: u32,
            w: *const u32,
            svh: *const u16,
            suh: *const u16,
            sh_w: *const u32,
            sh_svh: *const u16,
            sh_suh: *const u16,
            y: *mut u8,
            nk: u32,
        ) {
            // the route's last writer is the previous launch: wait before reading it
            pdl_wait();
            let (n, k) = (nk & 0xffff, nk >> 16);
            let rt = Route::read(route);
            let Some((_, start, rows, e)) = item(&rt, experts, bid_y(), 64) else { return };
            if bid_x() % 2 == 1 {
                return;
            }
            let o = crate::ptile::Store {
                svh: if e == u32::MAX { sh_svh } else { svh.add((e * n) as usize) },
                y: y.add((start * n * 4) as usize),
                n,
                y_mode: 1,
            };
            pmmx_tile::<$br, $lr, $bs, $ls, crate::ptile::Store>(x, x_stride, &rt, start, rows, e, w, suh, sh_w, sh_suh, n, k, &o);
        }

        /// The lean path's up GEMM with the rotation inside and the SwiGLU + down's rotation in its tile output (as
        /// moe_pmmupw); the route is two launches old (the gate GEMM triggers after its own wait).
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $up(
            x: *const u16,
            x_stride: u32,
            route: *const u32,
            experts: u32,
            w: *const u32,
            svh: *const u16,
            suh: *const u16,
            sh_w: *const u32,
            sh_svh: *const u16,
            sh_suh: *const u16,
            yg: *const f32,
            suh_d: *const u16,
            sh_suh_d: *const u16,
            xd: *mut u16,
            nk: u32,
            limit: f32,
        ) {
            let (n, k) = (nk & 0xffff, nk >> 16);
            let rt = Route::read(route);
            let Some((_, start, rows, e)) = item(&rt, experts, bid_y(), 64) else { return };
            if bid_x() % 2 == 1 {
                return;
            }
            let shared = e == u32::MAX;
            let o = SwigluOut {
                svh: if shared { sh_svh } else { svh.add((e * n) as usize) },
                yg: yg.add((start * n) as usize),
                sd: if shared { sh_suh_d } else { suh_d.add((e * n) as usize) },
                xd: xd.add((start * n) as usize),
                n,
                limit,
            };
            pmmx_tile::<$br, $lr, $bs, $ls, SwigluOut>(x, x_stride, &rt, start, rows, e, w, suh, sh_w, sh_suh, n, k, &o);
        }
    };
}

// shared experts of up to 5 bits (6-bit forms would not fit two blocks a SM: the host falls back to moe_rot1 there)
moe_pmmx!(moe_pmmwx_r2s4_w8_o2, moe_pmmupwx_r2s4_w8_o2, 2, 2, 4, 2);
moe_pmmx!(moe_pmmwx_r2s5_w8_o2, moe_pmmupwx_r2s5_w8_o2, 2, 2, 5, 3);
moe_pmmx!(moe_pmmwx_r3s4_w8_o2, moe_pmmupwx_r3s4_w8_o2, 3, 2, 4, 2);
moe_pmmx!(moe_pmmwx_r3s5_w8_o2, moe_pmmupwx_r3s5_w8_o2, 3, 2, 5, 3);
moe_pmmx!(moe_pmmwx_r4s4_w8_o2, moe_pmmupwx_r4s4_w8_o2, 4, 2, 4, 2);
moe_pmmx!(moe_pmmwx_r4s5_w8_o2, moe_pmmupwx_r4s5_w8_o2, 4, 2, 5, 3);

/// The split prompt path's expert GEMM for a mixed-width layer without a shared expert, one launch per width:
/// `pmm_body` for the work items whose expert has b2 code tw_of(BITS) / 4 in `tab` (BITS: k-exl3's width code) ([experts][4]; `which` 0 gate / up,
/// 2 down), at that expert's word offset (k-exl3's prompt tile); the other items return. grid (n / 128, work items
/// max x matrices), 256 threads, PGEMM_SMEM; 128-row work items.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pmm_mix_body<const BITS: u32, const LW: usize>(
    xh_a: *const u16,
    xh_b: *const u16,
    route: *const u32,
    experts: u32,
    w_a: *const u32,
    w_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    tab: *const u32,
    which: u32,
    y_a: *mut u8,
    y_b: *mut u8,
    n: u32,
    k: u32,
    y_mode: u32,
) {
    let rt = Route::read(route);
    let mats = if xh_b.is_null() { 1 } else { 2 };
    let Some((_, start, rows, e)) = item(&rt, experts, bid_y() / mats, crate::ptile::BM) else { return };
    let nb = bid_x();
    let b = bid_y() % mats != 0;
    let xh = if b { xh_b } else { xh_a }.add((start * k) as usize);
    let esz = if y_mode & 1 != 0 { 4 } else { 2 };
    let y = if b { y_b } else { y_a }.add((start * n * esz) as usize);
    let (off, b2) = (*tab.add((4 * e + which) as usize), *tab.add((4 * e + which + 1) as usize));
    if b2 != tw_of(BITS) / 4 {
        return;
    }
    // this 128-column block's strip: nb * (k / 16) k tiles x 8 tiles of 4 b2 words
    let tiles = if b { w_b } else { w_a }.add(off as usize + (nb * (k / 16) * 8 * 4 * b2) as usize);
    let svh = if b { svh_b } else { svh_a }.add((e * n) as usize);
    crate::ptile::pgemm_tile::<BITS, LW, 0, 0>(xh, rows, k, tiles, svh, nb * 128, y, n, y_mode);
}

macro_rules! moe_pmm_mix {
    ($name:ident, $bits:literal, $lw:literal) => {
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn $name(
    xh_a: *const u16,
    xh_b: *const u16,
    route: *const u32,
    experts: u32,
    w_a: *const u32,
    w_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    tab: *const u32,
    which: u32,
    y_a: *mut u8,
    y_b: *mut u8,
    n: u32,
    k: u32,
    y_mode: u32,
) {
    pmm_mix_body::<$bits, $lw>(xh_a, xh_b, route, experts, w_a, w_b, svh_a, svh_b, tab, which, y_a, y_b, n, k, y_mode);
}
    };
}

// the widths of crate::width::MIX_B2, named by b2 (k{b2}): k-exl3's width code, stream words a lane
moe_pmm_mix!(moe_pmm_mix_k3_w8_o2, 15, 2);
moe_pmm_mix!(moe_pmm_mix_k4_w8_o2, 2, 2);
moe_pmm_mix!(moe_pmm_mix_k5_w8_o2, 25, 2);
moe_pmm_mix!(moe_pmm_mix_k6_w8_o2, 3, 2);
moe_pmm_mix!(moe_pmm_mix_k7_w8_o2, 35, 3);
moe_pmm_mix!(moe_pmm_mix_k8_w8_o2, 4, 2);

/// `moe_pact` with the model's activation (`act_fn`) and no shared expert: down's rotated input of every routed
/// position. grid (width / 512 rounded up, positions), 128 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_pact_x(
    yg: *const f32,
    yu: *const f32,
    route: *const u32,
    suh_d: *const u16,
    xd: *mut u16,
    width: u32,
    act: u32,
    p0: f32,
    p1: f32,
) {
    pdl_wait();
    pdl_trigger();
    let rt = Route::read(route);
    let blk = bid_x() * 4 + warp_id();
    let q = bid_y();
    if blk * 128 >= width || q >= rt.used() {
        return;
    }
    let e = *rt.exp_of().add(q as usize);
    if e == u32::MAX {
        return;
    }
    let sd = suh_d.add((e * width) as usize);
    let ln = lane();
    let c = blk * 128 + 4 * ln;
    let at = (q * width + c) as usize;
    let g = [*yg.add(at), *yg.add(at + 1), *yg.add(at + 2), *yg.add(at + 3)];
    let u = [*yu.add(at), *yu.add(at + 1), *yu.add(at + 2), *yu.add(at + 3)];
    let h = [
        act_fn(act, p0, p1, g[0], u[0]),
        act_fn(act, p0, p1, g[1], u[1]),
        act_fn(act, p0, p1, g[2], u[2]),
        act_fn(act, p0, p1, g[3], u[3]),
    ];
    rot4_store(h, sd, c, ln, xd, at);
}

/// One (work item, 128 columns) of the mixed prompt path at k-exl3 width code BITS, `pmmw_body`'s choice: an item of up
/// to 64 rows takes the small-row tile over strips (nb, nb + 1) from an even nb (odd ones have nothing to do), a larger
/// one k-exl3's 128-row tile on strip nb. The same bits as `pgemm_tile` (a row's sums do not depend on the tile).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn mix_tile<const BITS: u32, const LW: usize, const PF: u32>(
    xh: *const u16,
    rows: u32,
    k: u32,
    base: *const u32,
    svh: *const u16,
    nb: u32,
    y: *mut u8,
    n: u32,
    y_mode: u32,
) {
    let strip = |s: u32| (s * (k / 16) * 8 * tw_of(BITS)) as usize;
    if rows <= 64 {
        if nb % 2 == 1 {
            return;
        }
        let t1 = if nb + 1 < n / 128 { base.add(strip(nb + 1)) } else { core::ptr::null() };
        crate::ptile::pgemm_tile_w64::<BITS, LW, PF>(xh, rows, k, base.add(strip(nb)), t1, svh, nb * 128, y, n, y_mode);
    } else {
        crate::ptile::pgemm_tile::<BITS, LW, 0, PF>(xh, rows, k, base.add(strip(nb)), svh, nb * 128, y, n, y_mode);
    }
}

/// The mixed prompt path's expert GEMM in one launch for every width: the work item's expert width picked in the
/// kernel (`by_code!`), the small-row tile for items of up to 64 rows (`mix_tile`), PF k-exl3 ptile's weight settings
/// (1 << 24: the cp.async weight ring), BMW-row work items. The same bits as the per-width `moe_pmm_mix_k*` launches.
/// grid (n / 128, work items max x matrices), 256 threads, PGEMM_SMEM (PGEMM_SMEM_C with the ring).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pmmx_mix_body<const PF: u32, const BMW: u32>(
    xh_a: *const u16,
    xh_b: *const u16,
    route: *const u32,
    experts: u32,
    w_a: *const u32,
    w_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    tab: *const u32,
    which: u32,
    y_a: *mut u8,
    y_b: *mut u8,
    n: u32,
    k: u32,
    y_mode: u32,
) {
    let rt = Route::read(route);
    let mats = if xh_b.is_null() { 1 } else { 2 };
    let Some((_, start, rows, e)) = item(&rt, experts, bid_y() / mats, BMW) else { return };
    let nb = bid_x();
    let b = bid_y() % mats != 0;
    let xh = if b { xh_b } else { xh_a }.add((start * k) as usize);
    let esz = if y_mode & 1 != 0 { 4 } else { 2 };
    let y = if b { y_b } else { y_a }.add((start * n * esz) as usize);
    let (off, b2) = (*tab.add((4 * e + which) as usize), *tab.add((4 * e + which + 1) as usize));
    let base = if b { w_b } else { w_a }.add(off as usize);
    let svh = if b { svh_b } else { svh_a }.add((e * n) as usize);
    by_code!(b2, BITS, LW => mix_tile::<BITS, LW, PF>(xh, rows, k, base, svh, nb, y, n, y_mode));
}

macro_rules! moe_pmmx_mix {
    ($name:ident, $pf:literal, $bm:literal) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh_a: *const u16,
            xh_b: *const u16,
            route: *const u32,
            experts: u32,
            w_a: *const u32,
            w_b: *const u32,
            svh_a: *const u16,
            svh_b: *const u16,
            tab: *const u32,
            which: u32,
            y_a: *mut u8,
            y_b: *mut u8,
            n: u32,
            k: u32,
            y_mode: u32,
        ) {
            pmmx_mix_body::<$pf, $bm>(xh_a, xh_b, route, experts, w_a, w_b, svh_a, svh_b, tab, which, y_a, y_b, n, k, y_mode);
        }
    };
}

// plain loads, 128-row items; the cp.async weight ring, 128-row items; the ring, 64-row items (every item small-row)
moe_pmmx_mix!(moe_pmmx_mix_w8_o2, 0, 128);
moe_pmmx_mix!(moe_pmmxc_mix_w8_o2, 16777216, 128);
moe_pmmx_mix!(moe_pmmxc64_mix_w8_o2, 16777216, 64);
