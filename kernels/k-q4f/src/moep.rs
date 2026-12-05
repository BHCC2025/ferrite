//! Qwen4 routed MoE for prompt rows (any count): items grouped by expert, NVFP4 x NVFP4 block-scaled tensor-core
//! GEMMs (mma kind::mxf4nvf4 m16n8k64, ue4m3 scale per 16).
//!   q4f_moe_sort  counting sort of the items by expert -> perm (sorted pos -> item), pos (item -> sorted pos),
//!                 esort (sorted pos -> expert), tiles of up to 64 items of one expert
//!   q4f_moe_pq    NVFP4 quant of rows (x gathered through perm, or the act rows) with the expert's input scale,
//!                 the same arithmetic as the decode path (bf16 round, sf = e4m3(amax / 6 g), q = e2m1(x g / sf))
//!   q4f_moe_pgu   gate | up GEMM + act: a[p][j] = hg / (1 + exp(-hg)) * hu
//!   q4f_moe_pdn   down GEMM: y[p][c]
//! The codes and scales equal the decode path's; the dot products differ from it only in f32 summation order
//! (the tensor core sums each 64-k step; each step starts from 0 and joins the running sum with a rounded add).
//! A row's result depends only on its own x (the sort order within an expert never changes a bit).
use crate::fp4::quant16_packed;
use kcommon::math::exp;
use kcommon::smem::Shared;
use kcommon::*;
use kcommon::mma::{cp_async_16, cp_async_16_zfill, cp_async_commit, cp_async_wait, cp_async_wait_all, ldmatrix_x4};
use core::arch::asm;

const E: u32 = 256;
const TOPK: u32 = 8;
pub const TILE: u32 = 64;

#[inline(always)]
fn mma_nvfp4(d: &mut [f32; 4], a: [u32; 4], b: [u32; 2], sfa: u32, sfb: u32) {
    unsafe {
        asm!("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 \
              {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}}, \
              {{{sa}}}, {{{z}, {z}}}, {{{sb}}}, {{{z}, {z}}};",
            d0 = inout(reg32) d[0], d1 = inout(reg32) d[1], d2 = inout(reg32) d[2], d3 = inout(reg32) d[3],
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], sa = in(reg32) sfa, sb = in(reg32) sfb, z = in(reg16) 0u16,
            options(nomem, nostack));
    }
}

#[inline(always)]
fn atom_shared_add(a: Shared<u32>, v: u32) -> u32 {
    let old: u32;
    unsafe {
        asm!("atom.shared.add.u32 {o}, [{a}], {v};", o = out(reg32) old, a = in(reg32) a.addr(), v = in(reg32) v,
            options(nostack));
    }
    old
}

#[inline(always)]
unsafe fn ldu(p: *const u8) -> u32 {
    *(p as *const u32)
}

/// One block of 1024 threads, tiles of up to `tile` items (64: pgu / pdn, GBM: ggu / gdn). ids [items] (i32; outside 0..256 = skipped item, sorted last and never tiled).
/// Outputs: perm [items], pos [items], esort [items], tiles [3 * max_tiles] = (expert, first pos, count),
/// ntiles [1].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_sort(ids: *const i32, items: u32, perm: *mut u32, pos: *mut u32,
    esort: *mut u32, tiles: *mut u32, ntiles: *mut u32, tile: u32) {
    let cnt: Shared<u32> = static_shared!(q4f_sort_cnt, u32, 257 * 4);
    let off: Shared<u32> = static_shared!(q4f_sort_off, u32, 258 * 4);
    let t = tid_x();
    if t < 257 {
        cnt.set(t, 0);
    }
    sync_threads();
    let mut i = t;
    while i < items {
        let e = *ids.add(i as usize);
        let e = if e >= 0 && (e as u32) < E { e as u32 } else { E };
        atom_shared_add(cnt.add(e), 1);
        i += 1024;
    }
    sync_threads();
    if t == 0 {
        let mut o = 0u32;
        let mut nt = 0u32;
        let mut e = 0u32;
        while e < 257 {
            let c = cnt.at(e);
            off.set(e, o);
            if e < E {
                let mut s = 0;
                while s < c {
                    let n = if c - s < tile { c - s } else { tile };
                    *tiles.add(3 * nt as usize) = e;
                    *tiles.add(3 * nt as usize + 1) = o + s;
                    *tiles.add(3 * nt as usize + 2) = n;
                    nt += 1;
                    s += tile;
                }
            }
            o += c;
            e += 1;
        }
        *ntiles = nt;
    }
    sync_threads();
    let mut i = t;
    while i < items {
        let e = *ids.add(i as usize);
        let e = if e >= 0 && (e as u32) < E { e as u32 } else { E };
        let p = atom_shared_add(off.add(e), 1);
        *perm.add(p as usize) = i;
        *pos.add(i as usize) = p;
        *esort.add(p as usize) = e;
        i += 1024;
    }
}

/// NVFP4 quant of `n` rows of K: row p reads src[(gather ? perm[p] / 8 : p) * lds ..], scale g = 1 / insc[esort[p]].
/// codes [n][K / 2] (row-major, element 0 low nibble), sf [n][K / 16]. grid = n, block = K / 16 (one 16-block a
/// thread). Rows of skipped items (expert 256) are left alone.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_pq(codes: *mut u8, sf: *mut u8, src: *const f32, lds: u32, perm: *const u32,
    gather: u32, esort: *const u32, insc: *const f32, k: u32) {
    let p = bid_x();
    let e = *esort.add(p as usize);
    if e >= E {
        return;
    }
    let r = if gather != 0 { *perm.add(p as usize) / TOPK } else { p };
    let b = tid_x();
    let g = 1.0 / *insc.add(e as usize);
    let sp = src.add(r as usize * lds as usize + 16 * b as usize);
    let mut f = [0.0f32; 16];
    kcommon::unroll!(c in 4 => {
        let v = ldg_nc_v4(sp.add(c * 4) as *const u32);
        kcommon::unroll!(j in 4 => {
            f[c * 4 + j] = bf16::round(f32::from_bits(v[j]));
        });
    });
    let (w0, w1, sb) = quant16_packed(&f, g);
    let cp = codes.add(p as usize * (k / 2) as usize + 8 * b as usize) as *mut u32;
    *cp = w0;
    *cp.add(1) = w1;
    *sf.add(p as usize * (k / 16) as usize + b as usize) = sb as u8;
}

/// q4f_moe_pq with gather for x, one block a row: the row's K values are read once and quantized for each of its
/// TOPK items (item i = r TOPK + s at sorted position pos[i], scale 1 / insc[esort[pos[i]]]); same codes and scales.
/// grid = rows, block = K / 16.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_pqr(codes: *mut u8, sf: *mut u8, src: *const f32, lds: u32, pos: *const u32,
    esort: *const u32, insc: *const f32, k: u32) {
    let r = bid_x();
    let b = tid_x();
    let sp = src.add(r as usize * lds as usize + 16 * b as usize);
    let mut f = [0.0f32; 16];
    kcommon::unroll!(c in 4 => {
        let v = ldg_nc_v4(sp.add(c * 4) as *const u32);
        kcommon::unroll!(j in 4 => {
            f[c * 4 + j] = bf16::round(f32::from_bits(v[j]));
        });
    });
    let mut s = 0u32;
    while s < TOPK {
        let p = *pos.add((r * TOPK + s) as usize);
        let e = *esort.add(p as usize);
        if e < E {
            let g = 1.0 / *insc.add(e as usize);
            let (w0, w1, sb) = quant16_packed(&f, g);
            let cp = codes.add(p as usize * (k / 2) as usize + 8 * b as usize) as *mut u32;
            *cp = w0;
            *cp.add(1) = w1;
            *sf.add(p as usize * (k / 16) as usize + b as usize) = sb as u8;
        }
        s += 1;
    }
}

/// Gate | up + act for prompt items. grid = (max_tiles, 512 / 64), block = 128 (4 warps: 2 x 32 items, 2 x 32 j;
/// each warp multiplies its 32 items against gate columns j.. and up columns 512 + j..).
/// xc [P][1024], xs [P][128] from q4f_moe_pq; a [P][512] f32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_pgu(a: *mut f32, xc: *const u8, xs: *const u8, tiles: *const u32,
    ntiles: *const u32, gu_c: *const u8, gu_s: *const u8, gs_gu: *const f32, in_gu: *const f32) {
    let tile = bid_x();
    if tile >= *ntiles {
        return;
    }
    let e = *tiles.add(3 * tile as usize) as usize;
    let p0 = *tiles.add(3 * tile as usize + 1);
    let cnt = *tiles.add(3 * tile as usize + 2);
    let wid = warp_id();
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let (wm, wn) = (wid / 2, wid % 2);
    let j0 = bid_y() * 64 + wn * 32;
    // A rows (items) of this lane: mt tile rows g, g + 8; the scale row g + 8 (l & 1)
    let mut ap = [[core::ptr::null::<u8>(); 2]; 2];
    let mut sp = [core::ptr::null::<u8>(); 2];
    let mut av = [[false; 2]; 2];
    let mut sv = [false; 2];
    kcommon::unroll!(mt in 2 => {
        kcommon::unroll!(h in 2 => {
            let i = wm * 32 + mt as u32 * 16 + g + 8 * h as u32;
            av[mt][h] = i < cnt;
            ap[mt][h] = xc.add((p0 + if i < cnt { i } else { 0 }) as usize * 1024 + 4 * t as usize);
        });
        let i = wm * 32 + mt as u32 * 16 + g + 8 * (l & 1);
        sv[mt] = i < cnt;
        sp[mt] = xs.add((p0 + if i < cnt { i } else { 0 }) as usize * 128);
    });
    // B columns: n8 tile nt < 4 = gate j0 + 8 nt + g, nt >= 4 = up 512 + j0 + 8 (nt - 4) + g
    let we = gu_c.add(e * 1024 * 1024);
    let se = gu_s.add(e * 1024 * 128);
    let mut bp = [core::ptr::null::<u8>(); 8];
    let mut bs = [core::ptr::null::<u8>(); 8];
    kcommon::unroll!(nt in 8 => {
        let col = if nt < 4 { j0 + 8 * nt as u32 + g } else { 512 + j0 + 8 * (nt as u32 - 4) + g };
        bp[nt] = we.add(col as usize * 1024 + 4 * t as usize);
        bs[nt] = se.add(col as usize * 128);
    });
    let mut d = [[[0.0f32; 4]; 8]; 2];
    let mut ks = 0u32;
    while ks < 32 {
        let kb = ks as usize * 32;
        let mut af = [[0u32; 4]; 2];
        let mut sfa = [0u32; 2];
        kcommon::unroll!(mt in 2 => {
            if av[mt][0] {
                af[mt][0] = ldu(ap[mt][0].add(kb));
                af[mt][2] = ldu(ap[mt][0].add(kb + 16));
            }
            if av[mt][1] {
                af[mt][1] = ldu(ap[mt][1].add(kb));
                af[mt][3] = ldu(ap[mt][1].add(kb + 16));
            }
            sfa[mt] = if sv[mt] { ldu(sp[mt].add(ks as usize * 4)) } else { 0 };
        });
        kcommon::unroll!(nt in 8 => {
            let bf = [ldu(bp[nt].add(kb)), ldu(bp[nt].add(kb + 16))];
            let sfb = ldu(bs[nt].add(ks as usize * 4));
            kcommon::unroll!(mt in 2 => {
                let mut tt = [0.0f32; 4];
                mma_nvfp4(&mut tt, af[mt], bf, sfa[mt], sfb);
                kcommon::unroll!(c in 4 => {
                    d[mt][nt][c] += tt[c];
                });
            });
        });
        ks += 1;
    }
    let ig = *in_gu.add(e);
    let (ag, au) = (ig * *gs_gu.add(2 * e), ig * *gs_gu.add(2 * e + 1));
    kcommon::unroll!(mt in 2 => {
        kcommon::unroll!(nt in 4 => {
            kcommon::unroll!(c in 4 => {
                let i = wm * 32 + mt as u32 * 16 + g + 8 * (c as u32 / 2);
                if i < cnt {
                    let j = j0 + 8 * nt as u32 + 2 * t + (c as u32 & 1);
                    let hg = d[mt][nt][c] * ag;
                    let hu = d[mt][nt + 4][c] * au;
                    let (hg, hu) = (kcommon::bf16::round(hg), kcommon::bf16::round(hu));
                    *a.add((p0 + i) as usize * 512 + j as usize) = hg / (1.0 + exp(-hg)) * hu;
                }
            });
        });
    });
}

/// Down for prompt items: y[p][c] = (a_q . W_dn[e][c]) * (in_dn gs_dn). grid = (max_tiles, 2048 / 128),
/// block = 128 (4 warps: 2 x 32 items, 2 x 64 columns). ac [P][256], as_ [P][32].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_pdn(y: *mut f32, ac: *const u8, as_: *const u8, tiles: *const u32,
    ntiles: *const u32, dn_c: *const u8, dn_s: *const u8, gs_dn: *const f32, in_dn: *const f32) {
    let tile = bid_x();
    if tile >= *ntiles {
        return;
    }
    let e = *tiles.add(3 * tile as usize) as usize;
    let p0 = *tiles.add(3 * tile as usize + 1);
    let cnt = *tiles.add(3 * tile as usize + 2);
    let wid = warp_id();
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let (wm, wn) = (wid / 2, wid % 2);
    let c0 = bid_y() * 128 + wn * 64;
    let mut ap = [[core::ptr::null::<u8>(); 2]; 2];
    let mut sp = [core::ptr::null::<u8>(); 2];
    let mut av = [[false; 2]; 2];
    let mut sv = [false; 2];
    kcommon::unroll!(mt in 2 => {
        kcommon::unroll!(h in 2 => {
            let i = wm * 32 + mt as u32 * 16 + g + 8 * h as u32;
            av[mt][h] = i < cnt;
            ap[mt][h] = ac.add((p0 + if i < cnt { i } else { 0 }) as usize * 256 + 4 * t as usize);
        });
        let i = wm * 32 + mt as u32 * 16 + g + 8 * (l & 1);
        sv[mt] = i < cnt;
        sp[mt] = as_.add((p0 + if i < cnt { i } else { 0 }) as usize * 32);
    });
    let we = dn_c.add(e * 2048 * 256);
    let se = dn_s.add(e * 2048 * 32);
    let mut bp = [core::ptr::null::<u8>(); 8];
    let mut bs = [core::ptr::null::<u8>(); 8];
    kcommon::unroll!(nt in 8 => {
        let col = c0 + 8 * nt as u32 + g;
        bp[nt] = we.add(col as usize * 256 + 4 * t as usize);
        bs[nt] = se.add(col as usize * 32);
    });
    let mut d = [[[0.0f32; 4]; 8]; 2];
    let mut ks = 0usize;
    while ks < 8 {
        let kb = ks * 32;
        let mut af = [[0u32; 4]; 2];
        let mut sfa = [0u32; 2];
        kcommon::unroll!(mt in 2 => {
            if av[mt][0] {
                af[mt][0] = ldu(ap[mt][0].add(kb));
                af[mt][2] = ldu(ap[mt][0].add(kb + 16));
            }
            if av[mt][1] {
                af[mt][1] = ldu(ap[mt][1].add(kb));
                af[mt][3] = ldu(ap[mt][1].add(kb + 16));
            }
            sfa[mt] = if sv[mt] { ldu(sp[mt].add(ks * 4)) } else { 0 };
        });
        kcommon::unroll!(nt in 8 => {
            let bf = [ldu(bp[nt].add(kb)), ldu(bp[nt].add(kb + 16))];
            let sfb = ldu(bs[nt].add(ks * 4));
            kcommon::unroll!(mt in 2 => {
                let mut tt = [0.0f32; 4];
                mma_nvfp4(&mut tt, af[mt], bf, sfa[mt], sfb);
                kcommon::unroll!(c in 4 => {
                    d[mt][nt][c] += tt[c];
                });
            });
        });
        ks += 1;
    }
    let al = *in_dn.add(e) * *gs_dn.add(e);
    kcommon::unroll!(mt in 2 => {
        kcommon::unroll!(nt in 8 => {
            kcommon::unroll!(c in 4 => {
                let i = wm * 32 + mt as u32 * 16 + g + 8 * (c as u32 / 2);
                if i < cnt {
                    let col = c0 + 8 * nt as u32 + 2 * t + (c as u32 & 1);
                    *y.add((p0 + i) as usize * 2048 + col as usize) = d[mt][nt][c] * al;
                }
            });
        });
    });
}

// ---- smem-staged grouped GEMMs (128 items x 128 columns a CTA) -------------------------------------------------
//
// The same products and the same summation as q4f_moe_pgu / q4f_moe_pdn (each k64 mma from a zero accumulator,
// joined to the running sum with one f32 add, k in order), so the outputs are bit-identical to theirs; what changes
// is the data flow: 64-byte k-tiles of codes (XOR-swizzled, ldmatrix fragments, k-fp4's layout) and 8-byte rows
// of scales through a 4-deep cp.async ring, 8 warps (2 along items x 4 along columns, warp tile 64 x 32).

pub const GBM: u32 = 128;
const GBKB: u32 = 64;
const G_CODE: u32 = 128 * GBKB; // 8 KB
const G_SF: u32 = 128 * 8; // 1 KB
const G_STAGE: u32 = 2 * G_CODE + 2 * G_SF; // 18 KB
const G_STAGES: u32 = 4;
/// Dynamic smem of q4f_moe_ggu / q4f_moe_gdn.
pub const G_SMEM: u32 = G_STAGES * G_STAGE; // 72 KB

#[inline(always)]
fn gswz(r: u32, c: u32) -> u32 {
    r * 64 + ((c ^ ((r >> 1) & 3)) << 4)
}

#[inline(always)]
unsafe fn cp_async_8(dst: u32, src: *const u8) {
    asm!("cp.async.ca.shared.global [{d}], [{s}], 8;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

/// One k-tile: A rows p0 + r (r < cnt, else zero) and B rows brow(r) of the expert; scales 8 B a row.
#[inline(always)]
unsafe fn g_load(st: Shared<u8>, xc: *const u8, xs: *const u8, p0: u32, cnt: u32, wc: *const u8, ws: *const u8,
    brow: [u32; 2], ldb: u32, nsc: u32, kt: u32) {
    let _ = ws;
    let t = tid_x();
    kcommon::unroll!(j in 2 => {
        let i = t + j as u32 * 256;
        let r = i >> 2;
        let c = i & 3;
        let d = st.byte_add(gswz(r, c)).addr();
        if r < cnt {
            cp_async_16(d, xc.add((p0 + r) as usize * ldb as usize + (kt * GBKB + c * 16) as usize));
        } else {
            cp_async_16_zfill(d, xc, 0);
        }
        // B row of this chunk: brow[j] is the row for r = (t >> 2) + 64 j
        cp_async_16(st.byte_add(G_CODE + gswz(r, c)).addr(), wc.add(brow[j] as usize * ldb as usize + (kt * GBKB + c * 16) as usize));
    });
    // A scales (rows >= cnt are never stored: their garbage only reaches their own discarded rows)
    if t < 128 && t < cnt {
        cp_async_8(st.byte_add(2 * G_CODE + t * 8).addr(), xs.add((p0 + t) as usize * nsc as usize + (kt * 8) as usize));
    }
}

/// Shared body. GU: K = 2048 (1024 B rows, 128 scales), B rows (CTA column block y): smem rows 0..63 = gate rows
/// 64 y + r, 64..127 = up rows 512 + 64 y + r; epilogue act -> a [P][512]. DN: K = 512 (256 B, 32 scales), B rows
/// 128 y + r; epilogue y [P][2048].
#[inline(always)]
unsafe fn ggemm<const GU: bool, const MT: u32>(out: *mut f32, xc: *const u8, xs: *const u8, tiles: *const u32, ntiles: *const u32,
    wc_all: *const u8, ws_all: *const u8, gs: *const f32, insc: *const f32, ob: u32) {
    // grid = (column blocks, tiles): a tile's column CTAs run side by side, so its A rows come from L2 once
    let tile = bid_y();
    if tile >= *ntiles {
        return;
    }
    let smem: Shared<u8> = kcommon::smem::dyn_base();
    let e = *tiles.add(3 * tile as usize) as usize;
    let p0 = *tiles.add(3 * tile as usize + 1);
    let cnt = *tiles.add(3 * tile as usize + 2);
    let (ldb, nsc, nrows) = if GU { (1024u32, 128u32, 1024usize) } else { (256u32, 32u32, 2048usize) };
    let wc = wc_all.add(e * nrows * ldb as usize);
    let ws = ws_all.add(e * nrows * nsc as usize);
    let y = bid_x();
    let brow_of = |r: u32| -> u32 {
        if GU { if r < 64 { 64 * y + r } else { 512 + 64 * y + r - 64 } } else { 128 * y + r }
    };
    let t = tid_x();
    let brow = [brow_of(t >> 2), brow_of((t >> 2) + 64)];
    let bsrow = if t >= 128 { brow_of(t - 128) } else { 0 };
    let ktiles = ldb / GBKB;
    let load = |s: u32, kt: u32| {
        let st = smem.byte_add(s * G_STAGE);
        g_load(st, xc, xs, p0, cnt, wc, ws, brow, ldb, nsc, kt);
        if t >= 128 {
            cp_async_8(st.byte_add(2 * G_CODE + G_SF + (t - 128) * 8).addr(), ws.add(bsrow as usize * nsc as usize + (kt * 8) as usize));
        }
    };
    let mut s = 0;
    while s < G_STAGES - 1 {
        if s < ktiles {
            load(s, s);
        }
        cp_async_commit();
        s += 1;
    }
    let wid = warp_id();
    let l = lane();
    let wm = wid >> 2;
    let wn = wid & 3;
    let g = l >> 2;
    // MT m16 tiles a warp along items: tiles of 32 MT items (MT = 4: 128, MT = 2: 64)
    let sfa_off = 2 * G_CODE + (wm * 16 * MT + g + 8 * (l & 1)) * 8;
    // n8 tile j of this warp: smem B row base
    let nbase = |j: u32| -> u32 { if GU { (j >> 1) * 64 + wn * 16 + (j & 1) * 8 } else { wn * 32 + j * 8 } };
    let mut acc = [[[0.0f32; 4]; 4]; 4];
    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<{ G_STAGES - 2 }>();
        sync_threads();
        let pf = kt + G_STAGES - 1;
        if pf < ktiles {
            load(pf % G_STAGES, pf);
        }
        cp_async_commit();
        let st = smem.byte_add((kt % G_STAGES) * G_STAGE);
        let sb = st.byte_add(G_CODE);
        kcommon::unroll!(ks in 2 => {
            let kc2 = ks as u32 * 2;
            let mut af = [[0u32; 4]; 4];
            let mut sfa = [0u32; 4];
            kcommon::unroll!(mt in 4 => {
                if (mt as u32) < MT {
                    let r = wm * 16 * MT + mt as u32 * 16 + (l & 15);
                    af[mt] = ldmatrix_x4(st.byte_add(gswz(r, kc2 + (l >> 4))).addr());
                    sfa[mt] = st.byte_add(sfa_off + mt as u32 * 16 * 8 + ks as u32 * 4).cast::<u32>().ld();
                }
            });
            let mut bf = [[0u32; 2]; 4];
            let mut sfb = [0u32; 4];
            kcommon::unroll!(p in 2 => {
                let r = nbase(2 * p as u32 + (l >> 4)) + (l & 7);
                let v = ldmatrix_x4(sb.byte_add(gswz(r, kc2 + ((l >> 3) & 1))).addr());
                bf[2 * p] = [v[0], v[1]];
                bf[2 * p + 1] = [v[2], v[3]];
            });
            kcommon::unroll!(j in 4 => {
                sfb[j] = st.byte_add(2 * G_CODE + G_SF + (nbase(j as u32) + g) * 8 + ks as u32 * 4).cast::<u32>().ld();
            });
            kcommon::unroll!(mt in 4 => {
                kcommon::unroll!(j in 4 => {
                    if (mt as u32) < MT {
                        let mut tt = [0.0f32; 4];
                        mma_nvfp4(&mut tt, af[mt], bf[j], sfa[mt], sfb[j]);
                        kcommon::unroll!(c in 4 => {
                            acc[mt][j][c] += tt[c];
                        });
                    }
                });
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    let tq = l & 3;
    if GU {
        let ig = *insc.add(e);
        let (ag, au) = (ig * *gs.add(2 * e), ig * *gs.add(2 * e + 1));
        kcommon::unroll!(mt in 4 => {
            kcommon::unroll!(j in 2 => {
                kcommon::unroll!(c in 4 => {
                    let i = wm * 16 * MT + mt as u32 * 16 + g + 8 * (c as u32 / 2);
                    if (mt as u32) < MT && i < cnt {
                        let col = 64 * y + wn * 16 + 8 * j as u32 + 2 * tq + (c as u32 & 1);
                        let hg = acc[mt][j][c] * ag;
                        let hu = acc[mt][j + 2][c] * au;
                        let (hg, hu) = (kcommon::bf16::round(hg), kcommon::bf16::round(hu));
                        *out.add((p0 + i) as usize * 512 + col as usize) = hg / (1.0 + exp(-hg)) * hu;
                    }
                });
            });
        });
    } else {
        let al = *insc.add(e) * *gs.add(e);
        kcommon::unroll!(mt in 4 => {
            kcommon::unroll!(j in 4 => {
                kcommon::unroll!(c in 4 => {
                    let i = wm * 16 * MT + mt as u32 * 16 + g + 8 * (c as u32 / 2);
                    if (mt as u32) < MT && i < cnt {
                        let col = 128 * y + wn * 32 + 8 * j as u32 + 2 * tq + (c as u32 & 1);
                        let o = (p0 + i) as usize * 2048 + col as usize;
                        if ob != 0 {
                            // bf16 y (the combine rounds y to bf16 at the reference points anyway)
                            *(out as *mut u16).add(o) = kcommon::bf16::from_f32(acc[mt][j][c] * al);
                        } else {
                            *out.add(o) = acc[mt][j][c] * al;
                        }
                    }
                });
            });
        });
    }
}

/// Gate | up + act over tiles of GBM items (q4f_moe_sort with tile = 128): a [P][512]. grid = (8, max_tiles),
/// block 256, dynamic smem G_SMEM. Bit-identical to q4f_moe_pgu.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_ggu(a: *mut f32, xc: *const u8, xs: *const u8, tiles: *const u32,
    ntiles: *const u32, gu_c: *const u8, gu_s: *const u8, gs_gu: *const f32, in_gu: *const f32) {
    ggemm::<true, 4>(a, xc, xs, tiles, ntiles, gu_c, gu_s, gs_gu, in_gu, 0);
}

/// Down over tiles of GBM items: y [P][2048] (ob: stored as bf16 u16). grid = (16, max_tiles), block 256, dynamic smem G_SMEM.
/// Bit-identical to q4f_moe_pdn.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_gdn(y: *mut f32, ac: *const u8, as_: *const u8, tiles: *const u32,
    ntiles: *const u32, dn_c: *const u8, dn_s: *const u8, gs_dn: *const f32, in_dn: *const f32, ob: u32) {
    ggemm::<false, 4>(y, ac, as_, tiles, ntiles, dn_c, dn_s, gs_dn, in_dn, ob);
}

/// q4f_moe_ggu over tiles of 64 items (q4f_moe_sort with tile = 64; same bits).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_ggu64(a: *mut f32, xc: *const u8, xs: *const u8, tiles: *const u32,
    ntiles: *const u32, gu_c: *const u8, gu_s: *const u8, gs_gu: *const f32, in_gu: *const f32) {
    ggemm::<true, 2>(a, xc, xs, tiles, ntiles, gu_c, gu_s, gs_gu, in_gu, 0);
}

/// q4f_moe_gdn over tiles of 64 items (same bits).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_gdn64(y: *mut f32, ac: *const u8, as_: *const u8, tiles: *const u32,
    ntiles: *const u32, dn_c: *const u8, dn_s: *const u8, gs_dn: *const f32, in_dn: *const f32, ob: u32) {
    ggemm::<false, 2>(y, ac, as_, tiles, ntiles, dn_c, dn_s, gs_dn, in_dn, ob);
}
