//! Hyper-connection mix (Qwen4MoeTextGatedResidual), f32 activations, the formulas of fe-q4's slow path:
//!   q4f_rmsnorm  hc_norm per (row, stream) group of 2048 (weight with the +1 folded at load)   == q4_rmsnorm
//!   q4f_gemv     mode 2 over [down 256 | inject 4], scale 1/4: silu on down, raw inject        == q4_gemv_h + q4_silu
//!   q4f_upmix    up 256 -> 8192, then mixed[r][i] = (sum_s xn[r][s][i] * sigmoid(g[r][s][i])) / 4
//!                                                                                           == q4_gemv_h + q4_hc_mix
use crate::gemv::{ld8f, MAXR};
use kcommon::math::{exp, fma};
use kcommon::smem::Shared;
use kcommon::*;

/// y[g][i] = x[g][i] * inv * w[(g % ngw) d + i], inv = 1 / sqrt(sum / d + eps) (thread-strided sum, block_sum).
/// Groups of d contiguous floats; grid = groups, block 256. Bit-identical to fe-q4's q4_rmsnorm.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_rmsnorm(y: *mut f32, x: *const f32, w: *const f32, d: u32, ngw: u32, eps: f32, rb: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let red: Shared<f32> = static_shared!(q4f_rn_red, f32, 128);
    let g = bid_x() as usize;
    let xr = x.add(g * d as usize);
    let yr = y.add(g * d as usize);
    let mut ss = 0.0f32;
    let xh = (x as *const u16).add(g * d as usize);
    let xb = rb & 2 != 0;
    let mut i = tid_x();
    while i < d {
        let v = if xb { bf16::to_f32(*xh.add(i as usize)) } else { *xr.add(i as usize) };
        ss += v * v;
        i += bdim_x();
    }
    let tot = warp::block_sum(ss, red);
    let inv = 1.0 / math::sqrt(tot / d as f32 + eps);
    let wo = (g % ngw.max(1) as usize) * d as usize;
    let mut i = tid_x();
    while i < d {
        let wv = if w.is_null() { 1.0 } else { *w.add(wo + i as usize) };
        let xv = if xb { bf16::to_f32(*xh.add(i as usize)) } else { *xr.add(i as usize) };
        let v = xv * inv * wv;
        *yr.add(i as usize) = if rb & 1 != 0 { bf16::round(v) } else { v };
        i += bdim_x();
    }
}

/// Reduce 32 per-lane partials of 32 dot products at once (recursive halving): lane l ends with the total of
/// dot l. The pairs added at each step are the butterfly's (xor 16, 8, 4, 2, 1), so every total is bit-identical
/// to warp::sum of that dot; 31 shuffles instead of 160.
#[inline(always)]
pub fn reduce32(v: &mut [f32; 32]) -> f32 {
    let l = lane();
    kcommon::unroll!(j in 16 => {
        let hi = l & 16 != 0;
        let send = if hi { v[j] } else { v[j + 16] };
        let keep = if hi { v[j + 16] } else { v[j] };
        v[j] = keep + warp::shfl_xor(send, 16);
    });
    kcommon::unroll!(j in 8 => {
        let hi = l & 8 != 0;
        let send = if hi { v[j] } else { v[j + 8] };
        let keep = if hi { v[j + 8] } else { v[j] };
        v[j] = keep + warp::shfl_xor(send, 8);
    });
    kcommon::unroll!(j in 4 => {
        let hi = l & 4 != 0;
        let send = if hi { v[j] } else { v[j + 4] };
        let keep = if hi { v[j + 4] } else { v[j] };
        v[j] = keep + warp::shfl_xor(send, 4);
    });
    kcommon::unroll!(j in 2 => {
        let hi = l & 2 != 0;
        let send = if hi { v[j] } else { v[j + 2] };
        let keep = if hi { v[j + 2] } else { v[j] };
        v[j] = keep + warp::shfl_xor(send, 2);
    });
    let hi = l & 1 != 0;
    let send = if hi { v[0] } else { v[1] };
    let keep = if hi { v[1] } else { v[0] };
    keep + warp::shfl_xor(send, 1)
}

/// mixed[r][i] for i = this warp's column, from lo [rows][ldl] (the silu'd lowrank, 256 used), wup [4 d][256] bf16,
/// xn [rows][4][d]: g_s = lo[r] . wup[s d + i] (lane l: elements 8l..8l+8, one fma chain, the butterfly — the slow
/// GEMV's order for K = 256), acc += xn[r][s][i] * (1 / (1 + exp(-g_s))) for s = 0..4, mixed = acc / 4.
/// grid = (d / 8, ceil(rows / 8)), block = 256 (8 rows a block row: 4 streams x 8 rows = 32 dots a warp).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_upmix(mixed: *mut f32, ldm: u32, lo: *const f32, ldl: u32, wup: *const u16,
    xn: *const f32, d: u32, rows: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let i = bid_x() * 8 + warp_id();
    let l = lane();
    let r0 = bid_y() * 8;
    let m = if rows - r0 < 8 { rows - r0 } else { 8 };
    let mut w = [[0.0f32; 8]; 4];
    kcommon::unroll!(s in 4 => {
        w[s] = bf16::unpack8(ldg_stream_v4(wup.add((s * d as usize + i as usize) * 256 + l as usize * 8) as *const u32));
    });
    let mut v = [0.0f32; 32];
    kcommon::unroll!(r in 8 => {
        if (r as u32) < m {
            let xv = ld8f(lo.add((r0 as usize + r) * ldl as usize + l as usize * 8));
            kcommon::unroll!(s in 4 => {
                let mut a = 0.0f32;
                kcommon::unroll!(j in 8 => {
                    a = fma(w[s][j], xv[j], a);
                });
                v[r * 4 + s] = a;
            });
        }
    });
    let g = reduce32(&mut v);
    // lane l holds dot l = (row l / 4, stream l % 4); gather the 4 streams of row l / 4 onto lane (l / 4) * 4
    let rr = l / 4;
    let mut acc = 0.0f32;
    kcommon::unroll!(s in 4 => {
        let gs = warp::shfl_idx(g, rr * 4 + s as u32);
        let xv = if rr < m { *xn.add(((r0 + rr) as usize * 4 + s) * d as usize + i as usize) } else { 0.0 };
        if fl != 0 {
            // the reference's bf16 points: gate, sigmoid, product, the mean
            let mg = bf16::round(1.0 / (1.0 + exp(-bf16::round(gs))));
            acc += bf16::round(mg * xv);
        } else {
            acc += xv * (1.0 / (1.0 + exp(-gs)));
        }
    });
    if l % 4 == 0 && rr < m {
        let u = acc / 4.0;
        *mixed.add((r0 + rr) as usize * ldm as usize + i as usize) = if fl != 0 { bf16::round(u) } else { u };
    }
}

/// Prompt-row mix: mixed[r][i] = (sum_s xn[r][s][i] * (1 / (1 + exp(-up[r][s d + i])))) / 4, with up = the
/// prompt GEMM of lo against wup (the decode q4f_upmix's formula after its dot). grid = (ceil(d / 256), rows).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_hc_pmix(mixed: *mut f32, ldm: u32, up: *const f32, xn: *const f32, d: u32, fl: u32) {
    let i = bid_x() * 256 + tid_x();
    let r = bid_y();
    if i >= d {
        return;
    }
    let mut acc = 0.0f32;
    kcommon::unroll!(s in 4 => {
        let o = (r * 4 + s as u32) as usize * d as usize + i as usize;
        if fl != 0 {
            let mg = bf16::round(1.0 / (1.0 + kcommon::math::exp(-bf16::round(*up.add(o)))));
            acc += bf16::round(mg * *xn.add(o));
        } else {
            acc += *xn.add(o) * (1.0 / (1.0 + kcommon::math::exp(-*up.add(o))));
        }
    });
    let u = acc / 4.0;
    *mixed.add(r as usize * ldm as usize + i as usize) = if fl != 0 { bf16::round(u) } else { u };
}

#[inline(always)]
unsafe fn ld_cg(p: *const f32) -> f32 {
    let v: u32;
    core::arch::asm!("ld.global.cg.u32 {v}, [{p}];", v = out(reg32) v, p = in(reg64) p, options(readonly, nostack));
    f32::from_bits(v)
}

/// Decode hc mix front in one launch: q4f_rmsnorm (hc_norm per (row, stream) group) + q4f_gemv with ks = 8 over
/// [down 256 | inject ninj] (epilogue `mode` 2 or 4, `scale`) + the inject copy to `inj` [rows][ldinj] (nullable).
/// The same bits as those three launches:
///   - block (p = bid_x % 8, grp = bid_x / 8, bid_y = 16-row group) owns K part p = [1024 p, 1024 p + 1024) of the
///     8192 normed inputs (stream p / 2) and columns [grp cb, grp cb + cb);
///   - inv of (row, stream p / 2): warp w takes rows w, w + 8 and replays q4f_rmsnorm's 256-thread order (lane l
///     sums thread 32 w' + l's 8 strided squares for w' = 0..8, warp::sum each, then block_sum's second stage);
///   - its K part normed into shared memory (bf16 when rb & 1: the values are bf16 then), grp 0 also stores it to `xn`
///     (q4f_upmix reads it);
///   - warp w takes columns grp cb + w, + 8, ...: lane l sums chunks l, l + 32, l + 64, l + 96 of the part (fma chain
///     over 8 elements from 0, then acc += s), warp::sum: q4f_gemv's warp p partial; to `part`;
///   - the block that finishes the column group last (counter `cnt`, back to 0 after) adds the 8 partials in part
///     order (q4f_gemv's red order) and runs the same epilogue.
/// grid = (8 ceil(N / cb), ceil(rows / rpb)), block 256, dynamic smem min(rows, rpb) * 1024 * (2 if rb & 1 else 4),
/// rpb <= 16 rows a block (a row's bits do not depend on it). part: [ceil(rows / rpb)][N][8][16] f32;
/// cnt: [ceil(rows / rpb)][ceil(N / cb)] u32, zero.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_hc_front(lo: *mut f32, ldlo: u32, inj: *mut f32, ldinj: u32, xn: *mut f32,
    res: *const f32, norm: *const f32, down: *const u16, inject: *const u16, ninj: u32, rows: u32, eps: f32, rb: u32,
    mode: u32, scale: f32, cb: u32, part: *mut f32, cnt: *mut u32, rpb: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    if rb & 1 != 0 {
        hc_front::<true, false, false>(lo, ldlo, inj, ldinj, xn, res, norm, down, inject, ninj, rows, eps, rb, mode, scale, cb, part, cnt, rpb);
    } else {
        hc_front::<false, false, false>(lo, ldlo, inj, ldinj, xn, res, norm, down, inject, ninj, rows, eps, rb, mode, scale, cb, part, cnt, rpb);
    }
}

/// q4f_hc_front for PDL launches with the first column's weights read before the wait (Q4_PDL_HC): same bits.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_hc_front_e(lo: *mut f32, ldlo: u32, inj: *mut f32, ldinj: u32, xn: *mut f32,
    res: *const f32, norm: *const f32, down: *const u16, inject: *const u16, ninj: u32, rows: u32, eps: f32, rb: u32,
    mode: u32, scale: f32, cb: u32, part: *mut f32, cnt: *mut u32, rpb: u32) {
    if rb & 1 != 0 {
        hc_front::<true, true, false>(lo, ldlo, inj, ldinj, xn, res, norm, down, inject, ninj, rows, eps, rb, mode, scale, cb, part, cnt, rpb);
    } else {
        hc_front::<false, true, false>(lo, ldlo, inj, ldinj, xn, res, norm, down, inject, ninj, rows, eps, rb, mode, scale, cb, part, cnt, rpb);
    }
}

/// q4f_hc_front with every weight column of a warp (cb <= 24: at most 3) read at the top, before the norm, instead
/// of one column ahead (Q4F_HC_DEEP): same bits.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_hc_front_d(lo: *mut f32, ldlo: u32, inj: *mut f32, ldinj: u32, xn: *mut f32,
    res: *const f32, norm: *const f32, down: *const u16, inject: *const u16, ninj: u32, rows: u32, eps: f32, rb: u32,
    mode: u32, scale: f32, cb: u32, part: *mut f32, cnt: *mut u32, rpb: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    if rb & 1 != 0 {
        hc_front::<true, false, true>(lo, ldlo, inj, ldinj, xn, res, norm, down, inject, ninj, rows, eps, rb, mode, scale, cb, part, cnt, rpb);
    } else {
        hc_front::<false, false, true>(lo, ldlo, inj, ldinj, xn, res, norm, down, inject, ninj, rows, eps, rb, mode, scale, cb, part, cnt, rpb);
    }
}

/// q4f_hc_front_d for PDL launches: all of a warp's weight columns read before the wait (Q4F_HC_DEEP + Q4_PDL_HC).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_hc_front_de(lo: *mut f32, ldlo: u32, inj: *mut f32, ldinj: u32, xn: *mut f32,
    res: *const f32, norm: *const f32, down: *const u16, inject: *const u16, ninj: u32, rows: u32, eps: f32, rb: u32,
    mode: u32, scale: f32, cb: u32, part: *mut f32, cnt: *mut u32, rpb: u32) {
    if rb & 1 != 0 {
        hc_front::<true, true, true>(lo, ldlo, inj, ldinj, xn, res, norm, down, inject, ninj, rows, eps, rb, mode, scale, cb, part, cnt, rpb);
    } else {
        hc_front::<false, true, true>(lo, ldlo, inj, ldinj, xn, res, norm, down, inject, ninj, rows, eps, rb, mode, scale, cb, part, cnt, rpb);
    }
}

#[inline(always)]
unsafe fn hc_front<const BX: bool, const EARLY: bool, const DEEP: bool>(lo: *mut f32, ldlo: u32, inj: *mut f32, ldinj: u32, xn: *mut f32,
    res: *const f32, norm: *const f32, down: *const u16, inject: *const u16, ninj: u32, rows: u32, eps: f32, rb: u32,
    mode: u32, scale: f32, cb: u32, part: *mut f32, cnt: *mut u32, rpb: u32) {
    const D: u32 = 2048;
    const K: u32 = 8192;
    const NLR: u32 = 256;
    let invs: Shared<f32> = static_shared!(q4f_hf_inv, f32, 16 * 4);
    let last: Shared<u32> = static_shared!(q4f_hf_last, u32, 4);
    let t = tid_x();
    let l = lane();
    let wid = warp_id();
    let p = bid_x() % 8;
    let grp = bid_x() / 8;
    let ngrp = gdim_x() / 8;
    let by = bid_y();
    let r0 = by * rpb;
    let m = if rows - r0 < rpb { rows - r0 } else { rpb };
    let n = NLR + ninj;
    let s = p / 2;
    let kb = (p % 2) * 1024;
    let xb = rb & 2 != 0;
    let xh = res as *const u16;
    let c0 = grp * cb;
    let c1 = if c0 + cb < n { c0 + cb } else { n };
    let wrow = |col: u32| -> *const u32 {
        let w = if col < NLR { down.add(col as usize * K as usize) } else { inject.add((col - NLR) as usize * K as usize) };
        w.add((p * 1024) as usize) as *const u32
    };
    // the first column's weights (DEEP: all of the warp's columns, cb <= 24) in flight during the norm
    let mut nw = [[[0u32; 4]; 4]; 3];
    kcommon::unroll!(ci in 3 => {
        if (ci == 0 || DEEP) && c0 + wid + 8 * (ci as u32) < c1 {
            let w = wrow(c0 + wid + 8 * (ci as u32));
            kcommon::unroll!(j in 4 => {
                nw[ci][j] = ldg_stream_v4(w.add((l as usize + 32 * j) * 4));
            });
        }
    });
    if EARLY {
        // PDL: only the weight loads above (kcommon::pdl_wait)
        kcommon::pdl_wait();
        kcommon::pdl_trigger();
    }
    // 1. inv of (row, stream s): one warp a row, q4f_rmsnorm's sum order
    let mut r = wid;
    while r < m {
        let g = ((r0 + r) * 4 + s) as usize * D as usize;
        let mut tt = 0.0f32;
        kcommon::unroll!(w2 in 8 => {
            let mut ss = 0.0f32;
            kcommon::unroll!(j in 8 => {
                let i = (w2 * 32 + j * 256) as usize + l as usize;
                let v = if xb { bf16::to_f32(*xh.add(g + i)) } else { *res.add(g + i) };
                ss += v * v;
            });
            let ws = warp::sum(ss);
            if l == w2 as u32 {
                tt = ws;
            }
        });
        let tot = warp::sum(tt);
        if l == 0 {
            invs.set(r, 1.0 / math::sqrt(tot / D as f32 + eps));
        }
        r += 8;
    }
    sync_threads();
    // 2. the normed K part to shared memory (and to xn from column group 0)
    let xs: Shared<f32> = kcommon::smem::dyn_base();
    let xsh: Shared<u16> = xs.cast();
    let wo = (s * D) as usize;
    let mut r = 0;
    while r < m {
        let g = ((r0 + r) * 4 + s) as usize * D as usize;
        let inv = invs.at(r);
        let mut i = t;
        while i < 1024 {
            let gi = (kb + i) as usize;
            let xv = if xb { bf16::to_f32(*xh.add(g + gi)) } else { *res.add(g + gi) };
            let v = xv * inv * *norm.add(wo + gi);
            let v = if rb & 1 != 0 { bf16::round(v) } else { v };
            if BX {
                xsh.set(r * 1024 + i, (v.to_bits() >> 16) as u16);
            } else {
                xs.set(r * 1024 + i, v);
            }
            if grp == 0 {
                *xn.add((r0 + r) as usize * K as usize + (s * D) as usize + gi) = v;
            }
            i += 256;
        }
        r += 1;
    }
    sync_threads();
    // 3. warp partials of the block columns
    let xs4: Shared<[u32; 4]> = xs.cast();
    let pb = part.add(((by * n) as usize) * 8 * 16);
    let colwork = |col: u32, wv: &[[f32; 8]; 4]| {
        let mut acc = [0.0f32; 16];
        kcommon::unroll!(j in 4 => {
            let ch = l + 32 * j as u32;
            kcommon::unroll!(rr in 16 => {
                if (rr as u32) < m {
                    let xv = if BX {
                        bf16::unpack8(xs4.at((rr as u32 * 1024 + ch * 8) / 8))
                    } else {
                        let e = (rr as u32 * 1024 + ch * 8) / 4;
                        let a = xs4.at(e);
                        let b = xs4.at(e + 1);
                        [f32::from_bits(a[0]), f32::from_bits(a[1]), f32::from_bits(a[2]), f32::from_bits(a[3]),
                            f32::from_bits(b[0]), f32::from_bits(b[1]), f32::from_bits(b[2]), f32::from_bits(b[3])]
                    };
                    let mut sm = 0.0f32;
                    kcommon::unroll!(q in 8 => {
                        sm = fma(wv[j][q], xv[q], sm);
                    });
                    acc[rr] += sm;
                }
            });
        });
        kcommon::unroll!(rr in 16 => {
            if (rr as u32) < m {
                acc[rr] = warp::sum(acc[rr]);
            }
        });
        if l == 0 {
            kcommon::unroll!(rr in 16 => {
                if (rr as u32) < m {
                    *pb.add(((col * 8 + p) * 16) as usize + rr) = acc[rr];
                }
            });
        }
    };
    if DEEP {
        kcommon::unroll!(ci in 3 => {
            let col = c0 + wid + 8 * (ci as u32);
            if col < c1 {
                let mut wv = [[0.0f32; 8]; 4];
                kcommon::unroll!(j in 4 => {
                    wv[j] = bf16::unpack8(nw[ci][j]);
                });
                colwork(col, &wv);
            }
        });
    } else {
        let mut col = c0 + wid;
        while col < c1 {
            let mut wv = [[0.0f32; 8]; 4];
            kcommon::unroll!(j in 4 => {
                wv[j] = bf16::unpack8(nw[0][j]);
            });
            if col + 8 < c1 {
                let w = wrow(col + 8);
                kcommon::unroll!(j in 4 => {
                    nw[0][j] = ldg_stream_v4(w.add((l as usize + 32 * j) * 4));
                });
            }
            colwork(col, &wv);
            col += 8;
        }
    }
    // 4. the last block of the column group: partials in part order + the epilogue
    core::arch::asm!("membar.gl;", options(nostack));
    sync_threads();
    let cn = cnt.add((by * ngrp + grp) as usize);
    if t == 0 {
        let old = atomic_add_u32(cn, 1);
        last.set(0, (old == 7) as u32);
    }
    sync_threads();
    if last.at(0) == 0 {
        return;
    }
    core::arch::asm!("membar.gl;", options(nostack));
    let y = lo.add(r0 as usize * ldlo as usize);
    let mut e = t;
    while e < (c1 - c0) * m {
        let col = c0 + e / m;
        let rr = e % m;
        let src = pb.add((col * 8 * 16) as usize + rr as usize);
        let mut tt = ld_cg(src);
        kcommon::unroll!(q in [1, 2, 3, 4, 5, 6, 7] => {
            tt += ld_cg(src.add(q * 16));
        });
        let seg = (col >= NLR) as u32;
        crate::gemv::epilogue(y, ldlo, rr, col, tt, scale, mode, seg, NLR, core::ptr::null(), 0);
        if seg == 1 && !inj.is_null() {
            *inj.add((r0 + rr) as usize * ldinj as usize + (col - NLR) as usize) = *y.add(rr as usize * ldlo as usize + col as usize);
        }
        e += 256;
    }
    if t == 0 {
        core::ptr::write_volatile(cn, 0);
    }
}

/// q4f_upmix with up to 16 rows a block (two passes of 8 over the same weight registers): the same per-row
/// arithmetic, the weights read once for 16 rows. grid = (d / 8, ceil(rows / 16)), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_upmix16(mixed: *mut f32, ldm: u32, lo: *const f32, ldl: u32, wup: *const u16,
    xn: *const f32, d: u32, rows: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    upmix16_body(mixed, ldm, lo, ldl, wup, xn, d, rows, fl, false);
}

/// q4f_upmix16 for PDL launches with the weights read before the wait (Q4_PDL_HC): same bits.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_upmix16_e(mixed: *mut f32, ldm: u32, lo: *const f32, ldl: u32, wup: *const u16,
    xn: *const f32, d: u32, rows: u32, fl: u32) {
    upmix16_body(mixed, ldm, lo, ldl, wup, xn, d, rows, fl, true);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn upmix16_body(mixed: *mut f32, ldm: u32, lo: *const f32, ldl: u32, wup: *const u16, xn: *const f32, d: u32, rows: u32,
    fl: u32, early: bool) {
    let i = bid_x() * 8 + warp_id();
    let l = lane();
    let mut w = [[0.0f32; 8]; 4];
    kcommon::unroll!(s in 4 => {
        w[s] = bf16::unpack8(ldg_stream_v4(wup.add((s * d as usize + i as usize) * 256 + l as usize * 8) as *const u32));
    });
    if early {
        // PDL: only the weight loads above (kcommon::pdl_wait)
        kcommon::pdl_wait();
        kcommon::pdl_trigger();
    }
    kcommon::unroll!(h in 2 => {
        let r0 = bid_y() * 16 + h as u32 * 8;
        if r0 < rows {
            let m = if rows - r0 < 8 { rows - r0 } else { 8 };
            let mut v = [0.0f32; 32];
            kcommon::unroll!(r in 8 => {
                if (r as u32) < m {
                    let xv = ld8f(lo.add((r0 as usize + r) * ldl as usize + l as usize * 8));
                    kcommon::unroll!(s in 4 => {
                        let mut a = 0.0f32;
                        kcommon::unroll!(j in 8 => {
                            a = fma(w[s][j], xv[j], a);
                        });
                        v[r * 4 + s] = a;
                    });
                }
            });
            let g = reduce32(&mut v);
            let rr = l / 4;
            let mut acc = 0.0f32;
            kcommon::unroll!(s in 4 => {
                let gs = warp::shfl_idx(g, rr * 4 + s as u32);
                let xv = if rr < m { *xn.add(((r0 + rr) as usize * 4 + s) * d as usize + i as usize) } else { 0.0 };
                if fl != 0 {
                    let mg = bf16::round(1.0 / (1.0 + exp(-bf16::round(gs))));
                    acc += bf16::round(mg * xv);
                } else {
                    acc += xv * (1.0 / (1.0 + exp(-gs)));
                }
            });
            if l % 4 == 0 && rr < m {
                let u = acc / 4.0;
                *mixed.add((r0 + rr) as usize * ldm as usize + i as usize) = if fl != 0 { bf16::round(u) } else { u };
            }
        }
    });
}
