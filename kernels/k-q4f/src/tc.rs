//! Tensor-core GEMV for 1..16 rows a block row (bf16 weights, f32 activations, f32 out): the decode / verify path
//! that stays at weight bandwidth with 16 rows, where the FMA form (gemv.rs) re-reads x 32 bytes per weight word.
//!
//! D[col][row] = W[col][:] . x[row][:] as mma.m16n8k16 (A = 16 weight rows, B = 8 x rows). x is split exactly into
//! three bf16 parts (hi = bf16(x), mid = bf16(x - hi), lo = x - hi - mid), each multiplied by the bf16 weights
//! (exact products) and accumulated in f32 by the tensor core: the error is the f32 accumulation's, not bf16's.
//! The K permutation inside an mma is free: lane (g, t) loads 16 consecutive k of rows g and g+8 (64 contiguous
//! bytes per row quad) and of its x row, and the fragment slots map onto them (A a0/a2 = words 2q/2q+1 of row g,
//! a1/a3 of row g+8; B b0/b1 = words 2q/2q+1 of the x row), so no shuffles are needed.
//!
//! Each output element depends only on its own weight row and x row (the tensor core computes every D element
//! from its own A row and B column), and the same mma sequence runs for every row count: rows are independent.
//! `ks` warps split K (fixed order sum), as in gemv.rs; the epilogues are gemv.rs's.
use crate::gemv::{epilogue, ld8f, seg_of};
use kcommon::mma::{cp_async_16, cp_async_16_zfill, cp_async_commit, cp_async_wait, cp_async_wait_all, mma_bf16_16816};
use kcommon::smem::Shared;
use kcommon::*;

#[inline(always)]
fn split3(a: f32, b: f32) -> (u32, u32, u32) {
    let hi = bf16::pack2(a, b);
    let (ra, rb) = (a - bf16::lo(hi), b - bf16::hi(hi));
    let mid = bf16::pack2(ra, rb);
    let lo = bf16::pack2(ra - bf16::lo(mid), rb - bf16::hi(mid));
    (hi, mid, lo)
}

/// grid = (ceil(N / (16 * 8 / ks)), ceil(rows / 16)), block = 256. K % (64 ks) == 0, ldx % 4 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_tc(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    gemv_tc_body(y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi, bid_x(), bid_y());
}

/// q4f_gemv_tc's block (bx, by): every thread returns (no early exit), so a fused kernel can go on after it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemv_tc_body(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32, bx: u32, by: u32) {
    let red: Shared<f32> = static_shared!(q4f_tc_red, f32, 8 * 8 * 32 * 4);
    gemv_tc_core::<false>(red, warp_id(), 8 / ks, y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi,
        bx, by);
}

/// gemv_tc_body with x = the shared-expert act of router-logit rows: x points at lg (row stride ldx), element k of a
/// row is q4f_moe_route's sact_one(row, k, mode bit 16) (the same arithmetic as the stored sact, so the same bits).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemv_tc_body_sact(y: *mut f32, ldy: u32, lg: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, ks: u32, mode: u32, bx: u32, by: u32) {
    let red: Shared<f32> = static_shared!(q4f_tc_red, f32, 8 * 8 * 32 * 4);
    gemv_tc_core::<true>(red, warp_id(), 8 / ks, y, ldy, lg, ldx, rows, k, w0, n0, core::ptr::null(), 0, core::ptr::null(), 0,
        core::ptr::null(), 0, ks, mode, 1.0, core::ptr::null(), 0, bx, by);
}

/// q4f_gemv_tc with one 16-column group a block (block = 32 ks threads, grid = (ceil(N / 16), ceil(rows / 16))):
/// every warp runs q4f_gemv_tc's arithmetic for its columns and K part, and the ks parts are summed in the same
/// order, so the output bits are q4f_gemv_tc's; only the block geometry differs (small blocks, which the hardware
/// spreads over the SMs as they free up, instead of 8-warp blocks whose count rarely divides by 48).
macro_rules! gemv_tc_group_kernel {
    ($name:ident, $ks:expr, $red:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
            w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32,
            mode: u32, scale: f32, aux: *const f32, ldi: u32) {
            let red: Shared<f32> = static_shared!($red, f32, $ks * 8 * 32 * 4);
            gemv_tc_core::<false>(red, warp_id(), 1, y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, $ks, mode, scale, aux,
                ldi, bid_x(), bid_y());
        }
    };
}
gemv_tc_group_kernel!(q4f_gemv_tc_g1, 1, q4f_tcg1_red);
gemv_tc_group_kernel!(q4f_gemv_tc_g2, 2, q4f_tcg2_red);
gemv_tc_group_kernel!(q4f_gemv_tc_g4, 4, q4f_tcg4_red);
gemv_tc_group_kernel!(q4f_gemv_tc_g8, 8, q4f_tcg8_red);

/// The GEMV of block (bx, by) with `gpb` 16-column groups a block (warp wid: group wid / ks, K part wid % ks);
/// red: ks KB per group (warps 0 .. gpb ks).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemv_tc_core<const SA: bool>(red: Shared<f32>, wid: u32, gpb: u32, y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32,
    k: u32, w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32, bx: u32, by: u32) {
    // mode bits 8..15: 64-k weight steps to prefetch into L2 before the PDL wait (0 = none); bits 0..7 the epilogue
    let pf = (mode >> 8) & 0xff;
    let safl = (mode >> 16) & 1;
    let mode = mode & 0xff;
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let tc0 = (bx * gpb + wid / ks) * 16;
    let part = wid % ks;
    let r0 = by * 16;
    let m = if rows - r0 < 16 { rows - r0 } else { 16 };
    let two = m > 8;
    let x = x.add(r0 as usize * ldx as usize);
    let y = if mode == 6 { (y as *mut u16).add(r0 as usize * ldy as usize) as *mut f32 } else { y.add(r0 as usize * ldy as usize) };
    let aux = if mode == 3 || mode == 5 || mode == 6 { aux.add(r0 as usize * ldi as usize) } else { aux };
    let n = n0 + n1 + n2 + n3;
    let span = k / ks;
    let k0 = part * span + 16 * t;
    let (ca, cb) = (tc0 + g, tc0 + g + 8);
    let (wa_p, _, sa) = seg_of(if ca < n { ca } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
    let (wb_p, _, sb) = seg_of(if cb < n { cb } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
    let ra = seg_of(if ca < n { ca } else { 0 }, w0, n0, w1, n1, w2, n2, w3).1;
    let rb = seg_of(if cb < n { cb } else { 0 }, w0, n0, w1, n1, w2, n2, w3).1;
    let pa = wa_p.add(ra as usize * k as usize + k0 as usize) as *const u32;
    let pb = wb_p.add(rb as usize * k as usize + k0 as usize) as *const u32;
    let (va, vb) = (ca < n, cb < n);
    let x0 = x.add(g as usize * ldx as usize + k0 as usize);
    let x1 = x.add((g + 8) as usize * ldx as usize + k0 as usize);
    let (xr0, xr1) = (x.add(g as usize * ldx as usize), x.add((g + 8) as usize * ldx as usize));
    let (vx0, vx1) = (g < m, g + 8 < m);
    let mut d = [[0.0f32; 4]; 2];
    let ldw = |p: *const u32, va: bool, kk: u32| -> [u32; 8] {
        if va {
            let a = ldg_stream_v4(p.add(kk as usize / 2));
            let b = ldg_stream_v4(p.add(kk as usize / 2 + 4));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        } else {
            [0u32; 8]
        }
    };
    // software pipeline: the next 64-k step's weights are in flight while this one multiplies
    let (mut na, mut nb) = (ldw(pa, va, 0), ldw(pb, vb, 0));
    // PDL: only weight loads and prefetches above; x, aux, y after the wait (kcommon::pdl_wait)
    if t == 0 {
        let mut st = 1;
        while st <= pf && st * 64 < span {
            if va {
                kcommon::prefetch_l2(pa.add(st as usize * 32));
            }
            if vb {
                kcommon::prefetch_l2(pb.add(st as usize * 32));
            }
            st += 1;
        }
    }
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let mut kk = 0;
    while kk < span {
        let (wa, wb) = (na, nb);
        if kk + 64 < span {
            na = ldw(pa, va, kk + 64);
            nb = ldw(pb, vb, kk + 64);
        }
        kcommon::unroll!(nt in 2 => {
            if nt == 0 || two {
                let (xp, vx) = if nt == 0 { (x0, vx0) } else { (x1, vx1) };
                let mut xf = [0.0f32; 16];
                if SA {
                    if vx {
                        let xr = if nt == 0 { xr0 } else { xr1 };
                        kcommon::unroll!(j in 16 => {
                            xf[j] = crate::moe::sact_one::<false>(xr, k0 + kk + j as u32, safl);
                        });
                    }
                } else if vx {
                    let a = ld8f(xp.add(kk as usize));
                    let b = ld8f(xp.add(kk as usize + 8));
                    kcommon::unroll!(j in 8 => {
                        xf[j] = a[j];
                        xf[8 + j] = b[j];
                    });
                }
                let mut hi = [0u32; 8];
                let mut mid = [0u32; 8];
                let mut lo = [0u32; 8];
                kcommon::unroll!(j in 8 => {
                    let (h, mm, lw) = split3(xf[2 * j], xf[2 * j + 1]);
                    hi[j] = h;
                    mid[j] = mm;
                    lo[j] = lw;
                });
                // each 16-k step sums in a fresh accumulator (the tensor core's own f32 adds truncate), then
                // joins the running sum with a rounded add: accuracy close to the FMA path's
                kcommon::unroll!(q in 4 => {
                    let af = [wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1]];
                    let mut t = [0.0f32; 4];
                    mma_bf16_16816(&mut t, af, [lo[2 * q], lo[2 * q + 1]]);
                    mma_bf16_16816(&mut t, af, [mid[2 * q], mid[2 * q + 1]]);
                    mma_bf16_16816(&mut t, af, [hi[2 * q], hi[2 * q + 1]]);
                    kcommon::unroll!(c in 4 => {
                        d[nt][c] += t[c];
                    });
                });
            }
        });
        kk += 64;
    }
    // d[nt]: c0 (col g, row nt 8 + 2t), c1 (col g, row +1), c2 (col g + 8, row 2t), c3 (col g + 8, row 2t + 1)
    if ks > 1 {
        kcommon::unroll!(nt in 2 => {
            kcommon::unroll!(c in 4 => {
                red.set(((wid * 2 + nt as u32) * 4 + c as u32) * 32 + l, d[nt][c]);
            });
        });
        sync_threads();
        if part == 0 {
        kcommon::unroll!(nt in 2 => {
            kcommon::unroll!(c in 4 => {
                let mut p = 1;
                while p < ks {
                    d[nt][c] += red.at((((wid + p) * 2 + nt as u32) * 4 + c as u32) * 32 + l);
                    p += 1;
                }
            });
        });
        }
    }
    kcommon::unroll!(nt in 2 => {
        kcommon::unroll!(c in 4 => {
            let col = if c < 2 { ca } else { cb };
            let sg = if c < 2 { sa } else { sb };
            let row = nt as u32 * 8 + 2 * t + (c as u32 & 1);
            if col < n && row < m && part == 0 {
                epilogue(y, ldy, row, col, d[nt][c], scale, mode, sg, n0, aux, ldi);
            }
        });
    });
}

/// Prompt GEMM, same arithmetic as q4f_gemv_tc with ks = 1 (so a row's result is bit-identical to the decode
/// tensor-core GEMV at ks = 1, and independent of the other rows and of the chunking). Block tile 128 columns
/// (warp w: 16 columns) x 64 rows; grid = (ceil(rows / 64), ceil(N / 128)): row tiles vary fastest, so the
/// blocks resident together share their weight columns (weights come from DRAM about once, x from L2).
/// K % 64 == 0, ldx % 4 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemm_tc(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    let wid = warp_id();
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let tc0 = bid_y() * 128 + wid * 16;
    let r0 = bid_x() * 64;
    let m = if rows - r0 < 64 { rows - r0 } else { 64 };
    let x = x.add(r0 as usize * ldx as usize);
    let y = if mode == 6 { (y as *mut u16).add(r0 as usize * ldy as usize) as *mut f32 } else { y.add(r0 as usize * ldy as usize) };
    let aux = if mode == 3 || mode == 5 || mode == 6 { aux.add(r0 as usize * ldi as usize) } else { aux };
    let n = n0 + n1 + n2 + n3;
    if tc0 >= n {
        return;
    }
    let (ca, cb) = (tc0 + g, tc0 + g + 8);
    let (wa_p, ra, sa) = seg_of(if ca < n { ca } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
    let (wb_p, rb, sb) = seg_of(if cb < n { cb } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
    let pa = wa_p.add(ra as usize * k as usize + 16 * t as usize) as *const u32;
    let pb = wb_p.add(rb as usize * k as usize + 16 * t as usize) as *const u32;
    let (va, vb) = (ca < n, cb < n);
    let ldw = |p: *const u32, ok: bool, kk: u32| -> [u32; 8] {
        if ok {
            let a = ldg_stream_v4(p.add(kk as usize / 2));
            let b = ldg_stream_v4(p.add(kk as usize / 2 + 4));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        } else {
            [0u32; 8]
        }
    };
    let mut d = [[0.0f32; 4]; 8];
    let (mut na, mut nb) = (ldw(pa, va, 0), ldw(pb, vb, 0));
    let mut kk = 0;
    while kk < k {
        let (wa, wb) = (na, nb);
        if kk + 64 < k {
            na = ldw(pa, va, kk + 64);
            nb = ldw(pb, vb, kk + 64);
        }
        kcommon::unroll!(nt in 8 => {
            let row = nt as u32 * 8 + g;
            let mut xf = [0.0f32; 16];
            if row < m {
                let xp = x.add(row as usize * ldx as usize + (kk + 16 * t) as usize);
                let a = ld8f(xp);
                let b = ld8f(xp.add(8));
                kcommon::unroll!(j in 8 => {
                    xf[j] = a[j];
                    xf[8 + j] = b[j];
                });
            }
            let mut hi = [0u32; 8];
            let mut mid = [0u32; 8];
            let mut lo = [0u32; 8];
            kcommon::unroll!(j in 8 => {
                let (h, mm, lw) = split3(xf[2 * j], xf[2 * j + 1]);
                hi[j] = h;
                mid[j] = mm;
                lo[j] = lw;
            });
            kcommon::unroll!(q in 4 => {
                let af = [wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1]];
                let mut tt = [0.0f32; 4];
                mma_bf16_16816(&mut tt, af, [lo[2 * q], lo[2 * q + 1]]);
                mma_bf16_16816(&mut tt, af, [mid[2 * q], mid[2 * q + 1]]);
                mma_bf16_16816(&mut tt, af, [hi[2 * q], hi[2 * q + 1]]);
                kcommon::unroll!(c in 4 => {
                    d[nt][c] += tt[c];
                });
            });
        });
        kk += 64;
    }
    kcommon::unroll!(nt in 8 => {
        kcommon::unroll!(c in 4 => {
            let col = if c < 2 { ca } else { cb };
            let sg = if c < 2 { sa } else { sb };
            let row = nt as u32 * 8 + 2 * t + (c as u32 & 1);
            if col < n && row < m {
                epilogue(y, ldy, row, col, d[nt][c], scale, mode, sg, n0, aux, ldi);
            }
        });
    });
}

// ---- smem-staged prompt GEMM ---------------------------------------------------------------------------------------
//
// q4f_gemm_tcs: q4f_gemm_tc's arithmetic register for register (W fragment = 16 contiguous k of a column, x split
// into hi / mid / lo bf16 per element, per k16 step a fresh accumulator lo, mid, hi, joined with one f32 add, k in
// order), so the results are bit-identical to q4f_gemm_tc (and to the decode TC GEMV at ks = 1). What changes: W
// k-tiles [128 cols][64 k] arrive by cp.async (2 stages), x is loaded once per block, split once into three bf16
// planes [64 rows][64 k] in smem (2 buffers), and every warp reads its fragments from smem.

const TS_ROW: u32 = 144; // bytes a smem row (64 bf16 + 16 pad: conflict-free 16-byte fragment loads)
const TS_W: u32 = 128 * TS_ROW; // 18432
const TS_P: u32 = 64 * TS_ROW; // 9216 a plane
/// Dynamic smem of q4f_gemm_tcs.
pub const TS_SMEM: u32 = 2 * TS_W + 2 * 3 * TS_P; // 92160

#[inline(always)]
fn lds128(a: Shared<u8>) -> [u32; 4] {
    a.cast::<[u32; 4]>().ld()
}

#[inline(always)]
fn sts128(a: Shared<u8>, v: [u32; 4]) {
    a.cast::<[u32; 4]>().st(v)
}

/// Barrier 0 for the whole block, returning whether any thread passed p != 0 (bar.red.or).
#[inline(always)]
fn sync_or(p: u32) -> u32 {
    let r: u32;
    unsafe {
        core::arch::asm!("{{ .reg .pred %pa, %pq; setp.ne.u32 %pa, {a}, 0; bar.red.or.pred %pq, 0, %pa; selp.u32 {r}, 1, 0, %pq; }}",
            a = in(reg32) p, r = out(reg32) r, options(nostack));
    }
    r
}

/// Same arguments and grid as q4f_gemm_tc (grid = (ceil(rows / 64), ceil(N / 128)), block 256), dynamic smem
/// TS_SMEM. K % 64 == 0, ldx % 4 == 0, x 16-byte aligned rows. mode | 0x100: a k-tile whose x is bf16-valued in
/// every row (mid = lo = 0) skips the lo / mid products (they add exactly +0 to a +0 accumulator: same bits).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemm_tcs(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    let skip_ok = mode & 0x100 != 0;
    let mode = mode & 0xff;
    let sm: Shared<u8> = kcommon::smem::dyn_base();
    let tid = tid_x();
    let wid = warp_id();
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let c0 = bid_y() * 128;
    let r0 = bid_x() * 64;
    let m = if rows - r0 < 64 { rows - r0 } else { 64 };
    let x = x.add(r0 as usize * ldx as usize);
    let y = if mode == 6 { (y as *mut u16).add(r0 as usize * ldy as usize) as *mut f32 } else { y.add(r0 as usize * ldy as usize) };
    let aux = if mode == 3 || mode == 5 || mode == 6 { aux.add(r0 as usize * ldi as usize) } else { aux };
    let n = n0 + n1 + n2 + n3;
    // W loads: thread -> columns (tid >> 3) + 32 j, 16-byte chunk tid & 7 of the 128-byte k-tile row
    let wc = tid & 7;
    let mut wsrc = [core::ptr::null::<u16>(); 4];
    let mut wok = [false; 4];
    kcommon::unroll!(j in 4 => {
        let col = c0 + (tid >> 3) + 32 * j as u32;
        wok[j] = col < n;
        let (wp, rr, _) = seg_of(if col < n { col } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
        wsrc[j] = wp.add(rr as usize * k as usize + 8 * wc as usize);
    });
    let load_w = |st: u32, kk: u32| {
        let base = sm.byte_add(st * TS_W);
        kcommon::unroll!(j in 4 => {
            let colr = (tid >> 3) + 32 * j as u32;
            let d = base.byte_add(colr * TS_ROW + wc * 16).addr();
            if wok[j] {
                cp_async_16(d, wsrc[j].add(kk as usize) as *const u8);
            } else {
                cp_async_16_zfill(d, wsrc[0] as *const u8, 0);
            }
        });
    };
    // x: thread -> row tid >> 2, k 16 (tid & 3) .. + 15
    let xr = tid >> 2;
    let xk = 16 * (tid & 3);
    let xok = xr < m;
    let xp = x.add(xr as usize * ldx as usize + xk as usize);
    let load_x = |kk: u32| -> [f32; 16] {
        let mut v = [0.0f32; 16];
        if xok {
            kcommon::unroll!(q in 4 => {
                let a = ldg_nc_v4(xp.add(kk as usize + 4 * q) as *const u32);
                kcommon::unroll!(j in 4 => {
                    v[4 * q + j] = f32::from_bits(a[j]);
                });
            });
        }
        v
    };
    let store_x = |pb: u32, v: [f32; 16]| -> u32 {
        let mut hi = [0u32; 8];
        let mut mid = [0u32; 8];
        let mut lo = [0u32; 8];
        kcommon::unroll!(j in 8 => {
            let (h, mm, lw) = split3(v[2 * j], v[2 * j + 1]);
            hi[j] = h;
            mid[j] = mm;
            lo[j] = lw;
        });
        let base = sm.byte_add(2 * TS_W + pb * 3 * TS_P + xr * TS_ROW + xk * 2);
        sts128(base, [hi[0], hi[1], hi[2], hi[3]]);
        sts128(base.byte_add(16), [hi[4], hi[5], hi[6], hi[7]]);
        sts128(base.byte_add(TS_P), [mid[0], mid[1], mid[2], mid[3]]);
        sts128(base.byte_add(TS_P + 16), [mid[4], mid[5], mid[6], mid[7]]);
        sts128(base.byte_add(2 * TS_P), [lo[0], lo[1], lo[2], lo[3]]);
        sts128(base.byte_add(2 * TS_P + 16), [lo[4], lo[5], lo[6], lo[7]]);
        let mut nz = 0u32;
        kcommon::unroll!(j in 8 => {
            nz |= mid[j] | lo[j];
        });
        nz
    };
    let tc0 = wid * 16; // this warp's 16 columns within the tile
    let (ca, cb) = (c0 + tc0 + g, c0 + tc0 + g + 8);
    let mut d = [[0.0f32; 4]; 8];
    load_w(0, 0);
    cp_async_commit();
    let mut xv = load_x(0);
    let mut kk = 0u32;
    let mut st = 0u32;
    while kk < k {
        let nz = store_x(st, xv);
        cp_async_wait::<0>();
        // barrier; full = some row of this k-tile has a non-zero mid / lo part
        let full = sync_or(if skip_ok { nz } else { 1 }) != 0;
        // the other buffers were last read before this barrier
        if kk + 64 < k {
            load_w(st ^ 1, kk + 64);
            cp_async_commit();
            xv = load_x(kk + 64);
        }
        let wb = sm.byte_add(st * TS_W);
        let wa0 = lds128(wb.byte_add((tc0 + g) * TS_ROW + 32 * t));
        let wa1 = lds128(wb.byte_add((tc0 + g) * TS_ROW + 32 * t + 16));
        let wb0 = lds128(wb.byte_add((tc0 + g + 8) * TS_ROW + 32 * t));
        let wb1 = lds128(wb.byte_add((tc0 + g + 8) * TS_ROW + 32 * t + 16));
        let wa = [wa0[0], wa0[1], wa0[2], wa0[3], wa1[0], wa1[1], wa1[2], wa1[3]];
        let wbv = [wb0[0], wb0[1], wb0[2], wb0[3], wb1[0], wb1[1], wb1[2], wb1[3]];
        let pbase = sm.byte_add(2 * TS_W + st * 3 * TS_P);
        kcommon::unroll!(nt in 8 => {
            let row = nt as u32 * 8 + g;
            let rp = pbase.byte_add(row * TS_ROW + 32 * t);
            let h0 = lds128(rp);
            let h1 = lds128(rp.byte_add(16));
            let m0 = lds128(rp.byte_add(TS_P));
            let m1 = lds128(rp.byte_add(TS_P + 16));
            let l0 = lds128(rp.byte_add(2 * TS_P));
            let l1 = lds128(rp.byte_add(2 * TS_P + 16));
            let hi = [h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]];
            let mid = [m0[0], m0[1], m0[2], m0[3], m1[0], m1[1], m1[2], m1[3]];
            let lo = [l0[0], l0[1], l0[2], l0[3], l1[0], l1[1], l1[2], l1[3]];
            kcommon::unroll!(q in 4 => {
                let af = [wa[2 * q], wbv[2 * q], wa[2 * q + 1], wbv[2 * q + 1]];
                let mut tt = [0.0f32; 4];
                if full {
                    mma_bf16_16816(&mut tt, af, [lo[2 * q], lo[2 * q + 1]]);
                    mma_bf16_16816(&mut tt, af, [mid[2 * q], mid[2 * q + 1]]);
                }
                mma_bf16_16816(&mut tt, af, [hi[2 * q], hi[2 * q + 1]]);
                kcommon::unroll!(c in 4 => {
                    d[nt][c] += tt[c];
                });
            });
        });
        kk += 64;
        st ^= 1;
    }
    cp_async_wait_all();
    let (_, _, sa) = seg_of(if ca < n { ca } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
    let (_, _, sb) = seg_of(if cb < n { cb } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
    kcommon::unroll!(nt in 8 => {
        kcommon::unroll!(c in 4 => {
            let col = if c < 2 { ca } else { cb };
            let sg = if c < 2 { sa } else { sb };
            let row = nt as u32 * 8 + 2 * t + (c as u32 & 1);
            if col < n && row < m {
                epilogue(y, ldy, row, col, d[nt][c], scale, mode, sg, n0, aux, ldi);
            }
        });
    });
}

// ---- 0.12.0 body, for launches without programmatic dependent launch (Q4_PDL=0) ----
// The PDL form above (software-pipelined first weight chunk, L2 prefetch, griddepcontrol) runs 4-10% slower on an
// RTX 5060 Ti when launched without PDL; this copy is the 0.12.0 code unchanged, same arithmetic and bits.

/// q4f_gemv_tc without PDL (the 0.12.0 kernel): same grid, block and arguments.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_tc_np(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    gemv_tc_body_np(y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi, bid_x(), bid_y());
}

/// q4f_gemv_tc's block (bx, by): every thread returns (no early exit), so a fused kernel can go on after it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemv_tc_body_np(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32, bx: u32, by: u32) {
    let red: Shared<f32> = static_shared!(q4f_tcnp_red, f32, 8 * 8 * 32 * 4);
    let wid = warp_id();
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let tc0 = (bx * (8 / ks) + wid / ks) * 16;
    let part = wid % ks;
    let r0 = by * 16;
    let m = if rows - r0 < 16 { rows - r0 } else { 16 };
    let two = m > 8;
    let x = x.add(r0 as usize * ldx as usize);
    let y = if mode == 6 { (y as *mut u16).add(r0 as usize * ldy as usize) as *mut f32 } else { y.add(r0 as usize * ldy as usize) };
    let aux = if mode == 3 || mode == 5 || mode == 6 { aux.add(r0 as usize * ldi as usize) } else { aux };
    let n = n0 + n1 + n2 + n3;
    let span = k / ks;
    let k0 = part * span + 16 * t;
    let (ca, cb) = (tc0 + g, tc0 + g + 8);
    let (wa_p, _, sa) = seg_of(if ca < n { ca } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
    let (wb_p, _, sb) = seg_of(if cb < n { cb } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
    let ra = seg_of(if ca < n { ca } else { 0 }, w0, n0, w1, n1, w2, n2, w3).1;
    let rb = seg_of(if cb < n { cb } else { 0 }, w0, n0, w1, n1, w2, n2, w3).1;
    let pa = wa_p.add(ra as usize * k as usize + k0 as usize) as *const u32;
    let pb = wb_p.add(rb as usize * k as usize + k0 as usize) as *const u32;
    let (va, vb) = (ca < n, cb < n);
    let x0 = x.add(g as usize * ldx as usize + k0 as usize);
    let x1 = x.add((g + 8) as usize * ldx as usize + k0 as usize);
    let (vx0, vx1) = (g < m, g + 8 < m);
    let mut d = [[0.0f32; 4]; 2];
    let ldw = |p: *const u32, va: bool, kk: u32| -> [u32; 8] {
        if va {
            let a = ldg_stream_v4(p.add(kk as usize / 2));
            let b = ldg_stream_v4(p.add(kk as usize / 2 + 4));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        } else {
            [0u32; 8]
        }
    };
    // software pipeline: the next 64-k step's weights are in flight while this one multiplies
    let (mut na, mut nb) = (ldw(pa, va, 0), ldw(pb, vb, 0));
    let mut kk = 0;
    while kk < span {
        let (wa, wb) = (na, nb);
        if kk + 64 < span {
            na = ldw(pa, va, kk + 64);
            nb = ldw(pb, vb, kk + 64);
        }
        kcommon::unroll!(nt in 2 => {
            if nt == 0 || two {
                let (xp, vx) = if nt == 0 { (x0, vx0) } else { (x1, vx1) };
                let mut xf = [0.0f32; 16];
                if vx {
                    let a = ld8f(xp.add(kk as usize));
                    let b = ld8f(xp.add(kk as usize + 8));
                    kcommon::unroll!(j in 8 => {
                        xf[j] = a[j];
                        xf[8 + j] = b[j];
                    });
                }
                let mut hi = [0u32; 8];
                let mut mid = [0u32; 8];
                let mut lo = [0u32; 8];
                kcommon::unroll!(j in 8 => {
                    let (h, mm, lw) = split3(xf[2 * j], xf[2 * j + 1]);
                    hi[j] = h;
                    mid[j] = mm;
                    lo[j] = lw;
                });
                // each 16-k step sums in a fresh accumulator (the tensor core's own f32 adds truncate), then
                // joins the running sum with a rounded add: accuracy close to the FMA path's
                kcommon::unroll!(q in 4 => {
                    let af = [wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1]];
                    let mut t = [0.0f32; 4];
                    mma_bf16_16816(&mut t, af, [lo[2 * q], lo[2 * q + 1]]);
                    mma_bf16_16816(&mut t, af, [mid[2 * q], mid[2 * q + 1]]);
                    mma_bf16_16816(&mut t, af, [hi[2 * q], hi[2 * q + 1]]);
                    kcommon::unroll!(c in 4 => {
                        d[nt][c] += t[c];
                    });
                });
            }
        });
        kk += 64;
    }
    // d[nt]: c0 (col g, row nt 8 + 2t), c1 (col g, row +1), c2 (col g + 8, row 2t), c3 (col g + 8, row 2t + 1)
    if ks > 1 {
        kcommon::unroll!(nt in 2 => {
            kcommon::unroll!(c in 4 => {
                red.set(((wid * 2 + nt as u32) * 4 + c as u32) * 32 + l, d[nt][c]);
            });
        });
        sync_threads();
        if part == 0 {
        kcommon::unroll!(nt in 2 => {
            kcommon::unroll!(c in 4 => {
                let mut p = 1;
                while p < ks {
                    d[nt][c] += red.at((((wid + p) * 2 + nt as u32) * 4 + c as u32) * 32 + l);
                    p += 1;
                }
            });
        });
        }
    }
    kcommon::unroll!(nt in 2 => {
        kcommon::unroll!(c in 4 => {
            let col = if c < 2 { ca } else { cb };
            let sg = if c < 2 { sa } else { sb };
            let row = nt as u32 * 8 + 2 * t + (c as u32 & 1);
            if col < n && row < m && part == 0 {
                epilogue(y, ldy, row, col, d[nt][c], scale, mode, sg, n0, aux, ldi);
            }
        });
    });
}
