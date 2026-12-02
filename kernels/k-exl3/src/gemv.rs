//! Decode GEMV straight from the trellis: y[m][n] = x[m][k] @ W for 1..16+ rows (16-row passes).
//!
//! Two launches per linear:
//!   exl3_rot_in:  xh = fp16(H(x * suh) / sqrt(128))       (x bf16 or f32 [m][k], xh fp16 [m][k])
//!   exl3_gemv_bB_wW: one program per (128-column block, K split), W warps over contiguous K ranges.
//!     Each lane decodes its 8 values of each 16x16 tile straight into mma B fragments (the trellis is stored
//!     in fragment order), x rows are the A fragment, fp32 accumulators. The warps' sums meet in shared memory;
//!     with one split the program finishes the block (H over its 128 columns, * svh / sqrt(128), store);
//!     with several, splits write fp32 partials and the last to arrive (atomic counter) adds them in split
//!     order and finishes, then re-arms the counter (graph-safe, counters zeroed once at allocation).
//! Port of the TensorFold EXL3 linear (zig/kernels/cuda/exl3_linear.cu, exl3_linear_wc.cuh, exl3_decode.cuh;
//! Apache-2.0, itself after exllamav3, MIT), rewritten in Rust; see NOTICE.


use crate::body::*;
#[allow(unused_imports)]
pub(crate) use crate::body::unroll_pub;
use kcommon::mma::mma_f16_16816;
use kcommon::smem::{dyn_base, Shared};
use kcommon::{bid_x, bid_y, lane, static_shared, sync_threads, tid_x, warp_id};
use crate::util::*;

/// xh[row][k] = fp16(H(x * suh) / sqrt(128)); grid (k / 512, m), 128 threads (one warp a 128-column block).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn exl3_rot_in(x: *const u8, x_f32: u32, suh: *const u16, xh: *mut u16, k: u32) {
    pdl_trigger(); // the GEMV may launch now and prefetch its weights
    pdl_wait();
    let blk = bid_x() * 4 + warp_id();
    if blk * 128 >= k {
        return;
    }
    let ln = lane();
    let row = bid_y();
    let c = blk * 128 + 4 * ln;
    let mut v = load4(x, x_f32, (row * k + c) as usize);
    let (s0, s1) = ldg_v2u(suh.add(c as usize) as *const u32);
    let (a, b) = h2_to_f32(s0);
    let (cc, d) = h2_to_f32(s1);
    v[0] *= a;
    v[1] *= b;
    v[2] *= cc;
    v[3] *= d;
    fwht128(&mut v, ln);
    let p = xh.add((row * k + c) as usize) as *mut u32;
    stg_v2u(p, f32x2_to_h2(v[0] * HAD_SCALE, v[1] * HAD_SCALE), f32x2_to_h2(v[2] * HAD_SCALE, v[3] * HAD_SCALE));
}

#[inline(always)]
unsafe fn gemv_body<const BITS: u32, const WK: u32, const LW: usize, const DEPTH: u32>(
    xh: *const u16,
    trellis: *const u32,
    svh: *const u16,
    y: *mut u8,
    z: *mut f32,
    counters: *mut u32,
    n: u32,
    k: u32,
    m: u32,
    sk: u32,
    y_f32: u32,
    stride_k: u32,
    stride_nb: u32,
) {
    let tw = tw_of(BITS);
    let red: Shared<f32> = dyn_base();
    let last = static_shared!(gemv_last, u32, 4);
    let warp = warp_id();
    let ln = lane();
    let g = ln >> 2;
    let t = ln & 3;
    let nbs = n / 128;
    let nb = bid_x() % nbs;
    let split = bid_x() / nbs;
    let per_warp = (k / 16) / sk / WK;
    let kt0 = split * per_warp * WK + warp * per_warp;
    // words between k steps and between 128-column blocks: stored layout [k/16][n/16][tw] gives
    // ((n / 16) tw, 8 tw), the "strips" layout [n/128][k/16][8][tw] gives (8 tw, (k / 16) 8 tw)
    let tiles = trellis.add((nb * stride_nb) as usize);
    let col0 = nb * 128;
    let rh = min_u(m, 8);
    // the lane's first stream bit: end of value 8 lane's window - 16, plus one tile so it is non-negative
    let first = lane_first(BITS, ln);
    let word = (first >> 5) % tw;
    let off = first & 31;

    let mut m0 = 0;
    let mut pass = 0;
    while m0 < m {
        let rr = min_u(16, m - m0);
        let mut acc = [[[0f32; 4]; 2]; 8];
        let r0 = m0 + min_u(g, rr - 1);
        let r1 = m0 + min_u(g + 8, rr - 1);
        let x0 = xh.add((r0 * k) as usize) as *const u32;
        let x1 = xh.add((r1 * k) as usize) as *const u32;
        let tile = tiles.add((kt0 * stride_k) as usize);
        if pass == 0 {
            prefetch_steps::<BITS>(tile, stride_k, min_u(per_warp, 6), ln);
        }
        // DEPTH k steps of weight words in flight in registers ahead of the one being decoded
        let mut cur = load_step::<BITS, LW>(tile, word);
        if pass == 0 {
            pdl_wait(); // the weights do not depend on the previous kernel; xh, y, z, counters do
        }
        let mut nx1 = if DEPTH > 1 && per_warp > 1 {
            load_step::<BITS, LW>(tile.add(stride_k as usize), word)
        } else {
            cur
        };
        let mut i = 0;
        while i < per_warp {
            let kt = kt0 + i;
            let xo = (kt * 8 + t) as usize; // u32 (fp16 pair) index of k = 16 kt + 2t
            let u = [ldg_u32(x0.add(xo)), ldg_u32(x1.add(xo)), ldg_u32(x0.add(xo + 4)), ldg_u32(x1.add(xo + 4))];
            let nxt = if i + DEPTH < per_warp {
                load_step::<BITS, LW>(tile.add(((i + DEPTH) * stride_k) as usize), word)
            } else if DEPTH > 1 {
                nx1
            } else {
                cur // (not nx1: with one step in flight nx1 would stay live through the loop)
            };
            unroll!(8, j, {
                let (b0, b1) = decode_lane::<BITS, LW>(&cur[j], off);
                mma_f16_16816(&mut acc[j][0], u, b0);
                mma_f16_16816(&mut acc[j][1], u, b1);
            });
            if DEPTH > 1 {
                cur = nx1;
                nx1 = nxt;
            } else {
                cur = nxt;
            }
            i += 1;
        }
        if pass == 0 {
            pdl_trigger(); // only the reduction is left
        }

        // the warps' sums meet in shared memory: rows 0-7 of the pass, then rows 8-15
        let mut rlo = 0;
        while rlo < rr {
            let rn = min_u(rr - rlo, 8);
            sync_threads();
            if g < rh {
                unroll!(8, j, {
                    unroll!(2, h, {
                        let col = j as u32 * 16 + h as u32 * 8 + 2 * t;
                        let (a, b) = if rlo != 0 { (acc[j][h][2], acc[j][h][3]) } else { (acc[j][h][0], acc[j][h][1]) };
                        let p = red.add((warp * rh + g) * 128 + col);
                        p.st(a);
                        p.add(1).st(b);
                    });
                });
            }
            sync_threads();
            if sk == 1 {
                let mut r = warp;
                while r < rn {
                    let mut v = red.add(r * 128 + 4 * ln).cast::<[f32; 4]>().ld();
                    let mut w = 1;
                    while w < WK {
                        let q = red.add((w * rh + r) * 128 + 4 * ln).cast::<[f32; 4]>().ld();
                        v = [v[0] + q[0], v[1] + q[1], v[2] + q[2], v[3] + q[3]];
                        w += 1;
                    }
                    finish(v, ln, svh, col0 + 4 * ln, y, y_f32, ((m0 + rlo + r) * n + col0 + 4 * ln) as usize);
                    r += WK;
                }
            } else {
                let mut idx = tid_x();
                while idx < rn * 32 {
                    let r = idx >> 5;
                    let c = 4 * (idx & 31);
                    let mut v = red.add(r * 128 + c).cast::<[f32; 4]>().ld();
                    let mut w = 1;
                    while w < WK {
                        let q = red.add((w * rh + r) * 128 + c).cast::<[f32; 4]>().ld();
                        v = [v[0] + q[0], v[1] + q[1], v[2] + q[2], v[3] + q[3]];
                        w += 1;
                    }
                    stg_v4f(z.add(((split * m + m0 + rlo + r) * n + col0 + c) as usize), v);
                    idx += WK * 32;
                }
            }
            rlo += 8;
        }
        if sk > 1 {
            fence_gpu();
            sync_threads();
            if tid_x() == 0 {
                let old = atomic_add_u32(counters.add((pass * nbs + nb) as usize), 1);
                last.st((old == sk - 1) as u32);
            }
            sync_threads();
            if last.ld() != 0 {
                fence_gpu();
                let mut r = warp;
                while r < rr {
                    let at = ((m0 + r) * n + col0 + 4 * ln) as usize;
                    let mut v = ldcg_v4(z.add(at));
                    let mut q = 1;
                    while q < sk {
                        let o = ldcg_v4(z.add((q * m * n) as usize + at));
                        v = [v[0] + o[0], v[1] + o[1], v[2] + o[2], v[3] + o[3]];
                        q += 1;
                    }
                    finish(v, ln, svh, col0 + 4 * ln, y, y_f32, at);
                    r += WK;
                }
                if tid_x() == 0 {
                    *counters.add((pass * nbs + nb) as usize) = 0;
                }
            }
        }
        sync_threads();
        m0 += 16;
        pass += 1;
    }
}

macro_rules! gemv_kernel {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal, $depth:literal) => {
        /// grid (n / 128 * sk), WK * 32 threads, dynamic smem WK * min(m, 8) * 512 bytes.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh: *const u16,
            trellis: *const u32,
            svh: *const u16,
            y: *mut u8,
            z: *mut f32,
            counters: *mut u32,
            n: u32,
            k: u32,
            m: u32,
            sk: u32,
            y_f32: u32,
            stride_k: u32,
            stride_nb: u32,
        ) {
            gemv_body::<$bits, $wk, $lw, $depth>(xh, trellis, svh, y, z, counters, n, k, m, sk, y_f32, stride_k, stride_nb);
        }
    };
}

// exl3_gemv{_d2}_b{bits}_w{warps}[_o{programs an SM}]: d2 = two k steps prefetched; the `_o` suffix becomes
// `.maxntid` / `.minnctapersm` in the PTX (crates/fe-exl3/build.rs), i.e. CUDA's __launch_bounds__.
macro_rules! gemv_family {
    ($b:literal, $lw:literal, $d:literal, $w4:ident, $w4o3:ident, $w4o4:ident, $w8:ident, $w8o2:ident) => {
        gemv_kernel!($w4, $b, 4, $lw, $d);
        gemv_kernel!($w4o3, $b, 4, $lw, $d);
        gemv_kernel!($w4o4, $b, 4, $lw, $d);
        gemv_kernel!($w8, $b, 8, $lw, $d);
        gemv_kernel!($w8o2, $b, 8, $lw, $d);
    };
}
gemv_family!(2, 2, 1, exl3_gemv_b2_w4, exl3_gemv_b2_w4_o3, exl3_gemv_b2_w4_o4, exl3_gemv_b2_w8, exl3_gemv_b2_w8_o2);
gemv_family!(3, 2, 1, exl3_gemv_b3_w4, exl3_gemv_b3_w4_o3, exl3_gemv_b3_w4_o4, exl3_gemv_b3_w8, exl3_gemv_b3_w8_o2);
gemv_family!(4, 2, 1, exl3_gemv_b4_w4, exl3_gemv_b4_w4_o3, exl3_gemv_b4_w4_o4, exl3_gemv_b4_w8, exl3_gemv_b4_w8_o2);
gemv_family!(5, 3, 1, exl3_gemv_b5_w4, exl3_gemv_b5_w4_o3, exl3_gemv_b5_w4_o4, exl3_gemv_b5_w8, exl3_gemv_b5_w8_o2);
gemv_family!(2, 2, 2, exl3_gemv_d2_b2_w4, exl3_gemv_d2_b2_w4_o3, exl3_gemv_d2_b2_w4_o4, exl3_gemv_d2_b2_w8, exl3_gemv_d2_b2_w8_o2);
gemv_family!(3, 2, 2, exl3_gemv_d2_b3_w4, exl3_gemv_d2_b3_w4_o3, exl3_gemv_d2_b3_w4_o4, exl3_gemv_d2_b3_w8, exl3_gemv_d2_b3_w8_o2);
gemv_family!(4, 2, 2, exl3_gemv_d2_b4_w4, exl3_gemv_d2_b4_w4_o3, exl3_gemv_d2_b4_w4_o4, exl3_gemv_d2_b4_w8, exl3_gemv_d2_b4_w8_o2);
gemv_family!(5, 3, 2, exl3_gemv_d2_b5_w4, exl3_gemv_d2_b5_w4_o3, exl3_gemv_d2_b5_w4_o4, exl3_gemv_d2_b5_w8, exl3_gemv_d2_b5_w8_o2);

// 6- and 8-bit (DeepSeek-V4.1: attention of layer 0, head, DSpark = 6; indexer wk = 8): three stream words a lane like
// 5 bits (6 bits: offsets 6 / 22, 8 bits: always 24, the last value's window ending at bit 96). The v1 form only for
// the untuned rule's plans (no launch bounds)
gemv_kernel!(exl3_gemv_b6_w4, 6, 4, 3, 1);
gemv_kernel!(exl3_gemv_b6_w8, 6, 8, 3, 1);
gemv_kernel!(exl3_gemv_b8_w4, 8, 4, 3, 1);
gemv_kernel!(exl3_gemv_b8_w8, 8, 8, 3, 1);

macro_rules! gemv8_kernel {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal, $g:literal) => {
        gemv8_kernel!($name, $bits, $wk, $lw, $g, 1);
    };
    ($name:ident, $bits:literal, $wk:literal, $lw:literal, $g:literal, $d:literal) => {
        /// grid (n / 128 * sk), WK * 32 threads, dynamic smem WK * min(m, 8) * 512 bytes; passes of 8 G rows.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh: *const u16,
            trellis: *const u32,
            svh: *const u16,
            y: *mut u8,
            z: *mut f32,
            counters: *mut u32,
            n: u32,
            k: u32,
            m: u32,
            sk: u32,
            y_f32: u32,
            stride_k: u32,
            stride_nb: u32,
        ) {
            gemv8_body::<$bits, $wk, $lw, $g, $d>(xh, trellis, svh, y, z, counters, n, k, m, sk, y_f32, stride_k, stride_nb, bid_x(), n);
        }
    };
}

// exl3_gemv8_b{bits}_w{warps}_g{groups}[_o{programs an SM}]
macro_rules! gemv8_family {
    ($b:literal, $lw:literal, $g:literal, $w4:ident, $w4o4:ident, $w4o5:ident, $w8:ident, $w8o2:ident) => {
        gemv8_kernel!($w4, $b, 4, $lw, $g);
        gemv8_kernel!($w4o4, $b, 4, $lw, $g);
        gemv8_kernel!($w4o5, $b, 4, $lw, $g);
        gemv8_kernel!($w8, $b, 8, $lw, $g);
        gemv8_kernel!($w8o2, $b, 8, $lw, $g);
    };
}
gemv8_family!(2, 2, 1, exl3_gemv8_b2_w4_g1, exl3_gemv8_b2_w4_g1_o4, exl3_gemv8_b2_w4_g1_o5, exl3_gemv8_b2_w8_g1, exl3_gemv8_b2_w8_g1_o2);
gemv8_family!(3, 2, 1, exl3_gemv8_b3_w4_g1, exl3_gemv8_b3_w4_g1_o4, exl3_gemv8_b3_w4_g1_o5, exl3_gemv8_b3_w8_g1, exl3_gemv8_b3_w8_g1_o2);
gemv8_family!(4, 2, 1, exl3_gemv8_b4_w4_g1, exl3_gemv8_b4_w4_g1_o4, exl3_gemv8_b4_w4_g1_o5, exl3_gemv8_b4_w8_g1, exl3_gemv8_b4_w8_g1_o2);
gemv8_family!(5, 3, 1, exl3_gemv8_b5_w4_g1, exl3_gemv8_b5_w4_g1_o4, exl3_gemv8_b5_w4_g1_o5, exl3_gemv8_b5_w8_g1, exl3_gemv8_b5_w8_g1_o2);
gemv8_family!(2, 2, 2, exl3_gemv8_b2_w4_g2, exl3_gemv8_b2_w4_g2_o4, exl3_gemv8_b2_w4_g2_o5, exl3_gemv8_b2_w8_g2, exl3_gemv8_b2_w8_g2_o2);
gemv8_family!(3, 2, 2, exl3_gemv8_b3_w4_g2, exl3_gemv8_b3_w4_g2_o4, exl3_gemv8_b3_w4_g2_o5, exl3_gemv8_b3_w8_g2, exl3_gemv8_b3_w8_g2_o2);
gemv8_family!(4, 2, 2, exl3_gemv8_b4_w4_g2, exl3_gemv8_b4_w4_g2_o4, exl3_gemv8_b4_w4_g2_o5, exl3_gemv8_b4_w8_g2, exl3_gemv8_b4_w8_g2_o2);
gemv8_family!(5, 3, 2, exl3_gemv8_b5_w4_g2, exl3_gemv8_b5_w4_g2_o4, exl3_gemv8_b5_w4_g2_o5, exl3_gemv8_b5_w8_g2, exl3_gemv8_b5_w8_g2_o2);
gemv8_family!(2, 2, 4, exl3_gemv8_b2_w4_g4, exl3_gemv8_b2_w4_g4_o4, exl3_gemv8_b2_w4_g4_o5, exl3_gemv8_b2_w8_g4, exl3_gemv8_b2_w8_g4_o2);
gemv8_family!(3, 2, 4, exl3_gemv8_b3_w4_g4, exl3_gemv8_b3_w4_g4_o4, exl3_gemv8_b3_w4_g4_o5, exl3_gemv8_b3_w8_g4, exl3_gemv8_b3_w8_g4_o2);
gemv8_family!(4, 2, 4, exl3_gemv8_b4_w4_g4, exl3_gemv8_b4_w4_g4_o4, exl3_gemv8_b4_w4_g4_o5, exl3_gemv8_b4_w8_g4, exl3_gemv8_b4_w8_g4_o2);
gemv8_family!(5, 3, 4, exl3_gemv8_b5_w4_g4, exl3_gemv8_b5_w4_g4_o4, exl3_gemv8_b5_w4_g4_o5, exl3_gemv8_b5_w8_g4, exl3_gemv8_b5_w8_g4_o2);
// 24-row passes (17..24 rows: g4 would run a fourth group of clamped rows)
gemv8_family!(2, 2, 3, exl3_gemv8_b2_w4_g3, exl3_gemv8_b2_w4_g3_o4, exl3_gemv8_b2_w4_g3_o5, exl3_gemv8_b2_w8_g3, exl3_gemv8_b2_w8_g3_o2);
gemv8_family!(3, 2, 3, exl3_gemv8_b3_w4_g3, exl3_gemv8_b3_w4_g3_o4, exl3_gemv8_b3_w4_g3_o5, exl3_gemv8_b3_w8_g3, exl3_gemv8_b3_w8_g3_o2);
gemv8_family!(4, 2, 3, exl3_gemv8_b4_w4_g3, exl3_gemv8_b4_w4_g3_o4, exl3_gemv8_b4_w4_g3_o5, exl3_gemv8_b4_w8_g3, exl3_gemv8_b4_w8_g3_o2);
gemv8_family!(5, 3, 3, exl3_gemv8_b5_w4_g3, exl3_gemv8_b5_w4_g3_o4, exl3_gemv8_b5_w4_g3_o5, exl3_gemv8_b5_w8_g3, exl3_gemv8_b5_w8_g3_o2);
// 6 and 8 bits: 8-, 16-, 24- and 32-row passes
gemv8_family!(6, 3, 1, exl3_gemv8_b6_w4_g1, exl3_gemv8_b6_w4_g1_o4, exl3_gemv8_b6_w4_g1_o5, exl3_gemv8_b6_w8_g1, exl3_gemv8_b6_w8_g1_o2);
gemv8_family!(6, 3, 2, exl3_gemv8_b6_w4_g2, exl3_gemv8_b6_w4_g2_o4, exl3_gemv8_b6_w4_g2_o5, exl3_gemv8_b6_w8_g2, exl3_gemv8_b6_w8_g2_o2);
gemv8_family!(6, 3, 3, exl3_gemv8_b6_w4_g3, exl3_gemv8_b6_w4_g3_o4, exl3_gemv8_b6_w4_g3_o5, exl3_gemv8_b6_w8_g3, exl3_gemv8_b6_w8_g3_o2);
gemv8_family!(6, 3, 4, exl3_gemv8_b6_w4_g4, exl3_gemv8_b6_w4_g4_o4, exl3_gemv8_b6_w4_g4_o5, exl3_gemv8_b6_w8_g4, exl3_gemv8_b6_w8_g4_o2);
gemv8_family!(8, 3, 1, exl3_gemv8_b8_w4_g1, exl3_gemv8_b8_w4_g1_o4, exl3_gemv8_b8_w4_g1_o5, exl3_gemv8_b8_w8_g1, exl3_gemv8_b8_w8_g1_o2);
gemv8_family!(8, 3, 2, exl3_gemv8_b8_w4_g2, exl3_gemv8_b8_w4_g2_o4, exl3_gemv8_b8_w4_g2_o5, exl3_gemv8_b8_w8_g2, exl3_gemv8_b8_w8_g2_o2);
gemv8_family!(8, 3, 3, exl3_gemv8_b8_w4_g3, exl3_gemv8_b8_w4_g3_o4, exl3_gemv8_b8_w4_g3_o5, exl3_gemv8_b8_w8_g3, exl3_gemv8_b8_w8_g3_o2);
gemv8_family!(8, 3, 4, exl3_gemv8_b8_w4_g4, exl3_gemv8_b8_w4_g4_o4, exl3_gemv8_b8_w4_g4_o5, exl3_gemv8_b8_w8_g4, exl3_gemv8_b8_w8_g4_o2);

// depth-2 prefetch forms of the 8- and 16-row kernels: exl3_gemv8d_b{bits}_w{warps}_g{1,2}[_o{occ}]
macro_rules! gemv8d_family {
    ($b:literal, $lw:literal, $g:literal, $w4:ident, $w4o4:ident, $w8:ident, $w8o2:ident) => {
        gemv8_kernel!($w4, $b, 4, $lw, $g, 2);
        gemv8_kernel!($w4o4, $b, 4, $lw, $g, 2);
        gemv8_kernel!($w8, $b, 8, $lw, $g, 2);
        gemv8_kernel!($w8o2, $b, 8, $lw, $g, 2);
    };
}
gemv8d_family!(2, 2, 1, exl3_gemv8d_b2_w4_g1, exl3_gemv8d_b2_w4_g1_o4, exl3_gemv8d_b2_w8_g1, exl3_gemv8d_b2_w8_g1_o2);
gemv8d_family!(3, 2, 1, exl3_gemv8d_b3_w4_g1, exl3_gemv8d_b3_w4_g1_o4, exl3_gemv8d_b3_w8_g1, exl3_gemv8d_b3_w8_g1_o2);
gemv8d_family!(4, 2, 1, exl3_gemv8d_b4_w4_g1, exl3_gemv8d_b4_w4_g1_o4, exl3_gemv8d_b4_w8_g1, exl3_gemv8d_b4_w8_g1_o2);
gemv8d_family!(5, 3, 1, exl3_gemv8d_b5_w4_g1, exl3_gemv8d_b5_w4_g1_o4, exl3_gemv8d_b5_w8_g1, exl3_gemv8d_b5_w8_g1_o2);
gemv8d_family!(2, 2, 2, exl3_gemv8d_b2_w4_g2, exl3_gemv8d_b2_w4_g2_o4, exl3_gemv8d_b2_w8_g2, exl3_gemv8d_b2_w8_g2_o2);
gemv8d_family!(3, 2, 2, exl3_gemv8d_b3_w4_g2, exl3_gemv8d_b3_w4_g2_o4, exl3_gemv8d_b3_w8_g2, exl3_gemv8d_b3_w8_g2_o2);
gemv8d_family!(4, 2, 2, exl3_gemv8d_b4_w4_g2, exl3_gemv8d_b4_w4_g2_o4, exl3_gemv8d_b4_w8_g2, exl3_gemv8d_b4_w8_g2_o2);
gemv8d_family!(5, 3, 2, exl3_gemv8d_b5_w4_g2, exl3_gemv8d_b5_w4_g2_o4, exl3_gemv8d_b5_w8_g2, exl3_gemv8d_b5_w8_g2_o2);
gemv8d_family!(6, 3, 1, exl3_gemv8d_b6_w4_g1, exl3_gemv8d_b6_w4_g1_o4, exl3_gemv8d_b6_w8_g1, exl3_gemv8d_b6_w8_g1_o2);
gemv8d_family!(6, 3, 2, exl3_gemv8d_b6_w4_g2, exl3_gemv8d_b6_w4_g2_o4, exl3_gemv8d_b6_w8_g2, exl3_gemv8d_b6_w8_g2_o2);
gemv8d_family!(8, 3, 1, exl3_gemv8d_b8_w4_g1, exl3_gemv8d_b8_w4_g1_o4, exl3_gemv8d_b8_w8_g1, exl3_gemv8d_b8_w8_g1_o2);
gemv8d_family!(8, 3, 2, exl3_gemv8d_b8_w4_g2, exl3_gemv8d_b8_w4_g2_o4, exl3_gemv8d_b8_w8_g2, exl3_gemv8d_b8_w8_g2_o2);

macro_rules! gemv8s_kernel {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal, $gs:literal) => {
        /// grid (n / 128 * sk), WK * 32 threads, dynamic smem WK * (4 + 4 GS) KB (`Plan::smem`); passes of 32 + 8 GS
        /// rows.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh: *const u16,
            trellis: *const u32,
            svh: *const u16,
            y: *mut u8,
            z: *mut f32,
            counters: *mut u32,
            n: u32,
            k: u32,
            m: u32,
            sk: u32,
            y_f32: u32,
            stride_k: u32,
            stride_nb: u32,
        ) {
            gemv8s_body::<$bits, $wk, $lw, $gs>(xh, trellis, svh, y, z, counters, n, k, m, sk, y_f32, stride_k, stride_nb, bid_x(), n);
        }
    };
}

// 48-row passes, groups 4-5 accumulating in shared memory: exl3_gemv8_b{bits}_w{warps}_g6 (never launch-bounded)
gemv8s_kernel!(exl3_gemv8_b2_w4_g6, 2, 4, 2, 2);
gemv8s_kernel!(exl3_gemv8_b2_w8_g6, 2, 8, 2, 2);
gemv8s_kernel!(exl3_gemv8_b3_w4_g6, 3, 4, 2, 2);
gemv8s_kernel!(exl3_gemv8_b3_w8_g6, 3, 8, 2, 2);
gemv8s_kernel!(exl3_gemv8_b4_w4_g6, 4, 4, 2, 2);
gemv8s_kernel!(exl3_gemv8_b4_w8_g6, 4, 8, 2, 2);
gemv8s_kernel!(exl3_gemv8_b5_w4_g6, 5, 4, 3, 2);
gemv8s_kernel!(exl3_gemv8_b5_w8_g6, 5, 8, 3, 2);
gemv8s_kernel!(exl3_gemv8_b6_w4_g6, 6, 4, 3, 2);
gemv8s_kernel!(exl3_gemv8_b6_w8_g6, 6, 8, 3, 2);
gemv8s_kernel!(exl3_gemv8_b8_w4_g6, 8, 4, 3, 2);
gemv8s_kernel!(exl3_gemv8_b8_w8_g6, 8, 8, 3, 2);
// 40-row passes (33..40 rows), group 4 in shared memory: exl3_gemv8_b{bits}_w{warps}_g5
gemv8s_kernel!(exl3_gemv8_b2_w4_g5, 2, 4, 2, 1);
gemv8s_kernel!(exl3_gemv8_b2_w8_g5, 2, 8, 2, 1);
gemv8s_kernel!(exl3_gemv8_b3_w4_g5, 3, 4, 2, 1);
gemv8s_kernel!(exl3_gemv8_b3_w8_g5, 3, 8, 2, 1);
gemv8s_kernel!(exl3_gemv8_b4_w4_g5, 4, 4, 2, 1);
gemv8s_kernel!(exl3_gemv8_b4_w8_g5, 4, 8, 2, 1);
gemv8s_kernel!(exl3_gemv8_b5_w4_g5, 5, 4, 3, 1);
gemv8s_kernel!(exl3_gemv8_b5_w8_g5, 5, 8, 3, 1);
gemv8s_kernel!(exl3_gemv8_b6_w4_g5, 6, 4, 3, 1);
gemv8s_kernel!(exl3_gemv8_b6_w8_g5, 6, 8, 3, 1);
gemv8s_kernel!(exl3_gemv8_b8_w4_g5, 8, 4, 3, 1);
gemv8s_kernel!(exl3_gemv8_b8_w8_g5, 8, 8, 3, 1);

macro_rules! gemv8ps_kernel {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal, $g:literal) => {
        /// The v8 GEMV (exl3_gemv8_*: the same program, the same bits) with its f32 output in the TP2 exchange's send slot
        /// (fe-fabric `presend`): the slot of the next exchange from the fabric's device epoch, which a completed earlier
        /// exchange wrote. The f32 rows are n apart in the slot, as fab_presend_sum_f32 reads them. grid, threads and smem as
        /// exl3_gemv8_*.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh: *const u16,
            trellis: *const u32,
            svh: *const u16,
            region: *mut u8,
            slot_bytes: u32,
            epoch: *const u32,
            z: *mut f32,
            counters: *mut u32,
            n: u32,
            k: u32,
            m: u32,
            sk: u32,
            stride_k: u32,
            stride_nb: u32,
        ) {
            let seq = core::ptr::read_volatile(epoch) + 1;
            let y = region.add((2 * slot_bytes + 256 + (seq & 1) * slot_bytes) as usize);
            gemv8_body::<$bits, $wk, $lw, $g, 1>(xh, trellis, svh, y, z, counters, n, k, m, sk, 1, stride_k, stride_nb, bid_x(), n);
        }
    };
}

// exl3_gemv8ps_b{5,6}_w{4,8}_g{1,2}: the forms of the TP2 wo_b plans (v8, no launch bounds) for windows of up to 16 rows
gemv8ps_kernel!(exl3_gemv8ps_b5_w4_g1, 5, 4, 3, 1);
gemv8ps_kernel!(exl3_gemv8ps_b5_w4_g2, 5, 4, 3, 2);
gemv8ps_kernel!(exl3_gemv8ps_b5_w8_g1, 5, 8, 3, 1);
gemv8ps_kernel!(exl3_gemv8ps_b5_w8_g2, 5, 8, 3, 2);
gemv8ps_kernel!(exl3_gemv8ps_b6_w4_g1, 6, 4, 3, 1);
gemv8ps_kernel!(exl3_gemv8ps_b6_w4_g2, 6, 4, 3, 2);
gemv8ps_kernel!(exl3_gemv8ps_b6_w8_g1, 6, 8, 3, 1);
gemv8ps_kernel!(exl3_gemv8ps_b6_w8_g2, 6, 8, 3, 2);

// 1 bit and the half-integer widths 1.5 / 2.5 / 3.5 (width codes 1, 15, 25, 35: Inkling-2-Small's EXL3 experts): the
// v8 forms only (Linear plans these widths as v8), 8- to 48-row passes, 4 and 8 warps, no launch bounds. Stream words a
// lane (LW): its 8 windows span 16 + 7 K bits (16 + 7 KA + 4 for KA + 0.5) from a first bit 0..31 into its first word,
// so 1, 1.5 and 2.5 bits fit two words (at most 48, 56 and 64 bits from the word start) and 3.5 bits takes three (72).
gemv8_kernel!(exl3_gemv8_b1_w4_g1, 1, 4, 2, 1);
gemv8_kernel!(exl3_gemv8_b1_w8_g1, 1, 8, 2, 1);
gemv8_kernel!(exl3_gemv8_b1_w4_g2, 1, 4, 2, 2);
gemv8_kernel!(exl3_gemv8_b1_w8_g2, 1, 8, 2, 2);
gemv8_kernel!(exl3_gemv8_b1_w4_g3, 1, 4, 2, 3);
gemv8_kernel!(exl3_gemv8_b1_w8_g3, 1, 8, 2, 3);
gemv8_kernel!(exl3_gemv8_b1_w4_g4, 1, 4, 2, 4);
gemv8_kernel!(exl3_gemv8_b1_w8_g4, 1, 8, 2, 4);
gemv8s_kernel!(exl3_gemv8_b1_w4_g5, 1, 4, 2, 1);
gemv8s_kernel!(exl3_gemv8_b1_w8_g5, 1, 8, 2, 1);
gemv8s_kernel!(exl3_gemv8_b1_w4_g6, 1, 4, 2, 2);
gemv8s_kernel!(exl3_gemv8_b1_w8_g6, 1, 8, 2, 2);
gemv8_kernel!(exl3_gemv8_b15_w4_g1, 15, 4, 2, 1);
gemv8_kernel!(exl3_gemv8_b15_w8_g1, 15, 8, 2, 1);
gemv8_kernel!(exl3_gemv8_b15_w4_g2, 15, 4, 2, 2);
gemv8_kernel!(exl3_gemv8_b15_w8_g2, 15, 8, 2, 2);
gemv8_kernel!(exl3_gemv8_b15_w4_g3, 15, 4, 2, 3);
gemv8_kernel!(exl3_gemv8_b15_w8_g3, 15, 8, 2, 3);
gemv8_kernel!(exl3_gemv8_b15_w4_g4, 15, 4, 2, 4);
gemv8_kernel!(exl3_gemv8_b15_w8_g4, 15, 8, 2, 4);
gemv8s_kernel!(exl3_gemv8_b15_w4_g5, 15, 4, 2, 1);
gemv8s_kernel!(exl3_gemv8_b15_w8_g5, 15, 8, 2, 1);
gemv8s_kernel!(exl3_gemv8_b15_w4_g6, 15, 4, 2, 2);
gemv8s_kernel!(exl3_gemv8_b15_w8_g6, 15, 8, 2, 2);
gemv8_kernel!(exl3_gemv8_b25_w4_g1, 25, 4, 2, 1);
gemv8_kernel!(exl3_gemv8_b25_w8_g1, 25, 8, 2, 1);
gemv8_kernel!(exl3_gemv8_b25_w4_g2, 25, 4, 2, 2);
gemv8_kernel!(exl3_gemv8_b25_w8_g2, 25, 8, 2, 2);
gemv8_kernel!(exl3_gemv8_b25_w4_g3, 25, 4, 2, 3);
gemv8_kernel!(exl3_gemv8_b25_w8_g3, 25, 8, 2, 3);
gemv8_kernel!(exl3_gemv8_b25_w4_g4, 25, 4, 2, 4);
gemv8_kernel!(exl3_gemv8_b25_w8_g4, 25, 8, 2, 4);
gemv8s_kernel!(exl3_gemv8_b25_w4_g5, 25, 4, 2, 1);
gemv8s_kernel!(exl3_gemv8_b25_w8_g5, 25, 8, 2, 1);
gemv8s_kernel!(exl3_gemv8_b25_w4_g6, 25, 4, 2, 2);
gemv8s_kernel!(exl3_gemv8_b25_w8_g6, 25, 8, 2, 2);
gemv8_kernel!(exl3_gemv8_b35_w4_g1, 35, 4, 3, 1);
gemv8_kernel!(exl3_gemv8_b35_w8_g1, 35, 8, 3, 1);
gemv8_kernel!(exl3_gemv8_b35_w4_g2, 35, 4, 3, 2);
gemv8_kernel!(exl3_gemv8_b35_w8_g2, 35, 8, 3, 2);
gemv8_kernel!(exl3_gemv8_b35_w4_g3, 35, 4, 3, 3);
gemv8_kernel!(exl3_gemv8_b35_w8_g3, 35, 8, 3, 3);
gemv8_kernel!(exl3_gemv8_b35_w4_g4, 35, 4, 3, 4);
gemv8_kernel!(exl3_gemv8_b35_w8_g4, 35, 8, 3, 4);
gemv8s_kernel!(exl3_gemv8_b35_w4_g5, 35, 4, 3, 1);
gemv8s_kernel!(exl3_gemv8_b35_w8_g5, 35, 8, 3, 1);
gemv8s_kernel!(exl3_gemv8_b35_w4_g6, 35, 4, 3, 2);
gemv8s_kernel!(exl3_gemv8_b35_w8_g6, 35, 8, 3, 2);
// the depth-2 prefetch forms (ver 9) of the 8- and 16-row passes for 1 bit and the half widths
gemv8_kernel!(exl3_gemv8d_b1_w4_g1, 1, 4, 2, 1, 2);
gemv8_kernel!(exl3_gemv8d_b1_w8_g1, 1, 8, 2, 1, 2);
gemv8_kernel!(exl3_gemv8d_b1_w4_g2, 1, 4, 2, 2, 2);
gemv8_kernel!(exl3_gemv8d_b1_w8_g2, 1, 8, 2, 2, 2);
gemv8_kernel!(exl3_gemv8d_b15_w4_g1, 15, 4, 2, 1, 2);
gemv8_kernel!(exl3_gemv8d_b15_w8_g1, 15, 8, 2, 1, 2);
gemv8_kernel!(exl3_gemv8d_b15_w4_g2, 15, 4, 2, 2, 2);
gemv8_kernel!(exl3_gemv8d_b15_w8_g2, 15, 8, 2, 2, 2);
gemv8_kernel!(exl3_gemv8d_b25_w4_g1, 25, 4, 2, 1, 2);
gemv8_kernel!(exl3_gemv8d_b25_w8_g1, 25, 8, 2, 1, 2);
gemv8_kernel!(exl3_gemv8d_b25_w4_g2, 25, 4, 2, 2, 2);
gemv8_kernel!(exl3_gemv8d_b25_w8_g2, 25, 8, 2, 2, 2);
gemv8_kernel!(exl3_gemv8d_b35_w4_g1, 35, 4, 3, 1, 2);
gemv8_kernel!(exl3_gemv8d_b35_w8_g1, 35, 8, 3, 1, 2);
gemv8_kernel!(exl3_gemv8d_b35_w4_g2, 35, 4, 3, 2, 2);
gemv8_kernel!(exl3_gemv8d_b35_w8_g2, 35, 8, 3, 2, 2);
