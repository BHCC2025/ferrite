//! The decode GEMV with the input rotation fused in (`exl3_gemv8r_b{bits}_w{warps}`, up to 8 rows): each program
//! rotates its K split's slice of the m input rows into shared memory (exl3_rot_in's arithmetic: x * suh, the 128-point
//! Hadamard across the warp, / sqrt(128), fp16), then runs gemv8's g1 chain and reductions on it. The mma inputs are
//! the fp16 values exl3_rot_in would have written, so every output has the bits of `rot_in` + the g1 GEMV with the
//! same plan; what goes away is a launch and the xh round trip on the critical path. Each program rotates only
//! k / sk values a row (n / 128 programs do it again, from L2: a few KB each, next to the weights' MB).
//! Needs k / sk % 128 == 0.
//!
//! The GEMV bodies are body.rs's: the port of the TensorFold EXL3 linear (Apache-2.0, itself after exllamav3,
//! MIT); see NOTICE.

use crate::body::*;
use crate::util::*;
use kcommon::mma::mma_f16_16816;
use kcommon::smem::{dyn_base, Shared};
use kcommon::{bid_x, lane, static_shared, sync_threads, tid_x, warp_id};

/// u32 words between two rotated rows in shared memory: k / sk / 2 plus 4 (rows 4 banks apart: the 8 lanes of a
/// quad column hit 8 different banks)
#[inline(always)]
pub fn xs_row_words(k: u32, sk: u32) -> u32 {
    k / sk / 2 + 4
}

/// x row r of the call at element x_off + r * x_stride; y row r at r * y_ld; `bid` the program's block index (nb, split).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemv8r_body<const BITS: u32, const WK: u32, const LW: usize>(
    x: *const u8,
    x_f32: u32,
    x_off: u32,
    x_stride: u32,
    suh: *const u16,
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
    y_ld: u32,
    bid: u32,
) {
    let tw = tw_of(BITS);
    let red: Shared<f32> = dyn_base();
    let last = static_shared!(gemv8r_last, u32, 4);
    let warp = warp_id();
    let ln = lane();
    let g = ln >> 2;
    let t = ln & 3;
    let nbs = n / 128;
    let nb = bid % nbs;
    let split = bid / nbs;
    let per_warp = (k / 16) / sk / WK;
    let kb = k / sk; // this split's k range: kb0 .. kb0 + kb
    let kb0 = split * kb;
    let kt0 = split * per_warp * WK + warp * per_warp;
    let tiles = trellis.add((nb * stride_nb) as usize);
    let col0 = nb * 128;
    let rh = min_u(m, 8);
    let first = lane_first(BITS, ln);
    let word = (first >> 5) % tw;
    let off = first & 31;
    let rr = min_u(m, 8);
    // rotated rows after the warps' partial sums (WK x 8 rows x 128 f32)
    let xs: Shared<u32> = red.add(WK * 8 * 128).cast::<u32>();
    let xw = xs_row_words(k, sk);

    let tile = tiles.add((kt0 * stride_k) as usize);
    prefetch_steps::<BITS>(tile, stride_k, min_u(per_warp, 6), ln);
    let mut cur = load_step::<BITS, LW>(tile, word);
    pdl_wait(); // the weights do not depend on the previous kernel; x, y, z, counters do
    // the rotation: unit u = (row, 128-block of this split), a warp each; a warp's units 4 at a time with their loads
    // issued together (one L2 round trip per 4 units instead of one each)
    let blocks = kb / 128;
    let units = rr * blocks;
    let mut u0 = warp;
    while u0 < units {
        let mut v = [[0f32; 4]; 4];
        let mut sv = [(0u32, 0u32); 4];
        unroll!(4, q, {
            let u = u0 + q as u32 * WK;
            if u < units {
                let (r, b) = (u / blocks, u % blocks);
                let c = kb0 + b * 128 + 4 * ln;
                v[q] = load4(x, x_f32, (x_off + r * x_stride + c) as usize);
                sv[q] = ldg_v2u(suh.add(c as usize) as *const u32);
            }
        });
        unroll!(4, q, {
            let u = u0 + q as u32 * WK;
            if u < units {
                let (r, b) = (u / blocks, u % blocks);
                let (a, bb) = h2_to_f32(sv[q].0);
                let (cc, d) = h2_to_f32(sv[q].1);
                v[q][0] *= a;
                v[q][1] *= bb;
                v[q][2] *= cc;
                v[q][3] *= d;
                fwht128(&mut v[q], ln);
                let w = xs.add(r * xw + b * 64 + 2 * ln);
                w.st(f32x2_to_h2(v[q][0] * HAD_SCALE, v[q][1] * HAD_SCALE));
                w.add(1).st(f32x2_to_h2(v[q][2] * HAD_SCALE, v[q][3] * HAD_SCALE));
            }
        });
        u0 += 4 * WK;
    }
    sync_threads();

    let mut acc = [[0f32; 4]; 8];
    // B columns: x row g, clamped inside the call (extra rows are dropped)
    let xrow = xs.add(min_u(g, rr - 1) * xw);
    let ktb0 = kb0 / 16;
    let mut i = 0;
    while i < per_warp {
        let xo = (kt0 + i - ktb0) * 8 + t; // u32 (fp16 pair) index of k = 16 kt + 2t in this split's slice
        let bx = [xrow.add(xo).ld(), xrow.add(xo + 4).ld()];
        prefetch_ahead::<BITS>(tile, stride_k, i, per_warp, ln);
        let nxt = if i + 1 < per_warp { load_step::<BITS, LW>(tile.add(((i + 1) * stride_k) as usize), word) } else { cur };
        unroll!(8, j, {
            let a = decode_lane_a::<BITS, LW>(&cur[j], off);
            mma_f16_16816(&mut acc[j], a, bx);
        });
        cur = nxt;
        i += 1;
    }
    pdl_trigger(); // only the reduction is left

    // gemv8_body's group 0: D of tile j: c0 (n 16j + g, row 2t), c1 (.., 2t + 1), c2 (n 16j + g + 8, 2t), c3
    let rn = rr;
    sync_threads();
    unroll!(8, j, {
        let col = j as u32 * 16 + g;
        let r = 2 * t;
        if r < rn {
            red.add((warp * rh + r) * 128 + col).st(acc[j][0]);
            red.add((warp * rh + r) * 128 + col + 8).st(acc[j][2]);
        }
        if r + 1 < rn {
            red.add((warp * rh + r + 1) * 128 + col).st(acc[j][1]);
            red.add((warp * rh + r + 1) * 128 + col + 8).st(acc[j][3]);
        }
    });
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
            finish(v, ln, svh, col0 + 4 * ln, y, y_f32, (r * y_ld + col0 + 4 * ln) as usize);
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
            stg_v4f(z.add(((split * m + r) * n + col0 + c) as usize), v);
            idx += WK * 32;
        }
        fence_gpu();
        sync_threads();
        if tid_x() == 0 {
            let old = atomic_add_u32(counters.add(nb as usize), 1);
            last.st((old == sk - 1) as u32);
        }
        sync_threads();
        if last.ld() != 0 {
            fence_gpu();
            let mut r = warp;
            while r < rr {
                let at = (r * n + col0 + 4 * ln) as usize;
                let mut v = ldcg_v4(z.add(at));
                let mut q = 1;
                while q < sk {
                    let o = ldcg_v4(z.add((q * m * n) as usize + at));
                    v = [v[0] + o[0], v[1] + o[1], v[2] + o[2], v[3] + o[3]];
                    q += 1;
                }
                finish(v, ln, svh, col0 + 4 * ln, y, y_f32, (r * y_ld + col0 + 4 * ln) as usize);
                r += WK;
            }
            if tid_x() == 0 {
                *counters.add(nb as usize) = 0;
            }
        }
    }
}

macro_rules! gemv8r {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal) => {
        /// grid (n / 128 * sk), WK * 32 threads, dynamic smem WK * 8 * 512 + m * xs_row_words * 4 bytes; m <= 8,
        /// k / sk % 128 == 0; x bf16 (x_f32 0) or f32 rows of k.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u8,
            x_f32: u32,
            suh: *const u16,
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
            gemv8r_body::<$bits, $wk, $lw>(x, x_f32, 0, k, suh, trellis, svh, y, z, counters, n, k, m, sk, y_f32, stride_k, stride_nb, n, bid_x());
        }
    };
}

gemv8r!(exl3_gemv8r_b2_w4, 2, 4, 2);
gemv8r!(exl3_gemv8r_b2_w8, 2, 8, 2);
gemv8r!(exl3_gemv8r_b3_w4, 3, 4, 2);
gemv8r!(exl3_gemv8r_b3_w8, 3, 8, 2);
gemv8r!(exl3_gemv8r_b4_w4, 4, 4, 2);
gemv8r!(exl3_gemv8r_b4_w8, 4, 8, 2);
gemv8r!(exl3_gemv8r_b5_w4, 5, 4, 3);
gemv8r!(exl3_gemv8r_b5_w8, 5, 8, 3);
gemv8r!(exl3_gemv8r_b6_w4, 6, 4, 3);
gemv8r!(exl3_gemv8r_b6_w8, 6, 8, 3);
gemv8r!(exl3_gemv8r_b8_w4, 8, 4, 3);
gemv8r!(exl3_gemv8r_b8_w8, 8, 8, 3);
// 1 bit and the half-integer widths (width codes 1, 15, 25, 35; LW as the gemv8 forms of gemv.rs)
gemv8r!(exl3_gemv8r_b1_w4, 1, 4, 2);
gemv8r!(exl3_gemv8r_b1_w8, 1, 8, 2);
gemv8r!(exl3_gemv8r_b15_w4, 15, 4, 2);
gemv8r!(exl3_gemv8r_b15_w8, 15, 8, 2);
gemv8r!(exl3_gemv8r_b25_w4, 25, 4, 2);
gemv8r!(exl3_gemv8r_b25_w8, 25, 8, 2);
gemv8r!(exl3_gemv8r_b35_w4, 35, 4, 3);
gemv8r!(exl3_gemv8r_b35_w8, 35, 8, 3);
