//! The decode GEMV's device code shared by every kernel module that streams EXL3 trellises (k-exl3's linears,
//! k-moe's experts includes this file and util.rs with `#[path]`): the trellis lane decode, the weight-step
//! loads, the v8 bodies (`gemv8_body`: 8-row groups in registers, `gemv8s_body`: groups 4.. in shared memory)
//! and their reductions. The bodies take the program's 128-column-block x split index `bid` (the linears pass
//! `bid_x()`; grouped launches pass the index inside their own grid), so a caller can place any number of linears
//! in one grid without changing a single instruction of the arithmetic.
//!
//! The trellis decode and the GEMV structure come from gemv.rs's port of the TensorFold EXL3 linear (zig/kernels/cuda/exl3_linear.cu, exl3_linear_wc.cuh, exl3_decode.cuh; Apache-2.0, itself after exllamav3, MIT),
//! rewritten in Rust and moved here so that other kernel modules can share them; see NOTICE.

use core::arch::asm;

use crate::util::*;
use kcommon::mma::mma_f16_16816;
use kcommon::smem::{dyn_base, Shared};
use kcommon::{lane, static_shared, sync_threads, tid_x, warp_id};

/// Full unrolling (Rust has no `#pragma unroll`): the body is pasted once per index, so arrays indexed by
/// it stay in registers.
macro_rules! unroll_pub {
    (2, $i:ident, $b:block) => {{ { let $i = 0usize; $b } { let $i = 1usize; $b } }};
    (3, $i:ident, $b:block) => {{ { let $i = 0usize; $b } { let $i = 1usize; $b } { let $i = 2usize; $b } }};
    (4, $i:ident, $b:block) => {{ { let $i = 0usize; $b } { let $i = 1usize; $b } { let $i = 2usize; $b } { let $i = 3usize; $b } }};
    (8, $i:ident, $b:block) => {{
        { let $i = 0usize; $b } { let $i = 1usize; $b } { let $i = 2usize; $b } { let $i = 3usize; $b }
        { let $i = 4usize; $b } { let $i = 5usize; $b } { let $i = 6usize; $b } { let $i = 7usize; $b }
    }};
}

pub(crate) use unroll_pub;
#[allow(unused_imports)]
pub(crate) use unroll_pub as unroll;

#[inline(always)]
pub fn min_u(a: u32, b: u32) -> u32 {
    if a < b { a } else { b }
}

/// Whether the trellis width code BITS (fe-exl3 format.rs) is a half-integer width. BITS is K for the integer widths
/// 1..8 and 10 K for 1.5 / 2.5 / 3.5 (15, 25, 35), whose positions alternate KA and KA + 1 new bits, the odd ones
/// carrying the extra bit (exllamav3 1.6.6 `frac_k` MASK 0xAAAA, `exl3_dq.cuh` `dq8_half`). The helpers below fold to
/// constants, so the integer widths' code is what it was.
#[inline(always)]
pub const fn half_k(bits: u32) -> bool {
    bits >= 10
}

/// The integer part KA of the width (K for the integer widths).
#[inline(always)]
pub const fn k_int(bits: u32) -> u32 {
    if half_k(bits) { bits / 10 } else { bits }
}

/// u32 words of a 16x16 tile (256 K bits).
#[inline(always)]
pub const fn tw_of(bits: u32) -> u32 {
    if half_k(bits) { 4 * (2 * k_int(bits) + 1) } else { 8 * bits }
}

/// The lane's first stream bit: the start of the window of its first value (position 8 lane), plus one tile so it is
/// non-negative. A half width's even position 2 i ends at i (2 KA + 1) + KA.
#[inline(always)]
pub fn lane_first(bits: u32, ln: u32) -> u32 {
    if half_k(bits) {
        (4 * ln + 128) * (2 * k_int(bits) + 1) + k_int(bits) - 16
    } else {
        (8 * ln + 1) * bits + 256 * bits - 16
    }
}

/// Where the lane's value j (0..8) window starts, in bits after its first one: j K, or j KA + (j + 1) / 2 for a half
/// width (one extra bit for each odd position after the first).
#[inline(always)]
pub const fn win_off(bits: u32, j: u32) -> u32 {
    if half_k(bits) { j * k_int(bits) + (j + 1) / 2 } else { j * bits }
}

/// Programmatic dependent launch: wait until the previous grid has finished and its writes are visible
/// (a no-op when the launch is not programmatic).
#[inline(always)]
pub fn pdl_wait() {
    unsafe { asm!("griddepcontrol.wait;", options(nostack)) };
}

/// Let the next (programmatic) launch start once every program of this grid has passed here.
#[inline(always)]
pub fn pdl_trigger() {
    unsafe { asm!("griddepcontrol.launch_dependents;", options(nostack)) };
}

/// k steps ahead of the decode that the GEMV loops pull into L2 for a width: 4 for 1 bit and the half widths, whose small
/// steps (8 tiles: 256-896 bytes a warp) leave too few bytes in flight with one step in registers; 0 for the other integer
/// widths (nothing emitted: their code is unchanged). Inkling-2-Small's grouped expert shapes on GB10 (TP2 rank, 16 gate /
/// up matrices 4608 x 1152 or 8 down 1152 x 4608 in one grid, 1 row, A B B A x 3, medians): 1.5 bits down 50.0 -> 41.3 us,
/// gate / up 91.4 -> 81.3 (sk1) and 90.2 -> 80.7 (sk4); 2.5 and 3.5 bits 0-4 % faster.
#[inline(always)]
pub const fn l2_ahead(bits: u32) -> u32 {
    if bits == 1 || half_k(bits) { 4 } else { 0 }
}

/// Inside a GEMV loop at step `i` of `steps`: the L2 prefetch of step i + l2_ahead (one 128-byte line a lane, tw / 4
/// lanes; a step's 8 tiles are contiguous in both trellis layouts).
#[inline(always)]
pub unsafe fn prefetch_ahead<const BITS: u32>(tile: *const u32, stride_k: u32, i: u32, steps: u32, ln: u32) {
    let pd = l2_ahead(BITS);
    if pd > 0 && i + pd < steps && ln < tw_of(BITS) / 4 {
        let p = (tile.add(((i + pd) * stride_k) as usize) as *const u8).add((ln * 128) as usize);
        asm!("prefetch.global.L2 [{0}];", in(reg64) p, options(nostack, readonly));
    }
}

/// Pull this warp's first `steps` k steps (8 tiles each) into L2 (no registers), before `pdl_wait`.
#[inline(always)]
pub unsafe fn prefetch_steps<const BITS: u32>(tile: *const u32, stride_k: u32, steps: u32, ln: u32) {
    let lines = tw_of(BITS) / 4; // 128-byte lines a step (8 tiles: 32 tw bytes)
    let mut l = ln;
    while l < steps * lines {
        let p = (tile as *const u8).add(((l / lines) * stride_k * 4 + (l % lines) * 128) as usize);
        asm!("prefetch.global.L2 [{0}];", in(reg64) p, options(nostack, readonly));
        l += 32;
    }
}

#[inline(always)]
pub fn fence_gpu() {
    unsafe { asm!("fence.acq_rel.gpu;", options(nostack)) };
}

#[inline(always)]
pub unsafe fn atomic_add_u32(p: *mut u32, v: u32) -> u32 {
    let r: u32;
    asm!("atom.add.acq_rel.gpu.u32 {0}, [{1}], {2};", out(reg32) r, in(reg64) p, in(reg32) v, options(nostack));
    r
}

/// L2-only (bypass L1) vector load of split partials written by other programs.
#[inline(always)]
pub unsafe fn ldcg_v4(p: *const f32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    asm!("ld.global.cg.v4.f32 {{{0}, {1}, {2}, {3}}}, [{4}];", out(reg32) a, out(reg32) b, out(reg32) c,
         out(reg32) d, in(reg64) p, options(nostack, readonly));
    [a, b, c, d]
}

#[inline(always)]
pub unsafe fn stg_v4f(p: *mut f32, v: [f32; 4]) {
    asm!("st.global.v4.f32 [{0}], {{{1}, {2}, {3}, {4}}};", in(reg64) p, in(reg32) v[0], in(reg32) v[1],
         in(reg32) v[2], in(reg32) v[3], options(nostack));
}

#[inline(always)]
pub unsafe fn stg_v2u(p: *mut u32, a: u32, b: u32) {
    asm!("st.global.v2.u32 [{0}], {{{1}, {2}}};", in(reg64) p, in(reg32) a, in(reg32) b, options(nostack));
}

#[inline(always)]
pub unsafe fn ldg_v2u(p: *const u32) -> (u32, u32) {
    let (a, b): (u32, u32);
    asm!("ld.global.nc.v2.u32 {{{0}, {1}}}, [{2}];", out(reg32) a, out(reg32) b, in(reg64) p, options(nostack, readonly, pure));
    (a, b)
}

/// Load 4 consecutive activations as f32: bf16 (x_f32 == 0) or f32.
#[inline(always)]
pub unsafe fn load4(x: *const u8, x_f32: u32, i: usize) -> [f32; 4] {
    if x_f32 != 0 {
        let p = (x as *const f32).add(i);
        [*p, *p.add(1), *p.add(2), *p.add(3)]
    } else {
        let (a, b) = ldg_v2u((x as *const u16).add(i) as *const u32);
        [
            f32::from_bits(a << 16),
            f32::from_bits(a & 0xffff_0000),
            f32::from_bits(b << 16),
            f32::from_bits(b & 0xffff_0000),
        ]
    }
}

/// Store 4 consecutive outputs. Mode (the kernels' `y_f32` argument): 0 bf16, 1 f32, 2 bf16 y += v
/// (residual add: bf16(f32(y) + v)), 3 f32 y += v.
#[inline(always)]
pub unsafe fn store4(y: *mut u8, mode: u32, i: usize, v: [f32; 4]) {
    if mode & 1 != 0 {
        let p = (y as *mut f32).add(i);
        let v = if mode & 2 != 0 { [v[0] + *p, v[1] + *p.add(1), v[2] + *p.add(2), v[3] + *p.add(3)] } else { v };
        stg_v4f(p, v);
    } else {
        let p = (y as *mut u16).add(i) as *mut u32;
        let v = if mode & 2 != 0 {
            let (a, b) = (*p, *p.add(1));
            [
                v[0] + f32::from_bits(a << 16),
                v[1] + f32::from_bits(a & 0xffff_0000),
                v[2] + f32::from_bits(b << 16),
                v[3] + f32::from_bits(b & 0xffff_0000),
            ]
        } else {
            v
        };
        stg_v2u(p, f32x2_to_bf2(v[0], v[1]), f32x2_to_bf2(v[2], v[3]));
    }
}

/// The output H over a row's 128 columns (4 a lane), * svh / sqrt(128), stored.
#[inline(always)]
pub unsafe fn finish(mut v: [f32; 4], ln: u32, svh: *const u16, col: u32, y: *mut u8, y_f32: u32, at: usize) {
    fwht128(&mut v, ln);
    let (s0, s1) = ldg_v2u(svh.add(col as usize) as *const u32);
    let (a, b) = h2_to_f32(s0);
    let (c, d) = h2_to_f32(s1);
    store4(y, y_f32, at, [v[0] * HAD_SCALE * a, v[1] * HAD_SCALE * b, v[2] * HAD_SCALE * c, v[3] * HAD_SCALE * d]);
}

/// 16-bit window starting `d` bits into the 96-bit big-endian stream hi:mid:lo (d constant after unrolling).
#[inline(always)]
pub fn window16(hi: u32, mid: u32, lo: u32, d: u32) -> u32 {
    if d <= 16 {
        (hi >> (16 - d)) & 0xffff
    } else if d < 32 {
        funnel_l(mid, hi, d) >> 16
    } else if d <= 48 {
        (mid >> (48 - d)) & 0xffff
    } else {
        funnel_l(lo, mid, d - 32) >> 16
    }
}

/// This lane's two B fragments of one tile (columns 0-7 in b0, 8-15 in b1) from its LW stream words.
#[inline(always)]
pub fn decode_lane<const BITS: u32, const LW: usize>(w: &[u32; 3], off: u32) -> ([u32; 2], [u32; 2]) {
    let w2 = if LW > 2 { w[2] } else { 0 };
    let hi = funnel_l(w[1], w[0], off);
    let mid = funnel_l(w2, w[1], off);
    let lo = w2 << off;
    let s = |j: u32| window16(hi, mid, lo, win_off(BITS, j));
    (
        [decode2_mul1(s(0), s(1)), decode2_mul1(s(2), s(3))],
        [decode2_mul1(s(4), s(5)), decode2_mul1(s(6), s(7))],
    )
}

/// One k step's words for this lane: the step's 8 tiles back to back, LW words of each.
#[inline(always)]
pub unsafe fn load_step<const BITS: u32, const LW: usize>(step: *const u32, word: u32) -> [[u32; 3]; 8] {
    let tw = tw_of(BITS);
    let mut r = [[0u32; 3]; 8];
    unroll!(8, j, {
        unroll!(3, q, {
            if q < LW {
                // L1-allocating on purpose: neighbouring lanes and the q + 1 load reread the same sectors
                r[j][q] = ldg_u32(step.add((j as u32 * tw + (word + q as u32) % tw) as usize));
            }
        });
    });
    r
}

/// This lane's tile as the mma A operand (W transposed: 16 n x 16 k): the trellis fragment order puts value j
/// at (k = 2t + (j & 1) + 8 ((j >> 1) & 1), n = g + 8 (j >> 2)), i.e. a0 = (n g, k 2t..), a1 = (n g+8, k 2t..),
/// a2 = (n g, k 2t+8..), a3 = (n g+8, k 2t+8..).
#[inline(always)]
pub fn decode_lane_a<const BITS: u32, const LW: usize>(w: &[u32; 3], off: u32) -> [u32; 4] {
    let (b0, b1) = decode_lane::<BITS, LW>(w, off);
    [b0[0], b1[0], b0[1], b1[1]]
}

/// v8: W^T as the A operand, x rows as B (8 rows a group, G groups a pass): one mma a tile and group, 32
/// accumulators a group. A row's bits do not depend on G or on the other rows (each group's mma chain is the
/// same), so 1..8 rows (G = 1), 9..16 (G = 2) and 17+ (G = 4, 32-row passes) give a row identical results.
#[inline(always)]
pub unsafe fn gemv8_body<const BITS: u32, const WK: u32, const LW: usize, const G: usize, const DEPTH: u32>(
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
    bid: u32,
    y_ld: u32,
) {
    let tw = tw_of(BITS);
    let red: Shared<f32> = dyn_base();
    let last = static_shared!(gemv8_last, u32, 4);
    let warp = warp_id();
    let ln = lane();
    let g = ln >> 2;
    let t = ln & 3;
    let nbs = n / 128;
    let nb = bid % nbs;
    let split = bid / nbs;
    let per_warp = (k / 16) / sk / WK;
    let kt0 = split * per_warp * WK + warp * per_warp;
    let tiles = trellis.add((nb * stride_nb) as usize);
    let col0 = nb * 128;
    let rh = min_u(m, 8);
    let first = lane_first(BITS, ln);
    let word = (first >> 5) % tw;
    let off = first & 31;
    let rows_pass = 8 * G as u32;

    let mut m0 = 0;
    let mut pass = 0;
    while m0 < m {
        let rr = min_u(rows_pass, m - m0);
        let mut acc = [[[0f32; 4]; G]; 8];
        // B columns: x row 8 gi + g of the pass, clamped inside the buffer (extra rows are dropped)
        let mut xp = [xh as *const u32; G];
        unroll!(4, gi, {
            if gi < G {
                let r = m0 + min_u(8 * gi as u32 + g, rr - 1);
                xp[gi] = xh.add((r * k) as usize) as *const u32;
            }
        });
        let tile = tiles.add((kt0 * stride_k) as usize);
        if pass == 0 {
            prefetch_steps::<BITS>(tile, stride_k, min_u(per_warp, 6), ln);
        }
        let mut cur = load_step::<BITS, LW>(tile, word);
        let mut nx1 = if DEPTH > 1 && per_warp > 1 { load_step::<BITS, LW>(tile.add(stride_k as usize), word) } else { cur };
        if pass == 0 {
            pdl_wait(); // the weights do not depend on the previous kernel; xh, y, z, counters do
        }
        let mut i = 0;
        while i < per_warp {
            let xo = ((kt0 + i) * 8 + t) as usize;
            let mut bx = [[0u32; 2]; G];
            unroll!(4, gi, {
                if gi < G {
                    bx[gi] = [ldg_u32(xp[gi].add(xo)), ldg_u32(xp[gi].add(xo + 4))];
                }
            });
            prefetch_ahead::<BITS>(tile, stride_k, i, per_warp, ln);
            let nxt = if i + DEPTH < per_warp {
                load_step::<BITS, LW>(tile.add(((i + DEPTH) * stride_k) as usize), word)
            } else if DEPTH > 1 {
                nx1
            } else {
                cur // (not nx1: with one step in flight nx1 would stay live through the loop)
            };
            unroll!(8, j, {
                let a = decode_lane_a::<BITS, LW>(&cur[j], off);
                unroll!(4, gi, {
                    if gi < G {
                        mma_f16_16816(&mut acc[j][gi], a, bx[gi]);
                    }
                });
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

        // D of tile j, group gi: c0 (n 16j + g, row 8gi + 2t), c1 (.., 2t + 1), c2 (n 16j + g + 8, 2t), c3
        unroll!(4, gi, {
            if gi < G && (8 * gi as u32) < rr {
                let rlo = 8 * gi as u32;
                let rn = min_u(rr - rlo, 8);
                sync_threads();
                unroll!(8, j, {
                    let col = j as u32 * 16 + g;
                    let r = 2 * t;
                    if r < rn {
                        red.add((warp * rh + r) * 128 + col).st(acc[j][gi][0]);
                        red.add((warp * rh + r) * 128 + col + 8).st(acc[j][gi][2]);
                    }
                    if r + 1 < rn {
                        red.add((warp * rh + r + 1) * 128 + col).st(acc[j][gi][1]);
                        red.add((warp * rh + r + 1) * 128 + col + 8).st(acc[j][gi][3]);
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
                        finish(v, ln, svh, col0 + 4 * ln, y, y_f32, ((m0 + rlo + r) * y_ld + col0 + 4 * ln) as usize);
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
            }
        });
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
                    finish(v, ln, svh, col0 + 4 * ln, y, y_f32, ((m0 + r) * y_ld + col0 + 4 * ln) as usize);
                    r += WK;
                }
                if tid_x() == 0 {
                    *counters.add((pass * nbs + nb) as usize) = 0;
                }
            }
        }
        sync_threads();
        m0 += rows_pass;
        pass += 1;
    }
}

/// One row group's reduction (the tail of `gemv8_body`'s group loop): the warps' partial sums for rows
/// rlo..rlo+rn go through `red` and are added in warp order, then finished (one split) or written to the
/// split partials `z`. `v[j]` is this lane's D fragment of tile j: c0 (n 16j + g, row 2t), c1 (row 2t + 1),
/// c2 (n 16j + g + 8, row 2t), c3.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn group8_reduce<const WK: u32>(
    v: &[[f32; 4]; 8],
    red: Shared<f32>,
    rh: u32,
    rlo: u32,
    rn: u32,
    m0: u32,
    m: u32,
    n: u32,
    col0: u32,
    split: u32,
    sk: u32,
    svh: *const u16,
    y: *mut u8,
    y_f32: u32,
    z: *mut f32,
    y_ld: u32,
) {
    let warp = warp_id();
    let ln = lane();
    let g = ln >> 2;
    let t = ln & 3;
    sync_threads();
    unroll!(8, j, {
        let col = j as u32 * 16 + g;
        let r = 2 * t;
        if r < rn {
            red.add((warp * rh + r) * 128 + col).st(v[j][0]);
            red.add((warp * rh + r) * 128 + col + 8).st(v[j][2]);
        }
        if r + 1 < rn {
            red.add((warp * rh + r + 1) * 128 + col).st(v[j][1]);
            red.add((warp * rh + r + 1) * 128 + col + 8).st(v[j][3]);
        }
    });
    sync_threads();
    if sk == 1 {
        let mut r = warp;
        while r < rn {
            let mut s = red.add(r * 128 + 4 * ln).cast::<[f32; 4]>().ld();
            let mut w = 1;
            while w < WK {
                let q = red.add((w * rh + r) * 128 + 4 * ln).cast::<[f32; 4]>().ld();
                s = [s[0] + q[0], s[1] + q[1], s[2] + q[2], s[3] + q[3]];
                w += 1;
            }
            finish(s, ln, svh, col0 + 4 * ln, y, y_f32, ((m0 + rlo + r) * y_ld + col0 + 4 * ln) as usize);
            r += WK;
        }
    } else {
        let mut idx = tid_x();
        while idx < rn * 32 {
            let r = idx >> 5;
            let c = 4 * (idx & 31);
            let mut s = red.add(r * 128 + c).cast::<[f32; 4]>().ld();
            let mut w = 1;
            while w < WK {
                let q = red.add((w * rh + r) * 128 + c).cast::<[f32; 4]>().ld();
                s = [s[0] + q[0], s[1] + q[1], s[2] + q[2], s[3] + q[3]];
                w += 1;
            }
            stg_v4f(z.add(((split * m + m0 + rlo + r) * n + col0 + c) as usize), s);
            idx += WK * 32;
        }
    }
}

/// v8 with 48-row passes (`g6`, GS = 2) or 40-row passes (`g5`, GS = 1). The A fragments of a k step are decoded
/// once for 4 + GS row groups: groups 0-3 accumulate in registers exactly as `g4` (128 accumulators a lane, at the
/// register cap), groups 4.. in shared memory: each of their mmas loads its C fragment, runs the same `mma_f16_16816` and stores it back,
/// the same instruction on the same values as a register chain. The k ranges, the warp order of the sums and
/// the split order are those of g1 / g2 / g4, so a row's bits do not depend on the form or on how many rows
/// the call has. Dynamic smem: the warps' partial sums (WK x 8 rows x 512 B) then the shared accumulators
/// (WK x 2 groups x 8 tiles x 32 lanes x 16 B = WK x 8 KB): 96 KB at 8 warps.
#[inline(always)]
pub unsafe fn gemv8s_body<const BITS: u32, const WK: u32, const LW: usize, const GS: u32>(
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
    bid: u32,
    y_ld: u32,
) {
    const GR: usize = 4; // register groups; GS (1 or 2): shared-memory groups
    let tw = tw_of(BITS);
    let red: Shared<f32> = dyn_base();
    let last = static_shared!(gemv8s_last, u32, 4);
    let warp = warp_id();
    let ln = lane();
    let g = ln >> 2;
    let t = ln & 3;
    let nbs = n / 128;
    let nb = bid % nbs;
    let split = bid / nbs;
    let per_warp = (k / 16) / sk / WK;
    let kt0 = split * per_warp * WK + warp * per_warp;
    let tiles = trellis.add((nb * stride_nb) as usize);
    let col0 = nb * 128;
    let rh = min_u(m, 8);
    // this lane's shared accumulators, after the partial-sum area (sized for 8 rows): [warp][group][tile j]
    // blocks of 32 lanes x 4 floats (one conflict-free v4 access a warp)
    let sacc: Shared<[f32; 4]> = red.add(WK * 8 * 128).cast::<[f32; 4]>().add(warp * GS * 8 * 32 + ln);
    let first = lane_first(BITS, ln);
    let word = (first >> 5) % tw;
    let off = first & 31;
    let rows_pass = 8 * (GR as u32 + GS);

    let mut m0 = 0;
    let mut pass = 0;
    while m0 < m {
        let rr = min_u(rows_pass, m - m0);
        // groups 4-5 hold rows of this pass (a 64-row call's second pass has 16)
        let wide = rr > 8 * GR as u32;
        let mut acc = [[[0f32; 4]; GR]; 8];
        if wide {
            unroll!(2, s, {
                if (s as u32) < GS {
                    unroll!(8, j, {
                        sacc.add(((s * 8 + j) * 32) as u32).st([0f32; 4]);
                    });
                }
            });
        }
        // B columns: x row 8 gi + g of the pass, clamped inside the buffer (extra rows are dropped)
        let mut xp = [xh as *const u32; GR];
        unroll!(4, gi, {
            let r = m0 + min_u(8 * gi as u32 + g, rr - 1);
            xp[gi] = xh.add((r * k) as usize) as *const u32;
        });
        let mut xs = [0u32; 2]; // u32 index of the shared groups' x rows
        unroll!(2, s, {
            let r = m0 + min_u(8 * (GR as u32 + s as u32) + g, rr - 1);
            xs[s] = r * (k / 2);
        });
        let tile = tiles.add((kt0 * stride_k) as usize);
        if pass == 0 {
            prefetch_steps::<BITS>(tile, stride_k, min_u(per_warp, 6), ln);
        }
        let mut cur = load_step::<BITS, LW>(tile, word);
        if pass == 0 {
            pdl_wait(); // the weights do not depend on the previous kernel; xh, y, z, counters do
        }
        let mut i = 0;
        while i < per_warp {
            let xo = ((kt0 + i) * 8 + t) as usize;
            let mut bx = [[0u32; 2]; GR];
            unroll!(4, gi, {
                bx[gi] = [ldg_u32(xp[gi].add(xo)), ldg_u32(xp[gi].add(xo + 4))];
            });
            prefetch_ahead::<BITS>(tile, stride_k, i, per_warp, ln);
            let nxt = if i + 1 < per_warp {
                load_step::<BITS, LW>(tile.add(((i + 1) * stride_k) as usize), word)
            } else {
                cur
            };
            if wide {
                let mut bs = [[0u32; 2]; 2];
                unroll!(2, s, {
                    if (s as u32) < GS {
                        let p = (xh as *const u32).add(xs[s] as usize + xo);
                        bs[s] = [ldg_u32(p), ldg_u32(p.add(4))];
                    }
                });
                unroll!(8, j, {
                    let a = decode_lane_a::<BITS, LW>(&cur[j], off);
                    unroll!(4, gi, {
                        mma_f16_16816(&mut acc[j][gi], a, bx[gi]);
                    });
                    unroll!(2, s, {
                        if (s as u32) < GS {
                            let p = sacc.add(((s * 8 + j) * 32) as u32);
                            let mut c = p.ld();
                            mma_f16_16816(&mut c, a, bs[s]);
                            p.st(c);
                        }
                    });
                });
            } else {
                unroll!(8, j, {
                    let a = decode_lane_a::<BITS, LW>(&cur[j], off);
                    unroll!(4, gi, {
                        mma_f16_16816(&mut acc[j][gi], a, bx[gi]);
                    });
                });
            }
            cur = nxt;
            i += 1;
        }
        if pass == 0 {
            pdl_trigger(); // only the reduction is left
        }

        unroll!(4, gi, {
            if (8 * gi as u32) < rr {
                let v = [acc[0][gi], acc[1][gi], acc[2][gi], acc[3][gi], acc[4][gi], acc[5][gi], acc[6][gi], acc[7][gi]];
                let rlo = 8 * gi as u32;
                group8_reduce::<WK>(&v, red, rh, rlo, min_u(rr - rlo, 8), m0, m, n, col0, split, sk, svh, y, y_f32, z, y_ld);
            }
        });
        unroll!(2, s, {
            let rlo = 8 * (GR as u32 + s as u32);
            if (s as u32) < GS && rlo < rr {
                let mut v = [[0f32; 4]; 8];
                unroll!(8, j, {
                    v[j] = sacc.add(((s * 8 + j) * 32) as u32).ld();
                });
                group8_reduce::<WK>(&v, red, rh, rlo, min_u(rr - rlo, 8), m0, m, n, col0, split, sk, svh, y, y_f32, z, y_ld);
            }
        });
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
                    finish(v, ln, svh, col0 + 4 * ln, y, y_f32, ((m0 + r) * y_ld + col0 + 4 * ln) as usize);
                    r += WK;
                }
                if tid_x() == 0 {
                    *counters.add((pass * nbs + nb) as usize) = 0;
                }
            }
        }
        sync_threads();
        m0 += rows_pass;
        pass += 1;
    }
}
