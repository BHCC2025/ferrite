//! Grouped linears: several EXL3 linears of one bit width and warp count (each its own input, output, K splits) in
//! one rotation launch and one GEMV launch, or (up to 8 rows) one launch of the fused-rotation GEMV (`exl3_ggemv8r_*`,
//! rotgemv.rs's body a member). Each member runs exactly its own `Linear` program (the v8 bodies with the
//! member's block index), so a member's bits equal its standalone `Linear::forward` with the same plan.
//! Descriptors (`Desc`, device memory, written once by fe-exl3's `LinearGroup`) carry the pointers.
//!
//! The GEMV bodies are body.rs's: the port of the TensorFold EXL3 linear (Apache-2.0, itself after exllamav3,
//! MIT); see NOTICE.

use crate::body::*;
use crate::util::*;
use kcommon::{bid_x, bid_y, lane, warp_id};

/// One member (112 bytes; fe-exl3 `group.rs` writes the same layout).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    pub x: *const u8,
    pub suh: *const u16,
    pub xh: *mut u16,
    pub trellis: *const u32,
    pub svh: *const u16,
    pub y: *mut u8,
    pub z: *mut f32,
    pub counters: *mut u32,
    pub n: u32,
    pub k: u32,
    pub sk: u32,
    pub y_mode: u32,
    pub x_f32: u32,
    /// first program of the member in the GEMV grid
    pub prog0: u32,
    pub stride_k: u32,
    pub stride_nb: u32,
    /// elements between x rows (k for a contiguous input)
    pub x_stride: u32,
    /// elements between y rows (n for a contiguous output)
    pub y_ld: u32,
    /// x starts at element m * x_mstride for an m-row call (a [members][rows][k] input whose blocks move with m)
    pub x_mstride: u32,
    pub _pad: u32,
}

/// Every member's xh = fp16(H(x * suh) / sqrt(128)) (exl3_rot_in's math): grid (kmax / 512, rows * members), 128 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn exl3_rot_many(desc: *const Desc, rows: u32) {
    pdl_trigger();
    pdl_wait();
    let j = bid_y() / rows;
    let row = bid_y() % rows;
    let d = *desc.add(j as usize);
    let blk = bid_x() * 4 + warp_id();
    if blk * 128 >= d.k {
        return;
    }
    let ln = lane();
    let c = blk * 128 + 4 * ln;
    let mut v = load4(d.x, d.x_f32, (rows * d.x_mstride + row * d.x_stride + c) as usize);
    let (s0, s1) = ldg_v2u(d.suh.add(c as usize) as *const u32);
    let (a, b) = h2_to_f32(s0);
    let (cc, dd) = h2_to_f32(s1);
    v[0] *= a;
    v[1] *= b;
    v[2] *= cc;
    v[3] *= dd;
    fwht128(&mut v, ln);
    let p = d.xh.add((row * d.k + c) as usize) as *mut u32;
    stg_v2u(p, f32x2_to_h2(v[0] * HAD_SCALE, v[1] * HAD_SCALE), f32x2_to_h2(v[2] * HAD_SCALE, v[3] * HAD_SCALE));
}

/// The member owning program `bx` and the program's block index inside it.
#[inline(always)]
unsafe fn member(desc: *const Desc, nlin: u32, bx: u32) -> (Desc, u32) {
    let mut j = 0;
    while j + 1 < nlin && (*desc.add((j + 1) as usize)).prog0 <= bx {
        j += 1;
    }
    let d = *desc.add(j as usize);
    (d, bx - d.prog0)
}

macro_rules! ggemv8 {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal, $g:literal) => {
        /// grid (sum of the members' n / 128 * sk), WK * 32 threads, the v8 form's dynamic smem.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(desc: *const Desc, nlin: u32, m: u32) {
            let (d, bid) = member(desc, nlin, bid_x());
            gemv8_body::<$bits, $wk, $lw, $g, 1>(
                d.xh, d.trellis, d.svh, d.y, d.z, d.counters, d.n, d.k, m, d.sk, d.y_mode, d.stride_k, d.stride_nb, bid, d.y_ld,
            );
        }
    };
}

macro_rules! ggemv8s {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal, $gs:literal) => {
        /// grid (sum of the members' n / 128 * sk), WK * 32 threads, the g5 / g6 dynamic smem.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(desc: *const Desc, nlin: u32, m: u32) {
            let (d, bid) = member(desc, nlin, bid_x());
            gemv8s_body::<$bits, $wk, $lw, $gs>(
                d.xh, d.trellis, d.svh, d.y, d.z, d.counters, d.n, d.k, m, d.sk, d.y_mode, d.stride_k, d.stride_nb, bid, d.y_ld,
            );
        }
    };
}

macro_rules! ggemv_family {
    ($b:literal, $lw:literal, $w:literal, $g1:ident, $g2:ident, $g3:ident, $g4:ident, $g5:ident, $g6:ident) => {
        ggemv8!($g1, $b, $w, $lw, 1);
        ggemv8!($g2, $b, $w, $lw, 2);
        ggemv8!($g3, $b, $w, $lw, 3);
        ggemv8!($g4, $b, $w, $lw, 4);
        ggemv8s!($g5, $b, $w, $lw, 1);
        ggemv8s!($g6, $b, $w, $lw, 2);
    };
}

// DeepSeek-V4.1's grouped attention linears are 5-bit (6 at layer 0 and in DSpark)
ggemv_family!(5, 3, 4, exl3_ggemv8_b5_w4_g1, exl3_ggemv8_b5_w4_g2, exl3_ggemv8_b5_w4_g3, exl3_ggemv8_b5_w4_g4, exl3_ggemv8_b5_w4_g5, exl3_ggemv8_b5_w4_g6);
ggemv_family!(5, 3, 8, exl3_ggemv8_b5_w8_g1, exl3_ggemv8_b5_w8_g2, exl3_ggemv8_b5_w8_g3, exl3_ggemv8_b5_w8_g4, exl3_ggemv8_b5_w8_g5, exl3_ggemv8_b5_w8_g6);
ggemv_family!(6, 3, 4, exl3_ggemv8_b6_w4_g1, exl3_ggemv8_b6_w4_g2, exl3_ggemv8_b6_w4_g3, exl3_ggemv8_b6_w4_g4, exl3_ggemv8_b6_w4_g5, exl3_ggemv8_b6_w4_g6);
ggemv_family!(6, 3, 8, exl3_ggemv8_b6_w8_g1, exl3_ggemv8_b6_w8_g2, exl3_ggemv8_b6_w8_g3, exl3_ggemv8_b6_w8_g4, exl3_ggemv8_b6_w8_g5, exl3_ggemv8_b6_w8_g6);

macro_rules! ggemv8r {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal) => {
        /// The fused-rotation GEMV a member (m <= 8, every member k / sk % 128 == 0): grid (sum of the members' n / 128 *
        /// sk), WK * 32 threads, dynamic smem WK * 8 * 512 + m * (max over the members of k / sk / 2 + 4) * 4 bytes.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(desc: *const Desc, nlin: u32, m: u32) {
            let (d, bid) = member(desc, nlin, bid_x());
            crate::rotgemv::gemv8r_body::<$bits, $wk, $lw>(
                d.x, d.x_f32, m * d.x_mstride, d.x_stride, d.suh, d.trellis, d.svh, d.y, d.z, d.counters, d.n, d.k, m,
                d.sk, d.y_mode, d.stride_k, d.stride_nb, d.y_ld, bid,
            );
        }
    };
}

ggemv8r!(exl3_ggemv8r_b4_w4, 4, 4, 2);
ggemv8r!(exl3_ggemv8r_b4_w8, 4, 8, 2);
ggemv8r!(exl3_ggemv8r_b5_w4, 5, 4, 3);
ggemv8r!(exl3_ggemv8r_b5_w8, 5, 8, 3);
ggemv8r!(exl3_ggemv8r_b6_w4, 6, 4, 3);
ggemv8r!(exl3_ggemv8r_b6_w8, 6, 8, 3);
