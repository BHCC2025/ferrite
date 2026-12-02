//! Prompt GEMM straight from the trellis: Y[m][n] = H(Xh[m][k] @ W_hat[k][n]) * svh / sqrt(128) for many rows
//! (prompt passes), the rotated fp16 inputs Xh from `exl3_rot_in`.
//!
//! Block tile 128 rows x 128 columns (one output Hadamard block), 8 warps; warp w owns the 16 columns of tile w
//! for all 128 rows: each k16 step it decodes its tile's 8 values a lane straight into the two B fragments (the
//! trellis is stored in fragment order, as the decode GEMV's v1 form uses it) and runs 8 m16 x 2 n8 mma with A
//! fragments from shared memory (ldmatrix). So every weight value is decoded once a block, for 128 rows. Xh tiles
//! (128 rows x 32 k) stream through a 3-stage cp.async ring; the weight words of the next k32 step are loaded into
//! registers a step ahead. The epilogue parks the 128 x 128 f32 tile in shared memory and finishes each row's
//! block (H over its 128 columns, * svh / sqrt(128), store / add) as the GEMV does.
//! Sums are in a different order than the decode GEMV's (fp32 tolerance, not its bits).
//!
//! The trellis decode is exllamav3's EXL3 format (MIT, Copyright (c) 2025 Turboderp), through util.rs and body.rs;
//! see NOTICE.

use crate::body::*;
use crate::ptile::*;
use kcommon::bid_x;

/// Row tiles a raster group (the grid is one dimension, ceil(m / 128) x n / 128 blocks)
const RASTER_GM: u32 = 4;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pgemm_body<const BITS: u32, const LW: usize, const FL: u32, const PF: u32>(
    xh: *const u16,
    trellis: *const u32,
    svh: *const u16,
    y: *mut u8,
    m: u32,
    n: u32,
    k: u32,
    y_mode: u32,
) {
    // grouped raster: GM row tiles swept across every column block before the next GM, so the resident blocks share
    // a few rotated-row tiles (fp16, the bigger operand at prompt sizes) and a few weight strips
    let (mt, nbs) = (m.div_ceil(BM), n / 128);
    let b = bid_x();
    let g0 = (b / (RASTER_GM * nbs)) * RASTER_GM;
    let gm = min_u(RASTER_GM, mt - g0);
    let inb = b - g0 * nbs;
    let m0 = (g0 + inb % gm) * BM;
    let nb = inb / gm;
    let tiles = trellis.add((nb * (k / 16) * 8 * tw_of(BITS)) as usize);
    let esz = if y_mode & 1 != 0 { 4 } else { 2 };
    pgemm_tile::<BITS, LW, FL, PF>(
        xh.add((m0 * k) as usize),
        min_u(BM, m - m0),
        k,
        tiles,
        svh,
        nb * 128,
        y.add((m0 * n * esz) as usize),
        n,
        y_mode,
    );
}

macro_rules! pgemm {
    ($name:ident, $bits:literal, $lw:literal, $fl:expr) => {
        pgemm!($name, $bits, $lw, $fl, 0);
    };
    ($name:ident, $bits:literal, $lw:literal, $fl:expr, $pf:literal) => {
        /// grid (ceil(m / 128) * n / 128), 256 threads, PGEMM_SMEM dynamic smem. k % 32 == 0. y_mode as the GEMV's
        /// (0 bf16, 1 f32, 2 bf16 +=, 3 f32 +=).
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh: *const u16,
            trellis: *const u32,
            svh: *const u16,
            y: *mut u8,
            m: u32,
            n: u32,
            k: u32,
            y_mode: u32,
        ) {
            pgemm_body::<$bits, $lw, { $fl }, $pf>(xh, trellis, svh, y, m, n, k, y_mode);
        }
    };
}

pgemm!(exl3_pgemm_b2, 2, 2, FLUSH);
pgemm!(exl3_pgemm_b3, 3, 2, FLUSH);
pgemm!(exl3_pgemm_b4, 4, 2, FLUSH);
pgemm!(exl3_pgemm_b5, 5, 3, FLUSH);
pgemm!(exl3_pgemm_b6, 6, 3, FLUSH);
pgemm!(exl3_pgemm_b8, 8, 3, FLUSH);
// one chain over all of K (fewer registers; ~10x the fp32 error, still far below bf16's): for the speed A/B
pgemm!(exl3_pgemmc_b2, 2, 2, 0);
pgemm!(exl3_pgemmc_b3, 3, 2, 0);
pgemm!(exl3_pgemmc_b4, 4, 2, 0);
pgemm!(exl3_pgemmc_b5, 5, 3, 0);
pgemm!(exl3_pgemmc_b6, 6, 3, 0);
pgemm!(exl3_pgemmc_b8, 8, 3, 0);
// the one-chain forms with the weight ring (4 TMA stages; up to 6 bits; dynamic smem PGEMM_SMEM_R)
pgemm!(exl3_pgemmcr_b2, 2, 2, 0, 262144);
pgemm!(exl3_pgemmcr_b3, 3, 2, 0, 262144);
pgemm!(exl3_pgemmcr_b4, 4, 2, 0, 262144);
pgemm!(exl3_pgemmcr_b5, 5, 3, 0, 262144);
pgemm!(exl3_pgemmcr_b6, 6, 3, 0, 262144);
// the TMA ring with its first copies after griddepcontrol.wait (diagnostic for the ring's hang)
pgemm!(exl3_pgemmcrw_b5, 5, 3, 0, 294912);
// the one-chain forms with the cp.async weight ring (4 stages; up to 6 bits; dynamic smem PGEMM_SMEM_C)
pgemm!(exl3_pgemmcc_b2, 2, 2, 0, 16777216);
pgemm!(exl3_pgemmcc_b3, 3, 2, 0, 16777216);
pgemm!(exl3_pgemmcc_b4, 4, 2, 0, 16777216);
pgemm!(exl3_pgemmcc_b5, 5, 3, 0, 16777216);
pgemm!(exl3_pgemmcc_b6, 6, 3, 0, 16777216);
// 1 bit and the half-integer widths 1.5 / 2.5 / 3.5 (width codes 1, 15, 25, 35; LW as the gemv8 forms of gemv.rs): the
// flushed, one-chain and cp.async-ring forms (a strip step at 3.5 bits is 1.75 KB, inside RING_STAGE)
pgemm!(exl3_pgemm_b1, 1, 2, FLUSH);
pgemm!(exl3_pgemm_b15, 15, 2, FLUSH);
pgemm!(exl3_pgemm_b25, 25, 2, FLUSH);
pgemm!(exl3_pgemm_b35, 35, 3, FLUSH);
pgemm!(exl3_pgemmc_b1, 1, 2, 0);
pgemm!(exl3_pgemmc_b15, 15, 2, 0);
pgemm!(exl3_pgemmc_b25, 25, 2, 0);
pgemm!(exl3_pgemmc_b35, 35, 3, 0);
pgemm!(exl3_pgemmcc_b1, 1, 2, 0, 16777216);
pgemm!(exl3_pgemmcc_b15, 15, 2, 0, 16777216);
pgemm!(exl3_pgemmcc_b25, 25, 2, 0, 16777216);
pgemm!(exl3_pgemmcc_b35, 35, 3, 0, 16777216);
