//! Trellis widths as types, so one kernel body serves every expert width of a mixed-width layer (Inkling-2-Small's
//! E255 pack: K 1.5 to 4.0 in half-bit steps, one K per expert and projection). A grouped launch reads its place's
//! width code at run time and calls the body monomorphized for that width (`by_width!`); every arm is the body of a
//! uniform-width kernel, so an expert's bits do not depend on the other experts' widths.
//!
//! Width code here: b2 = 2 K (half-bit units; a 16x16 tile is 16 K int16 = 4 b2 u32 words). k-exl3's own width code
//! (`BITS` of its bodies: K, or 10 K for the half widths) is the type parameter of `Code`, whose calls are those of the
//! uniform kernels (`load_step`, `decode_lane_a`, `prefetch_steps`, `lane_first`), so its instructions are theirs.
//! The decode is exllamav3's EXL3 format (MIT, Copyright (c) 2025 Turboderp; see NOTICE), through k-exl3.

use crate::body::*;

/// One trellis width: tile size, the lane's stream position, the k-step loads and the lane decode.
pub trait Width {
    /// u32 words a 16x16 tile
    const TW: u32;
    /// stream words a lane loads a tile
    const LW: usize;
    /// The lane's (first word, bit offset) inside a tile.
    fn lane_start(ln: u32) -> (u32, u32);
    /// Pull this warp's first `steps` k steps into L2 (before the PDL wait).
    unsafe fn prefetch(tile: *const u32, stride_k: u32, steps: u32, ln: u32);
    /// Inside the k loop at step i of steps: body.rs's L2 look-ahead (1 bit and the half widths; nothing otherwise).
    unsafe fn prefetch_ahead(tile: *const u32, stride_k: u32, i: u32, steps: u32, ln: u32);
    /// One k step's words for this lane (8 tiles).
    unsafe fn load_step(step: *const u32, word: u32) -> [[u32; 3]; 8];
    /// The lane's tile as the mma A operand.
    fn decode_a(w: &[u32; 3], off: u32) -> [u32; 4];
}

/// A trellis width by k-exl3's width code CODE (K for the integer widths, 10 K for 1.5 / 2.5 / 3.5: body.rs `tw_of`,
/// `lane_first`), L stream words a lane: the calls of the uniform kernels.
pub struct Code<const CODE: u32, const L: usize>;

impl<const CODE: u32, const L: usize> Width for Code<CODE, L> {
    const TW: u32 = tw_of(CODE);
    const LW: usize = L;
    #[inline(always)]
    fn lane_start(ln: u32) -> (u32, u32) {
        let first = lane_first(CODE, ln);
        ((first >> 5) % tw_of(CODE), first & 31)
    }
    #[inline(always)]
    unsafe fn prefetch(tile: *const u32, stride_k: u32, steps: u32, ln: u32) {
        prefetch_steps::<CODE>(tile, stride_k, steps, ln)
    }
    #[inline(always)]
    unsafe fn prefetch_ahead(tile: *const u32, stride_k: u32, i: u32, steps: u32, ln: u32) {
        prefetch_ahead::<CODE>(tile, stride_k, i, steps, ln)
    }
    #[inline(always)]
    unsafe fn load_step(step: *const u32, word: u32) -> [[u32; 3]; 8] {
        load_step::<CODE, L>(step, word)
    }
    #[inline(always)]
    fn decode_a(w: &[u32; 3], off: u32) -> [u32; 4] {
        decode_lane_a::<CODE, L>(w, off)
    }
}

/// Width codes b2 = 2 K a mixed-width launch handles (E255: 1.5 to 4 bits in half-bit steps). The host refuses any
/// other (fe-moe `MIX_B2`).
pub const MIX_B2: [u32; 6] = [3, 4, 5, 6, 7, 8];

/// `$body` with the type `$w` bound to b2 code `$b2` (an unknown code runs nothing; the host never passes one).
macro_rules! by_width {
    ($b2:expr, $w:ident => $body:expr) => {
        match $b2 {
            3 => {
                type $w = crate::width::Code<15, 2>;
                $body
            }
            4 => {
                type $w = crate::width::Code<2, 2>;
                $body
            }
            5 => {
                type $w = crate::width::Code<25, 2>;
                $body
            }
            6 => {
                type $w = crate::width::Code<3, 2>;
                $body
            }
            7 => {
                type $w = crate::width::Code<35, 3>;
                $body
            }
            8 => {
                type $w = crate::width::Code<4, 2>;
                $body
            }
            _ => {}
        }
    };
}
pub(crate) use by_width;

/// `$body` with `$bits` / `$lw` bound to k-exl3's width code and stream words a lane for b2 code `$b2` (for bodies
/// generic over BITS, LW: the prompt tiles). Unknown codes run nothing.
macro_rules! by_code {
    ($b2:expr, $bits:ident, $lw:ident => $body:expr) => {
        match $b2 {
            3 => {
                const $bits: u32 = 15;
                const $lw: usize = 2;
                $body
            }
            4 => {
                const $bits: u32 = 2;
                const $lw: usize = 2;
                $body
            }
            5 => {
                const $bits: u32 = 25;
                const $lw: usize = 2;
                $body
            }
            6 => {
                const $bits: u32 = 3;
                const $lw: usize = 2;
                $body
            }
            7 => {
                const $bits: u32 = 35;
                const $lw: usize = 3;
                $body
            }
            8 => {
                const $bits: u32 = 4;
                const $lw: usize = 2;
                $body
            }
            _ => {}
        }
    };
}
pub(crate) use by_code;
