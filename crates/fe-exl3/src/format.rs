//! The EXL3 tensor format (exllamav3 1.6, mul1 codebook; the integer bit widths 1..8 and exllamav3 1.6.6's half-integer
//! widths 1.5 / 2.5 / 3.5). Format and decode after exllamav3 (MIT, Copyright (c) 2025 Turboderp; see NOTICE).
//!
//! A linear `y = x @ W` (W is [in = k, out = n], the transpose of the HF `weight`) is stored as
//! `W = diag(suh) . H_k . W_hat . H_n . diag(svh)` where H is block-diagonal of 128x128 Sylvester Hadamards
//! scaled by 1/sqrt(128), suh / svh are fp16 vectors (signs times scales), and W_hat is a trellis-coded fp16
//! matrix: `trellis` int16 [k/16, n/16, 16 K], one 16x16 tile per (k/16, n/16) cell, 256 values of a tile
//! in tensor-core fragment order (see `value_row` / `value_col`).
//!
//! Bit widths are carried as a *width code*: K itself for the integer widths 1..8, 10 K for the half-integer widths
//! (15, 25, 35). It is the `bits` field here, in `gpu::Exl3View` and in `linear::Linear`, and the `b{code}` of the
//! kernel names. A tile is a ring of 256 K bits (16 K int16); the 16-bit state of position t (0..256) is the window of
//! ring bits that ends at `window_end(code, t)`. Integer widths give every position K new bits. The half-integer
//! widths K = KA + 0.5 alternate KA and KA + 1 bits, the odd positions carrying the extra bit (exllamav3 `frac_k`:
//! MASK 0xAAAA; the decode is `exl3_dq.cuh` `dq8_half`, the general rule `frac.cu`).

use crate::st::Checkpoint;
use crate::{Error, Result};

/// The mul1 codebook's multiplier (`.mul1` scalar in the checkpoint).
pub const MUL1: u32 = 0x83DC_D12D;

/// The half-integer width codes (1.5, 2.5, 3.5 bits).
pub const HALF_CODES: [u32; 3] = [15, 25, 35];

/// Whether `code` is a half-integer width.
pub const fn is_half(code: u32) -> bool {
    code >= 10
}

/// The integer part of the width (K for the integer widths).
pub const fn ka(code: u32) -> u32 {
    if is_half(code) { code / 10 } else { code }
}

/// 2 K: ring bits per two positions.
pub const fn k2(code: u32) -> u32 {
    if is_half(code) { 2 * ka(code) + 1 } else { 2 * code }
}

/// Whether `code` is a width this crate decodes: 1..8, 15, 25, 35.
pub const fn valid_code(code: u32) -> bool {
    matches!(code, 1..=8 | 15 | 25 | 35)
}

/// The width code of a trellis with `w` int16 a tile (`trellis.shape[2]` = 16 K), if supported.
pub fn code_from_tile_i16(w: usize) -> Option<u32> {
    match (w / 16, w % 16) {
        (k @ 1..=8, 0) => Some(k as u32),
        (ka @ 1..=3, 8) => Some(10 * ka as u32 + 5),
        _ => None,
    }
}

/// u32 words of a 16x16 tile (256 K bits).
pub const fn tile_words_of(code: u32) -> usize {
    4 * k2(code) as usize
}

/// The ring bit where position t's (0..256) 16-bit window ends: (t + 1) K for the integer widths; for KA + 0.5 the sum
/// of the positions' widths up to t, KA at even positions and KA + 1 at odd ones.
pub const fn window_end(code: u32, t: usize) -> usize {
    if is_half(code) {
        let (a, b2) = (ka(code) as usize, k2(code) as usize);
        (t / 2) * b2 + a + (t & 1) * (a + 1)
    } else {
        (t + 1) * code as usize
    }
}

/// The width in bits as a float (1.5 for code 15).
pub fn bits_f(code: u32) -> f64 {
    k2(code) as f64 / 2.0
}

#[derive(Clone)]
pub struct Exl3Tensor {
    pub name: String,
    /// in_features (rows of W, multiple of 128 here).
    pub k: usize,
    /// out_features (columns of W).
    pub n: usize,
    /// The width code (see the module doc): K for integer widths, 10 K for 1.5 / 2.5 / 3.5.
    pub bits: u32,
    /// Trellis as little-endian u32 words: tile (kt, nt) is words `[(kt * n/16 + nt) * tw ..][.. tw]`, tw =
    /// `tile_words_of(bits)` (8 K).
    pub trellis: Vec<u32>,
    /// fp16 bits [k]
    pub suh: Vec<u16>,
    /// fp16 bits [n]
    pub svh: Vec<u16>,
}

impl Exl3Tensor {
    /// Load `base` (e.g. `model.language_model.layers.0.mlp.up_proj`); the width comes from the trellis shape (16 K
    /// int16 a tile: integer K 1..8, or 1.5 / 2.5 / 3.5).
    pub fn load(ck: &Checkpoint, base: &str) -> Result<Self> {
        let tn = format!("{base}.trellis");
        let info = ck.info(&tn)?.clone();
        if info.shape.len() != 3 {
            return Err(Error::msg(format!("{tn}: shape {:?}", info.shape)));
        }
        let (kt, nt, w) = (info.shape[0], info.shape[1], info.shape[2]);
        let Some(bits) = code_from_tile_i16(w) else {
            return Err(Error::msg(format!("{tn}: {w} int16 a tile is not a supported width (16 K: K 1..8, 1.5, 2.5, 3.5)")));
        };
        let mul = ck.read_u32(&format!("{base}.mul1"))?;
        if mul.first() != Some(&MUL1) {
            return Err(Error::msg(format!("{base}: codebook is not mul1 ({mul:?})")));
        }
        let trellis = ck.read_u32(&tn)?;
        let suh = ck.read_u16(&format!("{base}.suh"))?;
        let svh = ck.read_u16(&format!("{base}.svh"))?;
        let (k, n) = (kt * 16, nt * 16);
        if suh.len() != k || svh.len() != n {
            return Err(Error::msg(format!("{base}: suh {} svh {} for {k}x{n}", suh.len(), svh.len())));
        }
        Ok(Self { name: base.to_string(), k, n, bits, trellis, suh, svh })
    }

    /// u32 words per 16x16 tile.
    pub fn tile_words(&self) -> usize {
        tile_words_of(self.bits)
    }

    pub fn tile(&self, kt: usize, nt: usize) -> &[u32] {
        let tw = self.tile_words();
        let i = (kt * (self.n / 16) + nt) * tw;
        &self.trellis[i..i + tw]
    }

    /// The trellis in the "strips" layout [n/128][k/16][8][tw]: each 128-column block's whole K range is one
    /// contiguous stream (decode reads long sequential runs instead of 256*bits-byte pieces n/16 tiles apart).
    pub fn strips(&self) -> Vec<u32> {
        let tw = self.tile_words();
        let (kt, nt) = (self.k / 16, self.n / 16);
        let mut out = vec![0u32; self.trellis.len()];
        for b in 0..nt / 8 {
            for t in 0..kt {
                let dst = (b * kt + t) * 8 * tw;
                let src = (t * nt + b * 8) * tw;
                out[dst..dst + 8 * tw].copy_from_slice(&self.trellis[src..src + 8 * tw]);
            }
        }
        out
    }

    /// Tensor-parallel column slice: the concatenation of output-column ranges `[n0, n1)` (each 128-aligned:
    /// the output Hadamard works on 128-column blocks, so a slice is an exact EXL3 tensor of its own).
    /// `y_slice = x @ W[:, ranges]`.
    pub fn slice_cols(&self, ranges: &[(usize, usize)]) -> Result<Self> {
        let tw = self.tile_words();
        let nt = self.n / 16;
        let mut cols = 0;
        for &(a, b) in ranges {
            if a % 128 != 0 || b % 128 != 0 || a >= b || b > self.n {
                return Err(Error::msg(format!("{}: column range {a}..{b} not 128-aligned in 0..{}", self.name, self.n)));
            }
            cols += b - a;
        }
        let mut trellis = Vec::with_capacity(self.k / 16 * cols / 16 * tw);
        for kt in 0..self.k / 16 {
            for &(a, b) in ranges {
                trellis.extend_from_slice(&self.trellis[(kt * nt + a / 16) * tw..(kt * nt + b / 16) * tw]);
            }
        }
        let mut svh = Vec::with_capacity(cols);
        for &(a, b) in ranges {
            svh.extend_from_slice(&self.svh[a..b]);
        }
        Ok(Self { name: format!("{}[cols]", self.name), k: self.k, n: cols, bits: self.bits, trellis, suh: self.suh.clone(), svh })
    }

    /// Tensor-parallel row (input) slice `[k0, k1)`, 128-aligned: `y_partial = x[:, k0..k1] @ W[k0..k1, :]`, and
    /// the partials of all ranks sum to the full output (the output rotation is linear, so each partial is
    /// already in the original basis).
    pub fn slice_rows(&self, k0: usize, k1: usize) -> Result<Self> {
        if k0 % 128 != 0 || k1 % 128 != 0 || k0 >= k1 || k1 > self.k {
            return Err(Error::msg(format!("{}: row range {k0}..{k1} not 128-aligned in 0..{}", self.name, self.k)));
        }
        let row_words = self.n / 16 * self.tile_words();
        let trellis = self.trellis[k0 / 16 * row_words..k1 / 16 * row_words].to_vec();
        Ok(Self {
            name: format!("{}[rows {k0}..{k1}]", self.name),
            k: k1 - k0,
            n: self.n,
            bits: self.bits,
            trellis,
            suh: self.suh[k0..k1].to_vec(),
            svh: self.svh.clone(),
        })
    }

    /// `W | W | .. | W` (`times` copies side by side, n * times columns): an exact linear whose decode launch has the
    /// program count of `times` matrices of this shape in one grid (the grouped MoE's experts, for benchmarks).
    pub fn repeat_cols(&self, times: usize) -> Self {
        let tw = self.tile_words();
        let row = self.n / 16 * tw;
        let mut trellis = Vec::with_capacity(self.trellis.len() * times);
        for kt in 0..self.k / 16 {
            for _ in 0..times {
                trellis.extend_from_slice(&self.trellis[kt * row..(kt + 1) * row]);
            }
        }
        let svh = (0..times).flat_map(|_| self.svh.iter().copied()).collect();
        Self { name: format!("{}[x{times}]", self.name), k: self.k, n: self.n * times, bits: self.bits, trellis, suh: self.suh.clone(), svh }
    }

    /// This rank's slice under a tensor-parallel split (`crate::tp`).
    pub fn split(self, s: &crate::tp::Split) -> Result<Self> {
        match s {
            crate::tp::Split::Cols(r) => self.slice_cols(r),
            crate::tp::Split::Rows(a, b) => self.slice_rows(*a, *b),
            crate::tp::Split::Replicate => Ok(self),
        }
    }

    /// Trellis bytes (the decode working set).
    pub fn trellis_bytes(&self) -> usize {
        self.trellis.len() * 4
    }
}

/// Every EXL3 linear base name in a checkpoint (tensors with a `.trellis`), sorted.
pub fn exl3_bases(ck: &Checkpoint) -> Vec<String> {
    let mut v: Vec<String> =
        ck.tensors.keys().filter_map(|k| k.strip_suffix(".trellis").map(|s| s.to_string())).collect();
    v.sort();
    v
}

/// Row (k within the tile) of value `j` (0..8) decoded by lane `lane` (0..32): the mma B-fragment layout.
#[inline(always)]
pub const fn value_row(lane: usize, j: usize) -> usize {
    2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1)
}

/// Column (n within the tile) of value `j` decoded by lane `lane`.
#[inline(always)]
pub const fn value_col(lane: usize, j: usize) -> usize {
    (lane >> 2) + 8 * (j >> 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(k: usize, n: usize, bits: u32) -> Exl3Tensor {
        let tw = 8 * bits as usize;
        let trellis = (0..k / 16 * n / 16 * tw).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
        let suh = (0..k).map(|i| 0x3c00 | (i as u16 & 0x3ff)).collect();
        let svh = (0..n).map(|i| 0xbc00 | (i as u16 & 0x3ff)).collect();
        Exl3Tensor { name: "t".into(), k, n, bits, trellis, suh, svh }
    }

    #[test]
    fn slices_keep_tiles() {
        let t = synthetic(256, 512, 3);
        let c = t.slice_cols(&[(128, 256), (384, 512)]).unwrap();
        assert_eq!((c.k, c.n), (256, 256));
        for kt in 0..16 {
            assert_eq!(c.tile(kt, 0), t.tile(kt, 8));
            assert_eq!(c.tile(kt, 8), t.tile(kt, 24));
        }
        assert_eq!(&c.svh[..128], &t.svh[128..256]);
        let r = t.slice_rows(128, 256).unwrap();
        assert_eq!((r.k, r.n), (128, 512));
        assert_eq!(r.tile(0, 5), t.tile(8, 5));
        assert_eq!(&r.suh[..], &t.suh[128..256]);
        assert!(t.slice_cols(&[(0, 100)]).is_err());
        assert!(t.slice_rows(64, 128).is_err());
    }

    #[test]
    fn strips_layout() {
        let t = synthetic(256, 256, 2);
        let s = t.strips();
        let tw = t.tile_words();
        // strips [n/128][k/16][8][tw]: block b, k tile kt, tile j = stored tile (kt, 8b + j)
        for b in 0..2 {
            for kt in 0..16 {
                for j in 0..8 {
                    let at = ((b * 16 + kt) * 8 + j) * tw;
                    assert_eq!(&s[at..at + tw], t.tile(kt, 8 * b + j));
                }
            }
        }
    }
}
