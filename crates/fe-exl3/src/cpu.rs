//! CPU reference: trellis decode (mul1), rotated-basis W_hat, original-basis W, and a reference linear.
//! Everything after the fp16 codebook output is computed in f64, so this is the ground truth the GPU
//! kernels are checked against.

use std::sync::OnceLock;

use crate::format::{tile_words_of, value_col, value_row, window_end, Exl3Tensor, MUL1};
use crate::half::{f16_fma, f16_to_f64, f64_to_bf16_torch};

pub const HAD_SCALE: f64 = 0.088_388_347_648_318_44; // 1 / sqrt(128)

/// The 16-bit trellis state of position `t` (0..256) of a tile of width code `bits` (crate::format): stream bits
/// [e - 16, e) with e = `window_end(bits, t)` ((t+1) K for the integer widths), cyclic over the tile's 256 K bits, most
/// significant first (u32 words, MSB = earliest bit).
pub fn tile_state(tile: &[u32], bits: u32, t: usize) -> u32 {
    let len = 32 * tile_words_of(bits);
    let start = (window_end(bits, t) + len - 16) % len;
    let mut s = 0u32;
    for b in 0..16 {
        let p = (start + b) % len;
        s = (s << 1) | ((tile[p / 32] >> (31 - (p % 32))) & 1);
    }
    s
}

fn mul1_table() -> &'static [u16; 1021] {
    static T: OnceLock<[u16; 1021]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u16; 1021];
        for (s, v) in t.iter_mut().enumerate() {
            // 0x6400 + byte sum as fp16 is 1024 + sum; times 1/147.7, minus 10.39, fp16 fma
            *v = f16_fma(0x6400 + s as u16, 0x1eee, 0xc931);
        }
        t
    })
}

/// mul1 codebook value (fp16 bits) of a 16-bit state.
#[inline]
pub fn decode_mul1(state: u32) -> u16 {
    let x = state.wrapping_mul(MUL1);
    let s = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24);
    mul1_table()[s as usize]
}

/// A 16x16 tile as fp16 bits, [row = k][col = n].
pub fn decode_tile(tile: &[u32], bits: u32) -> [[u16; 16]; 16] {
    let mut out = [[0u16; 16]; 16];
    for lane in 0..32 {
        for j in 0..8 {
            out[value_row(lane, j)][value_col(lane, j)] = decode_mul1(tile_state(tile, bits, lane * 8 + j));
        }
    }
    out
}

/// Rotated-basis W_hat columns n0..n0+ns as fp16 bits, row-major [k][ns] (exllamav3's `reconstruct`).
pub fn w_hat_f16(t: &Exl3Tensor, n0: usize, ns: usize) -> Vec<u16> {
    assert!(n0 % 16 == 0 && ns % 16 == 0 && n0 + ns <= t.n);
    let mut w = vec![0u16; t.k * ns];
    for kt in 0..t.k / 16 {
        for nt in 0..ns / 16 {
            let d = decode_tile(t.tile(kt, n0 / 16 + nt), t.bits);
            for r in 0..16 {
                w[(kt * 16 + r) * ns + nt * 16..][..16].copy_from_slice(&d[r]);
            }
        }
    }
    w
}

/// Unnormalized natural-order (Sylvester) Walsh-Hadamard transform of 128 values.
pub fn fwht128(v: &mut [f64]) {
    debug_assert_eq!(v.len(), 128);
    let mut h = 1;
    while h < 128 {
        for i in (0..128).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

/// Original-basis W rows r0..r0+128 (one Hadamard block), columns n0..n0+ns, f64 [128][ns].
pub fn weight_block_f64(t: &Exl3Tensor, r0: usize, n0: usize, ns: usize) -> Vec<f64> {
    assert!(r0 % 128 == 0 && n0 % 128 == 0 && ns % 128 == 0 && n0 + ns <= t.n);
    let mut w = vec![0f64; 128 * ns];
    for ktl in 0..8 {
        for nt in 0..ns / 16 {
            let d = decode_tile(t.tile(r0 / 16 + ktl, n0 / 16 + nt), t.bits);
            for r in 0..16 {
                for c in 0..16 {
                    w[(ktl * 16 + r) * ns + nt * 16 + c] = f16_to_f64(d[r][c]);
                }
            }
        }
    }
    // H over n within each row's 128-column blocks
    for row in w.chunks_exact_mut(ns) {
        for blk in row.chunks_exact_mut(128) {
            fwht128(blk);
        }
    }
    // H over k: butterflies between whole rows
    let mut h = 1;
    while h < 128 {
        for i in (0..128).step_by(2 * h) {
            for j in i..i + h {
                for c in 0..ns {
                    let (a, b) = (w[j * ns + c], w[(j + h) * ns + c]);
                    w[j * ns + c] = a + b;
                    w[(j + h) * ns + c] = a - b;
                }
            }
        }
        h *= 2;
    }
    for r in 0..128 {
        let su = f16_to_f64(t.suh[r0 + r]) * HAD_SCALE * HAD_SCALE;
        for c in 0..ns {
            w[r * ns + c] *= su * f16_to_f64(t.svh[n0 + c]);
        }
    }
    w
}

/// Output layout of a reconstructed weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// [k][n]: `y = x @ W` (exllamav3's layout)
    KN,
    /// [n][k]: the HF `weight` layout, out_features rows of in_features
    NK,
}

/// Original-basis W columns n0..n0+ns as bf16 bits (f64 math, rounded the way torch rounds f64 -> bf16).
pub fn weight_bf16(t: &Exl3Tensor, n0: usize, ns: usize, layout: Layout) -> Vec<u16> {
    let mut out = vec![0u16; t.k * ns];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let blocks = t.k / 128;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, Vec<u16>)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if b >= blocks {
                            break;
                        }
                        let w = weight_block_f64(t, b * 128, n0, ns);
                        mine.push((b, w.iter().map(|&v| f64_to_bf16_torch(v)).collect()));
                    }
                    mine
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (b, w) in parts.into_iter().flatten() {
        for r in 0..128 {
            for c in 0..ns {
                let v = w[r * ns + c];
                match layout {
                    Layout::KN => out[(b * 128 + r) * ns + c] = v,
                    Layout::NK => out[c * t.k + b * 128 + r] = v,
                }
            }
        }
    }
    out
}

/// Reference linear in f64: `y[m][n] = sum_k x[m][k] W[k][n]` via the factored form
/// `H(H(x * suh) @ W_hat) * svh / 128`. `x` is f64 [m][k], result f64 [m][n].
pub fn linear_f64(t: &Exl3Tensor, x: &[f64], m: usize) -> Vec<f64> {
    let (k, n) = (t.k, t.n);
    assert_eq!(x.len(), m * k);
    let mut xh = x.to_vec();
    for row in xh.chunks_exact_mut(k) {
        for (i, v) in row.iter_mut().enumerate() {
            *v *= f16_to_f64(t.suh[i]);
        }
        for blk in row.chunks_exact_mut(128) {
            fwht128(blk);
        }
    }
    let mut z = vec![0f64; m * n];
    for kt in 0..k / 16 {
        for nt in 0..n / 16 {
            let d = decode_tile(t.tile(kt, nt), t.bits);
            for r in 0..16 {
                for c in 0..16 {
                    let wv = f16_to_f64(d[r][c]);
                    for mi in 0..m {
                        z[mi * n + nt * 16 + c] += xh[mi * k + kt * 16 + r] * wv;
                    }
                }
            }
        }
    }
    for row in z.chunks_exact_mut(n) {
        for blk in row.chunks_exact_mut(128) {
            fwht128(blk);
        }
        for (i, v) in row.iter_mut().enumerate() {
            *v *= f16_to_f64(t.svh[i]) * HAD_SCALE * HAD_SCALE;
        }
    }
    z
}

/// The rotated input as the GPU stores it: fp16(H(x * suh) / sqrt(128)), f64 math, [m][k] fp16 bits.
pub fn rotate_input_ref(t: &Exl3Tensor, x: &[f64], m: usize) -> Vec<u16> {
    use crate::half::f64_to_f16;
    let k = t.k;
    assert_eq!(x.len(), m * k);
    let mut xh = x.to_vec();
    let mut out = Vec::with_capacity(m * k);
    for row in xh.chunks_exact_mut(k) {
        for (i, v) in row.iter_mut().enumerate() {
            *v *= f16_to_f64(t.suh[i]);
        }
        for blk in row.chunks_exact_mut(128) {
            fwht128(blk);
        }
        out.extend(row.iter().map(|v| f64_to_f16(*v * HAD_SCALE)));
    }
    out
}

/// Reference GEMV in f64 on fp16 rotated inputs `xh` [m][k] and a decoded W_hat (fp16 bits [k][nc]: the first
/// nc columns, from `w_hat_f16`): `y = H(xh @ W_hat) * svh / sqrt(128)`, [m][nc].
pub fn gemv_ref(t: &Exl3Tensor, w_hat: &[u16], nc: usize, xh: &[u16], m: usize) -> Vec<f64> {
    let (k, n) = (t.k, nc);
    assert_eq!(xh.len(), m * k);
    assert_eq!(w_hat.len(), k * n);
    let wf: Vec<f64> = w_hat.iter().map(|&h| f16_to_f64(h)).collect();
    let mut z = vec![0f64; m * n];
    for mi in 0..m {
        let zr = &mut z[mi * n..(mi + 1) * n];
        for kk in 0..k {
            let xv = f16_to_f64(xh[mi * k + kk]);
            if xv == 0.0 {
                continue;
            }
            let wr = &wf[kk * n..(kk + 1) * n];
            for (zv, wv) in zr.iter_mut().zip(wr) {
                *zv += xv * wv;
            }
        }
    }
    for row in z.chunks_exact_mut(n) {
        for blk in row.chunks_exact_mut(128) {
            fwht128(blk);
        }
        for (i, v) in row.iter_mut().enumerate() {
            *v *= f16_to_f64(t.svh[i]) * HAD_SCALE;
        }
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{code_from_tile_i16, is_half, ka, HALF_CODES};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// (KA, MASK) of a width code (exllamav3 `frac_k`; integer K: MASK 0).
    fn ka_mask(code: u32) -> (usize, u32) {
        if is_half(code) { (ka(code) as usize, 0xAAAA) } else { (code as usize, 0) }
    }

    // exllamav3 1.6.6 frac.cu, transliterated: D(i), S(i), the MSB-first ring window, pack_trellis_frac_kernel
    fn frac_d(i: usize, ka: usize, mask: u32) -> usize {
        ka + ((mask >> (i & 15)) & 1) as usize
    }
    fn frac_s(i: usize, ka: usize, mask: u32, bpb: usize) -> usize {
        let mut s = (i >> 4) * bpb;
        for j in 0..=(i & 15) {
            s += frac_d(j, ka, mask);
        }
        s
    }
    fn frac_window(words: &[u32], start: i64) -> u32 {
        let r = words.len() as i64 * 32;
        let start = start.rem_euclid(r) as usize;
        let (wi, o) = (start >> 5, start & 31);
        let v = ((words[wi] as u64) << 32) | words[(wi + 1) % words.len()] as u64;
        ((v >> (48 - o)) & 0xffff) as u32
    }
    fn frac_pack(idx: &[u16; 256], ka: usize, mask: u32, nw: usize) -> Vec<u32> {
        let mut words = vec![0u32; nw];
        let mut pos = 0;
        for (i, &x) in idx.iter().enumerate() {
            let d = frac_d(i, ka, mask);
            let v = x as u32 & ((1u32 << d) - 1);
            for b in (0..d).rev() {
                if (v >> b) & 1 != 0 {
                    words[pos >> 5] |= 1 << (31 - (pos & 31));
                }
                pos += 1;
            }
        }
        assert_eq!(pos, nw * 32);
        words
    }

    #[test]
    fn width_codes() {
        assert_eq!(code_from_tile_i16(16), Some(1));
        assert_eq!(code_from_tile_i16(24), Some(15));
        assert_eq!(code_from_tile_i16(40), Some(25));
        assert_eq!(code_from_tile_i16(56), Some(35));
        assert_eq!(code_from_tile_i16(96), Some(6));
        assert_eq!(code_from_tile_i16(128), Some(8));
        for bad in [0, 8, 72, 88, 136, 20, 144] {
            assert_eq!(code_from_tile_i16(bad), None, "{bad}");
        }
        for code in [1, 2, 3, 4, 5, 6, 7, 8, 15, 25, 35] {
            assert_eq!(32 * tile_words_of(code), (crate::format::bits_f(code) * 256.0) as usize);
            assert_eq!(window_end(code, 255), 32 * tile_words_of(code)); // the last window ends at the ring's end
        }
    }

    /// The decoder's windows against exllamav3's general rule (frac.cu: prefix sums of D(i) with MASK 0xAAAA for the
    /// half widths, MASK 0 for the integer ones), and the pack round trip: each window ends with the bits written for
    /// its position.
    #[test]
    fn windows_match_frac_rule() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for code in [1, 2, 3, 4, 5, 6, 8, 15, 25, 35] {
            let (ka, mask) = ka_mask(code);
            let bpb = 16 * ka + mask.count_ones() as usize;
            let nw = tile_words_of(code);
            assert_eq!(bpb * 16, nw * 32);
            for _ in 0..50 {
                let mut idx = [0u16; 256];
                for v in idx.iter_mut() {
                    *v = rng.next() as u16;
                }
                let words = frac_pack(&idx, ka, mask, nw);
                for (i, &x) in idx.iter().enumerate() {
                    let want = frac_window(&words, frac_s(i, ka, mask, bpb) as i64 - 16);
                    assert_eq!(tile_state(&words, code, i), want, "code {code} position {i}");
                    let d = frac_d(i, ka, mask);
                    assert_eq!(want & ((1 << d) - 1), x as u32 & ((1 << d) - 1), "code {code} position {i}: round trip");
                }
            }
        }
    }

    /// exllamav3 1.6.6 exl3_dq.cuh `dq8_half` (the GPU decode of the half widths), transliterated: a lane's 8 windows
    /// from two funnel shifts, equal to the CPU decoder's states.
    #[test]
    fn dq8_half_matches() {
        let fshift = |b: u32, a: u32, s: u32| ((((a as u64) << 32) | b as u64) >> s) as u32;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for code in HALF_CODES {
            let ka = ka(code) as usize;
            let bits2 = 2 * ka + 1;
            let words = 4 * bits2;
            let gspan = 18 + 3 * ka;
            for _ in 0..50 {
                let tile: Vec<u32> = (0..words).map(|_| rng.next() as u32).collect();
                for lane in 0..32 {
                    let t_offset = lane * 8;
                    let e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
                    let e3 = e7 - 2 * bits2;
                    let mut w = [0u32; 8];
                    for (e, base) in [(e7, 4), (e3, 0)] {
                        let (hi, lo) = ((e - 1) / 32, (e - gspan) / 32);
                        let s = ((hi + 1) * 32 - e) as u32;
                        let x = fshift(tile[hi % words], tile[lo % words], s);
                        w[base + 3] = x;
                        w[base + 2] = x >> (ka + 1);
                        w[base + 1] = w[base + 2] >> ka;
                        w[base] = w[base + 1] >> (ka + 1);
                    }
                    for j in 0..8 {
                        assert_eq!(w[j] & 0xffff, tile_state(&tile, code, t_offset + j), "code {code} lane {lane} value {j}");
                    }
                }
            }
        }
    }
}
