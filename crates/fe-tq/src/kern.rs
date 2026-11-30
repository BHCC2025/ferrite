//! AVX2 kernels for the t format, following the canonical arithmetic (ARITH.md, scalar text in [`crate::spec`]).
//!
//! [`gemv`] computes `out[r][i] = sum_j w[i][j] * x[r][j]` for R int8-quantised activation rows over a range of
//! weight rows. Per superblock of 256 weights and per activation row it forms the exact integer
//! `P = sum_j (q_j - 2^(B-1)) * sc_g(j) * x_j` (an int32 vector of 8 partial sums, summed to one int32), and the
//! row's float accumulator takes one step `acc = fma(f32(P), D * dx, acc)` per superblock, in superblock order.
//! The R accumulators are the lanes of one vector, so a row's bits do not depend on the other rows of the call.
//!
//! Structure (from the k-format study): the eight 32-weight chunks of a superblock are unrolled with constant
//! shifts, a chunk is unpacked once and used by all rows, the group scale rides on the one `madd_epi16` per chunk,
//! and the sums of x for the `- 2^(B-1)` term are computed once per activation instead of once per call.
use crate::mem::ABuf;
use crate::{Fmt, HID, INTER, RMAX};
use std::arch::x86_64::*;

/// Scale table: `sc = TAB[code]`.
pub const TAB: [i8; 16] = [-12, -11, -10, -9, -8, -7, -6, -5, 5, 6, 7, 8, 9, 10, 11, 12];

/// A range of weight rows of one matrix: `rows` rows of `nsb` superblocks. `q` is `[rows][nsb][B*32]` bytes, `meta`
/// `[rows][nsb][2 + 128/G]` bytes. 16 bytes after the end of `meta` must be readable.
#[derive(Clone, Copy)]
pub struct MatRows {
    pub q: *const u8,
    pub meta: *const u8,
    pub rows: usize,
    pub nsb: usize,
}

/// Up to RMAX quantised activation rows, as pointers (so a call can take any subset of the rows of an [`Act`]).
/// Per row: `xq` K int8 values, `dx` one step per superblock, `sx16` 16 and `sx8` 32 sums of x per superblock in
/// the lane order the kernel multiplies them by the scales (g16/g32 and g8).
#[derive(Clone, Copy)]
pub struct ActRows {
    pub xq: [*const i8; RMAX],
    pub dx: [*const f32; RMAX],
    pub sx16: [*const i16; RMAX],
    pub sx8: [*const i16; RMAX],
}

/// Quantised activations of up to RMAX rows of `k` values: int8 per value with one float step per 256 values.
pub struct Act {
    pub k: usize,
    xq: ABuf<i8>,
    dx: ABuf<f32>,
    sx16: ABuf<i16>,
    sx8: ABuf<i16>,
}

impl Act {
    pub fn new(k: usize) -> Act {
        assert!(k % 256 == 0);
        let nsb = k / 256;
        Act { k, xq: ABuf::new(RMAX * k), dx: ABuf::new(RMAX * nsb.next_multiple_of(16)), sx16: ABuf::new(RMAX * nsb * 16), sx8: ABuf::new(RMAX * nsb * 32) }
    }

    fn dx_stride(&self) -> usize {
        (self.k / 256).next_multiple_of(16)
    }

    /// Takes activations that are already quantised: `rows` rows of `k` int8 codes and `k / 256` steps per row.
    pub fn set_codes(&mut self, xq: &[i8], dx: &[f32], rows: usize) {
        let nsb = self.k / 256;
        assert!(rows <= RMAX && xq.len() >= rows * self.k && dx.len() >= rows * nsb);
        unsafe { self.set_codes_avx2(xq, dx, rows) }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn set_codes_avx2(&mut self, xq: &[i8], dx: &[f32], rows: usize) {
        let nsb = self.k / 256;
        {
            std::ptr::copy_nonoverlapping(xq.as_ptr(), self.xq.ptr(), rows * self.k);
            for r in 0..rows {
                std::ptr::copy_nonoverlapping(dx.as_ptr().add(r * nsb), self.dx.ptr().add(r * self.dx_stride()), nsb);
                for s in 0..nsb {
                    sums_block(self.xq.ptr().add(r * self.k + s * 256), self.sx16.ptr().add((r * nsb + s) * 16), self.sx8.ptr().add((r * nsb + s) * 32));
                }
            }
        }
    }

    /// [`Act::set_codes`] for superblock `s` alone, of `rows` rows (`xq` `[rows][k]`, `dx` `[rows][k / 256]`). Takes
    /// `&self`: threads may fill different superblocks of the same `Act` at the same time.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn set_block(&self, xq: *const i8, dx: *const f32, rows: usize, s: usize) {
        self.set_block_s(xq, self.k, dx, self.k / 256, rows, s)
    }

    /// [`Act::set_block`] with the source rows `xs` bytes (codes) and `ds` floats (steps) apart, e.g. the activation
    /// records of the card's mailbox (codes then steps in one record a row).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn set_block_s(&self, xq: *const i8, xs: usize, dx: *const f32, ds: usize, rows: usize, s: usize) {
        let nsb = self.k / 256;
        for r in 0..rows {
            let q = self.xq.ptr().add(r * self.k + s * 256);
            std::ptr::copy_nonoverlapping(xq.add(r * xs + s * 256), q, 256);
            *self.dx.ptr().add(r * self.dx_stride() + s) = std::ptr::read_unaligned(dx.add(r * ds + s));
            sums_block(q, self.sx16.ptr().add((r * nsb + s) * 16), self.sx8.ptr().add((r * nsb + s) * 32));
        }
    }

    /// Software prefetch (into L2) of the first `rows` rows: codes, steps and sums. The executor uses it for the next
    /// pick's h, whose 8 superblocks are written by 8 different nodes (otherwise a chain of remote cache misses at the
    /// start of the pick's down rows).
    pub fn prefetch(&self, rows: usize) {
        let nsb = self.k / 256;
        let pf = |p: *const u8, n: usize| {
            let mut o = 0;
            while o < n {
                unsafe { _mm_prefetch::<_MM_HINT_T1>(p.add(o) as *const i8) };
                o += 64;
            }
        };
        pf(self.xq.ptr() as *const u8, rows * self.k);
        pf(self.dx.ptr() as *const u8, rows * self.dx_stride() * 4);
        pf(self.sx16.ptr() as *const u8, rows * nsb * 32);
        pf(self.sx8.ptr() as *const u8, rows * nsb * 64);
    }

    /// Quantises `rows` rows of `k` floats.
    pub fn quant(&mut self, x: &[f32], rows: usize) {
        assert!(rows <= RMAX && x.len() >= rows * self.k);
        for r in 0..rows {
            for s in 0..self.k / 256 {
                unsafe { self.quant_block(r, s, x.as_ptr().add(r * self.k + s * 256)) }
            }
        }
    }

    /// Quantises superblock `s` of row `r` from 256 floats at `v`. Takes `&self`: threads may fill different
    /// superblocks of the same `Act` at the same time.
    pub unsafe fn quant_block(&self, r: usize, s: usize, v: *const f32) {
        let nsb = self.k / 256;
        let q = self.xq.ptr().add(r * self.k + s * 256);
        let d = quant_block(v, q);
        sums_block(q, self.sx16.ptr().add((r * nsb + s) * 16), self.sx8.ptr().add((r * nsb + s) * 32));
        *self.dx.ptr().add(r * self.dx_stride() + s) = d;
    }

    /// The rows whose bit is set in `mask`, in rising order.
    pub fn rows(&self, mask: u8) -> ActRows {
        let nsb = self.k / 256;
        let mut a = ActRows { xq: [self.xq.ptr(); RMAX], dx: [self.dx.ptr(); RMAX], sx16: [self.sx16.ptr(); RMAX], sx8: [self.sx8.ptr(); RMAX] };
        let mut k = 0;
        for r in 0..RMAX {
            if mask >> r & 1 == 1 {
                unsafe {
                    a.xq[k] = self.xq.ptr().add(r * self.k);
                    a.dx[k] = self.dx.ptr().add(r * self.dx_stride());
                    a.sx16[k] = self.sx16.ptr().add(r * nsb * 16);
                    a.sx8[k] = self.sx8.ptr().add(r * nsb * 32);
                }
                k += 1;
            }
        }
        a
    }

    pub fn xq_row(&self, r: usize) -> &[i8] {
        &self.xq.as_slice()[r * self.k..(r + 1) * self.k]
    }

    pub fn dx_row(&self, r: usize) -> &[f32] {
        &self.dx.as_slice()[r * self.dx_stride()..r * self.dx_stride() + self.k / 256]
    }
}

/// Quantises 256 floats: `d = max|v| / 127`, `q = round(v * (1 / d))` (round to nearest even, the current rounding
/// mode). Returns d. ARITH.md section 1.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn quant_block(v: *const f32, q: *mut i8) -> f32 {
    let sign = _mm256_set1_ps(-0.0);
    let mut m = _mm256_setzero_ps();
    for j in 0..32 {
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(v.add(j * 8))));
    }
    let m1 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
    let m1 = _mm_max_ps(m1, _mm_movehl_ps(m1, m1));
    let am = _mm_cvtss_f32(_mm_max_ss(m1, _mm_movehdup_ps(m1)));
    let d = am / 127.0f32;
    let id = if d != 0.0 { 1.0f32 / d } else { 0.0 };
    let idv = _mm256_set1_ps(id);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for c in 0..8usize {
        let p = v.add(c * 32);
        let a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), idv));
        let b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(8)), idv));
        let e = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(16)), idv));
        let f = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(24)), idv));
        let b8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(e, f)), order);
        _mm256_storeu_si256(q.add(c * 32) as *mut __m256i, b8);
    }
    d
}

/// The sums of one block of 256 codes the kernel multiplies by the group scales (its own bookkeeping; exact).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn sums_block(q: *const i8, sx16: *mut i16, sx8: *mut i16) {
    let one8 = _mm256_set1_epi8(1);
    let one16 = _mm256_set1_epi16(1);
    for c in 0..8usize {
        let b8 = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
        // sums of 4 codes (8 x int32), then of 8: lanes [s0, s1, s0, s1 | s2, s3, s2, s3]
        let s4 = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, b8), one16);
        let s8 = _mm256_hadd_epi32(s4, s4);
        let w = _mm256_packs_epi32(s8, s8);
        let (lo, hi) = (_mm256_castsi256_si128(w), _mm256_extracti128_si256::<1>(w));
        let o = 16 * (c / 4) + 2 * (c & 3);
        (sx8.add(o) as *mut i32).write_unaligned(_mm_cvtsi128_si32(lo));
        (sx8.add(o + 8) as *mut i32).write_unaligned(_mm_cvtsi128_si32(hi));
        *sx16.add(c) = _mm_cvtsi128_si32(_mm_hadd_epi16(lo, lo)) as i16;
        *sx16.add(8 + c) = _mm_cvtsi128_si32(_mm_hadd_epi16(hi, hi)) as i16;
    }
}

/// The lane sums of four int32 vectors as one 4 x int32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn sum4(a: __m256i, b: __m256i, c: __m256i, d: __m256i) -> __m128i {
    let h = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn h2f(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

/// One output row pointer per activation row: activation row r of weight row i goes to `outp[r][i]`.
pub type Outs = [*mut f32; RMAX];

/// `outp[r] = out + r * stride`.
pub fn outs(out: *mut f32, stride: usize) -> Outs {
    std::array::from_fn(|r| out.wrapping_add(r * stride))
}

/// The kernel for one format (B bits, groups of G) and R activation rows. `outp[r][i]` for weight row i.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv<const B: usize, const G: usize, const R: usize>(m: &MatRows, a: &ActRows, outp: &Outs) {
    let (qsb, msb, nsb) = (B * 32, 2 + 128 / G, m.nsb);
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let b2 = _mm256_set1_epi8(4);
    let m4x = _mm_set1_epi8(15);
    let tab = _mm_loadu_si128(TAB.as_ptr() as *const __m128i);
    let shb = _mm_cvtsi32_si128(B as i32 - 1);
    let xq = a.xq;
    // activation steps by superblock, one lane per activation row
    let mut dxt = [[0f32; 8]; 32];
    assert!(nsb <= 32);
    for s in 0..nsb {
        for r in 0..R {
            dxt[s][r] = *a.dx[r].add(s);
        }
    }
    let zero = _mm256_setzero_si256();
    // -(2^(B-1)) * sums of x per row and superblock, int16 (as in gemvl)
    let mut nsx: A32<[[[i16; 32]; 32]; R]> = A32([[[0; 32]; 32]; R]);
    for r in 0..R {
        for s in 0..nsb {
            let d = nsx.0[r][s].as_mut_ptr() as *mut __m256i;
            if G == 8 {
                let p = a.sx8[r].add(s * 32) as *const __m256i;
                _mm256_store_si256(d, _mm256_sub_epi16(zero, _mm256_sll_epi16(_mm256_loadu_si256(p), shb)));
                _mm256_store_si256(d.add(1), _mm256_sub_epi16(zero, _mm256_sll_epi16(_mm256_loadu_si256(p.add(1)), shb)));
            } else {
                let p = a.sx16[r].add(s * 16) as *const __m256i;
                _mm256_store_si256(d, _mm256_sub_epi16(zero, _mm256_sll_epi16(_mm256_loadu_si256(p), shb)));
            }
        }
    }
    let ix = idx_ptr(G == 8);
    for i in 0..m.rows {
        let qr = m.q.add(i * nsb * qsb);
        let mr = m.meta.add(i * nsb * msb);
        let mut acc = _mm256_setzero_ps();
        for s in 0..nsb {
            let qb = qr.add(s * qsb);
            let ms = mr.add(s * msb);
            let d = h2f(std::ptr::read_unaligned(ms as *const u16));
            // group scales as 16 x int16: (sa, sb8) for G = 8 (chunks 0-3, 4-7), sa alone otherwise (element c of each lane serves chunk c)
            let (sa, sb8) = if G == 8 {
                let v = _mm_loadu_si128(ms.add(2) as *const __m128i);
                (_mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(v, m4x))), _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16::<4>(v), m4x))))
            } else {
                let v = _mm_loadl_epi64(ms.add(2) as *const __m128i);
                let lo = _mm_and_si128(v, m4x);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), m4x);
                if G == 32 {
                    let t = _mm_shuffle_epi8(tab, _mm_unpacklo_epi8(lo, hi));
                    (_mm256_cvtepi8_epi16(_mm_unpacklo_epi64(t, t)), _mm256_setzero_si256())
                } else {
                    (_mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_unpacklo_epi64(lo, hi))), _mm256_setzero_si256())
                }
            };
            // ai[r]: 8 partial sums of P; starts at the - 2^(B-1) * sum(sc * x) term (sums pre-multiplied per call)
            let mut ai = [zero; R];
            for r in 0..R {
                let np = nsx.0[r][s].as_ptr() as *const __m256i;
                ai[r] = if G == 8 {
                    _mm256_add_epi32(_mm256_madd_epi16(sa, _mm256_load_si256(np)), _mm256_madd_epi16(sb8, _mm256_load_si256(np.add(1))))
                } else {
                    _mm256_madd_epi16(sa, _mm256_load_si256(np))
                };
            }
            macro_rules! chunk {
                ($c:literal) => {{
                    let w = if B == 4 {
                        let v = _mm256_loadu_si256(qb.add(($c >> 1) * 32) as *const __m256i);
                        if $c & 1 == 1 { _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4) } else { _mm256_and_si256(v, m4) }
                    } else {
                        let v = _mm256_loadu_si256(qb.add(($c >> 2) * 32) as *const __m256i);
                        let lo = if $c & 3 != 0 { _mm256_and_si256(_mm256_srli_epi16::<{ 2 * ($c & 3) }>(v), m2) } else { _mm256_and_si256(v, m2) };
                        if B == 2 {
                            lo
                        } else {
                            let h = _mm256_loadu_si256(qb.add(64) as *const __m256i);
                            let h = if $c > 2 {
                                _mm256_srli_epi16::<{ if $c > 2 { $c - 2 } else { 0 } }>(h)
                            } else if $c == 2 {
                                h
                            } else {
                                _mm256_slli_epi16::<{ if $c < 2 { 2 - $c } else { 0 } }>(h)
                            };
                            _mm256_or_si256(lo, _mm256_and_si256(h, b2))
                        }
                    };
                    let scg = _mm256_shuffle_epi8(if G == 8 && $c >= 4 { sb8 } else { sa }, _mm256_load_si256(ix.add($c)));
                    let xo = s * 256 + $c * 32;
                    for r in 0..R {
                        ai[r] = _mm256_add_epi32(ai[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_loadu_si256(xq[r].add(xo) as *const __m256i)), scg));
                    }
                }};
            }
            chunk!(0);
            chunk!(1);
            chunk!(2);
            chunk!(3);
            chunk!(4);
            chunk!(5);
            chunk!(6);
            chunk!(7);
            // P of every row as one int32 lane each, then one float step for all rows
            let g = |r: usize| if r < R { ai[r] } else { zero };
            let p = if R == 1 {
                let x = _mm_add_epi32(_mm256_castsi256_si128(ai[0]), _mm256_extracti128_si256::<1>(ai[0]));
                let x = _mm_add_epi32(x, _mm_shuffle_epi32::<0x4E>(x));
                _mm256_castsi128_si256(_mm_add_epi32(x, _mm_shuffle_epi32::<0xB1>(x)))
            } else if R == 2 {
                let h = _mm256_hadd_epi32(ai[0], g(1));
                let x = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
                _mm256_castsi128_si256(_mm_hadd_epi32(x, x))
            } else {
                let lo = sum4(g(0), g(1), g(2), g(3));
                let hi = if R > 4 { sum4(g(4), g(5), g(6), g(7)) } else { _mm_setzero_si128() };
                _mm256_set_m128i(hi, lo)
            };
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(_mm256_set1_ps(d), _mm256_loadu_ps(dxt[s].as_ptr())), acc);
        }
        let mut o = [0f32; 8];
        _mm256_storeu_ps(o.as_mut_ptr(), acc);
        for r in 0..R {
            *outp[r].add(i) = o[r];
        }
    }
}


/// Per-chunk scale shuffles as data. Loaded through a pointer the compiler cannot see through, so each is one
/// `vpshufb` (as constants LLVM lowers them to a pshuflw / pshufhw + pshufd pair).
#[repr(align(32))]
struct Idx([[u8; 32]; 8]);

const fn idx(g8: bool) -> Idx {
    let mut t = [[0u8; 32]; 8];
    let mut c = 0;
    while c < 8 {
        let mut j = 0;
        while j < 32 {
            let k = j & 15;
            t[c][j] = if g8 { (4 * (c & 3) + if k < 8 { 0 } else { 2 } + (k & 1)) as u8 } else { (2 * c + (j & 1)) as u8 };
            j += 1;
        }
        c += 1;
    }
    Idx(t)
}

static IDX16: Idx = idx(false);
static IDX8: Idx = idx(true);

#[inline(always)]
unsafe fn idx_ptr(g8: bool) -> *const __m256i {
    std::hint::black_box(if g8 { IDX8.0.as_ptr() } else { IDX16.0.as_ptr() }) as *const __m256i
}

/// Sums of the 8 lanes of 8 int32 vectors: lane k of the result is the sum of `v[k]` (exact).
#[inline(always)]
unsafe fn reduce8(v: *const __m256i, stride: usize) -> __m256i {
    let l = |k: usize| _mm256_load_si256(v.add(k * stride));
    let a01 = _mm256_hadd_epi32(l(0), l(1));
    let a23 = _mm256_hadd_epi32(l(2), l(3));
    let a45 = _mm256_hadd_epi32(l(4), l(5));
    let a67 = _mm256_hadd_epi32(l(6), l(7));
    let b0 = _mm256_hadd_epi32(a01, a23);
    let b1 = _mm256_hadd_epi32(a45, a67);
    _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(b0, b1), _mm256_permute2x128_si256::<0x31>(b0, b1))
}

#[repr(C, align(32))]
struct A32<T>(T);

/// [`gemv`] for 1 to 4 activation rows (agent glm53-dec): the same integers P_s and the same float chain per
/// (weight row, activation row), computed with fewer instructions. Weight rows are still read in order, one after the other (one stream for the
/// codes, one for the meta), but the float part runs for 8 weight rows at once: a row's 8 partial-sum vectors per
/// superblock wait in a stack buffer, and after 8 rows one transposing reduction gives P_s of the 8 rows as the lanes
/// of one vector, which takes `acc = fma(f32(P_s), D_s * d_s, acc)` for all 8 rows (lane = weight row; before:
/// lane = activation row, one horizontal sum per row and superblock). The `- 2^(B-1)` term starts from sums of x
/// that are multiplied by `-2^(B-1)` once per call, and the chunk scales are one shuffle each. Rows past the last
/// multiple of 8 go through [`gemv`]. `outp[r][i]` as for [`gemv`].
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemvl<const B: usize, const G: usize, const R: usize>(m: &MatRows, a: &ActRows, outp: &Outs) {
    let (qsb, msb, nsb) = (B * 32, 2 + 128 / G, m.nsb);
    assert!(nsb <= 32);
    let full = m.rows / 8 * 8;
    if full < m.rows {
        let rest = MatRows { q: m.q.add(full * nsb * qsb), meta: m.meta.add(full * nsb * msb), rows: m.rows - full, nsb };
        gemv::<B, G, R>(&rest, a, &outp.map(|p| p.wrapping_add(full)));
    }
    if full == 0 {
        return;
    }
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let b2 = _mm256_set1_epi8(4);
    let m4x = _mm_set1_epi8(15);
    let tab = _mm_loadu_si128(TAB.as_ptr() as *const __m128i);
    let xq = a.xq;
    // -(2^(B-1)) * sums of x per superblock, int16 (|sum of 16 codes| <= 2032, times 8 fits)
    let mut nsx: A32<[[[i16; 32]; 32]; R]> = A32([[[0; 32]; 32]; R]);
    let shc = _mm_cvtsi32_si128(B as i32 - 1);
    for r in 0..R {
        for s in 0..nsb {
            let d = nsx.0[r][s].as_mut_ptr() as *mut __m256i;
            if G == 8 {
                let p = a.sx8[r].add(s * 32) as *const __m256i;
                _mm256_store_si256(d, _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_sll_epi16(_mm256_loadu_si256(p), shc)));
                _mm256_store_si256(d.add(1), _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_sll_epi16(_mm256_loadu_si256(p.add(1)), shc)));
            } else {
                let p = a.sx16[r].add(s * 16) as *const __m256i;
                _mm256_store_si256(d, _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_sll_epi16(_mm256_loadu_si256(p), shc)));
            }
        }
    }
    let ix = idx_ptr(G == 8);
    // partial sums [activation row][row of the block][superblock] and the superblocks' D [superblock][row of the block]
    let mut ai_buf: A32<[[[__m256i; 32]; 8]; R]> = A32([[[_mm256_setzero_si256(); 32]; 8]; R]);
    let mut dbuf: A32<[[u16; 8]; 32]> = A32([[0; 8]; 32]);
    for blk in (0..full).step_by(8) {
        for i in 0..8 {
            let row = blk + i;
            let qr = m.q.add(row * nsb * qsb);
            let mr = m.meta.add(row * nsb * msb);
            for s in 0..nsb {
                let qb = qr.add(s * qsb);
                let ms = mr.add(s * msb);
                dbuf.0[s][i] = std::ptr::read_unaligned(ms as *const u16);
                let (sa, sb8) = if G == 8 {
                    let v = _mm_loadu_si128(ms.add(2) as *const __m128i);
                    (_mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(v, m4x))), _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16::<4>(v), m4x))))
                } else {
                    let v = _mm_loadl_epi64(ms.add(2) as *const __m128i);
                    let lo = _mm_and_si128(v, m4x);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), m4x);
                    if G == 32 {
                        let t = _mm_shuffle_epi8(tab, _mm_unpacklo_epi8(lo, hi));
                        (_mm256_cvtepi8_epi16(_mm_unpacklo_epi64(t, t)), _mm256_setzero_si256())
                    } else {
                        (_mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_unpacklo_epi64(lo, hi))), _mm256_setzero_si256())
                    }
                };
                let mut ai = [_mm256_setzero_si256(); R];
                for r in 0..R {
                    let np = nsx.0[r][s].as_ptr() as *const __m256i;
                    ai[r] = if G == 8 {
                        _mm256_add_epi32(_mm256_madd_epi16(sa, _mm256_load_si256(np)), _mm256_madd_epi16(sb8, _mm256_load_si256(np.add(1))))
                    } else {
                        _mm256_madd_epi16(sa, _mm256_load_si256(np))
                    };
                }
                macro_rules! chunk {
                    ($c:literal) => {{
                        let w = if B == 4 {
                            let v = _mm256_loadu_si256(qb.add(($c >> 1) * 32) as *const __m256i);
                            if $c & 1 == 1 { _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4) } else { _mm256_and_si256(v, m4) }
                        } else {
                            let v = _mm256_loadu_si256(qb.add(($c >> 2) * 32) as *const __m256i);
                            let lo = if $c & 3 != 0 { _mm256_and_si256(_mm256_srli_epi16::<{ 2 * ($c & 3) }>(v), m2) } else { _mm256_and_si256(v, m2) };
                            if B == 2 {
                                lo
                            } else {
                                let h = _mm256_loadu_si256(qb.add(64) as *const __m256i);
                                let h = if $c > 2 {
                                    _mm256_srli_epi16::<{ if $c > 2 { $c - 2 } else { 0 } }>(h)
                                } else if $c == 2 {
                                    h
                                } else {
                                    _mm256_slli_epi16::<{ if $c < 2 { 2 - $c } else { 0 } }>(h)
                                };
                                _mm256_or_si256(lo, _mm256_and_si256(h, b2))
                            }
                        };
                        let scg = _mm256_shuffle_epi8(if G == 8 && $c >= 4 { sb8 } else { sa }, _mm256_load_si256(ix.add($c)));
                        for r in 0..R {
                            ai[r] = _mm256_add_epi32(ai[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_loadu_si256(xq[r].add(s * 256 + $c * 32) as *const __m256i)), scg));
                        }
                    }};
                }
                chunk!(0);
                chunk!(1);
                chunk!(2);
                chunk!(3);
                chunk!(4);
                chunk!(5);
                chunk!(6);
                chunk!(7);
                for r in 0..R {
                    ai_buf.0[r][i][s] = ai[r];
                }
            }
        }
        // P_s of the 8 rows as lanes, then the float chain of all 8 rows, per activation row
        for r in 0..R {
            let mut acc = _mm256_setzero_ps();
            let base = ai_buf.0[r].as_ptr() as *const __m256i;
            let dx = a.dx[r];
            for s in 0..nsb {
                let p = reduce8(base.add(s), 32);
                let dv = _mm256_cvtph_ps(_mm_load_si128(dbuf.0[s].as_ptr() as *const __m128i));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(dv, _mm256_set1_ps(*dx.add(s))), acc);
            }
            _mm256_storeu_ps(outp[r].add(blk), acc);
        }
    }
}

/// FE_TQ_KSB (glm53-tail): bit r-1 set = [`gemv_dyn`] runs [`gemvl_sb`] instead of [`gemvl`] for r rows (r = 1..4);
/// default 0 (off). FE_TQ_KSB_N: superblocks a pass of [`gemvl_sb`] over its 8 rows (1..=8, default 4). FE_TQ_KSB_PF=1:
/// [`gemvl_sb`] prefetches the next 8-row block's codes and meta while it works on the current one.
pub static KSB: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub static KSB_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(4);
pub static KSB_PF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const SBK: usize = 8;

/// [`gemvl`] with the superblocks taken in passes of `KSB_N` over the block's 8 weight rows (glm53-tail): for each
/// pass, the 8 rows' partial sums of those superblocks (R x 8 x KSB_N vectors, at most R x 2 KiB, instead of R x 8 KiB
/// for all 24 superblocks: at R = 2 gemvl's buffer plus the two x rows fill the 32 KiB L1 the weight stream also goes
/// through), then the transposing reduction and the float steps of those superblocks. The float chain of a (weight row,
/// activation row) still takes its superblocks in order, one fma each, from the same integers P_s: same bits as
/// [`gemvl`] / [`gemv`]. The 8 rows' code and meta streams advance together (8 streams a thread instead of one); with
/// KSB_PF the next block's lines are prefetched one block ahead.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemvl_sb<const B: usize, const G: usize, const R: usize>(m: &MatRows, a: &ActRows, outp: &Outs) {
    let (qsb, msb, nsb) = (B * 32, 2 + 128 / G, m.nsb);
    assert!(nsb <= 32);
    let full = m.rows / 8 * 8;
    if full < m.rows {
        let rest = MatRows { q: m.q.add(full * nsb * qsb), meta: m.meta.add(full * nsb * msb), rows: m.rows - full, nsb };
        gemv::<B, G, R>(&rest, a, &outp.map(|p| p.wrapping_add(full)));
    }
    if full == 0 {
        return;
    }
    let sbk = KSB_N.load(std::sync::atomic::Ordering::Relaxed).clamp(1, SBK);
    let pf = KSB_PF.load(std::sync::atomic::Ordering::Relaxed);
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let b2 = _mm256_set1_epi8(4);
    let m4x = _mm_set1_epi8(15);
    let tab = _mm_loadu_si128(TAB.as_ptr() as *const __m128i);
    let xq = a.xq;
    let mut nsx: A32<[[[i16; 32]; 32]; R]> = A32([[[0; 32]; 32]; R]);
    let shc = _mm_cvtsi32_si128(B as i32 - 1);
    for r in 0..R {
        for s in 0..nsb {
            let d = nsx.0[r][s].as_mut_ptr() as *mut __m256i;
            if G == 8 {
                let p = a.sx8[r].add(s * 32) as *const __m256i;
                _mm256_store_si256(d, _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_sll_epi16(_mm256_loadu_si256(p), shc)));
                _mm256_store_si256(d.add(1), _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_sll_epi16(_mm256_loadu_si256(p.add(1)), shc)));
            } else {
                let p = a.sx16[r].add(s * 16) as *const __m256i;
                _mm256_store_si256(d, _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_sll_epi16(_mm256_loadu_si256(p), shc)));
            }
        }
    }
    let ix = idx_ptr(G == 8);
    // partial sums [activation row][row of the block][superblock of the pass] and D [superblock of the pass][row]
    let mut ai_buf: A32<[[[__m256i; SBK]; 8]; R]> = A32([[[_mm256_setzero_si256(); SBK]; 8]; R]);
    let mut dbuf: A32<[[u16; 8]; SBK]> = A32([[0; 8]; SBK]);
    let row_q = nsb * qsb;
    let row_m = nsb * msb;
    for blk in (0..full).step_by(8) {
        let mut acc = [_mm256_setzero_ps(); R];
        let nxt = blk + 8 < full;
        let mut s0 = 0;
        while s0 < nsb {
            let s1 = (s0 + sbk).min(nsb);
            for i in 0..8 {
                let row = blk + i;
                let qr = m.q.add(row * row_q);
                let mr = m.meta.add(row * row_m);
                if pf && nxt {
                    // the same superblocks of row i of the next block: its codes (every 64 bytes) and meta
                    let qn = qr.add(8 * row_q + s0 * qsb);
                    let mut o = 0;
                    while o < (s1 - s0) * qsb {
                        _mm_prefetch::<_MM_HINT_T0>(qn.add(o) as *const i8);
                        o += 64;
                    }
                    _mm_prefetch::<_MM_HINT_T0>(mr.add(8 * row_m + s0 * msb) as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(mr.add(8 * row_m + s1 * msb - 1) as *const i8);
                }
                for s in s0..s1 {
                    let qb = qr.add(s * qsb);
                    let ms = mr.add(s * msb);
                    dbuf.0[s - s0][i] = std::ptr::read_unaligned(ms as *const u16);
                    let (sa, sb8) = if G == 8 {
                        let v = _mm_loadu_si128(ms.add(2) as *const __m128i);
                        (_mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(v, m4x))), _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16::<4>(v), m4x))))
                    } else {
                        let v = _mm_loadl_epi64(ms.add(2) as *const __m128i);
                        let lo = _mm_and_si128(v, m4x);
                        let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), m4x);
                        if G == 32 {
                            let t = _mm_shuffle_epi8(tab, _mm_unpacklo_epi8(lo, hi));
                            (_mm256_cvtepi8_epi16(_mm_unpacklo_epi64(t, t)), _mm256_setzero_si256())
                        } else {
                            (_mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_unpacklo_epi64(lo, hi))), _mm256_setzero_si256())
                        }
                    };
                    let mut ai = [_mm256_setzero_si256(); R];
                    for r in 0..R {
                        let np = nsx.0[r][s].as_ptr() as *const __m256i;
                        ai[r] = if G == 8 {
                            _mm256_add_epi32(_mm256_madd_epi16(sa, _mm256_load_si256(np)), _mm256_madd_epi16(sb8, _mm256_load_si256(np.add(1))))
                        } else {
                            _mm256_madd_epi16(sa, _mm256_load_si256(np))
                        };
                    }
                    macro_rules! chunk {
                        ($c:literal) => {{
                            let w = if B == 4 {
                                let v = _mm256_loadu_si256(qb.add(($c >> 1) * 32) as *const __m256i);
                                if $c & 1 == 1 { _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4) } else { _mm256_and_si256(v, m4) }
                            } else {
                                let v = _mm256_loadu_si256(qb.add(($c >> 2) * 32) as *const __m256i);
                                let lo = if $c & 3 != 0 { _mm256_and_si256(_mm256_srli_epi16::<{ 2 * ($c & 3) }>(v), m2) } else { _mm256_and_si256(v, m2) };
                                if B == 2 {
                                    lo
                                } else {
                                    let h = _mm256_loadu_si256(qb.add(64) as *const __m256i);
                                    let h = if $c > 2 {
                                        _mm256_srli_epi16::<{ if $c > 2 { $c - 2 } else { 0 } }>(h)
                                    } else if $c == 2 {
                                        h
                                    } else {
                                        _mm256_slli_epi16::<{ if $c < 2 { 2 - $c } else { 0 } }>(h)
                                    };
                                    _mm256_or_si256(lo, _mm256_and_si256(h, b2))
                                }
                            };
                            let scg = _mm256_shuffle_epi8(if G == 8 && $c >= 4 { sb8 } else { sa }, _mm256_load_si256(ix.add($c)));
                            for r in 0..R {
                                ai[r] = _mm256_add_epi32(ai[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_loadu_si256(xq[r].add(s * 256 + $c * 32) as *const __m256i)), scg));
                            }
                        }};
                    }
                    chunk!(0);
                    chunk!(1);
                    chunk!(2);
                    chunk!(3);
                    chunk!(4);
                    chunk!(5);
                    chunk!(6);
                    chunk!(7);
                    for r in 0..R {
                        ai_buf.0[r][i][s - s0] = ai[r];
                    }
                }
            }
            // P_s of the 8 rows as lanes, then this pass's float steps, superblocks in order
            for r in 0..R {
                let base = ai_buf.0[r].as_ptr() as *const __m256i;
                let dx = a.dx[r];
                for s in s0..s1 {
                    let p = reduce8(base.add(s - s0), SBK);
                    let dv = _mm256_cvtph_ps(_mm_load_si128(dbuf.0[s - s0].as_ptr() as *const __m128i));
                    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(dv, _mm256_set1_ps(*dx.add(s))), acc[r]);
                }
            }
            s0 = s1;
        }
        for r in 0..R {
            _mm256_storeu_ps(outp[r].add(blk), acc[r]);
        }
    }
}

/// The kernel as it was before glm53-dec (frozen, for bit checks of the faster kernels): same contract as [`gemv`].
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_ref<const B: usize, const G: usize, const R: usize>(m: &MatRows, a: &ActRows, out: *mut f32, stride: usize) {
    let (qsb, msb, nsb) = (B * 32, 2 + 128 / G, m.nsb);
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let b2 = _mm256_set1_epi8(4);
    let m4x = _mm_set1_epi8(15);
    let tab = _mm_loadu_si128(TAB.as_ptr() as *const __m128i);
    let shb = _mm_cvtsi32_si128(B as i32 - 1);
    let xq = a.xq;
    // activation steps by superblock, one lane per activation row
    let mut dxt = [[0f32; 8]; 32];
    assert!(nsb <= 32);
    for s in 0..nsb {
        for r in 0..R {
            dxt[s][r] = *a.dx[r].add(s);
        }
    }
    let zero = _mm256_setzero_si256();
    for i in 0..m.rows {
        let qr = m.q.add(i * nsb * qsb);
        let mr = m.meta.add(i * nsb * msb);
        let mut acc = _mm256_setzero_ps();
        for s in 0..nsb {
            let qb = qr.add(s * qsb);
            let ms = mr.add(s * msb);
            let d = h2f(std::ptr::read_unaligned(ms as *const u16));
            // group scales as 16 x int16: (sa, sb8) for G = 8 (chunks 0-3, 4-7), sa alone otherwise (element c of each lane serves chunk c)
            let (sa, sb8) = if G == 8 {
                let v = _mm_loadu_si128(ms.add(2) as *const __m128i);
                (_mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(v, m4x))), _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16::<4>(v), m4x))))
            } else {
                let v = _mm_loadl_epi64(ms.add(2) as *const __m128i);
                let lo = _mm_and_si128(v, m4x);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), m4x);
                if G == 32 {
                    let t = _mm_shuffle_epi8(tab, _mm_unpacklo_epi8(lo, hi));
                    (_mm256_cvtepi8_epi16(_mm_unpacklo_epi64(t, t)), _mm256_setzero_si256())
                } else {
                    (_mm256_cvtepi8_epi16(_mm_shuffle_epi8(tab, _mm_unpacklo_epi64(lo, hi))), _mm256_setzero_si256())
                }
            };
            // ai[r]: 8 partial sums of P; starts at the - 2^(B-1) * sum(sc * x) term
            let mut ai = [zero; R];
            for r in 0..R {
                ai[r] = if G == 8 {
                    let p = a.sx8[r].add(s * 32) as *const __m256i;
                    _mm256_sub_epi32(zero, _mm256_sll_epi32(_mm256_add_epi32(_mm256_madd_epi16(sa, _mm256_loadu_si256(p)), _mm256_madd_epi16(sb8, _mm256_loadu_si256(p.add(1)))), shb))
                } else {
                    _mm256_sub_epi32(zero, _mm256_sll_epi32(_mm256_madd_epi16(sa, _mm256_loadu_si256(a.sx16[r].add(s * 16) as *const __m256i)), shb))
                };
            }
            macro_rules! chunk {
                ($c:literal) => {{
                    let w = if B == 4 {
                        let v = _mm256_loadu_si256(qb.add(($c >> 1) * 32) as *const __m256i);
                        if $c & 1 == 1 { _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4) } else { _mm256_and_si256(v, m4) }
                    } else {
                        let v = _mm256_loadu_si256(qb.add(($c >> 2) * 32) as *const __m256i);
                        let lo = if $c & 3 != 0 { _mm256_and_si256(_mm256_srli_epi16::<{ 2 * ($c & 3) }>(v), m2) } else { _mm256_and_si256(v, m2) };
                        if B == 2 {
                            lo
                        } else {
                            let h = _mm256_loadu_si256(qb.add(64) as *const __m256i);
                            let h = if $c > 2 {
                                _mm256_srli_epi16::<{ if $c > 2 { $c - 2 } else { 0 } }>(h)
                            } else if $c == 2 {
                                h
                            } else {
                                _mm256_slli_epi16::<{ if $c < 2 { 2 - $c } else { 0 } }>(h)
                            };
                            _mm256_or_si256(lo, _mm256_and_si256(h, b2))
                        }
                    };
                    let scg = if G == 8 {
                        let cc: i64 = $c & 3;
                        let plo = 0x0001000100010001i64 * (((4 * cc + 1) << 8) | (4 * cc));
                        let phi = 0x0001000100010001i64 * (((4 * cc + 3) << 8) | (4 * cc + 2));
                        _mm256_shuffle_epi8(if $c < 4 { sa } else { sb8 }, _mm256_set_epi64x(phi, plo, phi, plo))
                    } else {
                        _mm256_shuffle_epi8(sa, _mm256_set1_epi16((((2 * $c + 1) << 8) | (2 * $c)) as i16))
                    };
                    let xo = s * 256 + $c * 32;
                    for r in 0..R {
                        ai[r] = _mm256_add_epi32(ai[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_loadu_si256(xq[r].add(xo) as *const __m256i)), scg));
                    }
                }};
            }
            chunk!(0);
            chunk!(1);
            chunk!(2);
            chunk!(3);
            chunk!(4);
            chunk!(5);
            chunk!(6);
            chunk!(7);
            // P of every row as one int32 lane each, then one float step for all rows
            let g = |r: usize| if r < R { ai[r] } else { zero };
            let p = if R == 1 {
                let x = _mm_add_epi32(_mm256_castsi256_si128(ai[0]), _mm256_extracti128_si256::<1>(ai[0]));
                let x = _mm_add_epi32(x, _mm_shuffle_epi32::<0x4E>(x));
                _mm256_castsi128_si256(_mm_add_epi32(x, _mm_shuffle_epi32::<0xB1>(x)))
            } else if R == 2 {
                let h = _mm256_hadd_epi32(ai[0], g(1));
                let x = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
                _mm256_castsi128_si256(_mm_hadd_epi32(x, x))
            } else {
                let lo = sum4(g(0), g(1), g(2), g(3));
                let hi = if R > 4 { sum4(g(4), g(5), g(6), g(7)) } else { _mm_setzero_si128() };
                _mm256_set_m128i(hi, lo)
            };
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(_mm256_set1_ps(d), _mm256_loadu_ps(dxt[s].as_ptr())), acc);
        }
        let mut o = [0f32; 8];
        _mm256_storeu_ps(o.as_mut_ptr(), acc);
        for r in 0..R {
            *out.add(r * stride + i) = o[r];
        }
    }
}

/// When set, [`gemv_dyn`] runs [`gemv`] for 1-4 rows instead of [`gemvl`]
/// (for A / B timing; same bits either way). FE_TQ_K1=0 sets it at start-up through [`init_from_env`].
pub static REF_KERNEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Measurement only: [`gemv_dyn`] reads the matrix rows' bytes (codes and meta, the same addresses as the kernel)
/// and writes zeros instead of computing (FE_TQ_READ=1). Separates the memory system from the arithmetic.
pub static READ_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Measurement only: with [`READ_ONLY`], this many register-only vector ops (multiples of 8: 4 multiply-adds and 4
/// adds on 8 independent chains) after every 64 bytes read (FE_TQ_SPIN): a synthetic compute load of known size
/// beside the same reads.
pub static SPIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[target_feature(enable = "avx2")]
unsafe fn read_rows(f: Fmt, r: usize, m: &MatRows, outp: &Outs) {
    let mut acc = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let spin = SPIN.load(std::sync::atomic::Ordering::Relaxed);
    let k = _mm256_set1_epi16(3);
    let (mut c0, mut c1, mut c2, mut c3) = (_mm256_set1_epi16(1), _mm256_set1_epi16(2), _mm256_set1_epi16(3), _mm256_set1_epi16(4));
    let (mut c4, mut c5, mut c6, mut c7) = (_mm256_set1_epi16(5), _mm256_set1_epi16(6), _mm256_set1_epi16(7), _mm256_set1_epi16(8));
    for (p, n) in [(m.q, m.rows * m.nsb * f.q_sb()), (m.meta, m.rows * m.nsb * f.meta_sb())] {
        let mut o = 0;
        while o + 64 <= n {
            acc = _mm256_xor_si256(acc, _mm256_loadu_si256(p.add(o) as *const __m256i));
            acc2 = _mm256_xor_si256(acc2, _mm256_loadu_si256(p.add(o + 32) as *const __m256i));
            let mut i = 0;
            while i + 8 <= spin {
                c0 = _mm256_madd_epi16(c0, k);
                c1 = _mm256_madd_epi16(c1, k);
                c2 = _mm256_madd_epi16(c2, k);
                c3 = _mm256_madd_epi16(c3, k);
                c4 = _mm256_add_epi32(c4, k);
                c5 = _mm256_add_epi32(c5, k);
                c6 = _mm256_add_epi32(c6, k);
                c7 = _mm256_add_epi32(c7, k);
                i += 8;
            }
            o += 64;
        }
        while o < n {
            acc = _mm256_xor_si256(acc, _mm256_set1_epi8(*p.add(o) as i8));
            o += 1;
        }
    }
    std::hint::black_box(_mm256_xor_si256(acc, acc2));
    std::hint::black_box([c0, c1, c2, c3, c4, c5, c6, c7]);
    for k in 0..r {
        std::ptr::write_bytes(outp[k], 0, m.rows);
    }
}

/// Reads FE_TQ_K1 (0 = the old one-row kernel) and FE_TQ_READ (1 = read only, measurement).
pub fn init_from_env() {
    crate::kbat::init_from_env();
    if std::env::var("FE_TQ_K1").as_deref() == Ok("0") {
        REF_KERNEL.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::var("FE_TQ_READ").as_deref() == Ok("1") {
        READ_ONLY.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(n) = std::env::var("FE_TQ_SPIN").ok().and_then(|v| v.parse().ok()) {
        SPIN.store(n, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(n) = std::env::var("FE_TQ_KSB").ok().and_then(|v| v.parse::<u8>().ok()) {
        KSB.store(n & 15, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(n) = std::env::var("FE_TQ_KSB_N").ok().and_then(|v| v.parse::<usize>().ok()) {
        KSB_N.store(n.clamp(1, SBK), std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::var("FE_TQ_KSB_PF").as_deref() == Ok("1") {
        KSB_PF.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// [`gemv`] for a format and row count known at run time (`r` in 1..=8).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_dyn(f: Fmt, r: usize, m: &MatRows, a: &ActRows, out: *mut f32, stride: usize) {
    gemv_dyn_p(f, r, m, a, &outs(out, stride))
}

/// [`gemv_dyn`] with one output pointer per activation row (`outp[r][i]`; entries past `r` are not used).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_dyn_p(f: Fmt, r: usize, m: &MatRows, a: &ActRows, outp: &Outs) {
    if READ_ONLY.load(std::sync::atomic::Ordering::Relaxed) {
        return read_rows(f, r, m, outp);
    }
    if REF_KERNEL.load(std::sync::atomic::Ordering::Relaxed) {
        // the frozen kernel takes one base and a stride; other layouts row by row (a row's bits do not depend on the
        // other rows, K2)
        let st = if r > 1 { (outp[1] as usize).wrapping_sub(outp[0] as usize) / 4 } else { 0 };
        if (1..r).all(|k| outp[k] == outp[0].wrapping_add(k * st)) {
            return gemv_ref_dyn(f, r, m, a, outp[0], st);
        }
        for k in 0..r {
            let mut one = *a;
            one.xq[0] = a.xq[k];
            one.dx[0] = a.dx[k];
            one.sx16[0] = a.sx16[k];
            one.sx8[0] = a.sx8[k];
            gemv_ref_dyn(f, 1, m, &one, outp[k], 1);
        }
        return;
    }
    let ksb = KSB.load(std::sync::atomic::Ordering::Relaxed);
    macro_rules! rows {
        ($B:literal, $G:literal) => {
            match r {
                1 if (ksb & 1) != 0 => gemvl_sb::<$B, $G, 1>(m, a, outp),
                2 if (ksb & 2) != 0 => gemvl_sb::<$B, $G, 2>(m, a, outp),
                3 if (ksb & 4) != 0 => gemvl_sb::<$B, $G, 3>(m, a, outp),
                4 if (ksb & 8) != 0 => gemvl_sb::<$B, $G, 4>(m, a, outp),
                1 => gemvl::<$B, $G, 1>(m, a, outp),
                2 => gemvl::<$B, $G, 2>(m, a, outp),
                3 => gemvl::<$B, $G, 3>(m, a, outp),
                4 => gemvl::<$B, $G, 4>(m, a, outp),
                5 => gemv::<$B, $G, 5>(m, a, outp),
                6 => gemv::<$B, $G, 6>(m, a, outp),
                7 => gemv::<$B, $G, 7>(m, a, outp),
                8 => gemv::<$B, $G, 8>(m, a, outp),
                _ => panic!("fe-tq: {r} activation rows (1 to 8 supported)"),
            }
        };
    }
    match (f.bits, f.group) {
        (2, 8) => rows!(2, 8),
        (2, 16) => rows!(2, 16),
        (2, 32) => rows!(2, 32),
        (3, 8) => rows!(3, 8),
        (3, 16) => rows!(3, 16),
        (3, 32) => rows!(3, 32),
        (4, 8) => rows!(4, 8),
        (4, 16) => rows!(4, 16),
        (4, 32) => rows!(4, 32),
        _ => panic!("fe-tq: unknown format t{}g{}", f.bits, f.group),
    }
}

/// [`gemv_ref`] (the kernel before glm53-dec) for a format and row count known at run time.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_ref_dyn(f: Fmt, r: usize, m: &MatRows, a: &ActRows, out: *mut f32, stride: usize) {
    macro_rules! rows {
        ($B:literal, $G:literal) => {
            match r {
                1 => gemv_ref::<$B, $G, 1>(m, a, out, stride),
                2 => gemv_ref::<$B, $G, 2>(m, a, out, stride),
                3 => gemv_ref::<$B, $G, 3>(m, a, out, stride),
                4 => gemv_ref::<$B, $G, 4>(m, a, out, stride),
                5 => gemv_ref::<$B, $G, 5>(m, a, out, stride),
                6 => gemv_ref::<$B, $G, 6>(m, a, out, stride),
                7 => gemv_ref::<$B, $G, 7>(m, a, out, stride),
                8 => gemv_ref::<$B, $G, 8>(m, a, out, stride),
                _ => panic!("fe-tq: {r} activation rows (1 to 8 supported)"),
            }
        };
    }
    match (f.bits, f.group) {
        (2, 8) => rows!(2, 8),
        (2, 16) => rows!(2, 16),
        (2, 32) => rows!(2, 32),
        (3, 8) => rows!(3, 8),
        (3, 16) => rows!(3, 16),
        (3, 32) => rows!(3, 32),
        (4, 8) => rows!(4, 8),
        (4, 16) => rows!(4, 16),
        (4, 32) => rows!(4, 32),
        _ => panic!("fe-tq: unknown format t{}g{}", f.bits, f.group),
    }
}

/// `h = silu(g) * u` by the canonical recipe (ARITH.md section 4; scalar text [`crate::spec::swiglu`]).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn silu_mul(g: *const f32, u: *const f32, h: *mut f32, n: usize) {
    use crate::spec::{EXP_HI, EXP_LO, EXP_P, LN2_HI, LN2_LO, LOG2E};
    let one = _mm256_set1_ps(1.0);
    let mut j = 0;
    while j + 8 <= n {
        let a = _mm256_loadu_ps(g.add(j));
        let t = _mm256_max_ps(_mm256_min_ps(_mm256_xor_ps(a, _mm256_set1_ps(-0.0)), _mm256_set1_ps(EXP_HI)), _mm256_set1_ps(EXP_LO));
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(t, _mm256_set1_ps(LOG2E)));
        let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(LN2_HI), t);
        let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(LN2_LO), r);
        let mut p = _mm256_set1_ps(EXP_P[0]);
        for c in &EXP_P[1..] {
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(*c));
        }
        let e = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), one);
        let pow = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127))));
        let e = _mm256_mul_ps(e, pow);
        _mm256_storeu_ps(h.add(j), _mm256_mul_ps(_mm256_div_ps(a, _mm256_add_ps(one, e)), _mm256_loadu_ps(u.add(j))));
        j += 8;
    }
    while j < n {
        *h.add(j) = crate::spec::swiglu(*g.add(j), *u.add(j));
        j += 1;
    }
}

/// The three matrices of one expert as contiguous parts, for the serial path.
#[derive(Clone, Copy)]
pub struct ExpertParts {
    pub fmt: Fmt,
    pub q: [*const u8; 3],
    pub meta: [*const u8; 3],
}

/// Scratch of the serial expert.
pub struct Serial {
    pub(crate) g: ABuf<f32>,
    pub(crate) u: ABuf<f32>,
    pub h: ABuf<f32>,
    pub ah: Act,
}

impl Default for Serial {
    fn default() -> Self {
        Serial::new()
    }
}

impl Serial {
    pub fn new() -> Serial {
        Serial { g: ABuf::new(RMAX * INTER), u: ABuf::new(RMAX * INTER), h: ABuf::new(RMAX * INTER), ah: Act::new(INTER) }
    }

    /// One whole expert on one thread for the `r` rows of `ax`: gate, up, silu * mul, int8 re-quant of h, down.
    /// `y` is `[r][HID]`. `self.h` holds h (`[r][INTER]`) afterwards.
    pub unsafe fn run(&mut self, e: &ExpertParts, ax: &ActRows, r: usize, y: *mut f32) {
        let (ng, nd) = (HID / 256, INTER / 256);
        gemv_dyn(e.fmt, r, &MatRows { q: e.q[0], meta: e.meta[0], rows: INTER, nsb: ng }, ax, self.g.ptr(), INTER);
        gemv_dyn(e.fmt, r, &MatRows { q: e.q[1], meta: e.meta[1], rows: INTER, nsb: ng }, ax, self.u.ptr(), INTER);
        silu_mul(self.g.ptr(), self.u.ptr(), self.h.ptr(), r * INTER);
        for k in 0..r {
            for s in 0..nd {
                self.ah.quant_block(k, s, self.h.ptr().add(k * INTER + s * 256));
            }
        }
        let ah = self.ah.rows(((1u16 << r) - 1) as u8);
        gemv_dyn(e.fmt, r, &MatRows { q: e.q[2], meta: e.meta[2], rows: HID, nsb: nd }, &ah, y, HID);
    }
}
