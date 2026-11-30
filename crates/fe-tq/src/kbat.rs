//! Batched t-format kernel: many activation rows of one expert at a time (the prompt path).
//!
//! Same canonical arithmetic as [`crate::kern::gemv`] (ARITH.md): per (weight row i, activation row r, superblock s)
//! the exact integer `P_s = sum_j (q_j - 2^(B-1)) * sc_g(j) * c_j`, then `acc = fma(f32(P_s), D_s * d_s, acc)` in
//! superblock order, `acc` from +0. Only the way the exact integer `P_s` is formed differs (ARITH.md leaves it
//! free), so the output bits are those of the per-row kernel and of the card kernels.
//!
//! How `P_s` is formed:
//! - A weight block (16 rows x one superblock, a "unit") is unpacked once into a [`Tile`] and then used by every
//!   activation row that picked the expert. A 32-byte vector of the tile holds 8 weight rows x 4 weights
//!   (`w' = q - 2^(B-1)`, int8), so one `maddubs` against 4 broadcast activation bytes advances 8 outputs of a row.
//! - The 4 bytes of a lane are 2 weights of scale group g and 2 of group g + 1 (group pairs). The activations are
//!   stored in the same order ([`Layout`], [`prep`]), as `x' = c + 128` (unsigned 1..255) so `maddubs` takes
//!   unsigned x signed bytes. The 16-bit halves of a lane then hold sums of one group each; one `madd` by the pair
//!   of group scales widens a pair of groups to 32 bits.
//! - 16-bit sums never wrap: a product pair is at most 2 * 255 * 2^(B-1) (4080 for B = 4), summed over at most
//!   32640 / 4080 = 8 steps for B = 4 and 16 steps for B <= 3 (t4g32 runs as group pairs of 16 with the same scale).
//! - The scales enter as `256 * sc` (a byte moved into the high half of a 16-bit lane), so the 32-bit sum is
//!   `256 * (P_s + 128 * sum_g sc_g W'_g)`, W'_g the sum of w' over group g. The second term, `C_s`, depends on the
//!   weights only and is kept per weight row (computed by the same code with x' = 128). `P_s = (sum - C) >> 8`,
//!   exact: |sum| <= 256 * 256 * 8 * 12 * 255 < 2^31.
//!
//! Register tile: [`NR`] activation rows x [`NV`] vectors (16 weight rows); 12 accumulators, 2 weight vectors and one
//! broadcast in the 16 ymm registers.
use crate::kern::{MatRows, TAB};
use crate::mem::ABuf;
use crate::Fmt;
use std::arch::x86_64::*;

/// Activation rows of the register tile.
pub const NR: usize = 6;
/// 8-row weight vectors of the register tile.
pub const NV: usize = 2;
/// Weight rows of one unit.
pub const OB: usize = 8 * NV;

/// Order of the 256 bytes of a superblock in the tile and in the activations: group pairs of 8, 16 or 32 weights,
/// a pair's two groups interleaved by 2 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    P8 = 0,
    P16 = 1,
    P32 = 2,
}

/// Kernel mode of a format: (layout, mode number). Mode 0: G = 8, 1: G = 16, 2: G = 32 with B <= 3, 3: t4g32 as pairs
/// of 16 with one scale.
pub fn mode(f: Fmt) -> (Layout, usize) {
    match (f.group, f.bits) {
        (8, _) => (Layout::P8, 0),
        (16, _) => (Layout::P16, 1),
        (32, 4) => (Layout::P16, 3),
        (32, _) => (Layout::P32, 2),
        _ => unreachable!(),
    }
}

/// Steps (4 weights each) of one group pair, by mode.
const fn pair_steps(md: usize) -> usize {
    match md {
        0 => 4,
        1 | 3 => 8,
        _ => 16,
    }
}

/// Position of group g's scale code in a row's scale bytes (the order of the meta nibbles, see [`scale_bytes`]).
const fn spos(md: usize, g: usize) -> usize {
    if md == 0 {
        let (c, k) = (g / 4, g % 4);
        (c / 4) * 16 + (k / 2) * 8 + (c & 3) * 2 + (k & 1)
    } else {
        g
    }
}

/// For mode md and pair p: (quad index, pshufb control placing the two scales in the high bytes of the 16-bit halves).
const fn pair_ctl(md: usize, p: usize) -> (usize, [u8; 32]) {
    let (a, b) = if md == 3 { (spos(md, p), spos(md, p)) } else { (spos(md, 2 * p), spos(md, 2 * p + 1)) };
    let q = a / 4;
    let (b0, b1) = (a % 4, b % 4);
    let mut c = [0u8; 32];
    let mut k = 0;
    while k < 8 {
        let base = (4 * (k % 4)) as u8;
        c[4 * k] = 0x80;
        c[4 * k + 1] = base + b0 as u8;
        c[4 * k + 2] = 0x80;
        c[4 * k + 3] = base + b1 as u8;
        k += 1;
    }
    (q, c)
}

const fn ctl_table(md: usize) -> [(usize, [u8; 32]); 16] {
    let mut t = [(0usize, [0u8; 32]); 16];
    let np = 64 / pair_steps(md);
    let mut p = 0;
    while p < np {
        t[p] = pair_ctl(md, p);
        p += 1;
    }
    t
}

static CTL: [[(usize, [u8; 32]); 16]; 4] = [ctl_table(0), ctl_table(1), ctl_table(2), ctl_table(3)];

/// Bytes of one unit: w `[64 steps][NV][32]` int8, scp `[pairs][NV][32]` (scale pairs as 16-bit `256 * sc`), cs `[OB]`
/// int32, d `[OB]` f32.
pub fn unit_bytes(f: Fmt) -> usize {
    let (_, md) = mode(f);
    64 * NV * 32 + (64 / pair_steps(md)) * NV * 32 + 2 * OB * 4
}

/// Unpacked weights of a range of weight rows (a multiple of [`OB`]) of one matrix.
pub struct Tile {
    buf: ABuf<u8>,
    pub fmt: Fmt,
    pub rows: usize,
    pub nsb: usize,
    unit: usize,
}

impl Tile {
    /// A tile that takes up to `rows` weight rows of `nsb` superblocks in any format.
    pub fn new(rows: usize, nsb: usize) -> Tile {
        let cap = rows.div_ceil(OB) * nsb * unit_bytes(Fmt { bits: 2, group: 8 });
        Tile { buf: ABuf::new(cap), fmt: Fmt { bits: 4, group: 32 }, rows: 0, nsb: 0, unit: 0 }
    }

    #[inline]
    fn unit_ptr(&self, ob: usize, s: usize) -> *mut u8 {
        unsafe { self.buf.ptr().add((ob * self.nsb + s) * self.unit) }
    }

    /// The activation layout this tile's format needs.
    pub fn layout(&self) -> Layout {
        mode(self.fmt).0
    }

    /// Unpacks the weight rows of `m` (`m.rows` a multiple of [`OB`]).
    pub fn unpack(&mut self, f: Fmt, m: &MatRows) {
        assert!(m.rows % OB == 0, "fe-tq kbat: {} weight rows (need a multiple of {OB})", m.rows);
        let unit = unit_bytes(f);
        assert!(m.rows / OB * m.nsb * unit <= self.buf.len(), "fe-tq kbat: tile too small");
        self.fmt = f;
        self.rows = m.rows;
        self.nsb = m.nsb;
        self.unit = unit;
        unsafe {
            match (f.bits, mode(f).1) {
                (2, 0) => self.unpack_m::<2, 0>(m),
                (2, 1) => self.unpack_m::<2, 1>(m),
                (2, 2) => self.unpack_m::<2, 2>(m),
                (3, 0) => self.unpack_m::<3, 0>(m),
                (3, 1) => self.unpack_m::<3, 1>(m),
                (3, 2) => self.unpack_m::<3, 2>(m),
                (4, 0) => self.unpack_m::<4, 0>(m),
                (4, 1) => self.unpack_m::<4, 1>(m),
                (4, 3) => self.unpack_m::<4, 3>(m),
                _ => unreachable!(),
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn unpack_m<const B: usize, const MD: usize>(&mut self, m: &MatRows) {
        let f = self.fmt;
        let (qsb, msb, nsb) = (f.q_sb(), f.meta_sb(), m.nsb);
        let np = 64 / pair_steps(MD);
        let offv = _mm256_set1_epi8((1i32 << (B - 1)) as i8);
        let lay = mode(f).0;
        #[repr(align(32))]
        struct Rows([[u8; 256]; OB]);
        #[repr(align(32))]
        struct Sc([[u8; 32]; OB]);
        let mut qp = Rows([[0u8; 256]; OB]);
        let mut sb = Sc([[0u8; 32]; OB]);
        let mut dh = [0u16; OB];
        for ob in 0..m.rows / OB {
            for s in 0..nsb {
                let u = self.unit_ptr(ob, s);
                for i in 0..OB {
                    let row = ob * OB + i;
                    let qb = m.q.add((row * nsb + s) * qsb);
                    let ms = m.meta.add((row * nsb + s) * msb);
                    let mut nat = [_mm256_setzero_si256(); 8];
                    codes::<B>(qb, &mut nat);
                    for c in 0..8 {
                        nat[c] = _mm256_sub_epi8(nat[c], offv);
                    }
                    permute(lay, &nat, qp.0[i].as_mut_ptr());
                    _mm256_store_si256(sb.0[i].as_mut_ptr() as *mut __m256i, scale_bytes(f.group as usize, ms));
                    dh[i] = std::ptr::read_unaligned(ms as *const u16);
                }
                // weights: 8 x 8 dword transposes (rows x steps)
                let w = u as *mut __m256i;
                for v in 0..NV {
                    for c in 0..8 {
                        let r: [__m256i; 8] = std::array::from_fn(|k| _mm256_load_si256(qp.0[v * 8 + k].as_ptr().add(c * 32) as *const __m256i));
                        let o = tr8(r);
                        for (t, ov) in o.iter().enumerate() {
                            _mm256_store_si256(w.add((c * 8 + t) * NV + v), *ov);
                        }
                    }
                }
                // scale pairs
                let scp = u.add(64 * NV * 32) as *mut __m256i;
                for v in 0..NV {
                    let r: [__m256i; 8] = std::array::from_fn(|k| _mm256_load_si256(sb.0[v * 8 + k].as_ptr() as *const __m256i));
                    let qv = tr8(r);
                    for p in 0..np {
                        let (qi, ctl) = &CTL[MD][p];
                        _mm256_store_si256(scp.add(p * NV + v), _mm256_shuffle_epi8(qv[*qi], _mm256_loadu_si256(ctl.as_ptr() as *const __m256i)));
                    }
                }
                // D
                let dd = u.add(64 * NV * 32 + np * NV * 32 + OB * 4) as *mut f32;
                let h = _mm_loadu_si128(dh.as_ptr() as *const __m128i);
                _mm256_storeu_ps(dd, _mm256_cvtph_ps(h));
                let h = _mm_loadu_si128(dh.as_ptr().add(8) as *const __m128i);
                _mm256_storeu_ps(dd.add(8), _mm256_cvtph_ps(h));
                // C: the same sums for x' = 128
                cs_unit::<MD>(u);
            }
        }
    }
}

/// 8 x 8 transpose of dwords.
#[inline(always)]
unsafe fn tr8(r: [__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);
    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);
    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

/// The 256 B-bit codes of one superblock in natural order, as 8 vectors of 32.
#[inline(always)]
unsafe fn codes<const B: usize>(qb: *const u8, out: &mut [__m256i; 8]) {
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let b2 = _mm256_set1_epi8(4);
    if B == 4 {
        for k in 0..4 {
            let v = _mm256_loadu_si256(qb.add(k * 32) as *const __m256i);
            out[2 * k] = _mm256_and_si256(v, m4);
            out[2 * k + 1] = _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4);
        }
    } else {
        let v0 = _mm256_loadu_si256(qb as *const __m256i);
        let v1 = _mm256_loadu_si256(qb.add(32) as *const __m256i);
        let lo = [
            _mm256_and_si256(v0, m2),
            _mm256_and_si256(_mm256_srli_epi16::<2>(v0), m2),
            _mm256_and_si256(_mm256_srli_epi16::<4>(v0), m2),
            _mm256_and_si256(_mm256_srli_epi16::<6>(v0), m2),
            _mm256_and_si256(v1, m2),
            _mm256_and_si256(_mm256_srli_epi16::<2>(v1), m2),
            _mm256_and_si256(_mm256_srli_epi16::<4>(v1), m2),
            _mm256_and_si256(_mm256_srli_epi16::<6>(v1), m2),
        ];
        if B == 2 {
            *out = lo;
        } else {
            // bit 2 of chunk c = bit c of byte 64 + p
            let h = _mm256_loadu_si256(qb.add(64) as *const __m256i);
            let hb = [
                _mm256_slli_epi16::<2>(h),
                _mm256_slli_epi16::<1>(h),
                h,
                _mm256_srli_epi16::<1>(h),
                _mm256_srli_epi16::<2>(h),
                _mm256_srli_epi16::<3>(h),
                _mm256_srli_epi16::<4>(h),
                _mm256_srli_epi16::<5>(h),
            ];
            for c in 0..8 {
                out[c] = _mm256_or_si256(lo[c], _mm256_and_si256(hb[c], b2));
            }
        }
    }
}

/// The pair permute of layout P16 as it was (measurement and checks): FE_TQ_P16=0 at start, or set directly.
pub static P16_OLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Reads FE_TQ_P16 (1 = the two-instruction P16 permute; opt-in).
pub fn init_from_env() {
    P16_OLD.store(std::env::var("FE_TQ_P16").as_deref() != Ok("1"), std::sync::atomic::Ordering::Relaxed);
}

/// Writes the 256 bytes of a superblock (8 natural chunks of 32) in the order of layout `l`.
#[inline(always)]
unsafe fn permute(l: Layout, nat: &[__m256i; 8], dst: *mut u8) {
    let d = dst as *mut __m256i;
    match l {
        Layout::P8 => {
            let c = _mm256_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
            for k in 0..8 {
                _mm256_store_si256(d.add(k), _mm256_shuffle_epi8(nat[k], c));
            }
        }
        Layout::P16 => {
            // [a | b] lanes: interleave 16-bit units of a and b. Qwords to [a0 b0 | a1 b1], then in each lane the P8
            // order of 16-bit units (a, b, a, b, ...): two instructions instead of an extract, two unpacks and an insert
            // (FE_TQ_P16=1; the old sequence by default; same bytes)
            let c = _mm256_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
            if P16_OLD.load(std::sync::atomic::Ordering::Relaxed) {
                for k in 0..8 {
                    let v = nat[k];
                    let a = _mm256_castsi256_si128(v);
                    let b = _mm256_extracti128_si256::<1>(v);
                    _mm256_store_si256(d.add(k), _mm256_set_m128i(_mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(a, b)));
                }
            } else {
                for k in 0..8 {
                    _mm256_store_si256(d.add(k), _mm256_shuffle_epi8(_mm256_permute4x64_epi64::<0xD8>(nat[k]), c));
                }
            }
        }
        Layout::P32 => {
            for k in 0..4 {
                let (a, b) = (nat[2 * k], nat[2 * k + 1]);
                let lo = _mm256_unpacklo_epi16(a, b);
                let hi = _mm256_unpackhi_epi16(a, b);
                _mm256_store_si256(d.add(2 * k), _mm256_permute2x128_si256::<0x20>(lo, hi));
                _mm256_store_si256(d.add(2 * k + 1), _mm256_permute2x128_si256::<0x31>(lo, hi));
            }
        }
    }
}

/// A row's group scales as int8, in the order of the meta nibbles: G = 8: low nibbles of the 16 code bytes, then the
/// high nibbles; G = 16 / 32: group order.
#[inline(always)]
unsafe fn scale_bytes(g: usize, ms: *const u8) -> __m256i {
    let tab = _mm_loadu_si128(TAB.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(15);
    let v = match g {
        8 => _mm_loadu_si128(ms.add(2) as *const __m128i),
        16 => _mm_loadl_epi64(ms.add(2) as *const __m128i),
        _ => _mm_cvtsi32_si128(std::ptr::read_unaligned(ms.add(2) as *const i32)),
    };
    let lo = _mm_and_si128(v, m4);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), m4);
    if g == 8 {
        _mm256_set_m128i(_mm_shuffle_epi8(tab, hi), _mm_shuffle_epi8(tab, lo))
    } else {
        _mm256_castsi128_si256(_mm_shuffle_epi8(tab, _mm_unpacklo_epi8(lo, hi)))
    }
}

/// C of the unit's 16 rows: the kernel's 32-bit sums for x' = 128.
#[inline(always)]
unsafe fn cs_unit<const MD: usize>(u: *mut u8) {
    let ps = pair_steps(MD);
    let np = 64 / ps;
    let w = u as *const __m256i;
    let scp = u.add(64 * NV * 32) as *const __m256i;
    let xb = _mm256_set1_epi8(-128);
    let zero = _mm256_setzero_si256();
    let mut a32 = [zero; NV];
    for p in 0..np {
        let mut a16 = [zero; NV];
        for t in 0..ps {
            for v in 0..NV {
                a16[v] = _mm256_add_epi16(a16[v], _mm256_maddubs_epi16(xb, _mm256_load_si256(w.add((p * ps + t) * NV + v))));
            }
        }
        for v in 0..NV {
            a32[v] = _mm256_add_epi32(a32[v], _mm256_madd_epi16(a16[v], _mm256_load_si256(scp.add(p * NV + v))));
        }
    }
    let cs = u.add(64 * NV * 32 + np * NV * 32) as *mut __m256i;
    for v in 0..NV {
        _mm256_store_si256(cs.add(v), a32[v]);
    }
}

/// Converts `nsb` superblocks of int8 activation codes to the kernel's unsigned form `c + 128` in the three layouts:
/// `dst[l]` gets layout l (`nsb * 256` bytes each).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn prep(src: *const i8, nsb: usize, dst: [*mut u8; 3]) {
    let f = _mm256_set1_epi8(-128);
    for s in 0..nsb {
        let nat: [__m256i; 8] = std::array::from_fn(|k| _mm256_xor_si256(_mm256_loadu_si256(src.add(s * 256 + k * 32) as *const __m256i), f));
        permute(Layout::P8, &nat, dst[0].add(s * 256));
        permute(Layout::P16, &nat, dst[1].add(s * 256));
        permute(Layout::P32, &nat, dst[2].add(s * 256));
    }
}

/// One unit for `NRR` activation rows: the 16 output values of each row take this superblock's fma step.
/// `x[r]` points at the row's codes of this superblock in the tile's layout (256 bytes), `dx[r]` is its step.
#[inline(always)]
unsafe fn unit_rows<const MD: usize, const NRR: usize>(u: *const u8, x: &[*const u8; NR], dx: &[f32; NR], acc: &mut [[__m256; NV]; NR]) {
    let ps = pair_steps(MD);
    let np = 64 / ps;
    let w = u as *const __m256i;
    let scp = u.add(64 * NV * 32) as *const __m256i;
    let cs = u.add(64 * NV * 32 + np * NV * 32) as *const __m256i;
    let dd = u.add(64 * NV * 32 + np * NV * 32 + OB * 4) as *const f32;
    let zero = _mm256_setzero_si256();
    let mut a32 = [[zero; NV]; NRR];
    for p in 0..np {
        let mut a16 = [[zero; NV]; NRR];
        for t in 0..ps {
            let step = p * ps + t;
            let w0 = _mm256_load_si256(w.add(step * NV));
            let w1 = _mm256_load_si256(w.add(step * NV + 1));
            for r in 0..NRR {
                let xb = _mm256_set1_epi32(std::ptr::read_unaligned(x[r].add(step * 4) as *const i32));
                a16[r][0] = _mm256_add_epi16(a16[r][0], _mm256_maddubs_epi16(xb, w0));
                a16[r][1] = _mm256_add_epi16(a16[r][1], _mm256_maddubs_epi16(xb, w1));
            }
        }
        let s0 = _mm256_load_si256(scp.add(p * NV));
        let s1 = _mm256_load_si256(scp.add(p * NV + 1));
        for r in 0..NRR {
            a32[r][0] = _mm256_add_epi32(a32[r][0], _mm256_madd_epi16(a16[r][0], s0));
            a32[r][1] = _mm256_add_epi32(a32[r][1], _mm256_madd_epi16(a16[r][1], s1));
        }
    }
    let c0 = _mm256_load_si256(cs);
    let c1 = _mm256_load_si256(cs.add(1));
    let d0 = _mm256_loadu_ps(dd);
    let d1 = _mm256_loadu_ps(dd.add(8));
    for r in 0..NRR {
        let dxv = _mm256_set1_ps(dx[r]);
        let p0 = _mm256_cvtepi32_ps(_mm256_srai_epi32::<8>(_mm256_sub_epi32(a32[r][0], c0)));
        let p1 = _mm256_cvtepi32_ps(_mm256_srai_epi32::<8>(_mm256_sub_epi32(a32[r][1], c1)));
        acc[r][0] = _mm256_fmadd_ps(p0, _mm256_mul_ps(d0, dxv), acc[r][0]);
        acc[r][1] = _mm256_fmadd_ps(p1, _mm256_mul_ps(d1, dxv), acc[r][1]);
    }
}

/// One unit column (16 weight rows) for `NRR` activation rows over all superblocks.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn block<const MD: usize, const NRR: usize>(t: &Tile, ob: usize, x: &[*const u8; NR], g: &Geo, out: &[*mut f32; NR], dx: &[*const f32; NR]) {
    let mut acc = [[_mm256_setzero_ps(); NV]; NR];
    let mut xs = [std::ptr::null::<u8>(); NR];
    let mut ds = [0f32; NR];
    for s in 0..t.nsb {
        for r in 0..NRR {
            xs[r] = x[r].add(s * g.xstep);
            ds[r] = *dx[r].add(s * g.dstep);
        }
        unit_rows::<MD, NRR>(t.unit_ptr(ob, s), &xs, &ds, &mut acc);
    }
    for r in 0..NRR {
        let o = out[r].add(g.col + ob * OB);
        if g.nt {
            _mm256_stream_ps(o, acc[r][0]);
            _mm256_stream_ps(o.add(8), acc[r][1]);
        } else {
            _mm256_storeu_ps(o, acc[r][0]);
            _mm256_storeu_ps(o.add(8), acc[r][1]);
        }
    }
}

/// Where a [`gemm`] call finds its activations and puts its results.
#[derive(Clone, Copy, Debug)]
pub struct Geo {
    /// Bytes from one superblock of an activation row to the next (256 when the row is contiguous).
    pub xstep: usize,
    /// Floats from one step of an activation row to the next (1 when contiguous).
    pub dstep: usize,
    /// First output column.
    pub col: usize,
    /// Non-temporal stores (output written once and read elsewhere; needs 32-byte aligned output rows + col).
    pub nt: bool,
}

impl Geo {
    pub fn rows(col: usize) -> Geo {
        Geo { xstep: 256, dstep: 1, col, nt: false }
    }
}

/// `out_r[i] = sum_j w[i][j] x_r[j]` (the canonical bits) for every weight row i of the tile and activation rows
/// `r = 0 .. xs.len()`: `xs[r]` the row's codes in the tile's [`Layout`] ([`prep`], superblocks `g.xstep` bytes
/// apart), `dxs[r]` its `nsb` steps (`g.dstep` floats apart), `outs[r] + g.col` where its `t.rows` values go.
pub fn gemm(t: &Tile, xs: &[*const u8], dxs: &[*const f32], outs: &[*mut f32], g: Geo) {
    let n = xs.len();
    assert!(dxs.len() == n && outs.len() == n);
    let md = mode(t.fmt).1;
    for ob in 0..t.rows / OB {
        let mut r0 = 0;
        while r0 < n {
            let k = (n - r0).min(NR);
            let mut x = [std::ptr::null::<u8>(); NR];
            let mut d = [std::ptr::null::<f32>(); NR];
            let mut o = [std::ptr::null_mut::<f32>(); NR];
            x[..k].copy_from_slice(&xs[r0..r0 + k]);
            d[..k].copy_from_slice(&dxs[r0..r0 + k]);
            o[..k].copy_from_slice(&outs[r0..r0 + k]);
            unsafe { block_dyn(t, md, ob, k, &x, &d, &g, &o) };
            r0 += k;
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn block_dyn(t: &Tile, md: usize, ob: usize, k: usize, x: &[*const u8; NR], d: &[*const f32; NR], g: &Geo, o: &[*mut f32; NR]) {
    macro_rules! rows {
        ($M:literal) => {
            match k {
                1 => block::<$M, 1>(t, ob, x, g, o, d),
                2 => block::<$M, 2>(t, ob, x, g, o, d),
                3 => block::<$M, 3>(t, ob, x, g, o, d),
                4 => block::<$M, 4>(t, ob, x, g, o, d),
                5 => block::<$M, 5>(t, ob, x, g, o, d),
                6 => block::<$M, 6>(t, ob, x, g, o, d),
                _ => unreachable!(),
            }
        };
    }
    match md {
        0 => rows!(0),
        1 => rows!(1),
        2 => rows!(2),
        3 => rows!(3),
        _ => unreachable!(),
    }
}

/// Register-only loop of the kernel's inner instruction mix for a PR x PV register tile (maddubs + add16 per weight
/// vector and row, one madd + add32 per 8 steps, broadcasts from L1): the per-core ceiling of this kernel shape.
/// `iters` steps of 4 weights; the return value keeps the work.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn peak_tile<const PR: usize, const PV: usize>(iters: usize, x: *const u8, w: *const u8) -> i32 {
    let zero = _mm256_setzero_si256();
    let mut a32 = [[zero; PV]; PR];
    let sc = _mm256_set1_epi16(7);
    let mut i = 0;
    while i < iters {
        let mut a16 = [[zero; PV]; PR];
        let xo = x.add(((i >> 3) & 15) * 512);
        for st in 0..8 {
            for r in 0..PR {
                let xb = _mm256_set1_epi32(std::ptr::read_unaligned(xo.add(r * 64 + st * 4) as *const i32));
                for v in 0..PV {
                    let wv = _mm256_load_si256((w as *const __m256i).add((st & 3) * PV + v));
                    a16[r][v] = _mm256_add_epi16(a16[r][v], _mm256_maddubs_epi16(xb, wv));
                }
            }
        }
        for r in 0..PR {
            for v in 0..PV {
                a32[r][v] = _mm256_add_epi32(a32[r][v], _mm256_madd_epi16(a16[r][v], sc));
            }
        }
        i += 8;
    }
    let mut s = zero;
    for r in 0..PR {
        for v in 0..PV {
            s = _mm256_add_epi32(s, a32[r][v]);
        }
    }
    _mm256_extract_epi32::<0>(s)
}
