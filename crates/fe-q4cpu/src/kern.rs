//! AVX2 expert kernel (Zen 3, no AVX-512 / VNNI). Integer block dots with vpmaddubsw on (2 w + 12) x (2 x) minus
//! 12 * sum(2 x), every block term exact in f32, lane sums and the butterfly in the GPU's order => the gate / up
//! outputs h and the down outputs y equal q4f_moe_gu / q4f_moe_dn bit for bit given the same quantised activations;
//! only the act's exp differs (ex2.approx on the GPU).
use crate::pack::*;
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_imports))]
use crate::quant::{exp_gpu, rb, to_bf16, Rcp};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// One expert as the CPU holds it: weights (node-local, layout of crate::pack) + scalars.
#[derive(Clone)]
pub struct ExpertCpu {
    pub w: *const u8,
    pub al_g: f32,
    pub al_u: f32,
    pub al_d: f32,
    pub rc_gu: Rcp,
    pub rc_dn: Rcp,
}
unsafe impl Send for ExpertCpu {}
unsafe impl Sync for ExpertCpu {}

/// Per-thread scratch for up to `rows` rows.
pub struct Scratch {
    xa: Vec<Aligned>,
    xd: Vec<Aligned>,
    a: Vec<f32>,
    rows: usize,
}
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Aligned([u8; 64]);

impl Scratch {
    pub fn new(rows: usize) -> Scratch {
        Scratch {
            xa: vec![Aligned([0; 64]); rows * GU_ACT / 64],
            xd: vec![Aligned([0; 64]); rows * DN_ACT / 64],
            a: vec![0.0; rows * F],
            rows,
        }
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    fn xa(&mut self, r: usize) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut((self.xa.as_mut_ptr() as *mut u8).add(r * GU_ACT), GU_ACT) }
    }
    fn xd(&mut self, r: usize) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut((self.xd.as_mut_ptr() as *mut u8).add(r * DN_ACT), DN_ACT) }
    }
}

/// Lane sums of one weight row against R activation rows: out[r][lg] = lanes 8 lg .. 8 lg + 7.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn row_lanes<const R: usize, const C: usize>(w: *const u8, xs: [*const u8; R], out: &mut [[__m256; 4]; R]) {
    unsafe {
        let nb = 32 * C;
        let m0f = _mm256_set1_epi8(0x0f);
        let lut = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
            12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
        let ones = _mm256_set1_epi16(1);
        let e7f = _mm256_set1_epi32(0x7f);
        let e80 = _mm256_set1_epi32(0x80);
        let p120 = _mm256_set1_ps(f32::from_bits((120 + 127) << 23));
        let sp = w.add(nb * 8);
        for lg in 0..4 {
            let mut acc = [_mm256_setzero_ps(); R];
            for c in 0..C {
                let gi = lg * C + c;
                let va = _mm256_loadu_si256(w.add(gi * 64) as *const __m256i);
                let vb = _mm256_loadu_si256(w.add(gi * 64 + 32) as *const __m256i);
                let alo = _mm256_shuffle_epi8(lut, _mm256_and_si256(va, m0f));
                let ahi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(va, 4), m0f));
                let blo = _mm256_shuffle_epi8(lut, _mm256_and_si256(vb, m0f));
                let bhi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vb, 4), m0f));
                // 8 e4m3 scales -> f32 (bits << 20 times 2^120 handles the subnormals; sign or-ed back)
                let s8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(sp.add(gi * 8) as *const __m128i));
                let sw = _mm256_or_ps(
                    _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(s8, e7f), 20)), p120),
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(s8, e80), 24)));
                for r in 0..R {
                    let x = xs[r].add(gi * GRP_ACT);
                    let sa = _mm256_add_epi16(_mm256_maddubs_epi16(alo, _mm256_load_si256(x as *const __m256i)),
                        _mm256_maddubs_epi16(ahi, _mm256_load_si256(x.add(32) as *const __m256i)));
                    let sb = _mm256_add_epi16(_mm256_maddubs_epi16(blo, _mm256_load_si256(x.add(64) as *const __m256i)),
                        _mm256_maddubs_epi16(bhi, _mm256_load_si256(x.add(96) as *const __m256i)));
                    let h = _mm256_madd_epi16(_mm256_add_epi16(sa, sb), ones);
                    let h = _mm256_sub_epi32(h, _mm256_load_si256(x.add(128) as *const __m256i));
                    let t = _mm256_mul_ps(_mm256_cvtepi32_ps(h), _mm256_mul_ps(sw, _mm256_load_ps(x.add(160) as *const f32)));
                    // C == 1: the lane value is the term itself (GPU: no accumulator), else 0 + t0 + t1 + ...
                    acc[r] = if C == 1 { t } else { _mm256_add_ps(acc[r], t) };
                }
            }
            for r in 0..R {
                out[r][lg] = acc[r];
            }
        }
    }
}

/// The GPU butterfly (xor 16, 8, 4, 2, 1) over 32 lanes; lane 0's value.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn butterfly(l: &[__m256; 4]) -> f32 {
    unsafe {
        let w = _mm256_add_ps(_mm256_add_ps(l[0], l[2]), _mm256_add_ps(l[1], l[3]));
        let z = _mm_add_ps(_mm256_castps256_ps128(w), _mm256_extractf128_ps(w, 1));
        let z2 = _mm_add_ps(z, _mm_movehl_ps(z, z));
        let z1 = _mm_add_ss(z2, _mm_shuffle_ps(z2, z2, 1));
        _mm_cvtss_f32(z1)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn gu_pass<const R: usize>(e: &ExpertCpu, xa: *const u8, r0: usize, j0: usize, j1: usize, a: *mut f32) {
    unsafe {
        let mut xs = [std::ptr::null::<u8>(); R];
        for r in 0..R {
            xs[r] = xa.add((r0 + r) * GU_ACT);
        }
        let mut lg = [[_mm256_setzero_ps(); 4]; R];
        let mut lu = [[_mm256_setzero_ps(); 4]; R];
        for j in j0..j1 {
            row_lanes::<R, 4>(e.w.add(2 * j * GU_ROW), xs, &mut lg);
            row_lanes::<R, 4>(e.w.add((2 * j + 1) * GU_ROW), xs, &mut lu);
            for r in 0..R {
                let hg = rb(butterfly(&lg[r]) * e.al_g);
                let hu = rb(butterfly(&lu[r]) * e.al_u);
                *a.add((r0 + r) * F + j) = hg / (1.0 + exp_gpu(-hg)) * hu;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dn_pass<const R: usize>(e: &ExpertCpu, xd: *const u8, r0: usize, c0: usize, c1: usize, y: &[*mut u16]) {
    unsafe {
        let mut xs = [std::ptr::null::<u8>(); R];
        for r in 0..R {
            xs[r] = xd.add((r0 + r) * DN_ACT);
        }
        let mut l = [[_mm256_setzero_ps(); 4]; R];
        let dn = e.w.add(GU_BYTES);
        for col in c0..c1 {
            row_lanes::<R, 1>(dn.add(col * DN_ROW), xs, &mut l);
            for r in 0..R {
                *y[r0 + r].add(col) = to_bf16(butterfly(&l[r]) * e.al_d);
            }
        }
    }
}

/// Quantise the gate / up inputs of n rows into the scratch (bf16 first, the expert's input scale).
pub fn quant_gu(e: &ExpertCpu, x: &[&[f32]], sc: &mut Scratch) {
    let mut fb = [0.0f32; D];
    for (r, xr) in x.iter().enumerate() {
        for i in 0..D {
            fb[i] = rb(xr[i]);
        }
        pack_act(&fb, GU_NB, &e.rc_gu, sc.xa(r));
    }
}

/// Gate / up rows j0..j1 for n rows (inputs from quant_gu) -> act a[r * 512 + j] (f32).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn gu_range(e: &ExpertCpu, n: usize, sc: &Scratch, j0: usize, j1: usize, a: *mut f32) {
    unsafe {
        let xa = sc.xa.as_ptr() as *const u8;
        let mut r0 = 0;
        while r0 < n {
            match n - r0 {
                1 => { gu_pass::<1>(e, xa, r0, j0, j1, a); r0 += 1; }
                2 => { gu_pass::<2>(e, xa, r0, j0, j1, a); r0 += 2; }
                3 => { gu_pass::<3>(e, xa, r0, j0, j1, a); r0 += 3; }
                _ => { gu_pass::<4>(e, xa, r0, j0, j1, a); r0 += 4; }
            }
        }
    }
}

/// Hosts other than x86_64: the CPU expert kernel is AVX2 only (CpuMoe::load refuses there).
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn gu_range(_e: &ExpertCpu, _n: usize, _sc: &Scratch, _j0: usize, _j1: usize, _a: *mut f32) {
    panic!("fe-q4cpu: the CPU expert kernel needs an x86_64 host with AVX2")
}

/// Quantise the down inputs (act a [n][512], bf16 first) into the scratch.
pub fn quant_dn(e: &ExpertCpu, a: &[f32], n: usize, sc: &mut Scratch) {
    let mut ab = [0.0f32; F];
    for r in 0..n {
        for j in 0..F {
            ab[j] = rb(a[r * F + j]);
        }
        pack_act(&ab, DN_NB, &e.rc_dn, sc.xd(r));
    }
}

/// Down columns c0..c1 for n rows (inputs from quant_dn) -> y[r][col] bf16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dn_range(e: &ExpertCpu, n: usize, sc: &Scratch, c0: usize, c1: usize, y: &[*mut u16]) {
    unsafe {
        let xd = sc.xd.as_ptr() as *const u8;
        let mut r0 = 0;
        while r0 < n {
            match n - r0 {
                1 => { dn_pass::<1>(e, xd, r0, c0, c1, y); r0 += 1; }
                2 => { dn_pass::<2>(e, xd, r0, c0, c1, y); r0 += 2; }
                3 => { dn_pass::<3>(e, xd, r0, c0, c1, y); r0 += 3; }
                _ => { dn_pass::<4>(e, xd, r0, c0, c1, y); r0 += 4; }
            }
        }
    }
}

/// Hosts other than x86_64: the CPU expert kernel is AVX2 only (CpuMoe::load refuses there).
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn dn_range(_e: &ExpertCpu, _n: usize, _sc: &Scratch, _c0: usize, _c1: usize, _y: &[*mut u16]) {
    panic!("fe-q4cpu: the CPU expert kernel needs an x86_64 host with AVX2")
}

/// One expert for rows x[r] (2048 f32 each, the MoE input u): y[r] = bf16(down(act(gate, up))) (2048 each), on
/// this thread. Row-independent: a row's output does not depend on the other rows.
pub fn expert_rows(e: &ExpertCpu, x: &[&[f32]], y: &mut [&mut [u16]], sc: &mut Scratch) {
    let n = x.len();
    assert!(n <= sc.rows && y.len() == n);
    quant_gu(e, x, sc);
    let ap = sc.a.as_mut_ptr();
    unsafe { gu_range(e, n, sc, 0, F, ap) };
    let a = std::mem::take(&mut sc.a);
    quant_dn(e, &a, n, sc);
    sc.a = a;
    let yp: Vec<*mut u16> = y.iter_mut().map(|v| v.as_mut_ptr()).collect();
    unsafe { dn_range(e, n, sc, 0, D, &yp) };
}

/// The act values of the last expert_rows call (for checks): a[r][j], f32 before the down quant.
pub fn last_act(sc: &Scratch, r: usize) -> &[f32] {
    &sc.a[r * F..(r + 1) * F]
}
