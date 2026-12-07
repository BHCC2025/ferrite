//! NVFP4 helpers: e4m3 / e2m1 conversions and the exact 16-element block dot product.
//!
//! Block dot: e2m1 x e2m1 products are multiples of 0.25 with |p| <= 36, so 8 of them sum exactly in f16
//! (|sum| <= 288 < 512, where the f16 step is 0.25). Each half of an f16x2 accumulator takes 8 products of one
//! 16-block (the even and the odd elements), the two halves are added in f32 (exact), and the block's scale
//! product (e4m3 x e4m3, exact in f32) times that sum is exact too. Only the f32 sums across blocks round,
//! in the order each kernel documents.
use core::arch::asm;

/// f32 -> e4m3 (round to nearest even, saturate to +-448), in the low byte.
#[inline(always)]
pub fn to_e4m3(x: f32) -> u32 {
    let h: u16;
    unsafe {
        asm!("cvt.rn.satfinite.e4m3x2.f32 {h}, {z}, {x};", h = out(reg16) h, z = in(reg32) 0.0f32, x = in(reg32) x,
            options(pure, nomem, nostack));
    }
    (h & 0xff) as u32
}

/// Exact e4m3 -> f32.
#[inline(always)]
pub fn e4m3_to_f32(b: u32) -> f32 {
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

/// Two f32 -> e2m1 (round to nearest even, saturate to +-6) -> back to an exact f16x2 (`a` and `b` keep their
/// places in the pair, the same mapping `e2m1x8_f16` gives a weight byte).
#[inline(always)]
pub fn q_e2m1x2_f16(a: f32, b: f32) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{\n\t.reg .b8 q;\n\tcvt.rn.satfinite.e2m1x2.f32 q, {b}, {a};\n\tcvt.rn.f16x2.e2m1x2 {r}, q;\n\t}}",
            r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack));
    }
    r
}

/// One 32-bit word of codes (8 e2m1, element 0 in the low nibble) -> 4 exact f16x2.
#[inline(always)]
pub fn e2m1x8_f16(w: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    unsafe {
        asm!("{{\n\t.reg .b8 q0, q1, q2, q3;\n\tmov.b32 {{q0, q1, q2, q3}}, {w};\n\t\
              cvt.rn.f16x2.e2m1x2 {r0}, q0;\n\tcvt.rn.f16x2.e2m1x2 {r1}, q1;\n\t\
              cvt.rn.f16x2.e2m1x2 {r2}, q2;\n\tcvt.rn.f16x2.e2m1x2 {r3}, q3;\n\t}}",
            w = in(reg32) w, r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
            options(pure, nomem, nostack));
    }
    [r0, r1, r2, r3]
}

#[inline(always)]
pub fn hfma2(a: u32, b: u32, c: u32) -> u32 {
    let r: u32;
    unsafe {
        asm!("fma.rn.f16x2 {r}, {a}, {b}, {c};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c,
            options(pure, nomem, nostack));
    }
    r
}

/// f16x2 -> (lo + hi) in f32.
#[inline(always)]
pub fn h2sum(h: u32) -> f32 {
    let (a, b): (f32, f32);
    unsafe {
        asm!("{{\n\t.reg .b16 l, h;\n\tmov.b32 {{l, h}}, {x};\n\tcvt.f32.f16 {a}, l;\n\tcvt.f32.f16 {b}, h;\n\t}}",
            x = in(reg32) h, a = out(reg32) a, b = out(reg32) b, options(pure, nomem, nostack));
    }
    a + b
}

/// Exact sum of the 16 products of one block: weight codes w0, w1 (16 e2m1) against 8 f16x2 activations.
#[inline(always)]
pub fn block_dot(w0: u32, w1: u32, x: &[u32; 8]) -> f32 {
    let a = e2m1x8_f16(w0);
    let b = e2m1x8_f16(w1);
    let mut h = 0u32;
    h = hfma2(a[0], x[0], h);
    h = hfma2(a[1], x[1], h);
    h = hfma2(a[2], x[2], h);
    h = hfma2(a[3], x[3], h);
    h = hfma2(b[0], x[4], h);
    h = hfma2(b[1], x[5], h);
    h = hfma2(b[2], x[6], h);
    h = hfma2(b[3], x[7], h);
    h2sum(h)
}

/// rcp.approx.ftz.f32 (TRT-LLM / flashinfer reciprocal_approximate_ftz, used by the reference quantiser).
#[inline(always)]
pub fn rcp_ftz(x: f32) -> f32 {
    let r: f32;
    unsafe {
        core::arch::asm!("rcp.approx.ftz.f32 {r}, {x};", r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack));
    }
    r
}

/// NVFP4-quantize 16 activations (the arithmetic of k-fp4's `fe_fp4_quant`: sf = e4m3(amax16 / 6 * g),
/// q = e2m1(x * (g / sf))) into 8 exact f16x2; returns the scale's value.
#[inline(always)]
pub fn quant16(f: &[f32; 16], g: f32, out: &mut [u32; 8]) -> f32 {
    let mut amax = 0.0f32;
    kcommon::unroll!(j in 16 => {
        amax = amax.max(f[j].abs());
    });
    // flashinfer fp4_quantize: sf = e4m3(gs * (amax * rcp(6))), x * rcp(sf * rcp(gs)), rcp = rcp.approx.ftz
    let sv = e4m3_to_f32(to_e4m3(g * (amax * rcp_ftz(6.0))));
    let mul = if sv != 0.0 { rcp_ftz(sv * rcp_ftz(g)) } else { 0.0 };
    kcommon::unroll!(j in 8 => {
        out[j] = q_e2m1x2_f16(f[2 * j] * mul, f[2 * j + 1] * mul);
    });
    sv
}

/// Eight f32 -> eight e2m1 codes packed in one word (element 0 in the low nibble, the checkpoint's order).
#[inline(always)]
pub fn q_e2m1x8(f: &[f32; 8]) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{\n\t.reg .b8 q0, q1, q2, q3;\n\t\
              cvt.rn.satfinite.e2m1x2.f32 q0, {b0}, {a0};\n\tcvt.rn.satfinite.e2m1x2.f32 q1, {b1}, {a1};\n\t\
              cvt.rn.satfinite.e2m1x2.f32 q2, {b2}, {a2};\n\tcvt.rn.satfinite.e2m1x2.f32 q3, {b3}, {a3};\n\t\
              mov.b32 {r}, {{q0, q1, q2, q3}};\n\t}}",
            r = out(reg32) r, a0 = in(reg32) f[0], b0 = in(reg32) f[1], a1 = in(reg32) f[2], b1 = in(reg32) f[3],
            a2 = in(reg32) f[4], b2 = in(reg32) f[5], a3 = in(reg32) f[6], b3 = in(reg32) f[7],
            options(pure, nomem, nostack));
    }
    r
}

/// quant16's arithmetic with packed outputs: (codes word 0 (elements 0..7), word 1, e4m3 scale byte).
#[inline(always)]
pub fn quant16_packed(f: &[f32; 16], g: f32) -> (u32, u32, u32) {
    let mut amax = 0.0f32;
    kcommon::unroll!(j in 16 => {
        amax = amax.max(f[j].abs());
    });
    let sb = to_e4m3(g * (amax * rcp_ftz(6.0)));
    let sv = e4m3_to_f32(sb);
    let mul = if sv != 0.0 { rcp_ftz(sv * rcp_ftz(g)) } else { 0.0 };
    let mut a = [0.0f32; 8];
    let mut b = [0.0f32; 8];
    kcommon::unroll!(j in 8 => {
        a[j] = f[j] * mul;
        b[j] = f[8 + j] * mul;
    });
    (q_e2m1x8(&a), q_e2m1x8(&b), sb)
}

/// y[i] = rcp_ftz(x[i]) (for the CPU references of the quantiser). grid = ceil(n / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_rcp(y: *mut f32, x: *const f32, n: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let i = kcommon::bid_x() * 256 + kcommon::tid_x();
    if i < n {
        *y.add(i as usize) = rcp_ftz(*x.add(i as usize));
    }
}
