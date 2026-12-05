//! Scalar NVFP4 helpers with the GPU kernels' arithmetic (k-q4f fp4.rs / fe-q4f refs.rs).
//!
//! The activation quantiser is flashinfer's: sf = e4m3(g * (amax * rcp(6))), mul = rcp(sf * rcp(g)), q = e2m1(x * mul),
//! rcp = rcp.approx.ftz.f32. The CPU cannot compute rcp.approx, so every rcp value is taken from a table the device
//! filled ([`Rcp`]): rcp(6), rcp(g) and rcp(sv * rcp(g)) for the 127 non-zero e4m3 scale values, per expert and
//! projection. Without a device table the exact 1 / x is used (counted, for CPU-only benches).

/// f32 -> bf16 (RNE) -> f32 (refs::rb).
#[inline(always)]
pub fn rb(f: f32) -> f32 {
    let b = f.to_bits();
    if f.is_nan() {
        return f32::from_bits(0x7fc0_0000);
    }
    f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

#[inline(always)]
pub fn to_bf16(f: f32) -> u16 {
    let b = f.to_bits();
    if f.is_nan() {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Exact e4m3 -> f32.
#[inline(always)]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let e = ((b >> 3) & 15) as u32;
    let m = (b & 7) as u32;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

/// f32 >= 0 -> e4m3 code (round to nearest even, saturate to 448) = cvt.rn.satfinite.e4m3x2.f32 for x >= 0.
#[inline(always)]
pub fn f32_to_e4m3_pos(x: f32) -> u8 {
    if !(x > 0.0) {
        return 0;
    }
    if x >= 448.0 {
        return 0x7e;
    }
    let bits = x.to_bits();
    let ex = (bits >> 23) as i32 - 127;
    if ex < -6 {
        // subnormal e4m3: steps of 2^-9 (x * 512 is exact); 8 * 2^-9 = 2^-6 is code 0x08, the same number
        return (x * 512.0).round_ties_even() as u8;
    }
    let r = (bits + 0x7_ffff + ((bits >> 20) & 1)) >> 20; // exponent | 3 mantissa bits, rounded (carry ok)
    let c = r - (120 << 3);
    if c > 0x7e { 0x7e } else { c as u8 }
}

/// f32 -> e2m1 (RNE, saturate to 6) as twice its value, signed: one of 0, +-1, 2, 3, 4, 6, 8, 12.
#[inline(always)]
pub fn e2m1_x2(x: f32) -> i8 {
    let a = x.abs();
    let m: i8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        6
    } else if a <= 5.0 {
        8
    } else {
        12
    };
    if x < 0.0 { -m } else { m }
}

/// The device rcp.approx.ftz values one expert projection needs.
#[derive(Clone)]
pub struct Rcp {
    /// rcp(6)
    pub r6: f32,
    /// g = 1 / input_scale (IEEE division, as the kernels)
    pub g: f32,
    /// mul[code] = rcp(e4m3(code) * rcp(g)) for codes 1..=126 (0 for code 0)
    pub mul: [f32; 128],
}

impl Rcp {
    /// Build from a device rcp function (or `|x| 1.0 / x` for CPU-only runs).
    pub fn new(input_scale: f32, rcp: &mut dyn FnMut(f32) -> f32) -> Rcp {
        let g = 1.0 / input_scale;
        let r6 = rcp(6.0);
        let rg = rcp(g);
        let mut mul = [0.0f32; 128];
        for c in 1..127u8 {
            mul[c as usize] = rcp(e4m3_to_f32(c) * rg);
        }
        Rcp { r6, g, mul }
    }
    /// Every x whose rcp this projection needs (for a device table): 6, g, e4m3(c) * rcp(g) given rcp(g).
    pub fn inputs(input_scale: f32) -> (f32, f32) {
        (6.0, 1.0 / input_scale)
    }
}

/// Quantise one 16-block of (already bf16-rounded) values: (2 x e2m1 codes, e4m3 scale code, scale value).
#[inline(always)]
pub fn quant16(f: &[f32], rc: &Rcp) -> ([i8; 16], u8, f32) {
    let mut amax = 0.0f32;
    for v in &f[..16] {
        amax = amax.max(v.abs());
    }
    let sb = f32_to_e4m3_pos(rc.g * (amax * rc.r6));
    let sv = e4m3_to_f32(sb);
    let mul = if sv != 0.0 { rc.mul[sb as usize] } else { 0.0 };
    let mut q = [0i8; 16];
    for j in 0..16 {
        q[j] = e2m1_x2(f[j] * mul);
    }
    (q, sb, sv)
}

/// kcommon::math::exp as the GPU runs it (ex2.approx of x * log2 e), approximated by the exact 2^t of the same t
/// (refs::exp_mufu). ex2.approx is within 2 ulp, so the act differs from the GPU in rare last bits.
#[inline(always)]
pub fn exp_gpu(x: f32) -> f32 {
    let t = x * std::f32::consts::LOG2_E;
    (t as f64).exp2() as f32
}
