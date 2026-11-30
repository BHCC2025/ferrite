//! The canonical arithmetic of a t-format expert, written out in plain scalar code (the text is ARITH.md).
//! Every engine that runs a t expert (the AVX2 kernels here, the card kernels) must give these bits.
//! Slow on purpose: it is the reference the fast kernels are checked against.
use crate::kern::TAB;
use crate::{Fmt, HID, INTER};

pub const LOG2E: f32 = f32::from_bits(0x3FB8_AA3B); // 1.44269502
pub const LN2_HI: f32 = f32::from_bits(0x3F31_8000); // 0.693359375
pub const LN2_LO: f32 = f32::from_bits(0xB95E_8083); // -2.12194442e-4
pub const EXP_P: [f32; 6] = [
    f32::from_bits(0x3950_6967), // 1.98756912e-4
    f32::from_bits(0x3AB7_43CE), // 1.39819994e-3
    f32::from_bits(0x3C08_8908), // 8.33345205e-3
    f32::from_bits(0x3D2A_A9C1), // 4.16657962e-2
    f32::from_bits(0x3E2A_AAAA), // 1.66666657e-1
    f32::from_bits(0x3F00_0000), // 0.5
];
pub const EXP_HI: f32 = 88.0;
pub const EXP_LO: f32 = -87.0;

/// e = exp(-g) by the fixed recipe (ARITH.md section 4). Not libm.
pub fn exp_neg(g: f32) -> f32 {
    let t = (-g).min(EXP_HI).max(EXP_LO);
    let k = (t * LOG2E).round_ties_even();
    let r = (-k).mul_add(LN2_HI, t);
    let r = (-k).mul_add(LN2_LO, r);
    let mut p = EXP_P[0];
    for c in &EXP_P[1..] {
        p = p.mul_add(r, *c);
    }
    let e = p.mul_add(r * r, r) + 1.0;
    e * f32::from_bits(((k as i32 + 127) as u32) << 23)
}

/// h = silu(g) * u.
pub fn swiglu(g: f32, u: f32) -> f32 {
    g / (1.0 + exp_neg(g)) * u
}

/// Quantises one block of 256 values to int8 codes; returns the step d.
pub fn quant_block(v: &[f32], q: &mut [i8]) -> f32 {
    let mut am = 0f32;
    for x in &v[..256] {
        am = am.max(x.abs());
    }
    let d = am / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    for j in 0..256 {
        q[j] = (v[j] * id).round_ties_even() as i32 as i8;
    }
    d
}

/// The 256 integer weights `(q - 2^(B-1)) * sc` of one superblock.
pub fn decode_sb(f: Fmt, q: &[u8], meta: &[u8], w: &mut [i32; 256]) {
    let (b, g) = (f.bits as usize, f.group as usize);
    for (j, w) in w.iter_mut().enumerate() {
        let (c, p) = (j / 32, j % 32);
        let code = match b {
            4 => (q[(c >> 1) * 32 + p] >> (4 * (c & 1))) & 15,
            2 => (q[(c >> 2) * 32 + p] >> (2 * (c & 3))) & 3,
            _ => ((q[(c >> 2) * 32 + p] >> (2 * (c & 3))) & 3) | (((q[64 + p] >> c) & 1) << 2),
        } as i32;
        let gi = j / g;
        let (byte, shift) = if g == 8 {
            let (c, i) = (gi / 4, gi % 4);
            ((i / 2) * 8 + (c & 3) * 2 + (i & 1), 4 * (c / 4))
        } else {
            (gi / 2, 4 * (gi & 1))
        };
        *w = (code - (1 << (b - 1))) * TAB[((meta[2 + byte] >> shift) & 15) as usize] as i32;
    }
}

/// float16 bits to f32 (exact).
pub fn h2f(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = match e {
        0 => m * f32::from_bits(0x3380_0000),                  // m * 2^-24
        31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m / 1024.0) * f32::from_bits(((e - 15 + 127) as u32) << 23),
    };
    if s == 1 { -v } else { v }
}

/// `rows` weight rows of a matrix times `r` activation rows: `out[k][i]`. `xq[k]` holds `nsb * 256` codes, `dx[k]`
/// `nsb` steps.
pub fn gemv(f: Fmt, q: &[u8], meta: &[u8], rows: usize, nsb: usize, xq: &[&[i8]], dx: &[&[f32]], out: &mut [Vec<f32>]) {
    let (qs, ms) = (f.q_sb(), f.meta_sb());
    let mut w = [0i32; 256];
    for i in 0..rows {
        let mut acc = vec![0f32; xq.len()];
        for s in 0..nsb {
            let m = &meta[(i * nsb + s) * ms..];
            decode_sb(f, &q[(i * nsb + s) * qs..], m, &mut w);
            let d = h2f(u16::from_le_bytes([m[0], m[1]]));
            for k in 0..xq.len() {
                let x = &xq[k][s * 256..s * 256 + 256];
                let p: i32 = w.iter().zip(x).map(|(w, x)| w * *x as i32).sum();
                acc[k] = (p as f32).mul_add(d * dx[k][s], acc[k]);
            }
        }
        for k in 0..xq.len() {
            out[k][i] = acc[k];
        }
    }
}

/// One expert for some activation rows: returns (h, y) per row. `q` / `meta`: gate, up, down.
pub fn expert(f: Fmt, q: [&[u8]; 3], meta: [&[u8]; 3], xq: &[&[i8]], dx: &[&[f32]]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let r = xq.len();
    let mut g = vec![vec![0f32; INTER]; r];
    let mut u = vec![vec![0f32; INTER]; r];
    gemv(f, q[0], meta[0], INTER, HID / 256, xq, dx, &mut g);
    gemv(f, q[1], meta[1], INTER, HID / 256, xq, dx, &mut u);
    let h: Vec<Vec<f32>> = (0..r).map(|k| (0..INTER).map(|j| swiglu(g[k][j], u[k][j])).collect()).collect();
    let mut hq = vec![vec![0i8; INTER]; r];
    let mut hd = vec![vec![0f32; INTER / 256]; r];
    for k in 0..r {
        for s in 0..INTER / 256 {
            hd[k][s] = quant_block(&h[k][s * 256..], &mut hq[k][s * 256..]);
        }
    }
    let mut y = vec![vec![0f32; HID]; r];
    let hqr: Vec<&[i8]> = hq.iter().map(|v| v.as_slice()).collect();
    let hdr: Vec<&[f32]> = hd.iter().map(|v| v.as_slice()).collect();
    gemv(f, q[2], meta[2], HID, INTER / 256, &hqr, &hdr, &mut y);
    (h, y)
}
