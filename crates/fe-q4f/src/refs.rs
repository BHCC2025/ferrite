//! CPU references of the k-q4f kernels: the same operations in the same order (fma = f32::mul_add, the GPU's
//! butterfly / block reductions simulated lane by lane, kcommon's exp_det). Bit for bit except where the GPU
//! uses the MUFU exp (`ex2.approx`, as fe-q4's slow kernels do): there `exp_mufu` approximates it and q4f-check
//! compares within a few ulps, feeding the GPU's own value to the next stage so integer outputs stay exact.

pub fn bf(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
pub fn to_bf(f: f32) -> u16 {
    let b = f.to_bits();
    if f.is_nan() {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
pub fn rb(f: f32) -> f32 {
    bf(to_bf(f))
}

/// kcommon::math::exp_det (bit-exact).
pub fn exp_det(x: f32) -> f32 {
    let t = x * std::f32::consts::LOG2_E;
    let t = if t > 128.0 { 128.0 } else if t < -150.0 { -150.0 } else { t };
    let n = (t + 12582912.0) - 12582912.0;
    let f = t - n;
    let mut p = 1.535336188319500e-4f32;
    p = p.mul_add(f, 1.339887440266574e-3);
    p = p.mul_add(f, 9.618437357674640e-3);
    p = p.mul_add(f, 5.550332471162809e-2);
    p = p.mul_add(f, 2.402264791363012e-1);
    p = p.mul_add(f, 6.931472028550421e-1);
    let r = f.mul_add(p, 1.0);
    let ni = n as i32;
    let n1 = ni / 2;
    let n2 = ni - n1;
    r * f32::from_bits(((n1 + 127) as u32) << 23) * f32::from_bits(((n2 + 127) as u32) << 23)
}
/// kcommon::math::exp (ex2.approx of x * log2 e), approximated with the exact 2^t of the same t.
pub fn exp_mufu(x: f32) -> f32 {
    let t = x * std::f32::consts::LOG2_E;
    (t as f64).exp2() as f32
}

/// The GPU butterfly over n lanes (xor n/2 .. 1); every lane ends with the same value.
pub fn butterfly(v: &[f32]) -> f32 {
    let n = v.len();
    let mut a = v.to_vec();
    let mut s = n / 2;
    while s >= 1 {
        let b = a.clone();
        for l in 0..n {
            a[l] = b[l] + b[l ^ s];
        }
        s /= 2;
    }
    a[0]
}

/// q4f_gemv's raw sum t for one (row, column): ks warps over K, lanes over 8-element chunks, per-chunk fma partial.
pub fn gemv_dot(x: &[f32], w: &[u16], k: usize, ks: usize) -> f32 {
    let span = k / ks;
    let nch = span / 8;
    let mut parts = Vec::with_capacity(ks);
    for p in 0..ks {
        let k0 = p * span;
        let mut lanes = [0.0f32; 32];
        for (l, acc) in lanes.iter_mut().enumerate() {
            let mut i = l;
            while i < nch {
                let mut s = 0.0f32;
                for j in 0..8 {
                    let e = k0 + i * 8 + j;
                    s = bf(w[e]).mul_add(x[e], s);
                }
                *acc += s;
                i += 32;
            }
        }
        parts.push(butterfly(&lanes));
    }
    let mut y = parts[0];
    for v in &parts[1..] {
        y += v;
    }
    y
}

/// q4f_rmsnorm / fe-q4 q4_rmsnorm of one group (block 256, thread-strided sum, block_sum).
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let mut th = [0.0f32; 256];
    for (t, acc) in th.iter_mut().enumerate() {
        let mut i = t;
        while i < d {
            *acc += x[i] * x[i];
            i += 256;
        }
    }
    let mut ws = [0.0f32; 32];
    for q in 0..8 {
        ws[q] = butterfly(&th[q * 32..q * 32 + 32]);
    }
    let tot = butterfly(&ws);
    let inv = 1.0 / (tot / d as f32 + eps).sqrt();
    (0..d).map(|i| x[i] * inv * w[i]).collect()
}

/// q4f_upmix for one row: lo [256], wup [8192][256] bf16, xn [4][2048] -> mixed [2048].
pub fn upmix(lo: &[f32], wup: &[u16], xn: &[f32], exp: fn(f32) -> f32) -> Vec<f32> {
    (0..2048)
        .map(|i| {
            let mut acc = 0.0f32;
            for s in 0..4 {
                let wr = &wup[(s * 2048 + i) * 256..(s * 2048 + i + 1) * 256];
                let lanes: Vec<f32> = (0..32)
                    .map(|l| {
                        let mut a = 0.0f32;
                        for j in 0..8 {
                            a = bf(wr[l * 8 + j]).mul_add(lo[l * 8 + j], a);
                        }
                        a
                    })
                    .collect();
                let g = butterfly(&lanes);
                acc += xn[s * 2048 + i] * (1.0 / (1.0 + exp(-g)));
            }
            acc / 4.0
        })
        .collect()
}

// ---- NVFP4 ----------------------------------------------------------------------------------------------------

pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

pub fn e4m3_to_f32(b: u8) -> f32 {
    let e = ((b >> 3) & 15) as u32;
    let m = (b & 7) as u32;
    let v = if e == 0 { m as f32 / 512.0 } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

fn nearest(t: &[f32], a: f32) -> usize {
    let mut i = t.partition_point(|&v| v < a);
    if i == t.len() {
        return t.len() - 1;
    }
    if i > 0 {
        let (lo, hi) = (a - t[i - 1], t[i] - a);
        if lo < hi || (lo == hi && (i - 1) % 2 == 0) {
            i -= 1;
        }
    }
    i
}

/// f32 -> e4m3 (RNE, saturating to +-448).
pub fn f32_to_e4m3(x: f32) -> u8 {
    use std::sync::OnceLock;
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    let t = T.get_or_init(|| (0..127u8).map(e4m3_to_f32).collect());
    let c = nearest(t, x.abs()) as u8;
    if x.is_sign_negative() && c != 0 { c | 0x80 } else if x.is_sign_negative() { 0x80 } else { c }
}

/// f32 -> e2m1 value (RNE, saturating to +-6).
pub fn e2m1_val(x: f32) -> f32 {
    let c = nearest(&E2M1[..8], x.abs());
    if x.is_sign_negative() { -E2M1[c] } else { E2M1[c] }
}

static RCP: std::sync::Mutex<std::collections::BTreeMap<u32, f32>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
static RCP_MISS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Install device rcp.approx.ftz results (x, rcp(x)) for the references.
pub fn rcp_install(xs: &[f32], ys: &[f32]) {
    let mut m = RCP.lock().unwrap();
    for (x, y) in xs.iter().zip(ys) {
        m.insert(x.to_bits(), *y);
    }
}

/// Reference calls of rcp_ftz that had no device value (fell back to 1 / x).
pub fn rcp_misses() -> usize {
    RCP_MISS.load(std::sync::atomic::Ordering::Relaxed)
}

/// rcp.approx.ftz.f32 as the device computes it (from the installed table; 1 / x and a counted miss otherwise).
pub fn rcp_ftz(x: f32) -> f32 {
    match RCP.lock().unwrap().get(&x.to_bits()) {
        Some(&y) => y,
        None => {
            RCP_MISS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            1.0 / x
        }
    }
}

/// fe-q4's activation quant of one 16-block (bf16 first): (e2m1 values, scale value).
pub fn quant16(f: &[f32], g: f32) -> ([f32; 16], f32) {
    let fb: Vec<f32> = f.iter().map(|&v| rb(v)).collect();
    let amax = fb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // flashinfer fp4_quantize: sf = e4m3(gs * (amax * rcp(6))), mul = rcp(sf * rcp(gs)), rcp = rcp.approx.ftz
    let sv = e4m3_to_f32(f32_to_e4m3(g * (amax * rcp_ftz(6.0))));
    let mul = if sv != 0.0 { rcp_ftz(sv * rcp_ftz(g)) } else { 0.0 };
    let mut q = [0.0f32; 16];
    for j in 0..16 {
        q[j] = e2m1_val(fb[j] * mul);
    }
    (q, sv)
}

/// Exact block dot: codes (8 bytes = 16 e2m1) against 16 e2m1 values.
pub fn block_dot(codes: &[u8], q: &[f32; 16]) -> f32 {
    let mut s = 0.0f64;
    for j in 0..16 {
        let c = (codes[j / 2] >> (4 * (j % 2))) & 15;
        s += E2M1[c as usize] as f64 * q[j] as f64;
    }
    s as f32
}

/// Lane-strided block-scaled dot (fe-q4's bdot): lane l sums blocks l, l+32, ... then the butterfly.
pub fn bdot(codes: &[u8], sf: &[u8], qa: &[([f32; 16], f32)]) -> f32 {
    let kb = qa.len();
    let lanes: Vec<f32> = (0..32)
        .map(|l| {
            let mut acc = 0.0f32;
            let mut b = l;
            while b < kb {
                acc += block_dot(&codes[b * 8..b * 8 + 8], &qa[b].0) * (e4m3_to_f32(sf[b]) * qa[b].1);
                b += 32;
            }
            acc
        })
        .collect();
    butterfly(&lanes)
}

/// q4f_moe_route for one row of lg (>= 1281 f32): (ids [8], wts [8], sact [512]).
pub fn route(lg: &[f32], exp: fn(f32) -> f32) -> ([i32; 8], [f32; 8], Vec<f32>) {
    let r16 = |v: f32| f32::from_bits((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) & 0xffff_0000);
    let x: Vec<f32> = lg[..256].iter().map(|&v| r16(v)).collect();
    let mx = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let ex: Vec<f32> = x.iter().map(|&v| exp_det(v - mx)).collect();
    let mut s = 0.0f32;
    for v in &ex {
        s += v;
    }
    let p: Vec<f32> = ex.iter().map(|&e| e / s).collect();
    let mut taken = [false; 256];
    let mut ids = [0i32; 8];
    let mut pv = [0.0f32; 8];
    for t in 0..8 {
        let (mut bi, mut bv) = (usize::MAX, -1.0f32);
        for (i, &v) in p.iter().enumerate() {
            if !taken[i] && v > bv {
                bv = v;
                bi = i;
            }
        }
        taken[bi] = true;
        pv[t] = bv;
        ids[t] = bi as i32;
    }
    let mut ts = pv[0];
    for v in &pv[1..] {
        ts += v;
    }
    let mut w = [0.0f32; 8];
    for t in 0..8 {
        w[t] = r16(pv[t] / ts);
    }
    let sact = (0..512).map(|j| lg[257 + j] / (1.0 + exp(-lg[257 + j])) * lg[769 + j]).collect();
    (ids, w, sact)
}

/// One expert's weights in fe-q4's layout (slices of the layer buffers).
pub struct ExpertRef<'a> {
    pub gu_c: &'a [u8],
    pub gu_s: &'a [u8],
    pub gs: [f32; 2],
    pub in_gu: f32,
    pub dn_c: &'a [u8],
    pub dn_s: &'a [u8],
    pub gs_dn: f32,
    pub in_dn: f32,
}

/// q4f_moe_gu for one item: x [2048] -> (h_gate [512], h_up [512], a [512]).
pub fn moe_gu(x: &[f32], e: &ExpertRef, exp: fn(f32) -> f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let g = 1.0 / e.in_gu;
    let qa: Vec<([f32; 16], f32)> = (0..128).map(|b| quant16(&x[b * 16..b * 16 + 16], g)).collect();
    let row = |j: usize| bdot(&e.gu_c[j * 1024..(j + 1) * 1024], &e.gu_s[j * 128..(j + 1) * 128], &qa);
    let hg: Vec<f32> = (0..512).map(|j| row(j) * (e.in_gu * e.gs[0])).collect();
    let hu: Vec<f32> = (0..512).map(|j| row(512 + j) * (e.in_gu * e.gs[1])).collect();
    // the reference rounds the gate / up outputs to bf16 before the act
    let a = (0..512).map(|j| { let (g, u) = (rb(hg[j]), rb(hu[j])); g / (1.0 + exp(-g)) * u }).collect();
    (hg, hu, a)
}

/// q4f_moe_dn for one item: a [512] -> y [2048].
pub fn moe_dn(a: &[f32], e: &ExpertRef) -> Vec<f32> {
    let g = 1.0 / e.in_dn;
    let qa: Vec<([f32; 16], f32)> = (0..32).map(|b| quant16(&a[b * 16..b * 16 + 16], g)).collect();
    (0..2048).map(|c| bdot(&e.dn_c[c * 256..(c + 1) * 256], &e.dn_s[c * 32..(c + 1) * 32], &qa) * (e.in_dn * e.gs_dn)).collect()
}

/// q4f_moe_comb for one row: y [8][2048], sh [2048], glog, inj [4], res [4][2048] -> (moe, out, res').
pub fn comb(y: &[f32], ids: &[i32], wts: &[f32], sh: &[f32], glog: f32, inj: &[f32], res: &[f32], exp: fn(f32) -> f32)
    -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut moe = vec![0.0f32; 2048];
    let mut out = vec![0.0f32; 2048];
    let mut r2 = res.to_vec();
    for c in 0..2048 {
        let mut acc = 0.0f32;
        for s in 0..8 {
            if ids[s] >= 0 && ids[s] < 256 {
                acc += wts[s] * y[s * 2048 + c];
            }
        }
        moe[c] = acc;
        out[c] = acc + sh[c] * (1.0 / (1.0 + exp(-glog)));
        for s in 0..4 {
            let w = 2.0 / (1.0 + exp(-inj[s]));
            r2[s * 2048 + c] += out[c] * w;
        }
    }
    (moe, out, r2)
}

// ---- GDN --------------------------------------------------------------------------------------------------------

/// HF gated delta rule (f64) for one slot: conv rows [rows][8192], ab rows [rows][ldab] (alpha 32 | beta 32),
/// a = -exp(A_log), dt_bias [32], state [32][128 k][128 v] updated in place; returns o [rows][32][128].
pub fn gdn(conv: &[f32], ab: &[f32], ldab: usize, a: &[f32], dtb: &[f32], state: &mut [f32], rows: usize) -> Vec<f32> {
    let mut o = vec![0f32; rows * 4096];
    for h in 0..32 {
        let kh = h / 2;
        let mut st: Vec<f64> = state[h * 16384..(h + 1) * 16384].iter().map(|&v| v as f64).collect();
        for r in 0..rows {
            let c = &conv[r * 8192..(r + 1) * 8192];
            let q: Vec<f64> = c[kh * 128..kh * 128 + 128].iter().map(|&v| v as f64).collect();
            let k: Vec<f64> = c[2048 + kh * 128..2048 + kh * 128 + 128].iter().map(|&v| v as f64).collect();
            let v: Vec<f64> = c[4096 + h * 128..4096 + h * 128 + 128].iter().map(|&v| v as f64).collect();
            let qn = 1.0 / (q.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt() / 128f64.sqrt();
            let kn = 1.0 / (k.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            let x = ab[r * ldab + h] as f64 + dtb[h] as f64;
            let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
            let g = a[h] as f64 * sp;
            let beta = 1.0 / (1.0 + (-(ab[r * ldab + 32 + h] as f64)).exp());
            let dec = g.exp();
            for e in st.iter_mut() {
                *e *= dec;
            }
            for j in 0..128 {
                let mut kv = 0.0;
                for i in 0..128 {
                    kv += st[i * 128 + j] * k[i] * kn;
                }
                let d = (v[j] - kv) * beta;
                for i in 0..128 {
                    st[i * 128 + j] += k[i] * kn * d;
                }
            }
            for j in 0..128 {
                let mut s = 0.0;
                for i in 0..128 {
                    s += st[i * 128 + j] * q[i] * qn;
                }
                o[(r * 32 + h) * 128 + j] = s as f32;
            }
        }
        for (d, &v) in state[h * 16384..(h + 1) * 16384].iter_mut().zip(&st) {
            *d = v as f32;
        }
    }
    o
}

/// The same in f32 (the floor any f32 implementation sits at vs gdn).
pub fn gdn_f32(conv: &[f32], ab: &[f32], ldab: usize, a: &[f32], dtb: &[f32], state: &mut [f32], rows: usize) -> Vec<f32> {
    let mut o = vec![0f32; rows * 4096];
    for h in 0..32 {
        let kh = h / 2;
        let mut st: Vec<f32> = state[h * 16384..(h + 1) * 16384].iter().map(|&v| v as f32).collect();
        for r in 0..rows {
            let c = &conv[r * 8192..(r + 1) * 8192];
            let q: Vec<f32> = c[kh * 128..kh * 128 + 128].iter().map(|&v| v as f32).collect();
            let k: Vec<f32> = c[2048 + kh * 128..2048 + kh * 128 + 128].iter().map(|&v| v as f32).collect();
            let v: Vec<f32> = c[4096 + h * 128..4096 + h * 128 + 128].iter().map(|&v| v as f32).collect();
            let qn = 1.0 / (q.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt() / 128f32.sqrt();
            let kn = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let x = ab[r * ldab + h] as f32 + dtb[h] as f32;
            let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
            let g = a[h] as f32 * sp;
            let beta = 1.0 / (1.0 + (-(ab[r * ldab + 32 + h] as f32)).exp());
            let dec = g.exp();
            for e in st.iter_mut() {
                *e *= dec;
            }
            for j in 0..128 {
                let mut kv = 0.0;
                for i in 0..128 {
                    kv += st[i * 128 + j] * k[i] * kn;
                }
                let d = (v[j] - kv) * beta;
                for i in 0..128 {
                    st[i * 128 + j] += k[i] * kn * d;
                }
            }
            for j in 0..128 {
                let mut s = 0.0;
                for i in 0..128 {
                    s += st[i * 128 + j] * q[i] * qn;
                }
                o[(r * 32 + h) * 128 + j] = s as f32;
            }
        }
        for (d, &v) in state[h * 16384..(h + 1) * 16384].iter_mut().zip(&st) {
            *d = v as f32;
        }
    }
    o
}
