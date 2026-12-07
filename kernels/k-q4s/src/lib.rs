//! Qwen4-35B-A3B kernels, the simple / correct set (f32 activations): copied from kernels/k-fnext (the Flash-Next
//! correctness kernels; same family) and adapted (HF GDN head grouping, bf16 KV cache), plus the NVFP4 W4A4 expert
//! path, the FP8 PLE row gather and the bf16 embedding gather. Loaded by crates/fe-q4. Each fast kernel of
//! kernels/k-q4f has its slow twin here.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc)]

extern crate kcommon;
pub mod gemm;
pub mod moe;
use kcommon::smem::Shared;
use kcommon::*;

#[inline(always)]
pub fn h2f_pub(h: u16) -> f32 {
    h2f(h)
}
#[inline(always)]
fn h2f(h: u16) -> f32 {
    let r: f32;
    unsafe { core::arch::asm!("cvt.f32.f16 {r}, {h};", r = out(reg32) r, h = in(reg16) h, options(pure, nomem, nostack)) }
    r
}
#[inline(always)]
fn w8(v: [u32; 4], bf: bool) -> [f32; 8] {
    if bf {
        bf16::unpack8(v)
    } else {
        let mut o = [0.0f32; 8];
        unroll!(i in 4 => {
            o[2 * i] = h2f(v[i] as u16);
            o[2 * i + 1] = h2f((v[i] >> 16) as u16);
        });
        o
    }
}
#[inline(always)]
unsafe fn ld8(p: *const f32) -> [f32; 8] {
    let a = ldg_nc_v4(p as *const u32);
    let b = ldg_nc_v4(p.add(4) as *const u32);
    [f32::from_bits(a[0]), f32::from_bits(a[1]), f32::from_bits(a[2]), f32::from_bits(a[3]), f32::from_bits(b[0]),
        f32::from_bits(b[1]), f32::from_bits(b[2]), f32::from_bits(b[3])]
}

/// y[r][j] = (acc ? y[r][j] : 0) + scale * sum_k w[j][k] x[r][k]. w: [n][k] f16 (bf = 0) or bf16 (bf = 1).
/// grid = (ceil(n / 8), ceil(rows / 4)), block 256: a warp per output, 4 rows per block. k % 8 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gemv_h(y: *mut f32, x: *const f32, w: *const u16, k: u32, n: u32, rows: u32,
    scale: f32, bf: u32, acc: u32) {
    let j = bid_x() * 8 + warp_id();
    if j >= n {
        return;
    }
    let r0 = bid_y() * 4;
    let nr = if rows - r0 < 4 { rows - r0 } else { 4 };
    let wr = w.add(j as usize * k as usize);
    let mut a = [0.0f32; 4];
    let mut i = lane() * 8;
    while i < k {
        let wv = w8(ldg_nc_v4(wr.add(i as usize) as *const u32), bf != 0);
        unroll!(r in 4 => {
            if (r as u32) < nr {
                let xv = ld8(x.add((r0 as usize + r) * k as usize + i as usize));
                let mut s = 0.0f32;
                unroll!(e in 8 => { s = math::fma(wv[e], xv[e], s); });
                a[r] += s;
            }
        });
        i += 256;
    }
    unroll!(r in 4 => {
        let t = warp::sum(a[r]);
        if lane() == 0 && (r as u32) < nr {
            let p = y.add((r0 as usize + r) * n as usize + j as usize);
            *p = if acc != 0 { *p + scale * t } else { scale * t };
        }
    });
}

/// Grouped RMSNorm: y[g][i] = x[g][i] * rsqrt(mean(x[g]^2) + eps) * w[(g % ngw) * d + i] (w null: 1).
/// Groups of d contiguous floats; grid = groups, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_rmsnorm(y: *mut f32, x: *const f32, w: *const f32, d: u32, ngw: u32, eps: f32, rb: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let red: Shared<f32> = kcommon::static_shared!(rn_red, f32, 128);
    let g = bid_x() as usize;
    let xb = g * d as usize;
    let yr = y.add(g * d as usize);
    let mut ss = 0.0f32;
    let mut i = tid_x();
    while i < d {
        let v = rdr(x, xb + i as usize, rb);
        ss += v * v;
        i += bdim_x();
    }
    let tot = warp::block_sum(ss, red);
    let inv = 1.0 / math::sqrt(tot / d as f32 + eps);
    let wo = (g % ngw.max(1) as usize) * d as usize;
    let mut i = tid_x();
    while i < d {
        let wv = if w.is_null() { 1.0 } else { *w.add(wo + i as usize) };
        *yr.add(i as usize) = rdr(x, xb + i as usize, rb) * inv * wv;
        i += bdim_x();
    }
}

/// x = silu(x), n elements; grid = ceil(n/256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_silu(x: *mut f32, n: u32) {
    let i = bid_x() * 256 + tid_x();
    if i < n {
        let v = *x.add(i as usize);
        *x.add(i as usize) = v / (1.0 + math::exp(-v));
    }
}

/// out = silu(g) * u (n elements; out may alias g); grid = ceil(n/256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_swiglu(out: *mut f32, g: *const f32, u: *const f32, n: u32) {
    let i = bid_x() * 256 + tid_x();
    if i < n {
        let v = *g.add(i as usize);
        *out.add(i as usize) = v / (1.0 + math::exp(-v)) * *u.add(i as usize);
    }
}

/// Stream element i of `p` (f32 storage, or bf16 storage when rb != 0).
#[inline(always)]
pub(crate) unsafe fn rdr(p: *const f32, i: usize, rb: u32) -> f32 {
    if rb != 0 { bf16::to_f32(*(p as *const u16).add(i)) } else { *p.add(i) }
}

/// Store stream element i of `p` (bf16 storage when rb != 0; the values are bf16 already at the reference points).
#[inline(always)]
pub(crate) unsafe fn wrr(p: *mut f32, i: usize, v: f32, rb: u32) {
    if rb != 0 { *(p as *mut u16).add(i) = bf16::from_f32(v) } else { *p.add(i) = v }
}

/// res[r][s][:] = e[r][:] for the hc streams; n = rows * d; grid = ceil(n/256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_hc_init(res: *mut f32, e: *const f32, d: u32, hc: u32, n: u32, rb: u32) {
    let idx = bid_x() * 256 + tid_x();
    if idx < n {
        let (r, i) = (idx / d, idx % d);
        let v = *e.add(idx as usize);
        let mut s = 0;
        while s < hc {
            wrr(res, ((r * hc + s) * d + i) as usize, v, rb);
            s += 1;
        }
    }
}

/// HC mixer output: mixed[r][i] = mean_s xn[r][s][i] * sigmoid(gate[r][s][i]); n = rows * d.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_hc_mix(mixed: *mut f32, xn: *const f32, gate: *const f32, d: u32, hc: u32, n: u32) {
    let idx = bid_x() * 256 + tid_x();
    if idx < n {
        let (r, i) = (idx / d, idx % d);
        let mut acc = 0.0f32;
        let mut s = 0;
        while s < hc {
            let o = ((r * hc + s) * d + i) as usize;
            let gv = *gate.add(o);
            acc += *xn.add(o) * (1.0 / (1.0 + math::exp(-gv)));
            s += 1;
        }
        *mixed.add(idx as usize) = acc / hc as f32;
    }
}

/// HC combine: res[r][s][i] += out[r][i] * 2 sigmoid(inj[r * ldi + s]); n = rows * hc * d.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_hc_combine(res: *mut f32, out: *const f32, inj: *const f32, d: u32, hc: u32, ldi: u32,
    n: u32, bf: u32) {
    let idx = bid_x() * 256 + tid_x();
    if idx < n {
        let i = idx % d;
        let rs = idx / d;
        let (r, s) = (rs / hc, rs % hc);
        let w = inj_w(*inj.add((r * ldi + s) as usize), bf);
        let rb = bf & 2;
        let v = comb(rdr(res, idx as usize, rb), *out.add((r * d + i) as usize), w, bf);
        wrr(res, idx as usize, v, rb);
    }
}

/// 2 sigmoid(inj); bf != 0: the reference bf16 chain 2 bf16(sigmoid(bf16(inj))).
#[inline(always)]
fn inj_w(v: f32, bf: u32) -> f32 {
    if bf & 1 != 0 { 2.0 * bf16::round(1.0 / (1.0 + math::exp(-bf16::round(v)))) } else { 2.0 / (1.0 + math::exp(-v)) }
}

/// x + y w; bf != 0: the reference bf16 chain bf16(x + bf16(bf16(y) w)) (streams stay bf16 values).
#[inline(always)]
fn comb(x: f32, y: f32, w: f32, bf: u32) -> f32 {
    if bf & 1 != 0 { bf16::round(x + bf16::round(bf16::round(y) * w)) } else { x + y * w }
}

/// dst f32 [n] = src streams (bf16 storage when rb != 0). grid = ceil(n/256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_res_f32(dst: *mut f32, src: *const f32, n: u32, rb: u32) {
    let i = bid_x() * 256 + tid_x();
    if i < n {
        *dst.add(i as usize) = rdr(src, i as usize, rb);
    }
}

/// In-place round to bf16 (values stay f32). grid = ceil(n/256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_round_bf16(x: *mut f32, n: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let i = bid_x() * 256 + tid_x();
    if i < n {
        *x.add(i as usize) = bf16::round(*x.add(i as usize));
    }
}

/// In-place silu of bf16(x), rounded to bf16 (the reference hc down -> silu chain). grid = ceil(n/256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_silu_b(x: *mut f32, n: u32) {
    let i = bid_x() * 256 + tid_x();
    if i < n {
        let v = bf16::round(*x.add(i as usize));
        *x.add(i as usize) = bf16::round(v / (1.0 + math::exp(-v)));
    }
}

/// PLE gate per (row, stream): s = dot(key_n, q_n) / sqrt(d); gate = sigmoid(sign(s) sqrt(max(|s|, 1e-6)));
/// gated[r][s][:] = value[r][:] * gate. grid = rows * hc, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_ple_gate(gated: *mut f32, key_n: *const f32, q_n: *const f32, value: *const f32,
    d: u32, hc: u32, bf: u32) {
    let red: Shared<f32> = kcommon::static_shared!(pg_red, f32, 128);
    let g = bid_x() as usize;
    let r = g / hc as usize;
    let kr = key_n.add(g * d as usize);
    let qr = q_n.add(g * d as usize);
    let mut acc = 0.0f32;
    let mut i = tid_x();
    while i < d {
        let p = *kr.add(i as usize) * *qr.add(i as usize);
        acc += if bf != 0 { bf16::round(p) } else { p };
        i += bdim_x();
    }
    let rb = |v: f32| if bf != 0 { bf16::round(v) } else { v };
    // bf != 0: the reference bf16 chain (product, sum, / sqrt(d), sqrt, sigmoid, gated value each rounded)
    let s = rb(rb(warp::block_sum(acc, red)) / math::sqrt(d as f32));
    let mag = rb(math::sqrt(math::maxf(if s < 0.0 { -s } else { s }, 1e-6)));
    let sg = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
    let gate = rb(1.0 / (1.0 + math::exp(-(sg * mag))));
    let mut i = tid_x();
    while i < d {
        *gated.add(g * d as usize + i as usize) = rb(*value.add(r * d as usize + i as usize) * gate);
        i += bdim_x();
    }
}

/// PLE dilated causal depthwise conv + residual: conv[t][c] = sum_k w[c][k] xn[t - (K-1-k) dil][c] (history: hist
/// [(K-1) dil][C], oldest first); res[t][c] += gated[t][c] + silu(conv). Then hist = the last (K-1) dil inputs.
/// K = 4. co (optional): the silu(conv) rows. grid = ceil(C/256), block 256 (thread per channel, rows in order).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_ple_conv(res: *mut f32, gated: *const f32, xn: *const f32, w: *const f32,
    hist: *mut f32, rows: u32, ch: u32, dil: u32, co: *mut f32, ro: u32, bf: u32) {
    let c = bid_x() * 256 + tid_x();
    if c >= ch {
        return;
    }
    let hl = 3 * dil; // history length
    let wv = [*w.add(c as usize * 4), *w.add(c as usize * 4 + 1), *w.add(c as usize * 4 + 2), *w.add(c as usize * 4 + 3)];
    // value at sequence index q of concat(hist, xn)
    let at = |q: u32| -> f32 {
        if q < hl { *hist.add((q * ch + c) as usize) } else { *xn.add(((q - hl) * ch + c) as usize) }
    };
    let mut t = 0;
    while t < rows {
        let q = t + hl;
        let mut acc = 0.0f32;
        let mut k = 0u32;
        while k < 4 {
            acc += wv[k as usize] * at(q - (3 - k) * dil);
            k += 1;
        }
        let o = (t * ch + c) as usize;
        // bf != 0: bf16 conv output, bf16 silu (reference conv1d / silu on bf16 tensors)
        let acc = if bf & 1 != 0 { bf16::round(acc) } else { acc };
        let sv = acc / (1.0 + math::exp(-acc));
        let sv = if bf & 1 != 0 { bf16::round(sv) } else { sv };
        if !co.is_null() {
            *co.add(o) = sv;
        }
        let pv = *gated.add(o) + sv;
        // bf != 0: the reference adds the bf16 PLE output to the bf16 streams in bf16
        let x0 = rdr(res, o, bf & 2);
        wrr(res, o, if bf & 1 != 0 { bf16::round(x0 + bf16::round(pv)) } else { x0 + pv }, bf & 2);
        t += 1;
    }
    let mut j = 0;
    while j < hl && ro == 0 {
        let v = at(rows + j);
        *hist.add((j * ch + c) as usize) = v;
        j += 1;
    }
}

/// silu of the GDN conv sum, q4f's GDN flag bits (k-q4f gdn.rs): bf & 2: y rounded to bf16 first (torch bf16 conv1d);
/// bf & 3: the output rounded to bf16
#[inline(always)]
fn conv_act(y: f32, bf: u32) -> f32 {
    let y = if bf & 2 != 0 { bf16::round(y) } else { y };
    let sv = y / (1.0 + math::exp(-y));
    if bf & 3 != 0 { bf16::round(sv) } else { sv }
}

/// GDN causal conv (kernel 4) + SiLU with carried state [3][C] (oldest first): out[t][c] = silu(w0 x[t-3] + w1 x[t-2]
/// + w2 x[t-1] + w3 x[t]); x rows of stride ldx. grid = ceil(C/256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gdn_conv(out: *mut f32, x: *const f32, ldx: u32, w: *const f32, state: *mut f32,
    rows: u32, ch: u32, ro: u32, bf: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let c = bid_x() * 256 + tid_x();
    if c >= ch {
        return;
    }
    let (w0, w1, w2, w3) = (*w.add(c as usize * 4), *w.add(c as usize * 4 + 1), *w.add(c as usize * 4 + 2), *w.add(c as usize * 4 + 3));
    let mut s0 = *state.add(c as usize);
    let mut s1 = *state.add((ch + c) as usize);
    let mut s2 = *state.add((2 * ch + c) as usize);
    let mut t = 0;
    while t < rows {
        let xv = *x.add((t * ldx + c) as usize);
        let y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv;
        *out.add((t * ch + c) as usize) = conv_act(y, bf);
        s0 = s1;
        s1 = s2;
        s2 = xv;
        t += 1;
    }
    if ro == 0 {
        *state.add(c as usize) = s0;
        *state.add((ch + c) as usize) = s1;
        *state.add((2 * ch + c) as usize) = s2;
    }
}

/// q4_gdn_conv's outputs (same expression, same bits) with rows in parallel: grid = (ceil(ch / 256), ceil(rows / 16)),
/// block 256; thread = one channel x 16 consecutive rows. The state is NOT advanced (q4_gdn_conv_adv after it).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gdn_conv_p(out: *mut f32, x: *const f32, ldx: u32, w: *const f32, state: *const f32,
    rows: u32, ch: u32, bf: u32) {
    let c = bid_x() * 256 + tid_x();
    if c >= ch {
        return;
    }
    let t0 = bid_y() * 16;
    let (w0, w1, w2, w3) = (*w.add(c as usize * 4), *w.add(c as usize * 4 + 1), *w.add(c as usize * 4 + 2), *w.add(c as usize * 4 + 3));
    // value at row q (q < 0: the carried state, oldest first)
    let at = |q: i32| -> f32 {
        if q < 0 { *state.add(((3 + q) as u32 * ch + c) as usize) } else { *x.add((q as u32 * ldx + c) as usize) }
    };
    let mut s0 = at(t0 as i32 - 3);
    let mut s1 = at(t0 as i32 - 2);
    let mut s2 = at(t0 as i32 - 1);
    let mut t = t0;
    let te = (t0 + 16).min(rows);
    while t < te {
        let xv = *x.add((t * ldx + c) as usize);
        let y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv;
        *out.add((t * ch + c) as usize) = conv_act(y, bf);
        s0 = s1;
        s1 = s2;
        s2 = xv;
        t += 1;
    }
}

/// Advance the GDN conv state past `rows` input rows (the last 3 of state ++ x). grid = ceil(ch / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gdn_conv_adv(state: *mut f32, x: *const f32, ldx: u32, rows: u32, ch: u32) {
    let c = bid_x() * 256 + tid_x();
    if c >= ch {
        return;
    }
    let v = [*state.add(c as usize), *state.add((ch + c) as usize), *state.add((2 * ch + c) as usize)];
    let at = |q: u32| -> f32 { if q < 3 { v[q as usize] } else { *x.add(((q - 3) * ldx + c) as usize) } };
    let n = rows + 3;
    let (a0, a1, a2) = (at(n - 3), at(n - 2), at(n - 1));
    *state.add(c as usize) = a0;
    *state.add((ch + c) as usize) = a1;
    *state.add((2 * ch + c) as usize) = a2;
}

/// Gated delta rule, rows in order. grid = (nvh, 512 / block), block 512 or 128 (value columns split over grid.y): thread t owns value column j = t / 4 and key rows
/// (t % 4) * 32 .. +32 of the head's fp32 state S[i][j] (state [h][128][128], i = key dim).
/// conv: [rows][C] post conv+silu (q: nkh heads at 0, k at nkh*128, v: nvh heads at 2 nkh*128); v head h reads
/// q/k head h / (nvh / nkh) (HF repeat_interleave grouping). ab: rows of stride ldab, alpha at 0, beta at nvh. o: [rows][nvh][128].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gdn_rec(o: *mut f32, conv: *const f32, ab: *const f32, ldab: u32, dt_bias: *const f32,
    ssm_a: *const f32, state: *mut f32, rows: u32, nkh: u32, nvh: u32, eps: f32, ro: u32, bf: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let qs: Shared<f32> = kcommon::static_shared!(gr_q, f32, 512);
    let ks: Shared<f32> = kcommon::static_shared!(gr_k, f32, 512);
    let red: Shared<f32> = kcommon::static_shared!(gr_red, f32, 16);
    let h = bid_x();
    let t = tid_x();
    // value columns split over grid.y slices: blockDim / 4 columns each (512 threads x 1 slice, or 128 x 4)
    let j = bid_y() * (bdim_x() >> 2) + (t >> 2);
    let part = t & 3;
    let kh = h / (nvh / nkh);
    let ch = 2 * nkh * 128 + nvh * 128;
    let sp = state.add((h * 128 * 128) as usize);
    let mut s = [0.0f32; 32];
    unroll!(ii in 32 => { s[ii] = *sp.add(((part * 32 + ii as u32) * 128 + j) as usize); });
    let dtb = *dt_bias.add(h as usize);
    let sa = *ssm_a.add(h as usize);
    let mut r = 0;
    while r < rows {
        let cr = conv.add((r * ch) as usize);
        // q / k of this head into shared, l2-normalised (warp 0: q, warp 1: k)
        let mut i = t;
        while i < 256 {
            let (src, dst) = if i < 128 { (cr.add((kh * 128 + i) as usize), qs.add(i)) } else {
                (cr.add((nkh * 128 + kh * 128 + i - 128) as usize), ks.add(i - 128))
            };
            dst.st(*src);
            i += bdim_x();
        }
        sync_threads();
        if t < 64 {
            let w = t >> 5; // 0: q, 1: k
            let buf = if w == 0 { qs } else { ks };
            let l = lane();
            let mut ss = 0.0f32;
            unroll!(e in 4 => { let v = buf.at(l * 4 + e as u32); ss += v * v; });
            let tot = warp::sum(ss);
            if l == 0 {
                red.set(w, 1.0 / math::sqrt(tot + eps));
            }
        }
        sync_threads();
        let qn = red.at(0) / math::sqrt(128.0);
        let kn = red.at(1);
        let abr = ab.add((r * ldab) as usize);
        let g = math::softplus(*abr.add(h as usize) + dtb) * sa;
        // bf & 4: the reference beta = sigmoid(b) on a bf16 tensor
        let beta = 1.0 / (1.0 + math::exp(-*abr.add((nvh + h) as usize)));
        let beta = if bf & 4 != 0 { bf16::round(beta) } else { beta };
        let decay = math::exp(g);
        let vj = *cr.add((2 * nkh * 128 + h * 128 + j) as usize);
        let mut sk = 0.0f32;
        unroll!(ii in 32 => {
            s[ii] *= decay;
            sk += s[ii] * ks.at(part * 32 + ii as u32) * kn;
        });
        sk += warp::shfl_xor(sk, 1);
        sk += warp::shfl_xor(sk, 2);
        let delta = (vj - sk) * beta;
        let mut oq = 0.0f32;
        unroll!(ii in 32 => {
            s[ii] += ks.at(part * 32 + ii as u32) * kn * delta;
            oq += s[ii] * qs.at(part * 32 + ii as u32) * qn;
        });
        oq += warp::shfl_xor(oq, 1);
        oq += warp::shfl_xor(oq, 2);
        if part == 0 && !o.is_null() {
            *o.add(((r * nvh + h) * 128 + j) as usize) = oq;
        }
        sync_threads();
        r += 1;
    }
    if ro == 0 {
        unroll!(ii in 32 => { *sp.add(((part * 32 + ii as u32) * 128 + j) as usize) = s[ii]; });
    }
}

/// GDN gated norm: y[r][h][:] = rmsnorm(o[r][h][:]) * w * sigmoid(z[r][h][:]) (head dim 128, warp per head).
/// grid = (rows, nvh / 8), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gdn_gnorm(y: *mut f32, o: *const f32, z: *const f32, ldz: u32, w: *const f32, nvh: u32,
    eps: f32, bf: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let r = bid_x();
    let h = bid_y() * 8 + warp_id();
    if h >= nvh {
        return;
    }
    let l = lane();
    let base = ((r * nvh + h) * 128 + l * 4) as usize;
    let mut x = [0.0f32; 4];
    let mut ss = 0.0f32;
    // bf & 1: the reference RMSNormGated on bf16 tensors: o and z bf16, bf16(x inv), bf16(w that), then the f32 gate
    // product rounded to bf16
    let b = bf & 1 != 0;
    unroll!(e in 4 => {
        let v = *o.add(base + e);
        x[e] = if b { bf16::round(v) } else { v };
        ss += x[e] * x[e];
    });
    let inv = 1.0 / math::sqrt(warp::sum(ss) / 128.0 + eps);
    unroll!(e in 4 => {
        let zv = *z.add((r * ldz + h * 128 + l * 4) as usize + e);
        let wv = *w.add((l * 4) as usize + e);
        *y.add(base + e) = if b {
            let hn = bf16::round(bf16::round(x[e] * inv) * wv);
            bf16::round(hn * (1.0 / (1.0 + math::exp(-bf16::round(zv)))))
        } else {
            x[e] * inv * wv * (1.0 / (1.0 + math::exp(-zv)))
        };
    });
}

/// Paged K / V: the pool cell of logical cell `c` of a slot, through its page table `pt` (pages of 1 << psh cells:
/// pt[c >> psh] is the page). pt null: the cell itself (kc / vc already point at the slot's cells).
#[inline(always)]
pub unsafe fn page_cell(pt: *const u32, psh: u32, c: u32) -> u32 {
    if pt.is_null() { c } else { (*pt.add((c >> psh) as usize) << psh) | (c & ((1u32 << psh) - 1)) }
}

/// Attention prep: q heads (from qf rows of stride ldq, head h at h * qstride) and k heads RMS-normed, roped
/// (neox pairs i, i + nrot/2 over the first nrot dims; cos / sin tables [rows][nrot/2]), k and v stored into the
/// f32 caches at cell pos0 + r ([cell][nkv][hd]; paged through pt / psh, see page_cell). grid = (rows, nq + nkv),
/// block = hd (256).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_attn_prep(qo: *mut f32, kc: *mut u16, vc: *mut u16, qf: *const f32, ldq: u32,
    qstride: u32, kx: *const f32, vx: *const f32, ldkv: u32, qnw: *const f32, knw: *const f32, cs: *const f32,
    sn: *const f32, nq: u32, nkv: u32, nrot: u32, pos0: u32, eps: f32, pt: *const u32, psh: u32, bf: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let red: Shared<f32> = kcommon::static_shared!(ap_red, f32, 128);
    // bf != 0: the reference points (projections already bf16): norm out bf16, cos / sin bf16, rope op by op in bf16
    let b = bf != 0;
    let rr = |x: f32| if b { bf16::round(x) } else { x };
    let xs: Shared<f32> = kcommon::static_shared!(ap_x, f32, 2048);
    let r = bid_x();
    let h = bid_y();
    let i = tid_x();
    let hd = bdim_x();
    let isq = h < nq;
    let src = if isq { qf.add((r * ldq + h * qstride + i) as usize) } else { kx.add((r * ldkv + (h - nq) * hd + i) as usize) };
    let v = *src;
    let tot = warp::block_sum(v * v, red);
    let wv = if isq { *qnw.add(i as usize) } else { *knw.add(i as usize) };
    let xn = rr(v * (1.0 / math::sqrt(tot / hd as f32 + eps)) * wv);
    xs.set(i, xn);
    sync_threads();
    let half = nrot / 2;
    let mut out = xn;
    if i < nrot {
        let p = i % half;
        let c = rr(*cs.add((r * half + p) as usize));
        let s = rr(*sn.add((r * half + p) as usize));
        out = if b {
            // rotate_half: r(x c) + r(rot(x) s), rot(x) = (-x2, x1); the sum rounded
            if i < half { rr(rr(xn * c) - rr(xs.at(i + half) * s)) } else { rr(rr(xn * c) + rr(xs.at(i - half) * s)) }
        } else if i < half { xn * c - xs.at(i + half) * s } else { xn * c + xs.at(i - half) * s };
    }
    if isq {
        *qo.add(((r * nq + h) * hd + i) as usize) = out;
    } else {
        let kh = h - nq;
        let cell = page_cell(pt, psh, pos0 + r) as usize;
        *kc.add((cell * nkv as usize + kh as usize) * hd as usize + i as usize) = bf16::from_f32(out);
        *vc.add((cell * nkv as usize + kh as usize) * hd as usize + i as usize) = bf16::from_f32(*vx.add((r * ldkv + kh * hd + i) as usize));
    }
}

/// Causal attention over the bf16 caches for rows at cells pos0 + r (cells 0 ..= pos0 + r, or the seln[r] cells
/// sel[r][..] when sel is not null: the QSA selection), output gated by
/// sigmoid(gate[r][h * gstride + d]). q [rows][nq][256]; out [rows][nq][256]. grid = (rows, nq), block 256
/// (8 warps over the cells, lane = 8 dims).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_attn(out: *mut f32, q: *const f32, kc: *const u16, vc: *const u16, gate: *const f32,
    ldg: u32, gstride: u32, nq: u32, nkv: u32, pos0: u32, scale: f32, sel: *const u32, seln: *const u32, ldsel: u32,
    pt: *const u32, psh: u32, bf: u32) {
    let sm: Shared<f32> = kcommon::static_shared!(at_m, f32, 64);
    let sl: Shared<f32> = kcommon::static_shared!(at_l, f32, 64);
    let sacc: Shared<f32> = kcommon::static_shared!(at_acc, f32, 8192);
    let r = bid_x();
    let h = bid_y();
    let kh = h / (nq / nkv);
    let w = warp_id();
    let l = lane();
    let qv = ld8(q.add(((r * nq + h) * 256 + l * 8) as usize));
    // dense: cells 0 ..= pos0 + r; QSA: the row's selected cells
    let dense = sel.is_null();
    let n = if dense { pos0 + r + 1 } else { *seln.add(r as usize) };
    let mut m = f32::NEG_INFINITY;
    let mut ls = 0.0f32;
    let mut acc = [0.0f32; 8];
    let mut pi = w;
    while pi < n {
        let p = page_cell(pt, psh, if dense { pi } else { *sel.add((r * ldsel + pi) as usize) });
        let kv = bf16::unpack8(ldg_nc_v4(kc.add(((p * nkv + kh) * 256 + l * 8) as usize) as *const u32));
        let mut d = 0.0f32;
        unroll!(e in 8 => { d = math::fma(qv[e], kv[e], d); });
        let sc = warp::sum(d) * scale;
        let mn = math::maxf(m, sc);
        let a = math::exp(m - mn);
        let b = math::exp(sc - mn);
        let vv = bf16::unpack8(ldg_nc_v4(vc.add(((p * nkv + kh) * 256 + l * 8) as usize) as *const u32));
        unroll!(e in 8 => { acc[e] = acc[e] * a + b * vv[e]; });
        ls = ls * a + b;
        m = mn;
        pi += 8;
    }
    if l == 0 {
        sm.set(w, m);
        sl.set(w, ls);
    }
    unroll!(e in 8 => { sacc.set(w * 256 + l * 8 + e as u32, acc[e]); });
    sync_threads();
    // thread t combines dim t over the 8 warps
    let t = tid_x();
    let mut mm = f32::NEG_INFINITY;
    unroll!(k in 8 => { mm = math::maxf(mm, sm.at(k as u32)); });
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    unroll!(k in 8 => {
        let mk = sm.at(k as u32);
        if mk != f32::NEG_INFINITY {
            let f = math::exp(mk - mm);
            num += sacc.at(k as u32 * 256 + t) * f;
            den += sl.at(k as u32) * f;
        }
    });
    let gv = *gate.add((r * ldg + h * gstride + t) as usize);
    // bf != 0: the reference (q4f's attn epilogue): bf16 attention output times bf16 sigmoid(gate), rounded
    *out.add(((r * nq + h) * 256 + t) as usize) = if bf != 0 {
        bf16::round(bf16::round(num / den) * bf16::round(1.0 / (1.0 + math::exp(-gv))))
    } else {
        num / den * (1.0 / (1.0 + math::exp(-gv)))
    };
}

/// out[r][i] = moe[r][i] + sh[r][i] * sigmoid(glog[r]); n = rows * d.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_moe_out(out: *mut f32, moe: *const f32, sh: *const f32, glog: *const f32, d: u32, n: u32,
    bf: u32) {
    let idx = bid_x() * 256 + tid_x();
    if idx < n {
        let gl = *glog.add((idx / d) as usize);
        *out.add(idx as usize) = if bf != 0 {
            // reference: bf16(bf16(routed) + bf16(bf16(sigmoid(bf16(g))) bf16(shared)))
            let g = bf16::round(1.0 / (1.0 + math::exp(-bf16::round(gl))));
            bf16::round(bf16::round(*moe.add(idx as usize)) + bf16::round(g * bf16::round(*sh.add(idx as usize))))
        } else {
            *moe.add(idx as usize) + *sh.add(idx as usize) / (1.0 + math::exp(-gl))
        };
    }
}

/// In-place neox rope over the first nrot dims of `nh` heads of `hd` per row (cos / sin tables [rows][nrot/2]).
/// grid = (rows, nh), block = hd.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_rope_rows(x: *mut f32, cs: *const f32, sn: *const f32, nh: u32, nrot: u32, rs: u32) {
    let xs: Shared<f32> = kcommon::static_shared!(rr_x, f32, 2048);
    let r = bid_x();
    let h = bid_y();
    let i = tid_x();
    let hd = bdim_x();
    let p = x.add(((r * nh + h) * hd + i) as usize);
    let v = *p;
    xs.set(i, v);
    sync_threads();
    let half = nrot / 2;
    if i < nrot {
        let k = i % half;
        let c = *cs.add((r * rs + k) as usize);
        let s = *sn.add((r * rs + k) as usize);
        *p = if i < half { v * c - xs.at(i + half) * s } else { v * c + xs.at(i - half) * s };
    }
}

/// Mean of each block of `kp` raw indexer keys: out[j][:] = mean_k raw[(b0 + j) kp + k][:]. grid = nb, block = d.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_idx_pool(out: *mut f32, raw: *const f32, b0: u32, kp: u32) {
    let j = bid_x();
    let i = tid_x();
    let d = bdim_x();
    let mut acc = 0.0f32;
    let mut k = 0;
    while k < kp {
        acc += *raw.add((((b0 + j) * kp + k) * d + i) as usize);
        k += 1;
    }
    *out.add((j * d + i) as usize) = acc * (1.0 / kp as f32);
}

/// QSA block scores: score[r][b] = scale * sum_h relu(q[r][h] . pooled[b]) for the blocks visible to row r
/// (b < (pos0 + r + 1) / kp), -inf for the rest up to ld. q [rows][nh][128]; pooled bf16 [b][128].
/// grid = (rows, ceil(ld / 8)), block 256 (warp per block).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_idx_score(score: *mut f32, q: *const f32, pooled: *const u16, nh: u32, pos0: u32,
    kp: u32, ld: u32, scale: f32) {
    let r = bid_x();
    let b = bid_y() * 8 + warp_id();
    if b >= ld {
        return;
    }
    let nv = (pos0 + r + 1) / kp;
    let l = lane();
    let out = score.add((r * ld + b) as usize);
    if b >= nv {
        if l == 0 {
            *out = f32::NEG_INFINITY;
        }
        return;
    }
    let pk = pooled.add((b * 128 + l * 4) as usize);
    let kv = [bf16::to_f32(*pk), bf16::to_f32(*pk.add(1)), bf16::to_f32(*pk.add(2)), bf16::to_f32(*pk.add(3))];
    let mut tot = 0.0f32;
    let mut h = 0;
    while h < nh {
        let qp = q.add(((r * nh + h) * 128 + l * 4) as usize);
        let d = warp::sum(*qp * kv[0] + *qp.add(1) * kv[1] + *qp.add(2) * kv[2] + *qp.add(3) * kv[3]);
        tot += math::maxf(d, 0.0);
        h += 1;
    }
    if l == 0 {
        *out = tot * scale;
    }
}

/// Numerics emulation of the reference (checks only): mode 1 = q8_1 round trip per 32 values (d = amax / 127 held
/// as f16, q = round(x / d)), mode 2 = round to bf16. grid = ceil(n / 256), block 256 (n % 32 == 0).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_emu_round(y: *mut f32, x: *const f32, n: u32, mode: u32) {
    let i = bid_x() * 256 + tid_x();
    if i >= n {
        return;
    }
    let v = *x.add(i as usize);
    if mode == 2 {
        *y.add(i as usize) = bf16::round(v);
        return;
    }
    let a = warp::max(if v < 0.0 { -v } else { v });
    let d = h2f(f2h(a / 127.0));
    let q = if a == 0.0 { 0.0 } else { rintf(v / (a / 127.0)) };
    *y.add(i as usize) = q * d;
}

#[inline(always)]
fn f2h(f: f32) -> u16 {
    let h: u16;
    unsafe { core::arch::asm!("cvt.rn.f16.f32 {h}, {f};", h = out(reg16) h, f = in(reg32) f, options(pure, nomem, nostack)) }
    h
}
#[inline(always)]
fn rintf(f: f32) -> f32 {
    // roundf: half away from zero
    let a = if f < 0.0 { -f } else { f };
    let r: f32;
    unsafe { core::arch::asm!("cvt.rmi.f32.f32 {r}, {f};", r = out(reg32) r, f = in(reg32) a + 0.5, options(pure, nomem, nostack)) }
    if f < 0.0 { -r } else { r }
}

/// Commit a causal-conv history after a speculative verify: state [hl][C] (oldest first) becomes the last hl rows of
/// concat(state, x[0..n]) (x rows of stride ldx). grid = ceil(C / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_conv_shift(state: *mut f32, x: *const f32, ldx: u32, n: u32, ch: u32, hl: u32) {
    let c = bid_x() * 256 + tid_x();
    if c >= ch {
        return;
    }
    let mut j = 0;
    while j < hl {
        let q = n + j; // index into concat(state, x)
        let v = if q < hl { *state.add((q * ch + c) as usize) } else { *x.add(((q - hl) * ldx + c) as usize) };
        *state.add((j * ch + c) as usize) = v;
        j += 1;
    }
}

/// out[r][:] = f32(bf16 table[ids[r]][:]); grid = rows, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_embed(out: *mut f32, table: *const u16, ids: *const u32, d: u32) {
    let r = bid_x();
    let row = table.add(*ids.add(r as usize) as usize * d as usize);
    let mut i = tid_x();
    while i < d {
        *out.add((r * d + i) as usize) = bf16::to_f32(*row.add(i as usize));
        i += bdim_x();
    }
}

/// PLE n-gram rows: out[r][h][:] = e4m3 table[idx[r][h]][:] * scale (nh heads of dd values per row).
/// grid = (rows, nh), block = dd (128).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_ple_gather(out: *mut f32, table: *const u8, idx: *const u32, nh: u32, dd: u32, scale: f32) {
    let r = bid_x();
    let h = bid_y();
    let i = tid_x();
    let row = *idx.add((r * nh + h) as usize) as usize;
    let b = *table.add(row * dd as usize + i as usize);
    *out.add(((r * nh + h) * dd + i) as usize) = moe::e4m3(b) * scale;
}

/// dst[r][0..cols] = src[r][0..cols] (row strides ldd / lds floats); grid = (ceil(cols / 256), rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_copy2d(dst: *mut f32, ldd: u32, src: *const f32, lds: u32, cols: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let r = bid_y();
    let c = bid_x() * 256 + tid_x();
    if c < cols {
        *dst.add((r * ldd + c) as usize) = *src.add((r * lds + c) as usize);
    }
}

/// out[r][i] = silu(x[r][i]) * x[r][f + i] (x rows of 2f: gate then up); grid = (ceil(f / 256), rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_swiglu_ld(out: *mut f32, x: *const f32, f: u32, bf: u32) {
    let r = bid_y();
    let i = bid_x() * 256 + tid_x();
    if i < f {
        let g = *x.add((r * 2 * f + i) as usize);
        let u = *x.add((r * 2 * f + f + i) as usize);
        *out.add((r * f + i) as usize) = if bf != 0 {
            // reference shared expert: bf16(bf16(silu(bf16(g))) bf16(u))
            let gb = bf16::round(g);
            bf16::round(bf16::round(gb / (1.0 + math::exp(-gb))) * bf16::round(u))
        } else {
            g / (1.0 + math::exp(-g)) * u
        };
    }
}

/// dst[r][:] = *src[r] (cols f32 each; src = device row pointers). grid = (ceil(cols / 256), rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gather_ptrs(dst: *mut f32, src: *const u64, cols: u32) {
    let j = bid_x() * 256 + tid_x();
    let r = bid_y() as usize;
    if j < cols {
        let p = *src.add(r) as *const f32;
        *dst.add(r * cols as usize + j as usize) = *p.add(j as usize);
    }
}

#[inline(always)]
unsafe fn red_add_u32(p: *mut u32, v: u32) {
    core::arch::asm!("red.add.u32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v, options(nostack));
}

/// Block-wide exclusive scan of v (block of up to 1024 threads); returns (exclusive prefix, block total). Uses 32
/// words of `ws`; the caller syncs before `ws` is reused.
#[inline(always)]
unsafe fn block_scan_u32(v: u32, ws: Shared<u32>) -> (u32, u32) {
    let t = tid_x();
    let l = lane();
    let w = t >> 5;
    let nw = bdim_x() >> 5;
    let mut x = v;
    let mut d = 1;
    while d < 32 {
        let y = warp::shfl_up_u32(x, d);
        if l >= d {
            x += y;
        }
        d <<= 1;
    }
    if l == 31 {
        ws.set(w, x);
    }
    sync_threads();
    if w == 0 {
        let mut s = if l < nw { ws.at(l) } else { 0 };
        let mut d = 1;
        while d < 32 {
            let y = warp::shfl_up_u32(s, d);
            if l >= d {
                s += y;
            }
            d <<= 1;
        }
        if l < nw {
            ws.set(l, s);
        }
    }
    sync_threads();
    let off = if w == 0 { 0 } else { ws.at(w - 1) };
    let tot = ws.at(nw - 1);
    (off + x - v, tot)
}

/// Score bits as an ordered key (scores are >= 0; -0.0 counts as +0.0, as the host comparison does).
#[inline(always)]
fn qs_key(b: u32) -> u32 {
    if b == 0x8000_0000 { 0 } else { b }
}

/// QSA token selection on the device (the host path's exact result): per query row r (position p = pos0 + r) with
/// nv = (p + 1) / kp complete groups: nv <= top -> every cell 0..=p; else the top `top` groups by score (scores are
/// relu sums >= 0, so their f32 bits order as u32; ties -> lower group index), in ascending group order, each as its kp
/// cells, then the open tail p - tl + 1 ..= p. sel [rows][ldsel], seln [rows]. Radix select (4 x 8-bit passes) then
/// an index-order compaction. grid = rows, block = 1024.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_qsa_select(sel: *mut u32, seln: *mut u32, score: *const f32, nv_max: u32, pos0: u32,
    kp: u32, top: u32, ldsel: u32) {
    let hist: Shared<u32> = kcommon::static_shared!(qs_hist, u32, 1024);
    let ws1: Shared<u32> = kcommon::static_shared!(qs_ws1, u32, 128);
    let ws2: Shared<u32> = kcommon::static_shared!(qs_ws2, u32, 128);
    let misc: Shared<u32> = kcommon::static_shared!(qs_misc, u32, 16);
    let r = bid_x();
    let t = tid_x();
    let nt = bdim_x();
    let p = pos0 + r;
    let nv = (p + 1) / kp;
    let srow = sel.add((r * ldsel) as usize);
    if nv <= top {
        let mut i = t;
        while i <= p {
            *srow.add(i as usize) = i;
            i += nt;
        }
        if t == 0 {
            *seln.add(r as usize) = p + 1;
        }
        return;
    }
    let sc = score.add((r * nv_max) as usize) as *const u32;
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut rem = top;
    let mut pass = 0u32;
    while pass < 4 {
        let shift = 24 - 8 * pass;
        let mut i = t;
        while i < 256 {
            hist.set(i, 0);
            i += nt;
        }
        sync_threads();
        let mut i = t;
        while i < nv {
            let key = qs_key(*sc.add(i as usize));
            if key & mask == prefix {
                red_add_u32(hist.add((key >> shift) & 255).generic(), 1);
            }
            i += nt;
        }
        sync_threads();
        if t == 0 {
            let mut cum = 0u32;
            let mut b = 255u32;
            loop {
                let h = hist.at(b);
                if cum + h >= rem || b == 0 {
                    break;
                }
                cum += h;
                b -= 1;
            }
            misc.set(0, b);
            misc.set(1, rem - cum);
        }
        sync_threads();
        let b = misc.at(0);
        rem = misc.at(1);
        prefix |= b << shift;
        mask |= 255 << shift;
        sync_threads();
        pass += 1;
    }
    let tkey = prefix;
    let mut base_c = 0u32;
    let mut base_e = 0u32;
    let mut i0 = 0u32;
    while i0 < nv {
        let i = i0 + t;
        let valid = i < nv;
        let key = if valid { qs_key(*sc.add(i as usize)) } else { 0 };
        let eq = valid && key == tkey;
        let gt = valid && key > tkey;
        let (e_ex, e_tot) = block_scan_u32(eq as u32, ws1);
        let take = gt || (eq && base_e + e_ex < rem);
        let (c_ex, c_tot) = block_scan_u32(take as u32, ws2);
        if take {
            let q = base_c + c_ex;
            let mut k = 0;
            while k < kp {
                *srow.add((q * kp + k) as usize) = i * kp + k;
                k += 1;
            }
        }
        base_e += e_tot;
        base_c += c_tot;
        sync_threads();
        i0 += nt;
    }
    let tl = (p + 1) % kp;
    if t < tl {
        *srow.add((top * kp + t) as usize) = p + 1 - tl + t;
    }
    if t == 0 {
        *seln.add(r as usize) = top * kp + tl;
    }
}

/// Row argmax (first index among equal maxima, as the host scan): ids[r] = argmax_j x[r][j]. grid = rows, block 1024.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_argmax(ids: *mut u32, x: *const f32, n: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let sv: Shared<f32> = kcommon::static_shared!(am_v, f32, 128);
    let si: Shared<u32> = kcommon::static_shared!(am_i, u32, 128);
    let r = bid_x();
    let t = tid_x();
    let row = x.add((r * n) as usize);
    let mut bv = f32::NEG_INFINITY;
    let mut bi = u32::MAX;
    let mut j = t;
    while j < n {
        let v = *row.add(j as usize);
        if v > bv || bi == u32::MAX {
            bv = v;
            bi = j;
        }
        j += bdim_x();
    }
    let mut d = 16;
    while d > 0 {
        let ov = warp::shfl_xor(bv, d);
        let oi = warp::shfl_xor_u32(bi, d);
        if ov > bv || (ov == bv && oi < bi) {
            bv = ov;
            bi = oi;
        }
        d >>= 1;
    }
    if lane() == 0 {
        sv.set(t >> 5, bv);
        si.set(t >> 5, bi);
    }
    sync_threads();
    if t < 32 {
        let nw = bdim_x() >> 5;
        bv = if t < nw { sv.at(t) } else { f32::NEG_INFINITY };
        bi = if t < nw { si.at(t) } else { u32::MAX };
        let mut d = 16;
        while d > 0 {
            let ov = warp::shfl_xor(bv, d);
            let oi = warp::shfl_xor_u32(bi, d);
            if ov > bv || (ov == bv && oi < bi) {
                bv = ov;
                bi = oi;
            }
            d >>= 1;
        }
        if t == 0 {
            *ids.add(r as usize) = bi;
        }
    }
}

/// Indexer compressed keys, the reference's bf16 chain op by op: per group j (b0 + j) the kp raw keys rounded to bf16,
/// their f32 mean rounded to bf16, (1+w) rmsnorm (f32 inside) rounded to bf16, neox rope on the first nrot dims at the
/// group's start position (each of x*cos, rotate_half(x)*sin and their sum rounded to bf16). out bf16 [nb][d];
/// cs / sn: the rope table at position (b0 + j) kp is cs + j * rs. grid = nb, block = d (<= 256).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_idx_key_b(out: *mut u16, raw: *const f32, w: *const f32, cs: *const f32, sn: *const f32,
    b0: u32, kp: u32, nrot: u32, rs: u32, eps: f32, rg: u32, bf: u32) {
    // PDL: the next kernel may start (it waits for this one in kcommon::pdl_wait)
    kcommon::pdl_trigger();
    let red: Shared<f32> = kcommon::static_shared!(ik_red, f32, 128);
    let ys: Shared<f32> = kcommon::static_shared!(ik_y, f32, 1024);
    let j = bid_x();
    let i = tid_x();
    let d = bdim_x();
    let mut acc = 0.0f32;
    let mut k = 0;
    while k < kp {
        // raw: a ring of rg groups (group b at b % rg)
        acc += bf16::round(*raw.add(((((b0 + j) % rg) * kp + k) * d + i) as usize));
        k += 1;
    }
    let m = bf16::round(acc / kp as f32);
    let tot = warp::block_sum(m * m, red);
    let inv = 1.0 / math::sqrt(tot / d as f32 + eps);
    let y = bf16::round(m * inv * *w.add(i as usize));
    ys.set(i, y);
    sync_threads();
    let half = nrot / 2;
    let mut o = y;
    if i < nrot {
        let kk = i % half;
        // bf != 0: the reference's cos / sin tables are bf16
        let (c, s) = (*cs.add((j * rs + kk) as usize), *sn.add((j * rs + kk) as usize));
        let (c, s) = if bf != 0 { (bf16::round(c), bf16::round(s)) } else { (c, s) };
        let rot = if i < half { -ys.at(i + half) } else { ys.at(i - half) };
        o = bf16::round(bf16::round(y * c) + bf16::round(rot * s));
    }
    *out.add((j * d + i) as usize) = bf16::from_f32(o);
}

/// Indexer queries in place, the reference's bf16 chain: q [rows][nh][d] (projection output) rounded to bf16, (1+w)
/// rmsnorm rounded to bf16, neox rope at the row's position (per-op bf16 rounding). cs / sn of row r at cs + r * rs.
/// grid = (rows, nh), block = d.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_idx_q_b(q: *mut f32, w: *const f32, cs: *const f32, sn: *const f32, nh: u32, nrot: u32,
    rs: u32, eps: f32, bf: u32) {
    let red: Shared<f32> = kcommon::static_shared!(iq_red, f32, 128);
    let ys: Shared<f32> = kcommon::static_shared!(iq_y, f32, 1024);
    let r = bid_x();
    let h = bid_y();
    let i = tid_x();
    let d = bdim_x();
    let p = q.add(((r * nh + h) * d + i) as usize);
    let x = bf16::round(*p);
    let tot = warp::block_sum(x * x, red);
    let inv = 1.0 / math::sqrt(tot / d as f32 + eps);
    let y = bf16::round(x * inv * *w.add(i as usize));
    ys.set(i, y);
    sync_threads();
    let half = nrot / 2;
    let mut o = y;
    if i < nrot {
        let kk = i % half;
        let (c, s) = (*cs.add((r * rs + kk) as usize), *sn.add((r * rs + kk) as usize));
        let (c, s) = if bf != 0 { (bf16::round(c), bf16::round(s)) } else { (c, s) };
        let rot = if i < half { -ys.at(i + half) } else { ys.at(i - half) };
        o = bf16::round(bf16::round(y * c) + bf16::round(rot * s));
    }
    *p = o;
}

/// q4_rmsnorm with the output rounded to bf16 (y = bf16(x inv w), same sums and order as q4_rmsnorm) and each group's
/// inv kept: the prompt-kind hc mix converts once and never writes the f32 normalised streams. grid = groups, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_hc_norm_b(yb: *mut u16, inv_out: *mut f32, x: *const f32, w: *const f32, d: u32, ngw: u32,
    eps: f32, rb: u32) {
    let red: Shared<f32> = kcommon::static_shared!(hn_red, f32, 128);
    let g = bid_x() as usize;
    let xb = g * d as usize;
    let yr = yb.add(g * d as usize);
    let mut ss = 0.0f32;
    let mut i = tid_x();
    while i < d {
        let v = rdr(x, xb + i as usize, rb);
        ss += v * v;
        i += bdim_x();
    }
    let tot = warp::block_sum(ss, red);
    let inv = 1.0 / math::sqrt(tot / d as f32 + eps);
    if tid_x() == 0 {
        *inv_out.add(g) = inv;
    }
    let wo = (g % ngw.max(1) as usize) * d as usize;
    let mut i = tid_x();
    while i < d {
        *yr.add(i as usize) = bf16::from_f32(rdr(x, xb + i as usize, rb) * inv * *w.add(wo + i as usize));
        i += bdim_x();
    }
}

/// q4_hc_mix with xn recomputed from the streams (xn = res inv w, q4_rmsnorm's expression): mixed[r][i] =
/// mean_s xn[r][s][i] * sigmoid(gate[r][s][i]); w period hc groups; n = rows * d. Same bits as rmsnorm + q4_hc_mix.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_hc_mix_r(mixed: *mut f32, res: *const f32, inv: *const f32, w: *const f32,
    gate: *const f32, d: u32, hc: u32, n: u32, bf: u32) {
    let idx = bid_x() * 256 + tid_x();
    if idx < n {
        let (r, i) = (idx / d, idx % d);
        let mut acc = 0.0f32;
        let mut s = 0;
        while s < hc {
            let o = ((r * hc + s) * d + i) as usize;
            let gv = *gate.add(o);
            let xn = rdr(res, o, bf & 2) * *inv.add((r * hc + s) as usize) * *w.add((s * d + i) as usize);
            if bf & 1 != 0 {
                // reference: m = bf16(sigmoid(bf16(up))), bf16(m bf16(xn)), bf16 mean (f32 sum, one rounding)
                let m = bf16::round(1.0 / (1.0 + math::exp(-bf16::round(gv))));
                acc += bf16::round(m * bf16::round(xn));
            } else {
                acc += xn * (1.0 / (1.0 + math::exp(-gv)));
            }
            s += 1;
        }
        let u = acc / hc as f32;
        *mixed.add(idx as usize) = if bf & 1 != 0 { bf16::round(u) } else { u };
    }
}

/// q4_hc_combine then q4_hc_norm_b in one pass (same expressions, same bits): res[g][:] += out[r][:] * 2 sigmoid(inj[r
/// ldi + s]) for group g = (r, s), then its rms norm to bf16 + inv. grid = rows * hc, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_hc_comb_norm_b(yb: *mut u16, inv_out: *mut f32, res: *mut f32, out: *const f32,
    inj: *const f32, ldi: u32, w: *const f32, d: u32, hc: u32, eps: f32, bf: u32) {
    let red: Shared<f32> = kcommon::static_shared!(hcn_red, f32, 128);
    let g = bid_x() as usize;
    let (r, s) = (g / hc as usize, g % hc as usize);
    let wi = inj_w(*inj.add(r * ldi as usize + s), bf);
    let rb = bf & 2;
    let xb = g * d as usize;
    let orow = out.add(r * d as usize);
    let yr = yb.add(g * d as usize);
    let mut ss = 0.0f32;
    let mut i = tid_x();
    while i < d {
        let v = comb(rdr(res, xb + i as usize, rb), *orow.add(i as usize), wi, bf);
        wrr(res, xb + i as usize, v, rb);
        ss += v * v;
        i += bdim_x();
    }
    let tot = warp::block_sum(ss, red);
    let inv = 1.0 / math::sqrt(tot / d as f32 + eps);
    if tid_x() == 0 {
        *inv_out.add(g) = inv;
    }
    let wo = s * d as usize;
    let mut i = tid_x();
    while i < d {
        *yr.add(i as usize) = bf16::from_f32(rdr(res, xb + i as usize, rb) * inv * *w.add(wo + i as usize));
        i += bdim_x();
    }
}
