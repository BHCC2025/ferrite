//! NVFP4 W4A4 routed experts, the slow exact path (the twin of k-q4f's fast MoE).
//!
//! Items i = r * TOPK + s (row r, slot s; ids[i] < 0 skips the item). Per item:
//!   q4_moe_qx    x[r] -> bf16 -> NVFP4 with g = 1 / in_gu[e]: codes [i][K/2], scales [i][K/16] (fe-fp4 quant_fp4_row)
//!   q4_moe_gu    h[i][j] = alpha_j * sum_b sa[b] sw[j][b] sum_{k in b} ca[k] cw[j][k], j < 2F (rows 0..F gate, F..2F up),
//!                alpha_j = in_gu[e] * gs_gu[e][j >= F]  (the block-scaled MMA's arithmetic: e2m1 x e2m1 sums are exact)
//!   q4_moe_act   a = silu(g) * u -> bf16 -> NVFP4 with 1 / in_dn[e]
//!   q4_moe_dn    y[i][j] = in_dn[e] * gs_dn[e] * (the same block sum over F)
//!   q4_moe_comb  out[r] = sum_s wts[i] * y[i] in slot order
//! Weights of one layer: gu codes [E][2F][K/2], gu scales [E][2F][K/16], dn codes [E][D][F/2], dn scales [E][D][F/16]
//! (row-major e4m3), gs_gu [E][2], gs_dn [E], in_gu [E], in_dn [E].
use core::arch::asm;
use kcommon::*;

pub const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Exact e4m3 (fn) -> f32.
#[inline(always)]
pub fn e4m3(b: u8) -> f32 {
    let b = b as u32;
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

#[inline(always)]
fn e2m1v(q: u32) -> f32 {
    let v = E2M1[(q & 7) as usize];
    if q & 8 != 0 { -v } else { v }
}

#[inline(always)]
fn to_e4m3(x: f32) -> u8 {
    let h: u16;
    unsafe {
        asm!("cvt.rn.satfinite.e4m3x2.f32 {h}, {z}, {x};", h = out(reg16) h, z = in(reg32) 0.0f32, x = in(reg32) x,
            options(pure, nomem, nostack));
    }
    (h & 0xff) as u8
}

#[inline(always)]
fn to_e2m1x2(lo: f32, hi: f32) -> u8 {
    let r: u32;
    unsafe {
        asm!("{{\n\t.reg .b8 q;\n\tcvt.rn.satfinite.e2m1x2.f32 q, {hi}, {lo};\n\tcvt.u32.u8 {r}, q;\n\t}}",
            r = out(reg32) r, hi = in(reg32) hi, lo = in(reg32) lo, options(pure, nomem, nostack));
    }
    r as u8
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

/// One 16-block of f32 values -> bf16 -> NVFP4 (codes 8 bytes, scale byte), global g.
#[inline(always)]
unsafe fn quant16(v: *const f32, g: f32, codes: *mut u8, sf: *mut u8) {
    let mut f = [0.0f32; 16];
    let mut amax = 0.0f32;
    unroll!(j in 16 => {
        f[j] = bf16::round(*v.add(j));
        amax = math::maxf(amax, if f[j] < 0.0 { -f[j] } else { f[j] });
    });
    // flashinfer fp4_quantize: sf = e4m3(gs * (amax * rcp(6))), x * rcp(sf * rcp(gs)), rcp = rcp.approx.ftz
    let s8 = to_e4m3(g * (amax * rcp_ftz(6.0)));
    let sv = e4m3(s8);
    let mul = if sv != 0.0 { rcp_ftz(sv * rcp_ftz(g)) } else { 0.0 };
    unroll!(j in 8 => {
        *codes.add(j) = to_e2m1x2(f[2 * j] * mul, f[2 * j + 1] * mul);
    });
    *sf = s8;
}

/// Activation quant of each item's row. grid = items, block = K / 16 (thread per block of 16).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_moe_qx(codes: *mut u8, sf: *mut u8, x: *const f32, ids: *const i32, in_gu: *const f32,
    k: u32, topk: u32) {
    let i = bid_x();
    let e = *ids.add(i as usize);
    if e < 0 {
        return;
    }
    let r = i / topk;
    let b = tid_x();
    let g = 1.0 / *in_gu.add(e as usize);
    quant16(x.add((r * k + b * 16) as usize), g, codes.add((i * (k / 2) + b * 8) as usize), sf.add((i * (k / 16) + b) as usize));
}

/// Block-scaled dot of one weight row with one quantized activation row over k: sum_b sa sw sum c c (warp, lane per
/// 16-block strided). Returns the warp total (same order on every call: lane sums, then warp::sum).
#[inline(always)]
unsafe fn bdot(wc: *const u8, ws: *const u8, ac: *const u8, as_: *const u8, k: u32) -> f32 {
    let kb = k / 16;
    let mut acc = 0.0f32;
    let mut b = lane();
    while b < kb {
        let mut s = 0.0f32;
        unroll!(j in 8 => {
            let w = *wc.add((b * 8) as usize + j) as u32;
            let a = *ac.add((b * 8) as usize + j) as u32;
            s += e2m1v(w & 15) * e2m1v(a & 15) + e2m1v(w >> 4) * e2m1v(a >> 4);
        });
        acc += s * (e4m3(*ws.add(b as usize)) * e4m3(*as_.add(b as usize)));
        b += 32;
    }
    warp::sum(acc)
}

/// Gate and up of every item. grid = (2F / 8, items), block 256 (warp per output row j).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_moe_gu(h: *mut f32, codes: *const u8, sf: *const u8, ids: *const i32, wc: *const u8,
    ws: *const u8, gs_gu: *const f32, in_gu: *const f32, k: u32, f: u32) {
    let i = bid_y();
    let e = *ids.add(i as usize);
    if e < 0 {
        return;
    }
    let j = bid_x() * 8 + warp_id();
    if j >= 2 * f {
        return;
    }
    let e = e as usize;
    let row = e * 2 * f as usize + j as usize;
    let t = bdot(wc.add(row * (k / 2) as usize), ws.add(row * (k / 16) as usize), codes.add((i * (k / 2)) as usize),
        sf.add((i * (k / 16)) as usize), k);
    if lane() == 0 {
        let alpha = *in_gu.add(e) * *gs_gu.add(e * 2 + (j >= f) as usize);
        *h.add((i * 2 * f + j) as usize) = t * alpha;
    }
}

/// SwiGLU + down's activation quant. grid = items, block = F / 16.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_moe_act(codes: *mut u8, sf: *mut u8, h: *const f32, ids: *const i32, in_dn: *const f32,
    f: u32) {
    let i = bid_x();
    let e = *ids.add(i as usize);
    if e < 0 {
        return;
    }
    let b = tid_x();
    let mut a = [0.0f32; 16];
    let hr = h.add((i * 2 * f) as usize);
    unroll!(j in 16 => {
        let c = (b * 16) as usize + j;
        let gv = bf16::round(*hr.add(c));
        a[j] = gv / (1.0 + math::exp(-gv)) * bf16::round(*hr.add(f as usize + c));
    });
    let g = 1.0 / *in_dn.add(e as usize);
    quant16(a.as_ptr(), g, codes.add((i * (f / 2) + b * 8) as usize), sf.add((i * (f / 16) + b) as usize));
}

/// Down of every item. grid = (D / 8, items), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_moe_dn(y: *mut f32, codes: *const u8, sf: *const u8, ids: *const i32, wc: *const u8,
    ws: *const u8, gs_dn: *const f32, in_dn: *const f32, f: u32, d: u32) {
    let i = bid_y();
    let e = *ids.add(i as usize);
    if e < 0 {
        return;
    }
    let j = bid_x() * 8 + warp_id();
    if j >= d {
        return;
    }
    let e = e as usize;
    let row = e * d as usize + j as usize;
    let t = bdot(wc.add(row * (f / 2) as usize), ws.add(row * (f / 16) as usize), codes.add((i * (f / 2)) as usize),
        sf.add((i * (f / 16)) as usize), f);
    if lane() == 0 {
        *y.add((i * d + j) as usize) = t * (*in_dn.add(e) * *gs_dn.add(e));
    }
}

/// out[r][:] = sum_s wts[r][s] * y[r * topk + s][:] (slots in order, skipped items add nothing).
/// grid = (ceil(d / 256), rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_moe_comb(out: *mut f32, y: *const f32, ids: *const i32, wts: *const f32, d: u32, topk: u32) {
    let r = bid_y();
    let c = bid_x() * 256 + tid_x();
    if c >= d {
        return;
    }
    let mut acc = 0.0f32;
    let mut s = 0;
    while s < topk {
        let i = r * topk + s;
        if *ids.add(i as usize) >= 0 {
            acc += *wts.add(i as usize) * *y.add((i * d + c) as usize);
        }
        s += 1;
    }
    *out.add((r * d + c) as usize) = acc;
}

/// BF16 experts (the MTP layer): gate and up of every item, h[i][j] = W_e[j] . x[r] (W [E][2F][K] bf16, rows 0..F gate).
/// grid = (2F / 8, items), block 256 (warp per output row).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_bmoe_gu(h: *mut f32, x: *const f32, ids: *const i32, w: *const u16, k: u32, f: u32, topk: u32) {
    let i = bid_y();
    let e = *ids.add(i as usize);
    if e < 0 {
        return;
    }
    let j = bid_x() * 8 + warp_id();
    if j >= 2 * f {
        return;
    }
    let r = i / topk;
    let wr = w.add((e as usize * 2 * f as usize + j as usize) * k as usize);
    let xr = x.add((r * k) as usize);
    let mut acc = 0.0f32;
    let mut c = lane() * 8;
    while c < k {
        let wv = bf16::unpack8(ldg_nc_v4(wr.add(c as usize) as *const u32));
        unroll!(t in 8 => { acc = math::fma(wv[t], *xr.add(c as usize + t), acc); });
        c += 256;
    }
    let tot = warp::sum(acc);
    if lane() == 0 {
        *h.add((i * 2 * f + j) as usize) = tot;
    }
}

/// BF16 experts: SwiGLU + down, y[i][j] = W_e[j] . (silu(g) * u) (W [E][D][F] bf16). grid = (D / 8, items), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_bmoe_dn(y: *mut f32, h: *const f32, ids: *const i32, w: *const u16, f: u32, d: u32) {
    let i = bid_y();
    let e = *ids.add(i as usize);
    if e < 0 {
        return;
    }
    let j = bid_x() * 8 + warp_id();
    if j >= d {
        return;
    }
    let wr = w.add((e as usize * d as usize + j as usize) * f as usize);
    let hr = h.add((i * 2 * f) as usize);
    let mut acc = 0.0f32;
    let mut c = lane() * 8;
    while c < f {
        let wv = bf16::unpack8(ldg_nc_v4(wr.add(c as usize) as *const u32));
        unroll!(t in 8 => {
            let g = bf16::round(*hr.add(c as usize + t));
            let a = bf16::round(g / (1.0 + math::exp(-g)) * bf16::round(*hr.add((f + c) as usize + t)));
            acc = math::fma(wv[t], a, acc);
        });
        c += 256;
    }
    let tot = warp::sum(acc);
    if lane() == 0 {
        *y.add((i * d + j) as usize) = tot;
    }
}

/// res[r][s][:] += y[r][:] for the hc streams; n = rows * hc * d; grid = ceil(n / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_bcast_add(res: *mut f32, h: *const f32, y: *const f32, d: u32, hc: u32, n: u32, rb: u32) {
    let idx = bid_x() * 256 + tid_x();
    if idx < n {
        let i = idx % d;
        let r = idx / (d * hc);
        // res = h + y broadcast over the streams (h must not alias res); rb & 1: the reference adds the two bf16 fc
        // outputs in bf16; rb & 2: res stored as bf16
        let (hv, yv) = (*h.add(idx as usize), *y.add((r * d + i) as usize));
        let v = if rb & 1 != 0 { bf16::round(bf16::round(hv) + bf16::round(yv)) } else { hv + yv };
        crate::wrr(res, idx as usize, v, rb & 2);
    }
}

// ---- prompt kind: experts grouped (rows of one expert contiguous, each expert's segment starting on a 128-row tile),
// NVFP4 x NVFP4 tensor-core GEMMs per expert (fe-fp4 fe_gemm_nvfp4*, tiled scales), these gather / act / combine
// kernels around them. Codes and scales of a row are the decode path's (quant16), only the GEMM differs.

/// Byte offset of NVFP4 scale (row, 16-block b) in fe-fp4's tiled layout (`kb` = K / 16).
#[inline(always)]
fn sf_tiled(row: u32, b: u32, kb: u32) -> u32 {
    ((row >> 7) * (kb >> 3) + (b >> 3)) * 1024 + (row & 127) * 8 + (b & 7)
}

/// Gather + quantize: dest row d takes x[src[d]] (f32 [.][k]) with global g[d]; src[d] == u32::MAX -> a zero row.
/// codes [nd][k/2], scales tiled. grid = ceil(nd * k/16 / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_pf_qx(codes: *mut u8, sf: *mut u8, x: *const f32, src: *const u32, g: *const f32,
    k: u32, nd: u32) {
    let i = bid_x() * 256 + tid_x();
    let kb = k / 16;
    if i >= nd * kb {
        return;
    }
    let d = i / kb;
    let b = i - d * kb;
    let c = codes.add((d * (k / 2) + b * 8) as usize);
    let so = sf_tiled(d, b, kb) as usize;
    let r = *src.add(d as usize);
    if r == u32::MAX {
        unroll!(j in 8 => { *c.add(j) = 0; });
        *sf.add(so) = 0;
        return;
    }
    let mut s8 = 0u8;
    quant16(x.add((r * k + b * 16) as usize), *g.add(d as usize), c, &mut s8 as *mut u8);
    *sf.add(so) = s8;
}

/// SwiGLU of the grouped gate|up GEMM output (bf16 [nd][2f], gate cols 0..f) + down's activation quant with g[d]:
/// a = silu(g) * u in f32 from the bf16 values, -> bf16 -> NVFP4 (codes [nd][f/2], tiled scales). Padding rows
/// (src[d] == u32::MAX) get zeros. grid = ceil(nd * f/16 / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_pf_act(codes: *mut u8, sf: *mut u8, h: *const u16, src: *const u32, g: *const f32,
    f: u32, nd: u32) {
    let i = bid_x() * 256 + tid_x();
    let kb = f / 16;
    if i >= nd * kb {
        return;
    }
    let d = i / kb;
    let b = i - d * kb;
    let c = codes.add((d * (f / 2) + b * 8) as usize);
    let so = sf_tiled(d, b, kb) as usize;
    if *src.add(d as usize) == u32::MAX {
        unroll!(j in 8 => { *c.add(j) = 0; });
        *sf.add(so) = 0;
        return;
    }
    let hr = h.add((d * 2 * f) as usize);
    let mut a = [0.0f32; 16];
    unroll!(j in 16 => {
        let gv = bf16::to_f32(*hr.add((b * 16) as usize + j));
        let uv = bf16::to_f32(*hr.add((f + b * 16) as usize + j));
        a[j] = gv / (1.0 + math::exp(-gv)) * uv;
    });
    let mut s8 = 0u8;
    quant16(a.as_ptr(), *g.add(d as usize), c, &mut s8 as *mut u8);
    *sf.add(so) = s8;
}

/// out[r][j] = sum_s wts[r * topk + s] * y[dest[r * topk + s]][j] in slot order (y bf16 [nd][dm]); dest < 0 skips.
/// grid = (ceil(dm / 256), rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_pf_comb(out: *mut f32, y: *const u16, dest: *const i32, wts: *const f32, dm: u32, topk: u32) {
    let j = bid_x() * 256 + tid_x();
    let r = bid_y();
    if j >= dm {
        return;
    }
    let mut acc = 0.0f32;
    let mut s = 0;
    while s < topk {
        let d = *dest.add((r * topk + s) as usize);
        if d >= 0 {
            acc += *wts.add((r * topk + s) as usize) * bf16::to_f32(*y.add(d as usize * dm as usize + j as usize));
        }
        s += 1;
    }
    *out.add((r * dm + j) as usize) = acc;
}

/// BF16 experts, prompt kind: dst bf16 [nd][k] = x[src[d]] (f32 rows). grid = (ceil(k / 256), nd), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_pf_gather_bf16(dst: *mut u16, x: *const f32, src: *const u32, k: u32) {
    let j = bid_x() * 256 + tid_x();
    let d = bid_y();
    if j < k {
        let r = *src.add(d as usize);
        *dst.add((d * k + j) as usize) = bf16::from_f32(*x.add((r * k + j) as usize));
    }
}

/// a = silu(g) * u -> bf16 (h f32 [nd][2f], gate cols 0..f). grid = (ceil(f / 256), nd), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_pf_swiglu_bf16(dst: *mut u16, h: *const f32, f: u32) {
    let j = bid_x() * 256 + tid_x();
    let d = bid_y();
    if j < f {
        let g = bf16::round(*h.add((d * 2 * f + j) as usize));
        let u = bf16::round(*h.add((d * 2 * f + f + j) as usize));
        *dst.add((d * f + j) as usize) = bf16::from_f32(g / (1.0 + math::exp(-g)) * u);
    }
}

/// As q4_pf_comb with f32 y. grid = (ceil(dm / 256), rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_pf_comb_f32(out: *mut f32, y: *const f32, dest: *const i32, wts: *const f32, dm: u32, topk: u32) {
    let j = bid_x() * 256 + tid_x();
    let r = bid_y();
    if j >= dm {
        return;
    }
    let mut acc = 0.0f32;
    let mut s = 0;
    while s < topk {
        let d = *dest.add((r * topk + s) as usize);
        if d >= 0 {
            acc += *wts.add((r * topk + s) as usize) * *y.add(d as usize * dm as usize + j as usize);
        }
        s += 1;
    }
    *out.add((r * dm + j) as usize) = acc;
}

/// exp(x) for x <= 0 to ~1 ulp (Cody-Waite reduction + degree-6 polynomial; 0 below -87): the router softmax.
#[inline(always)]
fn exp_acc(x: f32) -> f32 {
    if x < -87.0 {
        return 0.0;
    }
    let n = (x * 1.442695040888963f32 + 12582912.0) - 12582912.0;
    let r = math::fma(-n, 0.693145751953125, x);
    let r = math::fma(-n, 1.428606765330187e-6, r);
    let mut p = 1.0f32 / 720.0;
    p = math::fma(p, r, 1.0 / 120.0);
    p = math::fma(p, r, 1.0 / 24.0);
    p = math::fma(p, r, 1.0 / 6.0);
    p = math::fma(p, r, 0.5);
    p = math::fma(p, r, 1.0);
    p = math::fma(p, r, 1.0);
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// Prompt-row router on the device (the host `route` rule): x = bf16(logits) (256 a row); top-8 by x, ties to the
/// lower expert id, in descending order; p = exp(x - max) / S; weights bf16(p_s / (p_0 + .. + p_7)). One warp a row,
/// block 256 (8 rows), grid = ceil(rows / 8).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_route_pf(ids: *mut i32, wts: *mut f32, lg: *const f32, rows: u32, bf: u32) {
    let w = tid_x() / 32;
    let l = tid_x() % 32;
    let r = bid_x() * 8 + w;
    if r >= rows {
        return;
    }
    let row = lg.add(r as usize * 256);
    let mut x = [0.0f32; 8];
    unroll!(j in 8 => {
        let v = *row.add((l * 8) as usize + j);
        x[j] = if bf != 0 { bf16::round(v) } else { v };
    });
    let mut mx = x[0];
    unroll!(j in 8 => { mx = mx.max(x[j]); });
    mx = warp::max(mx);
    let mut se = 0.0f32;
    unroll!(j in 8 => { se += exp_acc(x[j] - mx); });
    let s = warp::sum(se);
    let mut taken = 0u32;
    let mut pv = [0.0f32; 8];
    let mut pi = [0u32; 8];
    unroll!(t in 8 => {
        let mut bv = f32::NEG_INFINITY;
        let mut bi = 0xffff_ffffu32;
        unroll!(j in 8 => {
            if taken & (1 << j) == 0 && x[j] > bv {
                bv = x[j];
                bi = l * 8 + j as u32;
            }
        });
        unroll!(q in [16, 8, 4, 2, 1] => {
            let ov = warp::shfl_xor(bv, q as u32);
            let oi = warp::shfl_xor_u32(bi, q as u32);
            if ov > bv || (ov == bv && oi < bi) {
                bv = ov;
                bi = oi;
            }
        });
        if bi / 8 == l {
            taken |= 1 << (bi % 8);
        }
        pv[t] = exp_acc(bv - mx) / s;
        pi[t] = bi;
    });
    let mut ts = pv[0];
    unroll!(t in [1, 2, 3, 4, 5, 6, 7] => { ts += pv[t]; });
    if l < 8 {
        let mut v = 0.0f32;
        let mut id = 0u32;
        unroll!(t in 8 => {
            if l == t as u32 {
                v = pv[t] / ts;
                id = pi[t];
            }
        });
        *wts.add((r * 8 + l) as usize) = if bf != 0 { bf16::round(v) } else { v };
        *ids.add((r * 8 + l) as usize) = id as i32;
    }
}

/// q4_pf_qx token-major (same codes and scales for every real item): thread = (row r, 16-block b), the row's x block is
/// read once and quantized for each of its topk items d = dest[r topk + s] with g[d]. Padding rows are not written
/// (the grouped GEMM never stores rows past an expert's count). grid = ceil(rows * k/16 / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_pf_qx_t(codes: *mut u8, sf: *mut u8, x: *const f32, dest: *const i32, g: *const f32,
    k: u32, rows: u32, topk: u32) {
    let i = bid_x() * 256 + tid_x();
    let kb = k / 16;
    if i >= rows * kb {
        return;
    }
    let r = i / kb;
    let b = i - r * kb;
    let xs = x.add((r * k + b * 16) as usize);
    let mut s = 0;
    while s < topk {
        let d = *dest.add((r * topk + s) as usize);
        if d >= 0 {
            let d = d as u32;
            let mut s8 = 0u8;
            quant16(xs, *g.add(d as usize), codes.add((d * (k / 2) + b * 8) as usize), &mut s8 as *mut u8);
            *sf.add(sf_tiled(d, b, kb) as usize) = s8;
        }
        s += 1;
    }
}
