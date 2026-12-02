//! The per-(row, slot) MoE (D0): every (row, slot) item is a 1-row EXL3 GEMV of its own expert, so a row's bits
//! never depend on the other rows of the window, and the item's bits are those of fe-exl3's `Linear` (g1 form, the
//! same plan). Items: i = r * S + s, S = routed + 1 (slot `routed` is the shared expert, weight 1).
//!
//!   moe_rot_in   xg[i] = fp16(H(x[r] * suh_w1[e]) / sqrt(128)), xu[i] the same with suh_w3[e]   (exl3_rot_in's math)
//!   moe_gemv_*   y[i] = xh[i] @ W[e] (trellis + svh of expert e, strips layout, a K split plan), two matrices a
//!                launch (gate and up) or one (down); one launch for the routed slots, one for the shared slot
//!   moe_act      h = silu(min(g, limit)) * clamp(u, -limit, limit); xd[i] = fp16(H(h * suh_w2[e]) / sqrt(128))
//!   moe_combine  out[r] = (sum over routed slots in order of w[r][s] * yd[r S + s]) + yd[shared] (+ add[r])
//!
//! Routed experts are packed: projection p of expert e at `trellis_p + e * words`, `suh_p + e * k`, `svh_p + e * n`.
//! An id outside 0..experts skips its item (no output; combine adds nothing for it).
//!
//! Each expert GEMV runs k-exl3's body.rs (after TensorFold's EXL3 linear and exllamav3, MIT); see lib.rs and NOTICE.

use crate::body::*;
use crate::util::*;
use kcommon::{bid_x, bid_y, lane, tid_x, warp_id};

/// Expert of slot `s` of row `r` (`s == routed`: the shared expert, 0), or None for an invalid id.
#[inline(always)]
unsafe fn expert(ids: *const i32, r: u32, s: u32, routed: u32, experts: u32) -> Option<u32> {
    if s >= routed {
        return Some(0);
    }
    let e = *ids.add((r * routed + s) as usize);
    if e < 0 || e as u32 >= experts { None } else { Some(e as u32) }
}

/// exl3_rot_in's arithmetic on 4 consecutive values of one 128-block (lane `ln` holds 4 ln .. 4 ln + 3):
/// fp16(H(v * suh[c..]) / sqrt(128)) stored at xh[at..].
#[inline(always)]
pub(crate) unsafe fn rot4_store(mut v: [f32; 4], suh: *const u16, c: u32, ln: u32, xh: *mut u16, at: usize) {
    let (s0, s1) = ldg_v2u(suh.add(c as usize) as *const u32);
    let (a, b) = h2_to_f32(s0);
    let (cc, d) = h2_to_f32(s1);
    v[0] *= a;
    v[1] *= b;
    v[2] *= cc;
    v[3] *= d;
    fwht128(&mut v, ln);
    let p = xh.add(at) as *mut u32;
    stg_v2u(p, f32x2_to_h2(v[0] * HAD_SCALE, v[1] * HAD_SCALE), f32x2_to_h2(v[2] * HAD_SCALE, v[3] * HAD_SCALE));
}

/// Gate and up's rotated inputs of every item: grid (k / 512, rows * S), 128 threads (a warp a 128-column block).
/// x: bf16 or f32 (x_f32) rows `x_stride` elements apart.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_rot_in(
    x: *const u8,
    x_f32: u32,
    x_stride: u32,
    ids: *const i32,
    routed: u32,
    experts: u32,
    suh_g: *const u16,
    suh_u: *const u16,
    sh_suh_g: *const u16,
    sh_suh_u: *const u16,
    xg: *mut u16,
    xu: *mut u16,
    k: u32,
) {
    pdl_trigger();
    pdl_wait();
    let blk = bid_x() * 4 + warp_id();
    if blk * 128 >= k {
        return;
    }
    let ln = lane();
    let slots = routed + 1;
    let i = bid_y();
    let (r, s) = (i / slots, i % slots);
    let Some(e) = expert(ids, r, s, routed, experts) else { return };
    let (sg, su) = if s < routed {
        (suh_g.add((e * k) as usize), suh_u.add((e * k) as usize))
    } else {
        (sh_suh_g, sh_suh_u)
    };
    let c = blk * 128 + 4 * ln;
    let v = load4(x, x_f32, (r * x_stride + c) as usize);
    let at = (i * k + c) as usize;
    rot4_store(v, sg, c, ln, xg, at);
    rot4_store(v, su, c, ln, xu, at);
}

/// One item's GEMV: grid (n / 128 * sk, items * mats), WK * 32 threads, dynamic smem WK * 512 bytes.
/// Launch item j (bid_y / mats) is row r = j / nslots, slot slot0 + j % nslots; matrix bid_y % mats picks
/// (xh_a, tr_a, svh_a, y_a) or (xh_b, ..) (xh_b null: one matrix). Strips layout; y fp32 (y_f32 1) or bf16 (0),
/// [item][n]; z / counters: a region per (launch item, matrix).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_gemv_body<const BITS: u32, const WK: u32, const LW: usize>(
    xh_a: *const u16,
    xh_b: *const u16,
    tr_a: *const u32,
    tr_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    y_a: *mut u8,
    y_b: *mut u8,
    ids: *const i32,
    routed: u32,
    experts: u32,
    slot0: u32,
    nslots: u32,
    z: *mut f32,
    counters: *mut u32,
    n: u32,
    k: u32,
    sk: u32,
    y_f32: u32,
) {
    pdl_wait(); // the expert ids come from the router: nothing (not even a weight prefetch) before this
    let mats = if xh_b.is_null() { 1 } else { 2 };
    let j = bid_y() / mats;
    let mat = bid_y() % mats;
    let (r, s) = (j / nslots, slot0 + j % nslots);
    let Some(e) = expert(ids, r, s, routed, experts) else { return };
    let i = r * (routed + 1) + s;
    let tw = 8 * BITS;
    let words = (k / 16) * (n / 16) * tw;
    let (xh, tr, svh, y) = if mat == 0 { (xh_a, tr_a, svh_a, y_a) } else { (xh_b, tr_b, svh_b, y_b) };
    let esz = if y_f32 & 1 != 0 { 4 } else { 2 };
    let zi = j * mats + mat;
    gemv8_body::<BITS, WK, LW, 1, 1>(
        xh.add((i * k) as usize),
        tr.add((e * words) as usize),
        svh.add((e * n) as usize),
        y.add((i * n * esz) as usize),
        z.add((zi * sk * n) as usize),
        counters.add((zi * (n / 128)) as usize),
        n,
        k,
        1,
        sk,
        y_f32,
        8 * tw,
        (k / 16) * 8 * tw,
        bid_x(),
        n,
    );
}

macro_rules! moe_gemv {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh_a: *const u16,
            xh_b: *const u16,
            tr_a: *const u32,
            tr_b: *const u32,
            svh_a: *const u16,
            svh_b: *const u16,
            y_a: *mut u8,
            y_b: *mut u8,
            ids: *const i32,
            routed: u32,
            experts: u32,
            slot0: u32,
            nslots: u32,
            z: *mut f32,
            counters: *mut u32,
            n: u32,
            k: u32,
            sk: u32,
            y_f32: u32,
        ) {
            moe_gemv_body::<$bits, $wk, $lw>(
                xh_a, xh_b, tr_a, tr_b, svh_a, svh_b, y_a, y_b, ids, routed, experts, slot0, nslots, z, counters, n,
                k, sk, y_f32,
            );
        }
    };
}

// routed 2 / 3 bits, shared 4 / 5 (DSpark: experts 4, shared 6); 4 warps (the MoE plans) and 8
moe_gemv!(moe_gemv_b2_w4, 2, 4, 2);
moe_gemv!(moe_gemv_b3_w4, 3, 4, 2);
moe_gemv!(moe_gemv_b4_w4, 4, 4, 2);
moe_gemv!(moe_gemv_b5_w4, 5, 4, 3);
moe_gemv!(moe_gemv_b6_w4, 6, 4, 3);
moe_gemv!(moe_gemv_b2_w8, 2, 8, 2);
moe_gemv!(moe_gemv_b3_w8, 3, 8, 2);
moe_gemv!(moe_gemv_b4_w8, 4, 8, 2);
moe_gemv!(moe_gemv_b5_w8, 5, 8, 3);
moe_gemv!(moe_gemv_b6_w8, 6, 8, 3);

/// SwiGLU with DeepSeek's clamps, f32: silu(min(g, limit)) * clamp(u, -limit, limit) (limit inf: no clamp).
#[inline(always)]
pub fn swiglu(g: f32, u: f32, limit: f32) -> f32 {
    let g = if g > limit { limit } else { g };
    let u = if u > limit { limit } else if u < -limit { -limit } else { u };
    kcommon::math::silu(g) * u
}

/// Down's rotated input of every item: grid (width / 512 rounded up, rows * S), 128 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_act(
    yg: *const f32,
    yu: *const f32,
    ids: *const i32,
    routed: u32,
    experts: u32,
    suh_d: *const u16,
    sh_suh_d: *const u16,
    xd: *mut u16,
    width: u32,
    limit: f32,
) {
    pdl_trigger();
    pdl_wait();
    let blk = bid_x() * 4 + warp_id();
    if blk * 128 >= width {
        return;
    }
    let ln = lane();
    let slots = routed + 1;
    let i = bid_y();
    let (r, s) = (i / slots, i % slots);
    let Some(e) = expert(ids, r, s, routed, experts) else { return };
    let sd = if s < routed { suh_d.add((e * width) as usize) } else { sh_suh_d };
    let c = blk * 128 + 4 * ln;
    let at = (i * width + c) as usize;
    let g = [*yg.add(at), *yg.add(at + 1), *yg.add(at + 2), *yg.add(at + 3)];
    let u = [*yu.add(at), *yu.add(at + 1), *yu.add(at + 2), *yu.add(at + 3)];
    let h = [swiglu(g[0], u[0], limit), swiglu(g[1], u[1], limit), swiglu(g[2], u[2], limit), swiglu(g[3], u[3], limit)];
    rot4_store(h, sd, c, ln, xd, at);
}

/// out[r][c] = sum over routed slots s (in order, valid ids only) of wts[r][s] * yd[r S + s][c], plus the shared
/// slot's yd (weight 1) when `shared`, plus add[r][c] when add is not null. grid (dims / 512 rounded up, rows), 128
/// threads, 4 columns a thread.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_combine(
    yd: *const f32,
    ids: *const i32,
    wts: *const f32,
    routed: u32,
    experts: u32,
    shared: u32,
    add: *const f32,
    out: *mut f32,
    dims: u32,
) {
    pdl_trigger();
    pdl_wait();
    let c = (bid_x() * 128 + tid_x()) * 4;
    if c >= dims {
        return;
    }
    let r = bid_y();
    let slots = routed + 1;
    let mut acc = [0f32; 4];
    let mut s = 0;
    while s < routed {
        if expert(ids, r, s, routed, experts).is_some() {
            let w = *wts.add((r * routed + s) as usize);
            let p = yd.add((((r * slots + s) * dims) + c) as usize);
            let y = [*p, *p.add(1), *p.add(2), *p.add(3)];
            acc = [acc[0] + w * y[0], acc[1] + w * y[1], acc[2] + w * y[2], acc[3] + w * y[3]];
        }
        s += 1;
    }
    if shared != 0 {
        let p = yd.add((((r * slots + routed) * dims) + c) as usize);
        acc = [acc[0] + *p, acc[1] + *p.add(1), acc[2] + *p.add(2), acc[3] + *p.add(3)];
    }
    if !add.is_null() {
        let p = add.add((r * dims + c) as usize);
        acc = [acc[0] + *p, acc[1] + *p.add(1), acc[2] + *p.add(2), acc[3] + *p.add(3)];
    }
    stg_v4f(out.add((r * dims + c) as usize), acc);
}

/// k-ink's tanh (`tanh_det`, kernels/k-ink/src/lib.rs): a short odd polynomial below 0.1, else from exp_det.
#[inline(always)]
pub fn tanh_det(x: f32) -> f32 {
    use kcommon::math;
    let a = x.abs();
    if a < 0.1 {
        let x2 = x * x;
        let mut p = -17.0 / 315.0;
        p = math::fma(p, x2, 2.0 / 15.0);
        p = math::fma(p, x2, -1.0 / 3.0);
        return math::fma(x * x2, p, x);
    }
    let e = math::exp_det(2.0 * a);
    let t = 1.0 - 2.0 / (e + 1.0);
    if x < 0.0 { -t } else { t }
}

/// Inkling's softcapped SwiGLU (HF `Inkling2SoftcappedSwiGLU`, k-ink's `swiglu` without its bf16 rounding):
/// (cap_gc(g) * sigmoid(g)) * cap_uc(u), cap_c(x) = tanh(x / c) * c; the sigmoid sees the raw gate.
#[inline(always)]
pub fn softcap_swiglu(g: f32, u: f32, gc: f32, uc: f32) -> f32 {
    let sig = 1.0 / (1.0 + kcommon::math::exp_det(-g));
    let a = tanh_det(g / gc) * gc;
    let b = tanh_det(u / uc) * uc;
    a * sig * b
}

/// Round to bf16 (nearest even) and back.
#[inline(always)]
pub fn bf16r(x: f32) -> f32 {
    kcommon::bf16::to_f32(kcommon::bf16::from_f32(x))
}

/// The expert activation a model selects (fe-moe `Act`): mode 0 DeepSeek's clamped SwiGLU (`swiglu`, limit p0),
/// mode 1 Inkling's softcapped one (gate cap p0, up cap p1) in f32, mode 2 the same with the HF reference's roundings:
/// gate and up rounded to bf16 (the bf16 GEMM outputs), the activation rounded to bf16 (k-ink's `swiglu`).
#[inline(always)]
pub fn act_fn(mode: u32, p0: f32, p1: f32, g: f32, u: f32) -> f32 {
    if mode == 0 {
        swiglu(g, u, p0)
    } else if mode == 1 {
        softcap_swiglu(g, u, p0, p1)
    } else {
        bf16r(softcap_swiglu(bf16r(g), bf16r(u), p0, p1))
    }
}

/// `moe_act` with the model's activation (`act_fn`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_act_x(
    yg: *const f32,
    yu: *const f32,
    ids: *const i32,
    routed: u32,
    experts: u32,
    suh_d: *const u16,
    sh_suh_d: *const u16,
    xd: *mut u16,
    width: u32,
    act: u32,
    p0: f32,
    p1: f32,
) {
    pdl_trigger();
    pdl_wait();
    let blk = bid_x() * 4 + warp_id();
    if blk * 128 >= width {
        return;
    }
    let ln = lane();
    let slots = routed + 1;
    let i = bid_y();
    let (r, s) = (i / slots, i % slots);
    let Some(e) = expert(ids, r, s, routed, experts) else { return };
    if s >= routed && sh_suh_d.is_null() {
        return; // no shared expert
    }
    let sd = if s < routed { suh_d.add((e * width) as usize) } else { sh_suh_d };
    let c = blk * 128 + 4 * ln;
    let at = (i * width + c) as usize;
    let g = [*yg.add(at), *yg.add(at + 1), *yg.add(at + 2), *yg.add(at + 3)];
    let u = [*yu.add(at), *yu.add(at + 1), *yu.add(at + 2), *yu.add(at + 3)];
    let h = [
        act_fn(act, p0, p1, g[0], u[0]),
        act_fn(act, p0, p1, g[1], u[1]),
        act_fn(act, p0, p1, g[2], u[2]),
        act_fn(act, p0, p1, g[3], u[3]),
    ];
    rot4_store(h, sd, c, ln, xd, at);
}

/// The per-item GEMV of a mixed-width layer, one launch per width: `moe_gemv_body` for the routed slots (slot0 0,
/// nslots routed) whose expert has b2 code tw_of(BITS) / 4 in `tab` (BITS: k-exl3's width code) ([experts][4]: gate / up offset, b2, down offset, b2;
/// `which` 0 gate / up, 2 down), at that expert's word offset; the other items return. Each item is k-exl3's 1-row
/// gemv8_body (fe-exl3 `Linear`'s bits). (One width a launch: gemv8_body's named shared variable allows one copy a
/// kernel.)
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_gemv_mix_body<const BITS: u32, const WK: u32, const LW: usize>(
    xh_a: *const u16,
    xh_b: *const u16,
    tr_a: *const u32,
    tr_b: *const u32,
    svh_a: *const u16,
    svh_b: *const u16,
    y_a: *mut u8,
    y_b: *mut u8,
    ids: *const i32,
    routed: u32,
    experts: u32,
    tab: *const u32,
    which: u32,
    z: *mut f32,
    counters: *mut u32,
    n: u32,
    k: u32,
    sk: u32,
    y_f32: u32,
) {
    pdl_wait();
    let mats = if xh_b.is_null() { 1 } else { 2 };
    let j = bid_y() / mats;
    let mat = bid_y() % mats;
    let (r, s) = (j / routed, j % routed);
    let Some(e) = expert(ids, r, s, routed, experts) else { return };
    let i = r * (routed + 1) + s;
    let (xh, tr, svh, y) = if mat == 0 { (xh_a, tr_a, svh_a, y_a) } else { (xh_b, tr_b, svh_b, y_b) };
    let esz = if y_f32 & 1 != 0 { 4 } else { 2 };
    let zi = j * mats + mat;
    let (off, b2) = (*tab.add((4 * e + which) as usize), *tab.add((4 * e + which + 1) as usize));
    let tw = tw_of(BITS);
    if b2 != tw / 4 {
        return;
    }
    gemv8_body::<BITS, WK, LW, 1, 1>(
        xh.add((i * k) as usize),
        tr.add(off as usize),
        svh.add((e * n) as usize),
        y.add((i * n * esz) as usize),
        z.add((zi * sk * n) as usize),
        counters.add((zi * (n / 128)) as usize),
        n,
        k,
        1,
        sk,
        y_f32,
        8 * tw,
        (k / 16) * 8 * tw,
        bid_x(),
        n,
    );
}

macro_rules! moe_gemv_mix {
    ($name:ident, $bits:literal, $wk:literal, $lw:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            xh_a: *const u16,
            xh_b: *const u16,
            tr_a: *const u32,
            tr_b: *const u32,
            svh_a: *const u16,
            svh_b: *const u16,
            y_a: *mut u8,
            y_b: *mut u8,
            ids: *const i32,
            routed: u32,
            experts: u32,
            tab: *const u32,
            which: u32,
            z: *mut f32,
            counters: *mut u32,
            n: u32,
            k: u32,
            sk: u32,
            y_f32: u32,
        ) {
            moe_gemv_mix_body::<$bits, $wk, $lw>(
                xh_a, xh_b, tr_a, tr_b, svh_a, svh_b, y_a, y_b, ids, routed, experts, tab, which, z, counters, n, k, sk,
                y_f32,
            );
        }
    };
}

// the widths of crate::width::MIX_B2, named by b2 (k{b2}), k-exl3's width code and stream words a lane
moe_gemv_mix!(moe_gemv_mix_k3_w4, 15, 4, 2);
moe_gemv_mix!(moe_gemv_mix_k4_w4, 2, 4, 2);
moe_gemv_mix!(moe_gemv_mix_k5_w4, 25, 4, 2);
moe_gemv_mix!(moe_gemv_mix_k6_w4, 3, 4, 2);
moe_gemv_mix!(moe_gemv_mix_k7_w4, 35, 4, 3);
moe_gemv_mix!(moe_gemv_mix_k8_w4, 4, 4, 2);
moe_gemv_mix!(moe_gemv_mix_k3_w8, 15, 8, 2);
moe_gemv_mix!(moe_gemv_mix_k4_w8, 2, 8, 2);
moe_gemv_mix!(moe_gemv_mix_k5_w8, 25, 8, 2);
moe_gemv_mix!(moe_gemv_mix_k6_w8, 3, 8, 2);
moe_gemv_mix!(moe_gemv_mix_k7_w8, 35, 8, 3);
moe_gemv_mix!(moe_gemv_mix_k8_w8, 4, 8, 2);
