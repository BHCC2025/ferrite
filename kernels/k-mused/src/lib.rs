//! Muse Glimmer 1.5 DFlash-2 drafter kernels (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant): f32 activations,
//! bf16 draft K / V rings. The NVFP4 / bf16 linears and the top-16 are fe-q4f's; here: the target's NVFP4 embedding
//! rows, RMSNorm, the two-tap grouped dynamic convolution inside a 16-row block, per-head q / k norm + NeoX RoPE with
//! the ring stores (block rows and context rows), the block attention (sliding window 2048 on the context, the whole
//! block visible: non-causal), SwiGLU, the feature-row gather and the candidate-selector greedy walk. Drafts only:
//! the target verifies, so these never change an output token.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc, clippy::too_many_arguments)]

extern crate kcommon;

mod gemv;

use kcommon::smem::Shared;
use kcommon::*;

const H: u32 = 6656;
const HD: u32 = 128;
const NQ: u32 = 32;
const NKV: u32 = 8;
const KVD: u32 = NKV * HD; // 1024
const GROUP: u32 = 16;
const GROUPS: u32 = H / GROUP; // 416
const BLK: u32 = 16;
const RANK: u32 = 256;
const TOPK: u32 = 16;
const NL: u32 = 5;
const FEAT: u32 = NL * H; // 33280
const WIN: u32 = 2048;

// Row table (u32 [rows][4]): slot, pos, valid, block start P (block rows) / 0. cs: f32 [rows][128] cos 64 | sin 64.

/// e2m1 nibble -> f32
#[inline(always)]
fn e2m1(n: u32) -> f32 {
    let e = (n >> 1) & 3;
    let m = n & 1;
    let v = if e == 0 { if m != 0 { 0.5 } else { 0.0 } } else { f32::from_bits(((e + 126) << 23) | (m << 22)) };
    if n & 8 != 0 { -v } else { v }
}

#[inline(always)]
fn e4m3(b: u32) -> f32 {
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

/// The target's NVFP4 embedding rows, dequantized and rounded to bf16 (no embed norm: the drafter embeds raw):
/// out[r][i] = bf16((e2m1 * e4m3) * s2) of row ids[r]. grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_embed(out: *mut f32, ids: *const u32, codes: *const u8, sf: *const u8, s2: f32) {
    let r = bid_x();
    let id = *ids.add(r as usize) as usize;
    let c = codes.add(id * (H / 2) as usize);
    let s = sf.add(id * (H / 16) as usize);
    let o = out.add((r * H) as usize);
    let mut i = tid_x();
    while i < H / 2 {
        let b = *c.add(i as usize) as u32;
        let sc = e4m3(*s.add((i / 8) as usize) as u32);
        *o.add((2 * i) as usize) = bf16::round(e2m1(b & 15) * sc * s2);
        *o.add((2 * i + 1) as usize) = bf16::round(e2m1(b >> 4) * sc * s2);
        i += 256;
    }
}

/// RMSNorm with weight (Qwen3: w * x / rms), f32: y[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w; rows of n (stride n).
/// grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_rms(y: *mut f32, x: *const f32, w: *const f32, eps: f32, n: u32) {
    let red: Shared<f32> = kcommon::static_shared!(mused_rms_red, f32, 128);
    let r = bid_x() as usize;
    let xr = x.add(r * n as usize);
    let yr = y.add(r * n as usize);
    let mut ss = 0.0f32;
    let mut i = tid_x();
    while i < n {
        let v = *xr.add(i as usize);
        ss += v * v;
        i += 256;
    }
    let tot = warp::block_sum(ss, red);
    let inv = math::rsqrt(tot / n as f32 + eps);
    let mut i = tid_x();
    while i < n {
        *yr.add(i as usize) = *xr.add(i as usize) * inv * *w.add(i as usize);
        i += 256;
    }
}

/// Grouped dynamic two-tap conv inside each 16-row block: with p = proj + t * 1664 + side * 832 ([tap][416 groups])
/// and base = base_kernel [2 sides][2 taps][6656] (bf16, this side's half used), y[t][j] = (base[0][j] + p[0][g]) x[t][j] + (t % 16 >= 1)
/// (base[1][j] + p[1][g]) x[t-1][j], g = j / 16. res null: out = y; else res += y. grid = (rows, 26), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_conv(out: *mut f32, x: *const f32, proj: *const f32, side: u32, base: *const u16,
    res: *mut f32) {
    let t = bid_x();
    let j = bid_y() * 256 + tid_x();
    let g = j / GROUP;
    let p = proj.add((t * 4 * GROUPS + side * 2 * GROUPS) as usize);
    let base = base.add((side * 2 * H) as usize); // base_kernel [side][tap][H]
    let w0 = bf16::to_f32(*base.add(j as usize)) + *p.add(g as usize);
    let mut y = w0 * *x.add((t * H + j) as usize);
    if t % BLK != 0 {
        let w1 = bf16::to_f32(*base.add((H + j) as usize)) + *p.add((GROUPS + g) as usize);
        y += w1 * *x.add(((t - 1) * H + j) as usize);
    }
    if res.is_null() {
        *out.add((t * H + j) as usize) = y;
    } else {
        *res.add((t * H + j) as usize) += y;
    }
}

/// One head of row bid_x: RMSNorm (weight w[128] f32) then NeoX RoPE with the row's cs, in place (f32); returns the
/// 4 values this lane holds (dims l, l+32, l+64, l+96).
#[inline(always)]
unsafe fn head_norm_rope(p: *mut f32, w: *const f32, eps: f32, cs: *const f32) -> [f32; 4] {
    let l = lane();
    let mut e = [0.0f32; 4];
    kcommon::unroll!(i in 4 => {
        e[i] = *p.add((l + 32 * i as u32) as usize);
    });
    let ss = warp::sum(e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + e[3] * e[3]);
    let inv = math::rsqrt(ss / HD as f32 + eps);
    kcommon::unroll!(i in 4 => {
        e[i] = e[i] * inv * *w.add((l + 32 * i as u32) as usize);
    });
    let (c0, s0) = (*cs.add(l as usize), *cs.add((64 + l) as usize));
    let (c1, s1) = (*cs.add((32 + l) as usize), *cs.add((96 + l) as usize));
    let y = [e[0] * c0 - e[2] * s0, e[1] * c1 - e[3] * s1, e[2] * c0 + e[0] * s0, e[3] * c1 + e[1] * s1];
    kcommon::unroll!(i in 4 => {
        *p.add((l + 32 * i as u32) as usize) = y[i];
    });
    y
}

#[inline(always)]
unsafe fn cell(rt: *const [u32; 4], r: u32, ring: u32) -> usize {
    let t = *rt.add(r as usize);
    ((t[0] * ring + t[1] % ring) * KVD) as usize
}

/// Block rows: qkv[row] = q [32][128] | k [8][128] | v [8][128] (stride 6144). Blocks hh < 32 norm + rope q head hh in
/// place; hh >= 32: k head j = hh - 32 normed + roped into the K ring, v head j into the V ring (bf16), at the row's
/// (slot, pos) of the row table. grid = (rows, 40), block = 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_qkv_store(qkv: *mut f32, wq: *const f32, wk: *const f32, eps: f32, cs: *const f32,
    kc: *mut u16, vc: *mut u16, rt: *const [u32; 4], ring: u32) {
    let r = bid_x();
    let hh = bid_y();
    let row = qkv.add((r * (NQ + 2 * NKV) * HD) as usize);
    let csr = cs.add((r * HD) as usize);
    if hh < NQ {
        head_norm_rope(row.add((hh * HD) as usize), wq, eps, csr);
        return;
    }
    let j = hh - NQ;
    let y = head_norm_rope(row.add(((NQ + j) * HD) as usize), wk, eps, csr);
    let c = cell(rt, r, ring) + (j * HD) as usize;
    let l = lane();
    let v = row.add(((NQ + NKV + j) * HD) as usize);
    kcommon::unroll!(i in 4 => {
        let d = (l + 32 * i as u32) as usize;
        *kc.add(c + d) = bf16::from_f32(y[i]);
        *vc.add(c + d) = bf16::from_f32(*v.add(d));
    });
}

/// Context rows: kv[row] = per layer [5][k 1024 | v 1024] (stride 10240) from the shared projected context row; for
/// valid rows (row table [2] != 0) k head j of layer li is normed (k_norm of li: wk + li * 128) + roped into that
/// layer's K ring, v into its V ring. Ring bases kcs / vcs: u64 [5]. grid = (rows, 5 * 8), block = 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_ctx_store(kv: *mut f32, wk: *const f32, eps: f32, cs: *const f32, kcs: *const u64,
    vcs: *const u64, rt: *const [u32; 4], ring: u32) {
    let r = bid_x();
    if (*rt.add(r as usize))[2] == 0 {
        return;
    }
    let li = bid_y() / NKV;
    let j = bid_y() % NKV;
    let row = kv.add((r * NL * 2 * KVD + li * 2 * KVD) as usize);
    let y = head_norm_rope(row.add((j * HD) as usize), wk.add((li * HD) as usize), eps, cs.add((r * HD) as usize));
    let kc = *kcs.add(li as usize) as *mut u16;
    let vc = *vcs.add(li as usize) as *mut u16;
    let c = cell(rt, r, ring) + (j * HD) as usize;
    let l = lane();
    let v = row.add((KVD + j * HD) as usize);
    kcommon::unroll!(i in 4 => {
        let d = (l + 32 * i as u32) as usize;
        *kc.add(c + d) = bf16::from_f32(y[i]);
        *vc.add(c + d) = bf16::from_f32(*v.add(d));
    });
}

/// Block attention: row r (slot, pos = P + i of the row table, block start P = [3]) of q head qh attends the ring keys
/// [max(0, pos - 2047), P + 16): the context window and the whole block (non-causal). q in qkv (stride 6144), out
/// [rows][4096] f32. grid = (32, rows), block = 128 (4 warps split the keys, merged in shared memory).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_attn(out: *mut f32, qkv: *const f32, kc: *const u16, vc: *const u16, scale: f32,
    rt: *const [u32; 4], ring: u32) {
    let red: Shared<f32> = kcommon::static_shared!(mused_attn_red, f32, 4 * 130 * 4);
    let qh = bid_x();
    let r = bid_y();
    let w = warp_id();
    let l = lane();
    let kvh = qh / (NQ / NKV);
    let t = *rt.add(r as usize);
    let (slot, p, bp) = (t[0], t[1], t[3]);
    let base_s = (slot * ring * KVD) as usize;
    let (kc, vc) = (kc.add(base_s), vc.add(base_s));
    let qr = qkv.add((r * (NQ + 2 * NKV) * HD + qh * HD + 4 * l) as usize);
    let qq = [*qr * scale, *qr.add(1) * scale, *qr.add(2) * scale, *qr.add(3) * scale];
    let lo = if p + 1 > WIN { p + 1 - WIN } else { 0 };
    let hi = bp + BLK;
    let mut m = -1.0e30f32;
    let mut sum = 0.0f32;
    let mut acc = [0.0f32; 4];
    let mut kp = lo + w;
    let mut ci = kp % ring;
    while kp < hi {
        let b = (ci * KVD + kvh * HD + 4 * l) as usize;
        let k2 = *(kc.add(b) as *const [u32; 2]);
        let (k0, k1) = bf16::unpack2(k2[0]);
        let (k2a, k3) = bf16::unpack2(k2[1]);
        let s = warp::sum(qq[0] * k0 + qq[1] * k1 + qq[2] * k2a + qq[3] * k3);
        let v2 = *(vc.add(b) as *const [u32; 2]);
        let (v0, v1) = bf16::unpack2(v2[0]);
        let (v2a, v3) = bf16::unpack2(v2[1]);
        let mn = m.max(s);
        let corr = math::exp(m - mn);
        let pe = math::exp(s - mn);
        sum = sum * corr + pe;
        acc[0] = acc[0] * corr + pe * v0;
        acc[1] = acc[1] * corr + pe * v1;
        acc[2] = acc[2] * corr + pe * v2a;
        acc[3] = acc[3] * corr + pe * v3;
        m = mn;
        kp += 4;
        ci += 4;
        if ci >= ring {
            ci -= ring;
        }
    }
    let o = w * 130;
    if l == 0 {
        red.set(o, m);
        red.set(o + 1, sum);
    }
    kcommon::unroll!(i in 4 => {
        red.set(o + 2 + 4 * l + i as u32, acc[i]);
    });
    sync_threads();
    if w == 0 {
        let mut mx = -1.0e30f32;
        kcommon::unroll!(k in 4 => {
            mx = mx.max(red.at(k as u32 * 130));
        });
        let mut tot = 0.0f32;
        let mut a = [0.0f32; 4];
        kcommon::unroll!(k in 4 => {
            let f = math::exp(red.at(k as u32 * 130) - mx);
            tot += red.at(k as u32 * 130 + 1) * f;
            kcommon::unroll!(i in 4 => {
                a[i] += red.at(k as u32 * 130 + 2 + 4 * l + i as u32) * f;
            });
        });
        let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };
        let orow = out.add((r * NQ * HD + qh * HD + 4 * l) as usize);
        kcommon::unroll!(i in 4 => {
            *orow.add(i) = a[i] * inv;
        });
    }
}

/// out[r][i] = silu(x[r][i]) * x[r][f + i] (gate | up). grid = (f / 256, rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_swiglu(out: *mut f32, x: *const f32, f: u32) {
    let r = bid_y();
    let i = bid_x() * 256 + tid_x();
    if i < f {
        let g = *x.add((r * 2 * f + i) as usize);
        *out.add((r * f + i) as usize) = g / (1.0 + math::exp(-g)) * *x.add((r * 2 * f + f + i) as usize);
    }
}

/// Feature rows (bf16, the target's 5 taps concatenated) -> f32: out[r] = f32(feats[src[r] * ld ..]) for rows with
/// valid != 0 (row table [2]), src = sr[r]; else zeros. grid = (rows, 130), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_gather(out: *mut f32, feats: *const u16, ld: u32, sr: *const u32, rt: *const [u32; 4]) {
    let r = bid_x();
    let i = bid_y() * 256 + tid_x();
    if i >= FEAT {
        return;
    }
    let v = if (*rt.add(r as usize))[2] != 0 {
        bf16::to_f32(*feats.add(*sr.add(r as usize) as usize * ld as usize + i as usize))
    } else {
        0.0
    };
    *out.add((r * FEAT + i) as usize) = v;
}

/// The candidate selector's greedy walk over each item's block: for e = 0..15 (block rows 1..15),
/// score[c] = unary[row][c] + sum_r A[pred][r] g[row][r] B[cand[row][c]][r], row = item * 16 + 1 + e, pred = the anchor
/// (e = 0) or the token chosen at e - 1; the pick is the highest score (lowest c on ties). A, B [vocab][256] bf16;
/// cand / unary [rows][16]; g [rows][256] f32; anchors [items]; out [items][15]. grid = items, block = 512 (warp c =
/// candidate c).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_select(out: *mut u32, cand: *const u32, unary: *const f32, g: *const f32,
    a: *const u16, b: *const u16, anchors: *const u32) {
    let sc: Shared<f32> = kcommon::static_shared!(mused_sel_sc, f32, 16 * 4);
    let sp: Shared<u32> = kcommon::static_shared!(mused_sel_p, u32, 4);
    let it = bid_x();
    let c = warp_id();
    let l = lane();
    if tid_x() == 0 {
        sp.set(0, *anchors.add(it as usize));
    }
    sync_threads();
    let mut e = 0u32;
    while e < BLK - 1 {
        let row = it * BLK + 1 + e;
        let pred = sp.at(0) as usize;
        let tok = *cand.add((row * TOPK + c) as usize) as usize;
        let gr = g.add((row * RANK) as usize);
        let mut d = 0.0f32;
        kcommon::unroll!(k in 8 => {
            let rr = l + 32 * k as u32;
            d += bf16::to_f32(*a.add(pred * RANK as usize + rr as usize)) * *gr.add(rr as usize)
                * bf16::to_f32(*b.add(tok * RANK as usize + rr as usize));
        });
        let d = warp::sum(d);
        if l == 0 {
            sc.set(c, *unary.add((row * TOPK + c) as usize) + d);
        }
        sync_threads();
        if tid_x() == 0 {
            let mut best = 0u32;
            let mut bv = sc.at(0);
            let mut k = 1;
            while k < TOPK {
                if sc.at(k) > bv {
                    bv = sc.at(k);
                    best = k;
                }
                k += 1;
            }
            let t = *cand.add((row * TOPK + best) as usize);
            *out.add((it * (BLK - 1) + e) as usize) = t;
            sp.set(0, t);
        }
        sync_threads();
        e += 1;
    }
}
