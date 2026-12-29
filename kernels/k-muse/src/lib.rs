//! Muse-Glimmer-1.5-30B (NVFP4) kernels for crates/fe-muse: the NVFP4 embedding lookup + weightless RMSNorm, the
//! sandwich RMSNorms (x * (1 + w), the final x * w), q / k per-head RMSNorm + q scale + NeoX RoPE with the K / V
//! cache store, tensor-core attention for prompt rows (one slot, consecutive positions) and decode / verify rows
//! (split over the keys, merged), the sigmoid output gate, and the logit soft cap. Linears are fe-fp4's (MLP,
//! W4A4) and fe-q4f's q4f_gemv_f4 (attention projections and lm_head, W4A16).
//!
//! Numerics follow HF modeling_muse_glimmer.py at its bf16 rounding points: every linear output, norm output,
//! the q scale, each RoPE product and sum, the attention output, sigmoid(gate) and the gated product are bf16.
//! The residual stream x is bf16.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc, clippy::too_many_arguments)]

extern crate kcommon;

mod df;
mod kvf4;
mod smg;
mod pfg;
mod fuse;
mod tpx;

use kcommon::mma::{cp_async_16, cp_async_commit, cp_async_wait, cp_async_wait_all, ldmatrix_x4, ldmatrix_x4_trans, mma_bf16_16816};
use kcommon::smem::Shared;
use kcommon::*;

pub const D: u32 = 6656;
const DPT: usize = 26; // D / 256
const HD: u32 = 128;
const NQ: u32 = 32;
const NKV: u32 = 2;
const QPK: u32 = 16; // q heads a kv head
/// keys a tile
const TK: u32 = 32;
/// padded smem row (bf16 elements) of a K / V tile: 272 bytes, conflict-free ldmatrix
const SROW: u32 = 136;
const TILE_B: u32 = TK * SROW * 2; // bytes of one K (or V) tile
/// tiles a decode block takes (2048 keys)
pub const DEC_CHT: u32 = 64;
/// q / k / v / gate offsets in a qkvg row
const OK: u32 = 4096;
const OV: u32 = 4096 + 256;
const OG: u32 = 4096 + 512;
pub const LDQKVG: u32 = 4096 + 512 + 4096;

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[inline(always)]
fn e2m1(c: u32) -> f32 {
    let m = match c & 7 { 0 => E2M1[0], 1 => E2M1[1], 2 => E2M1[2], 3 => E2M1[3], 4 => E2M1[4], 5 => E2M1[5], 6 => E2M1[6], _ => E2M1[7] };
    if c & 8 != 0 { -m } else { m }
}

#[inline(always)]
fn e4m3(b: u32) -> f32 {
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

#[inline(always)]
fn r16(x: f32) -> f32 {
    bf16::round(x)
}

/// 1 / sqrt(v), IEEE (sqrt.rn, div.rn).
#[inline(always)]
fn inv_sqrt(v: f32) -> f32 {
    1.0 / math::sqrt(v)
}

#[inline(always)]
fn block_sum256(v: f32, red: Shared<f32>) -> f32 {
    let w = warp::sum(v);
    if lane() == 0 {
        red.set(warp_id(), w);
    }
    sync_threads();
    let mut s = 0.0f32;
    // fixed order, every thread the same value
    kcommon::unroll!(i in 8 => {
        s += red.at(i as u32);
    });
    sync_threads();
    s
}

/// Token rows: x[r] = bf16(rmsnorm(bf16(e2m1 * e4m3 * s2)))  (weightless, pow(mean + eps, -0.5)), or, when
/// img_map is non-null and img_map[r] >= 0, x[r] = img[img_map[r]] unchanged (image rows skip the norm).
/// codes [V][D/2], sf [V][D/16]. grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_embed(x: *mut u16, ids: *const u32, codes: *const u8, sf: *const u8, s2: f32,
    eps: f32, img: *const u16, img_map: *const i32) {
    let red: Shared<f32> = static_shared!(me_red, f32, 32);
    let r = bid_x();
    let t = tid_x();
    let out = x.add((r * D) as usize);
    if !img_map.is_null() {
        let m = *img_map.add(r as usize);
        if m >= 0 {
            let src = img.add(m as usize * D as usize);
            let mut j = t;
            while j < D {
                *out.add(j as usize) = *src.add(j as usize);
                j += 256;
            }
            return;
        }
    }
    let id = *ids.add(r as usize) as usize;
    let c = codes.add(id * (D as usize / 2));
    let s = sf.add(id * (D as usize / 16));
    let mut v = [0.0f32; DPT];
    let mut ss = 0.0f32;
    let mut i = 0;
    while i < DPT {
        let j = t + 256 * i as u32;
        let byte = *c.add(j as usize / 2) as u32;
        let code = if j & 1 == 0 { byte & 15 } else { byte >> 4 };
        let val = r16(e2m1(code) * e4m3(*s.add(j as usize / 16) as u32) * s2);
        v[i] = val;
        ss += val * val;
        i += 1;
    }
    let tot = block_sum256(ss, red);
    let inv = inv_sqrt(tot / D as f32 + eps);
    let mut i = 0;
    while i < DPT {
        *out.add((t + 256 * i as u32) as usize) = bf16::from_f32(v[i] * inv);
        i += 1;
    }
}

/// RMSNorm of bf16 rows x[r] (stride D): mode 0 = centered bf16((x * rsqrt(var + eps)) * w1) with w1 = 1 + w (f32,
/// host-made), mode 1 = scale bf16(x * pow(var + eps, -0.5) * w). Writes f32 (bf16 values) to outf and / or bf16 to
/// outb (either may be null). Row r of the output is row rmap[r] of x when rmap is non-null.
/// grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_rms(outf: *mut f32, outb: *mut u16, x: *const u16, w: *const f32, eps: f32,
    rmap: *const u32) {
    let red: Shared<f32> = static_shared!(mr_red, f32, 32);
    let r = bid_x();
    let src = if rmap.is_null() { r } else { *rmap.add(r as usize) };
    let t = tid_x();
    let xr = x.add((src * D) as usize);
    let mut v = [0.0f32; DPT];
    let mut ss = 0.0f32;
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let a = bf16::to_f32(*xr.add((t + 256 * i as u32) as usize));
        v[i] = a;
        ss += a * a;
    });
    let tot = block_sum256(ss, red);
    let inv = inv_sqrt(tot / D as f32 + eps);
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let j = (t + 256 * i as u32) as usize;
        let y = r16((v[i] * inv) * *w.add(j));
        if !outf.is_null() {
            *outf.add(r as usize * D as usize + j) = y;
        }
        if !outb.is_null() {
            *outb.add(r as usize * D as usize + j) = bf16::from_f32(y);
        }
    });
}

/// Post norm + residual: y = bf16(yf[r]) (f32 linear output; yf null: yb[r] bf16), h = bf16((y * rsqrt(var(y) +
/// eps)) * w1), x[r] = bf16(x[r] + h). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_post_add(x: *mut u16, yf: *const f32, yb: *const u16, w: *const f32, eps: f32) {
    let red: Shared<f32> = static_shared!(mp_red, f32, 32);
    let r = bid_x() as usize;
    let t = tid_x();
    let mut v = [0.0f32; DPT];
    let mut ss = 0.0f32;
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let j = r * D as usize + (t + 256 * i as u32) as usize;
        let a = if yf.is_null() { bf16::to_f32(*yb.add(j)) } else { r16(*yf.add(j)) };
        v[i] = a;
        ss += a * a;
    });
    let tot = block_sum256(ss, red);
    let inv = 1.0 / math::sqrt(tot / D as f32 + eps);
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let jj = (t + 256 * i as u32) as usize;
        let j = r * D as usize + jj;
        let h = r16((v[i] * inv) * *w.add(jj));
        *x.add(j) = bf16::from_f32(bf16::to_f32(*x.add(j)) + h);
    });
}

/// Cache cell of key position `j` of slot `slot`: ring layout (pt null) slot * ring + j % ring, else the page table
/// pt[slot * maxp + j / 64] * 64 + j % 64.
#[inline(always)]
unsafe fn cell(pt: *const u32, maxp: u32, ring: u32, slot: u32, j: u32) -> u32 {
    if pt.is_null() { slot * ring + j % ring } else { *pt.add((slot * maxp + j / 64) as usize) * 64 + j % 64 }
}

/// q / k per-head weightless RMSNorm (f32, eps) -> bf16, q *= qscale (bf16), NeoX RoPE (rope != 0) with bf16 cos /
/// sin cs[r] = cos[64] | sin[64] (f32 holding bf16 values), each product and sum rounded to bf16 as HF does; v
/// rounded to bf16. q -> qo[r][32][128] bf16; k, v -> the layer's caches kc / vc [cell][2][128] at the row's
/// position (pos[r], slot[r]; cell as `cell`). qkvg f32 [r][LDQKVG]. grid = (rows, 36), block = 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_qkv(qkvg: *const f32, qo: *mut u16, cs: *const f32, rope: u32, qscale: f32,
    eps: f32, kc: *mut u16, vc: *mut u16, pos: *const u32, slot: *const u32, pt: *const u32, maxp: u32, ring: u32) {
    let r = bid_x();
    let hh = bid_y();
    let l = lane();
    let row = qkvg.add((r * LDQKVG) as usize);
    let p = *pos.add(r as usize);
    let sl = *slot.add(r as usize);
    if hh >= NQ + NKV {
        let j = hh - NQ - NKV;
        let src = row.add((OV + j * HD) as usize);
        let c = cell(pt, maxp, ring, sl, p);
        let d = vc.add((c * NKV * HD + j * HD) as usize);
        kcommon::unroll!(i in 4 => {
            let k = (l + 32 * i as u32) as usize;
            *d.add(k) = bf16::from_f32(*src.add(k));
        });
        return;
    }
    let (src, is_q) = if hh < NQ { (row.add((hh * HD) as usize), true) } else { (row.add((OK + (hh - NQ) * HD) as usize), false) };
    let mut e = [0.0f32; 4];
    kcommon::unroll!(i in 4 => {
        e[i] = r16(*src.add((l + 32 * i as u32) as usize));
    });
    let ss = warp::sum(e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + e[3] * e[3]);
    let inv = inv_sqrt(ss / HD as f32 + eps);
    kcommon::unroll!(i in 4 => {
        e[i] = r16(e[i] * inv);
        if is_q {
            e[i] = r16(e[i] * qscale);
        }
    });
    if rope != 0 {
        let rp = cs.add((r * HD) as usize);
        // lane holds dims l, l+32 (first half) and l+64, l+96 (second half): rotate_half pairs (l, l+64), (l+32, l+96)
        let (c0, s0) = (*rp.add(l as usize), *rp.add((64 + l) as usize));
        let (c1, s1) = (*rp.add((32 + l) as usize), *rp.add((96 + l) as usize));
        let y0 = r16(r16(e[0] * c0) + r16(-e[2] * s0));
        let y1 = r16(r16(e[1] * c1) + r16(-e[3] * s1));
        let y2 = r16(r16(e[2] * c0) + r16(e[0] * s0));
        let y3 = r16(r16(e[3] * c1) + r16(e[1] * s1));
        e = [y0, y1, y2, y3];
    }
    if is_q {
        let d = qo.add((r * NQ * HD + hh * HD) as usize);
        kcommon::unroll!(i in 4 => {
            *d.add((l + 32 * i as u32) as usize) = bf16::from_f32(e[i]);
        });
    } else {
        let j = hh - NQ;
        let c = cell(pt, maxp, ring, sl, p);
        let d = kc.add((c * NKV * HD + j * HD) as usize);
        kcommon::unroll!(i in 4 => {
            *d.add((l + 32 * i as u32) as usize) = bf16::from_f32(e[i]);
        });
    }
}

/// Attention state of one warp: 16 q heads (rows g, g + 8 of the fragments) x 128 dims.
struct St {
    m: [f32; 2],
    l: [f32; 2],
    o: [[f32; 4]; 16],
}

#[inline(always)]
unsafe fn load_q(q: *const u16) -> [[u32; 4]; 8] {
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let p = q as *const u32;
    let mut a = [[0u32; 4]; 8];
    kcommon::unroll!(kk in 8 => {
        let c = kk as u32 * 16 + 2 * t;
        a[kk][0] = *p.add(((g * HD + c) / 2) as usize);
        a[kk][1] = *p.add((((g + 8) * HD + c) / 2) as usize);
        a[kk][2] = *p.add(((g * HD + c + 8) / 2) as usize);
        a[kk][3] = *p.add((((g + 8) * HD + c + 8) / 2) as usize);
    });
    a
}

/// One 32-key tile (K at smem byte address ka, V at va, [32][SROW] bf16) for keys j0..j0+32, visible lo <= j <= hi.
#[inline(always)]
unsafe fn tile(st: &mut St, qa: &[[u32; 4]; 8], ka: u32, va: u32, j0: u32, lo: u32, hi: u32, sl2: f32) {
    let l = lane();
    let t = l % 4;
    let mut s = [[0.0f32; 4]; 4];
    kcommon::unroll!(nt in 4 => {
        kcommon::unroll!(k2 in 4 => {
            let row = nt as u32 * 8 + (l % 8);
            let col = (k2 as u32 * 2 + l / 16) * 16 + ((l / 8) % 2) * 8;
            let b = ldmatrix_x4(ka + (row * SROW + col) * 2);
            mma_bf16_16816(&mut s[nt], qa[2 * k2], [b[0], b[1]]);
            mma_bf16_16816(&mut s[nt], qa[2 * k2 + 1], [b[2], b[3]]);
        });
    });
    let mut mx = [f32::NEG_INFINITY; 2];
    kcommon::unroll!(nt in 4 => {
        kcommon::unroll!(c in 4 => {
            let j = j0 + nt as u32 * 8 + 2 * t + (c as u32 & 1);
            let v = if j >= lo && j <= hi { s[nt][c] * sl2 } else { f32::NEG_INFINITY };
            s[nt][c] = v;
            let h = c / 2;
            mx[h] = math::maxf(mx[h], v);
        });
    });
    kcommon::unroll!(h in 2 => {
        mx[h] = math::maxf(mx[h], warp::shfl_xor(mx[h], 1));
        mx[h] = math::maxf(mx[h], warp::shfl_xor(mx[h], 2));
    });
    let mut alpha = [1.0f32; 2];
    let mut mu = [0.0f32; 2];
    kcommon::unroll!(h in 2 => {
        let mn = math::maxf(st.m[h], mx[h]);
        mu[h] = if mn == f32::NEG_INFINITY { 0.0 } else { mn };
        alpha[h] = if st.m[h] == f32::NEG_INFINITY { 0.0 } else { math::exp2(st.m[h] - mu[h]) };
        st.m[h] = mn;
    });
    let mut ps = [0.0f32; 2];
    kcommon::unroll!(nt in 4 => {
        kcommon::unroll!(c in 4 => {
            let h = c / 2;
            let v = s[nt][c];
            let p = if v == f32::NEG_INFINITY { 0.0 } else { math::exp2(v - mu[h]) };
            s[nt][c] = p;
            ps[h] += p;
        });
    });
    kcommon::unroll!(h in 2 => {
        st.l[h] = st.l[h] * alpha[h] + ps[h];
    });
    kcommon::unroll!(j in 16 => {
        st.o[j][0] *= alpha[0];
        st.o[j][1] *= alpha[0];
        st.o[j][2] *= alpha[1];
        st.o[j][3] *= alpha[1];
    });
    // P (16 x 32 keys) as two A fragments; V^T B fragments by ldmatrix.trans
    kcommon::unroll!(k2 in 2 => {
        let a = [bf16::pack2(s[2 * k2][0], s[2 * k2][1]), bf16::pack2(s[2 * k2][2], s[2 * k2][3]),
            bf16::pack2(s[2 * k2 + 1][0], s[2 * k2 + 1][1]), bf16::pack2(s[2 * k2 + 1][2], s[2 * k2 + 1][3])];
        kcommon::unroll!(jp in 8 => {
            let key = k2 as u32 * 16 + (l % 16);
            let col = (jp as u32 * 2 + l / 16) * 8;
            let b = ldmatrix_x4_trans(va + (key * SROW + col) * 2);
            mma_bf16_16816(&mut st.o[2 * jp], a, [b[0], b[1]]);
            mma_bf16_16816(&mut st.o[2 * jp + 1], a, [b[2], b[3]]);
        });
    });
}

/// tile() with the Q fragments read from shared memory (qs: the warp's [16 heads][SROW] bf16 copy of its row's q)
/// instead of held in registers. The k-step pairs k2 are the outer loop, so each S accumulator still takes k-steps
/// 0..7 in order, and the mask, online softmax and P V are tile()'s, line for line: the same bits with 32 fewer live
/// registers.
#[inline(always)]
unsafe fn tile_qs(st: &mut St, qs: u32, ka: u32, va: u32, j0: u32, lo: u32, hi: u32, sl2: f32) {
    let l = lane();
    let t = l % 4;
    let mut s = [[0.0f32; 4]; 4];
    kcommon::unroll!(k2 in 4 => {
        let qa0 = ldmatrix_x4(qs + ((l % 16) * SROW + (2 * k2 as u32) * 16 + (l / 16) * 8) * 2);
        let qa1 = ldmatrix_x4(qs + ((l % 16) * SROW + (2 * k2 as u32 + 1) * 16 + (l / 16) * 8) * 2);
        kcommon::unroll!(nt in 4 => {
            let row = nt as u32 * 8 + (l % 8);
            let col = (k2 as u32 * 2 + l / 16) * 16 + ((l / 8) % 2) * 8;
            let b = ldmatrix_x4(ka + (row * SROW + col) * 2);
            mma_bf16_16816(&mut s[nt], qa0, [b[0], b[1]]);
            mma_bf16_16816(&mut s[nt], qa1, [b[2], b[3]]);
        });
    });
    let mut mx = [f32::NEG_INFINITY; 2];
    kcommon::unroll!(nt in 4 => {
        kcommon::unroll!(c in 4 => {
            let j = j0 + nt as u32 * 8 + 2 * t + (c as u32 & 1);
            let v = if j >= lo && j <= hi { s[nt][c] * sl2 } else { f32::NEG_INFINITY };
            s[nt][c] = v;
            let h = c / 2;
            mx[h] = math::maxf(mx[h], v);
        });
    });
    kcommon::unroll!(h in 2 => {
        mx[h] = math::maxf(mx[h], warp::shfl_xor(mx[h], 1));
        mx[h] = math::maxf(mx[h], warp::shfl_xor(mx[h], 2));
    });
    let mut alpha = [1.0f32; 2];
    let mut mu = [0.0f32; 2];
    kcommon::unroll!(h in 2 => {
        let mn = math::maxf(st.m[h], mx[h]);
        mu[h] = if mn == f32::NEG_INFINITY { 0.0 } else { mn };
        alpha[h] = if st.m[h] == f32::NEG_INFINITY { 0.0 } else { math::exp2(st.m[h] - mu[h]) };
        st.m[h] = mn;
    });
    let mut ps = [0.0f32; 2];
    kcommon::unroll!(nt in 4 => {
        kcommon::unroll!(c in 4 => {
            let h = c / 2;
            let v = s[nt][c];
            let p = if v == f32::NEG_INFINITY { 0.0 } else { math::exp2(v - mu[h]) };
            s[nt][c] = p;
            ps[h] += p;
        });
    });
    kcommon::unroll!(h in 2 => {
        st.l[h] = st.l[h] * alpha[h] + ps[h];
    });
    kcommon::unroll!(j in 16 => {
        st.o[j][0] *= alpha[0];
        st.o[j][1] *= alpha[0];
        st.o[j][2] *= alpha[1];
        st.o[j][3] *= alpha[1];
    });
    kcommon::unroll!(k2 in 2 => {
        let a = [bf16::pack2(s[2 * k2][0], s[2 * k2][1]), bf16::pack2(s[2 * k2][2], s[2 * k2][3]),
            bf16::pack2(s[2 * k2 + 1][0], s[2 * k2 + 1][1]), bf16::pack2(s[2 * k2 + 1][2], s[2 * k2 + 1][3])];
        kcommon::unroll!(jp in 8 => {
            let key = k2 as u32 * 16 + (l % 16);
            let col = (jp as u32 * 2 + l / 16) * 8;
            let b = ldmatrix_x4_trans(va + (key * SROW + col) * 2);
            mma_bf16_16816(&mut st.o[2 * jp], a, [b[0], b[1]]);
            mma_bf16_16816(&mut st.o[2 * jp + 1], a, [b[2], b[3]]);
        });
    });
}

/// rows (warps) a muse_attn_pf_f4s block, and the smem of one warp's q copy
pub const PFS_ROWS: u32 = 15;
const QS_B: u32 = QPK * SROW * 2;

/// Copy the 32 keys of kv head kvh from cell c0.. (contiguous) of kc / vc into smem tiles at ka / va, threads
/// tid0.. of nthr (each 16-byte chunk once): 32 keys x 256 bytes = 512 chunks a tile.
#[inline(always)]
unsafe fn load_tile(kc: *const u16, vc: *const u16, c0: u32, kvh: u32, ka: u32, va: u32, tid0: u32, nthr: u32) {
    let mut i = tid0;
    while i < 512 {
        let key = i / 16;
        let ch = i % 16;
        let off = ((c0 + key) * NKV * HD + kvh * HD + ch * 8) as usize;
        let so = (key * SROW + ch * 8) * 2;
        cp_async_16(ka + so, kc.add(off) as *const u8);
        cp_async_16(va + so, vc.add(off) as *const u8);
        i += nthr;
    }
}

/// Final output of rows g, g + 8 (q heads h0 + g, h0 + g + 8) of a warp state: attn = bf16(o / l), gated
/// out = bf16(attn * bf16(sigmoid(bf16(gate)))) as f32 into ao[16 heads][128] (row base), gate = qkvg row base.
#[inline(always)]
unsafe fn write_out(st: &St, ao: *mut f32, gate: *const f32, h0: u32) {
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let inv = [1.0 / st.l[0], 1.0 / st.l[1]];
    kcommon::unroll!(j in 16 => {
        kcommon::unroll!(c in 4 => {
            let h = h0 + g + 8 * (c as u32 / 2);
            let d = j as u32 * 8 + 2 * t + (c as u32 & 1);
            let a = r16(st.o[j][c] * inv[c / 2]);
            let gi = (h * HD + d) as usize;
            let gv = r16(*gate.add(gi));
            let sg = r16(1.0 / (1.0 + math::exp_det(-gv)));
            *ao.add(gi) = r16(a * sg);
        });
    });
}

#[inline(always)]
fn st_new() -> St {
    St { m: [f32::NEG_INFINITY; 2], l: [0.0; 2], o: [[0.0; 4]; 16] }
}

#[inline(always)]
fn key_lo(p: u32, win: u32) -> u32 {
    if win == 0 || p + 1 < win { 0 } else { p + 1 - win }
}

/// Prompt rows of ONE slot at consecutive positions pos0.. (row r at pos0 + r): block = 8 warps = 8 rows, all 16 q
/// heads of kv head bid_y each (the MMA rows); the K / V tiles are shared by the block. win = 2048 (sliding) or 0
/// (full). q bf16 [rows][32][128]; out ao f32 [rows][4096] gated (qkvg = the gate source). grid = (ceil(n / 8), 2),
/// block = 256, dynamic smem 4 * TILE_B (two K / V tile buffers).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_attn_pf(ao: *mut f32, q: *const u16, qkvg: *const f32, kc: *const u16,
    vc: *const u16, n: u32, pos0: u32, slot: u32, win: u32, pt: *const u32, maxp: u32, ring: u32, sl2: f32) {
    let w = warp_id();
    let kvh = bid_y();
    let r0 = bid_x() * 8;
    let rlast = if r0 + 7 < n { r0 + 7 } else { n - 1 };
    let r = r0 + w;
    let live = r < n;
    let p = pos0 + if live { r } else { rlast };
    let lo = key_lo(p, win);
    let blo = key_lo(pos0 + r0, win);
    let bhi = pos0 + rlast;
    let sm: Shared<u16> = smem::dyn_base();
    let ka = sm.addr();
    let va = ka + TILE_B;
    let qa = load_q(q.add(((if live { r } else { rlast }) * NQ * HD + kvh * QPK * HD) as usize));
    let mut st = st_new();
    // two K / V buffers: tile j0 + TK loads while tile j0 computes (same tiles, same order, same bits)
    let mut j0 = blo / TK * TK;
    let mut b = 0u32;
    if j0 <= bhi {
        load_tile(kc, vc, cell(pt, maxp, ring, slot, j0), kvh, ka, va, tid_x(), 256);
        cp_async_commit();
    }
    while j0 <= bhi {
        let jn = j0 + TK;
        if jn <= bhi {
            let nb = (b ^ 1) * 2 * TILE_B;
            load_tile(kc, vc, cell(pt, maxp, ring, slot, jn), kvh, ka + nb, va + nb, tid_x(), 256);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        if live && j0 <= p && j0 + TK > lo {
            let cb = b * 2 * TILE_B;
            tile(&mut st, &qa, ka + cb, va + cb, j0, lo, p, sl2);
        }
        sync_threads();
        j0 = jn;
        b ^= 1;
    }
    if live {
        kcommon::unroll!(h in 2 => {
            st.l[h] += warp::shfl_xor(st.l[h], 1);
            st.l[h] += warp::shfl_xor(st.l[h], 2);
        });
        write_out(&st, ao.add((r * NQ * HD) as usize), qkvg.add((r * LDQKVG + OG) as usize), kvh * QPK);
    }
}

/// muse_attn_pf (bf16 caches: the sliding layers, and the global ones with MUSE_GLOBAL_KV=bf16) the way of
/// muse_attn_pf_f4s_t480: 15 rows a block with q in smem (tile_qs), and the cp.async of tile j0 + 32 issued into the
/// second buffer right after the barrier that makes tile j0 visible, so it lands while j0 is computed (one barrier a
/// tile). Each row sees the tiles of muse_attn_pf in the same order with the same arithmetic: the same bits.
/// grid = (ceil(n / 15), kv heads), block = 480, dynamic smem 4 * TILE_B + 15 * QS_B.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_attn_pf_s_t480(ao: *mut f32, q: *const u16, qkvg: *const f32, kc: *const u16,
    vc: *const u16, n: u32, pos0: u32, slot: u32, win: u32, pt: *const u32, maxp: u32, ring: u32, sl2: f32) {
    const R: u32 = PFS_ROWS;
    let w = warp_id();
    let l = lane();
    let kvh = bid_y();
    let r0 = bid_x() * R;
    let rlast = if r0 + R - 1 < n { r0 + R - 1 } else { n - 1 };
    let r = r0 + w;
    let live = r < n;
    let p = pos0 + if live { r } else { rlast };
    let lo = key_lo(p, win);
    let blo = key_lo(pos0 + r0, win);
    let bhi = pos0 + rlast;
    let sm: Shared<u16> = smem::dyn_base();
    let base = sm.addr();
    let qs = base + 4 * TILE_B + w * QS_B;
    let mut j0 = blo / TK * TK;
    load_tile(kc, vc, cell(pt, maxp, ring, slot, j0), kvh, base, base + TILE_B, tid_x(), 32 * R);
    cp_async_commit();
    {
        // the warp's q into its [16][SROW] copy (the first barrier makes it visible)
        let src = q.add(((if live { r } else { rlast }) * NQ * HD + kvh * QPK * HD) as usize) as *const u8;
        kcommon::unroll!(k in 8 => {
            let c = l + 32 * k as u32;
            let (h, part) = (c / 16, c % 16);
            cp_async_16(qs + (h * SROW + part * 8) * 2, src.add((h * HD * 2 + part * 16) as usize));
        });
        cp_async_commit();
    }
    let mut st = st_new();
    let mut b = 0u32;
    while j0 <= bhi {
        let jn = j0 + TK;
        cp_async_wait_all();
        sync_threads();
        if jn <= bhi {
            // the other buffer was last read by tile j0 - 32, which every warp finished before this barrier
            let kn = base + (b ^ 1) * 2 * TILE_B;
            load_tile(kc, vc, cell(pt, maxp, ring, slot, jn), kvh, kn, kn + TILE_B, tid_x(), 32 * R);
            cp_async_commit();
        }
        let ka = base + b * 2 * TILE_B;
        if live && j0 <= p && j0 + TK > lo {
            tile_qs(&mut st, qs, ka, ka + TILE_B, j0, lo, p, sl2);
        }
        b ^= 1;
        j0 = jn;
    }
    if live {
        kcommon::unroll!(h in 2 => {
            st.l[h] += warp::shfl_xor(st.l[h], 1);
            st.l[h] += warp::shfl_xor(st.l[h], 2);
        });
        write_out(&st, ao.add((r * NQ * HD) as usize), qkvg.add((r * LDQKVG + OG) as usize), kvh * QPK);
    }
}

/// Decode / verify rows (each row its own slot[r], pos[r]): block (r, kvh, z) takes tiles [z DEC_CHT, (z + 1)
/// DEC_CHT) of the row's key range (from key_lo rounded down to a tile), its 4 warps tiles w, w + 4, ..; the warps
/// merge in shared memory. One block for the row: gated output to ao; else partials (m, l, o) to
/// part[((r * 2 + kvh) * zmax + z)][16][130] for muse_attn_merge. grid = (rows, 2, zmax), block = 128, dynamic smem
/// 4 * 2 * TILE_B.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_attn_dec(ao: *mut f32, part: *mut f32, q: *const u16, qkvg: *const f32,
    kc: *const u16, vc: *const u16, pos: *const u32, slot: *const u32, win: u32, pt: *const u32, maxp: u32, ring: u32,
    sl2: f32, zmax: u32) {
    let r = bid_x();
    let kvh = bid_y();
    let z = bid_z();
    let w = warp_id();
    let l = lane();
    let p = *pos.add(r as usize);
    let sl = *slot.add(r as usize);
    let lo = key_lo(p, win);
    let ja = lo / TK * TK;
    let ntile = (p - ja) / TK + 1;
    let nz = ntile.div_ceil(DEC_CHT);
    if z >= nz {
        return;
    }
    let t1 = if (z + 1) * DEC_CHT < ntile { (z + 1) * DEC_CHT } else { ntile };
    let sm: Shared<u16> = smem::dyn_base();
    let ka = sm.addr() + w * 2 * TILE_B;
    let va = ka + TILE_B;
    let qa = load_q(q.add((r * NQ * HD + kvh * QPK * HD) as usize));
    let mut st = st_new();
    let mut ti = z * DEC_CHT + w;
    while ti < t1 {
        let j0 = ja + ti * TK;
        let c0 = cell(pt, maxp, ring, sl, j0);
        load_tile(kc, vc, c0, kvh, ka, va, l, 32);
        cp_async_commit();
        cp_async_wait_all();
        sync_warp();
        tile(&mut st, &qa, ka, va, j0, lo, p, sl2);
        sync_warp();
        ti += 4;
    }
    kcommon::unroll!(h in 2 => {
        st.l[h] += warp::shfl_xor(st.l[h], 1);
        st.l[h] += warp::shfl_xor(st.l[h], 2);
    });
    // merge the 4 warps: smem f32 [w][16 heads][130] (m, l, o[128])
    sync_threads();
    let mf: Shared<f32> = smem::dyn_base();
    let g = l / 4;
    let t = l % 4;
    let base = w * 16 * 130;
    if t == 0 {
        kcommon::unroll!(h in 2 => {
            let hr = g + 8 * h as u32;
            mf.set(base + hr * 130, st.m[h]);
            mf.set(base + hr * 130 + 1, st.l[h]);
        });
    }
    kcommon::unroll!(j in 16 => {
        kcommon::unroll!(c in 4 => {
            let hr = g + 8 * (c as u32 / 2);
            let d = j as u32 * 8 + 2 * t + (c as u32 & 1);
            mf.set(base + hr * 130 + 2 + d, st.o[j][c]);
        });
    });
    sync_threads();
    // 128 threads: thread = dim d, loop over the 16 heads
    let d = tid_x();
    let one = nz == 1;
    let mut hr = 0;
    while hr < 16 {
        let mut mm = f32::NEG_INFINITY;
        kcommon::unroll!(ww in 4 => {
            mm = math::maxf(mm, mf.at(ww as u32 * 16 * 130 + hr * 130));
        });
        let mut ll = 0.0f32;
        let mut oo = 0.0f32;
        kcommon::unroll!(ww in 4 => {
            let b = ww as u32 * 16 * 130 + hr * 130;
            let mw = mf.at(b);
            let f = if mw == f32::NEG_INFINITY { 0.0 } else { math::exp2(mw - mm) };
            ll += mf.at(b + 1) * f;
            oo += mf.at(b + 2 + d) * f;
        });
        let h = kvh * QPK + hr;
        if one {
            let a = r16(oo / ll);
            let gi = (h * HD + d) as usize;
            let gv = r16(*qkvg.add((r * LDQKVG + OG) as usize + gi));
            let sg = r16(1.0 / (1.0 + math::exp_det(-gv)));
            *ao.add((r * NQ * HD) as usize + gi) = r16(a * sg);
        } else {
            let pb = part.add(((((r * NKV + kvh) * zmax + z) * 16 + hr) * 130) as usize);
            if d == 0 {
                *pb = mm;
                *pb.add(1) = ll;
            }
            *pb.add(2 + d as usize) = oo;
        }
        hr += 1;
    }
}

/// Rows split over several muse_attn_dec blocks: out = (sum_z o_z f_z) / (sum_z l_z f_z), f_z = exp2(m_z - max m), z
/// in order, then gated as in write_out. Same row arguments as muse_attn_dec (for the block count).
/// grid = (rows, 32 q heads), block = 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_attn_merge(ao: *mut f32, part: *const f32, qkvg: *const f32, pos: *const u32,
    win: u32, zmax: u32) {
    let r = bid_x();
    let h = bid_y();
    let d = tid_x();
    let p = *pos.add(r as usize);
    let lo = key_lo(p, win);
    let ja = lo / TK * TK;
    let ntile = (p - ja) / TK + 1;
    let nz = ntile.div_ceil(DEC_CHT);
    if nz <= 1 {
        return;
    }
    let kvh = h / QPK;
    let hr = h % QPK;
    let pb = |z: u32| part.add(((((r * NKV + kvh) * zmax + z) * 16 + hr) * 130) as usize);
    let mut mm = f32::NEG_INFINITY;
    let mut z = 0;
    while z < nz {
        mm = math::maxf(mm, *pb(z));
        z += 1;
    }
    let mut ll = 0.0f32;
    let mut oo = 0.0f32;
    let mut z = 0;
    while z < nz {
        let b = pb(z);
        let mw = *b;
        let f = if mw == f32::NEG_INFINITY { 0.0 } else { math::exp2(mw - mm) };
        ll += *b.add(1) * f;
        oo += *b.add(2 + d as usize) * f;
        z += 1;
    }
    let a = r16(oo / ll);
    let gi = (h * HD + d) as usize;
    let gv = r16(*qkvg.add((r * LDQKVG + OG) as usize + gi));
    let sg = r16(1.0 / (1.0 + math::exp_det(-gv)));
    *ao.add((r * NQ * HD) as usize + gi) = r16(a * sg);
}

/// tanh from exp_det (IEEE ops only): |x| < 0.5 a Taylor series, else 1 - 2 / (exp(2|x|) + 1), sign restored.
#[inline(always)]
fn tanh_acc(x: f32) -> f32 {
    let a = if x < 0.0 { -x } else { x };
    let y = if a < 0.5 {
        let x2 = a * a;
        // a - a^3/3 + 2a^5/15 - 17a^7/315 + 62a^9/2835 - 1382a^11/155925
        let mut p = -1382.0f32 / 155925.0;
        p = math::fma(p, x2, 62.0 / 2835.0);
        p = math::fma(p, x2, -17.0 / 315.0);
        p = math::fma(p, x2, 2.0 / 15.0);
        p = math::fma(p, x2, -1.0 / 3.0);
        math::fma(a * x2, p, a)
    } else {
        1.0 - 2.0 / (math::exp_det(2.0 * a) + 1.0)
    };
    if x < 0.0 { -y } else { y }
}

/// Logits in place: x = cap * tanh(x * mult / cap) over n values. grid = ceil(n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_softcap(x: *mut f32, n: u32, mult: f32, cap: f32) {
    let i = bid_x() * 256 + tid_x();
    if i < n {
        let p = x.add(i as usize);
        *p = cap * tanh_acc(*p * mult / cap);
    }
}

/// Row argmax (largest value, lowest index on ties) of rows [r][ld] over n columns: grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_argmax(out: *mut u32, x: *const f32, ld: u32, n: u32) {
    let rv: Shared<f32> = static_shared!(ma_v, f32, 32);
    let ri: Shared<u32> = static_shared!(ma_i, u32, 32);
    let r = bid_x();
    let row = x.add((r * ld) as usize);
    let mut bv = f32::NEG_INFINITY;
    let mut bi = u32::MAX;
    let mut i = tid_x();
    while i < n {
        let v = *row.add(i as usize);
        if v > bv {
            bv = v;
            bi = i;
        }
        i += 256;
    }
    let mut off = 16;
    while off > 0 {
        let ov = warp::shfl_xor(bv, off);
        let oi = warp::shfl_xor_u32(bi, off);
        if ov > bv || (ov == bv && oi < bi) {
            bv = ov;
            bi = oi;
        }
        off /= 2;
    }
    if lane() == 0 {
        rv.set(warp_id(), bv);
        ri.set(warp_id(), bi);
    }
    sync_threads();
    if tid_x() == 0 {
        let mut v = rv.at(0);
        let mut b = ri.at(0);
        let mut w = 1;
        while w < 8 {
            let ov = rv.at(w);
            let oi = ri.at(w);
            if ov > v || (ov == v && oi < b) {
                v = ov;
                b = oi;
            }
            w += 1;
        }
        *out.add(r as usize) = b;
    }
}

// ---- decode / verify MLP: W4A4 on block-scaled tensor cores for a few rows ------------------------------------------
//
// The prompt path quantizes activations into fe-fp4's tiled layout and runs its 128-row GEMM tiles; for decode rows
// (a handful) that GEMM reads every weight once per 128-row tile but keeps few CTAs busy. Here the weights are the
// mma A operand (16 weight rows a warp, fe-fp4's own layout: codes [n][k/2] row-major, tiled scales), the activation
// rows the B operand (8 rows an n8 tile, up to 16 rows a launch), K split over `ksplit` grid rows; partial sums go to
// `part` [ksplit][m][n] and a reduce kernel adds them in a fixed order. Every row's result depends only on its own
// inputs (batch invariant). The activation quantizer is fe-fp4's formula with row-major scales [m][k/16].

/// f32 -> e4m3 (round to nearest even, saturate), low byte.
#[inline(always)]
fn to_e4m3(x: f32) -> u32 {
    let h: u16;
    unsafe {
        core::arch::asm!("cvt.rn.satfinite.e4m3x2.f32 {h}, {z}, {x};", h = out(reg16) h, z = in(reg32) 0.0f32, x = in(reg32) x,
            options(pure, nomem, nostack));
    }
    (h & 0xff) as u32
}

#[inline(always)]
fn e4m3_to_f32(b: u32) -> f32 {
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

/// Eight f32 -> eight e2m1 nibbles (RNE, saturate), x[0] in the low nibble.
#[inline(always)]
fn to_e2m1x8(x: [f32; 8]) -> u32 {
    let r: u32;
    unsafe {
        core::arch::asm!("{{\n\t.reg .b8 q0, q1, q2, q3;\n\t\
              cvt.rn.satfinite.e2m1x2.f32 q0, {x1}, {x0};\n\t\
              cvt.rn.satfinite.e2m1x2.f32 q1, {x3}, {x2};\n\t\
              cvt.rn.satfinite.e2m1x2.f32 q2, {x5}, {x4};\n\t\
              cvt.rn.satfinite.e2m1x2.f32 q3, {x7}, {x6};\n\t\
              mov.b32 {r}, {{q0, q1, q2, q3}};\n\t}}",
            r = out(reg32) r, x0 = in(reg32) x[0], x1 = in(reg32) x[1], x2 = in(reg32) x[2], x3 = in(reg32) x[3],
            x4 = in(reg32) x[4], x5 = in(reg32) x[5], x6 = in(reg32) x[6], x7 = in(reg32) x[7],
            options(pure, nomem, nostack));
    }
    r
}

/// D += A . B, NVFP4 with ue4m3 block scales, m16n8k64 (fe-fp4's wrapper).
#[inline(always)]
fn mma_nvfp4(d: &mut [f32; 4], a: [u32; 4], b: [u32; 2], sfa: u32, sfb: u32) {
    unsafe {
        core::arch::asm!("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 \
              {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}}, \
              {{{sa}}}, {{{z}, {z}}}, {{{sb}}}, {{{z}, {z}}};",
            d0 = inout(reg32) d[0], d1 = inout(reg32) d[1], d2 = inout(reg32) d[2], d3 = inout(reg32) d[3],
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], sa = in(reg32) sfa, sb = in(reg32) sfb, z = in(reg16) 0u16,
            options(nomem, nostack));
    }
}

#[inline(always)]
unsafe fn ldnc(p: *const u8) -> u32 {
    let v: u32;
    unsafe {
        core::arch::asm!("ld.global.nc.u32 {v}, [{p}];", p = in(reg64) p, v = out(reg32) v, options(pure, readonly, nostack));
    }
    v
}

/// Quantize one 16-element block (fe-fp4's formula): codes (2 words) and the e4m3 scale byte.
#[inline(always)]
fn q16(f: [f32; 16], g: f32) -> (u32, u32, u32) {
    let mut amax = 0.0f32;
    unroll!(j in 16 => { amax = amax.max(f[j].abs()); });
    let s8 = to_e4m3(amax * (1.0 / 6.0) * g);
    let sv = e4m3_to_f32(s8);
    let mul = if sv > 0.0 { g / sv } else { 0.0 };
    let mut y0 = [0.0f32; 8];
    let mut y1 = [0.0f32; 8];
    unroll!(j in 8 => {
        y0[j] = f[j] * mul;
        y1[j] = f[8 + j] * mul;
    });
    (to_e2m1x8(y0), to_e2m1x8(y1), s8)
}

/// bf16 x[m][ldx] -> NVFP4 codes [m][k/2], scales [m][k/16] (row-major), global scale g = 1 / input_scale.
/// One thread a 16-block: grid ceil(m * k/16 / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_q4a(codes: *mut u8, sf: *mut u8, x: *const u16, m: u32, k: u32, ldx: u32, g: f32) {
    let i = bid_x() * 256 + tid_x();
    let kb = k >> 4;
    if i >= m * kb {
        return;
    }
    let row = i / kb;
    let b = i - row * kb;
    let p = x.add(row as usize * ldx as usize + b as usize * 16);
    let mut f = [0.0f32; 16];
    unroll!(j in 16 => { f[j] = bf16::to_f32(*p.add(j)); });
    let (c0, c1, s8) = q16(f, g);
    let w = codes.add(row as usize * (k as usize >> 1) + b as usize * 8) as *mut u32;
    *w = c0;
    *w.add(1) = c1;
    *sf.add((row * kb + b) as usize) = s8 as u8;
}

/// part[z][m][n] = partial A . B over the z-th K range: W (codes [n][k/2], fe-fp4 tiled scales) x the quantized rows
/// (codes [m][k/2], scales [m][k/16]); m <= 16. grid (ceil(n/16 / 8), ksplit), block 256 (a warp = 16 weight rows).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv44(part: *mut f32, ac: *const u8, asf: *const u8, m: u32, k: u32,
    w: *const u8, sw: *const u8, n: u32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    if t * 16 >= n {
        return;
    }
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let s0 = z * kst / ksplit;
    let s1 = (z + 1) * kst / ksplit;
    let kb2 = (k >> 1) as usize;
    let kb = k >> 4;
    let r0 = t * 16 + g;
    let wa = w.add(r0 as usize * kb2 + 4 * t4 as usize);
    let wb = w.add((r0 + 8) as usize * kb2 + 4 * t4 as usize);
    let rs = t * 16 + g + 8 * (l & 1);
    let swr = sw.add(((rs >> 7) * (kb >> 3) * 1024 + (rs & 127) * 8) as usize);
    let two = m > 8;
    let tok0 = g;
    let tok1 = 8 + g;
    let v0 = tok0 < m;
    let v1 = tok1 < m;
    let b0p = ac.add(if v0 { tok0 } else { 0 } as usize * kb2 + 4 * t4 as usize);
    let b1p = ac.add(if v1 { tok1 } else { 0 } as usize * kb2 + 4 * t4 as usize);
    let s0p = asf.add((if v0 { tok0 } else { 0 } * kb) as usize);
    let s1p = asf.add((if v1 { tok1 } else { 0 } * kb) as usize);
    let mut d0 = [0.0f32; 4];
    let mut d1 = [0.0f32; 4];
    // rounds of 4 k64 steps: the warp's 16 weight rows x 128 bytes go global -> shared by cp.async (double buffered,
    // 16-byte chunks, xor-swizzled per row), the A fragments come back by ldmatrix (m8n8 b16 = e2m1 bytes 4t4 of a
    // 16-byte row piece: the m16n8k64 A layout); scales and the activation rows are direct loads
    let sm = static_shared!(mg44_sm, u8, 8 * 4096).addr() + warp_id() * 4096;
    let wrow = w.add((t * 16) as usize * kb2);
    let issue = |st: u32, buf: u32| {
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            unsafe {
                cp_async_16(sm + buf * 2048 + row * 128 + ((cc ^ (row & 7)) << 4),
                    wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
            }
        });
        cp_async_commit();
    };
    let lrow = (l & 7) + 8 * ((l >> 3) & 1);
    let lhalf = l >> 4;
    let nround = (s1 - s0) / 4;
    if nround > 0 {
        issue(s0, 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let buf = r & 1;
        let mut sfa = [0u32; 4];
        let mut bf0 = [[0u32; 2]; 4];
        let mut sb0 = [0u32; 4];
        let mut bf1 = [[0u32; 2]; 4];
        let mut sb1 = [0u32; 4];
        unroll!(u in 4 => {
            let su = st + u as u32;
            let o = (su * 32) as usize;
            let b4 = su * 4;
            sfa[u] = ldnc(swr.add(((b4 >> 3) * 1024 + (b4 & 7)) as usize));
            if v0 {
                bf0[u] = [ldnc(b0p.add(o)), ldnc(b0p.add(o + 16))];
                sb0[u] = ldnc(s0p.add(b4 as usize));
            }
            if v1 {
                bf1[u] = [ldnc(b1p.add(o)), ldnc(b1p.add(o + 16))];
                sb1[u] = ldnc(s1p.add(b4 as usize));
            }
        });
        if r + 1 < nround {
            issue(st + 4, buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_warp();
        unroll!(u in 4 => {
            let a = ldmatrix_x4(sm + buf * 2048 + lrow * 128 + (((2 * u as u32 + lhalf) ^ (lrow & 7)) << 4));
            mma_nvfp4(&mut d0, a, bf0[u], sfa[u], sb0[u]);
            if two {
                mma_nvfp4(&mut d1, a, bf1[u], sfa[u], sb1[u]);
            }
        });
        sync_warp();
        r += 1;
    }
    let mut s = s0 + 4 * nround;
    while s < s1 {
        let o = (s * 32) as usize;
        let a = [ldnc(wa.add(o)), ldnc(wb.add(o)), ldnc(wa.add(o + 16)), ldnc(wb.add(o + 16))];
        let b4 = s * 4;
        let sfa = ldnc(swr.add(((b4 >> 3) * 1024 + (b4 & 7)) as usize));
        let bf0 = if v0 { [ldnc(b0p.add(o)), ldnc(b0p.add(o + 16))] } else { [0, 0] };
        let sb0 = if v0 { ldnc(s0p.add(b4 as usize)) } else { 0 };
        mma_nvfp4(&mut d0, a, bf0, sfa, sb0);
        if two {
            let bf1 = if v1 { [ldnc(b1p.add(o)), ldnc(b1p.add(o + 16))] } else { [0, 0] };
            let sb1 = if v1 { ldnc(s1p.add(b4 as usize)) } else { 0 };
            mma_nvfp4(&mut d1, a, bf1, sfa, sb1);
        }
        s += 1;
    }
    // D: c0 (row g, token 2t4), c1 (row g, token 2t4+1), c2 / c3 the same for row g+8
    let ra = t * 16 + g;
    let pz = part.add((z * m) as usize * n as usize);
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m {
            *pz.add(tok as usize * n as usize + row as usize) = v;
        }
    };
    put(2 * t4, ra, d0[0]);
    put(2 * t4 + 1, ra, d0[1]);
    put(2 * t4, ra + 8, d0[2]);
    put(2 * t4 + 1, ra + 8, d0[3]);
    if two {
        put(8 + 2 * t4, ra, d1[0]);
        put(8 + 2 * t4 + 1, ra, d1[1]);
        put(8 + 2 * t4, ra + 8, d1[2]);
        put(8 + 2 * t4 + 1, ra + 8, d1[3]);
    }
}

/// SwiGLU of the gate|up partial sums (fe-fp4's interleave: 16-row block i = gate features 8i..8i+7, then up) and
/// its NVFP4 quantization for down_proj (global scale qg): one thread a (row, 16 features).
/// grid ceil(m * inter/16 / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gu_act(codes: *mut u8, sf: *mut u8, part: *const f32, ksplit: u32, m: u32,
    n: u32, alpha: *const f32, qg: f32) {
    let i = bid_x() * 256 + tid_x();
    let inter = n >> 1;
    let kb = inter >> 4;
    if i >= m * kb {
        return;
    }
    let row = i / kb;
    let b = i - row * kb;
    let mut f = [0.0f32; 16];
    unroll!(j in 16 => {
        let feat = b * 16 + j as u32;
        let rg = (feat >> 3) * 16 + (feat & 7);
        let ru = rg + 8;
        let mut sg = 0.0f32;
        let mut su = 0.0f32;
        let mut zz = 0;
        while zz < ksplit {
            let base = ((zz * m + row) * n) as usize;
            sg += *part.add(base + rg as usize);
            su += *part.add(base + ru as usize);
            zz += 1;
        }
        let gv = bf16::round(sg * *alpha.add(rg as usize));
        let uv = bf16::round(su * *alpha.add(ru as usize));
        f[j] = bf16::round(bf16::round(math::silu(gv)) * uv);
    });
    let (c0, c1, s8) = q16(f, qg);
    let w = codes.add(row as usize * (inter as usize >> 1) + b as usize * 8) as *mut u32;
    *w = c0;
    *w.add(1) = c1;
    *sf.add((row * kb + b) as usize) = s8 as u8;
}

/// y (bf16 [m][ldy]) = bf16(sum of the partials x alpha[col]). grid ceil(m * n / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv_out(y: *mut u16, ldy: u32, part: *const f32, ksplit: u32, m: u32, n: u32,
    alpha: *const f32) {
    let i = bid_x() * 256 + tid_x();
    if i >= m * n {
        return;
    }
    let row = i / n;
    let c = i - row * n;
    let mut s = 0.0f32;
    let mut zz = 0;
    while zz < ksplit {
        s += *part.add(((zz * m + row) * n + c) as usize);
        zz += 1;
    }
    *y.add((row * ldy + c) as usize) = bf16::from_f32(s * *alpha.add(c as usize));
}

/// Two e2m1 code bytes (b0 in bits 0..7, b1 in bits 8..15) -> two bf16x2 words: [bf16(b0 lo), bf16(b0 hi)],
/// [bf16(b1 lo), bf16(b1 hi)] (exact e2m1 values, no scale).
#[inline(always)]
fn e2m1x4_bf16(w: u32) -> (u32, u32) {
    let sel = w & 0x7777;
    let (lo, hi): (u32, u32);
    unsafe {
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, {s};", d = out(reg32) lo, a = in(reg32) 0xC080_0000u32, b = in(reg32) 0xC080_4000u32,
            s = in(reg32) sel, options(pure, nomem, nostack));
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, {s};", d = out(reg32) hi, a = in(reg32) 0x3F3F_3F00u32, b = in(reg32) 0x4040_4040u32,
            s = in(reg32) sel, options(pure, nomem, nostack));
    }
    let (x, y): (u32, u32);
    unsafe {
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, 0x5140;", d = out(reg32) x, a = in(reg32) lo, b = in(reg32) hi, options(pure, nomem, nostack));
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, 0x7362;", d = out(reg32) y, a = in(reg32) lo, b = in(reg32) hi, options(pure, nomem, nostack));
    }
    (x | ((w & 0x8) << 12) | ((w & 0x80) << 24), y | ((w & 0x800) << 4) | ((w & 0x8000) << 16))
}

#[inline(always)]
fn lds_u8(a: u32) -> u32 {
    let v: u32;
    unsafe {
        core::arch::asm!("ld.shared.u8 {v}, [{a}];", v = out(reg32) v, a = in(reg32) a, options(readonly, nostack));
    }
    v
}

#[inline(always)]
fn prmt(a: u32, b: u32, s: u32) -> u32 {
    let d: u32;
    unsafe {
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, {s};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b, s = in(reg32) s,
            options(pure, nomem, nostack));
    }
    d
}

/// W4A16 GEMV for decode / verify rows: W NVFP4 (codes [n][k/2], e4m3 block scales [n][k/16] row-major, per-row f32
/// scale ws), x f32 [m][ldx] (rounded to bf16), m <= 16. A warp = 16 weight rows as the bf16 m16n8k16 A operand
/// (e2m1 codes -> exact bf16, the block scale applied to each k16 product), the rows of x the B operand (8 a tile).
/// Weights and scales go global -> shared by cp.async in rounds of 4 k64 steps (double buffered). K split over grid
/// rows: ksplit 1 writes y[tok][row] = acc * ws[row] * scale; else part[z][tok][n] (muse_gemv416_red adds them in
/// order). Every row of x is computed alone (batch invariant). grid (ceil(n / 128), ksplit), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv416(y: *mut f32, ldy: u32, part: *mut f32, x: *const f32, ldx: u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, scale: f32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    if t * 16 >= n {
        return;
    }
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    // the split's steps start on a 4-step round (the 16-byte scale chunks stay aligned)
    let kst = k >> 6;
    let nrt = kst.div_ceil(4);
    let s0 = 4 * (z * nrt / ksplit);
    let s1 = (4 * ((z + 1) * nrt / ksplit)).min(kst);
    let kb2 = (k >> 1) as usize;
    let kb16 = (k >> 4) as usize;
    let two = m > 8;
    let v0 = g < m;
    let v1 = 8 + g < m;
    let x0 = x.add(if v0 { g } else { 0 } as usize * ldx as usize + 2 * t4 as usize);
    let x1 = x.add(if v1 { 8 + g } else { 0 } as usize * ldx as usize + 2 * t4 as usize);
    let sm = static_shared!(mg416_sm, u8, 8 * 2 * 2304).addr() + warp_id() * 2 * 2304;
    let wrow = w.add((t * 16) as usize * kb2);
    let srow = sw.add((t * 16) as usize * kb16);
    // a round of ns k64 steps from step st into buffer buf: codes 16 rows x 32 ns bytes (16-byte chunks, chunk index
    // xor row & 7), scales 16 rows x 4 ns bytes (one 16-byte chunk a row, zero-filled past ns)
    let issue = |st: u32, ns: u32, buf: u32| {
        let base = sm + buf * 2304;
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            if (cc >> 1) < ns {
                unsafe {
                    cp_async_16(base + row * 128 + ((cc ^ (row & 7)) << 4), wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
                }
            }
        });
        if l < 16 {
            unsafe {
                kcommon::mma::cp_async_16_zfill(base + 2048 + l * 16, srow.add(l as usize * kb16 + (st * 4) as usize), 4 * ns);
            }
        }
        cp_async_commit();
    };
    let selb = t4 | ((t4 + 4) << 4);
    let mut d0 = [0.0f32; 4];
    let mut d1 = [0.0f32; 4];
    let nround = (s1 - s0).div_ceil(4);
    if nround > 0 {
        issue(s0, (s1 - s0).min(4), 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let ns = (s1 - st).min(4);
        let buf = r & 1;
        if r + 1 < nround {
            issue(st + 4, (s1 - st - 4).min(4), buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_warp();
        let base = sm + buf * 2304;
        let mut j = 0;
        while j < 4 * ns {
            // code bytes of rows g and g + 8 for k16 block j: 8 bytes each, at chunk j / 2 (swizzled), half j % 2
            let og = base + g * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let og8 = base + (g + 8) * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let (ga, gb): (u32, u32);
            let (ha, hb): (u32, u32);
            unsafe {
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ga, b = out(reg32) gb, p = in(reg32) og,
                    options(readonly, nostack));
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ha, b = out(reg32) hb, p = in(reg32) og8,
                    options(readonly, nostack));
            }
            let (a0, a2) = e2m1x4_bf16(prmt(ga, gb, selb));
            let (a1, a3) = e2m1x4_bf16(prmt(ha, hb, selb));
            let a = [a0, a1, a2, a3];
            let sg = e4m3(lds_u8(base + 2048 + g * 16 + j));
            let sg8 = e4m3(lds_u8(base + 2048 + (g + 8) * 16 + j));
            let kk = ((st * 64) + 16 * j) as usize;
            let b0 = if v0 {
                let p = x0.add(kk);
                [bf16::pack2(*p, *p.add(1)), bf16::pack2(*p.add(8), *p.add(9))]
            } else {
                [0, 0]
            };
            let mut tt = [0.0f32; 4];
            mma_bf16_16816(&mut tt, a, b0);
            d0[0] += sg * tt[0];
            d0[1] += sg * tt[1];
            d0[2] += sg8 * tt[2];
            d0[3] += sg8 * tt[3];
            if two {
                let b1 = if v1 {
                    let p = x1.add(kk);
                    [bf16::pack2(*p, *p.add(1)), bf16::pack2(*p.add(8), *p.add(9))]
                } else {
                    [0, 0]
                };
                let mut tu = [0.0f32; 4];
                mma_bf16_16816(&mut tu, a, b1);
                d1[0] += sg * tu[0];
                d1[1] += sg * tu[1];
                d1[2] += sg8 * tu[2];
                d1[3] += sg8 * tu[3];
            }
            j += 1;
        }
        sync_warp();
        r += 1;
    }
    let ra = t * 16 + g;
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m && row < n {
            unsafe {
                if ksplit == 1 {
                    *y.add((tok * ldy + row) as usize) = v * *ws.add(row as usize) * scale;
                } else {
                    *part.add(((z * m + tok) * n + row) as usize) = v;
                }
            }
        }
    };
    put(2 * t4, ra, d0[0]);
    put(2 * t4 + 1, ra, d0[1]);
    put(2 * t4, ra + 8, d0[2]);
    put(2 * t4 + 1, ra + 8, d0[3]);
    if two {
        put(8 + 2 * t4, ra, d1[0]);
        put(8 + 2 * t4 + 1, ra, d1[1]);
        put(8 + 2 * t4, ra + 8, d1[2]);
        put(8 + 2 * t4 + 1, ra + 8, d1[3]);
    }
}

/// muse_gemv416 for 17..32 rows of x (4 B tiles; the same bits a row as muse_gemv416).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv432(y: *mut f32, ldy: u32, part: *mut f32, x: *const f32, ldx: u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, scale: f32, ksplit: u32) {
    unsafe { gemv432_body::<4>(y, ldy, part, x, ldx, m, k, w, sw, ws, n, scale, ksplit) }
}

#[inline(always)]
unsafe fn gemv432_body<const NT: usize>(y: *mut f32, ldy: u32, part: *mut f32, x: *const f32, ldx: u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, scale: f32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    if t * 16 >= n {
        return;
    }
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    // the split's steps start on a 4-step round (the 16-byte scale chunks stay aligned)
    let kst = k >> 6;
    let nrt = kst.div_ceil(4);
    let s0 = 4 * (z * nrt / ksplit);
    let s1 = (4 * ((z + 1) * nrt / ksplit)).min(kst);
    let kb2 = (k >> 1) as usize;
    let kb16 = (k >> 4) as usize;
    // up to 4 B tiles of 8 rows of x (m <= 32)
    let nt = m.div_ceil(8);
    let mut xv = [false; 4];
    let mut xp = [x; 4];
    unroll!(i in 4 => {
        let rr = 8 * i as u32 + g;
        xv[i] = rr < m;
        xp[i] = x.add(if rr < m { rr } else { 0 } as usize * ldx as usize + 2 * t4 as usize);
    });
    let sm = static_shared!(mg432_sm, u8, 8 * 2 * 2304).addr() + warp_id() * 2 * 2304;
    let wrow = w.add((t * 16) as usize * kb2);
    let srow = sw.add((t * 16) as usize * kb16);
    // a round of ns k64 steps from step st into buffer buf: codes 16 rows x 32 ns bytes (16-byte chunks, chunk index
    // xor row & 7), scales 16 rows x 4 ns bytes (one 16-byte chunk a row, zero-filled past ns)
    let issue = |st: u32, ns: u32, buf: u32| {
        let base = sm + buf * 2304;
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            if (cc >> 1) < ns {
                unsafe {
                    cp_async_16(base + row * 128 + ((cc ^ (row & 7)) << 4), wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
                }
            }
        });
        if l < 16 {
            unsafe {
                kcommon::mma::cp_async_16_zfill(base + 2048 + l * 16, srow.add(l as usize * kb16 + (st * 4) as usize), 4 * ns);
            }
        }
        cp_async_commit();
    };
    let selb = t4 | ((t4 + 4) << 4);
    let mut d = [[0.0f32; 4]; 4];
    let nround = (s1 - s0).div_ceil(4);
    if nround > 0 {
        issue(s0, (s1 - s0).min(4), 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let ns = (s1 - st).min(4);
        let buf = r & 1;
        if r + 1 < nround {
            issue(st + 4, (s1 - st - 4).min(4), buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_warp();
        let base = sm + buf * 2304;
        let mut j = 0;
        while j < 4 * ns {
            // code bytes of rows g and g + 8 for k16 block j: 8 bytes each, at chunk j / 2 (swizzled), half j % 2
            let og = base + g * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let og8 = base + (g + 8) * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let (ga, gb): (u32, u32);
            let (ha, hb): (u32, u32);
            unsafe {
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ga, b = out(reg32) gb, p = in(reg32) og,
                    options(readonly, nostack));
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ha, b = out(reg32) hb, p = in(reg32) og8,
                    options(readonly, nostack));
            }
            let (a0, a2) = e2m1x4_bf16(prmt(ga, gb, selb));
            let (a1, a3) = e2m1x4_bf16(prmt(ha, hb, selb));
            let a = [a0, a1, a2, a3];
            let sg = e4m3(lds_u8(base + 2048 + g * 16 + j));
            let sg8 = e4m3(lds_u8(base + 2048 + (g + 8) * 16 + j));
            let kk = ((st * 64) + 16 * j) as usize;
            unroll!(i in 4 => {
                if i < NT && (i as u32) < nt {
                    let bb = if xv[i] {
                        let p = xp[i].add(kk);
                        [bf16::pack2(*p, *p.add(1)), bf16::pack2(*p.add(8), *p.add(9))]
                    } else {
                        [0, 0]
                    };
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, bb);
                    d[i][0] += sg * tt[0];
                    d[i][1] += sg * tt[1];
                    d[i][2] += sg8 * tt[2];
                    d[i][3] += sg8 * tt[3];
                }
            });
            j += 1;
        }
        sync_warp();
        r += 1;
    }
    let ra = t * 16 + g;
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m && row < n {
            unsafe {
                if ksplit == 1 {
                    *y.add((tok * ldy + row) as usize) = v * *ws.add(row as usize) * scale;
                } else {
                    *part.add(((z * m + tok) * n + row) as usize) = v;
                }
            }
        }
    };
    unroll!(i in 4 => {
        if i < NT && (i as u32) < nt {
            let tb = 8 * i as u32 + 2 * t4;
            put(tb, ra, d[i][0]);
            put(tb + 1, ra, d[i][1]);
            put(tb, ra + 8, d[i][2]);
            put(tb + 1, ra + 8, d[i][3]);
        }
    });
}

/// y[tok][c] = (sum over z of part[z][tok][c], in order) * ws[c] * scale. grid ceil(m * n / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv416_red(y: *mut f32, ldy: u32, part: *const f32, ksplit: u32, m: u32, n: u32,
    ws: *const f32, scale: f32) {
    let i = bid_x() * 256 + tid_x();
    if i >= m * n {
        return;
    }
    let tok = i / n;
    let c = i - tok * n;
    let mut s = 0.0f32;
    let mut zz = 0;
    while zz < ksplit {
        s += *part.add(((zz * m + tok) * n + c) as usize);
        zz += 1;
    }
    *y.add((tok * ldy + c) as usize) = s * *ws.add(c as usize) * scale;
}

/// muse_gemv416_red of a tensor-parallel rank's stacked [q nq | k nk | v nk | gate nq] rows (n = 2 nq + 2 nk) into the
/// one-card qkvg row at kv head 0's places: q at 0, k at 4096, v at 4096 + 256, gate at 4096 + 512. Same sums.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv416_redq(y: *mut f32, ldy: u32, part: *const f32, ksplit: u32, m: u32, n: u32,
    ws: *const f32, scale: f32, nq: u32, nk: u32) {
    let i = bid_x() * 256 + tid_x();
    if i >= m * n {
        return;
    }
    let tok = i / n;
    let c = i - tok * n;
    let mut s = 0.0f32;
    let mut zz = 0;
    while zz < ksplit {
        s += *part.add(((zz * m + tok) * n + c) as usize);
        zz += 1;
    }
    let o = if c < nq {
        c
    } else if c < nq + nk {
        c - nq + 4096
    } else if c < nq + 2 * nk {
        c - (nq + nk) + 4096 + 256
    } else {
        c - (nq + 2 * nk) + 4096 + 512
    };
    *y.add((tok * ldy + o) as usize) = s * *ws.add(c as usize) * scale;
}
