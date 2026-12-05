//! DFlash2 drafter kernels for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2), f32
//! activations next to fe-q4's own (bf16 weights, bf16 draft K / V cache): the two-tap grouped dynamic conv of the
//! draft block, per-head RMSNorm + NeoX RoPE with the draft cache write, causal block attention over the sliding
//! window, per-row top-16 and the candidate-selector greedy walk. Linears, RMSNorm, SwiGLU and the embedding reuse
//! fe-q4's kernels (k-q4s / fe-q4f). Drafts only: verification is the target's, so these never change an output.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc, clippy::too_many_arguments)]

extern crate kcommon;

use kcommon::smem::Shared;
use kcommon::*;

/// draft hidden size, heads, head dim, kv heads, conv groups, block rows, selector rank, top-k
const H: u32 = 2048;
const HD: u32 = 128;
const NQ: u32 = 16;
const NKV: u32 = 2;
const GROUP: u32 = 16;
const GROUPS: u32 = H / GROUP; // 128
const BLK: u32 = 8;
const RANK: u32 = 256;
const TOPK: u32 = 16;

/// Grouped dynamic conv over draft blocks of BLK rows (section 14.3): with p = proj + t * pld + poff (this side's
/// [2 taps][128 groups] of the row's kernel projection) and base = this side's [2][2048] base kernel,
/// y[t][j] = (base[0][j] + p[0][g]) x[t][j] + (t % BLK >= 1) (base[1][j] + p[1][g]) x[t-1][j], g = j / 16.
/// res null: out = y; else res += y (out unused). grid = (rows, H / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_conv(out: *mut f32, x: *const f32, proj: *const f32, pld: u32, poff: u32,
    base: *const u16, res: *mut f32) {
    let t = bid_x();
    let j = bid_y() * 256 + tid_x();
    let g = j / GROUP;
    let p = proj.add((t * pld + poff) as usize);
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

/// Per-head RMSNorm (weight w[128] f32, eps) then NeoX RoPE (rotate_half over the full head) at the row's position, in
/// place on x[row][head * 128] (stride ldx). cs: [row][128] f32 = cos[64] | sin[64]. With cache non-null the row also
/// goes to cache[cbase[row] + cell * ldc + head * 128] as bf16 (the draft K cache of the row's slot), cell = pos[row]
/// (ring 0) or pos[row] % ring (the slot's window ring).
/// grid = (rows, heads), block = 32 (lane holds dims l, l+32, l+64, l+96).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_hnorm_rope(x: *mut f32, ldx: u32, w: *const f32, eps: f32, cs: *const f32,
    cache: *mut u16, ldc: u32, pos: *const u32, cbase: *const u64, ring: u32) {
    hnorm_rope_head(x, ldx, w, eps, cs, cache, ldc, pos, cbase, ring, bid_y(), bid_y());
}

/// The body of q4df_hnorm_rope for row bid_x: head `hx` of x, written to cache head `hc` when cache is non-null.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hnorm_rope_head(x: *mut f32, ldx: u32, w: *const f32, eps: f32, cs: *const f32, cache: *mut u16, ldc: u32,
    pos: *const u32, cbase: *const u64, ring: u32, hx: u32, hc: u32) {
    let r = bid_x();
    let l = lane();
    let p = x.add((r * ldx + hx * HD) as usize);
    let mut e = [0.0f32; 4];
    kcommon::unroll!(i in 4 => {
        e[i] = *p.add((l + 32 * i as u32) as usize);
    });
    let ss = warp::sum(e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + e[3] * e[3]);
    let inv = math::rsqrt(ss / HD as f32 + eps);
    kcommon::unroll!(i in 4 => {
        e[i] = e[i] * inv * *w.add((l + 32 * i as u32) as usize);
    });
    let rp = cs.add((r * HD) as usize);
    let (c0, s0) = (*rp.add(l as usize), *rp.add((64 + l) as usize));
    let (c1, s1) = (*rp.add((32 + l) as usize), *rp.add((96 + l) as usize));
    // pairs (l, l + 64) and (l + 32, l + 96): out1 = x1 cos - x2 sin, out2 = x2 cos + x1 sin
    let y = [e[0] * c0 - e[2] * s0, e[1] * c1 - e[3] * s1, e[2] * c0 + e[0] * s0, e[3] * c1 + e[1] * s1];
    kcommon::unroll!(i in 4 => {
        *p.add((l + 32 * i as u32) as usize) = y[i];
    });
    if !cache.is_null() {
        let pp = *pos.add(r as usize);
        let cell = if ring == 0 { pp } else { pp % ring };
        let c = cache.add((*cbase.add(r as usize) + (cell * ldc + hc * HD) as u64) as usize);
        kcommon::unroll!(i in 4 => {
            *c.add((l + 32 * i as u32) as usize) = bf16::from_f32(y[i]);
        });
    }
}

/// q4df_hnorm_rope over the q heads, the k heads and q4df_vstore in one launch (the same bits): x[row] = q heads
/// [nq][128] | k heads [nkv][128] | v [nkv][128] (stride ldx), nkv = gdim_y - nq. Blocks hh < nq: q head hh (weight wq,
/// in place, no cache); else k head j = hh - nq (weight wk, in place, to kc head j) and v head j to vc head j as bf16.
/// Cache cells as in q4df_hnorm_rope (ring). grid = (rows, nq + nkv), block = 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_qkv_store(x: *mut f32, ldx: u32, nq: u32, wq: *const f32, wk: *const f32, eps: f32,
    cs: *const f32, kc: *mut u16, vc: *mut u16, ldc: u32, pos: *const u32, cbase: *const u64, ring: u32) {
    let hh = bid_y();
    if hh < nq {
        hnorm_rope_head(x, ldx, wq, eps, cs, core::ptr::null_mut(), ldc, pos, cbase, ring, hh, 0);
        return;
    }
    let j = hh - nq;
    hnorm_rope_head(x, ldx, wk, eps, cs, kc, ldc, pos, cbase, ring, hh, j);
    let r = bid_x();
    let l = lane();
    let v = x.add((r * ldx + (gdim_y() + j) * HD) as usize) as *const f32;
    let pp = *pos.add(r as usize);
    let cell = if ring == 0 { pp } else { pp % ring };
    let d = vc.add((*cbase.add(r as usize) + (cell * ldc + j * HD) as u64) as usize);
    kcommon::unroll!(i in 4 => {
        *d.add((l + 32 * i as u32) as usize) = bf16::from_f32(*v.add((l + 32 * i as u32) as usize));
    });
}

/// V rows into the draft V cache: cache[cbase[row] + cell * ldc + c] = bf16(v[row][c]), c < n; cell as in
/// q4df_hnorm_rope. grid = (rows, n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_vstore(v: *const f32, ldv: u32, cache: *mut u16, ldc: u32, n: u32, pos: *const u32,
    cbase: *const u64, ring: u32) {
    let r = bid_x();
    let c = bid_y() * 256 + tid_x();
    if c < n {
        let pp = *pos.add(r as usize);
        let cell = if ring == 0 { pp } else { pp % ring };
        let d = cache.add((*cbase.add(r as usize) + (cell * ldc + c) as u64) as usize);
        *d = bf16::from_f32(*v.add((r * ldv + c) as usize));
    }
}

/// Causal attention of the draft block rows over the draft cache: row r (position pos[r], cache cbase[r]) of q head qh
/// attends keys [max(0, pos + 1 - win), pos + 1) of kv head qh / 8; q [rows][ldq] (normed + roped), out
/// [rows][16 * 128]; caches [cell][2 * 128] bf16, cell = pos (ring 0) or pos % ring (ring >= win + the block: the
/// window's cells are all live). grid = (16, rows), block = 128 (4 warps split the keys, merged in shared memory).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_attn(out: *mut f32, q: *const f32, ldq: u32, kc: *const u16, vc: *const u16, win: u32,
    scale: f32, pos: *const u32, cbase: *const u64, ring: u32) {
    let red: Shared<f32> = kcommon::static_shared!(q4df_attn_red, f32, 4 * 130 * 4);
    let qh = bid_x();
    let r = bid_y();
    let w = warp_id();
    let l = lane();
    let kvh = qh / (NQ / NKV);
    let ldc = NKV * HD;
    let p = *pos.add(r as usize);
    let cb = *cbase.add(r as usize) as usize;
    let (kc, vc) = (kc.add(cb), vc.add(cb));
    let qr = q.add((r * ldq + qh * HD + 4 * l) as usize);
    let qq = [*qr * scale, *qr.add(1) * scale, *qr.add(2) * scale, *qr.add(3) * scale];
    let lo = if p + 1 > win { p + 1 - win } else { 0 };
    let hi = p + 1;
    let mut m = -1.0e30f32;
    let mut sum = 0.0f32;
    let mut acc = [0.0f32; 4];
    let mut kp = lo + w;
    // the key's cell, stepped with kp (no division in the loop)
    let mut ci = if ring == 0 { kp } else { kp % ring };
    while kp < hi {
        let base = (ci * ldc + kvh * HD + 4 * l) as usize;
        let k2 = *(kc.add(base) as *const [u32; 2]);
        let (k0, k1) = bf16::unpack2(k2[0]);
        let (k2a, k3) = bf16::unpack2(k2[1]);
        let s = warp::sum(qq[0] * k0 + qq[1] * k1 + qq[2] * k2a + qq[3] * k3);
        let v2 = *(vc.add(base) as *const [u32; 2]);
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
        if ring != 0 && ci >= ring {
            ci -= ring;
        }
    }
    // merge the 4 warps' partials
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

/// Top-16 of each logits row (largest first, lowest index on ties): vals [rows][16] f32, idx [rows][16] u32.
/// grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_top16(vals: *mut f32, idx: *mut u32, logits: *const f32, vocab: u32) {
    let sv: Shared<f32> = kcommon::static_shared!(q4df_tk_v, f32, 256 * 16 * 4);
    let si: Shared<u32> = kcommon::static_shared!(q4df_tk_i, u32, 256 * 16 * 4);
    let r = bid_x();
    let t = tid_x();
    let row = logits.add(r as usize * vocab as usize);
    let mut bv = [f32::NEG_INFINITY; 16];
    let mut bi = [u32::MAX; 16];
    let mut i = t;
    while i < vocab {
        let v = *row.add(i as usize);
        if v > bv[15] {
            // insert (strictly greater: an earlier index wins ties, indices ascend per thread)
            let mut k = 15usize;
            while k > 0 && v > bv[k - 1] {
                bv[k] = bv[k - 1];
                bi[k] = bi[k - 1];
                k -= 1;
            }
            bv[k] = v;
            bi[k] = i;
        }
        i += 256;
    }
    kcommon::unroll!(k in 16 => {
        sv.set(t * 16 + k as u32, bv[k]);
        si.set(t * 16 + k as u32, bi[k]);
    });
    sync_threads();
    // warp 0: 16 rounds of the best remaining (each lane scans its 128 entries)
    if t < 32 {
        let mut round = 0;
        while round < TOPK {
            let mut mv = f32::NEG_INFINITY;
            let mut mi = u32::MAX;
            let mut ms = u32::MAX;
            let mut s = t;
            while s < 256 * 16 {
                let v = sv.at(s);
                let ix = si.at(s);
                if v > mv || (v == mv && ix < mi) {
                    mv = v;
                    mi = ix;
                    ms = s;
                }
                s += 32;
            }
            let mut off = 16;
            while off > 0 {
                let ov = warp::shfl_xor(mv, off);
                let oi = warp::shfl_xor_u32(mi, off);
                let os = warp::shfl_xor_u32(ms, off);
                if ov > mv || (ov == mv && oi < mi) {
                    mv = ov;
                    mi = oi;
                    ms = os;
                }
                off >>= 1;
            }
            if t == 0 {
                *vals.add((r * TOPK + round) as usize) = mv;
                *idx.add((r * TOPK + round) as usize) = mi;
                if ms != u32::MAX {
                    sv.set(ms, f32::NEG_INFINITY);
                    si.set(ms, u32::MAX);
                }
            }
            sync_warp();
            round += 1;
        }
    }
}

/// The candidate selector's greedy walk over one block (section 14.4): for e = 0..BLK-1 (the drafted rows),
/// score[c] = unary[e][c] + sum_r A[pred][r] g[e][r] B[cand[e][c]][r] with pred = the anchor (e = 0) or the token
/// chosen for e - 1; the pick is the highest score (lowest c on ties). A, B [vocab][256] bf16; cand / unary
/// [items][BLK-1][16]; g [items][BLK-1][256] f32; out [items][BLK-1] tokens. grid = items, block = 512 (warp c =
/// candidate c).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_select(out: *mut u32, cand: *const u32, unary: *const f32, g: *const f32,
    a: *const u16, b: *const u16, anchors: *const u32) {
    let sc: Shared<f32> = kcommon::static_shared!(q4df_sel_sc, f32, 16 * 4);
    let sp: Shared<u32> = kcommon::static_shared!(q4df_sel_p, u32, 4);
    let it = bid_x();
    let c = warp_id();
    let l = lane();
    if tid_x() == 0 {
        sp.set(0, *anchors.add(it as usize));
    }
    sync_threads();
    let mut e = 0u32;
    while e < BLK - 1 {
        let row = it * (BLK - 1) + e;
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
            *out.add(row as usize) = t;
            sp.set(0, t);
        }
        sync_threads();
        e += 1;
    }
}

/// out[r][i] = f32(table[ids[r]][i]), i < d. grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_embed(out: *mut f32, table: *const u16, ids: *const u32, d: u32) {
    let r = bid_x();
    let row = table.add(*ids.add(r as usize) as usize * d as usize);
    let mut i = tid_x();
    while i < d {
        *out.add((r * d + i) as usize) = bf16::to_f32(*row.add(i as usize));
        i += 256;
    }
}

/// out[r][i] = silu(x[r][i]) * x[r][f + i] (gate | up rows). grid = (f / 256, rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4df_swiglu(out: *mut f32, x: *const f32, f: u32) {
    let r = bid_y();
    let i = bid_x() * 256 + tid_x();
    if i < f {
        let g = *x.add((r * 2 * f + i) as usize);
        *out.add((r * f + i) as usize) = g / (1.0 + math::exp(-g)) * *x.add((r * 2 * f + f + i) as usize);
    }
}
