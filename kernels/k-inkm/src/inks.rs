//! Inkling-2-Small (fe-inks): width-generic reference-grade kernels. Every size (model width, heads, rows, experts)
//! is a parameter; the arithmetic follows the HF reference (bf16 rounding points as there, f32 sums). These are
//! the first, correct forms; the tuned decode / prompt forms come later. The Mini kernels above are unchanged.
use crate::*;
use kcommon::smem::{dyn_base, Shared};
use kcommon::*;

/// Attention residual over `nb` block states plus the current state, width `dim`: every state RMS-normalised
/// without a weight (eps 1e-6), out[t * ldo + q * dim + d] = sum_i softmax_i(<query[q], n(x_i)> / sqrt(dim)) n(x_i)
/// (f32). x_i = blocks[i * bstride + t * dim] (bf16, i < nb), x_nb = hs[t * ldh] (bf16, or f32 with hs_f32).
/// nb + 1 <= 16, nq <= 3. grid = tokens, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_blockres(out: *mut f32, ldo: u32, blocks: *const u16, bstride: u32, nb: u32,
    hs: *const u8, hs_f32: u32, ldh: u32, query: *const f32, nq: u32, dim: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let red: Shared<f32> = static_shared!(ibr_red, f32, 128);
    // per state i: [0] inverse rms, [1..4) logits of the queries; then the mixing weights
    let tot: Shared<f32> = static_shared!(ibr_tot, f32, 16 * 4 * 4);
    // 32-bit element indices widened once: ptxas 13.0 (the DGX Spark toolkit) drops the high half of a 64-bit
    // `i * bstride + t * dim` address built from uniform registers (ULEA without ULEA.HI.X, CUDA error 700); the host
    // keeps every index below 2^32
    let t = bid_x();
    let n = nb + 1;
    let ldx = |i: u32, d: u32| -> f32 {
        if i < nb {
            bf(*blocks.add((i * bstride + t * dim + d) as usize))
        } else if hs_f32 != 0 {
            *(hs as *const f32).add((t * ldh + d) as usize)
        } else {
            bf(*(hs as *const u16).add((t * ldh + d) as usize))
        }
    };
    let mut i = 0u32;
    while i < n {
        let mut ss = 0.0f32;
        let mut qd = [0.0f32; 3];
        let mut d = tid_x();
        while d < dim {
            let x = ldx(i, d);
            ss += x * x;
            kcommon::unroll!(q in 3 => {
                if (q as u32) < nq {
                    qd[q] += *query.add((q as u32 * dim + d) as usize) * x;
                }
            });
            d += 256;
        }
        let s = warp::block_sum(ss, red);
        let inv = math::rsqrt(s / dim as f32 + 1e-6);
        let mut dots = [0.0f32; 3];
        kcommon::unroll!(q in 3 => {
            if (q as u32) < nq {
                dots[q] = warp::block_sum(qd[q], red);
            }
        });
        if tid_x() == 0 {
            tot.set(i * 4, inv);
            kcommon::unroll!(q in 3 => {
                tot.set(i * 4 + 1 + q as u32, dots[q] * inv);
            });
        }
        i += 1;
    }
    sync_threads();
    let scale = math::rsqrt(dim as f32);
    // softmax over the states, one query at a time (thread 0), weights folded with the inverse rms
    if tid_x() == 0 {
        let mut q = 0u32;
        while q < nq {
            let mut m = f32::NEG_INFINITY;
            let mut i = 0u32;
            while i < n {
                let v = tot.at(i * 4 + 1 + q) * scale;
                if v > m {
                    m = v;
                }
                i += 1;
            }
            let mut z = 0.0f32;
            i = 0;
            while i < n {
                z += ex(tot.at(i * 4 + 1 + q) * scale - m);
                i += 1;
            }
            i = 0;
            while i < n {
                let e = ex(tot.at(i * 4 + 1 + q) * scale - m);
                tot.set(i * 4 + 1 + q, e / z);
                i += 1;
            }
            q += 1;
        }
    }
    sync_threads();
    let mut d = tid_x();
    while d < dim {
        let mut o = [0.0f32; 3];
        let mut i = 0u32;
        while i < n {
            let x = ldx(i, d) * tot.at(i * 4);
            kcommon::unroll!(q in 3 => {
                if (q as u32) < nq {
                    o[q] += tot.at(i * 4 + 1 + q as u32) * x;
                }
            });
            i += 1;
        }
        kcommon::unroll!(q in 3 => {
            if (q as u32) < nq {
                *out.add((t * ldo + q as u32 * dim + d) as usize) = o[q];
            }
        });
        d += 256;
    }
}

/// C[m][n] = A[m][k] . W[n][k]^T, f32 sums; c bf16 (out_f32 == 0) or f32, row stride ldc; A row stride lda; W rows
/// contiguous (k). 32 x 32 tiles, k in steps of 32. grid = (ceil(n / 32), ceil(m / 32)), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_gemm(c: *mut u8, ldc: u32, out_f32: u32, a: *const u16, lda: u32, w: *const u16,
    m: u32, n: u32, k: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let sa: Shared<f32> = static_shared!(igm_a, f32, 32 * 33 * 4);
    let sw: Shared<f32> = static_shared!(igm_w, f32, 32 * 33 * 4);
    let (n0, m0) = (bid_x() * 32, bid_y() * 32);
    let tx = tid_x() % 16;
    let ty = tid_x() / 16;
    let mut acc = [[0.0f32; 2]; 2];
    let mut k0 = 0u32;
    while k0 < k {
        let mut e = tid_x();
        while e < 32 * 32 {
            let (r, kk) = (e / 32, e % 32);
            let va = if m0 + r < m && k0 + kk < k { bf(*a.add((m0 + r) as usize * lda as usize + (k0 + kk) as usize)) } else { 0.0 };
            let vw = if n0 + r < n && k0 + kk < k { bf(*w.add((n0 + r) as usize * k as usize + (k0 + kk) as usize)) } else { 0.0 };
            sa.set(r * 33 + kk, va);
            sw.set(r * 33 + kk, vw);
            e += 256;
        }
        sync_threads();
        let mut kk = 0u32;
        while kk < 32 {
            kcommon::unroll!(i in 2 => {
                let av = sa.at((ty * 2 + i as u32) * 33 + kk);
                kcommon::unroll!(j in 2 => {
                    acc[i][j] = math::fma(av, sw.at((tx * 2 + j as u32) * 33 + kk), acc[i][j]);
                });
            });
            kk += 1;
        }
        sync_threads();
        k0 += 32;
    }
    kcommon::unroll!(i in 2 => {
        kcommon::unroll!(j in 2 => {
            let (r, col) = (m0 + ty * 2 + i as u32, n0 + tx * 2 + j as u32);
            if r < m && col < n {
                if out_f32 != 0 {
                    *(c as *mut f32).add(r as usize * ldc as usize + col as usize) = acc[i][j];
                } else {
                    *(c as *mut u16).add(r as usize * ldc as usize + col as usize) = tb(acc[i][j]);
                }
            }
        });
    });
}

/// Dynamic short convolution of the full-attention K / V (kernel 4), channel count `c` (whole heads of 128):
/// y = (sum_lag (stat[lag][ch] + dw[t][head(ch) * 4 + lag]) * x[t - lag] + x[t]) / 3, lag 0 = the current token,
/// x before the sequence = the 3-row f32 state ([3][c], oldest first). dw bf16 [T][ldw]; stat bf16 [4][c].
/// grid = ceil(c / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_sconv_dyn(out: *mut u16, ldo: u32, x: *const u16, ldx: u32, stat: *const u16,
    dw: *const u16, ldw: u32, state: *mut f32, nt: u32, c: u32, spec: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let ch = bid_x() * 256 + tid_x();
    if ch >= c {
        return;
    }
    let head = ch / 128;
    let s0 = bf(*stat.add(ch as usize));
    let s1 = bf(*stat.add((c + ch) as usize));
    let s2 = bf(*stat.add((2 * c + ch) as usize));
    let s3 = bf(*stat.add((3 * c + ch) as usize));
    let mut r0 = *state.add(ch as usize);
    let mut r1 = *state.add((c + ch) as usize);
    let mut r2 = *state.add((2 * c + ch) as usize);
    let mut t = 0u32;
    while t < nt {
        let xv = bf(*x.add((t * ldx + ch) as usize));
        let dp = dw.add((t * ldw + head * 4) as usize);
        if spec != 0 {
            // speculative rows: each input row staged after the 3 state rows (state [3 + nt][c]); the state is kept as it was
            // and `Engine::rollback` moves the rows of the accepted prefix in (ink_sconv's spec form)
            *state.add(((3 + t) * c + ch) as usize) = xv;
        }
        let y = xv * (s0 + bf(*dp)) + r2 * (s1 + bf(*dp.add(1))) + r1 * (s2 + bf(*dp.add(2))) + r0 * (s3 + bf(*dp.add(3)));
        *out.add((t * ldo + ch) as usize) = tb((y + xv) / 3.0);
        r0 = r1;
        r1 = r2;
        r2 = xv;
        t += 1;
    }
    if spec == 0 {
        *state.add(ch as usize) = r0;
        *state.add((c + ch) as usize) = r1;
        *state.add((2 * c + ch) as usize) = r2;
    }
}

/// Reference attention for a prompt pass that starts at position 0, one block a (local head h, query row i):
/// s_j = bf16(bf16(bf16(q_i . k_j) / sqrt(128)) + bias), bias = bf16(rs_i[h] . proj[:, i - j]) for i - j < rel (else 0),
/// keys j <= i (and i - j < window when window > 0); softmax over the keys and the sink logit (f32), p = bf16(p),
/// out = bf16(sum_j p_j v_j). q bf16 [rows][heads * 128], k / v bf16 [rows][kvh * 128] (head h reads kv head
/// h / gqa), rs bf16 [rows][heads * 16], proj bf16 [16][rel], sink bf16 [rows][heads].
/// grid = (heads, rows), block = 128, dynamic smem = 4 * (rows + rel + 128).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_ref(out: *mut u16, q: *const u16, k: *const u16, v: *const u16, rs: *const u16,
    proj: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let red: Shared<f32> = static_shared!(iat_red, f32, 128);
    let h = bid_x();
    let i = bid_y();
    let gqa = heads / kvh;
    let kh = h / gqa;
    let base: Shared<f32> = dyn_base();
    let sq = base;
    let sb = base.add(128);
    let sc = base.add(128 + rel);
    let tid = tid_x();
    sq.set(tid, bf(*q.add((i * heads * 128 + h * 128 + tid) as usize)));
    let mut e = tid;
    while e < rel {
        let mut b = 0.0f32;
        let mut cc = 0u32;
        while cc < 16 {
            b += bf(*rs.add((i * heads * 16 + h * 16 + cc) as usize)) * bf(*proj.add((cc * rel + e) as usize));
            cc += 1;
        }
        sb.set(e, rb(b));
        e += 128;
    }
    sync_threads();
    let j0 = if window > 0 && i + 1 > window { i + 1 - window } else { 0 };
    let nk = i + 1 - j0;
    let w = warp_id();
    let l = lane();
    let mut jj = w;
    while jj < nk {
        let j = j0 + jj;
        let kp = k.add((j * kvh * 128 + kh * 128) as usize);
        let mut d = 0.0f32;
        kcommon::unroll!(u in 4 => {
            let dd = l * 4 + u as u32;
            d += sq.at(dd) * bf(*kp.add(dd as usize));
        });
        let d = warp::sum(d);
        let mut s = rb(rb(d) * 0.088388347648318f32);
        let dist = i - j;
        if dist < rel {
            s = rb(s + sb.at(dist));
        }
        if l == 0 {
            sc.set(jj, s);
        }
        jj += 4;
    }
    sync_threads();
    let sk = bf(*sink.add((i * heads + h) as usize));
    let mut m = sk;
    jj = tid;
    while jj < nk {
        let s = sc.at(jj);
        if s > m {
            m = s;
        }
        jj += 128;
    }
    let m = warp::block_max(m, red);
    let mut z = 0.0f32;
    jj = tid;
    while jj < nk {
        z += ex(sc.at(jj) - m);
        jj += 128;
    }
    let z = warp::block_sum(z, red) + ex(sk - m);
    jj = tid;
    while jj < nk {
        sc.set(jj, rb(ex(sc.at(jj) - m) / z));
        jj += 128;
    }
    sync_threads();
    let mut o = 0.0f32;
    jj = 0;
    while jj < nk {
        o += sc.at(jj) * bf(*v.add(((j0 + jj) * kvh * 128 + kh * 128 + tid) as usize));
        jj += 1;
    }
    *out.add((i * heads * 128 + h * 128 + tid) as usize) = tb(o);
}

/// out[r][c] = bf16(o[r][c] * sigmoid(g[r * ldg + c])), c < width; o / out rows `width` apart.
/// grid = ceil(rows * width / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_gate_mul(out: *mut u16, o: *const u16, g: *const u16, ldg: u32, width: u32, n: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let i = bid_x() * bdim_x() + tid_x();
    if i < n {
        let gv = bf(*g.add(((i / width) * ldg + i % width) as usize));
        *out.add(i as usize) = tb(bf(*o.add(i as usize)) * sigm(gv));
    }
}

/// Router picks of one row a warp: s = sigmoid(logit), the `topk` largest s + bias (ties: the lower index),
/// weights s / (sum + 1e-20) * scale; written sorted by expert index. topk <= 32. grid = ceil(rows / 8), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_router_pick(ids: *mut i32, wts: *mut f32, logits: *const f32, bias: *const f32,
    experts: u32, topk: u32, scale: f32, rows: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let r = bid_x() * 8 + warp_id();
    if r >= rows {
        return;
    }
    let l = lane();
    let lg = logits.add(r as usize * experts as usize);
    let mut picks = [0u32; 32];
    let mut sum = 0.0f32;
    let mut p = 0u32;
    while p < topk {
        // best (value, index) among experts not picked yet
        let mut bv = f32::NEG_INFINITY;
        let mut bi = u32::MAX;
        let mut e = l;
        while e < experts {
            let mut taken = false;
            let mut q = 0u32;
            while q < p {
                if picks[q as usize] == e {
                    taken = true;
                }
                q += 1;
            }
            if !taken {
                let v = sigm(*lg.add(e as usize)) + *bias.add(e as usize);
                if v > bv || (v == bv && e < bi) {
                    bv = v;
                    bi = e;
                }
            }
            e += 32;
        }
        let mut o = 16u32;
        while o > 0 {
            let ov = warp::shfl_xor(bv, o);
            let oi = warp::shfl_xor_u32(bi, o);
            if ov > bv || (ov == bv && oi < bi) {
                bv = ov;
                bi = oi;
            }
            o >>= 1;
        }
        picks[p as usize] = bi;
        sum += sigm(*lg.add(bi as usize));
        p += 1;
    }
    if l == 0 {
        // insertion sort by expert index
        let mut a = 1u32;
        while a < topk {
            let x = picks[a as usize];
            let mut b = a;
            while b > 0 && picks[(b - 1) as usize] > x {
                picks[b as usize] = picks[(b - 1) as usize];
                b -= 1;
            }
            picks[b as usize] = x;
            a += 1;
        }
        let mut q = 0u32;
        while q < topk {
            let e = picks[q as usize];
            *ids.add((r * topk + q) as usize) = e as i32;
            *wts.add((r * topk + q) as usize) = sigm(*lg.add(e as usize)) / (sum + 1e-20) * scale;
            q += 1;
        }
    }
}

/// out[i] = bf16(x[i]). grid = ceil(n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_to_bf16(out: *mut u16, x: *const f32, n: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let i = bid_x() * bdim_x() + tid_x();
    if i < n {
        *out.add(i as usize) = tb(*x.add(i as usize));
    }
}

/// Reference MoE, gather: out[i] = x[tok[i] * ldx], rows of `dim` bf16. grid = count, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_gather(out: *mut u16, x: *const u16, ldx: u32, tok: *const i32, dim: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let i = bid_x() as usize;
    let src = *tok.add(i) as usize;
    let mut c = tid_x();
    while c < dim {
        *out.add(i * dim as usize + c as usize) = *x.add(src * ldx as usize + c as usize);
        c += 256;
    }
}

/// Reference MoE, the Inkling SwiGLU: out = bf16(gcap tanh(g / gcap) * sigmoid(g) * ucap tanh(u / ucap)), g / u bf16 [n].
/// grid = ceil(n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_act(out: *mut u16, g: *const u16, u: *const u16, n: u32, gcap: f32, ucap: f32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let i = bid_x() * bdim_x() + tid_x();
    if i < n {
        let gv = bf(*g.add(i as usize));
        let uv = bf(*u.add(i as usize));
        *out.add(i as usize) = tb(th(gv / gcap) * gcap * sigm(gv) * (th(uv / ucap) * ucap));
    }
}

/// Reference MoE, weighted add: out[tok[i]][c] += f32(y[i][c]) * w[i] (one expert a launch: its rows are distinct, so
/// the sum over experts runs in launch order). grid = count, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_scatter_add(out: *mut f32, y: *const u16, tok: *const i32, w: *const f32, dim: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let i = bid_x() as usize;
    let r = *tok.add(i) as usize;
    let wv = *w.add(i);
    let mut c = tid_x();
    while c < dim {
        let o = out.add(r * dim as usize + c as usize);
        *o += bf(*y.add(i * dim as usize + c as usize)) * wv;
        c += 256;
    }
}

/// Attention of `rows` query rows at positions pos0 + i over a K / V cache (bf16, slot stride kvh * 128; key at
/// position j in slot j % ring), the reference arithmetic of `inks_attn_ref` (s_j = bf16(bf16(bf16(q . k) / sqrt 128)
/// + bias), softmax over the keys and the sink in f32, p = bf16(p), out = bf16(sum p v)), streamed in three passes
/// over the keys (max, sum, output) so any context length works and each query row's result does not depend on how
/// the rows are chunked. Keys j in [max(0, pos - window + 1), pos] (window 0: from 0). q bf16 [rows][heads * 128],
/// rs bf16 [rows][heads * 16], proj bf16 [16][rel], sink bf16 [rows][heads].
/// grid = (heads, rows), block = 128, dynamic smem = 4 * (rel + 128 + 4 * 128).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_cache(out: *mut u16, q: *const u16, kc: *const u16, vc: *const u16, rs: *const u16,
    proj: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32, pos0: u32, ring: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let red: Shared<f32> = static_shared!(iac_red, f32, 128);
    let h = bid_x();
    let i = bid_y();
    let pos = pos0 + i;
    let kh = h / (heads / kvh);
    let base: Shared<f32> = dyn_base();
    let sq = base;
    let sb = base.add(128);
    let so = base.add(128 + rel);
    let tid = tid_x();
    let (w, l) = (warp_id(), lane());
    sq.set(tid, bf(*q.add((i * heads * 128 + h * 128 + tid) as usize)));
    let mut e = tid;
    while e < rel {
        let mut b = 0.0f32;
        let mut cc = 0u32;
        while cc < 16 {
            b += bf(*rs.add((i * heads * 16 + h * 16 + cc) as usize)) * bf(*proj.add((cc * rel + e) as usize));
            cc += 1;
        }
        sb.set(e, rb(b));
        e += 128;
    }
    sync_threads();
    let j0 = if window > 0 && pos + 1 > window { pos + 1 - window } else { 0 };
    let kstride = kvh * 128;
    let score = |j: u32| -> f32 {
        let kp = kc.add(((j % ring) * kstride + kh * 128) as usize);
        let mut d = 0.0f32;
        kcommon::unroll!(u in 4 => {
            let dd = l * 4 + u as u32;
            d += sq.at(dd) * bf(*kp.add(dd as usize));
        });
        let d = warp::sum(d);
        let mut s = rb(rb(d) * 0.088388347648318f32);
        let dist = pos - j;
        if dist < rel {
            s = rb(s + sb.at(dist));
        }
        s
    };
    let sk = bf(*sink.add((i * heads + h) as usize));
    // pass 1: max
    let mut m = sk;
    let mut j = j0 + w;
    while j <= pos {
        let s = score(j);
        if s > m {
            m = s;
        }
        j += 4;
    }
    let m = warp::block_max(m, red);
    // pass 2: sum
    let mut z = 0.0f32;
    j = j0 + w;
    while j <= pos {
        z += ex(score(j) - m);
        j += 4;
    }
    let z = warp::block_sum(if l == 0 { z } else { 0.0 }, red) + ex(sk - m);
    // pass 3: output, each warp over its keys, then the four warps in order
    let mut o = [0.0f32; 4];
    j = j0 + w;
    while j <= pos {
        let p = rb(ex(score(j) - m) / z);
        let vp = vc.add(((j % ring) * kstride + kh * 128 + l * 4) as usize);
        kcommon::unroll!(u in 4 => {
            o[u] += p * bf(*vp.add(u));
        });
        j += 4;
    }
    kcommon::unroll!(u in 4 => {
        so.set(w * 128 + l * 4 + u as u32, o[u]);
    });
    sync_threads();
    let mut acc = 0.0f32;
    let mut ww = 0u32;
    while ww < 4 {
        acc += so.at(ww * 128 + tid);
        ww += 1;
    }
    *out.add((i * heads * 128 + h * 128 + tid) as usize) = tb(acc);
}

/// Store rows of K or V (bf16 [rows][width]) into cache slots (pos0 + r) % ring (slot stride width).
/// grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_kv_store(cache: *mut u16, src: *const u16, width: u32, pos0: u32, ring: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let r = bid_x();
    let slot = (pos0 + r) % ring;
    let mut c = tid_x();
    while c < width {
        *cache.add((slot * width + c) as usize) = *src.add((r * width + c) as usize);
        c += 256;
    }
}

/// 6-bit K / V record of one (slot, kv head) (Mini's form, ink_kvq_pack): 4 groups of 32 channels, each rotated by
/// H32 / sqrt(32) (Sylvester order), scaled by its absmax (bf16, rounded up), codes c = floor((x / s + 1) 32) in
/// 0..63 (value (2 c - 63) / 64 s), 24 bytes of codes a group (code k at bit 6 k) then the 4 bf16 scales at byte 96.
/// Records are [slot >> 6][kvh][slot & 63][104] (rings a multiple of 64 slots).
pub const KV6_REC: u32 = 104;

#[inline(always)]
unsafe fn kv6_rec(base: *const u8, slot: u32, kvh: u32, h: u32) -> *const u8 {
    base.add(((((slot >> 6) * kvh + h) * 64 + (slot & 63)) * KV6_REC) as usize)
}

/// Quantise rows of K or V (bf16 [rows][kvh * 128]) into 6-bit records at slots (pos0 + r) % ring. One warp a
/// (row, kv head). grid = ceil(rows * kvh / 8), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_kv_store6(packed: *mut u8, src: *const u16, kvh: u32, pos0: u32, ring: u32, rows: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let w = bid_x() * 8 + warp_id();
    if w >= rows * kvh {
        return;
    }
    let (t, h, l) = (w / kvh, w % kvh, lane());
    let rec = kv6_rec(packed, (pos0 + t) % ring, kvh, h) as *mut u8;
    const R: f32 = 0.176_776_7;
    let mut i = 0u32;
    while i < 4 {
        let mut x = bf(*src.add((t * kvh * 128 + h * 128 + 32 * i + l) as usize));
        let mut m = 1;
        while m < 32 {
            let p = warp::shfl_xor(x, m);
            x = if l & m == 0 { x + p } else { p - x };
            m <<= 1;
        }
        x *= R;
        let am = warp::max(if x < 0.0 { -x } else { x });
        let mut sb = tb(am);
        if bf(sb) < am {
            sb += 1;
        }
        let sc = bf(sb);
        let mut c = 0i32;
        if sc > 0.0 {
            c = ((x / sc + 1.0) * 32.0) as i32;
            if c < 0 {
                c = 0;
            }
            if c > 63 {
                c = 63;
            }
        }
        let c0 = warp::shfl_idx_u32(c as u32, (l & 7) * 4);
        let c1 = warp::shfl_idx_u32(c as u32, (l & 7) * 4 + 1);
        let c2 = warp::shfl_idx_u32(c as u32, (l & 7) * 4 + 2);
        let c3 = warp::shfl_idx_u32(c as u32, (l & 7) * 4 + 3);
        if l < 8 {
            let v = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
            let o = rec.add((24 * i + 3 * l) as usize);
            *o = v as u8;
            *o.add(1) = (v >> 8) as u8;
            *o.add(2) = (v >> 16) as u8;
        }
        if l == 0 {
            *(rec.add((96 + 2 * i) as usize) as *mut u16) = sb;
        }
        i += 1;
    }
}

/// Lane l's 4 channels (4 l .. 4 l + 3) of a 6-bit record, dequantised (rotated basis) and rounded to bf16.
#[inline(always)]
unsafe fn kv6_lane(rec: *const u8, l: u32) -> [f32; 4] {
    let g = l / 8;
    let sc = bf(*(rec.add((96 + 2 * g) as usize) as *const u16)) * (1.0 / 64.0);
    // channels 4 (l % 8) .. +4 of group g: bits 24 (l % 8) .. +24 of the group's codes
    let b = rec.add((24 * g + 3 * (l % 8)) as usize);
    let v = (*b as u32) | ((*b.add(1) as u32) << 8) | ((*b.add(2) as u32) << 16);
    let mut o = [0.0f32; 4];
    kcommon::unroll!(u in 4 => {
        o[u] = rb((2 * ((v >> (6 * u as u32)) & 63) as i32 - 63) as f32 * sc);
    });
    o
}

/// `inks_attn_cache` over 6-bit K / V records (`inks_kv_store6`), Mini's 6-bit semantics (ink_attn_tc load_chunk_q):
/// q rotated by H32 / sqrt(32) per group and rounded to bf16, the dequantised rotated keys and values rounded to bf16
/// (so a tensor-core form computes the same products), the same bf16 rounding points of the scores, the p-weighted
/// sum rotated back in f32 and rounded to bf16 once. grid = (heads, rows), block = 128,
/// dynamic smem = 4 * (rel + 128 + 4 * 128).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_cache6(out: *mut u16, q: *const u16, kc: *const u8, vc: *const u8, rs: *const u16,
    proj: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32, pos0: u32, ring: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let red: Shared<f32> = static_shared!(iac6_red, f32, 128);
    let h = bid_x();
    let i = bid_y();
    let pos = pos0 + i;
    let kh = h / (heads / kvh);
    let base: Shared<f32> = dyn_base();
    let sq = base;
    let sb = base.add(128);
    let so = base.add(128 + rel);
    let tid = tid_x();
    let (w, l) = (warp_id(), lane());
    // q rotated: warp w holds group w (32 channels, one a lane)
    {
        let mut x = bf(*q.add((i * heads * 128 + h * 128 + tid) as usize));
        let mut m = 1;
        while m < 32 {
            let p = warp::shfl_xor(x, m);
            x = if l & m == 0 { x + p } else { p - x };
            m <<= 1;
        }
        sq.set(tid, rb(x * 0.176_776_7));
    }
    let mut e = tid;
    while e < rel {
        let mut b = 0.0f32;
        let mut cc = 0u32;
        while cc < 16 {
            b += bf(*rs.add((i * heads * 16 + h * 16 + cc) as usize)) * bf(*proj.add((cc * rel + e) as usize));
            cc += 1;
        }
        sb.set(e, rb(b));
        e += 128;
    }
    sync_threads();
    let j0 = if window > 0 && pos + 1 > window { pos + 1 - window } else { 0 };
    let score = |j: u32| -> f32 {
        let kv = kv6_lane(kv6_rec(kc, j % ring, kvh, kh), l);
        let mut d = 0.0f32;
        kcommon::unroll!(u in 4 => {
            d += sq.at(l * 4 + u as u32) * kv[u];
        });
        let d = warp::sum(d);
        let mut s = rb(rb(d) * 0.088388347648318f32);
        let dist = pos - j;
        if dist < rel {
            s = rb(s + sb.at(dist));
        }
        s
    };
    let sk = bf(*sink.add((i * heads + h) as usize));
    let mut m = sk;
    let mut j = j0 + w;
    while j <= pos {
        let s = score(j);
        if s > m {
            m = s;
        }
        j += 4;
    }
    let m = warp::block_max(m, red);
    let mut z = 0.0f32;
    j = j0 + w;
    while j <= pos {
        z += ex(score(j) - m);
        j += 4;
    }
    let z = warp::block_sum(if l == 0 { z } else { 0.0 }, red) + ex(sk - m);
    let mut o = [0.0f32; 4];
    j = j0 + w;
    while j <= pos {
        let p = rb(ex(score(j) - m) / z);
        let vv = kv6_lane(kv6_rec(vc, j % ring, kvh, kh), l);
        kcommon::unroll!(u in 4 => {
            o[u] += p * vv[u];
        });
        j += 4;
    }
    kcommon::unroll!(u in 4 => {
        so.set(w * 128 + l * 4 + u as u32, o[u]);
    });
    sync_threads();
    let mut acc = 0.0f32;
    let mut ww = 0u32;
    while ww < 4 {
        acc += so.at(ww * 128 + tid);
        ww += 1;
    }
    // rotate back (H32 / sqrt(32) is its own inverse): warp w holds group w
    let mut x = acc;
    let mut mm = 1;
    while mm < 32 {
        let p = warp::shfl_xor(x, mm);
        x = if l & mm == 0 { x + p } else { p - x };
        mm <<= 1;
    }
    *out.add((i * heads * 128 + h * 128 + tid) as usize) = tb(x * 0.176_776_7);
}
