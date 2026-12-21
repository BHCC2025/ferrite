//! Chunked gated delta rule for Qwen4 prompt rows on tensor cores (3xTF32 mma.sync), from k-fnext gdntc.rs
//! (itself from k-gdn) re-dimensioned: 16 q/k heads, 32 v heads, v head h reads q/k head h / 2 (HF
//! repeat_interleave). f32 conv rows [rows][2 * 16 * 128 + 32 * 128] (q at 0, k at 2048, v at 4096; post conv +
//! silu), alpha | beta rows of stride ldab (alpha at 0, beta at 32), a = -exp(A_log) and dt_bias f32 [32],
//! state [32][128 k][128 v] f32 (one slot, read and written), o [rows][32 * 128]. Chunks of 32 rows from the
//! launchs first row: a rows bits depend on its chunk grid, so launches must start at multiples of 32 rows
//! (fe-q4 cuts prompts at multiples of 64).
use kcommon::smem::{dyn_base, Shared};
use kcommon::*;

/// GDN reference bf16 points (trailing `fl` of q4f_gdn_conv_seg / q4f_gdn_rec(_seg) / q4f_gdn_chunk): conv out
/// r(silu(acc)); conv out r(silu(r(acc))); beta = r(sigmoid(b)) into the delta rule.
pub const GDN_BF_CONV: u32 = 1;
pub const GDN_BF_CONV_IN: u32 = 2;
pub const GDN_BF_BETA: u32 = 4;
const NKH: u32 = 16;
const NVH: u32 = 32;
const DK: u32 = 128;
const DV: u32 = 128;
/// Rows per chunk.
const C: u32 = 32;

#[inline(always)]
fn shfl_up(v: f32, d: u32) -> f32 {
    f32::from_bits(warp::shfl_up_u32(v.to_bits(), d))
}

const TQ: u32 = 36; // row stride of q^T / k^T ([dk][r])
const US: u32 = 136; // row stride of R / U ([r][dv])
const PS: u32 = 36; // row stride of A / P / T ([r][c])
const T_QT: u32 = 0;
const T_KT: u32 = T_QT + DK * TQ;
const T_R: u32 = T_KT + DK * TQ;
const T_U: u32 = T_R + C * US;
const T_A: u32 = T_U + C * US;
const T_P: u32 = T_A + C * PS;
const T_T: u32 = T_P + C * PS;
const T_B: u32 = T_T + C * PS;
const T_L: u32 = T_B + C;
const T_G: u32 = T_L + C; // gamma_r, [C] = gamma of the last row
const T_W: u32 = T_G + C + 4;
const T_FLOATS: u32 = T_W + C;
/// Dynamic shared memory of `fe_gdn_chunk_tc` in bytes.
pub const GDN_TC_SMEM: u32 = T_FLOATS * 4;

#[inline(always)]
fn tf32(x: f32) -> u32 {
    let r: u32;
    unsafe { core::arch::asm!("cvt.rna.tf32.f32 {r}, {x};", r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack)) }
    r
}

/// D += A . B, m16n8k8, TF32 inputs, f32 accumulate.
#[inline(always)]
fn mma_tf32(d: &mut [f32; 4], a: [u32; 4], b: [u32; 2]) {
    unsafe {
        core::arch::asm!("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 \
              {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d[0], d1 = inout(reg32) d[1], d2 = inout(reg32) d[2], d3 = inout(reg32) d[3],
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack));
    }
}

/// x = hi + lo as two TF32 operands (3xTF32: hi.hi + hi.lo + lo.hi recovers ~fp32 products). hi is x with the
/// 13 low mantissa bits cleared (one LOP3), lo = x - hi is exact in f32 and the mma reads its top 10 bits.
#[inline(always)]
fn split(x: f32) -> (u32, u32) {
    let hi = x.to_bits() & 0xffff_e000;
    (hi, (x - f32::from_bits(hi)).to_bits())
}

#[inline(always)]
unsafe fn gdn_tc<const X3: bool, const NKH: u32, const NVH: u32>(o: *mut f32, conv: *const f32, ab: *const f32, ldab: u32, ssm_a: *const f32,
    dt_bias: *const f32, state: *mut f32, rows: u32, fl: u32) {
    let conv_dim: u32 = 2 * NKH * 128 + NVH * 128;
    let k_off: u32 = NKH * DK;
    let v_off: u32 = 2 * NKH * DK;
    let h = bid_x();
    let t = tid_x();
    let l = lane();
    let w = warp_id();
    let g = l >> 2;
    let tq = l & 3;
    let slot = 0usize;
    let r0 = 0usize;
    let n = rows as usize;
    let sm: Shared<f32> = dyn_base();
    let kh = h / (NVH / NKH);
    let a_neg = *ssm_a.add(h as usize);
    let dtb = *dt_bias.add(h as usize);
    let d0 = w * 16;
    // value-column parts (grid y): block (h, part) runs steps 4 - 7 for the columns of its part only (the warps owning
    // them); steps 1 - 3 are per head and the same in every part, so a column's arithmetic is the same at any part count
    let parts = gdim_y();
    let act = parts <= 1 || d0 * parts / DV == bid_y();

    // st[nt]: S^T[d0 + g (+8)][8 nt + 2 tq (+1)] = S[dk][dv] (state layout [slot][h][dk][dv])
    let sp = state.add((slot * NVH as usize + h as usize) * (DK * DV) as usize);
    let sidx = |nt: u32, q: u32| -> usize {
        ((8 * nt + 2 * tq + (q & 1)) * DV + d0 + g + 8 * (q >> 1)) as usize
    };
    let mut st = [[0.0f32; 4]; 16];
    if act {
        kcommon::unroll!(nt in 16 => {
            kcommon::unroll!(q in 4 => {
                st[nt][q] = *sp.add(sidx(nt as u32, q as u32));
            });
        });
    }

    let mut c0 = 0usize;
    while c0 < n {
        let cl = if n - c0 < C as usize { (n - c0) as u32 } else { C };

        // ---- 1. q^T / k^T (l2-normalised as fe_gdn_rec2), v -> R, beta, ln g -----------------------------
        // all global loads first (rows past the chunk read the last valid row and are zeroed afterwards), so
        // their latencies overlap
        let last = r0 + c0 + cl as usize - 1;
        let mut qraw = [[0f32; 4]; 4];
        let mut kraw = [[0f32; 4]; 4];
        let mut abraw = [(0f32, 0f32); 4];
        kcommon::unroll!(rr in 4 => {
            let r = w * 4 + rr as u32;
            let row = if r < cl { r0 + c0 + r as usize } else { last };
            let crow = conv.add(row * conv_dim as usize);
            kcommon::unroll!(m in 4 => {
                qraw[rr][m] = *crow.add((kh * DK + m as u32 * 32 + l) as usize);
                kraw[rr][m] = *crow.add((k_off + kh * DK + m as u32 * 32 + l) as usize);
            });
            abraw[rr] = (*ab.add(row * ldab as usize + (NVH + h) as usize), *ab.add(row * ldab as usize + h as usize));
        });
        let mut vraw = [[0u32; 4]; 4];
        kcommon::unroll!(m in 4 => {
            let idx = t + m as u32 * 256; // 16-byte chunk: row idx / 32, columns (idx % 32) * 4 ..
            let r = idx >> 5;
            let row = if r < cl { r0 + c0 + r as usize } else { last };
            vraw[m] = ldg_nc_v4(conv.add(row * conv_dim as usize + (v_off + h * DV + (idx & 31) * 4) as usize) as *const u32);
        });
        kcommon::unroll!(rr in 4 => {
            let r = w * 4 + rr as u32;
            let valid = r < cl;
            let mut qv = [0.0f32; 4];
            let mut kv = [0.0f32; 4];
            kcommon::unroll!(m in 4 => {
                qv[m] = if valid { qraw[rr][m] } else { 0.0 };
                kv[m] = if valid { kraw[rr][m] } else { 0.0 };
            });
            let mut tqs = 0.0f32;
            let mut tks = 0.0f32;
            kcommon::unroll!(m in 4 => {
                tqs += warp::sum(qv[m] * qv[m]);
                tks += warp::sum(kv[m] * kv[m]);
            });
            let iq = math::rsqrt(tqs + 1e-6);
            let ik = math::rsqrt(tks + 1e-6);
            kcommon::unroll!(m in 4 => {
                let e = m as u32 * 32 + l;
                sm.set(T_QT + e * TQ + r, if valid { qv[m] * iq * 0.088388347648318440550f32 } else { 0.0 });
                sm.set(T_KT + e * TQ + r, if valid { kv[m] * ik } else { 0.0 });
            });
            if l == 0 {
                let (beta, lng) = if valid {
                    let (bb, aa) = abraw[rr];
                    let b0 = math::sigmoid(bb);
                    (if fl & GDN_BF_BETA != 0 { bf16::round(b0) } else { b0 }, a_neg * math::softplus(aa + dtb))
                } else {
                    (0.0, 0.0)
                };
                sm.set(T_B + r, beta);
                sm.set(T_L + r, lng);
            }
        });
        kcommon::unroll!(m in 4 => {
            let idx = t + m as u32 * 256;
            let r = idx >> 5;
            let dst = T_R + r * US + (idx & 31) * 4;
            kcommon::unroll!(x in 4 => {
                sm.set(dst + x as u32, if r < cl { f32::from_bits(vraw[m][x]) } else { 0.0 });
            });
        });
        sync_threads();

        // ---- 2. L_r, gamma_r, exp(L_last - L_s) ----------------------------------------------------------------
        if w == 0 {
            let mut v = sm.at(T_L + l);
            kcommon::unroll!(d in [1, 2, 4, 8, 16] => {
                let y = shfl_up(v, d as u32);
                if l >= d as u32 {
                    v += y;
                }
            });
            sm.set(T_L + l, v);
            sm.set(T_G + l, math::exp(v));
            let last = warp::shfl_idx(v, cl - 1);
            sm.set(T_W + l, if l < cl { math::exp(last - v) } else { 0.0 });
            if l == 0 {
                sm.set(T_G + C, math::exp(last));
            }
        }
        sync_threads();

        // ---- 3. Gram matrices (SIMT): warp w rows 4w..4w+4, lane = column -----------------------------------------
        {
            let rb = 4 * w;
            let mut gk = [0.0f32; 4];
            let mut gq = [0.0f32; 4];
            let mut e = 0;
            while e < DK {
                kcommon::unroll!(u in 2 => {
                    let ee = e + u as u32;
                    let y = sm.at(T_KT + ee * TQ + l);
                    let k4: [f32; 4] = sm.add(T_KT + ee * TQ + rb).cast::<[f32; 4]>().ld();
                    let q4: [f32; 4] = sm.add(T_QT + ee * TQ + rb).cast::<[f32; 4]>().ld();
                    kcommon::unroll!(i in 4 => {
                        gk[i] = math::fma(k4[i], y, gk[i]);
                        gq[i] = math::fma(q4[i], y, gq[i]);
                    });
                });
                e += 2;
            }
            kcommon::unroll!(i in 4 => {
                let r = rb + i as u32;
                let c = l;
                let ok = r < cl;
                let dec = math::exp(sm.at(T_L + r) - sm.at(T_L + c));
                sm.set(T_A + r * PS + c, if ok && c < r { sm.at(T_B + r) * dec * gk[i] } else { 0.0 });
                sm.set(T_P + r * PS + c, if ok && c <= r { dec * gq[i] } else { 0.0 });
            });
        }
        sync_threads();

        // ---- 3b. T = (I + A)^-1 in warp 0 (lane = column), overlapping the other warps' step 4 ------------------
        if w == 0 {
            let c = l;
            let mut r = 0;
            while r < C {
                let ar = sm.add(T_A + r * PS);
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut s2 = 0;
                while s2 + 1 < r {
                    acc0 = math::fma(ar.at(s2), sm.at(T_T + s2 * PS + c), acc0);
                    acc1 = math::fma(ar.at(s2 + 1), sm.at(T_T + (s2 + 1) * PS + c), acc1);
                    s2 += 2;
                }
                if s2 < r {
                    acc0 = math::fma(ar.at(s2), sm.at(T_T + s2 * PS + c), acc0);
                }
                sm.set(T_T + r * PS + c, if r == c { 1.0 } else { 0.0 } - (acc0 + acc1));
                r += 1;
            }
        }

        let mut x2 = [[0.0f32; 4]; 4];
        if act {
            // ---- 4. X1^T = S0^T K^T, X2^T = S0^T Q^T (TF32 mma; A = state fragments, k slots permuted) -----------
            let mut x1 = [[0.0f32; 4]; 4];
            kcommon::unroll!(ks in 16 => {
                let (h0, l0) = split(st[ks][0]);
                let (h1, l1) = split(st[ks][1]);
                let (h2, l2) = split(st[ks][2]);
                let (h3, l3) = split(st[ks][3]);
                let a = [h0, h2, h1, h3];
                let alo = [l0, l2, l1, l3];
                let kr = 8 * ks as u32 + 2 * tq;
                kcommon::unroll!(rt in 4 => {
                    let cc = 8 * rt as u32 + g;
                    let (k0h, k0l) = split(sm.at(T_KT + kr * TQ + cc));
                    let (k1h, k1l) = split(sm.at(T_KT + (kr + 1) * TQ + cc));
                    let (q0h, q0l) = split(sm.at(T_QT + kr * TQ + cc));
                    let (q1h, q1l) = split(sm.at(T_QT + (kr + 1) * TQ + cc));
                    if X3 {
                        mma_tf32(&mut x1[rt], alo, [k0h, k1h]);
                        mma_tf32(&mut x1[rt], a, [k0l, k1l]);
                        mma_tf32(&mut x2[rt], alo, [q0h, q1h]);
                        mma_tf32(&mut x2[rt], a, [q0l, q1l]);
                    }
                    mma_tf32(&mut x1[rt], a, [k0h, k1h]);
                    mma_tf32(&mut x2[rt], a, [q0h, q1h]);
                });
            });
            // R = beta (v - gamma X1) in place over v; O starts as gamma X2
            kcommon::unroll!(rt in 4 => {
                kcommon::unroll!(q in 4 => {
                    let r = 8 * rt as u32 + 2 * tq + (q as u32 & 1);
                    let dv = d0 + g + 8 * (q as u32 >> 1);
                    let vi = T_R + r * US + dv;
                    let gm = sm.at(T_G + r);
                    sm.set(vi, sm.at(T_B + r) * (sm.at(vi) - gm * x1[rt][q]));
                    x2[rt][q] *= gm;
                });
            });
        }
        sync_threads();

        if act {
            // ---- 5. U = T R for this warp's columns (SIMT) ------------------------------------------------------
            {
                let dv = d0 + (l & 15);
                kcommon::unroll!(i in 16 => {
                    let r = (l >> 4) + 2 * i as u32;
                    let tr = sm.add(T_T + r * PS);
                    let mut a0 = 0.0f32;
                    let mut a1 = 0.0f32;
                    let mut c = 0;
                    while c + 1 <= r {
                        a0 = math::fma(tr.at(c), sm.at(T_R + c * US + dv), a0);
                        a1 = math::fma(tr.at(c + 1), sm.at(T_R + (c + 1) * US + dv), a1);
                        c += 2;
                    }
                    if c <= r {
                        a0 = math::fma(tr.at(c), sm.at(T_R + c * US + dv), a0);
                    }
                    sm.set(T_U + r * US + dv, a0 + a1);
                });
            }
            sync_warp();

            // ---- 6. O^T += U^T P^T (TF32 mma), store o ------------------------------------------------------------
            kcommon::unroll!(kk in 4 => {
                let k0 = 8 * kk as u32;
                let ua = T_U + (k0 + tq) * US + d0 + g;
                let ub = T_U + (k0 + tq + 4) * US + d0 + g;
                let (u0h, u0l) = split(sm.at(ua));
                let (u1h, u1l) = split(sm.at(ua + 8));
                let (u2h, u2l) = split(sm.at(ub));
                let (u3h, u3l) = split(sm.at(ub + 8));
                let a = [u0h, u1h, u2h, u3h];
                let alo = [u0l, u1l, u2l, u3l];
                kcommon::unroll!(rt in 4 => {
                    let pr = T_P + (8 * rt as u32 + g) * PS + k0 + tq;
                    let (p0h, p0l) = split(sm.at(pr));
                    let (p1h, p1l) = split(sm.at(pr + 4));
                    if X3 {
                        mma_tf32(&mut x2[rt], alo, [p0h, p1h]);
                        mma_tf32(&mut x2[rt], a, [p0l, p1l]);
                    }
                    mma_tf32(&mut x2[rt], a, [p0h, p1h]);
                });
            });
            kcommon::unroll!(rt in 4 => {
                kcommon::unroll!(q in 4 => {
                    let r = 8 * rt as u32 + 2 * tq + (q as u32 & 1);
                    let dv = d0 + g + 8 * (q as u32 >> 1);
                    if r < cl {
                        *o.add((r0 + c0 + r as usize) * (NVH * DV) as usize + (h * DV + dv) as usize) = x2[rt][q];
                    }
                });
            });

            // ---- 7. S^T = gamma_last S^T + (w (.) U)^T K (TF32 mma) ------------------------------------------------
            let gl = sm.at(T_G + C);
            kcommon::unroll!(nt in 16 => {
                kcommon::unroll!(q in 4 => {
                    st[nt][q] *= gl;
                });
            });
            kcommon::unroll!(kk in 4 => {
                let k0 = 8 * kk as u32;
                let (w0, w1) = (sm.at(T_W + k0 + tq), sm.at(T_W + k0 + tq + 4));
                let ua = T_U + (k0 + tq) * US + d0 + g;
                let ub = T_U + (k0 + tq + 4) * US + d0 + g;
                let (u0h, u0l) = split(w0 * sm.at(ua));
                let (u1h, u1l) = split(w0 * sm.at(ua + 8));
                let (u2h, u2l) = split(w1 * sm.at(ub));
                let (u3h, u3l) = split(w1 * sm.at(ub + 8));
                let a = [u0h, u1h, u2h, u3h];
                let alo = [u0l, u1l, u2l, u3l];
                kcommon::unroll!(nt in 16 => {
                    let kb = T_KT + (8 * nt as u32 + g) * TQ + k0 + tq;
                    let (b0h, b0l) = split(sm.at(kb));
                    let (b1h, b1l) = split(sm.at(kb + 4));
                    if X3 {
                        mma_tf32(&mut st[nt], alo, [b0h, b1h]);
                        mma_tf32(&mut st[nt], a, [b0l, b1l]);
                    }
                    mma_tf32(&mut st[nt], a, [b0h, b1h]);
                });
            });
        }
        sync_threads();
        c0 += C as usize;
    }
    if act {
        kcommon::unroll!(nt in 16 => {
            kcommon::unroll!(q in 4 => {
                *sp.add(sidx(nt as u32, q as u32)) = st[nt][q];
            });
        });
    }
}


/// grid = 32 (v heads), block = 256, smem = GDN_TC_SMEM (dynamic). 3xTF32 products (fp32-accurate).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_chunk(o: *mut f32, conv: *const f32, ab: *const f32, ldab: u32,
    ssm_a: *const f32, dt_bias: *const f32, state: *mut f32, rows: u32, fl: u32) {
    gdn_tc::<true, NKH, NVH>(o, conv, ab, ldab, ssm_a, dt_bias, state, rows, fl);
}

/// q4f_gdn_chunk of a Q4_TP rank slice: 8 / 6 / 5 key heads (16 / 12 / 10 value heads, grid = (value heads, parts),
/// parts 1 / 2 / 4 / 8 of the 128 value columns: the same bits at any part count).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_chunk_k8(o: *mut f32, conv: *const f32, ab: *const f32, ldab: u32,
    ssm_a: *const f32, dt_bias: *const f32, state: *mut f32, rows: u32, fl: u32) {
    gdn_tc::<true, 8, 16>(o, conv, ab, ldab, ssm_a, dt_bias, state, rows, fl);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_chunk_k6(o: *mut f32, conv: *const f32, ab: *const f32, ldab: u32,
    ssm_a: *const f32, dt_bias: *const f32, state: *mut f32, rows: u32, fl: u32) {
    gdn_tc::<true, 6, 12>(o, conv, ab, ldab, ssm_a, dt_bias, state, rows, fl);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_chunk_k5(o: *mut f32, conv: *const f32, ab: *const f32, ldab: u32,
    ssm_a: *const f32, dt_bias: *const f32, state: *mut f32, rows: u32, fl: u32) {
    gdn_tc::<true, 5, 10>(o, conv, ab, ldab, ssm_a, dt_bias, state, rows, fl);
}

/// Decode / verify rows (in order) of fe-q4's q4_gdn_rec with the same arithmetic, bit for bit, over 4x the blocks:
/// grid = (nvh, 4), block 128. Warp w owns key rows 32 w .. 32 w + 31 (q4_gdn_rec's part), lane l value column
/// j = 32 blockIdx.y + l, so state loads are 128-byte rows. Partial sums combine as (p0 + p1) + (p2 + p3), the
/// shfl_xor 1 / 2 result of q4_gdn_rec. Same arguments as q4_gdn_rec.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_rec(o: *mut f32, conv: *const f32, ab: *const f32, ldab: u32, dt_bias: *const f32,
    ssm_a: *const f32, state: *mut f32, rows: u32, nkh: u32, nvh: u32, eps: f32, ro: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let qs: Shared<f32> = kcommon::static_shared!(q4f_gr_q, f32, 128 * 4);
    let ks: Shared<f32> = kcommon::static_shared!(q4f_gr_k, f32, 128 * 4);
    let red: Shared<f32> = kcommon::static_shared!(q4f_gr_red, f32, 2 * 4);
    let pa: Shared<f32> = kcommon::static_shared!(q4f_gr_pa, f32, 128 * 4);
    let pb: Shared<f32> = kcommon::static_shared!(q4f_gr_pb, f32, 128 * 4);
    let h = bid_x();
    let t = tid_x();
    let w = warp_id();
    let l = lane();
    let j = bid_y() * 32 + l;
    let kh = h / (nvh / nkh);
    let ch = 2 * nkh * 128 + nvh * 128;
    let sp = state.add((h * 128 * 128) as usize);
    let mut s = [0.0f32; 32];
    kcommon::unroll!(ii in 32 => { s[ii] = *sp.add(((w * 32 + ii as u32) * 128 + j) as usize); });
    let dtb = *dt_bias.add(h as usize);
    let sa = *ssm_a.add(h as usize);
    let mut r = 0;
    while r < rows {
        let cr = conv.add((r * ch) as usize);
        qs.set(t, *cr.add((kh * 128 + t) as usize));
        ks.set(t, *cr.add((nkh * 128 + kh * 128 + t) as usize));
        sync_threads();
        if w < 2 {
            let buf = if w == 0 { qs } else { ks };
            let mut ss = 0.0f32;
            kcommon::unroll!(e in 4 => { let v = buf.at(l * 4 + e as u32); ss += v * v; });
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
        let beta = 1.0 / (1.0 + math::exp(-*abr.add((nvh + h) as usize)));
        let beta = if fl & GDN_BF_BETA != 0 { bf16::round(beta) } else { beta };
        let decay = math::exp(g);
        let vj = *cr.add((2 * nkh * 128 + h * 128 + j) as usize);
        let mut sk = 0.0f32;
        kcommon::unroll!(ii in 32 => {
            s[ii] *= decay;
            sk += s[ii] * ks.at(w * 32 + ii as u32) * kn;
        });
        pa.set(w * 32 + l, sk);
        sync_threads();
        let sk = (pa.at(l) + pa.at(32 + l)) + (pa.at(64 + l) + pa.at(96 + l));
        let delta = (vj - sk) * beta;
        let mut oq = 0.0f32;
        kcommon::unroll!(ii in 32 => {
            s[ii] += ks.at(w * 32 + ii as u32) * kn * delta;
            oq += s[ii] * qs.at(w * 32 + ii as u32) * qn;
        });
        pb.set(w * 32 + l, oq);
        sync_threads();
        if w == 0 && !o.is_null() {
            let oq = (pb.at(l) + pb.at(32 + l)) + (pb.at(64 + l) + pb.at(96 + l));
            *o.add(((r * nvh + h) * 128 + j) as usize) = oq;
        }
        r += 1;
    }
    if ro == 0 {
        kcommon::unroll!(ii in 32 => { *sp.add(((w * 32 + ii as u32) * 128 + j) as usize) = s[ii]; });
    }
}

/// One decode segment packed in a u32: r0 bits 0..10, n bits 10..20, slot bits 20..28, ro bit 31.
#[inline(always)]
fn seg_unpack(p: u32) -> (u32, u32, u32, u32) {
    (p & 0x3ff, (p >> 10) & 0x3ff, (p >> 20) & 0xff, p >> 31)
}

#[inline(always)]
fn seg_pick(z: u32, s: [u32; 8]) -> u32 {
    let mut v = s[0];
    kcommon::unroll!(i in 8 => {
        if z == i as u32 {
            v = s[i];
        }
    });
    v
}

/// fe-q4's q4_gdn_conv for up to 8 segments (slots) in one launch: grid = (ceil(C / 256), nseg), block 256. Segment
/// z: out rows r0.. (stride C), x = gp + r0 ldx, state + slot sn; same arithmetic as q4_gdn_conv (same bits).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_conv_seg(out: *mut f32, x: *const f32, ldx: u32, w: *const f32, state: *mut f32,
    sn: u32, ch: u32, s0: u32, s1: u32, s2: u32, s3: u32, s4: u32, s5: u32, s6: u32, s7: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    gdn_conv_seg_body(out, x, ldx, w, state, sn, ch, seg_pick(bid_y(), [s0, s1, s2, s3, s4, s5, s6, s7]), fl, bid_x());
}

/// The commit replay's conv of every GDN layer in one launch (q4f_gdn_conv_seg's per-thread arithmetic, same bits):
/// grid = (ceil(C / 256), nl nseg), block 256; grid.y = layer nseg + segment. tab: per layer 8 addresses (u64): x (vgp),
/// conv weights, conv state, conv out, ab (vgp + conv | z columns), dt bias, ssm a, ssm state.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_conv_lay(tab: *const u64, ldx: u32, sn: u32, ch: u32, nseg: u32, s0: u32, s1: u32,
    s2: u32, s3: u32, s4: u32, s5: u32, s6: u32, s7: u32, fl: u32) {
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let (l, z) = (bid_y() / nseg, bid_y() % nseg);
    let e = tab.add(l as usize * 8);
    gdn_conv_seg_body(*e.add(3) as *mut f32, *e as *const f32, ldx, *e.add(1) as *const f32, *e.add(2) as *mut f32, sn, ch,
        seg_pick(z, [s0, s1, s2, s3, s4, s5, s6, s7]), fl, bid_x());
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_conv_seg_body(out: *mut f32, x: *const f32, ldx: u32, w: *const f32, state: *mut f32, sn: u32, ch: u32, seg: u32,
    fl: u32, bx: u32) {
    let (r0, rows, slot, ro) = seg_unpack(seg);
    let c = bx * 256 + tid_x();
    if c >= ch {
        return;
    }
    let out = out.add((r0 * ch) as usize);
    let x = x.add((r0 * ldx) as usize);
    let state = state.add((slot * sn) as usize);
    let (w0, w1, w2, w3) = (*w.add(c as usize * 4), *w.add(c as usize * 4 + 1), *w.add(c as usize * 4 + 2), *w.add(c as usize * 4 + 3));
    let mut a0 = *state.add(c as usize);
    let mut a1 = *state.add((ch + c) as usize);
    let mut a2 = *state.add((2 * ch + c) as usize);
    let mut t = 0;
    while t < rows {
        let xv = *x.add((t * ldx + c) as usize);
        let y = w0 * a0 + w1 * a1 + w2 * a2 + w3 * xv;
        let y = if fl & GDN_BF_CONV_IN != 0 { bf16::round(y) } else { y };
        let sv = y / (1.0 + math::exp(-y));
        *out.add((t * ch + c) as usize) = if fl & (GDN_BF_CONV | GDN_BF_CONV_IN) != 0 { bf16::round(sv) } else { sv };
        a0 = a1;
        a1 = a2;
        a2 = xv;
        t += 1;
    }
    if ro == 0 {
        *state.add(c as usize) = a0;
        *state.add((ch + c) as usize) = a1;
        *state.add((2 * ch + c) as usize) = a2;
    }
}

/// fe-q4's q4_gdn_rec (block 128 form: value columns over grid.y) for up to 8 segments in one launch: grid = (nvh, 4,
/// nseg), block 128. Segment z: rows r0.. of o / conv / ab, state + slot sn; per thread the arithmetic of q4_gdn_rec
/// (same bits), so the slots run side by side instead of one launch each.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_rec_seg(o: *mut f32, conv: *const f32, ab: *const f32, ldab: u32, dt_bias: *const f32,
    ssm_a: *const f32, state: *mut f32, sn: u32, nkh: u32, nvh: u32, eps: f32, s0: u32, s1: u32, s2: u32, s3: u32, s4: u32,
    s5: u32, s6: u32, s7: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let qs: Shared<f32> = kcommon::static_shared!(q4f_grs_q, f32, 128 * 4);
    let ks: Shared<f32> = kcommon::static_shared!(q4f_grs_k, f32, 128 * 4);
    let red: Shared<f32> = kcommon::static_shared!(q4f_grs_red, f32, 16 * 4);
    gdn_rec_seg_body(qs, ks, red, o, conv, ab, ldab, dt_bias, ssm_a, state, sn, nkh, nvh, eps,
        seg_pick(bid_z(), [s0, s1, s2, s3, s4, s5, s6, s7]), fl, bid_x(), bid_y());
}

/// The commit replay's recurrence of every GDN layer in one launch (q4f_gdn_rec_seg's per-thread arithmetic, same
/// bits, no output rows): grid = (nvh, 4, nl nseg), block 128; grid.z = layer nseg + segment; tab as q4f_gdn_conv_lay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_rec_lay(tab: *const u64, ldab: u32, sn: u32, nkh: u32, nvh: u32, eps: f32, nseg: u32,
    s0: u32, s1: u32, s2: u32, s3: u32, s4: u32, s5: u32, s6: u32, s7: u32, fl: u32) {
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let qs: Shared<f32> = kcommon::static_shared!(q4f_grl_q, f32, 128 * 4);
    let ks: Shared<f32> = kcommon::static_shared!(q4f_grl_k, f32, 128 * 4);
    let red: Shared<f32> = kcommon::static_shared!(q4f_grl_red, f32, 16 * 4);
    let (l, z) = (bid_z() / nseg, bid_z() % nseg);
    let e = tab.add(l as usize * 8);
    gdn_rec_seg_body(qs, ks, red, core::ptr::null_mut(), *e.add(3) as *const f32, *e.add(4) as *const f32, ldab,
        *e.add(5) as *const f32, *e.add(6) as *const f32, *e.add(7) as *mut f32, sn, nkh, nvh, eps,
        seg_pick(z, [s0, s1, s2, s3, s4, s5, s6, s7]), fl, bid_x(), bid_y());
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_rec_seg_body(qs: Shared<f32>, ks: Shared<f32>, red: Shared<f32>, o: *mut f32, conv: *const f32, ab: *const f32,
    ldab: u32, dt_bias: *const f32, ssm_a: *const f32, state: *mut f32, sn: u32, nkh: u32, nvh: u32, eps: f32, seg: u32, fl: u32,
    h: u32, by: u32) {
    let (r0, rows, slot, ro) = seg_unpack(seg);
    let t = tid_x();
    let j = by * 32 + (t >> 2);
    let part = t & 3;
    let kh = h / (nvh / nkh);
    let ch = 2 * nkh * 128 + nvh * 128;
    let o = if o.is_null() { o } else { o.add((r0 * nvh * 128) as usize) };
    let conv = conv.add((r0 * ch) as usize);
    let ab = ab.add((r0 * ldab) as usize);
    let sp = state.add((slot * sn + h * 128 * 128) as usize);
    let mut s = [0.0f32; 32];
    kcommon::unroll!(ii in 32 => { s[ii] = *sp.add(((part * 32 + ii as u32) * 128 + j) as usize); });
    let dtb = *dt_bias.add(h as usize);
    let sa = *ssm_a.add(h as usize);
    let mut r = 0;
    while r < rows {
        let cr = conv.add((r * ch) as usize);
        let mut i = t;
        while i < 256 {
            let (src, dst) = if i < 128 { (cr.add((kh * 128 + i) as usize), qs.add(i)) } else {
                (cr.add((nkh * 128 + kh * 128 + i - 128) as usize), ks.add(i - 128))
            };
            dst.st(*src);
            i += 128;
        }
        sync_threads();
        if t < 64 {
            let w = t >> 5;
            let buf = if w == 0 { qs } else { ks };
            let l = lane();
            let mut ss = 0.0f32;
            kcommon::unroll!(e in 4 => { let v = buf.at(l * 4 + e as u32); ss += v * v; });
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
        let beta = 1.0 / (1.0 + math::exp(-*abr.add((nvh + h) as usize)));
        let beta = if fl & GDN_BF_BETA != 0 { bf16::round(beta) } else { beta };
        let decay = math::exp(g);
        let vj = *cr.add((2 * nkh * 128 + h * 128 + j) as usize);
        let mut sk = 0.0f32;
        kcommon::unroll!(ii in 32 => {
            s[ii] *= decay;
            sk += s[ii] * ks.at(part * 32 + ii as u32) * kn;
        });
        sk += warp::shfl_xor(sk, 1);
        sk += warp::shfl_xor(sk, 2);
        let delta = (vj - sk) * beta;
        let mut oq = 0.0f32;
        kcommon::unroll!(ii in 32 => {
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
        kcommon::unroll!(ii in 32 => { *sp.add(((part * 32 + ii as u32) * 128 + j) as usize) = s[ii]; });
    }
}

#[inline(always)]
unsafe fn ldcg(p: *const f32) -> f32 {
    let v: u32;
    core::arch::asm!("ld.global.cg.u32 {v}, [{p}];", v = out(reg32) v, p = in(reg64) p, options(readonly, nostack));
    f32::from_bits(v)
}

/// The decode GDN of one layer in one launch, every segment (slot) side by side: q4f_gdn_conv_seg (the channels this
/// block reads), q4f_gdn_rec_seg and fe-q4's q4_gdn_gnorm, plus the verify rows' copy of gp; each piece the separate
/// kernel's arithmetic (same bits). grid = (nvh, 4, nseg), block 128, as q4f_gdn_rec_seg. Block (h, by) computes the
/// conv of q / k head kh = h / (nvh / nkh) (recomputed by the 2 v heads x 4 column blocks that read it) and of its
/// 32 v columns; the q / k conv state is written by the last of its 8 reader blocks to finish (gcnt[65536 + slot nkh +
/// kh]), the v state by each block for its columns. Why the writer choice cannot change the bits: the 8 blocks read
/// the same old state and the same x rows and run the same conv arithmetic, so each holds bit-identical new values;
/// whichever writes, memory gets those values, and it writes after all 8 have read (a fixed writer could overwrite
/// the state before a not-yet-resident reader starts). rev = 1 maps the block indices reversed (h, by, segment) to
/// test exactly that. gnorm of (row, head) runs in the last of the head's 4 column blocks to
/// finish the row (counter gcnt[row][h], back to 0). x = gp rows (stride ldx: conv | z | alpha | beta), y [rows][nvh
/// 128], o [rows][nvh 128] (the rec output, read back by the gnorm block), vgp: verify rows go to vgp + slot vst.
/// fl: gdn_bf16 bits (1 | 2 conv, 4 beta); gnbf: q4_gdn_gnorm's bf.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gdn_fused_seg(y: *mut f32, o: *mut f32, x: *const f32, ldx: u32, cw: *const f32,
    cst: *mut f32, csn: u32, dt_bias: *const f32, ssm_a: *const f32, state: *mut f32, sn: u32, nkh: u32, nvh: u32, eps: f32,
    gw: *const f32, gnbf: u32, vgp: *mut f32, vst: u32, gcnt: *mut u32, s0: u32, s1: u32, s2: u32, s3: u32, s4: u32,
    s5: u32, s6: u32, s7: u32, fl: u32, rev: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let qs: Shared<f32> = kcommon::static_shared!(q4f_gfs_q, f32, 128 * 4);
    let ks: Shared<f32> = kcommon::static_shared!(q4f_gfs_k, f32, 128 * 4);
    let vs: Shared<f32> = kcommon::static_shared!(q4f_gfs_v, f32, 32 * 4);
    let red: Shared<f32> = kcommon::static_shared!(q4f_gfs_red, f32, 16 * 4);
    let last: Shared<u32> = kcommon::static_shared!(q4f_gfs_last, u32, 4);
    let rv = rev != 0;
    let z = if rv { gdim_z() - 1 - bid_z() } else { bid_z() };
    let (r0, rows, slot, ro) = seg_unpack(seg_pick(z, [s0, s1, s2, s3, s4, s5, s6, s7]));
    let h = if rv { nvh - 1 - bid_x() } else { bid_x() };
    let by = if rv { 3 - bid_y() } else { bid_y() };
    let t = tid_x();
    let l = lane();
    let j = by * 32 + (t >> 2);
    let part = t & 3;
    let kh = h / (nvh / nkh);
    let ch = 2 * nkh * 128 + nvh * 128;
    let vd = nvh * 128;
    let fc = fl & 3;
    // verify rows: the gp rows to the slot's pending copy, spread over the segment's blocks
    if ro != 0 {
        let n = rows * ldx;
        let src = x.add((r0 * ldx) as usize);
        let dst = vgp.add((slot * vst) as usize);
        let mut e = (h * 4 + by) * 128 + t;
        while e < n {
            *dst.add(e as usize) = *src.add(e as usize);
            e += nvh * 4 * 128;
        }
    }
    // conv channels: q and k of head kh (thread t), v column by 32 + t (t < 32)
    let cq = kh * 128 + t;
    let ckk = nkh * 128 + kh * 128 + t;
    let cv = 2 * nkh * 128 + h * 128 + by * 32 + (t & 31);
    let st = cst.add((slot * csn) as usize);
    let ld4 = |c: u32| -> [f32; 4] { [*cw.add(c as usize * 4), *cw.add(c as usize * 4 + 1), *cw.add(c as usize * 4 + 2), *cw.add(c as usize * 4 + 3)] };
    let (wq, wk, wv) = (ld4(cq), ld4(ckk), ld4(cv));
    let mut aq = [*st.add(cq as usize), *st.add((ch + cq) as usize), *st.add((2 * ch + cq) as usize)];
    let mut ak = [*st.add(ckk as usize), *st.add((ch + ckk) as usize), *st.add((2 * ch + ckk) as usize)];
    let mut av = [*st.add(cv as usize), *st.add((ch + cv) as usize), *st.add((2 * ch + cv) as usize)];
    let conv1 = |w4: [f32; 4], a: &mut [f32; 3], xv: f32| -> f32 {
        let yv = w4[0] * a[0] + w4[1] * a[1] + w4[2] * a[2] + w4[3] * xv;
        let yv = if fc & GDN_BF_CONV_IN != 0 { bf16::round(yv) } else { yv };
        let sv = yv / (1.0 + math::exp(-yv));
        a[0] = a[1];
        a[1] = a[2];
        a[2] = xv;
        if fc & (GDN_BF_CONV | GDN_BF_CONV_IN) != 0 { bf16::round(sv) } else { sv }
    };
    let sp = state.add((slot * sn + h * 128 * 128) as usize);
    let mut s = [0.0f32; 32];
    kcommon::unroll!(ii in 32 => { s[ii] = *sp.add(((part * 32 + ii as u32) * 128 + j) as usize); });
    let dtb = *dt_bias.add(h as usize);
    let sa = *ssm_a.add(h as usize);
    let mut r = 0;
    while r < rows {
        let rg = r0 + r;
        let xr = x.add((rg * ldx) as usize);
        qs.set(t, conv1(wq, &mut aq, *xr.add(cq as usize)));
        ks.set(t, conv1(wk, &mut ak, *xr.add(ckk as usize)));
        if t < 32 {
            vs.set(t, conv1(wv, &mut av, *xr.add(cv as usize)));
        }
        sync_threads();
        if t < 64 {
            let w = t >> 5;
            let buf = if w == 0 { qs } else { ks };
            let mut ss = 0.0f32;
            kcommon::unroll!(e in 4 => { let v = buf.at(l * 4 + e as u32); ss += v * v; });
            let tot = warp::sum(ss);
            if l == 0 {
                red.set(w, 1.0 / math::sqrt(tot + eps));
            }
        }
        sync_threads();
        let qn = red.at(0) / math::sqrt(128.0);
        let kn = red.at(1);
        let abr = xr.add((ch + vd) as usize);
        let g = math::softplus(*abr.add(h as usize) + dtb) * sa;
        let beta = 1.0 / (1.0 + math::exp(-*abr.add((nvh + h) as usize)));
        let beta = if fl & GDN_BF_BETA != 0 { bf16::round(beta) } else { beta };
        let decay = math::exp(g);
        let vj = vs.at(t >> 2);
        let mut sk = 0.0f32;
        kcommon::unroll!(ii in 32 => {
            s[ii] *= decay;
            sk += s[ii] * ks.at(part * 32 + ii as u32) * kn;
        });
        sk += warp::shfl_xor(sk, 1);
        sk += warp::shfl_xor(sk, 2);
        let delta = (vj - sk) * beta;
        let mut oq = 0.0f32;
        kcommon::unroll!(ii in 32 => {
            s[ii] += ks.at(part * 32 + ii as u32) * kn * delta;
            oq += s[ii] * qs.at(part * 32 + ii as u32) * qn;
        });
        oq += warp::shfl_xor(oq, 1);
        oq += warp::shfl_xor(oq, 2);
        if part == 0 {
            *o.add(((rg * nvh + h) * 128 + j) as usize) = oq;
        }
        // gnorm of (rg, h) by the last of the 4 column blocks
        core::arch::asm!("membar.gl;", options(nostack));
        sync_threads();
        if t == 0 {
            let old = atomic_add_u32(gcnt.add((rg * nvh + h) as usize), 1);
            last.set(0, (old == 3) as u32);
        }
        sync_threads();
        if last.at(0) != 0 && t < 32 {
            core::arch::asm!("membar.gl;", options(nostack));
            let base = ((rg * nvh + h) * 128 + l * 4) as usize;
            let b = gnbf & 1 != 0;
            let mut xg = [0.0f32; 4];
            let mut ss = 0.0f32;
            kcommon::unroll!(e in 4 => {
                let v = ldcg(o.add(base + e));
                xg[e] = if b { bf16::round(v) } else { v };
                ss += xg[e] * xg[e];
            });
            let inv = 1.0 / math::sqrt(warp::sum(ss) / 128.0 + eps);
            kcommon::unroll!(e in 4 => {
                let zv = *xr.add((ch + h * 128 + l * 4) as usize + e);
                let wv = *gw.add((l * 4) as usize + e);
                *y.add(base + e) = if b {
                    let hn = bf16::round(bf16::round(xg[e] * inv) * wv);
                    bf16::round(hn * (1.0 / (1.0 + math::exp(-bf16::round(zv)))))
                } else {
                    xg[e] * inv * wv * (1.0 / (1.0 + math::exp(-zv)))
                };
            });
            if l == 0 {
                core::ptr::write_volatile(gcnt.add((rg * nvh + h) as usize), 0);
            }
        }
        sync_threads();
        r += 1;
    }
    if ro == 0 {
        kcommon::unroll!(ii in 32 => { *sp.add(((part * 32 + ii as u32) * 128 + j) as usize) = s[ii]; });
        // the q / k conv state: 8 blocks read it at their start (2 v heads x 4 column blocks) and all hold the same
        // new values; the last of them to finish writes it (after every read; the bits do not depend on which)
        core::arch::asm!("membar.gl;", options(nostack));
        sync_threads();
        if t == 0 {
            let c8 = gcnt.add((65536 + slot * nkh + kh) as usize);
            let old = atomic_add_u32(c8, 1);
            last.set(0, (old == 4 * (nvh / nkh) - 1) as u32);
            if old == 4 * (nvh / nkh) - 1 {
                core::ptr::write_volatile(c8, 0);
            }
        }
        sync_threads();
        if last.at(0) != 0 {
            *st.add(cq as usize) = aq[0];
            *st.add((ch + cq) as usize) = aq[1];
            *st.add((2 * ch + cq) as usize) = aq[2];
            *st.add(ckk as usize) = ak[0];
            *st.add((ch + ckk) as usize) = ak[1];
            *st.add((2 * ch + ckk) as usize) = ak[2];
        }
        if t < 32 {
            *st.add(cv as usize) = av[0];
            *st.add((ch + cv) as usize) = av[1];
            *st.add((2 * ch + cv) as usize) = av[2];
        }
    }
}
