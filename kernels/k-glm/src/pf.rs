//! Tensor-core attention and indexer kernels, used for decode rows and for prompt chunks alike.
//!
//! Every kernel here computes an output element as one chain of `mma.m16n8k16` steps over k in a fixed order, from
//! bf16 operands with f32 accumulation. The number of 16-row tiles a block takes (`MT`), the rows that share a
//! launch and the padding never enter an element's chain, so a row has the same bits in a 1-row decode step and in
//! a prompt chunk (contract K5). Zero operands past a row's last key add nothing (the accumulator starts at +0 and
//! can never be -0).
//!
//! MLA in absorbed form with bf16 hand-overs, as the reference keeps bf16 tensors between its steps:
//! `q' = bf16(W_k^T q_nope)` per head, `score = f32(q' . latent)`, `p = bf16(softmax(score * scale))`,
//! `o = bf16(sum p latent)`, `v = bf16(W_v o)`.
use super::*;

/// Pitch of a [rows][64] bf16 tile in shared memory, stages of the load pipeline.
const WP: u32 = 144;
const BST: u32 = 3;
pub const BGEMM_SMEM1: u32 = BST * (32 * WP + 16 * WP);
pub const BGEMM_SMEM4: u32 = BST * (32 * WP + 64 * WP);

#[inline(always)]
unsafe fn bg_load<const MT: usize>(st: Shared<u8>, a: *const u16, wrow: *const u16, wlive: bool, m: u32, lda: u32, m0: u32,
    kt: u32) {
    let t = tid_x();
    let r = t >> 2;
    unroll!(i in 2 => {
        let cc = (t & 3) + 4 * i as u32;
        let d = st.byte_add(r * WP + cc * 16).addr();
        if wlive {
            cp_async_16(d, wrow.add((kt * 64 + cc * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, wrow as *const u8, 0);
        }
    });
    unroll!(i in 4 => {
        if i < MT {
            let r = i as u32 * 16 + (t >> 3);
            let cc = t & 7;
            let d = st.byte_add(32 * WP + r * WP + cc * 16).addr();
            if m0 + r < m {
                cp_async_16(d, a.add((m0 + r) as usize * lda as usize + (kt * 64 + cc * 8) as usize) as *const u8);
            } else {
                cp_async_16_zfill(d, a as *const u8, 0);
            }
        }
    });
}

/// Batched bf16 GEMM: for batch b = grid z, c_b[m][n] = a_b[m][k] . w_b[n][k]^T with a_b = a + b * sa, w_b = w + b * sw,
/// c_b = c + b * sc (strides in elements). With `list` (i32, batch stride sl) row j of w_b is row list_b[j] of `w`
/// (a gather; sw is then not used). k % 64 == 0, n even. Output bf16 or f32 (`F32`).
#[inline(always)]
unsafe fn bgemm_body<const MT: usize, const F32: bool>(c: *mut u8, a: *const u16, w: *const u16, list: *const i32, m: u32, n: u32,
    k: u32, lda: u32, ldw: u32, ldc: u32, sa: u32, sw: u32, sc: u32, sl: u32) {
    let smem: Shared<u8> = dyn_base();
    let b = bid_z() as usize;
    let a = a.add(b * sa as usize);
    let c = c.add(b * sc as usize * if F32 { 4 } else { 2 });
    let stage = 32 * WP + 16 * MT as u32 * WP;
    let n0 = bid_x() * 32;
    let m0 = bid_y() * 16 * MT as u32;
    let wn = warp_id();
    let l = lane();
    let t = tid_x();
    let ktiles = k / 64;
    let gr = n0 + (t >> 2);
    let wlive = gr < n;
    let wrow = if !wlive {
        w
    } else if list.is_null() {
        w.add(b * sw as usize + gr as usize * ldw as usize)
    } else {
        w.add(*list.add(b * sl as usize + gr as usize) as usize * ldw as usize)
    };
    let mut acc = [[0.0f32; 4]; 4];
    let mut s = 0;
    while s < BST - 1 {
        if s < ktiles {
            bg_load::<MT>(smem.byte_add(s * stage), a, wrow, wlive, m, lda, m0, s);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<{ BST - 2 }>();
        sync_threads();
        let pf = kt + BST - 1;
        if pf < ktiles {
            bg_load::<MT>(smem.byte_add((pf % BST) * stage), a, wrow, wlive, m, lda, m0, pf);
        }
        cp_async_commit();
        let st = smem.byte_add((kt % BST) * stage);
        let at = st.byte_add(32 * WP);
        unroll!(ks in 4 => {
            let kc2 = ks as u32 * 2;
            let bfr = ldmatrix_x2(st.byte_add((wn * 8 + (l & 7)) * WP + (kc2 + ((l >> 3) & 1)) * 16).addr());
            unroll!(mt in 4 => {
                if mt < MT {
                    let af = ldmatrix_x4(at.byte_add((mt as u32 * 16 + (l & 15)) * WP + (kc2 + (l >> 4)) * 16).addr());
                    mma_bf16_16816(&mut acc[mt], af, bfr);
                }
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    unroll!(mt in 4 => {
        if mt < MT {
            unroll!(half in 2 => {
                let row = m0 + mt as u32 * 16 + g + half as u32 * 8;
                let col = n0 + wn * 8 + 2 * t4;
                if row < m && col < n {
                    let o = row as usize * ldc as usize + col as usize;
                    if F32 {
                        let p = (c as *mut f32).add(o);
                        *p = acc[mt][half * 2];
                        *p.add(1) = acc[mt][half * 2 + 1];
                    } else {
                        *((c as *mut u16).add(o) as *mut u32) = bf16::pack2(acc[mt][half * 2], acc[mt][half * 2 + 1]);
                    }
                }
            });
        }
    });
}

/// bf16 out, 16 rows a block: grid = (ceil(n / 32), ceil(m / 16), batches), block = 128, smem = BGEMM_SMEM1.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_bgemm_b1(c: *mut u8, a: *const u16, w: *const u16, list: *const i32, m: u32, n: u32, k: u32,
    lda: u32, ldw: u32, ldc: u32, sa: u32, sw: u32, sc: u32, sl: u32) {
    bgemm_body::<1, false>(c, a, w, list, m, n, k, lda, ldw, ldc, sa, sw, sc, sl)
}
/// bf16 out, 64 rows a block: grid = (ceil(n / 32), ceil(m / 64), batches), block = 128, smem = BGEMM_SMEM4.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_bgemm_b4(c: *mut u8, a: *const u16, w: *const u16, list: *const i32, m: u32, n: u32, k: u32,
    lda: u32, ldw: u32, ldc: u32, sa: u32, sw: u32, sc: u32, sl: u32) {
    bgemm_body::<4, false>(c, a, w, list, m, n, k, lda, ldw, ldc, sa, sw, sc, sl)
}
/// f32 out, 64 rows a block (attention scores).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_bgemm_f4(c: *mut u8, a: *const u16, w: *const u16, list: *const i32, m: u32, n: u32, k: u32,
    lda: u32, ldw: u32, ldc: u32, sa: u32, sw: u32, sc: u32, sl: u32) {
    bgemm_body::<4, true>(c, a, w, list, m, n, k, lda, ldw, ldc, sa, sw, sc, sl)
}

/// The rotated part of the absorbed queries: q[r][h][512..576] = rope(qs[r][h][192..256]) (bf16).
/// grid = (64, rows), block = 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_qrope(q: *mut u16, qs: *const u16, lds: u32, cs: *const f32) {
    let h = bid_x() as usize;
    let r = bid_y() as usize;
    let t = tid_x() as usize;
    let qh = qs.add(r * lds as usize + h * QK);
    let out = q.add((r * NH + h) * LATW);
    let (a, b) = rope_pair(bf(*qh.add(NOPE + 2 * t)), bf(*qh.add(NOPE + 2 * t + 1)), *cs.add(r * 64 + t), *cs.add(r * 64 + 32 + t));
    *out.add(LAT + t) = tb(a);
    *out.add(LAT + 32 + t) = tb(b);
}

/// Softmax of one (row, head): the row's keys are the first n = min(pos[r] + 1, 2048) columns of its score row
/// (`sc` f32 [rows * 64][ld]); p = bf16(exp(s * scale - max) / sum), columns n .. kpad are set to 0. Thread t takes the
/// columns t, t + 256, ..: the order of the sum depends on n alone. grid = (64, rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_attn_sm(p: *mut u16, sc: *const f32, ld: u32, pos: *const i32, kpad: u32, scale: f32) {
    let red: Shared<f32> = static_shared!(glm_sm_red, f32, 128);
    let prob: Shared<f32> = static_shared!(glm_sm_p, f32, 8192);
    let h = bid_x() as usize;
    let r = bid_y() as usize;
    let t = tid_x();
    let pp = *pos.add(r) as u32;
    let n = if pp as usize + 1 > TOPK { TOPK as u32 } else { pp + 1 };
    let srow = sc.add((r * NH + h) * ld as usize);
    let prow = p.add((r * NH + h) * ld as usize);
    let mut mx = f32::NEG_INFINITY;
    let mut j = t;
    while j < n {
        let v = *srow.add(j as usize) * scale;
        prob.set(j, v);
        mx = mx.max(v);
        j += 256;
    }
    let mx = warp::block_max(mx, red);
    let mut sum = 0.0f32;
    j = t;
    while j < n {
        let e = exp_det(prob.at(j) - mx);
        prob.set(j, e);
        sum += e;
        j += 256;
    }
    let sum = warp::block_sum(sum, red);
    j = t;
    while j < kpad {
        *prow.add(j as usize) = if j < n { tb(prob.at(j) / sum) } else { 0 };
        j += 256;
    }
}

/// Pitch of a [64 keys][32 dims] bf16 tile.
const VP: u32 = 80;
pub const ATTN_OUT_SMEM: u32 = BST * (64 * VP + 64 * WP);

#[inline(always)]
unsafe fn ao_load(st: Shared<u8>, p: *const u16, lat: *const u16, list: *const i32, m: u32, nk: u32, ldp: u32, m0: u32, n0: u32,
    kt: u32) {
    let t = tid_x();
    let kr = t >> 1;
    let key = kt * 64 + kr;
    let live = key < nk;
    let idx = if !live { 0 } else if list.is_null() { key as usize } else { *list.add(key as usize) as usize };
    unroll!(i in 2 => {
        let cc = (t & 1) * 2 + i as u32;
        let d = st.byte_add(kr * VP + cc * 16).addr();
        if live {
            cp_async_16(d, lat.add(idx * LATW + (n0 + cc * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, lat as *const u8, 0);
        }
    });
    unroll!(i in 4 => {
        let r = i as u32 * 16 + (t >> 3);
        let cc = t & 7;
        let d = st.byte_add(64 * VP + r * WP + cc * 16).addr();
        if m0 + r < m {
            cp_async_16(d, p.add((m0 + r) as usize * ldp as usize + (kt * 64 + cc * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, p as *const u8, 0);
        }
    });
}

/// Attention output: for batch b = grid z, o_b[m][512] bf16 = sum over the keys j < kpad of p_b[m][j] * latent(j)[..512],
/// keys in order, latent(j) = row j of `lat` (j < nk), or row list_b[j] with a list (batch stride sl); p_b = p + b * sp,
/// o_b = o + b * so (elements). p must be 0 from a row's last key to kpad; kpad % 64 == 0.
/// grid = (16, ceil(m / 64), batches), block = 128, smem = ATTN_OUT_SMEM.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_attn_out(o: *mut u16, p: *const u16, lat: *const u16, list: *const i32, m: u32, nk: u32,
    kpad: u32, ldp: u32, ldo: u32, so: u32, sp: u32, sl: u32) {
    let smem: Shared<u8> = dyn_base();
    let b = bid_z() as usize;
    let p = p.add(b * sp as usize);
    let o = o.add(b * so as usize);
    let list = if list.is_null() { list } else { list.add(b * sl as usize) };
    let stage = 64 * VP + 64 * WP;
    let n0 = bid_x() * 32;
    let m0 = bid_y() * 64;
    let wn = warp_id();
    let l = lane();
    let ktiles = kpad / 64;
    let mut acc = [[0.0f32; 4]; 4];
    let mut s = 0;
    while s < BST - 1 {
        if s < ktiles {
            ao_load(smem.byte_add(s * stage), p, lat, list, m, nk, ldp, m0, n0, s);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<{ BST - 2 }>();
        sync_threads();
        let pf = kt + BST - 1;
        if pf < ktiles {
            ao_load(smem.byte_add((pf % BST) * stage), p, lat, list, m, nk, ldp, m0, n0, pf);
        }
        cp_async_commit();
        let st = smem.byte_add((kt % BST) * stage);
        let at = st.byte_add(64 * VP);
        unroll!(ks in 4 => {
            let bfr = ldmatrix_x2_trans(st.byte_add((ks as u32 * 16 + (l & 15)) * VP + wn * 16).addr());
            unroll!(mt in 4 => {
                let af = ldmatrix_x4(at.byte_add((mt as u32 * 16 + (l & 15)) * WP + (ks as u32 * 2 + (l >> 4)) * 16).addr());
                mma_bf16_16816(&mut acc[mt], af, bfr);
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    unroll!(mt in 4 => {
        unroll!(half in 2 => {
            let row = m0 + mt as u32 * 16 + g + half as u32 * 8;
            let col = n0 + wn * 8 + 2 * t4;
            if row < m {
                *(o.add(row as usize * ldo as usize + col as usize) as *mut u32) = bf16::pack2(acc[mt][half * 2], acc[mt][half * 2 + 1]);
            }
        });
    });
}

/// Pitch of a [rows][128] bf16 tile.
const IP: u32 = 272;
pub const IDX_SMEM1: u32 = 32 * IP + 32 * IP;
pub const IDX_SMEM4: u32 = 32 * IP + 128 * IP;

/// Index scores of RB rows a block: isc[r][j] = sum_h (hw[r][h] * 32^-1/2) * relu((iq[r][h] . key[j]) * 128^-1/2) for the
/// keys j <= pos[r]; the 128 products of a head are one mma chain, the heads are added in order (one fma each).
/// Keys past pos[r] are not written. `iq` bf16 [rows][32][128], `key` bf16 [keys][128], `hw` f32 [rows][32].
#[inline(always)]
unsafe fn idx_score_body<const RB: usize>(isc: *mut f32, lds: u32, iq: *const u16, key: *const u16, hw: *const f32, pos: *const i32,
    rows: u32) {
    let smem: Shared<u8> = dyn_base();
    let r0 = bid_y() * RB as u32;
    let n0 = bid_x() * 32;
    let t = tid_x();
    let l = lane();
    let wn = warp_id();
    // positions rise with the row: the block's last row has the most keys
    let rl = if r0 + RB as u32 <= rows { r0 + RB as u32 - 1 } else { rows - 1 };
    if n0 as i32 > *pos.add(rl as usize) {
        return;
    }
    let at = smem.byte_add(32 * IP);
    let hr = t >> 2;
    unroll!(i in 4 => {
        let cc = (t & 3) * 4 + i as u32;
        cp_async_16(smem.byte_add(hr * IP + cc * 16).addr(), key.add((n0 + hr) as usize * ID + (cc * 8) as usize) as *const u8);
        unroll!(rb in 4 => {
            if rb < RB {
                let d = at.byte_add((rb as u32 * 32 + hr) * IP + cc * 16).addr();
                if r0 + (rb as u32) < rows {
                    cp_async_16(d, iq.add(((r0 as usize + rb) * IH + hr as usize) * ID + (cc * 8) as usize) as *const u8);
                } else {
                    cp_async_16_zfill(d, iq as *const u8, 0);
                }
            }
        });
    });
    cp_async_commit();
    cp_async_wait_all();
    sync_threads();
    let mut acc = [[0.0f32; 4]; 8];
    unroll!(ks in 8 => {
        let bfr = ldmatrix_x2(smem.byte_add((wn * 8 + (l & 7)) * IP + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
        unroll!(mt in 8 => {
            if mt < 2 * RB {
                let af = ldmatrix_x4(at.byte_add((mt as u32 * 16 + (l & 15)) * IP + (ks as u32 * 2 + (l >> 4)) * 16).addr());
                mma_bf16_16816(&mut acc[mt], af, bfr);
            }
        });
    });
    sync_threads();
    // the dot products to shared memory: [row of the block][head][key of the tile]
    let sp = at.cast::<f32>();
    let g = l >> 2;
    let t4 = l & 3;
    unroll!(mt in 8 => {
        if mt < 2 * RB {
            unroll!(half in 2 => {
                let hrow = mt as u32 * 16 + g + half as u32 * 8;
                let col = wn * 8 + 2 * t4;
                sp.set(hrow * 32 + col, acc[mt][half * 2]);
                sp.set(hrow * 32 + col + 1, acc[mt][half * 2 + 1]);
            });
        }
    });
    sync_threads();
    let rb = t >> 5;
    let col = t & 31;
    let r = r0 + rb;
    let j = n0 + col;
    if rb < RB as u32 && r < rows && j as i32 <= *pos.add(r as usize) {
        let s128 = 0.088_388_35_f32;
        let s32 = 0.176_776_7_f32;
        let mut tot = 0.0f32;
        unroll!(hh in 32 => {
            let v = sp.at((rb * 32 + hh as u32) * 32 + col) * s128;
            let v = if v > 0.0 { v } else { 0.0 };
            tot = fma(*hw.add(r as usize * IH + hh) * s32, v, tot);
        });
        *isc.add(r as usize * lds as usize + j as usize) = tot;
    }
}

/// grid = (ceil((max pos + 1) / 32), rows), block = 128, smem = IDX_SMEM1.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_idx_score1(isc: *mut f32, lds: u32, iq: *const u16, key: *const u16, hw: *const f32,
    pos: *const i32, rows: u32) {
    idx_score_body::<1>(isc, lds, iq, key, hw, pos, rows)
}
/// grid = (ceil((max pos + 1) / 32), ceil(rows / 4)), block = 128, smem = IDX_SMEM4.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_idx_score4(isc: *mut f32, lds: u32, iq: *const u16, key: *const u16, hw: *const f32,
    pos: *const i32, rows: u32) {
    idx_score_body::<4>(isc, lds, iq, key, hw, pos, rows)
}

/// `glm_moe_fin` with the result row of every pair given by address: out = bf16(x1 + (routed + ys)),
/// routed = sum over the row's 8 picks in pick order (ascending expert) of w * y from +0, one f32 multiply and one f32 add
/// a pick. `src` u64 [rows][8] = device address of the pair's y row (f32 [n]). grid = (ceil(n / 256), rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_moe_fin_p(out: *mut u16, x1: *const u16, ys: *const u16, src: *const u64, wts: *const f32,
    n: u32) {
    let i = (bid_x() * 256 + tid_x()) as usize;
    if i >= n as usize {
        return;
    }
    let r = bid_y() as usize;
    let mut acc = 0.0f32;
    let mut k = 0usize;
    while k < 8 {
        let p = r * 8 + k;
        let y = *(*src.add(p) as *const f32).add(i);
        acc = add_rn(acc, mul_rn(*wts.add(p), y));
        k += 1;
    }
    let o = r * n as usize + i;
    *out.add(o) = tb(add_rn(bf(*x1.add(o)), add_rn(acc, bf(*ys.add(o)))));
}
