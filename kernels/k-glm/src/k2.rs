//! Latency-bound small kernels of a decode row rebuilt with the same arithmetic as their first versions in lib.rs (same
//! operations in the same order on every value), only with the loads issued ahead of the arithmetic:
//! - `glm_rms2` = `glm_rms`: a thread's values x[t], x[t + 256], .. are loaded first (up to 32 a thread, dim <= 8,192;
//!   above that the loop of glm_rms), then the same fma chain, the same block sum, the same output step.
//! - `glm_gemv2` = `glm_gemv`: lane l's weight chunks l, l + 32, .. are loaded four at a time before their products;
//!   every row's fma chain runs over the chunks and their 8 values in the same order.
//! - `glm_router_pick2` = `glm_router_pick`: the ranks are integer counts (any order gives the same count), read with
//!   eight independent compares an iteration; the 8 picked scores are placed by slot (ascending expert) and summed in
//!   that order from +0, as the first version's loop over the 256 experts adds them.
use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_rms2(y: *mut u8, out_f32: u32, ldy: u32, x: *const u16, ldx: u32, w: *const u16, dim: u32,
    eps: f32) {
    let red: Shared<f32> = static_shared!(glm_rms2_red, f32, 128);
    let r = bid_x() as usize;
    let xr = x.add(r * ldx as usize);
    let t = tid_x();
    if dim > 32 * 256 {
        // the first version's loops
        let mut ss = 0.0f32;
        let mut i = t;
        while i < dim {
            let v = bf(*xr.add(i as usize));
            ss = fma(v, v, ss);
            i += 256;
        }
        let tot = warp::block_sum(ss, red);
        let inv = 1.0 / sqrt_rn(tot / dim as f32 + eps);
        i = t;
        while i < dim {
            let v = bf(*xr.add(i as usize)) * inv;
            let wv = bf(*w.add(i as usize));
            if out_f32 != 0 {
                *(y as *mut f32).add(r * ldy as usize + i as usize) = wv * v;
            } else {
                *(y as *mut u16).add(r * ldy as usize + i as usize) = tb(wv * rb(v));
            }
            i += 256;
        }
        return;
    }
    let mut xv = [0.0f32; 32];
    unroll!(j in 32 => {
        let i = t + 256 * j as u32;
        if i < dim {
            xv[j] = bf(*xr.add(i as usize));
        }
    });
    let mut ss = 0.0f32;
    unroll!(j in 32 => {
        let i = t + 256 * j as u32;
        if i < dim {
            ss = fma(xv[j], xv[j], ss);
        }
    });
    // the norm weights too before any store (a store before a load of a possibly aliased address serialises them)
    let mut wq = [0.0f32; 32];
    unroll!(j in 32 => {
        let i = t + 256 * j as u32;
        if i < dim {
            wq[j] = bf(*w.add(i as usize));
        }
    });
    let tot = warp::block_sum(ss, red);
    let inv = 1.0 / sqrt_rn(tot / dim as f32 + eps);
    unroll!(j in 32 => {
        let i = t + 256 * j as u32;
        if i < dim {
            let v = xv[j] * inv;
            let wv = wq[j];
            if out_f32 != 0 {
                *(y as *mut f32).add(r * ldy as usize + i as usize) = wv * v;
            } else {
                *(y as *mut u16).add(r * ldy as usize + i as usize) = tb(wv * rb(v));
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemv2(y: *mut f32, ldy: u32, x: *const u8, x_f32: u32, ldx: u32, w: *const u16, m: u32,
    n: u32, k: u32) {
    let col = bid_x() * 8 + warp_id();
    if col >= n {
        return;
    }
    let r0 = bid_y() as usize * 8;
    let l = lane();
    let wr = w.add(col as usize * k as usize) as *const u32;
    let mut acc = [0.0f32; 8];
    let chunks = k / 8;
    let mut i = l;
    while i < chunks {
        // up to four chunks of this lane: i, i + 32, i + 64, i + 96, loaded before their products
        let mut wq = [[0u32; 4]; 4];
        unroll!(q in 4 => {
            let c = i + 32 * q as u32;
            if c < chunks {
                wq[q] = ldg_nc_v4(wr.add(c as usize * 4));
            }
        });
        unroll!(q in 4 => {
            let c = i + 32 * q as u32;
            if c < chunks {
                let wv = bf16::unpack8(wq[q]);
                unroll!(r in 8 => {
                    if ((r0 + r) as u32) < m {
                        let xv = if x_f32 != 0 {
                            ld8f((x as *const f32).add((r0 + r) * ldx as usize + c as usize * 8))
                        } else {
                            bf16::unpack8(ldg_nc_v4((x as *const u16).add((r0 + r) * ldx as usize + c as usize * 8) as *const u32))
                        };
                        let mut d = acc[r];
                        unroll!(j in 8 => {
                            d = fma(wv[j], xv[j], d);
                        });
                        acc[r] = d;
                    }
                });
            }
        });
        i += 128;
    }
    unroll!(r in 8 => {
        if ((r0 + r) as u32) < m {
            let v = warp::sum(acc[r]);
            if l == 0 {
                *y.add((r0 + r) * ldy as usize + col as usize) = v;
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_router_pick2(ids: *mut i32, wts: *mut f32, logits: *const f32, ldl: u32, bias: *const f32,
    scaling: f32, mrg: *mut f32) {
    let edge: Shared<f32> = static_shared!(glm_rp2_edge, f32, 16);
    let csm: Shared<f32> = static_shared!(glm_rp2_c, f32, 1024);
    let ord: Shared<f32> = static_shared!(glm_rp2_o, f32, 32);
    let sel: Shared<u32> = static_shared!(glm_rp2_sel, u32, 1024);
    let r = bid_x() as usize;
    let e = tid_x();
    let s = 1.0 / (1.0 + exp_det(-*logits.add(r * ldl as usize + e as usize)));
    let c = s + *bias.add(e as usize);
    csm.set(e, c);
    sync_threads();
    let mut rk = [0u32; 8];
    let mut j = 0u32;
    while j < 256 {
        unroll!(q in 8 => {
            let jj = j + q as u32;
            let cj = csm.at(jj);
            rk[q] += (cj > c || (cj == c && jj < e)) as u32;
        });
        j += 8;
    }
    let rank = rk[0] + rk[1] + rk[2] + rk[3] + rk[4] + rk[5] + rk[6] + rk[7];
    let picked = rank < 8;
    sel.set(e, picked as u32);
    if rank == 7 {
        edge.set(0, c);
    }
    if rank == 8 {
        edge.set(1, c);
    }
    sync_threads();
    if e == 0 {
        *mrg.add(r) = edge.at(0) - edge.at(1);
    }
    // slot = picked experts below e (an integer count)
    let mut sl = [0u32; 8];
    if picked {
        j = 0;
        while j < 256 {
            unroll!(q in 8 => {
                let jj = j + q as u32;
                sl[q] += (jj < e) as u32 * sel.at(jj);
            });
            j += 8;
        }
        let slot = sl[0] + sl[1] + sl[2] + sl[3] + sl[4] + sl[5] + sl[6] + sl[7];
        ord.set(slot, s);
    }
    sync_threads();
    if picked {
        let slot = sl[0] + sl[1] + sl[2] + sl[3] + sl[4] + sl[5] + sl[6] + sl[7];
        // the scores in ascending expert order from +0, as the first version adds them
        let mut sum = 0.0f32;
        unroll!(q in 8 => {
            sum += ord.at(q as u32);
        });
        *ids.add(r * 8 + slot as usize) = e as i32;
        *wts.add(r * 8 + slot as usize) = s / (sum + 1e-20) * scaling;
    }
}

/// Strided copy: rows of `words` 32-bit words, dst row r at dst + r * dld, src row r at src + r * sld (words; either side
/// may be another card's memory). grid = (ceil(words / 1024), rows), block = 256; words % 4 == 0 and 16-byte aligned rows.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_cp2d(dst: *mut u32, dld: u32, src: *const u32, sld: u32, words: u32) {
    let i = ((bid_x() * 256 + tid_x()) * 4) as usize;
    let r = bid_y() as usize;
    if i < words as usize {
        let s = src.add(r * sld as usize + i);
        let d = dst.add(r * dld as usize + i);
        let v = [*s, *s.add(1), *s.add(2), *s.add(3)];
        *d = v[0];
        *d.add(1) = v[1];
        *d.add(2) = v[2];
        *d.add(3) = v[3];
    }
}

/// Word copy: dst[i] = src[i] for i < n (32-bit words, any n; either side may be mapped pinned host memory or another
/// card's memory). grid = ceil(n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_cpw(dst: *mut u32, src: *const u32, n: u32) {
    let i = bid_x() * 256 + tid_x();
    if i < n {
        *dst.add(i as usize) = *src.add(i as usize);
    }
}

// ---- glm_gemm8 for decode rows with other block shapes and stage counts ------------------------------------------------
// The same products as glm_gemm8 (one 16-row tile, m <= 16): NW warps a block (BN = 8 NW weight rows), S stages of 64 k.
// Thread t loads raw row t / 4, chunk t % 4 and dequantises the same 16 bytes with the same scale into the same bf16
// layout; warp w's ldmatrix_x2 reads its 8 rows; the A tile is the same 16 rows x 64 (rows >= m zero-filled); every
// output element is the same chain of mma.m16n8k16 steps over k. Only the number of rows a block takes and the depth
// of the load pipeline change.
#[inline(always)]
unsafe fn gv_load<const NW: u32>(raw: Shared<u8>, asm: Shared<u8>, a: *const u16, w8: *const u8, m: u32, n: u32, k: u32, lda: u32,
    n0: u32, kt: u32) {
    let t = tid_x();
    let r = t >> 2;
    let c = t & 3;
    let gr = n0 + r;
    let d = raw.byte_add(r * RAWP + c * 16).addr();
    if gr < n {
        cp_async_16(d, w8.add(gr as usize * k as usize + (kt * BK + c * 16) as usize));
    } else {
        cp_async_16_zfill(d, w8, 0);
    }
    // A: 16 rows x 8 chunks of 16 bytes over the block's 32 NW threads
    let mut i = t;
    while i < 128 {
        let r = i >> 3;
        let c = i & 7;
        let d = asm.byte_add(r * PITCH + c * 16).addr();
        if r < m {
            cp_async_16(d, a.add(r as usize * lda as usize + (kt * BK + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, a as *const u8, 0);
        }
        i += 32 * NW;
    }
}

#[inline(always)]
unsafe fn gemm8v_body<const S: u32, const NW: u32>(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32,
    lda: u32, ldc: u32) {
    let smem: Shared<u8> = dyn_base();
    let bn = 8 * NW;
    let raw_stage = bn * RAWP;
    let stage = raw_stage + 16 * PITCH;
    let bf_tile = bn * PITCH;
    let n0 = bid_x() * bn;
    let wn = warp_id();
    let l = lane();
    let t = tid_x();
    let ktiles = k / BK;
    let bf_base = smem.byte_add(S * stage);
    let mut acc = [0.0f32; 4];
    let (r8, c8) = (t >> 2, t & 3);
    let gr = n0 + r8;
    let live = gr < n;
    let srow = scale.add(if live { (gr / 128) as usize * (k / 128) as usize } else { 0 });
    let mut s = 0;
    while s < S - 1 {
        if s < ktiles {
            let st = smem.byte_add(s * stage);
            gv_load::<NW>(st, st.byte_add(raw_stage), a, w8, m, n, k, lda, n0, s);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        if S == 16 {
            cp_async_wait::<14>();
        } else if S == 12 {
            cp_async_wait::<10>();
        } else {
            cp_async_wait::<6>();
        }
        sync_threads();
        let pf = kt + S - 1;
        if pf < ktiles {
            let st = smem.byte_add((pf % S) * stage);
            gv_load::<NW>(st, st.byte_add(raw_stage), a, w8, m, n, k, lda, n0, pf);
        }
        cp_async_commit();
        let st = smem.byte_add((kt % S) * stage);
        let raw = st;
        let asm = st.byte_add(raw_stage);
        let sc = if live { *srow.add(((kt * BK + c8 * 16) / 128) as usize) } else { 0.0 };
        let rw: [u32; 4] = <[u32; 4] as SmemIo>::lds(raw.byte_add(r8 * RAWP + c8 * 16).addr());
        let wb = bf_base.byte_add((kt & 1) * bf_tile);
        let mut o = [0u32; 8];
        unroll!(i in 4 => {
            let v = cvt_e4m3x4(rw[i]);
            o[2 * i] = bf16::pack2(v[0] * sc, v[1] * sc);
            o[2 * i + 1] = bf16::pack2(v[2] * sc, v[3] * sc);
        });
        <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32).addr(), [o[0], o[1], o[2], o[3]]);
        <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32 + 16).addr(), [o[4], o[5], o[6], o[7]]);
        sync_threads();
        unroll!(ks in 4 => {
            let kc2 = ks as u32 * 2;
            let bfr = ldmatrix_x2(wb.byte_add((wn * 8 + (l & 7)) * PITCH + (kc2 + ((l >> 3) & 1)) * 16).addr());
            let af = ldmatrix_x4(asm.byte_add((l & 15) * PITCH + (kc2 + (l >> 4)) * 16).addr());
            mma_bf16_16816(&mut acc, af, bfr);
        });
        kt += 1;
    }
    cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    unroll!(half in 2 => {
        let row = g + half as u32 * 8;
        let col = n0 + wn * 8 + 2 * t4;
        if row < m && col < n {
            *(c.add(row as usize * ldc as usize + col as usize) as *mut u32) = bf16::pack2(acc[half * 2], acc[half * 2 + 1]);
        }
    });
}

/// Dynamic shared memory of a gemm8v variant: S stages of (8 NW rows x RAWP raw + 16 x PITCH A) + two bf16 tiles.
pub const fn gemm8v_smem(s: u32, nw: u32) -> u32 {
    s * (8 * nw * RAWP + 16 * PITCH) + 2 * 8 * nw * PITCH
}

macro_rules! gemm8v {
    ($name:ident, $s:literal, $nw:literal) => {
        /// glm_gemm8's products for m <= 16 rows: grid = ceil(n / (8 NW)), block = 32 NW, smem = gemm8v_smem(S, NW).
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32,
            lda: u32, ldc: u32) {
            gemm8v_body::<$s, $nw>(c, a, w8, scale, m, n, k, lda, ldc)
        }
    };
}
gemm8v!(glm_gemm8_s8w2, 8, 2);
gemm8v!(glm_gemm8_s12w2, 12, 2);
gemm8v!(glm_gemm8_s16w2, 16, 2);
gemm8v!(glm_gemm8_s8w1, 8, 1);
gemm8v!(glm_gemm8_s16w1, 16, 1);
gemm8v!(glm_gemm8_s12w4, 12, 4);

/// `glm_moe_fin` with the 8 picks' values loaded before the sum (the CPU's rows come over PCIe from mapped pinned memory,
/// so the first version waited for each load in turn): the same f32 multiply and add a pick in the same order from +0,
/// the same two adds after. grid = (ceil(n / 256), rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_moe_fin2(out: *mut u16, x1: *const u16, ys: *const u16, yc: *const f32, yh: *const f32,
    ids: *const i32, wts: *const f32, desc: *const Desc, n: u32, compact: u32) {
    let i = (bid_x() * 256 + tid_x()) as usize;
    if i >= n as usize {
        return;
    }
    let r = bid_y() as usize;
    let mut v = [0.0f32; 8];
    let mut hc = 0usize;
    unroll!(k in 8 => {
        let p = r * 8 + k;
        let e = *ids.add(p) as usize;
        v[k] = if (*desc.add(e)).base != 0 {
            *yc.add(p * n as usize + i)
        } else {
            let q = if compact != 0 { hc } else { p };
            hc += 1;
            *yh.add(q * n as usize + i)
        };
    });
    let mut acc = 0.0f32;
    unroll!(k in 8 => {
        acc = add_rn(acc, mul_rn(*wts.add(r * 8 + k), v[k]));
    });
    let o = r * n as usize + i;
    *out.add(o) = tb(add_rn(bf(*x1.add(o)), add_rn(acc, bf(*ys.add(o)))));
}

/// `glm_silu_mul` on the joined shared-expert gate | up rows: out[r][i] = bf16(bf16(silu(gu[r][i])) * gu[r][n + i]), the
/// same per-element arithmetic. grid = ceil(rows * n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_silu_mul2(out: *mut u16, gu: *const u16, rows: u32, n: u32) {
    let i = bid_x() * 256 + tid_x();
    if i < rows * n {
        let (r, c) = ((i / n) as usize, (i % n) as usize);
        let gv = bf(*gu.add(r * 2 * n as usize + c));
        *out.add(i as usize) = tb(rb(gv / (1.0 + exp_det(-gv))) * bf(*gu.add(r * 2 * n as usize + n as usize + c)));
    }
}

// ---- MLA scores of sparse rows with the query in registers ----------------------------------------------------------------
// glm_bgemm_f4 with a list (rows past 2,048 keys) loads the row's 64 x 576 query (74 KB) again for every 32 keys (64 times a
// row). Here a block takes SC2_KPB keys of one row and keeps the query's mma A fragments in registers (warp w: heads 16 w ..
// 16 w + 15); each score is the same chain of mma.m16n8k16 steps over the 576 dims in the same order (k-tiles of 64, four
// k16 steps each) from the same bf16 operands, so it has glm_bgemm_f4's bits. B = the gathered latent rows, staged as there.
const SC2_WP: u32 = 144;
const SC2_ST: u32 = 3;
pub const SC2_KPB: u32 = 512;
/// Dynamic shared memory of glm_attn_sc2: SC2_ST stages of 32 keys x 64 dims.
pub const SC2_SMEM: u32 = SC2_ST * 32 * SC2_WP;

#[inline(always)]
unsafe fn sc2_load(st: Shared<u8>, lat: *const u16, list: *const i32, key0: u32, step: u32) {
    let t = tid_x();
    let kt = step / 9;
    let kk = step % 9;
    let r = t >> 2;
    let idx = *list.add((key0 + kt * 32 + r) as usize) as usize;
    unroll!(i in 2 => {
        let cc = (t & 3) + 4 * i as u32;
        cp_async_16(st.byte_add(r * SC2_WP + cc * 16).addr(), lat.add(idx * LATW + (kk * 64 + cc * 8) as usize) as *const u8);
    });
}

/// For row b = grid z: c[b * sc + h * ldc + j] f32 = q'[b * sa + h * 576 ..] . lat[list[b * sl + j]] for the 64 heads and the
/// keys j = SC2_KPB * grid x .. + SC2_KPB. grid = (2048 / SC2_KPB, 1, rows), block = 128, smem = SC2_SMEM.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_attn_sc2(c: *mut f32, q: *const u16, lat: *const u16, list: *const i32, ldc: u32, sa: u32, sc: u32,
    sl: u32) {
    let smem: Shared<u8> = dyn_base();
    let b = bid_z() as usize;
    let q = q.add(b * sa as usize);
    let c = c.add(b * sc as usize);
    let list = list.add(b * sl as usize);
    let key0 = bid_x() * SC2_KPB;
    let w = warp_id();
    let l = lane();
    let (g, t4) = (l >> 2, l & 3);
    // the query's A fragments: 36 k16 steps of heads 16 w + g (a0, a2) and 16 w + g + 8 (a1, a3)
    let mut af = [[0u32; 4]; 36];
    let r0 = q.add((16 * w + g) as usize * LATW);
    let r1 = q.add((16 * w + g + 8) as usize * LATW);
    unroll!(ks in 32 => {
        let kc = ks * 16 + 2 * t4 as usize;
        af[ks] = [*(r0.add(kc) as *const u32), *(r1.add(kc) as *const u32), *(r0.add(kc + 8) as *const u32), *(r1.add(kc + 8) as *const u32)];
    });
    unroll!(j in 4 => {
        let ks = 32 + j;
        let kc = ks * 16 + 2 * t4 as usize;
        af[ks] = [*(r0.add(kc) as *const u32), *(r1.add(kc) as *const u32), *(r0.add(kc + 8) as *const u32), *(r1.add(kc + 8) as *const u32)];
    });
    let steps = (SC2_KPB / 32) * 9;
    let mut s = 0;
    while s < SC2_ST - 1 {
        sc2_load(smem.byte_add(s * 32 * SC2_WP), lat, list, key0, s);
        cp_async_commit();
        s += 1;
    }
    let mut acc = [[0.0f32; 4]; 4];
    let mut step = 0;
    let mut kt2 = 0;
    while kt2 < SC2_KPB / 32 {
        // the 9 k-tiles of 64 dims of this group of 32 keys (unrolled: the fragments' index is a constant)
        unroll!(kk in [0, 1, 2, 3, 4, 5, 6, 7, 8] => {
            cp_async_wait::<{ SC2_ST - 2 }>();
            sync_threads();
            let pf = step + SC2_ST - 1;
            if pf < steps {
                sc2_load(smem.byte_add((pf % SC2_ST) * 32 * SC2_WP), lat, list, key0, pf);
            }
            cp_async_commit();
            let st = smem.byte_add((step % SC2_ST) * 32 * SC2_WP);
            unroll!(ks in 4 => {
                let kc2 = ks as u32 * 2;
                let a = af[kk * 4 + ks];
                unroll!(nt in 4 => {
                    let bfr = ldmatrix_x2(st.byte_add((nt as u32 * 8 + (l & 7)) * SC2_WP + (kc2 + ((l >> 3) & 1)) * 16).addr());
                    mma_bf16_16816(&mut acc[nt], a, bfr);
                });
            });
            step += 1;
        });
        let k0 = key0 + kt2 * 32;
        unroll!(nt in 4 => {
            unroll!(half in 2 => {
                let row = 16 * w + g + half as u32 * 8;
                let col = k0 + nt as u32 * 8 + 2 * t4;
                let p = c.add(row as usize * ldc as usize + col as usize);
                *p = acc[nt][half * 2];
                *p.add(1) = acc[nt][half * 2 + 1];
            });
            acc[nt] = [0.0; 4];
        });
        kt2 += 1;
    }
    cp_async_wait_all();
}

// ---- MLA output with 64 dims a block -------------------------------------------------------------------------------------
// glm_attn_out takes 32 of the 512 dims a block, so the row's 64 x 2,048 probabilities are read by 16 blocks. Here a block
// takes 64 dims (8 blocks a row): warp w = heads 16 w .. 16 w + 15 (one m tile), eight n8 tiles. Every output element is the
// same chain of mma.m16n8k16 steps over the keys in order (tiles of 64, four k16 steps each) from the same fragments
// (p by ldmatrix_x4, latent by ldmatrix_x2_trans), so it has glm_attn_out's bits.
const AO2_BP: u32 = 144;
const AO2_ST: u32 = 3;
/// Dynamic shared memory of glm_attn_out2: AO2_ST stages of (64 keys x 64 dims latent + 64 rows x 64 keys p).
pub const AO2_SMEM: u32 = AO2_ST * (64 * AO2_BP + 64 * 144);

#[inline(always)]
unsafe fn ao2_load(st: Shared<u8>, p: *const u16, lat: *const u16, list: *const i32, m: u32, nk: u32, ldp: u32, m0: u32, n0: u32,
    kt: u32) {
    let t = tid_x();
    let kr = t >> 1;
    let key = kt * 64 + kr;
    let live = key < nk;
    let idx = if !live { 0 } else if list.is_null() { key as usize } else { *list.add(key as usize) as usize };
    unroll!(i in 4 => {
        let cc = (t & 1) * 4 + i as u32;
        let d = st.byte_add(kr * AO2_BP + cc * 16).addr();
        if live {
            cp_async_16(d, lat.add(idx * LATW + (n0 + cc * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, lat as *const u8, 0);
        }
    });
    unroll!(i in 4 => {
        let r = i as u32 * 16 + (t >> 3);
        let cc = t & 7;
        let d = st.byte_add(64 * AO2_BP + r * 144 + cc * 16).addr();
        if m0 + r < m {
            cp_async_16(d, p.add((m0 + r) as usize * ldp as usize + (kt * 64 + cc * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, p as *const u8, 0);
        }
    });
}

/// glm_attn_out with 64 dims a block: grid = (8, ceil(m / 64), batches), block = 128, smem = AO2_SMEM; the same arguments.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_attn_out2(o: *mut u16, p: *const u16, lat: *const u16, list: *const i32, m: u32, nk: u32,
    kpad: u32, ldp: u32, ldo: u32, so: u32, sp: u32, sl: u32) {
    let smem: Shared<u8> = dyn_base();
    let b = bid_z() as usize;
    let p = p.add(b * sp as usize);
    let o = o.add(b * so as usize);
    let list = if list.is_null() { list } else { list.add(b * sl as usize) };
    let stage = 64 * AO2_BP + 64 * 144;
    let n0 = bid_x() * 64;
    let m0 = bid_y() * 64;
    let w = warp_id();
    let l = lane();
    let ktiles = kpad / 64;
    let mut acc = [[0.0f32; 4]; 8];
    let mut s = 0;
    while s < AO2_ST - 1 {
        if s < ktiles {
            ao2_load(smem.byte_add(s * stage), p, lat, list, m, nk, ldp, m0, n0, s);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<{ AO2_ST - 2 }>();
        sync_threads();
        let pf = kt + AO2_ST - 1;
        if pf < ktiles {
            ao2_load(smem.byte_add((pf % AO2_ST) * stage), p, lat, list, m, nk, ldp, m0, n0, pf);
        }
        cp_async_commit();
        let st = smem.byte_add((kt % AO2_ST) * stage);
        let at = st.byte_add(64 * AO2_BP);
        unroll!(ks in 4 => {
            let af = ldmatrix_x4(at.byte_add((w * 16 + (l & 15)) * 144 + (ks as u32 * 2 + (l >> 4)) * 16).addr());
            unroll!(nt in 8 => {
                let bfr = ldmatrix_x2_trans(st.byte_add((ks as u32 * 16 + (l & 15)) * AO2_BP + nt as u32 * 16).addr());
                mma_bf16_16816(&mut acc[nt], af, bfr);
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    unroll!(nt in 8 => {
        unroll!(half in 2 => {
            let row = m0 + w * 16 + g + half as u32 * 8;
            let col = n0 + nt as u32 * 8 + 2 * t4;
            if row < m {
                *(o.add(row as usize * ldo as usize + col as usize) as *mut u32) = bf16::pack2(acc[nt][half * 2], acc[nt][half * 2 + 1]);
            }
        });
    });
}

// ---- indexer scores with the rows' queries resident ----------------------------------------------------------------------
// glm_idx_score4 loads its 4 rows' 32 x 128 queries for every 32 keys (one-shot loads, no pipeline): 256 B a key and row of
// L2 traffic, the part of a prompt pass that grows with the position. Here a block keeps 2 rows' queries in shared memory
// and walks IX2_KT tiles of 32 keys with a 2-stage key pipeline. Every (row, key) is the same per-head mma chain over the
// 128 dims and the same ordered head sum as glm_idx_score4 (from the same fragments), so it has its bits.
const IX2_P: u32 = 272;
const IX2_RB: u32 = 2;
pub const IX2_KT: u32 = 8;
/// Dynamic shared memory of glm_idx_score2k: the queries (64 x 128), two key stages (32 x 128), the products (2 x 32 x 32 f32).
pub const IX2_SMEM: u32 = 64 * IX2_P + 2 * 32 * IX2_P + IX2_RB * 32 * 32 * 4;

#[inline(always)]
unsafe fn ix2_keys(st: Shared<u8>, key: *const u16, n0: u32) {
    let t = tid_x();
    let hr = t >> 2;
    unroll!(i in 4 => {
        let cc = (t & 3) * 4 + i as u32;
        cp_async_16(st.byte_add(hr * IX2_P + cc * 16).addr(), key.add((n0 + hr) as usize * ID + (cc * 8) as usize) as *const u8);
    });
}

/// The same arguments as glm_idx_score4. grid = (ceil((max pos + 1) / (32 IX2_KT)), ceil(rows / 2)), block = 128, smem = IX2_SMEM.
/// Key rows up to the tile's end must exist in `key` (as for glm_idx_score4).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_idx_score2k(isc: *mut f32, lds: u32, iq: *const u16, key: *const u16, hw: *const f32,
    pos: *const i32, rows: u32) {
    let smem: Shared<u8> = dyn_base();
    let r0 = bid_y() * IX2_RB;
    let nb = bid_x() * 32 * IX2_KT;
    let t = tid_x();
    let l = lane();
    let wn = warp_id();
    let rl = if r0 + IX2_RB <= rows { r0 + IX2_RB - 1 } else { rows - 1 };
    let pl = *pos.add(rl as usize);
    if nb as i32 > pl {
        return;
    }
    let at = smem;
    let kst = smem.byte_add(64 * IX2_P);
    let sp = smem.byte_add(64 * IX2_P + 2 * 32 * IX2_P).cast::<f32>();
    // the rows' queries, as glm_idx_score4 loads them (rows past `rows` zero)
    let hr = t >> 2;
    unroll!(i in 4 => {
        let cc = (t & 3) * 4 + i as u32;
        unroll!(rb in 2 => {
            let d = at.byte_add((rb as u32 * 32 + hr) * IX2_P + cc * 16).addr();
            if r0 + (rb as u32) < rows {
                cp_async_16(d, iq.add(((r0 as usize + rb) * IH + hr as usize) * ID + (cc * 8) as usize) as *const u8);
            } else {
                cp_async_16_zfill(d, iq as *const u8, 0);
            }
        });
    });
    // tiles of this block that have keys for its last row
    let mut nt = 0u32;
    while nt < IX2_KT && (nb + nt * 32) as i32 <= pl {
        nt += 1;
    }
    ix2_keys(kst, key, nb);
    cp_async_commit();
    let g = l >> 2;
    let t4 = l & 3;
    let mut ti = 0u32;
    while ti < nt {
        if ti + 1 < nt {
            ix2_keys(kst.byte_add(((ti + 1) & 1) * 32 * IX2_P), key, nb + (ti + 1) * 32);
        }
        cp_async_commit();
        cp_async_wait::<1>();
        sync_threads();
        let ks0 = kst.byte_add((ti & 1) * 32 * IX2_P);
        let mut acc = [[0.0f32; 4]; 4];
        unroll!(ks in 8 => {
            let bfr = ldmatrix_x2(ks0.byte_add((wn * 8 + (l & 7)) * IX2_P + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
            unroll!(mt in 4 => {
                let af = ldmatrix_x4(at.byte_add((mt as u32 * 16 + (l & 15)) * IX2_P + (ks as u32 * 2 + (l >> 4)) * 16).addr());
                mma_bf16_16816(&mut acc[mt], af, bfr);
            });
        });
        unroll!(mt in 4 => {
            unroll!(half in 2 => {
                let hrow = mt as u32 * 16 + g + half as u32 * 8;
                let col = wn * 8 + 2 * t4;
                sp.set(hrow * 32 + col, acc[mt][half * 2]);
                sp.set(hrow * 32 + col + 1, acc[mt][half * 2 + 1]);
            });
        });
        sync_threads();
        let rb = t >> 5;
        let col = t & 31;
        let r = r0 + rb;
        let j = nb + ti * 32 + col;
        if rb < IX2_RB && r < rows && j as i32 <= *pos.add(r as usize) {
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
        sync_threads();
        ti += 1;
    }
    cp_async_wait_all();
}

// ---- exact top-k with 8-bit radix passes ---------------------------------------------------------------------------------
// glm_topk finds the k-th largest order key bit by bit: 32 passes over the row's scores, two barriers each. Here the same
// threshold (the k-th largest key: the largest t with at least k keys >= t) comes from four 8-bit radix passes with a
// shared-memory histogram; the selection after it is glm_topk's, so the list (the k largest, ties to the lower position,
// ascending) is the same.
#[inline(always)]
unsafe fn sred_add(addr: u32, v: u32) {
    asm!("red.shared.add.u32 [{a}], {v};", a = in(reg32) addr, v = in(reg32) v, options(nostack));
}

/// The same arguments and output as glm_topk. grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_topk2(list: *mut i32, isc: *const f32, lds: u32, pos: *const i32) {
    let red: Shared<u32> = static_shared!(glm_topk2_red, u32, 128);
    let cg: Shared<u32> = static_shared!(glm_topk2_cg, u32, 1024);
    let ce: Shared<u32> = static_shared!(glm_topk2_ce, u32, 1024);
    let hist: Shared<u32> = static_shared!(glm_topk2_h, u32, 1024);
    let sel: Shared<u32> = static_shared!(glm_topk2_s, u32, 16);
    let r = bid_x() as usize;
    let t = tid_x();
    let n = (*pos.add(r) + 1) as u32;
    let k = TOPK as u32;
    if n <= k {
        return;
    }
    let sr = isc.add(r * lds as usize);
    let chunk = n.div_ceil(256);
    let j0 = (t * chunk).min(n);
    let j1 = ((t + 1) * chunk).min(n);
    // the k-th largest order key, 8 bits at a time
    let (mut prefix, mut mask, mut need) = (0u32, 0u32, k);
    unroll!(d in 4 => {
        let shift = 24 - 8 * d as u32;
        hist.set(t, 0);
        sync_threads();
        let mut j = j0;
        while j < j1 {
            let u = okey(*sr.add(j as usize));
            if (u & mask) == prefix {
                sred_add(hist.addr() + 4 * ((u >> shift) & 255), 1);
            }
            j += 1;
        }
        sync_threads();
        if t == 0 {
            let mut c = 0u32;
            let mut b = 255u32;
            loop {
                let h = hist.at(b);
                if c + h >= need || b == 0 {
                    break;
                }
                c += h;
                b -= 1;
            }
            sel.set(0, b);
            sel.set(1, need - c);
        }
        sync_threads();
        let b = sel.at(0);
        need = sel.at(1);
        prefix |= b << shift;
        mask |= 255 << shift;
        sync_threads();
    });
    let thr = prefix;
    // glm_topk's selection
    let (mut ng, mut ne) = (0u32, 0u32);
    let mut j = j0;
    while j < j1 {
        let u = okey(*sr.add(j as usize));
        ng += (u > thr) as u32;
        ne += (u == thr) as u32;
        j += 1;
    }
    cg.set(t, ng);
    ce.set(t, ne);
    let total_g = block_sum_u32(ng, red);
    let need = k - total_g;
    let (mut bg, mut be) = (0u32, 0u32);
    let mut i = 0u32;
    while i < t {
        bg += cg.at(i);
        be += ce.at(i);
        i += 1;
    }
    let mut o = bg + be.min(need);
    let out = list.add(r * TOPK);
    j = j0;
    while j < j1 {
        let u = okey(*sr.add(j as usize));
        if u > thr {
            *out.add(o as usize) = j as i32;
            o += 1;
        } else if u == thr {
            if be < need {
                *out.add(o as usize) = j as i32;
                o += 1;
            }
            be += 1;
        }
        j += 1;
    }
}
