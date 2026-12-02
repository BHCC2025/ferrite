//! Inkling-2-Small prompt-path forms of the short convolutions and the small f32 GEMMs, each output computed with exactly
//! the arithmetic of the serial / reference kernel it replaces (so the bits are the same), but parallel over rows:
//! - `inks_sconv_par` / `inks_sconv_dyn_par`: the 4-tap convolutions are FIRs over the INPUT rows (the state is the last
//!   three input rows, not outputs), so every (row, channel) is independent: the fma chain of `ink_sconv` /
//!   `inks_sconv_dyn` per element, then `inks_sconv_state` moves the last three input rows into the state.
//! - `inks_sgemm`: c[m][n] = sum_k a[m][k] w[n][k] as one fma chain over k = 0, 1, .. from 0.0 per output (the order of
//!   `inks_gemm`), register-tiled.
use crate::*;
use kcommon::smem::Shared;
use kcommon::*;

const S5: f32 = 2.236068;

/// Input row j of channel ch for a convolution over rows 0.. with the 3-row state ([3][c], oldest first): rows < 0 come
/// from the state.
#[inline(always)]
unsafe fn conv_in(x: *const u16, ldx: u32, state: *const f32, c: u32, ch: u32, j: i32) -> f32 {
    if j >= 0 { bf(*x.add((j as u32 * ldx + ch) as usize)) } else { *state.add(((j + 3) as u32 * c + ch) as usize) }
}

/// `ink_sconv` (static taps, + residual, / sqrt 5), one thread a (row, channel). With spec the input rows are staged
/// after the state rows as `ink_sconv` does; without, call `inks_sconv_state` afterwards. grid = (ceil(c / 256), rows),
/// block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_sconv_par(out: *mut u16, ldo: u32, x: *const u16, ldx: u32, w: *const u16, state: *mut f32, c: u32,
    spec: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let ch = bid_x() * 256 + tid_x();
    let t = bid_y();
    if ch >= c {
        return;
    }
    let w0 = bf(*w.add(ch as usize * 4));
    let w1 = bf(*w.add(ch as usize * 4 + 1));
    let w2 = bf(*w.add(ch as usize * 4 + 2));
    let w3 = bf(*w.add(ch as usize * 4 + 3));
    let ti = t as i32;
    let r0 = conv_in(x, ldx, state, c, ch, ti - 3);
    let r1 = conv_in(x, ldx, state, c, ch, ti - 2);
    let r2 = conv_in(x, ldx, state, c, ch, ti - 1);
    let xv = bf(*x.add((t * ldx + ch) as usize));
    if spec != 0 {
        *state.add(((3 + t) * c + ch) as usize) = xv;
    }
    let acc = math::fma(w3, xv, math::fma(w2, r2, math::fma(w1, r1, w0 * r0)));
    *out.add((t * ldo + ch) as usize) = tb((acc + xv) / S5);
}

/// `inks_sconv_dyn` (static + per-row dynamic taps of head ch / 128, (sum + x) / 3), one thread a (row, channel); state
/// as `inks_sconv_par`. grid = (ceil(c / 256), rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_sconv_dyn_par(out: *mut u16, ldo: u32, x: *const u16, ldx: u32, stat: *const u16, dw: *const u16,
    ldw: u32, state: *mut f32, c: u32, spec: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let ch = bid_x() * 256 + tid_x();
    let t = bid_y();
    if ch >= c {
        return;
    }
    let head = ch / 128;
    let s0 = bf(*stat.add(ch as usize));
    let s1 = bf(*stat.add((c + ch) as usize));
    let s2 = bf(*stat.add((2 * c + ch) as usize));
    let s3 = bf(*stat.add((3 * c + ch) as usize));
    let ti = t as i32;
    let r0 = conv_in(x, ldx, state, c, ch, ti - 3);
    let r1 = conv_in(x, ldx, state, c, ch, ti - 2);
    let r2 = conv_in(x, ldx, state, c, ch, ti - 1);
    let xv = bf(*x.add((t * ldx + ch) as usize));
    let dp = dw.add((t * ldw + head * 4) as usize);
    if spec != 0 {
        *state.add(((3 + t) * c + ch) as usize) = xv;
    }
    let y = xv * (s0 + bf(*dp)) + r2 * (s1 + bf(*dp.add(1))) + r1 * (s2 + bf(*dp.add(2))) + r0 * (s3 + bf(*dp.add(3)));
    *out.add((t * ldo + ch) as usize) = tb((y + xv) / 3.0);
}

/// The state after `nt` input rows (non-speculative): state[k] = input row nt - 3 + k (from the old state when < 0).
/// grid = ceil(c / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_sconv_state(x: *const u16, ldx: u32, state: *mut f32, nt: u32, c: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let ch = bid_x() * 256 + tid_x();
    if ch >= c {
        return;
    }
    let n = nt as i32;
    let v0 = conv_in(x, ldx, state, c, ch, n - 3);
    let v1 = conv_in(x, ldx, state, c, ch, n - 2);
    let v2 = conv_in(x, ldx, state, c, ch, n - 1);
    *state.add(ch as usize) = v0;
    *state.add((c + ch) as usize) = v1;
    *state.add((2 * c + ch) as usize) = v2;
}

/// Register-tiled f32 GEMM with `inks_gemm`'s per-output order: c[m][n] = fma chain over k ascending from 0.0 of
/// a[m][k] * w[n][k] (a bf16 rows lda apart, w bf16 [n][k]); c bf16 (out_f32 0) or f32, rows ldc apart. Block tile
/// BM x BN, k steps of 16, 256 threads of TM x TN outputs. grid = (ceil(n / BN), ceil(m / BM)), block = 256,
/// static smem.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_body<const BM: u32, const BN: u32, const TM: usize, const TN: usize>(c: *mut u8, ldc: u32, out_f32: u32, a: *const u16,
    lda: u32, w: *const u16, m: u32, n: u32, k: u32, sa: Shared<f32>, sw: Shared<f32>) {
    const BK: u32 = 16;
    let (n0, m0) = (bid_x() * BN, bid_y() * BM);
    let t = tid_x();
    let tx = t % (BN / TN as u32);
    let ty = t / (BN / TN as u32);
    let mut acc = [[0.0f32; TN]; TM];
    let mut k0 = 0u32;
    while k0 < k {
        // tiles transposed (k-major): sa[kk][row], sw[kk][col]; outside the matrix 0.0 (as inks_gemm)
        let mut e = t;
        while e < BM * BK {
            let (r, kk) = (e / BK, e % BK);
            let v = if m0 + r < m && k0 + kk < k { bf(*a.add((m0 + r) as usize * lda as usize + (k0 + kk) as usize)) } else { 0.0 };
            sa.set(kk * BM + r, v);
            e += 256;
        }
        let mut e = t;
        while e < BN * BK {
            let (r, kk) = (e / BK, e % BK);
            let v = if n0 + r < n && k0 + kk < k { bf(*w.add((n0 + r) as usize * k as usize + (k0 + kk) as usize)) } else { 0.0 };
            sw.set(kk * BN + r, v);
            e += 256;
        }
        sync_threads();
        let mut kk = 0u32;
        while kk < BK {
            let mut av = [0.0f32; TM];
            let mut wv = [0.0f32; TN];
            kcommon::unroll!(i in 8 => {
                if i < TM {
                    av[i] = sa.at(kk * BM + ty * TM as u32 + i as u32);
                }
            });
            kcommon::unroll!(j in 8 => {
                if j < TN {
                    wv[j] = sw.at(kk * BN + tx * TN as u32 + j as u32);
                }
            });
            kcommon::unroll!(i in 8 => {
                if i < TM {
                    kcommon::unroll!(j in 8 => {
                        if j < TN {
                            acc[i][j] = math::fma(av[i], wv[j], acc[i][j]);
                        }
                    });
                }
            });
            kk += 1;
        }
        sync_threads();
        k0 += BK;
    }
    kcommon::unroll!(i in 8 => {
        if i < TM {
            kcommon::unroll!(j in 8 => {
                if j < TN {
                    let (r, col) = (m0 + ty * TM as u32 + i as u32, n0 + tx * TN as u32 + j as u32);
                    if r < m && col < n {
                        if out_f32 != 0 {
                            *(c as *mut f32).add(r as usize * ldc as usize + col as usize) = acc[i][j];
                        } else {
                            *(c as *mut u16).add(r as usize * ldc as usize + col as usize) = tb(acc[i][j]);
                        }
                    }
                }
            });
        }
    });
}

/// `inks_sgemm` with 128 x 128 block tiles (8 x 8 a thread): wide outputs (router, wr).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_sgemm_wide(c: *mut u8, ldc: u32, out_f32: u32, a: *const u16, lda: u32, w: *const u16, m: u32, n: u32,
    k: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let sa: Shared<f32> = static_shared!(sgw_a, f32, 16 * 128 * 4);
    let sw: Shared<f32> = static_shared!(sgw_w, f32, 16 * 128 * 4);
    sgemm_body::<128, 128, 8, 8>(c, ldc, out_f32, a, lda, w, m, n, k, sa, sw);
}

/// `inks_sgemm` with 64 x 32 block tiles (2 x 4 a thread): narrow outputs (sink, dynamic conv taps).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_sgemm_narrow(c: *mut u8, ldc: u32, out_f32: u32, a: *const u16, lda: u32, w: *const u16, m: u32,
    n: u32, k: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let sa: Shared<f32> = static_shared!(sgn_a, f32, 16 * 64 * 4);
    let sw: Shared<f32> = static_shared!(sgn_w, f32, 16 * 32 * 4);
    sgemm_body::<64, 32, 2, 4>(c, ldc, out_f32, a, lda, w, m, n, k, sa, sw);
}

/// `inks_gemm`'s per-output order (one fma chain over k ascending from 0.0) as a double-buffered SGEMM for wide outputs:
/// 128 x 128 block tiles, k steps of 16 (k % 16 == 0), 16-byte global loads prefetched into registers during the
/// current step, the tiles transposed into shared memory as f32, 8 x 8 outputs a thread read as float4 pairs.
/// grid = (ceil(n / 128), ceil(m / 128)), block = 256, static smem 32 KB.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_sgemm2(c: *mut u8, ldc: u32, out_f32: u32, a: *const u16, lda: u32, w: *const u16, m: u32, n: u32,
    k: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    const BM: u32 = 128;
    const BK: u32 = 16;
    const LDS: u32 = 132; // 128 + 4 (f32), 16-byte aligned rows
    let sa: Shared<f32> = static_shared!(sg2_a, f32, 2 * 16 * 132 * 4);
    let sw: Shared<f32> = static_shared!(sg2_w, f32, 2 * 16 * 132 * 4);
    let (n0, m0) = (bid_x() * BM, bid_y() * BM);
    let t = tid_x();
    let (tx, ty) = (t % 16, t / 16);
    // loader: row t / 2 of the tile, k half (t % 2) * 8: one 16-byte load from A and one from W a step
    let (lr, lk) = (t / 2, (t % 2) * 8);
    let a_ok = m0 + lr < m;
    let w_ok = n0 + lr < n;
    let ap = a.add(((if a_ok { m0 + lr } else { 0 }) * lda + lk) as usize) as *const [u32; 4];
    let wp = w.add(((if w_ok { n0 + lr } else { 0 }) * k + lk) as usize) as *const [u32; 4];
    let load = |k0: u32| -> ([u32; 4], [u32; 4]) {
        let va = if a_ok { *ap.byte_add((k0 * 2) as usize) } else { [0u32; 4] };
        let vw = if w_ok { *wp.byte_add((k0 * 2) as usize) } else { [0u32; 4] };
        (va, vw)
    };
    let store = |buf: u32, va: [u32; 4], vw: [u32; 4]| {
        let (fa, fw) = (bf16::unpack8(va), bf16::unpack8(vw));
        kcommon::unroll!(j in 8 => {
            sa.set((buf * BK + lk + j as u32) * LDS + lr, fa[j]);
            sw.set((buf * BK + lk + j as u32) * LDS + lr, fw[j]);
        });
    };
    let mut acc = [[0.0f32; 8]; 8];
    let nk = k / BK;
    let (va, vw) = load(0);
    store(0, va, vw);
    sync_threads();
    let mut kt = 0u32;
    while kt < nk {
        let buf = kt & 1;
        let mut nxt = ([0u32; 4], [0u32; 4]);
        if kt + 1 < nk {
            nxt = load((kt + 1) * BK);
        }
        let mut kk = 0u32;
        while kk < BK {
            let ar = sa.add((buf * BK + kk) * LDS + ty * 8);
            let wr = sw.add((buf * BK + kk) * LDS + tx * 8);
            let a0 = <[f32; 4] as kcommon::smem::SmemIo>::lds(ar.addr());
            let a1 = <[f32; 4] as kcommon::smem::SmemIo>::lds(ar.add(4).addr());
            let w0 = <[f32; 4] as kcommon::smem::SmemIo>::lds(wr.addr());
            let w1 = <[f32; 4] as kcommon::smem::SmemIo>::lds(wr.add(4).addr());
            let av = [a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]];
            let wv = [w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3]];
            kcommon::unroll!(i in 8 => {
                kcommon::unroll!(j in 8 => {
                    acc[i][j] = math::fma(av[i], wv[j], acc[i][j]);
                });
            });
            kk += 1;
        }
        if kt + 1 < nk {
            store(buf ^ 1, nxt.0, nxt.1);
        }
        sync_threads();
        kt += 1;
    }
    kcommon::unroll!(i in 8 => {
        kcommon::unroll!(j in 8 => {
            let (r, col) = (m0 + ty * 8 + i as u32, n0 + tx * 8 + j as u32);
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
