//! Prompt (prefill) GEMM for fe-q4: bf16 tensor cores, C[M][N] (f32) = scale * A[M][K] (bf16) . W[N][K]^T (+ C).
//! The main loop is k-core gemm.rs (tile 128x128x32, 8 warps, 3-stage cp.async, swizzled ldmatrix), copied; only
//! the epilogue differs (f32 out, scale, accumulate). Each C element sums K in the same order whatever M is and
//! wherever its row sits in the tile, so rows are independent (chunk invariance).
//! Requirements: K % 32 == 0, lda in elements, rows 16-byte aligned. M and N edges are zero-filled.
use kcommon::mma::*;
use kcommon::smem::{dyn_base, Shared};
use kcommon::*;

const BM: u32 = 128;
const BN: u32 = 128;
const BK: u32 = 32;
const STAGES: u32 = 3;
const TILE_BYTES: u32 = BM * BK * 2; // 8 KB (A and W tiles are the same size)
pub const GEMM_SMEM: u32 = STAGES * 2 * TILE_BYTES; // 48 KB

/// Byte offset of 16-byte chunk `c` (0..4) of row `r` inside a [rows][32] bf16 tile, swizzled.
#[inline(always)]
fn swz(r: u32, c: u32) -> u32 {
    r * 64 + ((c ^ ((r >> 1) & 3)) << 4)
}

#[inline(always)]
unsafe fn load_tile(dst: Shared<u8>, src: *const u16, ld: u32, row0: u32, rows: u32, k0: u32) {
    // 128 rows x 4 chunks = 512 chunks over 256 threads.
    let t = tid_x();
    let mut i = t;
    while i < 512 {
        let r = i >> 2;
        let c = i & 3;
        let gr = row0 + r;
        let d = dst.byte_add(swz(r, c)).addr();
        if gr < rows {
            cp_async_16(d, src.add((gr as usize) * ld as usize + (k0 + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, src as *const u8, 0);
        }
        i += 256;
    }
}

/// The block's 128x128 tile of A . W^T: this warp's 64x32 accumulators (4 m16 x 4 n8 fragments).
/// grid = (ceil(M/128), ceil(N/128)): M tiles run fastest, so the blocks resident at once share a few weight
/// tiles (each weight byte comes from DRAM about once).
#[inline(always)]
unsafe fn mainloop(a: *const u16, w: *const u16, m: u32, n: u32, k: u32, lda: u32, m0: u32, n0: u32)
    -> [[[f32; 4]; 4]; 4] {
    let smem: Shared<u8> = dyn_base();
    let wid = warp_id();
    let l = lane();
    let wm = wid >> 2; // 0..2
    let wn = wid & 3; // 0..4
    let ktiles = k / BK;

    let mut acc = [[[0.0f32; 4]; 4]; 4];

    // prologue
    let mut s = 0;
    while s < STAGES - 1 {
        if s < ktiles {
            let st = smem.byte_add(s * 2 * TILE_BYTES);
            load_tile(st, a, lda, m0, m, s * BK);
            load_tile(st.byte_add(TILE_BYTES), w, k, n0, n, s * BK);
        }
        cp_async_commit();
        s += 1;
    }

    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<{ STAGES - 2 }>();
        sync_threads();
        // prefetch tile kt + STAGES - 1 into the stage consumed at kt - 1
        let pf = kt + STAGES - 1;
        if pf < ktiles {
            let st = smem.byte_add((pf % STAGES) * 2 * TILE_BYTES);
            load_tile(st, a, lda, m0, m, pf * BK);
            load_tile(st.byte_add(TILE_BYTES), w, k, n0, n, pf * BK);
        }
        cp_async_commit();

        let sa = smem.byte_add((kt % STAGES) * 2 * TILE_BYTES);
        let sw = sa.byte_add(TILE_BYTES);
        kcommon::unroll!(ks in 2 => {
            let kc2 = ks as u32 * 2;
            let mut af = [[0u32; 4]; 4];
            kcommon::unroll!(mt in 4 => {
                let r = wm * 64 + mt as u32 * 16 + (l & 15);
                af[mt] = ldmatrix_x4(sa.byte_add(swz(r, kc2 + (l >> 4))).addr());
            });
            let mut bf = [[0u32; 2]; 4];
            kcommon::unroll!(p in 2 => {
                let r = wn * 32 + (2 * p as u32 + (l >> 4)) * 8 + (l & 7);
                let v = ldmatrix_x4(sw.byte_add(swz(r, kc2 + ((l >> 3) & 1))).addr());
                bf[2 * p] = [v[0], v[1]];
                bf[2 * p + 1] = [v[2], v[3]];
            });
            kcommon::unroll!(mt in 4 => {
                kcommon::unroll!(nt in 4 => {
                    mma_bf16_16816(&mut acc[mt][nt], af[mt], bf[nt]);
                });
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    acc
}

/// grid = (ceil(M/128), ceil(N/128)), block = 256, smem = GEMM_SMEM. c f32 [M][ldc]; acc != 0: c += scale * A W^T.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gemm_bf16f(c: *mut f32, a: *const u16, w: *const u16, m: u32, n: u32, k: u32,
    lda: u32, ldc: u32, scale: f32, acc_in: u32) {
    let m0 = bid_x() * BM;
    let n0 = bid_y() * BN;
    let acc = mainloop(a, w, m, n, k, lda, m0, n0);
    let l = lane();
    let wm = warp_id() >> 2;
    let wn = warp_id() & 3;
    let g = l >> 2;
    let t4 = l & 3;
    kcommon::unroll!(mt in 4 => {
        kcommon::unroll!(half in 2 => {
            let row = m0 + wm * 64 + mt as u32 * 16 + g + half as u32 * 8;
            if row < m {
                kcommon::unroll!(nt in 4 => {
                    let col = n0 + wn * 32 + nt as u32 * 8 + 2 * t4;
                    let off = row as usize * ldc as usize + col as usize;
                    kcommon::unroll!(e in 2 => {
                        if col + (e as u32) < n {
                            let v = scale * acc[mt][nt][half * 2 + e];
                            let p = c.add(off + e);
                            *p = if acc_in != 0 { *p + v } else { v };
                        }
                    });
                });
            }
        });
    });
}

/// dst bf16 [rows][cols] (stride ldd) = round(src f32 [rows][cols] (stride lds)). grid = (ceil(cols/256), rows).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_to_bf16(dst: *mut u16, ldd: u32, src: *const f32, lds: u32, cols: u32) {
    let i = bid_x() * 256 + tid_x();
    let r = bid_y() as usize;
    if i < cols {
        *dst.add(r * ldd as usize + i as usize) = bf16::from_f32(*src.add(r * lds as usize + i as usize));
    }
}

/// Grouped q4_gemm_bf16f over row tiles of several weight matrices in one launch: tile t = (e, row0, m) from
/// tiles[3 t ..]: c[row0 ..][:] = scale * a[row0 ..] W_e^T with W_e = w + e * wstride, m <= 128 rows. Each tile runs
/// q4_gemm_bf16f's arithmetic (same bits as one launch per matrix). grid = (ntiles, ceil(N/128)), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_gemm_bf16f_grp(c: *mut f32, a: *const u16, w: *const u16, tiles: *const u32, n: u32,
    k: u32, lda: u32, ldc: u32, wstride: u64, scale: f32) {
    let tp = tiles.add(3 * bid_x() as usize);
    let e = *tp;
    let row0 = *tp.add(1);
    let m = *tp.add(2);
    let n0 = bid_y() * BN;
    let a = a.add(row0 as usize * lda as usize);
    let w = w.add(e as usize * wstride as usize);
    let c = c.add(row0 as usize * ldc as usize);
    let acc = mainloop(a, w, m, n, k, lda, 0, n0);
    let l = lane();
    let wm = warp_id() >> 2;
    let wn = warp_id() & 3;
    let g = l >> 2;
    let t4 = l & 3;
    kcommon::unroll!(mt in 4 => {
        kcommon::unroll!(half in 2 => {
            let row = wm * 64 + mt as u32 * 16 + g + half as u32 * 8;
            if row < m {
                kcommon::unroll!(nt in 4 => {
                    let col = n0 + wn * 32 + nt as u32 * 8 + 2 * t4;
                    let off = row as usize * ldc as usize + col as usize;
                    kcommon::unroll!(ee in 2 => {
                        if col + (ee as u32) < n {
                            *c.add(off + ee) = scale * acc[mt][nt][half * 2 + ee];
                        }
                    });
                });
            }
        });
    });
}

/// QSA indexer scores for prompt rows on tensor cores: q bf16 [rows][4][128] (rows of the GEMM = rows * 4),
/// pooled bf16 [G][128]: score[r][b] = scale * sum_h relu(q[r][h] . pooled[b]) for b < (pos0 + r + 1) / kp, -inf for
/// the rest up to ld. A token's 4 head rows sit in one 4-row group of the tile (lane bits 2-3), summed by shuffles;
/// rows are independent. grid = (ceil(rows * 4 / 128), ceil(ld / 128)), block 256, smem GEMM_SMEM.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4_idx_score_tc(score: *mut f32, q: *const u16, pooled: *const u16, rows: u32, pos0: u32,
    kp: u32, ld: u32, scale: f32) {
    let m = rows * 4;
    let m0 = bid_x() * BM;
    let n0 = bid_y() * BN;
    let acc = mainloop(q, pooled, m, ld, 128, 128, m0, n0);
    let l = lane();
    let wm = warp_id() >> 2;
    let wn = warp_id() & 3;
    let g = l >> 2;
    let t4 = l & 3;
    kcommon::unroll!(mt in 4 => {
        kcommon::unroll!(half in 2 => {
            let row = m0 + wm * 64 + mt as u32 * 16 + g + half as u32 * 8;
            kcommon::unroll!(nt in 4 => {
                kcommon::unroll!(e in 2 => {
                    let v = acc[mt][nt][half * 2 + e];
                    let mut s = if v > 0.0 { v } else { 0.0 };
                    s += warp::shfl_xor(s, 4);
                    s += warp::shfl_xor(s, 8);
                    let col = n0 + wn * 32 + nt as u32 * 8 + 2 * t4 + e as u32;
                    if (g & 3) == 0 && row < m && col < ld {
                        let r = row >> 2;
                        let nv = (pos0 + r + 1) / kp;
                        *score.add(r as usize * ld as usize + col as usize) = if col < nv { s * scale } else { f32::NEG_INFINITY };
                    }
                });
            });
        });
    });
}
