//! Prompt-row hc up GEMM fused with the mix: fe-q4's q4_gemm_bf16f (gate = lo_b . W_up^T, K = 256) followed by
//! q4_hc_mix_r, without the f32 gate [rows][4 d] round trip. A block's 128 tile columns are the 4 streams x 32 columns
//! (tile column c = W_up row (c / 32) d + 32 blockIdx.y + c % 32), so warp column wn holds stream wn; each gate element
//! is q4_gemm_bf16f's main loop arithmetic (copied, only the W row map differs), and the epilogue is q4_hc_mix_r's
//! expression with its stream order. Bit-equal to q4_gemm_bf16f + q4_hc_mix_r with flags = 0.
//! flags (reference bf16 rounding points, off = fe-q4's current bits): 1 = gate, 2 = xn, 4 = sigmoid, 8 = xn * sigmoid,
//! 16 = the mean u. 31 = the reference. 32 = res stored as bf16 [rows][4][d] u16.
use kcommon::mma::*;
use kcommon::smem::{dyn_base, Shared};
use kcommon::*;

const BM: u32 = 128;
const BK: u32 = 32;
const STAGES: u32 = 3;
const TILE_BYTES: u32 = BM * BK * 2;
/// Dynamic smem of q4f_hc_upmix: the epilogue's terms [128 rows][4][32] f32 (the main loop uses 48 KB of it).
pub const HU_SMEM: u32 = 128 * 4 * 32 * 4;

#[inline(always)]
fn swz(r: u32, c: u32) -> u32 {
    r * 64 + ((c ^ ((r >> 1) & 3)) << 4)
}

/// 128 rows of [.][k] bf16 (row map: A rows row0 + r; W rows (r / 32) d + c0 + r % 32), k-tile k0.
#[inline(always)]
unsafe fn load_tile(dst: Shared<u8>, src: *const u16, ld: u32, row0: u32, rows: u32, k0: u32, wmap: bool, d: u32, c0: u32) {
    let t = tid_x();
    let mut i = t;
    while i < 512 {
        let r = i >> 2;
        let c = i & 3;
        let gr = if wmap { (r >> 5) * d + c0 + (r & 31) } else { row0 + r };
        let dd = dst.byte_add(swz(r, c)).addr();
        if gr < rows {
            cp_async_16(dd, src.add((gr as usize) * ld as usize + (k0 + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(dd, src as *const u8, 0);
        }
        i += 256;
    }
}

#[inline(always)]
fn rbf(v: f32, on: bool) -> f32 {
    if on { bf16::round(v) } else { v }
}

/// grid = (ceil(rows / 128), d / 32), block 256, dynamic smem HU_SMEM. lo_b bf16 [rows][k] (stride k), wup bf16
/// [4 d][k], res f32 [rows][4][d], inv [rows * 4], w [4 d] (the hc norm weight), mixed [rows][ldm]. k % 32 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_hc_upmix(mixed: *mut f32, ldm: u32, lo_b: *const u16, wup: *const u16, m: u32, k: u32,
    d: u32, res: *const f32, inv: *const f32, w: *const f32, flags: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let smem: Shared<u8> = dyn_base();
    let wid = warp_id();
    let l = lane();
    let wm = wid >> 2;
    let wn = wid & 3;
    let m0 = bid_x() * BM;
    let c0 = bid_y() * 32;
    let n = 4 * d;
    let ktiles = k / BK;
    let mut acc = [[[0.0f32; 4]; 4]; 4];
    let mut s = 0;
    while s < STAGES - 1 {
        if s < ktiles {
            let st = smem.byte_add(s * 2 * TILE_BYTES);
            load_tile(st, lo_b, k, m0, m, s * BK, false, d, c0);
            load_tile(st.byte_add(TILE_BYTES), wup, k, 0, n, s * BK, true, d, c0);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<{ STAGES - 2 }>();
        sync_threads();
        let pf = kt + STAGES - 1;
        if pf < ktiles {
            let st = smem.byte_add((pf % STAGES) * 2 * TILE_BYTES);
            load_tile(st, lo_b, k, m0, m, pf * BK, false, d, c0);
            load_tile(st.byte_add(TILE_BYTES), wup, k, 0, n, pf * BK, true, d, c0);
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
    // epilogue: terms t[s] = xn * sigmoid(gate) to smem [128][4][32], then the ordered sum over s
    let tm: Shared<f32> = smem.cast();
    let g = l >> 2;
    let t4 = l & 3;
    let t = tid_x();
    let (fg, fx, fm, fp) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0, flags & 8 != 0);
    sync_threads();
    kcommon::unroll!(mt in 4 => {
        kcommon::unroll!(half in 2 => {
            let rl = wm * 64 + mt as u32 * 16 + g + half as u32 * 8;
            let row = m0 + rl;
            if row < m {
                let iv = *inv.add((row * 4 + wn) as usize);
                kcommon::unroll!(nt in 4 => {
                    kcommon::unroll!(e in 2 => {
                        let ii = nt as u32 * 8 + 2 * t4 + e as u32;
                        let i = c0 + ii;
                        let gv = rbf(1.0f32 * acc[mt][nt][half * 2 + e], fg);
                        let o = ((row * 4 + wn) * d + i) as usize;
                        let xv = if flags & 32 != 0 { bf16::to_f32(*(res as *const u16).add(o)) } else { *res.add(o) };
                        let xn = rbf(xv * iv * *w.add((wn * d + i) as usize), fx);
                        let sg = rbf(1.0 / (1.0 + math::exp(-gv)), fm);
                        tm.set((rl * 4 + wn) * 32 + ii, rbf(xn * sg, fp));
                    });
                });
            }
        });
    });
    sync_threads();
    kcommon::unroll!(j in 16 => {
        let idx = t + 256 * j as u32;
        let rl = idx >> 5;
        let ii = idx & 31;
        let row = m0 + rl;
        if row < m {
            let mut a = 0.0f32;
            kcommon::unroll!(s in 4 => {
                a += tm.at((rl * 4 + s as u32) * 32 + ii);
            });
            let u = a / 4.0;
            *mixed.add(row as usize * ldm as usize + (c0 + ii) as usize) = if flags & 16 != 0 { bf16::round(u) } else { u };
        }
    });
}

// q4f_hc_down: fe-q4's hc down GEMM and inject GEMM (two q4_gemm_bf16f launches over the same bf16 normalised streams,
// N = 256 and N = 4, scale 1 / 4) in one launch of 64-row tiles: grid (3, ceil(rows / 64)): column block 0 / 1 =
// down columns 0..127 / 128..255, block 2 = the inject columns. Each output is q4_gemm_bf16f's per-element arithmetic
// (k in BK = 32 steps, mma order unchanged), so the bits are equal; the 3 column blocks of a row tile run together
// and share A in L2.
const DM: u32 = 64;
const D_ATILE: u32 = DM * BK * 2; // 4 KB
/// Dynamic smem of q4f_hc_down.
pub const HD_SMEM: u32 = STAGES * (D_ATILE + TILE_BYTES);

#[inline(always)]
unsafe fn load_rows(dst: Shared<u8>, src: *const u16, ld: u32, row0: u32, nrows: u32, rows: u32, k0: u32) {
    let t = tid_x();
    let mut i = t;
    while i < nrows * 4 {
        let r = i >> 2;
        let c = i & 3;
        let gr = row0 + r;
        let dd = dst.byte_add(swz(r, c)).addr();
        if gr < rows {
            cp_async_16(dd, src.add((gr as usize) * ld as usize + (k0 + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(dd, src as *const u8, 0);
        }
        i += 256;
    }
}

/// grid = (3, ceil(rows / 64)), block 256, dynamic smem HD_SMEM. xb bf16 [rows][k]; wdown bf16 [256][k] -> lo [rows][ldlo];
/// winj bf16 [ninj][k] -> inj [rows][ldi] (ninj <= 128; winj null: none). out = scale * xb W^T. flags: 1 = round
/// outputs to bf16 (the reference's r(down) / 4, r(inject) / 4), 2 = silu on the down columns (after the rounding;
/// rounded again with 1); lob (non-null): the down columns also as bf16 [rows][ldlob] (the up GEMM's input).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_hc_down(lo: *mut f32, ldlo: u32, inj: *mut f32, ldi: u32, ninj: u32, xb: *const u16,
    wdown: *const u16, winj: *const u16, m: u32, k: u32, scale: f32, flags: u32, lob: *mut u16, ldlob: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let smem: Shared<u8> = dyn_base();
    let cb = bid_x();
    if cb == 2 && winj.is_null() {
        return;
    }
    let (w, n, n0, c, ldc) = if cb < 2 { (wdown, 256u32, cb * 128, lo, ldlo) } else { (winj, ninj, 0u32, inj, ldi) };
    let wid = warp_id();
    let l = lane();
    let wm = wid >> 2;
    let wn = wid & 3;
    let m0 = bid_y() * DM;
    let ktiles = k / BK;
    let stage = |s: u32| smem.byte_add(s * (D_ATILE + TILE_BYTES));
    let mut acc = [[[0.0f32; 4]; 4]; 2];
    let mut s = 0;
    while s < STAGES - 1 {
        if s < ktiles {
            load_rows(stage(s), xb, k, m0, DM, m, s * BK);
            load_rows(stage(s).byte_add(D_ATILE), w, k, n0, 128, n, s * BK);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<{ STAGES - 2 }>();
        sync_threads();
        let pf = kt + STAGES - 1;
        if pf < ktiles {
            load_rows(stage(pf % STAGES), xb, k, m0, DM, m, pf * BK);
            load_rows(stage(pf % STAGES).byte_add(D_ATILE), w, k, n0, 128, n, pf * BK);
        }
        cp_async_commit();
        let sa = stage(kt % STAGES);
        let sw = sa.byte_add(D_ATILE);
        kcommon::unroll!(ks in 2 => {
            let kc2 = ks as u32 * 2;
            let mut af = [[0u32; 4]; 2];
            kcommon::unroll!(mt in 2 => {
                let r = wm * 32 + mt as u32 * 16 + (l & 15);
                af[mt] = ldmatrix_x4(sa.byte_add(swz(r, kc2 + (l >> 4))).addr());
            });
            let mut bf = [[0u32; 2]; 4];
            kcommon::unroll!(p in 2 => {
                let r = wn * 32 + (2 * p as u32 + (l >> 4)) * 8 + (l & 7);
                let v = ldmatrix_x4(sw.byte_add(swz(r, kc2 + ((l >> 3) & 1))).addr());
                bf[2 * p] = [v[0], v[1]];
                bf[2 * p + 1] = [v[2], v[3]];
            });
            kcommon::unroll!(mt in 2 => {
                kcommon::unroll!(nt in 4 => {
                    mma_bf16_16816(&mut acc[mt][nt], af[mt], bf[nt]);
                });
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    kcommon::unroll!(mt in 2 => {
        kcommon::unroll!(half in 2 => {
            let row = m0 + wm * 32 + mt as u32 * 16 + g + half as u32 * 8;
            if row < m {
                kcommon::unroll!(nt in 4 => {
                    let col = wn * 32 + nt as u32 * 8 + 2 * t4;
                    kcommon::unroll!(e in 2 => {
                        if n0 + col + (e as u32) < n {
                            let mut v = scale * acc[mt][nt][half * 2 + e];
                            if flags & 1 != 0 {
                                v = bf16::round(v);
                            }
                            if cb < 2 && flags & 2 != 0 {
                                v = v / (1.0 + math::exp(-v));
                                if flags & 1 != 0 {
                                    v = bf16::round(v);
                                }
                            }
                            let cc = (n0 + col) as usize + e;
                            *c.add(row as usize * ldc as usize + cc) = v;
                            if cb < 2 && !lob.is_null() {
                                *lob.add(row as usize * ldlob as usize + cc) = bf16::from_f32(v);
                            }
                        }
                    });
                });
            }
        });
    });
}
