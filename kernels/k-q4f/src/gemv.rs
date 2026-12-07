//! bf16-weight GEMV for decode / verify rows, f32 activations: y[r][col] = epi(scale * x[r][:] . W[col][:]).
//!
//! Columns come from up to four weight matrices (segments) that share the input, side by side in the output
//! (router | shared gate | shared gate_up, hc down | hc inject, ...), so one launch serves them. Rows: 16 a block
//! row group (grid.y = ceil(rows / 16)).
//!
//! `ks` warps share one column (1, 2, 4 or 8; 8 / ks columns a 256-thread block). Warp p of a column sums the K
//! range [p K/ks, (p+1) K/ks): lane l takes 8-element chunks l, l+32, ... ; per chunk s = fma chain over its 8
//! elements from 0, then a += s; the 32 lanes meet in a butterfly (xor 16, 8, 4, 2, 1); the ks partials are added
//! in warp order. ks = 1 is exactly fe-q4's slow `q4_gemv_h` (bit for bit). The order depends on (K, ks) only,
//! never on the row count, so a row's bits do not depend on the other rows.
//!
//! Epilogues (`mode`), v = scale * t:
//!   0  y = v                      1  y = y + v
//!   2  segment 0: y = v / (1 + exp(-v)) (q4_silu), later segments y = v   (hc down | inject in one launch)
//!   3  hc combine (o_proj / out_proj): n0 = d columns, y = the streams [r][4][d] (ldy = 4 d):
//!      y[r][s d + col] += v * (2 / (1 + exp(-aux[r ldi + s]))), s < 4   (q4_hc_combine)
//!   4, 5  modes 2, 3 with the reference's bf16 rounding points (Q4F_HC_BF16)
use kcommon::math::{exp, fma};
use kcommon::smem::Shared;
use kcommon::*;

pub const MAXR: usize = 16;

#[inline(always)]
pub unsafe fn ld8f(p: *const f32) -> [f32; 8] {
    let a = ldg_nc_v4(p as *const u32);
    let b = ldg_nc_v4(p.add(4) as *const u32);
    [f32::from_bits(a[0]), f32::from_bits(a[1]), f32::from_bits(a[2]), f32::from_bits(a[3]), f32::from_bits(b[0]),
        f32::from_bits(b[1]), f32::from_bits(b[2]), f32::from_bits(b[3])]
}

/// One 8-element chunk of C weight rows against every row's x (x points at the chunk of row 0).
#[inline(always)]
unsafe fn chunk<const C: usize>(acc: &mut [[f32; C]; MAXR], wv: &[[f32; 8]; C], x: *const f32, ldx: u32, m: u32) {
    kcommon::unroll!(r in 16 => {
        if (r as u32) < m {
            let xv = ld8f(x.add(r * ldx as usize));
            kcommon::unroll!(c in [0, 1, 2, 3] => {
                if c < C {
                    let mut s = 0.0f32;
                    kcommon::unroll!(j in 8 => {
                        s = fma(wv[c][j], xv[j], s);
                    });
                    acc[r][c] += s;
                }
            });
        }
    });
}

#[inline(always)]
pub(crate) unsafe fn epilogue(y: *mut f32, ldy: u32, r: u32, col: u32, t: f32, scale: f32, mode: u32, seg: u32, n0: u32,
    aux: *const f32, ldi: u32) {
    let v = scale * t;
    let off = r as usize * ldy as usize + col as usize;
    match mode {
        1 => *y.add(off) = *y.add(off) + v,
        2 => *y.add(off) = if seg == 0 { v / (1.0 + exp(-v)) } else { v },
        4 => {
            // mode 2 at the reference's bf16 points: lo = r(v), s = r(silu(lo)); inject = r(v)
            let lo = bf16::round(v);
            *y.add(off) = if seg == 0 { bf16::round(lo / (1.0 + exp(-lo))) } else { lo };
        }
        5 => {
            // mode 3 at the reference's bf16 points: X = r(X + r(r(v) * 2 r(sigmoid(inj))))
            let vb = bf16::round(v);
            kcommon::unroll!(s in 4 => {
                let w = 2.0 * bf16::round(1.0 / (1.0 + exp(-*aux.add(r as usize * ldi as usize + s))));
                let o = off + s * n0 as usize;
                *y.add(o) = bf16::round(*y.add(o) + bf16::round(vb * w));
            });
        }
        6 => {
            // mode 5 with the streams stored as bf16 (y is u16; the same values as mode 5 stores)
            let vb = bf16::round(v);
            let yh = y as *mut u16;
            kcommon::unroll!(s in 4 => {
                let w = 2.0 * bf16::round(1.0 / (1.0 + exp(-*aux.add(r as usize * ldi as usize + s))));
                let o = off + s * n0 as usize;
                *yh.add(o) = bf16::from_f32(bf16::to_f32(*yh.add(o)) + bf16::round(vb * w));
            });
        }
        3 => {
            kcommon::unroll!(s in 4 => {
                let w = 2.0 / (1.0 + exp(-*aux.add(r as usize * ldi as usize + s)));
                let o = off + s * n0 as usize;
                *y.add(o) = *y.add(o) + v * w;
            });
        }
        _ => *y.add(off) = v,
    }
}

#[inline(always)]
pub(crate) unsafe fn seg_of(col: u32, w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16)
    -> (*const u16, u32, u32) {
    if col < n0 {
        (w0, col, 0)
    } else if col < n0 + n1 {
        (w1, col - n0, 1)
    } else if col < n0 + n1 + n2 {
        (w2, col - n0 - n1, 2)
    } else {
        (w3, col - n0 - n1 - n2, 3)
    }
}

/// C columns a warp group (C = 1 for few rows; C = 2 or 4 when many rows share each x load). The per-(row,
/// column) arithmetic is the same for every C, so the choice never changes a bit.
#[inline(always)]
unsafe fn gemv_body<const C: usize>(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32, w0: *const u16,
    n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32, mode: u32, scale: f32,
    aux: *const f32, ldi: u32, red: Shared<f32>) {
    let wid = warp_id();
    let l = lane();
    let cpb = 8 / ks;
    let col0 = (bid_x() * cpb + wid / ks) * C as u32;
    let part = wid % ks;
    let r0 = bid_y() * MAXR as u32;
    let m = if rows - r0 < MAXR as u32 { rows - r0 } else { MAXR as u32 };
    let x = x.add(r0 as usize * ldx as usize);
    let y = if mode == 6 { (y as *mut u16).add(r0 as usize * ldy as usize) as *mut f32 } else { y.add(r0 as usize * ldy as usize) };
    let aux = if mode == 3 || mode == 5 || mode == 6 { aux.add(r0 as usize * ldi as usize) } else { aux };
    let n = n0 + n1 + n2 + n3;
    let span = k / ks;
    let k0 = part * span;
    let mut wr = [core::ptr::null::<u32>(); C];
    let mut seg = [0u32; C];
    kcommon::unroll!(c in [0, 1, 2, 3] => {
        if c < C {
            let col = col0 + c as u32;
            let (w, row, sg) = seg_of(if col < n { col } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
            wr[c] = w.add(row as usize * k as usize + k0 as usize) as *const u32;
            seg[c] = sg;
        }
    });
    let mut acc = [[0.0f32; C]; MAXR];
    let nch = span / 8;
    let ldw = |i: u32| -> [[u32; 4]; C] {
        let mut r = [[0u32; 4]; C];
        kcommon::unroll!(c in [0, 1, 2, 3] => {
            if c < C {
                r[c] = ldg_stream_v4(wr[c].add(i as usize * 4));
            }
        });
        r
    };
    let mut nx = [[0u32; 4]; C];
    if col0 < n && l < nch {
        nx = ldw(l);
    }
    // PDL: only the first weight chunk above; x, aux, y after the wait (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    if col0 < n {
        let xa = x.add(k0 as usize);
        let mut i = l;
        while i < nch {
            let raw = nx;
            if i + 32 < nch {
                nx = ldw(i + 32);
            }
            let mut wv = [[0.0f32; 8]; C];
            kcommon::unroll!(c in [0, 1, 2, 3] => {
                if c < C {
                    wv[c] = bf16::unpack8(raw[c]);
                }
            });
            chunk::<C>(&mut acc, &wv, xa.add(i as usize * 8), ldx, m);
            i += 32;
        }
    }
    kcommon::unroll!(r in 16 => {
        if (r as u32) < m {
            kcommon::unroll!(c in [0, 1, 2, 3] => {
                if c < C {
                    acc[r][c] = warp::sum(acc[r][c]);
                }
            });
        }
    });
    if ks == 1 {
        kcommon::unroll!(c in [0, 1, 2, 3] => {
            let col = col0 + c as u32;
            if c < C && col < n {
                kcommon::unroll!(r in 16 => {
                    if (r as u32) < m && l == r as u32 {
                        epilogue(y, ldy, r as u32, col, acc[r][c], scale, mode, seg[c], n0, aux, ldi);
                    }
                });
            }
        });
        return;
    }
    if l == 0 {
        kcommon::unroll!(r in 16 => {
            if (r as u32) < m {
                kcommon::unroll!(c in [0, 1, 2, 3] => {
                    if c < C {
                        red.set((wid * C as u32 + c as u32) * MAXR as u32 + r as u32, acc[r][c]);
                    }
                });
            }
        });
    }
    sync_threads();
    if part == 0 && l < m {
        kcommon::unroll!(c in [0, 1, 2, 3] => {
            let col = col0 + c as u32;
            if c < C && col < n {
                let mut t = red.at((wid * C as u32 + c as u32) * MAXR as u32 + l);
                let mut p = 1;
                while p < ks {
                    t += red.at(((wid + p) * C as u32 + c as u32) * MAXR as u32 + l);
                    p += 1;
                }
                epilogue(y, ldy, l, col, t, scale, mode, seg[c], n0, aux, ldi);
            }
        });
    }
}

/// grid = (ceil(N / (8 / ks)), ceil(rows / 16)), block = 256, N = n0 + n1 + n2 + n3. K % (8 ks) == 0, x rows
/// 16-byte aligned (ldx % 4 == 0). One column a warp group.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    let red: Shared<f32> = static_shared!(q4f_gemv_red, f32, 8 * MAXR * 4);
    gemv_body::<1>(y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi, red);
}

/// The same with 2 columns a warp group: grid.x = ceil(N / (16 / ks)).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_c2(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    let red: Shared<f32> = static_shared!(q4f_gemv2_red, f32, 2 * 8 * MAXR * 4);
    gemv_body::<2>(y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi, red);
}

/// The same with 4 columns a warp group: grid.x = ceil(N / (32 / ks)).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_c4(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    let red: Shared<f32> = static_shared!(q4f_gemv4_red, f32, 4 * 8 * MAXR * 4);
    gemv_body::<4>(y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi, red);
}

// ---- 0.12.0 body, for launches without programmatic dependent launch (Q4_PDL=0); see tc.rs ----

/// C columns a warp group (C = 1 for few rows; C = 2 or 4 when many rows share each x load). The per-(row,
/// column) arithmetic is the same for every C, so the choice never changes a bit.
#[inline(always)]
unsafe fn gemv_body_np<const C: usize>(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32, w0: *const u16,
    n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32, mode: u32, scale: f32,
    aux: *const f32, ldi: u32, red: Shared<f32>) {
    let wid = warp_id();
    let l = lane();
    let cpb = 8 / ks;
    let col0 = (bid_x() * cpb + wid / ks) * C as u32;
    let part = wid % ks;
    let r0 = bid_y() * MAXR as u32;
    let m = if rows - r0 < MAXR as u32 { rows - r0 } else { MAXR as u32 };
    let x = x.add(r0 as usize * ldx as usize);
    let y = if mode == 6 { (y as *mut u16).add(r0 as usize * ldy as usize) as *mut f32 } else { y.add(r0 as usize * ldy as usize) };
    let aux = if mode == 3 || mode == 5 || mode == 6 { aux.add(r0 as usize * ldi as usize) } else { aux };
    let n = n0 + n1 + n2 + n3;
    let span = k / ks;
    let k0 = part * span;
    let mut wr = [core::ptr::null::<u32>(); C];
    let mut seg = [0u32; C];
    kcommon::unroll!(c in [0, 1, 2, 3] => {
        if c < C {
            let col = col0 + c as u32;
            let (w, row, sg) = seg_of(if col < n { col } else { 0 }, w0, n0, w1, n1, w2, n2, w3);
            wr[c] = w.add(row as usize * k as usize + k0 as usize) as *const u32;
            seg[c] = sg;
        }
    });
    let mut acc = [[0.0f32; C]; MAXR];
    if col0 < n {
        let xa = x.add(k0 as usize);
        let nch = span / 8;
        let mut i = l;
        while i < nch {
            let mut wv = [[0.0f32; 8]; C];
            kcommon::unroll!(c in [0, 1, 2, 3] => {
                if c < C {
                    wv[c] = bf16::unpack8(ldg_stream_v4(wr[c].add(i as usize * 4)));
                }
            });
            chunk::<C>(&mut acc, &wv, xa.add(i as usize * 8), ldx, m);
            i += 32;
        }
    }
    kcommon::unroll!(r in 16 => {
        if (r as u32) < m {
            kcommon::unroll!(c in [0, 1, 2, 3] => {
                if c < C {
                    acc[r][c] = warp::sum(acc[r][c]);
                }
            });
        }
    });
    if ks == 1 {
        kcommon::unroll!(c in [0, 1, 2, 3] => {
            let col = col0 + c as u32;
            if c < C && col < n {
                kcommon::unroll!(r in 16 => {
                    if (r as u32) < m && l == r as u32 {
                        epilogue(y, ldy, r as u32, col, acc[r][c], scale, mode, seg[c], n0, aux, ldi);
                    }
                });
            }
        });
        return;
    }
    if l == 0 {
        kcommon::unroll!(r in 16 => {
            if (r as u32) < m {
                kcommon::unroll!(c in [0, 1, 2, 3] => {
                    if c < C {
                        red.set((wid * C as u32 + c as u32) * MAXR as u32 + r as u32, acc[r][c]);
                    }
                });
            }
        });
    }
    sync_threads();
    if part == 0 && l < m {
        kcommon::unroll!(c in [0, 1, 2, 3] => {
            let col = col0 + c as u32;
            if c < C && col < n {
                let mut t = red.at((wid * C as u32 + c as u32) * MAXR as u32 + l);
                let mut p = 1;
                while p < ks {
                    t += red.at(((wid + p) * C as u32 + c as u32) * MAXR as u32 + l);
                    p += 1;
                }
                epilogue(y, ldy, l, col, t, scale, mode, seg[c], n0, aux, ldi);
            }
        });
    }
}

/// q4f_gemv without PDL (the 0.12.0 kernel): same grid, block and arguments.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_np(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    let red: Shared<f32> = static_shared!(q4f_gemvnp_red, f32, 8 * MAXR * 4);
    gemv_body_np::<1>(y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi, red);
}

/// q4f_gemv_c2 without PDL (the 0.12.0 kernel): same grid, block and arguments.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_c2_np(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    let red: Shared<f32> = static_shared!(q4f_gemvnp2_red, f32, 2 * 8 * MAXR * 4);
    gemv_body_np::<2>(y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi, red);
}

/// q4f_gemv_c4 without PDL (the 0.12.0 kernel): same grid, block and arguments.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_c4_np(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, w3: *const u16, n3: u32, ks: u32,
    mode: u32, scale: f32, aux: *const f32, ldi: u32) {
    let red: Shared<f32> = static_shared!(q4f_gemvnp4_red, f32, 4 * 8 * MAXR * 4);
    gemv_body_np::<4>(y, ldy, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, w3, n3, ks, mode, scale, aux, ldi, red);
}
