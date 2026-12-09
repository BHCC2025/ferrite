//! Drafter head kernels (DFlash2 candidate scores over the target lm_head rows, up to 32 draft rows):
//!   q4f_gemv_tc32  q4f_gemv_tc's arithmetic (3-way bf16 split of x, mma.m16n8k16, fresh 16-k sums joined by an f32
//!                  add) with ks = 1 for up to 32 rows a block: the weights are read once for 32 rows. Each row's
//!                  result is the bit pattern q4f_gemv_tc gives it (rows are independent there and here).
//!   q4f_gemv_f8    the same over an e4m3 copy of the weights with a per-row f32 scale (drafter only: candidate
//!                  scores, never the verify); y = scale[col] * (W8[col] . x[row]).
//!   q4f_f8_quant   bf16 [n][k] -> e4m3 [n][k] + scale [n] = amax / 448 (round to nearest even, saturating).
//!   q4f_gemv_f4    the same over an NVFP4 copy: e2m1 codes [n][k / 2] (element 2i in the low nibble), one e4m3
//!                  scale per 16 k [n][k / 16] and an f32 row scale [n]; each 16-block dequantised exactly to bf16
//!                  (e2m1 x e4m3 has <= 5 significant bits), then q4f_gemv_f8's arithmetic (drafter only).
//!   q4f_f4_quant   bf16 [n][k] -> that NVFP4 copy: row scale S = amax / (6 448); per block the e4m3 scale code
//!                  (round(amax_b / 6 S) and its two neighbours) with the least squared error, codes to nearest.
//!   q4f_top16_part / q4f_top16_merge  top-16 of each logits row (largest first, lowest index on ties: the order of
//!                  k-q4df's q4df_top16, a total order, so the result is the same set in the same order) over
//!                  `parts` vocabulary slices a row, then one warp a row merges the parts' lists.
use crate::fp4::{e2m1x8_f16, to_e4m3};
use crate::gemv::ld8f;
use kcommon::mma::mma_bf16_16816;
use kcommon::smem::Shared;
use kcommon::*;

#[inline(always)]
fn split3(a: f32, b: f32) -> (u32, u32, u32) {
    let hi = bf16::pack2(a, b);
    let (ra, rb) = (a - bf16::lo(hi), b - bf16::hi(hi));
    let mid = bf16::pack2(ra, rb);
    let lo = bf16::pack2(ra - bf16::lo(mid), rb - bf16::hi(mid));
    (hi, mid, lo)
}

/// Exact e4m3 byte -> f32 (subnormals included: the magnitude bits as an f32 times 2^120).
#[inline(always)]
pub(crate) fn e4m3f(b: u32) -> f32 {
    let v = f32::from_bits((b & 0x7f) << 20) * f32::from_bits((120 + 127) << 23);
    if b & 0x80 != 0 { -v } else { v }
}

/// 4 e4m3 bytes (k, k+1, k+2, k+3) -> 2 bf16x2 words (pairs (k, k+1), (k+2, k+3)), exact.
#[inline(always)]
fn e4m3x4_bf16(w: u32) -> [u32; 2] {
    [bf16::pack2(e4m3f(w & 0xff), e4m3f((w >> 8) & 0xff)), bf16::pack2(e4m3f((w >> 16) & 0xff), e4m3f(w >> 24))]
}

#[inline(always)]
unsafe fn tc_rows<const MODE: u32, const X1: bool>(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32, w: *const u8,
    bs: *const u8, ws: *const f32, n: u32, scale: f32, ks: u32) {
    // MODE 0: bf16 rows, 1: e4m3 rows + row scale, 2: NVFP4 (codes, block scales bs, row scale)
    let f8 = MODE != 0;
    let wid = warp_id();
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    // ks warps share a 16-column tile, each over k / ks (a fixed-order sum through shared memory after)
    let kp = wid % ks;
    let tc0 = (bid_x() * (8 / ks) + wid / ks) * 16;
    let kl = k / ks;
    let kb = kp * kl;
    let r0 = bid_y() * 32;
    let m = if rows - r0 < 32 { rows - r0 } else { 32 };
    let x = x.add(r0 as usize * ldx as usize);
    let y = y.add(r0 as usize * ldy as usize);
    let k0 = 16 * t;
    let (ca, cb) = (tc0 + g, tc0 + g + 8);
    let (va, vb) = (ca < n, cb < n);
    let (ra, rb) = ((if va { ca } else { 0 }) as usize, (if vb { cb } else { 0 }) as usize);
    let (pa, pb) = if MODE == 2 {
        (w.add(ra * (k as usize / 2) + k0 as usize / 2) as *const u32, w.add(rb * (k as usize / 2) + k0 as usize / 2) as *const u32)
    } else {
        let es = if MODE == 1 { 1usize } else { 2 };
        (w.add(ra * k as usize * es + k0 as usize * es) as *const u32, w.add(rb * k as usize * es + k0 as usize * es) as *const u32)
    };
    let (sa4, sb4) = if MODE == 2 { (bs.add(ra * (k as usize / 16)), bs.add(rb * (k as usize / 16))) } else { (bs, bs) };
    let mut d = [[0.0f32; 4]; 4];
    let ldw = |p: *const u32, ps: *const u8, v: bool, kk: u32| -> [u32; 8] {
        if !v {
            [0u32; 8]
        } else if MODE == 2 {
            ld_f4(p, ps, t, kk)
        } else if MODE == 1 {
            let a = ldg_stream_v4(p.add(kk as usize / 4));
            let (w0, w1, w2, w3) = (e4m3x4_bf16(a[0]), e4m3x4_bf16(a[1]), e4m3x4_bf16(a[2]), e4m3x4_bf16(a[3]));
            [w0[0], w0[1], w1[0], w1[1], w2[0], w2[1], w3[0], w3[1]]
        } else {
            let a = ldg_stream_v4(p.add(kk as usize / 2));
            let b = ldg_stream_v4(p.add(kk as usize / 2 + 4));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        }
    };
    let ke = kb + kl;
    let (mut na, mut nb) = (ldw(pa, sa4, va, kb), ldw(pb, sb4, vb, kb));
    // PDL: only weight loads above; x and y after the wait (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let mut kk = kb;
    while kk < ke {
        let (wa, wb) = (na, nb);
        if kk + 64 < ke {
            na = ldw(pa, sa4, va, kk + 64);
            nb = ldw(pb, sb4, vb, kk + 64);
        }
        kcommon::unroll!(nt in 4 => {
            if (nt as u32) * 8 < m {
                let xr = nt as u32 * 8 + g;
                let mut xf = [0.0f32; 16];
                if xr < m {
                    let xp = x.add(xr as usize * ldx as usize + (k0 + kk) as usize);
                    let a = ld8f(xp);
                    let b = ld8f(xp.add(8));
                    kcommon::unroll!(j in 8 => {
                        xf[j] = a[j];
                        xf[8 + j] = b[j];
                    });
                }
                let mut hi = [0u32; 8];
                let mut mid = [0u32; 8];
                let mut lo = [0u32; 8];
                kcommon::unroll!(j in 8 => {
                    if X1 {
                        hi[j] = bf16::pack2(xf[2 * j], xf[2 * j + 1]);
                    } else {
                        let (h, mm, lw) = split3(xf[2 * j], xf[2 * j + 1]);
                        hi[j] = h;
                        mid[j] = mm;
                        lo[j] = lw;
                    }
                });
                kcommon::unroll!(q in 4 => {
                    let af = [wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1]];
                    let mut tt = [0.0f32; 4];
                    if !X1 {
                        mma_bf16_16816(&mut tt, af, [lo[2 * q], lo[2 * q + 1]]);
                        mma_bf16_16816(&mut tt, af, [mid[2 * q], mid[2 * q + 1]]);
                    }
                    mma_bf16_16816(&mut tt, af, [hi[2 * q], hi[2 * q + 1]]);
                    kcommon::unroll!(c in 4 => {
                        d[nt][c] += tt[c];
                    });
                });
            }
        });
        kk += 64;
    }
    if ks > 1 {
        let red: Shared<f32> = static_shared!(q4f_tcx_red, f32, 8 * 16 * 32 * 4);
        kcommon::unroll!(nt in 4 => {
            kcommon::unroll!(c in 4 => {
                red.set((wid * 16 + (nt * 4 + c) as u32) * 32 + l, d[nt][c]);
            });
        });
        sync_threads();
        if kp != 0 {
            return;
        }
        let mut q = 1;
        while q < ks {
            kcommon::unroll!(nt in 4 => {
                kcommon::unroll!(c in 4 => {
                    d[nt][c] += red.at(((wid + q) * 16 + (nt * 4 + c) as u32) * 32 + l);
                });
            });
            q += 1;
        }
    }
    kcommon::unroll!(nt in 4 => {
        kcommon::unroll!(c in 4 => {
            let col = if c < 2 { ca } else { cb };
            let row = nt as u32 * 8 + 2 * t + (c as u32 & 1);
            if col < n && row < m {
                let v = scale * d[nt][c];
                *y.add(row as usize * ldy as usize + col as usize) = if f8 { *ws.add(col as usize) * v } else { v };
            }
        });
    });
}

/// y[r][col] = scale * W[col] . x[r], bf16 W [n][k]. grid = (ceil(n / 128), ceil(rows / 32)), block 256, k % 64 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_tc32(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w: *const u16, n: u32, scale: f32) {
    tc_rows::<0, false>(y, ldy, x, ldx, rows, k, w as *const u8, core::ptr::null(), core::ptr::null(), n, scale, 1);
}

/// y[r][col] = ws[col] * (scale * W8[col] . x[r]), e4m3 W8 [n][k]; ks (1, 2, 4, 8) warps a 16-column tile split k
/// (k % (64 ks) == 0). grid = (ceil(n / (128 / ks)), ceil(rows / 32)), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_f8(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w: *const u8, ws: *const f32, n: u32, scale: f32, ks: u32) {
    tc_rows::<1, false>(y, ldy, x, ldx, rows, k, w, core::ptr::null(), ws, n, scale, ks);
}

/// y[r][col] = ws[col] * (scale * W4[col] . x[r]), NVFP4 W4 (codes [n][k / 2], block scales bs [n][k / 16]);
/// ks as q4f_gemv_f8. grid = (ceil(n / (128 / ks)), ceil(rows / 32)), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_f4(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w: *const u8, bs: *const u8, ws: *const f32, n: u32, scale: f32, ks: u32) {
    tc_rows::<2, false>(y, ldy, x, ldx, rows, k, w, bs, ws, n, scale, ks);
}

/// q4f_gemv_f8 with x rounded once to bf16 (one tensor-core product a 16-k step instead of three; drafter only,
/// Q4_DFLASH_X1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_f8_x1(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w: *const u8, ws: *const f32, n: u32, scale: f32, ks: u32) {
    tc_rows::<1, true>(y, ldy, x, ldx, rows, k, w, core::ptr::null(), ws, n, scale, ks);
}

/// q4f_gemv_f4 with x rounded once to bf16 (Q4_DFLASH_X1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_gemv_f4_x1(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w: *const u8, bs: *const u8, ws: *const f32, n: u32, scale: f32, ks: u32) {
    tc_rows::<2, true>(y, ldy, x, ldx, rows, k, w, bs, ws, n, scale, ks);
}

/// One lane's 16 k of an NVFP4 row at step kk: 8 code bytes at p + kk / 2, the 4 block scales of the 64-k step
/// at ps + kk / 16 (lane t takes byte t); exact bf16 pairs in q4f_gemv_tc's word order.
#[inline(always)]
unsafe fn ld_f4(p: *const u32, ps: *const u8, t: u32, kk: u32) -> [u32; 8] {
    let (c0, c1, sw): (u32, u32, u32);
    core::arch::asm!("ld.global.nc.L1::no_allocate.v2.u32 {{{a}, {b}}}, [{p}];", p = in(reg64) p.add(kk as usize / 8),
        a = out(reg32) c0, b = out(reg32) c1, options(readonly, nostack, pure));
    core::arch::asm!("ld.global.nc.L1::no_allocate.u32 {a}, [{p}];", p = in(reg64) ps.add(kk as usize / 16),
        a = out(reg32) sw, options(readonly, nostack, pure));
    let sc = e4m3f((sw >> (8 * t)) & 0xff);
    let (a, b) = (e2m1x8_f16(c0), e2m1x8_f16(c1));
    let mut o = [0u32; 8];
    kcommon::unroll!(j in 4 => {
        o[j] = h2_scaled_bf16(a[j], sc);
        o[4 + j] = h2_scaled_bf16(b[j], sc);
    });
    o
}

/// f16x2 (exact e2m1 values) times sc -> bf16x2 (exact: <= 5 significant bits).
#[inline(always)]
fn h2_scaled_bf16(h: u32, sc: f32) -> u32 {
    let (a, b): (f32, f32);
    unsafe {
        core::arch::asm!("{{\n\t.reg .b16 l, h;\n\tmov.b32 {{l, h}}, {x};\n\tcvt.f32.f16 {a}, l;\n\tcvt.f32.f16 {b}, h;\n\t}}",
            x = in(reg32) h, a = out(reg32) a, b = out(reg32) b, options(pure, nomem, nostack));
    }
    bf16::pack2(a * sc, b * sc)
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Nearest e2m1 code of v (ties up in magnitude; sign in bit 3, none for 0).
#[inline(always)]
fn e2m1_code(v: f32) -> u32 {
    let a = v.abs();
    let c = if a < 0.25 { 0 } else if a < 0.75 { 1 } else if a < 1.25 { 2 } else if a < 1.75 { 3 } else if a < 2.5 { 4 }
        else if a < 3.5 { 5 } else if a < 5.0 { 6 } else { 7 };
    if v < 0.0 && c != 0 { c | 8 } else { c }
}

#[inline(always)]
fn e2m1_val(c: u32) -> f32 {
    let m = match c & 7 { 0 => E2M1[0], 1 => E2M1[1], 2 => E2M1[2], 3 => E2M1[3], 4 => E2M1[4], 5 => E2M1[5], 6 => E2M1[6], _ => E2M1[7] };
    if c & 8 != 0 { -m } else { m }
}

/// NVFP4 copy of bf16 rows (see the module doc): grid = n, block 256, k % 16 == 0, k / 16 <= 256 x 8.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_f4_quant(q: *mut u8, bs: *mut u8, qs: *mut f32, w: *const u16, k: u32) {
    let red: Shared<f32> = static_shared!(q4f_f4q_red, f32, 32 * 4);
    let r = bid_x() as usize;
    let t = tid_x();
    let row = w.add(r * k as usize);
    let mut a = 0.0f32;
    let mut i = t;
    while i < k {
        a = a.max(bf16::to_f32(*row.add(i as usize)).abs());
        i += 256;
    }
    let lw = warp::max(a);
    if lane() == 0 {
        red.set(warp_id(), lw);
    }
    sync_threads();
    let mut am = 0.0f32;
    kcommon::unroll!(j in 8 => {
        am = am.max(red.at(j as u32));
    });
    let s = if am > 0.0 { am / (6.0 * 448.0) } else { 1.0 };
    if t == 0 {
        *qs.add(r) = s;
    }
    let inv = 1.0 / s;
    let nbk = k / 16;
    let mut b = t;
    while b < nbk {
        let mut f = [0.0f32; 16];
        let mut bam = 0.0f32;
        kcommon::unroll!(j in 16 => {
            f[j] = bf16::to_f32(*row.add((b * 16) as usize + j)) * inv;
            bam = bam.max(f[j].abs());
        });
        let c0 = to_e4m3(bam / 6.0) & 0x7f;
        let mut best = 0u32;
        let mut best_e = f32::INFINITY;
        kcommon::unroll!(d in 3 => {
            let c = c0 as i32 + d as i32 - 1;
            if c >= 1 && c <= 0x7e {
                let sc = e4m3f(c as u32);
                let mut e = 0.0f32;
                kcommon::unroll!(j in 16 => {
                    let dq = e2m1_val(e2m1_code(f[j] / sc)) * sc;
                    e += (f[j] - dq) * (f[j] - dq);
                });
                if e < best_e {
                    best_e = e;
                    best = c as u32;
                }
            }
        });
        *bs.add(r * nbk as usize + b as usize) = best as u8;
        let sc = if best == 0 { 1.0 } else { e4m3f(best) };
        let dst = q.add(r * (k as usize / 2) + (b * 8) as usize);
        kcommon::unroll!(j in 8 => {
            let (lo, hi) = if best == 0 { (0, 0) } else { (e2m1_code(f[2 * j] / sc), e2m1_code(f[2 * j + 1] / sc)) };
            *dst.add(j) = (lo | (hi << 4)) as u8;
        });
        b += 256;
    }
}

/// e4m3 copy of bf16 rows: grid = n, block 256, k % 256 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_f8_quant(q: *mut u8, qs: *mut f32, w: *const u16, k: u32) {
    let red: Shared<f32> = static_shared!(q4f_f8q_red, f32, 32 * 4);
    let r = bid_x() as usize;
    let t = tid_x();
    let row = w.add(r * k as usize);
    let mut a = 0.0f32;
    let mut i = t;
    while i < k {
        a = a.max(bf16::to_f32(*row.add(i as usize)).abs());
        i += 256;
    }
    let lw = warp::max(a);
    if lane() == 0 {
        red.set(warp_id(), lw);
    }
    sync_threads();
    let mut am = 0.0f32;
    kcommon::unroll!(j in 8 => {
        am = am.max(red.at(j as u32));
    });
    let s = if am > 0.0 { am / 448.0 } else { 1.0 };
    if t == 0 {
        *qs.add(r) = s;
    }
    let inv = 1.0 / s;
    let mut i = t;
    while i < k {
        *q.add(r * k as usize + i as usize) = to_e4m3(bf16::to_f32(*row.add(i as usize)) * inv) as u8;
        i += 256;
    }
}

const TK: usize = 16;

#[inline(always)]
fn better(v: f32, i: u32, bv: f32, bi: u32) -> bool {
    v > bv || (v == bv && i < bi)
}

/// Insert (v, i) into a register list sorted best first (static indices: stays in registers).
#[inline(always)]
fn ins16(bv: &mut [f32; TK], bi: &mut [u32; TK], v: f32, i: u32) {
    if better(v, i, bv[TK - 1], bi[TK - 1]) {
        let (mut cv, mut ci) = (v, i);
        kcommon::unroll!(k in 16 => {
            if better(cv, ci, bv[k], bi[k]) {
                let (tv, ti) = (bv[k], bi[k]);
                bv[k] = cv;
                bi[k] = ci;
                cv = tv;
                ci = ti;
            }
        });
    }
}

/// The block's top 16 from every thread's sorted register list: 16 rounds of a block argmax over the list heads
/// (the winner thread shifts its list). Block of `nw` warps; out (ov, oi) written by thread 0.
#[inline(always)]
unsafe fn tourney16(bv: &mut [f32; TK], bi: &mut [u32; TK], nw: u32, ov: *mut f32, oi: *mut u32) {
    let sv: Shared<f32> = static_shared!(q4f_tk_sv, f32, 8 * 4);
    let si: Shared<u32> = static_shared!(q4f_tk_si, u32, 8 * 4);
    let st: Shared<u32> = static_shared!(q4f_tk_st, u32, 8 * 4);
    let t = tid_x();
    let l = lane();
    let w = warp_id();
    kcommon::unroll!(round in 16 => {
        let (mut mv, mut mi, mut mt) = (bv[0], bi[0], t);
        let mut off = 16;
        while off > 0 {
            let xv = warp::shfl_xor(mv, off);
            let xi = warp::shfl_xor_u32(mi, off);
            let xt = warp::shfl_xor_u32(mt, off);
            if better(xv, xi, mv, mi) || (xv == mv && xi == mi && xt < mt) {
                mv = xv;
                mi = xi;
                mt = xt;
            }
            off >>= 1;
        }
        if l == 0 {
            sv.set(w, mv);
            si.set(w, mi);
            st.set(w, mt);
        }
        sync_threads();
        let (mut gv, mut gi, mut gt) = (sv.at(0), si.at(0), st.at(0));
        let mut k = 1;
        while k < nw {
            let (xv, xi, xt) = (sv.at(k), si.at(k), st.at(k));
            if better(xv, xi, gv, gi) || (xv == gv && xi == gi && xt < gt) {
                gv = xv;
                gi = xi;
                gt = xt;
            }
            k += 1;
        }
        if t == 0 {
            *ov.add(round) = gv;
            *oi.add(round) = gi;
        }
        if t == gt {
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] => {
                bv[k] = bv[k + 1];
                bi[k] = bi[k + 1];
            });
            bv[TK - 1] = f32::NEG_INFINITY;
            bi[TK - 1] = u32::MAX;
        }
        sync_threads();
    });
}

/// Pass 1: block (row r = bid_y, slice p = bid_x of gdim_x) keeps the top 16 of its slice of the row:
/// cv / ci [rows][parts][16]. block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_top16_part(cv: *mut f32, ci: *mut u32, logits: *const f32, ldl: u32, vocab: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let r = bid_y();
    let p = bid_x();
    let parts = gdim_x();
    let t = tid_x();
    let span = vocab.div_ceil(parts);
    let a = p * span;
    let b = if a + span < vocab { a + span } else { vocab };
    let row = logits.add(r as usize * ldl as usize);
    let mut bv = [f32::NEG_INFINITY; TK];
    let mut bi = [u32::MAX; TK];
    let mut i = a + t;
    while i < b {
        ins16(&mut bv, &mut bi, *row.add(i as usize), i);
        i += 256;
    }
    let o = ((r * parts + p) as usize) * TK;
    tourney16(&mut bv, &mut bi, 8, cv.add(o), ci.add(o));
}

/// Pass 2: block r merges the row's parts' lists (thread p holds part p's): vals / idx [rows][16]. block 64,
/// parts <= 64.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_top16_merge(vals: *mut f32, idx: *mut u32, cv: *const f32, ci: *const u32, parts: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let r = bid_x();
    let t = tid_x();
    let mut bv = [f32::NEG_INFINITY; TK];
    let mut bi = [u32::MAX; TK];
    if t < parts {
        let o = ((r * parts + t) as usize) * TK;
        kcommon::unroll!(k in 16 => {
            bv[k] = *cv.add(o + k);
            bi[k] = *ci.add(o + k);
        });
    }
    tourney16(&mut bv, &mut bi, 2, vals.add(r as usize * TK), idx.add(r as usize * TK));
}

/// Merge (ov, oi) into (bv, bi) under `better` (largest value, lowest index on equal values).
#[inline(always)]
fn amerge(bv: &mut f32, bi: &mut u32, ov: f32, oi: u32) {
    if better(ov, oi, *bv, *bi) {
        *bv = ov;
        *bi = oi;
    }
}

/// Row argmax pass 1: block (row r = bid_y, slice p = bid_x of gdim_x) keeps its slice's best (value, index) under
/// `better`, a total order on non-NaN values (NaN never wins), so the row's winner is the first index among equal
/// maxima whatever the slicing: pv / pi [rows][parts]. block 256 (four independent loads in flight a thread).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_argmax_part(pv: *mut f32, pi: *mut u32, x: *const f32, ldx: u32, n: u32) {
    let sv: Shared<f32> = static_shared!(q4f_am_sv, f32, 8 * 4);
    let si: Shared<u32> = static_shared!(q4f_am_si, u32, 8 * 4);
    let r = bid_y();
    let p = bid_x();
    let parts = gdim_x();
    let t = tid_x();
    let span = n.div_ceil(parts);
    let a = p * span;
    let b = if a + span < n { a + span } else { n };
    let row = x.add(r as usize * ldx as usize);
    let mut bv = [f32::NEG_INFINITY; 4];
    let mut bi = [u32::MAX; 4];
    let mut i = a + t;
    while i + 768 < b {
        let v = [*row.add(i as usize), *row.add((i + 256) as usize), *row.add((i + 512) as usize),
            *row.add((i + 768) as usize)];
        unroll!(k in 4 => {
            amerge(&mut bv[k], &mut bi[k], v[k], i + (k as u32) * 256);
        });
        i += 1024;
    }
    while i < b {
        amerge(&mut bv[0], &mut bi[0], *row.add(i as usize), i);
        i += 256;
    }
    let (mut mv, mut mi) = (bv[0], bi[0]);
    unroll!(k in [1, 2, 3] => {
        amerge(&mut mv, &mut mi, bv[k], bi[k]);
    });
    let mut off = 16;
    while off > 0 {
        let ov = warp::shfl_xor(mv, off);
        let oi = warp::shfl_xor_u32(mi, off);
        amerge(&mut mv, &mut mi, ov, oi);
        off >>= 1;
    }
    if lane() == 0 {
        sv.set(warp_id(), mv);
        si.set(warp_id(), mi);
    }
    sync_threads();
    if t == 0 {
        let (mut gv, mut gi) = (sv.at(0), si.at(0));
        let mut k = 1;
        while k < 8 {
            amerge(&mut gv, &mut gi, sv.at(k), si.at(k));
            k += 1;
        }
        let o = (r * parts + p) as usize;
        *pv.add(o) = gv;
        *pi.add(o) = gi;
    }
}

/// Row argmax pass 2: one warp a row (block 32) merges the row's `parts` slice winners: ids [rows].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_argmax_fin(ids: *mut u32, pv: *const f32, pi: *const u32, parts: u32) {
    let r = bid_x();
    let t = tid_x();
    let (mut mv, mut mi) = (f32::NEG_INFINITY, u32::MAX);
    let mut k = t;
    while k < parts {
        let o = (r * parts + k) as usize;
        amerge(&mut mv, &mut mi, *pv.add(o), *pi.add(o));
        k += 32;
    }
    let mut off = 16;
    while off > 0 {
        let ov = warp::shfl_xor(mv, off);
        let oi = warp::shfl_xor_u32(mi, off);
        amerge(&mut mv, &mut mi, ov, oi);
        off >>= 1;
    }
    if t == 0 {
        *ids.add(r as usize) = mi;
    }
}
