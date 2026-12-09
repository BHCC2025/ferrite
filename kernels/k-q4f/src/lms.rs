//! Certified lm_head screen (Q4_LMSCREEN, fe-q4 engine.rs): the greedy decode / verify argmax without reading the
//! whole bf16 lm_head every step. A certified id is the id the full head (q4f_gemv_tc) + q4f_argmax give: the
//! candidates' logits are recomputed with q4f_gemv_tc's own arithmetic (the same bits) and the tie rule is the same
//! (largest value, lowest id). A step that cannot be certified returns u32::MAX and the host runs the full head.
//!
//! One step (h = the logit rows [rows][k], rows <= 32 in fe-q4):
//!   q4f_lms_hn      hn[r] >= ||h_r||_2: f32 sum of squares, sqrt and products rounded up, x (1 + 2^-11), + 1e-17;
//!                   times `fault` (1; 0.01 = the planted fault). Also zeroes cnt[0] (candidates) and cnt[1] (error).
//!   q4f_gemv_f8     s[r][i] = qs_i (Q8_i . h_r) over the e4m3 copy (tcx.rs; x split in three bf16 parts as in
//!                   q4f_gemv_tc: the split is exact to 2^-24 |x|).
//!   q4f_lms_part    per (slice, row): the largest L[r][i] = s - b (rounded down), b = R_i hn_r + 1e-30 (rounded up).
//!   q4f_lms_cand    thr[r] = max_i L[r][i]; column i is a candidate when U[r][i] = s + b (rounded up) >= thr[r] for
//!                   some row (the union over the rows), appended in any order to cand; cnt[0] counts all of them
//!                   (also past cap). A non-finite s or thr sets cnt[1].
//!   q4f_lms_gather  ex[r][j] = q4f_gemv_tc's output for column cand[j], row r: gemv_tc_core's arithmetic (split3,
//!                   the lo / mid / hi mma chain into a fresh accumulator a 16-k step, joined by an f32 add, the ks
//!                   K parts summed in the same order, epilogue mode 0), the weight row read through cand.
//!   q4f_lms_argmax  ids[r] = the best candidate of row r under (value desc, id asc) = q4f_argmax's order;
//!                   u32::MAX when not certified (cnt 0, cnt > cap, cnt[1], a non-finite candidate value);
//!                   ids[rows] = cnt[0], ids[rows + 1] = cnt[1].
//!
//! Why a certified id is the full head's (exact arithmetic on the real numbers; Q_i = qs_i Q8_i):
//!   R_i >= ||W_i - Q_i||_2 + c (||W_i||_2 + ||Q_i||_2), c = 2^-11 (q4f_lms_rows: f64, x (1 + 1e-9), rounded up);
//!   |W_i.h - Q_i.h| <= ||W_i - Q_i|| ||h|| (Cauchy-Schwarz);
//!   |exact_i - W_i.h| <= c ||W_i|| ||h|| and |s_i - Q_i.h| <= c ||Q_i|| ||h||: the f32 / tensor-core accumulation of
//!   both GEMVs is bounded by ~1.4e-5 sum_k |W_ik h_k| <= 1.4e-5 ||W_i|| ||h|| (HEAD.md: per-mma alignment truncation
//!   <= 17 2^-23 of its addends, 3 chained mmas a 16-k step, 128 f32 adds, ks adds), c is 34x that;
//!   so |exact_i - s_i| <= R_i ||h|| <= b_ri and L_ri <= exact_ri <= U_ri (directed rounding keeps the inequalities).
//!   thr_r = L_rj <= exact_rj <= max exact_r: every column whose exact value is the row maximum (every tied one) has
//!   U >= thr and is a candidate; the argmax over a set that holds all of them, under (value desc, id asc), is the
//!   full head's argmax.
use crate::gemv::{epilogue, ld8f};
use crate::tcx::e4m3f;
use kcommon::math::fma;
use kcommon::mma::mma_bf16_16816;
use kcommon::smem::Shared;
use kcommon::*;

/// Absolute slack of every bound (covers flushed subnormal products and sums).
const EPS_ABS: f32 = 1e-30;

#[inline(always)]
fn mul_rp(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe { core::arch::asm!("mul.rp.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)) };
    r
}
#[inline(always)]
fn add_rp(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe { core::arch::asm!("add.rp.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)) };
    r
}
#[inline(always)]
fn sub_rm(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe { core::arch::asm!("sub.rm.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)) };
    r
}
#[inline(always)]
fn sqrt_rp(a: f32) -> f32 {
    let r: f32;
    unsafe { core::arch::asm!("sqrt.rp.f32 {r}, {a};", r = out(reg32) r, a = in(reg32) a, options(pure, nomem, nostack)) };
    r
}
#[inline(always)]
fn sqrt_f64(a: f64) -> f64 {
    let r: f64;
    unsafe { core::arch::asm!("sqrt.rn.f64 {r}, {a};", r = out(reg64) r, a = in(reg64) a, options(pure, nomem, nostack)) };
    r
}
#[inline(always)]
fn f64_to_f32_rp(a: f64) -> f32 {
    let r: f32;
    unsafe { core::arch::asm!("cvt.rp.f32.f64 {r}, {a};", r = out(reg32) r, a = in(reg64) a, options(pure, nomem, nostack)) };
    r
}
#[inline(always)]
fn ballot(p: bool) -> u32 {
    let r: u32;
    let v = p as u32;
    unsafe {
        core::arch::asm!("{{ .reg .pred %lmsb; setp.ne.u32 %lmsb, {v}, 0; vote.sync.ballot.b32 {r}, %lmsb, 0xffffffff; }}",
            v = in(reg32) v, r = out(reg32) r, options(nostack));
    }
    r
}
#[inline(always)]
fn shfl_xor_f64(v: f64, m: u32) -> f64 {
    let b = v.to_bits();
    let lo = warp::shfl_xor_u32(b as u32, m);
    let hi = warp::shfl_xor_u32((b >> 32) as u32, m);
    f64::from_bits(((hi as u64) << 32) | lo as u64)
}

#[inline(always)]
fn better(v: f32, i: u32, bv: f32, bi: u32) -> bool {
    v > bv || (v == bv && i < bi)
}
#[inline(always)]
fn amerge(bv: &mut f32, bi: &mut u32, ov: f32, oi: u32) {
    if better(ov, oi, *bv, *bi) {
        *bv = ov;
        *bi = oi;
    }
}

/// Per-row bound factor of the e4m3 copy: rr[i] >= ||W_i - Q_i||_2 + c (||W_i||_2 + ||Q_i||_2), Q_i = qs[i] Q8_i
/// (every product and difference exact in f64, sums of squares in f64, x (1 + 1e-9), rounded up to f32).
/// grid = n rows, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_lms_rows(rr: *mut f32, w: *const u16, q: *const u8, qs: *const f32, k: u32, c: f32) {
    let red: Shared<u64> = static_shared!(q4f_lms_rows_red, u64, 8 * 3 * 8);
    let r = bid_x() as usize;
    let t = tid_x();
    let s = *qs.add(r) as f64;
    let wr = w.add(r * k as usize);
    let qr = q.add(r * k as usize);
    let (mut d2, mut w2, mut q2) = (0.0f64, 0.0f64, 0.0f64);
    let mut i = t;
    while i < k {
        let wv = bf16::to_f32(*wr.add(i as usize)) as f64;
        let qv = e4m3f(*qr.add(i as usize) as u32) as f64 * s;
        let d = wv - qv;
        d2 += d * d;
        w2 += wv * wv;
        q2 += qv * qv;
        i += 256;
    }
    let mut off = 16;
    while off > 0 {
        d2 += shfl_xor_f64(d2, off);
        w2 += shfl_xor_f64(w2, off);
        q2 += shfl_xor_f64(q2, off);
        off >>= 1;
    }
    if lane() == 0 {
        red.set(warp_id() * 3, d2.to_bits());
        red.set(warp_id() * 3 + 1, w2.to_bits());
        red.set(warp_id() * 3 + 2, q2.to_bits());
    }
    sync_threads();
    if t == 0 {
        let (mut a, mut b, mut e) = (0.0f64, 0.0f64, 0.0f64);
        let mut j = 0;
        while j < 8 {
            a += f64::from_bits(red.at(j * 3));
            b += f64::from_bits(red.at(j * 3 + 1));
            e += f64::from_bits(red.at(j * 3 + 2));
            j += 1;
        }
        let v = (sqrt_f64(a) + c as f64 * (sqrt_f64(b) + sqrt_f64(e))) * (1.0 + 1e-9);
        *rr.add(r) = f64_to_f32_rp(v);
    }
}

/// hn[r] >= fault ||h_r||_2 (see the header); block 0 zeroes cnt[0], cnt[1]. grid = rows, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_lms_hn(hn: *mut f32, cnt: *mut u32, x: *const f32, ldx: u32, k: u32, fault: f32) {
    let red: Shared<f32> = static_shared!(q4f_lms_hn_red, f32, 32 * 4);
    let r = bid_x();
    let t = tid_x();
    let xr = x.add(r as usize * ldx as usize);
    let mut ss = 0.0f32;
    let mut i = t;
    while i < k {
        let v = *xr.add(i as usize);
        ss = fma(v, v, ss);
        i += 256;
    }
    let ss = warp::block_sum(ss, red);
    if t == 0 {
        let h = add_rp(mul_rp(sqrt_rp(ss), 1.0 + 1.0 / 2048.0), 1e-17);
        *hn.add(r as usize) = mul_rp(h, fault);
        if r == 0 {
            *cnt = 0;
            *cnt.add(1) = 0;
        }
    }
}

/// b = R_i hn_r + EPS_ABS, rounded up.
#[inline(always)]
fn bound(ri: f32, hn: f32) -> f32 {
    add_rp(mul_rp(ri, hn), EPS_ABS)
}

/// Pass 1 of the threshold: pv[r][p] = max over slice p of row r of L = s - b (rounded down; NaN ignored).
/// grid = (parts, rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_lms_part(pv: *mut f32, s: *const f32, lds: u32, n: u32, rr: *const f32, hn: *const f32) {
    let red: Shared<f32> = static_shared!(q4f_lms_part_red, f32, 32 * 4);
    let r = bid_y();
    let p = bid_x();
    let parts = gdim_x();
    let t = tid_x();
    let span = n.div_ceil(parts);
    let a = p * span;
    let b = if a + span < n { a + span } else { n };
    let row = s.add(r as usize * lds as usize);
    let h = *hn.add(r as usize);
    let mut mv = f32::NEG_INFINITY;
    let mut i = a + t;
    while i < b {
        let l = sub_rm(*row.add(i as usize), bound(*rr.add(i as usize), h));
        mv = mv.max(l);
        i += 256;
    }
    let m = warp::block_max(mv, red);
    if t == 0 {
        *pv.add((r * parts + p) as usize) = m;
    }
}

/// Candidates: thr[r] = max of pv[r][..parts]; column i joins when U = s + b >= thr[r] for some row r < rows (<= 32).
/// cand[cnt[0]++] = i while below cap (cnt[0] keeps counting); non-finite s or thr: cnt[1] = 1.
/// grid = ceil(n / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_lms_cand(cand: *mut u32, cnt: *mut u32, s: *const f32, lds: u32, n: u32, rr: *const f32,
    hn: *const f32, pv: *const f32, parts: u32, rows: u32, cap: u32) {
    let thr: Shared<f32> = static_shared!(q4f_lms_thr, f32, 32 * 4);
    let hs: Shared<f32> = static_shared!(q4f_lms_hs, f32, 32 * 4);
    let t = tid_x();
    let l = lane();
    let mut r = warp_id();
    while r < rows {
        let mut m = f32::NEG_INFINITY;
        let mut j = l;
        while j < parts {
            m = m.max(*pv.add((r * parts + j) as usize));
            j += 32;
        }
        let m = warp::max(m);
        if l == 0 {
            thr.set(r, m);
            hs.set(r, *hn.add(r as usize));
            if !m.is_finite() {
                *cnt.add(1) = 1;
            }
        }
        r += 8;
    }
    sync_threads();
    let i = bid_x() * 256 + t;
    let mut hit = false;
    let mut bad = false;
    if i < n {
        let ri = *rr.add(i as usize);
        let mut r = 0;
        while r < rows {
            let sv = *s.add(r as usize * lds as usize + i as usize);
            if !sv.is_finite() {
                bad = true;
            }
            if add_rp(sv, bound(ri, hs.at(r))) >= thr.at(r) {
                hit = true;
            }
            r += 1;
        }
    }
    if bad {
        *cnt.add(1) = 1;
    }
    let m = ballot(hit);
    if m != 0 {
        let lead = m.trailing_zeros();
        let mut base = 0u32;
        if l == lead {
            base = atomic_add_u32(cnt, m.count_ones());
        }
        let base = warp::shfl_idx_u32(base, lead);
        if hit {
            let pos = base + (m & ((1u32 << l) - 1)).count_ones();
            if pos < cap {
                *cand.add(pos as usize) = i;
            }
        }
    }
}

#[inline(always)]
fn split3(a: f32, b: f32) -> (u32, u32, u32) {
    let hi = bf16::pack2(a, b);
    let (ra, rb) = (a - bf16::lo(hi), b - bf16::hi(hi));
    let mid = bf16::pack2(ra, rb);
    let lo = bf16::pack2(ra - bf16::lo(mid), rb - bf16::hi(mid));
    (hi, mid, lo)
}

/// Exact logits of the candidate columns: ex[r][j] = q4f_gemv_tc(x, W)[r][cand[j]] bit for bit (ks = the full
/// head's ks_tc). Block = 32 ks threads (one 16-column group, ks K parts), grid = (cap / 16, ceil(rows / 16));
/// groups past min(cnt[0], cap) return at once (as does every block when cnt[1] is set).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_lms_gather(ex: *mut f32, ldex: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w: *const u16, cand: *const u32, cnt: *const u32, cap: u32, ks: u32) {
    let red: Shared<f32> = static_shared!(q4f_lms_red, f32, 8 * 8 * 32 * 4);
    let c0 = *cnt;
    let nc = if c0 < cap { c0 } else { cap };
    let tc0 = bid_x() * 16;
    if *cnt.add(1) != 0 || tc0 >= nc {
        return;
    }
    let wid = warp_id();
    let l = lane();
    let g = l / 4;
    let t = l % 4;
    let part = wid % ks;
    let r0 = bid_y() * 16;
    let m = if rows - r0 < 16 { rows - r0 } else { 16 };
    let two = m > 8;
    let x = x.add(r0 as usize * ldx as usize);
    let y = ex.add(r0 as usize * ldex as usize);
    let span = k / ks;
    let k0 = part * span + 16 * t;
    let (ca, cb) = (tc0 + g, tc0 + g + 8);
    let (va, vb) = (ca < nc, cb < nc);
    let ra = if va { *cand.add(ca as usize) } else { 0 };
    let rb = if vb { *cand.add(cb as usize) } else { 0 };
    let pa = w.add(ra as usize * k as usize + k0 as usize) as *const u32;
    let pb = w.add(rb as usize * k as usize + k0 as usize) as *const u32;
    let x0 = x.add(g as usize * ldx as usize + k0 as usize);
    let x1 = x.add((g + 8) as usize * ldx as usize + k0 as usize);
    let (vx0, vx1) = (g < m, g + 8 < m);
    let mut d = [[0.0f32; 4]; 2];
    let ldw = |p: *const u32, va: bool, kk: u32| -> [u32; 8] {
        if va {
            let a = ldg_stream_v4(p.add(kk as usize / 2));
            let b = ldg_stream_v4(p.add(kk as usize / 2 + 4));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        } else {
            [0u32; 8]
        }
    };
    let (mut na, mut nb) = (ldw(pa, va, 0), ldw(pb, vb, 0));
    let mut kk = 0;
    while kk < span {
        let (wa, wb) = (na, nb);
        if kk + 64 < span {
            na = ldw(pa, va, kk + 64);
            nb = ldw(pb, vb, kk + 64);
        }
        kcommon::unroll!(nt in 2 => {
            if nt == 0 || two {
                let (xp, vx) = if nt == 0 { (x0, vx0) } else { (x1, vx1) };
                let mut xf = [0.0f32; 16];
                if vx {
                    let a = ld8f(xp.add(kk as usize));
                    let b = ld8f(xp.add(kk as usize + 8));
                    kcommon::unroll!(j in 8 => {
                        xf[j] = a[j];
                        xf[8 + j] = b[j];
                    });
                }
                let mut hi = [0u32; 8];
                let mut mid = [0u32; 8];
                let mut lo = [0u32; 8];
                kcommon::unroll!(j in 8 => {
                    let (h, mm, lw) = split3(xf[2 * j], xf[2 * j + 1]);
                    hi[j] = h;
                    mid[j] = mm;
                    lo[j] = lw;
                });
                kcommon::unroll!(q in 4 => {
                    let af = [wa[2 * q], wb[2 * q], wa[2 * q + 1], wb[2 * q + 1]];
                    let mut t = [0.0f32; 4];
                    mma_bf16_16816(&mut t, af, [lo[2 * q], lo[2 * q + 1]]);
                    mma_bf16_16816(&mut t, af, [mid[2 * q], mid[2 * q + 1]]);
                    mma_bf16_16816(&mut t, af, [hi[2 * q], hi[2 * q + 1]]);
                    kcommon::unroll!(c in 4 => {
                        d[nt][c] += t[c];
                    });
                });
            }
        });
        kk += 64;
    }
    if ks > 1 {
        kcommon::unroll!(nt in 2 => {
            kcommon::unroll!(c in 4 => {
                red.set(((wid * 2 + nt as u32) * 4 + c as u32) * 32 + l, d[nt][c]);
            });
        });
        sync_threads();
        if part == 0 {
        kcommon::unroll!(nt in 2 => {
            kcommon::unroll!(c in 4 => {
                let mut p = 1;
                while p < ks {
                    d[nt][c] += red.at((((wid + p) * 2 + nt as u32) * 4 + c as u32) * 32 + l);
                    p += 1;
                }
            });
        });
        }
    }
    kcommon::unroll!(nt in 2 => {
        kcommon::unroll!(c in 4 => {
            let col = if c < 2 { ca } else { cb };
            let row = nt as u32 * 8 + 2 * t + (c as u32 & 1);
            if col < nc && row < m && part == 0 {
                epilogue(y, ldex, row, col, d[nt][c], 1.0, 0, 0, 0, core::ptr::null(), 0);
            }
        });
    });
}

/// ids[r] = the best candidate of row r (value desc, id asc), or u32::MAX when the step is not certified;
/// block 0 also writes ids[rows] = cnt[0], ids[rows + 1] = cnt[1]. grid = rows, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_lms_argmax(ids: *mut u32, ex: *const f32, ldex: u32, cand: *const u32, cnt: *const u32,
    cap: u32, rows: u32) {
    let sv: Shared<f32> = static_shared!(q4f_lms_am_sv, f32, 8 * 4);
    let si: Shared<u32> = static_shared!(q4f_lms_am_si, u32, 8 * 4);
    let sb: Shared<u32> = static_shared!(q4f_lms_am_sb, u32, 8 * 4);
    let r = bid_x();
    let t = tid_x();
    let c0 = *cnt;
    let err = *cnt.add(1);
    if r == 0 && t == 0 {
        *ids.add(rows as usize) = c0;
        *ids.add(rows as usize + 1) = err;
    }
    if err != 0 || c0 == 0 || c0 > cap {
        if t == 0 {
            *ids.add(r as usize) = u32::MAX;
        }
        return;
    }
    let row = ex.add(r as usize * ldex as usize);
    let (mut mv, mut mi) = (f32::NEG_INFINITY, u32::MAX);
    let mut bad = 0u32;
    let mut j = t;
    while j < c0 {
        let v = *row.add(j as usize);
        if !v.is_finite() {
            bad = 1;
        }
        amerge(&mut mv, &mut mi, v, *cand.add(j as usize));
        j += 256;
    }
    let mut off = 16;
    while off > 0 {
        let ov = warp::shfl_xor(mv, off);
        let oi = warp::shfl_xor_u32(mi, off);
        amerge(&mut mv, &mut mi, ov, oi);
        bad |= warp::shfl_xor_u32(bad, off);
        off >>= 1;
    }
    if lane() == 0 {
        sv.set(warp_id(), mv);
        si.set(warp_id(), mi);
        sb.set(warp_id(), bad);
    }
    sync_threads();
    if t == 0 {
        let (mut gv, mut gi, mut gb) = (sv.at(0), si.at(0), sb.at(0));
        let mut q = 1;
        while q < 8 {
            amerge(&mut gv, &mut gi, sv.at(q), si.at(q));
            gb |= sb.at(q);
            q += 1;
        }
        *ids.add(r as usize) = if gb != 0 || gi == u32::MAX { u32::MAX } else { gi };
    }
}
