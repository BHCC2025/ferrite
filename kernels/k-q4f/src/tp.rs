//! Tensor parallel decode over up to three cards (fe-q4 Q4_TP): the cross-card exchange kernels.
//!
//! LL protocol (as NCCL LL): every 4-byte value travels with a 4-byte tag in one 8-byte word, and a thread stores two
//! such words with one 16-byte store; 8-byte stores are single transactions over PCIe / P2P, so a reader that sees the
//! tag of a word sees its value: no fence, no separate flag. The tag is the step epoch plus the reduction index
//! (unique, so receive slots never need a reset). The writer pushes its words to where each reader polls: a peer card
//! receive slot in that card memory (P2P write, the reader polls its own memory) or one slot in mapped pinned host
//! memory (every reader polls the host).
//!
//! Sums run in rank order, ((p0 + p1) + p2), on every rank: every rank gets the same bits.
use kcommon::*;

#[inline(always)]
unsafe fn ld_vol_v4(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!("ld.volatile.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        p = in(reg64) p, a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, options(nostack));
    [a, b, c, d]
}
#[inline(always)]
unsafe fn st_vol_v4(p: *mut u32, v: [u32; 4]) {
    core::arch::asm!("st.volatile.global.v4.u32 [{p}], {{{a}, {b}, {c}, {d}}};",
        p = in(reg64) p, a = in(reg32) v[0], b = in(reg32) v[1], c = in(reg32) v[2], d = in(reg32) v[3], options(nostack));
}
#[inline(always)]
unsafe fn ld_vol_u32(p: *const u32) -> u32 {
    let v: u32;
    core::arch::asm!("ld.volatile.global.u32 {v}, [{p}];", v = out(reg32) v, p = in(reg64) p, options(nostack));
    v
}
#[inline(always)]
unsafe fn st_vol_u32(p: *mut u32, v: u32) {
    core::arch::asm!("st.volatile.global.u32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v, options(nostack));
}

#[inline(always)]
fn globaltimer() -> u64 {
    let t: u64;
    unsafe { core::arch::asm!("mov.u64 {t}, %globaltimer;", t = out(reg64) t, options(nostack, nomem)) };
    t
}

/// Spin until both tags of the 16-byte LL word at p are t; the two values. A rank that never comes (it failed, or
/// a step that differs between ranks) traps after 300 s of waiting (the global timer): the step fails instead of
/// hanging. A rank's first steps can be seconds behind the others (lazy allocations).
#[inline(always)]
unsafe fn ll_get2(p: *const u32, t: u32) -> (f32, f32) {
    let mut v = ld_vol_v4(p);
    let mut k = 0u32;
    let mut t0 = 0u64;
    while v[1] != t || v[3] != t {
        k += 1;
        if k & 1023 == 0 {
            let now = globaltimer();
            if t0 == 0 {
                t0 = now;
            } else if now.wrapping_sub(t0) > 300_000_000_000 {
                core::arch::asm!("trap;", options(nostack));
            }
        }
        v = ld_vol_v4(p);
    }
    (f32::from_bits(v[0]), f32::from_bits(v[2]))
}

/// LL all-reduce of f32 partials over two or three ranks (ranks), this rank me: y[i] = (p0[i] + p1[i]) (+ p2[i]).
/// x: this rank partial [n]; w0 / w1: where this rank LL words go ([2n] u32 each; NULL = skip); r0 / r1 / r2: where
/// the LL words of ranks 0 / 1 / 2 arrive (r_me is not read: x is used; another NULL: that rank is left out, for
/// one-way timing patterns). tag = *tagp + kofs. n even.
/// grid <= ceil(n / 512) (a grid-stride loop: all of a thread's words are written before it reads any), block 256.
/// In place (y = x) is fine: a thread reads its own x before it writes those y.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4t_ar_ll(y: *mut f32, x: *const f32, n: u32, w0: *mut u32, w1: *mut u32,
    r0: *const u32, r1: *const u32, r2: *const u32, me: u32, ranks: u32, tagp: *const u32, kofs: u32) {
    let i0 = (bid_x() * 256 + tid_x()) * 2;
    let st = gdim_x() * 512;
    let t = (*tagp).wrapping_add(kofs);
    let mut i = i0;
    while i < n {
        let word = [(*x.add(i as usize)).to_bits(), t, (*x.add(i as usize + 1)).to_bits(), t];
        if !w0.is_null() {
            st_vol_v4(w0.add(2 * i as usize), word);
        }
        if !w1.is_null() {
            st_vol_v4(w1.add(2 * i as usize), word);
        }
        i += st;
    }
    i = i0;
    while i < n {
        let (a0, a1) = (*x.add(i as usize), *x.add(i as usize + 1));
        let get = |r: u32, p: *const u32| -> Option<(f32, f32)> {
            if r == me {
                Some((a0, a1))
            } else if p.is_null() || r >= ranks {
                None
            } else {
                Some(ll_get2(p.add(2 * i as usize), t))
            }
        };
        let mut acc: Option<(f32, f32)> = None;
        for (r, p) in [(0u32, r0), (1, r1), (2, r2)] {
            if let Some((b, c)) = get(r, p) {
                acc = Some(match acc { None => (b, c), Some((s0, s1)) => (s0 + b, s1 + c) });
            }
        }
        let (s0, s1) = acc.unwrap_or((a0, a1));
        *y.add(i as usize) = s0;
        *y.add(i as usize + 1) = s1;
        i += st;
    }
}

/// Floats a chunk of the bulk exchange (16 KB: 256 threads x 4 x 16 bytes).
pub const BULK_CH: u32 = 4096;

#[inline(always)]
unsafe fn fence_sys() {
    core::arch::asm!("fence.sc.sys;", options(nostack));
}

/// Bulk all-reduce of f32 partials (prompt rows): the same sums as q4t_ar_ll, in rank order, so the same bits, at
/// half its bytes. Plain data in chunks of BULK_CH floats, one flag a chunk: a block stores its chunks of x to this
/// rank data slot w, fences (system scope) and raises the chunk flag (wf[b] = tag); then, chunk by chunk, waits for
/// the flags of the other ranks (rf0 / rf1 / rf2) and sums their data (r0 / r1 / r2; NULL = me or not a rank).
/// Every chunk of a block is written before it reads any. n % 4 == 0. grid <= ceil(n / BULK_CH), block 256.
/// In place (y = x) is fine.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4t_ar_bulk(y: *mut f32, x: *const f32, n: u32, w: *mut u32, wf: *mut u32,
    r0: *const u32, r1: *const u32, r2: *const u32, rf0: *const u32, rf1: *const u32, rf2: *const u32, me: u32, ranks: u32,
    tagp: *const u32, kofs: u32) {
    let t = (*tagp).wrapping_add(kofs);
    let tid = tid_x();
    let nch = n.div_ceil(BULK_CH);
    let xs = x as *const u32;
    let mut b = bid_x();
    while b < nch {
        let mut m = 0;
        while m < 4 {
            let i = b * BULK_CH + (m * 256 + tid) * 4;
            if i < n {
                st_vol_v4(w.add(i as usize), ld_vol_v4(xs.add(i as usize)));
            }
            m += 1;
        }
        fence_sys();
        sync_threads();
        if tid == 0 {
            st_vol_u32(wf.add(b as usize), t);
        }
        b += gdim_x();
    }
    let rp = [r0, r1, r2];
    let rf = [rf0, rf1, rf2];
    b = bid_x();
    while b < nch {
        if tid < ranks && tid != me && !rf[tid as usize].is_null() {
            let f = rf[tid as usize].add(b as usize);
            let mut k = 0u32;
            let mut t0 = 0u64;
            while ld_vol_u32(f) != t {
                k += 1;
                if k & 1023 == 0 {
                    let now = globaltimer();
                    if t0 == 0 {
                        t0 = now;
                    } else if now.wrapping_sub(t0) > 300_000_000_000 {
                        core::arch::asm!("trap;", options(nostack));
                    }
                }
            }
            fence_sys();
        }
        sync_threads();
        let mut m = 0;
        while m < 4 {
            let i = b * BULK_CH + (m * 256 + tid) * 4;
            if i < n {
                let own = ld_vol_v4(xs.add(i as usize));
                let mut acc = [0f32; 4];
                let mut first = true;
                let mut r = 0u32;
                while r < ranks && r < 3 {
                    let v = if r == me { own } else if rp[r as usize].is_null() { [0u32; 4] } else { ld_vol_v4(rp[r as usize].add(i as usize)) };
                    if r == me || !rp[r as usize].is_null() {
                        kcommon::unroll!(q in 4 => {
                            acc[q] = if first { f32::from_bits(v[q]) } else { acc[q] + f32::from_bits(v[q]) };
                        });
                        first = false;
                    }
                    r += 1;
                }
                st_vol_v4((y as *mut u32).add(i as usize), [acc[0].to_bits(), acc[1].to_bits(), acc[2].to_bits(), acc[3].to_bits()]);
            }
            m += 1;
        }
        sync_threads();
        b += gdim_x();
    }
}

/// Wait until *f == t (system scope), trapping after 300 s (a lost rank must not hang the card for good).
#[inline(always)]
unsafe fn spin_flag(f: *const u32, t: u32) {
    let mut k = 0u32;
    let mut t0 = 0u64;
    while ld_vol_u32(f) != t {
        k += 1;
        if k & 1023 == 0 {
            let now = globaltimer();
            if t0 == 0 {
                t0 = now;
            } else if now.wrapping_sub(t0) > 300_000_000_000 {
                core::arch::asm!("trap;", options(nostack));
            }
        }
    }
    fence_sys();
}

/// Bulk all-reduce as reduce-scatter + all-gather (fe-q4 Q4_TP_RS): chunk b (BULK_CH floats) is summed by rank
/// b % ranks alone, so a card reads two thirds of a partial and one third of the sums instead of two partials.
/// 1) a block stores its chunks of x that another rank sums to this rank's slot w and raises their flags (t);
/// 2) for its chunks this rank sums: waits for the other ranks' flags (t), sums in rank order exactly as q4t_ar_bulk
///    (the same bits), stores y and the sum to w, raises the flag t | 0x80;
/// 3) for the other chunks: waits for the summing rank's flag (t | 0x80) and copies its sum to y.
/// A block's waits come after its own step 1, and a card's step 1 never waits: grid <= the blocks resident at once.
/// kofs < 128. n % 4 == 0, block 256. In place (y = x) is fine.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4t_ar_rs(y: *mut f32, x: *const f32, n: u32, w: *mut u32, wf: *mut u32,
    r0: *const u32, r1: *const u32, r2: *const u32, rf0: *const u32, rf1: *const u32, rf2: *const u32, me: u32, ranks: u32,
    tagp: *const u32, kofs: u32) {
    let t = (*tagp).wrapping_add(kofs);
    let tr = t | 0x80;
    let tid = tid_x();
    let nch = n.div_ceil(BULK_CH);
    let xs = x as *const u32;
    let ys = y as *mut u32;
    let rp = [r0, r1, r2];
    let rf = [rf0, rf1, rf2];
    let mut b = bid_x();
    while b < nch {
        if b % ranks != me {
            let mut m = 0;
            while m < 4 {
                let i = b * BULK_CH + (m * 256 + tid) * 4;
                if i < n {
                    st_vol_v4(w.add(i as usize), ld_vol_v4(xs.add(i as usize)));
                }
                m += 1;
            }
            fence_sys();
            sync_threads();
            if tid == 0 {
                st_vol_u32(wf.add(b as usize), t);
            }
        }
        b += gdim_x();
    }
    b = bid_x();
    while b < nch {
        if b % ranks == me {
            if tid < ranks && tid != me && !rf[tid as usize].is_null() {
                spin_flag(rf[tid as usize].add(b as usize), t);
            }
            sync_threads();
            let mut m = 0;
            while m < 4 {
                let i = b * BULK_CH + (m * 256 + tid) * 4;
                if i < n {
                    let own = ld_vol_v4(xs.add(i as usize));
                    let mut acc = [0f32; 4];
                    let mut first = true;
                    let mut r = 0u32;
                    while r < ranks && r < 3 {
                        let v = if r == me { own } else if rp[r as usize].is_null() { [0u32; 4] } else { ld_vol_v4(rp[r as usize].add(i as usize)) };
                        if r == me || !rp[r as usize].is_null() {
                            kcommon::unroll!(q in 4 => {
                                acc[q] = if first { f32::from_bits(v[q]) } else { acc[q] + f32::from_bits(v[q]) };
                            });
                            first = false;
                        }
                        r += 1;
                    }
                    let s = [acc[0].to_bits(), acc[1].to_bits(), acc[2].to_bits(), acc[3].to_bits()];
                    st_vol_v4(ys.add(i as usize), s);
                    st_vol_v4(w.add(i as usize), s);
                }
                m += 1;
            }
            fence_sys();
            sync_threads();
            if tid == 0 {
                st_vol_u32(wf.add(b as usize), tr);
            }
        }
        b += gdim_x();
    }
    b = bid_x();
    while b < nch {
        let o = b % ranks;
        if o != me && o < 3 && !rp[o as usize].is_null() {
            if tid == 0 {
                spin_flag(rf[o as usize].add(b as usize), tr);
            }
            sync_threads();
            let mut m = 0;
            while m < 4 {
                let i = b * BULK_CH + (m * 256 + tid) * 4;
                if i < n {
                    st_vol_v4(ys.add(i as usize), ld_vol_v4(rp[o as usize].add(i as usize)));
                }
                m += 1;
            }
            sync_threads();
        }
        b += gdim_x();
    }
}

/// Three-rank ring all-gather + sum in rank order (two hops, one inbound and one outbound flow a card): words of x
/// to the next rank slot A (na), wait for the previous rank x in my slot A (ma), forward it to the next rank slot B
/// (nb), wait for the rank before that in my slot B (mb); y = (p0 + p1) + p2. tag = *tagp + kofs. n even.
/// grid ceil(n / 512), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4t_ar_ring3(y: *mut f32, x: *const f32, n: u32, na: *mut u32, nb: *mut u32, ma: *const u32,
    mb: *const u32, me: u32, tagp: *const u32, kofs: u32) {
    let i = (bid_x() * 256 + tid_x()) * 2;
    if i >= n {
        return;
    }
    let t = (*tagp).wrapping_add(kofs);
    let a0 = *x.add(i as usize);
    let a1 = *x.add(i as usize + 1);
    st_vol_v4(na.add(2 * i as usize), [a0.to_bits(), t, a1.to_bits(), t]);
    let (b0, b1) = ll_get2(ma.add(2 * i as usize), t);
    st_vol_v4(nb.add(2 * i as usize), [b0.to_bits(), t, b1.to_bits(), t]);
    let (c0, c1) = ll_get2(mb.add(2 * i as usize), t);
    // x is rank me, b rank me - 1, c rank me - 2 (mod 3)
    let mut v0 = [0.0f32; 3];
    let mut v1 = [0.0f32; 3];
    v0[me as usize] = a0;
    v1[me as usize] = a1;
    v0[((me + 2) % 3) as usize] = b0;
    v1[((me + 2) % 3) as usize] = b1;
    v0[((me + 1) % 3) as usize] = c0;
    v1[((me + 1) % 3) as usize] = c1;
    *y.add(i as usize) = (v0[0] + v0[1]) + v0[2];
    *y.add(i as usize + 1) = (v1[0] + v1[1]) + v1[2];
}

/// Flag ping only (the latency floor of a cross-card handshake): thread 0 stores tag to w0 / w1 (NULL = skip), then
/// spins until every rank flag in f (local memory or host; [3] u32 at stride 32 words) other than me holds it or a
/// later tag (a fast rank may already have raised the next one).
/// grid 1, block 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4t_ping(w0: *mut u32, w1: *mut u32, f: *const u32, me: u32, ranks: u32,
    tagp: *const u32, kofs: u32) {
    if tid_x() == 0 {
        let t = (*tagp).wrapping_add(kofs);
        if !w0.is_null() {
            st_vol_u32(w0, t);
        }
        if !w1.is_null() {
            st_vol_u32(w1, t);
        }
        let mut r = 0;
        while r < ranks {
            if r != me {
                while (ld_vol_u32(f.add(32 * r as usize)).wrapping_sub(t) as i32) < 0 {}
            }
            r += 1;
        }
    }
}

/// y[i] = x[i] + x[i] + x[i] in the all-reduce shape without any exchange (the launch floor). grid ceil(n / 512),
/// block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4t_ar_local(y: *mut f32, x: *const f32, n: u32) {
    let i = (bid_x() * 256 + tid_x()) * 2;
    if i >= n {
        return;
    }
    let a0 = *x.add(i as usize);
    let a1 = *x.add(i as usize + 1);
    *y.add(i as usize) = (a0 + a0) + a0;
    *y.add(i as usize + 1) = (a1 + a1) + a1;
}

/// The MoE output after the tensor-parallel all-reduce of the routed sums: acc [rows][2048] (every rank routed sum,
/// added in rank order), then q4f_moe_comb arithmetic from there (out = routed + shared x gate, the stream update).
/// grid = (2048 / 256, rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4t_moe_fin(res: *mut f32, acc: *const f32, sh: *const f32, lg: *const f32, ldl: u32,
    inj: *const f32, ldi: u32, out_out: *mut f32, fl: u32) {
    let r = bid_y();
    let c = bid_x() * 256 + tid_x();
    let a = *acc.add((r * crate::moe::D + c) as usize);
    crate::moe::comb_finish::<false>(res, a, sh, lg, ldl, inj, ldi, core::ptr::null_mut(), out_out, fl & !8, r, c, 0, 4);
}

/// vals[r] = x[r ldx + ids[r]] (the logit of each row argmax). grid 1, block 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4t_take(vals: *mut f32, x: *const f32, ldx: u32, ids: *const u32, rows: u32) {
    let mut r = tid_x();
    while r < rows {
        *vals.add(r as usize) = *x.add(r as usize * ldx as usize + *ids.add(r as usize) as usize);
        r += 32;
    }
}
