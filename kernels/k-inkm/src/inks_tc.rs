//! Inkling-2-Small tensor-core attention over the K / V cache (prompt chunks; any row count): the arithmetic of
//! `inks_attn_cache` / `inks_attn_cache6` with the products on mma.m16n8k16 (bf16 in, f32 sums). Scores
//! s = bf16(bf16(bf16(q . k) / sqrt 128) + bias), bias = bf16(rs . proj[:, dist]) for dist < rel (the reference's
//! sequential f32 sum), keys in [max(0, pos - window + 1), pos] (window 0: from 0); softmax over the keys and the sink in
//! f32; p = bf16(exp(s - m) / z) after normalisation; out = bf16(sum p v). 6-bit K / V (qmode 1): Mini's semantics as in
//! `inks_attn_cache6` (q rotated by H32 / sqrt 32 per group and rounded to bf16, dequantised K / V rounded to bf16, the
//! output rotated back in f32 and rounded once).
//!
//! One block a (16-row query tile, kv head), one warp a query head of that kv head (gqa warps), so every K / V tile in
//! shared memory serves all of them. Keys run in 64-key tiles at absolute positions, grouped into `gkeys`-key groups at
//! absolute positions. Pass 1, per group: each lane's running (max, sum) over its key columns, one rescale a key tile; at
//! the group's end the lane quad is combined in lane order and the group's (max, sum) is folded into the row's in group
//! order (the sink last). Pass 2, per group: the p-weighted V sum from zero, added to the row's total in group order
//! (from 0.0; the running total of a tile with several groups waits in `obuf`). So a row's bits depend only on its own
//! keys and its position: never on the other rows of the tile, the chunking of the prompt, or how many groups one block
//! runs (a split-key form running one group a block and combining in group order gives the same bits).
use crate::*;
use kcommon::mma::*;
use kcommon::smem::{dyn_base, Shared, SmemIo};
use kcommon::*;

const PITCH: u32 = 272; // 128 bf16 + 16 B pad
const TILE: u32 = 64 * PITCH;
const NEG: f32 = -3.0e38;
const KV6_REC: u32 = 104;
const R32: f32 = 0.176_776_7;

/// proj [16][rel] -> projt [rel][16] (bf16): the 16 relative weights of one distance contiguous.
/// grid = ceil(rel * 16 / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_proj_t(out: *mut u16, proj: *const u16, rel: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let i = bid_x() * bdim_x() + tid_x();
    if i < rel * 16 {
        let (d, c) = (i / 16, i % 16);
        *out.add(i as usize) = *proj.add((c * rel + d) as usize);
    }
}

/// 64 bf16 keys from kb of one kv head (`src` at its first channel, slot stride `kstride`) into a smem tile; keys
/// outside [lo, hi] are zero-filled (never read from the cache).
#[inline(always)]
unsafe fn atc_load(dst: Shared<u8>, src: *const u16, kstride: u32, kb: u32, lo: u32, hi: u32, ring: u32) {
    atc_load_n(dst, src, kstride, kb, lo, hi, ring, 64);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn atc_load_n(dst: Shared<u8>, src: *const u16, kstride: u32, kb: u32, lo: u32, hi: u32, ring: u32, nk: u32) {
    let n = bdim_x();
    let mut i = tid_x();
    while i < nk * 16 {
        let r = i >> 4;
        let c = i & 15;
        let key = kb + r;
        let d = dst.byte_add(r * PITCH + c * 16).addr();
        if key >= lo && key <= hi {
            cp_async_16(d, src.add(((key % ring) * kstride + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, src as *const u8, 0);
        }
        i += n;
    }
}

/// 64 keys from kb of kv head kh out of 6-bit records ([slot >> 6][kvh][slot & 63][104], k-inkm inks_kv_store6),
/// dequantised (rotated basis) and rounded to bf16 as `inks_attn_cache6` does; keys outside [lo, hi] zero.
/// One (key, group of 32 channels) a job.
#[inline(always)]
unsafe fn atc_load6(dst: Shared<u8>, src: *const u8, kvh: u32, kh: u32, kb: u32, lo: u32, hi: u32, ring: u32) {
    atc_load6_n(dst, src, kvh, kh, kb, lo, hi, ring, 64);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn atc_load6_n(dst: Shared<u8>, src: *const u8, kvh: u32, kh: u32, kb: u32, lo: u32, hi: u32, ring: u32, nk: u32) {
    let n = bdim_x();
    let mut jid = tid_x();
    while jid < nk * 4 {
        let r = jid >> 2;
        let g = jid & 3;
        let key = kb + r;
        let o = dst.byte_add(r * PITCH + g * 64);
        let mut w = [0u32; 16];
        if key >= lo && key <= hi {
            let slot = key % ring;
            let rec = src.add(((((slot >> 6) * kvh + kh) * 64 + (slot & 63)) * 104) as usize);
            let a0 = *(rec.add(24 * g as usize) as *const u64);
            let a1 = *(rec.add(24 * g as usize + 8) as *const u64);
            let a2 = *(rec.add(24 * g as usize + 16) as *const u64);
            let sc = bf(*(rec.add((96 + 2 * g) as usize) as *const u16)) * (1.0 / 64.0);
            let words = [a0, a1, a2, 0u64];
            let mut v = [0.0f32; 32];
            kcommon::unroll!(k in 32 => {
                const BP: usize = 6 * k;
                const W: usize = BP >> 6;
                const OFF: u32 = (BP & 63) as u32;
                let mut x = words[W] >> OFF;
                if OFF > 58 {
                    x |= words[W + 1] << (64 - OFF);
                }
                v[k] = (2 * ((x & 63) as i32) - 63) as f32 * sc;
            });
            kcommon::unroll!(j in 16 => {
                w[j] = bf16::pack2(v[2 * j], v[2 * j + 1]);
            });
        }
        kcommon::unroll!(j in 8 => {
            <[u32; 2] as SmemIo>::sts(o.byte_add(8 * j as u32).addr(), [w[2 * j], w[2 * j + 1]]);
        });
        jid += n;
    }
}

/// 6-bit K / V, asynchronous form: the raw records of `nk` keys from kb (64- or 32-aligned; records of a kv head are
/// contiguous within a 64-slot block, ring a multiple of 64) copied into `raw` with cp.async (nk * 104 bytes).
#[inline(always)]
unsafe fn raw6_issue(raw: Shared<u8>, src: *const u8, kvh: u32, kh: u32, kb: u32, ring: u32, nk: u32) {
    let slot = kb % ring;
    let rec = src.add(((((slot >> 6) * kvh + kh) * 64 + (slot & 63)) * KV6_REC) as usize);
    let n = bdim_x();
    let mut i = tid_x();
    while i < nk * KV6_REC / 16 {
        cp_async_16(raw.byte_add(i * 16).addr(), rec.add((i * 16) as usize));
        i += n;
    }
}

/// The records `raw6_issue` copied, dequantised (rotated basis) and rounded to bf16 into a tile, with the arithmetic of
/// `atc_load6`; keys outside [lo, hi] zero. One (key, group of 32 channels) a job.
#[inline(always)]
unsafe fn raw6_dq(dst: Shared<u8>, raw: Shared<u8>, kb: u32, lo: u32, hi: u32, nk: u32) {
    let n = bdim_x();
    let mut jid = tid_x();
    while jid < nk * 4 {
        let r = jid >> 2;
        let g = jid & 3;
        let key = kb + r;
        let o = dst.byte_add(r * PITCH + g * 64);
        let mut w = [0u32; 16];
        if key >= lo && key <= hi {
            let rec = raw.byte_add(r * KV6_REC);
            let ld64 = |off: u32| -> u64 {
                let p = <[u32; 2] as SmemIo>::lds(rec.byte_add(off).addr());
                (p[0] as u64) | ((p[1] as u64) << 32)
            };
            let a0 = ld64(24 * g);
            let a1 = ld64(24 * g + 8);
            let a2 = ld64(24 * g + 16);
            let scw = <u32 as SmemIo>::lds(rec.byte_add(96 + 4 * (g / 2)).addr());
            let sb = if g & 1 == 0 { scw & 0xffff } else { scw >> 16 };
            let sc = bf(sb as u16) * (1.0 / 64.0);
            let words = [a0, a1, a2, 0u64];
            let mut v = [0.0f32; 32];
            kcommon::unroll!(k in 32 => {
                const BP: usize = 6 * k;
                const W: usize = BP >> 6;
                const OFF: u32 = (BP & 63) as u32;
                let mut x = words[W] >> OFF;
                if OFF > 58 {
                    x |= words[W + 1] << (64 - OFF);
                }
                v[k] = (2 * ((x & 63) as i32) - 63) as f32 * sc;
            });
            kcommon::unroll!(j in 16 => {
                w[j] = bf16::pack2(v[2 * j], v[2 * j + 1]);
            });
        }
        kcommon::unroll!(j in 8 => {
            <[u32; 2] as SmemIo>::sts(o.byte_add(8 * j as u32).addr(), [w[2 * j], w[2 * j + 1]]);
        });
        jid += n;
    }
}

/// grid = (ceil(rows / 16), kvh), block = 32 * (heads / kvh) (at most 8 warps), dynamic smem = 4 * 64 * 272 +
/// (heads / kvh) * 1024. q bf16 [rows][heads * 128]; K / V cache: qmode 0 bf16, key at position j in slot j % ring
/// (slot stride kvh * 128); qmode 1 6-bit records (ring a multiple of 64); rs bf16 [rows][heads * 16]; projt bf16
/// [rel][16] (`inks_proj_t`); sink bf16 [rows][heads]; obuf f32 [rows][heads * 128] scratch (tiles whose keys span
/// several groups); out bf16 [rows][heads * 128]. Row i is at position pos0 + i. `gkeys` is a multiple of 64.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tc(out: *mut u16, stat: *mut f32, obuf: *mut f32, q: *const u16, kc: *const u8, vc: *const u8,
    rs: *const u16, projt: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32, pos0: u32, ring: u32, rows: u32,
    gkeys: u32, qmode: u32) {
    atc_body::<2>(out, stat, obuf, q, kc, vc, rs, projt, sink, heads, kvh, rel, window, pos0, ring, rows, gkeys, qmode);
}

/// `inks_attn_tc` pass 1 alone: the rows' (max, sum) after the sink into stat f32 [rows][heads][2]. No V tiles and no
/// P V accumulators (more blocks a SM). Same grid / block; dynamic smem = 2 * 64 * 272 + (heads / kvh) * 1024.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tc1(out: *mut u16, stat: *mut f32, obuf: *mut f32, q: *const u16, kc: *const u8, vc: *const u8,
    rs: *const u16, projt: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32, pos0: u32, ring: u32, rows: u32,
    gkeys: u32, qmode: u32) {
    atc_body::<0>(out, stat, obuf, q, kc, vc, rs, projt, sink, heads, kvh, rel, window, pos0, ring, rows, gkeys, qmode);
}

/// `inks_attn_tc` pass 2 alone, the statistics from `inks_attn_tc1`: 32-key tiles (the P V sums run over the keys in the
/// same 16-key steps, so the bits are those of `inks_attn_tc`), two blocks a SM. Same grid / block; dynamic smem =
/// 4 * 32 * 272 + (heads / kvh) * 1024.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tc2(out: *mut u16, stat: *mut f32, obuf: *mut f32, q: *const u16, kc: *const u8, vc: *const u8,
    rs: *const u16, projt: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32, pos0: u32, ring: u32, rows: u32,
    gkeys: u32, qmode: u32) {
    atc2_body(out, stat, obuf, q, kc, vc, rs, projt, sink, heads, kvh, rel, window, pos0, ring, rows, gkeys, qmode);
}

/// PH 0: pass 1 only (statistics to stat); 1: pass 2 only (statistics from stat); 2: both.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn atc_body<const PH: u32>(out: *mut u16, stat: *mut f32, obuf: *mut f32, q: *const u16, kc: *const u8, vc: *const u8, rs: *const u16,
    projt: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32, pos0: u32, ring: u32, rows: u32,
    gkeys: u32, qmode: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let smem: Shared<u8> = dyn_base();
    let gqa = heads / kvh;
    // the last tiles (most keys) first
    let qi = gdim_x() - 1 - bid_x();
    let kh = bid_y();
    let wid = warp_id();
    let h = kh * gqa + wid;
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let qbase = qi * 16;
    let nv = if rows - qbase < 16 { rows - qbase } else { 16 };
    let lo_of = |p: u32| if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
    let tile_lo = lo_of(pos0 + qbase);
    let tile_hi = pos0 + qbase + nv - 1;
    let kstride = kvh * 128;
    let ldo = heads * 128;
    let rsw: Shared<f32> = smem.byte_add(if PH == 0 { 2 * TILE } else { 4 * TILE } + wid * 1024).cast();
    let kt = |b: u32| -> Shared<u8> { smem.byte_add(b * TILE) };
    let vt = |b: u32| -> Shared<u8> { smem.byte_add((2 + b) * TILE) };
    let rawk = |b: u32| -> Shared<u8> { smem.byte_add(TILE + b * 6656) };
    let rawv = |b: u32| -> Shared<u8> { smem.byte_add(3 * TILE + b * 6656) };
    let load_k = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawk(b), kc, kvh, kh, kb, ring, 64);
        } else {
            atc_load(kt(b), (kc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring);
        }
    };
    let load_v = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawv(b), vc, kvh, kh, kb, ring, 64);
        } else {
            atc_load(vt(b), (vc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring);
        }
    };
    // this warp's relative states (f32); its query rows staged in the V tiles (rotated and rounded for 6-bit K / V)
    let mut i = l;
    while i < 256 {
        let r = i >> 4;
        rsw.set(i, if r < nv { bf(*rs.add(((qbase + r) * heads * 16 + h * 16 + (i & 15)) as usize)) } else { 0.0 });
        i += 32;
    }
    let qs: Shared<u8> = smem.byte_add(if PH == 0 { 0 } else { 2 * TILE } + wid * 16 * PITCH);
    let mut jb = l;
    while jb < 64 {
        let (r, gg) = (jb >> 2, jb & 3);
        let mut v = [0.0f32; 32];
        if r < nv {
            let src = q.add(((qbase + r) * ldo + h * 128 + gg * 32) as usize) as *const u32;
            kcommon::unroll!(k in 16 => {
                let w = *src.add(k);
                v[2 * k] = bf16::lo(w);
                v[2 * k + 1] = bf16::hi(w);
            });
        }
        if qmode != 0 {
            kcommon::unroll!(st in [1, 2, 4, 8, 16] => {
                kcommon::unroll!(i in 32 => {
                    if i & st == 0 {
                        let a = v[i];
                        let b = v[i + st];
                        v[i] = a + b;
                        v[i + st] = a - b;
                    }
                });
            });
            kcommon::unroll!(k in 32 => {
                v[k] *= R32;
            });
        }
        let o = qs.byte_add(r * PITCH + gg * 64);
        kcommon::unroll!(j in 8 => {
            <[u32; 2] as SmemIo>::sts(o.byte_add(8 * j as u32).addr(), [bf16::pack2(v[4 * j], v[4 * j + 1]), bf16::pack2(v[4 * j + 2], v[4 * j + 3])]);
        });
        jb += 32;
    }
    sync_threads();
    let mut qf = [[0u32; 4]; 8];
    kcommon::unroll!(ks in 8 => {
        qf[ks] = ldmatrix_x4(qs.byte_add((l & 15) * PITCH + (ks as u32 * 2 + (l >> 4)) * 16).addr());
    });
    sync_threads();
    let (ra, rb_) = (g, g + 8);
    let (va, vb) = (ra < nv, rb_ < nv);
    let (pa, pb) = (pos0 + qbase + ra, pos0 + qbase + rb_);
    let (lo_a, lo_b) = (lo_of(pa), lo_of(pb));
    // interior-tile test: the last row's first key and the first row's position
    let (lo_last, p_first) = (lo_of(tile_hi), pos0 + qbase);
    // bias of row r (0..16 of the tile) at distance dist < rel: bf16 of the sequential f32 sum, as the reference
    // pass 1 alone (PH 0) has registers to spare: the two rows' relative states held in registers (same values)
    let mut rsr = [[0.0f32; 16]; 2];
    if PH == 0 {
        kcommon::unroll!(c in 16 => {
            rsr[0][c] = rsw.at(ra * 16 + c as u32);
            rsr[1][c] = rsw.at(rb_ * 16 + c as u32);
        });
    }
    let bias = |r: u32, second: bool, dist: u32| -> f32 {
        let pp = projt.add((dist * 16) as usize) as *const [u32; 4];
        let pv = [bf16::unpack8(*pp), bf16::unpack8(*pp.add(1))];
        let rr = rsw.add(r * 16);
        let mut b = 0.0f32;
        kcommon::unroll!(c in 16 => {
            let x = if PH == 0 { if second { rsr[1][c] } else { rsr[0][c] } } else { rr.at(c as u32) };
            b += x * pv[c / 8][c % 8];
        });
        rb(b)
    };
    // the warp's scores of one key tile (smem $kt, keys $kb..): s[nt][e] = (row a, key 2 t4), (a, 2 t4 + 1), (b, ..),
    // masked keys NEG
    macro_rules! scores {
        ($kt:expr, $kb:expr, $s:ident) => {
            let mut $s = [[NEG; 4]; 8];
            {
                let mut acc = [[0.0f32; 4]; 8];
                kcommon::unroll!(ks in 8 => {
                    kcommon::unroll!(np in 4 => {
                        let b = ldmatrix_x4($kt.byte_add((np as u32 * 16 + (l & 7) + ((l >> 4) << 3)) * PITCH
                            + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
                        mma_bf16_16816(&mut acc[2 * np], qf[ks], [b[0], b[1]]);
                        mma_bf16_16816(&mut acc[2 * np + 1], qf[ks], [b[2], b[3]]);
                    });
                });
                if $kb >= lo_last && $kb + 63 + rel <= p_first {
                    // interior tile: every key visible to every row, no relative bias (same arithmetic, no tests)
                    kcommon::unroll!(nt in 8 => {
                        kcommon::unroll!(e in 4 => {
                            $s[nt][e] = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                        });
                    });
                } else {
                kcommon::unroll!(nt in 8 => {
                    kcommon::unroll!(e in 4 => {
                        let (row_p, lo, valid, rr) = if e < 2 { (pa, lo_a, va, ra) } else { (pb, lo_b, vb, rb_) };
                        let key = $kb + nt as u32 * 8 + 2 * t4 + (e as u32 & 1);
                        if valid && key >= lo && key <= row_p {
                            let dist = row_p - key;
                            let mut sv = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                            if dist < rel {
                                sv = rb(sv + bias(rr, e >= 2, dist));
                            }
                            $s[nt][e] = sv;
                        }
                    });
                });
                }
            }
        };
    }
    let c_first = tile_lo / 64;
    let c_last = tile_hi / 64;
    let gpc = gkeys / 64;
    let gstart = |c: u32| c == c_first || c % gpc == 0;
    let gend = |c: u32| c == c_last || (c + 1) % gpc == 0;
    // ---- pass 1: row statistics ----
    let (mut gma, mut gza, mut gmb, mut gzb) = (-1.0e30f32, 0.0f32, -1.0e30f32, 0.0f32);
    if PH != 1 {
    let (mut ma, mut la, mut mb, mut lb) = (-1.0e30f32, 0.0f32, -1.0e30f32, 0.0f32);
    load_k(0, c_first * 64);
    cp_async_commit();
    let mut c = c_first;
    while c <= c_last {
        let buf = (c - c_first) & 1;
        if c < c_last {
            load_k(buf ^ 1, (c + 1) * 64);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        if qmode != 0 {
            raw6_dq(kt(0), rawk(buf), c * 64, tile_lo, tile_hi, 64);
            sync_threads();
        }
        if gstart(c) {
            ma = -1.0e30;
            la = 0.0;
            mb = -1.0e30;
            lb = 0.0;
        }
        scores!(if qmode != 0 { kt(0) } else { kt(buf) }, c * 64, s);
        let (mut ca, mut cb) = (ma, mb);
        kcommon::unroll!(nt in 8 => {
            kcommon::unroll!(e in 4 => {
                let sv = s[nt][e];
                if e < 2 {
                    if sv > ca { ca = sv; }
                } else if sv > cb {
                    cb = sv;
                }
            });
        });
        let (mut za, mut zb) = (0.0f32, 0.0f32);
        kcommon::unroll!(nt in 8 => {
            kcommon::unroll!(e in 4 => {
                let sv = s[nt][e];
                if sv > NEG {
                    if e < 2 { za += ex(sv - ca); } else { zb += ex(sv - cb); }
                }
            });
        });
        la = la * ex(ma - ca) + za;
        ma = ca;
        lb = lb * ex(mb - cb) + zb;
        mb = cb;
        if gend(c) {
            // quad combine in lane order, then the group folded into the row's statistics
            let quad = |m: f32, ls: f32| -> (f32, f32) {
                let mut mm = -1.0e30f32;
                let mut ms = [0.0f32; 4];
                let mut lsv = [0.0f32; 4];
                kcommon::unroll!(k in 4 => {
                    ms[k] = warp::shfl_idx(m, (l & !3) + k as u32);
                    lsv[k] = warp::shfl_idx(ls, (l & !3) + k as u32);
                    if ms[k] > mm { mm = ms[k]; }
                });
                let mut tl = 0.0f32;
                kcommon::unroll!(k in 4 => {
                    tl += lsv[k] * ex(ms[k] - mm);
                });
                (mm, tl)
            };
            let (qma, qla) = quad(ma, la);
            let (qmb, qlb) = quad(mb, lb);
            let na = if qma > gma { qma } else { gma };
            gza = gza * ex(gma - na) + qla * ex(qma - na);
            gma = na;
            let nb = if qmb > gmb { qmb } else { gmb };
            gzb = gzb * ex(gmb - nb) + qlb * ex(qmb - nb);
            gmb = nb;
        }
        sync_threads();
        c += 1;
    }
    // the sink, last
    {
        let ska = if va { bf(*sink.add(((qbase + ra) * heads + h) as usize)) } else { 0.0 };
        let skb = if vb { bf(*sink.add(((qbase + rb_) * heads + h) as usize)) } else { 0.0 };
        let na = if ska > gma { ska } else { gma };
        gza = gza * ex(gma - na) + ex(ska - na);
        gma = na;
        let nb = if skb > gmb { skb } else { gmb };
        gzb = gzb * ex(gmb - nb) + ex(skb - nb);
        gmb = nb;
    }
    } else {
        if va {
            gma = *stat.add((((qbase + ra) * heads + h) * 2) as usize);
            gza = *stat.add((((qbase + ra) * heads + h) * 2 + 1) as usize);
        }
        if vb {
            gmb = *stat.add((((qbase + rb_) * heads + h) * 2) as usize);
            gzb = *stat.add((((qbase + rb_) * heads + h) * 2 + 1) as usize);
        }
    }
    if PH == 0 {
        if t4 == 0 {
            if va {
                *stat.add((((qbase + ra) * heads + h) * 2) as usize) = gma;
                *stat.add((((qbase + ra) * heads + h) * 2 + 1) as usize) = gza;
            }
            if vb {
                *stat.add((((qbase + rb_) * heads + h) * 2) as usize) = gmb;
                *stat.add((((qbase + rb_) * heads + h) * 2 + 1) as usize) = gzb;
            }
        }
        return;
    }
    // ---- pass 2: p = bf16(exp(s - m) / z), the group sums of P V added in group order ----
    let mut og = [[0.0f32; 4]; 16];
    let first_group = c_first / gpc;
    let (oa, ob_) = (((qbase + ra) * ldo + h * 128 + 2 * t4) as usize, ((qbase + rb_) * ldo + h * 128 + 2 * t4) as usize);
    load_k(0, c_first * 64);
    load_v(0, c_first * 64);
    cp_async_commit();
    let mut c = c_first;
    while c <= c_last {
        let buf = (c - c_first) & 1;
        if c < c_last {
            load_k(buf ^ 1, (c + 1) * 64);
            load_v(buf ^ 1, (c + 1) * 64);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        if qmode != 0 {
            raw6_dq(kt(0), rawk(buf), c * 64, tile_lo, tile_hi, 64);
            raw6_dq(vt(0), rawv(buf), c * 64, tile_lo, tile_hi, 64);
            sync_threads();
        }
        if gstart(c) {
            og = [[0.0f32; 4]; 16];
        }
        scores!(if qmode != 0 { kt(0) } else { kt(buf) }, c * 64, s);
        let pv = |sv: f32, m: f32, z: f32| -> f32 { if sv > NEG { rb(ex(sv - m) / z) } else { 0.0 } };
        let vtb = if qmode != 0 { vt(0) } else { vt(buf) };
        kcommon::unroll!(kk in 4 => {
            let pf = [
                bf16::pack2(pv(s[2 * kk][0], gma, gza), pv(s[2 * kk][1], gma, gza)),
                bf16::pack2(pv(s[2 * kk][2], gmb, gzb), pv(s[2 * kk][3], gmb, gzb)),
                bf16::pack2(pv(s[2 * kk + 1][0], gma, gza), pv(s[2 * kk + 1][1], gma, gza)),
                bf16::pack2(pv(s[2 * kk + 1][2], gmb, gzb), pv(s[2 * kk + 1][3], gmb, gzb)),
            ];
            kcommon::unroll!(dp in 8 => {
                let vb4 = ldmatrix_x4_trans(vtb.byte_add((kk as u32 * 16 + (l & 7) + 8 * ((l >> 3) & 1)) * PITCH
                    + (dp as u32 * 16 + (l >> 4) * 8) * 2).addr());
                mma_bf16_16816(&mut og[2 * dp], pf, [vb4[0], vb4[1]]);
                mma_bf16_16816(&mut og[2 * dp + 1], pf, [vb4[2], vb4[3]]);
            });
        });
        if gend(c) {
            // the row total: 0.0 + group sums in group order (kept in obuf between groups)
            let first = c / gpc == first_group;
            kcommon::unroll!(nt in 16 => {
                let (xa, xb) = if first {
                    ((0.0f32, 0.0f32), (0.0f32, 0.0f32))
                } else {
                    let pa_ = obuf.add(oa + nt * 8) as *const [f32; 2];
                    let pb_ = obuf.add(ob_ + nt * 8) as *const [f32; 2];
                    let (a2, b2) = (if va { *pa_ } else { [0.0; 2] }, if vb { *pb_ } else { [0.0; 2] });
                    ((a2[0], a2[1]), (b2[0], b2[1]))
                };
                og[nt][0] = xa.0 + og[nt][0];
                og[nt][1] = xa.1 + og[nt][1];
                og[nt][2] = xb.0 + og[nt][2];
                og[nt][3] = xb.1 + og[nt][3];
                if c != c_last {
                    if va {
                        *(obuf.add(oa + nt * 8) as *mut [f32; 2]) = [og[nt][0], og[nt][1]];
                    }
                    if vb {
                        *(obuf.add(ob_ + nt * 8) as *mut [f32; 2]) = [og[nt][2], og[nt][3]];
                    }
                }
            });
        }
        sync_threads();
        c += 1;
    }
    // ---- output: staged per warp (f32 [16][128]) in the free tiles, rotated back (6-bit), one bf16 rounding ----
    let ost: Shared<f32> = smem.byte_add(wid * 8192).cast();
    kcommon::unroll!(nt in 16 => {
        let col = nt as u32 * 8 + 2 * t4;
        ost.set(ra * 128 + col, og[nt][0]);
        ost.set(ra * 128 + col + 1, og[nt][1]);
        ost.set(rb_ * 128 + col, og[nt][2]);
        ost.set(rb_ * 128 + col + 1, og[nt][3]);
    });
    sync_threads();
    let mut r = 0u32;
    while r < nv {
        let mut gg = 0u32;
        while gg < 4 {
            let mut x = ost.at(r * 128 + gg * 32 + l);
            if qmode != 0 {
                let mut m = 1;
                while m < 32 {
                    let p = warp::shfl_xor(x, m);
                    x = if l & m == 0 { x + p } else { p - x };
                    m <<= 1;
                }
                x *= R32;
            }
            *out.add(((qbase + r) * ldo + h * 128 + gg * 32 + l) as usize) = tb(x);
            gg += 1;
        }
        r += 1;
    }
}

const TILE32: u32 = 32 * PITCH;

/// Pass 2 of `inks_attn_tc` over 32-key tiles (double-buffered K and V of 32 keys: 41 KB with the relative states), the
/// statistics from `stat`. Every per-element operation and the order of every sum are those of `atc_body` pass 2.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn atc2_body(out: *mut u16, stat: *mut f32, obuf: *mut f32, q: *const u16, kc: *const u8, vc: *const u8, rs: *const u16,
    projt: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32, pos0: u32, ring: u32, rows: u32,
    gkeys: u32, qmode: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let _ = sink;
    let smem: Shared<u8> = dyn_base();
    let gqa = heads / kvh;
    let qi = gdim_x() - 1 - bid_x();
    let kh = bid_y();
    let wid = warp_id();
    let h = kh * gqa + wid;
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let qbase = qi * 16;
    let nv = if rows - qbase < 16 { rows - qbase } else { 16 };
    let lo_of = |p: u32| if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
    let tile_lo = lo_of(pos0 + qbase);
    let tile_hi = pos0 + qbase + nv - 1;
    let kstride = kvh * 128;
    let ldo = heads * 128;
    let rsw: Shared<f32> = smem.byte_add(4 * TILE32 + wid * 1024).cast();
    let kt = |b: u32| -> Shared<u8> { smem.byte_add(b * TILE32) };
    let vt = |b: u32| -> Shared<u8> { smem.byte_add((2 + b) * TILE32) };
    let rawk = |b: u32| -> Shared<u8> { smem.byte_add(TILE32 + b * 3328) };
    let rawv = |b: u32| -> Shared<u8> { smem.byte_add(3 * TILE32 + b * 3328) };
    let load_k = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawk(b), kc, kvh, kh, kb, ring, 32);
        } else {
            atc_load_n(kt(b), (kc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring, 32);
        }
    };
    let load_v = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawv(b), vc, kvh, kh, kb, ring, 32);
        } else {
            atc_load_n(vt(b), (vc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring, 32);
        }
    };
    let mut i = l;
    while i < 256 {
        let r = i >> 4;
        rsw.set(i, if r < nv { bf(*rs.add(((qbase + r) * heads * 16 + h * 16 + (i & 15)) as usize)) } else { 0.0 });
        i += 32;
    }
    // query rows staged 4 warps at a time in the tile area (16 rows of 272 B a warp), as `atc_body` stages them
    let mut qf = [[0u32; 4]; 8];
    let mut round = 0u32;
    while round * 4 < gqa {
        if wid / 4 == round {
            let qs: Shared<u8> = smem.byte_add((wid % 4) * 16 * PITCH);
            let mut jb = l;
            while jb < 64 {
                let (r, gg) = (jb >> 2, jb & 3);
                let mut v = [0.0f32; 32];
                if r < nv {
                    let src = q.add(((qbase + r) * ldo + h * 128 + gg * 32) as usize) as *const u32;
                    kcommon::unroll!(k in 16 => {
                        let w = *src.add(k);
                        v[2 * k] = bf16::lo(w);
                        v[2 * k + 1] = bf16::hi(w);
                    });
                }
                if qmode != 0 {
                    kcommon::unroll!(st in [1, 2, 4, 8, 16] => {
                        kcommon::unroll!(i in 32 => {
                            if i & st == 0 {
                                let a = v[i];
                                let b = v[i + st];
                                v[i] = a + b;
                                v[i + st] = a - b;
                            }
                        });
                    });
                    kcommon::unroll!(k in 32 => {
                        v[k] *= R32;
                    });
                }
                let o = qs.byte_add(r * PITCH + gg * 64);
                kcommon::unroll!(j in 8 => {
                    <[u32; 2] as SmemIo>::sts(o.byte_add(8 * j as u32).addr(), [bf16::pack2(v[4 * j], v[4 * j + 1]), bf16::pack2(v[4 * j + 2], v[4 * j + 3])]);
                });
                jb += 32;
            }
        }
        sync_threads();
        if wid / 4 == round {
            let qs: Shared<u8> = smem.byte_add((wid % 4) * 16 * PITCH);
            kcommon::unroll!(ks in 8 => {
                qf[ks] = ldmatrix_x4(qs.byte_add((l & 15) * PITCH + (ks as u32 * 2 + (l >> 4)) * 16).addr());
            });
        }
        sync_threads();
        round += 1;
    }
    let (ra, rb_) = (g, g + 8);
    let (va, vb) = (ra < nv, rb_ < nv);
    let (pa, pb) = (pos0 + qbase + ra, pos0 + qbase + rb_);
    let (lo_a, lo_b) = (lo_of(pa), lo_of(pb));
    let (lo_last, p_first) = (lo_of(tile_hi), pos0 + qbase);
    let bias = |r: u32, dist: u32| -> f32 {
        let pp = projt.add((dist * 16) as usize) as *const [u32; 4];
        let pv = [bf16::unpack8(*pp), bf16::unpack8(*pp.add(1))];
        let rr = rsw.add(r * 16);
        let mut b = 0.0f32;
        kcommon::unroll!(c in 16 => {
            b += rr.at(c as u32) * pv[c / 8][c % 8];
        });
        rb(b)
    };
    let (mut gma, mut gza, mut gmb, mut gzb) = (0.0f32, 1.0f32, 0.0f32, 1.0f32);
    if va {
        gma = *stat.add((((qbase + ra) * heads + h) * 2) as usize);
        gza = *stat.add((((qbase + ra) * heads + h) * 2 + 1) as usize);
    }
    if vb {
        gmb = *stat.add((((qbase + rb_) * heads + h) * 2) as usize);
        gzb = *stat.add((((qbase + rb_) * heads + h) * 2 + 1) as usize);
    }
    let c_first = tile_lo / 32;
    let c_last = tile_hi / 32;
    let gpc = gkeys / 32;
    let first_group = c_first / gpc;
    let gstart = |c: u32| c == c_first || c % gpc == 0;
    let gend = |c: u32| c == c_last || (c + 1) % gpc == 0;
    let (oa, ob_) = (((qbase + ra) * ldo + h * 128 + 2 * t4) as usize, ((qbase + rb_) * ldo + h * 128 + 2 * t4) as usize);
    let mut og = [[0.0f32; 4]; 16];
    load_k(0, c_first * 32);
    load_v(0, c_first * 32);
    cp_async_commit();
    let mut c = c_first;
    while c <= c_last {
        let buf = (c - c_first) & 1;
        if c < c_last {
            load_k(buf ^ 1, (c + 1) * 32);
            load_v(buf ^ 1, (c + 1) * 32);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        if qmode != 0 {
            raw6_dq(kt(0), rawk(buf), c * 32, tile_lo, tile_hi, 32);
            raw6_dq(vt(0), rawv(buf), c * 32, tile_lo, tile_hi, 32);
            sync_threads();
        }
        if gstart(c) {
            og = [[0.0f32; 4]; 16];
        }
        let kb = c * 32;
        let ktb = if qmode != 0 { kt(0) } else { kt(buf) };
        let mut s = [[NEG; 4]; 4];
        {
            let mut acc = [[0.0f32; 4]; 4];
            kcommon::unroll!(ks in 8 => {
                kcommon::unroll!(np in 2 => {
                    let b = ldmatrix_x4(ktb.byte_add((np as u32 * 16 + (l & 7) + ((l >> 4) << 3)) * PITCH
                        + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
                    mma_bf16_16816(&mut acc[2 * np], qf[ks], [b[0], b[1]]);
                    mma_bf16_16816(&mut acc[2 * np + 1], qf[ks], [b[2], b[3]]);
                });
            });
            if kb >= lo_last && kb + 31 + rel <= p_first {
                kcommon::unroll!(nt in 4 => {
                    kcommon::unroll!(e in 4 => {
                        s[nt][e] = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                    });
                });
            } else {
                kcommon::unroll!(nt in 4 => {
                    kcommon::unroll!(e in 4 => {
                        let (row_p, lo, valid, rr) = if e < 2 { (pa, lo_a, va, ra) } else { (pb, lo_b, vb, rb_) };
                        let key = kb + nt as u32 * 8 + 2 * t4 + (e as u32 & 1);
                        if valid && key >= lo && key <= row_p {
                            let dist = row_p - key;
                            let mut sv = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                            if dist < rel {
                                sv = rb(sv + bias(rr, dist));
                            }
                            s[nt][e] = sv;
                        }
                    });
                });
            }
        }
        let pv = |sv: f32, m: f32, z: f32| -> f32 { if sv > NEG { rb(ex(sv - m) / z) } else { 0.0 } };
        let vtb = if qmode != 0 { vt(0) } else { vt(buf) };
        kcommon::unroll!(kk in 2 => {
            let pf = [
                bf16::pack2(pv(s[2 * kk][0], gma, gza), pv(s[2 * kk][1], gma, gza)),
                bf16::pack2(pv(s[2 * kk][2], gmb, gzb), pv(s[2 * kk][3], gmb, gzb)),
                bf16::pack2(pv(s[2 * kk + 1][0], gma, gza), pv(s[2 * kk + 1][1], gma, gza)),
                bf16::pack2(pv(s[2 * kk + 1][2], gmb, gzb), pv(s[2 * kk + 1][3], gmb, gzb)),
            ];
            kcommon::unroll!(dp in 8 => {
                let vb4 = ldmatrix_x4_trans(vtb.byte_add((kk as u32 * 16 + (l & 7) + 8 * ((l >> 3) & 1)) * PITCH
                    + (dp as u32 * 16 + (l >> 4) * 8) * 2).addr());
                mma_bf16_16816(&mut og[2 * dp], pf, [vb4[0], vb4[1]]);
                mma_bf16_16816(&mut og[2 * dp + 1], pf, [vb4[2], vb4[3]]);
            });
        });
        if gend(c) {
            let first = c / gpc == first_group;
            kcommon::unroll!(nt in 16 => {
                let (xa, xb) = if first {
                    ((0.0f32, 0.0f32), (0.0f32, 0.0f32))
                } else {
                    let pa_ = obuf.add(oa + nt * 8) as *const [f32; 2];
                    let pb_ = obuf.add(ob_ + nt * 8) as *const [f32; 2];
                    let (a2, b2) = (if va { *pa_ } else { [0.0; 2] }, if vb { *pb_ } else { [0.0; 2] });
                    ((a2[0], a2[1]), (b2[0], b2[1]))
                };
                og[nt][0] = xa.0 + og[nt][0];
                og[nt][1] = xa.1 + og[nt][1];
                og[nt][2] = xb.0 + og[nt][2];
                og[nt][3] = xb.1 + og[nt][3];
                if c != c_last {
                    if va {
                        *(obuf.add(oa + nt * 8) as *mut [f32; 2]) = [og[nt][0], og[nt][1]];
                    }
                    if vb {
                        *(obuf.add(ob_ + nt * 8) as *mut [f32; 2]) = [og[nt][2], og[nt][3]];
                    }
                }
            });
        }
        sync_threads();
        c += 1;
    }
    // output: staged per warp through shared memory, 4 warps (8 KB each) a round
    let mut round = 0u32;
    while round * 4 < gqa {
        if wid / 4 == round {
            let ost: Shared<f32> = smem.byte_add((wid % 4) * 8192).cast();
            kcommon::unroll!(nt in 16 => {
                let col = nt as u32 * 8 + 2 * t4;
                ost.set(ra * 128 + col, og[nt][0]);
                ost.set(ra * 128 + col + 1, og[nt][1]);
                ost.set(rb_ * 128 + col, og[nt][2]);
                ost.set(rb_ * 128 + col + 1, og[nt][3]);
            });
        }
        sync_threads();
        if wid / 4 == round {
            let ost: Shared<f32> = smem.byte_add((wid % 4) * 8192).cast();
            let mut r = 0u32;
            while r < nv {
                let mut gg = 0u32;
                while gg < 4 {
                    let mut x = ost.at(r * 128 + gg * 32 + l);
                    if qmode != 0 {
                        let mut m = 1;
                        while m < 32 {
                            let p = warp::shfl_xor(x, m);
                            x = if l & m == 0 { x + p } else { p - x };
                            m <<= 1;
                        }
                        x *= R32;
                    }
                    *out.add(((qbase + r) * ldo + h * 128 + gg * 32 + l) as usize) = tb(x);
                    gg += 1;
                }
                r += 1;
            }
        }
        sync_threads();
        round += 1;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// OPTION, off by default (INKS_ATTN=flash): a flash-style single pass. NOT the reference arithmetic: the probabilities are
// rounded to bf16 before normalisation (p = bf16(exp(s - m_run)), m_run the running row maximum over 32-key tiles, the
// running sum and the output rescaled when the maximum grows, the sink folded in at the end, out = bf16(o / z)). Scores
// are those of `inks_attn_tc` bit for bit. One pass over K and V, no second Q.K product, no per-score division. A row's bits
// depend only on its keys and position (tiles at absolute positions), not on the chunking. Prompt form only (decode rows
// go through the same kernel, one row a tile).
// ---------------------------------------------------------------------------------------------------------------------

/// grid = (ceil(rows / 16), kvh), block = 32 * (heads / kvh), dynamic smem = 4 * 32 * 272 + (heads / kvh) * 1024.
/// Arguments as `inks_attn_tc` (stat and obuf unused).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tcf(out: *mut u16, stat: *mut f32, obuf: *mut f32, q: *const u16, kc: *const u8, vc: *const u8,
    rs: *const u16, projt: *const u16, sink: *const u16, heads: u32, kvh: u32, rel: u32, window: u32, pos0: u32, ring: u32, rows: u32,
    gkeys: u32, qmode: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let _ = (stat, obuf, gkeys);
    let smem: Shared<u8> = dyn_base();
    let gqa = heads / kvh;
    let qi = gdim_x() - 1 - bid_x();
    let kh = bid_y();
    let wid = warp_id();
    let h = kh * gqa + wid;
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let qbase = qi * 16;
    let nv = if rows - qbase < 16 { rows - qbase } else { 16 };
    let lo_of = |p: u32| if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
    let tile_lo = lo_of(pos0 + qbase);
    let tile_hi = pos0 + qbase + nv - 1;
    let kstride = kvh * 128;
    let ldo = heads * 128;
    let rsw: Shared<f32> = smem.byte_add(4 * TILE32 + wid * 1024).cast();
    let kt = |b: u32| -> Shared<u8> { smem.byte_add(b * TILE32) };
    let vt = |b: u32| -> Shared<u8> { smem.byte_add((2 + b) * TILE32) };
    let load_k = |dst: Shared<u8>, kb: u32| {
        if qmode != 0 {
            atc_load6_n(dst, kc, kvh, kh, kb, tile_lo, tile_hi, ring, 32);
        } else {
            atc_load_n(dst, (kc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring, 32);
        }
    };
    let load_v = |dst: Shared<u8>, kb: u32| {
        if qmode != 0 {
            atc_load6_n(dst, vc, kvh, kh, kb, tile_lo, tile_hi, ring, 32);
        } else {
            atc_load_n(dst, (vc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring, 32);
        }
    };
    let mut i = l;
    while i < 256 {
        let r = i >> 4;
        rsw.set(i, if r < nv { bf(*rs.add(((qbase + r) * heads * 16 + h * 16 + (i & 15)) as usize)) } else { 0.0 });
        i += 32;
    }
    let mut qf = [[0u32; 4]; 8];
    let mut round = 0u32;
    while round * 4 < gqa {
        if wid / 4 == round {
            let qs: Shared<u8> = smem.byte_add((wid % 4) * 16 * PITCH);
            let mut jb = l;
            while jb < 64 {
                let (r, gg) = (jb >> 2, jb & 3);
                let mut v = [0.0f32; 32];
                if r < nv {
                    let src = q.add(((qbase + r) * ldo + h * 128 + gg * 32) as usize) as *const u32;
                    kcommon::unroll!(k in 16 => {
                        let w = *src.add(k);
                        v[2 * k] = bf16::lo(w);
                        v[2 * k + 1] = bf16::hi(w);
                    });
                }
                if qmode != 0 {
                    kcommon::unroll!(st in [1, 2, 4, 8, 16] => {
                        kcommon::unroll!(i in 32 => {
                            if i & st == 0 {
                                let a = v[i];
                                let b = v[i + st];
                                v[i] = a + b;
                                v[i + st] = a - b;
                            }
                        });
                    });
                    kcommon::unroll!(k in 32 => {
                        v[k] *= R32;
                    });
                }
                let o = qs.byte_add(r * PITCH + gg * 64);
                kcommon::unroll!(j in 8 => {
                    <[u32; 2] as SmemIo>::sts(o.byte_add(8 * j as u32).addr(), [bf16::pack2(v[4 * j], v[4 * j + 1]), bf16::pack2(v[4 * j + 2], v[4 * j + 3])]);
                });
                jb += 32;
            }
        }
        sync_threads();
        if wid / 4 == round {
            let qs: Shared<u8> = smem.byte_add((wid % 4) * 16 * PITCH);
            kcommon::unroll!(ks in 8 => {
                qf[ks] = ldmatrix_x4(qs.byte_add((l & 15) * PITCH + (ks as u32 * 2 + (l >> 4)) * 16).addr());
            });
        }
        sync_threads();
        round += 1;
    }
    let (ra, rb_) = (g, g + 8);
    let (va, vb) = (ra < nv, rb_ < nv);
    let (pa, pb) = (pos0 + qbase + ra, pos0 + qbase + rb_);
    let (lo_a, lo_b) = (lo_of(pa), lo_of(pb));
    let (lo_last, p_first) = (lo_of(tile_hi), pos0 + qbase);
    let bias = |r: u32, dist: u32| -> f32 {
        let pp = projt.add((dist * 16) as usize) as *const [u32; 4];
        let pv = [bf16::unpack8(*pp), bf16::unpack8(*pp.add(1))];
        let rr = rsw.add(r * 16);
        let mut b = 0.0f32;
        kcommon::unroll!(c in 16 => {
            b += rr.at(c as u32) * pv[c / 8][c % 8];
        });
        rb(b)
    };
    let c_first = tile_lo / 32;
    let c_last = tile_hi / 32;
    let mut o = [[0.0f32; 4]; 16];
    let (mut ma, mut mb) = (-1.0e30f32, -1.0e30f32);
    let (mut la, mut lb) = (0.0f32, 0.0f32);
    load_k(kt(0), c_first * 32);
    load_v(vt(0), c_first * 32);
    cp_async_commit();
    let mut c = c_first;
    while c <= c_last {
        let buf = (c - c_first) & 1;
        if c < c_last {
            load_k(kt(buf ^ 1), (c + 1) * 32);
            load_v(vt(buf ^ 1), (c + 1) * 32);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        let kb = c * 32;
        let ktb = kt(buf);
        let mut s = [[NEG; 4]; 4];
        {
            let mut acc = [[0.0f32; 4]; 4];
            kcommon::unroll!(ks in 8 => {
                kcommon::unroll!(np in 2 => {
                    let b = ldmatrix_x4(ktb.byte_add((np as u32 * 16 + (l & 7) + ((l >> 4) << 3)) * PITCH
                        + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
                    mma_bf16_16816(&mut acc[2 * np], qf[ks], [b[0], b[1]]);
                    mma_bf16_16816(&mut acc[2 * np + 1], qf[ks], [b[2], b[3]]);
                });
            });
            if kb >= lo_last && kb + 31 + rel <= p_first {
                kcommon::unroll!(nt in 4 => {
                    kcommon::unroll!(e in 4 => {
                        s[nt][e] = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                    });
                });
            } else {
                kcommon::unroll!(nt in 4 => {
                    kcommon::unroll!(e in 4 => {
                        let (row_p, lo, valid, rr) = if e < 2 { (pa, lo_a, va, ra) } else { (pb, lo_b, vb, rb_) };
                        let key = kb + nt as u32 * 8 + 2 * t4 + (e as u32 & 1);
                        if valid && key >= lo && key <= row_p {
                            let dist = row_p - key;
                            let mut sv = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                            if dist < rel {
                                sv = rb(sv + bias(rr, dist));
                            }
                            s[nt][e] = sv;
                        }
                    });
                });
            }
        }
        // the row maxima over the tile (exact, order-free), shared by the lane quad
        let (mut ta, mut tb_) = (ma, mb);
        kcommon::unroll!(nt in 4 => {
            kcommon::unroll!(e in 4 => {
                let sv = s[nt][e];
                if e < 2 {
                    if sv > ta { ta = sv; }
                } else if sv > tb_ {
                    tb_ = sv;
                }
            });
        });
        kcommon::unroll!(k in [1, 2] => {
            let x = warp::shfl_xor(ta, k as u32);
            if x > ta { ta = x; }
            let y = warp::shfl_xor(tb_, k as u32);
            if y > tb_ { tb_ = y; }
        });
        if ta > ma {
            let al = ex(ma - ta);
            la *= al;
            kcommon::unroll!(nt in 16 => {
                o[nt][0] *= al;
                o[nt][1] *= al;
            });
            ma = ta;
        }
        if tb_ > mb {
            let al = ex(mb - tb_);
            lb *= al;
            kcommon::unroll!(nt in 16 => {
                o[nt][2] *= al;
                o[nt][3] *= al;
            });
            mb = tb_;
        }
        let pu = |sv: f32, m: f32| -> f32 { if sv > NEG { rb(ex(sv - m)) } else { 0.0 } };
        let vtb = vt(buf);
        kcommon::unroll!(kk in 2 => {
            let p = [
                [pu(s[2 * kk][0], ma), pu(s[2 * kk][1], ma), pu(s[2 * kk][2], mb), pu(s[2 * kk][3], mb)],
                [pu(s[2 * kk + 1][0], ma), pu(s[2 * kk + 1][1], ma), pu(s[2 * kk + 1][2], mb), pu(s[2 * kk + 1][3], mb)],
            ];
            la += ((p[0][0] + p[0][1]) + p[1][0]) + p[1][1];
            lb += ((p[0][2] + p[0][3]) + p[1][2]) + p[1][3];
            let pf = [bf16::pack2(p[0][0], p[0][1]), bf16::pack2(p[0][2], p[0][3]), bf16::pack2(p[1][0], p[1][1]), bf16::pack2(p[1][2], p[1][3])];
            kcommon::unroll!(dp in 8 => {
                let vb4 = ldmatrix_x4_trans(vtb.byte_add((kk as u32 * 16 + (l & 7) + 8 * ((l >> 3) & 1)) * PITCH
                    + (dp as u32 * 16 + (l >> 4) * 8) * 2).addr());
                mma_bf16_16816(&mut o[2 * dp], pf, [vb4[0], vb4[1]]);
                mma_bf16_16816(&mut o[2 * dp + 1], pf, [vb4[2], vb4[3]]);
            });
        });
        sync_threads();
        c += 1;
    }
    // the row sums over the lane quad in lane order, the sink, the normalisation
    let quad_sum = |x: f32| -> f32 {
        let mut t = 0.0f32;
        kcommon::unroll!(k in 4 => {
            t += warp::shfl_idx(x, (l & !3) + k as u32);
        });
        t
    };
    let (za, zb) = (quad_sum(la), quad_sum(lb));
    let ska = if va { bf(*sink.add(((qbase + ra) * heads + h) as usize)) } else { 0.0 };
    let skb = if vb { bf(*sink.add(((qbase + rb_) * heads + h) as usize)) } else { 0.0 };
    let (fa, fb) = (if ska > ma { ska } else { ma }, if skb > mb { skb } else { mb });
    let (sa, sb) = (ex(ma - fa), ex(mb - fb));
    let (da, db) = (za * sa + ex(ska - fa), zb * sb + ex(skb - fb));
    kcommon::unroll!(nt in 16 => {
        o[nt][0] = o[nt][0] * sa / da;
        o[nt][1] = o[nt][1] * sa / da;
        o[nt][2] = o[nt][2] * sb / db;
        o[nt][3] = o[nt][3] * sb / db;
    });
    let mut round = 0u32;
    while round * 4 < gqa {
        if wid / 4 == round {
            let ost: Shared<f32> = smem.byte_add((wid % 4) * 8192).cast();
            kcommon::unroll!(nt in 16 => {
                let col = nt as u32 * 8 + 2 * t4;
                ost.set(ra * 128 + col, o[nt][0]);
                ost.set(ra * 128 + col + 1, o[nt][1]);
                ost.set(rb_ * 128 + col, o[nt][2]);
                ost.set(rb_ * 128 + col + 1, o[nt][3]);
            });
        }
        sync_threads();
        if wid / 4 == round {
            let ost: Shared<f32> = smem.byte_add((wid % 4) * 8192).cast();
            let mut r = 0u32;
            while r < nv {
                let mut gg = 0u32;
                while gg < 4 {
                    let mut x = ost.at(r * 128 + gg * 32 + l);
                    if qmode != 0 {
                        let mut m = 1;
                        while m < 32 {
                            let p = warp::shfl_xor(x, m);
                            x = if l & m == 0 { x + p } else { p - x };
                            m <<= 1;
                        }
                        x *= R32;
                    }
                    *out.add(((qbase + r) * ldo + h * 128 + gg * 32 + l) as usize) = tb(x);
                    gg += 1;
                }
                r += 1;
            }
        }
        sync_threads();
        round += 1;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Split-key form for a few rows of one sequence (decode rows, verify segments: n <= 16 rows at positions pos0 + t, pos0
// from a device word; fixed grid of key groups; CUDA-graph friendly). The prompt layout (a warp a query head of the kv
// head, the rows in the mma tile) and, per group, exactly the per-row operations of `inks_attn_tc` (pass 1 over 64-key
// tiles, pass 2 over 32-key tiles, the group fold in group order with the sink last, the group sums added in group order
// from 0.0), so every row equals the prompt row at its position bitwise. Two launches: statistics per (row, head,
// group); then each group's P V sum, and the last block of a kv head to finish combines in group order (+ gate).
// ---------------------------------------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn ldcg(p: *const f32) -> f32 {
    let v: f32;
    core::arch::asm!("ld.global.cg.f32 {v}, [{p}];", v = out(reg32) v, p = in(reg64) p, options(nostack, readonly));
    v
}

#[inline(always)]
fn fence_gpu() {
    unsafe { core::arch::asm!("fence.acq_rel.gpu;", options(nostack)) }
}

/// Stage n query rows of head h (rotated / rounded for 6-bit) into qs (16 rows of PITCH) and return the A fragments.
#[inline(always)]
unsafe fn tcs_qfrag(qs: Shared<u8>, q: *const u16, ldo: u32, h: u32, nv: u32, qmode: u32) -> [[u32; 4]; 8] {
    let l = lane();
    let mut jb = l;
    while jb < 64 {
        let (r, gg) = (jb >> 2, jb & 3);
        let mut v = [0.0f32; 32];
        if r < nv {
            let src = q.add((r * ldo + h * 128 + gg * 32) as usize) as *const u32;
            kcommon::unroll!(k in 16 => {
                let w = *src.add(k);
                v[2 * k] = bf16::lo(w);
                v[2 * k + 1] = bf16::hi(w);
            });
        }
        if qmode != 0 {
            kcommon::unroll!(st in [1, 2, 4, 8, 16] => {
                kcommon::unroll!(i in 32 => {
                    if i & st == 0 {
                        let a = v[i];
                        let b = v[i + st];
                        v[i] = a + b;
                        v[i + st] = a - b;
                    }
                });
            });
            kcommon::unroll!(k in 32 => {
                v[k] *= R32;
            });
        }
        let o = qs.byte_add(r * PITCH + gg * 64);
        kcommon::unroll!(j in 8 => {
            <[u32; 2] as SmemIo>::sts(o.byte_add(8 * j as u32).addr(), [bf16::pack2(v[4 * j], v[4 * j + 1]), bf16::pack2(v[4 * j + 2], v[4 * j + 3])]);
        });
        jb += 32;
    }
    unsafe { core::arch::asm!("bar.warp.sync -1;", options(nostack)) };
    let mut qf = [[0u32; 4]; 8];
    kcommon::unroll!(ks in 8 => {
        qf[ks] = ldmatrix_x4(qs.byte_add((l & 15) * PITCH + (ks as u32 * 2 + (l >> 4)) * 16).addr());
    });
    qf
}

/// Pass 1 of the split form: the (max, sum) of each (row, head) over group gr's keys after the quad combine, into
/// st [n][heads][ngx][2]; resets cnt[kh] for pass 2. grid = (ngx, kvh), block = 32 * gqa, dynamic smem = 2 * 64 * 272 +
/// gqa * 1024.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tcs_s(st: *mut f32, cnt: *mut u32, q: *const u16, kc: *const u8, rs: *const u16,
    projt: *const u16, posp: *const u32, nrows: u32, heads: u32, kvh: u32, rel: u32, window: u32, ring: u32, gkeys: u32, qmode: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let smem: Shared<u8> = dyn_base();
    let gqa = heads / kvh;
    let (gr, kh, ngx) = (bid_x(), bid_y(), gdim_x());
    let wid = warp_id();
    let h = kh * gqa + wid;
    let (l, t) = (lane(), tid_x());
    let (g, t4) = (l >> 2, l & 3);
    let pos0 = *posp;
    let nv = nrows;
    let lo_of = |p: u32| if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
    let tile_lo = lo_of(pos0);
    let tile_hi = pos0 + nv - 1;
    let gi = tile_lo / gkeys + gr;
    if gr == 0 && t == 0 {
        *cnt.add(kh as usize) = 0;
    }
    if gi > tile_hi / gkeys {
        return;
    }
    let ldo = heads * 128;
    let kstride = kvh * 128;
    let k_lo = if gi * gkeys > tile_lo { gi * gkeys } else { tile_lo };
    let k_hi = if gi * gkeys + gkeys - 1 < tile_hi { gi * gkeys + gkeys - 1 } else { tile_hi };
    let rsw: Shared<f32> = smem.byte_add(2 * TILE + wid * 1024).cast();
    // query staging in the K tiles, before any key load
    let qs: Shared<u8> = smem.byte_add(wid * 16 * PITCH);
    let kt = |b: u32| -> Shared<u8> { smem.byte_add(b * TILE) };
    let mut i = l;
    while i < 256 {
        let r = i >> 4;
        rsw.set(i, if r < nv { bf(*rs.add((r * heads * 16 + h * 16 + (i & 15)) as usize)) } else { 0.0 });
        i += 32;
    }
    let qf = tcs_qfrag(qs, q, ldo, h, nv, qmode);
    sync_threads();
    let rawk = |b: u32| -> Shared<u8> { smem.byte_add(TILE + b * 6656) };
    let load_k = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawk(b), kc, kvh, kh, kb, ring, 64);
        } else {
            atc_load(kt(b), (kc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring);
        }
    };
    let (ra, rb_) = (g, g + 8);
    let (va, vb) = (ra < nv, rb_ < nv);
    let (pa, pb) = (pos0 + ra, pos0 + rb_);
    let (lo_a, lo_b) = (lo_of(pa), lo_of(pb));
    let (lo_last, p_first) = (lo_of(tile_hi), pos0);
    let bias = |r: u32, dist: u32| -> f32 {
        let pp = projt.add((dist * 16) as usize) as *const [u32; 4];
        let pv = [bf16::unpack8(*pp), bf16::unpack8(*pp.add(1))];
        let rr = rsw.add(r * 16);
        let mut b = 0.0f32;
        kcommon::unroll!(c in 16 => {
            b += rr.at(c as u32) * pv[c / 8][c % 8];
        });
        rb(b)
    };
    let c_first = k_lo / 64;
    let c_last = k_hi / 64;
    let (mut ma, mut la, mut mb, mut lb) = (-1.0e30f32, 0.0f32, -1.0e30f32, 0.0f32);
    load_k(0, c_first * 64);
    cp_async_commit();
    let mut c = c_first;
    while c <= c_last {
        let buf = (c - c_first) & 1;
        if c < c_last {
            load_k(buf ^ 1, (c + 1) * 64);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        if qmode != 0 {
            raw6_dq(kt(0), rawk(buf), c * 64, tile_lo, tile_hi, 64);
            sync_threads();
        }
        let kb = c * 64;
        let ktb = if qmode != 0 { kt(0) } else { kt(buf) };
        let mut s = [[NEG; 4]; 8];
        {
            let mut acc = [[0.0f32; 4]; 8];
            kcommon::unroll!(ks in 8 => {
                kcommon::unroll!(np in 4 => {
                    let b = ldmatrix_x4(ktb.byte_add((np as u32 * 16 + (l & 7) + ((l >> 4) << 3)) * PITCH
                        + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
                    mma_bf16_16816(&mut acc[2 * np], qf[ks], [b[0], b[1]]);
                    mma_bf16_16816(&mut acc[2 * np + 1], qf[ks], [b[2], b[3]]);
                });
            });
            if kb >= lo_last && kb + 63 + rel <= p_first {
                kcommon::unroll!(nt in 8 => {
                    kcommon::unroll!(e in 4 => {
                        s[nt][e] = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                    });
                });
            } else {
                kcommon::unroll!(nt in 8 => {
                    kcommon::unroll!(e in 4 => {
                        let (row_p, lo, valid, rr) = if e < 2 { (pa, lo_a, va, ra) } else { (pb, lo_b, vb, rb_) };
                        let key = kb + nt as u32 * 8 + 2 * t4 + (e as u32 & 1);
                        if valid && key >= lo && key <= row_p {
                            let dist = row_p - key;
                            let mut sv = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                            if dist < rel {
                                sv = rb(sv + bias(rr, dist));
                            }
                            s[nt][e] = sv;
                        }
                    });
                });
            }
        }
        let (mut ca, mut cb) = (ma, mb);
        kcommon::unroll!(nt in 8 => {
            kcommon::unroll!(e in 4 => {
                let sv = s[nt][e];
                if e < 2 {
                    if sv > ca { ca = sv; }
                } else if sv > cb {
                    cb = sv;
                }
            });
        });
        let (mut za, mut zb) = (0.0f32, 0.0f32);
        kcommon::unroll!(nt in 8 => {
            kcommon::unroll!(e in 4 => {
                let sv = s[nt][e];
                if sv > NEG {
                    if e < 2 { za += ex(sv - ca); } else { zb += ex(sv - cb); }
                }
            });
        });
        la = la * ex(ma - ca) + za;
        ma = ca;
        lb = lb * ex(mb - cb) + zb;
        mb = cb;
        sync_threads();
        c += 1;
    }
    let quad = |m: f32, ls: f32| -> (f32, f32) {
        let mut mm = -1.0e30f32;
        let mut ms = [0.0f32; 4];
        let mut lsv = [0.0f32; 4];
        kcommon::unroll!(k in 4 => {
            ms[k] = warp::shfl_idx(m, (l & !3) + k as u32);
            lsv[k] = warp::shfl_idx(ls, (l & !3) + k as u32);
            if ms[k] > mm { mm = ms[k]; }
        });
        let mut tl = 0.0f32;
        kcommon::unroll!(k in 4 => {
            tl += lsv[k] * ex(ms[k] - mm);
        });
        (mm, tl)
    };
    let (qma, qla) = quad(ma, la);
    let (qmb, qlb) = quad(mb, lb);
    if t4 == 0 {
        if va {
            let e = (((ra * heads + h) * ngx + gr) * 2) as usize;
            *st.add(e) = qma;
            *st.add(e + 1) = qla;
        }
        if vb {
            let e = (((rb_ * heads + h) * ngx + gr) * 2) as usize;
            *st.add(e) = qmb;
            *st.add(e + 1) = qlb;
        }
    }
}

/// Pass 2 of the split form: the rows' statistics folded over their groups in order and the sink, group gr's P V sums
/// into part [n][heads][ngx][128]; the last block of kv head kh to finish adds the groups in order from 0.0 (6-bit:
/// rotated back), rounds once and writes out [n][heads * 128] (gated as `inks_gate_mul` with gate rows ldg apart when
/// gate is non-null). nq = rows | qmode << 16. grid = (ngx, kvh), block = 32 * gqa, dynamic smem = 4 * 32 * 272 + gqa * 1024.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tcs_o(out: *mut u16, gate: *const u16, ldg: u32, part: *mut f32, st: *const f32, cnt: *mut u32,
    q: *const u16, kc: *const u8, vc: *const u8, rs: *const u16, projt: *const u16, sink: *const u16, posp: *const u32, nq: u32,
    heads: u32, kvh: u32, rel: u32, window: u32, ring: u32, gkeys: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    // nq = rows | qmode << 16 (the argument count limit)
    let (nrows, qmode) = (nq & 0xffff, nq >> 16);
    let last_s: Shared<u32> = kcommon::static_shared!(tcs_last, u32, 16);
    let smem: Shared<u8> = dyn_base();
    let gqa = heads / kvh;
    let (gr, kh, ngx) = (bid_x(), bid_y(), gdim_x());
    let wid = warp_id();
    let h = kh * gqa + wid;
    let (l, t) = (lane(), tid_x());
    let (g, t4) = (l >> 2, l & 3);
    let pos0 = *posp;
    let nv = nrows;
    let lo_of = |p: u32| if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
    let tile_lo = lo_of(pos0);
    let tile_hi = pos0 + nv - 1;
    let g0 = tile_lo / gkeys;
    let ng = tile_hi / gkeys - g0 + 1;
    if gr >= ng {
        return;
    }
    let gi = g0 + gr;
    let ldo = heads * 128;
    let kstride = kvh * 128;
    let k_lo = if gi * gkeys > tile_lo { gi * gkeys } else { tile_lo };
    let k_hi = if gi * gkeys + gkeys - 1 < tile_hi { gi * gkeys + gkeys - 1 } else { tile_hi };
    let rsw: Shared<f32> = smem.byte_add(4 * TILE32 + wid * 1024).cast();
    // query staging in the K / V tiles, before any key load
    let qs: Shared<u8> = smem.byte_add(wid * 16 * PITCH);
    let kt = |b: u32| -> Shared<u8> { smem.byte_add(b * TILE32) };
    let vt = |b: u32| -> Shared<u8> { smem.byte_add((2 + b) * TILE32) };
    let mut i = l;
    while i < 256 {
        let r = i >> 4;
        rsw.set(i, if r < nv { bf(*rs.add((r * heads * 16 + h * 16 + (i & 15)) as usize)) } else { 0.0 });
        i += 32;
    }
    let qf = tcs_qfrag(qs, q, ldo, h, nv, qmode);
    sync_threads();
    let rawk = |b: u32| -> Shared<u8> { smem.byte_add(TILE32 + b * 3328) };
    let rawv = |b: u32| -> Shared<u8> { smem.byte_add(3 * TILE32 + b * 3328) };
    let load_k = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawk(b), kc, kvh, kh, kb, ring, 32);
        } else {
            atc_load_n(kt(b), (kc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring, 32);
        }
    };
    let load_v = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawv(b), vc, kvh, kh, kb, ring, 32);
        } else {
            atc_load_n(vt(b), (vc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring, 32);
        }
    };
    let (ra, rb_) = (g, g + 8);
    let (va, vb) = (ra < nv, rb_ < nv);
    let (pa, pb) = (pos0 + ra, pos0 + rb_);
    let (lo_a, lo_b) = (lo_of(pa), lo_of(pb));
    let (lo_last, p_first) = (lo_of(tile_hi), pos0);
    let bias = |r: u32, dist: u32| -> f32 {
        let pp = projt.add((dist * 16) as usize) as *const [u32; 4];
        let pv = [bf16::unpack8(*pp), bf16::unpack8(*pp.add(1))];
        let rr = rsw.add(r * 16);
        let mut b = 0.0f32;
        kcommon::unroll!(c in 16 => {
            b += rr.at(c as u32) * pv[c / 8][c % 8];
        });
        rb(b)
    };
    // the rows' statistics: the groups in order, the sink last (as `atc_body`)
    let fold = |r: u32| -> (f32, f32) {
        let (mut gm, mut gz) = (-1.0e30f32, 0.0f32);
        let mut j = 0u32;
        while j < ng {
            let e = (((r * heads + h) * ngx + j) * 2) as usize;
            let (qm, ql) = (*st.add(e), *st.add(e + 1));
            let n_ = if qm > gm { qm } else { gm };
            gz = gz * ex(gm - n_) + ql * ex(qm - n_);
            gm = n_;
            j += 1;
        }
        let sk = bf(*sink.add((r * heads + h) as usize));
        let n_ = if sk > gm { sk } else { gm };
        gz = gz * ex(gm - n_) + ex(sk - n_);
        (n_, gz)
    };
    let (gma, gza) = if va { fold(ra) } else { (0.0, 1.0) };
    let (gmb, gzb) = if vb { fold(rb_) } else { (0.0, 1.0) };
    let c_first = k_lo / 32;
    let c_last = k_hi / 32;
    let mut og = [[0.0f32; 4]; 16];
    load_k(0, c_first * 32);
    load_v(0, c_first * 32);
    cp_async_commit();
    let mut c = c_first;
    while c <= c_last {
        let buf = (c - c_first) & 1;
        if c < c_last {
            load_k(buf ^ 1, (c + 1) * 32);
            load_v(buf ^ 1, (c + 1) * 32);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        if qmode != 0 {
            raw6_dq(kt(0), rawk(buf), c * 32, tile_lo, tile_hi, 32);
            raw6_dq(vt(0), rawv(buf), c * 32, tile_lo, tile_hi, 32);
            sync_threads();
        }
        let kb = c * 32;
        let ktb = if qmode != 0 { kt(0) } else { kt(buf) };
        let mut s = [[NEG; 4]; 4];
        {
            let mut acc = [[0.0f32; 4]; 4];
            kcommon::unroll!(ks in 8 => {
                kcommon::unroll!(np in 2 => {
                    let b = ldmatrix_x4(ktb.byte_add((np as u32 * 16 + (l & 7) + ((l >> 4) << 3)) * PITCH
                        + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
                    mma_bf16_16816(&mut acc[2 * np], qf[ks], [b[0], b[1]]);
                    mma_bf16_16816(&mut acc[2 * np + 1], qf[ks], [b[2], b[3]]);
                });
            });
            if kb >= lo_last && kb + 31 + rel <= p_first {
                kcommon::unroll!(nt in 4 => {
                    kcommon::unroll!(e in 4 => {
                        s[nt][e] = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                    });
                });
            } else {
                kcommon::unroll!(nt in 4 => {
                    kcommon::unroll!(e in 4 => {
                        let (row_p, lo, valid, rr) = if e < 2 { (pa, lo_a, va, ra) } else { (pb, lo_b, vb, rb_) };
                        let key = kb + nt as u32 * 8 + 2 * t4 + (e as u32 & 1);
                        if valid && key >= lo && key <= row_p {
                            let dist = row_p - key;
                            let mut sv = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                            if dist < rel {
                                sv = rb(sv + bias(rr, dist));
                            }
                            s[nt][e] = sv;
                        }
                    });
                });
            }
        }
        let pv = |sv: f32, m: f32, z: f32| -> f32 { if sv > NEG { rb(ex(sv - m) / z) } else { 0.0 } };
        let vtb = if qmode != 0 { vt(0) } else { vt(buf) };
        kcommon::unroll!(kk in 2 => {
            let pf = [
                bf16::pack2(pv(s[2 * kk][0], gma, gza), pv(s[2 * kk][1], gma, gza)),
                bf16::pack2(pv(s[2 * kk][2], gmb, gzb), pv(s[2 * kk][3], gmb, gzb)),
                bf16::pack2(pv(s[2 * kk + 1][0], gma, gza), pv(s[2 * kk + 1][1], gma, gza)),
                bf16::pack2(pv(s[2 * kk + 1][2], gmb, gzb), pv(s[2 * kk + 1][3], gmb, gzb)),
            ];
            kcommon::unroll!(dp in 8 => {
                let vb4 = ldmatrix_x4_trans(vtb.byte_add((kk as u32 * 16 + (l & 7) + 8 * ((l >> 3) & 1)) * PITCH
                    + (dp as u32 * 16 + (l >> 4) * 8) * 2).addr());
                mma_bf16_16816(&mut og[2 * dp], pf, [vb4[0], vb4[1]]);
                mma_bf16_16816(&mut og[2 * dp + 1], pf, [vb4[2], vb4[3]]);
            });
        });
        sync_threads();
        c += 1;
    }
    // this group's sums, then the arrival count of the kv head
    kcommon::unroll!(nt in 16 => {
        let col = nt as u32 * 8 + 2 * t4;
        if va {
            *(part.add((((ra * heads + h) * ngx + gr) * 128 + col) as usize) as *mut [f32; 2]) = [og[nt][0], og[nt][1]];
        }
        if vb {
            *(part.add((((rb_ * heads + h) * ngx + gr) * 128 + col) as usize) as *mut [f32; 2]) = [og[nt][2], og[nt][3]];
        }
    });
    fence_gpu();
    sync_threads();
    if t == 0 {
        let old = kcommon::atomic_add_u32(cnt.add(kh as usize), 1);
        last_s.set(0, (old == ng - 1) as u32);
    }
    sync_threads();
    if last_s.at(0) == 0 {
        return;
    }
    fence_gpu();
    // the last block: rows x (its gqa heads) x 128 channels, a warp a head, a lane a channel of a 32-channel group
    let mut r = 0u32;
    while r < nv {
        let mut gg = 0u32;
        while gg < 4 {
            let ch = gg * 32 + l;
            let mut x = 0.0f32;
            let mut j = 0u32;
            while j < ng {
                x = x + ldcg(part.add((((r * heads + h) * ngx + j) * 128 + ch) as usize));
                j += 1;
            }
            if qmode != 0 {
                let mut m = 1;
                while m < 32 {
                    let p = warp::shfl_xor(x, m);
                    x = if l & m == 0 { x + p } else { p - x };
                    m <<= 1;
                }
                x *= R32;
            }
            let a = tb(x);
            *out.add((r * ldo + h * 128 + ch) as usize) =
                if gate.is_null() { a } else { tb(bf(a) * sigm(bf(*gate.add((r * ldg + h * 128 + ch) as usize)))) };
            gg += 1;
        }
        r += 1;
    }
    if t == 0 {
        *cnt.add(kh as usize) = 0;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Packed split-key form for one or two decode rows of one sequence (rows <= 2, positions pos0 + t from a device word):
// the gqa heads x rows of a kv head are the rows of ONE warp's mma tile (slot = t * gqa + head), one warp a (key group,
// kv head), so the score arithmetic runs on 6 or 12 of 16 rows instead of 1 of 16 per warp. Every per-element operation,
// the per-lane fold over 64-key tiles, the quad combine, the group order and the sink are those of `inks_attn_tc` (the mma
// result of an element does not depend on its row slot), so each row equals the prompt row at its position bitwise.
// Pass 1 keeps its scores (bf16 values, exact) for pass 2, which reads V only. Three launches: statistics, group sums,
// combine (+ gate).
// ---------------------------------------------------------------------------------------------------------------------

/// Pass 1: grid = (ngx, kvh), block = 32, dynamic smem = 2 * 32 * 272 + 1024. sc u16 [rows][heads][ring] (scores by key
/// slot), st f32 [rows][heads][ngx][2].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tcp_s(sc: *mut u16, st: *mut f32, q: *const u16, kc: *const u8, rs: *const u16,
    projt: *const u16, posp: *const u32, nrows: u32, heads: u32, kvh: u32, rel: u32, window: u32, ring: u32, gkeys: u32, qmode: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let smem: Shared<u8> = dyn_base();
    let gqa = heads / kvh;
    let (gr, kh, ngx) = (bid_x(), bid_y(), gdim_x());
    let l = lane();
    let (g, t4) = (l >> 2, l & 3);
    let pos0 = *posp;
    let nv = nrows;
    let m = nv * gqa;
    let lo_of = |p: u32| if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
    let tile_lo = lo_of(pos0);
    let tile_hi = pos0 + nv - 1;
    let gi = tile_lo / gkeys + gr;
    if gi > tile_hi / gkeys {
        return;
    }
    let ldo = heads * 128;
    let kstride = kvh * 128;
    let k_lo = if gi * gkeys > tile_lo { gi * gkeys } else { tile_lo };
    let k_hi = if gi * gkeys + gkeys - 1 < tile_hi { gi * gkeys + gkeys - 1 } else { tile_hi };
    let kt = |b: u32| -> Shared<u8> { smem.byte_add(b * TILE32) };
    // 6-bit: the raw records only (B fragments built from them, no bf16 tile); bf16: two 32-key tiles
    let rawk = |b: u32| -> Shared<u8> { smem.byte_add(b * 3328) };
    let rsw: Shared<f32> = smem.byte_add(if qmode != 0 { 6656 } else { 2 * TILE32 }).cast();
    // slot s: row t = s / gqa, head kh * gqa + s % gqa
    let srow = |s: u32| s / gqa;
    let shead = |s: u32| kh * gqa + s % gqa;
    let mut i = l;
    while i < 256 {
        let sl = i >> 4;
        rsw.set(i, if sl < m { bf(*rs.add(((srow(sl) * heads + shead(sl)) * 16 + (i & 15)) as usize)) } else { 0.0 });
        i += 32;
    }
    // query slots staged at the start of the tile area (before any key load), rotated / rounded for 6-bit
    let mut jb = l;
    while jb < 64 {
        let (sl, gg) = (jb >> 2, jb & 3);
        let mut v = [0.0f32; 32];
        if sl < m {
            let src = q.add((srow(sl) * ldo + shead(sl) * 128 + gg * 32) as usize) as *const u32;
            kcommon::unroll!(k in 16 => {
                let w = *src.add(k);
                v[2 * k] = bf16::lo(w);
                v[2 * k + 1] = bf16::hi(w);
            });
        }
        if qmode != 0 {
            kcommon::unroll!(st_ in [1, 2, 4, 8, 16] => {
                kcommon::unroll!(i in 32 => {
                    if i & st_ == 0 {
                        let a = v[i];
                        let b = v[i + st_];
                        v[i] = a + b;
                        v[i + st_] = a - b;
                    }
                });
            });
            kcommon::unroll!(k in 32 => {
                v[k] *= R32;
            });
        }
        let o = smem.byte_add(sl * PITCH + gg * 64);
        kcommon::unroll!(j in 8 => {
            <[u32; 2] as SmemIo>::sts(o.byte_add(8 * j as u32).addr(), [bf16::pack2(v[4 * j], v[4 * j + 1]), bf16::pack2(v[4 * j + 2], v[4 * j + 3])]);
        });
        jb += 32;
    }
    sync_threads();
    let mut qf = [[0u32; 4]; 8];
    kcommon::unroll!(ks in 8 => {
        qf[ks] = ldmatrix_x4(smem.byte_add((l & 15) * PITCH + (ks as u32 * 2 + (l >> 4)) * 16).addr());
    });
    sync_threads();
    let (ra, rb_) = (g, g + 8);
    let (va, vb) = (ra < m, rb_ < m);
    let (pa, pb) = (pos0 + srow(ra), pos0 + srow(rb_));
    let (lo_a, lo_b) = (lo_of(pa), lo_of(pb));
    let (lo_last, p_first) = (lo_of(tile_hi), pos0);
    let bias = |r: u32, dist: u32| -> f32 {
        let pp = projt.add((dist * 16) as usize) as *const [u32; 4];
        let pv = [bf16::unpack8(*pp), bf16::unpack8(*pp.add(1))];
        let rr = rsw.add(r * 16);
        let mut b = 0.0f32;
        kcommon::unroll!(c in 16 => {
            b += rr.at(c as u32) * pv[c / 8][c % 8];
        });
        rb(b)
    };
    let issue = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawk(b), kc, kvh, kh, kb, ring, 32);
        } else {
            atc_load_n(kt(b), (kc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring, 32);
        }
    };
    let c_first = k_lo / 64;
    let c_last = k_hi / 64;
    let nh = 2 * (c_last - c_first + 1);
    let (mut ma, mut la, mut mb, mut lb) = (-1.0e30f32, 0.0f32, -1.0e30f32, 0.0f32);
    let mut acc = [[0.0f32; 4]; 8];
    issue(0, c_first * 64);
    cp_async_commit();
    let mut j = 0u32;
    while j < nh {
        let buf = j & 1;
        let kbh = c_first * 64 + 32 * j;
        if j + 1 < nh {
            issue(buf ^ 1, kbh + 32);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        let ktb = kt(buf);
        let rawb = rawk(buf);
        // this half's four n-tiles (the first or the second half of the 64-key tile)
        macro_rules! half_mma {
            ($o:expr) => {
                kcommon::unroll!(ks in 8 => {
                    kcommon::unroll!(np in 2 => {
                        let b = ldmatrix_x4(ktb.byte_add((np as u32 * 16 + (l & 7) + ((l >> 4) << 3)) * PITCH
                            + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
                        mma_bf16_16816(&mut acc[$o + 2 * np], qf[ks], [b[0], b[1]]);
                        mma_bf16_16816(&mut acc[$o + 2 * np + 1], qf[ks], [b[2], b[3]]);
                    });
                });
            };
        }
        // 6-bit: the B fragments of key row 8 nt + g straight from its record (the values and roundings of raw6_dq; each
        // accumulator still takes ks 0..7 in order). Keys outside [tile_lo, tile_hi] only feed masked scores.
        macro_rules! half_mma6 {
            ($o:expr) => {
                kcommon::unroll!(nt in 4 => {
                    let rec = rawb.byte_add((nt as u32 * 8 + g) * KV6_REC);
                    kcommon::unroll!(gg in 4 => {
                        let ld64 = |off: u32| -> u64 {
                            let p = <[u32; 2] as SmemIo>::lds(rec.byte_add(off).addr());
                            (p[0] as u64) | ((p[1] as u64) << 32)
                        };
                        let (w0, w1, w2) = (ld64(24 * gg as u32), ld64(24 * gg as u32 + 8), ld64(24 * gg as u32 + 16));
                        let scw = <u32 as SmemIo>::lds(rec.byte_add(96 + 4 * (gg as u32 / 2)).addr());
                        let sb = if gg % 2 == 0 { scw & 0xffff } else { scw >> 16 };
                        let sc6 = bf(sb as u16) * (1.0 / 64.0);
                        let sh = 12 * t4;
                        let u0 = (w0 >> sh) | ((w1 << (63 - sh)) << 1);
                        let u1 = (w1 >> sh) | ((w2 << (63 - sh)) << 1);
                        let u2 = w2 >> sh;
                        let val = |x: u64| -> f32 { (2 * ((x & 63) as i32) - 63) as f32 * sc6 };
                        let ba = [bf16::pack2(val(u0), val(u0 >> 6)), bf16::pack2(val(u0 >> 48), val(u0 >> 54))];
                        let bb = [bf16::pack2(val(u1 >> 32), val(u1 >> 38)), bf16::pack2(val(u2 >> 16), val(u2 >> 22))];
                        mma_bf16_16816(&mut acc[$o + nt], qf[2 * gg], ba);
                        mma_bf16_16816(&mut acc[$o + nt], qf[2 * gg + 1], bb);
                    });
                });
            };
        }
        if qmode != 0 {
            if buf == 0 {
                half_mma6!(0);
            } else {
                half_mma6!(4);
            }
        } else if buf == 0 {
            half_mma!(0);
        } else {
            half_mma!(4);
        }
        if buf == 1 {
            // the 64-key tile is complete: scores, kept scores, the lane fold (as `atc_body` pass 1)
            let kb = kbh - 32;
            let mut s = [[NEG; 4]; 8];
            if kb >= lo_last && kb + 63 + rel <= p_first {
                kcommon::unroll!(nt in 8 => {
                    kcommon::unroll!(e in 4 => {
                        s[nt][e] = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                    });
                });
            } else {
                kcommon::unroll!(nt in 8 => {
                    kcommon::unroll!(e in 4 => {
                        let (row_p, lo, valid, rr) = if e < 2 { (pa, lo_a, va, ra) } else { (pb, lo_b, vb, rb_) };
                        let key = kb + nt as u32 * 8 + 2 * t4 + (e as u32 & 1);
                        if valid && key >= lo && key <= row_p {
                            let dist = row_p - key;
                            let mut sv = rb(rb(acc[nt][e]) * 0.088388347648318f32);
                            if dist < rel {
                                sv = rb(sv + bias(rr, dist));
                            }
                            s[nt][e] = sv;
                        }
                    });
                });
            }
            kcommon::unroll!(nt in 8 => {
                kcommon::unroll!(e in 4 => {
                    let key = kb + nt as u32 * 8 + 2 * t4 + (e as u32 & 1);
                    let (valid, r) = if e < 2 { (va, ra) } else { (vb, rb_) };
                    if valid && key >= k_lo && key <= k_hi {
                        *sc.add(((srow(r) * heads + shead(r)) * ring + key % ring) as usize) = tb(s[nt][e]);
                    }
                });
            });
            let (mut ca, mut cb) = (ma, mb);
            kcommon::unroll!(nt in 8 => {
                kcommon::unroll!(e in 4 => {
                    let sv = s[nt][e];
                    if e < 2 {
                        if sv > ca { ca = sv; }
                    } else if sv > cb {
                        cb = sv;
                    }
                });
            });
            let (mut za, mut zb) = (0.0f32, 0.0f32);
            kcommon::unroll!(nt in 8 => {
                kcommon::unroll!(e in 4 => {
                    let sv = s[nt][e];
                    if sv > NEG {
                        if e < 2 { za += ex(sv - ca); } else { zb += ex(sv - cb); }
                    }
                });
            });
            la = la * ex(ma - ca) + za;
            ma = ca;
            lb = lb * ex(mb - cb) + zb;
            mb = cb;
            acc = [[0.0f32; 4]; 8];
        }
        sync_threads();
        j += 1;
    }
    let quad = |mx: f32, ls: f32| -> (f32, f32) {
        let mut mm = -1.0e30f32;
        let mut ms = [0.0f32; 4];
        let mut lsv = [0.0f32; 4];
        kcommon::unroll!(k in 4 => {
            ms[k] = warp::shfl_idx(mx, (l & !3) + k as u32);
            lsv[k] = warp::shfl_idx(ls, (l & !3) + k as u32);
            if ms[k] > mm { mm = ms[k]; }
        });
        let mut tl = 0.0f32;
        kcommon::unroll!(k in 4 => {
            tl += lsv[k] * ex(ms[k] - mm);
        });
        (mm, tl)
    };
    let (qma, qla) = quad(ma, la);
    let (qmb, qlb) = quad(mb, lb);
    if t4 == 0 {
        if va {
            let e = (((srow(ra) * heads + shead(ra)) * ngx + gr) * 2) as usize;
            *st.add(e) = qma;
            *st.add(e + 1) = qla;
        }
        if vb {
            let e = (((srow(rb_) * heads + shead(rb_)) * ngx + gr) * 2) as usize;
            *st.add(e) = qmb;
            *st.add(e + 1) = qlb;
        }
    }
}

/// Pass 2: the slots' statistics folded over their groups in order and the sink, then group gr's P V sums from the kept
/// scores and V into part [rows][heads][ngx][128]. grid = (ngx, kvh), block = 32, dynamic smem = 2 * 32 * 272.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tcp_o(part: *mut f32, sc: *const u16, st: *const f32, vc: *const u8, sink: *const u16,
    posp: *const u32, nrows: u32, heads: u32, kvh: u32, window: u32, ring: u32, gkeys: u32, qmode: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let smem: Shared<u8> = dyn_base();
    let gqa = heads / kvh;
    let (gr, kh, ngx) = (bid_x(), bid_y(), gdim_x());
    let l = lane();
    let (g, t4) = (l >> 2, l & 3);
    let pos0 = *posp;
    let nv = nrows;
    let m = nv * gqa;
    let lo_of = |p: u32| if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
    let tile_lo = lo_of(pos0);
    let tile_hi = pos0 + nv - 1;
    let g0 = tile_lo / gkeys;
    let ng = tile_hi / gkeys - g0 + 1;
    if gr >= ng {
        return;
    }
    let gi = g0 + gr;
    let kstride = kvh * 128;
    let k_lo = if gi * gkeys > tile_lo { gi * gkeys } else { tile_lo };
    let k_hi = if gi * gkeys + gkeys - 1 < tile_hi { gi * gkeys + gkeys - 1 } else { tile_hi };
    let vt = |b: u32| -> Shared<u8> { smem.byte_add(b * TILE32) };
    let rawv = |b: u32| -> Shared<u8> { smem.byte_add(b * 3328) };
    let srow = |s: u32| s / gqa;
    let shead = |s: u32| kh * gqa + s % gqa;
    let (ra, rb_) = (g, g + 8);
    let (va, vb) = (ra < m, rb_ < m);
    let (pa, pb) = (pos0 + srow(ra), pos0 + srow(rb_));
    let (lo_a, lo_b) = (lo_of(pa), lo_of(pb));
    let fold = |r: u32| -> (f32, f32) {
        let hr = srow(r) * heads + shead(r);
        let (mut gm, mut gz) = (-1.0e30f32, 0.0f32);
        let mut j = 0u32;
        while j < ng {
            let e = ((hr * ngx + j) * 2) as usize;
            let (qm, ql) = (*st.add(e), *st.add(e + 1));
            let n_ = if qm > gm { qm } else { gm };
            gz = gz * ex(gm - n_) + ql * ex(qm - n_);
            gm = n_;
            j += 1;
        }
        let sk = bf(*sink.add(hr as usize));
        let n_ = if sk > gm { sk } else { gm };
        gz = gz * ex(gm - n_) + ex(sk - n_);
        (n_, gz)
    };
    let (gma, gza) = if va { fold(ra) } else { (0.0, 1.0) };
    let (gmb, gzb) = if vb { fold(rb_) } else { (0.0, 1.0) };
    let sra = sc.add(((if va { srow(ra) * heads + shead(ra) } else { 0 }) * ring) as usize);
    let srb = sc.add(((if vb { srow(rb_) * heads + shead(rb_) } else { 0 }) * ring) as usize);
    // the scores of keys key, key + 1 (key even): one 4-byte load when the pair is adjacent in the ring
    let score2 = |second: bool, key: u32| -> (f32, f32) {
        let (valid, lo, row_p, sr) = if second { (vb, lo_b, pb, srb) } else { (va, lo_a, pa, sra) };
        if !valid {
            return (NEG, NEG);
        }
        let slot = key % ring;
        let (a, b) = if ring % 2 == 0 {
            let w = *(sr.add(slot as usize) as *const u32);
            (bf16::lo(w), bf16::hi(w))
        } else {
            (bf(*sr.add(slot as usize)), bf(*sr.add(((key + 1) % ring) as usize)))
        };
        (if key >= lo && key <= row_p { a } else { NEG }, if key + 1 >= lo && key < row_p { b } else { NEG })
    };
    let issue = |b: u32, kb: u32| {
        if qmode != 0 {
            raw6_issue(rawv(b), vc, kvh, kh, kb, ring, 32);
        } else {
            atc_load_n(vt(b), (vc as *const u16).add((kh * 128) as usize), kstride, kb, tile_lo, tile_hi, ring, 32);
        }
    };
    let c_first = k_lo / 32;
    let c_last = k_hi / 32;
    let mut og = [[0.0f32; 4]; 16];
    issue(0, c_first * 32);
    cp_async_commit();
    let mut c = c_first;
    while c <= c_last {
        let buf = (c - c_first) & 1;
        if c < c_last {
            issue(buf ^ 1, (c + 1) * 32);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait_all();
        }
        sync_threads();
        let vtb = vt(buf);
        let rawb = rawv(buf);
        let kb = c * 32;
        let pv = |sv: f32, mx: f32, z: f32| -> f32 { if sv > NEG { rb(ex(sv - mx) / z) } else { 0.0 } };
        kcommon::unroll!(kk in 2 => {
            let k0 = kb + kk as u32 * 16 + 2 * t4;
            let ((a0, a1), (a8, a9)) = (score2(false, k0), score2(false, k0 + 8));
            let ((b0, b1), (b8, b9)) = (score2(true, k0), score2(true, k0 + 8));
            let pf = [
                bf16::pack2(pv(a0, gma, gza), pv(a1, gma, gza)),
                bf16::pack2(pv(b0, gmb, gzb), pv(b1, gmb, gzb)),
                bf16::pack2(pv(a8, gma, gza), pv(a9, gma, gza)),
                bf16::pack2(pv(b8, gmb, gzb), pv(b9, gmb, gzb)),
            ];
            if qmode != 0 {
                // 6-bit: the V fragments of keys k0, k0 + 1, k0 + 8, k0 + 9 and channel 8 nt + g straight from the records
                // (the values and roundings of raw6_dq; keys outside [tile_lo, tile_hi] are 0 as in the zero-filled tile)
                let rk = kk as u32 * 16 + 2 * t4;
                kcommon::unroll!(gg in 4 => {
                    let mut vals = [[0.0f32; 4]; 4];
                    kcommon::unroll!(jk in 4 => {
                        const OFFK: u32 = [0u32, 1, 8, 9][jk];
                        let key = kb + rk + OFFK;
                        if key >= tile_lo && key <= tile_hi {
                            let rec = rawb.byte_add((rk + OFFK) * KV6_REC);
                            let ld64 = |off: u32| -> u64 {
                                let p = <[u32; 2] as SmemIo>::lds(rec.byte_add(off).addr());
                                (p[0] as u64) | ((p[1] as u64) << 32)
                            };
                            let (w0, w1, w2) = (ld64(24 * gg as u32), ld64(24 * gg as u32 + 8), ld64(24 * gg as u32 + 16));
                            let scw = <u32 as SmemIo>::lds(rec.byte_add(96 + 4 * (gg as u32 / 2)).addr());
                            let sb = if gg % 2 == 0 { scw & 0xffff } else { scw >> 16 };
                            let sc6 = bf(sb as u16) * (1.0 / 64.0);
                            let sh = 6 * g;
                            let u0 = (w0 >> sh) | ((w1 << (63 - sh)) << 1);
                            let u1 = (w1 >> sh) | ((w2 << (63 - sh)) << 1);
                            let u2 = w2 >> sh;
                            let val = |x: u64| -> f32 { (2 * ((x & 63) as i32) - 63) as f32 * sc6 };
                            vals[jk] = [val(u0), val(u0 >> 48), val(u1 >> 32), val(u2 >> 16)];
                        }
                    });
                    kcommon::unroll!(qn in 4 => {
                        let b = [bf16::pack2(vals[0][qn], vals[1][qn]), bf16::pack2(vals[2][qn], vals[3][qn])];
                        mma_bf16_16816(&mut og[4 * gg + qn], pf, b);
                    });
                });
            } else {
                kcommon::unroll!(dp in 8 => {
                    let vb4 = ldmatrix_x4_trans(vtb.byte_add((kk as u32 * 16 + (l & 7) + 8 * ((l >> 3) & 1)) * PITCH
                        + (dp as u32 * 16 + (l >> 4) * 8) * 2).addr());
                    mma_bf16_16816(&mut og[2 * dp], pf, [vb4[0], vb4[1]]);
                    mma_bf16_16816(&mut og[2 * dp + 1], pf, [vb4[2], vb4[3]]);
                });
            }
        });
        sync_threads();
        c += 1;
    }
    kcommon::unroll!(nt in 16 => {
        let col = nt as u32 * 8 + 2 * t4;
        if va {
            *(part.add((((srow(ra) * heads + shead(ra)) * ngx + gr) * 128 + col) as usize) as *mut [f32; 2]) = [og[nt][0], og[nt][1]];
        }
        if vb {
            *(part.add((((srow(rb_) * heads + shead(rb_)) * ngx + gr) * 128 + col) as usize) as *mut [f32; 2]) = [og[nt][2], og[nt][3]];
        }
    });
}

/// Combine: out[t][h * 128 + d] = bf16(0.0 + the group sums in group order) (6-bit: rotated back in f32 first), gated as
/// `inks_gate_mul` with gate rows ldg apart when gate is non-null. grid = rows * heads, block = 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inks_attn_tcp_c(out: *mut u16, part: *const f32, gate: *const u16, ldg: u32, posp: *const u32, heads: u32,
    window: u32, gkeys: u32, ngx: u32, nq: u32) {
    crate::pdl_wait();
    crate::pdl_trigger();
    let (nrows, qmode) = (nq & 0xffff, nq >> 16);
    let hr = bid_x();
    let (t, h) = (hr / heads, hr % heads);
    let d = tid_x();
    let l = lane();
    let pos0 = *posp;
    let lo = if window > 0 && pos0 + 1 > window { pos0 + 1 - window } else { 0 };
    let ng = (pos0 + nrows - 1) / gkeys - lo / gkeys + 1;
    let mut x = 0.0f32;
    let mut j = 0u32;
    let pp = part.add((hr * ngx * 128 + d) as usize);
    while j + 8 <= ng {
        // eight loads in flight, the adds in group order as before
        let mut v = [0.0f32; 8];
        kcommon::unroll!(k in 8 => {
            v[k] = *pp.add(((j + k as u32) * 128) as usize);
        });
        kcommon::unroll!(k in 8 => {
            x = x + v[k];
        });
        j += 8;
    }
    while j < ng {
        x = x + *pp.add((j * 128) as usize);
        j += 1;
    }
    if qmode != 0 {
        let mut mm = 1;
        while mm < 32 {
            let p = warp::shfl_xor(x, mm);
            x = if l & mm == 0 { x + p } else { p - x };
            mm <<= 1;
        }
        x *= R32;
    }
    let a = tb(x);
    *out.add((t * heads * 128 + h * 128 + d) as usize) =
        if gate.is_null() { a } else { tb(bf(a) * sigm(bf(*gate.add((t * ldg + h * 128 + d) as usize)))) };
}
