//! NVFP4 K / V of the 13 global layers (fe-muse `MUSE_GLOBAL_KV=nvfp4`, the default): e2m1 with one e4m3 scale per
//! 16 dims of a head row and unit global scale, quantized as flashinfer's nvfp4_kv_quant (amax of 16, sf =
//! e4m3_rn_satfinite(amax * rcp.approx(6)), q = e2m1_rn_satfinite(x * rcp.approx(sf)), 0 if sf = 0), the same codes
//! as fe-musea's NVFP4 global KV. K after the qk norm (global layers have no RoPE), V rounded to bf16 first.
//!
//! A layer's cache of `cells` cells: codes [cell][2 heads][64 bytes] (low nibble = even dim), then the scales
//! [cell][2 heads][8 bytes] at byte `cells * 128`: 144 bytes a cell and buffer (K or V) instead of 512.
//!
//! The attention kernels are muse_attn_pf / muse_attn_dec with the tile load replaced: the packed tile is read and
//! dequantized (exactly: e2m1 x e4m3 has at most 6 significant bits) into the same bf16 smem tile, so tile(),
//! the merge and the gated output are muse's own.
use super::*;
use core::arch::asm;

/// bytes of codes a cell (both heads), and of scales
pub const F4_CODES: u32 = NKV * HD / 2;
pub const F4_SCALES: u32 = NKV * HD / 16;
/// verify rows of one slot a muse_attn_dec_f4g block (4 warps each)
pub const DECG_ROWS: u32 = 4;

#[inline(always)]
fn rcp_approx(x: f32) -> f32 {
    let r: f32;
    unsafe { asm!("rcp.approx.ftz.f32 {r}, {x};", r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack)) }
    r
}

/// f32 -> e4m3 (RNE, saturating), the byte.
#[inline(always)]
fn to_e4m3(x: f32) -> u32 {
    let h: u16;
    unsafe {
        asm!("cvt.rn.satfinite.e4m3x2.f32 {h}, {z}, {x};", h = out(reg16) h, z = in(reg32) 0.0f32, x = in(reg32) x,
            options(pure, nomem, nostack))
    }
    (h & 0xff) as u32
}

/// Two f32 -> one e2m1x2 byte (RNE, saturating): `lo` in bits 0..4.
#[inline(always)]
fn to_e2m1x2(lo: f32, hi: f32) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, {hi}, {lo};\n\tcvt.u32.u8 {r}, b;\n\t}}", r = out(reg32) r,
            hi = in(reg32) hi, lo = in(reg32) lo, options(pure, nomem, nostack))
    }
    r & 0xff
}

/// An e4m3 byte -> the same value in both halves of an f16x2.
#[inline(always)]
fn e4m3_f16x2(b: u32) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{\n\t.reg .b16 src;\n\tcvt.u16.u32 src, {v};\n\tcvt.rn.f16x2.e4m3x2 {r}, src;\n\t}}", r = out(reg32) r,
            v = in(reg32) (b & 0xff) | ((b & 0xff) << 8), options(pure, nomem, nostack))
    }
    r
}

/// One e2m1x2 byte (low nibble = element 0) times an f16x2 scale -> bf16x2 (element 0 low), exact.
#[inline(always)]
fn e2m1x2_bf16x2(byte: u32, scale16x2: u32) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{\n\t.reg .b8 b;\n\t.reg .b32 h;\n\t.reg .b16 lo, hi;\n\t.reg .f32 a, c;\n\tcvt.u8.u32 b, {v};\n\t\
              cvt.rn.f16x2.e2m1x2 h, b;\n\tmul.rn.f16x2 h, h, {s};\n\tmov.b32 {{lo, hi}}, h;\n\tcvt.f32.f16 a, lo;\n\t\
              cvt.f32.f16 c, hi;\n\tcvt.rn.bf16x2.f32 {r}, c, a;\n\t}}",
            r = out(reg32) r, v = in(reg32) byte, s = in(reg32) scale16x2, options(pure, nomem, nostack))
    }
    r
}

#[inline(always)]
unsafe fn ldg16(p: *const u8) -> [u32; 4] {
    let (x, y, z, w): (u32, u32, u32, u32);
    asm!("ld.global.v4.u32 {{{x}, {y}, {z}, {w}}}, [{a}];", x = out(reg32) x, y = out(reg32) y, z = out(reg32) z,
        w = out(reg32) w, a = in(reg64) p, options(readonly, nostack));
    [x, y, z, w]
}

#[inline(always)]
unsafe fn sts16(addr: u32, v: [u32; 4]) {
    asm!("st.shared.v4.u32 [{a}], {{{x}, {y}, {z}, {w}}};", x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2],
        w = in(reg32) v[3], a = in(reg32) addr, options(nostack));
}

/// NVFP4 quantization of one 128-dim head row held 4 a lane (d = lane + 32 j) into codes (64 bytes) and scales (8).
#[inline(always)]
unsafe fn store_f4(x: &[f32; 4], data: *mut u8, scale: *mut u8, l: u32) {
    let r6 = rcp_approx(6.0);
    kcommon::unroll!(j in 4 => {
        let mut a = x[j].abs();
        a = a.max(warp::shfl_xor(a, 1));
        a = a.max(warp::shfl_xor(a, 2));
        a = a.max(warp::shfl_xor(a, 4));
        a = a.max(warp::shfl_xor(a, 8));
        let sb = to_e4m3(a * r6);
        let sf = e4m3(sb);
        let os = if sf != 0.0 { rcp_approx(sf) } else { 0.0 };
        let mine = x[j] * os;
        let other = warp::shfl_xor(mine, 1);
        let d = l + 32 * j as u32;
        if l & 1 == 0 {
            *data.add((d / 2) as usize) = to_e2m1x2(mine, other) as u8;
        }
        if l & 15 == 0 {
            *scale.add((d / 16) as usize) = sb as u8;
        }
    });
}

/// muse_qkv for a global layer with NVFP4 K / V: q as muse_qkv; k, v quantized into the caches (codes kc / vc,
/// scales ks / vs) at the row's cell. Same grid / block as muse_qkv.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_qkv_f4(qkvg: *const f32, qo: *mut u16, cs: *const f32, rope: u32, qscale: f32,
    eps: f32, kc: *mut u8, ks: *mut u8, vc: *mut u8, vs: *mut u8, pos: *const u32, slot: *const u32, pt: *const u32,
    maxp: u32, ring: u32) {
    let r = bid_x();
    let hh = bid_y();
    let l = lane();
    let row = qkvg.add((r * LDQKVG) as usize);
    let p = *pos.add(r as usize);
    let sl = *slot.add(r as usize);
    if hh >= NQ + NKV {
        let j = hh - NQ - NKV;
        let src = row.add((OV + j * HD) as usize);
        let c = cell(pt, maxp, ring, sl, p);
        let mut e = [0.0f32; 4];
        kcommon::unroll!(i in 4 => {
            e[i] = r16(*src.add((l + 32 * i as u32) as usize));
        });
        store_f4(&e, vc.add((c * F4_CODES + j * HD / 2) as usize), vs.add((c * F4_SCALES + j * HD / 16) as usize), l);
        return;
    }
    let (src, is_q) = if hh < NQ { (row.add((hh * HD) as usize), true) } else { (row.add((OK + (hh - NQ) * HD) as usize), false) };
    let mut e = [0.0f32; 4];
    kcommon::unroll!(i in 4 => {
        e[i] = r16(*src.add((l + 32 * i as u32) as usize));
    });
    let ss = warp::sum(e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + e[3] * e[3]);
    let inv = inv_sqrt(ss / HD as f32 + eps);
    kcommon::unroll!(i in 4 => {
        e[i] = r16(e[i] * inv);
        if is_q {
            e[i] = r16(e[i] * qscale);
        }
    });
    if rope != 0 {
        let rp = cs.add((r * HD) as usize);
        let (c0, s0) = (*rp.add(l as usize), *rp.add((64 + l) as usize));
        let (c1, s1) = (*rp.add((32 + l) as usize), *rp.add((96 + l) as usize));
        let y0 = r16(r16(e[0] * c0) + r16(-e[2] * s0));
        let y1 = r16(r16(e[1] * c1) + r16(-e[3] * s1));
        let y2 = r16(r16(e[2] * c0) + r16(e[0] * s0));
        let y3 = r16(r16(e[3] * c1) + r16(e[1] * s1));
        e = [y0, y1, y2, y3];
    }
    if is_q {
        let d = qo.add((r * NQ * HD + hh * HD) as usize);
        kcommon::unroll!(i in 4 => {
            *d.add((l + 32 * i as u32) as usize) = bf16::from_f32(e[i]);
        });
    } else {
        let j = hh - NQ;
        let c = cell(pt, maxp, ring, sl, p);
        store_f4(&e, kc.add((c * F4_CODES + j * HD / 2) as usize), ks.add((c * F4_SCALES + j * HD / 16) as usize), l);
    }
}

/// load_tile for NVFP4 caches: the 32 keys of kv head kvh from cell c0.. (contiguous), dequantized into the bf16
/// smem tiles at ka / va ([32][SROW]). Threads tid0.. of nthr, one 16-byte chunk (32 dims of a key) each pass:
/// 128 chunks a tile. Synchronous (plain loads and smem stores): the caller syncs before reading.
#[inline(always)]
unsafe fn load_tile_f4(kc: *const u8, ks: *const u8, vc: *const u8, vs: *const u8, c0: u32, kvh: u32, ka: u32, va: u32,
    tid0: u32, nthr: u32) {
    let mut i = tid0;
    while i < 256 {
        let (codes, scales, dst) = if i < 128 { (kc, ks, ka) } else { (vc, vs, va) };
        let key = (i % 128) / 4;
        let part = i % 4;
        let c = c0 + key;
        let raw = ldg16(codes.add((c * F4_CODES + kvh * HD / 2 + part * 16) as usize));
        let sc = scales.add((c * F4_SCALES + kvh * HD / 16 + part * 2) as usize);
        let s0 = e4m3_f16x2(*sc as u32);
        let s1 = e4m3_f16x2(*sc.add(1) as u32);
        let so = dst + (key * SROW + part * 32) * 2;
        kcommon::unroll!(q in 4 => {
            let w = raw[q];
            let s = if q < 2 { s0 } else { s1 };
            sts16(so + q as u32 * 16, [e2m1x2_bf16x2(w & 0xff, s), e2m1x2_bf16x2((w >> 8) & 0xff, s),
                e2m1x2_bf16x2((w >> 16) & 0xff, s), e2m1x2_bf16x2(w >> 24, s)]);
        });
        i += nthr;
    }
}

/// muse_attn_pf over NVFP4 caches (codes kc / vc, scales ks / vs). Same grid / block / smem as muse_attn_pf.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_attn_pf_f4(ao: *mut f32, q: *const u16, qkvg: *const f32, kc: *const u8,
    ks: *const u8, vc: *const u8, vs: *const u8, n: u32, pos0: u32, slot: u32, win: u32, pt: *const u32, maxp: u32,
    ring: u32, sl2: f32) {
    let w = warp_id();
    let kvh = bid_y();
    let r0 = bid_x() * 8;
    let rlast = if r0 + 7 < n { r0 + 7 } else { n - 1 };
    let r = r0 + w;
    let live = r < n;
    let p = pos0 + if live { r } else { rlast };
    let lo = key_lo(p, win);
    let blo = key_lo(pos0 + r0, win);
    let bhi = pos0 + rlast;
    let sm: Shared<u16> = smem::dyn_base();
    let ka = sm.addr();
    let va = ka + TILE_B;
    let qa = load_q(q.add(((if live { r } else { rlast }) * NQ * HD + kvh * QPK * HD) as usize));
    let mut st = st_new();
    let mut j0 = blo / TK * TK;
    while j0 <= bhi {
        let c0 = cell(pt, maxp, ring, slot, j0);
        load_tile_f4(kc, ks, vc, vs, c0, kvh, ka, va, tid_x(), 256);
        sync_threads();
        if live && j0 <= p && j0 + TK > lo {
            tile(&mut st, &qa, ka, va, j0, lo, p, sl2);
        }
        sync_threads();
        j0 += TK;
    }
    if live {
        kcommon::unroll!(h in 2 => {
            st.l[h] += warp::shfl_xor(st.l[h], 1);
            st.l[h] += warp::shfl_xor(st.l[h], 2);
        });
        write_out(&st, ao.add((r * NQ * HD) as usize), qkvg.add((r * LDQKVG + OG) as usize), kvh * QPK);
    }
}

/// One 16-byte chunk i (0..256) of an NVFP4 K / V tile of 32 keys from cell c0: the packed codes and the chunk's two
/// e4m3 scale bytes (as load_tile_f4 reads them), held in registers until put_f4 writes them out.
#[inline(always)]
unsafe fn fetch_f4(kc: *const u8, ks: *const u8, vc: *const u8, vs: *const u8, c0: u32, kvh: u32, i: u32)
    -> ([u32; 4], u32, u32) {
    let (codes, scales) = if i < 128 { (kc, ks) } else { (vc, vs) };
    let key = (i % 128) / 4;
    let part = i % 4;
    let c = c0 + key;
    let raw = ldg16(codes.add((c * F4_CODES + kvh * HD / 2 + part * 16) as usize));
    let sc = scales.add((c * F4_SCALES + kvh * HD / 16 + part * 2) as usize);
    (raw, *sc as u32, *sc.add(1) as u32)
}

/// The dequantization and smem stores of load_tile_f4 for chunk i (fetched by fetch_f4) into the tiles at ka / va.
#[inline(always)]
unsafe fn put_f4(ch: &([u32; 4], u32, u32), ka: u32, va: u32, i: u32) {
    let dst = if i < 128 { ka } else { va };
    let key = (i % 128) / 4;
    let part = i % 4;
    let s0 = e4m3_f16x2(ch.1);
    let s1 = e4m3_f16x2(ch.2);
    let so = dst + (key * SROW + part * 32) * 2;
    kcommon::unroll!(q in 4 => {
        let w = ch.0[q];
        let s = if q < 2 { s0 } else { s1 };
        sts16(so + q as u32 * 16, [e2m1x2_bf16x2(w & 0xff, s), e2m1x2_bf16x2((w >> 8) & 0xff, s),
            e2m1x2_bf16x2((w >> 16) & 0xff, s), e2m1x2_bf16x2(w >> 24, s)]);
    });
}

/// muse_attn_pf_f4 for long prompts: 15 rows a block (480 threads; q in smem, tile_qs, so <= 128 registers and one
/// block an SM), and the packed tile j0 + 32 read into registers before tile j0 is computed and dequantized into the
/// other of two smem buffers after it (one barrier a tile). 1024 rows make 69 blocks a kv head: about two full waves
/// on 70 SMs with both kv heads and one with TP2's one, where 8 rows a block made 3.66 and 1.83. Each row sees the
/// tiles of muse_attn_pf_f4 in the same order with the same arithmetic: the same bits.
/// grid = (ceil(n / 15), kv heads), block = 480, dynamic smem 4 * TILE_B + 15 * QS_B (100,096 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_attn_pf_f4s_t480(ao: *mut f32, q: *const u16, qkvg: *const f32, kc: *const u8,
    ks: *const u8, vc: *const u8, vs: *const u8, n: u32, pos0: u32, slot: u32, win: u32, pt: *const u32, maxp: u32,
    ring: u32, sl2: f32) {
    const R: u32 = PFS_ROWS;
    let w = warp_id();
    let l = lane();
    let kvh = bid_y();
    let r0 = bid_x() * R;
    let rlast = if r0 + R - 1 < n { r0 + R - 1 } else { n - 1 };
    let r = r0 + w;
    let live = r < n;
    let p = pos0 + if live { r } else { rlast };
    let lo = key_lo(p, win);
    let blo = key_lo(pos0 + r0, win);
    let bhi = pos0 + rlast;
    let sm: Shared<u16> = smem::dyn_base();
    let base = sm.addr();
    let qs = base + 4 * TILE_B + w * QS_B;
    let i = tid_x();
    let has = i < 256;
    {
        // the warp's q (16 heads x 128 dims bf16: 256 chunks of 16 bytes) into its [16][SROW] copy; the barrier
        // after the first tile makes it visible
        let src = q.add(((if live { r } else { rlast }) * NQ * HD + kvh * QPK * HD) as usize) as *const u8;
        kcommon::unroll!(k in 8 => {
            let c = l + 32 * k as u32;
            let (h, part) = (c / 16, c % 16);
            sts16(qs + (h * SROW + part * 8) * 2, ldg16(src.add((h * HD * 2 + part * 16) as usize)));
        });
    }
    let mut st = st_new();
    let mut j0 = blo / TK * TK;
    let mut ch = ([0u32; 4], 0u32, 0u32);
    if has {
        ch = fetch_f4(kc, ks, vc, vs, cell(pt, maxp, ring, slot, j0), kvh, i);
        put_f4(&ch, base, base + TILE_B, i);
    }
    sync_threads();
    let mut b = 0u32;
    while j0 <= bhi {
        let jn = j0 + TK;
        let more = jn <= bhi;
        if more && has {
            ch = fetch_f4(kc, ks, vc, vs, cell(pt, maxp, ring, slot, jn), kvh, i);
        }
        let ka = base + b * 2 * TILE_B;
        if live && j0 <= p && j0 + TK > lo {
            tile_qs(&mut st, qs, ka, ka + TILE_B, j0, lo, p, sl2);
        }
        if more && has {
            let kn = base + (b ^ 1) * 2 * TILE_B;
            put_f4(&ch, kn, kn + TILE_B, i);
        }
        sync_threads();
        b ^= 1;
        j0 = jn;
    }
    if live {
        kcommon::unroll!(h in 2 => {
            st.l[h] += warp::shfl_xor(st.l[h], 1);
            st.l[h] += warp::shfl_xor(st.l[h], 2);
        });
        write_out(&st, ao.add((r * NQ * HD) as usize), qkvg.add((r * LDQKVG + OG) as usize), kvh * QPK);
    }
}

/// muse_attn_dec over NVFP4 caches (codes kc / vc, scales ks / vs). Same grid / block / smem / partials as
/// muse_attn_dec (muse_attn_merge combines them).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_attn_dec_f4(ao: *mut f32, part: *mut f32, q: *const u16, qkvg: *const f32,
    kc: *const u8, ks: *const u8, vc: *const u8, vs: *const u8, pos: *const u32, slot: *const u32, win: u32,
    pt: *const u32, maxp: u32, ring: u32, sl2: f32, zmax: u32) {
    let r = bid_x();
    let kvh = bid_y();
    let z = bid_z();
    let w = warp_id();
    let l = lane();
    let p = *pos.add(r as usize);
    let sl = *slot.add(r as usize);
    let lo = key_lo(p, win);
    let ja = lo / TK * TK;
    let ntile = (p - ja) / TK + 1;
    let nz = ntile.div_ceil(DEC_CHT);
    if z >= nz {
        return;
    }
    let t1 = if (z + 1) * DEC_CHT < ntile { (z + 1) * DEC_CHT } else { ntile };
    let sm: Shared<u16> = smem::dyn_base();
    let ka = sm.addr() + w * 2 * TILE_B;
    let va = ka + TILE_B;
    let qa = load_q(q.add((r * NQ * HD + kvh * QPK * HD) as usize));
    let mut st = st_new();
    let mut ti = z * DEC_CHT + w;
    while ti < t1 {
        let j0 = ja + ti * TK;
        let c0 = cell(pt, maxp, ring, sl, j0);
        load_tile_f4(kc, ks, vc, vs, c0, kvh, ka, va, l, 32);
        sync_warp();
        tile(&mut st, &qa, ka, va, j0, lo, p, sl2);
        sync_warp();
        ti += 4;
    }
    kcommon::unroll!(h in 2 => {
        st.l[h] += warp::shfl_xor(st.l[h], 1);
        st.l[h] += warp::shfl_xor(st.l[h], 2);
    });
    // merge the 4 warps: smem f32 [w][16 heads][130] (m, l, o[128])
    sync_threads();
    let mf: Shared<f32> = smem::dyn_base();
    let g = l / 4;
    let t = l % 4;
    let base = w * 16 * 130;
    if t == 0 {
        kcommon::unroll!(h in 2 => {
            let hr = g + 8 * h as u32;
            mf.set(base + hr * 130, st.m[h]);
            mf.set(base + hr * 130 + 1, st.l[h]);
        });
    }
    kcommon::unroll!(j in 16 => {
        kcommon::unroll!(c in 4 => {
            let hr = g + 8 * (c as u32 / 2);
            let d = j as u32 * 8 + 2 * t + (c as u32 & 1);
            mf.set(base + hr * 130 + 2 + d, st.o[j][c]);
        });
    });
    sync_threads();
    let d = tid_x();
    let one = nz == 1;
    let mut hr = 0;
    while hr < 16 {
        let mut mm = f32::NEG_INFINITY;
        kcommon::unroll!(ww in 4 => {
            mm = math::maxf(mm, mf.at(ww as u32 * 16 * 130 + hr * 130));
        });
        let mut ll = 0.0f32;
        let mut oo = 0.0f32;
        kcommon::unroll!(ww in 4 => {
            let b = ww as u32 * 16 * 130 + hr * 130;
            let mw = mf.at(b);
            let f = if mw == f32::NEG_INFINITY { 0.0 } else { math::exp2(mw - mm) };
            ll += mf.at(b + 1) * f;
            oo += mf.at(b + 2 + d) * f;
        });
        let h = kvh * QPK + hr;
        if one {
            let a = r16(oo / ll);
            let gi = (h * HD + d) as usize;
            let gv = r16(*qkvg.add((r * LDQKVG + OG) as usize + gi));
            let sg = r16(1.0 / (1.0 + math::exp_det(-gv)));
            *ao.add((r * NQ * HD) as usize + gi) = r16(a * sg);
        } else {
            let pb = part.add(((((r * NKV + kvh) * zmax + z) * 16 + hr) * 130) as usize);
            if d == 0 {
                *pb = mm;
                *pb.add(1) = ll;
            }
            *pb.add(2 + d as usize) = oo;
        }
        hr += 1;
    }
}

/// muse_attn_dec_f4 for verify rows that share a slot: block (g, kvh, z) takes up to DECG_ROWS rows of one slot
/// (grp[g] = first row | count << 16, rows ascending, global layers: key range from 0). Warp (w, rr) = warp w of
/// row rr in muse_attn_dec_f4 (tiles z DEC_CHT + w, + 4, ..), so each row's tiles, products and merge are the same
/// as there (the same bits); the K / V tile of a step is dequantized once into shared memory for the rows of the
/// group instead of once a row. grid = (groups, 2, zmax), block = 128 * DECG_ROWS, dynamic smem 8 * TILE_B.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_attn_dec_f4g_t512(ao: *mut f32, part: *mut f32, q: *const u16, qkvg: *const f32,
    kc: *const u8, ks: *const u8, vc: *const u8, vs: *const u8, pos: *const u32, slot: *const u32, grp: *const u32,
    pt: *const u32, maxp: u32, ring: u32, sl2: f32, zmax: u32) {
    let kvh = bid_y();
    let z = bid_z();
    let wid = warp_id();
    let w = wid & 3;
    let rr = wid >> 2;
    let l = lane();
    let gd = *grp.add(bid_x() as usize);
    let r0 = gd & 0xffff;
    let cnt = gd >> 16;
    let live = rr < cnt;
    let r = r0 + if live { rr } else { 0 };
    let p = *pos.add(r as usize);
    let sl = *slot.add(r0 as usize);
    // global layers: every row's keys from 0 (ja 0); the last row of the group has the most tiles
    let ntile = p / TK + 1;
    let nz = ntile.div_ceil(DEC_CHT);
    let pm = *pos.add((r0 + cnt - 1) as usize);
    let ntm = pm / TK + 1;
    if z >= ntm.div_ceil(DEC_CHT) {
        return;
    }
    let act = live && z < nz;
    let t1 = if !act { 0 } else if (z + 1) * DEC_CHT < ntile { (z + 1) * DEC_CHT } else { ntile };
    let t1m = if (z + 1) * DEC_CHT < ntm { (z + 1) * DEC_CHT } else { ntm };
    let sm: Shared<u16> = smem::dyn_base();
    let ka = sm.addr() + w * 2 * TILE_B;
    let va = ka + TILE_B;
    let qa = load_q(q.add((r * NQ * HD + kvh * QPK * HD) as usize));
    let mut st = st_new();
    let mut it = z * DEC_CHT;
    while it < t1m {
        let ti = it + w;
        sync_threads();
        if ti < t1m {
            let c0 = cell(pt, maxp, ring, sl, ti * TK);
            load_tile_f4(kc, ks, vc, vs, c0, kvh, ka, va, rr * 32 + l, 32 * DECG_ROWS);
        }
        sync_threads();
        if ti < t1 {
            tile(&mut st, &qa, ka, va, ti * TK, 0, p, sl2);
        }
        it += 4;
    }
    kcommon::unroll!(h in 2 => {
        st.l[h] += warp::shfl_xor(st.l[h], 1);
        st.l[h] += warp::shfl_xor(st.l[h], 2);
    });
    let mf: Shared<f32> = smem::dyn_base();
    let g = l / 4;
    let t = l % 4;
    let base = w * 16 * 130;
    let tid = tid_x();
    let mut ro = 0;
    while ro < cnt {
        let rw = r0 + ro;
        let pw = *pos.add(rw as usize);
        let nzw = (pw / TK + 1).div_ceil(DEC_CHT);
        if z < nzw {
            // as muse_attn_dec_f4: the 4 warps of row ro to smem f32 [w][16 heads][130] (m, l, o[128]), then merged
            sync_threads();
            if rr == ro {
                if t == 0 {
                    kcommon::unroll!(h in 2 => {
                        let hr = g + 8 * h as u32;
                        mf.set(base + hr * 130, st.m[h]);
                        mf.set(base + hr * 130 + 1, st.l[h]);
                    });
                }
                kcommon::unroll!(j in 16 => {
                    kcommon::unroll!(c in 4 => {
                        let hr = g + 8 * (c as u32 / 2);
                        let d = j as u32 * 8 + 2 * t + (c as u32 & 1);
                        mf.set(base + hr * 130 + 2 + d, st.o[j][c]);
                    });
                });
            }
            sync_threads();
            let d = tid & 127;
            let one = nzw == 1;
            let mut hr = tid >> 7;
            while hr < 16 {
                let mut mm = f32::NEG_INFINITY;
                kcommon::unroll!(ww in 4 => {
                    mm = math::maxf(mm, mf.at(ww as u32 * 16 * 130 + hr * 130));
                });
                let mut ll = 0.0f32;
                let mut oo = 0.0f32;
                kcommon::unroll!(ww in 4 => {
                    let b = ww as u32 * 16 * 130 + hr * 130;
                    let mw = mf.at(b);
                    let f = if mw == f32::NEG_INFINITY { 0.0 } else { math::exp2(mw - mm) };
                    ll += mf.at(b + 1) * f;
                    oo += mf.at(b + 2 + d) * f;
                });
                let h = kvh * QPK + hr;
                if one {
                    let a = r16(oo / ll);
                    let gi = (h * HD + d) as usize;
                    let gv = r16(*qkvg.add((rw * LDQKVG + OG) as usize + gi));
                    let sg = r16(1.0 / (1.0 + math::exp_det(-gv)));
                    *ao.add((rw * NQ * HD) as usize + gi) = r16(a * sg);
                } else {
                    let pb = part.add(((((rw * NKV + kvh) * zmax + z) * 16 + hr) * 130) as usize);
                    if d == 0 {
                        *pb = mm;
                        *pb.add(1) = ll;
                    }
                    *pb.add(2 + d as usize) = oo;
                }
                hr += DECG_ROWS;
            }
        }
        ro += 1;
    }
}
