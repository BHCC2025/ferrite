//! DFlash2 drafter kernels for Muse-Glimmer-1.5 (meta-models Muse-Glimmer-1.5-30B-NVFP4-assistant): f32 activations,
//! bf16 draft K / V ring. Ported from k-q4df (Qwen4's drafter) with Muse's shapes: width 6656 (416 conv groups of 16),
//! 32 q / 8 kv heads of 128, blocks of 16 rows, attention NON-causal inside the block (is_causal false) over the
//! 2048 sliding window. Linears run on q4f_gemv_f4 (NVFP4 W4A16) or muse_df_gemv_bf16. Drafts only: verification is
//! the target's, so nothing here changes an output.
use super::*;

const H: u32 = D;
const DHD: u32 = 128;
const DNQ: u32 = 32;
const DNKV: u32 = 8;
const GROUP: u32 = 16;
const GROUPS: u32 = H / GROUP; // 416
const BLK: u32 = 16;
const RANK: u32 = 256;
const TOPK: u32 = 16;

/// Token rows of the target's NVFP4 embedding as f32 (bf16 values): norm != 0 = weightless RMSNorm (the target's
/// embed norm), else the raw rows. grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_embed(out: *mut f32, ids: *const u32, codes: *const u8, sf: *const u8, s2: f32,
    eps: f32, norm: u32) {
    let red: Shared<f32> = static_shared!(mde_red, f32, 32);
    let r = bid_x();
    let t = tid_x();
    let id = *ids.add(r as usize) as usize;
    let c = codes.add(id * (D as usize / 2));
    let s = sf.add(id * (D as usize / 16));
    let mut v = [0.0f32; DPT];
    let mut ss = 0.0f32;
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let j = t + 256 * i as u32;
        let byte = *c.add(j as usize / 2) as u32;
        let code = if j & 1 == 0 { byte & 15 } else { byte >> 4 };
        let val = r16(e2m1(code) * e4m3(*s.add(j as usize / 16) as u32) * s2);
        v[i] = val;
        ss += val * val;
    });
    let inv = if norm != 0 { inv_sqrt(block_sum256(ss, red) / D as f32 + eps) } else { 1.0 };
    let o = out.add((r * D) as usize);
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        *o.add((t + 256 * i as u32) as usize) = if norm != 0 { r16(v[i] * inv) } else { v[i] };
    });
}

/// res += add (add non-null), then out = bf16(rms(res) * w) (plain weighted RMSNorm, f32 weight). Rows of D.
/// res may be the input only (add null). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_rms(out: *mut f32, res: *mut f32, add: *const f32, w: *const f32, eps: f32) {
    let red: Shared<f32> = static_shared!(mdr_red, f32, 32);
    let r = bid_x();
    let t = tid_x();
    let x = res.add((r * D) as usize);
    let mut v = [0.0f32; DPT];
    let mut ss = 0.0f32;
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let j = (t + 256 * i as u32) as usize;
        let mut a = *x.add(j);
        if !add.is_null() {
            a += *add.add(r as usize * D as usize + j);
            *x.add(j) = a;
        }
        v[i] = a;
        ss += a * a;
    });
    let inv = inv_sqrt(block_sum256(ss, red) / D as f32 + eps);
    let o = out.add((r * D) as usize);
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let j = (t + 256 * i as u32) as usize;
        *o.add(j) = r16(v[i] * inv * *w.add(j));
    });
}

/// Grouped dynamic two-tap conv over blocks of 16 rows: p = proj + t * pld + poff (this side's [2 taps][416 groups]),
/// base = this side's [2][6656] bf16 kernel; y[t][j] = (base[0][j] + p[0][g]) x[t][j] + (t % 16 >= 1)
/// (base[1][j] + p[1][g]) x[t-1][j], g = j / 16. res null: out = bf16(y); else res += y. grid (rows, 26), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_conv(out: *mut f32, x: *const f32, proj: *const f32, pld: u32, poff: u32,
    base: *const u16, res: *mut f32) {
    let t = bid_x();
    let j = bid_y() * 256 + tid_x();
    let g = j / GROUP;
    let p = proj.add((t * pld + poff) as usize);
    let w0 = bf16::to_f32(*base.add(j as usize)) + *p.add(g as usize);
    let mut y = w0 * *x.add((t * H + j) as usize);
    if t % BLK != 0 {
        let w1 = bf16::to_f32(*base.add((H + j) as usize)) + *p.add((GROUPS + g) as usize);
        y += w1 * *x.add(((t - 1) * H + j) as usize);
    }
    if res.is_null() {
        *out.add((t * H + j) as usize) = r16(y);
    } else {
        *res.add((t * H + j) as usize) += r16(y);
    }
}

#[inline(always)]
unsafe fn hnorm_rope_head(x: *mut f32, ldx: u32, w: *const f32, eps: f32, cs: *const f32, cache: *mut u16, ldc: u32,
    pos: *const u32, cbase: *const u64, ring: u32, hx: u32, hc: u32) {
    let r = bid_x();
    let l = lane();
    let p = x.add((r * ldx + hx * DHD) as usize);
    let mut e = [0.0f32; 4];
    unroll!(i in 4 => {
        e[i] = r16(*p.add((l + 32 * i as u32) as usize));
    });
    let ss = warp::sum(e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + e[3] * e[3]);
    let inv = math::rsqrt(ss / DHD as f32 + eps);
    unroll!(i in 4 => {
        e[i] = r16(e[i] * inv * *w.add((l + 32 * i as u32) as usize));
    });
    let rp = cs.add((r * DHD) as usize);
    let (c0, s0) = (*rp.add(l as usize), *rp.add((64 + l) as usize));
    let (c1, s1) = (*rp.add((32 + l) as usize), *rp.add((96 + l) as usize));
    let y = [r16(e[0] * c0 - e[2] * s0), r16(e[1] * c1 - e[3] * s1), r16(e[2] * c0 + e[0] * s0), r16(e[3] * c1 + e[1] * s1)];
    unroll!(i in 4 => {
        *p.add((l + 32 * i as u32) as usize) = y[i];
    });
    if !cache.is_null() {
        let pp = *pos.add(r as usize);
        let cell = if ring == 0 { pp } else { pp % ring };
        let c = cache.add((*cbase.add(r as usize) + (cell * ldc + hc * DHD) as u64) as usize);
        unroll!(i in 4 => {
            *c.add((l + 32 * i as u32) as usize) = bf16::from_f32(y[i]);
        });
    }
}

/// x[row] = q heads [nq][128] | k heads [nkv][128] | v [nkv][128] (stride ldx), nkv = gdim_y - nq: q heads normed +
/// roped in place; k heads normed + roped in place and to kc; v heads to vc (bf16). Cells: cbase[row] + (pos or
/// pos % ring) * ldc. grid (rows, nq + nkv), block 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_qkv_store(x: *mut f32, ldx: u32, nq: u32, wq: *const f32, wk: *const f32, eps: f32,
    cs: *const f32, kc: *mut u16, vc: *mut u16, ldc: u32, pos: *const u32, cbase: *const u64, ring: u32) {
    let hh = bid_y();
    if hh < nq {
        hnorm_rope_head(x, ldx, wq, eps, cs, core::ptr::null_mut(), ldc, pos, cbase, ring, hh, 0);
        return;
    }
    let j = hh - nq;
    hnorm_rope_head(x, ldx, wk, eps, cs, kc, ldc, pos, cbase, ring, hh, j);
    let r = bid_x();
    let l = lane();
    let v = x.add((r * ldx + (gdim_y() + j) * DHD) as usize) as *const f32;
    let pp = *pos.add(r as usize);
    let cell = if ring == 0 { pp } else { pp % ring };
    let d = vc.add((*cbase.add(r as usize) + (cell * ldc + j * DHD) as u64) as usize);
    unroll!(i in 4 => {
        *d.add((l + 32 * i as u32) as usize) = bf16::from_f32(*v.add((l + 32 * i as u32) as usize));
    });
}

/// Draft block attention, non-causal inside the block: row r (position pos[r], the block's first row at
/// pos[r] - r % 16) of q head qh attends keys [max(0, pos + 1 - win), block start + 16) of kv head qh / 4; q
/// [rows][ldq] (normed + roped), out [rows][32 * 128] bf16 values; caches [cell][8 * 128] bf16 (ring >= win + 16).
/// grid (32, rows), block 128 (4 warps split the keys, merged in shared memory).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_attn_ref(out: *mut f32, q: *const f32, ldq: u32, kc: *const u16, vc: *const u16, win: u32,
    scale: f32, pos: *const u32, cbase: *const u64, ring: u32) {
    let red: Shared<f32> = static_shared!(mda_red, f32, 4 * 130 * 4);
    let qh = bid_x();
    let r = bid_y();
    let w = warp_id();
    let l = lane();
    let kvh = qh / (DNQ / DNKV);
    let ldc = DNKV * DHD;
    let p = *pos.add(r as usize);
    let cb = *cbase.add(r as usize) as usize;
    let (kc, vc) = (kc.add(cb), vc.add(cb));
    let qr = q.add((r * ldq + qh * DHD + 4 * l) as usize);
    let qq = [*qr * scale, *qr.add(1) * scale, *qr.add(2) * scale, *qr.add(3) * scale];
    let lo = if p + 1 > win { p + 1 - win } else { 0 };
    let hi = p - r % BLK + BLK;
    let mut m = -1.0e30f32;
    let mut sum = 0.0f32;
    let mut acc = [0.0f32; 4];
    let mut kp = lo + w;
    let mut ci = if ring == 0 { kp } else { kp % ring };
    while kp < hi {
        let base = (ci * ldc + kvh * DHD + 4 * l) as usize;
        let k2 = *(kc.add(base) as *const [u32; 2]);
        let (k0, k1) = bf16::unpack2(k2[0]);
        let (k2a, k3) = bf16::unpack2(k2[1]);
        let s = warp::sum(qq[0] * k0 + qq[1] * k1 + qq[2] * k2a + qq[3] * k3);
        let v2 = *(vc.add(base) as *const [u32; 2]);
        let (v0, v1) = bf16::unpack2(v2[0]);
        let (v2a, v3) = bf16::unpack2(v2[1]);
        let mn = m.max(s);
        let corr = math::exp(m - mn);
        let pe = math::exp(s - mn);
        sum = sum * corr + pe;
        acc[0] = acc[0] * corr + pe * v0;
        acc[1] = acc[1] * corr + pe * v1;
        acc[2] = acc[2] * corr + pe * v2a;
        acc[3] = acc[3] * corr + pe * v3;
        m = mn;
        kp += 4;
        ci += 4;
        if ring != 0 && ci >= ring {
            ci -= ring;
        }
    }
    let o = w * 130;
    if l == 0 {
        red.set(o, m);
        red.set(o + 1, sum);
    }
    unroll!(i in 4 => {
        red.set(o + 2 + 4 * l + i as u32, acc[i]);
    });
    sync_threads();
    if w == 0 {
        let mut mx = -1.0e30f32;
        unroll!(k in 4 => {
            mx = mx.max(red.at(k as u32 * 130));
        });
        let mut tot = 0.0f32;
        let mut a = [0.0f32; 4];
        unroll!(k in 4 => {
            let f = math::exp(red.at(k as u32 * 130) - mx);
            tot += red.at(k as u32 * 130 + 1) * f;
            unroll!(i in 4 => {
                a[i] += red.at(k as u32 * 130 + 2 + 4 * l + i as u32) * f;
            });
        });
        let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };
        let orow = out.add((r * DNQ * DHD + qh * DHD + 4 * l) as usize);
        unroll!(i in 4 => {
            *orow.add(i) = r16(a[i] * inv);
        });
    }
}

/// Draft block attention, four q heads of one kv head a CTA: the same per-head key order and merge as
/// muse_df_attn_ref, with the K / V of a key loaded once for all four heads. grid (8, rows), block 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_attn(out: *mut f32, q: *const f32, ldq: u32, kc: *const u16, vc: *const u16, win: u32,
    scale: f32, pos: *const u32, cbase: *const u64, ring: u32) {
    let red: Shared<f32> = static_shared!(mda_red4, f32, 4 * 4 * 130 * 4);
    let kvh = bid_x();
    let r = bid_y();
    let w = warp_id();
    let l = lane();
    let ldc = DNKV * DHD;
    let p = *pos.add(r as usize);
    let cb = *cbase.add(r as usize) as usize;
    let (kc, vc) = (kc.add(cb), vc.add(cb));
    let mut qq = [[0.0f32; 4]; 4];
    unroll!(h in 4 => {
        let qr = q.add((r * ldq + (4 * kvh + h as u32) * DHD + 4 * l) as usize);
        qq[h] = [*qr * scale, *qr.add(1) * scale, *qr.add(2) * scale, *qr.add(3) * scale];
    });
    let lo = if p + 1 > win { p + 1 - win } else { 0 };
    let hi = p - r % BLK + BLK;
    let mut m = [-1.0e30f32; 4];
    let mut sum = [0.0f32; 4];
    let mut acc = [[0.0f32; 4]; 4];
    let mut kp = lo + w;
    let mut ci = if ring == 0 { kp } else { kp % ring };
    while kp < hi {
        let base = (ci * ldc + kvh * DHD + 4 * l) as usize;
        let k2 = *(kc.add(base) as *const [u32; 2]);
        let (k0, k1) = bf16::unpack2(k2[0]);
        let (k2a, k3) = bf16::unpack2(k2[1]);
        let v2 = *(vc.add(base) as *const [u32; 2]);
        let (v0, v1) = bf16::unpack2(v2[0]);
        let (v2a, v3) = bf16::unpack2(v2[1]);
        unroll!(h in 4 => {
            let s = warp::sum(qq[h][0] * k0 + qq[h][1] * k1 + qq[h][2] * k2a + qq[h][3] * k3);
            let mn = m[h].max(s);
            let corr = math::exp(m[h] - mn);
            let pe = math::exp(s - mn);
            sum[h] = sum[h] * corr + pe;
            acc[h][0] = acc[h][0] * corr + pe * v0;
            acc[h][1] = acc[h][1] * corr + pe * v1;
            acc[h][2] = acc[h][2] * corr + pe * v2a;
            acc[h][3] = acc[h][3] * corr + pe * v3;
            m[h] = mn;
        });
        kp += 4;
        ci += 4;
        if ring != 0 && ci >= ring {
            ci -= ring;
        }
    }
    unroll!(h in 4 => {
        let o = (h as u32 * 4 + w) * 130;
        if l == 0 {
            red.set(o, m[h]);
            red.set(o + 1, sum[h]);
        }
        unroll!(i in 4 => {
            red.set(o + 2 + 4 * l + i as u32, acc[h][i]);
        });
    });
    sync_threads();
    if w == 0 {
        unroll!(h in 4 => {
            let mut mx = -1.0e30f32;
            unroll!(k in 4 => {
                mx = mx.max(red.at((h as u32 * 4 + k as u32) * 130));
            });
            let mut tot = 0.0f32;
            let mut a = [0.0f32; 4];
            unroll!(k in 4 => {
                let b = (h as u32 * 4 + k as u32) * 130;
                let f = math::exp(red.at(b) - mx);
                tot += red.at(b + 1) * f;
                unroll!(i in 4 => {
                    a[i] += red.at(b + 2 + 4 * l + i as u32) * f;
                });
            });
            let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };
            let orow = out.add((r * DNQ * DHD + (4 * kvh + h as u32) * DHD + 4 * l) as usize);
            unroll!(i in 4 => {
                *orow.add(i) = r16(a[i] * inv);
            });
        });
    }
}

/// muse_df_attn with two adjacent rows sharing every K / V load. grid (8, rows / 2), block 128.
/// Each physical warp p handles the same key residue for both rows, preserving each row's
/// four-warp key partition and merge order exactly.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_attn2(out: *mut f32, q: *const f32, ldq: u32, kc: *const u16, vc: *const u16, win: u32,
    scale: f32, pos: *const u32, cbase: *const u64, ring: u32) {
    let red: Shared<f32> = static_shared!(mda2_red4, f32, 4 * 4 * 130 * 4);
    let kvh = bid_x();
    let r0 = bid_y() * 2;
    let r1 = r0 + 1;
    let wp = warp_id();
    let l = lane();
    let ldc = DNKV * DHD;
    let p0 = *pos.add(r0 as usize);
    let p1 = *pos.add(r1 as usize);
    let cb0 = *cbase.add(r0 as usize) as usize;
    let cb1 = *cbase.add(r1 as usize) as usize;
    let (kc0, vc0) = (kc.add(cb0), vc.add(cb0));
    let _cb1 = cb1;
    let mut qq0 = [[0.0f32; 4]; 4];
    let mut qq1 = [[0.0f32; 4]; 4];
    unroll!(h in 4 => {
        let qr0 = q.add((r0 * ldq + (4 * kvh + h as u32) * DHD + 4 * l) as usize);
        let qr1 = q.add((r1 * ldq + (4 * kvh + h as u32) * DHD + 4 * l) as usize);
        qq0[h] = [*qr0 * scale, *qr0.add(1) * scale, *qr0.add(2) * scale, *qr0.add(3) * scale];
        qq1[h] = [*qr1 * scale, *qr1.add(1) * scale, *qr1.add(2) * scale, *qr1.add(3) * scale];
    });
    let lo0 = if p0 + 1 > win { p0 + 1 - win } else { 0 };
    let lo1 = if p1 + 1 > win { p1 + 1 - win } else { 0 };
    let hi = p0 - r0 % BLK + BLK;
    // Original warp index of each row whose key sequence has residue wp mod 4.
    let wr0 = (wp + 4 - (lo0 & 3)) & 3;
    let wr1 = (wp + 4 - (lo1 & 3)) & 3;
    let s0 = lo0 + wr0;
    let s1 = lo1 + wr1;
    let mut m0 = [-1.0e30f32; 4];
    let mut sum0 = [0.0f32; 4];
    let mut acc0 = [[0.0f32; 4]; 4];
    let mut m1 = [-1.0e30f32; 4];
    let mut sum1 = [0.0f32; 4];
    let mut acc1 = [[0.0f32; 4]; 4];
    let mut kp = s0.min(s1);
    let mut ci = if ring == 0 { kp } else { kp % ring }; 
    while kp < hi {
        let base = (ci * ldc + kvh * DHD + 4 * l) as usize;
        let k2 = *(kc0.add(base) as *const [u32; 2]);
        let (k0, k1) = bf16::unpack2(k2[0]);
        let (k2a, k3) = bf16::unpack2(k2[1]);
        let v2 = *(vc0.add(base) as *const [u32; 2]);
        let (v0, v1) = bf16::unpack2(v2[0]);
        let (v2a, v3) = bf16::unpack2(v2[1]);
        if kp >= s0 {
            unroll!(h in 4 => {
                let s = warp::sum(qq0[h][0] * k0 + qq0[h][1] * k1 + qq0[h][2] * k2a + qq0[h][3] * k3);
                let mn = m0[h].max(s);
                let corr = math::exp(m0[h] - mn);
                let pe = math::exp(s - mn);
                sum0[h] = sum0[h] * corr + pe;
                acc0[h][0] = acc0[h][0] * corr + pe * v0;
                acc0[h][1] = acc0[h][1] * corr + pe * v1;
                acc0[h][2] = acc0[h][2] * corr + pe * v2a;
                acc0[h][3] = acc0[h][3] * corr + pe * v3;
                m0[h] = mn;
            });
        }
        if kp >= s1 {
            unroll!(h in 4 => {
                let s = warp::sum(qq1[h][0] * k0 + qq1[h][1] * k1 + qq1[h][2] * k2a + qq1[h][3] * k3);
                let mn = m1[h].max(s);
                let corr = math::exp(m1[h] - mn);
                let pe = math::exp(s - mn);
                sum1[h] = sum1[h] * corr + pe;
                acc1[h][0] = acc1[h][0] * corr + pe * v0;
                acc1[h][1] = acc1[h][1] * corr + pe * v1;
                acc1[h][2] = acc1[h][2] * corr + pe * v2a;
                acc1[h][3] = acc1[h][3] * corr + pe * v3;
                m1[h] = mn;
            });
        }
        kp += 4;
        ci += 4;
        if ring != 0 && ci >= ring {
            ci -= ring;
        }
    }
    unroll!(h in 4 => {
        let o = (h as u32 * 4 + wr0) * 130;
        if l == 0 {
            red.set(o, m0[h]);
            red.set(o + 1, sum0[h]);
        }
        unroll!(i in 4 => {
            red.set(o + 2 + 4 * l + i as u32, acc0[h][i]);
        });
    });
    sync_threads();
    if wp == 0 {
        unroll!(h in 4 => {
            let mut mx = -1.0e30f32;
            unroll!(k in 4 => {
                mx = mx.max(red.at((h as u32 * 4 + k as u32) * 130));
            });
            let mut tot = 0.0f32;
            let mut a = [0.0f32; 4];
            unroll!(k in 4 => {
                let b = (h as u32 * 4 + k as u32) * 130;
                let f = math::exp(red.at(b) - mx);
                tot += red.at(b + 1) * f;
                unroll!(i in 4 => {
                    a[i] += red.at(b + 2 + 4 * l + i as u32) * f;
                });
            });
            let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };
            let orow = out.add((r0 * DNQ * DHD + (4 * kvh + h as u32) * DHD + 4 * l) as usize);
            unroll!(i in 4 => {
                *orow.add(i) = r16(a[i] * inv);
            });
        });
    }
    sync_threads();
    unroll!(h in 4 => {
        let o = (h as u32 * 4 + wr1) * 130;
        if l == 0 {
            red.set(o, m1[h]);
            red.set(o + 1, sum1[h]);
        }
        unroll!(i in 4 => {
            red.set(o + 2 + 4 * l + i as u32, acc1[h][i]);
        });
    });
    sync_threads();
    if wp == 0 {
        unroll!(h in 4 => {
            let mut mx = -1.0e30f32;
            unroll!(k in 4 => {
                mx = mx.max(red.at((h as u32 * 4 + k as u32) * 130));
            });
            let mut tot = 0.0f32;
            let mut a = [0.0f32; 4];
            unroll!(k in 4 => {
                let b = (h as u32 * 4 + k as u32) * 130;
                let f = math::exp(red.at(b) - mx);
                tot += red.at(b + 1) * f;
                unroll!(i in 4 => {
                    a[i] += red.at(b + 2 + 4 * l + i as u32) * f;
                });
            });
            let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };
            let orow = out.add((r1 * DNQ * DHD + (4 * kvh + h as u32) * DHD + 4 * l) as usize);
            unroll!(i in 4 => {
                *orow.add(i) = r16(a[i] * inv);
            });
        });
    }
}

/// muse_df_attn with four adjacent rows in one 512-thread CTA sharing a 64-key K / V tile
/// in padded shared memory. grid (8, rows / 4), block 512.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_attn4(out: *mut f32, q: *const f32, ldq: u32, kc: *const u16, vc: *const u16, win: u32,
    scale: f32, pos: *const u32, cbase: *const u64, ring: u32) {
    let red: Shared<f32> = static_shared!(mda4_red, f32, 4 * 4 * 130 * 4);
    let sku: Shared<u32> = static_shared!(mda4_k, u32, 64 * 66 * 4);
    let svu: Shared<u32> = static_shared!(mda4_v, u32, 64 * 66 * 4);
    let sk: Shared<[u32; 2]> = sku.cast();
    let sv: Shared<[u32; 2]> = svu.cast();
    let kvh = bid_x();
    let rbase = bid_y() * 4;
    let tid = tid_x();
    let wid = warp_id();
    let rg = wid / 4;
    let w = wid % 4;
    let r = rbase + rg;
    let l = lane();
    let ldc = DNKV * DHD;
    let p = *pos.add(r as usize);
    let cb = *cbase.add(r as usize) as usize;
    let (kc0, vc0) = (kc.add(cb), vc.add(cb));
    let mut qq = [[0.0f32; 4]; 4];
    unroll!(h in 4 => {
        let qr = q.add((r * ldq + (4 * kvh + h as u32) * DHD + 4 * l) as usize);
        qq[h] = [*qr * scale, *qr.add(1) * scale, *qr.add(2) * scale, *qr.add(3) * scale];
    });
    let lo = if p + 1 > win { p + 1 - win } else { 0 };
    let hi = p - r % BLK + BLK;
    let p0 = *pos.add(rbase as usize);
    let lo0 = if p0 + 1 > win { p0 + 1 - win } else { 0 };
    let hi_g = p0 - rbase % BLK + BLK;
    let start = lo + w;
    let mut m = [-1.0e30f32; 4];
    let mut sum = [0.0f32; 4];
    let mut acc = [[0.0f32; 4]; 4];
    let key_idx = tid / 8;
    let part = tid % 8;
    let mut tile_lo = lo0;
    while tile_lo < hi_g {
        let tile_hi = (tile_lo + 64).min(hi_g);
        let valid = tile_hi - tile_lo;
        if key_idx < valid {
            let kp = tile_lo + key_idx;
            let ci = if ring == 0 { kp } else { kp % ring };
            let gbase = (ci * ldc + kvh * DHD + part * 16) as usize;
            let pk = kc0.add(gbase) as *const [u32; 4];
            let pv = vc0.add(gbase) as *const [u32; 4];
            let ka = *pk;
            let kb = *(pk.add(1));
            let va = *pv;
            let vb = *(pv.add(1));
            let sp = key_idx * 33 + part * 4;
            sk.set(sp, [ka[0], ka[1]]);
            sk.set(sp + 1, [ka[2], ka[3]]);
            sk.set(sp + 2, [kb[0], kb[1]]);
            sk.set(sp + 3, [kb[2], kb[3]]);
            sv.set(sp, [va[0], va[1]]);
            sv.set(sp + 1, [va[2], va[3]]);
            sv.set(sp + 2, [vb[0], vb[1]]);
            sv.set(sp + 3, [vb[2], vb[3]]);
        }
        sync_threads();
        let base_k = tile_lo.max(start);
        let mut kp = base_k + ((start.wrapping_sub(base_k)) & 3);
        while kp < tile_hi {
            let ki = kp - tile_lo;
            let kv2 = sk.at(ki * 33 + l);
            let (k0, k1) = bf16::unpack2(kv2[0]);
            let (k2a, k3) = bf16::unpack2(kv2[1]);
            let vv2 = sv.at(ki * 33 + l);
            let (v0, v1) = bf16::unpack2(vv2[0]);
            let (v2a, v3) = bf16::unpack2(vv2[1]);
            unroll!(h in 4 => {
                let s = warp::sum(qq[h][0] * k0 + qq[h][1] * k1 + qq[h][2] * k2a + qq[h][3] * k3);
                let mn = m[h].max(s);
                let corr = math::exp(m[h] - mn);
                let pe = math::exp(s - mn);
                sum[h] = sum[h] * corr + pe;
                acc[h][0] = acc[h][0] * corr + pe * v0;
                acc[h][1] = acc[h][1] * corr + pe * v1;
                acc[h][2] = acc[h][2] * corr + pe * v2a;
                acc[h][3] = acc[h][3] * corr + pe * v3;
                m[h] = mn;
            });
            kp += 4;
        }
        sync_threads();
        tile_lo = tile_hi;
    }
    let _ = hi;
    unroll!(rgx in 4 => {
        if rg == rgx as u32 {
            unroll!(h in 4 => {
                let o = (h as u32 * 4 + w) * 130;
                if l == 0 {
                    red.set(o, m[h]);
                    red.set(o + 1, sum[h]);
                }
                unroll!(i in 4 => {
                    red.set(o + 2 + 4 * l + i as u32, acc[h][i]);
                });
            });
        }
        sync_threads();
        if rg == rgx as u32 && w == 0 {
            unroll!(h in 4 => {
                let mut mx = -1.0e30f32;
                unroll!(k in 4 => {
                    mx = mx.max(red.at((h as u32 * 4 + k as u32) * 130));
                });
                let mut tot = 0.0f32;
                let mut a = [0.0f32; 4];
                unroll!(k in 4 => {
                    let b = (h as u32 * 4 + k as u32) * 130;
                    let f = math::exp(red.at(b) - mx);
                    tot += red.at(b + 1) * f;
                    unroll!(i in 4 => {
                        a[i] += red.at(b + 2 + 4 * l + i as u32) * f;
                    });
                });
                let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };
                let orow = out.add((r * DNQ * DHD + (4 * kvh + h as u32) * DHD + 4 * l) as usize);
                unroll!(i in 4 => {
                    *orow.add(i) = r16(a[i] * inv);
                });
            });
        }
        sync_threads();
    });
}

/// out[r][i] = bf16(silu(bf16(g)) * bf16(u)), x[r] = gate [f] | up [f]. grid (ceil(f / 256), rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_swiglu(out: *mut f32, x: *const f32, f: u32) {
    let r = bid_y();
    let i = bid_x() * 256 + tid_x();
    if i < f {
        let g = r16(*x.add((r * 2 * f + i) as usize));
        let u = r16(*x.add((r * 2 * f + f + i) as usize));
        *out.add((r * f + i) as usize) = r16(math::silu(g) * u);
    }
}

/// y[r][c] = sum_k x[r][k] w[c][k] (w bf16 [n][k], x f32 rounded to bf16), rows <= 16 a grid row. A warp a column.
/// grid (ceil(n / 8), ceil(rows / 16)), block 256; k % 256 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_gemv_bf16(y: *mut f32, ldy: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w: *const u16, n: u32) {
    let c = bid_x() * 8 + warp_id();
    if c >= n {
        return;
    }
    let l = lane();
    let r0 = bid_y() * 16;
    let nr = (rows - r0).min(16);
    let wr = w.add(c as usize * k as usize);
    let mut acc = [0.0f32; 16];
    let mut kk = l * 8;
    while kk < k {
        let wv = bf16::unpack8(ldg_nc_v4(wr.add(kk as usize) as *const u32));
        unroll!(j in 16 => {
            if (j as u32) < nr {
                let xr = x.add(((r0 + j as u32) * ldx + kk) as usize);
                let mut s = 0.0f32;
                unroll!(e in 8 => { s += r16(*xr.add(e)) * wv[e]; });
                acc[j] += s;
            }
        });
        kk += 256;
    }
    unroll!(j in 16 => {
        let s = warp::sum(acc[j]);
        if l == 0 && (j as u32) < nr {
            *y.add(((r0 + j as u32) * ldy + c) as usize) = s;
        }
    });
}

/// muse_df_gemv_bf16 on bf16 tensor cores, K split over the grid: part[z][r][c] = sum over split z's k of bf16(x[r][k])
/// w[c][k] (w bf16 [n][k]); muse_gemv416_red adds the partials. The split's x is staged once a CTA as bf16 pairs
/// (row stride span + 4 words: conflict-free B loads), the weights a warp by cp.async in double-buffered k64 steps.
/// m <= 32 rows; n % 16 == 0, k % 64 == 0. grid (ceil(n / 128), ksplit), block 256, dynamic smem
/// m * (32 * steps + 4) * 4 bytes, steps = the longest split in k64 steps.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_gemvb(part: *mut f32, x: *const f32, ldx: u32, m: u32, k: u32, w: *const u16,
    n: u32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let s0 = z * kst / ksplit;
    let s1 = (z + 1) * kst / ksplit;
    let span = (s1 - s0) * 32;
    let xst = span + 4;
    let xs = smem::dyn_base::<u8>().addr();
    let mut i = tid_x();
    while i < m * span {
        let row = i / span;
        let c = i - row * span;
        let p = x.add(row as usize * ldx as usize + (s0 * 64 + 2 * c) as usize);
        let v = bf16::pack2(*p, *p.add(1));
        unsafe { core::arch::asm!("st.shared.u32 [{a}], {v};", a = in(reg32) xs + (row * xst + c) * 4, v = in(reg32) v, options(nostack)) };
        i += 256;
    }
    sync_threads();
    if t * 16 >= n {
        return;
    }
    let sm = static_shared!(mdgb_sm, u8, 8 * 4096).addr() + warp_id() * 4096;
    let kb = 2 * k as usize;
    let wrow = (w as *const u8).add((t * 16) as usize * kb);
    let issue = |st: u32, buf: u32| {
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            unsafe {
                cp_async_16(sm + buf * 2048 + row * 128 + ((cc ^ (row & 7)) << 4),
                    wrow.add(row as usize * kb + (st * 128 + cc * 16) as usize));
            }
        });
        cp_async_commit();
    };
    // ldmatrix x4: lanes 0-7 rows 0-7 and 8-15 rows 8-15 of the k16 block's first 8 columns, 16-31 the same of the last 8
    let lrow = l & 15;
    let lhalf = l >> 4;
    let nt = m.div_ceil(8);
    let mut bo = [0u32; 4];
    let mut bv = [false; 4];
    unroll!(c in 4 => {
        let row = 8 * c as u32 + g;
        bv[c] = row < m;
        bo[c] = xs + (if row < m { row } else { 0 } * xst + t4) * 4;
    });
    let mut d = [[0.0f32; 4]; 4];
    if s0 < s1 {
        issue(s0, 0);
    }
    let mut st = s0;
    while st < s1 {
        let buf = (st - s0) & 1;
        if st + 1 < s1 {
            issue(st + 1, buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_warp();
        unroll!(u in 4 => {
            let a = ldmatrix_x4(sm + buf * 2048 + lrow * 128 + (((2 * u as u32 + lhalf) ^ (lrow & 7)) << 4));
            let o = ((st - s0) * 32 + 8 * u as u32) * 4;
            unroll!(c in 4 => {
                if (c as u32) < nt {
                    let b = if bv[c] {
                        let (b0, b1): (u32, u32);
                        unsafe {
                            core::arch::asm!("ld.shared.u32 {v}, [{a}];", v = out(reg32) b0, a = in(reg32) bo[c] + o, options(readonly, nostack));
                            core::arch::asm!("ld.shared.u32 {v}, [{a}];", v = out(reg32) b1, a = in(reg32) bo[c] + o + 16, options(readonly, nostack));
                        }
                        [b0, b1]
                    } else {
                        [0, 0]
                    };
                    mma_bf16_16816(&mut d[c], a, b);
                }
            });
        });
        sync_warp();
        st += 1;
    }
    let ra = (t * 16 + g) as usize;
    let pz = part.add((z * m) as usize * n as usize);
    unroll!(c in 4 => {
        let tb = 8 * c as u32 + 2 * t4;
        if tb < m {
            *pz.add(tb as usize * n as usize + ra) = d[c][0];
            *pz.add(tb as usize * n as usize + ra + 8) = d[c][2];
        }
        if tb + 1 < m {
            *pz.add((tb + 1) as usize * n as usize + ra) = d[c][1];
            *pz.add((tb + 1) as usize * n as usize + ra + 8) = d[c][3];
        }
    });
}

/// dst[r][c] = f32(src[r][c]) (bf16 rows), c < cols. grid (rows, ceil(cols / 256)), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_cap(dst: *mut f32, ldd: u32, src: *const u16, lds: u32, cols: u32) {
    let r = bid_x();
    let c = bid_y() * 256 + tid_x();
    if c < cols {
        *dst.add((r * ldd + c) as usize) = bf16::to_f32(*src.add((r * lds + c) as usize));
    }
}

/// Top-16 of each logits row (largest first, lowest index on ties). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_top16(vals: *mut f32, idx: *mut u32, logits: *const f32, vocab: u32, ld: u32) {
    let sv: Shared<f32> = static_shared!(mdt_v, f32, 256 * 16 * 4);
    let si: Shared<u32> = static_shared!(mdt_i, u32, 256 * 16 * 4);
    let r = bid_x();
    let t = tid_x();
    let row = logits.add(r as usize * ld as usize);
    let mut bv = [f32::NEG_INFINITY; 16];
    let mut bi = [u32::MAX; 16];
    let mut i = t;
    while i < vocab {
        let v = *row.add(i as usize);
        if v > bv[15] {
            let mut k = 15usize;
            while k > 0 && v > bv[k - 1] {
                bv[k] = bv[k - 1];
                bi[k] = bi[k - 1];
                k -= 1;
            }
            bv[k] = v;
            bi[k] = i;
        }
        i += 256;
    }
    unroll!(k in 16 => {
        sv.set(t * 16 + k as u32, bv[k]);
        si.set(t * 16 + k as u32, bi[k]);
    });
    sync_threads();
    if t < 32 {
        let mut round = 0;
        while round < TOPK {
            let mut mv = f32::NEG_INFINITY;
            let mut mi = u32::MAX;
            let mut ms = u32::MAX;
            let mut s = t;
            while s < 256 * 16 {
                let v = sv.at(s);
                let ix = si.at(s);
                if v > mv || (v == mv && ix < mi) {
                    mv = v;
                    mi = ix;
                    ms = s;
                }
                s += 32;
            }
            let mut off = 16;
            while off > 0 {
                let ov = warp::shfl_xor(mv, off);
                let oi = warp::shfl_xor_u32(mi, off);
                let os = warp::shfl_xor_u32(ms, off);
                if ov > mv || (ov == mv && oi < mi) {
                    mv = ov;
                    mi = oi;
                    ms = os;
                }
                off >>= 1;
            }
            if t == 0 {
                *vals.add((r * TOPK + round) as usize) = mv;
                *idx.add((r * TOPK + round) as usize) = mi;
                if ms != u32::MAX {
                    sv.set(ms, f32::NEG_INFINITY);
                    si.set(ms, u32::MAX);
                }
            }
            sync_warp();
            round += 1;
        }
    }
}

/// A rank's top-16 of its vocabulary rows (vals / idx [m][16], idx + base) as pk [m][64] f32 for one summed exchange:
/// values at [0..32), indices (exact in f32 below 2^24) at [32..64), 16 a rank; the other rank's places 0.
/// grid ceil(m / 4), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_toppk(pk: *mut f32, vals: *const f32, idx: *const u32, m: u32, base: u32, rank: u32) {
    let i = bid_x() * 256 + tid_x();
    if i >= m * 64 {
        return;
    }
    let (r, c) = (i / 64, i % 64);
    let (h, k) = (c & 31, (c & 15) + r * TOPK);
    let v = if h / 16 != rank {
        0.0
    } else if c < 32 {
        *vals.add(k as usize)
    } else {
        (*idx.add(k as usize)).wrapping_add(base) as f32
    };
    *pk.add(i as usize) = v;
}

/// The top-16 of both ranks' sorted lists in pk (muse_df_toppk, summed): muse_df_top16's order (largest first, the
/// lower index, so rank 0's, on ties). grid ceil(m / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_topmg(vals: *mut f32, idx: *mut u32, pk: *const f32, m: u32, vocab: u32) {
    let r = bid_x() * 256 + tid_x();
    if r >= m {
        return;
    }
    let p = pk.add(r as usize * 64);
    let (mut a, mut b) = (0u32, 16u32);
    let mut k = 0;
    while k < TOPK {
        let (va, vb) = (*p.add(a as usize), *p.add(b as usize));
        let s = if va >= vb { a } else { b };
        if va >= vb { a += 1 } else { b += 1 }
        let ix = *p.add(32 + s as usize) as u32;
        *vals.add((r * TOPK + k) as usize) = if va >= vb { va } else { vb };
        *idx.add((r * TOPK + k) as usize) = if ix < vocab { ix } else { vocab - 1 };
        k += 1;
    }
}

/// The candidate selector's greedy walk over one block: for e = 0..steps[it], score[c] = unary[row][c] +
/// sum_r A[pred][r] g[row][r] B[cand[row][c]][r], row = off[it] + e, pred = the anchor (e = 0) or the pick of e - 1;
/// the pick is the highest score (lowest c on ties). grid = items, block = 512 (warp c = candidate c).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_df_select(out: *mut u32, cand: *const u32, unary: *const f32, g: *const f32,
    a: *const u16, b: *const u16, anchors: *const u32, steps: *const u32, off: *const u32) {
    let sc: Shared<f32> = static_shared!(mds_sc, f32, 16 * 4);
    let sp: Shared<u32> = static_shared!(mds_p, u32, 4);
    let it = bid_x();
    let c = warp_id();
    let l = lane();
    if tid_x() == 0 {
        sp.set(0, *anchors.add(it as usize));
    }
    sync_threads();
    let mut e = 0u32;
    let st = *steps.add(it as usize);
    let o = *off.add(it as usize);
    while e < st {
        let row = o + e;
        let pred = sp.at(0) as usize;
        let tok = *cand.add((row * TOPK + c) as usize) as usize;
        let gr = g.add((row * RANK) as usize);
        let mut d = 0.0f32;
        unroll!(k in 8 => {
            let rr = l + 32 * k as u32;
            d += bf16::to_f32(*a.add(pred * RANK as usize + rr as usize)) * *gr.add(rr as usize)
                * bf16::to_f32(*b.add(tok * RANK as usize + rr as usize));
        });
        let d = warp::sum(d);
        if l == 0 {
            sc.set(c, *unary.add((row * TOPK + c) as usize) + d);
        }
        sync_threads();
        if tid_x() == 0 {
            let mut best = 0u32;
            let mut bv = sc.at(0);
            let mut k = 1;
            while k < TOPK {
                if sc.at(k) > bv {
                    bv = sc.at(k);
                    best = k;
                }
                k += 1;
            }
            let t = *cand.add((row * TOPK + best) as usize);
            *out.add(row as usize) = t;
            sp.set(0, t);
        }
        sync_threads();
        e += 1;
    }
}
