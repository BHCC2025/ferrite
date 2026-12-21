//! Muse Glimmer 1.5 text-model attention kernels (one layer, after the q / k / v / gate projections), sm_120a.
//!
//! 32 query heads, 2 KV heads (GQA 16), head dim 128. Per row: weightless per-head RMSNorm on q and k, q * 3.87, NEOX
//! RoPE (theta 5e5, bf16 ops as HF) on sliding layers; k / v go to the bf16 cache; then causal flash attention
//! (sliding: keys pos - 2048 < j <= pos; global: j <= pos), f32 softmax, output rounded to bf16 and multiplied by
//! bf16(sigmoid(gate)).
//!
//! Cache of one layer: `[slot][k | v][kv head][cap][128]` bf16; position p lives at index p (global) or p % cap
//! (sliding ring, cap a multiple of 64). Attention CTAs take 4 tokens x the 16 query heads of one KV head (64 rows,
//! one token a warp) against 64-key tiles; the probabilities go into the P.V product as a bf16 hi + lo pair, so the
//! product is as accurate as f32 probabilities.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc)]

extern crate kcommon;

use core::arch::asm;
use kcommon::mma::*;
use kcommon::smem::{dyn_base, Shared};
use kcommon::*;

const HD: u32 = 128;
const NQ: u32 = 32;
const NKV: u32 = 2;
const GRP: u32 = NQ / NKV; // 16
const WIN: u32 = 2048;
const BM: u32 = 64; // 4 tokens x 16 heads
const BKV: u32 = 64;
const RS: u32 = HD * 2 + 16; // 272-byte padded smem rows
pub const ATTN_SMEM: u32 = BM * RS + 2 * 2 * BKV * RS; // 87040
const DIRECT: u32 = u32::MAX;

#[inline(always)]
fn cache_index(slot: u32, kv: u32, head: u32, cap: u32, phys: u32) -> usize {
    ((((slot * 2 + kv) * NKV + head) * cap) as usize + phys as usize) * HD as usize
}

/// NVFP4 cache (global layers, `MUSEA_GLOBAL_KV=nvfp4`): per position and head 64 bytes of e2m1 pairs (low nibble =
/// even dim) at `fp4_index`, and 8 e4m3 block scales (one a 16 dims, unit global scale) at `scale_base + 8 * row`.
#[inline(always)]
fn fp4_row(slot: u32, kv: u32, head: u32, cap: u32, phys: u32) -> usize {
    (((slot * 2 + kv) * NKV + head) * cap) as usize + phys as usize
}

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

/// f32 -> f16 bits (RNE).
#[inline(always)]
fn f16_bits(x: f32) -> u16 {
    let h: u16;
    unsafe { asm!("cvt.rn.f16.f32 {h}, {x};", h = out(reg16) h, x = in(reg32) x, options(pure, nomem, nostack)) }
    h
}

/// f32 rounded through f16 and back.
#[inline(always)]
fn f16_round(x: f32) -> f32 {
    let r: f32;
    unsafe {
        asm!("{{\n\t.reg .b16 h;\n\tcvt.rn.f16.f32 h, {x};\n\tcvt.f32.f16 {r}, h;\n\t}}", r = out(reg32) r, x = in(reg32) x,
            options(pure, nomem, nostack))
    }
    r
}

/// Two f32 -> f16x2 (`lo` = element 0).
#[inline(always)]
fn f16_pack2(lo: f32, hi: f32) -> u32 {
    let r: u32;
    unsafe { asm!("cvt.rn.f16x2.f32 {r}, {hi}, {lo};", r = out(reg32) r, hi = in(reg32) hi, lo = in(reg32) lo, options(pure, nomem, nostack)) }
    r
}

/// One e2m1x2 byte (low nibble = element 0) times an e4m3 scale -> f16x2, exact.
#[inline(always)]
fn e2m1x2_scaled(byte: u32, scale16x2: u32) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{\n\t.reg .b8 b;\n\t.reg .b32 h;\n\tcvt.u8.u32 b, {v};\n\tcvt.rn.f16x2.e2m1x2 h, b;\n\tmul.rn.f16x2 {r}, h, {s};\n\t}}",
            r = out(reg32) r, v = in(reg32) byte, s = in(reg32) scale16x2, options(pure, nomem, nostack))
    }
    r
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

/// Exact e4m3 -> f32 (bit form).
#[inline(always)]
fn e4m3_to_f32(b: u32) -> f32 {
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

/// e2m1 nibble -> f32: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (bit 3 = sign).
#[inline(always)]
fn e2m1(n: u32) -> f32 {
    let e = (n >> 1) & 3;
    let m = n & 1;
    let v = if e == 0 { if m != 0 { 0.5 } else { 0.0 } } else { f32::from_bits(((e + 126) << 23) | (m << 22)) };
    if n & 8 != 0 { -v } else { v }
}

/// NVFP4 quantization of one 128-dim row held 4 a lane (d = lane + 32 j), as flashinfer's nvfp4_kv_quant with
/// global scale 1: per 16 dims sf = e4m3(amax * rcp(6)), q = e2m1(x * rcp(sf)) (rcp.approx.ftz, RNE, saturating).
#[inline(always)]
unsafe fn store_fp4(x: &[f32; 4], data: *mut u8, scale: *mut u8, l: u32) {
    let r6 = rcp_approx(6.0);
    kcommon::unroll!(j in 4 => {
        let mut a = x[j].abs();
        a = a.max(warp::shfl_xor(a, 1));
        a = a.max(warp::shfl_xor(a, 2));
        a = a.max(warp::shfl_xor(a, 4));
        a = a.max(warp::shfl_xor(a, 8));
        let sb = to_e4m3(a * r6);
        let sf = e4m3_to_f32(sb);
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

/// rcp.approx.ftz of every e4m3 code (out[0..256], f32 bits) and of 6 (out[256]): lets the CPU oracle quantize the
/// same way. grid = 1, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musea_rcp_table(out: *mut u32) {
    let i = tid_x();
    *out.add(i as usize) = rcp_approx(e4m3_to_f32(i)).to_bits();
    if i == 0 {
        *out.add(256) = rcp_approx(6.0).to_bits();
    }
}

/// Per-head weightless RMSNorm over the 4 values a lane holds (d = lane + 32 j): x * (mean(x^2) + 1e-5)^-0.5,
/// f32, rounded to bf16.
#[inline(always)]
fn head_norm(x: &mut [f32; 4]) {
    let mut ss = 0.0f32;
    kcommon::unroll!(j in 4 => { ss += x[j] * x[j]; });
    let ss = warp::sum(ss);
    let r = math::rcp(math::sqrt(ss * (1.0 / HD as f32) + 1e-5));
    kcommon::unroll!(j in 4 => { x[j] = bf16::round(x[j] * r); });
}

/// NEOX RoPE as HF does it in bf16: out = bf16(bf16(x * cos) + bf16(rotate_half(x) * sin)); the lane holds
/// d = lane, lane + 32 (first half) and lane + 64, lane + 96 (their partners).
#[inline(always)]
fn rope(x: &mut [f32; 4], cs: *const u16, l: u32) {
    let c0 = unsafe { bf16::to_f32(*cs.add(l as usize)) };
    let c1 = unsafe { bf16::to_f32(*cs.add((l + 32) as usize)) };
    let s0 = unsafe { bf16::to_f32(*cs.add((64 + l) as usize)) };
    let s1 = unsafe { bf16::to_f32(*cs.add((64 + l + 32) as usize)) };
    let y0 = bf16::round(bf16::round(x[0] * c0) + bf16::round(-x[2] * s0));
    let y1 = bf16::round(bf16::round(x[1] * c1) + bf16::round(-x[3] * s1));
    let y2 = bf16::round(bf16::round(x[2] * c0) + bf16::round(x[0] * s0));
    let y3 = bf16::round(bf16::round(x[3] * c1) + bf16::round(x[1] * s1));
    *x = [y0, y1, y2, y3];
}

/// Row prep: q -> qs ([rows][32][128], normed, * 3.87, RoPE), k (normed, RoPE) and v -> the cache.
/// `rows[r] = (slot, pos)`; `cs[pos][128]` = bf16 cos (64) | sin (64). grid = rows, block = 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musea_pre(qs: *mut u16, kvc: *mut u16, q: *const u16, k: *const u16, v: *const u16,
    ldq: u32, ldk: u32, ldv: u32, rows: *const [u32; 2], cs: *const u16, use_rope: u32, cap: u32, ring: u32,
    qscale: f32, f4: u32, n_slots: u32) {
    let r = bid_x();
    let w = warp_id();
    let l = lane();
    let rw = *rows.add(r as usize);
    let (slot, pos) = (rw[0], rw[1]);
    let phys = if ring != 0 { pos % cap } else { pos };
    let csr = cs.add(pos as usize * HD as usize);
    let mut u = w;
    while u < NQ + 2 * NKV {
        let (src, dst): (*const u16, *mut u16) = if u < NQ {
            (q.add(r as usize * ldq as usize + (u * HD) as usize), qs.add(((r * NQ + u) * HD) as usize))
        } else if u < NQ + NKV {
            let h = u - NQ;
            (k.add(r as usize * ldk as usize + (h * HD) as usize), kvc.add(cache_index(slot, 0, h, cap, phys)))
        } else {
            let h = u - NQ - NKV;
            (v.add(r as usize * ldv as usize + (h * HD) as usize), kvc.add(cache_index(slot, 1, h, cap, phys)))
        };
        let mut x = [0.0f32; 4];
        kcommon::unroll!(j in 4 => { x[j] = bf16::to_f32(*src.add((l + 32 * j as u32) as usize)); });
        if u < NQ + NKV {
            head_norm(&mut x);
            if u < NQ {
                kcommon::unroll!(j in 4 => { x[j] = bf16::round(x[j] * qscale); });
            }
            if use_rope != 0 {
                rope(&mut x, csr, l);
            }
        }
        if f4 != 0 && u < NQ {
            // the NVFP4 global layers attend in f16 (exact for these bf16 values)
            kcommon::unroll!(j in 4 => { *dst.add((l + 32 * j as u32) as usize) = f16_bits(x[j]); });
        } else if f4 != 0 && u >= NQ {
            let (kv, h) = if u < NQ + NKV { (0, u - NQ) } else { (1, u - NQ - NKV) };
            let row = fp4_row(slot, kv, h, cap, phys);
            let base = kvc as *mut u8;
            let sbase = base.add((n_slots * 2 * NKV * cap) as usize * 64);
            store_fp4(&x, base.add(row * 64), sbase.add(row * 8), l);
        } else {
            kcommon::unroll!(j in 4 => { *dst.add((l + 32 * j as u32) as usize) = bf16::from_f32(x[j]); });
        }
        u += 4;
    }
}

#[inline(always)]
unsafe fn load_rows128(dst: Shared<u8>, src: *const u16, valid: u32) {
    // 64 contiguous rows x 16 chunks of 16 bytes over 128 threads
    let mut i = tid_x();
    while i < 64 * 16 {
        let r = i >> 4;
        let c = i & 15;
        let d = dst.byte_add(r * RS + c * 16).addr();
        if r < valid {
            cp_async_16(d, src.add((r * HD + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, src as *const u8, 0);
        }
        i += 128;
    }
}

#[inline(always)]
fn sigmoid_bf16(g: f32) -> f32 {
    bf16::round(1.0 / (1.0 + math::exp(-g)))
}

/// Attention for one work item and KV head (bid_y). `items[i]` = (slot, qp0, row0, ntok, kv_begin, kv_end, part, 0):
/// tokens qp0 .. qp0 + ntok (rows row0 ..) against keys [kv_begin, kv_end) (kv_begin a multiple of 64). part ==
/// u32::MAX: write out = bf16(bf16(o / l) * bf16(sigmoid(gate))); else the unnormalized o, the running max and sum go to
/// part_o / part_ml at (part * 2 + head) for musea_combine. grid = (items, 2), block = 128, smem = ATTN_SMEM.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musea_attn(out: *mut u16, part_o: *mut f32, part_ml: *mut f32, qs: *const u16,
    kvc: *const u16, gate: *const u16, ldg: u32, ldo: u32, items: *const [u32; 8], cap: u32, ring: u32, sliding: u32,
    scale_log2: f32) {
    attn_impl::<false>(out, part_o, part_ml, qs, kvc, gate, ldg, ldo, items, cap, ring, sliding, scale_log2, 0)
}

/// musea_attn on an NVFP4 cache (global layers): the packed tiles are staged with cp.async (double-buffered) and
/// dequantized exactly (e2m1 x e4m3 is exact in bf16) into the bf16 tile. smem = ATTN_SMEM_F4.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musea_attn_f4(out: *mut u16, part_o: *mut f32, part_ml: *mut f32, qs: *const u16,
    kvc: *const u16, gate: *const u16, ldg: u32, ldo: u32, items: *const [u32; 8], cap: u32, ring: u32, sliding: u32,
    scale_log2: f32, n_slots: u32) {
    attn_impl::<true>(out, part_o, part_ml, qs, kvc, gate, ldg, ldo, items, cap, ring, sliding, scale_log2, n_slots)
}

const RAW: u32 = 2 * (64 * 64 + 64 * 8); // packed K | V tile: data then scales, 9216 bytes
pub const ATTN_SMEM_F4: u32 = BM * RS + 2 * BKV * RS + 2 * RAW; // 70656

#[inline(always)]
unsafe fn load_raw(dst: Shared<u8>, data: *const u8, scales: *const u8, k_row: usize, v_row: usize) {
    // K data 256 chunks, V data 256, K scales 32, V scales 32
    let mut i = tid_x();
    while i < 576 {
        let (d, src) = if i < 256 {
            (dst.byte_add(i * 16), data.add(k_row * 64 + i as usize * 16))
        } else if i < 512 {
            (dst.byte_add(4096 + (i - 256) * 16), data.add(v_row * 64 + (i - 256) as usize * 16))
        } else if i < 544 {
            (dst.byte_add(8192 + (i - 512) * 16), scales.add(k_row * 8 + (i - 512) as usize * 16))
        } else {
            (dst.byte_add(8704 + (i - 544) * 16), scales.add(v_row * 8 + (i - 544) as usize * 16))
        };
        cp_async_16(d.addr(), src);
        i += 128;
    }
}

/// raw (K data, V data, K scales, V scales) -> the f16 K and V tiles (64 rows x 128, RS stride); e2m1 x e4m3 is
/// exact in f16.
#[inline(always)]
unsafe fn dequant_raw(raw: Shared<u8>, sk: Shared<u8>, sv: Shared<u8>) {
    let i = tid_x();
    let r = i >> 1;
    let h = i & 1;
    kcommon::unroll!(kvsel in 2 => {
        let dat = raw.byte_add(kvsel as u32 * 4096 + r * 64 + h * 32);
        let sc = raw.byte_add(8192 + kvsel as u32 * 512 + r * 8 + h * 4);
        let dst = if kvsel == 0 { sk } else { sv };
        let sw = sc.cast::<u32>().ld();
        kcommon::unroll!(b in 4 => {
            let s2 = e4m3_f16x2((sw >> (8 * b as u32)) & 0xff);
            kcommon::unroll!(q in 2 => {
                let w = dat.byte_add((b * 8 + q * 4) as u32).cast::<u32>().ld();
                kcommon::unroll!(e in 4 => {
                    let v = e2m1x2_scaled((w >> (8 * e)) & 0xff, s2);
                    dst.byte_add(r * RS + (h * 64 + b as u32 * 16 + q as u32 * 8 + e as u32 * 2) * 2).cast::<u32>().st(v);
                });
            });
        });
    });
}

#[inline(always)]
fn mma<const F16: bool>(d: &mut [f32; 4], a: [u32; 4], b: [u32; 2]) {
    if F16 { mma_f16_16816(d, a, b) } else { mma_bf16_16816(d, a, b) }
}

#[inline(always)]
unsafe fn attn_impl<const F4: bool>(out: *mut u16, part_o: *mut f32, part_ml: *mut f32, qs: *const u16,
    kvc: *const u16, gate: *const u16, ldg: u32, ldo: u32, items: *const [u32; 8], cap: u32, ring: u32, sliding: u32,
    scale_log2: f32, n_slots: u32) {
    let smem: Shared<u8> = dyn_base();
    let sq = smem;
    let skv = smem.byte_add(BM * RS);
    let sraw = smem.byte_add(BM * RS + 2 * BKV * RS);
    let it = *items.add(bid_x() as usize);
    let (slot, qp0, row0, ntok, kvb, kve, part) = (it[0], it[1], it[2], it[3], it[4], it[5], it[6]);
    let hk = bid_y();
    let w = warp_id();
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    // Q: row m = token m / 16, head hk * 16 + m % 16; [rows][32][128] so the 16 heads of a token are contiguous
    {
        let qb = qs.add(((row0 * NQ + hk * GRP) * HD) as usize);
        let mut i = tid_x();
        while i < 64 * 16 {
            let r = i >> 4;
            let c = i & 15;
            let d = sq.byte_add(r * RS + c * 16).addr();
            if r / GRP < ntok {
                cp_async_16(d, qb.add((((r / GRP) * NQ + r % GRP) * HD + c * 8) as usize) as *const u8);
            } else {
                cp_async_16_zfill(d, qb as *const u8, 0);
            }
            i += 128;
        }
    }
    cp_async_commit();
    let kbase = kvc.add(cache_index(slot, 0, hk, cap, 0));
    let vbase = kvc.add(cache_index(slot, 1, hk, cap, 0));
    let f4data = kvc as *const u8;
    let f4scales = f4data.add((n_slots * 2 * NKV * cap) as usize * 64);
    let ntiles = if kve > kvb { (kve - kvb).div_ceil(BKV) } else { 0 };
    let load_kv = |t: u32, buf: u32| {
        let k0 = kvb + t * BKV;
        let valid = if kve - k0 < BKV { kve - k0 } else { BKV };
        let phys = if ring != 0 { k0 % cap } else { k0 };
        if F4 {
            load_raw(sraw.byte_add(buf * RAW), f4data, f4scales, fp4_row(slot, 0, hk, cap, phys), fp4_row(slot, 1, hk, cap, phys));
        } else {
            let st = skv.byte_add(buf * 2 * BKV * RS);
            load_rows128(st, kbase.add((phys * HD) as usize), valid);
            load_rows128(st.byte_add(BKV * RS), vbase.add((phys * HD) as usize), valid);
        }
    };
    if ntiles > 0 {
        load_kv(0, 0);
    }
    cp_async_commit();

    let qpos = qp0 + if w < ntok { w } else { 0 };
    let mut o = [[0.0f32; 4]; 16];
    let mut m0 = f32::NEG_INFINITY;
    let mut m1 = f32::NEG_INFINITY;
    let mut l0 = 0.0f32;
    let mut l1 = 0.0f32;
    let mut t = 0;
    while t < ntiles {
        if t + 1 < ntiles {
            load_kv(t + 1, (t + 1) & 1);
        }
        cp_async_commit();
        cp_async_wait::<1>();
        sync_threads();
        let st = if F4 { skv } else { skv.byte_add((t & 1) * 2 * BKV * RS) };
        let sk = st;
        let sv = st.byte_add(BKV * RS);
        if F4 {
            dequant_raw(sraw.byte_add((t & 1) * RAW), sk, sv);
            sync_threads();
        }
        let k0 = kvb + t * BKV;
        // S = Q K^T: 16 rows (one token, 16 heads) x 64 keys
        let mut s = [[0.0f32; 4]; 8];
        kcommon::unroll!(ks in 8 => {
            let a = ldmatrix_x4(sq.byte_add((w * 16 + (l & 15)) * RS + (ks as u32 * 2 + (l >> 4)) * 16).addr());
            kcommon::unroll!(p in 4 => {
                let r = (2 * p as u32 + (l >> 4)) * 8 + (l & 7);
                let b = ldmatrix_x4(sk.byte_add(r * RS + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
                mma::<F4>(&mut s[2 * p], a, [b[0], b[1]]);
                mma::<F4>(&mut s[2 * p + 1], a, [b[2], b[3]]);
            });
        });
        let mut mx0 = m0;
        let mut mx1 = m1;
        kcommon::unroll!(nt in 8 => {
            let key = k0 + nt as u32 * 8 + 2 * t4;
            let v0 = key <= qpos && (sliding == 0 || key + WIN > qpos);
            let v1 = key + 1 <= qpos && (sliding == 0 || key + 1 + WIN > qpos);
            s[nt][0] = if v0 { s[nt][0] * scale_log2 } else { f32::NEG_INFINITY };
            s[nt][1] = if v1 { s[nt][1] * scale_log2 } else { f32::NEG_INFINITY };
            s[nt][2] = if v0 { s[nt][2] * scale_log2 } else { f32::NEG_INFINITY };
            s[nt][3] = if v1 { s[nt][3] * scale_log2 } else { f32::NEG_INFINITY };
            mx0 = mx0.max(s[nt][0]).max(s[nt][1]);
            mx1 = mx1.max(s[nt][2]).max(s[nt][3]);
        });
        mx0 = mx0.max(warp::shfl_xor(mx0, 1));
        mx0 = mx0.max(warp::shfl_xor(mx0, 2));
        mx1 = mx1.max(warp::shfl_xor(mx1, 1));
        mx1 = mx1.max(warp::shfl_xor(mx1, 2));
        // a row with no visible key yet keeps max -inf: subtract 0 instead (its exponentials are all 0)
        let b0 = if mx0 == f32::NEG_INFINITY { 0.0 } else { mx0 };
        let b1 = if mx1 == f32::NEG_INFINITY { 0.0 } else { mx1 };
        let c0 = math::exp2(m0 - b0);
        let c1 = math::exp2(m1 - b1);
        m0 = mx0;
        m1 = mx1;
        let mut ps0 = 0.0;
        let mut ps1 = 0.0;
        let mut ph = [[0u32; 4]; 4];
        let mut pl = [[0u32; 4]; 4];
        kcommon::unroll!(nt in 8 => {
            let e0 = math::exp2(s[nt][0] - b0);
            let e1 = math::exp2(s[nt][1] - b0);
            let e2 = math::exp2(s[nt][2] - b1);
            let e3 = math::exp2(s[nt][3] - b1);
            ps0 += e0 + e1;
            ps1 += e2 + e3;
            if F4 {
                let (h0, h1, h2, h3) = (f16_round(e0), f16_round(e1), f16_round(e2), f16_round(e3));
                ph[nt / 2][(nt % 2) * 2] = f16_pack2(h0, h1);
                ph[nt / 2][(nt % 2) * 2 + 1] = f16_pack2(h2, h3);
                pl[nt / 2][(nt % 2) * 2] = f16_pack2(e0 - h0, e1 - h1);
                pl[nt / 2][(nt % 2) * 2 + 1] = f16_pack2(e2 - h2, e3 - h3);
            } else {
                let (h0, h1, h2, h3) = (bf16::round(e0), bf16::round(e1), bf16::round(e2), bf16::round(e3));
                ph[nt / 2][(nt % 2) * 2] = bf16::pack2(h0, h1);
                ph[nt / 2][(nt % 2) * 2 + 1] = bf16::pack2(h2, h3);
                pl[nt / 2][(nt % 2) * 2] = bf16::pack2(e0 - h0, e1 - h1);
                pl[nt / 2][(nt % 2) * 2 + 1] = bf16::pack2(e2 - h2, e3 - h3);
            }
        });
        l0 = l0 * c0 + ps0;
        l1 = l1 * c1 + ps1;
        kcommon::unroll!(dt in 16 => {
            o[dt][0] *= c0;
            o[dt][1] *= c0;
            o[dt][2] *= c1;
            o[dt][3] *= c1;
        });
        kcommon::unroll!(kk in 4 => {
            kcommon::unroll!(dp in 8 => {
                let key = kk as u32 * 16 + (l & 7) + ((l >> 3) & 1) * 8;
                let chunk = dp as u32 * 2 + (l >> 4);
                let b = ldmatrix_x4_trans(sv.byte_add(key * RS + chunk * 16).addr());
                mma::<F4>(&mut o[2 * dp], ph[kk], [b[0], b[1]]);
                mma::<F4>(&mut o[2 * dp + 1], ph[kk], [b[2], b[3]]);
                mma::<F4>(&mut o[2 * dp], pl[kk], [b[0], b[1]]);
                mma::<F4>(&mut o[2 * dp + 1], pl[kk], [b[2], b[3]]);
            });
        });
        sync_threads();
        t += 1;
    }
    cp_async_wait_all();
    l0 += warp::shfl_xor(l0, 1);
    l0 += warp::shfl_xor(l0, 2);
    l1 += warp::shfl_xor(l1, 1);
    l1 += warp::shfl_xor(l1, 2);
    if w >= ntok {
        return;
    }
    let ra = w * 16 + g; // head g of the group
    let rb = ra + 8; // head g + 8
    if part == DIRECT {
        let inv0 = 1.0 / l0;
        let inv1 = 1.0 / l1;
        let row = (row0 + w) as usize;
        let ha = hk * GRP + g;
        let hb = ha + 8;
        kcommon::unroll!(dt in 16 => {
            let d = dt as u32 * 8 + 2 * t4;
            let ia = row * ldg as usize + (ha * HD + d) as usize;
            let ib = row * ldg as usize + (hb * HD + d) as usize;
            let (ga0, ga1) = bf16::unpack2(*(gate.add(ia) as *const u32));
            let (gb0, gb1) = bf16::unpack2(*(gate.add(ib) as *const u32));
            let oa = row * ldo as usize + (ha * HD + d) as usize;
            let ob = row * ldo as usize + (hb * HD + d) as usize;
            *(out.add(oa) as *mut u32) = bf16::pack2(bf16::round(o[dt][0] * inv0) * sigmoid_bf16(ga0),
                bf16::round(o[dt][1] * inv0) * sigmoid_bf16(ga1));
            *(out.add(ob) as *mut u32) = bf16::pack2(bf16::round(o[dt][2] * inv1) * sigmoid_bf16(gb0),
                bf16::round(o[dt][3] * inv1) * sigmoid_bf16(gb1));
        });
    } else {
        let pi = (part * NKV + hk) as usize;
        let po = part_o.add(pi * (BM * HD) as usize);
        if ntiles > 0 {
        kcommon::unroll!(dt in 16 => {
            let d = (dt as u32 * 8 + 2 * t4) as usize;
            *po.add(ra as usize * HD as usize + d) = o[dt][0];
            *po.add(ra as usize * HD as usize + d + 1) = o[dt][1];
            *po.add(rb as usize * HD as usize + d) = o[dt][2];
            *po.add(rb as usize * HD as usize + d + 1) = o[dt][3];
        });
        }
        if t4 == 0 {
            let pm = part_ml.add(pi * 2 * BM as usize);
            *pm.add(ra as usize) = m0;
            *pm.add(rb as usize) = m1;
            *pm.add((BM + ra) as usize) = l0;
            *pm.add((BM + rb) as usize) = l1;
        }
    }
}

/// Merge the split-key parts of a 4-token block: `comb[i]` = (row0, ntok, part0, nparts); then the gate as in
/// musea_attn. grid = (blocks, 2), block = 256 (thread: row i / 4, 32 dims).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musea_combine(out: *mut u16, part_o: *const f32, part_ml: *const f32,
    gate: *const u16, ldg: u32, ldo: u32, comb: *const [u32; 4]) {
    let c = *comb.add(bid_x() as usize);
    let (row0, ntok, part0, np) = (c[0], c[1], c[2], c[3]);
    let hk = bid_y();
    let i = tid_x();
    let r = i >> 2;
    let tok = r / GRP;
    if tok >= ntok {
        return;
    }
    let d0 = (i & 3) * 32;
    let mut mm = f32::NEG_INFINITY;
    let mut p = 0;
    while p < np {
        let pm = part_ml.add(((part0 + p) * NKV + hk) as usize * 2 * BM as usize);
        mm = mm.max(*pm.add(r as usize));
        p += 1;
    }
    let base = if mm == f32::NEG_INFINITY { 0.0 } else { mm };
    let mut acc = [0.0f32; 32];
    let mut ll = 0.0f32;
    p = 0;
    while p < np {
        let pi = ((part0 + p) * NKV + hk) as usize;
        let pm = part_ml.add(pi * 2 * BM as usize);
        let pmx = *pm.add(r as usize);
        if pmx != f32::NEG_INFINITY {
            // an empty part (fixed plan, keys exhausted) wrote m = -inf and no o
            let wgt = math::exp2(pmx - base);
            ll += *pm.add((BM + r) as usize) * wgt;
            let po = part_o.add(pi * (BM * HD) as usize + (r * HD + d0) as usize);
            kcommon::unroll!(j in 32 => { acc[j] += *po.add(j) * wgt; });
        }
        p += 1;
    }
    let inv = 1.0 / ll;
    let row = (row0 + tok) as usize;
    let h = hk * GRP + r % GRP;
    kcommon::unroll!(j in 16 => {
        let d = d0 + 2 * j as u32;
        let (g0, g1) = bf16::unpack2(*(gate.add(row * ldg as usize + (h * HD + d) as usize) as *const u32));
        *(out.add(row * ldo as usize + (h * HD + d) as usize) as *mut u32) =
            bf16::pack2(bf16::round(acc[2 * j] * inv) * sigmoid_bf16(g0), bf16::round(acc[2 * j + 1] * inv) * sigmoid_bf16(g1));
    });
}
