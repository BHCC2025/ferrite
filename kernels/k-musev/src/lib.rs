//! Muse Glimmer 1.5 vision encoder kernels (perception encoder ViT-G/14 + adapter + projection), sm_120a.
//!
//! GEMM: C[M][N] = A[M][K] (bf16, row-major) . W[N][K]^T on bf16 tensor cores (mma.sync m16n8k16, f32 accumulate).
//! W is bf16, MXFP8 (e4m3 + one ue8m0 scale a 32 k) or NVFP4 (e2m1 + one e4m3 scale a 16 k, one f32 global scale
//! `alpha`). Quantized W tiles are dequantized exactly into a bf16 shared tile before the mma (an e4m3 value times a
//! power of two, and an e2m1 value times an e4m3 scale, are both exact in bf16), so the products are those of the
//! dequantized weights; the NVFP4 global scale multiplies the f32 accumulator.
//! Attention: non-causal flash attention, head dim 96, over segments (the 32 x 32 patch windows or the whole image).
//! The residual stream is f32; LayerNorm / RMSNorm statistics are f32.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc)]

extern crate kcommon;

use core::arch::asm;
use kcommon::mma::*;
use kcommon::smem::{dyn_base, Shared};
use kcommon::*;

// ---- conversions -------------------------------------------------------------------------------

/// Two e4m3 (low byte = element 0) -> two f32, exact (via f16).
#[inline(always)]
fn e4m3x2(v: u32) -> (f32, f32) {
    let (a, b): (f32, f32);
    unsafe {
        asm!("{{\n\t.reg .b32 h2;\n\t.reg .b16 hl, hh, src;\n\tcvt.u16.u32 src, {v};\n\t\
              cvt.rn.f16x2.e4m3x2 h2, src;\n\tmov.b32 {{hl, hh}}, h2;\n\tcvt.f32.f16 {a}, hl;\n\tcvt.f32.f16 {b}, hh;\n\t}}",
            v = in(reg32) v, a = out(reg32) a, b = out(reg32) b, options(pure, nomem, nostack));
    }
    (a, b)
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

/// GELU, erf form (torch `F.gelu`). erf by Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7 on erf).
#[inline(always)]
fn gelu(x: f32) -> f32 {
    let z = x.abs() * core::f32::consts::FRAC_1_SQRT_2;
    let t = math::rcp(1.0 + 0.327_591_1 * z);
    let mut p = 1.061_405_429f32;
    p = math::fma(p, t, -1.453_152_027);
    p = math::fma(p, t, 1.421_413_741);
    p = math::fma(p, t, -0.284_496_736);
    p = math::fma(p, t, 0.254_829_592);
    p *= t;
    let erf = 1.0 - p * math::exp(-z * z);
    let phi = if x >= 0.0 { 0.5 * (1.0 + erf) } else { 0.5 * (1.0 - erf) };
    x * phi
}

// ---- GEMM --------------------------------------------------------------------------------------

const BM: u32 = 128;
const BN: u32 = 128;
const BK: u32 = 32;
const STAGES: u32 = 3;
const ATILE: u32 = BM * BK * 2; // 8 KB bf16 tile
const RAW_BF16: u32 = ATILE;
const RAW_FP8: u32 = BN * BK + BN; // 4096 codes + 128 ue8m0 scales
const RAW_FP4: u32 = BN * BK / 2 + BN * 2; // 2048 codes + 256 e4m3 scales

pub const FMT_BF16: u32 = 0;
pub const FMT_FP8: u32 = 1;
pub const FMT_FP4: u32 = 2;

/// Epilogue modes: value = acc * alpha + bias[n] (bias may be null), then
pub const EP_BF16: u32 = 0; // C bf16 = value
pub const EP_GELU: u32 = 1; // C bf16 = gelu(value)
pub const EP_RESID: u32 = 2; // C f32 += value
pub const EP_F32: u32 = 3; // C f32 = value

const fn raw_bytes(fmt: u32) -> u32 {
    if fmt == FMT_BF16 { RAW_BF16 } else if fmt == FMT_FP8 { RAW_FP8 } else { RAW_FP4 }
}
const fn stage_bytes(fmt: u32) -> u32 {
    ATILE + raw_bytes(fmt)
}
/// Dynamic shared memory of a GEMM launch for weight format `fmt`.
pub const fn gemm_smem(fmt: u32) -> u32 {
    STAGES * stage_bytes(fmt) + if fmt == FMT_BF16 { 0 } else { ATILE }
}

/// Byte offset of 16-byte chunk `c` (0..4) of row `r` inside a [rows][32] bf16 tile, swizzled.
#[inline(always)]
fn swz(r: u32, c: u32) -> u32 {
    r * 64 + ((c ^ ((r >> 1) & 3)) << 4)
}

#[inline(always)]
unsafe fn load_a(dst: Shared<u8>, src: *const u16, ld: u32, row0: u32, rows: u32, k0: u32) {
    let t = tid_x();
    let mut i = t;
    while i < 512 {
        let r = i >> 2;
        let c = i & 3;
        let gr = row0 + r;
        let d = dst.byte_add(swz(r, c)).addr();
        if gr < rows {
            cp_async_16(d, src.add(gr as usize * ld as usize + (k0 + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, src as *const u8, 0);
        }
        i += 256;
    }
}

/// Raw weight tile of k-tile `kt` into `dst`. Scales are host-relaid k-tile major: fp8 `[K/32][N]` (ue8m0),
/// fp4 `[K/32][N][2]` (e4m3), so a block's scales of one k-tile are contiguous.
#[inline(always)]
unsafe fn load_w<const FMT: u32>(dst: Shared<u8>, w: *const u8, ws: *const u8, n: u32, k: u32, n0: u32, kt: u32) {
    let t = tid_x();
    if FMT == FMT_BF16 {
        load_a(dst, w as *const u16, k, n0, n, kt * BK);
    } else if FMT == FMT_FP8 {
        let r = t >> 1;
        let c = t & 1;
        let gr = n0 + r;
        let d = dst.byte_add(r * 32 + c * 16).addr();
        if gr < n {
            cp_async_16(d, w.add(gr as usize * k as usize + (kt * BK + c * 16) as usize));
        } else {
            cp_async_16_zfill(d, w, 0);
        }
        if t < 8 {
            cp_async_16(dst.byte_add(BN * BK + t * 16).addr(), ws.add(kt as usize * n as usize + (n0 + t * 16) as usize));
        }
    } else {
        if t < 128 {
            let gr = n0 + t;
            let d = dst.byte_add(t * 16).addr();
            if gr < n {
                cp_async_16(d, w.add(gr as usize * (k / 2) as usize + (kt * 16) as usize));
            } else {
                cp_async_16_zfill(d, w, 0);
            }
        } else if t < 144 {
            let j = t - 128;
            cp_async_16(dst.byte_add(BN * BK / 2 + j * 16).addr(),
                ws.add(kt as usize * 2 * n as usize + (n0 * 2 + j * 16) as usize));
        }
    }
}

#[inline(always)]
fn smem_byte(base: Shared<u8>, off: u32) -> u32 {
    let w: u32 = base.byte_add(off & !3).cast::<u32>().ld();
    (w >> ((off & 3) * 8)) & 0xff
}

/// Dequantize the raw tile `raw` into the bf16 swizzled tile `wb`. One thread: row t/2, 16 k values.
#[inline(always)]
unsafe fn convert_w<const FMT: u32>(raw: Shared<u8>, wb: Shared<u8>) {
    let t = tid_x();
    let r = t >> 1;
    let c = t & 1;
    let mut o = [0u32; 8];
    if FMT == FMT_FP8 {
        let v: [u32; 4] = raw.byte_add(r * 32 + c * 16).cast::<[u32; 4]>().ld();
        let s = smem_byte(raw, BN * BK + r);
        let sc = f32::from_bits(s << 23);
        kcommon::unroll!(i in 4 => {
            let (a0, a1) = e4m3x2(v[i] & 0xffff);
            let (a2, a3) = e4m3x2(v[i] >> 16);
            o[2 * i] = bf16::pack2(a0 * sc, a1 * sc);
            o[2 * i + 1] = bf16::pack2(a2 * sc, a3 * sc);
        });
    } else {
        let v: [u32; 2] = raw.byte_add(r * 16 + c * 8).cast::<[u32; 2]>().ld();
        let sc = e4m3_to_f32(smem_byte(raw, BN * BK / 2 + r * 2 + c));
        kcommon::unroll!(i in 2 => {
            kcommon::unroll!(j in 4 => {
                let b = (v[i] >> (8 * j as u32)) & 0xff;
                o[4 * i + j] = bf16::pack2(e2m1(b & 15) * sc, e2m1(b >> 4) * sc);
            });
        });
    }
    wb.byte_add(swz(r, 2 * c)).cast::<[u32; 4]>().st([o[0], o[1], o[2], o[3]]);
    wb.byte_add(swz(r, 2 * c + 1)).cast::<[u32; 4]>().st([o[4], o[5], o[6], o[7]]);
}

#[inline(always)]
unsafe fn gemm<const FMT: u32>(c: *mut u8, a: *const u16, w: *const u8, ws: *const u8, bias: *const u16, m: u32, n: u32,
    k: u32, lda: u32, ldc: u32, alpha: f32, mode: u32) {
    let smem: Shared<u8> = dyn_base();
    let sb = stage_bytes(FMT);
    let wbuf = smem.byte_add(STAGES * sb);
    let m0 = bid_x() * BM;
    let n0 = bid_y() * BN;
    let wid = warp_id();
    let l = lane();
    let wm = wid >> 2;
    let wn = wid & 3;
    let ktiles = k / BK;
    let mut acc = [[[0.0f32; 4]; 4]; 4];

    let mut s = 0;
    while s < STAGES - 1 {
        if s < ktiles {
            let st = smem.byte_add(s * sb);
            load_a(st, a, lda, m0, m, s * BK);
            load_w::<FMT>(st.byte_add(ATILE), w, ws, n, k, n0, s);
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
            let st = smem.byte_add((pf % STAGES) * sb);
            load_a(st, a, lda, m0, m, pf * BK);
            load_w::<FMT>(st.byte_add(ATILE), w, ws, n, k, n0, pf);
        }
        cp_async_commit();
        let sa = smem.byte_add((kt % STAGES) * sb);
        let sw = if FMT == FMT_BF16 {
            sa.byte_add(ATILE)
        } else {
            convert_w::<FMT>(sa.byte_add(ATILE), wbuf);
            sync_threads();
            wbuf
        };
        kcommon::unroll!(ks in 2 => {
            let kc2 = ks as u32 * 2;
            let mut af = [[0u32; 4]; 4];
            kcommon::unroll!(mt in 4 => {
                let r = wm * 64 + mt as u32 * 16 + (l & 15);
                af[mt] = ldmatrix_x4(sa.byte_add(swz(r, kc2 + (l >> 4))).addr());
            });
            let mut bfr = [[0u32; 2]; 4];
            kcommon::unroll!(p in 2 => {
                let r = wn * 32 + (2 * p as u32 + (l >> 4)) * 8 + (l & 7);
                let v = ldmatrix_x4(sw.byte_add(swz(r, kc2 + ((l >> 3) & 1))).addr());
                bfr[2 * p] = [v[0], v[1]];
                bfr[2 * p + 1] = [v[2], v[3]];
            });
            kcommon::unroll!(mt in 4 => {
                kcommon::unroll!(nt in 4 => {
                    mma_bf16_16816(&mut acc[mt][nt], af[mt], bfr[nt]);
                });
            });
        });
        kt += 1;
    }
    cp_async_wait_all();

    let g = l >> 2;
    let t4 = l & 3;
    kcommon::unroll!(mt in 4 => {
        kcommon::unroll!(half in 2 => {
            let row = m0 + wm * 64 + mt as u32 * 16 + g + half as u32 * 8;
            if row < m {
                kcommon::unroll!(nt in 4 => {
                    let col = n0 + wn * 32 + nt as u32 * 8 + 2 * t4;
                    if col < n {
                        let mut x0 = acc[mt][nt][half * 2] * alpha;
                        let mut x1 = acc[mt][nt][half * 2 + 1] * alpha;
                        if !bias.is_null() {
                            let b = *(bias.add(col as usize) as *const u32);
                            x0 += bf16::lo(b);
                            x1 += bf16::hi(b);
                        }
                        let off = row as usize * ldc as usize + col as usize;
                        if mode == EP_BF16 {
                            *((c as *mut u16).add(off) as *mut u32) = bf16::pack2(x0, x1);
                        } else if mode == EP_GELU {
                            *((c as *mut u16).add(off) as *mut u32) = bf16::pack2(gelu(x0), gelu(x1));
                        } else if mode == EP_RESID {
                            let p = (c as *mut f32).add(off) as *mut [f32; 2];
                            let o = *p;
                            *p = [o[0] + x0, o[1] + x1];
                        } else {
                            *((c as *mut f32).add(off) as *mut [f32; 2]) = [x0, x1];
                        }
                    }
                });
            }
        });
    });
}

/// grid = (ceil(M/128), N/128), block = 256, smem = gemm_smem(FMT_BF16). K % 32 == 0, N % 128 == 0 (for the
/// quantized forms), rows 16-byte aligned. `ws` unused.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_gemm_bf16(c: *mut u8, a: *const u16, w: *const u8, ws: *const u8, bias: *const u16,
    m: u32, n: u32, k: u32, lda: u32, ldc: u32, alpha: f32, mode: u32) {
    gemm::<FMT_BF16>(c, a, w, ws, bias, m, n, k, lda, ldc, alpha, mode)
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_gemm_fp8(c: *mut u8, a: *const u16, w: *const u8, ws: *const u8, bias: *const u16,
    m: u32, n: u32, k: u32, lda: u32, ldc: u32, alpha: f32, mode: u32) {
    gemm::<FMT_FP8>(c, a, w, ws, bias, m, n, k, lda, ldc, alpha, mode)
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_gemm_fp4(c: *mut u8, a: *const u16, w: *const u8, ws: *const u8, bias: *const u16,
    m: u32, n: u32, k: u32, lda: u32, ldc: u32, alpha: f32, mode: u32) {
    gemm::<FMT_FP4>(c, a, w, ws, bias, m, n, k, lda, ldc, alpha, mode)
}

// ---- attention ---------------------------------------------------------------------------------

const HD: u32 = 96;
const NH: u32 = 16;
const DM: u32 = HD * NH; // 1536
const BQ: u32 = 64;
const BKV: u32 = 64;
const RS: u32 = HD * 2 + 16; // 208-byte padded rows: ldmatrix rows land in distinct bank groups
pub const FLASH_SMEM: u32 = BQ * RS + 2 * 2 * BKV * RS; // 66560

#[inline(always)]
unsafe fn load_rows96(dst: Shared<u8>, src: *const u16, ld: usize, valid: u32) {
    // 64 rows x 12 chunks = 768 chunks over 128 threads
    let mut i = tid_x();
    while i < 64 * 12 {
        let r = i / 12;
        let c = i - r * 12;
        let d = dst.byte_add(r * RS + c * 16).addr();
        if r < valid {
            cp_async_16(d, src.add(r as usize * ld + (c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, src as *const u8, 0);
        }
        i += 128;
    }
}

/// grid = (n_tiles, 16), block = 128, smem = FLASH_SMEM.
/// `tiles[i] = (segment start row, segment length, query offset in the segment, 0)`; rows of the segment are
/// rows of `qkv` ([rows][3 * 1536]: q | k | v, head-major, RoPE applied); `out` [rows][1536].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_flash(out: *mut u16, qkv: *const u16, tiles: *const [u32; 4], scale_log2: f32) {
    let smem: Shared<u8> = dyn_base();
    let sq = smem;
    let skv = smem.byte_add(BQ * RS);
    let tl = *tiles.add(bid_x() as usize);
    let (s0, slen, qoff) = (tl[0], tl[1], tl[2]);
    let h = bid_y();
    let w = warp_id();
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let ld = (3 * DM) as usize;
    let q_rows = if slen - qoff < BQ { slen - qoff } else { BQ };
    let qbase = qkv.add((s0 + qoff) as usize * ld + (h * HD) as usize);
    load_rows96(sq, qbase, ld, q_rows);
    cp_async_commit();
    let kbase = qkv.add(s0 as usize * ld + (DM + h * HD) as usize);
    let vbase = qkv.add(s0 as usize * ld + (2 * DM + h * HD) as usize);
    let ntiles = slen.div_ceil(BKV);
    let load_kv = |t: u32, buf: u32| {
        let k0 = t * BKV;
        let valid = if slen - k0 < BKV { slen - k0 } else { BKV };
        let st = skv.byte_add(buf * 2 * BKV * RS);
        load_rows96(st, kbase.add(k0 as usize * ld), ld, valid);
        load_rows96(st.byte_add(BKV * RS), vbase.add(k0 as usize * ld), ld, valid);
    };
    load_kv(0, 0);
    cp_async_commit();

    let mut o = [[0.0f32; 4]; 12];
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
        let st = skv.byte_add((t & 1) * 2 * BKV * RS);
        let sk = st;
        let sv = st.byte_add(BKV * RS);
        let k0 = t * BKV;
        // S = Q K^T: 16 x 64
        let mut s = [[0.0f32; 4]; 8];
        kcommon::unroll!(ks in 6 => {
            let a = ldmatrix_x4(sq.byte_add((w * 16 + (l & 15)) * RS + (ks as u32 * 2 + (l >> 4)) * 16).addr());
            kcommon::unroll!(p in 4 => {
                let r = (2 * p as u32 + (l >> 4)) * 8 + (l & 7);
                let b = ldmatrix_x4(sk.byte_add(r * RS + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
                mma_bf16_16816(&mut s[2 * p], a, [b[0], b[1]]);
                mma_bf16_16816(&mut s[2 * p + 1], a, [b[2], b[3]]);
            });
        });
        let mut mx0 = m0;
        let mut mx1 = m1;
        kcommon::unroll!(nt in 8 => {
            let key = k0 + nt as u32 * 8 + 2 * t4;
            let v0 = key < slen;
            let v1 = key + 1 < slen;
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
        let c0 = math::exp2(m0 - mx0);
        let c1 = math::exp2(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        let mut ps0 = 0.0;
        let mut ps1 = 0.0;
        let mut pa = [[0u32; 4]; 4];
        kcommon::unroll!(nt in 8 => {
            let e0 = math::exp2(s[nt][0] - mx0);
            let e1 = math::exp2(s[nt][1] - mx0);
            let e2 = math::exp2(s[nt][2] - mx1);
            let e3 = math::exp2(s[nt][3] - mx1);
            let (b0, b1, b2, b3) = (bf16::round(e0), bf16::round(e1), bf16::round(e2), bf16::round(e3));
            ps0 += b0 + b1;
            ps1 += b2 + b3;
            pa[nt / 2][(nt % 2) * 2] = bf16::pack2(b0, b1);
            pa[nt / 2][(nt % 2) * 2 + 1] = bf16::pack2(b2, b3);
        });
        l0 = l0 * c0 + ps0;
        l1 = l1 * c1 + ps1;
        kcommon::unroll!(dt in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] => {
            o[dt][0] *= c0;
            o[dt][1] *= c0;
            o[dt][2] *= c1;
            o[dt][3] *= c1;
        });
        kcommon::unroll!(kk in 4 => {
            let a = pa[kk];
            kcommon::unroll!(dp in 6 => {
                let key = kk as u32 * 16 + (l & 7) + ((l >> 3) & 1) * 8;
                let chunk = dp as u32 * 2 + (l >> 4);
                let b = ldmatrix_x4_trans(sv.byte_add(key * RS + chunk * 16).addr());
                mma_bf16_16816(&mut o[2 * dp], a, [b[0], b[1]]);
                mma_bf16_16816(&mut o[2 * dp + 1], a, [b[2], b[3]]);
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
    let inv0 = 1.0 / l0;
    let inv1 = 1.0 / l1;
    let ra = w * 16 + g;
    let rb = ra + 8;
    kcommon::unroll!(dt in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] => {
        let d = dt as u32 * 8 + 2 * t4;
        if ra < q_rows {
            let row = (s0 + qoff + ra) as usize;
            *(out.add(row * DM as usize + (h * HD + d) as usize) as *mut u32) = bf16::pack2(o[dt][0] * inv0, o[dt][1] * inv0);
        }
        if rb < q_rows {
            let row = (s0 + qoff + rb) as usize;
            *(out.add(row * DM as usize + (h * HD + d) as usize) as *mut u32) = bf16::pack2(o[dt][2] * inv1, o[dt][3] * inv1);
        }
    });
}

// ---- elementwise / norms -----------------------------------------------------------------------

/// LayerNorm of a 1536-wide row held 6 per thread (block 256): returns the normalized values (before w, b).
#[inline(always)]
fn ln_stats(x: &[f32; 6], scratch: Shared<f32>) -> (f32, f32) {
    let mut s = 0.0;
    kcommon::unroll!(i in 6 => { s += x[i]; });
    let mean = warp::block_sum(s, scratch) * (1.0 / DM as f32);
    let mut v = 0.0;
    kcommon::unroll!(i in 6 => { let d = x[i] - mean; v += d * d; });
    let var = warp::block_sum(v, scratch) * (1.0 / DM as f32);
    (mean, math::rsqrt(var + 1e-5))
}

/// Residual f32 [rows][1536] -> LayerNorm (w, b bf16) -> bf16 [rows][1536]. grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_ln(y: *mut u16, x: *const f32, w: *const u16, b: *const u16) {
    let scratch: Shared<f32> = dyn_base();
    let row = bid_x() as usize;
    let t = tid_x();
    let mut v = [0.0f32; 6];
    kcommon::unroll!(i in 6 => { v[i] = *x.add(row * DM as usize + (t + i as u32 * 256) as usize); });
    let (mean, rs) = ln_stats(&v, scratch);
    kcommon::unroll!(i in 6 => {
        let c = (t + i as u32 * 256) as usize;
        let o = (v[i] - mean) * rs * bf16::to_f32(*w.add(c)) + bf16::to_f32(*b.add(c));
        *y.add(row * DM as usize + c) = bf16::from_f32(o);
    });
}

/// Row i (window order) of the residual = LayerNorm_pre(patch_embed[src] + pos(src)), src = order[i] (a patch of
/// temporal group src / ng; groups share the grid). pos = sum_j pw[j][q] * table[pidx[j][q]], q = src % ng (bilinear
/// taps, j = 0..4; arrays [4][ng]). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_pos_ln(res: *mut f32, pe: *const f32, table: *const u16, pidx: *const u32,
    pw: *const f32, order: *const u32, ng: u32, w: *const u16, b: *const u16) {
    let scratch: Shared<f32> = dyn_base();
    let i = bid_x();
    let src = *order.add(i as usize) as usize;
    let q = src % ng as usize;
    let t = tid_x();
    let nn = ng as usize;
    let mut v = [0.0f32; 6];
    let idx = [*pidx.add(q), *pidx.add(nn + q), *pidx.add(2 * nn + q), *pidx.add(3 * nn + q)];
    let wt = [*pw.add(q), *pw.add(nn + q), *pw.add(2 * nn + q), *pw.add(3 * nn + q)];
    kcommon::unroll!(e in 6 => {
        let c = (t + e as u32 * 256) as usize;
        let mut p = 0.0f32;
        kcommon::unroll!(j in 4 => { p += wt[j] * bf16::to_f32(*table.add(idx[j] as usize * DM as usize + c)); });
        v[e] = *pe.add(src * DM as usize + c) + p;
    });
    let (mean, rs) = ln_stats(&v, scratch);
    kcommon::unroll!(e in 6 => {
        let c = (t + e as u32 * 256) as usize;
        *res.add(i as usize * DM as usize + c) = (v[e] - mean) * rs * bf16::to_f32(*w.add(c)) + bf16::to_f32(*b.add(c));
    });
}

/// RoPE (neox halves over the whole head) on q and k of `qkv` [rows][4608], in place, f32 math, bf16 store.
/// Row i is patch order[i] of a gw-wide grid: pos_w = col + 1 (dims 0..24 of each half), pos_h = row + 1 (24..48).
/// cs: [positions][24][2] (cos, sin of position * inv_freq[j]). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_rope(qkv: *mut u16, order: *const u32, gw: u32, ng: u32, cs: *const [f32; 2]) {
    let i = bid_x() as usize;
    let src = *order.add(i) % ng;
    let prow = src / gw + 1;
    let pcol = src % gw + 1;
    let t = tid_x();
    let base = qkv.add(i * (3 * DM) as usize);
    // 2 (q, k) x 16 heads x 48 pairs = 1536 pairs, 6 a thread
    kcommon::unroll!(e in 6 => {
        let p = t + e as u32 * 256;
        let which = p / 768; // 0 = q, 1 = k
        let r = p - which * 768;
        let h = r / 48;
        let j = r - h * 48;
        let (pos, f) = if j < 24 { (pcol, j) } else { (prow, j - 24) };
        let c = *cs.add((pos * 24 + f) as usize);
        let o = (which * DM + h * HD + j) as usize;
        let x1 = bf16::to_f32(*base.add(o));
        let x2 = bf16::to_f32(*base.add(o + 48));
        *base.add(o) = bf16::from_f32(x1 * c[0] - x2 * c[1]);
        *base.add(o + 48) = bf16::from_f32(x2 * c[0] + x1 * c[1]);
    });
}

/// After the last layer, per temporal group (ng patches, gw wide): LayerNorm_post of every patch (res[inv[patch]]),
/// for video the mean of `pool` x `pool` patch blocks (video_compression_ratio = pool^2), then the 2 x 2 pixel shuffle:
/// token (R, C) of a group = cells (2R, 2C), (2R, 2C+1), (2R+1, 2C), (2R+1, 2C+1) (q = 0..4) of the pooled grid;
/// out[t][d * 4 + q] bf16. grid = n_tokens, block = 256, smem = 4 * 1536 * 4 + 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_post(out: *mut u16, res: *const f32, inv: *const u32, gw: u32, ng: u32, pool: u32,
    w: *const u16, b: *const u16) {
    let sm: Shared<f32> = dyn_base();
    let scratch = sm.add(4 * DM);
    let tk = bid_x();
    let mw = gw / (2 * pool);
    let tpg = (ng / gw / (2 * pool)) * mw;
    let g = tk / tpg;
    let l = tk % tpg;
    let r = 2 * (l / mw);
    let c = 2 * (l % mw);
    let t = tid_x();
    let inv_n = 1.0 / (pool * pool) as f32;
    kcommon::unroll!(q in 4 => {
        let mut acc = [0.0f32; 6];
        let mut ab = 0;
        while ab < pool * pool {
            let pr = (r + q as u32 / 2) * pool + ab / pool;
            let pc = (c + q as u32 % 2) * pool + ab % pool;
            let p = g * ng + pr * gw + pc;
            let row = *inv.add(p as usize) as usize;
            let mut v = [0.0f32; 6];
            kcommon::unroll!(e in 6 => { v[e] = *res.add(row * DM as usize + (t + e as u32 * 256) as usize); });
            let (mean, rs) = ln_stats(&v, scratch);
            kcommon::unroll!(e in 6 => {
                let d = (t + e as u32 * 256) as usize;
                acc[e] += (v[e] - mean) * rs * bf16::to_f32(*w.add(d)) + bf16::to_f32(*b.add(d));
            });
            ab += 1;
        }
        kcommon::unroll!(e in 6 => {
            let d = t + e as u32 * 256;
            sm.add(d * 4 + q as u32).st(if pool == 1 { acc[e] } else { acc[e] * inv_n });
        });
    });
    sync_threads();
    // 6144 values, 24 a thread, written as bf16 pairs
    let ob = out.add(tk as usize * (4 * DM) as usize);
    let mut j = t;
    while j < 2 * DM {
        let x0 = sm.add(2 * j).ld();
        let x1 = sm.add(2 * j + 1).ld();
        *(ob.add(2 * j as usize) as *mut u32) = bf16::pack2(x0, x1);
        j += 256;
    }
}

/// Weightless RMSNorm (eps) of f32 rows [rows][n] -> bf16 rows (stride ldo). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_rms(out: *mut u16, x: *const f32, n: u32, ldo: u32, eps: f32) {
    let scratch: Shared<f32> = dyn_base();
    let row = bid_x() as usize;
    let xr = x.add(row * n as usize);
    let t = tid_x();
    let mut s = 0.0f32;
    let mut j = t;
    while j < n {
        let v = *xr.add(j as usize);
        s += v * v;
        j += 256;
    }
    let ms = warp::block_sum(s, scratch) / n as f32;
    let r = 1.0 / math::sqrt(ms + eps);
    let mut j = t;
    while j < n {
        *out.add(row * ldo as usize + j as usize) = bf16::from_f32(*xr.add(j as usize) * r);
        j += 256;
    }
}

/// Patchify + normalize: frames u8 RGB [h][w][3] -> A [patches][2368] bf16: element e = tt*588 + ch*196 + py*14 + px
/// of patch p (temporal group g = p / ng, position (pr, pc) in the group's gh x gw grid) reads frame bytes at
/// img + g * gstride + tt * tstride (an image: both strides 0, the image repeated over the temporal patch; a video:
/// frames 2g and 2g + 1). Value v = (u8 - 127.5) / 127.5, split exactly as hi = bf16(v) at column e and lo = bf16(v - hi)
/// at column 1184 + e (columns 1176..1184 and 2360..2368 are zero). grid = (patches), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn musev_patchify(a: *mut u16, img: *const u8, w: u32, gw: u32, ng: u32, gstride: u64,
    tstride: u64) {
    let p = bid_x();
    let g = p / ng;
    let q = p % ng;
    let pr = q / gw;
    let pc = q % gw;
    let img = img.add(g as usize * gstride as usize);
    let row = a.add(p as usize * 2368);
    let mut e = tid_x();
    while e < 1184 {
        let (hi, lo) = if e < 1176 {
            let tt = e / 588;
            let r = e % 588;
            let ch = r / 196;
            let qq = r % 196;
            let py = qq / 14;
            let px = qq % 14;
            let y = pr * 14 + py;
            let x = pc * 14 + px;
            let u = *img.add(tt as usize * tstride as usize + ((y * w + x) * 3 + ch) as usize) as f32;
            let v = (u - 127.5) / 127.5;
            let hi = bf16::from_f32(v);
            (hi, bf16::from_f32(v - bf16::to_f32(hi)))
        } else {
            (0u16, 0u16)
        };
        *row.add(e as usize) = hi;
        *row.add(1184 + e as usize) = lo;
        e += 256;
    }
}
