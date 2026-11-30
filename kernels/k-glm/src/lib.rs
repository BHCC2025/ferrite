//! k-glm: GLM-5.3 (glm_moe_dsa) model kernels for decode / verify rows (one PTX module, `k_glm`; host crate
//! crates/fe-glm). The routed experts are k-glmt's.
//!
//! Arithmetic follows the transformers reference with bf16 activations: FP8 weights are used as
//! `bf16(e4m3 * weight_scale_inv[n / 128][k / 128])`, dense products accumulate in f32 and round to bf16 once, norms
//! and RoPE round where the reference's bf16 tensors do. Attention is MLA in absorbed form in f32: per head
//! `q' = W_k^T q_nope` (512), score = (q' . c + q_rot . k_rot) * scale over the selected latent rows,
//! `o = sum p c` (512), `v = W_v o` (256).
//!
//! Every row of a launch is computed on its own with a fixed summation order: a row's bits do not depend on how many
//! rows the launch has or on the other rows (contract K2). `glm_gemm8` uses the mma shape and k order of k-core's
//! bf16 GEMM, so a later prompt-chunk path (dequantise, then the big-tile GEMM) gives the same bits (K5).
//!
//! Shapes are GLM-5.3's: 64 heads of 192 + 64 query dims, latent 512 + 64, value 256, indexer 32 heads of 128.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc, clippy::needless_range_loop, clippy::too_many_arguments)]

extern crate kcommon;

pub mod gv;
pub mod k2;
pub mod kr;
pub mod pf;

use core::arch::asm;
use kcommon::math::{exp_det, fma};
use kcommon::mma::*;
use kcommon::smem::{dyn_base, Shared, SmemIo};
use kcommon::*;

/// Heads, query dims without / with rotation, latent width, value width (per head), key selection size.
const NH: usize = 64;
const NOPE: usize = 192;
const ROPE: usize = 64;
const QK: usize = NOPE + ROPE;
const LAT: usize = 512;
const LATW: usize = LAT + ROPE;
const VD: usize = 256;
const TOPK: usize = 2048;
const IH: usize = 32;
const ID: usize = 128;

/// One expert on the card (k-glmt's `Desc`): `base` 0 = not on this card.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    pub base: u64,
    pub bits: u32,
    pub group: u32,
}

#[inline(always)]
fn bf(h: u16) -> f32 {
    bf16::to_f32(h)
}
#[inline(always)]
fn tb(f: f32) -> u16 {
    bf16::from_f32(f)
}
#[inline(always)]
fn rb(f: f32) -> f32 {
    bf16::round(f)
}
#[inline(always)]
fn sqrt_rn(x: f32) -> f32 {
    let r: f32;
    unsafe { asm!("sqrt.rn.f32 {r}, {x};", r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack)) }
    r
}
/// A multiply and an add that the assembler may not fuse.
#[inline(always)]
fn mul_rn(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe { asm!("mul.rn.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)) }
    r
}
#[inline(always)]
fn add_rn(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe { asm!("add.rn.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)) }
    r
}
/// Exact e4m3 -> f32.
#[inline(always)]
fn e4m3_to_f32(b: u32) -> f32 {
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}
/// 4 e4m3 bytes of `w` (element 0 in the low byte) -> 4 exact f32.
#[inline(always)]
fn cvt_e4m3x4(w: u32) -> [f32; 4] {
    let (a0, a1, a2, a3): (f32, f32, f32, f32);
    unsafe {
        asm!("{{\n\t.reg .b16 p, q, l, u;\n\t.reg .b32 h0, h1;\n\t\
              mov.b32 {{p, q}}, {w};\n\t\
              cvt.rn.f16x2.e4m3x2 h0, p;\n\tcvt.rn.f16x2.e4m3x2 h1, q;\n\t\
              mov.b32 {{l, u}}, h0;\n\tcvt.f32.f16 {a0}, l;\n\tcvt.f32.f16 {a1}, u;\n\t\
              mov.b32 {{l, u}}, h1;\n\tcvt.f32.f16 {a2}, l;\n\tcvt.f32.f16 {a3}, u;\n\t}}",
            w = in(reg32) w, a0 = out(reg32) a0, a1 = out(reg32) a1, a2 = out(reg32) a2, a3 = out(reg32) a3,
            options(pure, nomem, nostack));
    }
    [a0, a1, a2, a3]
}
/// 8 f32 from two 128-bit loads.
#[inline(always)]
unsafe fn ld8f(p: *const f32) -> [f32; 8] {
    let a = ldg_nc_v4(p as *const u32);
    let b = ldg_nc_v4((p as *const u32).add(4));
    [f32::from_bits(a[0]), f32::from_bits(a[1]), f32::from_bits(a[2]), f32::from_bits(a[3]), f32::from_bits(b[0]),
        f32::from_bits(b[1]), f32::from_bits(b[2]), f32::from_bits(b[3])]
}
/// The reference's interleaved RoPE of one pair in bf16 steps: (x1 cos - x2 sin, x2 cos + x1 sin).
#[inline(always)]
fn rope_pair(x1: f32, x2: f32, c: f32, s: f32) -> (f32, f32) {
    (rb(rb(x1 * c) - rb(x2 * s)), rb(rb(x2 * c) + rb(x1 * s)))
}
#[inline(always)]
fn warp_sum_u32(mut v: u32) -> u32 {
    v += warp::shfl_xor_u32(v, 16);
    v += warp::shfl_xor_u32(v, 8);
    v += warp::shfl_xor_u32(v, 4);
    v += warp::shfl_xor_u32(v, 2);
    v += warp::shfl_xor_u32(v, 1);
    v
}
/// Block-wide integer sum (`scratch` >= 32 u32); all threads must call it. Two barriers.
#[inline(always)]
fn block_sum_u32(v: u32, scratch: Shared<u32>) -> u32 {
    let w = warp_sum_u32(v);
    let l = lane();
    if l == 0 {
        scratch.add(warp_id()).st(w);
    }
    sync_threads();
    let mut t = if l < nwarps() { scratch.add(l).ld() } else { 0 };
    t = warp_sum_u32(t);
    sync_threads();
    t
}

// ---- FP8 dense, small M ---------------------------------------------------------------------------------------------------
// C = A . W^T, W = E4M3 [n][k] with one f32 scale per 128 x 128 block (`scale` [ceil(n / 128)][k / 128]). The effective
// weight bf16(q * scale) is formed in shared memory and fed to mma.m16n8k16 in the k order of k-inkm `ink_gemm_s8` /
// k-core `fe_gemm_bf16`: every element has the bits of "dequantise to bf16, then bf16 GEMM".
const BN: u32 = 32;
const BK: u32 = 64;
const ST: u32 = 4;
const PITCH: u32 = 144;
const RAWP: u32 = 80;
const RAW_STAGE: u32 = BN * RAWP;
const BF_TILE: u32 = BN * PITCH;
/// Dynamic shared memory of `glm_gemm8` (16 rows a block) and `glm_gemm8m` (64 rows a block).
pub const GEMM8_SMEM: u32 = ST * (RAW_STAGE + 16 * PITCH) + 2 * BF_TILE;
pub const GEMM8M_SMEM: u32 = ST * (RAW_STAGE + 64 * PITCH) + 2 * BF_TILE;

#[inline(always)]
unsafe fn load_stage8<const MT: usize>(raw: Shared<u8>, asm: Shared<u8>, a: *const u16, w8: *const u8, m: u32, n: u32, k: u32,
    lda: u32, m0: u32, n0: u32, kt: u32) {
    let t = tid_x();
    let r = t >> 2;
    let c = t & 3;
    let gr = n0 + r;
    let d = raw.byte_add(r * RAWP + c * 16).addr();
    if gr < n {
        cp_async_16(d, w8.add(gr as usize * k as usize + (kt * BK + c * 16) as usize));
    } else {
        cp_async_16_zfill(d, w8, 0);
    }
    unroll!(i in 4 => {
        if i < MT {
            let r = i as u32 * 16 + (t >> 3);
            let c = t & 7;
            let d = asm.byte_add(r * PITCH + c * 16).addr();
            if m0 + r < m {
                cp_async_16(d, a.add((m0 + r) as usize * lda as usize + (kt * BK + c * 8) as usize) as *const u8);
            } else {
                cp_async_16_zfill(d, a as *const u8, 0);
            }
        }
    });
}

/// The FP8 GEMM for MT tiles of 16 rows a block. Every output element is the same chain of mma.m16n8k16 steps over k
/// whatever MT is, so a row has the same bits in a decode step and in a prompt chunk (K5).
#[inline(always)]
unsafe fn gemm8_body<const MT: usize, const S: u32>(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32,
    lda: u32, ldc: u32) {
    let smem: Shared<u8> = dyn_base();
    let a_stage = 16 * MT as u32 * PITCH;
    let stage = RAW_STAGE + a_stage;
    let n0 = bid_x() * BN;
    let m0 = bid_y() * 16 * MT as u32;
    let wn = warp_id();
    let l = lane();
    let t = tid_x();
    let ktiles = k / BK;
    let bf_base = smem.byte_add(S * stage);
    let mut acc = [[0.0f32; 4]; 4];
    let (r8, c8) = (t >> 2, t & 3);
    let gr = n0 + r8;
    let live = gr < n;
    let srow = scale.add(if live { (gr / 128) as usize * (k / 128) as usize } else { 0 });
    let mut s = 0;
    while s < S - 1 {
        if s < ktiles {
            let st = smem.byte_add(s * stage);
            load_stage8::<MT>(st, st.byte_add(RAW_STAGE), a, w8, m, n, k, lda, m0, n0, s);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        if S == 8 {
            cp_async_wait::<6>();
        } else {
            cp_async_wait::<2>();
        }
        sync_threads();
        let pf = kt + S - 1;
        if pf < ktiles {
            let st = smem.byte_add((pf % S) * stage);
            load_stage8::<MT>(st, st.byte_add(RAW_STAGE), a, w8, m, n, k, lda, m0, n0, pf);
        }
        cp_async_commit();
        let st = smem.byte_add((kt % S) * stage);
        let raw = st;
        let asm = st.byte_add(RAW_STAGE);
        let sc = if live { *srow.add(((kt * BK + c8 * 16) / 128) as usize) } else { 0.0 };
        let rw: [u32; 4] = <[u32; 4] as SmemIo>::lds(raw.byte_add(r8 * RAWP + c8 * 16).addr());
        let wb = bf_base.byte_add((kt & 1) * BF_TILE);
        let mut o = [0u32; 8];
        unroll!(i in 4 => {
            let v = cvt_e4m3x4(rw[i]);
            o[2 * i] = bf16::pack2(v[0] * sc, v[1] * sc);
            o[2 * i + 1] = bf16::pack2(v[2] * sc, v[3] * sc);
        });
        <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32).addr(), [o[0], o[1], o[2], o[3]]);
        <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32 + 16).addr(), [o[4], o[5], o[6], o[7]]);
        sync_threads();
        unroll!(ks in 4 => {
            let kc2 = ks as u32 * 2;
            let bfr = ldmatrix_x2(wb.byte_add((wn * 8 + (l & 7)) * PITCH + (kc2 + ((l >> 3) & 1)) * 16).addr());
            unroll!(mt in 4 => {
                if mt < MT {
                    let af = ldmatrix_x4(asm.byte_add((mt as u32 * 16 + (l & 15)) * PITCH + (kc2 + (l >> 4)) * 16).addr());
                    mma_bf16_16816(&mut acc[mt], af, bfr);
                }
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    unroll!(mt in 4 => {
        if mt < MT {
            unroll!(half in 2 => {
                let row = m0 + mt as u32 * 16 + g + half as u32 * 8;
                let col = n0 + wn * 8 + 2 * t4;
                if row < m && col < n {
                    *(c.add(row as usize * ldc as usize + col as usize) as *mut u32) = bf16::pack2(acc[mt][half * 2], acc[mt][half * 2 + 1]);
                }
            });
        }
    });
}

/// Stages of `glm_gemm8d`: the same products with 8 stages in flight (long k: o_proj, dense down).
const STD: u32 = 8;
pub const GEMM8D_SMEM: u32 = STD * (RAW_STAGE + 16 * PITCH) + 2 * BF_TILE;
/// glm_gemm8 with STD stages: the same chain of mma steps for every element. Same grid, block; smem = GEMM8D_SMEM.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemm8d(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32,
    lda: u32, ldc: u32) {
    gemm8_body::<1, STD>(c, a, w8, scale, m, n, k, lda, ldc)
}

/// c[m][n] bf16 = a[m][k] bf16 . W^T. grid = (ceil(n / 32), ceil(m / 16)), block = 128, smem = GEMM8_SMEM.
/// k % 128 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemm8(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32,
    lda: u32, ldc: u32) {
    gemm8_body::<1, ST>(c, a, w8, scale, m, n, k, lda, ldc)
}
/// The same for prompt chunks: grid = (ceil(n / 32), ceil(m / 64)), block = 128, smem = GEMM8M_SMEM.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemm8m(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32,
    lda: u32, ldc: u32) {
    gemm8_body::<4, ST>(c, a, w8, scale, m, n, k, lda, ldc)
}

// ---- FP8 dense, wide tiles (prompt windows) -------------------------------------------------------------------------------
// glm_gemm8m's products with a 128 x 64 block tile (8 warps of 32 x 32): every output element is still the same chain of
// mma.m16n8k16 steps over k (k tiles of 64 in rising order, 4 steps of 16 inside), fed with the same bf16(e4m3 * scale) weights
// and rounded to bf16 once, so it has glm_gemm8m's bits (K5); only the reuse of fragments and of the dequantised weight tile
// changes (a B fragment serves 2 row tiles, an A fragment 4 column tiles; the weight tile 128 rows of A instead of 64).
const BMW: u32 = 128;
const BNW: u32 = 64;
const STW: u32 = 3;
const RAW_STAGE_W: u32 = BNW * RAWP;
const BF_TILE_W: u32 = BNW * PITCH;
/// Dynamic shared memory of `glm_gemm8w`.
pub const GEMM8W_SMEM: u32 = STW * (RAW_STAGE_W + BMW * PITCH) + 2 * BF_TILE_W;

#[inline(always)]
unsafe fn load_stage8w(raw: Shared<u8>, asm: Shared<u8>, a: *const u16, w8: *const u8, m: u32, n: u32, k: u32, lda: u32, m0: u32, n0: u32, kt: u32) {
    let t = tid_x();
    let r = t >> 2;
    let c = t & 3;
    let gr = n0 + r;
    let d = raw.byte_add(r * RAWP + c * 16).addr();
    if gr < n {
        cp_async_16(d, w8.add(gr as usize * k as usize + (kt * BK + c * 16) as usize));
    } else {
        cp_async_16_zfill(d, w8, 0);
    }
    unroll!(i in 4 => {
        let r = i as u32 * 32 + (t >> 3);
        let c = t & 7;
        let d = asm.byte_add(r * PITCH + c * 16).addr();
        if m0 + r < m {
            cp_async_16(d, a.add((m0 + r) as usize * lda as usize + (kt * BK + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, a as *const u8, 0);
        }
    });
}

/// c[m][n] bf16 = a[m][k] bf16 . W^T with glm_gemm8m's bits. grid = (ceil(n / 64), ceil(m / 128)), block = 256,
/// smem = GEMM8W_SMEM. k % 128 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemm8w(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32,
    lda: u32, ldc: u32) {
    let smem: Shared<u8> = dyn_base();
    let stage = RAW_STAGE_W + BMW * PITCH;
    let n0 = bid_x() * BNW;
    let m0 = bid_y() * BMW;
    let wid = warp_id();
    let (wm, wn) = (wid & 3, wid >> 2);
    let l = lane();
    let t = tid_x();
    let ktiles = k / BK;
    let bf_base = smem.byte_add(STW * stage);
    let mut acc = [[[0.0f32; 4]; 4]; 2];
    let (r8, c8) = (t >> 2, t & 3);
    let gr = n0 + r8;
    let live = gr < n;
    let srow = scale.add(if live { (gr / 128) as usize * (k / 128) as usize } else { 0 });
    let mut s = 0;
    while s < STW - 1 {
        if s < ktiles {
            let st = smem.byte_add(s * stage);
            load_stage8w(st, st.byte_add(RAW_STAGE_W), a, w8, m, n, k, lda, m0, n0, s);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<1>();
        sync_threads();
        let pf = kt + STW - 1;
        if pf < ktiles {
            let st = smem.byte_add((pf % STW) * stage);
            load_stage8w(st, st.byte_add(RAW_STAGE_W), a, w8, m, n, k, lda, m0, n0, pf);
        }
        cp_async_commit();
        let st = smem.byte_add((kt % STW) * stage);
        let raw = st;
        let asm = st.byte_add(RAW_STAGE_W);
        let sc = if live { *srow.add(((kt * BK + c8 * 16) / 128) as usize) } else { 0.0 };
        let rw: [u32; 4] = <[u32; 4] as SmemIo>::lds(raw.byte_add(r8 * RAWP + c8 * 16).addr());
        let wb = bf_base.byte_add((kt & 1) * BF_TILE_W);
        let mut o = [0u32; 8];
        unroll!(i in 4 => {
            let v = cvt_e4m3x4(rw[i]);
            o[2 * i] = bf16::pack2(v[0] * sc, v[1] * sc);
            o[2 * i + 1] = bf16::pack2(v[2] * sc, v[3] * sc);
        });
        <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32).addr(), [o[0], o[1], o[2], o[3]]);
        <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32 + 16).addr(), [o[4], o[5], o[6], o[7]]);
        sync_threads();
        unroll!(ks in 4 => {
            let kc2 = ks as u32 * 2;
            let mut bfr = [[0u32; 2]; 4];
            unroll!(nt in 4 => {
                bfr[nt] = ldmatrix_x2(wb.byte_add((wn * 32 + nt as u32 * 8 + (l & 7)) * PITCH + (kc2 + ((l >> 3) & 1)) * 16).addr());
            });
            unroll!(mt in 2 => {
                let af = ldmatrix_x4(asm.byte_add((wm * 32 + mt as u32 * 16 + (l & 15)) * PITCH + (kc2 + (l >> 4)) * 16).addr());
                unroll!(nt in 4 => {
                    mma_bf16_16816(&mut acc[mt][nt], af, bfr[nt]);
                });
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    unroll!(mt in 2 => {
        unroll!(nt in 4 => {
            unroll!(half in 2 => {
                let row = m0 + wm * 32 + mt as u32 * 16 + g + half as u32 * 8;
                let col = n0 + wn * 32 + nt as u32 * 8 + 2 * t4;
                if row < m && col < n {
                    *(c.add(row as usize * ldc as usize + col as usize) as *mut u32) = bf16::pack2(acc[mt][nt][half * 2], acc[mt][nt][half * 2 + 1]);
                }
            });
        });
    });
}

// ---- FP8 dense, wide-tile variants for tuning (gwtest times them; GLM_GW_VAR picks one) --------------------------------------
// The same per-element chain of mma.m16n8k16 steps over k as glm_gemm8m, at the same position inside every 16 x 8 tile, for other
// block shapes: BM rows x BN columns, warps of 32 x 32 (BM / 32 along the rows, BN / 32 along the columns), ST cp.async stages.
#[inline(always)]
unsafe fn gemm8v_body<const BM: u32, const BN: u32, const ST: u32>(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32,
    k: u32, lda: u32, ldc: u32) {
    let smem: Shared<u8> = dyn_base();
    let raw_stage = BN * RAWP;
    let stage = raw_stage + BM * PITCH;
    let bf_tile = BN * PITCH;
    let nthr = 32 * (BM / 32) * (BN / 32);
    let n0 = bid_x() * BN;
    let m0 = bid_y() * BM;
    let wid = warp_id();
    let (wm, wn) = (wid % (BM / 32), wid / (BM / 32));
    let l = lane();
    let t = tid_x();
    let ktiles = k / BK;
    let bf_base = smem.byte_add(ST * stage);
    let mut acc = [[[0.0f32; 4]; 4]; 2];
    let load = |sx: u32, kt: u32| {
        let raw = smem.byte_add(sx * stage);
        let asm = raw.byte_add(raw_stage);
        let mut i = t;
        while i < BN * 4 {
            let (r, cc) = (i >> 2, i & 3);
            let d = raw.byte_add(r * RAWP + cc * 16).addr();
            if n0 + r < n {
                cp_async_16(d, w8.add((n0 + r) as usize * k as usize + (kt * BK + cc * 16) as usize));
            } else {
                cp_async_16_zfill(d, w8, 0);
            }
            i += nthr;
        }
        let mut i = t;
        while i < BM * 8 {
            let (r, cc) = (i >> 3, i & 7);
            let d = asm.byte_add(r * PITCH + cc * 16).addr();
            if m0 + r < m {
                cp_async_16(d, a.add((m0 + r) as usize * lda as usize + (kt * BK + cc * 8) as usize) as *const u8);
            } else {
                cp_async_16_zfill(d, a as *const u8, 0);
            }
            i += nthr;
        }
    };
    let mut s = 0;
    while s < ST - 1 {
        if s < ktiles {
            load(s, s);
        }
        cp_async_commit();
        s += 1;
    }
    let mut kt = 0;
    while kt < ktiles {
        if ST == 2 {
            cp_async_wait::<0>();
        } else if ST == 3 {
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<2>();
        }
        sync_threads();
        let pf = kt + ST - 1;
        if pf < ktiles {
            load(pf % ST, pf);
        }
        cp_async_commit();
        let raw = smem.byte_add((kt % ST) * stage);
        let asm = raw.byte_add(raw_stage);
        let wb = bf_base.byte_add((kt & 1) * bf_tile);
        let mut i = t;
        while i < BN * 4 {
            let (r8, c8) = (i >> 2, i & 3);
            let gr = n0 + r8;
            let sc = if gr < n { *scale.add((gr / 128) as usize * (k / 128) as usize + ((kt * BK + c8 * 16) / 128) as usize) } else { 0.0 };
            let rw: [u32; 4] = <[u32; 4] as SmemIo>::lds(raw.byte_add(r8 * RAWP + c8 * 16).addr());
            let mut o = [0u32; 8];
            unroll!(q in 4 => {
                let v = cvt_e4m3x4(rw[q]);
                o[2 * q] = bf16::pack2(v[0] * sc, v[1] * sc);
                o[2 * q + 1] = bf16::pack2(v[2] * sc, v[3] * sc);
            });
            <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32).addr(), [o[0], o[1], o[2], o[3]]);
            <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32 + 16).addr(), [o[4], o[5], o[6], o[7]]);
            i += nthr;
        }
        sync_threads();
        unroll!(ks in 4 => {
            let kc2 = ks as u32 * 2;
            let mut bfr = [[0u32; 2]; 4];
            unroll!(nt in 4 => {
                bfr[nt] = ldmatrix_x2(wb.byte_add((wn * 32 + nt as u32 * 8 + (l & 7)) * PITCH + (kc2 + ((l >> 3) & 1)) * 16).addr());
            });
            unroll!(mt in 2 => {
                let af = ldmatrix_x4(asm.byte_add((wm * 32 + mt as u32 * 16 + (l & 15)) * PITCH + (kc2 + (l >> 4)) * 16).addr());
                unroll!(nt in 4 => {
                    mma_bf16_16816(&mut acc[mt][nt], af, bfr[nt]);
                });
            });
        });
        kt += 1;
    }
    cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    unroll!(mt in 2 => {
        unroll!(nt in 4 => {
            unroll!(half in 2 => {
                let row = m0 + wm * 32 + mt as u32 * 16 + g + half as u32 * 8;
                let col = n0 + wn * 32 + nt as u32 * 8 + 2 * t4;
                if row < m && col < n {
                    *(c.add(row as usize * ldc as usize + col as usize) as *mut u32) = bf16::pack2(acc[mt][nt][half * 2], acc[mt][nt][half * 2 + 1]);
                }
            });
        });
    });
}

/// Dynamic shared memory of a gemm8v variant.
pub const fn gemm8v_wide_smem(bm: u32, bn: u32, st: u32) -> u32 {
    st * (bn * RAWP + bm * PITCH) + 2 * bn * PITCH
}
/// 128 x 128 tiles, 16 warps (512 threads), 2 stages. grid = (ceil(n / 128), ceil(m / 128)).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemm8w_b(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32, lda: u32, ldc: u32) {
    gemm8v_body::<128, 128, 2>(c, a, w8, scale, m, n, k, lda, ldc)
}
/// 64 x 128 tiles, 8 warps (256 threads), 3 stages. grid = (ceil(n / 128), ceil(m / 64)).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemm8w_c(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32, lda: u32, ldc: u32) {
    gemm8v_body::<64, 128, 3>(c, a, w8, scale, m, n, k, lda, ldc)
}
/// 128 x 64 tiles, 8 warps, 2 stages (two blocks an SM fit). grid = (ceil(n / 64), ceil(m / 128)).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemm8w_d(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32, lda: u32, ldc: u32) {
    gemm8v_body::<128, 64, 2>(c, a, w8, scale, m, n, k, lda, ldc)
}

// ---- bf16-weight GEMV in f32 (router, indexer head weights, output head) ---------------------------------------------

/// y[r][n] f32 = sum_k f32(w[n][k]) * x[r][k] for r < m; x is bf16 (`x_f32` == 0) or f32, row stride `ldx` elements.
/// One warp a weight row: lane l takes the chunks l, l + 32, ... of 8 values in order, the lanes meet in a butterfly.
/// A block takes 8 rows: grid = (ceil(n / 8), ceil(m / 8)), block = 256, k % 8 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemv(y: *mut f32, ldy: u32, x: *const u8, x_f32: u32, ldx: u32, w: *const u16, m: u32,
    n: u32, k: u32) {
    let col = bid_x() * 8 + warp_id();
    if col >= n {
        return;
    }
    let r0 = bid_y() as usize * 8;
    let l = lane();
    let wr = w.add(col as usize * k as usize) as *const u32;
    let mut acc = [0.0f32; 8];
    let chunks = k / 8;
    let mut i = l;
    while i < chunks {
        let wv = bf16::unpack8(ldg_nc_v4(wr.add(i as usize * 4)));
        unroll!(r in 8 => {
            if ((r0 + r) as u32) < m {
                let xv = if x_f32 != 0 {
                    ld8f((x as *const f32).add((r0 + r) * ldx as usize + i as usize * 8))
                } else {
                    bf16::unpack8(ldg_nc_v4((x as *const u16).add((r0 + r) * ldx as usize + i as usize * 8) as *const u32))
                };
                let mut d = acc[r];
                unroll!(j in 8 => {
                    d = fma(wv[j], xv[j], d);
                });
                acc[r] = d;
            }
        });
        i += 32;
    }
    unroll!(r in 8 => {
        if ((r0 + r) as u32) < m {
            let v = warp::sum(acc[r]);
            if l == 0 {
                *y.add((r0 + r) * ldy as usize + col as usize) = v;
            }
        }
    });
}

// ---- norms, elementwise ----------------------------------------------------------------------------------------------------

/// The reference RMS norm: y = bf16(w * bf16(x * (mean(x^2) + eps)^-1/2)), x bf16. `out_f32` != 0: y f32 =
/// w * (x * (..)^-1/2) without the bf16 steps (the final norm in float32). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_rms(y: *mut u8, out_f32: u32, ldy: u32, x: *const u16, ldx: u32, w: *const u16, dim: u32,
    eps: f32) {
    let red: Shared<f32> = static_shared!(glm_rms_red, f32, 128);
    let r = bid_x() as usize;
    let xr = x.add(r * ldx as usize);
    let mut ss = 0.0f32;
    let mut i = tid_x();
    while i < dim {
        let v = bf(*xr.add(i as usize));
        ss = fma(v, v, ss);
        i += 256;
    }
    let tot = warp::block_sum(ss, red);
    let inv = 1.0 / sqrt_rn(tot / dim as f32 + eps);
    i = tid_x();
    while i < dim {
        let v = bf(*xr.add(i as usize)) * inv;
        let wv = bf(*w.add(i as usize));
        if out_f32 != 0 {
            *(y as *mut f32).add(r * ldy as usize + i as usize) = wv * v;
        } else {
            *(y as *mut u16).add(r * ldy as usize + i as usize) = tb(wv * rb(v));
        }
        i += 256;
    }
}

/// out = bf16(a + b), n elements. grid = ceil(n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_add(out: *mut u16, a: *const u16, b: *const u16, n: u32) {
    let i = (bid_x() * 256 + tid_x()) as usize;
    if i < n as usize {
        *out.add(i) = tb(bf(*a.add(i)) + bf(*b.add(i)));
    }
}

/// out = bf16(a + b) over [rows][n], where b arrives in up to four column slices (the row split of o_proj over the
/// cards): slice j covers the columns c_j .. c_(j+1) (c_0 = 0, c_4 = n) and lies at b_j as [rows][c_(j+1) - c_j]; a
/// slice may be another card's memory (peer access). The same sum as `glm_add`. grid = ceil(rows * n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_add_sl(out: *mut u16, a: *const u16, b0: *const u16, b1: *const u16, b2: *const u16,
    b3: *const u16, rows: u32, n: u32, c1: u32, c2: u32, c3: u32) {
    let i = bid_x() * 256 + tid_x();
    if i < rows * n {
        let (r, c) = (i / n, i % n);
        let (b, c0, ce) = if c < c1 { (b0, 0, c1) } else if c < c2 { (b1, c1, c2) } else if c < c3 { (b2, c2, c3) } else { (b3, c3, n) };
        let bv = *b.add((r * (ce - c0) + (c - c0)) as usize);
        *out.add(i as usize) = tb(bf(*a.add(i as usize)) + bf(bv));
    }
}

/// Writes `v` to the 32-bit word at `p` (a hand-shake flag in mapped pinned host memory). grid = 1, block = 1.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_put32(p: *mut u32, v: u32) {
    if tid_x() == 0 && bid_x() == 0 {
        core::ptr::write_volatile(p, v);
    }
}

/// Returns when the 32-bit word at `p` (mapped pinned host memory) equals `v`, or after `cap` polls. grid = 1, block = 1.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_spin32(p: *const u32, v: u32, cap: u32) {
    if tid_x() != 0 || bid_x() != 0 {
        return;
    }
    let mut i = 0u32;
    while i < cap {
        if core::ptr::read_volatile(p) == v {
            return;
        }
        i += 1;
    }
}

/// dst = src, n 32-bit words (n % 4 == 0), 16 bytes a thread; either side may be another card's memory (peer access).
/// grid = ceil(n / 1024), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_cp16(dst: *mut u32, src: *const u32, n: u32) {
    let i = ((bid_x() * 256 + tid_x()) * 4) as usize;
    if i < n as usize {
        let v = [*src.add(i), *src.add(i + 1), *src.add(i + 2), *src.add(i + 3)];
        *dst.add(i) = v[0];
        *dst.add(i + 1) = v[1];
        *dst.add(i + 2) = v[2];
        *dst.add(i + 3) = v[3];
    }
}

/// out = bf16(bf16(silu(g)) * u), n elements. grid = ceil(n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_silu_mul(out: *mut u16, g: *const u16, u: *const u16, n: u32) {
    let i = (bid_x() * 256 + tid_x()) as usize;
    if i < n as usize {
        let gv = bf(*g.add(i));
        *out.add(i) = tb(rb(gv / (1.0 + exp_det(-gv))) * bf(*u.add(i)));
    }
}

/// out f32 = f32(x bf16), n elements. grid = ceil(n / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_b2f(out: *mut f32, x: *const u16, n: u32) {
    let i = (bid_x() * 256 + tid_x()) as usize;
    if i < n as usize {
        *out.add(i) = bf(*x.add(i));
    }
}

// ---- latent K/V and query preparation -------------------------------------------------------------------------------------

/// Latent row of each token: lat[pos[r]] = [kv_a_layernorm(kv[r][..512]) | rope(kv[r][512..576])] (bf16, 576).
/// `cs` [rows][64] = cos[32], sin[32] of the row's position (bf16 values as f32). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_kv_store(lat: *mut u16, kv: *const u16, ldk: u32, w: *const u16, cs: *const f32,
    pos: *const i32, eps: f32) {
    let red: Shared<f32> = static_shared!(glm_kvs_red, f32, 128);
    let r = bid_x() as usize;
    let t = tid_x() as usize;
    let xr = kv.add(r * ldk as usize);
    let out = lat.add(*pos.add(r) as usize * LATW);
    let v0 = bf(*xr.add(t));
    let v1 = bf(*xr.add(t + 256));
    let ss = fma(v1, v1, v0 * v0);
    let tot = warp::block_sum(ss, red);
    let inv = 1.0 / sqrt_rn(tot / LAT as f32 + eps);
    *out.add(t) = tb(bf(*w.add(t)) * rb(v0 * inv));
    *out.add(t + 256) = tb(bf(*w.add(t + 256)) * rb(v1 * inv));
    if t < ROPE / 2 {
        let (a, b) = rope_pair(bf(*xr.add(LAT + 2 * t)), bf(*xr.add(LAT + 2 * t + 1)), *cs.add(r * 64 + t),
            *cs.add(r * 64 + 32 + t));
        *out.add(LAT + t) = tb(a);
        *out.add(LAT + 32 + t) = tb(b);
    }
}

// ---- DSA indexer ---------------------------------------------------------------------------------------------------------

/// Indexer key of each token: key[pos[r]] = [rope(k[..64]) | k[64..]], k = LayerNorm(ik[r]) (weight, bias, eps 1e-6,
/// computed in f32, rounded to bf16). grid = rows, block = 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_idx_store(key: *mut u16, ik: *const u16, ldk: u32, w: *const u16, b: *const u16,
    cs: *const f32, pos: *const i32) {
    let red: Shared<f32> = static_shared!(glm_ixs_red, f32, 128);
    let ysm: Shared<f32> = static_shared!(glm_ixs_y, f32, 512);
    let r = bid_x() as usize;
    let t = tid_x() as usize;
    let v = bf(*ik.add(r * ldk as usize + t));
    let mean = warp::block_sum(v, red) / ID as f32;
    let dv = v - mean;
    let var = warp::block_sum(dv * dv, red) / ID as f32;
    let y = rb(dv / sqrt_rn(var + 1e-6) * bf(*w.add(t)) + bf(*b.add(t)));
    ysm.set(t as u32, y);
    sync_threads();
    let out = key.add(*pos.add(r) as usize * ID);
    if t < 32 {
        let (a, bb) = rope_pair(ysm.at(2 * t as u32), ysm.at(2 * t as u32 + 1), *cs.add(r * 64 + t), *cs.add(r * 64 + 32 + t));
        *out.add(t) = tb(a);
        *out.add(32 + t) = tb(bb);
    } else if t >= 64 {
        *out.add(t) = tb(y);
    }
}

/// Indexer queries: iq bf16 [rows][32][128] = [rope(q[..64]) | q[64..]] per head from `qi` bf16 [rows][32 * 128]
/// (wq_b output). grid = (32, rows), block = 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_idx_qprep(iq: *mut u16, qi: *const u16, ldq: u32, cs: *const f32) {
    let h = bid_x() as usize;
    let r = bid_y() as usize;
    let t = tid_x() as usize;
    let src = qi.add(r * ldq as usize + h * ID);
    let out = iq.add((r * IH + h) * ID);
    if t < 32 {
        let (a, b) = rope_pair(bf(*src.add(2 * t)), bf(*src.add(2 * t + 1)), *cs.add(r * 64 + t), *cs.add(r * 64 + 32 + t));
        *out.add(t) = tb(a);
        *out.add(32 + t) = tb(b);
    } else if t >= 64 {
        *out.add(t) = *src.add(t);
    }
}

/// Order key of a score: larger float = larger u32.
#[inline(always)]
fn okey(f: f32) -> u32 {
    let b = f.to_bits();
    if b >> 31 != 0 { !b } else { b | 0x8000_0000 }
}

/// Exact top-k (k = 2048) of isc[r][0 ..= pos[r]] for rows with pos[r] >= k: the k positions with the largest scores,
/// ties to the lower position, written in ascending position order to list[r]. Rows with fewer keys are left alone
/// (every key is selected). grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_topk(list: *mut i32, isc: *const f32, lds: u32, pos: *const i32) {
    let red: Shared<u32> = static_shared!(glm_topk_red, u32, 128);
    let cg: Shared<u32> = static_shared!(glm_topk_cg, u32, 1024);
    let ce: Shared<u32> = static_shared!(glm_topk_ce, u32, 1024);
    let r = bid_x() as usize;
    let t = tid_x();
    let n = (*pos.add(r) + 1) as u32;
    let k = TOPK as u32;
    if n <= k {
        return;
    }
    let sr = isc.add(r * lds as usize);
    let chunk = n.div_ceil(256);
    let j0 = (t * chunk).min(n);
    let j1 = ((t + 1) * chunk).min(n);
    // the k-th largest order key, bit by bit
    let mut thr = 0u32;
    let mut bit = 32u32;
    while bit > 0 {
        bit -= 1;
        let cand = thr | (1u32 << bit);
        let mut cnt = 0u32;
        let mut j = j0;
        while j < j1 {
            cnt += (okey(*sr.add(j as usize)) >= cand) as u32;
            j += 1;
        }
        if block_sum_u32(cnt, red) >= k {
            thr = cand;
        }
    }
    let (mut ng, mut ne) = (0u32, 0u32);
    let mut j = j0;
    while j < j1 {
        let u = okey(*sr.add(j as usize));
        ng += (u > thr) as u32;
        ne += (u == thr) as u32;
        j += 1;
    }
    cg.set(t, ng);
    ce.set(t, ne);
    let total_g = block_sum_u32(ng, red);
    let need = k - total_g;
    let (mut bg, mut be) = (0u32, 0u32);
    let mut i = 0u32;
    while i < t {
        bg += cg.at(i);
        be += ce.at(i);
        i += 1;
    }
    let mut o = bg + be.min(need);
    let out = list.add(r * TOPK);
    j = j0;
    while j < j1 {
        let u = okey(*sr.add(j as usize));
        if u > thr {
            *out.add(o as usize) = j as i32;
            o += 1;
        } else if u == thr {
            if be < need {
                *out.add(o as usize) = j as i32;
                o += 1;
            }
            be += 1;
        }
        j += 1;
    }
}

// ---- router and MoE combine -------------------------------------------------------------------------------------------

/// Router picks of each row: score = sigmoid(logit), choice = score + bias, the 8 largest choices of 256 (ties to the
/// lower expert), written in ascending expert order: ids[r][8], wts[r][8] = score / (sum of the 8 scores + 1e-20) * scaling.
/// mrg[r] = the 8th largest choice minus the 9th (how close the last pick was). grid = rows, block = 256 (one thread an expert).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_router_pick(ids: *mut i32, wts: *mut f32, logits: *const f32, ldl: u32, bias: *const f32,
    scaling: f32, mrg: *mut f32) {
    let edge: Shared<f32> = static_shared!(glm_rp_edge, f32, 16);
    let csm: Shared<f32> = static_shared!(glm_rp_c, f32, 1024);
    let ssm: Shared<f32> = static_shared!(glm_rp_s, f32, 1024);
    let sel: Shared<u32> = static_shared!(glm_rp_sel, u32, 1024);
    let r = bid_x() as usize;
    let e = tid_x();
    let s = 1.0 / (1.0 + exp_det(-*logits.add(r * ldl as usize + e as usize)));
    let c = s + *bias.add(e as usize);
    csm.set(e, c);
    ssm.set(e, s);
    sync_threads();
    let mut rank = 0u32;
    let mut j = 0u32;
    while j < 256 {
        let cj = csm.at(j);
        rank += (cj > c || (cj == c && j < e)) as u32;
        j += 1;
    }
    let picked = rank < 8;
    sel.set(e, picked as u32);
    if rank == 7 {
        edge.set(0, c);
    }
    if rank == 8 {
        edge.set(1, c);
    }
    sync_threads();
    if e == 0 {
        *mrg.add(r) = edge.at(0) - edge.at(1);
    }
    if picked {
        let mut slot = 0u32;
        let mut sum = 0.0f32;
        j = 0;
        while j < 256 {
            if sel.at(j) != 0 {
                sum += ssm.at(j);
                slot += (j < e) as u32;
            }
            j += 1;
        }
        *ids.add(r * 8 + slot as usize) = e as i32;
        *wts.add(r * 8 + slot as usize) = s / (sum + 1e-20) * scaling;
    }
}

/// Layer output of a MoE layer (the order of the M0 reference chain `i`): routed = sum over the row's 8 picks in
/// ascending expert order of w * y, one f32 multiply and one f32 add a pick from +0; out = bf16(x1 + (routed + ys)),
/// two f32 adds. y of pair p = r * 8 + k comes from `yc` (this card's results, f32 [pairs][n]) when the expert is on
/// the card (desc[e].base != 0), else from `yh` (the CPU's results, mapped pinned host memory): the same layout, or
/// with `compact` != 0 (one row) the CPU's rows packed in pick order, the j-th RAM pick at row j.
/// grid = (ceil(n / 256), rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_moe_fin(out: *mut u16, x1: *const u16, ys: *const u16, yc: *const f32, yh: *const f32,
    ids: *const i32, wts: *const f32, desc: *const Desc, n: u32, compact: u32) {
    let i = (bid_x() * 256 + tid_x()) as usize;
    if i >= n as usize {
        return;
    }
    let r = bid_y() as usize;
    let mut acc = 0.0f32;
    let mut k = 0usize;
    let mut hc = 0usize;
    while k < 8 {
        let p = r * 8 + k;
        let e = *ids.add(p) as usize;
        let v = if (*desc.add(e)).base != 0 {
            *yc.add(p * n as usize + i)
        } else {
            let q = if compact != 0 { hc } else { p };
            hc += 1;
            *yh.add(q * n as usize + i)
        };
        acc = add_rn(acc, mul_rn(*wts.add(p), v));
        k += 1;
    }
    let o = r * n as usize + i;
    *out.add(o) = tb(add_rn(bf(*x1.add(o)), add_rn(acc, bf(*ys.add(o)))));
}
