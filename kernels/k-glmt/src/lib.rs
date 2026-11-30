//! k-glmt: decode kernels for routed experts stored in the GLM "t" format (one PTX module, `k_glmt`; host crate
//! crates/fe-glmt).
//!
//! Format (one matrix [rows][cols], cols / 256 superblocks a row): `w = D * sc * (q - 2^(B-1))`, D = f16 per 256
//! weights, sc = 4-bit code per group of G = 8 / 16 / 32 weights through the table {-12..-5, +5..+12}, q = B-bit code
//! (B = 2 / 3 / 4) in bit planes: byte p of a 32-byte plane holds the codes of position p of 4 (B = 2, 3: 2 bits
//! each) or 2 (B = 4: a nibble each) chunks of 32 weights; B = 3 has a third plane with bit c = top bit of chunk c.
//! An expert blob is gate q, gate meta, up q, up meta, down q, down meta, each part on a 64-byte boundary.
//!
//! Arithmetic (the canonical t-kernel arithmetic; the CPU kernels compute the same bits).
//! `sc * (q - 2^(B-1))` is at most 96 in size, so a weight is an int8 times D. Activations are int8 with one f32
//! scale per 256 values (`glm_actq`). Per superblock s the kernel forms the exact int32
//! `P_s = sum_j sc_g(j) * (q_j - 2^(B-1)) * x_j`: a chunk of 32 weights is 8 words of 4 codes, the offset is
//! subtracted in the word (no carries), `dp4a` sums 4 products a step, the group scale multiplies the group's sum.
//! Float work per (weight row, activation row): `acc = fma(f32(P_s), D_s * dx_s, acc)` from +0, s ascending. The
//! `lpr` lanes of a row compute their P_s in parallel and the chain runs in s order through warp shuffles, so no
//! partial sums exist. Nothing depends on the other experts or pairs of the launch, on how many tokens share the
//! expert, on the entry (`_b1` .. `_b8`), on `lpr` or on the block that runs the row.
//!
//! Activation rows are records of `k + k / 64` bytes: k int8 codes, then k / 256 f32 scales (one address per row).
//!
//! Entries `_b1`, `_b2`, `_b4`, `_b8`: at most that many tokens share an expert (pick by the token count of the
//! launch). The small ones need far fewer registers, so more warps fit an SM.
//!
//! Pairs: `p = token * topk + k`, `ids[p]` = index into the descriptor table (negative = skip), at most 8 tokens.
//! Every block of pair `p` first finds all pairs with the same expert; only the lowest one (the leader) runs, for all
//! tokens that picked the expert, so an expert is read once per launch however many tokens share it.
//!
//! Storage rule: the 4 bytes after an expert blob must be readable (the scale codes are read as aligned 32-bit
//! words, up to 2 bytes past the last superblock's meta).
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc, clippy::needless_range_loop, clippy::too_many_arguments)]

extern crate kcommon;

use core::arch::asm;
use kcommon::math::fma;
use kcommon::mma::{cp_async_16, cp_async_16_zfill, cp_async_commit, cp_async_wait_all, ldmatrix_x2, ldmatrix_x4};
use kcommon::smem::{dyn_base, Shared};
use kcommon::*;

/// One expert on the card: `base` = device address of its blob (0 = not here), codes of `bits` bits, groups of `group`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    pub base: u64,
    pub bits: u32,
    pub group: u32,
}

macro_rules! at {
    ($a:expr, $i:expr) => {
        *$a.get_unchecked($i)
    };
}
macro_rules! at_mut {
    ($a:expr, $i:expr) => {
        *$a.get_unchecked_mut($i)
    };
}

#[inline(always)]
fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let r: i32;
    unsafe {
        asm!("dp4a.s32.s32 {r}, {a}, {b}, {c};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c,
            options(pure, nomem, nostack))
    }
    r
}
#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let r: f32;
    unsafe { asm!("cvt.f32.f16 {r}, {h};", r = out(reg32) r, h = in(reg16) h, options(pure, nomem, nostack)) }
    r
}
/// Round to nearest, ties to even.
#[inline(always)]
fn rni(x: f32) -> i32 {
    let r: i32;
    unsafe { asm!("cvt.rni.s32.f32 {r}, {x};", r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack)) }
    r
}
#[inline(always)]
fn ballot(p: bool) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{ .reg .pred q; setp.ne.u32 q, {v}, 0; vote.sync.ballot.b32 {r}, q, 0xffffffff; }}",
            r = out(reg32) r, v = in(reg32) p as u32, options(nostack));
    }
    r
}
/// f32 rint (ties to even), result as f32.
#[inline(always)]
fn rintf(x: f32) -> f32 {
    let r: f32;
    unsafe { asm!("cvt.rni.f32.f32 {r}, {x};", r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack)) }
    r
}
/// exp(-g) of ARITH.md section 4 (fixed recipe, IEEE mul / add / fma / rint only).
#[inline(always)]
fn exp_neg(g: f32) -> f32 {
    const LOG2E: f32 = f32::from_bits(0x3FB8_AA3B);
    const LN2_HI: f32 = f32::from_bits(0x3F31_8000);
    const LN2_LO: f32 = f32::from_bits(0xB95E_8083);
    const P: [f32; 6] = [f32::from_bits(0x3950_6967), f32::from_bits(0x3AB7_43CE), f32::from_bits(0x3C08_8908),
        f32::from_bits(0x3D2A_A9C1), f32::from_bits(0x3E2A_AAAA), f32::from_bits(0x3F00_0000)];
    let t = -g;
    let t = if t > 88.0 { 88.0 } else { t };
    let t = if t < -87.0 { -87.0 } else { t };
    let k = rintf(t * LOG2E);
    let r = fma(-k, LN2_HI, t);
    let r = fma(-k, LN2_LO, r);
    let mut p = P[0];
    p = fma(p, r, P[1]);
    p = fma(p, r, P[2]);
    p = fma(p, r, P[3]);
    p = fma(p, r, P[4]);
    p = fma(p, r, P[5]);
    let e = fma(p, r * r, r) + 1.0;
    e * f32::from_bits(((k as i32 + 127) as u32) << 23)
}
/// SwiGLU of the canonical arithmetic: h = (g / (1 + exp_neg(g))) * u.
#[inline(always)]
fn swiglu(g: f32, u: f32) -> f32 {
    (g / (1.0 + exp_neg(g))) * u
}

// ---- code width ----------------------------------------------------------------------------------------------

pub trait Bits {
    const B: u32;
    /// chunks of 32 weights per 32-byte plane
    const CPK: usize;
    /// planes of low bits per superblock
    const NK: u32;
    /// 0x80 - 2^(B-1) in every byte
    const BIAS: u32;
    /// the 4 codes of chunk `ci` of the plane (bytes of `w`); `h` = the same positions of the top-bit plane, `c` = chunk
    fn q(w: u32, ci: usize, h: u32, c: u32) -> u32;
}
pub struct B2;
pub struct B3;
pub struct B4;
impl Bits for B2 {
    const B: u32 = 2;
    const CPK: usize = 4;
    const NK: u32 = 2;
    const BIAS: u32 = 0x7e7e_7e7e;
    #[inline(always)]
    fn q(w: u32, ci: usize, _h: u32, _c: u32) -> u32 {
        (w >> (2 * ci as u32)) & 0x0303_0303
    }
}
impl Bits for B3 {
    const B: u32 = 3;
    const CPK: usize = 4;
    const NK: u32 = 2;
    const BIAS: u32 = 0x7c7c_7c7c;
    #[inline(always)]
    fn q(w: u32, ci: usize, h: u32, c: u32) -> u32 {
        ((w >> (2 * ci as u32)) & 0x0303_0303) | (((h >> c) & 0x0101_0101) << 2)
    }
}
impl Bits for B4 {
    const B: u32 = 4;
    const CPK: usize = 2;
    const NK: u32 = 4;
    const BIAS: u32 = 0x7878_7878;
    #[inline(always)]
    fn q(w: u32, ci: usize, _h: u32, _c: u32) -> u32 {
        (w >> (4 * ci as u32)) & 0x0f0f_0f0f
    }
}

// ---- group size ----------------------------------------------------------------------------------------------

pub trait Grp {
    const G: u32;
    /// groups per chunk of 32
    const NG: usize;
    /// aligned 32-bit words that cover D and the codes from any 2-byte offset
    const MW: usize;
    /// scale code of group `gi` of chunk `c`; `cs` = the code bytes of the superblock as two little-endian u64
    fn code(cs: &[u64; 2], c: u32, gi: usize) -> u32;
}
pub struct G8;
pub struct G16;
pub struct G32;
impl Grp for G32 {
    const G: u32 = 32;
    const NG: usize = 1;
    const MW: usize = 2;
    #[inline(always)]
    fn code(cs: &[u64; 2], c: u32, _gi: usize) -> u32 {
        ((cs[0] as u32) >> (4 * c)) & 15
    }
}
impl Grp for G16 {
    const G: u32 = 16;
    const NG: usize = 2;
    const MW: usize = 3;
    #[inline(always)]
    fn code(cs: &[u64; 2], c: u32, gi: usize) -> u32 {
        ((cs[0] >> (8 * c + 4 * gi as u32)) & 15) as u32
    }
}
impl Grp for G8 {
    const G: u32 = 8;
    const NG: usize = 4;
    const MW: usize = 5;
    #[inline(always)]
    fn code(cs: &[u64; 2], c: u32, gi: usize) -> u32 {
        // group 4c + gi: byte (gi / 2) * 8 + (c & 3) * 2 + (gi & 1), nibble c / 4
        ((cs[gi >> 1] >> (((c & 3) * 2 + (gi as u32 & 1)) * 8 + 4 * (c >> 2))) & 15) as u32
    }
}
/// How many of its superblocks ahead a lane prefetches.
const PFD: u32 = 1;
#[inline(always)]
fn prefetch_l1(p: *const u8) {
    unsafe { asm!("prefetch.global.L1 [{p}];", p = in(reg64) p, options(nostack, readonly)) }
}
/// Table {-12..-5, +5..+12}.
#[inline(always)]
fn sc_of(code: u32) -> i32 {
    code as i32 - 12 + 9 * (code >> 3) as i32
}

/// D and the code bytes of the superblock meta at `p` (2-byte aligned), read as aligned words.
#[inline(always)]
unsafe fn ld_meta<Gt: Grp>(p: *const u8) -> (f32, [u64; 2]) {
    let a = (p as usize & !3) as *const u32;
    let odd = (p as usize & 2) != 0;
    let mut w = [0u32; 6];
    unroll!(i in 6 => {
        if i < Gt::MW {
            w[i] = *a.add(i);
        }
    });
    let mut u = [0u32; 5];
    unroll!(i in [0, 1, 2, 3, 4] => {
        u[i] = if odd { (w[i] >> 16) | (w[i + 1] << 16) } else { w[i] };
    });
    let d = f16_to_f32(u[0] as u16);
    let cs0 = (u[0] >> 16) as u64 | (u[1] as u64) << 16 | (u[2] as u64) << 48;
    let cs1 = (u[2] >> 16) as u64 | (u[3] as u64) << 16 | (u[4] as u64) << 48;
    (d, [cs0, cs1])
}

/// One superblock (256 weights) of NR weight rows against NB activation rows: the exact integers
/// `P[r][b] = sum_j sc * (q_j - 2^(B-1)) * x_b[j]`, and D per weight row.
/// `q` / `m`: the superblock's code planes and meta per weight row; `xa` = activation records ([`act_ld`] bytes a
/// row); `sbj` = superblock index in the row; `ar` = byte offsets of the activation rows.
#[inline(always)]
unsafe fn sb_int<Bt: Bits, Gt: Grp, const NB: usize, const NR: usize>(q: &[*const u8; NR], m: &[*const u8; NR],
    xa: *const u8, sbj: u32, ar: &[u32; NB]) -> ([[i32; NB]; NR], [f32; NR]) {
    let mut dd = [0f32; NR];
    let mut cs = [[0u64; 2]; NR];
    let mut h = [[0u32; 8]; NR];
    unroll!(r in 2 => {
        if r < NR {
            let (d, c) = ld_meta::<Gt>(at!(m, r));
            at_mut!(dd, r) = d;
            at_mut!(cs, r) = c;
            if Bt::B == 3 {
                let p = at!(q, r).add(64) as *const u32;
                let a = ldg_nc_v4(p);
                let b = ldg_nc_v4(p.add(4));
                at_mut!(h, r) = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
            }
        }
    });
    let mut pp = [[0i32; NB]; NR];
    let wpg = 8 / Gt::NG;
    let mut kk = 0u32;
    while kk < Bt::NK {
        let mut w = [[0u32; 8]; NR];
        unroll!(r in 2 => {
            if r < NR {
                let p = at!(q, r).add(kk as usize * 32) as *const u32;
                let a = ldg_nc_v4(p);
                let b = ldg_nc_v4(p.add(4));
                at_mut!(w, r) = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
            }
        });
        unroll!(ci in 4 => {
            if ci < Bt::CPK {
                let c = kk * Bt::CPK as u32 + ci as u32;
                let mut s = [[0u32; 8]; NR];
                let mut scl = [[0i32; 4]; NR];
                unroll!(r in 2 => {
                    if r < NR {
                        unroll!(mm in 8 => {
                            at_mut!(at_mut!(s, r), mm) =
                                Bt::q(at!(at!(w, r), mm), ci, at!(at!(h, r), mm), c).wrapping_add(Bt::BIAS) ^ 0x8080_8080;
                        });
                        unroll!(gi in 4 => {
                            if gi < Gt::NG {
                                at_mut!(at_mut!(scl, r), gi) = sc_of(Gt::code(&at!(cs, r), c, gi));
                            }
                        });
                    }
                });
                let chunk = (sbj * 8 + c) as usize;
                unroll!(b in 8 => {
                    if b < NB {
                        let xp = xa.add(at!(ar, b) as usize + chunk * 32) as *const u32;
                        let x0 = ldg_nc_v4(xp);
                        let x1 = ldg_nc_v4(xp.add(4));
                        let x = [x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]];
                        unroll!(r in 2 => {
                            if r < NR {
                                let mut isum = at!(at!(pp, r), b);
                                unroll!(gi in 4 => {
                                    if gi < Gt::NG {
                                        let mut t = 0i32;
                                        unroll!(mm in 8 => {
                                            if mm < wpg {
                                                t = dp4a(at!(at!(s, r), gi * wpg + mm), at!(x, gi * wpg + mm), t);
                                            }
                                        });
                                        isum = isum.wrapping_add(t.wrapping_mul(at!(at!(scl, r), gi)));
                                    }
                                });
                                at_mut!(at_mut!(pp, r), b) = isum;
                            }
                        });
                    }
                });
            }
        });
        kk += 1;
    }
    (pp, dd)
}

/// NR weight rows against NB activation rows, the whole row: the lane's superblocks (`lane % lpr`, step `lpr`), then
/// after each round of `lpr` superblocks the fma chain in s order (every lane of the row ends with the result).
/// `q` / `m`: row starts. nsb % lpr == 0; every lane of the warp must run this (shuffles).
#[inline(always)]
unsafe fn rows_dot<Bt: Bits, Gt: Grp, const NB: usize, const NR: usize>(q: &[*const u8; NR], m: &[*const u8; NR],
    nsb: u32, lpr: u32, xa: *const u8, k: u32, ar: &[u32; NB]) -> [[f32; NB]; NR] {
    let (qsb, msb) = ((Bt::B * 32) as usize, (2 + 128 / Gt::G) as usize);
    let mut acc = [[0f32; NB]; NR];
    let first = lane() & !(lpr - 1);
    let mut j = lane() % lpr;
    while j < nsb {
        let ju = j as usize;
        let qj: [*const u8; NR] = core::array::from_fn(|r| q[r].add(ju * qsb));
        let mj: [*const u8; NR] = core::array::from_fn(|r| m[r].add(ju * msb));
        // the lane's next superblock on its way while this one is computed
        if j + PFD * lpr < nsb {
            unroll!(r in 2 => {
                if r < NR {
                    let nq = at!(qj, r).add((PFD * lpr) as usize * qsb);
                    prefetch_l1(nq);
                    prefetch_l1(nq.add(qsb - 1));
                    prefetch_l1(at!(mj, r).add((PFD * lpr) as usize * msb));
                }
            });
        }
        let (pp, dd) = sb_int::<Bt, Gt, NB, NR>(&qj, &mj, xa, j, ar);
        // this lane's terms: f32(P) and D * dx
        let mut pf = [[0f32; NB]; NR];
        let mut sc = [[0f32; NB]; NR];
        unroll!(b in 8 => {
            if b < NB {
                let dx = *(xa.add(at!(ar, b) as usize + k as usize + ju * 4) as *const f32);
                unroll!(r in 2 => {
                    if r < NR {
                        at_mut!(at_mut!(pf, r), b) = at!(at!(pp, r), b) as f32;
                        at_mut!(at_mut!(sc, r), b) = at!(dd, r) * dx;
                    }
                });
            }
        });
        let mut li = 0u32;
        while li < lpr {
            unroll!(r in 2 => {
                if r < NR {
                    unroll!(b in 8 => {
                        if b < NB {
                            at_mut!(at_mut!(acc, r), b) = fma(warp::shfl_idx(at!(at!(pf, r), b), first + li),
                                warp::shfl_idx(at!(at!(sc, r), b), first + li), at!(at!(acc, r), b));
                        }
                    });
                }
            });
            li += 1;
        }
        j += lpr;
    }
    acc
}

/// Lanes per weight row for an expert that `cnt` tokens share: byte 0 of `lprs` for 1 token, byte 1 for 2, byte 2 for
/// 3-4, byte 3 for 5-8. Few lanes a row = the lanes of a warp read the same activation words (cheap with many
/// rows); many lanes a row = more weight loads in flight (fast with one row). The bits do not depend on it.
#[inline(always)]
fn lpr_of(lprs: u32, cnt: u32) -> u32 {
    let c = if cnt <= 1 { 0 } else if cnt == 2 { 1 } else if cnt <= 4 { 2 } else { 3 };
    (lprs >> (8 * c)) & 0xff
}

/// Bytes of one activation row record: k int8 codes + k / 256 f32 scales.
#[inline(always)]
fn act_ld(k: u32) -> u32 {
    k + k / 64
}

/// Pairs sharing pair `p`'s expert: (is_leader, count, their tokens, their pair indices), the first M of them.
/// Warp-uniform.
#[inline(always)]
unsafe fn group<const M: usize>(ids: *const i32, p: u32, np: u32, topk: u32) -> (bool, u32, [u32; 8], [u32; 8]) {
    let e = *ids.add(p as usize);
    let mut cnt = 0u32;
    let mut tok = [0u32; 8];
    let mut prs = [0u32; 8];
    let mut leader = true;
    let mut base = 0u32;
    while base < np {
        let q = base + lane();
        let hit = q < np && *ids.add(q as usize) == e;
        let mut m = ballot(hit);
        while m != 0 {
            let bit = m.trailing_zeros();
            m &= m - 1;
            let q = base + bit;
            if q < p {
                leader = false;
            }
            // constant indices only (no local-memory array)
            unroll!(i in 8 => {
                if i < M && cnt == i as u32 {
                    tok[i] = q / topk;
                    prs[i] = q;
                }
            });
            cnt += 1;
        }
        base += 32;
    }
    (leader, cnt.min(M as u32), tok, prs)
}

#[inline(always)]
fn a64(x: u64) -> u64 {
    (x + 63) & !63
}
/// Byte offsets of gate q, gate meta, up q, up meta, down q, down meta in an expert blob (every matrix has
/// nff * hid / 256 superblocks).
#[inline(always)]
fn parts(bits: u32, group: u32, nff: u32, hid: u32) -> [u64; 6] {
    let n = nff as u64 * (hid / 256) as u64;
    let (qb, mb) = (n * (bits * 32) as u64, n * (2 + 128 / group) as u64);
    let gm = a64(qb);
    let uq = a64(gm + mb);
    let um = a64(uq + qb);
    let dq = a64(um + mb);
    let dm = a64(dq + qb);
    [0, gm, uq, um, dq, dm]
}

/// one weight row for NB activation rows.
#[inline(always)]
unsafe fn row_body<Bt: Bits, Gt: Grp, const NB: usize>(dq: *const u8, dm: *const u8, nsb: u32, lpr: u32,
    ha: *const u8, k: u32, prs: &[u32; 8]) -> [f32; 8] {
    let ar: [u32; NB] = core::array::from_fn(|b| prs[b] * act_ld(k));
    let acc = rows_dot::<Bt, Gt, NB, 1>(&[dq], &[dm], nsb, lpr, ha, k, &ar);
    let mut o = [0f32; 8];
    unroll!(b in 8 => {
        if b < NB {
            o[b] = at!(at!(acc, 0), b);
        }
    });
    o
}

// 5 tokens run the 6-token body and 7 the 8-token one (the spare slots repeat token / pair 0 and are not written);
// $m = the entry's cap on tokens per expert
macro_rules! by_cnt {
    ($f:ident, $m:expr, $bt:ty, $gt:ty, $cnt:expr, ($($a:expr),*)) => {
        match $cnt {
            1 => $f::<$bt, $gt, 1>($($a),*),
            2 if $m >= 2 => $f::<$bt, $gt, 2>($($a),*),
            3 if $m >= 4 => $f::<$bt, $gt, 3>($($a),*),
            4 if $m >= 4 => $f::<$bt, $gt, 4>($($a),*),
            5 | 6 if $m >= 8 => $f::<$bt, $gt, 6>($($a),*),
            7 | 8 if $m >= 8 => $f::<$bt, $gt, 8>($($a),*),
            _ => [0f32; 8],
        }
    };
}
macro_rules! by_fmt {
    ($f:ident, $m:expr, $bits:expr, $group:expr, $cnt:expr, $args:tt) => {
        match ($bits, $group) {
            (2, 32) => by_cnt!($f, $m, B2, G32, $cnt, $args),
            (2, 16) => by_cnt!($f, $m, B2, G16, $cnt, $args),
            (2, 8) => by_cnt!($f, $m, B2, G8, $cnt, $args),
            (3, 32) => by_cnt!($f, $m, B3, G32, $cnt, $args),
            (3, 16) => by_cnt!($f, $m, B3, G16, $cnt, $args),
            (3, 8) => by_cnt!($f, $m, B3, G8, $cnt, $args),
            (4, 32) => by_cnt!($f, $m, B4, G32, $cnt, $args),
            (4, 16) => by_cnt!($f, $m, B4, G16, $cnt, $args),
            (4, 8) => by_cnt!($f, $m, B4, G8, $cnt, $args),
            _ => [0f32; 8],
        }
    };
}

/// Activations to int8 records (canonical quantiser): per block of 256 values am = max |v|, d = am / 127,
/// id = 1 / d (0 when d is 0), code = round-to-even(v * id); `xa` [rows][k + k / 64] from `x` f32 [rows][ldx].
/// Grid (k / 256, rows), block 256 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_actq(xa: *mut u8, x: *const f32, ldx: u32, k: u32) {
    let scratch: Shared<f32> = static_shared!(glm_actq_s, f32, 32 * 4);
    let blk = bid_x() as usize;
    let r = bid_y() as usize;
    let i = blk * 256 + tid_x() as usize;
    let v = *x.add(r * ldx as usize + i);
    let am = warp::block_max(v.abs(), scratch);
    let d = am / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let q = rni(v * id);
    let rec = xa.add(r * act_ld(k) as usize);
    *rec.add(i) = q as u8;
    if tid_x() == 0 {
        *(rec.add(k as usize + blk * 4) as *mut f32) = d;
    }
}

/// Fused gate / up / SwiGLU: h[p][r] = swiglu(gate_e[r] . x[tok], up_e[r] . x[tok]) for every pair p of the leader's
/// expert e, f32 `hf` [P][nff] (quantise it with `glm_actq` for the down kernel). Gate row r and up row r are
/// neighbouring groups of `lpr` lanes (so a thread holds one matrix only: few registers), joined by one shuffle.
/// Grid (ceil(2 * nff / (warps * 32 / lpr)), np) for the largest lpr of `lprs` (blocks past the rows of a smaller one
/// exit); every lpr a power of two <= 16 that divides k / 256. M = most tokens
/// that may share an expert.
#[inline(always)]
unsafe fn gu_entry<const M: usize>(hf: *mut f32, desc: *const Desc, ids: *const i32, np: u32, topk: u32, xa: *const u8,
    k: u32, nff: u32, lprs: u32) {
    let p = bid_y();
    let e = *ids.add(p as usize);
    if e < 0 {
        return;
    }
    let d = *desc.add(e as usize);
    if d.base == 0 {
        return;
    }
    let (leader, cnt, tok, prs) = group::<M>(ids, p, np, topk);
    if !leader {
        return;
    }
    let lpr = lpr_of(lprs, cnt);
    let po = parts(d.bits, d.group, nff, k);
    let nsb = k / 256;
    let rpw = 32 / lpr;
    if bid_x() * nwarps() * rpw >= 2 * nff {
        return; // the grid is sized for the largest lpr
    }
    let vr = (bid_x() * nwarps() + warp_id()) * rpw + lane() / lpr; // even: gate row, odd: up row
    let (row, up) = (vr >> 1, (vr & 1) as usize);
    let valid = row < nff;
    let rc = row.min(nff - 1) as usize;
    let base = d.base as usize;
    let q = (base + po[2 * up] as usize + rc * nsb as usize * (d.bits * 32) as usize) as *const u8;
    let m = (base + po[2 * up + 1] as usize + rc * nsb as usize * (2 + 128 / d.group) as usize) as *const u8;
    let o = by_fmt!(row_body, M, d.bits, d.group, cnt, (q, m, nsb, lpr, xa, k, &tok));
    unroll!(b in 8 => {
        if b < M {
            let u = warp::shfl_xor(o[b], lpr);
            if (b as u32) < cnt && valid && up == 0 && lane() % lpr == 0 {
                *hf.add(prs[b] as usize * nff as usize + row as usize) = swiglu(o[b], u);
            }
        }
    });
}

/// Down GEMV for the pairs: y[p][r] = down_e[r] . h[p], f32 [P][nout]. Grid (ceil(nout / rows per block), np), rows
/// per block = warps * 32 / lpr; lpr divides nff / 256. Results are per pair and unweighted.
#[inline(always)]
unsafe fn down_entry<const M: usize>(y: *mut f32, desc: *const Desc, ids: *const i32, np: u32, topk: u32, ha: *const u8,
    nff: u32, nout: u32, lprs: u32) {
    let p = bid_y();
    let e = *ids.add(p as usize);
    if e < 0 {
        return;
    }
    let d = *desc.add(e as usize);
    if d.base == 0 {
        return;
    }
    let (leader, cnt, _tok, prs) = group::<M>(ids, p, np, topk);
    if !leader {
        return;
    }
    let lpr = lpr_of(lprs, cnt);
    let po = parts(d.bits, d.group, nff, nout);
    let nsb = nff / 256;
    let rpw = 32 / lpr;
    if bid_x() * nwarps() * rpw >= nout {
        return; // the grid is sized for the largest lpr
    }
    let row = (bid_x() * nwarps() + warp_id()) * rpw + lane() / lpr;
    let valid = row < nout;
    let rc = row.min(nout - 1) as usize;
    let base = d.base as usize;
    let dq = (base + po[4] as usize + rc * nsb as usize * (d.bits * 32) as usize) as *const u8;
    let dm = (base + po[5] as usize + rc * nsb as usize * (2 + 128 / d.group) as usize) as *const u8;
    let o = by_fmt!(row_body, M, d.bits, d.group, cnt, (dq, dm, nsb, lpr, ha, nff, &prs));
    if valid && lane() % lpr == 0 {
        unroll!(b in 8 => {
            if b < M && (b as u32) < cnt {
                *y.add(prs[b] as usize * nout as usize + row as usize) = o[b];
            }
        });
    }
}

macro_rules! entries {
    ($($m:literal: $gu:ident, $down:ident;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $gu(hf: *mut f32, desc: *const Desc, ids: *const i32, np: u32, topk: u32,
            xa: *const u8, k: u32, nff: u32, lprs: u32) {
            gu_entry::<$m>(hf, desc, ids, np, topk, xa, k, nff, lprs)
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $down(y: *mut f32, desc: *const Desc, ids: *const i32, np: u32, topk: u32,
            ha: *const u8, nff: u32, nout: u32, lprs: u32) {
            down_entry::<$m>(y, desc, ids, np, topk, ha, nff, nout, lprs)
        }
    )*};
}
entries! {
    1: glmt_gu_b1, glmt_down_b1;
    2: glmt_gu_b2, glmt_down_b2;
    4: glmt_gu_b4, glmt_down_b4;
    8: glmt_gu_b8, glmt_down_b8;
}

/// out[t * ldo + i] (= or +=) sum_k w[p] * y[p * n + i] over the token's pairs p = t * topk + k that ran here
/// (ids[p] >= 0 and the expert is on the card), `acc = fma(w, y, acc)` in k order from 0. Grid (ceil(n / 256), tokens),
/// block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glmt_combine(out: *mut f32, ldo: u32, y: *const f32, w: *const f32, desc: *const Desc,
    ids: *const i32, topk: u32, n: u32, add: u32) {
    let i = bid_x() * bdim_x() + tid_x();
    if i >= n {
        return;
    }
    let t = bid_y() as usize;
    let mut acc = 0f32;
    let mut kk = 0usize;
    while kk < topk as usize {
        let p = t * topk as usize + kk;
        let e = *ids.add(p);
        if e >= 0 && (*desc.add(e as usize)).base != 0 {
            acc = fma(*w.add(p), *y.add(p * n as usize + i as usize), acc);
        }
        kk += 1;
    }
    let o = out.add(t * ldo as usize + i as usize);
    if add != 0 { *o += acc } else { *o = acc }
}

// ---- grouped experts for prompt rows -------------------------------------------------------------------------------
//
// Many activation rows per expert: per superblock the exact integers P_s of 32 weight rows x up to 64 activation rows
// come from int8 tensor-core products (`mma.m16n8k32`, s8 x s8 -> s32; |P_s| < 2^24), then every (weight row,
// activation row) takes its `acc = fma(f32(P_s), D_s * dx_s, acc)` step, s ascending: the canonical arithmetic, the
// same bits as the decode-row kernels above.
//
// Experts are addressed through a pointer table, so a file blob and the RAM store's layout (an expert cut into 32
// slices of rows) run through one kernel: part i (gate q, gate meta, up q, up meta, down q, down meta) of weight row r
// starts at `p[i][r / rps] + (r % rps) * bytes of a row`, rps = rows a slice (nff / 32 for gate / up, nout / 32 for
// down).

/// D += A . B, int8 operands, int32 accumulators.
#[inline(always)]
fn mma_s8(d: &mut [i32; 4], a: [u32; 4], b: [u32; 2]) {
    unsafe {
        asm!("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d[0], d1 = inout(reg32) d[1], d2 = inout(reg32) d[2], d3 = inout(reg32) d[3],
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack));
    }
}

/// One expert of the pointer table (`bits` 0 = not on this card).
#[repr(C)]
pub struct GTab {
    pub p: [[u64; 32]; 6],
    pub bits: u32,
    pub group: u32,
    pub pad: u64,
}
/// One block row of a grouped launch: expert `e` for the pairs p0 .. p0 + cnt (cnt <= 64).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GJob {
    pub e: u32,
    pub p0: u32,
    pub cnt: u32,
    pub pad: u32,
}

/// Pitch of a [rows][256] int8 tile; offsets of the weight tile [32], the activation tile [64], D [32], the
/// activation steps [64][24] and the up values [64][16] in the dynamic shared memory.
const GP: u32 = 272;
const G_X: u32 = 32 * GP;
const G_D: u32 = G_X + 64 * GP;
const G_DX: u32 = G_D + 128;
const G_U: u32 = G_DX + 64 * 24 * 4;
pub const GG_SMEM: u32 = G_U + 64 * 16 * 4;

/// `DOWN` false: gate and up rows bid_x * 16 .. + 16 of the job's expert for its pairs, h = swiglu(gate, up) to
/// `out` f32 [pairs][nrow]; the activation row of pair p is record arow[p] of `xa`.
/// `DOWN` true: down rows bid_x * 32 .. + 32, y to `out` f32 [pairs][nrow]; the activation row of pair p is record p.
#[inline(always)]
unsafe fn g_body<Bt: Bits, Gt: Grp, const DOWN: bool>(out: *mut f32, tab: *const GTab, job: GJob, arow: *const u32, xa: *const u8,
    k: u32, nrow: u32, rps: u32) {
    let sm: Shared<u8> = dyn_base();
    let t = tid_x();
    let l = lane();
    let wn = warp_id();
    let nsb = k / 256;
    let ld = act_ld(k) as usize;
    let (qsb, msb) = ((Bt::B * 32) as usize, (2 + 128 / Gt::G) as usize);
    // the weight row this thread decodes a quarter of
    let wr = t >> 2;
    let qd = t & 3;
    let (part, rr) = if DOWN { (2usize, bid_x() * 32 + wr) } else { ((wr >> 4) as usize, bid_x() * 16 + (wr & 15)) };
    let rv = if rr < nrow { rr } else { nrow - 1 };
    let sl = (rv / rps) as usize;
    let rin = (rv % rps) as usize * nsb as usize;
    let qrow = ((*tab).p[2 * part][sl] as usize + rin * qsb) as *const u8;
    let mrow = ((*tab).p[2 * part + 1][sl] as usize + rin * msb) as *const u8;
    // activation records of the 8 rows whose tile chunks this thread copies, and the steps of all rows
    let mut ar = [0u32; 8];
    unroll!(i in 8 => {
        let row = (t + 128 * i as u32) >> 4;
        ar[i] = if row < job.cnt { if DOWN { job.p0 + row } else { *arow.add((job.p0 + row) as usize) } } else { 0 };
    });
    let dxs = sm.byte_add(G_DX).cast::<f32>();
    let mut i = t;
    while i < 64 * nsb {
        let (row, s) = (i / nsb, i % nsb);
        let v = if row < job.cnt {
            let a = if DOWN { job.p0 + row } else { *arow.add((job.p0 + row) as usize) };
            *(xa.add(a as usize * ld + k as usize + s as usize * 4) as *const f32)
        } else {
            0.0
        };
        dxs.set(row * 24 + s, v);
        i += 128;
    }
    let dsm = sm.byte_add(G_D).cast::<f32>();
    let g = l >> 2;
    let t4 = l & 3;
    let mut facc = [[0f32; 4]; 4];
    let mut s = 0u32;
    while s < nsb {
        // activation tile: 64 rows x 256 codes
        unroll!(i in 8 => {
            let ci = t + 128 * i as u32;
            let (row, ch) = (ci >> 4, ci & 15);
            let d = sm.byte_add(G_X + row * GP + ch * 16).addr();
            if row < job.cnt {
                cp_async_16(d, xa.add(ar[i] as usize * ld + (s * 256 + ch * 16) as usize));
            } else {
                cp_async_16_zfill(d, xa, 0);
            }
        });
        cp_async_commit();
        // weight tile: this thread's 64 weights of row wr as int8 = sc * (q - 2^(B-1))
        let (d, cs) = ld_meta::<Gt>(mrow.add(s as usize * msb));
        let qp = qrow.add(s as usize * qsb);
        let kk = if Bt::CPK == 4 { qd >> 1 } else { qd };
        let pl = qp.add(kk as usize * 32) as *const u32;
        let (w0, w1) = (ldg_nc_v4(pl), ldg_nc_v4(pl.add(4)));
        let w = [w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3]];
        let mut h = [0u32; 8];
        if Bt::B == 3 {
            let hp = qp.add(64) as *const u32;
            let (h0, h1) = (ldg_nc_v4(hp), ldg_nc_v4(hp.add(4)));
            h = [h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]];
        }
        let wpg = 8 / Gt::NG;
        unroll!(j in 2 => {
            let c = 2 * qd + j as u32;
            let ci = (c as usize) % Bt::CPK;
            unroll!(mm in 8 => {
                let s8 = Bt::q(w[mm], ci, h[mm], c).wrapping_add(Bt::BIAS) ^ 0x8080_8080;
                let scl = sc_of(Gt::code(&cs, c, mm / wpg));
                let b0 = ((s8 as i8) as i32 * scl) as u32 & 0xff;
                let b1 = (((s8 >> 8) as i8) as i32 * scl) as u32 & 0xff;
                let b2 = (((s8 >> 16) as i8) as i32 * scl) as u32 & 0xff;
                let b3 = (((s8 >> 24) as i8) as i32 * scl) as u32 & 0xff;
                sm.byte_add(wr * GP + c * 32 + mm as u32 * 4).cast::<u32>().st(b0 | b1 << 8 | b2 << 16 | b3 << 24);
            });
        });
        if qd == 0 {
            dsm.set(wr, d);
        }
        cp_async_wait_all();
        sync_threads();
        let mut ia = [[0i32; 4]; 4];
        unroll!(ks in 8 => {
            let bfr = ldmatrix_x2(sm.byte_add((wn * 8 + (l & 7)) * GP + (ks as u32 * 2 + ((l >> 3) & 1)) * 16).addr());
            unroll!(mt in 4 => {
                if (mt as u32) * 16 < job.cnt {
                    let af = ldmatrix_x4(sm.byte_add(G_X + (mt as u32 * 16 + (l & 15)) * GP + (ks as u32 * 2 + (l >> 4)) * 16).addr());
                    mma_s8(&mut ia[mt], af, bfr);
                }
            });
        });
        let d0 = dsm.at(wn * 8 + 2 * t4);
        let d1 = dsm.at(wn * 8 + 2 * t4 + 1);
        unroll!(mt in 4 => {
            let xa0 = dxs.at((mt as u32 * 16 + g) * 24 + s);
            let xa1 = dxs.at((mt as u32 * 16 + g + 8) * 24 + s);
            facc[mt][0] = fma(ia[mt][0] as f32, d0 * xa0, facc[mt][0]);
            facc[mt][1] = fma(ia[mt][1] as f32, d1 * xa0, facc[mt][1]);
            facc[mt][2] = fma(ia[mt][2] as f32, d0 * xa1, facc[mt][2]);
            facc[mt][3] = fma(ia[mt][3] as f32, d1 * xa1, facc[mt][3]);
        });
        sync_threads();
        s += 1;
    }
    if DOWN {
        unroll!(mt in 4 => {
            unroll!(half in 2 => {
                let act = mt as u32 * 16 + g + half as u32 * 8;
                let row = bid_x() * 32 + wn * 8 + 2 * t4;
                if act < job.cnt && row < nrow {
                    let o = out.add((job.p0 + act) as usize * nrow as usize + row as usize);
                    *o = facc[mt][half * 2];
                    *o.add(1) = facc[mt][half * 2 + 1];
                }
            });
        });
    } else {
        let us = sm.byte_add(G_U).cast::<f32>();
        let wcol = (wn & 1) * 8 + 2 * t4;
        if wn >= 2 {
            unroll!(mt in 4 => {
                unroll!(half in 2 => {
                    let act = mt as u32 * 16 + g + half as u32 * 8;
                    us.set(act * 16 + wcol, facc[mt][half * 2]);
                    us.set(act * 16 + wcol + 1, facc[mt][half * 2 + 1]);
                });
            });
        }
        sync_threads();
        if wn < 2 {
            unroll!(mt in 4 => {
                unroll!(half in 2 => {
                    let act = mt as u32 * 16 + g + half as u32 * 8;
                    let row = bid_x() * 16 + wcol;
                    if act < job.cnt && row < nrow {
                        let o = out.add((job.p0 + act) as usize * nrow as usize + row as usize);
                        *o = swiglu(facc[mt][half * 2], us.at(act * 16 + wcol));
                        *o.add(1) = swiglu(facc[mt][half * 2 + 1], us.at(act * 16 + wcol + 1));
                    }
                });
            });
        }
    }
}

macro_rules! g_fmt {
    ($down:literal, $bits:expr, $group:expr, ($($a:expr),*)) => {
        match ($bits, $group) {
            (2, 32) => g_body::<B2, G32, $down>($($a),*),
            (2, 16) => g_body::<B2, G16, $down>($($a),*),
            (2, 8) => g_body::<B2, G8, $down>($($a),*),
            (3, 32) => g_body::<B3, G32, $down>($($a),*),
            (3, 16) => g_body::<B3, G16, $down>($($a),*),
            (3, 8) => g_body::<B3, G8, $down>($($a),*),
            (4, 32) => g_body::<B4, G32, $down>($($a),*),
            (4, 16) => g_body::<B4, G16, $down>($($a),*),
            (4, 8) => g_body::<B4, G8, $down>($($a),*),
            _ => {}
        }
    };
}

/// Grouped gate / up / SwiGLU: hf f32 [pairs][nff]. grid = (nff / 16, jobs), block = 128, smem = GG_SMEM.
/// `xa` = activation records [rows][k + k / 64], `arow` u32 [pairs] = record of each pair, rps = nff / 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glmt_ggu(hf: *mut f32, tab: *const GTab, jobs: *const GJob, arow: *const u32, xa: *const u8, k: u32,
    nff: u32, rps: u32) {
    let job = *jobs.add(bid_y() as usize);
    let tb = tab.add(job.e as usize);
    g_fmt!(false, (*tb).bits, (*tb).group, (hf, tb, job, arow, xa, k, nff, rps));
}
/// Grouped down: y f32 [pairs][nout] from the records `ha` [pairs][nff + nff / 64] (pair p = record p).
/// grid = (nout / 32, jobs), block = 128, smem = GG_SMEM, rps = nout / 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glmt_gdown(y: *mut f32, tab: *const GTab, jobs: *const GJob, ha: *const u8, nff: u32, nout: u32,
    rps: u32) {
    let job = *jobs.add(bid_y() as usize);
    let tb = tab.add(job.e as usize);
    g_fmt!(true, (*tb).bits, (*tb).group, (y, tb, job, core::ptr::null(), ha, nff, nout, rps));
}
