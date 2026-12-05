//! CPU-native layout of one NVFP4 expert and of its quantised activations.
//!
//! Weight row of nb 16-blocks (gate / up: nb 128, down: nb 32), C = nb / 32 blocks per GPU lane:
//! groups gi = lg * C + c (lg 0..4, c 0..C) of the 8 blocks base = 32 c + 8 lg + k (k 0..8), so a group's 8 block
//! terms are GPU lanes 8 lg .. 8 lg + 7 for lane step c. A group is 64 code bytes: A = bytes 0..4 of blocks k 0..7
//! (4 each, at 4 k), B = bytes 4..8 of the same blocks (checkpoint byte order: element 2i in the low nibble of byte
//! i, 2i + 1 in the high nibble). Then madd(maddubs(A lo) + maddubs(A hi) + maddubs(B lo) + maddubs(B hi)) puts
//! block k in int32 lane k. The row scales follow its codes: group gi's 8 e4m3 bytes in order k.
//! Expert = gate / up rows interleaved (gate j, up j for j 0..512) then the 2048 down rows.
//!
//! Activation row (per expert projection, it depends on the input scale): per group 192 bytes: A lo | A hi | B lo |
//! B hi (32 i8 each: twice the e2m1 value of the element under the matching weight nibble), then
//! 12 * sum of the block's 16 values (8 x i32, order k), then sv * 0.25 (8 x f32, order k).
use crate::quant::{quant16, Rcp};

pub const D: usize = 2048;
pub const F: usize = 512;
pub const GU_NB: usize = D / 16; // 128
pub const DN_NB: usize = F / 16; // 32
pub const GU_ROW: usize = GU_NB * 8 + GU_NB; // 1152
pub const DN_ROW: usize = DN_NB * 8 + DN_NB; // 288
pub const GU_BYTES: usize = 2 * F * GU_ROW;
pub const DN_BYTES: usize = D * DN_ROW;
pub const EXPERT_BYTES: usize = GU_BYTES + DN_BYTES; // 1,769,472 (+ 24 B of scalars kept in ExpertCpu)
pub const GRP_ACT: usize = 192;
pub const GU_ACT: usize = GU_NB / 8 * GRP_ACT; // 3072
pub const DN_ACT: usize = DN_NB / 8 * GRP_ACT; // 768


/// Pack one weight row: codes [nb * 8] (checkpoint order), scales [nb] -> out [nb * 9].
pub fn pack_row(codes: &[u8], scales: &[u8], nb: usize, out: &mut [u8]) {
    let c_n = nb / 32;
    for lg in 0..4 {
        for c in 0..c_n {
            let gi = lg * c_n + c;
            let base = 32 * c + 8 * lg;
            for k in 0..8 {
                let src = &codes[(base + k) * 8..(base + k) * 8 + 8];
                out[gi * 64 + 4 * k..gi * 64 + 4 * k + 4].copy_from_slice(&src[..4]);
                out[gi * 64 + 32 + 4 * k..gi * 64 + 32 + 4 * k + 4].copy_from_slice(&src[4..]);
                out[nb * 8 + gi * 8 + k] = scales[base + k];
            }
        }
    }
}

/// Pack one expert from checkpoint tensors (gate / up codes [512][1024], scales [512][128], down codes [2048][256],
/// scales [2048][32]) into out [EXPERT_BYTES].
pub fn pack_expert(g_c: &[u8], g_s: &[u8], u_c: &[u8], u_s: &[u8], d_c: &[u8], d_s: &[u8], out: &mut [u8]) {
    assert!(out.len() >= EXPERT_BYTES);
    for j in 0..F {
        pack_row(&g_c[j * 1024..(j + 1) * 1024], &g_s[j * 128..(j + 1) * 128], GU_NB, &mut out[(2 * j) * GU_ROW..]);
        pack_row(&u_c[j * 1024..(j + 1) * 1024], &u_s[j * 128..(j + 1) * 128], GU_NB, &mut out[(2 * j + 1) * GU_ROW..]);
    }
    let dn = &mut out[GU_BYTES..];
    for col in 0..D {
        pack_row(&d_c[col * 256..(col + 1) * 256], &d_s[col * 32..(col + 1) * 32], DN_NB, &mut dn[col * DN_ROW..]);
    }
}

/// Quantise and pack one activation row of nb blocks (values already rounded to bf16) into out [nb / 8 * 192].
pub fn pack_act(f: &[f32], nb: usize, rc: &Rcp, out: &mut [u8]) {
    let c_n = nb / 32;
    for b in 0..nb {
        let (q, _sb, sv) = quant16(&f[b * 16..b * 16 + 16], rc);
        let c = b / 32;
        let lg = (b % 32) / 8;
        let k = b % 8;
        let gi = lg * c_n + c;
        let g = &mut out[gi * GRP_ACT..(gi + 1) * GRP_ACT];
        let mut s = 0i32;
        for i in 0..4 {
            g[4 * k + i] = q[2 * i] as u8; // A lo: byte i low nibble = element 2i
            g[32 + 4 * k + i] = q[2 * i + 1] as u8; // A hi
            g[64 + 4 * k + i] = q[8 + 2 * i] as u8; // B lo: byte 4 + i = elements 8 + 2i (low), 9 + 2i (high)
            g[96 + 4 * k + i] = q[8 + 2 * i + 1] as u8; // B hi
        }
        for v in q {
            s += v as i32;
        }
        g[128 + 4 * k..132 + 4 * k].copy_from_slice(&(12 * s).to_le_bytes());
        g[160 + 4 * k..164 + 4 * k].copy_from_slice(&(sv * 0.25).to_le_bytes());
    }
}


/// Inverse of [`pack_row`]: packed row [nb * 9] -> checkpoint codes [nb * 8] and scales [nb].
/// Block b: c = b / 32, lg = (b % 32) / 8, k = b % 8, gi = lg * (nb / 32) + c;
/// codes[8 b .. 8 b + 4] = row[64 gi + 4 k ..], codes[8 b + 4 .. 8 b + 8] = row[64 gi + 32 + 4 k ..], scale[b] = row[8 nb + 8 gi + k].
pub fn unpack_row(row: &[u8], nb: usize, codes: &mut [u8], scales: &mut [u8]) {
    let c_n = nb / 32;
    for b in 0..nb {
        let (c, lg, k) = (b / 32, (b % 32) / 8, b % 8);
        let gi = lg * c_n + c;
        codes[8 * b..8 * b + 4].copy_from_slice(&row[gi * 64 + 4 * k..gi * 64 + 4 * k + 4]);
        codes[8 * b + 4..8 * b + 8].copy_from_slice(&row[gi * 64 + 32 + 4 * k..gi * 64 + 32 + 4 * k + 4]);
        scales[b] = row[nb * 8 + gi * 8 + k];
    }
}

/// Index of scale (row r, block b) in fe-fp4's tiled scale layout (rows % 128 == 0, kb % 8 == 0; = fe-q4 tile_scales).
pub fn tiled(r: usize, b: usize, kb: usize) -> usize {
    ((r >> 7) * (kb >> 3) + (b >> 3)) * 1024 + (r & 127) * 8 + (b & 7)
}

/// One expert in the card's formats (fe-q4 Experts): gu_c [1024 rows: gate 0..512, up 512..1024][1024 B],
/// gu_s row-major [1024][128] (decode kernels q4f_moe_gu / gu_g), gu_st tiled [1024][128] (fe-fp4 prompt GEMMs),
/// dn_c [2048][256], dn_s row-major [2048][32], dn_st tiled [2048][32].
pub struct CardExpert {
    pub gu_c: Vec<u8>,
    pub gu_s: Vec<u8>,
    pub gu_st: Vec<u8>,
    pub dn_c: Vec<u8>,
    pub dn_s: Vec<u8>,
    pub dn_st: Vec<u8>,
}

/// Reference for the card's unpack kernel: packed expert (EXPERT_BYTES, this module's layout) -> card format.
/// Packed gate / up row 2 j = gate j -> card row j; 2 j + 1 = up j -> card row 512 + j; down row col -> card row col.
pub fn card_expert(p: &[u8]) -> CardExpert {
    let mut x = CardExpert { gu_c: vec![0; 2 * F * GU_NB * 8], gu_s: vec![0; 2 * F * GU_NB], gu_st: vec![0; 2 * F * GU_NB],
        dn_c: vec![0; D * DN_NB * 8], dn_s: vec![0; D * DN_NB], dn_st: vec![0; D * DN_NB] };
    let mut sc = [0u8; GU_NB];
    for r in 0..2 * F {
        let card = if r % 2 == 0 { r / 2 } else { F + r / 2 };
        unpack_row(&p[r * GU_ROW..(r + 1) * GU_ROW], GU_NB, &mut x.gu_c[card * GU_NB * 8..(card + 1) * GU_NB * 8], &mut sc);
        for b in 0..GU_NB {
            x.gu_s[card * GU_NB + b] = sc[b];
            x.gu_st[tiled(card, b, GU_NB)] = sc[b];
        }
    }
    let dn = &p[GU_BYTES..];
    for r in 0..D {
        unpack_row(&dn[r * DN_ROW..(r + 1) * DN_ROW], DN_NB, &mut x.dn_c[r * DN_NB * 8..(r + 1) * DN_NB * 8], &mut sc[..DN_NB]);
        for b in 0..DN_NB {
            x.dn_s[r * DN_NB + b] = sc[b];
            x.dn_st[tiled(r, b, DN_NB)] = sc[b];
        }
    }
    x
}
