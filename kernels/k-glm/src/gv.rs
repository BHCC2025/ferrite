//! FP8 dense for decode rows (m <= 16) with the products of `glm_gemm8` bit for bit, and a load schedule built for few
//! rows: every warp owns one n8 tile (8 weight rows) and streams them through its own ring of `VST` cp.async stages,
//! with warp barriers only (no block barrier), so the bytes in flight grow with the stage count instead of being fixed at
//! three 64-byte stages a weight row.
//!
//! Why the bits are those of `glm_gemm8`: an output element is the same chain of `mma.m16n8k16` steps over k in the
//! same order, and every step gets the same fragments. B: lane (r8, c8) = (lane / 4, lane % 4) dequantises the same 16
//! raw bytes (weight row n0 + r8, k chunk c8) with the same scale into the same bf16 tile layout (pitch `PITCH`), read
//! by the same `ldmatrix_x2`. A: the rows below m staged as the 64-k chunks of the stage, read as the standard
//! m16n8k16 A fragment (`ldmatrix_x4` of glm_gemm8 gives a0 = A[g][2t..], a1 = A[g + 8][2t..], a2 = A[g][8 + 2t..],
//! a3 = A[g + 8][8 + 2t..]); rows m and above are +0 as glm_gemm8's zero-filled rows.
use super::*;

/// Stages a warp keeps in flight (+1 being read), warps a block.
const VST: u32 = 8;
const VW: u32 = 4;
/// Raw weight bytes of a stage: 8 rows x 64 (lane l's 16 bytes at l * 16).
const VRAW: u32 = 8 * BK;
const VTILE: u32 = 8 * PITCH;

/// Dynamic shared memory of `glm_gemv8` for m rows (m <= 16).
pub const fn gemv8_smem(m: u32) -> u32 {
    VW * (VST * (VRAW + m * 2 * BK) + 2 * VTILE)
}
/// Output columns a block of `glm_gemv8`.
pub const GEMV8_COLS: u32 = 8 * VW;

/// Stage `kt` of one warp: its 8 weight rows' 64 bytes, and the A rows below m (64 bf16 each).
#[inline(always)]
unsafe fn v_load(raw: Shared<u8>, ast: Shared<u8>, a: *const u16, w8: *const u8, m: u32, n: u32, k: u32, lda: u32, m0: u32,
    n0: u32, kt: u32) {
    let l = lane();
    let gr = n0 + (l >> 2);
    let d = raw.byte_add(l * 16).addr();
    if gr < n {
        cp_async_16(d, w8.add(gr as usize * k as usize + (kt * BK + (l & 3) * 16) as usize));
    } else {
        cp_async_16_zfill(d, w8, 0);
    }
    // A: rows m0 .. m0 + mr, 8 chunks of 16 bytes a row
    let mr = (m - m0).min(16);
    let mut i = l;
    while i < mr * 8 {
        let r = i >> 3;
        let c = i & 7;
        cp_async_16(ast.byte_add(r * 2 * BK + c * 16).addr(), a.add((m0 + r) as usize * lda as usize + (kt * BK + c * 8) as usize) as *const u8);
        i += 32;
    }
}

/// c[m][n] bf16 = a[m][k] bf16 . W^T, W = E4M3 [n][k] with one f32 scale per 128 x 128 block; the bits of glm_gemm8.
/// grid = (ceil(n / GEMV8_COLS), ceil(m / 16)), block = 32 * VW, smem = gemv8_smem(min(m, 16)). k % 128 == 0, n even.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_gemv8(c: *mut u16, a: *const u16, w8: *const u8, scale: *const f32, m: u32, n: u32, k: u32,
    lda: u32, ldc: u32) {
    let wn = warp_id();
    let n0 = bid_x() * GEMV8_COLS + wn * 8;
    if n0 >= n {
        return;
    }
    let m0 = bid_y() * 16;
    let mr = (m - m0).min(16);
    let l = lane();
    let mrs = m.min(16);
    let stage = VRAW + mrs * 2 * BK;
    let wbase: Shared<u8> = dyn_base::<u8>().byte_add(wn * (VST * stage + 2 * VTILE));
    let tiles = wbase.byte_add(VST * stage);
    let ktiles = k / BK;
    let (r8, c8) = (l >> 2, l & 3);
    let gr = n0 + r8;
    let live = gr < n;
    let srow = scale.add(if live { (gr / 128) as usize * (k / 128) as usize } else { 0 });
    let mut acc = [0.0f32; 4];
    let mut s = 0;
    while s < VST - 1 {
        if s < ktiles {
            let st = wbase.byte_add(s * stage);
            v_load(st, st.byte_add(VRAW), a, w8, m, n, k, lda, m0, n0, s);
        }
        cp_async_commit();
        s += 1;
    }
    let g = l >> 2;
    let t4 = l & 3;
    let mut kt = 0;
    while kt < ktiles {
        cp_async_wait::<{ VST - 2 }>();
        sync_warp();
        let pf = kt + VST - 1;
        if pf < ktiles {
            let st = wbase.byte_add((pf % VST) * stage);
            v_load(st, st.byte_add(VRAW), a, w8, m, n, k, lda, m0, n0, pf);
        }
        cp_async_commit();
        let st = wbase.byte_add((kt % VST) * stage);
        let ast = st.byte_add(VRAW);
        let sc = if live { *srow.add(((kt * BK + c8 * 16) / 128) as usize) } else { 0.0 };
        let rw: [u32; 4] = <[u32; 4] as SmemIo>::lds(st.byte_add(l * 16).addr());
        let wb = tiles.byte_add((kt & 1) * VTILE);
        let mut o = [0u32; 8];
        unroll!(i in 4 => {
            let v = cvt_e4m3x4(rw[i]);
            o[2 * i] = bf16::pack2(v[0] * sc, v[1] * sc);
            o[2 * i + 1] = bf16::pack2(v[2] * sc, v[3] * sc);
        });
        <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32).addr(), [o[0], o[1], o[2], o[3]]);
        <[u32; 4] as SmemIo>::sts(wb.byte_add(r8 * PITCH + c8 * 32 + 16).addr(), [o[4], o[5], o[6], o[7]]);
        sync_warp();
        unroll!(ks in 4 => {
            let kc2 = ks as u32 * 2;
            let bfr = ldmatrix_x2(wb.byte_add((l & 7) * PITCH + (kc2 + ((l >> 3) & 1)) * 16).addr());
            // A fragment: row g / g + 8, k = 16 ks + 2 t4 (+ 8)
            let ka = (ks as u32 * 16 + 2 * t4) * 2;
            let lo = if g < mr { <u32 as SmemIo>::lds(ast.byte_add(g * 2 * BK + ka).addr()) } else { 0 };
            let lo8 = if g < mr { <u32 as SmemIo>::lds(ast.byte_add(g * 2 * BK + ka + 16).addr()) } else { 0 };
            let hi = if g + 8 < mr { <u32 as SmemIo>::lds(ast.byte_add((g + 8) * 2 * BK + ka).addr()) } else { 0 };
            let hi8 = if g + 8 < mr { <u32 as SmemIo>::lds(ast.byte_add((g + 8) * 2 * BK + ka + 16).addr()) } else { 0 };
            mma_bf16_16816(&mut acc, [lo, hi, lo8, hi8], bfr);
        });
        kt += 1;
    }
    cp_async_wait_all();
    unroll!(half in 2 => {
        let row = m0 + g + half as u32 * 8;
        let col = n0 + 2 * t4;
        if row < m && col < n {
            *(c.add(row as usize * ldc as usize + col as usize) as *mut u32) = bf16::pack2(acc[half * 2], acc[half * 2 + 1]);
        }
    });
}
