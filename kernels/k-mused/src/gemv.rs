//! NVFP4 W4A16 small-M GEMM for the drafter's 16..64 rows (one weight pass for all rows of a step). Ported from
//! k-muse's muse_gemv416 (m <= 16) with up to 8 B tiles: a warp holds 16 weight rows as the bf16 m16n8k16 A operand
//! (e2m1 codes -> exact bf16, the e4m3 block scale applied in f32 to each k16 product), the rows of x the B operand
//! (8 a tile, x f32 rounded to bf16). Weights and scales go global -> shared by cp.async in rounds of 4 k64 steps
//! (double buffered). Every row of x is computed alone: the same bits whatever the other rows are.
use kcommon::mma::{cp_async_16, cp_async_16_zfill, cp_async_commit, cp_async_wait, mma_bf16_16816};
use kcommon::*;

const NT: usize = 8; // B tiles of 8 rows: m <= 64

#[inline(always)]
fn e4m3(b: u32) -> f32 {
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

/// Two e2m1 code bytes (b0 in bits 0..7, b1 in bits 8..15) -> two bf16x2 words (exact e2m1 values, no scale).
#[inline(always)]
fn e2m1x4_bf16(w: u32) -> (u32, u32) {
    let sel = w & 0x7777;
    let (lo, hi): (u32, u32);
    unsafe {
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, {s};", d = out(reg32) lo, a = in(reg32) 0xC080_0000u32, b = in(reg32) 0xC080_4000u32,
            s = in(reg32) sel, options(pure, nomem, nostack));
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, {s};", d = out(reg32) hi, a = in(reg32) 0x3F3F_3F00u32, b = in(reg32) 0x4040_4040u32,
            s = in(reg32) sel, options(pure, nomem, nostack));
    }
    let (x, y): (u32, u32);
    unsafe {
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, 0x5140;", d = out(reg32) x, a = in(reg32) lo, b = in(reg32) hi, options(pure, nomem, nostack));
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, 0x7362;", d = out(reg32) y, a = in(reg32) lo, b = in(reg32) hi, options(pure, nomem, nostack));
    }
    (x | ((w & 0x8) << 12) | ((w & 0x80) << 24), y | ((w & 0x800) << 4) | ((w & 0x8000) << 16))
}

#[inline(always)]
fn lds_u8(a: u32) -> u32 {
    let v: u32;
    unsafe {
        core::arch::asm!("ld.shared.u8 {v}, [{a}];", v = out(reg32) v, a = in(reg32) a, options(readonly, nostack));
    }
    v
}

#[inline(always)]
fn prmt(a: u32, b: u32, s: u32) -> u32 {
    let d: u32;
    unsafe {
        core::arch::asm!("prmt.b32 {d}, {a}, {b}, {s};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b, s = in(reg32) s,
            options(pure, nomem, nostack));
    }
    d
}

/// y[tok][row] (ldy) = x[tok] . W[row] * ws[row] for tok < m <= 64, or with ksplit > 1 part[z][tok][n] (the z-th K
/// range; mused_gemv4_red adds them in order). W NVFP4: codes [n][k/2], e4m3 block scales [n][k/16] row-major,
/// per-row f32 ws. k % 64 == 0. grid (ceil(n / 128), ksplit), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_gemv4(y: *mut f32, ldy: u32, part: *mut f32, x: *const f32, ldx: u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    if t * 16 >= n {
        return;
    }
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let nrt = kst.div_ceil(4);
    let s0 = 4 * (z * nrt / ksplit);
    let s1 = (4 * ((z + 1) * nrt / ksplit)).min(kst);
    let kb2 = (k >> 1) as usize;
    let kb16 = (k >> 4) as usize;
    let nt = m.div_ceil(8);
    // this lane's x row of each B tile (clamped to row 0 past m; its products are dropped)
    let mut xr = [x; NT];
    unroll!(q in 8 => {
        let row = 8 * q as u32 + g;
        xr[q] = x.add(if row < m { row } else { 0 } as usize * ldx as usize + 2 * t4 as usize);
    });
    let sm = static_shared!(mg4_sm, u8, 8 * 2 * 2304).addr() + warp_id() * 2 * 2304;
    let wrow = w.add((t * 16) as usize * kb2);
    let srow = sw.add((t * 16) as usize * kb16);
    let issue = |st: u32, ns: u32, buf: u32| {
        let base = sm + buf * 2304;
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            if (cc >> 1) < ns {
                unsafe {
                    cp_async_16(base + row * 128 + ((cc ^ (row & 7)) << 4), wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
                }
            }
        });
        if l < 16 {
            unsafe {
                cp_async_16_zfill(base + 2048 + l * 16, srow.add(l as usize * kb16 + (st * 4) as usize), 4 * ns);
            }
        }
        cp_async_commit();
    };
    let selb = t4 | ((t4 + 4) << 4);
    let mut d = [[0.0f32; 4]; NT];
    let nround = (s1 - s0).div_ceil(4);
    if nround > 0 {
        issue(s0, (s1 - s0).min(4), 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let ns = (s1 - st).min(4);
        let buf = r & 1;
        if r + 1 < nround {
            issue(st + 4, (s1 - st - 4).min(4), buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_warp();
        let base = sm + buf * 2304;
        let mut j = 0;
        while j < 4 * ns {
            let og = base + g * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let og8 = base + (g + 8) * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let (ga, gb): (u32, u32);
            let (ha, hb): (u32, u32);
            unsafe {
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ga, b = out(reg32) gb, p = in(reg32) og,
                    options(readonly, nostack));
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ha, b = out(reg32) hb, p = in(reg32) og8,
                    options(readonly, nostack));
            }
            let (a0, a2) = e2m1x4_bf16(prmt(ga, gb, selb));
            let (a1, a3) = e2m1x4_bf16(prmt(ha, hb, selb));
            let a = [a0, a1, a2, a3];
            let sg = e4m3(lds_u8(base + 2048 + g * 16 + j));
            let sg8 = e4m3(lds_u8(base + 2048 + (g + 8) * 16 + j));
            let kk = ((st * 64) + 16 * j) as usize;
            unroll!(q in 8 => {
                if (q as u32) < nt {
                    let p = xr[q].add(kk);
                    let b = [bf16::pack2(*p, *p.add(1)), bf16::pack2(*p.add(8), *p.add(9))];
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, b);
                    d[q][0] += sg * tt[0];
                    d[q][1] += sg * tt[1];
                    d[q][2] += sg8 * tt[2];
                    d[q][3] += sg8 * tt[3];
                }
            });
            j += 1;
        }
        sync_warp();
        r += 1;
    }
    let ra = t * 16 + g;
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m && row < n {
            unsafe {
                if ksplit == 1 {
                    *y.add((tok * ldy + row) as usize) = v * *ws.add(row as usize);
                } else {
                    *part.add(((z * m + tok) * n + row) as usize) = v;
                }
            }
        }
    };
    unroll!(q in 8 => {
        if (q as u32) < nt {
            let tb = 8 * q as u32 + 2 * t4;
            put(tb, ra, d[q][0]);
            put(tb + 1, ra, d[q][1]);
            put(tb, ra + 8, d[q][2]);
            put(tb + 1, ra + 8, d[q][3]);
        }
    });
}

/// y[tok][c] (ldy) = (sum over z of part[z][tok][c], in order) * ws[c]. grid ceil(m * n / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mused_gemv4_red(y: *mut f32, ldy: u32, part: *const f32, ksplit: u32, m: u32, n: u32,
    ws: *const f32) {
    let i = bid_x() * 256 + tid_x();
    if i >= m * n {
        return;
    }
    let tok = i / n;
    let c = i - tok * n;
    let mut s = 0.0f32;
    let mut zz = 0;
    while zz < ksplit {
        s += *part.add(((zz * m + tok) * n + c) as usize);
        zz += 1;
    }
    *y.add((tok * ldy + c) as usize) = s * *ws.add(c as usize);
}
