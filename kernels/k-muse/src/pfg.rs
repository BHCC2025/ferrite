//! musev: W4A16 NVFP4 GEMM for prompt rows (fe-muse `MUSE_PFG`, prefill qkvg / o): the bits of k-q4f's
//! q4f_gemv_f4_x1 for every row, as a tiled GEMM.
//!
//! q4f_gemv_f4_x1 is a GEMV: a CTA = 32 rows, every warp reloads its rows of x (f32) for each 16 weight columns, so a
//! 1024-row prompt piece reads x from L2 about n / 16 times (5 ms a call for qkvg). Here a CTA = 64 rows x 128
//! columns: x (bf16, packed once by muse_x_bf16 = bf16::pack2, q4f's X1 rounding) and the NVFP4 codes / block
//! scales are staged by cp.async per k64 step (3 stages), each read from L2 n / 128 resp. rows / 64 times.
//!
//! Same arithmetic, element for element: each weight 16-block is dequantised exactly to bf16 (e2m1 x e4m3 has <= 6
//! significant bits); every k16 is its own m16n8k16 (A = 16 weight columns, B = 8 rows) with a zero accumulator and
//! q4f's k placement (lane t holds k 16t + 4q .. 16t + 4q + 3 of the 64-step, q = 0..3), then d += tt in (k64 step,
//! q) order. q4f's ks warps a column tile split K into ks contiguous parts and add the parts in order
//! (d0 + d1 + ...); here the CTA walks the parts in order with a fresh `cur` each and folds tot = tot + cur at
//! every part end. Then y = ws[col] * (scale * tot).
use super::*;

const PM: u32 = 64; // rows a CTA
const PN: u32 = 128; // weight columns a CTA
const XS: u32 = PM * 128; // x stage bytes: [64 rows][64 k] bf16
const CS: u32 = PN * 32; // codes stage bytes: [128 cols][32 B]
const SS: u32 = PN * 4; // block scales stage bytes: [128 cols][4]
const STB: u32 = XS + CS + SS;
/// dynamic shared memory of muse_pf416 (3 stages)
pub const PF416_SMEM: u32 = 3 * STB;

#[inline(always)]
fn e4m3_h2(b: u32) -> u32 {
    let r: u32;
    unsafe {
        core::arch::asm!("{{\n\t.reg .b16 src;\n\tcvt.u16.u32 src, {v};\n\tcvt.rn.f16x2.e4m3x2 {r}, src;\n\t}}", r = out(reg32) r,
            v = in(reg32) (b & 0xff) | ((b & 0xff) << 8), options(pure, nomem, nostack))
    }
    r
}

/// One e2m1x2 byte (low nibble = element 0) times an f16x2 scale -> bf16x2 (element 0 low), exact.
#[inline(always)]
fn f4x2_bf16(byte: u32, s: u32) -> u32 {
    let r: u32;
    unsafe {
        core::arch::asm!("{{\n\t.reg .b8 b;\n\t.reg .b32 h;\n\t.reg .b16 lo, hi;\n\t.reg .f32 a, c;\n\tcvt.u8.u32 b, {v};\n\t\
              cvt.rn.f16x2.e2m1x2 h, b;\n\tmul.rn.f16x2 h, h, {s};\n\tmov.b32 {{lo, hi}}, h;\n\tcvt.f32.f16 a, lo;\n\t\
              cvt.f32.f16 c, hi;\n\tcvt.rn.bf16x2.f32 {r}, c, a;\n\t}}",
            r = out(reg32) r, v = in(reg32) byte, s = in(reg32) s, options(pure, nomem, nostack))
    }
    r
}

#[inline(always)]
unsafe fn lds4(a: u32) -> [u32; 4] {
    let (x, y, z, w): (u32, u32, u32, u32);
    core::arch::asm!("ld.shared.v4.u32 {{{x}, {y}, {z}, {w}}}, [{a}];", a = in(reg32) a, x = out(reg32) x, y = out(reg32) y,
        z = out(reg32) z, w = out(reg32) w, options(readonly, nostack, pure));
    [x, y, z, w]
}

#[inline(always)]
unsafe fn lds2(a: u32) -> [u32; 2] {
    let (x, y): (u32, u32);
    core::arch::asm!("ld.shared.v2.u32 {{{x}, {y}}}, [{a}];", a = in(reg32) a, x = out(reg32) x, y = out(reg32) y,
        options(readonly, nostack, pure));
    [x, y]
}

#[inline(always)]
unsafe fn lds1(a: u32) -> u32 {
    let x: u32;
    core::arch::asm!("ld.shared.u32 {x}, [{a}];", a = in(reg32) a, x = out(reg32) x, options(readonly, nostack, pure));
    x
}

#[inline(always)]
unsafe fn pf_load(st: u32, xb: *const u16, rows: u32, k: u32, codes: *const u8, sf: *const u8, r0: u32, c0: u32, kk: u32) {
    let t = tid_x();
    kcommon::unroll!(j in 2 => {
        let i = t + 256 * j as u32;
        let (r, c) = (i >> 3, i & 7);
        let d = st + r * 128 + ((c ^ (r & 7)) << 4);
        if r0 + r < rows {
            cp_async_16(d, xb.add(((r0 + r) * k + kk + c * 8) as usize) as *const u8);
        } else {
            kcommon::mma::cp_async_16_zfill(d, xb as *const u8, 0);
        }
    });
    let (col, c) = (t >> 1, t & 1);
    cp_async_16(st + XS + col * 32 + c * 16, codes.add(((c0 + col) * (k / 2) + kk / 2 + c * 16) as usize));
    if t < PN {
        kcommon::mma::cp_async_4(st + XS + CS + t * 4, sf.add(((c0 + t) * (k / 16) + kk / 16) as usize));
    }
}

/// y[r][col] = ws[col] * (scale * W[col] . x[r]) for r < rows: q4f_gemv_f4_x1's bits (module doc). xb = bf16 x
/// [rows][k]; codes [n][k / 2], sf [n][k / 16] e4m3, ws [n]; kl = k / ks of q4f's split (kl % 64 == 0).
/// grid = (ceil(rows / 64), n / 128), block 256, dynamic smem PF416_SMEM. n % 128 == 0, k % 64 == 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_pf416(y: *mut f32, ldy: u32, xb: *const u16, rows: u32, k: u32, codes: *const u8,
    sf: *const u8, ws: *const f32, scale: f32, kl: u32) {
    pf416::<false>(y as *mut u8, ldy, xb, rows, k, codes, sf, ws, scale, kl)
}

/// muse_pf416 with y bf16 [rows][ldy] = bf16(muse_pf416's f32 y) (cvt.rn: the bits a consumer rounding it gets)
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_pf416b(y: *mut u16, ldy: u32, xb: *const u16, rows: u32, k: u32, codes: *const u8,
    sf: *const u8, ws: *const f32, scale: f32, kl: u32) {
    pf416::<true>(y as *mut u8, ldy, xb, rows, k, codes, sf, ws, scale, kl)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pf416<const O16: bool>(y: *mut u8, ldy: u32, xb: *const u16, rows: u32, k: u32, codes: *const u8,
    sf: *const u8, ws: *const f32, scale: f32, kl: u32) {
    let smb: kcommon::smem::Shared<u8> = kcommon::smem::dyn_base();
    let sm = smb.addr();
    let (r0, c0) = (bid_x() * PM, bid_y() * PN);
    let wid = warp_id();
    let l = lane();
    let (g, t) = (l / 4, l % 4);
    let (wc, wr) = (wid & 3, wid >> 2);
    let steps = k / 64;
    let mut cur = [[[0.0f32; 4]; 4]; 2];
    let mut tot = [[[0.0f32; 4]; 4]; 2];
    let mut first = true;
    let mut s = 0;
    while s < 2 {
        if s < steps {
            pf_load(sm + s * STB, xb, rows, k, codes, sf, r0, c0, s * 64);
        }
        cp_async_commit();
        s += 1;
    }
    let mut st = 0;
    while st < steps {
        cp_async_wait::<1>();
        sync_threads();
        if st + 2 < steps {
            pf_load(sm + ((st + 2) % 3) * STB, xb, rows, k, codes, sf, r0, c0, (st + 2) * 64);
        }
        cp_async_commit();
        let b = sm + (st % 3) * STB;
        // this lane's 16 k of its 4 weight columns: two code words and one block scale each
        let mut cw = [[[0u32; 2]; 2]; 2]; // [frag][a / b][word]
        let mut sc = [[0u32; 2]; 2];
        kcommon::unroll!(f in 2 => {
            let ca = wc * 32 + f as u32 * 16 + g;
            kcommon::unroll!(h in 2 => {
                let col = ca + 8 * h as u32;
                cw[f][h] = lds2(b + XS + col * 32 + 8 * t);
                sc[f][h] = e4m3_h2(lds1(b + XS + CS + col * 4) >> (8 * t));
            });
        });
        kcommon::unroll!(qp in 2 => {
            let mut wq = [[[0u32; 4]; 2]; 2]; // [frag][a / b][word of this 8-k chunk]
            kcommon::unroll!(f in 2 => {
                kcommon::unroll!(h in 2 => {
                    let w = cw[f][h][qp];
                    kcommon::unroll!(j in 4 => {
                        wq[f][h][j] = f4x2_bf16((w >> (8 * j as u32)) & 0xff, sc[f][h]);
                    });
                });
            });
            kcommon::unroll!(nt in 4 => {
                let r = wr * 32 + nt as u32 * 8 + g;
                let xv = lds4(b + r * 128 + (((2 * t + qp as u32) ^ (r & 7)) << 4));
                kcommon::unroll!(hq in 2 => {
                    kcommon::unroll!(f in 2 => {
                        let af = [wq[f][0][2 * hq], wq[f][1][2 * hq], wq[f][0][2 * hq + 1], wq[f][1][2 * hq + 1]];
                        let mut tt = [0.0f32; 4];
                        mma_bf16_16816(&mut tt, af, [xv[2 * hq], xv[2 * hq + 1]]);
                        kcommon::unroll!(c in 4 => {
                            cur[f][nt][c] += tt[c];
                        });
                    });
                });
            });
        });
        if ((st + 1) * 64) % kl == 0 {
            kcommon::unroll!(f in 2 => {
                kcommon::unroll!(nt in 4 => {
                    kcommon::unroll!(c in 4 => {
                        tot[f][nt][c] = if first { cur[f][nt][c] } else { tot[f][nt][c] + cur[f][nt][c] };
                        cur[f][nt][c] = 0.0;
                    });
                });
            });
            first = false;
        }
        st += 1;
    }
    cp_async_wait_all();
    kcommon::unroll!(f in 2 => {
        let ca = c0 + wc * 32 + f as u32 * 16 + g;
        kcommon::unroll!(nt in 4 => {
            kcommon::unroll!(c in 4 => {
                let col = if c < 2 { ca } else { ca + 8 };
                let row = r0 + wr * 32 + nt as u32 * 8 + 2 * t + (c as u32 & 1);
                if row < rows {
                    let v = scale * tot[f][nt][c];
                    let o = *ws.add(col as usize) * v;
                    let at = row as usize * ldy as usize + col as usize;
                    if O16 {
                        *(y as *mut u16).add(at) = kcommon::bf16::from_f32(o);
                    } else {
                        *(y as *mut f32).add(at) = o;
                    }
                }
            });
        });
    });
}
