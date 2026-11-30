//! `glm_route3`: a decode MoE layer's post-attention norm, router logits and pick in one launch, for 1-2 rows (GLM_ROUTE3).
//! The same arithmetic as `glm_rms2` + `glm_gemv2` + `glm_router_pick2` (= their first versions), every value through the
//! same operations in the same order:
//! - every block computes the row's norm exactly as glm_rms2 (the same 256 threads, the same loads, fma chain, block sum,
//!   output rounding) and keeps the bf16 row in shared memory; block 0 also stores it (`h2`, for the shared expert and the
//!   activation record);
//! - warp w of block b runs glm_gemv2's chain for expert column 8 b + w with the row read from shared memory instead of
//!   global (the same bf16 values);
//! - the last block to finish (an acq_rel counter, reset by that block) runs glm_router_pick2's code on each row.
//! - blocks b < dim / 256 also make superblock b of each row's int8 activation record (`xa`, glmt_actq's arithmetic on the
//!   same values: b2f is exact), and with `xah` the same bytes into the CPU lane's mailbox (mapped pinned memory);
//! - with `idh`, the last block writes the picks into the mailbox too, then after a system fence `fv` into `flag` (the
//!   hand-over to the CPU lane that glm_put32 / a stream write made after the copies).
//! grid = n_exp / 8 (32), block = 256; rows <= 2, dim <= 8,192 and a multiple of 256, n_exp == 256; rows of x / h2 = dim.
use super::*;

#[inline(always)]
fn fence_gpu() {
    unsafe { core::arch::asm!("fence.acq_rel.gpu;", options(nostack)) };
}
#[inline(always)]
unsafe fn atom_add_acqrel(p: *mut u32, v: u32) -> u32 {
    let r: u32;
    core::arch::asm!("atom.add.acq_rel.gpu.u32 {0}, [{1}], {2};", out(reg32) r, in(reg64) p, in(reg32) v, options(nostack));
    r
}
#[inline(always)]
fn fence_sys() {
    unsafe { core::arch::asm!("fence.sc.sys;", options(nostack)) };
}
#[inline(always)]
fn rni(x: f32) -> i32 {
    let r: i32;
    unsafe { core::arch::asm!("cvt.rni.s32.f32 {r}, {x};", r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack)) }
    r
}
#[inline(always)]
unsafe fn ldcg_f32(p: *const f32) -> f32 {
    let v: f32;
    core::arch::asm!("ld.global.cg.f32 {0}, [{1}];", out(reg32) v, in(reg64) p, options(nostack, readonly));
    v
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn glm_route3(h2: *mut u16, x: *const u16, nw: *const u16, dim: u32, eps: f32,
    rl: *mut f32, rgate: *const u16, ne: u32, ids: *mut i32, wts: *mut f32, bias: *const f32, scaling: f32, mrg: *mut f32,
    cnt: *mut u32, rows: u32, xa: *mut u8, xah: *mut u8, idh: *mut i32, flag: *mut u32, fv: u32) {
    let ldx = dim;
    let red: Shared<f32> = static_shared!(glm_r3_red, f32, 128);
    let hs: Shared<u16> = static_shared!(glm_r3_h, u16, 2 * 8192 * 2);
    let last: Shared<u32> = static_shared!(glm_r3_last, u32, 16);
    let edge: Shared<f32> = static_shared!(glm_r3_edge, f32, 16);
    let csm: Shared<f32> = static_shared!(glm_r3_c, f32, 1024);
    let ord: Shared<f32> = static_shared!(glm_r3_o, f32, 32);
    let sel: Shared<u32> = static_shared!(glm_r3_sel, u32, 1024);
    let t = tid_x();
    // ---- the norm (glm_rms2, dim <= 8,192, bf16 output) ----
    let mut r = 0u32;
    while r < rows {
        let xr = x.add(r as usize * ldx as usize);
        let mut xv = [0.0f32; 32];
        unroll!(j in 32 => {
            let i = t + 256 * j as u32;
            if i < dim {
                xv[j] = bf(*xr.add(i as usize));
            }
        });
        let mut ss = 0.0f32;
        unroll!(j in 32 => {
            let i = t + 256 * j as u32;
            if i < dim {
                ss = fma(xv[j], xv[j], ss);
            }
        });
        let mut wq = [0.0f32; 32];
        unroll!(j in 32 => {
            let i = t + 256 * j as u32;
            if i < dim {
                wq[j] = bf(*nw.add(i as usize));
            }
        });
        let tot = warp::block_sum(ss, red);
        let inv = 1.0 / sqrt_rn(tot / dim as f32 + eps);
        unroll!(j in 32 => {
            let i = t + 256 * j as u32;
            if i < dim {
                let v = xv[j] * inv;
                let o = tb(wq[j] * rb(v));
                hs.set(r * dim + i, o);
                if bid_x() == 0 {
                    *h2.add(r as usize * dim as usize + i as usize) = o;
                }
            }
        });
        r += 1;
    }
    sync_threads();
    // ---- the activation record (glmt_actq on b2f's exact f32 values): superblock b of every row ----
    let rec_ld = (dim + dim / 64) as usize;
    if bid_x() < dim / 256 {
        let b = bid_x();
        let mut r = 0u32;
        while r < rows {
            let i = b * 256 + t;
            let v = bf(hs.at(r * dim + i));
            let am = warp::block_max(v.abs(), red);
            let d = am / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let q = rni(v * id) as u8;
            let o = r as usize * rec_ld;
            *xa.add(o + i as usize) = q;
            if !xah.is_null() {
                *xah.add(o + i as usize) = q;
            }
            if t == 0 {
                *(xa.add(o + dim as usize + b as usize * 4) as *mut f32) = d;
                if !xah.is_null() {
                    *(xah.add(o + dim as usize + b as usize * 4) as *mut f32) = d;
                }
            }
            r += 1;
        }
    }
    // ---- router logits (glm_gemv2, m = rows, r0 = 0, x from shared) ----
    let col = bid_x() * 8 + warp_id();
    if col < ne {
        let l = lane();
        let wr = rgate.add(col as usize * dim as usize) as *const u32;
        let h4: Shared<[u32; 4]> = hs.cast();
        let mut acc = [0.0f32; 8];
        let chunks = dim / 8;
        let mut i = l;
        while i < chunks {
            let mut wq = [[0u32; 4]; 4];
            unroll!(q in 4 => {
                let c = i + 32 * q as u32;
                if c < chunks {
                    wq[q] = ldg_nc_v4(wr.add(c as usize * 4));
                }
            });
            unroll!(q in 4 => {
                let c = i + 32 * q as u32;
                if c < chunks {
                    let wv = bf16::unpack8(wq[q]);
                    unroll!(rr in 8 => {
                        if (rr as u32) < rows {
                            let xv = bf16::unpack8(h4.at(rr as u32 * (dim / 8) + c));
                            let mut d = acc[rr];
                            unroll!(j in 8 => {
                                d = fma(wv[j], xv[j], d);
                            });
                            acc[rr] = d;
                        }
                    });
                }
            });
            i += 128;
        }
        unroll!(rr in 8 => {
            if (rr as u32) < rows {
                let v = warp::sum(acc[rr]);
                if l == 0 {
                    *rl.add(rr * ne as usize + col as usize) = v;
                }
            }
        });
    }
    // ---- the last block: the pick (glm_router_pick2) ----
    if !xah.is_null() {
        fence_sys();
    }
    fence_gpu();
    sync_threads();
    if t == 0 {
        let old = atom_add_acqrel(cnt, 1);
        last.set(0, (old == gdim_x() - 1) as u32);
    }
    sync_threads();
    if last.at(0) == 0 {
        return;
    }
    fence_gpu();
    let e = t;
    r = 0;
    while r < rows {
        let ru = r as usize;
        let s = 1.0 / (1.0 + exp_det(-ldcg_f32(rl.add(ru * ne as usize + e as usize))));
        let c = s + *bias.add(e as usize);
        csm.set(e, c);
        sync_threads();
        let mut rk = [0u32; 8];
        let mut j = 0u32;
        while j < 256 {
            unroll!(q in 8 => {
                let jj = j + q as u32;
                let cj = csm.at(jj);
                rk[q] += (cj > c || (cj == c && jj < e)) as u32;
            });
            j += 8;
        }
        let rank = rk[0] + rk[1] + rk[2] + rk[3] + rk[4] + rk[5] + rk[6] + rk[7];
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
            *mrg.add(ru) = edge.at(0) - edge.at(1);
        }
        let mut sl = [0u32; 8];
        if picked {
            j = 0;
            while j < 256 {
                unroll!(q in 8 => {
                    let jj = j + q as u32;
                    sl[q] += (jj < e) as u32 * sel.at(jj);
                });
                j += 8;
            }
            let slot = sl[0] + sl[1] + sl[2] + sl[3] + sl[4] + sl[5] + sl[6] + sl[7];
            ord.set(slot, s);
        }
        sync_threads();
        if picked {
            let slot = sl[0] + sl[1] + sl[2] + sl[3] + sl[4] + sl[5] + sl[6] + sl[7];
            let mut sum = 0.0f32;
            unroll!(q in 8 => {
                sum += ord.at(q as u32);
            });
            *ids.add(ru * 8 + slot as usize) = e as i32;
            if !idh.is_null() {
                *idh.add(ru * 8 + slot as usize) = e as i32;
            }
            *wts.add(ru * 8 + slot as usize) = s / (sum + 1e-20) * scaling;
        }
        sync_threads();
        r += 1;
    }
    if !flag.is_null() {
        fence_sys();
        sync_threads();
        if t == 0 {
            core::ptr::write_volatile(flag, fv);
        }
    }
    if t == 0 {
        *cnt = 0;
    }
}
