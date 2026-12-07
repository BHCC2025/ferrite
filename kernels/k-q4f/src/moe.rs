//! Qwen4 MoE for decode / verify rows, f32 activations, bit-identical to fe-q4's slow kernels where it matters:
//!   q4f_gemv       [router 256 | shared gate 1 | shared gate_up 1024] -> lg [rows][ldl] (f32)
//!   q4f_moe_route  softmax top-8 renorm on device (+ the shared expert's act); items sorted by expert
//!   q4f_moe_gu     per item: x -> bf16 -> NVFP4 (q4_moe_qx), gate and up rows (q4_moe_gu's lane order), act
//!                  a = g / (1 + exp(-g)) * u (q4_moe_act's formula) -> a [item][512] f32
//!   q4f_moe_dn     per item: a -> bf16 -> NVFP4 (q4_moe_act's quant), down rows (q4_moe_dn) -> y [item][2048]
//!   q4f_gemv       shared down 512 -> 2048 -> sh [rows][2048]
//!   q4f_moe_comb   moe = sum_s wts y (q4_moe_comb), out = moe + sh sigmoid(glog) (q4_moe_out),
//!                  res[r][s] += out * 2 sigmoid(inj[r][s]) (q4_hc_combine)
//! Weights (fe-q4's layout, one layer): gu_c u8 [E][1024][1024] (rows 0..511 gate, 512..1023 up), gu_s e4m3
//! [E][1024][128], gs_gu f32 [E][2], in_gu f32 [E], dn_c u8 [E][2048][256], dn_s e4m3 [E][2048][32], gs_dn f32 [E],
//! in_dn f32 [E]. Items i = r * 8 + s; an id outside 0..256 skips the item.
//!
//! NVFP4 block dot (lane l takes 16-blocks l, l+32, ...): the e2m1 products are exact in f16 pairs (crate::fp4),
//! sum_b (exact block sum) * (sw sa) accumulates in block order, then warp::sum — the slow path's arithmetic.
use crate::fp4::{block_dot, e4m3_to_f32, quant16};
use kcommon::math::exp;
use kcommon::smem::Shared;
use kcommon::*;

pub const D: u32 = 2048;
pub const F: u32 = 512;
pub const E: u32 = 256;
pub const TOPK: u32 = 8;
pub const LG_SG: u32 = 256;
pub const LG_GU: u32 = 257;

/// Router + shared act for up to 16 rows a block (one warp a row), block = 512, grid = ceil(rows / 16).
/// Row r: x = bf16(logits) (the reference router output); mx = max_i x_i; p_i = exp_det(x_i - mx); S = p_0 + p_1 + ... + p_255 (sequential); p_i /= S;
/// top-8 by p (ties: lower id), descending; T = p_(0) + ... + p_(7) (in that order); wts = bf16(p_(s) / T).
/// sact[r][j] = g_j / (1 + exp(-g_j)) * u_j (q4_swiglu_ld) from lg[r][257 + j], lg[r][769 + j]; fl & 1: the reference
/// points r(r(silu(r(g))) r(u)) (q4_swiglu_ld bf = 1).
/// order[16 g .. ]: the block's items sorted by (expert, item) (block g handles rows 16 g ..).
/// emap (optional, [256]): the ids written are emap[expert] (a resident subset: the expert's slot on the card, or
/// 1024 + expert for one computed on the CPU, which the card kernels skip); order, xq / xs use the expert ids.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_route(ids: *mut i32, wts: *mut f32, order: *mut u32, sact: *mut f32,
    lg: *const f32, ldl: u32, rows: u32, xin: *const f32, ldx: u32, in_gu: *const f32, xq: *mut u32, xs: *mut f32, fl: u32,
    emap: *const i32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let pe: Shared<f32> = static_shared!(q4f_route_p, f32, 16 * 256 * 4);
    let sid: Shared<u32> = static_shared!(q4f_route_ids, u32, 128 * 4);
    let w = warp_id();
    let l = lane();
    let r = bid_x() * 16 + w;
    // gridDim.y blocks share a 16-row group: each recomputes the route (same arithmetic), block y writes
    // ids/wts and the order only when y == 0, and takes the shared-act columns and the items t with t % ny == y.
    let by = bid_y();
    let ny = gdim_y();
    if r < rows {
        let row = lg.add(r as usize * ldl as usize);
        let (_pv, pi) = route_row::<false>(pe, w, l, row, ids, wts, r, by == 0, emap);
        kcommon::unroll!(t in 8 => {
            if l == t as u32 {
                sid.set(w * TOPK + t as u32, pi[t]);
            }
        });
        let mut j = l + 32 * by;
        while j < F {
            *sact.add((r * F + j) as usize) = sact_one::<false>(row, j, fl);
            j += 32 * ny;
        }
        if !xq.is_null() {
            xq_row(xin.add(r as usize * ldx as usize), l, &pi, in_gu, xq, xs, r, ny, by);
        }
    }
    sync_threads();
    let r0 = bid_x() * 16;
    let nr = if rows - r0 < 16 { rows - r0 } else { 16 };
    if by == 0 {
        order_group(sid, tid_x(), nr, r0, order);
    }
}

/// One router row by one warp (lane l: logits l 8 .. l 8 + 7): softmax and top-8 as documented at q4f_moe_route;
/// pe: [16][256] scratch, slot ps. Writes wts / ids of row r when `write`. Returns (p, ids) of the 8 picks.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn route_row<const CG: bool>(pe: Shared<f32>, ps: u32, l: u32, row: *const f32, ids: *mut i32, wts: *mut f32, r: u32,
    write: bool, emap: *const i32) -> ([f32; 8], [u32; 8]) {
    let mut x = [0.0f32; 8];
    kcommon::unroll!(j in 8 => {
        x[j] = kcommon::bf16::round(ldf::<CG>(row.add((l * 8) as usize + j)));
    });
    let mut mx = x[0];
    kcommon::unroll!(j in 8 => {
        mx = mx.max(x[j]);
    });
    mx = warp::max(mx);
    kcommon::unroll!(j in 8 => {
        x[j] = math::exp_det(x[j] - mx);
        pe.set(ps * 256 + l * 8 + j as u32, x[j]);
    });
    sync_warp();
    let mut s = 0.0f32;
    if l == 0 {
        let mut i = 0;
        while i < 256 {
            s += pe.at(ps * 256 + i);
            i += 1;
        }
    }
    s = warp::shfl_idx(s, 0);
    kcommon::unroll!(j in 8 => {
        x[j] /= s;
    });
    let mut taken = 0u32;
    let mut pv = [0.0f32; 8];
    let mut pi = [0u32; 8];
    kcommon::unroll!(t in 8 => {
        let mut bv = -1.0f32;
        let mut bi = 0xffff_ffffu32;
        kcommon::unroll!(j in 8 => {
            if taken & (1 << j) == 0 && x[j] > bv {
                bv = x[j];
                bi = l * 8 + j as u32;
            }
        });
        kcommon::unroll!(q in [16, 8, 4, 2, 1] => {
            let ov = warp::shfl_xor(bv, q as u32);
            let oi = warp::shfl_xor_u32(bi, q as u32);
            if ov > bv || (ov == bv && oi < bi) {
                bv = ov;
                bi = oi;
            }
        });
        if bi / 8 == l {
            taken |= 1 << (bi % 8);
        }
        pv[t] = bv;
        pi[t] = bi;
    });
    let mut ts = pv[0];
    kcommon::unroll!(t in [1, 2, 3, 4, 5, 6, 7] => {
        ts += pv[t];
    });
    kcommon::unroll!(t in 8 => {
        if l == t as u32 && write {
            *wts.add((r * TOPK) as usize + t) = kcommon::bf16::round(pv[t] / ts);
            *ids.add((r * TOPK) as usize + t) = if emap.is_null() { pi[t] as i32 } else { *emap.add(pi[t] as usize) };
        }
    });
    (pv, pi)
}

/// The shared act of row `row` (logits), column j (q4_swiglu_ld; fl & 1 the reference bf16 points).
#[inline(always)]
unsafe fn sact_one<const CG: bool>(row: *const f32, j: u32, fl: u32) -> f32 {
    let g = ldf::<CG>(row.add((LG_GU + j) as usize));
    let u = ldf::<CG>(row.add((LG_GU + F + j) as usize));
    if fl & 1 != 0 {
        let gb = bf16::round(g);
        bf16::round(bf16::round(gb / (1.0 + exp(-gb))) * bf16::round(u))
    } else {
        g / (1.0 + exp(-g)) * u
    }
}

/// The NVFP4 activations of row r's items t with t % ny == by (q4f_moe_gu's quant, once per item), one warp.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn xq_row(xr: *const f32, l: u32, pi: &[u32; 8], in_gu: *const f32, xq: *mut u32, xs: *mut f32, r: u32, ny: u32, by: u32) {
    let mut f = [[0.0f32; 16]; 4];
    kcommon::unroll!(c in 4 => {
        let p = xr.add(((l + 32 * c as u32) * 16) as usize);
        kcommon::unroll!(q in 4 => {
            let v = ldg_nc_v4(p.add(q * 4) as *const u32);
            kcommon::unroll!(jj in 4 => {
                f[c][q * 4 + jj] = bf16::round(f32::from_bits(v[jj]));
            });
        });
    });
    kcommon::unroll!(t in 8 => {
      if t as u32 % ny == by {
        let item = r * TOPK + t as u32;
        let g = 1.0 / *in_gu.add(pi[t] as usize);
        kcommon::unroll!(c in 4 => {
            let b = l + 32 * c as u32;
            let mut qv = [0u32; 8];
            let sv = quant16(&f[c], g, &mut qv);
            let dst = xq.add(((item * 128 + b) * 8) as usize);
            *(dst as *mut [u32; 4]) = [qv[0], qv[1], qv[2], qv[3]];
            *(dst.add(4) as *mut [u32; 4]) = [qv[4], qv[5], qv[6], qv[7]];
            *xs.add((item * 128 + b) as usize) = sv;
        });
      }
    });
}

/// order[r0 8 ..]: the group's items sorted by (expert, item); sid = the picks [row in group][8]; thread t < nr 8.
#[inline(always)]
unsafe fn order_group(sid: Shared<u32>, t: u32, nr: u32, r0: u32, order: *mut u32) {
    let n = nr * TOPK;
    if t < n {
        let key = sid.at(t) * 128 + t;
        let mut rank = 0;
        let mut q = 0;
        while q < n {
            if sid.at(q) * 128 + q < key {
                rank += 1;
            }
            q += 1;
        }
        *order.add((r0 * TOPK + rank) as usize) = r0 * TOPK + t;
    }
}

/// The router-logit GEMV (q4f_gemv_tc's blocks: lg = [router 256 | shared gate 1 | shared gate/up 2F] . x) with
/// q4f_moe_route folded in, same bits as the two launches. Per 16-row group (blockIdx.y): the last of the router-column
/// blocks to finish (counter cnt[g 128]) runs the route of the group's rows (top-8, ids / wts, NVFP4 activations,
/// order; warp w: rows w, w + 8); for each shared-act column pair (g_j in block b, u_j in block b + F / cpb) the later
/// of the two blocks (counter cnt[g 128 + 1 + b]) writes sact for those columns. Every value is computed by the
/// separate kernels' arithmetic (route_row / sact_one / xq_row / order_group); which block runs it cannot change it.
/// grid = (ceil(1281 / cpb), ceil(rows / 16)), cpb = 128 / ks, block 256; counters zero (left zero).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_lg_route(lg: *mut f32, ldl: u32, x: *const f32, ldx: u32, rows: u32, k: u32,
    w0: *const u16, n0: u32, w1: *const u16, n1: u32, w2: *const u16, n2: u32, ks: u32, ids: *mut i32, wts: *mut f32,
    order: *mut u32, sact: *mut f32, in_gu: *const f32, xq: *mut u32, xs: *mut f32, fl: u32, cnt: *mut u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let pe: Shared<f32> = static_shared!(q4f_lgr_p, f32, 8 * 256 * 4);
    let sid: Shared<u32> = static_shared!(q4f_lgr_ids, u32, 128 * 4);
    let flag: Shared<u32> = static_shared!(q4f_lgr_flag, u32, 4);
    let bx = bid_x();
    let by = bid_y();
    let t = tid_x();
    let w = warp_id();
    let l = lane();
    crate::tc::gemv_tc_body(lg, ldl, x, ldx, rows, k, w0, n0, w1, n1, w2, n2, core::ptr::null(), 0, ks, 0, 1.0,
        core::ptr::null(), 0, bx, by);
    let cpb = 128 / ks;
    let c0 = bx * cpb;
    let r0 = by * 16;
    let nr = if rows - r0 < 16 { rows - r0 } else { 16 };
    let nrb = E / cpb;
    let fp = F / cpb;
    let cg = cnt.add((by * 128) as usize);
    core::arch::asm!("membar.gl;", options(nostack));
    sync_threads();
    if t == 0 {
        let mut f = 0u32;
        if bx < nrb {
            if atomic_add_u32(cg, 1) == nrb - 1 {
                core::ptr::write_volatile(cg, 0);
                f |= 1;
            }
        }
        if c0 + cpb > LG_GU && c0 < LG_GU + F {
            let p = cg.add((1 + bx) as usize);
            if atomic_add_u32(p, 1) == 1 {
                core::ptr::write_volatile(p, 0);
                f |= 2;
            }
        }
        if c0 + cpb > LG_GU + F && c0 < LG_GU + 2 * F {
            let p = cg.add((1 + bx - fp) as usize);
            if atomic_add_u32(p, 1) == 1 {
                core::ptr::write_volatile(p, 0);
                f |= 4;
            }
        }
        flag.set(0, f);
    }
    sync_threads();
    let f = flag.at(0);
    if f == 0 {
        return;
    }
    core::arch::asm!("membar.gl;", options(nostack));
    kcommon::unroll!(h in 2 => {
        if f & (2 << h) != 0 {
            let b = if h == 0 { bx } else { bx - fp };
            let lo = if b * cpb > LG_GU { b * cpb } else { LG_GU };
            let hi = if b * cpb + cpb < LG_GU + F { b * cpb + cpb } else { LG_GU + F };
            let nj = hi - lo;
            let mut i = t;
            while i < nr * nj {
                let rl = i / nj;
                let j = lo - LG_GU + i % nj;
                let row = lg.add(((r0 + rl) * ldl) as usize);
                *sact.add(((r0 + rl) * F + j) as usize) = sact_one::<true>(row, j, fl);
                i += 256;
            }
        }
    });
    if f & 1 != 0 {
        let mut rl = w;
        while rl < nr {
            let r = r0 + rl;
            let (_pv, pi) = route_row::<true>(pe, w, l, lg.add((r * ldl) as usize), ids, wts, r, true, core::ptr::null());
            kcommon::unroll!(tt in 8 => {
                if l == tt as u32 {
                    sid.set(rl * TOPK + tt as u32, pi[tt]);
                }
            });
            if !xq.is_null() {
                xq_row(x.add((r * ldx) as usize), l, &pi, in_gu, xq, xs, r, 1, 0);
            }
            rl += 8;
        }
        sync_threads();
        order_group(sid, t, nr, r0, order);
    }
}

/// One 16-block of f32 -> bf16 -> NVFP4 (as fe-q4's quant16) into f16x2 values; returns the scale value.
#[inline(always)]
unsafe fn quant_blk(p: *const f32, g: f32, q: &mut [u32; 8]) -> f32 {
    let mut f = [0.0f32; 16];
    kcommon::unroll!(c in 4 => {
        let v = ldg_nc_v4(p.add(c * 4) as *const u32);
        kcommon::unroll!(j in 4 => {
            f[c * 4 + j] = bf16::round(f32::from_bits(v[j]));
        });
    });
    quant16(&f, g, q)
}

/// h columns per warp in q4f_moe_gu.
pub const GU_CPW: u32 = 2;

/// gate|up + act for one item: grid = (512 / (8 GU_CPW), items), block = 256, blockIdx.y -> item order[y].
/// Lane l quantizes x[r] blocks l + 32 c (c < 4) with g = 1 / in_gu[e]; for column j, gate row j and up row 512 + j:
/// acc = sum over the lane's blocks in order of blockdot * (sw * sa), warp::sum, h = t * (in_gu * gs_gu[e][0|1]);
/// a[item][j] = hg / (1 + exp(-hg)) * hu.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_gu(a: *mut f32, x: *const f32, ldx: u32, ids: *const i32, order: *const u32,
    gu_c: *const u8, gu_s: *const u8, gs_gu: *const f32, in_gu: *const f32, pxq: *const u32, pxs: *const f32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let item = *order.add(bid_y() as usize);
    let e = *ids.add(item as usize);
    if e < 0 || e as u32 >= E {
        return;
    }
    let e = e as usize;
    let r = item / TOPK;
    let l = lane();
    let ig = *in_gu.add(e);
    let g = 1.0 / ig;
    let xr = x.add(r as usize * ldx as usize);
    let mut xq = [[0u32; 8]; 4];
    let mut xs = [0.0f32; 4];
    if pxq.is_null() {
        kcommon::unroll!(c in 4 => {
            xs[c] = quant_blk(xr.add(((l + 32 * c as u32) * 16) as usize), g, &mut xq[c]);
        });
    } else {
        kcommon::unroll!(c in 4 => {
            let b = l + 32 * c as u32;
            let src = pxq.add(((item * 128 + b) * 8) as usize);
            let v0 = ldg_nc_v4(src);
            let v1 = ldg_nc_v4(src.add(4));
            xq[c] = [v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]];
            xs[c] = *pxs.add((item * 128 + b) as usize);
        });
    }
    let al_g = ig * *gs_gu.add(e * 2);
    let al_u = ig * *gs_gu.add(e * 2 + 1);
    let wc = gu_c.add(e * 1024 * 1024);
    let ws = gu_s.add(e * 1024 * 128);
    let j0 = (bid_x() * 8 + warp_id()) * GU_CPW;
    kcommon::unroll!(q in 2 => {
        let j = j0 + q as u32;
        let mut tg = 0.0f32;
        let mut tu = 0.0f32;
        let (rg, ru) = (j as usize, (F + j) as usize);
        let mut cg = [[0u32; 2]; 4];
        let mut cu = [[0u32; 2]; 4];
        let mut sg = [0u32; 4];
        let mut su = [0u32; 4];
        kcommon::unroll!(c in 4 => {
            let b = (l + 32 * c as u32) as usize;
            let pg = wc.add(rg * 1024 + b * 8) as *const u32;
            let pu = wc.add(ru * 1024 + b * 8) as *const u32;
            cg[c] = [*pg, *pg.add(1)];
            cu[c] = [*pu, *pu.add(1)];
            sg[c] = *ws.add(rg * 128 + b) as u32;
            su[c] = *ws.add(ru * 128 + b) as u32;
        });
        kcommon::unroll!(c in 4 => {
            tg += block_dot(cg[c][0], cg[c][1], &xq[c]) * (e4m3_to_f32(sg[c]) * xs[c]);
            tu += block_dot(cu[c][0], cu[c][1], &xq[c]) * (e4m3_to_f32(su[c]) * xs[c]);
        });
        tg = warp::sum(tg);
        tu = warp::sum(tu);
        if l == 0 {
            let hg = tg * al_g;
            let hu = tu * al_u;
            let (hg, hu) = (kcommon::bf16::round(hg), kcommon::bf16::round(hu));
            *a.add((item * F + j) as usize) = hg / (1.0 + exp(-hg)) * hu;
        }
    });
}

/// Down columns per warp in q4f_moe_dn.
pub const DN_CPW: u32 = 4;

/// down for one item: grid = (2048 / (8 DN_CPW), items), block = 256. Lane l quantizes a[item] block l with
/// g = 1 / in_dn[e]; for each column: acc = blockdot * (sw * sa), warp::sum, y = t * (in_dn * gs_dn[e]).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_dn(y: *mut f32, a: *const f32, ids: *const i32, order: *const u32,
    dn_c: *const u8, dn_s: *const u8, gs_dn: *const f32, in_dn: *const f32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    dn_body(y, a, ids, order, dn_c, dn_s, gs_dn, in_dn, bid_x(), bid_y());
}

/// q4f_moe_dn's block (bx, position yb of `order`); returns the item.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dn_body(y: *mut f32, a: *const f32, ids: *const i32, order: *const u32, dn_c: *const u8, dn_s: *const u8,
    gs_dn: *const f32, in_dn: *const f32, bx: u32, yb: u32) -> u32 {
    let item = *order.add(yb as usize);
    let e = *ids.add(item as usize);
    if e < 0 || e as u32 >= E {
        return item;
    }
    let e = e as usize;
    let l = lane();
    let id = *in_dn.add(e);
    let g = 1.0 / id;
    let mut xq = [0u32; 8];
    let xs = quant_blk(a.add((item * F + l * 16) as usize), g, &mut xq);
    let al = id * *gs_dn.add(e);
    let wc = dn_c.add(e * 2048 * 256);
    let ws = dn_s.add(e * 2048 * 32);
    let c0 = (bx * 8 + warp_id()) * DN_CPW;
    let mut cw = [[0u32; 2]; 4];
    let mut sw = [0u32; 4];
    kcommon::unroll!(q in 4 => {
        let col = (c0 + q as u32) as usize;
        let p = wc.add(col * 256 + l as usize * 8) as *const u32;
        cw[q] = [*p, *p.add(1)];
        sw[q] = *ws.add(col * 32 + l as usize) as u32;
    });
    kcommon::unroll!(q in 4 => {
        let t = warp::sum(block_dot(cw[q][0], cw[q][1], &xq) * (e4m3_to_f32(sw[q]) * xs));
        if l == 0 {
            *y.add((item * D + c0 + q as u32) as usize) = t * al;
        }
    });
    item
}

/// Combine one (row, column): moe = sum_s wts[r][s] * y[r 8 + s][c] (slot order, skipped ids add nothing);
/// out = moe + sh[r][c] * (1 / (1 + exp(-lg[r][256]))); res[r][s][c] += out * (2 / (1 + exp(-inj[r ldi + s]))).
/// moe_out / out_out (optional) receive moe and out (taps). grid = (2048 / 256, rows), block = 256.
/// yc (optional, mapped host memory, [n][2048] bf16): the outputs of the items computed on the CPU (ids 1024 + expert),
/// compact in row-major item order (the mailbox's dest); summed in the same slot order as the card's items.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_comb(res: *mut f32, y: *const f32, ids: *const i32, wts: *const f32,
    sh: *const f32, lg: *const f32, ldl: u32, inj: *const f32, ldi: u32, moe_out: *mut f32, out_out: *mut f32,
    pos: *const u32, fl: u32, yc: *const u16) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    comb_one::<false>(res, y, ids, wts, sh, lg, ldl, inj, ldi, moe_out, out_out, pos, fl, yc, bid_y(), bid_x() * 256 + tid_x());
}

#[inline(always)]
unsafe fn ldf<const CG: bool>(p: *const f32) -> f32 {
    if CG {
        let v: u32;
        core::arch::asm!("ld.global.cg.u32 {v}, [{p}];", v = out(reg32) v, p = in(reg64) p, options(nostack, readonly));
        f32::from_bits(v)
    } else {
        *p
    }
}

/// q4f_moe_comb for (row r, column c); CG: y and sh read past L1 (written by other blocks of the same launch).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn comb_one<const CG: bool>(res: *mut f32, y: *const f32, ids: *const i32, wts: *const f32, sh: *const f32,
    lg: *const f32, ldl: u32, inj: *const f32, ldi: u32, moe_out: *mut f32, out_out: *mut f32, pos: *const u32, fl: u32,
    yc: *const u16, r: u32, c: u32) {
    comb_part::<CG>(res, y, ids, wts, sh, lg, ldl, inj, ldi, moe_out, out_out, pos, fl, yc, r, c, 0, 4);
}

/// comb_one's arithmetic, writing only streams s0 .. s1 (moe_out / out_out only with s0 == 0): several threads may
/// share one (row, column), each computing the same acc / out and updating its own streams (same bits).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn comb_part<const CG: bool>(res: *mut f32, y: *const f32, ids: *const i32, wts: *const f32, sh: *const f32,
    lg: *const f32, ldl: u32, inj: *const f32, ldi: u32, moe_out: *mut f32, out_out: *mut f32, pos: *const u32, fl: u32,
    yc: *const u16, r: u32, c: u32, s0: usize, s1: usize) {
    let mut acc = 0.0f32;
    let mut ci = 0u32;
    if !yc.is_null() {
        let mut j = 0;
        while j < r * TOPK {
            ci += (*ids.add(j as usize) >= 1024) as u32;
            j += 1;
        }
    }
    kcommon::unroll!(s in 8 => {
        let i = r * TOPK + s as u32;
        let e = *ids.add(i as usize);
        if e >= 0 && (e as u32) < E {
            let yi = if pos.is_null() { i } else { *pos.add(i as usize) };
            let yo = yi as usize * D as usize + c as usize;
            let yv = if fl & 4 != 0 { bf16::to_f32(*(y as *const u16).add(yo)) } else { ldf::<CG>(y.add(yo)) };
            acc += *wts.add(i as usize) * if fl & 1 != 0 { bf16::round(yv) } else { yv };
        } else if e >= 1024 && !yc.is_null() {
            // mapped host memory the CPU rewrites every layer: an uncached (volatile) load
            let yv = bf16::to_f32(core::ptr::read_volatile(yc.add(ci as usize * D as usize + c as usize)));
            ci += 1;
            acc += *wts.add(i as usize) * if fl & 1 != 0 { bf16::round(yv) } else { yv };
        }
    });
    let gl = *lg.add((r * ldl + LG_SG) as usize);
    let out = if fl & 1 != 0 {
        // y = r(r(routed) + r(r(sigmoid(r(glog))) * r(sh)))
        let sg = bf16::round(1.0 / (1.0 + exp(-bf16::round(gl))));
        bf16::round(bf16::round(acc) + bf16::round(sg * bf16::round(ldf::<CG>(sh.add((r * D + c) as usize)))))
    } else {
        acc + ldf::<CG>(sh.add((r * D + c) as usize)) * (1.0 / (1.0 + exp(-gl)))
    };
    if !moe_out.is_null() && s0 == 0 {
        *moe_out.add((r * D + c) as usize) = acc;
    }
    if !out_out.is_null() && s0 == 0 {
        *out_out.add((r * D + c) as usize) = out;
    }
    kcommon::unroll!(s in 4 => {
        if s >= s0 && s < s1 {
            let o = (r as usize * 4 + s) * D as usize + c as usize;
            if fl & 2 != 0 {
                // streams stored as bf16: the same value as the f32-stored r(...) below
                let w = 2.0 * bf16::round(1.0 / (1.0 + exp(-*inj.add((r * ldi) as usize + s))));
                let rh = res as *mut u16;
                *rh.add(o) = bf16::from_f32(bf16::to_f32(*rh.add(o)) + bf16::round(out * w));
            } else if fl & 1 != 0 {
                let w = 2.0 * bf16::round(1.0 / (1.0 + exp(-*inj.add((r * ldi) as usize + s))));
                *res.add(o) = bf16::round(*res.add(o) + bf16::round(out * w));
            } else {
                let w = 2.0 / (1.0 + exp(-*inj.add((r * ldi) as usize + s)));
                *res.add(o) = *res.add(o) + out * w;
            }
        }
    });
}

/// The MoE tail in one launch: q4f_moe_dn (blocks y < items), the shared down GEMV (q4f_gemv_tc's blocks, ks 4:
/// 32 columns a block, like dn; blocks y < ceil(rows / 16), one per 16-row group, then dn at y - that) and q4f_moe_comb, run for (row, 32
/// columns) by whichever of its 9 blocks (8 items + the shared block) finishes last. Each piece is the separate
/// kernel's arithmetic, so the bits are the same. grid = (64, items + ceil(rows / 16)), block 256; cnt [rows][64]
/// zero (left zero). fl & 4 == 0 (f32 y).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_tail(y: *mut f32, a: *const f32, ids: *const i32, order: *const u32,
    dn_c: *const u8, dn_s: *const u8, gs_dn: *const f32, in_dn: *const f32, items: u32, sh: *mut f32, sact: *const f32,
    rows: u32, sh_w: *const u16, ks: u32, res: *mut f32, wts: *const f32, lg: *const f32, ldl: u32, inj: *const f32,
    ldi: u32, moe_out: *mut f32, out_out: *mut f32, fl: u32, cnt: *mut u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let flag: Shared<u32> = static_shared!(q4f_mt_flag, u32, 16 * 4);
    let bx = bid_x();
    let by = bid_y();
    let t = tid_x();
    let w = warp_id();
    let l = lane();
    let nbx = gdim_x();
    // the shared blocks first (y < ng): they start with the grid and overlap dn, and the dn blocks, spread over the
    // grid, are mostly the last to arrive and run the combines
    let ng = gdim_y() - items;
    if by >= ng {
        let item = dn_body(y, a, ids, order, dn_c, dn_s, gs_dn, in_dn, bx, by - ng);
        let r = item / TOPK;
        core::arch::asm!("membar.gl;", options(nostack));
        sync_threads();
        if t == 0 {
            let old = atomic_add_u32(cnt.add((r * nbx + bx) as usize), 1);
            flag.set(0, (old == TOPK) as u32);
        }
        sync_threads();
        if flag.at(0) != 0 && w < 4 {
            // the comb spread over 4 warps, one residual stream each (every warp the same acc / out)
            core::arch::asm!("membar.gl;", options(nostack));
            comb_part::<true>(res, y, ids, wts, sh, lg, ldl, inj, ldi, moe_out, out_out, core::ptr::null(), fl, core::ptr::null(), r, bx * 32 + l,
                w as usize, w as usize + 1);
            if w == 0 && l == 0 {
                core::ptr::write_volatile(cnt.add((r * nbx + bx) as usize), 0);
            }
        }
    } else {
        let g = by;
        crate::tc::gemv_tc_body(sh, D, sact, F, rows, F, sh_w, D, core::ptr::null(), 0, core::ptr::null(), 0,
            core::ptr::null(), 0, ks, 0, 1.0, core::ptr::null(), 0, bx, g);
        let r0 = g * 16;
        let m = if rows - r0 < 16 { rows - r0 } else { 16 };
        core::arch::asm!("membar.gl;", options(nostack));
        sync_threads();
        if t < m {
            let old = atomic_add_u32(cnt.add(((r0 + t) * nbx + bx) as usize), 1);
            flag.set(t, (old == TOPK) as u32);
        }
        sync_threads();
        // 2 rows at a time, 4 warps (one stream each) a row
        let mut rr = w >> 2;
        while rr < m {
            if flag.at(rr) != 0 {
                core::arch::asm!("membar.gl;", options(nostack));
                comb_part::<true>(res, y, ids, wts, sh, lg, ldl, inj, ldi, moe_out, out_out, core::ptr::null(), fl, core::ptr::null(), r0 + rr,
                    bx * 32 + l, (w & 3) as usize, (w & 3) as usize + 1);
                if (w & 3) == 0 && l == 0 {
                    core::ptr::write_volatile(cnt.add(((r0 + rr) * nbx + bx) as usize), 0);
                }
            }
            rr += 2;
        }
    }
}

/// First and end (exclusive) of the run of items in `order` with the expert of position p, or None when p is not
/// the first of its run (runs: equal experts next to each other in order; n = items).
#[inline(always)]
unsafe fn run_of(ids: *const i32, order: *const u32, p: u32, n: u32) -> Option<(i32, u32)> {
    let e = *ids.add(*order.add(p as usize) as usize);
    if e < 0 || e as u32 >= E {
        return None;
    }
    if p > 0 && *ids.add(*order.add(p as usize - 1) as usize) == e {
        return None;
    }
    let mut q = p + 1;
    while q < n && *ids.add(*order.add(q as usize) as usize) == e {
        q += 1;
    }
    Some((e, q))
}

/// q4f_moe_gu expert-major: the block of order position y handles every item of its expert run (it exits when y is
/// not a run start), each weight row read once for all of them; per item the arithmetic of q4f_moe_gu (same bits).
/// Same arguments and grid as q4f_moe_gu.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_gu_g(a: *mut f32, x: *const f32, ldx: u32, ids: *const i32, order: *const u32,
    gu_c: *const u8, gu_s: *const u8, gs_gu: *const f32, in_gu: *const f32, pxq: *const u32, pxs: *const f32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let Some((e, pend)) = run_of(ids, order, bid_y(), gdim_y()) else { return };
    let e = e as usize;
    let l = lane();
    let ig = *in_gu.add(e);
    let g = 1.0 / ig;
    let al_g = ig * *gs_gu.add(e * 2);
    let al_u = ig * *gs_gu.add(e * 2 + 1);
    let wc = gu_c.add(e * 1024 * 1024);
    let ws = gu_s.add(e * 1024 * 128);
    let j0 = (bid_x() * 8 + warp_id()) * GU_CPW;
    let mut cg = [[[0u32; 2]; 4]; 2];
    let mut cu = [[[0u32; 2]; 4]; 2];
    let mut sg = [[0u32; 4]; 2];
    let mut su = [[0u32; 4]; 2];
    kcommon::unroll!(q in 2 => {
        let (rg, ru) = ((j0 + q as u32) as usize, (F + j0 + q as u32) as usize);
        kcommon::unroll!(c in 4 => {
            let b = (l + 32 * c as u32) as usize;
            let pg = wc.add(rg * 1024 + b * 8) as *const u32;
            let pu = wc.add(ru * 1024 + b * 8) as *const u32;
            cg[q][c] = [*pg, *pg.add(1)];
            cu[q][c] = [*pu, *pu.add(1)];
            sg[q][c] = *ws.add(rg * 128 + b) as u32;
            su[q][c] = *ws.add(ru * 128 + b) as u32;
        });
    });
    let mut p = bid_y();
    while p < pend {
        let item = *order.add(p as usize);
        let r = item / TOPK;
        let xr = x.add(r as usize * ldx as usize);
        let mut xq = [[0u32; 8]; 4];
        let mut xs = [0.0f32; 4];
        if pxq.is_null() {
            kcommon::unroll!(c in 4 => {
                xs[c] = quant_blk(xr.add(((l + 32 * c as u32) * 16) as usize), g, &mut xq[c]);
            });
        } else {
            kcommon::unroll!(c in 4 => {
                let b = l + 32 * c as u32;
                let src = pxq.add(((item * 128 + b) * 8) as usize);
                let v0 = ldg_nc_v4(src);
                let v1 = ldg_nc_v4(src.add(4));
                xq[c] = [v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]];
                xs[c] = *pxs.add((item * 128 + b) as usize);
            });
        }
        kcommon::unroll!(q in 2 => {
            let j = j0 + q as u32;
            let mut tg = 0.0f32;
            let mut tu = 0.0f32;
            kcommon::unroll!(c in 4 => {
                tg += block_dot(cg[q][c][0], cg[q][c][1], &xq[c]) * (e4m3_to_f32(sg[q][c]) * xs[c]);
                tu += block_dot(cu[q][c][0], cu[q][c][1], &xq[c]) * (e4m3_to_f32(su[q][c]) * xs[c]);
            });
            tg = warp::sum(tg);
            tu = warp::sum(tu);
            if l == 0 {
                let hg = tg * al_g;
                let hu = tu * al_u;
                let (hg, hu) = (kcommon::bf16::round(hg), kcommon::bf16::round(hu));
                *a.add((item * F + j) as usize) = hg / (1.0 + exp(-hg)) * hu;
            }
        });
        p += 1;
    }
}

/// q4f_moe_dn expert-major (as q4f_moe_gu_g): same arguments, grid and bits as q4f_moe_dn.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_moe_dn_g(y: *mut f32, a: *const f32, ids: *const i32, order: *const u32,
    dn_c: *const u8, dn_s: *const u8, gs_dn: *const f32, in_dn: *const f32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let Some((e, pend)) = run_of(ids, order, bid_y(), gdim_y()) else { return };
    let e = e as usize;
    let l = lane();
    let id = *in_dn.add(e);
    let g = 1.0 / id;
    let al = id * *gs_dn.add(e);
    let wc = dn_c.add(e * 2048 * 256);
    let ws = dn_s.add(e * 2048 * 32);
    let c0 = (bid_x() * 8 + warp_id()) * DN_CPW;
    let mut cw = [[0u32; 2]; 4];
    let mut sw = [0u32; 4];
    kcommon::unroll!(q in 4 => {
        let col = (c0 + q as u32) as usize;
        let p = wc.add(col * 256 + l as usize * 8) as *const u32;
        cw[q] = [*p, *p.add(1)];
        sw[q] = *ws.add(col * 32 + l as usize) as u32;
    });
    let mut p = bid_y();
    while p < pend {
        let item = *order.add(p as usize);
        let mut xq = [0u32; 8];
        let xs = quant_blk(a.add((item * F + l * 16) as usize), g, &mut xq);
        kcommon::unroll!(q in 4 => {
            let t = warp::sum(block_dot(cw[q][0], cw[q][1], &xq) * (e4m3_to_f32(sw[q]) * xs));
            if l == 0 {
                *y.add((item * D + c0 + q as u32) as usize) = t * al;
            }
        });
        p += 1;
    }
}

/// Recipe B staged CPU experts (prompt pieces, fe-q4 stage.rs): the x quant of compact items for q4f_moe_gu_g's
/// pxq / pxs path. Item i (row rowof[i], group slot ids[i]), block b: quant_blk(x[row] + 16 b, 1 / in_gu[slot]), the
/// quant q4f_moe_gu / gu_g do themselves (same bits). grid = ceil(n * 128 / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_stage_qx(pxq: *mut u32, pxs: *mut f32, x: *const f32, ldx: u32, ids: *const i32,
    rowof: *const u32, in_gu: *const f32, n: u32) {
    let t = bid_x() * 256 + tid_x();
    if t >= n * 128 {
        return;
    }
    let (i, b) = (t / 128, t % 128);
    let ig = *in_gu.add(*ids.add(i as usize) as usize);
    let g = 1.0 / ig;
    let mut q = [0u32; 8];
    let s = quant_blk(x.add((*rowof.add(i as usize) * ldx + b * 16) as usize), g, &mut q);
    let o = pxq.add((t * 8) as usize);
    kcommon::unroll!(j in 8 => { *o.add(j) = q[j]; });
    *pxs.add(t as usize) = s;
}

/// Recipe B staged CPU experts: the down outputs of compact items (f32 [n][D], q4f_moe_dn_g) rounded to bf16 (RNE,
/// as the CPU pool's to_bf16) into rows dst[i] of the grouped y (the rows the CPU pool would fill).
/// grid = ceil(n * D / 256), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_stage_y(y16: *mut u16, y: *const f32, dst: *const u32, n: u32) {
    let t = bid_x() * 256 + tid_x();
    if t >= n * D {
        return;
    }
    let (i, c) = (t / D, t % D);
    *y16.add((*dst.add(i as usize) * D + c) as usize) = kcommon::bf16::from_f32(*y.add(t as usize));
}

/// Recipe B: the CPU items of one MoE call into the mailbox (fe-q4cpu pool.rs layout): items[j] = (row, expert, dest
/// = j) for the j-th item (row-major) with id >= 1024, hdr = [layer, rows, n_items]. One thread (<= 64 rows).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_off_items(items: *mut u32, hdr: *mut u32, ids: *const i32, rows: u32, layer: u32) {
    if tid_x() != 0 || bid_x() != 0 {
        return;
    }
    let mut j = 0u32;
    let mut i = 0u32;
    while i < rows * TOPK {
        let e = *ids.add(i as usize);
        if e >= 1024 {
            *items.add((2 * j) as usize) = (i / TOPK) | (((e - 1024) as u32) << 16);
            *items.add((2 * j + 1) as usize) = j;
            j += 1;
        }
        i += 1;
    }
    *hdr = layer;
    *hdr.add(1) = rows;
    *hdr.add(2) = j;
}
