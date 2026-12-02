//! The grouped MoE for decode windows: each expert's trellis is read once a window, however many rows picked it,
//! with every row's bits equal to the per-(row, slot) path (`moe.rs`) and so to fe-exl3's `Linear` of that expert.
//!
//! Four launches:
//!   moe_route   one block: the window's "places" (one per distinct routed expert, in order of first pick; the
//!               shared expert last) and each (row, slot) item's position: the members of a place are contiguous
//!               positions, in item order (row, then slot)
//!   moe_rot     the rotated gate / up inputs of every position (exl3_rot_in's math with the place's suh)
//!   moe_gu_*    gate and up of every (place, matrix, 128 columns, K split), each member a 1-row-form GEMV in 8-row
//!               passes (the v8 g1 chain: a row's sums do not depend on the other members). Partials go to z; the
//!               last of a (place, 128 columns)'s 2 x sk programs adds them in split order, finishes gate and up
//!               (H, svh), applies the SwiGLU and writes down's rotated input (moe_act's math)
//!   moe_dn_*    down of every (place, 128 columns), finished in the program (one K split); the program that
//!               completes a (row, 128 columns) adds that row's slots in moe_combine's order
//!
//! Positions: routed items first (place by place), then the shared slot of each row (one place, R members).
//!
//! Each expert GEMV runs k-exl3's body.rs (after TensorFold's EXL3 linear and exllamav3, MIT); see lib.rs and NOTICE.

use crate::body::*;
use crate::moe::{act_fn, rot4_store, swiglu};
use crate::util::*;
use crate::width::{by_width, Code, Width};
use kcommon::mma::mma_f16_16816;
use kcommon::smem::{dyn_base, Shared};
use kcommon::{bid_x, bid_y, lane, static_shared, sync_threads, tid_x, warp_id};

/// Route outputs, in one u32 buffer (offsets in words): a header [0] routed places, [1] positions used (routed
/// items + rows), [2] rows, [3] topk, [4] cap (the launch's max places: min(rows topk, experts) + 1), [5] the call's
/// epoch (decode route: the ready flags' value), then place_e [cap], place_start [cap],
/// place_cnt [cap], pos [rows * slots] (u32::MAX: skipped item), row_of [rows * slots], exp_of [rows * slots] (the
/// position's expert, u32::MAX: shared), want [rows] (valid slots + 1). `ROUTE_WORDS` gives the size.
#[derive(Clone, Copy)]
pub(crate) struct Route {
    pub(crate) base: *mut u32,
    pub(crate) rows: u32,
    pub(crate) topk: u32,
    pub(crate) cap: u32,
    pub(crate) items: u32,
}

pub(crate) const HDR: u32 = 6;

impl Route {
    /// A route written by moe_route (the header read back).
    #[inline(always)]
    pub(crate) unsafe fn read(base: *const u32) -> Route {
        let (rows, topk, cap) = (*base.add(2), *base.add(3), *base.add(4));
        Route { base: base as *mut u32, rows, topk, cap, items: rows * (topk + 1) }
    }
    #[inline(always)]
    pub(crate) unsafe fn places(&self) -> u32 {
        *self.base
    }
    #[inline(always)]
    pub(crate) unsafe fn used(&self) -> u32 {
        *self.base.add(1)
    }
    #[inline(always)]
    pub(crate) unsafe fn place_e(&self) -> *mut u32 {
        self.base.add(HDR as usize)
    }
    #[inline(always)]
    pub(crate) unsafe fn place_start(&self) -> *mut u32 {
        self.base.add((HDR + self.cap) as usize)
    }
    #[inline(always)]
    pub(crate) unsafe fn place_cnt(&self) -> *mut u32 {
        self.base.add((HDR + 2 * self.cap) as usize)
    }
    #[inline(always)]
    pub(crate) unsafe fn pos(&self) -> *mut u32 {
        self.base.add((HDR + 3 * self.cap) as usize)
    }
    #[inline(always)]
    pub(crate) unsafe fn row_of(&self) -> *mut u32 {
        self.base.add((HDR + 3 * self.cap + self.items) as usize)
    }
    #[inline(always)]
    pub(crate) unsafe fn exp_of(&self) -> *mut u32 {
        self.base.add((HDR + 3 * self.cap + 2 * self.items) as usize)
    }
    #[inline(always)]
    pub(crate) unsafe fn want(&self) -> *mut u32 {
        self.base.add((HDR + 3 * self.cap + 3 * self.items) as usize)
    }
    /// The prompt route's extra words after want (prompt.rs): [0] work items, cnt [E], estart [E], fill [E], work [2 n].
    #[inline(always)]
    pub(crate) unsafe fn extra(&self) -> *mut u32 {
        self.base.add((HDR + 3 * self.cap + 3 * self.items + self.rows) as usize)
    }
}

/// Max routed items one route launch handles (rows * topk), one block of 1024 threads, ids staged in smem.
pub const ROUTE_MAX: u32 = 1024;

/// grid 1, 1024 threads. ids i32 [rows][topk]; cap = min(rows * topk, experts) + 1 (the shared place); epoch: a
/// persistent counter (one u32, zero at allocation), advanced once a call.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_route(ids: *const i32, rows: u32, topk: u32, experts: u32, route: *mut u32, cap: u32, epoch: *mut u32) {
    route_body::<true>(ids, rows, topk, experts, route, cap, epoch);
}

/// `moe_route` for a layer without a shared expert (Inkling): no shared place and no shared positions (their pos
/// entries are u32::MAX), positions used = the valid routed items, want [r] = the row's valid slots (0 for a row
/// without one: the down launch writes it as zeros).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_route_ns(ids: *const i32, rows: u32, topk: u32, experts: u32, route: *mut u32, cap: u32, epoch: *mut u32) {
    route_body::<false>(ids, rows, topk, experts, route, cap, epoch);
}

/// The route; SH: the layer has a shared expert (its place last, one position a row after the routed items).
#[inline(always)]
unsafe fn route_body<const SH: bool>(ids: *const i32, rows: u32, topk: u32, experts: u32, route: *mut u32, cap: u32, epoch: *mut u32) {
    pdl_trigger();
    pdl_wait();
    let n = rows * topk;
    let slots = topk + 1;
    let rt = Route { base: route, rows, topk, cap, items: rows * slots };
    let sid = static_shared!(route_ids, u32, 4096); // the items' experts (u32::MAX: invalid)
    let sfirst = static_shared!(route_first, u32, 4096); // index of the first item with the same expert
    let t = tid_x();
    let nt = 1024;
    let mut j = t;
    while j < n {
        let e = *ids.add(j as usize);
        sid.add(j).st(if e < 0 || e as u32 >= experts { u32::MAX } else { e as u32 });
        j += nt;
    }
    sync_threads();
    // first occurrence of each item's expert
    let mut j = t;
    while j < n {
        let e = sid.at(j);
        let mut f = j;
        if e != u32::MAX {
            let mut i = 0;
            while i < j {
                if sid.at(i) == e {
                    f = i;
                    break;
                }
                i += 1;
            }
        }
        sfirst.add(j).st(f);
        j += nt;
    }
    sync_threads();
    // position of each valid item: items of earlier places (first occurrence before mine), then my rank in my place
    let mut j = t;
    while j < n {
        let e = sid.at(j);
        let (r, s) = (j / topk, j % topk);
        if e == u32::MAX {
            *rt.pos().add((r * slots + s) as usize) = u32::MAX;
        } else {
            let f = sfirst.at(j);
            let (mut before, mut rank, mut cnt, mut place) = (0u32, 0u32, 0u32, 0u32);
            let mut i = 0;
            while i < n {
                let ei = sid.at(i);
                if ei != u32::MAX {
                    let fi = sfirst.at(i);
                    if fi < f {
                        before += 1;
                        if fi == i {
                            place += 1;
                        }
                    }
                    if ei == e {
                        cnt += 1;
                        if i < j {
                            rank += 1;
                        }
                    }
                }
                i += 1;
            }
            let q = before + rank;
            *rt.pos().add((r * slots + s) as usize) = q;
            *rt.row_of().add(q as usize) = r;
            *rt.exp_of().add(q as usize) = e;
            if f == j {
                *rt.place_e().add(place as usize) = e;
                *rt.place_start().add(place as usize) = before;
                *rt.place_cnt().add(place as usize) = cnt;
            }
        }
        j += nt;
    }
    // per row: valid slots + the shared one; the shared place
    let mut r = t;
    while r < rows {
        let mut v = SH as u32;
        let mut s = 0;
        while s < topk {
            if sid.at(r * topk + s) != u32::MAX {
                v += 1;
            }
            s += 1;
        }
        *rt.want().add(r as usize) = v;
        r += nt;
    }
    if t == 0 {
        let (mut valid, mut places) = (0u32, 0u32);
        let mut i = 0;
        while i < n {
            if sid.at(i) != u32::MAX {
                valid += 1;
                if sfirst.at(i) == i {
                    places += 1;
                }
            }
            i += 1;
        }
        *rt.base = places;
        *rt.base.add(1) = if SH { valid + rows } else { valid };
        *rt.base.add(2) = rows;
        *rt.base.add(3) = topk;
        *rt.base.add(4) = cap;
        let ep = *epoch + 1;
        *epoch = ep;
        *rt.base.add(5) = ep;
        if SH {
            *rt.place_e().add(places as usize) = u32::MAX; // the shared expert
            *rt.place_start().add(places as usize) = valid;
            *rt.place_cnt().add(places as usize) = rows;
        }
    }
    sync_threads();
    // shared slot positions (after the routed items)
    let mut r = t;
    while r < rows {
        let mut valid = 0u32;
        let mut i = 0;
        while i < n {
            if sid.at(i) != u32::MAX {
                valid += 1;
            }
            i += 1;
        }
        if SH {
            let q = valid + r;
            *rt.pos().add((r * slots + topk) as usize) = q;
            *rt.row_of().add(q as usize) = r;
            *rt.exp_of().add(q as usize) = u32::MAX;
        } else {
            *rt.pos().add((r * slots + topk) as usize) = u32::MAX;
        }
        r += nt;
    }
}

/// Rotated gate / up inputs of every position: grid (dims / 512, rows * slots), 128 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_rot(
    x: *const u8,
    x_f32: u32,
    x_stride: u32,
    route: *const u32,
    suh_g: *const u16,
    suh_u: *const u16,
    sh_suh_g: *const u16,
    sh_suh_u: *const u16,
    xg: *mut u16,
    xu: *mut u16,
    k: u32,
) {
    // trigger after the wait: gate / up then start only once the route is complete (they read it before their wait)
    pdl_wait();
    pdl_trigger();
    let blk = bid_x() * 4 + warp_id();
    let q = bid_y();
    let rt = Route::read(route);
    if blk * 128 >= k || q >= rt.used() {
        return;
    }
    let e = *rt.exp_of().add(q as usize);
    let (sg, su) = if e == u32::MAX { (sh_suh_g, sh_suh_u) } else { (suh_g.add((e * k) as usize), suh_u.add((e * k) as usize)) };
    let ln = lane();
    let c = blk * 128 + 4 * ln;
    let r = *rt.row_of().add(q as usize);
    let v = load4(x, x_f32, (r * x_stride + c) as usize);
    let at = (q * k + c) as usize;
    rot4_store(v, sg, c, ln, xg, at);
    rot4_store(v, su, c, ln, xu, at);
}

/// The v8 g1 GEMV of `m` contiguous rows (8-row passes) for one (128-column block nb, K split): gemv8_body's main loop
/// and warp reduction, the same instructions on the same values. Each row's warp-summed partial of this split
/// either goes to z (z + row * zrow + col0 + c) or, with `fin` (one split), is finished (H, svh / sqrt(128)) as f32 into
/// y [row][n].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn g1_rows<const BITS: u32, const WK: u32, const LW: usize, const G: usize>(
    xh: *const u16,
    trellis: *const u32,
    svh: *const u16,
    m: u32,
    n: u32,
    k: u32,
    sk: u32,
    nb: u32,
    split: u32,
    fin: bool,
    y: *mut f32,
    z: *mut f32,
    zrow: u32,
    ready: *const u32,
    epoch: u32,
) {
    g1_rows_w::<Code<BITS, LW>, WK, G>(xh, trellis, svh, m, n, k, sk, nb, split, fin, y, z, zrow, ready, epoch)
}

/// `g1_rows` for any trellis width `W` (crate::width: body.rs's calls for that width code); the loop, the passes and
/// the reduction are the same for every width.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn g1_rows_w<W: Width, const WK: u32, const G: usize>(
    xh: *const u16,
    trellis: *const u32,
    svh: *const u16,
    m: u32,
    n: u32,
    k: u32,
    sk: u32,
    nb: u32,
    split: u32,
    fin: bool,
    y: *mut f32,
    z: *mut f32,
    zrow: u32,
    ready: *const u32,
    epoch: u32,
) {
    let tw = W::TW;
    let stride_k = 8 * tw;
    let stride_nb = (k / 16) * 8 * tw;
    let red: Shared<f32> = dyn_base();
    let warp = warp_id();
    let ln = lane();
    let g = ln >> 2;
    let t = ln & 3;
    let per_warp = (k / 16) / sk / WK;
    let kt0 = split * per_warp * WK + warp * per_warp;
    let tiles = trellis.add((nb * stride_nb) as usize);
    let col0 = nb * 128;
    let rh = min_u(m, 8);
    let (word, off) = W::lane_start(ln);
    let rows_pass = 8 * G as u32;
    let mut m0 = 0;
    while m0 < m {
        let rr = min_u(rows_pass, m - m0);
        let mut acc = [[[0f32; 4]; G]; 8];
        // B columns: member row 8 gi + g of the pass, clamped inside the pass (extra rows are dropped)
        let mut xp = [xh as *const u32; G];
        unroll!(2, gi, {
            if gi < G {
                xp[gi] = xh.add(((m0 + min_u(8 * gi as u32 + g, rr - 1)) * k) as usize) as *const u32;
            }
        });
        let tile = tiles.add((kt0 * stride_k) as usize);
        if m0 == 0 {
            W::prefetch(tile, stride_k, min_u(per_warp, 6), ln);
        }
        let mut cur = W::load_step(tile, word);
        if m0 == 0 {
            // the weights (and the route, written 2+ launches back) do not depend on the previous kernel: the first
            // steps are already on their way when the rows become readable. With a ready flag (down), only this
            // place's rows are waited for (the gate / up epilogues that wrote them), not the whole previous grid
            if ready.is_null() {
                pdl_wait();
            } else {
                while ld_acquire_gpu(ready) != epoch {}
            }
        }
        let mut i = 0;
        while i < per_warp {
            let xo = ((kt0 + i) * 8 + t) as usize;
            let mut bx = [[0u32; 2]; G];
            unroll!(2, gi, {
                if gi < G {
                    bx[gi] = [ldg_u32(xp[gi].add(xo)), ldg_u32(xp[gi].add(xo + 4))];
                }
            });
            W::prefetch_ahead(tile, stride_k, i, per_warp, ln);
            let nxt = if i + 1 < per_warp { W::load_step(tile.add(((i + 1) * stride_k) as usize), word) } else { cur };
            unroll!(8, j, {
                let a = W::decode_a(&cur[j], off);
                unroll!(2, gi, {
                    if gi < G {
                        mma_f16_16816(&mut acc[j][gi], a, bx[gi]);
                    }
                });
            });
            cur = nxt;
            i += 1;
        }
        // per 8-row group: group8_reduce's partial-sum exchange, then finish or store the partial
        unroll!(2, gi, {
            let rlo = 8 * gi as u32;
            if gi < G && rlo < rr {
                let rn = min_u(rr - rlo, 8);
                sync_threads();
                unroll!(8, j, {
                    let col = j as u32 * 16 + g;
                    let r = 2 * t;
                    if r < rn {
                        red.add((warp * rh + r) * 128 + col).st(acc[j][gi][0]);
                        red.add((warp * rh + r) * 128 + col + 8).st(acc[j][gi][2]);
                    }
                    if r + 1 < rn {
                        red.add((warp * rh + r + 1) * 128 + col).st(acc[j][gi][1]);
                        red.add((warp * rh + r + 1) * 128 + col + 8).st(acc[j][gi][3]);
                    }
                });
                sync_threads();
                let mut r = warp;
                while r < rn {
                    let mut v = red.add(r * 128 + 4 * ln).cast::<[f32; 4]>().ld();
                    let mut w = 1;
                    while w < WK {
                        let q = red.add((w * rh + r) * 128 + 4 * ln).cast::<[f32; 4]>().ld();
                        v = [v[0] + q[0], v[1] + q[1], v[2] + q[2], v[3] + q[3]];
                        w += 1;
                    }
                    let row = m0 + rlo + r;
                    if fin {
                        finish(v, ln, svh, col0 + 4 * ln, y as *mut u8, 1, (row * n + col0 + 4 * ln) as usize);
                    } else {
                        stg_v4f(z.add((row * zrow + col0 + 4 * ln) as usize), v);
                    }
                    r += WK;
                }
            }
        });
        sync_threads();
        m0 += rows_pass;
    }
}

/// Gate / up + SwiGLU epilogue. grid (2 * sk * width / 128, cap), WK * 32 threads, dynamic smem WK * 8 * 512 bytes.
/// z f32 [positions][2][sk][width]; cnt [cap][width / 128] (zero at rest).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gu_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize, const WK: u32, const G: usize>(
    xg: *const u16,
    xu: *const u16,
    route: *const u32,
    w1: *const u32,
    w3: *const u32,
    svh1: *const u16,
    svh3: *const u16,
    sh_w1: *const u32,
    sh_w3: *const u32,
    sh_svh1: *const u16,
    sh_svh3: *const u16,
    suh_d: *const u16,
    sh_suh_d: *const u16,
    z: *mut f32,
    cnt: *mut u32,
    xd: *mut u16,
    dw: u32,
    ready: *mut u32,
    sk: u32,
    limit: f32,
) {
    let (dims, width) = (dw >> 16, dw & 0xffff);
    // no wait here: the route is complete (moe_rot triggers after its wait), g1_rows waits after its first weight loads
    let p = bid_y();
    let rt = Route::read(route);
    if p > rt.places() {
        return;
    }
    let e = *rt.place_e().add(p as usize);
    let start = *rt.place_start().add(p as usize);
    let m = *rt.place_cnt().add(p as usize);
    let nbs = width / 128;
    let per_mat = nbs * sk;
    let mat = bid_x() / per_mat;
    let bid = bid_x() % per_mat;
    let (nb, split) = (bid % nbs, bid / nbs);
    let shared = e == u32::MAX;
    let (k, n) = (dims, width);
    let xh = if mat == 0 { xg } else { xu }.add((start * k) as usize);
    let zrow = 2 * sk * width;
    let zp = z.add((((start * 2 + mat) * sk + split) * width) as usize);
    if shared {
        let tr = if mat == 0 { sh_w1 } else { sh_w3 };
        g1_rows::<BS, WK, LS, G>(xh, tr, sh_svh1, m, n, k, sk, nb, split, false, z, zp, zrow, core::ptr::null(), 0);
    } else {
        let words = (k / 16) * (n / 16) * 8 * BR;
        let tr = if mat == 0 { w1 } else { w3 }.add((e * words) as usize);
        g1_rows::<BR, WK, LR, G>(xh, tr, svh1, m, n, k, sk, nb, split, false, z, zp, zrow, core::ptr::null(), 0);
    }
    pdl_trigger();
    // the last of the place's 2 x sk programs for these 128 columns finishes gate and up and applies the SwiGLU
    let last = static_shared!(gu_last, u32, 4);
    fence_gpu();
    sync_threads();
    if tid_x() == 0 {
        let old = atomic_add_u32(cnt.add((p * nbs + nb) as usize), 1);
        last.st((old == 2 * sk - 1) as u32);
    }
    sync_threads();
    if last.ld() == 0 {
        return;
    }
    fence_gpu();
    let ln = lane();
    let col0 = nb * 128;
    let c = col0 + 4 * ln;
    let (s1, s3, sd) = if shared {
        (sh_svh1, sh_svh3, sh_suh_d)
    } else {
        (svh1.add((e * n) as usize), svh3.add((e * n) as usize), suh_d.add((e * n) as usize))
    };
    let mut r = warp_id();
    while r < m {
        let q = start + r;
        let at = |mat: u32| ((q * 2 + mat) * sk * width + c) as usize;
        let mut gv = ldcg_v4(z.add(at(0)));
        let mut uv = ldcg_v4(z.add(at(1)));
        let mut sp = 1;
        while sp < sk {
            let o = ldcg_v4(z.add(at(0) + (sp * width) as usize));
            gv = [gv[0] + o[0], gv[1] + o[1], gv[2] + o[2], gv[3] + o[3]];
            let o = ldcg_v4(z.add(at(1) + (sp * width) as usize));
            uv = [uv[0] + o[0], uv[1] + o[1], uv[2] + o[2], uv[3] + o[3]];
            sp += 1;
        }
        let gf = finish_v(gv, ln, s1, c);
        let uf = finish_v(uv, ln, s3, c);
        let h = [swiglu(gf[0], uf[0], limit), swiglu(gf[1], uf[1], limit), swiglu(gf[2], uf[2], limit), swiglu(gf[3], uf[3], limit)];
        rot4_store(h, sd, c, ln, xd, (q * width + c) as usize);
        r += WK;
    }
    if tid_x() == 0 {
        *cnt.add((p * nbs + nb) as usize) = 0;
    }
    // this place's rows of down's input are complete once all its column blocks have run this epilogue: publish
    // ready[2 p] = the call's epoch (ready[2 p + 1] counts the epilogues, back to zero at rest)
    fence_gpu();
    sync_threads();
    if tid_x() == 0 {
        let done = atomic_add_u32(ready.add((2 * p + 1) as usize), 1);
        if done == nbs - 1 {
            *ready.add((2 * p + 1) as usize) = 0;
            st_release_gpu(ready.add((2 * p) as usize), *rt.base.add(5));
        }
    }
}

#[inline(always)]
unsafe fn ld_acquire_gpu(p: *const u32) -> u32 {
    let v: u32;
    core::arch::asm!("ld.acquire.gpu.global.u32 {0}, [{1}];", out(reg32) v, in(reg64) p, options(nostack));
    v
}

#[inline(always)]
unsafe fn st_release_gpu(p: *mut u32, v: u32) {
    core::arch::asm!("st.release.gpu.global.u32 [{0}], {1};", in(reg64) p, in(reg32) v, options(nostack));
}

/// `finish`'s values (H over the 128 columns, * HAD_SCALE * svh) without the store.
#[inline(always)]
unsafe fn finish_v(mut v: [f32; 4], ln: u32, svh: *const u16, col: u32) -> [f32; 4] {
    fwht128(&mut v, ln);
    let (s0, s1) = ldg_v2u(svh.add(col as usize) as *const u32);
    let (a, b) = h2_to_f32(s0);
    let (c, d) = h2_to_f32(s1);
    [v[0] * HAD_SCALE * a, v[1] * HAD_SCALE * b, v[2] * HAD_SCALE * c, v[3] * HAD_SCALE * d]
}

/// Down + combine. grid (dims / 128, cap), WK * 32 threads, dynamic smem WK * 8 * 512 bytes; one K split.
/// yd f32 [positions][dims]; cnt [rows][dims / 128] (zero at rest); out f32 [rows][dims].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dn_body<const BR: u32, const LR: usize, const BS: u32, const LS: usize, const WK: u32, const G: usize>(
    xd: *const u16,
    route: *const u32,
    w2: *const u32,
    svh2: *const u16,
    sh_w2: *const u32,
    sh_svh2: *const u16,
    wts: *const f32,
    yd: *mut f32,
    cnt: *mut u32,
    out: *mut f32,
    dims: u32,
    width: u32,
    ready: *const u32,
    ps_region: *mut u8,
    ps_slot: u32,
    ps_epoch: *const u32,
) {
    // ps_region not null: the combined rows go into the TP2 exchange's send slot (fe-fabric presend; the slot of the next
    // exchange from the device epoch, written by a completed earlier exchange) instead of `out`
    let out = if ps_region.is_null() {
        out
    } else {
        let seq = core::ptr::read_volatile(ps_epoch) + 1;
        ps_region.add((2 * ps_slot + 256 + (seq & 1) * ps_slot) as usize) as *mut f32
    };
    // no wait here: gate / up's programs trigger after their own wait (the route is complete); g1_rows waits for this
    // place's ready flag (ready null: for the whole gate / up grid) after its first weight loads
    let p = bid_y();
    let rt = Route::read(route);
    let (topk, slots) = (rt.topk, rt.topk + 1);
    if p > rt.places() {
        return;
    }
    let e = *rt.place_e().add(p as usize);
    let start = *rt.place_start().add(p as usize);
    let m = *rt.place_cnt().add(p as usize);
    let nb = bid_x();
    let (k, n) = (width, dims);
    let xh = xd.add((start * k) as usize);
    let y = yd.add((start * n) as usize);
    let (rp, ep) = if ready.is_null() { (ready, 0) } else { (ready.add((2 * p) as usize), *rt.base.add(5)) };
    if e == u32::MAX {
        g1_rows::<BS, WK, LS, G>(xh, sh_w2, sh_svh2, m, n, k, 1, nb, 0, true, y, y, 0, rp, ep);
    } else {
        let words = (k / 16) * (n / 16) * 8 * BR;
        g1_rows::<BR, WK, LR, G>(xh, w2.add((e * words) as usize), svh2.add((e * n) as usize), m, n, k, 1, nb, 0, true, y, y, 0, rp, ep);
    }
    pdl_trigger();
    // each member's row: the program that brings its (row, 128 columns) to `want` arrivals adds the row's slots
    fence_gpu();
    sync_threads();
    let nbs = dims / 128;
    let ln = lane();
    let c = nb * 128 + 4 * ln;
    let mut i = warp_id();
    while i < m {
        let r = *rt.row_of().add((start + i) as usize);
        let mut old = 0;
        if ln == 0 {
            old = atomic_add_u32(cnt.add((r * nbs + nb) as usize), 1);
        }
        old = kcommon::warp::shfl_idx_u32(old, 0);
        if old + 1 == *rt.want().add(r as usize) {
            fence_gpu();
            let mut acc = [0f32; 4];
            let mut s = 0;
            while s < topk {
                let q = *rt.pos().add((r * slots + s) as usize);
                if q != u32::MAX {
                    let w = *wts.add((r * topk + s) as usize);
                    let yv = ldcg_v4(yd.add((q * dims + c) as usize));
                    acc = [acc[0] + w * yv[0], acc[1] + w * yv[1], acc[2] + w * yv[2], acc[3] + w * yv[3]];
                }
                s += 1;
            }
            let q = *rt.pos().add((r * slots + topk) as usize);
            let yv = ldcg_v4(yd.add((q * dims + c) as usize));
            acc = [acc[0] + yv[0], acc[1] + yv[1], acc[2] + yv[2], acc[3] + yv[3]];
            stg_v4f(out.add((r * dims + c) as usize), acc);
            if ln == 0 {
                *cnt.add((r * nbs + nb) as usize) = 0;
            }
        }
        i += WK;
    }
    // with ready flags nothing above waited for the previous grid: wait now (gate / up has finished by then), so this
    // grid's completion still implies its predecessors' and launches further down the stream may rely on it
    pdl_wait();
}

macro_rules! moe_grouped {
    ($gu:ident, $dn:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $wk:literal) => {
        moe_grouped!($gu, $dn, $br, $lr, $bs, $ls, $wk, 1);
    };
    ($gu:ident, $dn:ident, $br:literal, $lr:literal, $bs:literal, $ls:literal, $wk:literal, $g:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $gu(
            xg: *const u16,
            xu: *const u16,
            route: *const u32,
            w1: *const u32,
            w3: *const u32,
            svh1: *const u16,
            svh3: *const u16,
            sh_w1: *const u32,
            sh_w3: *const u32,
            sh_svh1: *const u16,
            sh_svh3: *const u16,
            suh_d: *const u16,
            sh_suh_d: *const u16,
            z: *mut f32,
            cnt: *mut u32,
            xd: *mut u16,
            dw: u32,
            ready: *mut u32,
            sk: u32,
            limit: f32,
        ) {
            gu_body::<$br, $lr, $bs, $ls, $wk, $g>(
                xg, xu, route, w1, w3, svh1, svh3, sh_w1, sh_w3, sh_svh1, sh_svh3, suh_d, sh_suh_d, z,
                cnt, xd, dw, ready, sk, limit,
            );
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $dn(
            xd: *const u16,
            route: *const u32,
            w2: *const u32,
            svh2: *const u16,
            sh_w2: *const u32,
            sh_svh2: *const u16,
            wts: *const f32,
            yd: *mut f32,
            cnt: *mut u32,
            out: *mut f32,
            dims: u32,
            width: u32,
            ready: *const u32,
            ps_region: *mut u8,
            ps_slot: u32,
            ps_epoch: *const u32,
        ) {
            dn_body::<$br, $lr, $bs, $ls, $wk, $g>(
                xd, route, w2, svh2, sh_w2, sh_svh2, wts, yd, cnt, out, dims, width, ready, ps_region, ps_slot, ps_epoch,
            );
        }
    };
}

// moe_{gu,dn}_r{routed bits}s{shared bits}_w4: the pack's combinations (routed 3 or 2 with shared 4 or 5; DSpark 4
// with 6) and the rest of 2..4 x 4..6
moe_grouped!(moe_gu_r2s4_w4, moe_dn_r2s4_w4, 2, 2, 4, 2, 4);
moe_grouped!(moe_gu_r2s5_w4, moe_dn_r2s5_w4, 2, 2, 5, 3, 4);
moe_grouped!(moe_gu_r2s6_w4, moe_dn_r2s6_w4, 2, 2, 6, 3, 4);
moe_grouped!(moe_gu_r3s4_w4, moe_dn_r3s4_w4, 3, 2, 4, 2, 4);
moe_grouped!(moe_gu_r3s5_w4, moe_dn_r3s5_w4, 3, 2, 5, 3, 4);
moe_grouped!(moe_gu_r3s6_w4, moe_dn_r3s6_w4, 3, 2, 6, 3, 4);
moe_grouped!(moe_gu_r4s4_w4, moe_dn_r4s4_w4, 4, 2, 4, 2, 4);
moe_grouped!(moe_gu_r4s5_w4, moe_dn_r4s5_w4, 4, 2, 5, 3, 4);
moe_grouped!(moe_gu_r4s6_w4, moe_dn_r4s6_w4, 4, 2, 6, 3, 4);
// 8 warps (the plans exl3-tune prefers for a lone 5120 x 1152 expert projection: sk 5 x wk 8)
moe_grouped!(moe_gu_r2s4_w8, moe_dn_r2s4_w8, 2, 2, 4, 2, 8);
moe_grouped!(moe_gu_r2s5_w8, moe_dn_r2s5_w8, 2, 2, 5, 3, 8);
moe_grouped!(moe_gu_r2s6_w8, moe_dn_r2s6_w8, 2, 2, 6, 3, 8);
moe_grouped!(moe_gu_r3s4_w8, moe_dn_r3s4_w8, 3, 2, 4, 2, 8);
moe_grouped!(moe_gu_r3s5_w8, moe_dn_r3s5_w8, 3, 2, 5, 3, 8);
moe_grouped!(moe_gu_r3s6_w8, moe_dn_r3s6_w8, 3, 2, 6, 3, 8);
moe_grouped!(moe_gu_r4s4_w8, moe_dn_r4s4_w8, 4, 2, 4, 2, 8);
moe_grouped!(moe_gu_r4s5_w8, moe_dn_r4s5_w8, 4, 2, 5, 3, 8);
moe_grouped!(moe_gu_r4s6_w8, moe_dn_r4s6_w8, 4, 2, 6, 3, 8);
// 16-row passes (windows of 9.. rows: the shared expert, every row a member, is decoded once per 16 rows instead of 8;
// a row's bits are the 8-row form's)
moe_grouped!(moe_gu_r2s4_w4_g2, moe_dn_r2s4_w4_g2, 2, 2, 4, 2, 4, 2);
moe_grouped!(moe_gu_r2s5_w4_g2, moe_dn_r2s5_w4_g2, 2, 2, 5, 3, 4, 2);
moe_grouped!(moe_gu_r2s6_w4_g2, moe_dn_r2s6_w4_g2, 2, 2, 6, 3, 4, 2);
moe_grouped!(moe_gu_r3s4_w4_g2, moe_dn_r3s4_w4_g2, 3, 2, 4, 2, 4, 2);
moe_grouped!(moe_gu_r3s5_w4_g2, moe_dn_r3s5_w4_g2, 3, 2, 5, 3, 4, 2);
moe_grouped!(moe_gu_r3s6_w4_g2, moe_dn_r3s6_w4_g2, 3, 2, 6, 3, 4, 2);
moe_grouped!(moe_gu_r4s4_w4_g2, moe_dn_r4s4_w4_g2, 4, 2, 4, 2, 4, 2);
moe_grouped!(moe_gu_r4s5_w4_g2, moe_dn_r4s5_w4_g2, 4, 2, 5, 3, 4, 2);
moe_grouped!(moe_gu_r4s6_w4_g2, moe_dn_r4s6_w4_g2, 4, 2, 6, 3, 4, 2);

/// Gate / up of a mixed-width layer without a shared expert (Inkling): `gu_body`'s launch and epilogue, each place's
/// trellis at its own word offset and width from `tab` ([experts][4] u32: gate / up word offset, gate / up width code
/// b2, down word offset, down b2; gate and up share both), and the model's activation (`crate::moe::act`: mode
/// `act`, parameters p0 / p1). grid (2 * sk * width / 128, cap), WK * 32 threads, dynamic smem WK * 8 * 512 bytes.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gu_mix_body<const WK: u32, const G: usize>(
    xg: *const u16,
    xu: *const u16,
    route: *const u32,
    w1: *const u32,
    w3: *const u32,
    svh1: *const u16,
    svh3: *const u16,
    tab: *const u32,
    suh_d: *const u16,
    z: *mut f32,
    cnt: *mut u32,
    xd: *mut u16,
    dw: u32,
    ready: *mut u32,
    sk: u32,
    act: u32,
    p0: f32,
    p1: f32,
) {
    let (dims, width) = (dw >> 16, dw & 0xffff);
    // no wait here (as gu_body): the route is complete, g1_rows_w waits after its first weight loads
    let p = bid_y();
    let rt = Route::read(route);
    if p >= rt.places() {
        return;
    }
    let e = *rt.place_e().add(p as usize);
    let start = *rt.place_start().add(p as usize);
    let m = *rt.place_cnt().add(p as usize);
    let nbs = width / 128;
    let per_mat = nbs * sk;
    let mat = bid_x() / per_mat;
    let bid = bid_x() % per_mat;
    let (nb, split) = (bid % nbs, bid / nbs);
    let (k, n) = (dims, width);
    let xh = if mat == 0 { xg } else { xu }.add((start * k) as usize);
    let zrow = 2 * sk * width;
    let zp = z.add((((start * 2 + mat) * sk + split) * width) as usize);
    let (off, b2) = (*tab.add((4 * e) as usize), *tab.add((4 * e + 1) as usize));
    let tr = if mat == 0 { w1 } else { w3 }.add(off as usize);
    by_width!(b2, W => g1_rows_w::<W, WK, G>(xh, tr, svh1, m, n, k, sk, nb, split, false, z, zp, zrow, core::ptr::null(), 0));
    pdl_trigger();
    // the last of the place's 2 x sk programs for these 128 columns finishes gate and up and applies the activation
    let last = static_shared!(gum_last, u32, 4);
    fence_gpu();
    sync_threads();
    if tid_x() == 0 {
        let old = atomic_add_u32(cnt.add((p * nbs + nb) as usize), 1);
        last.st((old == 2 * sk - 1) as u32);
    }
    sync_threads();
    if last.ld() == 0 {
        return;
    }
    fence_gpu();
    let ln = lane();
    let col0 = nb * 128;
    let c = col0 + 4 * ln;
    let (s1, s3, sd) = (svh1.add((e * n) as usize), svh3.add((e * n) as usize), suh_d.add((e * n) as usize));
    let mut r = warp_id();
    while r < m {
        let q = start + r;
        let at = |mat: u32| ((q * 2 + mat) * sk * width + c) as usize;
        let mut gv = ldcg_v4(z.add(at(0)));
        let mut uv = ldcg_v4(z.add(at(1)));
        let mut sp = 1;
        while sp < sk {
            let o = ldcg_v4(z.add(at(0) + (sp * width) as usize));
            gv = [gv[0] + o[0], gv[1] + o[1], gv[2] + o[2], gv[3] + o[3]];
            let o = ldcg_v4(z.add(at(1) + (sp * width) as usize));
            uv = [uv[0] + o[0], uv[1] + o[1], uv[2] + o[2], uv[3] + o[3]];
            sp += 1;
        }
        let gf = finish_v(gv, ln, s1, c);
        let uf = finish_v(uv, ln, s3, c);
        let h = [
            act_fn(act, p0, p1, gf[0], uf[0]),
            act_fn(act, p0, p1, gf[1], uf[1]),
            act_fn(act, p0, p1, gf[2], uf[2]),
            act_fn(act, p0, p1, gf[3], uf[3]),
        ];
        rot4_store(h, sd, c, ln, xd, (q * width + c) as usize);
        r += WK;
    }
    if tid_x() == 0 {
        *cnt.add((p * nbs + nb) as usize) = 0;
    }
    fence_gpu();
    sync_threads();
    if tid_x() == 0 {
        let done = atomic_add_u32(ready.add((2 * p + 1) as usize), 1);
        if done == nbs - 1 {
            *ready.add((2 * p + 1) as usize) = 0;
            st_release_gpu(ready.add((2 * p) as usize), *rt.base.add(5));
        }
    }
}

/// Down + combine of a mixed-width layer without a shared expert: `dn_body` with the place's down width and offset
/// from `tab`, the combine over the routed slots only (route from moe_route_ns). Rows without a valid slot are
/// written as zeros (by the place-0 programs). grid (dims / 128, cap), WK * 32 threads, dynamic smem WK * 8 * 512.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dn_mix_body<const WK: u32, const G: usize>(
    xd: *const u16,
    route: *const u32,
    w2: *const u32,
    svh2: *const u16,
    tab: *const u32,
    wts: *const f32,
    yd: *mut f32,
    cnt: *mut u32,
    out: *mut f32,
    dims: u32,
    width: u32,
    ready: *const u32,
    ps_region: *mut u8,
    ps_slot: u32,
    ps_epoch: *const u32,
) {
    let out = if ps_region.is_null() {
        out
    } else {
        let seq = core::ptr::read_volatile(ps_epoch) + 1;
        ps_region.add((2 * ps_slot + 256 + (seq & 1) * ps_slot) as usize) as *mut f32
    };
    let p = bid_y();
    let rt = Route::read(route);
    let topk = rt.topk;
    let slots = topk + 1;
    let nb = bid_x();
    let ln = lane();
    let c = nb * 128 + 4 * ln;
    if p == 0 {
        // rows the route gave no valid slot: no place adds to them
        let mut r = warp_id();
        while r < rt.rows {
            if *rt.want().add(r as usize) == 0 {
                stg_v4f(out.add((r * dims + c) as usize), [0f32; 4]);
            }
            r += WK;
        }
    }
    if p >= rt.places() {
        return;
    }
    let e = *rt.place_e().add(p as usize);
    let start = *rt.place_start().add(p as usize);
    let m = *rt.place_cnt().add(p as usize);
    let (k, n) = (width, dims);
    let xh = xd.add((start * k) as usize);
    let y = yd.add((start * n) as usize);
    let (rp, ep) = if ready.is_null() { (ready, 0) } else { (ready.add((2 * p) as usize), *rt.base.add(5)) };
    let (off, b2) = (*tab.add((4 * e + 2) as usize), *tab.add((4 * e + 3) as usize));
    by_width!(b2, W => g1_rows_w::<W, WK, G>(xh, w2.add(off as usize), svh2.add((e * n) as usize), m, n, k, 1, nb, 0, true, y, y, 0, rp, ep));
    pdl_trigger();
    fence_gpu();
    sync_threads();
    let nbs = dims / 128;
    let mut i = warp_id();
    while i < m {
        let r = *rt.row_of().add((start + i) as usize);
        let mut old = 0;
        if ln == 0 {
            old = atomic_add_u32(cnt.add((r * nbs + nb) as usize), 1);
        }
        old = kcommon::warp::shfl_idx_u32(old, 0);
        if old + 1 == *rt.want().add(r as usize) {
            fence_gpu();
            let mut acc = [0f32; 4];
            let mut s = 0;
            while s < topk {
                let q = *rt.pos().add((r * slots + s) as usize);
                if q != u32::MAX {
                    let w = *wts.add((r * topk + s) as usize);
                    let yv = ldcg_v4(yd.add((q * dims + c) as usize));
                    acc = [acc[0] + w * yv[0], acc[1] + w * yv[1], acc[2] + w * yv[2], acc[3] + w * yv[3]];
                }
                s += 1;
            }
            stg_v4f(out.add((r * dims + c) as usize), acc);
            if ln == 0 {
                *cnt.add((r * nbs + nb) as usize) = 0;
            }
        }
        i += WK;
    }
    pdl_wait();
}

macro_rules! moe_grouped_mix {
    ($gu:ident, $dn:ident, $wk:literal, $g:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $gu(
            xg: *const u16,
            xu: *const u16,
            route: *const u32,
            w1: *const u32,
            w3: *const u32,
            svh1: *const u16,
            svh3: *const u16,
            tab: *const u32,
            suh_d: *const u16,
            z: *mut f32,
            cnt: *mut u32,
            xd: *mut u16,
            dw: u32,
            ready: *mut u32,
            sk: u32,
            act: u32,
            p0: f32,
            p1: f32,
        ) {
            gu_mix_body::<$wk, $g>(xg, xu, route, w1, w3, svh1, svh3, tab, suh_d, z, cnt, xd, dw, ready, sk, act, p0, p1);
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $dn(
            xd: *const u16,
            route: *const u32,
            w2: *const u32,
            svh2: *const u16,
            tab: *const u32,
            wts: *const f32,
            yd: *mut f32,
            cnt: *mut u32,
            out: *mut f32,
            dims: u32,
            width: u32,
            ready: *const u32,
            ps_region: *mut u8,
            ps_slot: u32,
            ps_epoch: *const u32,
        ) {
            dn_mix_body::<$wk, $g>(xd, route, w2, svh2, tab, wts, yd, cnt, out, dims, width, ready, ps_region, ps_slot, ps_epoch);
        }
    };
}

// mixed widths (crate::width::MIX_B2: 1.5 to 4 bits), no shared expert: 4 warps (the MoE plans) and 8
moe_grouped_mix!(moe_gu_mix_w4, moe_dn_mix_w4, 4, 1);
moe_grouped_mix!(moe_gu_mix_w8, moe_dn_mix_w8, 8, 1);

/// k-inkm's sigmoid of the router (lib.rs `sigm`: exp_det, the FMA polynomial, not the MUFU form).
#[inline(always)]
fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + kcommon::math::exp_det(-x))
}

/// The router pick of row r, one warp: k-inkm inksdec.rs `pick_row` copied (the same values, ties and output order as
/// inks_router_pick), plain loads. v[e] = sigm(logit) + bias; topk rounds of the largest v (ties: the lower expert);
/// lane 0 writes the picks ascending, weights sigm(logit) / (sum + 1e-20) * scale.
#[inline(always)]
unsafe fn pick_row(ids: *mut i32, wts: *mut f32, logits: *const f32, bias: *const f32, experts: u32, topk: u32, scale: f32, r: u32) {
    use kcommon::warp;
    let l = lane();
    let lg = logits.add((r * experts) as usize);
    let rd = |e: u32| -> f32 { *lg.add(e as usize) };
    let mut v = [f32::NEG_INFINITY; 16];
    kcommon::unroll!(k in 16 => {
        let e = l + 32 * k as u32;
        if e < experts {
            v[k] = sigm(rd(e)) + *bias.add(e as usize);
        }
    });
    let mut taken = 0u32;
    let mut picks = [0u32; 32];
    let mut sum = 0.0f32;
    let mut p = 0u32;
    while p < topk {
        let mut bv = f32::NEG_INFINITY;
        let mut bi = u32::MAX;
        kcommon::unroll!(k in 16 => {
            let e = l + 32 * k as u32;
            if e < experts && taken & (1 << k) == 0 {
                if v[k] > bv || (v[k] == bv && e < bi) {
                    bv = v[k];
                    bi = e;
                }
            }
        });
        let mut o = 16u32;
        while o > 0 {
            let ov = warp::shfl_xor(bv, o);
            let oi = warp::shfl_xor_u32(bi, o);
            if ov > bv || (ov == bv && oi < bi) {
                bv = ov;
                bi = oi;
            }
            o >>= 1;
        }
        if bi % 32 == l {
            taken |= 1 << (bi / 32);
        }
        picks[p as usize] = bi;
        sum += sigm(rd(bi));
        p += 1;
    }
    if l == 0 {
        let mut a = 1u32;
        while a < topk {
            let x = picks[a as usize];
            let mut b = a;
            while b > 0 && picks[(b - 1) as usize] > x {
                picks[b as usize] = picks[(b - 1) as usize];
                b -= 1;
            }
            picks[b as usize] = x;
            a += 1;
        }
        let mut q = 0u32;
        while q < topk {
            let e = picks[q as usize];
            *ids.add((r * topk + q) as usize) = e as i32;
            *wts.add((r * topk + q) as usize) = sigm(rd(e)) / (sum + 1e-20) * scale;
            q += 1;
        }
    }
}

/// The router pick and `moe_route_ns` in one block: logits f32 [rows][experts] (sigmoid router scores before the bias),
/// bias f32 [experts], topk <= 32, experts <= 512; warp w picks rows w, w + 32, .. into ids [rows][topk] / wts, then
/// the block routes those ids (the no-shared route). grid 1, 1024 threads. The same ids / wts as the separate pick
/// kernel and so the same layer output. Named _w32_o1: fe-moe build.rs gives it launch bounds (.maxntid 1024), so the
/// compiler keeps pick_row within 64 registers a thread (without them the 1024-thread launch is refused, CUDA error 701).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_route_pick_w32_o1(
    logits: *const f32,
    bias: *const f32,
    scale: f32,
    ids: *mut i32,
    wts: *mut f32,
    rows: u32,
    topk: u32,
    experts: u32,
    route: *mut u32,
    cap: u32,
    epoch: *mut u32,
) {
    pdl_wait(); // the logits come from the previous kernel
    let mut r = warp_id();
    while r < rows {
        pick_row(ids, wts, logits, bias, experts, topk, scale, r);
        r += 32;
    }
    fence_gpu();
    sync_threads();
    route_body::<false>(ids, rows, topk, experts, route, cap, epoch);
}
