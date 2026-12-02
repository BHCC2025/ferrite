//! Inkling-2-Small (fe-inks) decode-row kernels, launched by fe-inks `dec.rs`: one decode row per lane, `rows` rows a
//! call. Every value is computed with the arithmetic of the reference forms in inks.rs / norm.rs / conv.rs (each sum
//! in the same order, bf16 roundings at the same points), so each row has the bits of the reference engine's decode
//! family for that row; what changes is the number of launches, the parallelism, and that each row's lane and
//! position are read from the device (one captured graph serves any set of lanes):
//!   inksd_bar    : [the attention tail (to_bf16, attn_sconv, residual, block copy) | the MLP tail of the previous
//!                  layer (to_bf16, mlp_sconv, final add)] + attention residual (inks_blockres) + RMS norms (ink_rms)
//!   inksd_gemv   : y = x . W^T, each output's sum sequential over k (inks_gemm's order), up to 4 segments a launch
//!   inksd_qkv    : q / rel clips (ink_headclip), K / V short convolutions (ink_sconv / inks_sconv_dyn) + head norms,
//!                  the cache stores (inks_kv_store / inks_kv_store6)
//!   inksd_scores + inksd_attn : inks_attn_cache / inks_attn_cache6 for one row in two launches + the output gate
//!   inksd_pick   : inks_router_pick
//! Descriptors live in device memory (written once by the host); each kernel reads its descriptor before
//! griddepcontrol.wait, so under programmatic launches the read overlaps the previous kernel. A lane's per-layer
//! caches and convolution states come from the lane table (`LaneLayer`, [lane][layer]).
use crate::*;
use kcommon::smem::{dyn_base, Shared};
use kcommon::*;

const S5: f32 = 2.236068;

/// One lane's state of one layer (fe-inks dec.rs `LaneLayer`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LaneLayer {
    pub k: *mut u16,
    pub v: *mut u16,
    pub st_k: *mut f32,
    pub st_v: *mut f32,
    pub st_a: *mut f32,
    pub st_m: *mut f32,
    pub ring: u32,
    pub kv6: u32,
}

/// The rows of a call: row r is lane rowlane[r] at position rowpos[r].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rows {
    pub rowpos: *const u32,
    pub rowlane: *const u32,
    /// row index t within its lane's segment (bits 0..15) and the speculative flag (bit 16): a segment of 1 + d rows of
    /// one lane at consecutive positions (verify); spec rows stage their convolution inputs at state row 3 + t and keep
    /// state rows 0..2 (ink_sconv's spec form)
    pub rowt: *const u32,
    pub lt: *const LaneLayer,
    /// layers of the lane table
    pub nlay: u32,
    /// rows the buffers hold (block-state stride)
    pub nmax: u32,
}

impl Rows {
    #[inline(always)]
    unsafe fn ll(&self, row: u32, layer: u32) -> LaneLayer {
        *self.lt.add((*self.rowlane.add(row as usize) * self.nlay + layer) as usize)
    }
    #[inline(always)]
    unsafe fn pos(&self, row: u32) -> u32 {
        *self.rowpos.add(row as usize)
    }
    /// (t, spec) of a row
    #[inline(always)]
    unsafe fn tspec(&self, row: u32) -> (u32, bool) {
        let v = *self.rowt.add(row as usize);
        (v & 0xffff, v >> 16 != 0)
    }
}

/// inksd_bar descriptor (fe-inks dec.rs `BarDesc`, the same layout).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BarDesc {
    /// 0: none; 1: attention tail; 2: MLP tail of the previous layer
    pub pre: u32,
    /// (pre 1) the layer starts a block: its input becomes block state `nb`
    pub boundary: u32,
    /// block states before the prologue
    pub nb: u32,
    /// attention-residual queries (0: the norms read the state directly)
    pub nq: u32,
    pub dim: u32,
    /// (pre 0) the state is f32
    pub hs_f32: u32,
    /// (pre 1 / 2) layer of the convolution state (pre 1: its attn_sconv state, pre 2: its mlp_sconv state)
    pub st_layer: u32,
    /// 1: the next block state's loads go out before this state's sums (prefetch; the same arithmetic)
    pub pf: u32,
    pub rows: Rows,
    /// (pre 1 / 2) the reduced partials, f32 [rows][dim]
    pub part: *const f32,
    /// (pre 1 / 2) short-convolution weight [dim][4]
    pub conv: *const u16,
    /// (pre 1) the layer inputs [rows][dim]
    pub h: *const u16,
    /// (pre 1) residuals written; (pre 2) read. f32 [rows][dim]
    pub r: *mut f32,
    /// (pre 2) the next layer inputs written [rows][dim]
    pub hout: *mut u16,
    /// (pre 0) the states [rows][dim]
    pub hs: *const u8,
    /// [16][nmax][dim]
    pub blocks: *mut u16,
    /// f32 [nq][dim]
    pub query: *const f32,
    pub w: [*const u16; 3],
    /// outputs bf16 [rows][dim] each
    pub y: [*mut u16; 3],
    /// when not null: row 0's phase times (ns, %globaltimer) added into dbg[0..6]
    pub dbg: *mut u64,
    /// when not null: the warp sums of block states 0..npre precomputed by inksd_barpre, f32 [rows][16 * 4 * 8]
    pub pre_ws: *const f32,
    pub npre: u32,
    pub _pad2: u32,
}

/// inksd_barpre descriptor (fe-inks dec.rs `BarPreDesc`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BarPreDesc {
    /// block states to sum (0..npre)
    pub npre: u32,
    pub nq: u32,
    pub dim: u32,
    pub _pad: u32,
    pub rows: Rows,
    pub blocks: *const u16,
    /// f32 [nq][dim]
    pub query: *const f32,
    /// f32 [rows][16 * 4 * 8]: per state i and value (sum of squares, query dots) its 8 warp sums
    pub out: *mut f32,
}

/// inksd_bar's per-state warp sums (sum of squares and query dots of block states 0..npre; the same thread / element
/// assignment, order and warp::sum) ahead of time, so inksd_bar reads them instead of computing them. grid = rows,
/// block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_barpre(desc: *const BarPreDesc) {
    crate::pdl_trigger();
    let d = *desc;
    crate::pdl_wait();
    let dim = d.dim;
    let row = bid_x();
    let ro = (row * dim) as usize;
    let bstride = d.rows.nmax * dim;
    let tid = tid_x();
    let (wid, ln) = (warp_id(), lane());
    let nq = d.nq;
    let query = d.query;
    let out = d.out.add((row * 16 * 4 * 8) as usize);
    let mut q0 = [0.0f32; 18];
    kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
        let c = tid + 256 * k as u32;
        if c < dim {
            q0[k] = *query.add(c as usize);
        }
    });
    let mut i = 0u32;
    while i < d.npre {
        let mut x = [0.0f32; 18];
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                x[k] = bf(*d.blocks.add((i * bstride) as usize + ro + c as usize));
            }
        });
        let mut ss = 0.0f32;
        let mut qd = [0.0f32; 3];
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                ss += x[k] * x[k];
                qd[0] += q0[k] * x[k];
                kcommon::unroll!(q in [1, 2] => {
                    if (q as u32) < nq {
                        qd[q] += *query.add((q as u32 * dim + c) as usize) * x[k];
                    }
                });
            }
        });
        let a = warp::sum(ss);
        let mut b = [0.0f32; 3];
        kcommon::unroll!(q in 3 => {
            b[q] = warp::sum(qd[q]);
        });
        if ln == 0 {
            *out.add(((i * 4) * 8 + wid) as usize) = a;
            kcommon::unroll!(q in 3 => {
                *out.add(((i * 4 + 1 + q as u32) * 8 + wid) as usize) = b[q];
            });
        }
        i += 1;
    }
}

#[inline(always)]
fn gtime() -> u64 {
    let t: u64;
    unsafe { core::arch::asm!("mov.u64 {t}, %globaltimer;", t = out(reg64) t, options(nomem, nostack)) };
    t
}

#[inline(always)]
unsafe fn red_add_u64(p: *mut u64, v: u64) {
    core::arch::asm!("red.global.add.u64 [{p}], {v};", p = in(reg64) p, v = in(reg64) v, options(nostack));
}

/// Phase timer of inksd_bar (row 0, thread 0): adds the time since the last mark into dbg[slot].
#[inline(always)]
unsafe fn bar_mark(dbg: *mut u64, on: bool, slot: usize, t: &mut u64) {
    if on {
        let now = gtime();
        red_add_u64(dbg.add(slot), now - *t);
        *t = now;
    }
}

/// Each row (one block a row): prologue, attention residual over nb (+1 when a block starts) block states plus the
/// state, then y[q] = bf16(w[q] * a_q / rms(a_q)) for each query q (nq == 0: one norm of the state). Thread t owns
/// elements t + 256 k (k < 18, the reference's assignment and order), kept in registers with every loop unrolled.
/// dim <= 4608. grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_bar(desc: *const BarDesc) {
    crate::pdl_trigger();
    let d = *desc;
    crate::pdl_wait();
    let red: Shared<f32> = static_shared!(idb_red, f32, 128);
    let tot: Shared<f32> = static_shared!(idb_tot, f32, 16 * 4 * 4);
    let ws: Shared<f32> = static_shared!(idb_ws, f32, 16 * 4 * 8 * 4);
    let dim = d.dim;
    let row = bid_x();
    let ro = (row * dim) as usize;
    let bstride = d.rows.nmax * dim;
    let tid = tid_x();
    let (wid, ln) = (warp_id(), lane());
    let mut nb = d.nb;
    let tmon = !d.dbg.is_null() && row == 0 && tid == 0;
    let mut tm = if tmon { gtime() } else { 0 };
    let mut hv = [0.0f32; 18];
    if d.pre != 0 {
        let ll = d.rows.ll(row, d.st_layer);
        let state = if d.pre == 1 { ll.st_a } else { ll.st_m };
        // the conv's earlier inputs: concat(state rows 0..2, this segment's rows 0..t-1); r0 / r1 / r2 = entries t .. t + 2
        let (rt, spec) = d.rows.tspec(row);
        let src = |j: u32| -> *const f32 {
            if j < 3 { state.add((j * dim) as usize) as *const f32 } else { d.part.add((((row - rt) + j - 3) * dim) as usize) }
        };
        let (src0, src1, src2) = (src(rt), src(rt + 1), src(rt + 2));
        let (mut pp, mut pw4, mut ps0, mut ps1, mut ps2) = ([0.0f32; 18], [0u64; 18], [0.0f32; 18], [0.0f32; 18], [0.0f32; 18]);
        let (mut ph, mut pr) = ([0u16; 18], [0.0f32; 18]);
        // elements 0..8: every load first, then the arithmetic and the stores (the stores may alias the
        // inputs as far as the compiler knows, so loads after a store would wait for it)
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                pp[k] = *d.part.add(ro + c as usize);
                pw4[k] = *(d.conv.add(c as usize * 4) as *const u64);
                ps0[k] = *src0.add(c as usize);
                ps1[k] = *src1.add(c as usize);
                ps2[k] = *src2.add(c as usize);
                if d.pre == 1 {
                    ph[k] = *d.h.add(ro + c as usize);
                } else {
                    pr[k] = *d.r.add(ro + c as usize);
                }
            }
        });
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                let xv = bf(tb(pp[k]));
                let w0 = bf(pw4[k] as u16);
                let w1 = bf((pw4[k] >> 16) as u16);
                let w2 = bf((pw4[k] >> 32) as u16);
                let w3 = bf((pw4[k] >> 48) as u16);
                // state values are bf16-exact, so bf(tb(.)) leaves them; earlier rows' inputs round as the reference's
                let (r0, r1, r2) = (bf(tb(ps0[k])), bf(tb(ps1[k])), bf(tb(ps2[k])));
                let acc = math::fma(w3, xv, math::fma(w2, r2, math::fma(w1, r1, w0 * r0)));
                let cv = tb((acc + xv) / S5);
                if spec {
                    *state.add(((3 + rt) * dim + c) as usize) = xv;
                } else {
                    *state.add(c as usize) = r1;
                    *state.add((dim + c) as usize) = r2;
                    *state.add((2 * dim + c) as usize) = xv;
                }
                if d.pre == 1 {
                    let h = ph[k];
                    let mut v = bf(cv);
                    if d.boundary == 0 {
                        v += bf(h);
                    }
                    *d.r.add(ro + c as usize) = v;
                    if d.boundary != 0 {
                        *d.blocks.add((nb * bstride) as usize + ro + c as usize) = h;
                    }
                    hv[k] = v;
                } else {
                    let o = tb(pr[k] + bf(cv));
                    *d.hout.add(ro + c as usize) = o;
                    hv[k] = bf(o);
                }
            }
        });
        // elements 9..17: every load first, then the arithmetic and the stores (the stores may alias the
        // inputs as far as the compiler knows, so loads after a store would wait for it)
        kcommon::unroll!(k in [9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                pp[k] = *d.part.add(ro + c as usize);
                pw4[k] = *(d.conv.add(c as usize * 4) as *const u64);
                ps0[k] = *src0.add(c as usize);
                ps1[k] = *src1.add(c as usize);
                ps2[k] = *src2.add(c as usize);
                if d.pre == 1 {
                    ph[k] = *d.h.add(ro + c as usize);
                } else {
                    pr[k] = *d.r.add(ro + c as usize);
                }
            }
        });
        kcommon::unroll!(k in [9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                let xv = bf(tb(pp[k]));
                let w0 = bf(pw4[k] as u16);
                let w1 = bf((pw4[k] >> 16) as u16);
                let w2 = bf((pw4[k] >> 32) as u16);
                let w3 = bf((pw4[k] >> 48) as u16);
                // state values are bf16-exact, so bf(tb(.)) leaves them; earlier rows' inputs round as the reference's
                let (r0, r1, r2) = (bf(tb(ps0[k])), bf(tb(ps1[k])), bf(tb(ps2[k])));
                let acc = math::fma(w3, xv, math::fma(w2, r2, math::fma(w1, r1, w0 * r0)));
                let cv = tb((acc + xv) / S5);
                if spec {
                    *state.add(((3 + rt) * dim + c) as usize) = xv;
                } else {
                    *state.add(c as usize) = r1;
                    *state.add((dim + c) as usize) = r2;
                    *state.add((2 * dim + c) as usize) = xv;
                }
                if d.pre == 1 {
                    let h = ph[k];
                    let mut v = bf(cv);
                    if d.boundary == 0 {
                        v += bf(h);
                    }
                    *d.r.add(ro + c as usize) = v;
                    if d.boundary != 0 {
                        *d.blocks.add((nb * bstride) as usize + ro + c as usize) = h;
                    }
                    hv[k] = v;
                } else {
                    let o = tb(pr[k] + bf(cv));
                    *d.hout.add(ro + c as usize) = o;
                    hv[k] = bf(o);
                }
            }
        });
        if d.pre == 1 && d.boundary != 0 {
            nb += 1;
        }
    } else {
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                hv[k] = if d.hs_f32 != 0 { *(d.hs as *const f32).add(ro + c as usize) } else { bf(*(d.hs as *const u16).add(ro + c as usize)) };
            }
        });
    }
    bar_mark(d.dbg, tmon, 0, &mut tm);
    let nq = d.nq;
    let mut o = [[0.0f32; 18]; 3];
    if nq > 0 {
        let blocks = d.blocks as *const u16;
        let query = d.query;
        let n = nb + 1;
        // query 0 of this thread's elements, once (the block sums read it for every state)
        let mut q0 = [0.0f32; 18];
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                q0[k] = *query.add(c as usize);
            }
        });
        // per state: sum of squares and query dots, each a block sum (warp sums, then lanes < 8 of the second level,
        // as warp::block_sum) of the per-thread sums in element order; all states with one barrier
        // state i's elements of this thread (block states bf16, the current state from registers)
        let ldst = |i: u32| -> [f32; 18] {
            let mut x = [0.0f32; 18];
            if i < nb {
                kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                    let c = tid + 256 * k as u32;
                    if c < dim {
                        x[k] = bf(*blocks.add((i * bstride) as usize + ro + c as usize));
                    }
                });
            } else {
                x = hv;
            }
            x
        };
        let pf = d.pf != 0;
        // block states 0..npre: their warp sums from inksd_barpre (the same values), the rest computed here
        let npre = if d.pre_ws.is_null() { 0 } else { d.npre.min(nb) };
        if npre > 0 && tid < npre * 32 {
            let pw = d.pre_ws.add((row * 16 * 4 * 8) as usize);
            let mut e = tid;
            while e < npre * 32 {
                ws.set(e, *pw.add(e as usize));
                e += 256;
            }
        }
        let mut xn = ldst(npre);
        let mut i = npre;
        while i < n {
            // with pf the next state's loads go out before this state's sums (the arithmetic is unchanged)
            let x = if pf { xn } else { ldst(i) };
            if pf && i + 1 < n {
                xn = ldst(i + 1);
            }
            let mut ss = 0.0f32;
            let mut qd = [0.0f32; 3];
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                let c = tid + 256 * k as u32;
                if c < dim {
                    ss += x[k] * x[k];
                    qd[0] += q0[k] * x[k];
                    kcommon::unroll!(q in [1, 2] => {
                        if (q as u32) < nq {
                            qd[q] += *query.add((q as u32 * dim + c) as usize) * x[k];
                        }
                    });
                }
            });
            let a = warp::sum(ss);
            let mut b = [0.0f32; 3];
            kcommon::unroll!(q in 3 => {
                b[q] = warp::sum(qd[q]);
            });
            if ln == 0 {
                ws.set((i * 4) * 8 + wid, a);
                kcommon::unroll!(q in 3 => {
                    ws.set((i * 4 + 1 + q as u32) * 8 + wid, b[q]);
                });
            }
            i += 1;
        }
        sync_threads();
        bar_mark(d.dbg, tmon, 1, &mut tm);
        let mut kv = wid;
        while kv < n * 4 {
            let v = warp::sum(if ln < 8 { ws.at(kv * 8 + ln) } else { 0.0 });
            if ln == 0 {
                tot.set(kv, v);
            }
            kv += 8;
        }
        sync_threads();
        let scale = math::rsqrt(dim as f32);
        // inks_blockres's thread-0 softmax, spread over threads with the same values: the inverse rms of state i (thread
        // i), the logits, the max (exact in any order), e = exp(v - m) (thread 16 q + i), z summed over i in order
        // (thread 16 q), the weights e / z
        let ex_s: Shared<f32> = static_shared!(idb_e, f32, 3 * 16 * 4);
        let zq: Shared<f32> = static_shared!(idb_zq, f32, 4 * 4);
        if tid < n {
            let inv = math::rsqrt(tot.at(tid * 4) / dim as f32 + 1e-6);
            tot.set(tid * 4, inv);
            kcommon::unroll!(q in 3 => {
                tot.set(tid * 4 + 1 + q as u32, tot.at(tid * 4 + 1 + q as u32) * inv);
            });
        }
        sync_threads();
        let (qq, ii) = (tid / 16, tid % 16);
        if qq < nq && ii < n {
            let mut m = f32::NEG_INFINITY;
            let mut i = 0u32;
            while i < n {
                let v = tot.at(i * 4 + 1 + qq) * scale;
                if v > m {
                    m = v;
                }
                i += 1;
            }
            ex_s.set(qq * 16 + ii, ex(tot.at(ii * 4 + 1 + qq) * scale - m));
        }
        sync_threads();
        if ii == 0 && qq < nq {
            let mut z = 0.0f32;
            let mut i = 0u32;
            while i < n {
                z += ex_s.at(qq * 16 + i);
                i += 1;
            }
            zq.set(qq, z);
        }
        sync_threads();
        if qq < nq && ii < n {
            tot.set(ii * 4 + 1 + qq, ex_s.at(qq * 16 + ii) / zq.at(qq));
        }
        sync_threads();
        bar_mark(d.dbg, tmon, 2, &mut tm);
        let mut xn = ldst(0);
        let mut i = 0u32;
        while i < n {
            let x = if pf { xn } else { ldst(i) };
            if pf && i + 1 < n {
                xn = ldst(i + 1);
            }
            let inv = tot.at(i * 4);
            let mut pw = [0.0f32; 3];
            kcommon::unroll!(q in 3 => {
                pw[q] = tot.at(i * 4 + 1 + q as u32);
            });
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                let xs = x[k] * inv;
                kcommon::unroll!(q in 3 => {
                    if (q as u32) < nq {
                        o[q][k] += pw[q] * xs;
                    }
                });
            });
            i += 1;
        }
    }
    bar_mark(d.dbg, tmon, 3, &mut tm);
    let nn = if nq == 0 { 1 } else { nq };
    kcommon::unroll!(q in 3 => {
        if (q as u32) < nn {
            let v = if nq == 0 { hv } else { o[q] };
            let mut ss = 0.0f32;
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                if tid + 256 * (k as u32) < dim {
                    ss += v[k] * v[k];
                }
            });
            let t = warp::block_sum(ss, red);
            let inv = math::rsqrt(t / dim as f32 + 1e-6);
            let w = d.w[q];
            let y = d.y[q];
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                let c = tid + 256 * k as u32;
                if c < dim {
                    let mut oo = v[k] * inv;
                    if !w.is_null() {
                        oo = bf(*w.add(c as usize)) * oo;
                    }
                    *y.add(ro + c as usize) = tb(oo);
                }
            });
        }
    });
}

/// inksd_gemv segment (fe-inks dec.rs `GemvSeg`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvSeg {
    /// bf16 [n][k]
    pub w: *const u16,
    /// bf16 [rows][k]
    pub x: *const u16,
    /// bf16 or f32 [rows][n]
    pub y: *mut u8,
    pub n: u32,
    pub y_f32: u32,
    /// first block of the segment
    pub blk0: u32,
    pub _pad: u32,
}

const KC: u32 = 512;
const GPITCH: u32 = KC + 8;

/// y[r][c] = sum_k bf(x[r][k]) * bf(w[c][k]) with each sum one fma chain over k from 0 (inks_gemm's order), y bf16 or
/// f32, rows <= 16. `gr` (<= 8) outputs a block for every row (w read once for all rows); w and the rows' x staged
/// through shared memory in chunks of 512 (cp.async, three buffers); k % 512 == 0. grid = total blocks of the segments,
/// block = 256, dynamic smem = 3 * (gr + rows) * 520 * 2 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_gemv(segs: *const GemvSeg, nseg: u32, k: u32, rows: u32, pk: *const PickDesc, gr: u32, unroll: u32) {
    crate::pdl_trigger();
    let b = bid_x();
    let mut si = 0u32;
    while si + 1 < nseg && (*segs.add(si as usize + 1)).blk0 <= b {
        si += 1;
    }
    let sg = *segs.add(si as usize);
    crate::pdl_wait();
    let buf: Shared<u16> = dyn_base();
    let n0 = (b - sg.blk0) * gr;
    let tid = tid_x();
    let nch = k / KC;
    let nr = gr + rows;
    let issue = |c: u32, slot: u32| {
        let k0 = c * KC;
        let mut v = tid;
        while v < nr * (KC / 8) {
            let r = v / (KC / 8);
            let col = (v % (KC / 8)) * 8;
            let dst = buf.add(slot * nr * GPITCH + r * GPITCH + col).addr();
            if r < gr {
                if n0 + r < sg.n {
                    mma::cp_async_16(dst, sg.w.add(((n0 + r) * k + k0 + col) as usize) as *const u8);
                } else {
                    mma::cp_async_16_zfill(dst, sg.w as *const u8, 0);
                }
            } else {
                mma::cp_async_16(dst, sg.x.add(((r - gr) * k + k0 + col) as usize) as *const u8);
            }
            v += 256;
        }
        mma::cp_async_commit();
    };
    // three buffers: chunks c + 1 and c + 2 in flight while chunk c is summed
    issue(0, 0);
    if nch > 1 {
        issue(1, 1);
    } else {
        mma::cp_async_commit();
    }
    if nch > 2 {
        issue(2, 2);
    } else {
        mma::cp_async_commit();
    }
    // thread (row, output): tid = row * gr + output
    let (orow, oc) = (tid / gr, tid % gr);
    let mut acc = 0.0f32;
    let mut c = 0u32;
    while c < nch {
        mma::cp_async_wait::<2>();
        sync_threads();
        if orow < rows {
            let slot = c % 3;
            let xs = buf.add(slot * nr * GPITCH + (gr + orow) * GPITCH);
            let wsm = buf.add(slot * nr * GPITCH + oc * GPITCH);
            let xs32: Shared<u32> = Shared::from_addr(xs.addr());
            let ws32: Shared<u32> = Shared::from_addr(wsm.addr());
            // eight (x, w) pairs of words loaded ahead of their sixteen fmas: the chain waits on the fma, not on the loads
            // (the same products in the same order)
            let mut kk = 0u32;
            while unroll == 0 && kk < KC / 2 {
                let (x0, x1) = bf16::unpack2(xs32.at(kk));
                let (w0, w1) = bf16::unpack2(ws32.at(kk));
                acc = math::fma(x0, w0, acc);
                acc = math::fma(x1, w1, acc);
                kk += 1;
            }
            while kk < KC / 2 {
                let mut xw = [0u32; 8];
                let mut ww = [0u32; 8];
                kcommon::unroll!(u in 8 => {
                    xw[u] = xs32.at(kk + u as u32);
                    ww[u] = ws32.at(kk + u as u32);
                });
                kcommon::unroll!(u in 8 => {
                    let (x0, x1) = bf16::unpack2(xw[u]);
                    let (w0, w1) = bf16::unpack2(ww[u]);
                    acc = math::fma(x0, w0, acc);
                    acc = math::fma(x1, w1, acc);
                });
                kk += 8;
            }
        }
        sync_threads();
        if c + 3 < nch {
            issue(c + 3, c % 3);
        } else {
            mma::cp_async_commit();
        }
        c += 1;
    }
    if orow < rows && n0 + oc < sg.n {
        let i = (orow * sg.n + n0 + oc) as usize;
        if sg.y_f32 != 0 {
            *(sg.y as *mut f32).add(i) = acc;
        } else {
            *(sg.y as *mut u16).add(i) = tb(acc);
        }
    }
    if !pk.is_null() {
        // the router pick in the block that finishes last (the logits of every block written and fenced before
        // its count); the counter goes back to 0 for the next launch
        let last: Shared<u32> = static_shared!(idg_last, u32, 16);
        core::arch::asm!("membar.gl;", options(nostack));
        sync_threads();
        let p = *pk;
        if tid == 0 {
            let old = atomic_add_u32(p.counter, 1);
            last.set(0, (old == gdim_x() - 1) as u32);
        }
        sync_threads();
        if last.at(0) != 0 {
            core::arch::asm!("membar.gl;", options(nostack));
            let mut r = warp_id();
            while r < rows {
                pick_row(p.ids, p.wts, sg.y as *const f32, p.bias, p.experts, p.topk, p.scale, r);
                r += 8;
            }
            if tid == 0 {
                core::ptr::write_volatile(p.counter, 0);
            }
        }
    }
}

/// The router pick fused into inksd_gemv (fe-inks dec.rs `PickDesc`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PickDesc {
    pub ids: *mut i32,
    pub wts: *mut f32,
    pub bias: *const f32,
    pub counter: *mut u32,
    pub experts: u32,
    pub topk: u32,
    pub scale: f32,
    pub _pad: u32,
}

const KV6_REC: u32 = 104;
const R32: f32 = 0.176_776_7;

/// The 6-bit record of (slot, kv head) (inks.rs kv6_rec).
#[inline(always)]
unsafe fn rec6(base: *const u8, slot: u32, kvh: u32, h: u32) -> *const u8 {
    base.add(((((slot >> 6) * kvh + h) * 64 + (slot & 63)) * KV6_REC) as usize)
}

/// H32 over the warp's lanes (inks_kv_store6's butterfly), without the scale.
#[inline(always)]
fn h32(mut x: f32) -> f32 {
    let l = lane();
    let mut m = 1;
    while m < 32 {
        let p = warp::shfl_xor(x, m);
        x = if l & m == 0 { x + p } else { p - x };
        m <<= 1;
    }
    x
}

/// inks_kv_store6 for one (slot, kv head) from the warp's values, lane l holding channel 32 i + l in v[i].
#[inline(always)]
unsafe fn store6(packed: *mut u8, slot: u32, kvh: u32, h: u32, v: [f32; 4]) {
    let l = lane();
    let rec = rec6(packed, slot, kvh, h) as *mut u8;
    kcommon::unroll!(i in 4 => {
        let mut x = h32(v[i]);
        x *= R32;
        let am = warp::max(if x < 0.0 { -x } else { x });
        let mut sb = tb(am);
        if bf(sb) < am {
            sb += 1;
        }
        let sc = bf(sb);
        let mut c = 0i32;
        if sc > 0.0 {
            c = ((x / sc + 1.0) * 32.0) as i32;
            if c < 0 {
                c = 0;
            }
            if c > 63 {
                c = 63;
            }
        }
        let c0 = warp::shfl_idx_u32(c as u32, (l & 7) * 4);
        let c1 = warp::shfl_idx_u32(c as u32, (l & 7) * 4 + 1);
        let c2 = warp::shfl_idx_u32(c as u32, (l & 7) * 4 + 2);
        let c3 = warp::shfl_idx_u32(c as u32, (l & 7) * 4 + 3);
        if l < 8 {
            let w = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
            let o = rec.add(24 * i + 3 * l as usize);
            *o = w as u8;
            *o.add(1) = (w >> 8) as u8;
            *o.add(2) = (w >> 16) as u8;
        }
        if l == 0 {
            *(rec.add(96 + 2 * i) as *mut u16) = sb;
        }
    });
}

/// Lane l's channels 4 l .. 4 l + 3 of a 6-bit record (inks.rs kv6_lane).
#[inline(always)]
unsafe fn kv6_lane(rec: *const u8, l: u32) -> [f32; 4] {
    let g = l / 8;
    let sc = bf(*(rec.add((96 + 2 * g) as usize) as *const u16)) * (1.0 / 64.0);
    let b = rec.add((24 * g + 3 * (l % 8)) as usize);
    let v = (*b as u32) | ((*b.add(1) as u32) << 8) | ((*b.add(2) as u32) << 16);
    let mut o = [0.0f32; 4];
    kcommon::unroll!(u in 4 => {
        o[u] = rb((2 * ((v >> (6 * u as u32)) & 63) as i32 - 63) as f32 * sc);
    });
    o
}

/// Channel ch of a 6-bit record (the value kv6_lane gives lane ch / 4, entry ch % 4).
#[inline(always)]
unsafe fn kv6_ch(rec: *const u8, ch: u32) -> f32 {
    let (l, u) = (ch / 4, ch % 4);
    let g = l / 8;
    let sc = bf(*(rec.add((96 + 2 * g) as usize) as *const u16)) * (1.0 / 64.0);
    let b = rec.add((24 * g + 3 * (l % 8)) as usize);
    let v = (*b as u32) | ((*b.add(1) as u32) << 8) | ((*b.add(2) as u32) << 16);
    rb((2 * ((v >> (6 * u)) & 63) as i32 - 63) as f32 * sc)
}

/// ink_headclip for one row at position pos0 (out / x at the row's head h), one head a warp; returns the lane's outputs.
#[inline(always)]
unsafe fn clip_head(out: *mut u16, x: *const u16, scale: *const u16, h: u32, dh: u32, thr: f32, log: u32, pos0: u32, n_floor: f32,
    alpha: f32) -> [u16; 4] {
    let mut yo = [0u16; 4];
    let l = lane();
    let mut v = [0.0f32; 4];
    let mut ss = 0.0f32;
    let mut i = 0;
    while i < 4 {
        let e = l + 32 * i as u32;
        if e < dh {
            v[i] = bf(*x.add((h * dh + e) as usize)) * bf(*scale.add((h * dh + e) as usize));
            ss += v[i] * v[i];
        }
        i += 1;
    }
    let norm = math::sqrt(warp::sum(ss));
    let mut f = thr / (norm + 1e-6);
    if f > 1.0 {
        f = 1.0;
    }
    let mut tau = 1.0f32;
    if log != 0 {
        let mut a = (pos0 + 1) as f32 / n_floor;
        if a < 1.0 {
            a = 1.0;
        }
        tau = 1.0 + alpha * math::ln(a);
    }
    i = 0;
    while i < 4 {
        let e = l + 32 * i as u32;
        if e < dh {
            let mut y = v[i] * f;
            if log != 0 {
                y = rb(y) * tau;
            }
            yo[i] = tb(y);
            *out.add((h * dh + e) as usize) = yo[i];
        }
        i += 1;
    }
    yo
}

/// The short convolution of channel ch (ink_sconv / inks_sconv_dyn, one row), state updated; returns the bf16 output.
#[inline(always)]
unsafe fn conv_ch(x: *const u16, ldx: u32, t: u32, spec: bool, w: *const u16, dw: *const u16, state: *mut f32, ch: u32, c: u32,
    dynconv: u32) -> u16 {
    let xv = bf(*x.add(ch as usize));
    // earlier inputs: concat(state rows 0..2, this segment's rows 0..t-1 of x); r0 / r1 / r2 = entries t .. t + 2
    let rj = |j: u32| -> f32 {
        if j < 3 { *state.add((j * c + ch) as usize) } else { bf(*x.sub((t as usize - (j as usize - 3)) * ldx as usize).add(ch as usize)) }
    };
    let (r0, r1, r2) = (rj(t), rj(t + 1), rj(t + 2));
    let y = if dynconv != 0 {
        let head = ch / 128;
        let s0 = bf(*w.add(ch as usize));
        let s1 = bf(*w.add((c + ch) as usize));
        let s2 = bf(*w.add((2 * c + ch) as usize));
        let s3 = bf(*w.add((3 * c + ch) as usize));
        let dp = dw.add((head * 4) as usize);
        let y = xv * (s0 + bf(*dp)) + r2 * (s1 + bf(*dp.add(1))) + r1 * (s2 + bf(*dp.add(2))) + r0 * (s3 + bf(*dp.add(3)));
        tb((y + xv) / 3.0)
    } else {
        let w0 = bf(*w.add(ch as usize * 4));
        let w1 = bf(*w.add(ch as usize * 4 + 1));
        let w2 = bf(*w.add(ch as usize * 4 + 2));
        let w3 = bf(*w.add(ch as usize * 4 + 3));
        let acc = math::fma(w3, xv, math::fma(w2, r2, math::fma(w1, r1, w0 * r0)));
        tb((acc + xv) / S5)
    };
    if spec {
        *state.add(((3 + t) * c + ch) as usize) = xv;
    } else {
        *state.add(ch as usize) = r1;
        *state.add((c + ch) as usize) = r2;
        *state.add((2 * c + ch) as usize) = xv;
    }
    y
}

/// inksd_qkv descriptor (fe-inks dec.rs `QkvDesc`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QkvDesc {
    pub hl: u32,
    pub kl: u32,
    pub ldqg: u32,
    pub ldkv: u32,
    /// 1: dynamic K / V convolutions (full-attention layers)
    pub dynconv: u32,
    /// 1: log scaling of q / rel (full-attention layers)
    pub logs: u32,
    pub layer: u32,
    pub _pad: u32,
    pub thr_qk: f32,
    pub thr_rel: f32,
    pub n_floor: f32,
    pub alpha: f32,
    pub rows: Rows,
    pub qp: *const u16,
    pub qscale: *const u16,
    pub qb: *mut u16,
    pub rl: *const u16,
    pub rscale: *const u16,
    pub rs: *mut u16,
    pub kp: *const u16,
    pub vp: *const u16,
    /// static [c][4] or (dynamic) [4][c]
    pub kw: *const u16,
    pub vw: *const u16,
    /// (dynamic) taps [rows][kl * 4]
    pub dwk: *const u16,
    pub dwv: *const u16,
    /// (6-bit K / V) q rotated by H32 / sqrt(32) a group, bf16 [rows][hl][128]
    pub qr: *mut u16,
}

/// The decode rows after the projections: q heads (clip + log scaling), rel heads, K heads (conv, L2 clip) and V heads
/// (conv, RMS without weight), K / V stored at slot pos % ring of the row's lane (bf16 rows or 6-bit records). One
/// head a warp: hl q, hl rel, kl K, kl V. grid = (ceil((2 hl + 2 kl) / 8), rows), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_qkv(desc: *const QkvDesc) {
    crate::pdl_trigger();
    let d = *desc;
    crate::pdl_wait();
    let row = bid_y();
    let pos = d.rows.pos(row);
    let w = bid_x() * 8 + warp_id();
    let (hl, kl) = (d.hl, d.kl);
    let c = kl * 128;
    if w < hl {
        let y = clip_head(d.qb.add((row * hl * 128) as usize), d.qp.add((row * d.ldqg) as usize), d.qscale, w, 128, d.thr_qk, d.logs, pos,
            d.n_floor, d.alpha);
        let ll = d.rows.ll(row, d.layer);
        if ll.kv6 != 0 {
            // inks_attn_cache6's q: rotated by H32 / sqrt(32) a group, rounded to bf16
            let l = lane();
            kcommon::unroll!(i in 4 => {
                let x = h32(bf(y[i]));
                *d.qr.add((row * hl * 128 + w * 128 + 32 * i as u32 + l) as usize) = tb(x * R32);
            });
        }
        return;
    }
    if w < 2 * hl {
        clip_head(d.rs.add((row * hl * 16) as usize), d.rl.add((row * hl * 16) as usize), d.rscale, w - hl, 16, d.thr_rel, d.logs, pos,
            d.n_floor, d.alpha);
        return;
    }
    if w >= 2 * hl + 2 * kl {
        return;
    }
    let ll = d.rows.ll(row, d.layer);
    let isv = w >= 2 * hl + kl;
    let kh = if isv { w - 2 * hl - kl } else { w - 2 * hl };
    let l = lane();
    let slot = pos % ll.ring;
    let (x, wt, dw, st, cache) = if isv {
        (d.vp.add((row * d.ldkv) as usize), d.vw, d.dwv.add((row * kl * 4) as usize), ll.st_v, ll.v)
    } else {
        (d.kp.add((row * d.ldkv) as usize), d.kw, d.dwk.add((row * kl * 4) as usize), ll.st_k, ll.k)
    };
    let (rt, spec) = d.rows.tspec(row);
    let mut v = [0.0f32; 4];
    kcommon::unroll!(i in 4 => {
        v[i] = bf(conv_ch(x, d.ldkv, rt, spec, wt, dw, st, kh * 128 + l + 32 * i as u32, c, d.dynconv));
    });
    let mut y = [0.0f32; 4];
    if !isv {
        // ink_headclip with the unit scale, no log scaling
        let mut ss = 0.0f32;
        kcommon::unroll!(i in 4 => {
            v[i] = v[i] * 1.0f32;
            ss += v[i] * v[i];
        });
        let norm = math::sqrt(warp::sum(ss));
        let mut f = d.thr_qk / (norm + 1e-6);
        if f > 1.0 {
            f = 1.0;
        }
        kcommon::unroll!(i in 4 => {
            y[i] = bf(tb(v[i] * f));
        });
    } else {
        // ink_rms over the head (block of 256, dim 128: warps 0..3 hold the 128 values, then the second level)
        let mut wsum = [0.0f32; 4];
        kcommon::unroll!(i in 4 => {
            let mut ss = 0.0f32;
            ss += v[i] * v[i];
            wsum[i] = warp::sum(ss);
        });
        let t = (wsum[0] + wsum[2]) + (wsum[1] + wsum[3]);
        let inv = math::rsqrt(t / 128.0f32 + 1e-6);
        kcommon::unroll!(i in 4 => {
            y[i] = bf(tb(v[i] * inv));
        });
    }
    if ll.kv6 != 0 {
        store6(cache as *mut u8, slot, kl, kh, y);
    } else {
        kcommon::unroll!(i in 4 => {
            *cache.add((slot * c + kh * 128 + l + 32 * i as u32) as usize) = tb(y[i]);
        });
    }
}

/// inksd_scores / inksd_attn descriptor (fe-inks dec.rs `AttnDesc`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnDesc {
    pub hl: u32,
    pub kl: u32,
    pub rel: u32,
    pub window: u32,
    /// floats between the score rows of two (row, head)s
    pub smax: u32,
    pub layer: u32,
    /// elements between the gate rows
    pub ldg: u32,
    pub _pad: u32,
    pub rows: Rows,
    /// clipped q bf16 [rows][hl][128]
    pub q: *const u16,
    /// (6-bit) rotated q bf16 [rows][hl][128]
    pub qr: *const u16,
    /// rel states [rows][hl][16]
    pub rs: *const u16,
    pub proj: *const u16,
    /// [rows][hl]
    pub sink: *const u16,
    /// output-gate logits, row stride ldg
    pub gate: *const u16,
    /// scores f32 [rows][hl][smax]
    pub s: *mut f32,
    /// gated attention output bf16 [rows][hl][128]
    pub out: *mut u16,
}

#[inline(always)]
fn key_range(pos: u32, window: u32) -> (u32, u32) {
    let j0 = if window > 0 && pos + 1 > window { pos + 1 - window } else { 0 };
    (j0, pos + 1 - j0)
}

/// Scores of every key for every local head of the row (inks_attn_cache's s_j: q . k as a warp sum of 4-term lane
/// sums, the relative bias for distances below rel; 6-bit: rotated q and dequantised rotated keys as
/// inks_attn_cache6), one (key, kv head) a warp for the kv head's hl / kl query heads. s[row][h][j - j0].
/// grid = (any, rows) (the warps stride over the keys), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_scores(desc: *const AttnDesc) {
    crate::pdl_trigger();
    let d = *desc;
    crate::pdl_wait();
    let row = bid_y();
    let pos = d.rows.pos(row);
    let ll = d.rows.ll(row, d.layer);
    let (j0, nk) = key_range(pos, d.window);
    let kl = d.kl;
    let g = d.hl / kl;
    let kstride = kl * 128;
    let l = lane();
    let nw = gdim_x() * 8;
    let qsrc = if ll.kv6 != 0 { d.qr } else { d.q }.add((row * d.hl * 128) as usize);
    let rs = d.rs.add((row * d.hl * 16) as usize);
    let srow = d.s.add((row * d.hl * d.smax) as usize);
    let mut t = bid_x() * 8 + warp_id();
    // the warps stride by a multiple of kl (8 a block), so a warp's kv head never changes: its query heads' lane values
    // once (g <= 8)
    let khw = t % kl;
    let mut qv = [[0.0f32; 4]; 8];
    kcommon::unroll!(gi in 8 => {
        if (gi as u32) < g {
            let qp = qsrc.add(((khw * g + gi as u32) * 128) as usize);
            kcommon::unroll!(u in 4 => {
                qv[gi][u] = bf(*qp.add((l * 4 + u as u32) as usize));
            });
        }
    });
    while t < nk * kl {
        let jj = t / kl;
        let kh = t % kl;
        let j = j0 + jj;
        let mut kv = [0.0f32; 4];
        if ll.kv6 != 0 {
            kv = kv6_lane(rec6(ll.k as *const u8, j % ll.ring, kl, kh), l);
        } else {
            let kp = ll.k.add(((j % ll.ring) * kstride + kh * 128) as usize);
            kcommon::unroll!(u in 4 => {
                kv[u] = bf(*kp.add((l * 4 + u as u32) as usize));
            });
        }
        let dist = pos - j;
        // the bias of query head kh * g + lane (lanes < g), as inks_attn_cache's table entry
        let mut gb = 0.0f32;
        if dist < d.rel && l < g {
            let h = kh * g + l;
            let mut b = 0.0f32;
            let mut cc = 0u32;
            while cc < 16 {
                b += bf(*rs.add((h * 16 + cc) as usize)) * bf(*d.proj.add((cc * d.rel + dist) as usize));
                cc += 1;
            }
            gb = rb(b);
        }
        kcommon::unroll!(gi in 8 => {
            if (gi as u32) < g {
                let h = kh * g + gi as u32;
                let mut dd = 0.0f32;
                kcommon::unroll!(u in 4 => {
                    dd += qv[gi][u] * kv[u];
                });
                let dd = warp::sum(dd);
                let mut s = rb(rb(dd) * 0.088388347648318f32);
                let b = warp::shfl_idx(gb, gi as u32);
                if dist < d.rel {
                    s = rb(s + b);
                }
                if l == 0 {
                    *srow.add((h * d.smax + jj) as usize) = s;
                }
            }
        });
        t += nw;
    }
}

/// Softmax and output of one (row, head) from the stored scores, in inks_attn_cache's order: the max; e_j = exp(s_j -
/// m); z = the four key classes (j - j0) % 4 each summed in key order, combined as its block sum, + exp(sink - m);
/// p_j = bf16(e_j / z); per class and channel the sum of p_j v_j in key order, the classes added 0..3 (6-bit: the
/// dequantised rotated values, the sum rotated back); then the output gate. grid = (hl, rows), block = 512 (class =
/// tid / 128, channel = tid % 128).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_attn(desc: *const AttnDesc) {
    crate::pdl_trigger();
    let d = *desc;
    crate::pdl_wait();
    let red: Shared<f32> = static_shared!(ida_red, f32, 128);
    let zs: Shared<f32> = static_shared!(ida_z, f32, 16);
    let so: Shared<f32> = static_shared!(ida_o, f32, 4 * 128 * 4);
    let (h, row) = (bid_x(), bid_y());
    let pos = d.rows.pos(row);
    let ll = d.rows.ll(row, d.layer);
    let (j0, nk) = key_range(pos, d.window);
    let kh = h / (d.hl / d.kl);
    let tid = tid_x();
    let (w, ch) = (tid / 128, tid % 128);
    let srow = d.s.add(((row * d.hl + h) * d.smax) as usize);
    let sk = bf(*d.sink.add((row * d.hl + h) as usize));
    let mut m = sk;
    let mut jj = tid;
    while jj < nk {
        let s = *srow.add(jj as usize);
        if s > m {
            m = s;
        }
        jj += 512;
    }
    let m = warp::block_max(m, red);
    jj = tid;
    while jj < nk {
        *srow.add(jj as usize) = ex(*srow.add(jj as usize) - m);
        jj += 512;
    }
    sync_threads();
    if ch == 0 {
        // the class's keys in order; eight loads go out before their eight adds (the same sum)
        let mut z = 0.0f32;
        jj = w;
        while jj + 28 < nk {
            let mut e = [0.0f32; 8];
            kcommon::unroll!(u in 8 => {
                e[u] = *srow.add((jj + 4 * u as u32) as usize);
            });
            kcommon::unroll!(u in 8 => {
                z += e[u];
            });
            jj += 32;
        }
        while jj < nk {
            z += *srow.add(jj as usize);
            jj += 4;
        }
        zs.set(w, z);
    }
    sync_threads();
    let z = ((zs.at(0) + zs.at(2)) + (zs.at(1) + zs.at(3))) + ex(sk - m);
    jj = tid;
    while jj < nk {
        *srow.add(jj as usize) = rb(*srow.add(jj as usize) / z);
        jj += 512;
    }
    sync_threads();
    let kstride = d.kl * 128;
    let vat = |jj: u32| -> f32 {
        let j = j0 + jj;
        if ll.kv6 != 0 {
            kv6_ch(rec6(ll.v as *const u8, j % ll.ring, d.kl, kh), ch)
        } else {
            bf(*ll.v.add(((j % ll.ring) * kstride + kh * 128 + ch) as usize))
        }
    };
    // the class's keys in order; eight (p, v) load pairs go out before their eight multiply-adds (the same sum)
    let mut o = 0.0f32;
    jj = w;
    while jj + 28 < nk {
        let mut pv = [0.0f32; 8];
        let mut vv = [0.0f32; 8];
        kcommon::unroll!(u in 8 => {
            pv[u] = *srow.add((jj + 4 * u as u32) as usize);
            vv[u] = vat(jj + 4 * u as u32);
        });
        kcommon::unroll!(u in 8 => {
            o += pv[u] * vv[u];
        });
        jj += 32;
    }
    while jj < nk {
        o += *srow.add(jj as usize) * vat(jj);
        jj += 4;
    }
    so.set(w * 128 + ch, o);
    sync_threads();
    if w == 0 {
        let mut acc = 0.0f32;
        let mut ww = 0u32;
        while ww < 4 {
            acc += so.at(ww * 128 + ch);
            ww += 1;
        }
        // (6-bit) rotate back: warp w of the first 128 threads holds group w
        let att = if ll.kv6 != 0 { tb(h32(acc) * R32) } else { tb(acc) };
        let gv = bf(*d.gate.add((row * d.ldg + h * 128 + ch) as usize));
        *d.out.add(((row * d.hl + h) * 128 + ch) as usize) = tb(bf(att) * sigm(gv));
    }
}

/// inks_router_pick for each row with the sigmoid + bias of each expert computed once (the same values and the same
/// comparisons, so the same picks in the same order and the same weights). experts <= 512. grid = rows, block = 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_pick(ids: *mut i32, wts: *mut f32, logits: *const f32, bias: *const f32, experts: u32,
    topk: u32, scale: f32) {
    crate::pdl_trigger();
    crate::pdl_wait();
    pick_row(ids, wts, logits, bias, experts, topk, scale, bid_x());
}

/// The router pick of row r, one warp (the logits read volatile: in the fused form other blocks wrote them).
#[inline(always)]
unsafe fn pick_row(ids: *mut i32, wts: *mut f32, logits: *const f32, bias: *const f32, experts: u32, topk: u32, scale: f32, r: u32) {
    let l = lane();
    let lg = logits.add((r * experts) as usize);
    let rd = |e: u32| -> f32 { core::ptr::read_volatile(lg.add(e as usize)) };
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

/// Barrier of the `g` blocks of one row (a monotonic arrival counter, wrapping compare; no reset needed between
/// launches since 2^32 is a multiple of g). Every block of the row must be resident: inksd_bar_mb triggers its
/// dependents only after its last barrier.
#[inline(always)]
unsafe fn row_barrier(bar: *mut u32, g: u32) {
    sync_threads();
    if tid_x() == 0 {
        core::arch::asm!("membar.gl;", options(nostack));
        let arr = atomic_add_u32(bar, 1).wrapping_add(1);
        let target = arr.wrapping_add((g - arr % g) % g);
        while (core::ptr::read_volatile(bar).wrapping_sub(target) as i32) < 0 {}
        core::arch::asm!("membar.gl;", options(nostack));
    }
    sync_threads();
}

/// `inksd_bar` over 8 blocks of 32 threads a row: block w is the reference block's warp w (thread w * 32 + lane owns
/// the same elements t + 256 k), its warp sums go to `scratch`, and after a row barrier every block forms the second
/// level of warp::block_sum (lanes < 8 hold the 8 warp sums), so every sum has the reference tree. scratch: f32
/// [rows][(16 * 4 + 4) * 8]; bar: u32 [rows]. grid = (8, rows), block = 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_bar_mb(desc: *const BarDesc, scratch: *mut f32, bars: *mut u32) {
    let d = *desc;
    crate::pdl_wait();
    let tot: Shared<f32> = static_shared!(idm_tot, f32, 16 * 4 * 4);
    let ex_s: Shared<f32> = static_shared!(idm_e, f32, 3 * 16 * 4);
    let zq: Shared<f32> = static_shared!(idm_zq, f32, 4 * 4);
    let dim = d.dim;
    let (wb, row) = (bid_x(), bid_y());
    let ln = lane();
    let tid = wb * 32 + ln;
    let ro = (row * dim) as usize;
    let bstride = d.rows.nmax * dim;
    let ws = scratch.add((row * (16 * 4 + 4) * 8) as usize);
    let wss = ws.add(16 * 4 * 8);
    let bar = bars.add(row as usize);
    let mut nb = d.nb;
    let mut hv = [0.0f32; 18];
    if d.pre != 0 {
        let ll = d.rows.ll(row, d.st_layer);
        let state = if d.pre == 1 { ll.st_a } else { ll.st_m };
        // the conv's earlier inputs: concat(state rows 0..2, this segment's rows 0..t-1); r0 / r1 / r2 = entries t .. t + 2
        let (rt, spec) = d.rows.tspec(row);
        let src = |j: u32| -> *const f32 {
            if j < 3 { state.add((j * dim) as usize) as *const f32 } else { d.part.add((((row - rt) + j - 3) * dim) as usize) }
        };
        let (src0, src1, src2) = (src(rt), src(rt + 1), src(rt + 2));
        let (mut pp, mut pw4, mut ps0, mut ps1, mut ps2) = ([0.0f32; 18], [0u64; 18], [0.0f32; 18], [0.0f32; 18], [0.0f32; 18]);
        let (mut ph, mut pr) = ([0u16; 18], [0.0f32; 18]);
        // elements 0..8: every load first, then the arithmetic and the stores (the stores may alias the
        // inputs as far as the compiler knows, so loads after a store would wait for it)
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                pp[k] = *d.part.add(ro + c as usize);
                pw4[k] = *(d.conv.add(c as usize * 4) as *const u64);
                ps0[k] = *src0.add(c as usize);
                ps1[k] = *src1.add(c as usize);
                ps2[k] = *src2.add(c as usize);
                if d.pre == 1 {
                    ph[k] = *d.h.add(ro + c as usize);
                } else {
                    pr[k] = *d.r.add(ro + c as usize);
                }
            }
        });
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                let xv = bf(tb(pp[k]));
                let w0 = bf(pw4[k] as u16);
                let w1 = bf((pw4[k] >> 16) as u16);
                let w2 = bf((pw4[k] >> 32) as u16);
                let w3 = bf((pw4[k] >> 48) as u16);
                // state values are bf16-exact, so bf(tb(.)) leaves them; earlier rows' inputs round as the reference's
                let (r0, r1, r2) = (bf(tb(ps0[k])), bf(tb(ps1[k])), bf(tb(ps2[k])));
                let acc = math::fma(w3, xv, math::fma(w2, r2, math::fma(w1, r1, w0 * r0)));
                let cv = tb((acc + xv) / S5);
                if spec {
                    *state.add(((3 + rt) * dim + c) as usize) = xv;
                } else {
                    *state.add(c as usize) = r1;
                    *state.add((dim + c) as usize) = r2;
                    *state.add((2 * dim + c) as usize) = xv;
                }
                if d.pre == 1 {
                    let h = ph[k];
                    let mut v = bf(cv);
                    if d.boundary == 0 {
                        v += bf(h);
                    }
                    *d.r.add(ro + c as usize) = v;
                    if d.boundary != 0 {
                        *d.blocks.add((nb * bstride) as usize + ro + c as usize) = h;
                    }
                    hv[k] = v;
                } else {
                    let o = tb(pr[k] + bf(cv));
                    *d.hout.add(ro + c as usize) = o;
                    hv[k] = bf(o);
                }
            }
        });
        // elements 9..17: every load first, then the arithmetic and the stores (the stores may alias the
        // inputs as far as the compiler knows, so loads after a store would wait for it)
        kcommon::unroll!(k in [9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                pp[k] = *d.part.add(ro + c as usize);
                pw4[k] = *(d.conv.add(c as usize * 4) as *const u64);
                ps0[k] = *src0.add(c as usize);
                ps1[k] = *src1.add(c as usize);
                ps2[k] = *src2.add(c as usize);
                if d.pre == 1 {
                    ph[k] = *d.h.add(ro + c as usize);
                } else {
                    pr[k] = *d.r.add(ro + c as usize);
                }
            }
        });
        kcommon::unroll!(k in [9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                let xv = bf(tb(pp[k]));
                let w0 = bf(pw4[k] as u16);
                let w1 = bf((pw4[k] >> 16) as u16);
                let w2 = bf((pw4[k] >> 32) as u16);
                let w3 = bf((pw4[k] >> 48) as u16);
                // state values are bf16-exact, so bf(tb(.)) leaves them; earlier rows' inputs round as the reference's
                let (r0, r1, r2) = (bf(tb(ps0[k])), bf(tb(ps1[k])), bf(tb(ps2[k])));
                let acc = math::fma(w3, xv, math::fma(w2, r2, math::fma(w1, r1, w0 * r0)));
                let cv = tb((acc + xv) / S5);
                if spec {
                    *state.add(((3 + rt) * dim + c) as usize) = xv;
                } else {
                    *state.add(c as usize) = r1;
                    *state.add((dim + c) as usize) = r2;
                    *state.add((2 * dim + c) as usize) = xv;
                }
                if d.pre == 1 {
                    let h = ph[k];
                    let mut v = bf(cv);
                    if d.boundary == 0 {
                        v += bf(h);
                    }
                    *d.r.add(ro + c as usize) = v;
                    if d.boundary != 0 {
                        *d.blocks.add((nb * bstride) as usize + ro + c as usize) = h;
                    }
                    hv[k] = v;
                } else {
                    let o = tb(pr[k] + bf(cv));
                    *d.hout.add(ro + c as usize) = o;
                    hv[k] = bf(o);
                }
            }
        });
        if d.pre == 1 && d.boundary != 0 {
            nb += 1;
        }
    } else {
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                hv[k] = if d.hs_f32 != 0 { *(d.hs as *const f32).add(ro + c as usize) } else { bf(*(d.hs as *const u16).add(ro + c as usize)) };
            }
        });
    }
    let nq = d.nq;
    let mut o = [[0.0f32; 18]; 3];
    if nq > 0 {
        let blocks = d.blocks as *const u16;
        let query = d.query;
        let n = nb + 1;
        // query 0 of this thread's elements, once (the block sums read it for every state)
        let mut q0 = [0.0f32; 18];
        kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
            let c = tid + 256 * k as u32;
            if c < dim {
                q0[k] = *query.add(c as usize);
            }
        });
        let ldst = |i: u32| -> [f32; 18] {
            let mut x = [0.0f32; 18];
            if i < nb {
                kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                    let c = tid + 256 * k as u32;
                    if c < dim {
                        x[k] = bf(*blocks.add((i * bstride) as usize + ro + c as usize));
                    }
                });
            } else {
                x = hv;
            }
            x
        };
        let mut xn = ldst(0);
        let mut i = 0u32;
        while i < n {
            let x = xn;
            if i + 1 < n {
                xn = ldst(i + 1);
            }
            let mut ss = 0.0f32;
            let mut qd = [0.0f32; 3];
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                let c = tid + 256 * k as u32;
                if c < dim {
                    ss += x[k] * x[k];
                    qd[0] += q0[k] * x[k];
                    kcommon::unroll!(q in [1, 2] => {
                        if (q as u32) < nq {
                            qd[q] += *query.add((q as u32 * dim + c) as usize) * x[k];
                        }
                    });
                }
            });
            let a = warp::sum(ss);
            let mut b = [0.0f32; 3];
            kcommon::unroll!(q in 3 => {
                b[q] = warp::sum(qd[q]);
            });
            if ln == 0 {
                *ws.add(((i * 4) * 8 + wb) as usize) = a;
                kcommon::unroll!(q in 3 => {
                    *ws.add(((i * 4 + 1 + q as u32) * 8 + wb) as usize) = b[q];
                });
            }
            i += 1;
        }
        row_barrier(bar, 8);
        // the second level of each block sum, in every block (the same values)
        let mut kv = 0u32;
        while kv < n * 4 {
            let v = warp::sum(if ln < 8 { core::ptr::read_volatile(ws.add((kv * 8 + ln) as usize)) } else { 0.0 });
            if ln == 0 {
                tot.set(kv, v);
            }
            kv += 1;
        }
        sync_threads();
        let scale = math::rsqrt(dim as f32);
        if ln < n {
            let inv = math::rsqrt(tot.at(ln * 4) / dim as f32 + 1e-6);
            tot.set(ln * 4, inv);
            kcommon::unroll!(q in 3 => {
                tot.set(ln * 4 + 1 + q as u32, tot.at(ln * 4 + 1 + q as u32) * inv);
            });
        }
        sync_threads();
        let mut e = ln;
        while e < 48 {
            let (qq, ii) = (e / 16, e % 16);
            if qq < nq && ii < n {
                let mut m = f32::NEG_INFINITY;
                let mut i = 0u32;
                while i < n {
                    let v = tot.at(i * 4 + 1 + qq) * scale;
                    if v > m {
                        m = v;
                    }
                    i += 1;
                }
                ex_s.set(qq * 16 + ii, ex(tot.at(ii * 4 + 1 + qq) * scale - m));
            }
            e += 32;
        }
        sync_threads();
        if ln < nq {
            let mut z = 0.0f32;
            let mut i = 0u32;
            while i < n {
                z += ex_s.at(ln * 16 + i);
                i += 1;
            }
            zq.set(ln, z);
        }
        sync_threads();
        let mut e = ln;
        while e < 48 {
            let (qq, ii) = (e / 16, e % 16);
            if qq < nq && ii < n {
                tot.set(ii * 4 + 1 + qq, ex_s.at(qq * 16 + ii) / zq.at(qq));
            }
            e += 32;
        }
        sync_threads();
        let mut xn = ldst(0);
        let mut i = 0u32;
        while i < n {
            let x = xn;
            if i + 1 < n {
                xn = ldst(i + 1);
            }
            let inv = tot.at(i * 4);
            let mut pw = [0.0f32; 3];
            kcommon::unroll!(q in 3 => {
                pw[q] = tot.at(i * 4 + 1 + q as u32);
            });
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                let xs = x[k] * inv;
                kcommon::unroll!(q in 3 => {
                    if (q as u32) < nq {
                        o[q][k] += pw[q] * xs;
                    }
                });
            });
            i += 1;
        }
    }
    // the norms: each query's sum of squares as block sums across the row's blocks
    let nn = if nq == 0 { 1 } else { nq };
    kcommon::unroll!(q in 3 => {
        if (q as u32) < nn {
            let v = if nq == 0 { hv } else { o[q] };
            let mut ss = 0.0f32;
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                if tid + 256 * (k as u32) < dim {
                    ss += v[k] * v[k];
                }
            });
            let a = warp::sum(ss);
            if ln == 0 {
                *wss.add((q * 8) + wb as usize) = a;
            }
        }
    });
    row_barrier(bar, 8);
    crate::pdl_trigger();
    kcommon::unroll!(q in 3 => {
        if (q as u32) < nn {
            let v = if nq == 0 { hv } else { o[q] };
            let t = warp::sum(if ln < 8 { core::ptr::read_volatile(wss.add(q * 8 + ln as usize)) } else { 0.0 });
            let inv = math::rsqrt(t / dim as f32 + 1e-6);
            let w = d.w[q];
            let y = d.y[q];
            kcommon::unroll!(k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] => {
                let c = tid + 256 * k as u32;
                if c < dim {
                    let mut oo = v[k] * inv;
                    if !w.is_null() {
                        oo = bf(*w.add(c as usize)) * oo;
                    }
                    *y.add(ro + c as usize) = tb(oo);
                }
            });
        }
    });
}

/// Sliding-layer attention of one (row, head) in one launch (inksd_scores + inksd_attn for a window of at most 1024
/// keys): each thread forms whole key scores itself, the 32 lane partials of q . k (4 products each, in order) combined
/// in warp::sum's xor-butterfly tree (lane i + lane i + 16, then + 8, + 4, + 2, + 1), so every score has the bits of
/// inksd_scores; the scores stay in shared memory and the softmax / output / gate are inksd_attn's. bf16 K / V only.
/// grid = (hl, rows), block = 512.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_attn_sl(desc: *const AttnDesc) {
    crate::pdl_trigger();
    let d = *desc;
    crate::pdl_wait();
    let red: Shared<f32> = static_shared!(ids_red, f32, 128);
    let zs: Shared<f32> = static_shared!(ids_z, f32, 16);
    let so: Shared<f32> = static_shared!(ids_o, f32, 4 * 128 * 4);
    let sq: Shared<f32> = static_shared!(ids_q, f32, 128 * 4);
    let srow: Shared<f32> = static_shared!(ids_s, f32, 1024 * 4);
    let (h, row) = (bid_x(), bid_y());
    let pos = d.rows.pos(row);
    let ll = d.rows.ll(row, d.layer);
    let (j0, nk) = key_range(pos, d.window);
    let kh = h / (d.hl / d.kl);
    let tid = tid_x();
    let (w, ch) = (tid / 128, tid % 128);
    let kstride = d.kl * 128;
    if tid < 128 {
        sq.set(tid, bf(*d.q.add((row * d.hl * 128 + h * 128 + tid) as usize)));
    }
    sync_threads();
    let rs = d.rs.add((row * d.hl * 16 + h * 16) as usize);
    let mut jj = tid;
    while jj < nk {
        let j = j0 + jj;
        let kp = ll.k.add(((j % ll.ring) * kstride + kh * 128) as usize);
        // lane l's partial: products 4 l .. 4 l + 3 in order, from 0
        let mut pt = [0.0f32; 32];
        kcommon::unroll!(l in 32 => {
            let mut dd = 0.0f32;
            kcommon::unroll!(u in 4 => {
                dd += sq.at((l * 4 + u) as u32) * bf(*kp.add(l * 4 + u));
            });
            pt[l] = dd;
        });
        let mut x = [0.0f32; 16];
        kcommon::unroll!(i in 16 => {
            x[i] = pt[i] + pt[i + 16];
        });
        let mut y = [0.0f32; 8];
        kcommon::unroll!(i in 8 => {
            y[i] = x[i] + x[i + 8];
        });
        let mut z4 = [0.0f32; 4];
        kcommon::unroll!(i in 4 => {
            z4[i] = y[i] + y[i + 4];
        });
        let a0 = z4[0] + z4[2];
        let a1 = z4[1] + z4[3];
        let dd = a0 + a1;
        let mut s = rb(rb(dd) * 0.088388347648318f32);
        let dist = pos - j;
        if dist < d.rel {
            let mut b = 0.0f32;
            let mut cc = 0u32;
            while cc < 16 {
                b += bf(*rs.add(cc as usize)) * bf(*d.proj.add((cc * d.rel + dist) as usize));
                cc += 1;
            }
            s = rb(s + rb(b));
        }
        srow.set(jj, s);
        jj += 512;
    }
    sync_threads();
    let sk = bf(*d.sink.add((row * d.hl + h) as usize));
    let mut m = sk;
    jj = tid;
    while jj < nk {
        let s = srow.at(jj);
        if s > m {
            m = s;
        }
        jj += 512;
    }
    let m = warp::block_max(m, red);
    jj = tid;
    while jj < nk {
        srow.set(jj, ex(srow.at(jj) - m));
        jj += 512;
    }
    sync_threads();
    if ch == 0 {
        let mut z = 0.0f32;
        jj = w;
        while jj < nk {
            z += srow.at(jj);
            jj += 4;
        }
        zs.set(w, z);
    }
    sync_threads();
    let z = ((zs.at(0) + zs.at(2)) + (zs.at(1) + zs.at(3))) + ex(sk - m);
    jj = tid;
    while jj < nk {
        srow.set(jj, rb(srow.at(jj) / z));
        jj += 512;
    }
    sync_threads();
    let mut o = 0.0f32;
    jj = w;
    while jj + 28 < nk {
        let mut pv = [0.0f32; 8];
        let mut vv = [0.0f32; 8];
        kcommon::unroll!(u in 8 => {
            let jx = jj + 4 * u as u32;
            pv[u] = srow.at(jx);
            vv[u] = bf(*ll.v.add((((j0 + jx) % ll.ring) * kstride + kh * 128 + ch) as usize));
        });
        kcommon::unroll!(u in 8 => {
            o += pv[u] * vv[u];
        });
        jj += 32;
    }
    while jj < nk {
        o += srow.at(jj) * bf(*ll.v.add((((j0 + jj) % ll.ring) * kstride + kh * 128 + ch) as usize));
        jj += 4;
    }
    so.set(w * 128 + ch, o);
    sync_threads();
    if w == 0 {
        let mut acc = 0.0f32;
        let mut ww = 0u32;
        while ww < 4 {
            acc += so.at(ww * 128 + ch);
            ww += 1;
        }
        let att = tb(acc);
        let gv = bf(*d.gate.add((row * d.ldg + h * 128 + ch) as usize));
        *d.out.add(((row * d.hl + h) * 128 + ch) as usize) = tb(bf(att) * sigm(gv));
    }
}

/// Engine::rollback's copies in one launch: for every (layer, state) buffer of the lane (f32 [3 + 8][c]: rows 0..2 the
/// state, rows 3.. the staged inputs), rows keep .. keep + 2 to rows 0 .. 2 (all three read before any write: the result of
/// the three ordered memcpys, since every source row is above its destination). tab: per buffer (pointer, channels).
/// grid = (ceil(cmax / 256), buffers), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_rollback(tab: *const u64, keep: u32) {
    crate::pdl_trigger();
    crate::pdl_wait();
    let b = bid_y() as usize;
    let base = *tab.add(2 * b) as *mut f32;
    let c = *tab.add(2 * b + 1) as u32;
    let ch = bid_x() * 256 + tid_x();
    if ch >= c {
        return;
    }
    let r0 = *base.add((keep * c + ch) as usize);
    let r1 = *base.add(((keep + 1) * c + ch) as usize);
    let r2 = *base.add(((keep + 2) * c + ch) as usize);
    *base.add(ch as usize) = r0;
    *base.add((c + ch) as usize) = r1;
    *base.add((2 * c + ch) as usize) = r2;
}

/// Serving's greedy pick of each logits row on the device, bit for bit Model::pick_greedy / greedy_of: the lowest index
/// of the largest table value tab[bf16 bits] (the host-computed softcap of every bf16 pattern, uploaded as is: no device
/// tanh), strict `>` so NaN never wins, index 0 when nothing beats -inf. Logits [world][rows][nv] (each rank's vocabulary
/// block), vocabulary index wr * nv + i < used. out u32 [rows]. grid = rows, block = 1024.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_argmax(lg: *const u16, tab: *const f32, nv: u32, rows: u32, world: u32, used: u32,
    out: *mut u32) {
    crate::pdl_trigger();
    crate::pdl_wait();
    let sm: Shared<f32> = static_shared!(iam_m, f32, 32 * 4);
    let si: Shared<u32> = static_shared!(iam_i, u32, 32 * 4);
    let r = bid_x();
    let tid = tid_x();
    // each thread scans its indices in ascending order with strict `>`: its lowest index of its largest value
    let (mut m, mut mi) = (f32::NEG_INFINITY, u32::MAX);
    let mut v = tid;
    while v < used {
        let (wr, i) = (v / nv, v % nv);
        if wr < world {
            let x = *tab.add(*lg.add(((wr * rows + r) * nv + i) as usize) as usize);
            if x > m {
                m = x;
                mi = v;
            }
        }
        v += 1024;
    }
    // merge: the larger value, the lower index of equal values (NaN is never held, so == is exact)
    let mut o = 16u32;
    while o > 0 {
        let om = warp::shfl_xor(m, o);
        let oi = warp::shfl_xor_u32(mi, o);
        if om > m || (om == m && oi < mi) {
            m = om;
            mi = oi;
        }
        o >>= 1;
    }
    let (w, l) = (warp_id(), lane());
    if l == 0 {
        sm.set(w, m);
        si.set(w, mi);
    }
    sync_threads();
    if w == 0 {
        let (mut m, mut mi) = (sm.at(l), si.at(l));
        let mut o = 16u32;
        while o > 0 {
            let om = warp::shfl_xor(m, o);
            let oi = warp::shfl_xor_u32(mi, o);
            if om > m || (om == m && oi < mi) {
                m = om;
                mi = oi;
            }
            o >>= 1;
        }
        if l == 0 {
            *out.add(r as usize) = if m > f32::NEG_INFINITY { mi } else { 0 };
        }
    }
}

// ---- the draft head's small-M bf16 GEMM, same bits as ink_gemm_sw -------------------------------------------------------
// c[m][n] = a[m][k] . w[n][k]^T for m <= 16 rows, K % 256 == 0, bf16 out. Every output element runs the same
// mma.m16n8k16 chain as ink_gemm_sw (one accumulator a warp, k = 0, 16, 32, .. in order, A rows m0..m0+15 with rows past m
// zero), so it has the same bits; what differs is the streaming: 8 * NW columns a block (NW = 2, 4 or 8 warps, picked by
// the caller so small N still fills the chip), 4 stages of 256-wide k tiles, and the weight tiles of the first 3 stages
// issued before the programmatic-launch wait (weights do not depend on the previous kernel; A and C wait for it).
const G2K: u32 = 256;
const G2ST: u32 = 4;
const G2CH: u32 = G2K / 8; // 16 B chunks of a bf16 row
const G2P: u32 = G2K * 2 + 16; // 528: bf16 row of a 256-k tile + 16 B pad (ldmatrix without bank conflicts)

/// Dynamic shared memory of inksd_gemm_sw2_{nw}: 4 stages of (8 * nw weight rows + 16 A rows) x 528 B.
pub const fn gemm_sw2_smem(nw: u32) -> u32 {
    G2ST * (nw * 8 + 16) * G2P
}

#[inline(always)]
unsafe fn g2_load_w(st: Shared<u8>, w: *const u16, n: u32, k: u32, n0: u32, kt: u32, bn: u32, nt: u32) {
    let mut i = tid_x();
    while i < bn * G2CH {
        let r = i / G2CH;
        let c = i % G2CH;
        let gr = n0 + r;
        let d = st.byte_add(r * G2P + c * 16).addr();
        if gr < n {
            mma::cp_async_16(d, w.add(gr as usize * k as usize + (kt * G2K + c * 8) as usize) as *const u8);
        } else {
            mma::cp_async_16_zfill(d, w as *const u8, 0);
        }
        i += nt;
    }
}

#[inline(always)]
unsafe fn g2_load_a(asm: Shared<u8>, a: *const u16, m: u32, lda: u32, m0: u32, kt: u32, nt: u32) {
    let mut i = tid_x();
    while i < 16 * G2CH {
        let r = i / G2CH;
        let c = i % G2CH;
        let d = asm.byte_add(r * G2P + c * 16).addr();
        if m0 + r < m {
            mma::cp_async_16(d, a.add((m0 + r) as usize * lda as usize + (kt * G2K + c * 8) as usize) as *const u8);
        } else {
            mma::cp_async_16_zfill(d, a as *const u8, 0);
        }
        i += nt;
    }
}

#[inline(always)]
unsafe fn g2_body<const NW: u32>(c: *mut u16, a: *const u16, w: *const u16, m: u32, n: u32, k: u32, lda: u32, ldc: u32) {
    let bn = NW * 8;
    let nt = NW * 32;
    let stage = (bn + 16) * G2P;
    let smem: Shared<u8> = dyn_base();
    let n0 = bid_x() * bn;
    let m0 = bid_y() * 16;
    let wn = warp_id();
    let l = lane();
    let ktiles = k / G2K;
    // the weight tiles of the first stages before the wait: they do not depend on the previous kernel
    let mut s = 0;
    while s < G2ST - 1 {
        if s < ktiles {
            g2_load_w(smem.byte_add(s * stage), w, n, k, n0, s, bn, nt);
        }
        s += 1;
    }
    crate::pdl_wait();
    crate::pdl_trigger();
    // their A tiles; group s = (weights of stages 0..2 for s = 0) + A of stage s
    s = 0;
    while s < G2ST - 1 {
        if s < ktiles {
            g2_load_a(smem.byte_add(s * stage + bn * G2P), a, m, lda, m0, s, nt);
        }
        mma::cp_async_commit();
        s += 1;
    }
    let mut acc = [0.0f32; 4];
    let mut kt = 0;
    while kt < ktiles {
        mma::cp_async_wait::<{ G2ST - 2 }>();
        sync_threads();
        let pf = kt + G2ST - 1;
        if pf < ktiles {
            let st = smem.byte_add((pf % G2ST) * stage);
            g2_load_w(st, w, n, k, n0, pf, bn, nt);
            g2_load_a(st.byte_add(bn * G2P), a, m, lda, m0, pf, nt);
        }
        mma::cp_async_commit();
        let sw = smem.byte_add((kt % G2ST) * stage);
        let sa = sw.byte_add(bn * G2P);
        let mut ks = 0u32;
        while ks < G2K / 16 {
            let kc2 = ks * 2;
            let af = mma::ldmatrix_x4(sa.byte_add((l & 15) * G2P + (kc2 + (l >> 4)) * 16).addr());
            let bfr = mma::ldmatrix_x2(sw.byte_add((wn * 8 + (l & 7)) * G2P + (kc2 + ((l >> 3) & 1)) * 16).addr());
            mma::mma_bf16_16816(&mut acc, af, bfr);
            ks += 1;
        }
        kt += 1;
    }
    mma::cp_async_wait_all();
    let g = l >> 2;
    let t4 = l & 3;
    kcommon::unroll!(half in 2 => {
        let row = m0 + g + half as u32 * 8;
        let col = n0 + wn * 8 + 2 * t4;
        if row < m && col < n {
            *(c.add(row as usize * ldc as usize + col as usize) as *mut u32) =
                kcommon::bf16::pack2(acc[half * 2], acc[half * 2 + 1]);
        }
    });
}

/// grid = (ceil(N / 16), ceil(M / 16)), block = 64, smem = gemm_sw2_smem(2).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_gemm_sw2_2(c: *mut u16, a: *const u16, w: *const u16, m: u32, n: u32, k: u32, lda: u32, ldc: u32) {
    g2_body::<2>(c, a, w, m, n, k, lda, ldc)
}

/// grid = (ceil(N / 32), ceil(M / 16)), block = 128, smem = gemm_sw2_smem(4).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_gemm_sw2_4(c: *mut u16, a: *const u16, w: *const u16, m: u32, n: u32, k: u32, lda: u32, ldc: u32) {
    g2_body::<4>(c, a, w, m, n, k, lda, ldc)
}

/// grid = (ceil(N / 64), ceil(M / 16)), block = 256, smem = gemm_sw2_smem(8).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn inksd_gemm_sw2_8(c: *mut u16, a: *const u16, w: *const u16, m: u32, n: u32, k: u32, lda: u32, ldc: u32) {
    g2_body::<8>(c, a, w, m, n, k, lda, ldc)
}
