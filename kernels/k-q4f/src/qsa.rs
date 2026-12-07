//! QSA (Qwen sparse attention) on the device: top-k group selection and the attention over the selected cells,
//! for decode, verify and prompt rows alike (one row's result never depends on the other rows).
//!
//! q4f_qsa_topk: row r (position p = pos0 + r) has nv = (p + 1) / kp complete groups. nv <= top: dense (nsel = -1).
//! Else the top `top` groups by score (higher first, equal scores: lower group first, exactly fe-q4's host rule),
//! written in ascending group order. Radix select on the score bits (scores are sums of relu: >= 0).
//!
//! q4f_attn: block per (row, kv head): the kv head's 8 q heads share every K / V row load. Cells of a row: dense
//! 0 ..= p, or the selected groups' cells (ascending) then the open tail 4 ((p + 1) / 4) ..= p — the order of fe-q4's
//! host-built cell list. Warp w takes the list entries w, w + 8, ... (4 at a time); per cell and head the score is
//! the lane fma chain over its 8 dims + the butterfly (reduce32: the same pair sums), the online softmax update
//! acc = acc a + b v per cell in the warp's order, then the 8 warps merge in order: q4_attn's arithmetic, so the
//! output is bit-identical to fe-q4's slow kernel.
use crate::hc::reduce32;
use kcommon::math::{exp, maxf};
use kcommon::smem::Shared;
use kcommon::*;
use kcommon::mma::{cp_async_16, cp_async_16_zfill, cp_async_commit, cp_async_wait, cp_async_wait_all, ldmatrix_x4,
    ldmatrix_x4_trans, mma_bf16_16816};
use core::arch::asm;

/// Attention output gating. fl & 1 (reference bf16 points): o_b = r(o), g = r(sigmoid(gate)), out = r(o_b g);
/// else out = o sigmoid(gate) in f32 (the kernels' original expression).
#[inline(always)]
fn gate_out(o: f32, gv: f32, fl: u32) -> f32 {
    if fl & 1 != 0 {
        bf16::round(bf16::round(o) * bf16::round(1.0 / (1.0 + exp(-gv))))
    } else {
        o * (1.0 / (1.0 + exp(-gv)))
    }
}

#[inline(always)]
fn atom_add_s(a: Shared<u32>, v: u32) -> u32 {
    let old: u32;
    unsafe {
        asm!("atom.shared.add.u32 {o}, [{a}], {v};", o = out(reg32) old, a = in(reg32) a.addr(), v = in(reg32) v,
            options(nostack));
    }
    old
}

const TB: u32 = 1024;
/// list entries a warp round in q4f_attn
const RND: u32 = 16;

#[inline(always)]
fn ballot(b: bool) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{\n\t.reg .pred p;\n\tsetp.ne.u32 p, {x}, 0;\n\tvote.sync.ballot.b32 {r}, p, 0xffffffff;\n\t}}",
            r = out(reg32) r, x = in(reg32) b as u32, options(nomem, nostack));
    }
    r
}

#[inline(always)]
unsafe fn key(score: *const f32, i: u32) -> u32 {
    let b = (*score.add(i as usize)).to_bits();
    if b & 0x8000_0000 != 0 { 0 } else { b }
}

/// Block-wide exclusive scan of one u32 per thread (TB threads); returns (exclusive prefix, total).
#[inline(always)]
unsafe fn block_scan(v: u32, ws: Shared<u32>) -> (u32, u32) {
    let l = lane();
    let w = warp_id();
    let mut x = v;
    let mut o = 1;
    while o < 32 {
        let y = warp::shfl_up_u32(x, o);
        if l >= o {
            x += y;
        }
        o *= 2;
    }
    if l == 31 {
        ws.set(w, x);
    }
    sync_threads();
    let mut before = 0u32;
    let mut tot = 0u32;
    let mut j = 0u32;
    while j < TB / 32 {
        let t = ws.at(j);
        if j < w {
            before += t;
        }
        tot += t;
        j += 1;
    }
    sync_threads();
    (before + x - v, tot)
}

#[inline(always)]
fn activemask() -> u32 {
    let m: u32;
    unsafe { asm!("activemask.b32 {m};", m = out(reg32) m, options(nomem, nostack)) };
    m
}

#[inline(always)]
fn match_any(mask: u32, v: u32) -> u32 {
    let r: u32;
    unsafe { asm!("match.any.sync.b32 {r}, {v}, {m};", r = out(reg32) r, v = in(reg32) v, m = in(reg32) mask, options(nomem, nostack)) };
    r
}

/// grid = rows, block = 1024. score [rows][ld] (fe-q4's q4_idx_score layout), sel [rows][top] group ids ascending,
/// nsel [rows] (-1 = dense).
/// Radix select of the top-th largest key K (11 + 11 + 10 bits; each pass histograms the keys that match the bits
/// fixed so far, the digit is found with a block scan), then one pass over contiguous index ranges per thread:
/// take keys > K and the first `need` keys == K in index order, written in index order.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_qsa_topk(sel: *mut u32, nsel: *mut i32, score: *const f32, ld: u32, pos0: u32,
    kp: u32, top: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let hist: Shared<u32> = static_shared!(q4f_tk_hist, u32, 2048 * 4);
    let ctl: Shared<u32> = static_shared!(q4f_tk_ctl, u32, 4 * 4);
    let wsum: Shared<u32> = static_shared!(q4f_tk_wsum, u32, 32 * 4);
    let r = bid_x();
    let t = tid_x();
    let nv = (pos0 + r + 1) / kp;
    if nv <= top {
        if t == 0 {
            *nsel.add(r as usize) = -1;
        }
        return;
    }
    let sc = score.add(r as usize * ld as usize);
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut need = top;
    kcommon::unroll!(pass in 3 => {
        let (shift, bits) = match pass { 0 => (21u32, 11u32), 1 => (10, 11), _ => (0, 10) };
        let nb = 1u32 << bits;
        let mut i = t;
        while i < nb {
            hist.set(i, 0);
            i += TB;
        }
        sync_threads();
        let mut i = t;
        while i < nv {
            let mut kk = [0u32; 4];
            kcommon::unroll!(u in 4 => {
                let j = i + u as u32 * TB;
                kk[u] = if j < nv { key(sc, j) } else { 0xffff_ffff };
            });
            // warp-aggregated: lanes with the same digit add once (keys cluster in few digits)
            let am = activemask();
            kcommon::unroll!(u in 4 => {
                let ok = kk[u] != 0xffff_ffff && kk[u] & mask == prefix;
                let d = if ok { (kk[u] >> shift) & (nb - 1) } else { 0xffff_ffff };
                let peers = match_any(am, d);
                if ok && (peers & ((1u32 << lane()) - 1)) == 0 {
                    atom_add_s(hist.add(d), peers.count_ones());
                }
            });
            i += 4 * TB;
        }
        sync_threads();
        // thread t owns the 4 (or 2) digits nb - 1 - (t * per) .. from the top; suffix counts by a block scan
        let per = if nb >= TB { nb / TB } else { 1 };
        let mut cnt = 0u32;
        let mut j = 0;
        while j < per && t * per + j < nb {
            cnt += hist.at(nb - 1 - (t * per + j));
            j += 1;
        }
        let (before, _) = block_scan(cnt, wsum);
        if before < need && before + cnt >= need {
            let mut acc = before;
            let mut j = 0;
            while j < per {
                let d = nb - 1 - (t * per + j);
                let c = hist.at(d);
                if acc + c >= need {
                    ctl.set(0, d);
                    ctl.set(1, need - acc);
                    break;
                }
                acc += c;
                j += 1;
            }
        }
        sync_threads();
        prefix |= ctl.at(0) << shift;
        mask |= (nb - 1) << shift;
        need = ctl.at(1);
        sync_threads();
    });
    let kth = prefix;
    // contiguous ranges: thread t takes indices [t span, (t + 1) span)
    let span = nv.div_ceil(TB);
    let i0 = t * span;
    let i1 = if i0 + span < nv { i0 + span } else { nv };
    let mut ngt = 0u32;
    let mut neq = 0u32;
    let mut i = i0;
    while i < i1 {
        let mut kk = [0u32; 8];
        kcommon::unroll!(u in 8 => {
            kk[u] = if i + (u as u32) < i1 { key(sc, i + u as u32) } else { 0 };
        });
        kcommon::unroll!(u in 8 => {
            if i + (u as u32) < i1 {
                ngt += (kk[u] > kth) as u32;
                neq += (kk[u] == kth) as u32;
            }
        });
        i += 8;
    }
    let (eq_before, _) = block_scan(neq, wsum);
    let eq_take = if eq_before >= need { 0 } else if need - eq_before < neq { need - eq_before } else { neq };
    let (out0, tot) = block_scan(ngt + eq_take, wsum);
    let o = sel.add(r as usize * top as usize);
    let mut n = out0;
    let mut eleft = eq_take;
    let mut i = i0;
    while i < i1 {
        let mut kk = [0u32; 8];
        kcommon::unroll!(u in 8 => {
            kk[u] = if i + (u as u32) < i1 { key(sc, i + u as u32) } else { 0 };
        });
        kcommon::unroll!(u in 8 => {
            let k = kk[u];
            if i + (u as u32) < i1 && (k > kth || (k == kth && eleft > 0)) {
                if k == kth {
                    eleft -= 1;
                }
                *o.add(n as usize) = i + u as u32;
                n += 1;
            }
        });
        i += 8;
    }
    if t == 0 {
        *nsel.add(r as usize) = tot as i32;
    }
}

/// Paged K / V: the pool cell of logical cell `c` of a slot, through its page table `pt` (pages of 1 << psh cells:
/// pt[c >> psh] is the page). pt null: the cell itself (kc / vc already point at the slot's cells).
#[inline(always)]
pub unsafe fn page_cell(pt: *const u32, psh: u32, c: u32) -> u32 {
    if pt.is_null() { c } else { (*pt.add((c >> psh) as usize) << psh) | (c & ((1u32 << psh) - 1)) }
}

/// grid = (rows, nkv, max over rows of ceil(n_r / chunk)), block = 256. q [rows][nq][256] f32 (normed, roped);
/// kc / vc bf16 [cell][nkv][256] (the slot's cache); gate at gate[r * ldg + h * gstride + d]; out [rows][nq][256].
/// sel / nsel from q4f_qsa_topk (sel null or nsel[r] < 0: dense), ldsel = top. 8 q heads a kv head (nq = 8 nkv).
/// Block z takes list entries [z chunk, (z + 1) chunk) of its row; a row with one block writes out, else every
/// block writes its partial (m, l, unnormalised acc per head) to part [rows][nkv][zmax][8][258] for q4f_attn_merge.
/// The split depends on the row's own cell count only (chunk is fixed per call kind), so rows stay independent.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_attn(out: *mut f32, q: *const f32, kc: *const u16, vc: *const u16, gate: *const f32,
    ldg: u32, gstride: u32, nq: u32, nkv: u32, pos0: u32, scale: f32, sel: *const u32, nsel: *const i32, ldsel: u32,
    kp: u32, chunk: u32, part: *mut f32, pt: *const u32, psh: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let sm: Shared<f32> = static_shared!(q4f_at_m, f32, 64 * 4);
    let sl: Shared<f32> = static_shared!(q4f_at_l, f32, 64 * 4);
    let sacc: Shared<f32> = static_shared!(q4f_at_acc, f32, 8 * 4 * 256 * 4);
    let r = bid_x();
    let kh = bid_y();
    let z = bid_z();
    let zmax = gdim_z();
    let w = warp_id();
    let l = lane();
    let p = pos0 + r;
    let ns = if sel.is_null() { -1 } else { *nsel.add(r as usize) };
    let dense = ns < 0;
    let n = if dense { p + 1 } else { ns as u32 * kp + (p + 1) % kp };
    let nz = n.div_ceil(chunk);
    if z >= nz {
        return;
    }
    let e0 = z * chunk;
    let e1 = if n - e0 < chunk { n } else { e0 + chunk };
    let tail0 = ((p + 1) / kp) * kp;
    let srow = sel.add(r as usize * ldsel as usize);
    let mut qv = [[0.0f32; 8]; 8];
    kcommon::unroll!(h in 8 => {
        let qp = q.add(((r * nq + kh * 8 + h as u32) * 256 + l * 8) as usize);
        let a = ldg_nc_v4(qp as *const u32);
        let b = ldg_nc_v4(qp.add(4) as *const u32);
        qv[h] = [f32::from_bits(a[0]), f32::from_bits(a[1]), f32::from_bits(a[2]), f32::from_bits(a[3]),
            f32::from_bits(b[0]), f32::from_bits(b[1]), f32::from_bits(b[2]), f32::from_bits(b[3])];
    });
    let mut m = [f32::NEG_INFINITY; 8];
    let mut ls = [0.0f32; 8];
    let mut acc = [[0.0f32; 8]; 8];
    let ps: Shared<f32> = static_shared!(q4f_at_p, f32, 8 * 256 * 4);
    let pw = ps.add(w * 256);
    let hl = l % 8;
    let cell_of = |e: u32| -> u32 {
        page_cell(pt, psh,
            if dense { e } else if e < ns as u32 * kp { *srow.add((e / kp) as usize) * kp + e % kp } else { tail0 + e - ns as u32 * kp })
    };
    // warp w takes rounds of RND consecutive list entries: e0 + RND (8 k + w) ..
    let mut rb = e0 + RND * w;
    while rb < e1 {
        // scores: lane l holds (cell rb + 4 j + l / 8, head l % 8) in sc[j]
        let mut sc = [f32::NEG_INFINITY; 8];
        kcommon::unroll!(j in 8 => {
            if (j as u32) < RND / 4 {
            let mut kk = [[0.0f32; 8]; 4];
            kcommon::unroll!(c in 4 => {
                let e = rb + 4 * j as u32 + c as u32;
                if e < e1 {
                    let o = ((cell_of(e) * nkv + kh) * 256 + l * 8) as usize;
                    kk[c] = bf16::unpack8(ldg_nc_v4(kc.add(o) as *const u32));
                }
            });
            let mut dots = [0.0f32; 32];
            kcommon::unroll!(c in 4 => {
                kcommon::unroll!(h in 8 => {
                    let mut d = 0.0f32;
                    kcommon::unroll!(e in 8 => {
                        d = math::fma(qv[h][e], kk[c][e], d);
                    });
                    dots[c * 8 + h] = d;
                });
            });
            let v = reduce32(&mut dots) * scale;
            if rb + 4 * j as u32 + l / 8 < e1 {
                sc[j] = v;
            }
            }
        });
        // per head: max over the 32 cells, rescale, probabilities
        let mut mx = sc[0];
        kcommon::unroll!(j in 8 => {
            mx = maxf(mx, sc[j]);
        });
        mx = maxf(mx, warp::shfl_xor(mx, 8));
        mx = maxf(mx, warp::shfl_xor(mx, 16));
        let mut mold = 0.0f32;
        kcommon::unroll!(h in 8 => {
            if hl == h as u32 {
                mold = m[h];
            }
        });
        let mn = maxf(mold, mx);
        let alpha = exp(mold - mn);
        let mut psum = 0.0f32;
        kcommon::unroll!(j in 8 => {
            if (j as u32) < RND / 4 {
                let pv = exp(sc[j] - mn);
                psum += pv;
                pw.set((4 * j as u32 + l / 8) * 8 + hl, pv);
            }
        });
        psum += warp::shfl_xor(psum, 8);
        psum += warp::shfl_xor(psum, 16);
        kcommon::unroll!(h in 8 => {
            let a = warp::shfl_idx(alpha, h as u32);
            let s_h = warp::shfl_idx(psum, h as u32);
            let m_h = warp::shfl_idx(mn, h as u32);
            ls[h] = ls[h] * a + s_h;
            m[h] = m_h;
            kcommon::unroll!(e in 8 => {
                acc[h][e] *= a;
            });
        });
        sync_warp();
        kcommon::unroll!(cq in 4 => {
            if (cq as u32) * 4 < RND && rb + 4 * (cq as u32) < e1 {
                let mut vv = [[0.0f32; 8]; 4];
                kcommon::unroll!(c in 4 => {
                    let e = rb + 4 * cq as u32 + c as u32;
                    if e < e1 {
                        let o = ((cell_of(e) * nkv + kh) * 256 + l * 8) as usize;
                        vv[c] = bf16::unpack8(ldg_nc_v4(vc.add(o) as *const u32));
                    }
                });
                kcommon::unroll!(c in 4 => {
                    let cc = 4 * cq as u32 + c as u32;
                    let p0: [f32; 4] = pw.byte_add(cc * 32).cast::<[f32; 4]>().ld();
                    let p1: [f32; 4] = pw.byte_add(cc * 32 + 16).cast::<[f32; 4]>().ld();
                    let pr = [p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]];
                    kcommon::unroll!(h in 8 => {
                        kcommon::unroll!(e in 8 => {
                            acc[h][e] = math::fma(pr[h], vv[c][e], acc[h][e]);
                        });
                    });
                });
            }
        });
        sync_warp();
        rb += 8 * RND;
    }
    if l == 0 {
        kcommon::unroll!(h in 8 => {
            sm.set(w * 8 + h as u32, m[h]);
            sl.set(w * 8 + h as u32, ls[h]);
        });
    }
    // merge the 8 warps in two halves of 4 heads (32 KB of partial sums each)
    let t = tid_x();
    let pb = part.add((((r * nkv + kh) * zmax + z) * 8) as usize * 258);
    kcommon::unroll!(half in 2 => {
        kcommon::unroll!(hh in 4 => {
            let h = half * 4 + hh;
            kcommon::unroll!(e in 8 => {
                sacc.set((w * 4 + hh as u32) * 256 + l * 8 + e as u32, acc[h][e]);
            });
        });
        sync_threads();
        kcommon::unroll!(hh in 4 => {
            let h = (half * 4 + hh) as u32;
            let mut mm = f32::NEG_INFINITY;
            kcommon::unroll!(k in 8 => {
                mm = maxf(mm, sm.at(k as u32 * 8 + h));
            });
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            kcommon::unroll!(k in 8 => {
                let mk = sm.at(k as u32 * 8 + h);
                if mk != f32::NEG_INFINITY {
                    let f = exp(mk - mm);
                    num += sacc.at((k as u32 * 4 + hh as u32) * 256 + t) * f;
                    den += sl.at(k as u32 * 8 + h) * f;
                }
            });
            let qh = kh * 8 + h;
            if nz == 1 {
                let gv = *gate.add((r * ldg + qh * gstride + t) as usize);
                *out.add(((r * nq + qh) * 256 + t) as usize) = gate_out(num / den, gv, fl);
            } else {
                let ph = pb.add(h as usize * 258);
                *ph.add(t as usize) = num;
                if t == 0 {
                    *ph.add(256) = mm;
                    *ph.add(257) = den;
                }
            }
        });
        sync_threads();
    });
}

/// Rows split over several q4f_attn blocks: out = (sum_z acc_z f_z) / (sum_z l_z f_z) * sigmoid(gate),
/// f_z = exp(m_z - max m), z in order. grid = (rows, nq), block = 256. Same arguments as q4f_attn for the cell count.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_attn_merge(out: *mut f32, gate: *const f32, ldg: u32, gstride: u32, nq: u32,
    nkv: u32, pos0: u32, nsel: *const i32, kp: u32, chunk: u32, zmax: u32, part: *const f32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let r = bid_x();
    let qh = bid_y();
    let t = tid_x();
    let p = pos0 + r;
    let ns = if nsel.is_null() { -1 } else { *nsel.add(r as usize) };
    let n = if ns < 0 { p + 1 } else { ns as u32 * kp + (p + 1) % kp };
    let nz = n.div_ceil(chunk);
    if nz <= 1 {
        return;
    }
    let kh = qh / 8;
    let h = qh % 8;
    let pb = part.add((((r * nkv + kh) * zmax) * 8 + h) as usize * 258);
    let mut mm = f32::NEG_INFINITY;
    let mut z = 0;
    while z < nz {
        mm = maxf(mm, *pb.add(z as usize * 8 * 258 + 256));
        z += 1;
    }
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    let mut z = 0;
    while z < nz {
        let ph = pb.add(z as usize * 8 * 258);
        let mk = *ph.add(256);
        if mk != f32::NEG_INFINITY {
            let f = exp(mk - mm);
            num += *ph.add(t as usize) * f;
            den += *ph.add(257) * f;
        }
        z += 1;
    }
    let gv = *gate.add((r * ldg + qh * gstride + t) as usize);
    *out.add(((r * nq + qh) * 256 + t) as usize) = gate_out(num / den, gv, fl);
}

#[inline(always)]
unsafe fn ldg_nc_v2(p: *const u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    asm!("ld.global.nc.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) a, b = out(reg32) b, p = in(reg64) p,
        options(pure, readonly, nostack));
    [a, b]
}

/// Groups a warp in q4f_idx_score.
pub const IDX_GPW: u32 = 4;

/// QSA indexer scores, fe-q4's q4_idx_score contract and arithmetic (bit-identical for the same key values):
/// score[r][b] = scale * sum_h relu(q[r][h] . key[b]) for b < (pos0 + r + 1) / kp, -inf for the rest up to ld;
/// lane l holds dims 4l .. 4l + 3, per head ((q0 k0 + q1 k1) + q2 k2) + q3 k3 then warp::sum, heads in order.
/// q [rows][nh][128] f32 (nh <= 4), held in registers; keys [b][128] f32 (kbf = 0) or bf16 (kbf = 1).
/// grid = (rows, ceil(ld / (8 IDX_GPW))), block 256: warp w does groups (8 blockIdx.y + w) IDX_GPW + i.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_idx_score(score: *mut f32, q: *const f32, keys: *const u8, kbf: u32, nh: u32,
    pos0: u32, kp: u32, ld: u32, scale: f32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let r = bid_x();
    let l = lane();
    let b0 = (bid_y() * 8 + warp_id()) * IDX_GPW;
    if b0 >= ld {
        return;
    }
    let nv = (pos0 + r + 1) / kp;
    let mut qv = [[0.0f32; 4]; 4];
    kcommon::unroll!(h in 4 => {
        if (h as u32) < nh {
            let v = ldg_nc_v4(q.add(((r * nh + h as u32) * 128 + l * 4) as usize) as *const u32);
            qv[h] = [f32::from_bits(v[0]), f32::from_bits(v[1]), f32::from_bits(v[2]), f32::from_bits(v[3])];
        }
    });
    let mut kv = [[0.0f32; 4]; IDX_GPW as usize];
    kcommon::unroll!(i in 4 => {
        let b = b0 + i as u32;
        if b < nv {
            if kbf == 0 {
                let v = ldg_nc_v4(keys.add(((b * 128 + l * 4) * 4) as usize) as *const u32);
                kv[i] = [f32::from_bits(v[0]), f32::from_bits(v[1]), f32::from_bits(v[2]), f32::from_bits(v[3])];
            } else {
                let v = ldg_nc_v2(keys.add(((b * 128 + l * 4) * 2) as usize) as *const u32);
                kv[i] = [f32::from_bits(v[0] << 16), f32::from_bits(v[0] & 0xffff0000), f32::from_bits(v[1] << 16),
                    f32::from_bits(v[1] & 0xffff0000)];
            }
        }
    });
    kcommon::unroll!(i in 4 => {
        let b = b0 + i as u32;
        if b < ld {
            let out = score.add((r * ld + b) as usize);
            if b >= nv {
                if l == 0 {
                    *out = f32::NEG_INFINITY;
                }
            } else {
                let mut tot = 0.0f32;
                kcommon::unroll!(h in 4 => {
                    if (h as u32) < nh {
                        let qh = qv[h];
                        let k = kv[i];
                        let d = warp::sum(qh[0] * k[0] + qh[1] * k[1] + qh[2] * k[2] + qh[3] * k[3]);
                        tot += maxf(d, 0.0);
                    }
                });
                if l == 0 {
                    *out = tot * scale;
                }
            }
        }
    });
}

// ---- prompt attention on tensor cores ---------------------------------------------------------------------------
//
// q4f_attn_ptc: one block = 8 consecutive rows x one kv head, warp w = row r0 + w with its 8 q heads. The cells are
// visited in absolute windows of 32 (the union over the block's rows, in ascending order, K / V of a window staged
// once in smem through a 2-deep cp.async ring and shared by the 8 rows). Per (row, window) with any visible cell:
//   S^T [32 cells][8 heads] = K Q^T  (mma m16n8k16, K bf16 exact, q split exactly into 3 bf16 parts; per k16 step a
//                                     fresh accumulator lo, mid, hi, joined with one f32 add, k in order)
//   online softmax per head over the window (masked cells -inf, scores * scale, exp = MUFU),
//   O^T [256 dims][8 heads] = O^T alpha + V^T P^T  (P split into 3 bf16 parts the same way).
// A row's sums run over its own visible windows in absolute order only (a window without visible cells for the row
// is skipped), so its bits do not depend on the other rows of the block or on how the prompt is cut.
// Not bit-equal to q4f_attn (different summation); both are within 2e-5 rms of an f64 softmax.

const PT_KV: u32 = 32 * 512; // one 32-cell K (or V) window of one kv head: 16 KB
const PT_P: u32 = 4 * PT_KV; // 2 stages x (K, V)
const PT_BM: u32 = PT_P + 8 * 32 * 9 * 4; // P scratch: 8 warps x [32 cells][9] f32
/// Max windows (1M cells).
const PT_WORDS: u32 = 1024;
/// Dynamic smem of q4f_attn_ptc.
pub const PT_SMEM: u32 = PT_BM + PT_WORDS * 4;

#[inline(always)]
fn ptswz(cell: u32, chunk: u32) -> u32 {
    cell * 512 + ((chunk ^ (cell & 7)) << 4)
}

#[inline(always)]
fn atom_or_s(a: Shared<u32>, v: u32) {
    unsafe {
        asm!("red.shared.or.b32 [{a}], {v};", a = in(reg32) a.addr(), v = in(reg32) v, options(nostack));
    }
}

/// First set window >= w0 of the bitmap (nw windows), or u32::MAX.
#[inline(always)]
fn pt_next(bm: Shared<u32>, w0: u32, nw: u32) -> u32 {
    if w0 >= nw {
        return u32::MAX;
    }
    let mut word = w0 >> 5;
    let mut bits = bm.at(word) & (u32::MAX << (w0 & 31));
    let nwords = nw.div_ceil(32);
    while bits == 0 {
        word += 1;
        if word >= nwords {
            return u32::MAX;
        }
        bits = bm.at(word);
    }
    let w = word * 32 + bits.trailing_zeros();
    if w < nw { w } else { u32::MAX }
}

/// K and V of window w (cells 32 w ..) of kv head kh into stage st; cells > cmax are zero-filled.
#[inline(always)]
unsafe fn pt_load(sm: Shared<u8>, st: u32, kc: *const u16, vc: *const u16, nkv: u32, kh: u32, w: u32, cmax: u32,
    pt: *const u32, psh: u32) {
    let t = tid_x();
    let kb = sm.byte_add(st * 2 * PT_KV);
    kcommon::unroll!(j in 4 => {
        let i = t + 256 * j as u32;
        let cell = i >> 5;
        let ch = i & 31;
        let c = 32 * w + cell;
        let off = ptswz(cell, ch);
        let src = ((page_cell(pt, psh, c) * nkv + kh) * 256 + ch * 8) as usize;
        if c <= cmax {
            cp_async_16(kb.byte_add(off).addr(), kc.add(src) as *const u8);
            cp_async_16(kb.byte_add(PT_KV + off).addr(), vc.add(src) as *const u8);
        } else {
            cp_async_16_zfill(kb.byte_add(off).addr(), kc as *const u8, 0);
            cp_async_16_zfill(kb.byte_add(PT_KV + off).addr(), vc as *const u8, 0);
        }
    });
}

#[inline(always)]
fn split3p(a: f32, b: f32) -> [u32; 3] {
    let hi = bf16::pack2(a, b);
    let (ra, rb) = (a - bf16::lo(hi), b - bf16::hi(hi));
    let mid = bf16::pack2(ra, rb);
    let lo = bf16::pack2(ra - bf16::lo(mid), rb - bf16::hi(mid));
    [hi, mid, lo]
}

/// grid = (ceil(rows / 8), nkv), block 256, dynamic smem PT_SMEM. Arguments as q4f_attn (no split: chunk / part
/// unused); q [rows][nq][256] f32; out [rows][nq][256]; sel [rows][ldsel] ascending groups / nsel (null or < 0: dense).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_attn_ptc(out: *mut f32, q: *const f32, kc: *const u16, vc: *const u16,
    gate: *const f32, ldg: u32, gstride: u32, nq: u32, nkv: u32, pos0: u32, rows: u32, scale: f32, sel: *const u32,
    nsel: *const i32, ldsel: u32, kp: u32, pt: *const u32, psh: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let sm: Shared<u8> = kcommon::smem::dyn_base();
    let bm: Shared<u32> = sm.byte_add(PT_BM).cast();
    let r0 = bid_x() * 8;
    let kh = bid_y();
    let t = tid_x();
    let w = warp_id();
    let l = lane();
    let g = l >> 2;
    let tq = l & 3;
    let nr = if rows - r0 < 8 { rows - r0 } else { 8 };
    let cmax = pos0 + r0 + nr - 1; // last visible cell of the block
    let nw = cmax / 32 + 1;
    let mut i = t;
    while i < nw.div_ceil(32) {
        bm.set(i, 0);
        i += 256;
    }
    sync_threads();
    // this warp's row
    let r = r0 + w;
    let live = w < nr;
    let p = pos0 + r;
    let ns = if !live || sel.is_null() { -1 } else { *nsel.add(r as usize) };
    let dense = ns < 0;
    let tail0 = ((p + 1) / kp) * kp;
    let srow = sel.add(r as usize * ldsel as usize);
    if live {
        if dense {
            let mut wi = l;
            while wi <= p / 32 {
                atom_or_s(bm.add(wi >> 5), 1 << (wi & 31));
                wi += 32;
            }
        } else {
            let mut j = l;
            while j < ns as u32 {
                let wi = *srow.add(j as usize) * kp / 32;
                atom_or_s(bm.add(wi >> 5), 1 << (wi & 31));
                j += 32;
            }
            if l == 0 && tail0 <= p {
                let (a, b) = (tail0 / 32, p / 32);
                atom_or_s(bm.add(a >> 5), 1 << (a & 31));
                atom_or_s(bm.add(b >> 5), 1 << (b & 31));
            }
        }
    }
    sync_threads();
    // q^T fragments, 3 parts: head g, dims 16 ks + 2 tq (+1), + 8
    let mut qb = [[[0u32; 2]; 3]; 16];
    if live {
        let qp = q.add(((r * nq + kh * 8 + g) * 256) as usize);
        kcommon::unroll!(ks in 16 => {
            let d = 16 * ks as u32 + 2 * tq;
            let a = split3p(*qp.add(d as usize), *qp.add(d as usize + 1));
            let b = split3p(*qp.add(d as usize + 8), *qp.add(d as usize + 9));
            kcommon::unroll!(pp in 3 => {
                qb[ks][pp] = [a[pp], b[pp]];
            });
        });
    }
    let mut oacc = [[0.0f32; 4]; 16];
    let mut m = [f32::NEG_INFINITY; 2];
    let mut lsum = [0.0f32; 2];
    let mut cur = 0u32;
    let pw: Shared<f32> = sm.byte_add(PT_P + w * 32 * 9 * 4).cast();
    let mut win = pt_next(bm, 0, nw);
    let mut stage = 0u32;
    if win != u32::MAX {
        pt_load(sm, 0, kc, vc, nkv, kh, win, cmax, pt, psh);
    }
    cp_async_commit();
    while win != u32::MAX {
        let wn = pt_next(bm, win + 1, nw);
        if wn != u32::MAX {
            pt_load(sm, stage ^ 1, kc, vc, nkv, kh, wn, cmax, pt, psh);
        }
        cp_async_commit();
        cp_async_wait::<1>();
        sync_threads();
        // visible cells of this row in the window (bit c = cell 32 win + c)
        let c0 = 32 * win;
        let mut mask = 0u32;
        if live {
            if dense {
                mask = if p >= c0 + 31 { u32::MAX } else if p >= c0 { u32::MAX >> (31 - (p - c0)) } else { 0 };
            } else {
                while cur < ns as u32 {
                    let gi = *srow.add(cur as usize);
                    let cs = gi * kp;
                    if cs >= c0 + 32 {
                        break;
                    }
                    if cs >= c0 {
                        mask |= ((1u32 << kp) - 1) << (cs - c0);
                    }
                    cur += 1;
                }
                if tail0 <= p && p >= c0 && tail0 < c0 + 32 {
                    let a = if tail0 > c0 { tail0 - c0 } else { 0 };
                    let b = if p - c0 < 31 { p - c0 } else { 31 };
                    mask |= (u32::MAX >> (31 - b)) & (u32::MAX << a);
                }
            }
        }
        if mask != 0 {
            let kb = sm.byte_add(stage * 2 * PT_KV);
            let vb = kb.byte_add(PT_KV);
            // S^T: m-tile mt = cells 16 mt .. ; thread: cells 16 mt + g (+8), heads 2 tq (+1)
            let mut sv = [[0.0f32; 4]; 2];
            kcommon::unroll!(mt in 2 => {
                kcommon::unroll!(ks in 16 => {
                    let a = ldmatrix_x4(kb.byte_add(ptswz(16 * mt as u32 + (l & 15), 2 * ks as u32 + (l >> 4))).addr());
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, qb[ks][2]);
                    mma_bf16_16816(&mut tt, a, qb[ks][1]);
                    mma_bf16_16816(&mut tt, a, qb[ks][0]);
                    kcommon::unroll!(c in 4 => {
                        sv[mt][c] += tt[c];
                    });
                });
            });
            let mut wmax = [f32::NEG_INFINITY; 2];
            kcommon::unroll!(mt in 2 => {
                kcommon::unroll!(c in 4 => {
                    let cell = 16 * mt as u32 + g + 8 * (c as u32 >> 1);
                    let v = if (mask >> cell) & 1 != 0 { sv[mt][c] * scale } else { f32::NEG_INFINITY };
                    sv[mt][c] = v;
                    wmax[c & 1] = maxf(wmax[c & 1], v);
                });
            });
            kcommon::unroll!(hh in 2 => {
                kcommon::unroll!(x in [4, 8, 16] => {
                    wmax[hh] = maxf(wmax[hh], warp::shfl_xor(wmax[hh], x as u32));
                });
            });
            let mut alpha = [0.0f32; 2];
            let mut mn = [0.0f32; 2];
            kcommon::unroll!(hh in 2 => {
                mn[hh] = maxf(m[hh], wmax[hh]);
                alpha[hh] = if mn[hh] == f32::NEG_INFINITY { 1.0 } else { exp(m[hh] - mn[hh]) };
            });
            let mut ps = [0.0f32; 2];
            kcommon::unroll!(mt in 2 => {
                kcommon::unroll!(c in 4 => {
                    let cell = 16 * mt as u32 + g + 8 * (c as u32 >> 1);
                    let pv = if sv[mt][c] == f32::NEG_INFINITY { 0.0 } else { exp(sv[mt][c] - mn[c & 1]) };
                    ps[c & 1] += pv;
                    pw.set(cell * 9 + 2 * tq + (c as u32 & 1), pv);
                });
            });
            kcommon::unroll!(hh in 2 => {
                kcommon::unroll!(x in [4, 8, 16] => {
                    ps[hh] += warp::shfl_xor(ps[hh], x as u32);
                });
                lsum[hh] = lsum[hh] * alpha[hh] + ps[hh];
                m[hh] = mn[hh];
            });
            sync_warp();
            // P^T fragments: cells 16 ks2 + 2 tq (+1), + 8; head g
            let mut pb = [[[0u32; 2]; 3]; 2];
            kcommon::unroll!(ks2 in 2 => {
                let cb = 16 * ks2 as u32 + 2 * tq;
                let a = split3p(pw.at(cb * 9 + g), pw.at((cb + 1) * 9 + g));
                let b = split3p(pw.at((cb + 8) * 9 + g), pw.at((cb + 9) * 9 + g));
                kcommon::unroll!(pp in 3 => {
                    pb[ks2][pp] = [a[pp], b[pp]];
                });
            });
            sync_warp();
            kcommon::unroll!(dt in 16 => {
                kcommon::unroll!(c in 4 => {
                    oacc[dt][c] *= alpha[c & 1];
                });
                kcommon::unroll!(ks2 in 2 => {
                    let row = 16 * ks2 as u32 + (l & 7) + 8 * (l >> 4);
                    let a = ldmatrix_x4_trans(vb.byte_add(ptswz(row, 2 * dt as u32 + ((l >> 3) & 1))).addr());
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, pb[ks2][2]);
                    mma_bf16_16816(&mut tt, a, pb[ks2][1]);
                    mma_bf16_16816(&mut tt, a, pb[ks2][0]);
                    kcommon::unroll!(c in 4 => {
                        oacc[dt][c] += tt[c];
                    });
                });
            });
        }
        sync_threads();
        win = wn;
        stage ^= 1;
    }
    cp_async_wait_all();
    if live {
        // O^T thread: dims 16 dt + g (+8), heads 2 tq (+1)
        kcommon::unroll!(dt in 16 => {
            kcommon::unroll!(c in 4 => {
                let h = kh * 8 + 2 * tq + (c as u32 & 1);
                let d = 16 * dt as u32 + g + 8 * (c as u32 >> 1);
                let gv = *gate.add((r * ldg + h * gstride + d) as usize);
                *out.add(((r * nq + h) * 256 + d) as usize) = gate_out(oacc[dt][c] / lsum[c & 1], gv, fl);
            });
        });
    }
}

/// Rows a block in q4f_idx_score_rows.
pub const ISR_ROWS: u32 = 16;

/// Indexer scores for prompt rows, bit-identical to fe-q4's q4_idx_score (bf16 keys): thread = one group b, its key
/// in registers for ISR_ROWS rows (q of those rows in smem, read as broadcasts). Per (row, head) the 32 lane partials
/// ((q0 k0 + q1 k1) + q2 k2) + q3 k3 of q4_idx_score are summed in-thread in the butterfly's pairs (xor 16, 8, 4, 2,
/// 1), so every score has q4_idx_score's bits. q [rows][nh][128] f32 (nh <= 4), keys bf16 [b][128].
/// grid = (ceil(ld / 128), ceil(rows / ISR_ROWS)), block 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_idx_score_rows(score: *mut f32, q: *const f32, keys: *const u16, nh: u32,
    pos0: u32, kp: u32, ld: u32, rows: u32, scale: f32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let qs: Shared<f32> = static_shared!(q4f_isr_q, f32, ISR_ROWS * 4 * 128 * 4);
    let t = tid_x();
    let b = bid_x() * 128 + t;
    let r0 = bid_y() * ISR_ROWS;
    let nr = if rows - r0 < ISR_ROWS { rows - r0 } else { ISR_ROWS };
    let nqf = nr * nh * 128;
    let mut i = t * 4;
    while i < nqf {
        let v = ldg_nc_v4(q.add((r0 * nh * 128 + i) as usize) as *const u32);
        qs.cast::<[u32; 4]>().set(i / 4, v);
        i += 128 * 4;
    }
    sync_threads();
    if b >= ld {
        return;
    }
    let mut kw = [0u32; 64];
    let kp_ = keys.add(b as usize * 128) as *const u32;
    kcommon::unroll!(c in 16 => {
        let v = ldg_nc_v4(kp_.add(4 * c));
        kw[4 * c] = v[0];
        kw[4 * c + 1] = v[1];
        kw[4 * c + 2] = v[2];
        kw[4 * c + 3] = v[3];
    });
    let mut rr = 0;
    while rr < nr {
        let r = r0 + rr;
        let nv = (pos0 + r + 1) / kp;
        let out = score.add((r * ld + b) as usize);
        if b >= nv {
            *out = f32::NEG_INFINITY;
        } else {
            let mut tot = 0.0f32;
            let mut h = 0;
            while h < nh {
                let qrow: Shared<[f32; 4]> = qs.add((rr * nh + h) * 128).cast();
                let part = |l: usize| -> f32 {
                    let qv = qrow.at(l as u32);
                    let (w0, w1) = (kw[2 * l], kw[2 * l + 1]);
                    let k = [f32::from_bits(w0 << 16), f32::from_bits(w0 & 0xffff0000), f32::from_bits(w1 << 16),
                        f32::from_bits(w1 & 0xffff0000)];
                    qv[0] * k[0] + qv[1] * k[1] + qv[2] * k[2] + qv[3] * k[3]
                };
                let mut s1 = [0.0f32; 16];
                kcommon::unroll!(j in 16 => {
                    s1[j] = part(j) + part(j + 16);
                });
                kcommon::unroll!(j in 8 => {
                    s1[j] = s1[j] + s1[j + 8];
                });
                kcommon::unroll!(j in 4 => {
                    s1[j] = s1[j] + s1[j + 4];
                });
                kcommon::unroll!(j in 2 => {
                    s1[j] = s1[j] + s1[j + 2];
                });
                let d = s1[0] + s1[1];
                tot += maxf(d, 0.0);
                h += 1;
            }
            *out = tot * scale;
        }
        rr += 1;
    }
}

// q4f_attn_sel: gated attention for prompt or decode rows, one block per (row, kv head), over that row's own cells only
// (its selected 4-cell groups in ascending order, then the open tail; dense rows: cells 0..=p), 32 cells a tile.
// Phase A: 8 warps = 2 cell halves x 4 dim quarters, S^T partials [4][32 cells][8 heads] on bf16 tensor cores with q
// split in 3 parts; phase B: warp h = head h, lane = cell: S = ((s0 + s1) + s2) + s3, online softmax; phase C: warp w =
// dims 32 w .. 32 w + 31, O^T = O^T alpha + V^T P^T (P split in 3 parts). A row's bits depend on its own cells only, so
// decode, verify and prompt rows of any chunking agree bit for bit.

const AS_KV: u32 = 32 * 512; // 32 cells of K (or V) of one kv head: 16 KB
const AS_SP: u32 = 4 * AS_KV; // after 2 stages x (K, V)
const AS_PW: u32 = AS_SP + 4 * 32 * 9 * 4; // S partials [4][32][9] f32
const AS_AL: u32 = AS_PW + 32 * 9 * 4; // P [32][9] f32
/// Dynamic smem of q4f_attn_sel.
pub const AS_SMEM: u32 = AS_AL + 16 * 4; // alpha [8], l [8]

/// Start cell and cell count of unit u (4-cell group) of a row: selected groups, then the tail; dense: 4 u ..
#[inline(always)]
unsafe fn as_unit(u: u32, dense: bool, srow: *const u32, ns: u32, tail0: u32, p: u32) -> (u32, u32) {
    if dense {
        let c = 4 * u;
        (c, if p + 1 - c < 4 { p + 1 - c } else { 4 })
    } else if u < ns {
        (4 * *srow.add(u as usize), 4)
    } else {
        (tail0, p + 1 - tail0)
    }
}

/// grid = (rows, nkv), block 256, dynamic smem AS_SMEM. Arguments as q4f_attn_ptc (kp must be 4).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_attn_sel(out: *mut f32, q: *const f32, kc: *const u16, vc: *const u16,
    gate: *const f32, ldg: u32, gstride: u32, nq: u32, nkv: u32, pos0: u32, _rows: u32, scale: f32, sel: *const u32,
    nsel: *const i32, ldsel: u32, _kp: u32, pt: *const u32, psh: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let sm: Shared<u8> = kcommon::smem::dyn_base();
    let sp: Shared<f32> = sm.byte_add(AS_SP).cast();
    let pw: Shared<f32> = sm.byte_add(AS_PW).cast();
    let al: Shared<f32> = sm.byte_add(AS_AL).cast();
    let r = bid_x();
    let kh = bid_y();
    let t = tid_x();
    let w = warp_id();
    let l = lane();
    let g = l >> 2;
    let tq = l & 3;
    let p = pos0 + r;
    let ns = if sel.is_null() { -1 } else { *nsel.add(r as usize) };
    let dense = ns < 0;
    let ns = if dense { 0 } else { ns as u32 };
    let tail0 = ((p + 1) / 4) * 4;
    let srow = sel.add(r as usize * ldsel as usize);
    let nu = if dense { (p + 1).div_ceil(4) } else { ns + if tail0 <= p { 1 } else { 0 } };
    let nt = nu.div_ceil(8);
    // phase A role: cells 16 mt .., dims 64 kg ..
    let mt = w & 1;
    let kg = w >> 1;
    let mut qb = [[[0u32; 2]; 3]; 4];
    {
        let qp = q.add(((r * nq + kh * 8 + g) * 256) as usize);
        kcommon::unroll!(ks in 4 => {
            let d = 64 * kg + 16 * ks as u32 + 2 * tq;
            let a = split3p(*qp.add(d as usize), *qp.add(d as usize + 1));
            let b = split3p(*qp.add(d as usize + 8), *qp.add(d as usize + 9));
            kcommon::unroll!(pp in 3 => {
                qb[ks][pp] = [a[pp], b[pp]];
            });
        });
    }
    let load = |tile: u32, st: u32| unsafe {
        let kb = sm.byte_add(st * 2 * AS_KV);
        kcommon::unroll!(j in 4 => {
            let i = t + 256 * j as u32;
            let slot = i >> 5;
            let ch = i & 31;
            let u = 8 * tile + (slot >> 2);
            let off = ptswz(slot, ch);
            let mut ok = false;
            let mut c = 0u32;
            if u < nu {
                let (cs, cn) = as_unit(u, dense, srow, ns, tail0, p);
                ok = (slot & 3) < cn;
                c = cs + (slot & 3);
            }
            if ok {
                let src = ((page_cell(pt, psh, c) * nkv + kh) * 256 + ch * 8) as usize;
                cp_async_16(kb.byte_add(off).addr(), kc.add(src) as *const u8);
                cp_async_16(kb.byte_add(AS_KV + off).addr(), vc.add(src) as *const u8);
            } else {
                cp_async_16_zfill(kb.byte_add(off).addr(), kc as *const u8, 0);
                cp_async_16_zfill(kb.byte_add(AS_KV + off).addr(), vc as *const u8, 0);
            }
        });
    };
    // phase B state (warp w = head w): running max / sum
    let mut mh = f32::NEG_INFINITY;
    let mut lh = 0.0f32;
    // phase C accumulators: dims 32 w + 16 j + g (+8), heads 2 tq (+1)
    let mut oacc = [[0.0f32; 4]; 2];
    load(0, 0);
    cp_async_commit();
    let mut tile = 0u32;
    while tile < nt {
        let st = tile & 1;
        if tile + 1 < nt {
            load(tile + 1, st ^ 1);
        }
        cp_async_commit();
        cp_async_wait::<1>();
        sync_threads();
        let kb = sm.byte_add(st * 2 * AS_KV);
        let vb = kb.byte_add(AS_KV);
        // A: S^T partials
        {
            let mut sv = [0.0f32; 4];
            kcommon::unroll!(ks in 4 => {
                let a = ldmatrix_x4(kb.byte_add(ptswz(16 * mt + (l & 15), 8 * kg + 2 * ks as u32 + (l >> 4))).addr());
                let mut tt = [0.0f32; 4];
                mma_bf16_16816(&mut tt, a, qb[ks][2]);
                mma_bf16_16816(&mut tt, a, qb[ks][1]);
                mma_bf16_16816(&mut tt, a, qb[ks][0]);
                kcommon::unroll!(c in 4 => {
                    sv[c] += tt[c];
                });
            });
            kcommon::unroll!(c in 4 => {
                let cell = 16 * mt + g + 8 * (c as u32 >> 1);
                sp.set(kg * 288 + cell * 9 + 2 * tq + (c as u32 & 1), sv[c]);
            });
        }
        sync_threads();
        // B: softmax, warp w = head w, lane = cell slot
        {
            let u = 8 * tile + (l >> 2);
            let mut ok = false;
            if u < nu {
                let (_, cn) = as_unit(u, dense, srow, ns, tail0, p);
                ok = (l & 3) < cn;
            }
            let s4 = ((sp.at(l * 9 + w) + sp.at(288 + l * 9 + w)) + sp.at(576 + l * 9 + w)) + sp.at(864 + l * 9 + w);
            let sv = if ok { s4 * scale } else { f32::NEG_INFINITY };
            let mx = warp::max(sv);
            let mn = maxf(mh, mx);
            let alpha = if mn == f32::NEG_INFINITY { 1.0 } else { exp(mh - mn) };
            let pv = if sv == f32::NEG_INFINITY { 0.0 } else { exp(sv - mn) };
            let ps = warp::sum(pv);
            lh = lh * alpha + ps;
            mh = mn;
            pw.set(l * 9 + w, pv);
            if l == 0 {
                al.set(w, alpha);
            }
        }
        sync_threads();
        // C: O^T += V^T P^T
        {
            let mut pb = [[[0u32; 2]; 3]; 2];
            kcommon::unroll!(ks2 in 2 => {
                let cb = 16 * ks2 as u32 + 2 * tq;
                let a = split3p(pw.at(cb * 9 + g), pw.at((cb + 1) * 9 + g));
                let b = split3p(pw.at((cb + 8) * 9 + g), pw.at((cb + 9) * 9 + g));
                kcommon::unroll!(pp in 3 => {
                    pb[ks2][pp] = [a[pp], b[pp]];
                });
            });
            let alv = [al.at(2 * tq), al.at(2 * tq + 1)];
            kcommon::unroll!(j in 2 => {
                let dt = 2 * w + j as u32;
                kcommon::unroll!(c in 4 => {
                    oacc[j][c] *= alv[c & 1];
                });
                kcommon::unroll!(ks2 in 2 => {
                    let row = 16 * ks2 as u32 + (l & 7) + 8 * (l >> 4);
                    let a = ldmatrix_x4_trans(vb.byte_add(ptswz(row, 2 * dt + ((l >> 3) & 1))).addr());
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, pb[ks2][2]);
                    mma_bf16_16816(&mut tt, a, pb[ks2][1]);
                    mma_bf16_16816(&mut tt, a, pb[ks2][0]);
                    kcommon::unroll!(c in 4 => {
                        oacc[j][c] += tt[c];
                    });
                });
            });
        }
        sync_threads();
        tile += 1;
    }
    cp_async_wait_all();
    if l == 0 {
        al.set(8 + w, lh);
    }
    sync_threads();
    kcommon::unroll!(j in 2 => {
        let dt = 2 * w + j as u32;
        kcommon::unroll!(c in 4 => {
            let hl = 2 * tq + (c as u32 & 1);
            let h = kh * 8 + hl;
            let d = 16 * dt + g + 8 * (c as u32 >> 1);
            let gv = *gate.add((r * ldg + h * gstride + d) as usize);
            *out.add(((r * nq + h) * 256 + d) as usize) = gate_out(oacc[j][c] / al.at(8 + hl), gv, fl);
        });
    });
}

const AS1_SP: u32 = 2 * AS_KV; // after one K and one V buffer
const AS1_PW: u32 = AS1_SP + 4 * 32 * 9 * 4;
const AS1_AL: u32 = AS1_PW + 32 * 9 * 4;
/// Dynamic smem of q4f_attn_sel1 (two blocks an SM where q4f_attn_sel fits one).
pub const AS1_SMEM: u32 = AS1_AL + 16 * 4;

/// q4f_attn_sel with one K and one V buffer instead of two stages of both (same arithmetic in the same order, same
/// bits; about half the shared memory). Same grid, block and arguments; dynamic smem AS1_SMEM.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_attn_sel1(out: *mut f32, q: *const f32, kc: *const u16, vc: *const u16,
    gate: *const f32, ldg: u32, gstride: u32, nq: u32, nkv: u32, pos0: u32, _rows: u32, scale: f32, sel: *const u32,
    nsel: *const i32, ldsel: u32, _kp: u32, pt: *const u32, psh: u32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let sm: Shared<u8> = kcommon::smem::dyn_base();
    let sp: Shared<f32> = sm.byte_add(AS1_SP).cast();
    let pw: Shared<f32> = sm.byte_add(AS1_PW).cast();
    let al: Shared<f32> = sm.byte_add(AS1_AL).cast();
    let r = bid_x();
    let kh = bid_y();
    let t = tid_x();
    let w = warp_id();
    let l = lane();
    let g = l >> 2;
    let tq = l & 3;
    let p = pos0 + r;
    let ns = if sel.is_null() { -1 } else { *nsel.add(r as usize) };
    let dense = ns < 0;
    let ns = if dense { 0 } else { ns as u32 };
    let tail0 = ((p + 1) / 4) * 4;
    let srow = sel.add(r as usize * ldsel as usize);
    let nu = if dense { (p + 1).div_ceil(4) } else { ns + if tail0 <= p { 1 } else { 0 } };
    let nt = nu.div_ceil(8);
    // phase A role: cells 16 mt .., dims 64 kg ..
    let mt = w & 1;
    let kg = w >> 1;
    let mut qb = [[[0u32; 2]; 3]; 4];
    {
        let qp = q.add(((r * nq + kh * 8 + g) * 256) as usize);
        kcommon::unroll!(ks in 4 => {
            let d = 64 * kg + 16 * ks as u32 + 2 * tq;
            let a = split3p(*qp.add(d as usize), *qp.add(d as usize + 1));
            let b = split3p(*qp.add(d as usize + 8), *qp.add(d as usize + 9));
            kcommon::unroll!(pp in 3 => {
                qb[ks][pp] = [a[pp], b[pp]];
            });
        });
    }
    let load = |tile: u32, vpart: bool| unsafe {
        let kb = sm;
        kcommon::unroll!(j in 4 => {
            let i = t + 256 * j as u32;
            let slot = i >> 5;
            let ch = i & 31;
            let u = 8 * tile + (slot >> 2);
            let off = ptswz(slot, ch);
            let mut ok = false;
            let mut c = 0u32;
            if u < nu {
                let (cs, cn) = as_unit(u, dense, srow, ns, tail0, p);
                ok = (slot & 3) < cn;
                c = cs + (slot & 3);
            }
            let src = ((page_cell(pt, psh, c) * nkv + kh) * 256 + ch * 8) as usize;
            if vpart {
                if ok {
                    cp_async_16(kb.byte_add(AS_KV + off).addr(), vc.add(src) as *const u8);
                } else {
                    cp_async_16_zfill(kb.byte_add(AS_KV + off).addr(), vc as *const u8, 0);
                }
            } else if ok {
                cp_async_16(kb.byte_add(off).addr(), kc.add(src) as *const u8);
            } else {
                cp_async_16_zfill(kb.byte_add(off).addr(), kc as *const u8, 0);
            }
        });
    };
    // phase B state (warp w = head w): running max / sum
    let mut mh = f32::NEG_INFINITY;
    let mut lh = 0.0f32;
    // phase C accumulators: dims 32 w + 16 j + g (+8), heads 2 tq (+1)
    let mut oacc = [[0.0f32; 4]; 2];
    // one K and one V buffer: K(t + 1) loads during phases B / C of tile t, V(t + 1) during phases A / B of t + 1
    load(0, false);
    cp_async_commit();
    load(0, true);
    cp_async_commit();
    let mut tile = 0u32;
    while tile < nt {
        cp_async_wait::<1>();
        sync_threads();
        let kb = sm;
        let vb = kb.byte_add(AS_KV);
        // A: S^T partials
        {
            let mut sv = [0.0f32; 4];
            kcommon::unroll!(ks in 4 => {
                let a = ldmatrix_x4(kb.byte_add(ptswz(16 * mt + (l & 15), 8 * kg + 2 * ks as u32 + (l >> 4))).addr());
                let mut tt = [0.0f32; 4];
                mma_bf16_16816(&mut tt, a, qb[ks][2]);
                mma_bf16_16816(&mut tt, a, qb[ks][1]);
                mma_bf16_16816(&mut tt, a, qb[ks][0]);
                kcommon::unroll!(c in 4 => {
                    sv[c] += tt[c];
                });
            });
            kcommon::unroll!(c in 4 => {
                let cell = 16 * mt + g + 8 * (c as u32 >> 1);
                sp.set(kg * 288 + cell * 9 + 2 * tq + (c as u32 & 1), sv[c]);
            });
        }
        sync_threads();
        if tile + 1 < nt {
            load(tile + 1, false);
        }
        cp_async_commit();
        // B: softmax, warp w = head w, lane = cell slot
        {
            let u = 8 * tile + (l >> 2);
            let mut ok = false;
            if u < nu {
                let (_, cn) = as_unit(u, dense, srow, ns, tail0, p);
                ok = (l & 3) < cn;
            }
            let s4 = ((sp.at(l * 9 + w) + sp.at(288 + l * 9 + w)) + sp.at(576 + l * 9 + w)) + sp.at(864 + l * 9 + w);
            let sv = if ok { s4 * scale } else { f32::NEG_INFINITY };
            let mx = warp::max(sv);
            let mn = maxf(mh, mx);
            let alpha = if mn == f32::NEG_INFINITY { 1.0 } else { exp(mh - mn) };
            let pv = if sv == f32::NEG_INFINITY { 0.0 } else { exp(sv - mn) };
            let ps = warp::sum(pv);
            lh = lh * alpha + ps;
            mh = mn;
            pw.set(l * 9 + w, pv);
            if l == 0 {
                al.set(w, alpha);
            }
        }
        cp_async_wait::<1>();
        sync_threads();
        // C: O^T += V^T P^T
        {
            let mut pb = [[[0u32; 2]; 3]; 2];
            kcommon::unroll!(ks2 in 2 => {
                let cb = 16 * ks2 as u32 + 2 * tq;
                let a = split3p(pw.at(cb * 9 + g), pw.at((cb + 1) * 9 + g));
                let b = split3p(pw.at((cb + 8) * 9 + g), pw.at((cb + 9) * 9 + g));
                kcommon::unroll!(pp in 3 => {
                    pb[ks2][pp] = [a[pp], b[pp]];
                });
            });
            let alv = [al.at(2 * tq), al.at(2 * tq + 1)];
            kcommon::unroll!(j in 2 => {
                let dt = 2 * w + j as u32;
                kcommon::unroll!(c in 4 => {
                    oacc[j][c] *= alv[c & 1];
                });
                kcommon::unroll!(ks2 in 2 => {
                    let row = 16 * ks2 as u32 + (l & 7) + 8 * (l >> 4);
                    let a = ldmatrix_x4_trans(vb.byte_add(ptswz(row, 2 * dt + ((l >> 3) & 1))).addr());
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, pb[ks2][2]);
                    mma_bf16_16816(&mut tt, a, pb[ks2][1]);
                    mma_bf16_16816(&mut tt, a, pb[ks2][0]);
                    kcommon::unroll!(c in 4 => {
                        oacc[j][c] += tt[c];
                    });
                });
            });
        }
        sync_threads();
        if tile + 1 < nt {
            load(tile + 1, true);
        }
        cp_async_commit();
        tile += 1;
    }
    cp_async_wait_all();
    if l == 0 {
        al.set(8 + w, lh);
    }
    sync_threads();
    kcommon::unroll!(j in 2 => {
        let dt = 2 * w + j as u32;
        kcommon::unroll!(c in 4 => {
            let hl = 2 * tq + (c as u32 & 1);
            let h = kh * 8 + hl;
            let d = 16 * dt + g + 8 * (c as u32 >> 1);
            let gv = *gate.add((r * ldg + h * gstride + d) as usize);
            *out.add(((r * nq + h) * 256 + d) as usize) = gate_out(oacc[j][c] / al.at(8 + hl), gv, fl);
        });
    });
}
