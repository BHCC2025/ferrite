//! Expert storage on the NUMA nodes and the executor for decode.
//!
//! Two placements of the same experts:
//! - [`Placement::Whole`]: an expert lives on one node (its hint) and that node's cores compute it, each a
//!   quarter of the rows. Nodes work side by side on different experts.
//! - [`Placement::Striped`]: every expert's rows are cut over all nodes; every core holds, and first touched, its
//!   slice of every expert (64 gate rows, 64 up rows, 192 down rows on 8 nodes x 4 cores). All cores work on the
//!   same expert list, so every node's memory channels carry an equal share of every layer.
//!
//! One call ([`Exec::run`]) for R activation rows (int8 codes and steps, as the card hands them over) and a list
//! of picks:
//! 1. the caller's thread copies the codes and sums them per group;
//! 2. every pool thread computes gate and up for its row slices and writes `h = silu(gate) * up` into a shared
//!    buffer; the first thread of each node waits for its node and quantises that node's part of h to int8
//!    (striped: superblock n of h is exactly node n's rows; whole: all of h of the node's experts);
//! 3. after one wait (striped: all nodes; whole: the own node) every thread computes its down rows straight into
//!    the output.
//!
//! The output is one row of HID floats per (pick, row), unweighted. Its bits are those of the canonical
//! arithmetic (ARITH.md): the same for both placements, for the serial path and for any other rows in the call.
use crate::kern::{Act, ActRows, ExpertParts, MatRows, Outs, Serial, gemv_dyn, gemv_dyn_p, silu_mul};
use crate::mem::{ABuf, Arena};
use crate::pool::{Pad, Pool, Topo};
use crate::{Fmt, HID, INTER, RMAX};
use anyhow::{Result, bail};
use std::cell::UnsafeCell;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

/// [`Store::load_with`] locks every thread's arena in memory as it fills (mlock in steps of 64 MB, 2 MB aligned, so huge
/// pages are never split and no stripe of the store can be swapped out when the load's end runs into memory pressure).
static MLOCK: AtomicBool = AtomicBool::new(false);
static LOCKED: AtomicUsize = AtomicUsize::new(0);
static LOCK_ERR: AtomicI32 = AtomicI32::new(0);
/// Turns the locking of [`Store::load_with`] on or off (off by default).
pub fn set_mlock(on: bool) {
    MLOCK.store(on, SeqCst);
}
/// Bytes locked by the loads so far, and the first mlock errno (0: none).
pub fn mlock_stats() -> (usize, i32) {
    (LOCKED.load(SeqCst), LOCK_ERR.load(SeqCst))
}
/// Locks [a, b) (2 MB aligned) of an arena; on failure remembers the errno and returns false.
fn lock_range(a: usize, b: usize) -> bool {
    if b <= a {
        return true;
    }
    let r = unsafe { libc::mlock(a as *const libc::c_void, b - a) };
    if r != 0 {
        let _ = LOCK_ERR.compare_exchange(0, std::io::Error::last_os_error().raw_os_error().unwrap_or(-1), SeqCst, SeqCst);
        return false;
    }
    LOCKED.fetch_add(b - a, SeqCst);
    true
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Placement {
    Whole,
    Striped,
}

/// Where to read one expert from: an expert blob at `offset` of `files[file]`.
#[derive(Clone, Copy, Debug)]
pub struct Src {
    pub file: usize,
    pub offset: u64,
    /// Format of the blob in the file.
    pub src: Fmt,
    /// Format to hold it in. Same as `src`, or 2 bits from a 3-bit blob of the same group size (the low two bit
    /// planes of a t3 expert are a valid t2 expert; used for tests of formats a model folder does not contain).
    pub fmt: Fmt,
    /// Node for [`Placement::Whole`].
    pub node: usize,
}

/// FE_TQ_MIRROR=M (glm53-tail, load time): down rows at the end of each socket-0 thread's slice copied to its socket-1
/// partner (multiple of 8, at most a slice); 0 when unset or the placement / node count does not allow it. A loader that
/// counts fetches a blob takes (fe-glm load_ram) adds `threads` per blob when this is > 0 (two per partner).
pub fn mirror_rows(placement: Placement, nodes: usize, nt: usize) -> usize {
    let m = std::env::var("FE_TQ_MIRROR").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    if placement == Placement::Striped && nodes % 2 == 0 && nt > 0 && m > 0 { m.next_multiple_of(8).min(HID / nt) } else { 0 }
}

/// One thread's rows of one expert.
#[derive(Clone, Copy)]
pub struct Slice {
    q: [*const u8; 3],
    meta: [*const u8; 3],
    /// First gate / up row and row count, first down row and row count.
    pub gu_r0: usize,
    pub gu_rows: usize,
    pub d_r0: usize,
    pub d_rows: usize,
    /// FE_TQ_MIRROR (glm53-tail): a copy of this slice's last `Store::mirror` down rows (codes, meta) in the memory of
    /// the partner thread on the other socket (thread t + threads / 2), or null.
    mq: *const u8,
    mm: *const u8,
}

pub struct Expert {
    pub fmt: Fmt,
    pub node: usize,
    slices: Vec<Slice>,
}

/// Experts held in node-local memory in one placement.
pub struct Store {
    pub placement: Placement,
    pub topo: Topo,
    pub experts: Vec<Expert>,
    arenas: Vec<Arena>,
    /// Weight + scale bytes held.
    pub bytes: usize,
    /// FE_TQ_MIRROR at load: down rows at the end of every socket-0 thread's slice that its socket-1 partner also holds
    /// (0: none). The copies are bytes of the same rows: whichever of the two computes a pick's tail, same bits.
    pub mirror: usize,
}

unsafe impl Send for Store {}
unsafe impl Sync for Store {}

struct Piece {
    expert: usize,
    part: usize,
    off: [usize; 6],
}

impl Store {
    /// Reads the experts into memory. Every pool thread reads its own slices, so their pages land on its node.
    pub fn load(pool: &mut Pool, topo: &Topo, placement: Placement, files: &[File], srcs: &[Src], huge: bool) -> Result<Store> {
        Self::load_with(pool, topo, placement, srcs, huge, &|e: usize, off: usize, dst: &mut [u8]| {
            let pos = srcs[e].offset + off as u64;
            files[srcs[e].file].read_exact_at(dst, pos).map_err(|x| format!("reading expert {e} at {pos}: {x}"))
        })
    }

    /// [`Store::load`] with the bytes supplied by `fetch(expert, offset in its blob, destination)` (called from the
    /// pool threads, every thread going through the experts in rising order; `file` and `offset` of `srcs` are not
    /// used). For a loader that reads the files itself, e.g. one sequential reader ahead of the pool.
    pub fn load_with(pool: &mut Pool, topo: &Topo, placement: Placement, srcs: &[Src], huge: bool,
        fetch: &(dyn Fn(usize, usize, &mut [u8]) -> std::result::Result<(), String> + Sync)) -> Result<Store> {
        let (nodes, tpn) = (topo.nodes(), topo.tpn());
        let nt = nodes * tpn;
        if pool.threads() != nt {
            bail!("the pool has {} threads, the topology {nt}", pool.threads());
        }
        let hsb = INTER / 256;
        if placement == Placement::Striped && (hsb % nodes != 0) {
            bail!("striped placement needs a node count that divides {hsb} (have {nodes})");
        }
        let np = if placement == Placement::Whole { tpn } else { nt };
        // row ranges of part p
        let ranges = |p: usize| -> (usize, usize, usize, usize) {
            let (g0, g1) = if placement == Placement::Whole {
                (p * INTER / np, (p + 1) * INTER / np)
            } else {
                let (n, j) = (p / tpn, p % tpn);
                let per = INTER / nodes;
                (n * per + j * per / tpn, n * per + (j + 1) * per / tpn)
            };
            (g0, g1 - g0, p * HID / np, (p + 1) * HID / np - p * HID / np)
        };
        let mut plan: Vec<Vec<Piece>> = (0..nt).map(|_| Vec::new()).collect();
        let mut size = vec![0usize; nt];
        for (e, s) in srcs.iter().enumerate() {
            if s.fmt != s.src && !(s.src.bits == 3 && s.fmt.bits == 2 && s.src.group == s.fmt.group) {
                bail!("cannot hold a {} blob as {}", s.src.tag(), s.fmt.tag());
            }
            if s.node >= nodes {
                bail!("expert {e}: node {} of {nodes}", s.node);
            }
            for p in 0..np {
                let t = if placement == Placement::Whole { s.node * tpn + p } else { p };
                let (_, gr, _, dr) = ranges(p);
                let mut off = [0usize; 6];
                for (i, o) in off.iter_mut().enumerate() {
                    let (rows, nsb) = if i < 4 { (gr, HID / 256) } else { (dr, INTER / 256) };
                    let per = if i % 2 == 0 { s.fmt.q_sb() } else { s.fmt.meta_sb() };
                    *o = size[t];
                    size[t] += (rows * nsb * per).next_multiple_of(64) + 64;
                }
                plan[t].push(Piece { expert: e, part: p, off });
            }
        }
        // FE_TQ_MIRROR=M (striped, an even node count): the last M down rows of each socket-0 thread's slice of every expert
        // also go to its partner (thread t + nt / 2, same position on the other socket), first-touched there
        let mirror = mirror_rows(placement, nodes, nt);
        let half = nt / 2;
        // per partner thread: (expert, owner thread, offset of the codes, offset of the meta)
        let mut mplan: Vec<Vec<(usize, usize, usize, usize)>> = (0..nt).map(|_| Vec::new()).collect();
        if mirror > 0 {
            for (e, s) in srcs.iter().enumerate() {
                for o in 0..half {
                    let m = o + half;
                    let nsb = INTER / 256;
                    let oq = size[m];
                    size[m] += (mirror * nsb * s.fmt.q_sb()).next_multiple_of(64) + 64;
                    let om = size[m];
                    size[m] += (mirror * nsb * s.fmt.meta_sb()).next_multiple_of(64) + 64;
                    mplan[m].push((e, o, oq, om));
                }
            }
        }
        let arenas: Vec<Arena> = size.iter().map(|&n| Arena::new(n, huge)).collect();
        let err: Mutex<Option<String>> = Mutex::new(None);
        let lock = MLOCK.load(SeqCst);
        pool.run(&|t: usize| {
            let base = arenas[t].ptr();
            let mut tmp: Vec<u8> = Vec::new();
            // locked up to here (2 MB aligned); the filled part grows with the pieces
            let (mut upto, mut locking) = (base as usize, lock);
            // FE_TQ_MIRROR copies this thread holds, taken with its own piece of the same expert (the blobs come in order)
            let mut mcur = 0usize;
            for pc in &plan[t] {
                let s = &srcs[pc.expert];
                let lay = crate::model::blob_layout(s.src);
                let (g0, gr, d0, dr) = ranges(pc.part);
                for i in 0..6 {
                    let (r0, rows, nsb) = if i < 4 { (g0, gr, HID / 256) } else { (d0, dr, INTER / 256) };
                    let is_q = i % 2 == 0;
                    let per_src = if is_q { s.src.q_sb() } else { s.src.meta_sb() };
                    let per = if is_q { s.fmt.q_sb() } else { s.fmt.meta_sb() };
                    let part_off = if is_q { lay[i / 2].0 } else { lay[i / 2].1 };
                    let pos = part_off + r0 * nsb * per_src;
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(pc.off[i]), rows * nsb * per) };
                    let res = if per == per_src {
                        fetch(pc.expert, pos, dst)
                    } else {
                        tmp.resize(rows * nsb * per_src, 0);
                        let r = fetch(pc.expert, pos, &mut tmp);
                        for (d, c) in dst.chunks_exact_mut(per).zip(tmp.chunks_exact(per_src)) {
                            d.copy_from_slice(&c[..per]);
                        }
                        r
                    };
                    if let Err(e) = res {
                        *err.lock().unwrap() = Some(e);
                        return;
                    }
                }
                while mcur < mplan[t].len() && mplan[t][mcur].0 == pc.expert {
                    let (e, o, oq, om) = mplan[t][mcur];
                    mcur += 1;
                    let s = &srcs[e];
                    let lay = crate::model::blob_layout(s.src);
                    let (_, _, d0, dr) = ranges(o);
                    let nsb = INTER / 256;
                    let r0 = d0 + dr - mirror;
                    for (is_q, off) in [(true, oq), (false, om)] {
                        let per_src = if is_q { s.src.q_sb() } else { s.src.meta_sb() };
                        let per = if is_q { s.fmt.q_sb() } else { s.fmt.meta_sb() };
                        let part_off = if is_q { lay[2].0 } else { lay[2].1 };
                        let pos = part_off + r0 * nsb * per_src;
                        let dst = unsafe { std::slice::from_raw_parts_mut(base.add(off), mirror * nsb * per) };
                        let res = if per == per_src {
                            fetch(e, pos, dst)
                        } else {
                            tmp.resize(mirror * nsb * per_src, 0);
                            let r = fetch(e, pos, &mut tmp);
                            for (d, c) in dst.chunks_exact_mut(per).zip(tmp.chunks_exact(per_src)) {
                                d.copy_from_slice(&c[..per]);
                            }
                            r
                        };
                        if let Err(x) = res {
                            *err.lock().unwrap() = Some(x);
                            return;
                        }
                    }
                }
                if locking {
                    let filled = (base as usize + pc.off[5]) & !((2usize << 20) - 1);
                    if filled >= upto + (64 << 20) {
                        locking = lock_range(upto, filled);
                        upto = filled;
                    }
                }
            }
            if locking {
                lock_range(upto, base as usize + arenas[t].len());
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            bail!("{e}");
        }
        let mut experts: Vec<Expert> = srcs.iter().map(|s| Expert { fmt: s.fmt, node: s.node, slices: Vec::with_capacity(np) }).collect();
        // parts were planned in rising order per expert, so pushing in thread order keeps slices[p] = part p
        let mut by_part: Vec<Vec<Option<Slice>>> = srcs.iter().map(|_| vec![None; np]).collect();
        for (t, pieces) in plan.iter().enumerate() {
            let base = arenas[t].ptr() as *const u8;
            for pc in pieces {
                let (g0, gr, d0, dr) = ranges(pc.part);
                let p = |i: usize| unsafe { base.add(pc.off[i]) };
                by_part[pc.expert][pc.part] = Some(Slice { q: [p(0), p(2), p(4)], meta: [p(1), p(3), p(5)], gu_r0: g0, gu_rows: gr, d_r0: d0, d_rows: dr,
                    mq: std::ptr::null(), mm: std::ptr::null() });
            }
        }
        for (t, mp) in mplan.iter().enumerate() {
            let base = arenas[t].ptr() as *const u8;
            for &(e, o, oq, om) in mp {
                if let Some(sl) = by_part[e][o].as_mut() {
                    sl.mq = unsafe { base.add(oq) };
                    sl.mm = unsafe { base.add(om) };
                }
            }
        }
        for (e, parts) in by_part.into_iter().enumerate() {
            experts[e].slices = parts.into_iter().map(|s| s.unwrap()).collect();
        }
        let bytes = srcs.iter().map(|s| s.fmt.expert_bytes()).sum();
        Ok(Store { placement, topo: topo.clone(), experts, arenas, bytes, mirror })
    }

    /// Thread t's slice of an expert, if it holds one.
    #[inline]
    fn slice<'a>(&self, e: &'a Expert, t: usize) -> Option<&'a Slice> {
        match self.placement {
            Placement::Striped => Some(&e.slices[t]),
            Placement::Whole => {
                let tpn = self.topo.tpn();
                (e.node == t / tpn).then(|| &e.slices[t % tpn])
            }
        }
    }

    /// Samples up to `per_arena` pages of every thread's memory: (pages looked at, pages not on that thread's node).
    pub fn check_nodes(&self, per_arena: usize) -> (usize, usize) {
        let tpn = self.topo.tpn();
        let (mut n, mut bad) = (0, 0);
        for (t, a) in self.arenas.iter().enumerate() {
            let want = self.topo.ids[t / tpn] as i32;
            let step = (a.len() / per_arena.max(1)).max(4096) & !4095;
            let mut off = 0;
            while off < a.len() {
                let got = a.node_of(off);
                if got >= 0 {
                    n += 1;
                    bad += (got != want) as usize;
                }
                off += step;
            }
        }
        (n, bad)
    }

    /// One whole expert on the calling thread (reads every slice in row order). `y` is `[r][HID]`.
    pub unsafe fn run_serial(&self, e: usize, ax: &ActRows, r: usize, sc: &mut Serial, y: *mut f32) {
        let ex = &self.experts[e];
        for sl in &ex.slices {
            for (m, o) in [(0, sc.g.ptr()), (1, sc.u.ptr())] {
                gemv_dyn(ex.fmt, r, &MatRows { q: sl.q[m], meta: sl.meta[m], rows: sl.gu_rows, nsb: HID / 256 }, ax, o.add(sl.gu_r0), INTER);
            }
        }
        silu_mul(sc.g.ptr(), sc.u.ptr(), sc.h.ptr(), r * INTER);
        for k in 0..r {
            for s in 0..INTER / 256 {
                sc.ah.quant_block(k, s, sc.h.ptr().add(k * INTER + s * 256));
            }
        }
        let ah = sc.ah.rows(((1u16 << r) - 1) as u8);
        for sl in &ex.slices {
            gemv_dyn(ex.fmt, r, &MatRows { q: sl.q[2], meta: sl.meta[2], rows: sl.d_rows, nsb: INTER / 256 }, &ah, y.add(sl.d_r0), HID);
        }
    }

    /// Plain AVX2 read of every byte of an expert on the calling thread (the memory ceiling for [`Store::run_serial`]).
    #[target_feature(enable = "avx2")]
    pub unsafe fn read_serial(&self, e: usize) -> u64 {
        use std::arch::x86_64::*;
        let ex = &self.experts[e];
        let mut acc = _mm256_setzero_si256();
        for sl in &ex.slices {
            for m in 0..3 {
                let (rows, nsb) = if m < 2 { (sl.gu_rows, HID / 256) } else { (sl.d_rows, INTER / 256) };
                for (p, n) in [(sl.q[m], rows * nsb * ex.fmt.q_sb()), (sl.meta[m], rows * nsb * ex.fmt.meta_sb())] {
                    let mut o = 0;
                    while o + 32 <= n {
                        acc = _mm256_xor_si256(acc, _mm256_loadu_si256(p.add(o) as *const __m256i));
                        o += 32;
                    }
                }
            }
        }
        _mm256_extract_epi64::<0>(acc) as u64
    }

    /// Thread `t`'s slice of expert `e` as it lies in memory: the starts of gate q, gate meta, up q, up meta, down q
    /// and down meta (rising addresses in one mapping) and the bytes from the first to the end of the last. The
    /// slices of consecutive experts follow each other in a thread's mapping, 64 spare bytes after every part.
    pub fn piece(&self, e: usize, t: usize) -> Option<([*const u8; 6], usize)> {
        let ex = &self.experts[e];
        let sl = self.slice(ex, t)?;
        let end = sl.meta[2] as usize + sl.d_rows * (INTER / 256) * ex.fmt.meta_sb();
        Some(([sl.q[0], sl.meta[0], sl.q[1], sl.meta[1], sl.q[2], sl.meta[2]], end - sl.q[0] as usize))
    }

    /// Thread `t`'s rows of expert `e`: first gate / up row, gate / up rows, first down row, down rows.
    pub fn slice_rows(&self, e: usize, t: usize) -> Option<(usize, usize, usize, usize)> {
        let sl = self.slice(&self.experts[e], t)?;
        Some((sl.gu_r0, sl.gu_rows, sl.d_r0, sl.d_rows))
    }

    /// Thread `t`'s mapping: start and length.
    pub fn arena(&self, t: usize) -> (*mut u8, usize) {
        (self.arenas[t].ptr(), self.arenas[t].len())
    }

    /// The expert's parts as one contiguous view, when it is stored as a single slice (a one-thread store).
    pub fn parts(&self, e: usize) -> Option<ExpertParts> {
        let ex = &self.experts[e];
        (ex.slices.len() == 1).then(|| ExpertParts { fmt: ex.fmt, q: ex.slices[0].q, meta: ex.slices[0].meta })
    }
}

/// One routed expert of a call: its index in the store and the activation rows that picked it (bit r = row r).
#[derive(Clone, Copy, Debug)]
pub struct Pick {
    pub expert: u32,
    pub rows: u8,
}

/// Rows of output a pick list produces: one per (pick, row), picks in list order, a pick's rows in rising order.
pub fn out_rows(picks: &[Pick]) -> usize {
    picks.iter().map(|p| p.rows.count_ones() as usize).sum()
}

/// Sums over calls since the executor was made (ns), for per-pass accounting in the engine: take two copies and
/// subtract. `*_max` = the latest thread of each call, `*_mean` = the mean over threads.
#[derive(Clone, Copy, Debug)]
pub struct CallAcc {
    pub calls: u64,
    pub bytes: u64,
    /// Caller-visible call time.
    pub total: u64,
    /// Hand-over to the last thread's start (dynamic executor: after the node copy of x).
    pub start_max: u64,
    pub start_mean: u64,
    /// Gate / up / silu done.
    pub gu_max: u64,
    pub gu_mean: u64,
    /// Down done (every thread's last work).
    pub end_max: u64,
    pub end_mean: u64,
    /// Busy (gate / up + down, without the waits).
    pub busy_mean: u64,
    /// Latest node's last thread minus earliest node's last thread (node tail).
    pub node_spread: u64,
    /// Per node (pool order): its last thread's end, summed over calls.
    pub node_end: [u64; 16],
    /// Per pool thread: busy time and end mark, summed over calls.
    pub thr_busy: [u64; 64],
    pub thr_end: [u64; 64],
    /// Per pool thread: its gate / up done mark (no cross-node wait before it: the node's own speed), summed over calls.
    pub thr_gu: [u64; 64],
}

// by hand: std's Default for arrays stops at 32 elements (thr_busy / thr_end have 64)
impl Default for CallAcc {
    fn default() -> Self {
        CallAcc { calls: 0, bytes: 0, total: 0, start_max: 0, start_mean: 0, gu_max: 0, gu_mean: 0, end_max: 0, end_mean: 0, busy_mean: 0,
            node_spread: 0, node_end: [0; 16], thr_busy: [0; 64], thr_end: [0; 64], thr_gu: [0; 64] }
    }
}

impl CallAcc {
    pub fn minus(&self, o: &CallAcc) -> CallAcc {
        CallAcc {
            calls: self.calls - o.calls,
            bytes: self.bytes - o.bytes,
            total: self.total - o.total,
            start_max: self.start_max - o.start_max,
            start_mean: self.start_mean - o.start_mean,
            gu_max: self.gu_max - o.gu_max,
            gu_mean: self.gu_mean - o.gu_mean,
            end_max: self.end_max - o.end_max,
            end_mean: self.end_mean - o.end_mean,
            busy_mean: self.busy_mean - o.busy_mean,
            node_spread: self.node_spread - o.node_spread,
            node_end: std::array::from_fn(|k| self.node_end[k] - o.node_end[k]),
            thr_busy: std::array::from_fn(|k| self.thr_busy[k] - o.thr_busy[k]),
            thr_end: std::array::from_fn(|k| self.thr_end[k] - o.thr_end[k]),
            thr_gu: std::array::from_fn(|k| self.thr_gu[k] - o.thr_gu[k]),
        }
    }

    /// One line, ms per `per` units (passes or tokens).
    pub fn line(&self, per: f64) -> String {
        let m = |v: u64| v as f64 / 1e6 / per.max(1e-9);
        format!(
            "fe-tq {} calls: {:.2} ms (= {:.0} GB/s); last thread started {:.2} (mean {:.2}), gate/up done {:.2} (mean {:.2}), down done {:.2} (mean {:.2}); threads busy {:.2} ms each = {:.0} GB/s while busy; node tail {:.2}",
            self.calls, m(self.total), self.bytes as f64 / self.total.max(1) as f64, m(self.start_max), m(self.start_mean), m(self.gu_max), m(self.gu_mean),
            m(self.end_max), m(self.end_mean), m(self.busy_mean), self.bytes as f64 / self.busy_mean.max(1) as f64, m(self.node_spread)
        ) + &format!("; node done (mean a pass): {}", self.node_end.iter().take_while(|&&v| v > 0).map(|&v| format!("{:.2}", m(v))).collect::<Vec<_>>().join(" "))
            + &{
                // the three threads that end last on average and the three busiest, with end / busy; per node the mean
                // busy time of its threads (equal work per node: a higher busy time = slower threads, not more work)
                let n = self.thr_end.iter().take_while(|&&v| v > 0).count();
                let nodes = self.node_end.iter().take_while(|&&v| v > 0).count().max(1);
                let tpn = (n / nodes).max(1);
                let mut ix: Vec<usize> = (0..n).collect();
                ix.sort_by(|a, b| self.thr_end[*b].cmp(&self.thr_end[*a]));
                let mut ib: Vec<usize> = (0..n).collect();
                ib.sort_by(|a, b| self.thr_busy[*b].cmp(&self.thr_busy[*a]));
                let mb = self.thr_busy[..n].iter().sum::<u64>() as f64 / n.max(1) as f64;
                let tl = |v: &[usize]| v.iter().take(3).map(|&t| format!("t{t} {:.2} / {:.2}", m(self.thr_end[t]), m(self.thr_busy[t]))).collect::<Vec<_>>().join(", ");
                let nb = (0..n / tpn).map(|k| format!("{:.2}", m(self.thr_busy[k * tpn..(k + 1) * tpn].iter().sum::<u64>() / tpn as u64))).collect::<Vec<_>>().join(" ");
                let ng = (0..n / tpn).map(|k| format!("{:.2}", m(self.thr_gu[k * tpn..(k + 1) * tpn].iter().sum::<u64>() / tpn as u64))).collect::<Vec<_>>().join(" ");
                format!("; latest threads (end / busy, ms a pass): {}; busiest threads: {}; mean busy {:.2}; node busy (mean a pass): {nb}; node gate/up done (mean a pass): {ng}", tl(&ix), tl(&ib), m(mb as u64))
            }
    }
}

/// Times of the last call in nanoseconds from the hand-over to the pool (the latest thread for each step).
#[derive(Clone, Copy, Default, Debug)]
pub struct Trace {
    /// Taking over x (copy, group sums) on the caller's thread, before the hand-over.
    pub quant_x: u64,
    /// The last thread has started.
    pub wake: u64,
    /// The last thread has finished gate, up and silu.
    pub gate_up: u64,
    /// The last thread is past the wait for the quantised h.
    pub h_ready: u64,
    /// The last thread has finished its down rows.
    pub down: u64,
    /// The pool has handed the call back.
    pub end: u64,
    /// The whole call as the caller sees it, with quant_x.
    pub total: u64,
}

struct Slot {
    h: ABuf<f32>,
    ah: Act,
}

struct Tls {
    g: ABuf<f32>,
    u: ABuf<f32>,
}

pub struct Exec {
    pool: Pool,
    pub store: Store,
    ax: Act,
    slots: Vec<Slot>,
    tls: Vec<Pad<Tls>>,
    orow: Vec<usize>,
    a_done: Vec<Pad<AtomicU32>>,
    node_q: Vec<Pad<AtomicU32>>,
    q_nodes: Pad<AtomicU32>,
    stamps: Vec<Pad<UnsafeCell<[u64; 4]>>>,
    job: u32,
    pub last: Trace,
    /// The hand-over time of the last call (now_ns), the zero of [`Exec::marks`].
    hand: u64,
    /// Sums over all calls (see [`CallAcc`]).
    pub acc: CallAcc,
    /// Striped store: run calls with [`work_dyn`] (default) instead of [`work`]. FE_TQ_EXEC=0 at start-up clears it.
    pub dyn_exec: bool,
    /// Measurement only (FE_TQ_EXEC=2): every thread reads its slices of the call's experts front to back, no
    /// compute, no waits inside the call (the floor for one job a layer with this store).
    pub flat_read: bool,
    dy: Dyn,
    /// [`Exec::run_chain`]'s two call buffers (made on its first use).
    chain: Option<Box<Chain>>,
    /// glm53-tail FE_TQ_SMT: the store's threads (pool threads 0 .. nst own the slices) and, for every pool thread past them
    /// (SMT siblings added by [`Exec::add_smt_helpers`]), its node. Helpers own no slices: they take units of their node's
    /// lists (node-local memory) when `smt` is on, and return at once when it is off.
    nst: usize,
    hnode: Vec<usize>,
    pub smt: bool,
}

/// One call of a chain ([`Exec::run_chain`]): the card's activation records in the mailbox (as [`Exec::run_rec`]: row k's
/// HID int8 codes at `rec + k * ld`, its HID / 256 f32 steps right after them), the picks, the output rows (HID floats,
/// out_rows order) and their destination rows in `out`, or None for out_rows order. `rec` and `out` must stay valid and
/// unchanged by anyone else until the call is reported done.
pub struct ChainCall {
    pub rec: *const u8,
    pub ld: usize,
    pub r: usize,
    pub picks: Vec<Pick>,
    pub out: *mut f32,
    pub dest: Option<Vec<u32>>,
}

/// What the caller's side of a chain has next.
pub enum ChainPoll {
    Ready(ChainCall),
    NotYet,
    End,
}

/// The caller's side of a chain, called on the caller's thread while the pool works.
pub trait ChainSrc {
    /// The next call in order once its inputs are in (polled; must not block).
    fn poll(&mut self) -> ChainPoll;
    /// Call `i` (counting the Ready answers) is complete: every row written; `bytes` = its experts' bytes.
    fn done(&mut self, i: usize, bytes: u64, experts: usize);
}

/// Time of a chain ([`Exec::run_chain`]), ns: with at least one call in the pool, and waiting with none.
#[derive(Clone, Copy, Default, Debug)]
pub struct ChainTime {
    pub busy: u64,
    pub idle: u64,
    pub calls: u64,
}

struct Seg {
    dy: Dyn,
    picks: Vec<Pick>,
    orow: Vec<usize>,
    dest: Vec<u32>,
    has_dest: bool,
    rec: *const u8,
    ld: usize,
    r: usize,
    out: *mut f32,
    job: u32,
    t_pub: u64,
    bytes: u64,
    stamps: Vec<Pad<UnsafeCell<[u64; 4]>>>,
    done: Pad<AtomicU32>,
}

struct Chain {
    segs: [UnsafeCell<Seg>; 2],
    /// Calls published so far; the pool threads take call s once pubd > s.
    pubd: Pad<AtomicU32>,
    end: Pad<AtomicBool>,
}
// the protocol of run_chain: a buffer is written by the caller only while no pool thread reads it
unsafe impl Sync for Chain {}

fn new_dyn(store: &Store) -> Dyn {
    let nt = store.topo.threads();
    Dyn {
        nax: (0..store.topo.nodes()).map(|_| Pad(Act::new(HID))).collect(),
        prep: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
        gq: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
        dq: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
        bdone: Vec::new(),
        ready: Vec::new(),
        ug: unit_rows().0,
        ud: unit_rows().1,
        xsteal: false,
        pf_h: true,
        xpf: std::env::var("FE_TQ_XPF").as_deref() == Ok("1"),
        msteal: std::env::var("FE_TQ_MSTEAL").as_deref() != Ok("0"),
        tq: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
        pm: (0..nt).map(|_| Pad(UnsafeCell::new([0; 2]))).collect(),
    }
}

impl Seg {
    fn new(store: &Store) -> Seg {
        let nt = store.topo.threads();
        Seg { dy: new_dyn(store), picks: Vec::new(), orow: Vec::new(), dest: Vec::new(), has_dest: false, rec: std::ptr::null(), ld: 0, r: 1,
            out: std::ptr::null_mut(), job: 0, t_pub: 0, bytes: 0, stamps: (0..nt).map(|_| Pad(UnsafeCell::new([0; 4]))).collect(),
            done: Pad(AtomicU32::new(0)) }
    }
}

/// Picks a chain buffer holds (rows * 8 router picks at most).
const SEG_PICKS: usize = RMAX * 8;

/// Rows of a gate / up unit and of a down unit of [`work_dyn`] (multiples of 8: the fast kernel's block).
/// FE_TQ_UG / FE_TQ_UD change them at start-up (measurement).
fn unit_rows() -> (usize, usize) {
    let g = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v > 0 && v % 8 == 0).unwrap_or(d);
    (g("FE_TQ_UG", 16), g("FE_TQ_UD", 48))
}

/// Shared state of [`work_dyn`].
struct Dyn {
    /// Per node, its copy of the call's activation rows (filled by the node's threads, a quarter of the superblocks each).
    nax: Vec<Pad<Act>>,
    /// Per thread: the job id once its part of the node's copy is written and its counters are reset.
    prep: Vec<Pad<AtomicU32>>,
    /// Per thread: next unit of its gate / up list and of its down list (taken by fetch_add, by it and by its node's
    /// other threads once theirs are done).
    gq: Vec<Pad<AtomicU32>>,
    dq: Vec<Pad<AtomicU32>>,
    /// [pick * nodes + node]: gate / up units of the node finished for that pick.
    bdone: Vec<Pad<AtomicU32>>,
    /// [pick][node]: the job id once the node's superblock(s) of the pick's h are quantised.
    ready: Vec<Pad<[AtomicU32; 16]>>,
    /// Rows of a gate / up unit and of a down unit.
    ug: usize,
    ud: usize,
    /// FE_TQ_XSTEAL=1: steal units of other nodes at the end of a call (see work_dyn).
    pub xsteal: bool,
    /// Prefetch the next pick's h at the start of a down unit (FE_TQ_PFH=0 turns it off).
    pf_h: bool,
    /// FE_TQ_MSTEAL (default 1 when the store has mirrors; glm-tf msteal0|1): the tails of socket-0 slices (Store::mirror
    /// rows a pick) go through `tq` and are taken by their owner or by its socket-1 partner from the partner's copy.
    msteal: bool,
    /// Per thread: next pick whose tail is taken (owner and partner claim from it).
    tq: Vec<Pad<AtomicU32>>,
    /// FE_TQ_XPF=1 (glm53-tail): before its part of the node copy, a thread prefetches all its activation lines (records in
    /// the mailbox: remote for the far socket's nodes), so the copy waits for one round of misses, not one a line.
    xpf: bool,
    /// Per thread, ns: woken (job start), own part of the node copy done (for timing tools, [`Exec::prep_marks`]).
    pm: Vec<Pad<UnsafeCell<[u64; 2]>>>,
}
unsafe impl Sync for Dyn {}

pub fn now_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[inline]
fn wait(cond: impl Fn() -> bool) {
    while !cond() {
        std::hint::spin_loop();
    }
}

struct Ctx<'a> {
    dy: &'a Dyn,
    /// The caller's activation codes and steps: row k at `xq + k * xs` (bytes) and `dx + k * ds` (floats).
    xq: *const i8,
    xs: usize,
    dx: *const f32,
    ds: usize,
    r: usize,
    /// Destination row in `out` of each output row (out_rows order), or None: out_rows order.
    dest: Option<&'a [u32]>,
    store: &'a Store,
    ax: &'a Act,
    slots: &'a [Slot],
    tls: &'a [Pad<Tls>],
    a_done: &'a [Pad<AtomicU32>],
    node_q: &'a [Pad<AtomicU32>],
    q_nodes: &'a AtomicU32,
    stamps: &'a [Pad<UnsafeCell<[u64; 4]>>],
    picks: &'a [Pick],
    /// First output row of each pick.
    orow: &'a [usize],
    out: *mut f32,
    job: u32,
    /// FE_TQ_SMT: store threads, helper nodes, helpers on.
    nst: usize,
    hnode: &'a [usize],
    smt: bool,
}

unsafe impl Sync for Ctx<'_> {}

impl Exec {
    /// [`Exec::new_plain`], plus FE_TQ_SMT=1: SMT helpers ([`Exec::add_smt_helpers`]) on every pool CPU's sibling except the
    /// calling thread's CPU and GLM_ENGINE_CPU (the engine thread's).
    pub fn new(pool: Pool, store: Store) -> Exec {
        let mut ex = Self::new_plain(pool, store);
        if std::env::var("FE_TQ_SMT").as_deref() == Ok("1") {
            let mut skip: Vec<usize> = std::env::var("GLM_ENGINE_CPU").ok().and_then(|v| v.parse().ok()).into_iter().collect();
            let me = unsafe { libc::sched_getcpu() };
            if me >= 0 {
                skip.push(me as usize);
            }
            let n = ex.add_smt_helpers(&skip);
            eprintln!("fe-tq: FE_TQ_SMT: {n} SMT helper threads beside the {} store threads (CPUs {skip:?} left out)", ex.nst);
        }
        ex
    }

    pub fn new_plain(pool: Pool, store: Store) -> Exec {
        crate::kern::init_from_env();
        let nt = store.topo.threads();
        Exec {
            ax: Act::new(HID),
            slots: Vec::new(),
            tls: (0..nt).map(|_| Pad(Tls { g: ABuf::new(RMAX * INTER), u: ABuf::new(RMAX * INTER) })).collect(),
            orow: Vec::new(),
            a_done: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
            node_q: (0..store.topo.nodes()).map(|_| Pad(AtomicU32::new(0))).collect(),
            q_nodes: Pad(AtomicU32::new(0)),
            stamps: (0..nt).map(|_| Pad(UnsafeCell::new([0; 4]))).collect(),
            job: 0,
            last: Trace::default(),
            hand: 0,
            acc: CallAcc::default(),
            dyn_exec: std::env::var("FE_TQ_EXEC").as_deref() != Ok("0"),
            flat_read: std::env::var("FE_TQ_EXEC").as_deref() == Ok("2"),
            dy: Dyn {
                nax: (0..store.topo.nodes()).map(|_| Pad(Act::new(HID))).collect(),
                prep: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
                gq: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
                dq: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
                bdone: Vec::new(),
                ready: Vec::new(),
                ug: unit_rows().0,
                ud: unit_rows().1,
                xsteal: std::env::var("FE_TQ_XSTEAL").as_deref() == Ok("1"),
                pf_h: std::env::var("FE_TQ_PFH").as_deref() != Ok("0"),
                xpf: std::env::var("FE_TQ_XPF").as_deref() == Ok("1"),
                msteal: std::env::var("FE_TQ_MSTEAL").as_deref() != Ok("0"),
                tq: (0..nt).map(|_| Pad(AtomicU32::new(0))).collect(),
                pm: (0..nt).map(|_| Pad(UnsafeCell::new([0; 2]))).collect(),
            },
            chain: None,
            nst: nt,
            hnode: Vec::new(),
            smt: false,
            pool,
            store,
        }
    }

    /// glm53-tail FE_TQ_SMT: rebuilds the pool with the SMT sibling of every store thread's CPU as an extra worker (except
    /// the CPUs in `skip`, e.g. the engine thread's), node by node. Returns the helper count. Call before any job; the wait
    /// and idle modes carry over. Same bits: a unit's rows, kernel and order do not depend on the thread that runs it.
    pub fn add_smt_helpers(&mut self, skip: &[usize]) -> usize {
        let topo = self.store.topo.clone();
        let mut cpus = topo.flat();
        let mut hn = Vec::new();
        for (n, cores) in topo.cpus.iter().enumerate() {
            for &c in cores {
                let sib = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")).unwrap_or_default();
                for x in sib.trim().split(|ch| ch == ',' || ch == '-').filter_map(|v| v.parse::<usize>().ok()) {
                    if x != c && !skip.contains(&x) && !cpus.contains(&x) {
                        cpus.push(x);
                        hn.push(n);
                    }
                }
            }
        }
        if hn.is_empty() {
            return 0;
        }
        let (w, i) = (self.pool.wait_mode(), self.pool.idle_mode());
        let pool = Pool::new(&cpus, std::time::Duration::from_millis(20));
        pool.set_wait(w);
        pool.set_idle(i);
        self.pool = pool;
        let total = cpus.len();
        while self.tls.len() < total {
            self.tls.push(Pad(Tls { g: ABuf::new(RMAX * INTER), u: ABuf::new(RMAX * INTER) }));
        }
        while self.stamps.len() < total {
            self.stamps.push(Pad(UnsafeCell::new([0; 4])));
        }
        self.hnode = hn;
        self.smt = true;
        self.hnode.len()
    }

    /// Helpers (FE_TQ_SMT) on or off for the next jobs; returns whether helpers take work.
    pub fn set_smt(&mut self, on: bool) -> bool {
        self.smt = on && !self.hnode.is_empty();
        self.smt
    }

    /// glm53-tail (W8): the store's memory read in place by the pool threads of the nodes in `mask` (bit n = node n)
    /// for `secs` seconds; the other threads stay out (they return at once and sleep after the pool's spin time).
    /// `mode` 0: plain reads of the thread's whole arena (two 32-byte loads a 64-byte line, front to back, again and
    /// again); 1: the 1-row kernel over the thread's slices of every expert in store order (gate, up, down), as
    /// tq-dec kern does on its small store. Returns bytes a second per node (0 for nodes not in `mask`).
    pub fn node_bench(&mut self, secs: f64, mode: u32, mask: u16) -> Vec<f64> {
        let st = &self.store;
        let (nodes, tpn) = (st.topo.nodes(), st.topo.tpn());
        let nt = nodes * tpn;
        let bytes: Vec<Pad<AtomicU64>> = (0..nt).map(|_| Pad(AtomicU64::new(0))).collect();
        let took: Vec<Pad<AtomicU64>> = (0..nt).map(|_| Pad(AtomicU64::new(0))).collect();
        // one activation row (deterministic values) for the kernel mode
        // mode 1: one activation row, mode 2: two rows (the 2-row kernel)
        let rr = if mode == 2 { 2usize } else { 1 };
        let xs: Vec<f32> = (0..rr * HID).map(|i| ((i * 7919 % 257) as f32 - 128.0) / 64.0).collect();
        let mut ax = Act::new(HID);
        ax.quant(&xs, rr);
        let xh: Vec<f32> = (0..rr * INTER).map(|i| xs[i % (rr * HID)]).collect();
        let mut ah = Act::new(INTER);
        ah.quant(&xh, rr);
        let outs: Vec<ABuf<f32>> = (0..nt).map(|_| ABuf::new(RMAX * HID)).collect();
        let ne = st.experts.len();
        let job = |t: usize| unsafe {
            if t >= nt || (mask >> (t / tpn)) & 1 == 0 {
                return;
            }
            let t0 = now_ns();
            let end = t0 + (secs * 1e9) as u64;
            let mut n = 0u64;
            if mode == 0 {
                let (p, len) = st.arena(t);
                n = read_arena(p, len, end);
            } else {
                let msk = ((1u16 << rr) - 1) as u8;
                let (x, h) = (ax.rows(msk), ah.rows(msk));
                let o = outs[t].ptr();
                let mut e = 0usize;
                while now_ns() < end {
                    if let Some((pp, len)) = st.piece(e, t) {
                        let sl = st.slice_rows(e, t).unwrap();
                        let f = st.experts[e].fmt;
                        gemv_dyn(f, rr, &MatRows { q: pp[0], meta: pp[1], rows: sl.1, nsb: HID / 256 }, &x, o, sl.1.max(sl.3));
                        gemv_dyn(f, rr, &MatRows { q: pp[2], meta: pp[3], rows: sl.1, nsb: HID / 256 }, &x, o, sl.1.max(sl.3));
                        gemv_dyn(f, rr, &MatRows { q: pp[4], meta: pp[5], rows: sl.3, nsb: INTER / 256 }, &h, o, sl.1.max(sl.3));
                        n += len as u64;
                    }
                    e = (e + 1) % ne.max(1);
                }
            }
            bytes[t].0.store(n, Relaxed);
            took[t].0.store(now_ns() - t0, Relaxed);
        };
        self.pool.run(&job);
        (0..nodes)
            .map(|k| {
                let b: u64 = (k * tpn..(k + 1) * tpn).map(|t| bytes[t].0.load(Relaxed)).sum();
                let ns = (k * tpn..(k + 1) * tpn).map(|t| took[t].0.load(Relaxed)).max().unwrap_or(0);
                if ns == 0 { 0.0 } else { b as f64 / (ns as f64 * 1e-9) }
            })
            .collect()
    }

    /// Whether [`Exec::run_chain`] can run (the dynamic executor on a striped store).
    pub fn chain_ok(&self) -> bool {
        self.dyn_exec && !self.flat_read && self.store.placement == Placement::Striped
    }

    /// glm53-tail (GLM_TQ_CHAIN): a sequence of calls as ONE pool job. `src` hands the calls over in order as their inputs
    /// arrive (two in flight at most: two buffers); a pool thread that finishes its part of call s goes straight on to
    /// call s + 1 (its node's threads still meet at the start of each call, the per-pick h dependency stays) instead of
    /// the pool handing back and being woken again, and `src.done(s)` runs the moment every thread has finished call s.
    /// Each call computes exactly what [`Exec::run_rec`] computes for it (same units, same kernels): same bits.
    /// Accounting: one [`CallAcc`] call per call, its marks from the moment it was handed over.
    pub fn run_chain(&mut self, src: &mut dyn ChainSrc) -> ChainTime {
        assert!(self.chain_ok(), "fe-tq: run_chain needs the dynamic executor on a striped store");
        while self.slots.len() < 2 * SEG_PICKS {
            self.slots.push(Slot { h: ABuf::new(RMAX * INTER), ah: Act::new(INTER) });
        }
        if self.chain.is_none() {
            self.chain = Some(Box::new(Chain { segs: [UnsafeCell::new(Seg::new(&self.store)), UnsafeCell::new(Seg::new(&self.store))],
                pubd: Pad(AtomicU32::new(0)), end: Pad(AtomicBool::new(false)) }));
        }
        let ch: Box<Chain> = self.chain.take().unwrap();
        ch.pubd.0.store(0, SeqCst);
        ch.end.0.store(false, SeqCst);
        let nt = self.stamps.len() as u32;
        let (xs, pfh, xpf, mst) = (self.dy.xsteal, self.dy.pf_h, self.dy.xpf, self.dy.msteal);
        let tpn = self.store.topo.tpn().max(1);
        let nodes = self.store.topo.nodes();
        // field borrows (the chain buffers are out of `self` meanwhile, put back at the end)
        let Exec { ref mut pool, ref store, ref ax, ref slots, ref tls, ref a_done, ref node_q, ref q_nodes, ref mut job, ref mut acc, ref hnode, nst, smt, .. } = *self;
        let chr: &Chain = &ch;
        // the caller writes buffer k % 2 for call k: every thread is past call k - 2 (checked by the caller)
        let publish = |k: u32, c: ChainCall, job: &mut u32| unsafe {
            let sg = &mut *chr.segs[(k % 2) as usize].get();
            assert!(c.r >= 1 && c.r <= RMAX && c.ld >= HID + HID / 64 && c.ld % 4 == 0 && c.picks.len() <= SEG_PICKS, "fe-tq: bad chain call");
            sg.picks = c.picks;
            sg.orow.clear();
            let mut o = 0;
            for p in &sg.picks {
                assert!((p.expert as usize) < store.experts.len() && p.rows != 0 && (p.rows as u32) < (1 << c.r), "fe-tq: bad pick {p:?} in a chain call");
                sg.orow.push(o);
                o += p.rows.count_ones() as usize;
            }
            match c.dest {
                Some(d) => {
                    assert!(d.len() == o);
                    sg.dest = d;
                    sg.has_dest = true;
                }
                None => sg.has_dest = false,
            }
            sg.rec = c.rec;
            sg.ld = c.ld;
            sg.r = c.r;
            sg.out = c.out;
            *job = job.wrapping_add(1).max(1);
            sg.job = *job;
            sg.dy.xsteal = xs;
            sg.dy.pf_h = pfh;
            sg.dy.xpf = xpf;
            sg.dy.msteal = mst;
            while sg.dy.ready.len() < sg.picks.len() {
                sg.dy.ready.push(Pad(std::array::from_fn(|_| AtomicU32::new(0))));
            }
            while sg.dy.bdone.len() < sg.picks.len() * nodes {
                sg.dy.bdone.push(Pad(AtomicU32::new(0)));
            }
            sg.bytes = pick_bytes(store, &sg.picks) as u64;
            sg.done.0.store(0, SeqCst);
            sg.t_pub = now_ns();
            chr.pubd.0.store(k + 1, Release);
        };
        let account = |acc: &mut CallAcc, sg: &Seg, tnow: u64| {
            let t1 = sg.t_pub;
            let n = sg.stamps.len().max(1) as u64;
            acc.calls += 1;
            acc.bytes += sg.bytes;
            acc.total += tnow.saturating_sub(t1);
            let (mut w, mut g, mut d) = (0u64, 0u64, 0u64);
            let mut node_end = [0u64; 16];
            for (t, st) in sg.stamps.iter().enumerate() {
                let m = unsafe { *st.0.get() }.map(|v| v.saturating_sub(t1));
                w = w.max(m[0]);
                g = g.max(m[1]);
                d = d.max(m[3]);
                acc.start_mean += m[0] / n;
                acc.gu_mean += m[1] / n;
                acc.end_mean += m[3] / n;
                acc.busy_mean += (m[1].saturating_sub(m[0]) + m[3].saturating_sub(m[2])) / n;
                let k = (t / tpn).min(15);
                node_end[k] = node_end[k].max(m[3]);
                if t < 64 {
                    acc.thr_busy[t] += m[1].saturating_sub(m[0]) + m[3].saturating_sub(m[2]);
                    acc.thr_end[t] += m[3];
                    acc.thr_gu[t] += m[1];
                }
            }
            acc.start_max += w;
            acc.gu_max += g;
            acc.end_max += d;
            let ne = &node_end[..nodes.min(16)];
            if let (Some(mx), Some(mn)) = (ne.iter().max(), ne.iter().min()) {
                acc.node_spread += mx - mn;
            }
            for (k, v) in ne.iter().enumerate() {
                acc.node_end[k] += v;
            }
        };
        let mut tm = ChainTime::default();
        // the first call: the pool waits (idle) until it is in
        let t0 = now_ns();
        let first = loop {
            match src.poll() {
                ChainPoll::Ready(c) => break Some(c),
                ChainPoll::End => break None,
                ChainPoll::NotYet => std::hint::spin_loop(),
            }
        };
        tm.idle += now_ns() - t0;
        let Some(first) = first else {
            self.chain = Some(ch);
            return tm;
        };
        publish(0, first, job);
        let (mut pubd, mut comp, mut ended) = (1u32, 0u32, false);
        let mut t_mark = now_ns();
        let work = |t: usize| unsafe {
            let mut s = 0u32;
            loop {
                loop {
                    if chr.pubd.0.load(Acquire) > s {
                        break;
                    }
                    if chr.end.0.load(Acquire) {
                        if chr.pubd.0.load(Acquire) > s {
                            break;
                        }
                        return;
                    }
                    std::hint::spin_loop();
                }
                let sg = &*chr.segs[(s % 2) as usize].get();
                let base = (s % 2) as usize * SEG_PICKS;
                let ctx = Ctx {
                    dy: &sg.dy,
                    xq: sg.rec as *const i8,
                    xs: sg.ld,
                    dx: sg.rec.add(HID) as *const f32,
                    ds: sg.ld / 4,
                    r: sg.r,
                    dest: if sg.has_dest { Some(&sg.dest[..]) } else { None },
                    store,
                    ax,
                    slots: &slots[base..base + SEG_PICKS],
                    tls,
                    a_done,
                    node_q,
                    q_nodes: &q_nodes.0,
                    stamps: &sg.stamps,
                    picks: &sg.picks,
                    orow: &sg.orow,
                    out: sg.out,
                    job: sg.job,
                    nst,
                    hnode,
                    smt,
                };
                work_dyn(&ctx, t);
                sg.done.0.fetch_add(1, AcqRel);
                s += 1;
            }
        };
        pool.run_watch(&work, &mut || {
            let now = now_ns();
            if pubd > comp { tm.busy += now - t_mark } else { tm.idle += now - t_mark }
            t_mark = now;
            while comp < pubd {
                let sg = unsafe { &*chr.segs[(comp % 2) as usize].get() };
                if sg.done.0.load(Acquire) != nt {
                    break;
                }
                account(acc, sg, now_ns());
                src.done(comp as usize, sg.bytes, sg.picks.len());
                tm.calls += 1;
                comp += 1;
            }
            if !ended && pubd - comp < 2 {
                match src.poll() {
                    ChainPoll::Ready(c) => {
                        publish(pubd, c, job);
                        pubd += 1;
                    }
                    ChainPoll::End => {
                        ended = true;
                        chr.end.0.store(true, Release);
                    }
                    ChainPoll::NotYet => {}
                }
            }
        });
        tm.busy += now_ns() - t_mark;
        while comp < pubd {
            let sg = unsafe { &*chr.segs[(comp % 2) as usize].get() };
            account(acc, sg, now_ns());
            src.done(comp as usize, sg.bytes, sg.picks.len());
            tm.calls += 1;
            comp += 1;
        }
        self.chain = Some(ch);
        tm
    }

    pub fn pool(&mut self) -> &mut Pool {
        &mut self.pool
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    /// The pool and the store at once (for another executor on the same threads and memory, e.g. [`crate::pexec::PExec`]).
    pub fn pool_store(&mut self) -> (&mut Pool, &Store) {
        (&mut self.pool, &self.store)
    }

    /// Gives the pool and the store back.
    pub fn into_parts(self) -> (Pool, Store) {
        (self.pool, self.store)
    }

    /// Runs the picked experts on `r` activation rows given as int8 codes `xq` (`[r][HID]`) and their steps `dx`
    /// (`[r][HID / 256]`), quantised as ARITH.md section 1 says. Writes one unweighted row of HID floats per
    /// (pick, row) to `out`, in the order of [`out_rows`].
    pub fn run(&mut self, xq: &[i8], dx: &[f32], r: usize, picks: &[Pick], out: &mut [f32]) {
        assert!((1..=RMAX).contains(&r) && out.len() >= out_rows(picks) * HID);
        assert!(xq.len() >= r * HID && dx.len() >= r * (HID / 256));
        let dynp = self.dyn_exec && self.store.placement == Placement::Striped;
        let t0 = now_ns();
        if !dynp {
            self.ax.set_codes(xq, dx, r);
        }
        unsafe { self.run_impl(xq.as_ptr(), HID, dx.as_ptr(), HID / 256, r, picks, out.as_mut_ptr(), None, t0) }
    }

    /// [`Exec::run`] on the card's activation records as they lie in the mailbox: row k's `HID` int8 codes at
    /// `rec[k * ld..]`, its `HID / 256` f32 steps (little endian) right after them. Output row i (out_rows order) goes
    /// to row `dest[i]` of `out` (rows of HID floats), or in out_rows order without `dest`. The pool threads read the
    /// records themselves (no copy on the caller's thread) and write straight into `out`. Same bits as [`Exec::run`].
    pub fn run_rec(&mut self, rec: &[u8], ld: usize, r: usize, picks: &[Pick], out: &mut [f32], dest: Option<&[u32]>) {
        assert!((1..=RMAX).contains(&r) && ld >= HID + HID / 64 && ld % 4 == 0 && rec.len() >= (r - 1) * ld + HID + HID / 64);
        let n = out_rows(picks);
        match dest {
            Some(d) => assert!(d.len() == n && d.iter().all(|&x| (x as usize + 1) * HID <= out.len())),
            None => assert!(out.len() >= n * HID),
        }
        let t0 = now_ns();
        let dynp = self.dyn_exec && self.store.placement == Placement::Striped;
        if !dynp {
            // the executor before glm53-dec: the caller converts and the rows are scattered afterwards
            let mut xq = vec![0i8; r * HID];
            let mut dx = vec![0f32; r * (HID / 256)];
            for k in 0..r {
                for (d, s) in xq[k * HID..(k + 1) * HID].iter_mut().zip(&rec[k * ld..k * ld + HID]) {
                    *d = *s as i8;
                }
                for c in 0..HID / 256 {
                    let b = &rec[k * ld + HID + c * 4..k * ld + HID + c * 4 + 4];
                    dx[k * (HID / 256) + c] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
            self.ax.set_codes(&xq, &dx, r);
            match dest {
                None => unsafe { self.run_impl(xq.as_ptr(), HID, dx.as_ptr(), HID / 256, r, picks, out.as_mut_ptr(), None, t0) },
                Some(d) => {
                    let mut tmp = vec![0f32; n * HID];
                    unsafe { self.run_impl(xq.as_ptr(), HID, dx.as_ptr(), HID / 256, r, picks, tmp.as_mut_ptr(), None, t0) };
                    for (i, &row) in d.iter().enumerate() {
                        out[row as usize * HID..(row as usize + 1) * HID].copy_from_slice(&tmp[i * HID..(i + 1) * HID]);
                    }
                }
            }
            return;
        }
        let p = rec.as_ptr();
        unsafe { self.run_impl(p as *const i8, ld, p.add(HID) as *const f32, ld / 4, r, picks, out.as_mut_ptr(), dest, t0) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_impl(&mut self, xq: *const i8, xs: usize, dx: *const f32, ds: usize, r: usize, picks: &[Pick], out: *mut f32, dest: Option<&[u32]>, t0: u64) {
        let dynp = self.dyn_exec && self.store.placement == Placement::Striped;
        if dynp {
            let nodes = self.store.topo.nodes();
            assert!(nodes <= 16);
            while self.dy.ready.len() < picks.len() {
                self.dy.ready.push(Pad(std::array::from_fn(|_| AtomicU32::new(0))));
            }
            while self.dy.bdone.len() < picks.len() * nodes {
                self.dy.bdone.push(Pad(AtomicU32::new(0)));
            }
        }
        while self.slots.len() < picks.len() {
            self.slots.push(Slot { h: ABuf::new(RMAX * INTER), ah: Act::new(INTER) });
        }
        self.orow.clear();
        let mut o = 0;
        for p in picks {
            assert!((p.expert as usize) < self.store.experts.len() && p.rows != 0 && (p.rows as u32) < (1 << r), "fe-tq: bad pick {p:?} for {r} rows");
            self.orow.push(o);
            o += p.rows.count_ones() as usize;
        }
        self.job = self.job.wrapping_add(1).max(1);
        self.q_nodes.0.store(0, SeqCst);
        let ctx = Ctx {
            dy: &self.dy,
            xq,
            xs,
            dx,
            ds,
            r,
            dest,
            store: &self.store,
            ax: &self.ax,
            slots: &self.slots,
            tls: &self.tls,
            a_done: &self.a_done,
            node_q: &self.node_q,
            q_nodes: &self.q_nodes.0,
            stamps: &self.stamps,
            picks,
            orow: &self.orow,
            out,
            job: self.job,
            nst: self.nst,
            hnode: &self.hnode,
            smt: self.smt,
        };
        let t1 = now_ns();
        if self.flat_read {
            self.pool.run(&|t: usize| unsafe { work_flat(&ctx, t) });
        } else if dynp {
            self.pool.run(&|t: usize| unsafe { work_dyn(&ctx, t) });
        } else {
            self.pool.run(&|t: usize| unsafe { work(&ctx, t) });
        }
        let t2 = now_ns();
        let mut tr = Trace { quant_x: t1 - t0, total: t2 - t0, ..Trace::default() };
        for s in self.stamps.iter().take(self.nst) {
            let s = unsafe { *s.0.get() };
            tr.wake = tr.wake.max(s[0].saturating_sub(t1));
            tr.gate_up = tr.gate_up.max(s[1].saturating_sub(t1));
            tr.h_ready = tr.h_ready.max(s[2].saturating_sub(t1));
            tr.down = tr.down.max(s[3].saturating_sub(t1));
        }
        tr.end = t2 - t1;
        self.last = tr;
        self.hand = t1;
        // accounting
        let nt = self.nst.max(1) as u64;
        let tpn = self.store.topo.tpn().max(1);
        let a = &mut self.acc;
        a.calls += 1;
        a.bytes += pick_bytes(&self.store, picks) as u64;
        a.total += tr.total;
        a.start_max += tr.wake;
        a.gu_max += tr.gate_up;
        a.end_max += tr.down;
        let mut node_end = vec![0u64; self.store.topo.nodes()];
        for (t, st) in self.stamps.iter().take(self.nst).enumerate() {
            let m = unsafe { *st.0.get() }.map(|v| v.saturating_sub(t1));
            a.start_mean += m[0] / nt;
            a.gu_mean += m[1] / nt;
            a.end_mean += m[3] / nt;
            a.busy_mean += (m[1].saturating_sub(m[0]) + m[3].saturating_sub(m[2])) / nt;
            let n = (t / tpn).min(node_end.len().saturating_sub(1));
            node_end[n] = node_end[n].max(m[3]);
            if t < 64 {
                a.thr_busy[t] += m[1].saturating_sub(m[0]) + m[3].saturating_sub(m[2]);
                a.thr_end[t] += m[3];
                a.thr_gu[t] += m[1];
            }
        }
        if let (Some(mx), Some(mn)) = (node_end.iter().max(), node_end.iter().min()) {
            a.node_spread += mx - mn;
        }
        for (k, v) in node_end.iter().enumerate().take(16) {
            a.node_end[k] += v;
        }
    }

    /// Flushes every pool thread's slices of the picked experts from the caches (see [`flush_experts`]).
    pub fn flush(&mut self, picks: &[Pick]) {
        let ids: Vec<u32> = picks.iter().map(|p| p.expert).collect();
        flush_experts(&mut self.pool, &self.store, &ids);
    }

    /// See `Dyn::msteal`; returns whether the tails are shared (needs a store loaded with FE_TQ_MIRROR).
    pub fn set_msteal(&mut self, on: bool) -> bool {
        self.dy.msteal = on;
        on && self.store.mirror > 0
    }

    /// See `Dyn::xpf`; returns the setting in force (the chain buffers take it at each call).
    pub fn set_xpf(&mut self, on: bool) -> bool {
        self.dy.xpf = on;
        on
    }

    /// See `Dyn::xsteal`; returns the setting in force.
    pub fn set_xsteal(&mut self, on: bool) -> bool {
        self.dy.xsteal = on;
        on
    }

    /// Per pool thread, [woken, own part of the node's activation copy done] of the last [`work_dyn`] call, ns from the
    /// hand-over (timing tools).
    pub fn prep_marks(&self) -> Vec<[u64; 2]> {
        self.dy.pm.iter().map(|s| unsafe { *s.0.get() }.map(|v| v.saturating_sub(self.hand))).collect()
    }

    /// Per pool thread, the marks of the last call in ns from the hand-over: started, gate / up / silu done,
    /// past the wait for h, down done (for timing tools).
    pub fn marks(&self) -> Vec<[u64; 4]> {
        self.stamps.iter().map(|s| unsafe { *s.0.get() }.map(|v| v.saturating_sub(self.hand))).collect()
    }
}

unsafe fn work(c: &Ctx, t: usize) {
    if t >= c.nst {
        return;
    }
    let st = c.store;
    let (tpn, nodes) = (st.topo.tpn(), st.topo.nodes());
    let (n, j) = (t / tpn, t % tpn);
    let whole = st.placement == Placement::Whole;
    let tl = &c.tls[t].0;
    let t_start = now_ns();
    // gate, up, h = silu(gate) * up for my rows
    for (pi, pk) in c.picks.iter().enumerate() {
        let ex = &st.experts[pk.expert as usize];
        let Some(sl) = st.slice(ex, t) else { continue };
        let rn = pk.rows.count_ones() as usize;
        let ar = c.ax.rows(pk.rows);
        let rows = sl.gu_rows;
        gemv_dyn(ex.fmt, rn, &MatRows { q: sl.q[0], meta: sl.meta[0], rows, nsb: HID / 256 }, &ar, tl.g.ptr(), rows);
        gemv_dyn(ex.fmt, rn, &MatRows { q: sl.q[1], meta: sl.meta[1], rows, nsb: HID / 256 }, &ar, tl.u.ptr(), rows);
        let h = c.slots[pi].h.ptr();
        for k in 0..rn {
            silu_mul(tl.g.ptr().add(k * rows), tl.u.ptr().add(k * rows), h.add(k * INTER + sl.gu_r0), rows);
        }
    }
    let t_a = now_ns();
    c.a_done[t].0.store(c.job, Release);
    if j == 0 {
        // the node's first thread quantises the node's part of h once its node has written it
        for s in 1..tpn {
            wait(|| c.a_done[t + s].0.load(Acquire) == c.job);
        }
        let hsb = INTER / 256;
        let (s0, s1) = if whole { (0, hsb) } else { (n * hsb / nodes, (n + 1) * hsb / nodes) };
        for (pi, pk) in c.picks.iter().enumerate() {
            if whole && st.experts[pk.expert as usize].node != n {
                continue;
            }
            let sl = &c.slots[pi];
            for k in 0..pk.rows.count_ones() as usize {
                for s in s0..s1 {
                    sl.ah.quant_block(k, s, sl.h.ptr().add(k * INTER + s * 256));
                }
            }
        }
        if whole {
            c.node_q[n].0.store(c.job, Release);
        } else {
            c.q_nodes.fetch_add(1, AcqRel);
        }
    }
    if whole {
        wait(|| c.node_q[n].0.load(Acquire) == c.job);
    } else {
        wait(|| c.q_nodes.load(Acquire) == nodes as u32);
    }
    let t_q = now_ns();
    // down for my rows, straight into the output
    for (pi, pk) in c.picks.iter().enumerate() {
        let ex = &st.experts[pk.expert as usize];
        let Some(sl) = st.slice(ex, t) else { continue };
        let rn = pk.rows.count_ones() as usize;
        let ah = c.slots[pi].ah.rows(((1u16 << rn) - 1) as u8);
        let m = MatRows { q: sl.q[2], meta: sl.meta[2], rows: sl.d_rows, nsb: INTER / 256 };
        gemv_dyn(ex.fmt, rn, &m, &ah, c.out.add(c.orow[pi] * HID + sl.d_r0), HID);
    }
    *c.stamps[t].0.get() = [t_start, t_a, t_q, now_ns()];
}

/// Every pool thread flushes its slices of the given experts from all cache levels (clflushopt), so the next use reads
/// them from memory. For timing tools: in the live server 74 other layers pass between two uses of an expert.
pub fn flush_experts(pool: &mut Pool, store: &Store, experts: &[u32]) {
    pool.run(&|t: usize| unsafe { flush_t(store, experts, t) });
}

unsafe fn flush_t(st: &Store, experts: &[u32], t: usize) {
    if t >= st.topo.threads() {
        return;
    }
    for &e in experts {
        if let Some((parts, len)) = st.piece(e as usize, t) {
            let end = parts[0] as usize + len;
            let mut o = parts[0] as usize & !63;
            while o < end {
                // clflushopt [o]
                std::arch::asm!("clflushopt [{p}]", p = in(reg) o, options(nostack, preserves_flags));
                o += 64;
            }
        }
    }
    std::arch::asm!("sfence", options(nostack, preserves_flags));
}

/// See [`Exec::flat_read`].
#[target_feature(enable = "avx2")]
unsafe fn work_flat(c: &Ctx, t: usize) {
    if t >= c.nst {
        return;
    }
    use std::arch::x86_64::*;
    let t0 = now_ns();
    let mut acc = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    for pk in c.picks {
        if let Some((parts, n)) = c.store.piece(pk.expert as usize, t) {
            let p = parts[0];
            let mut o = 0;
            while o + 64 <= n {
                acc = _mm256_xor_si256(acc, _mm256_loadu_si256(p.add(o) as *const __m256i));
                acc2 = _mm256_xor_si256(acc2, _mm256_loadu_si256(p.add(o + 32) as *const __m256i));
                o += 64;
            }
        }
    }
    std::hint::black_box(_mm256_xor_si256(acc, acc2));
    let t1 = now_ns();
    *c.stamps[t].0.get() = [t0, t1, t1, t1];
}

/// A call on a striped store with the work split inside each node at run time (agent glm53-dec). Same arithmetic per
/// output row as [`work`] (same kernels on the same rows; only which thread computes a row and when changes):
/// 1. the node's threads copy the call's activations into the node's own [`Act`] (a quarter of the superblocks each;
///    before, the caller did all of it while 32 readers held the lines) and meet once;
/// 2. gate / up / silu in units of `ug` (16) rows: each thread its own slice's units first, pick by pick, then the
///    units its node's other threads have not taken yet (all in node-local memory). The thread that finishes the
///    node's last unit of a pick quantises the node's superblock(s) of that pick's h and marks the pick ready for
///    the node;
/// 3. down in units of `ud` (48) rows the same way; a unit of pick p waits only until every node has marked p ready
///    (no wait for all of gate / up of all picks).
unsafe fn work_dyn(c: &Ctx, t: usize) {
    let st = c.store;
    let dy = c.dy;
    let (tpn, nodes) = (st.topo.tpn(), st.topo.nodes());
    // FE_TQ_SMT helper: no slices of its own, no part of the node copy; it takes units of its node's lists
    let helper = t >= c.nst;
    if helper && (!c.smt || t - c.nst >= c.hnode.len()) {
        return;
    }
    let (n, j) = if helper { (c.hnode[t - c.nst], (t - c.nst) % tpn) } else { (t / tpn, t % tpn) };
    let tl = &c.tls[t].0;
    let np = c.picks.len();
    let t_wake = now_ns();
    // 1. node copy of the activations, counters
    let ax = &dy.nax[n].0;
    // contiguous superblock ranges, so the threads do not write the same cache lines of the sums
    let nsb = HID / 256;
    let (sb0, sb1) = if helper { (0, 0) } else { (j * nsb / tpn, (j + 1) * nsb / tpn) };
    #[cfg(target_arch = "x86_64")]
    if dy.xpf && !helper {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        for k in 0..c.r {
            for s in sb0..sb1 {
                let p = c.xq.add(k * c.xs + s * 256);
                for o in (0..256).step_by(64) {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(o));
                }
                _mm_prefetch::<_MM_HINT_T0>(c.dx.add(k * c.ds + s) as *const i8);
            }
        }
    }
    for s in sb0..sb1 {
        ax.set_block_s(c.xq, c.xs, c.dx, c.ds, c.r, s);
    }
    if !helper {
        let mut pi = j;
        while pi < np {
            dy.bdone[pi * nodes + n].0.store(0, Relaxed);
            pi += tpn;
        }
        dy.gq[t].0.store(0, Relaxed);
        dy.dq[t].0.store(0, Relaxed);
        dy.tq[t].0.store(0, Relaxed);
        *dy.pm[t].0.get() = [t_wake, now_ns()];
        dy.prep[t].0.store(c.job, Release);
    }
    for k in 0..tpn {
        wait(|| dy.prep[n * tpn + k].0.load(Acquire) == c.job);
    }
    let t_start = now_ns();
    // unit counts from the node's largest slice (every expert has the same row split), so all threads of a node see
    // the same lists; a unit past the end of a shorter slice is empty
    let ex0 = st.experts.first().map(|e| &e.slices[n * tpn..(n + 1) * tpn]).unwrap_or(&[]);
    let gu_rows = ex0.iter().map(|s| s.gu_rows).max().unwrap_or(0);
    let d_rows = ex0.iter().map(|s| s.d_rows).max().unwrap_or(0);
    let (ug, ud) = (dy.ug, dy.ud);
    // FE_TQ_MIRROR: the last `mir` down rows of socket-0 slices are not in the node lists but in the tail lists
    let half_n = nodes / 2;
    let mir = if st.mirror > 0 && dy.msteal { st.mirror } else { 0 };
    let mrows = |v: usize| if v < half_n { mir } else { 0 };
    let nbd_of = |v: usize| d_rows.saturating_sub(mrows(v)).div_ceil(ud);
    let (nbg, nbd) = (gu_rows.div_ceil(ug), nbd_of(n));
    let (lg, ld) = ((np * nbg) as u32, (np * nbd) as u32);
    let hsb = INTER / 256;
    // 2. gate / up / silu
    // units b0..b1 (same pick) of the owner's list: one stretch of rows
    let do_gu = |pi: usize, b0: usize, b1: usize, vn: usize, owner: usize| {
        let pk = c.picks[pi];
        let ex = &st.experts[pk.expert as usize];
        let sl = &ex.slices[vn * tpn + owner];
        let (r0, nr) = (b0 * ug, (b1 * ug).min(sl.gu_rows).saturating_sub(b0 * ug));
        let rn = pk.rows.count_ones() as usize;
        let ar = ax.rows(pk.rows);
        let (qs, ms) = (ex.fmt.q_sb() * (HID / 256), ex.fmt.meta_sb() * (HID / 256));
        for (m, o) in [(0, tl.g.ptr()), (1, tl.u.ptr())].into_iter().filter(|_| nr > 0) {
            gemv_dyn(ex.fmt, rn, &MatRows { q: sl.q[m].add(r0 * qs), meta: sl.meta[m].add(r0 * ms), rows: nr, nsb: HID / 256 }, &ar, o, nr);
        }
        let h = c.slots[pi].h.ptr();
        for k in 0..rn {
            silu_mul(tl.g.ptr().add(k * nr), tl.u.ptr().add(k * nr), h.add(k * INTER + sl.gu_r0 + r0), nr);
        }
        let k = (b1 - b0) as u32;
        if dy.bdone[pi * nodes + vn].0.fetch_add(k, AcqRel) + k == (tpn * nbg) as u32 {
            let sl = &c.slots[pi];
            let (s0, s1) = (vn * hsb / nodes, (vn + 1) * hsb / nodes);
            for k in 0..rn {
                for s in s0..s1 {
                    sl.ah.quant_block(k, s, sl.h.ptr().add(k * INTER + s * 256));
                }
            }
            dy.ready[pi].0[vn].store(c.job, Release);
        }
    };
    // FE_TQ_XSTEAL=1: once its own node's lists are done, a thread takes single units of other nodes (same socket
    // first), reading their memory from here; only from a node whose threads have all reset their counters for this
    // job (prep flags), so no unit of the last job can be taken
    let xsteal = dy.xsteal;
    let others: Vec<usize> = if xsteal && !helper {
        let half = nodes / 2;
        let same: Vec<usize> = (0..nodes).filter(|&v| v != n && (half == 0 || v / half == n / half)).collect();
        let far: Vec<usize> = (0..nodes).filter(|&v| v != n && !(half == 0 || v / half == n / half)).collect();
        same.into_iter().chain(far).collect()
    } else {
        Vec::new()
    };
    let prepped = |vn: usize| (0..tpn).all(|k| dy.prep[vn * tpn + k].0.load(Acquire) == c.job);
    // The owner takes the rest of the current pick at once while more than two picks are left (long streams);
    // the last two picks and all units of the node's other threads go one unit at a time (balance at the end).
    // Returns units [u0, u1) of the list (a stale `cur` can make them cross a pick: the caller splits them).
    let claim = |q: &AtomicU32, len: u32, nb: usize, own: bool| -> Option<(usize, usize)> {
        let k = if own {
            let cur = q.load(Relaxed);
            if cur >= len {
                return None;
            }
            if (len - cur) as usize > 2 * nb { nb - cur as usize % nb } else { 1 }
        } else {
            1
        };
        let u = q.fetch_add(k as u32, AcqRel) as usize;
        if u >= len as usize {
            return None;
        }
        Some((u, (u + k).min(len as usize)))
    };
    // each pick's part of [u0, u1)
    let split = |u0: usize, u1: usize, nb: usize, f: &mut dyn FnMut(usize, usize, usize)| {
        let mut u = u0;
        while u < u1 {
            let (pi, b0) = (u / nb, u % nb);
            let b1 = nb.min(b0 + u1 - u);
            f(pi, b0, b1);
            u += b1 - b0;
        }
    };
    for k in 0..tpn {
        let owner = (j + k) % tpn;
        let q = &dy.gq[n * tpn + owner].0;
        while let Some((u0, u1)) = claim(q, lg, nbg, k == 0 && !helper) {
            split(u0, u1, nbg, &mut |pi, b0, b1| do_gu(pi, b0, b1, n, owner));
        }
    }
    for &vn in &others {
        if !prepped(vn) {
            continue;
        }
        for k in 0..tpn {
            let owner = (j + k) % tpn;
            let q = &dy.gq[vn * tpn + owner].0;
            while let Some((u0, u1)) = claim(q, lg, nbg, false) {
                split(u0, u1, nbg, &mut |pi, b0, b1| do_gu(pi, b0, b1, vn, owner));
            }
        }
    }
    let t_a = now_ns();
    // 3. down
    let mut ready_upto = 0usize;
    let mut t_q = 0u64;
    let mut pf_upto = 0usize;
    if dy.pf_h && np > 0 {
        c.slots[0].ah.prefetch(c.picks[0].rows.count_ones() as usize);
        pf_upto = 1;
    }
    let do_dn = |pi: usize, b0: usize, b1: usize, vn: usize, owner: usize, ready_upto: &mut usize, t_q: &mut u64, pf_upto: &mut usize| {
        while *ready_upto <= pi {
            let rd = &dy.ready[*ready_upto].0;
            for k in 0..nodes {
                wait(|| rd[k].load(Acquire) == c.job);
            }
            *ready_upto += 1;
        }
        if *t_q == 0 {
            *t_q = now_ns();
        }
        // the next pick's h (written by all nodes) on its way while this unit runs
        if dy.pf_h && *pf_upto <= pi + 1 && pi + 1 < np {
            let nx = c.picks[pi + 1];
            c.slots[pi + 1].ah.prefetch(nx.rows.count_ones() as usize);
            *pf_upto = pi + 2;
        }
        let pk = c.picks[pi];
        let ex = &st.experts[pk.expert as usize];
        let sl = &ex.slices[vn * tpn + owner];
        // tail units (b0 == usize::MAX): the last `mir` rows, from the replica when `owner` is the partner's view (b1 == 1)
        let tail = b0 == usize::MAX;
        let (r0, nr) = if tail { (sl.d_rows - mir, mir) } else { (b0 * ud, (b1 * ud).min(sl.d_rows - mrows(vn)).saturating_sub(b0 * ud)) };
        if nr == 0 {
            return;
        }
        let rn = pk.rows.count_ones() as usize;
        let ah = c.slots[pi].ah.rows(((1u16 << rn) - 1) as u8);
        let (qs, ms) = (ex.fmt.q_sb() * (INTER / 256), ex.fmt.meta_sb() * (INTER / 256));
        let m = if tail && b1 == 1 {
            MatRows { q: sl.mq, meta: sl.mm, rows: nr, nsb: INTER / 256 }
        } else {
            MatRows { q: sl.q[2].add(r0 * qs), meta: sl.meta[2].add(r0 * ms), rows: nr, nsb: INTER / 256 }
        };
        let mut outp: Outs = [std::ptr::null_mut(); RMAX];
        for (k, o) in outp.iter_mut().enumerate().take(rn) {
            let row = match c.dest {
                Some(d) => d[c.orow[pi] + k] as usize,
                None => c.orow[pi] + k,
            };
            *o = c.out.add(row * HID + sl.d_r0 + r0);
        }
        gemv_dyn_p(ex.fmt, rn, &m, &ah, &outp);
    };
    for k in 0..tpn {
        let owner = (j + k) % tpn;
        let q = &dy.dq[n * tpn + owner].0;
        while let Some((u0, u1)) = claim(q, ld, nbd, k == 0 && !helper) {
            split(u0, u1, nbd, &mut |pi, b0, b1| do_dn(pi, b0, b1, n, owner, &mut ready_upto, &mut t_q, &mut pf_upto));
        }
    }
    // FE_TQ_MIRROR tails: a socket-0 thread takes its own picks' tails (its slice), its socket-1 partner takes them from its
    // copy, both from the owner's tail list (fetch_add: each tail once); the partner only once the owner has reset the list
    if mir > 0 && !helper {
        let half_t = half_n * tpn;
        let (o, rep) = if n < half_n { (t, 0usize) } else { (t - half_t, 1usize) };
        if rep == 0 || prepped(o / tpn) {
            let q = &dy.tq[o].0;
            loop {
                let u = q.fetch_add(1, AcqRel) as usize;
                if u >= np {
                    break;
                }
                do_dn(u, usize::MAX, rep, o / tpn, o % tpn, &mut ready_upto, &mut t_q, &mut pf_upto);
            }
        }
    }
    for &vn in &others {
        if !prepped(vn) {
            continue;
        }
        let nbv = nbd_of(vn);
        let lv = (np * nbv) as u32;
        for k in 0..tpn {
            let owner = (j + k) % tpn;
            let q = &dy.dq[vn * tpn + owner].0;
            while let Some((u0, u1)) = claim(q, lv, nbv, false) {
                split(u0, u1, nbv, &mut |pi, b0, b1| do_dn(pi, b0, b1, vn, owner, &mut ready_upto, &mut t_q, &mut pf_upto));
            }
        }
    }
    if !helper {
        *c.stamps[t].0.get() = [t_start, t_a, if t_q == 0 { t_a } else { t_q }, now_ns()];
    }
}

/// [`Exec::node_bench`] mode 0: reads `len` bytes at `p` front to back (two 32-byte loads a 64-byte line), again and again
/// until `end` (now_ns); returns the bytes read (counted a MiB at a time).
#[target_feature(enable = "avx2")]
unsafe fn read_arena(p: *mut u8, len: usize, end: u64) -> u64 {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_xor_si256};
    let mut acc = _mm256_setzero_si256();
    let mut n = 0u64;
    'outer: loop {
        let mut o = 0usize;
        while o + 64 <= len {
            acc = _mm256_xor_si256(acc, _mm256_loadu_si256(p.add(o) as *const __m256i));
            acc = _mm256_xor_si256(acc, _mm256_loadu_si256(p.add(o + 32) as *const __m256i));
            o += 64;
            if o & ((1 << 20) - 1) == 0 {
                n += 1 << 20;
                if now_ns() >= end {
                    break 'outer;
                }
            }
        }
        if len < (1 << 20) {
            break;
        }
    }
    std::hint::black_box(acc);
    n
}

/// A format's expert count and bytes for a list of picks (for reports).
pub fn pick_bytes(store: &Store, picks: &[Pick]) -> usize {
    picks.iter().map(|p| store.experts[p.expert as usize].fmt.expert_bytes()).sum()
}

/// The formats of a store, for reports.
pub fn formats(store: &Store) -> Vec<(Fmt, usize)> {
    let mut v: Vec<(Fmt, usize)> = Vec::new();
    for e in &store.experts {
        match v.iter_mut().find(|(f, _)| *f == e.fmt) {
            Some((_, n)) => *n += 1,
            None => v.push((e.fmt, 1)),
        }
    }
    v
}
