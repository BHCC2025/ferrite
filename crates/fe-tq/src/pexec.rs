//! Prompt-path executor: the RAM experts of one layer for a window of rows, the weights where they are.
//!
//! Every pool thread works on its own slices of every expert of the striped [`Store`] (the slices it first touched,
//! on its node): a 16-row weight block is unpacked once ([`crate::kbat::Tile`]) and then used by all activation
//! rows that picked the expert. One call:
//! 1. every thread converts a share of the window's activation codes to the kernel's unsigned form;
//! 2. gate and up for the thread's rows of every expert, `h = silu(gate) * up` into a shared buffer kept by
//!    superblock (`[INTER / 256][pairs][256]`: node n's threads write and read only superblock n, so its pages are
//!    first touched by, and stay on, node n);
//! 3. as soon as a node's threads have all finished an expert, they quantise its rows of h (superblocks of the
//!    node, a quarter of the rows each; ARITH.md section 5) into the three activation layouts, again by superblock,
//!    while the data is still in the node's caches;
//! 4. down for the thread's rows of every expert straight into the output, one unweighted row of HID floats a pair.
//!
//! Experts with at most [`PExec::small`] rows (default 8, `FE_TQ_PF_SMALL`) run the per-row decode kernel
//! ([`crate::kern::gemv`], weights read once for up to 8 rows) instead of unpacking them: for a few rows the unpack
//! costs more than it saves. Same bits either way.
//!
//! The output bits are the canonical ones (ARITH.md): those of [`crate::exec::Exec::run`] and of the card kernels.
use crate::exec::{Placement, Store};
use crate::kbat::{gemm, mode, prep, Geo, Tile, OB};
use crate::kern::{gemv_dyn, quant_block, silu_mul, sums_block, ActRows, MatRows};
use crate::mem::ABuf;
use crate::pool::{Pad, Pool};
use crate::{HID, INTER, RMAX};
use anyhow::{bail, Result};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

/// One expert of a call: its store index and its rows `rows[r0 .. r0 + n]` of the call's row list. Its pairs are
/// numbered `p0 .. p0 + n` (the output rows).
#[derive(Clone, Copy, Debug)]
pub struct PJob {
    pub expert: u32,
    pub r0: u32,
    pub n: u32,
    pub p0: u32,
}

/// Times of the last call (ns from the hand-over, the latest thread for each step).
#[derive(Clone, Copy, Default, Debug)]
pub struct PTrace {
    /// The last thread has started.
    pub wake: u64,
    pub conv: u64,
    pub gate_up: u64,
    pub quant: u64,
    pub down: u64,
    pub total: u64,
    /// Summed over threads: unpacking weights, and the gemm calls.
    pub unpack_ns: u64,
    pub gemm_ns: u64,
    pub q_min: u64,
    pub q_max: u64,
    pub b2_wait: u64,
}

struct Tls {
    tile: Tile,
    g: ABuf<f32>,
    u: ABuf<f32>,
    xs: Vec<*const u8>,
    ds: Vec<*const f32>,
    os: Vec<*mut f32>,
}

/// Buffers of the prompt-path executor for windows of up to `max_rows` rows and `max_pairs` pairs.
pub struct PExec {
    tls: Vec<Pad<UnsafeCell<Tls>>>,
    xu: ABuf<u8>,
    h: ABuf<f32>,
    hu: ABuf<u8>,
    hd: ABuf<f32>,
    max_rows: usize,
    max_pairs: usize,
    max_m: usize,
    bar: Pad<AtomicU32>,
    /// Per thread: jobs it has finished (gate / up / h written); a node quantises a job once all its threads are past it.
    nbar: Vec<Pad<AtomicU32>>,
    stamps: Vec<Pad<UnsafeCell<[u64; 7]>>>,
    t_unpack: AtomicU64,
    t_gemm: AtomicU64,
    /// Jobs of at most this many rows take the per-row kernel (0: never).
    pub small: usize,
    sx16: ABuf<i16>,
    sx8: ABuf<i16>,
    hq: ABuf<i8>,
    hdc: ABuf<f32>,
    hsx16: ABuf<i16>,
    hsx8: ABuf<i16>,
    small_pairs: Vec<u32>,
    pub last: PTrace,
    /// Quantisation time of every thread in the last call (ms).
    pub q_threads: Vec<f64>,
    /// Per job of the call: threads that have written their down rows of it (run_rec_watch).
    jdone: Vec<Pad<AtomicU32>>,
    /// Prefetch the next weight block into L2 while a tile's rows run (FE_TQ_PF_NEXT=1; off by default: no gain measured).
    pub pf_next: bool,
}

unsafe impl Sync for PExec {}

#[inline(always)]
unsafe fn prefetch_l2(p: *const u8, n: usize) {
    let mut o = 0;
    while o < n {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T1 }>(p.add(o) as *const i8);
        o += 64;
    }
}

fn now() -> u64 {
    crate::exec::now_ns()
}

impl PExec {
    /// `max_m`: most rows one expert takes in a call.
    pub fn new(threads: usize, max_rows: usize, max_pairs: usize, max_m: usize) -> PExec {
        crate::kern::init_from_env();
        let tls = (0..threads)
            .map(|_| {
                Pad(UnsafeCell::new(Tls {
                    tile: Tile::new(OB, HID / 256),
                    g: ABuf::new(max_m * 512),
                    u: ABuf::new(max_m * 512),
                    xs: Vec::with_capacity(max_m),
                    ds: Vec::with_capacity(max_m),
                    os: Vec::with_capacity(max_m),
                }))
            })
            .collect();
        PExec {
            tls,
            xu: ABuf::new(3 * max_rows * HID),
            h: ABuf::new(max_pairs * INTER),
            hu: ABuf::new(3 * max_pairs * INTER),
            hd: ABuf::new(max_pairs * (INTER / 256)),
            max_rows,
            max_pairs,
            max_m,
            bar: Pad(AtomicU32::new(0)),
            nbar: (0..threads).map(|_| Pad(AtomicU32::new(0))).collect(),
            stamps: (0..threads).map(|_| Pad(UnsafeCell::new([0; 7]))).collect(),
            t_unpack: AtomicU64::new(0),
            t_gemm: AtomicU64::new(0),
            small: std::env::var("FE_TQ_PF_SMALL").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).min(RMAX),
            sx16: ABuf::new(max_rows * (HID / 256) * 16),
            sx8: ABuf::new(max_rows * (HID / 256) * 32),
            hq: ABuf::new(max_pairs * INTER),
            hdc: ABuf::new(max_pairs * (INTER / 256)),
            hsx16: ABuf::new(max_pairs * (INTER / 256) * 16),
            hsx8: ABuf::new(max_pairs * (INTER / 256) * 32),
            small_pairs: Vec::new(),
            last: PTrace::default(),
            q_threads: Vec::new(),
            jdone: Vec::new(),
            pf_next: std::env::var("FE_TQ_PF_NEXT").as_deref() == Ok("1"),
        }
    }

    /// Runs the jobs for a window of `n` rows: `xq` `[n][HID]` int8 codes, `dx` `[n][HID / 256]` steps (ARITH.md
    /// section 1), `rows` the row list the jobs index, `out` `[pairs][HID]`.
    pub fn run(&mut self, pool: &mut Pool, st: &Store, xq: &[i8], dx: &[f32], n: usize, jobs: &[PJob], rows: &[u32], out: &mut [f32]) -> Result<()> {
        if xq.len() < n * HID || dx.len() < n * (HID / 256) {
            bail!("short buffers");
        }
        unsafe { self.run_raw(pool, st, xq.as_ptr(), HID, dx.as_ptr(), HID / 256, n, jobs, rows, out.as_mut_ptr(), out.len()) }
    }

    /// The same for activation records as the cards write them (`fe_glmt::act_ld`): row r at `rec + r * ld`, its HID
    /// int8 codes followed by its HID / 256 f32 steps. `out` holds `out_len` floats (e.g. pinned host memory a card reads).
    ///
    /// # Safety
    /// `rec` must hold `n` records of `ld` bytes (`ld >= HID + 4 * HID / 256`, a multiple of 4, `rec` 4-byte aligned).
    pub unsafe fn run_rec(&mut self, pool: &mut Pool, st: &Store, rec: *const u8, ld: usize, n: usize, jobs: &[PJob], rows: &[u32], out: *mut f32,
        out_len: usize) -> Result<()> {
        if ld < HID + 4 * (HID / 256) || ld % 4 != 0 || rec as usize % 4 != 0 {
            bail!("activation records of {ld} bytes at {rec:?}");
        }
        self.run_raw(pool, st, rec as *const i8, ld, rec.add(HID) as *const f32, ld / 4, n, jobs, rows, out, out_len)
    }

    /// [`PExec::run_rec`] that calls `watch(k)` on the caller's thread while the pool works, `k` = the number of jobs
    /// (from the first) whose output rows are all written, so the caller can pass finished rows on while the rest runs.
    /// Same bits.
    ///
    /// # Safety
    /// As [`PExec::run_rec`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_rec_watch(&mut self, pool: &mut Pool, st: &Store, rec: *const u8, ld: usize, n: usize, jobs: &[PJob], rows: &[u32], out: *mut f32,
        out_len: usize, watch: &mut dyn FnMut(usize)) -> Result<()> {
        if ld < HID + 4 * (HID / 256) || ld % 4 != 0 || rec as usize % 4 != 0 {
            bail!("activation records of {ld} bytes at {rec:?}");
        }
        self.run_raw_w(pool, st, rec as *const i8, ld, rec.add(HID) as *const f32, ld / 4, n, jobs, rows, out, out_len, Some(watch))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_raw(&mut self, pool: &mut Pool, st: &Store, xq: *const i8, xld: usize, dx: *const f32, dld: usize, n: usize, jobs: &[PJob], rows: &[u32],
        out: *mut f32, out_len: usize) -> Result<()> {
        self.run_raw_w(pool, st, xq, xld, dx, dld, n, jobs, rows, out, out_len, None)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_raw_w(&mut self, pool: &mut Pool, st: &Store, xq: *const i8, xld: usize, dx: *const f32, dld: usize, n: usize, jobs: &[PJob], rows: &[u32],
        out: *mut f32, out_len: usize, watch: Option<&mut dyn FnMut(usize)>) -> Result<()> {
        if st.placement != Placement::Striped {
            bail!("the prompt-path executor needs the striped placement");
        }
        let pairs: usize = jobs.iter().map(|j| j.n as usize).sum();
        if n > self.max_rows || pairs > self.max_pairs || jobs.iter().any(|j| j.n as usize > self.max_m) {
            bail!("window of {n} rows / {pairs} pairs exceeds the executor ({} / {} / {} a job)", self.max_rows, self.max_pairs, self.max_m);
        }
        if out_len < pairs * HID {
            bail!("short output");
        }
        if out as usize % 32 != 0 {
            bail!("the output must be 32-byte aligned (non-temporal stores)");
        }
        for j in jobs {
            if (j.expert as usize) >= st.experts.len() || (j.r0 + j.n) as usize > rows.len() || (j.p0 + j.n) as usize > pairs {
                bail!("bad job {j:?}");
            }
        }
        if rows.iter().any(|&r| r as usize >= n) {
            bail!("row out of range");
        }
        self.bar.0.store(0, SeqCst);
        for b in &self.nbar {
            b.0.store(0, SeqCst);
        }
        self.t_unpack.store(0, SeqCst);
        self.t_gemm.store(0, SeqCst);
        // the store's threads (an FE_TQ_SMT pool has helpers past them; they take no prompt-path work)
        let nt = st.topo.threads();
        self.small_pairs.clear();
        for j in jobs {
            if (j.n as usize) <= self.small {
                self.small_pairs.extend(j.p0..j.p0 + j.n);
            }
        }
        while self.jdone.len() < jobs.len() {
            self.jdone.push(Pad(AtomicU32::new(0)));
        }
        for d in &self.jdone[..jobs.len()] {
            d.0.store(0, Relaxed);
        }
        let ctx = Ctx { ex: self, st, xq, xld, dx, dld, n, jobs, rows, out, nt };
        let t0 = now();
        match watch {
            None => pool.run(&|t: usize| unsafe { work(&ctx, t, t0) }),
            Some(w) => {
                let jd = &self.jdone[..jobs.len()];
                let mut k = 0usize;
                let mut wf = || {
                    while k < jd.len() && jd[k].0.load(Acquire) == nt as u32 {
                        k += 1;
                    }
                    w(k);
                };
                pool.run_watch(&|t: usize| unsafe { work(&ctx, t, t0) }, &mut wf);
                w(jobs.len());
            }
        }
        let t1 = now();
        let mut tr = PTrace { total: t1 - t0, ..Default::default() };
        for s in &self.stamps {
            let s = unsafe { *s.0.get() };
            tr.wake = tr.wake.max(s[4].saturating_sub(t0));
            tr.conv = tr.conv.max(s[0].saturating_sub(t0));
            tr.gate_up = tr.gate_up.max(s[1].saturating_sub(t0));
            tr.quant = tr.quant.max(s[2].saturating_sub(t0));
            tr.down = tr.down.max(s[3].saturating_sub(t0));
        }
        // per-thread spreads: quant loop (s2 - s1b) min / max, wait at barrier 2 after the last arrival
        let mut qmin = u64::MAX;
        let mut qmax = 0;
        let mut b2 = 0;
        let last1 = self.stamps.iter().map(|s| unsafe { (*s.0.get())[1] }).max().unwrap_or(0);
        for s in &self.stamps {
            let s = unsafe { *s.0.get() };
            qmin = qmin.min(s[2] - s[5]);
            qmax = qmax.max(s[2] - s[5]);
            b2 = b2.max(s[5].saturating_sub(last1));
        }
        self.q_threads = self.stamps.iter().map(|s| unsafe { let s = *s.0.get(); (s[2] - s[5]) as f64 / 1e6 }).collect();
        tr.q_min = qmin;
        tr.q_max = qmax;
        tr.b2_wait = b2;
        tr.unpack_ns = self.t_unpack.load(SeqCst);
        tr.gemm_ns = self.t_gemm.load(SeqCst);
        self.last = tr;
        Ok(())
    }
}

struct Ctx<'a> {
    ex: &'a PExec,
    st: &'a Store,
    xq: *const i8,
    /// Bytes from one activation row's codes to the next, floats from one row's steps to the next.
    xld: usize,
    dx: *const f32,
    dld: usize,
    n: usize,
    jobs: &'a [PJob],
    rows: &'a [u32],
    out: *mut f32,
    nt: usize,
}

unsafe impl Sync for Ctx<'_> {}

#[inline]
fn barrier(c: &Ctx, k: u32) {
    c.ex.bar.0.fetch_add(1, AcqRel);
    let want = k * c.nt as u32;
    while c.ex.bar.0.load(Acquire) < want {
        std::hint::spin_loop();
    }
}

unsafe fn work(c: &Ctx, t: usize, t0: u64) {
    if t >= c.nt {
        return;
    }
    let t_in = now();
    let ex = c.ex;
    let st = c.st;
    let (tpn, nodes) = (st.topo.tpn(), st.topo.nodes());
    let (node, j) = (t / tpn, t % tpn);
    let tl = &mut *ex.tls[t].0.get();
    let (mut tu, mut tg) = (0u64, 0u64);
    let hsb = INTER / 256;
    let nsb_x = HID / 256;
    // 1. activation codes to the unsigned form in the three layouts (a share of the rows each)
    let (a, b) = (t * c.n / c.nt, (t + 1) * c.n / c.nt);
    let xl = |l: usize, r: usize| ex.xu.ptr().add((l * ex.max_rows + r) * HID);
    for r in a..b {
        prep(c.xq.add(r * c.xld), nsb_x, [xl(0, r), xl(1, r), xl(2, r)]);
        if ex.small > 0 {
            for s in 0..nsb_x {
                sums_block(c.xq.add(r * c.xld + s * 256), ex.sx16.ptr().add((r * nsb_x + s) * 16), ex.sx8.ptr().add((r * nsb_x + s) * 32));
            }
        }
    }
    let mp = ex.max_pairs;
    // h by superblock: [s][pair][256] f32; hu by layout and superblock: [l][s][pair][256]; hd: [s][pair]
    let hs = |s: usize, pr: usize| ex.h.ptr().add((s * mp + pr) * 256);
    let hl = |l: usize, s: usize, pr: usize| ex.hu.ptr().add(((l * hsb + s) * mp + pr) * 256);
    let s0 = now();
    barrier(c, 1);
    // 2. gate, up, h; 3. after every job, the node quantises that job's rows of its superblocks of h
    let (sa, sb) = (node * hsb / nodes, (node + 1) * hsb / nodes);
    let mut tmp = [0i8; 256];
    let mut tq = 0u64;
    let quant = |jb: &PJob, tmp: &mut [i8; 256]| {
        let m = jb.n as usize;
        for k in j * m / tpn..(j + 1) * m / tpn {
            let pr = jb.p0 as usize + k;
            for s in sa..sb {
                let d = quant_block(hs(s, pr), tmp.as_mut_ptr());
                prep(tmp.as_ptr(), 1, [hl(0, s, pr), hl(1, s, pr), hl(2, s, pr)]);
                *ex.hd.ptr().add(s * mp + pr) = d;
                if m <= ex.small {
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), ex.hq.ptr().add(pr * INTER + s * 256), 256);
                }
            }
        }
    };
    let mut pending: Option<(usize, &PJob)> = None;
    for (ji, jb) in c.jobs.iter().enumerate() {
        let e = jb.expert as usize;
        let Some((g0, gr, _, _)) = st.slice_rows(e, t) else { continue };
        let Some((p, _)) = st.piece(e, t) else { continue };
        let fmt = st.experts[e].fmt;
        let m = jb.n as usize;
        let lay = mode(fmt).0 as usize;
        if m <= ex.small {
            // per-row kernel: the rows' int8 codes, steps and group sums as the decode kernel takes them
            let rr = &c.rows[jb.r0 as usize..(jb.r0 + jb.n) as usize];
            let mut ar = ActRows { xq: [c.xq; RMAX], dx: [c.dx; RMAX], sx16: [ex.sx16.ptr() as *const i16; RMAX], sx8: [ex.sx8.ptr() as *const i16; RMAX] };
            for (k, &r) in rr.iter().enumerate() {
                let r = r as usize;
                ar.xq[k] = c.xq.add(r * c.xld);
                ar.dx[k] = c.dx.add(r * c.dld);
                ar.sx16[k] = ex.sx16.ptr().add(r * nsb_x * 16);
                ar.sx8[k] = ex.sx8.ptr().add(r * nsb_x * 32);
            }
            let ta = now();
            gemv_dyn(fmt, m, &MatRows { q: p[0], meta: p[1], rows: gr, nsb: nsb_x }, &ar, tl.g.ptr(), gr);
            gemv_dyn(fmt, m, &MatRows { q: p[2], meta: p[3], rows: gr, nsb: nsb_x }, &ar, tl.u.ptr(), gr);
            tg += now() - ta;
        }
        tl.xs.clear();
        tl.ds.clear();
        for &r in &c.rows[jb.r0 as usize..(jb.r0 + jb.n) as usize] {
            tl.xs.push(xl(lay, r as usize) as *const u8);
            tl.ds.push(c.dx.add(r as usize * c.dld));
        }
        for (mi, dst) in [(0usize, tl.g.ptr()), (1, tl.u.ptr())] {
            if m <= ex.small {
                break;
            }
            tl.os.clear();
            for k in 0..m {
                tl.os.push(dst.add(k * gr));
            }
            let (qs, ms) = (fmt.q_sb(), fmt.meta_sb());
            let nb = gr / OB;
            for blk in 0..nb {
                let ta = now();
                let mr = MatRows { q: p[2 * mi].add(blk * OB * nsb_x * qs), meta: p[2 * mi + 1].add(blk * OB * nsb_x * ms), rows: OB, nsb: nsb_x };
                tl.tile.unpack(fmt, &mr);
                let tb = now();
                if ex.pf_next {
                    // the next block's packed weights into L2 while this tile's rows run (the unpack waited on memory)
                    let (nq, nm) = if blk + 1 < nb {
                        (p[2 * mi].add((blk + 1) * OB * nsb_x * qs), p[2 * mi + 1].add((blk + 1) * OB * nsb_x * ms))
                    } else if mi == 0 {
                        (p[2], p[3])
                    } else {
                        (std::ptr::null(), std::ptr::null())
                    };
                    if !nq.is_null() {
                        prefetch_l2(nq, OB * nsb_x * qs);
                        prefetch_l2(nm, OB * nsb_x * ms);
                    }
                }
                gemm(&tl.tile, &tl.xs, &tl.ds, &tl.os, Geo::rows(blk * OB));
                tu += tb - ta;
                tg += now() - tb;
            }
        }
        for k in 0..m {
            let pr = jb.p0 as usize + k;
            let mut c0 = g0;
            while c0 < g0 + gr {
                let (s, w) = (c0 / 256, c0 % 256);
                let len = (256 - w).min(g0 + gr - c0);
                silu_mul(tl.g.ptr().add(k * gr + c0 - g0), tl.u.ptr().add(k * gr + c0 - g0), hs(s, pr).add(w), len);
                c0 += len;
            }
        }
        // this job is done here; the job before it is done on the whole node once every thread of the node is past it
        ex.nbar[t].0.store(ji as u32 + 1, Release);
        if let Some((pj, pjb)) = pending.take() {
            for k in 0..tpn {
                while ex.nbar[node * tpn + k].0.load(Acquire) < pj as u32 + 1 {
                    std::hint::spin_loop();
                }
            }
            let ta = now();
            quant(pjb, &mut tmp);
            tq += now() - ta;
        }
        pending = Some((ji, jb));
    }
    if let Some((pj, pjb)) = pending.take() {
        for k in 0..tpn {
            while ex.nbar[node * tpn + k].0.load(Acquire) < pj as u32 + 1 {
                std::hint::spin_loop();
            }
        }
        let ta = now();
        quant(pjb, &mut tmp);
        tq += now() - ta;
    }
    let s1 = now();
    barrier(c, 2);
    // the small jobs' h for the per-row kernel: steps per pair (contiguous) and group sums, a share of the pairs each
    let ns = ex.small_pairs.len();
    if ns > 0 {
        for &pr in &ex.small_pairs[t * ns / c.nt..(t + 1) * ns / c.nt] {
            let pr = pr as usize;
            for s in 0..hsb {
                *ex.hdc.ptr().add(pr * hsb + s) = *ex.hd.ptr().add(s * mp + pr);
                sums_block(ex.hq.ptr().add(pr * INTER + s * 256), ex.hsx16.ptr().add((pr * hsb + s) * 16), ex.hsx8.ptr().add((pr * hsb + s) * 32));
            }
        }
        barrier(c, 3);
    }
    let s1b = now();
    let s2 = s1b;
    let s2b = s1b;
    // 4. down
    let mark = |ji: usize| {
        // this thread's rows of job ji are written (the non-temporal ones too)
        std::arch::x86_64::_mm_sfence();
        ex.jdone[ji].0.fetch_add(1, Release);
    };
    for (ji, jb) in c.jobs.iter().enumerate() {
        let e = jb.expert as usize;
        let Some((_, _, d0, dr)) = st.slice_rows(e, t) else { mark(ji); continue };
        let Some((p, _)) = st.piece(e, t) else { mark(ji); continue };
        let fmt = st.experts[e].fmt;
        let m = jb.n as usize;
        let lay = mode(fmt).0 as usize;
        if m <= ex.small {
            let p0 = jb.p0 as usize;
            let mut ar = ActRows { xq: [ex.hq.ptr() as *const i8; RMAX], dx: [ex.hdc.ptr() as *const f32; RMAX], sx16: [ex.hsx16.ptr() as *const i16; RMAX], sx8: [ex.hsx8.ptr() as *const i16; RMAX] };
            for k in 0..m {
                let pr = p0 + k;
                ar.xq[k] = ex.hq.ptr().add(pr * INTER);
                ar.dx[k] = ex.hdc.ptr().add(pr * hsb);
                ar.sx16[k] = ex.hsx16.ptr().add(pr * hsb * 16);
                ar.sx8[k] = ex.hsx8.ptr().add(pr * hsb * 32);
            }
            let ta = now();
            gemv_dyn(fmt, m, &MatRows { q: p[4], meta: p[5], rows: dr, nsb: hsb }, &ar, c.out.add(p0 * HID + d0), HID);
            tg += now() - ta;
            mark(ji);
            continue;
        }
        tl.xs.clear();
        tl.ds.clear();
        tl.os.clear();
        for k in 0..m {
            let pr = jb.p0 as usize + k;
            tl.xs.push(hl(lay, 0, pr) as *const u8);
            tl.ds.push(ex.hd.ptr().add(pr) as *const f32);
            tl.os.push(c.out.add(pr * HID + d0));
        }
        let (qs, ms) = (fmt.q_sb(), fmt.meta_sb());
        let nb = dr / OB;
        for blk in 0..nb {
            let ta = now();
            let mr = MatRows { q: p[4].add(blk * OB * hsb * qs), meta: p[5].add(blk * OB * hsb * ms), rows: OB, nsb: hsb };
            tl.tile.unpack(fmt, &mr);
            let tb = now();
            if ex.pf_next && blk + 1 < nb {
                prefetch_l2(p[4].add((blk + 1) * OB * hsb * qs), OB * hsb * qs);
                prefetch_l2(p[5].add((blk + 1) * OB * hsb * ms), OB * hsb * ms);
            }
            gemm(&tl.tile, &tl.xs, &tl.ds, &tl.os, Geo { xstep: mp * 256, dstep: mp, col: blk * OB, nt: true });
            tu += tb - ta;
            tg += now() - tb;
        }
        mark(ji);
    }
    std::arch::x86_64::_mm_sfence();
    let s3 = now();
    ex.t_unpack.fetch_add(tu, Relaxed);
    ex.t_gemm.fetch_add(tg, Relaxed);
    *ex.stamps[t].0.get() = [s0.max(t0), s1, s2, s3, t_in, s1b - tq, s2b];
}
