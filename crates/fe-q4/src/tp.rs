//! Tensor-parallel decode over three cards (Q4_TP=3; experimental): every card holds a slice of every layer and
//! all cards run every layer, exchanging partial sums after the mixer and after the MoE (k-q4f tp.rs, LL all-reduce
//! through mapped pinned host memory).
//!
//! Split (rank r of n): GDN by key heads (6 / 5 / 5 of 16, their value heads, conv channels, A / dt, out_proj input
//! columns); attention by KV group, layer a's two groups on ranks (a + 1) % 3 and (a + 2) % 3 (heads 0-7 + KV head
//! 0, heads 8-15 + KV head 1; the third rank adds a zero partial), so the K / V cache spreads over every card; routed experts by id (e % n); lm_head by vocabulary thirds (argmax per slice, merged on the host: the
//! largest value, the lowest id on equal values). Replicated: the hc mixers, router, shared expert, indexer, PLE,
//! embedding. Every rank keeps the full streams (same kernels on the same reduced sums: the same bits on every card).
//!
//! The cards are driven by one thread each: rank 0 is the Model the caller holds (the head of the
//! step, DFlash2 drafter, the merged outputs); ranks 1 .. n are Models owned by worker threads that mirror the calls
//! that change state (forward_v, commit, commit_many, reset_slot, snap_restore, unpark). Every forward runs the decode
//! kind (prompt rows too). Snapshots and parks: every rank saves its own state in pinned host memory; rank 0's Snap /
//! Park carries the other ranks' (prompt cache and park pool work as without TP). No MTP, no lm screen under TP.
use std::sync::mpsc;

use anyhow::{Result, anyhow, bail, ensure};
use fe_cuda::{DevPtr, DeviceBuffer, HostBuffer};

use crate::engine::Model;

std::thread_local! {
    /// set by a worker thread before it loads its rank (rank, ranks, each rank's exchange region, exchange floats a slot)
    pub(crate) static RANK: std::cell::Cell<Option<(usize, usize, [u64; 3], usize)>> = const { std::cell::Cell::new(None) };
}

/// Q4_TP_DEBUG=1: every exchange is waited for and logged.
pub fn debug() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("Q4_TP_DEBUG").is_ok_and(|v| v == "1"))
}

/// Q4_TP_ARB: most blocks an exchange launch (default 256; a grid-stride loop past that). Small values let several
/// ranks share one card (development: a waiting rank must leave room for the others' kernels).
pub fn ar_blocks() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("Q4_TP_ARB").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize).max(1))
}

/// Q4_TP: ranks (1 = off).
/// Q4_TP_PROF: 0 off; 1 a line a step: host times of every step (rank 0 own + wait, each worker's forward) and the card
/// time by part (events) of prompt-kind steps (decode steps keep their graphs); 2 the card time by part of decode steps
/// too (they run eager: no graphs, slower); 3 as 1, with a barrier (a 4-float LL exchange in its own words) before every
/// prompt exchange: its time (skew_mix / skew_moe) is the wait for the slowest rank, the exchange after it the transfer.
pub fn prof() -> u8 {
    std::env::var("Q4_TP_PROF").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Receive, spinning first for Q4_TP_SPIN_US (default 3000) microseconds before blocking: a rank's next command (and
/// rank 0's answers) usually come within a step, and a parked thread wakes tens of microseconds late.
pub fn spin_recv<T>(rx: &mpsc::Receiver<T>) -> std::result::Result<T, mpsc::RecvError> {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let us = *US.get_or_init(|| std::env::var("Q4_TP_SPIN_US").ok().and_then(|v| v.parse().ok()).unwrap_or(3000));
    let t0 = std::time::Instant::now();
    loop {
        match rx.try_recv() {
            Ok(v) => return Ok(v),
            Err(mpsc::TryRecvError::Disconnected) => return Err(mpsc::RecvError),
            Err(mpsc::TryRecvError::Empty) => {}
        }
        if t0.elapsed().as_micros() as u64 >= us {
            return rx.recv();
        }
        std::hint::spin_loop();
    }
}

/// Q4_TP_PIN (default on): this thread onto the CPUs next to rank r's card (its PCI device's local_cpulist), so its
/// launches and the pinned host memory it allocates sit on the card's NUMA node. The rank's card is Q4_GPUS[r].
pub fn pin(r: usize) {
    if std::env::var("Q4_TP_PIN").is_ok_and(|v| v == "0") {
        return;
    }
    let ord: i32 = std::env::var("Q4_GPUS").ok().and_then(|v| v.split(',').nth(r).and_then(|x| x.trim().parse().ok())).unwrap_or(r as i32);
    let Ok(bus) = fe_cuda::pci_bus_id(ord) else { return };
    let p = format!("/sys/bus/pci/devices/{}/local_cpulist", bus.to_lowercase());
    let Ok(list) = std::fs::read_to_string(&p) else { return };
    let mut cpus = vec![];
    for part in list.trim().split(',') {
        let mut it = part.split('-').filter_map(|x| x.trim().parse::<usize>().ok());
        match (it.next(), it.next()) {
            (Some(a), Some(b)) => cpus.extend(a..=b),
            (Some(a), None) => cpus.push(a),
            _ => {}
        }
    }
    if cpus.is_empty() {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in &cpus {
            libc::CPU_SET(c, &mut set);
        }
        let ok = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0;
        eprintln!("q4: Q4_TP rank {r}: thread on CPUs {} (card {bus}){}", list.trim(), if ok { "" } else { ": sched_setaffinity failed" });
    }
}

/// This thread's CPU set (to put it back after a temporary pin).
pub fn affinity() -> Option<libc::cpu_set_t> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        (libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0).then_some(set)
    }
}

pub fn set_affinity(set: &libc::cpu_set_t) {
    unsafe {
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), set);
    }
}

/// u32 words of rank r's exchange region: its LL / bulk slots of both parities (2 x 2 nmax), its bulk flags of both
/// parities (2 x flags_max) and its Q4_TP_PROF=3 barrier words of both parities (2 x 64), rounded up to whole 4 KiB pages.
pub fn region_words(nmax: usize) -> usize {
    (4 * nmax + 2 * flags_max(nmax) + 128).div_ceil(1024) * 1024
}

/// Q4_TP_RS (default on; 0 = the bulk all-read): prompt-row exchanges as reduce-scatter + all-gather (k-q4f
/// q4t_ar_rs: the same sums, the same bits, a third less to read a card).
pub fn rs() -> bool {
    static R: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *R.get_or_init(|| !std::env::var("Q4_TP_RS").is_ok_and(|v| v == "0"))
}

/// Q4_TP_SKEW=1: a prompt piece runs as two halves one layer apart on two streams (a second workspace and a second
/// set of exchange regions): one half's exchanges overlap the other half's kernels. The halves cut on the 32-row grid,
/// so the rows are those of two pieces in a row: the same bits.
pub fn skew() -> bool {
    std::env::var("Q4_TP_SKEW").is_ok_and(|v| v == "1")
}

/// Q4_TP_NUMA (default on): rank r's exchange region (what rank r writes; the other ranks read it) is allocated while
/// this thread is pinned next to rank r's card, so its pages sit on that card's NUMA node and the exchange traffic is
/// spread over the cards' nodes. 0: every region on rank 0's node (one node takes every write and every read).
pub fn numa() -> bool {
    !std::env::var("Q4_TP_NUMA").is_ok_and(|v| v == "0")
}

/// The NUMA node holding the page at p (move_pages query), -1 if unknown.
pub fn page_node(p: *const u32) -> i32 {
    let mut pages = [p as *mut libc::c_void];
    let mut status = [-1i32];
    let r = unsafe { libc::syscall(libc::SYS_move_pages, 0, 1usize, pages.as_mut_ptr(), std::ptr::null::<i32>(), status.as_mut_ptr(), 0) };
    if r == 0 { status[0] } else { -1 }
}

/// u32 flags a (rank, parity) of the bulk exchange (chunks of k-q4f BULK_CH = 4096 floats).
pub fn flags_max(nmax: usize) -> usize {
    nmax / 4096 + 64
}

/// Q4_TP_BULK: steps of at least this many rows exchange with the bulk protocol (same sums, same bits; default 32).
pub fn bulk_rows() -> usize {
    std::env::var("Q4_TP_BULK").ok().and_then(|v| v.parse().ok()).unwrap_or(32)
}

/// The smallest of every rank's v (each of the n ranks of this process calls it once, in the same place of its load):
/// a decision every rank must make the same (the K / V pages of Q4_KV_PAGES=auto). Fails after 600 s without all.
pub fn agree_min(n: usize, v: usize) -> Result<usize> {
    use std::sync::{Condvar, Mutex};
    // (generation, arrived, running min, the last result)
    static AG: Mutex<(u64, usize, usize, usize)> = Mutex::new((0, 0, 0, 0));
    static CV: Condvar = Condvar::new();
    let mut g = AG.lock().unwrap_or_else(|e| e.into_inner());
    let g0 = g.0;
    g.2 = if g.1 == 0 { v } else { g.2.min(v) };
    g.1 += 1;
    if g.1 == n {
        g.3 = g.2;
        g.1 = 0;
        g.0 += 1;
        CV.notify_all();
        return Ok(g.3);
    }
    let t0 = std::time::Instant::now();
    loop {
        let (ng, _) = CV.wait_timeout(g, std::time::Duration::from_secs(5)).unwrap_or_else(|e| e.into_inner());
        g = ng;
        if g.0 != g0 {
            return Ok(g.3);
        }
        if t0.elapsed().as_secs() > 600 {
            g.1 -= 1;
            anyhow::bail!("Q4_TP: the ranks did not all reach the K / V sizing in 600 s");
        }
    }
}

pub fn ranks() -> usize {
    std::env::var("Q4_TP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1)
}

/// The slice of rank r of n: key heads [k0, k1) of gk (value heads scale by gv / gk), attention heads [h0, h1) with KV
/// head kv (None: no attention on this rank), vocabulary rows [v0, v1).
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub rank: usize,
    pub n: usize,
    pub k0: usize,
    pub k1: usize,
    n_head: usize,
    n_kv: usize,
    pub v0: usize,
    pub v1: usize,
}

impl Slice {
    pub fn new(rank: usize, n: usize, gk: usize, n_head: usize, n_kv: usize, vocab: usize) -> Result<Slice> {
        ensure!(n >= 2 && n <= 3 && rank < n, "Q4_TP: 2 or 3 ranks");
        // key heads: the first gk % n ranks take one more
        let (q, m) = (gk / n, gk % n);
        let k0 = rank * q + rank.min(m);
        let k1 = k0 + q + (rank < m) as usize;
        ensure!(n_kv <= n && n_head % n_kv == 0, "Q4_TP: {n_kv} KV heads over {n} ranks");
        let vs = vocab.div_ceil(n).next_multiple_of(64);
        let v0 = (rank * vs).min(vocab);
        let v1 = ((rank + 1) * vs).min(vocab);
        Ok(Slice { rank, n, k0, k1, n_head, n_kv, v0, v1 })
    }

    /// The attention heads of this rank in the a-th attention layer: (h0, h1, KV head), None = none (a zero partial).
    /// The n_kv KV groups of layer a sit on the n_kv ranks from (a + 1) % n on, so every rank holds K / V of some
    /// layers (3 ranks, 10 layers: rank 0 6 groups, ranks 1 and 2 7 each; rank 0 also holds the whole lm_head and the
    /// drafter) and every rank runs the same share of attention.
    pub fn attn(&self, a: usize) -> Option<(usize, usize, usize)> {
        let s = (a + 1) % self.n;
        let g = (self.rank + self.n - s) % self.n;
        (g < self.n_kv).then(|| { let h = self.n_head / self.n_kv; (g * h, g * h + h, g) })
    }
}

/// A rank's exchange state.
pub struct Tp {
    pub sl: Slice,
    /// mapped pinned host memory, a region a writer rank (region_words; owned by rank 0): slots (parity) of 2 nmax u32
    /// LL words, then the bulk flags (parity)
    pub bases: [DevPtr; 3],
    pub nmax: usize,
    pub(crate) host: Vec<HostBuffer<u32>>,
    /// the card's SMs (q4t_ar_rs: its grid stays within the blocks resident at once)
    pub sms: usize,
    /// the step tag (epoch << 8) on the card, read by every exchange kernel (graphs replay it)
    pub tag: DeviceBuffer<u32>,
    pub epoch: u32,
    /// the MoE partial / reduced sums [rows_max][d], a zero partial (rank without attention), the argmax values
    pub part: DeviceBuffer<f32>,
    pub red: DeviceBuffer<f32>,
    pub zero: DeviceBuffer<f32>,
    pub vals: DeviceBuffer<f32>,
    /// Q4_TP_PROF=3: the barrier's 4 floats
    pub bar: DeviceBuffer<f32>,
    /// this step's head on this rank: per logit row (global id, value), the copied logit rows of this slice
    pub out_ids: Vec<u32>,
    pub out_vals: Vec<f32>,
    pub out_logits: Vec<f32>,
    /// rank 0: the workers
    pub workers: Vec<Worker>,
    /// Q4_TP_PROF (tp::prof): the step's marks
    pub prof: u8,
    pub(crate) evs: Vec<fe_cuda::Event>,
    pub(crate) marks: std::cell::RefCell<Vec<&'static str>>,
    pub(crate) parts: Vec<(&'static str, f64)>,
}

pub struct Worker {
    tx: mpsc::Sender<Cmd>,
    rx: mpsc::Receiver<Result<Out>>,
    h: Option<std::thread::JoinHandle<()>>,
}

/// A borrowed value handed to a worker for one command: rank 0 waits for every answer before it returns, so the
/// value outlives the use (snapshots and parks of the worker ranks live inside rank 0's Snap / Park).
pub struct Ptr<T>(pub *const T);
unsafe impl<T> Send for Ptr<T> {}

pub enum Cmd {
    /// pf: the prompt kind (rank 0 forward_pf): every rank must run the same kernels' kind
    /// skew: rank 0 runs this step as two skewed halves (Q4_TP_SKEW), so every rank does
    Forward { items: Vec<(usize, Vec<u32>, bool)>, logit_rows: Vec<usize>, ids_only: bool, copy: Vec<usize>, pf: bool, skew: bool },
    Commit(usize, usize),
    CommitMany(Vec<(usize, usize)>),
    Reset(usize),
    SnapSave(usize),
    SnapRestore(usize, Ptr<crate::snap::Snap>),
    Park(usize, Ptr<crate::snap::Snap>),
    Unpark(usize, Ptr<crate::snap::Park>),
    /// snapshot bytes (None) or park bytes of pos positions (Some(pos))
    Bytes(Option<usize>),
    /// the indexer pick capture of the dump (Model::idx_cap): Some(from) starts it, None ends it and returns the picks
    IdxCap(Option<usize>),
    Stop,
}

/// A worker's answer: for a forward, its head slice (vocabulary rows v0 .. v0 + nv): per logit row the argmax (global
/// id) and its value (ids_only), the copied / all logit rows of the slice [rows][nv].
#[derive(Default)]
pub struct Out {
    pub ids: Vec<u32>,
    pub vals: Vec<f32>,
    pub logits: Vec<f32>,
    pub v0: usize,
    pub nv: usize,
    /// Q4_TP_PROF: this rank's forward wall time (ms) and its card time by part (ms)
    pub ms: f64,
    pub parts: Vec<(&'static str, f64)>,
    pub snap: Option<crate::snap::Snap>,
    pub park: Option<crate::snap::Park>,
    pub bytes: usize,
    /// Cmd::IdxCap(None): this rank's captured indexer picks (attention layer -> (position, groups))
    pub idx: Option<std::collections::BTreeMap<usize, Vec<(u32, Vec<i32>)>>>,
}

impl Tp {
    pub fn new(sl: Slice, bases: [u64; 3], nmax: usize, sms: usize, rows_max: usize, d: usize, logit_rows_max: usize) -> Result<Tp> {
        Ok(Tp { sl, bases: bases.map(DevPtr), nmax, host: vec![], sms, tag: DeviceBuffer::zeroed(1)?, epoch: 0,
            part: DeviceBuffer::zeroed(rows_max * d)?, red: DeviceBuffer::zeroed(rows_max * d)?,
            zero: DeviceBuffer::zeroed(rows_max * d)?, vals: DeviceBuffer::zeroed(logit_rows_max.max(1))?, bar: DeviceBuffer::zeroed(8)?,
            out_ids: vec![], out_vals: vec![], out_logits: vec![], workers: vec![], prof: prof(),
            evs: if prof() >= 1 { (0..256).map(|_| fe_cuda::Event::new().map_err(anyhow::Error::from)).collect::<Result<_>>()? } else { vec![] },
            marks: Default::default(), parts: vec![] })
    }

    /// Where rank r's LL words of parity p go (u32 offset into the exchange).
    pub fn slot(&self, r: usize, p: usize) -> DevPtr {
        self.bases[r].add::<u32>(p * 2 * self.nmax)
    }

    /// Rank r's Q4_TP_PROF=3 barrier words of parity p (LL words, after the flags).
    pub fn bslot(&self, r: usize, p: usize) -> DevPtr {
        self.bases[r].add::<u32>(4 * self.nmax + 2 * flags_max(self.nmax) + p * 64)
    }

    /// The bulk exchange's chunk flags of rank r, parity p (after every slot, in their own area: no LL word is ever
    /// read as a flag).
    pub fn fslot(&self, r: usize, p: usize) -> DevPtr {
        self.bases[r].add::<u32>(4 * self.nmax + p * flags_max(self.nmax))
    }

    /// A new step: the next epoch's tag to the card (before any exchange kernel of the step runs).
    pub fn next_step(&mut self) -> Result<()> {
        self.epoch = (self.epoch + 1) & 0x00ff_ffff;
        if self.epoch == 0 {
            self.epoch = 1;
        }
        fe_cuda::memcpy_htod(self.tag.ptr(), &[self.epoch << 8])?;
        Ok(())
    }

    pub fn send(&self, c: impl Fn() -> Cmd) -> Result<()> {
        self.send_each(|_| c())
    }

    /// A command for each worker (rank i + 1).
    pub fn send_each(&self, c: impl Fn(usize) -> Cmd) -> Result<()> {
        for (i, w) in self.workers.iter().enumerate() {
            w.tx.send(c(i)).map_err(|_| anyhow!("Q4_TP: a worker is gone"))?;
        }
        Ok(())
    }

    /// Every worker's answer to the last command (all are read, the first error is returned).
    pub fn collect(&self) -> Result<Vec<Out>> {
        let mut v = vec![];
        let mut err = None;
        for (i, w) in self.workers.iter().enumerate() {
            match spin_recv(&w.rx) {
                Ok(Ok(o)) => v.push(o),
                Ok(Err(e)) => { err.get_or_insert(e.context(format!("Q4_TP rank {}", i + 1))); }
                Err(_) => { err.get_or_insert(anyhow!("Q4_TP: rank {} is gone", i + 1)); }
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(v),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.tx.send(Cmd::Stop);
        if let Some(h) = self.h.take() {
            let _ = h.join();
        }
    }
}

/// Start the worker ranks 1 .. n (each loads its Model on its own thread); returns them once all are loaded.
pub fn start_workers(n: usize, bases: [u64; 3], nmax: usize, dir: &std::path::Path, slots: usize, ctx: usize, rows_max: usize,
    logit_rows_max: usize) -> Result<Vec<Worker>> {
    let mut ws = vec![];
    for r in 1..n {
        let (tx, crx) = mpsc::channel::<Cmd>();
        let (otx, rx) = mpsc::channel::<Result<Out>>();
        let dir = dir.to_path_buf();
        let h = std::thread::Builder::new().name(format!("q4-tp{r}")).spawn(move || {
            RANK.with(|c| c.set(Some((r, n, bases, nmax))));
            let mut m = match Model::load_with(&dir, slots, ctx, rows_max, logit_rows_max, Some(false)) {
                Ok(m) => {
                    let _ = otx.send(Ok(Out::default()));
                    m
                }
                Err(e) => {
                    let _ = otx.send(Err(e.context(format!("Q4_TP rank {r}: load"))));
                    return;
                }
            };
            pin(r);
            while let Ok(c) = spin_recv(&crx) {
                if debug() {
                    eprintln!("q4 tp: rank {r} command {}", match &c { Cmd::Forward { .. } => "forward", Cmd::Commit(..) => "commit",
                        Cmd::CommitMany(_) => "commit_many", Cmd::Reset(_) => "reset", Cmd::SnapSave(_) => "snap_save",
                        Cmd::SnapRestore(..) => "snap_restore", Cmd::Park(..) => "park", Cmd::Unpark(..) => "unpark",
                        Cmd::Bytes(_) => "bytes", Cmd::IdxCap(_) => "idx_cap", Cmd::Stop => "stop" });
                }
                let r = match c {
                    Cmd::Stop => break,
                    Cmd::Forward { items, logit_rows, ids_only, copy, pf, skew } =>
                        m.tp_worker_forward(&items, &logit_rows, ids_only, copy, pf, skew),
                    Cmd::Commit(s, k) => m.commit(s, k).map(|_| Out::default()),
                    Cmd::CommitMany(v) => m.commit_many(&v).map(|_| Out::default()),
                    Cmd::Reset(s) => m.reset_slot(s).map(|_| Out::default()),
                    Cmd::SnapSave(s) => m.snap_save(s).map(|sn| Out { snap: Some(sn), ..Default::default() }),
                    Cmd::SnapRestore(s, p) => m.snap_restore(s, unsafe { &*p.0 }).map(|_| Out::default()),
                    Cmd::Park(s, p) => m.park(s, unsafe { &*p.0 }).map(|pk| Out { park: Some(pk), ..Default::default() }),
                    Cmd::Unpark(s, p) => m.unpark(s, unsafe { &*p.0 }).map(|_| Out::default()),
                    Cmd::Bytes(pos) => Ok(Out { bytes: pos.map_or_else(|| m.snap_bytes(), |p| m.park_bytes(p)), ..Default::default() }),
                    Cmd::IdxCap(Some(from)) => {
                        m.idx_cap = Some((from, Default::default()));
                        Ok(Out::default())
                    }
                    Cmd::IdxCap(None) => Ok(Out { idx: m.idx_cap.take().map(|x| x.1), ..Default::default() }),
                };
                if otx.send(r).is_err() {
                    break;
                }
            }
        })?;
        ws.push(Worker { tx, rx, h: Some(h) });
    }
    Ok(ws)
}

/// Wait for every worker's load.
pub fn wait_loaded(ws: &[Worker]) -> Result<()> {
    for (i, w) in ws.iter().enumerate() {
        match w.rx.recv() {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => bail!("Q4_TP: rank {} died while loading", i + 1),
        }
    }
    Ok(())
}
