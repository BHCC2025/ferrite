//! `--engine q4`: Qwen4-35B-A3B (NVFP4) on one DGX Spark. The scheduler here is written against [`Q4Model`] (the
//! fe-q4 model API); `crate::q4mock` is a
//! CPU model with the same cut / snapshot / verify semantics for the tests, `crate::q4fe` the real fe-q4 glue.
//!
//! Lanes (Q4_LANES, the model's slots, 4): one engine thread owns the model. Every iteration runs one batched step
//! over all decoding lanes (each lane's item = its current token plus its MTP drafts) and then one prompt piece of
//! the oldest prefilling lane (Q4_PIECE_BUSY rows, 1024, while others decode; Q4_PIECE rows, 4096, alone).
//!
//! Drafting (Q4_DRAFT=mtp, default when the model has its MTP block; Q4_DRAFTS drafts a step, 3): every request
//! drafts, greedy or sampled, alone or beside others. A verify item's rows are picked one by one exactly as plain
//! decode would pick them (greedy: the argmax; sampled: the request's sampler, row by row, accepting each token
//! before the next row is drawn) and the drafts are kept while they equal those picks, so a request's tokens do not
//! depend on drafting, on the draft count or on the other lanes (verify rows are bit-identical to decode rows: the
//! model's batch-invariance rule). The guard (crate::guard) sees accepted tokens one at a time, as in fnext.rs.
//! Q4_DRAFT=dflash: the DFlash2 block drafter (7 drafts a step; the model's `mtp_draft` gives them) in place of MTP.
//!
//! Prompt cache (Q4_CACHE=1 default; Q4_CACHE=0 off): a prompt is cut at its snapshot points (GenRequest::snapshots:
//! the end of the leading system turns, every reply start; crate::qwen4) and the lane saves a snapshot there (the
//! model's state without the K / V, which stays in the slot: positions are only appended). A request takes the free
//! lane whose cached prompt it shares the longest prefix with, restores the latest snapshot at or below that prefix
//! (and below its own length) and prefills the rest; `cached_tokens` = the restored position. Q4_CACHE_RESTORE=0 keeps
//! the same cuts and snapshots but never restores: the uncached reference a cached reply must equal token for token.
//! Snapshot points are rounded down to SNAP_GRID (32, from position 0; the rest is prefilled again on a resume) and
//! pieces end only at snapshot points, multiples of GRID (256) and the prompt end, so every prompt piece starts on the
//! 32-row grid and the bits of a prompt row depend neither on the piece sizes nor on the cache (the model's chunked GDN
//! is chunk-invariant for cuts on that grid): a cached reply equals the reply of a server with the cache off.
//!
//! Planted faults for the gate suite (Q4_FAULT, never set in serving): `cache-cut` (a resumed prompt is not cut at
//! its next snapshot point), `cache-pos` (a restore resumes one token later than its snapshot), `draft-commit` (a
//! verify keeps one row more than it accepted), `draft-accept` (a draft is accepted without comparing it).
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use anyhow::{Context, Result};

use crate::engine::{Engine, EngineInfo, Finish, FinishReason, GenRequest, SamplingParams, Timings, TokenSink};
use crate::guard::{Act, PhaseGuard};
use crate::sampler::Sampler;

/// One item of a batched step: a slot and its rows (the current token, then drafts).
pub struct Item<'a> {
    pub slot: usize,
    pub rows: &'a [u32],
    /// the f32 logit rows go to the host (a sampled request, or a pick that must avoid stop tokens)
    pub logits: bool,
}

/// What a step gives back for one item.
#[derive(Clone, Debug, Default)]
pub struct ItemOut {
    /// the greedy pick of every row (lowest index of the largest logit)
    pub argmax: Vec<u32>,
    /// every row's logits when the item asked for them, else empty
    pub logits: Vec<Vec<f32>>,
}

/// The model as the scheduler drives it (fe-q4's API; see the module docs).
pub trait Q4Model {
    type Snap;
    fn n_slots(&self) -> usize;
    fn ctx(&self) -> usize;
    fn has_mtp(&self) -> bool;
    fn has_snapshots(&self) -> bool {
        true
    }
    /// most drafts a verify item may carry
    fn max_drafts(&self) -> usize {
        15
    }
    /// MemAvailable after the load (bytes)
    fn mem_available(&self) -> usize;
    fn snap_bytes(&self) -> usize;
    fn reset_slot(&mut self, s: usize) -> Result<()>;
    /// Prompt rows of slot `s` (a cut: the rows' bits depend only on the cuts). The last row's logits when `logits`.
    fn prefill(&mut self, s: usize, toks: &[u32], logits: bool) -> Result<Option<Vec<f32>>>;
    /// One batched step. Every item is a verify of its rows (row 0 = the slot's next token); the scheduler then calls
    /// `commit(slot, n)` for every item with the rows kept (n >= 1).
    fn step(&mut self, items: &[Item]) -> Result<Vec<ItemOut>>;
    fn commit(&mut self, s: usize, n: usize) -> Result<()>;
    /// `commit` of several slots at once (the engine may batch them); on an error no slot's state is trusted.
    fn commit_many(&mut self, c: &[(usize, usize)]) -> Result<()> {
        for &(s, n) in c {
            self.commit(s, n)?;
        }
        Ok(())
    }
    /// For every (slot, tok): `ks[i]` greedy MTP drafts after the slot's sequence followed by `tok`.
    fn mtp_draft(&mut self, items: &[(usize, u32)], ks: &[usize]) -> Result<Vec<Vec<u32>>>;
    /// With two drafters loaded (Q4_DRAFT=both): the MTP block's drafts; `mtp_draft` gives the block drafter's.
    fn mtp_only_draft(&mut self, items: &[(usize, u32)], ks: &[usize]) -> Result<Vec<Vec<u32>>> {
        self.mtp_draft(items, ks)
    }
    /// The slot's state at its current length, without the K / V (which stays in the slot).
    fn snap_save(&mut self, s: usize) -> Result<Self::Snap>;
    /// Back to a snapshot of the same slot (its first `pos` cells unchanged since).
    fn snap_restore(&mut self, s: usize, sn: &Self::Snap) -> Result<()>;
    type Park;
    /// The slot's conversation at its snapshot `sn` with its K / V, restorable on any slot.
    fn park(&mut self, s: usize, sn: &Self::Snap) -> Result<Self::Park>;
    fn unpark(&mut self, s: usize, pk: &Self::Park) -> Result<()>;
    fn park_bytes(&self, pos: usize) -> usize;
    /// A shared K / V pool: (free pages, cells a page, pages); None: the slots own their cells.
    fn kv_pool(&self) -> Option<(usize, usize, usize)> {
        None
    }
    /// Pages slot `s` holds in the shared pool.
    fn kv_held(&self, _s: usize) -> usize {
        0
    }
}

/// Prompt pieces end on multiples of this (absolute positions) or at snapshot points / the prompt end.
pub const GRID: usize = 256;
/// Snapshot points (and so every prompt piece start) lie on multiples of this (absolute positions).
pub const SNAP_GRID: usize = 32;

fn envu(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d)
}
fn envf(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d)
}
fn env_on(k: &str, d: bool) -> bool {
    std::env::var(k).map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")).unwrap_or(d)
}

/// Scheduler settings (environment, read once at start; tests build them directly).
#[derive(Clone, Debug)]
pub struct Cfg {
    pub piece: usize,
    /// Q4_PIECE_BUSY (1024): prompt rows a pass beside decoding lanes. 2026-12-06 A/B on GB10 (4 x 8K / 4 x 32K code):
    /// 256 -> 1024 reads all prompts in 11.3 s instead of 20.9 s and 43.5 s instead of 59.9 s; a decoding lane pauses
    /// up to ~0.4 s (p95 0.37 s, was 0.18 s) while a 30K prompt is read. Bits do not depend on it (pieces end on GRID).
    pub piece_busy: usize,
    pub draft: bool,
    /// which drafter: "mtp" or "dflash" (when `draft`)
    pub drafter: String,
    pub drafts: usize,
    pub cache: bool,
    pub restore: bool,
    /// snapshots a lane keeps: its first (the shared system prompt) and the latest ones
    pub snaps_per_lane: usize,
    /// park pool bytes (Q4_PARK_GB, 16) and the memory that stays available (Q4_PARK_RESERVE_GB, 16)
    pub park: usize,
    pub park_reserve: usize,
    /// copy drafts (fe-copy: what followed the latest longest earlier match of the stream's end) in place of the MTP
    /// drafts when the match is at least `copy_min` tokens long and proposes more rows than the MTP drafts would
    pub copy: bool,
    pub copy_min: usize,
    /// Q4_DRAFT_ADAPT (1, default): a request drafts its recent acceptance (an average) plus 2, up to `drafts`
    /// (A B B A on GB10, DFlash2: prose +17%, thinking prose +13%, tool calls +4.5%, code +0.7%)
    pub adapt: bool,
    /// Q4_VERIFY_ROWS (16; 0: no cap): rows a step verifies over all decoding lanes; each lane drafts at most rows / lanes
    /// - 1 (4 lanes of code: 124.3 -> 128.7 tok/s; no change at 1 and 2 lanes)
    pub verify_rows: usize,
    pub fault: Option<String>,
    pub log_steps: bool,
    /// Q4_COMMIT_MANY (default 1): one commit call for every lane of a step; 0 commits lane by lane
    pub commit_many: bool,
    /// Q4_DRAFT=both: DFlash2 and MTP loaded, each stream drafts with one of them by its recent acceptance: from
    /// DFlash2 to MTP below `auto_down` accepted drafts a step, back above `auto_up` (MTP), at least `auto_dwell`
    /// steps between switches; `auto_flip` > 0 (tests): switch every that many steps
    pub both: bool,
    pub drafts_mtp: usize,
    pub auto_down: f32,
    pub auto_up: f32,
    pub auto_dwell: u32,
    pub auto_flip: u32,
    /// Q4_DRAFT_LANES (0: no limit): above this many decoding lanes only a lane whose recent acceptance (the adapt
    /// average) is at least Q4_DRAFT_EMA drafts (engines whose drafter costs more than it brings back at a full batch
    /// of low-acceptance streams; the drafter keeps its context either way)
    pub draft_lanes: usize,
    pub draft_ema: f32,
}

/// Drafter switches of Q4_DRAFT=both streams since start (tests read it).
pub static SWITCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Cfg {
    pub fn from_env() -> Cfg {
        let draft = std::env::var("Q4_DRAFT").map(|v| v.trim().to_ascii_lowercase()).unwrap_or_else(|_| "mtp".into());
        Cfg {
            piece: (envu("Q4_PIECE", 4096).min(4096) / GRID).max(1) * GRID,
            piece_busy: (envu("Q4_PIECE_BUSY", 1024) / GRID).max(1) * GRID,
            draft: matches!(draft.as_str(), "mtp" | "1" | "on" | "auto" | "dflash" | "both"),
            drafts: envu("Q4_DRAFTS", if draft == "dflash" || draft == "both" { 7 } else { 3 }).clamp(1, 15),
            drafter: if draft == "dflash" || draft == "both" { "dflash".into() } else { "mtp".into() },
            both: draft == "both",
            drafts_mtp: envu("Q4_DRAFTS_MTP", 3).clamp(1, 15),
            auto_down: envf("Q4_AUTO_DOWN", 2.0) as f32,
            auto_up: envf("Q4_AUTO_UP", 2.6) as f32,
            auto_dwell: envu("Q4_AUTO_DWELL", 16) as u32,
            auto_flip: envu("Q4_AUTO_FLIP", 0) as u32,
            draft_lanes: envu("Q4_DRAFT_LANES", 0),
            draft_ema: envf("Q4_DRAFT_EMA", 2.0) as f32,
            cache: env_on("Q4_CACHE", true),
            restore: env_on("Q4_CACHE_RESTORE", true),
            snaps_per_lane: envu("Q4_SNAPS_PER_LANE", 4).max(2),
            park: (envf("Q4_PARK_GB", 16.0) * 1073741824.0) as usize,
            copy: env_on("Q4_COPY", true),
            copy_min: envu("Q4_COPY_MIN", 12).max(fe_copy::MIN_MATCH),
            park_reserve: (envf("Q4_PARK_RESERVE_GB", 16.0) * 1073741824.0) as usize,
            adapt: env_on("Q4_DRAFT_ADAPT", true),
            verify_rows: envu("Q4_VERIFY_ROWS", 16),
            fault: std::env::var("Q4_FAULT").ok().filter(|v| !v.is_empty()),
            log_steps: env_on("Q4_LOG_STEPS", false),
            commit_many: env_on("Q4_COMMIT_MANY", true),
        }
    }

    fn fault(&self, f: &str) -> bool {
        self.fault.as_deref() == Some(f)
    }
}

impl Default for Cfg {
    fn default() -> Cfg {
        Cfg { piece: 2048, piece_busy: 256, draft: true, drafter: "mtp".into(), drafts: 3, cache: true, restore: true, snaps_per_lane: 4, park: 1 << 30, park_reserve: 0, copy: true, copy_min: 12, adapt: false, verify_rows: 0, fault: None, log_steps: false, commit_many: true, both: false, drafts_mtp: 3, auto_down: 2.0, auto_up: 2.6, auto_dwell: 16, auto_flip: 0, draft_lanes: 0, draft_ema: 2.0 }
    }
}

struct Job {
    req: GenRequest,
    sink: TokenSink,
}

pub struct Q4Engine {
    tx: Mutex<Option<mpsc::Sender<Job>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    ctx: usize,
    lanes: usize,
    name: String,
    dead: Arc<Mutex<Option<String>>>,
}

impl Q4Engine {
    /// Start the engine thread: `load` builds the model on it (the CUDA context lives there).
    pub fn start<M, F>(name: &str, cfg: Cfg, load: F) -> Result<Q4Engine>
    where
        M: Q4Model + 'static,
        F: FnOnce() -> Result<M> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(usize, usize), String>>();
        let dead = Arc::new(Mutex::new(None));
        let dead2 = dead.clone();
        let tname = name.to_string();
        let thread = std::thread::Builder::new().name("q4-engine".into()).spawn(move || {
            let ready2 = ready_tx.clone();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                let mut m = load()?;
                let mut s = Sched::new(&m, cfg);
                s.log_start(&m, &tname);
                let _ = ready_tx.send(Ok((m.n_slots(), m.ctx())));
                s.run(&mut m, &rx)
            }));
            if matches!(r, Ok(Ok(()))) {
                tracing::info!("q4 engine: queue closed, model released");
                return;
            }
            let why = match r {
                Ok(Ok(())) => "engine thread ended".to_string(),
                Ok(Err(e)) => format!("engine error: {e:#}"),
                Err(_) => "engine thread panicked".to_string(),
            };
            let _ = ready2.send(Err(why.clone()));
            tracing::error!("q4 engine: {why}");
            *dead2.lock().unwrap() = Some(why);
        })?;
        let (lanes, ctx) = match ready_rx.recv() {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => anyhow::bail!("q4 engine: {e}"),
            Err(_) => anyhow::bail!("q4 engine thread died while loading"),
        };
        Ok(Q4Engine { tx: Mutex::new(Some(tx)), thread: Mutex::new(Some(thread)), ctx, lanes, name: name.to_string(), dead })
    }
}

impl Drop for Q4Engine {
    fn drop(&mut self) {
        drop(self.tx.lock().unwrap().take());
        if let Some(h) = self.thread.lock().unwrap().take() {
            let t0 = Instant::now();
            while !h.is_finished() && t0.elapsed().as_secs() < 30 {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            if h.is_finished() {
                let _ = h.join();
            }
        }
    }
}

impl Engine for Q4Engine {
    fn info(&self) -> EngineInfo {
        EngineInfo { name: self.name.clone(), max_batch: self.lanes, max_context: self.ctx }
    }

    fn submit(&self, req: GenRequest, sink: TokenSink) {
        let job = Job { req, sink };
        let r = match self.tx.lock().unwrap().as_ref() {
            Some(tx) => tx.send(job).map_err(|e| e.0),
            None => Err(job),
        };
        if let Err(job) = r {
            job.sink.finish(Finish::new(FinishReason::Error("the q4 engine is not running".into())));
        }
    }

    fn dead(&self) -> Option<String> {
        self.dead.lock().unwrap().clone()
    }

    /// a verify item of the last token plus drafts must fit the slot
    fn prompt_reserve(&self) -> usize {
        1
    }
}

/// A phase's sampling (crate::guard)
#[derive(Clone, PartialEq)]
struct Mode(SamplingParams);

enum Phase {
    /// next prompt position, snapshot points still ahead (ascending, > pos)
    Prefill { pos: usize, points: Vec<usize> },
    Decode,
}

struct Active {
    job: Job,
    /// pages reserved in a shared K / V pool
    kv_res: usize,
    phase: Phase,
    sampler: Sampler,
    greedy: bool,
    guard: Option<PhaseGuard<Mode>>,
    /// draft for this request
    spec: bool,
    copier: Option<fe_copy::Copier>,
    hist: Vec<u32>,
    /// the next token to feed (not in the slot yet)
    cur: u32,
    /// positions in the slot
    len: usize,
    produced: usize,
    cached: usize,
    force: Option<u32>,
    t0: Instant,
    t_first: f64,
    t_gen: Instant,
    drafted: u64,
    accepted: u64,
    /// recent accepted drafts a step (Q4_DRAFT_ADAPT; of the current drafter)
    ema: f32,
    /// Q4_DRAFT=both: drafting with MTP now (else the block drafter), steps since the last switch
    on_mtp: bool,
    dwell: u32,
    /// of which copy rows: (proposed, accepted)
    copied: u64,
    copy_acc: u64,
    steps: u64,
    how: &'static str,
}

impl Active {
    fn ban(&self) -> bool {
        self.produced < self.job.req.params.min_tokens.max(1)
    }
    fn gone(&self) -> bool {
        self.job.req.cancel.is_cancelled() || self.job.sink.is_closed()
    }
    fn set_mode(&mut self, m: Mode) {
        let mut s = Sampler::new(&m.0, &self.job.req.prompt_ids);
        for &t in &self.hist {
            s.accept(t);
        }
        self.greedy = s.is_plain_greedy();
        self.sampler = s;
    }
    /// the logit rows must come to the host
    fn wants_logits(&self) -> bool {
        !self.greedy || self.ban()
    }
}

/// What the request takes of one offered token (crate::guard order: stop token, limit, guard).
enum Took {
    /// emitted; the guard may have asked for something (already applied)
    Ok,
    Done(FinishReason),
}

fn take(a: &mut Active, t: u32) -> Took {
    let p = &a.job.req.params;
    if a.produced >= p.min_tokens && p.stop_token_ids.contains(&t) {
        return Took::Done(FinishReason::Stop(t));
    }
    a.sampler.accept(t);
    a.hist.push(t);
    a.produced += 1;
    let full = a.produced >= a.job.req.params.max_tokens;
    let act = a.guard.as_mut().map(|g| g.feed(t)).unwrap_or(Act::None);
    if !a.job.sink.send_tokens(vec![t]) || a.job.req.cancel.is_cancelled() {
        return Took::Done(FinishReason::Cancelled);
    }
    if full {
        return Took::Done(FinishReason::Length);
    }
    match act {
        Act::None | Act::Rewind(..) => {}
        Act::End => return Took::Done(FinishReason::Length),
        Act::Force(f) => a.force = Some(f),
        Act::Sampling(m) => a.set_mode(m),
    }
    Took::Ok
}

/// The pick from row `j` of an item, exactly as plain decode picks it.
fn pick(a: &mut Active, out: &ItemOut, j: usize) -> u32 {
    if let Some(f) = a.force.take() {
        return f;
    }
    let ban = a.ban();
    let g = out.argmax[j];
    if a.greedy && !(ban && a.job.req.params.stop_token_ids.contains(&g)) {
        return g;
    }
    let mut lg = out.logits[j].clone();
    if ban {
        for &t in &a.job.req.params.stop_token_ids {
            if let Some(l) = lg.get_mut(t as usize) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
    if a.greedy {
        return crate::sampler::argmax(&lg);
    }
    a.sampler.sample(&mut lg)
}

struct LaneCache<S> {
    /// the prompt of the lane's last request (its snapshots are positions in it)
    toks: Vec<u32>,
    snaps: Vec<(usize, S)>,
}

struct Lane<S> {
    act: Option<Active>,
    cache: LaneCache<S>,
    used: u64,
}

/// A conversation parked off its lane (the park pool): the prompt it came with, the snapshot position it holds.
struct Parked<P> {
    toks: Vec<u32>,
    pos: usize,
    park: P,
    bytes: usize,
    used: u64,
}

pub struct Sched<S, P> {
    cfg: Cfg,
    lanes: Vec<Lane<S>>,
    pool: Vec<Parked<P>>,
    /// bytes the pool may hold (Q4_PARK_GB, at most MemAvailable after the load less Q4_PARK_RESERVE_GB)
    pool_cap: usize,
    pool_bytes: usize,
    queue: VecDeque<Job>,
    clock: u64,
    ctx: usize,
    has_mtp: bool,
    /// most drafts a verify item carries (the model's limit)
    max_rows: usize,
    /// a shared K / V pool: (cells a page, pages). A request reserves pages for its prompt + max_tokens at admission
    /// (it waits in the queue while the reservations of the running ones leave too few); idle lanes give their pages
    /// back (parked first) when a forward needs them.
    kvp: Option<(usize, usize)>,
    /// totals for the log: (proposed, accepted, verify steps)
    pub stats: (u64, u64, u64),
}

/// The end of the next prompt piece from `pos` of a prompt of `n` tokens: up to `rows` rows, ending on the GRID, at the
/// next snapshot point or at the prompt end.
pub fn piece_end(pos: usize, n: usize, rows: usize, points: &[usize]) -> usize {
    let mut e = ((pos / GRID) + (rows / GRID).max(1)) * GRID;
    e = e.min(n);
    if let Some(&p) = points.iter().find(|&&p| p > pos && p < e) {
        e = p;
    }
    e.max(pos + 1).min(n)
}

impl<S, P> Sched<S, P> {
    pub fn new<M: Q4Model<Snap = S, Park = P>>(m: &M, mut cfg: Cfg) -> Sched<S, P> {
        if !m.has_snapshots() && cfg.cache {
            tracing::warn!("q4: the model has no snapshots yet: prompt cache off");
            cfg.cache = false;
        }
        cfg.drafts = cfg.drafts.min(m.max_drafts());
        let pool_cap = if cfg.cache { cfg.park.min(m.mem_available().saturating_sub(cfg.park_reserve)) } else { 0 };
        Sched {
            pool: vec![],
            pool_cap,
            pool_bytes: 0,
            lanes: (0..m.n_slots()).map(|_| Lane { act: None, cache: LaneCache { toks: vec![], snaps: vec![] }, used: 0 }).collect(),
            queue: VecDeque::new(),
            clock: 0,
            ctx: m.ctx(),
            has_mtp: m.has_mtp(),
            max_rows: m.max_drafts(),
            kvp: m.kv_pool().map(|(_, pc, n)| (pc, n)),
            cfg,
            stats: (0, 0, 0),
        }
    }

    fn log_start<M: Q4Model<Snap = S, Park = P>>(&self, m: &M, name: &str) {
        let c = &self.cfg;
        tracing::info!("{name}: {} lanes x {} positions; prompt pieces of {} rows ({} beside decoding lanes); drafting {} ({} drafts a step); prompt cache {}{}; snapshots of {:.0} MiB, {} a lane; MemAvailable after load {:.1} GiB",
            m.n_slots(), m.ctx(), c.piece, c.piece_busy,
            if !(c.draft && m.has_mtp()) { "off" } else if c.drafter == "dflash" { "DFlash2" } else { "MTP" }, c.drafts,
            if c.cache { "on" } else { "off" }, if c.cache && !c.restore { " (Q4_CACHE_RESTORE=0: cuts and snapshots, no resume)" } else { "" },
            m.snap_bytes() as f64 / 1048576.0, c.snaps_per_lane, m.mem_available() as f64 / 1073741824.0);
        tracing::info!("{name}: park pool {:.1} GiB (a 32K conversation parks in {:.2} GiB)", self.pool_cap as f64 / 1073741824.0, m.park_bytes(32768) as f64 / 1073741824.0);
        if let Some(f) = &c.fault {
            tracing::warn!("{name}: PLANTED FAULT Q4_FAULT={f} (tests only)");
        }
    }

    fn run<M: Q4Model<Snap = S, Park = P>>(&mut self, m: &mut M, rx: &mpsc::Receiver<Job>) -> Result<()> {
        loop {
            let busy = self.lanes.iter().any(|l| l.act.is_some());
            if !busy && self.queue.is_empty() {
                match rx.recv() {
                    Ok(j) => self.queue.push_back(j),
                    Err(_) => return Ok(()),
                }
            }
            while let Ok(j) = rx.try_recv() {
                self.queue.push_back(j);
            }
            // queued requests whose client went away
            let mut i = 0;
            while i < self.queue.len() {
                if self.queue[i].req.cancel.is_cancelled() || self.queue[i].sink.is_closed() {
                    let j = self.queue.remove(i).unwrap();
                    j.sink.finish(Finish::new(FinishReason::Cancelled));
                } else {
                    i += 1;
                }
            }
            while !self.queue.is_empty() && self.lanes.iter().any(|l| l.act.is_none()) {
                // a shared K / V pool: the next request waits (in order) until its reservation fits
                if let Some((_, pages)) = self.kvp {
                    let res = self.kv_res_of(self.queue.front().unwrap());
                    let held: usize = self.lanes.iter().filter_map(|l| l.act.as_ref()).map(|a| a.kv_res).sum();
                    if held + res > pages {
                        break;
                    }
                }
                let job = self.queue.pop_front().unwrap();
                self.admit(m, job)?;
            }
            for l in 0..self.lanes.len() {
                if self.lanes[l].act.as_ref().is_some_and(|a| a.gone()) {
                    let a = self.lanes[l].act.take().unwrap();
                    self.finish(a, FinishReason::Cancelled);
                }
            }
            let decoding = self.lanes.iter().any(|l| matches!(l.act.as_ref().map(|a| &a.phase), Some(Phase::Decode)));
            if decoding {
                self.decode_step(m)?;
            }
            // the oldest prefilling lane runs one piece
            let pre = (0..self.lanes.len())
                .filter(|&l| matches!(self.lanes[l].act.as_ref().map(|a| &a.phase), Some(Phase::Prefill { .. })))
                .min_by_key(|&l| self.lanes[l].used);
            if let Some(l) = pre {
                let rows = if decoding { self.cfg.piece_busy } else { self.cfg.piece };
                self.prefill_piece(m, l, rows)?;
            }
        }
    }

    /// Pages a request reserves in a shared K / V pool: its prompt, max_tokens and a verify step (at most the pool).
    fn kv_res_of(&self, job: &Job) -> usize {
        let Some((pc, pages)) = self.kvp else { return 0 };
        let cells = (job.req.prompt_ids.len() + job.req.params.max_tokens + 2 * (self.max_rows + 1)).min(self.ctx);
        cells.div_ceil(pc).min(pages)
    }

    /// Free at least `need` pages of a shared K / V pool: idle lanes (not `keep`) park their conversation and give
    /// their pages back, least recently used first.
    fn kv_reclaim<M: Q4Model<Snap = S, Park = P>>(&mut self, m: &mut M, need: usize, keep: usize) -> Result<()> {
        if self.kvp.is_none() || need == 0 {
            return Ok(());
        }
        loop {
            let free = m.kv_pool().map_or(usize::MAX, |p| p.0);
            if free >= need {
                return Ok(());
            }
            let idle = (0..self.lanes.len()).filter(|&l| l != keep && self.lanes[l].act.is_none() && m.kv_held(l) > 0)
                .min_by_key(|&l| self.lanes[l].used);
            let Some(l) = idle else {
                anyhow::bail!("kv pool: {need} pages needed, {free} free, no idle lane to give pages back");
            };
            tracing::info!("q4: lane {l} gives back {} K / V pages ({need} needed, {free} free)", m.kv_held(l));
            self.park_lane(m, l);
            self.drop_lane(m, l);
        }
    }

    /// Put `job` on a free lane: the lane or parked conversation that resumes it furthest, else the least recently used
    /// free lane (whose conversation is parked first).
    fn admit<M: Q4Model<Snap = S, Park = P>>(&mut self, m: &mut M, job: Job) -> Result<()> {
        let n = job.req.prompt_ids.len();
        if n == 0 || n >= self.ctx {
            job.sink.finish(Finish::new(FinishReason::Error(format!("prompt of {n} tokens does not fit the context {}", self.ctx))));
            return Ok(());
        }
        let prompt = &job.req.prompt_ids;
        let on = self.cfg.cache && self.cfg.restore;
        let lcp = |t: &[u32]| t.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count();
        let resume = |c: &LaneCache<S>| -> usize {
            if !on {
                return 0;
            }
            let k = lcp(&c.toks);
            c.snaps.iter().map(|s| s.0).filter(|&p| p <= k && p < n).max().unwrap_or(0)
        };
        let free: Vec<usize> = (0..self.lanes.len()).filter(|&l| self.lanes[l].act.is_none()).collect();
        let best = free.iter().copied().max_by_key(|&l| (resume(&self.lanes[l].cache), std::cmp::Reverse(self.lanes[l].used))).unwrap();
        let lane_from = resume(&self.lanes[best].cache);
        let pooled = if on {
            (0..self.pool.len()).filter(|&i| self.pool[i].pos < n && lcp(&self.pool[i].toks) >= self.pool[i].pos).max_by_key(|&i| self.pool[i].pos)
        } else {
            None
        };
        let t0 = Instant::now();
        let lru = *free.iter().min_by_key(|&&l| self.lanes[l].used).unwrap();
        let (lane, mut from, how) = match pooled {
            Some(i) if self.pool[i].pos > lane_from => (lru, self.pool[i].pos, "unparked"),
            _ if lane_from > 0 => (best, lane_from, "resumed"),
            _ => (lru, 0, "new"),
        };
        let r: Result<()> = (|| {
            // the lane's own conversation goes to the pool when the lane moves to another one (or back to an earlier point)
            if self.lanes[lane].cache.snaps.last().is_some_and(|s| s.0 > from || how != "resumed") {
                self.park_lane(m, lane);
            }
            if let (Some((pc, _)), "unparked") = (self.kvp, how) {
                // the parked conversation takes pages for its positions (the lane's own go back in unpark)
                self.kv_reclaim(m, from.div_ceil(pc).saturating_sub(m.kv_held(lane)), lane)?;
            }
            match how {
                "unparked" => {
                    let i = pooled.unwrap();
                    let e = self.pool.remove(i);
                    self.pool_bytes -= e.bytes;
                    m.unpark(lane, &e.park).context("unpark")?;
                    let sn = m.snap_save(lane).context("snapshot")?;
                    let c = &mut self.lanes[lane].cache;
                    c.snaps = vec![(from, sn)];
                }
                "resumed" => {
                    let c = &mut self.lanes[lane].cache;
                    let i = c.snaps.iter().position(|s| s.0 == from).unwrap();
                    m.snap_restore(lane, &c.snaps[i].1).context("snapshot restore")?;
                    c.snaps.truncate(i + 1);
                }
                _ => {
                    m.reset_slot(lane).context("slot reset")?;
                    self.lanes[lane].cache.snaps.clear();
                }
            }
            if from > 0 && self.cfg.fault("cache-pos") {
                // PLANTED FAULT: resume one token later than the snapshot (the slot misses a prompt row)
                from += 1;
            }
            Ok(())
        })();
        if let Err(e) = r {
            job.sink.finish(Finish::new(FinishReason::Error(format!("{e:#}"))));
            let _ = m.reset_slot(lane);
            self.lanes[lane].cache = LaneCache { toks: vec![], snaps: vec![] };
            return Ok(());
        }
        self.lanes[lane].cache.toks = prompt.clone();
        let points: Vec<usize> = if self.cfg.cache {
            let mut p: Vec<usize> = job.req.snapshots.iter().map(|&p| p / SNAP_GRID * SNAP_GRID).filter(|&p| p > from && p <= n).collect();
            p.sort_unstable();
            p.dedup();
            if self.cfg.fault("cache-cut") && from > 0 && !p.is_empty() {
                // PLANTED FAULT: a resumed prompt skips its next cut
                p.remove(0);
            }
            p
        } else {
            vec![]
        };
        let (guard, mode) = match PhaseGuard::new(&job.req.params, |q| Mode(q.clone())) {
            Some((g, s)) => (Some(g), s),
            None => (None, Mode(job.req.params.clone())),
        };
        let sampler = Sampler::new(&mode.0, prompt);
        let greedy = sampler.is_plain_greedy();
        let spec = self.cfg.draft && self.has_mtp;
        let copier = (spec && self.cfg.copy).then(|| fe_copy::Copier::new(self.max_rows, self.max_rows));
        self.clock += 1;
        self.lanes[lane].used = self.clock;
        tracing::debug!("q4 {}: lane {lane} {how} at {from} of {n} (admit {:.1} ms)", job.req.id, t0.elapsed().as_secs_f64() * 1e3);
        let kv_res = self.kv_res_of(&job);
        self.lanes[lane].act = Some(Active { job, kv_res, phase: Phase::Prefill { pos: from, points }, sampler, greedy, guard, spec, copier, hist: vec![], cur: 0, len: from,
            produced: 0, cached: from, force: None, t0, t_first: 0.0, t_gen: t0, drafted: 0, accepted: 0, ema: self.cfg.drafts as f32, on_mtp: false, dwell: 0, copied: 0, copy_acc: 0, steps: 0, how });
        Ok(())
    }

    fn prefill_piece<M: Q4Model<Snap = S, Park = P>>(&mut self, m: &mut M, l: usize, rows: usize) -> Result<()> {
        let mut a = self.lanes[l].act.take().unwrap();
        let n = a.job.req.prompt_ids.len();
        let Phase::Prefill { pos, points } = &mut a.phase else { unreachable!() };
        let (pos0, end) = (*pos, piece_end(*pos, n, rows, points));
        let last = end == n;
        let r = match self.kvp {
            // a shared K / V pool: pages for this piece first (idle lanes give theirs back)
            Some((pc, _)) => self.kv_reclaim(m, end.div_ceil(pc).saturating_sub(m.kv_held(l)), l),
            None => Ok(()),
        };
        let r = r.and_then(|_| m.prefill(l, &a.job.req.prompt_ids[pos0..end], last));
        let lg = match r {
            Ok(v) => v,
            Err(e) => {
                tracing::error!("q4 {}: prompt piece {pos0}..{end} on lane {l}: {e:#}", a.job.req.id);
                self.drop_lane(m, l);
                self.finish(a, FinishReason::Error(format!("{e:#}")));
                return Ok(());
            }
        };
        *pos = end;
        a.len = end;
        if points.first() == Some(&end) {
            points.remove(0);
            match m.snap_save(l) {
                Ok(sn) => self.keep_snap(l, end, sn),
                Err(e) => tracing::warn!("q4 {}: snapshot at {end} on lane {l}: {e:#}", a.job.req.id),
            }
        }
        if !last {
            self.lanes[l].act = Some(a);
            return Ok(());
        }
        let mut lg = lg.unwrap_or_default();
        // constrained opening (tool_choice required): one offered sequence, token by token from the model's own logits,
        // each chosen token fed as one more prompt row
        let mut opening = vec![];
        let mut cands: Vec<Vec<u32>> = a.job.req.params.prefix_choices.iter().filter(|c| !c.is_empty()).cloned().collect();
        while !cands.is_empty() && !cands.iter().any(|c| c.len() == opening.len()) {
            let depth = opening.len();
            let mut row = vec![f32::NEG_INFINITY; lg.len()];
            for c in &cands {
                if let Some(x) = lg.get(c[depth] as usize) {
                    row[c[depth] as usize] = *x;
                }
            }
            let t = if a.greedy { crate::sampler::argmax(&row) } else { a.sampler.sample(&mut row) };
            cands.retain(|c| c[depth] == t);
            if cands.is_empty() {
                break;
            }
            opening.push(t);
            match m.prefill(l, &[t], true) {
                Ok(v) => lg = v.unwrap_or_default(),
                Err(e) => {
                    self.drop_lane(m, l);
                    self.finish(a, FinishReason::Error(format!("{e:#}")));
                    return Ok(());
                }
            }
            a.len += 1;
        }
        a.t_first = a.t0.elapsed().as_secs_f64() * 1e3;
        a.t_gen = Instant::now();
        a.phase = Phase::Decode;
        for &t in &opening {
            if let Took::Done(r) = take(&mut a, t) {
                self.finish(a, r);
                return Ok(());
            }
        }
        if !lg.iter().all(|x| x.is_finite()) {
            self.finish(a, FinishReason::Error("the model produced non-finite logits".into()));
            self.drop_lane(m, l);
            return Ok(());
        }
        let out = ItemOut { argmax: vec![crate::sampler::argmax(&lg)], logits: vec![lg] };
        let t = pick(&mut a, &out, 0);
        match take(&mut a, t) {
            Took::Done(r) => self.finish(a, r),
            Took::Ok => {
                // a token the guard forces after this one (`</think>`) replaces the next row's pick (crate::q4::pick)
                a.cur = t;
                self.lanes[l].act = Some(a);
            }
        }
        Ok(())
    }

    /// Park lane `l`'s conversation at its latest snapshot (the pool drops its least recently used entries to make room).
    fn park_lane<M: Q4Model<Snap = S, Park = P>>(&mut self, m: &mut M, l: usize) {
        let Some((pos, sn)) = self.lanes[l].cache.snaps.last() else { return };
        let pos = *pos;
        let toks = &self.lanes[l].cache.toks;
        // already parked (the same prompt prefix at the same point; an entry at another point resumes other prompts)
        if self.pool.iter().any(|e| e.pos == pos && e.toks[..] == toks[..pos]) {
            return;
        }
        let bytes = m.park_bytes(pos);
        if bytes > self.pool_cap {
            return;
        }
        while self.pool_bytes + bytes > self.pool_cap {
            let i = (0..self.pool.len()).min_by_key(|&i| self.pool[i].used).unwrap();
            self.pool_bytes -= self.pool.swap_remove(i).bytes;
        }
        match m.park(l, sn) {
            Ok(park) => {
                self.pool.push(Parked { toks: toks[..pos].to_vec(), pos, park, bytes, used: self.lanes[l].used });
                self.pool_bytes += bytes;
                tracing::debug!("q4: lane {l} parked at {pos} ({:.0} MiB; pool {} conversations, {:.2} GiB)", bytes as f64 / 1048576.0, self.pool.len(), self.pool_bytes as f64 / 1073741824.0);
            }
            Err(e) => tracing::warn!("q4: parking lane {l} at {pos}: {e:#}"),
        }
    }

    /// Keep a snapshot of lane `l` at `pos`: the first and the latest ones (Q4_SNAPS_PER_LANE).
    fn keep_snap(&mut self, l: usize, pos: usize, sn: S) {
        let c = &mut self.lanes[l].cache;
        c.snaps.retain(|s| s.0 < pos);
        c.snaps.push((pos, sn));
        while c.snaps.len() > self.cfg.snaps_per_lane {
            c.snaps.remove(1);
        }
    }

    fn drop_lane<M: Q4Model<Snap = S, Park = P>>(&mut self, m: &mut M, l: usize) {
        let _ = m.reset_slot(l);
        self.lanes[l].cache = LaneCache { toks: vec![], snaps: vec![] };
    }

    /// One batched step over every decoding lane.
    fn decode_step<M: Q4Model<Snap = S, Park = P>>(&mut self, m: &mut M) -> Result<()> {
        let live: Vec<usize> = (0..self.lanes.len()).filter(|&l| matches!(self.lanes[l].act.as_ref().map(|a| &a.phase), Some(Phase::Decode))).collect();
        if let Some((pc, _)) = self.kvp {
            // a shared K / V pool: pages for this step (a verify item and its drafts) before drafting
            let need: usize = live.iter().map(|&l| {
                let a = self.lanes[l].act.as_ref().unwrap();
                (a.len + self.max_rows + 2).min(self.ctx).div_ceil(pc).saturating_sub(m.kv_held(l))
            }).sum();
            if let Err(e) = self.kv_reclaim(m, need, usize::MAX) {
                tracing::error!("q4: decode step over lanes {live:?}: {e:#}");
                for &l in &live {
                    let a = self.lanes[l].act.take().unwrap();
                    self.drop_lane(m, l);
                    self.finish(a, FinishReason::Error(format!("{e:#}")));
                }
                return Ok(());
            }
        }
        let mut rows: Vec<Vec<u32>> = Vec::with_capacity(live.len());
        let mut want = vec![];
        let mut ds = vec![];
        for &l in &live {
            let nl = live.len();
            let a = self.lanes[l].act.as_mut().unwrap();
            // drafts: room in the slot (the item's rows must fit) and in the token budget
            let room = self.ctx.saturating_sub(a.len + 1).min(a.job.req.params.max_tokens.saturating_sub(a.produced + 1));
            // no drafts while a forced token is pending: the first row's pick is the forced token, not the model's
            let dmax = if a.on_mtp { self.cfg.drafts_mtp } else { self.cfg.drafts };
            let mut k = if self.cfg.adapt { (a.ema.ceil() as usize + 2).min(dmax) } else { dmax };
            if self.cfg.verify_rows > 0 {
                k = k.min((self.cfg.verify_rows / nl).saturating_sub(1).max(1));
            }
            let busy = self.cfg.draft_lanes > 0 && nl > self.cfg.draft_lanes && a.ema < self.cfg.draft_ema;
            if busy && a.spec {
                // the average comes back up while the lane does not draft, so a stream whose text turned easier (a
                // reply after its reasoning) tries again after a few steps
                a.ema += 0.03;
            }
            ds.push(if a.spec && a.force.is_none() && !busy { k.min(room) } else { 0 });
            want.push(a.wants_logits());
            rows.push(vec![a.cur]);
        }
        // copy drafts where the stream repeats a long enough earlier stretch; the others draft with MTP
        let mut copied = vec![false; live.len()];
        if self.cfg.copy {
            for (k, &l) in live.iter().enumerate() {
                if ds[k] == 0 {
                    continue;
                }
                let max_rows = self.max_rows;
                let copy_min = self.cfg.copy_min;
                let a = self.lanes[l].act.as_mut().unwrap();
                let room = self.ctx.saturating_sub(a.len + 1).min(a.job.req.params.max_tokens.saturating_sub(a.produced + 1)).min(max_rows);
                let Some(c) = a.copier.as_mut() else { continue };
                c.sync(&a.job.req.prompt_ids, &a.hist);
                let (mut toks, mlen) = c.propose(room);
                // never a copied prompt id outside the vocabulary (bit 31: a picture row of crate::musevis)
                if let Some(i) = toks.iter().position(|&t| t & 0x8000_0000 != 0) {
                    toks.truncate(i);
                }
                if mlen >= copy_min && toks.len() > ds[k] {
                    rows[k].extend(toks);
                    copied[k] = true;
                    ds[k] = 0;
                }
            }
        }
        // one batched MTP chain for every drafting lane (each takes its own count)
        let all: Vec<usize> = (0..live.len()).filter(|&k| ds[k] > 0).collect();
        let probe = env_on("MUSE_STEP_TIME", false);
        let ks_probe = ds.clone();
        let all_probe = all.len();
        let rows_probe: usize = rows.iter().map(|r: &Vec<u32>| r.len()).sum();
        let t_draft = Instant::now();
        // Q4_DRAFT=both: the lanes on MTP draft in a second call
        let (dm, db): (Vec<usize>, Vec<usize>) = all.into_iter().partition(|&k| self.lanes[live[k]].act.as_ref().unwrap().on_mtp);
        for (di, mtp) in [(db, false), (dm, true)] {
            if di.is_empty() {
                continue;
            }
            let items: Vec<(usize, u32)> = di.iter().map(|&k| (live[k], rows[k][0])).collect();
            let ks: Vec<usize> = di.iter().map(|&k| ds[k]).collect();
            match if mtp { m.mtp_only_draft(&items, &ks) } else { m.mtp_draft(&items, &ks) } {
                Ok(v) => {
                    for (&k, d) in di.iter().zip(v) {
                        rows[k].extend(d.into_iter().take(ds[k]));
                    }
                }
                Err(e) => {
                    tracing::warn!("q4: MTP drafts failed ({e:#}); plain decode from here");
                    for &k in &di {
                        self.lanes[live[k]].act.as_mut().unwrap().spec = false;
                    }
                }
            }
        }
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
        let items: Vec<Item> = live.iter().zip(&rows).zip(&want).map(|((&l, r), &w)| Item { slot: l, rows: r, logits: w }).collect();
        let t_step = Instant::now();
        let outs = match m.step(&items) {
            Ok(o) => o,
            Err(e) => {
                tracing::error!("q4: step over lanes {live:?} failed: {e:#}");
                for &l in &live {
                    let a = self.lanes[l].act.take().unwrap();
                    self.drop_lane(m, l);
                    self.finish(a, FinishReason::Error(format!("{e:#}")));
                }
                return Ok(());
            }
        };
        if probe {
            tracing::info!("q4 time: nl={} drafted={} ks={:?} rows={} draft={:.2} ms step={:.2} ms", live.len(), all_probe, ks_probe, rows_probe, draft_ms, t_step.elapsed().as_secs_f64() * 1000.0);
        }
        let mut done = Vec::with_capacity(live.len());
        for (k, &l) in live.iter().enumerate() {
            let mut a = self.lanes[l].act.take().unwrap();
            let r = &rows[k];
            let out = &outs[k];
            let d = r.len() - 1;
            let mut kept = 0;
            let mut fin = None;
            let mut next = a.cur;
            for j in 0..r.len() {
                kept = j + 1;
                if want[k] && out.logits.get(j).is_some_and(|row| !row.iter().all(|x| x.is_finite())) {
                    fin = Some(FinishReason::Error("the model produced non-finite logits".into()));
                    break;
                }
                let t = pick(&mut a, out, j);
                match take(&mut a, t) {
                    Took::Done(rsn) => {
                        fin = Some(rsn);
                        break;
                    }
                    Took::Ok => {}
                }
                let accept = j < d && (t == r[j + 1] || self.cfg.fault("draft-accept"));
                if accept && a.force.is_none() {
                    continue;
                }
                next = t;
                break;
            }
            let accepted = (kept - 1) as u64;
            if copied[k] {
                if let Some(c) = a.copier.as_mut() {
                    c.observe(d, accepted.min(d as u64) as usize);
                }
                a.copied += d as u64;
                a.copy_acc += accepted.min(d as u64);
            }
            a.drafted += d as u64;
            a.accepted += accepted.min(d as u64);
            if d > 0 && !copied[k] {
                a.ema = 0.7 * a.ema + 0.3 * accepted.min(d as u64) as f32;
            }
            if self.cfg.both && a.spec {
                // the drafter of the next step, at a step boundary, with a dwell against flapping
                a.dwell += 1;
                let flip = if self.cfg.auto_flip > 0 {
                    a.dwell >= self.cfg.auto_flip
                } else if a.dwell < self.cfg.auto_dwell {
                    false
                } else if a.on_mtp {
                    a.ema >= self.cfg.auto_up
                } else {
                    a.ema < self.cfg.auto_down
                };
                if flip {
                    a.on_mtp = !a.on_mtp;
                    a.dwell = 0;
                    a.ema = if a.on_mtp { self.cfg.drafts_mtp } else { self.cfg.drafts } as f32;
                    SWITCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if self.cfg.log_steps {
                        eprintln!("q4 step {} lane {l}: drafter {}", a.job.req.id, if a.on_mtp { "MTP" } else { "DFlash2" });
                    }
                }
            }
            a.steps += 1;
            self.stats.0 += d as u64;
            self.stats.1 += accepted.min(d as u64);
            self.stats.2 += 1;
            let keep = if self.cfg.fault("draft-commit") && kept < r.len() { kept + 1 } else { kept };
            done.push((l, a, keep, kept, next, fin));
        }
        // every lane's kept rows in one engine call (Q4_COMMIT_MANY=0: lane by lane)
        let mut failed: Vec<Option<String>> = vec![None; done.len()];
        if self.cfg.commit_many && done.len() > 1 {
            let c: Vec<(usize, usize)> = done.iter().map(|d| (d.0, d.2)).collect();
            if let Err(e) = m.commit_many(&c) {
                for f in failed.iter_mut() {
                    *f = Some(format!("{e:#}"));
                }
            }
        } else {
            for (i, d) in done.iter().enumerate() {
                if let Err(e) = m.commit(d.0, d.2) {
                    failed[i] = Some(format!("{e:#}"));
                }
            }
        }
        for ((l, mut a, keep, kept, next, fin), err) in done.into_iter().zip(failed) {
            if let Some(e) = err {
                tracing::error!("q4 {}: commit on lane {l}: {e}", a.job.req.id);
                self.drop_lane(m, l);
                self.finish(a, FinishReason::Error(e));
                continue;
            }
            let r = &rows[live.iter().position(|&x| x == l).unwrap()];
            a.len += keep;
            if self.cfg.log_steps {
                eprintln!("q4 step {} lane {l} rows {} kept {kept} drafts {:?} -> next {next}", a.job.req.id, r.len(), &r[1..]);
            }
            if let Some(rsn) = fin {
                if matches!(rsn, FinishReason::Error(_)) {
                    self.drop_lane(m, l);
                }
                self.finish(a, rsn);
                continue;
            }
            // a token the guard forces (`</think>`) after `next` is the pick of the next step's first row
            a.cur = next;
            self.lanes[l].act = Some(a);
        }
        Ok(())
    }

    fn finish(&mut self, a: Active, reason: FinishReason) {
        let mut f = Finish::new(reason);
        f.cached_prompt_tokens = a.cached;
        if let Some(g) = &a.guard {
            f.events = g.events();
        }
        let n = a.job.req.prompt_ids.len();
        f.timings = Some(Timings {
            prompt_n: n - a.cached,
            cache_n: a.cached,
            prompt_ms: a.t_first,
            predicted_n: a.produced,
            predicted_ms: if a.produced > 0 { a.t_gen.elapsed().as_secs_f64() * 1e3 } else { 0.0 },
            draft: if a.drafted > 0 { Some((a.drafted, a.accepted)) } else { None },
        });
        tracing::info!("q4 {}: {} at {} of {} prompt tokens, prompt {:.0} ms, {} tokens in {:.0} ms{}", a.job.req.id, a.how, a.cached, n, a.t_first, a.produced,
            a.t_gen.elapsed().as_secs_f64() * 1e3,
            if a.steps > 0 && a.drafted > 0 { format!(", {:.2} tokens a step ({} of {} drafts accepted; copy rows {} of {})", a.produced as f64 / a.steps as f64, a.accepted, a.drafted, a.copy_acc, a.copied) } else { String::new() });
        a.job.sink.finish(f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_end_on_the_grid_points_and_the_end() {
        assert_eq!(piece_end(0, 5000, 2048, &[]), 2048);
        assert_eq!(piece_end(0, 5000, 256, &[]), 256);
        assert_eq!(piece_end(0, 5000, 2048, &[13, 4000]), 13);
        assert_eq!(piece_end(13, 5000, 2048, &[4000]), 2048);
        assert_eq!(piece_end(13, 5000, 256, &[4000]), 256);
        assert_eq!(piece_end(3900, 5000, 2048, &[4000]), 4000);
        assert_eq!(piece_end(4000, 5000, 2048, &[]), 5000);
        assert_eq!(piece_end(4999, 5000, 2048, &[]), 5000);
        assert_eq!(piece_end(4096, 4097, 256, &[4097]), 4097);
    }
}
