//! `--engine inks`: Inkling-2-Small (crates/fe-inks) on two DGX Sparks. This process is TP rank 0 and the server; rank 1
//! (`inks-follow`, started on the peer by tools/serve-inks-tp2.sh through tools/tp2.sh) replays its model calls
//! (fe_inks::follow). FE_TP_WORLD=1 serves on one machine (when it holds the whole model).
//!
//! Lanes (INKS_LANES, 4): every lane is a sequence of the model with its own caches and prompt cache; one engine thread
//! runs one forward at a time, which carries one row of every decoding lane and a chunk of one prefilling lane (the
//! oldest): INKS_LANE_PREFILL_ROWS rows (256) while others decode, a full chunk (INKS_CHUNK, 2048) otherwise. Each
//! lane's rows have the bits of the same rows run alone. Requests take lanes in arrival order: the free lane whose
//! prompt cache resumes the longest prefix, or a parked conversation that resumes further (it is mapped back into the
//! least recently used free lane), else the least recently used free lane, whose conversation is parked (or dropped).
//!
//! Prompt cache (INKS_PCACHE=0 turns it off): fe_inks::pcache. Snapshots at the prompt end - 1 and every
//! INKS_PCACHE_EVERY positions (8192); INKS_PCACHE_GB of snapshots (1). The park pool holds INKS_PARK_GB of K / V
//! (4; 0 = off): a conversation a lane gives up keeps its K / V memory (unmapped, no copy) and its newest snapshot.
//!
//! Memory: full-attention K / V is mapped as a lane grows. A request may take (prompt + max_tokens, capped by the
//! context) positions; it starts when that fits next to the other lanes' and the parked K / V in the K / V budget
//! (INKS_KV_GB; default: MemAvailable after the load, the smaller of the two ranks, less the snapshot pool and
//! INKS_RESERVE_GB, 4). Parked conversations, then idle lanes' conversations go first; with every other lane idle a
//! request always starts.
//!
//! Sampling on rank 0's host from the softcapped logits (a table of the softcap of every bf16 value, no tanh per
//! logit): greedy requests take the lowest index of the largest one (Model::pick_greedy), sampled ones the softcapped f32 row
//! (Model::logits) through `crate::sampler`.
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use fe_inks::follow::Seg;
use fe_inks::model::{Model, Opts};

use fe_inks::pcache::{Begin, PCache};

use crate::engine::{Engine, EngineInfo, Finish, FinishReason, GenRequest, Timings, TokenSink};
use crate::sampler::Sampler;

struct Job {
    req: GenRequest,
    sink: TokenSink,
}

pub struct InksEngine {
    tx: Mutex<Option<mpsc::Sender<Job>>>,
    /// the engine thread: joined on drop, so the process exits only after the model is torn down (rank 1 told to stop,
    /// the fabric and the CUDA context closed); exiting beside a live engine thread crashed rank 0 at shutdown
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    ctx: usize,
    lanes: usize,
    dead: Arc<Mutex<Option<String>>>,
}

fn env_usize(n: &str, d: usize) -> usize {
    std::env::var(n).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d)
}
fn env_f64(n: &str, d: f64) -> f64 {
    std::env::var(n).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d)
}
fn env_on(n: &str, d: bool) -> bool {
    std::env::var(n).map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")).unwrap_or(d)
}
const GIB: f64 = 1073741824.0;

impl InksEngine {
    /// Load rank 0 (FE_TP_RANK / FE_TP_WORLD / FE_TP_ADDR as tools/tp2.sh sets them; one rank without them) and start the
    /// engine thread. `ctx` = context window of a lane.
    pub fn start(pack: PathBuf, ctx: usize) -> Result<InksEngine> {
        let world = env_usize("FE_TP_WORLD", 1);
        let rank = env_usize("FE_TP_RANK", 0);
        anyhow::ensure!(rank == 0, "the server is TP rank 0 (FE_TP_RANK={rank}); rank 1 runs inks-follow");
        let addr = if world > 1 {
            std::env::var("FE_TP_ADDR").ok().filter(|a| !a.is_empty()).ok_or_else(|| anyhow::anyhow!(
                "TP2 needs rank 0's fabric address in FE_TP_ADDR=<host>:<port> (tools/serve-inks-tp2.sh sets it through tools/tp2.sh)"))?
        } else {
            String::new()
        };
        let opts = Opts::from_env(ctx);
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let dead = Arc::new(Mutex::new(None));
        let dead2 = dead.clone();
        let thread = std::thread::Builder::new().name("inks-engine".into()).spawn(move || {
            let ready2 = ready_tx.clone();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                fe_inks::model::with_served(&pack, rank, world, &addr, opts, |m| {
                    let mut s = Sched::new(m);
                    s.log_start(m);
                    let _ = ready_tx.send(Ok(()));
                    s.run(m, &rx)
                })
            }));
            if matches!(r, Ok(Ok(()))) {
                // the queue closed: the server is shutting down
                tracing::info!("inks engine: queue closed, model released");
                return;
            }
            let why = match r {
                Ok(Ok(())) => "engine thread ended".to_string(),
                Ok(Err(e)) => format!("engine error: {e:#}"),
                Err(_) => "engine thread panicked".to_string(),
            };
            // a load error reaches start() (the receiver is gone once it was ready)
            let _ = ready2.send(Err(why.clone()));
            tracing::error!("inks engine: {why}");
            *dead2.lock().unwrap() = Some(why);
        })?;
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => anyhow::bail!("inks engine: {e}"),
            Err(_) => anyhow::bail!("inks engine thread died while loading"),
        }
        Ok(InksEngine { tx: Mutex::new(Some(tx)), thread: Mutex::new(Some(thread)), ctx, lanes: opts.lanes, dead })
    }
}

impl Drop for InksEngine {
    fn drop(&mut self) {
        // closing the queue ends the engine loop; then wait (bounded) for the model teardown
        drop(self.tx.lock().unwrap().take());
        if let Some(h) = self.thread.lock().unwrap().take() {
            let t0 = Instant::now();
            while !h.is_finished() && t0.elapsed().as_secs() < 30 {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            if h.is_finished() {
                let _ = h.join();
                tracing::info!("inks engine: stopped ({:.1} s)", t0.elapsed().as_secs_f64());
            } else {
                tracing::warn!("inks engine: still tearing down after 30 s, exiting anyway");
            }
        }
    }
}

impl Engine for InksEngine {
    fn info(&self) -> EngineInfo {
        EngineInfo { name: "inks (Inkling-2-Small)".into(), max_batch: self.lanes, max_context: self.ctx }
    }

    fn submit(&self, req: GenRequest, sink: TokenSink) {
        let job = Job { req, sink };
        let r = match self.tx.lock().unwrap().as_ref() {
            Some(tx) => tx.send(job).map_err(|e| e.0),
            None => Err(job),
        };
        if let Err(job) = r {
            job.sink.finish(Finish::new(FinishReason::Error("the inks engine is not running".into())));
        }
    }

    fn dead(&self) -> Option<String> {
        self.dead.lock().unwrap().clone()
    }

    fn accepts_images(&self) -> bool {
        true
    }
}

enum Phase {
    Prefill { pos: usize, marks: Vec<usize>, mi: usize },
    Decode,
}

struct Act {
    job: Job,
    n: usize,
    from: usize,
    /// positions the lane has run
    len: usize,
    /// K / V bytes this request may take (prompt + max_tokens, capped by the context)
    need: usize,
    phase: Phase,
    sampler: Sampler,
    greedy: bool,
    generated: usize,
    cur: u32,
    t0: Instant,
    prompt_ms: f64,
    t1: Instant,
    restore_ms: f64,
    snaps: usize,
    snap_ms: f64,
    how: &'static str,
    /// drafting with the model's draft head (alone on the server, greedy, prefilled from position 0)
    spec: bool,
    /// draft tokens proposed and accepted so far (None: the request never drafted)
    drafts: Option<(u64, u64)>,
    spec_passes: u64,
    /// drafting wall time (ms) and tokens it produced, for the break-even rule
    spec_ms: f64,
    spec_tokens: u64,
    /// the draft policy (fe_inks::spec, run on rank 0 only; its decisions reach rank 1 in the calls)
    pol: Option<fe_inks::spec::Policy>,
    /// plain rows left in the policy's current plain stretch
    plain_left: usize,
    /// copy drafts (INKS_COPY, on by default; rank 0 only): the suffix index over prompt + reply, and the reply so far
    copier: Option<fe_copy::Copier>,
    reply: Vec<u32>,
}

impl Act {
    fn timings(&self) -> Timings {
        Timings { prompt_n: self.n - self.from, cache_n: self.from, prompt_ms: self.prompt_ms, predicted_n: self.generated,
            predicted_ms: if self.generated > 0 { self.t1.elapsed().as_secs_f64() * 1e3 } else { 0.0 }, draft: self.drafts }
    }
    fn fin(&self, reason: FinishReason) -> Finish {
        Finish { reason, cached_prompt_tokens: self.from, timings: Some(self.timings()), events: Default::default() }
    }
    fn gone(&self) -> bool {
        self.job.req.cancel.is_cancelled() || self.job.sink.is_closed()
    }
}

#[derive(Default)]
struct Lane {
    act: Option<Act>,
    used: u64,
}

struct Sched {
    lanes: Vec<Lane>,
    pc: PCache,
    queue: VecDeque<Job>,
    clock: u64,
    budget: usize,
    per_pos: usize,
    pre_rows: usize,
    /// the final logit softcap (INKS_PICK_CHECK)
    softcap: f32,
    /// draft contexts started (a snapshot's draft part is usable only for the current one)
    draft_epoch: u64,
    /// a plain one-lane decode step (ms): an average of measured steps, INKS_DRAFT_PLAIN_MS (35) until one is measured
    plain_ms: f64,
    /// INKS_SPEC_LOG=1: the drafting steps on rank 0 log
    spec_log: bool,
    /// INKS_COPY (1): a drafting request also verifies copy drafts (what followed the latest longest earlier match of its
    /// last tokens in prompt + reply) when the policy prefers them; 0: the draft head only
    copy_on: bool,
    /// INKS_PICK=raw (opt-in): greedy picks are the argmax of the raw bf16 row (an output change where the softcap rounds two
    /// values together); default: the softcapped rule through the table (Model::pick_greedy, no output change)
    pick_raw: bool,
    /// INKS_PICK_CHECK=1: every greedy pick is also computed as before (the row softcapped with tanh, then the argmax);
    /// disagreements are counted and logged
    pick_check: bool,
    pick_checked: u64,
    pick_differ: u64,
    /// INKS_STAGES=1: a request's prefill timed by engine stage on rank 0 (each stage synced: slower; diagnostics only)
    stages: bool,
    /// INKS_DRAFT_GUARD (0; a fallback, off while the draft policy decides): a request stops drafting when, after 4 passes, it produces tokens slower than plain decode would
    draft_guard: bool,
    ctx: usize,
    cap: usize,
    /// image input (rank 0): the vision tower and the row cache
    images: fe_inks::images::Images,
}

/// Prompt rows of one forward run on the prompt kernels only above this many rows (fe-exl3 / fe-moe switch to their
/// decode path at FE_PROMPT_ROWS, 64), and the two paths are equal to fp32 tolerance, not bitwise.
const SMALL_ROWS: usize = 64;
/// Prompt chunks end on multiples of this many positions (absolute, from position 0), whatever the chunk size beside
/// decoding lanes: a prompt's rows then see the same cuts alone, beside other lanes, fresh or resumed from the cache.
const GRID: usize = 256;

/// The end of the next prompt chunk from `pos` of a prompt of `n` tokens: at most `rows` rows (a multiple of GRID) and
/// `room` rows in the pass, on the absolute GRID, at the next snapshot mark (`mark`, itself on the grid or the prompt
/// end), and never leaving a tail or starting a chunk of SMALL_ROWS rows or fewer when it can be avoided (those rows
/// would take the decode kernels where an unchunked prompt has them on the prompt kernels).
fn chunk_end_at(pos: usize, n: usize, rows: usize, room: usize, mark: Option<usize>) -> usize {
    let room = room.max(1);
    let limit = mark.unwrap_or(n).min(n);
    let mut e = ((pos + rows.max(GRID)) / GRID * GRID).min(limit);
    // a first chunk after an unaligned resume point: up to the grid point after the next one when it would be short
    if e - pos <= SMALL_ROWS && e < limit {
        e = (e + GRID).min(limit);
    }
    // the rest of the prompt (or up to the mark) would be a short tail: take it now if it fits, else stop one grid step
    // earlier so that the tail grows past SMALL_ROWS
    if limit > e && limit - e <= SMALL_ROWS {
        if limit - pos <= room {
            e = limit;
        } else if e >= GRID && e - GRID > pos + SMALL_ROWS {
            e -= GRID;
        }
    }
    e.min(pos + room).max(pos + 1).min(n)
}

/// The draft policy's first guesses (WP9's measured TP2 decode path): a plain token, and a verify pass of d drafts as a + b d
/// ms; the policy refits both from measured steps.
const POLICY_PLAIN_MS: f64 = 30.2;
/// Copied rows a copy pass verifies at most (the anchor and these fill a verify of engine::SPEC_ROWS rows).
const COPY_ROWS: usize = fe_inks::engine::SPEC_ROWS - 1;
const POLICY_COST: (f64, f64) = (46.6, 5.4);


impl Sched {
    fn new(m: &Model<'_>) -> Sched {
        let o = m.opts;
        let snap = m.snap_bytes();
        let pc_on = env_on("INKS_PCACHE", true);
        let pc_gb = env_f64("INKS_PCACHE_GB", 1.0).max(0.0);
        let max_slots = ((pc_gb * GIB) as usize / snap.max(1)).max(2 * o.lanes);
        let park = (env_f64("INKS_PARK_GB", 4.0).max(0.0) * GIB) as usize;
        let reserve = (env_f64("INKS_RESERVE_GB", 4.0).max(0.0) * GIB) as usize;
        let budget = match std::env::var("INKS_KV_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
            Some(g) => (g * GIB) as usize,
            // image input: the vision tower's pinned weights and one encode at its cap stay out of the K / V budget
            None => m.mem_available.saturating_sub(max_slots * snap + reserve + fe_inks::images::MemRules::from_env().peak_bytes(fe_inks::images::tower_bytes(m.ld.st))),
        };
        Sched {
            lanes: (0..o.lanes).map(|_| Lane::default()).collect(),
            pc: PCache::new(pc_on, env_usize("INKS_PCACHE_EVERY", 8192), o.lanes, if pc_on { max_slots } else { 0 }, park),
            queue: VecDeque::new(),
            clock: 0,
            budget,
            per_pos: m.kv_bytes_per_pos(),
            images: fe_inks::images::Images::new(m.ld.c.text.hidden),
            pre_rows: env_usize("INKS_LANE_PREFILL_ROWS", 256).clamp(16, o.cap),
            draft_epoch: 0,
            softcap: m.ld.c.text.final_softcap as f32,
            plain_ms: env_f64("INKS_DRAFT_PLAIN_MS", 35.0).max(1.0),
            draft_guard: env_on("INKS_DRAFT_GUARD", false),
            spec_log: env_on("INKS_SPEC_LOG", false),
            copy_on: env_on("INKS_COPY", true),
            pick_raw: std::env::var("INKS_PICK").is_ok_and(|v| v.trim() == "raw"),
            pick_check: env_on("INKS_PICK_CHECK", false),
            pick_checked: 0,
            pick_differ: 0,
            stages: env_on("INKS_STAGES", false),
            ctx: o.ctx,
            cap: o.cap,
        }
    }

    fn log_start(&self, m: &Model<'_>) {
        let o = m.opts;
        tracing::info!("inks engine: {} lanes x {} positions, prefill chunks of {} rows ({} beside decoding lanes), TP{} (rank 0 here), loaded in {:.0} s",
            o.lanes, o.ctx, o.cap, self.pre_rows, m.ld.world, m.load_s);
        tracing::info!("inks engine: K / V {:.1} KiB a position (full-attention layers, mapped as lanes grow; sliding rings and conv states {:.2} GiB a lane fixed); K / V budget {:.2} GiB (INKS_KV_GB); MemAvailable after load {:.1} GiB (smaller rank)",
            self.per_pos as f64 / 1024.0, m.lane_fixed_bytes() as f64 / GIB, self.budget as f64 / GIB, m.mem_available as f64 / GIB);
        if self.pc.on {
            tracing::info!("inks engine: prompt cache on: snapshots of {:.0} MiB, up to {} ({:.2} GiB, INKS_PCACHE_GB), marks at the prompt end and every {} tokens (INKS_PCACHE_EVERY); park pool {:.2} GiB (INKS_PARK_GB)",
                m.snap_bytes() as f64 / 1048576.0, self.pc.max_slots, (self.pc.max_slots * m.snap_bytes()) as f64 / GIB, self.pc.every, self.pc.park_limit as f64 / GIB);
        } else {
            tracing::info!("inks engine: prompt cache off (INKS_PCACHE=0)");
        }
    }

    fn run(&mut self, m: &mut Model<'_>, rx: &mpsc::Receiver<Job>) -> Result<()> {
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
            while let Some(job) = self.queue.pop_front() {
                if let Some(job) = self.admit(m, job)? {
                    self.queue.push_front(job);
                    break;
                }
            }
            for l in 0..self.lanes.len() {
                if self.lanes[l].act.as_ref().is_some_and(|a| a.gone()) {
                    let a = self.lanes[l].act.take().unwrap();
                    self.done(l, a, FinishReason::Cancelled);
                }
            }
            // drafting only while its lane is the only active one: the other lanes' rows must not share its passes
            let active = self.lanes.iter().filter(|l| l.act.is_some()).count();
            if active > 1 {
                for l in self.lanes.iter_mut().filter_map(|l| l.act.as_mut()) {
                    if l.spec {
                        l.spec = false;
                        tracing::info!("inks spec ({}): another request arrived, plain decode from here", l.job.req.id);
                    }
                }
            }
            let drafting = self.lanes.iter().position(|l| l.act.as_ref().is_some_and(|a| a.spec));
            if m.draft_lane.is_some() && drafting != m.draft_lane {
                m.draft_end()?;
            }
            if active > 0 {
                match drafting {
                    Some(l) if matches!(self.lanes[l].act.as_ref().map(|a| &a.phase), Some(Phase::Decode)) => self.spec_step(m, l)?,
                    _ => self.pass(m)?,
                }
            }
        }
    }

    /// One drafting step of lane `l` (alone on the server): the head drafts after the current token, the target verifies
    /// [current, drafts] as decode-family rows, the longest prefix equal to the target's own greedy picks is kept, and the
    /// target's pick after it is the next current token (the tokens plain greedy decode gives).
    fn spec_step(&mut self, m: &mut Model<'_>, l: usize) -> Result<()> {
        let mut a = self.lanes[l].act.take().unwrap();
        let block = m.draft_block();
        if a.len + block > self.ctx {
            // no room for a whole block: plain decode for the rest
            a.spec = false;
            self.lanes[l].act = Some(a);
            return Ok(());
        }
        // copy drafts first: what followed the latest longest earlier match of the stream's last tokens (rank 0, host only),
        // verified when the policy prefers a copy pass to the lane's alternative (a plain row inside a stretch, else plain
        // decode or the head's best pass); rank 1 only sees the verify and commit calls
        if let (Some(c), Some(p)) = (a.copier.as_mut(), a.pol.as_ref()) {
            c.sync(&a.job.req.prompt_ids, &a.reply);
            let room = COPY_ROWS.min(a.job.req.params.max_tokens.saturating_sub(a.generated + 1));
            let (toks, mlen) = c.propose(room);
            if let Some(n) = p.copy_choice(mlen, toks.len(), a.plain_left > 0) {
                let copy = toks[..n].to_vec();
                return self.copy_pass(m, l, a, copy, mlen);
            }
        }
        // the policy's next step: a plain stretch (rows through the decode path, their taps staged for the draft context) or a
        // verify pass of d drafts; decided here on rank 0 and carried to rank 1 in the calls
        if a.plain_left == 0 {
            match a.pol.as_mut().map(|p| p.next(a.len)) {
                Some(fe_inks::spec::Plan::Plain { n }) => {
                    a.plain_left = n.max(1);
                    if self.spec_log {
                        eprintln!("inks spec log {} ctx {} Plain n {n}", a.job.req.id, a.len);
                    }
                }
                Some(fe_inks::spec::Plan::Spec { d, explore }) => return self.spec_pass(m, l, a, d, explore),
                None => return self.spec_pass(m, l, a, block - 1, false),
            }
        }
        let ts = Instant::now();
        let outs = m.forward_serve(&[Seg { lane: l, pos0: a.len, toks: vec![a.cur], nlog: 1, prefill: false }]).context("inks plain row")?;
        let ms = ts.elapsed().as_secs_f64() * 1e3;
        a.len += 1;
        a.plain_left -= 1;
        if self.spec_log && a.plain_left == 0 {
            eprintln!("inks spec log {} ctx {} plain stretch done (last row {ms:.1} ms)", a.job.req.id, a.len);
        }
        if let Some(p) = a.pol.as_mut() {
            p.after_plain(ms);
        }
        let tok = self.draw(m, &mut a, outs[0])?;
        match self.emit(&mut a, tok) {
            Some(r) => self.done(l, a, r),
            None => self.lanes[l].act = Some(a),
        }
        Ok(())
    }

    /// One verify pass of `d` drafts for the drafting lane `l` (its act taken out).
    fn spec_pass(&mut self, m: &mut Model<'_>, l: usize, mut a: Act, d: usize, explore: bool) -> Result<()> {
        let ts = Instant::now();
        let drafts = m.draft_run(a.cur, d).context("inks draft")?;
        let mut rows = vec![a.cur];
        rows.extend_from_slice(&drafts);
        let k = rows.len();
        let t_draft = ts.elapsed().as_secs_f64() * 1e3;
        m.spec_verify(Seg { lane: l, pos0: a.len, toks: rows, nlog: k, prefill: false }).context("inks verify")?;
        let t_verify = ts.elapsed().as_secs_f64() * 1e3;
        // the accept loop reads only the rows it needs (the greedy pick of each, as plain decode picks)
        let mut acc = 0;
        let mut pick = self.pick(m, 0)?;
        while acc < drafts.len() && drafts[acc] == pick {
            acc += 1;
            pick = self.pick(m, acc)?;
        }
        let t_accept = ts.elapsed().as_secs_f64() * 1e3;
        m.spec_commit(l, acc + 1).context("inks spec commit")?;
        a.len += acc + 1;
        a.spec_passes += 1;
        let (dn, da) = a.drafts.unwrap_or((0, 0));
        a.drafts = Some((dn + drafts.len() as u64, da + acc as u64));
        let ms = ts.elapsed().as_secs_f64() * 1e3;
        a.spec_ms += ms;
        a.spec_tokens += acc as u64 + 1;
        if let Some(p) = a.pol.as_mut() {
            p.after_spec(d, acc, ms, explore);
            p.note_verify(d, ms - t_draft);
        }
        if self.spec_log {
            // INKS_SPEC_LOG=1 (rank 0): one line a verify pass, the step split, and the policy state every 32 passes
            eprintln!("inks spec log {} ctx {} Spec d {d}{} k {acc} ms {ms:.1} (draft {t_draft:.1} verify {:.1} accept {:.1} commit {:.1})", a.job.req.id, a.len,
                if explore { " explore" } else { "" }, t_verify - t_draft, t_accept - t_verify, ms - t_accept);
            if a.spec_passes % 32 == 0 {
                if let Some(p) = a.pol.as_ref() {
                    let (ca, cb) = p.cost_model();
                    let q: Vec<String> = (1..=d.max(1)).map(|i| format!("{:.2}", p.q(i))).collect();
                    eprintln!("inks spec log {} policy cost {ca:.1} + {cb:.2} d ms, spec rate {:.4} tok/ms, plain {:.1} ms, q {}", a.job.req.id, p.spec_rate(), p.plain_ms,
                        q.join(" "));
                }
            }
        }
        // break-even (decided on rank 0 only; the stop reaches rank 1 as DraftEnd): drafting slower than plain decode
        if self.draft_guard && a.spec_passes >= 4 && (a.spec_tokens as f64) * self.plain_ms < a.spec_ms {
            tracing::info!("inks spec ({}): {:.2} tokens a pass in {:.1} ms a pass, slower than plain decode ({:.1} ms a token): plain decode from here",
                a.job.req.id, a.spec_tokens as f64 / a.spec_passes as f64, a.spec_ms / a.spec_passes as f64, self.plain_ms);
            a.spec = false;
        }
        for &tok in drafts[..acc].iter().chain(std::iter::once(&pick)) {
            if let Some(r) = self.emit(&mut a, tok) {
                self.done(l, a, r);
                return Ok(());
            }
        }
        self.lanes[l].act = Some(a);
        Ok(())
    }

    /// One copy pass of the drafting lane `l` (its act taken out): verify [current, copied rows] as decode-family rows exactly
    /// as a head pass does (no draft_run: the draft head does not run), keep the longest prefix equal to the target's own
    /// greedy picks, commit it (spec_commit puts any staged plain rows into the draft context first). A plain stretch the
    /// copy pass interrupted goes on afterwards.
    fn copy_pass(&mut self, m: &mut Model<'_>, l: usize, mut a: Act, copy: Vec<u32>, mlen: usize) -> Result<()> {
        let ts = Instant::now();
        let mut rows = vec![a.cur];
        rows.extend_from_slice(&copy);
        let k = rows.len();
        m.spec_verify(Seg { lane: l, pos0: a.len, toks: rows, nlog: k, prefill: false }).context("inks copy verify")?;
        let t_verify = ts.elapsed().as_secs_f64() * 1e3;
        let mut acc = 0;
        let mut pick = self.pick(m, 0)?;
        while acc < copy.len() && copy[acc] == pick {
            acc += 1;
            pick = self.pick(m, acc)?;
        }
        let t_accept = ts.elapsed().as_secs_f64() * 1e3;
        m.spec_commit(l, acc + 1).context("inks copy commit")?;
        a.len += acc + 1;
        let (dn, da) = a.drafts.unwrap_or((0, 0));
        a.drafts = Some((dn + copy.len() as u64, da + acc as u64));
        let ms = ts.elapsed().as_secs_f64() * 1e3;
        a.spec_ms += ms;
        a.spec_tokens += acc as u64 + 1;
        if let Some(p) = a.pol.as_mut() {
            p.after_copy(mlen, copy.len(), acc, ms);
        }
        if let Some(c) = a.copier.as_mut() {
            c.observe(copy.len(), acc);
        }
        if self.spec_log {
            eprintln!("inks spec log {} ctx {} Copy m {} match {mlen} k {acc} ms {ms:.1} (verify {t_verify:.1} accept {:.1} commit {:.1}){}", a.job.req.id,
                a.len, copy.len(), t_accept - t_verify, ms - t_accept, if a.plain_left > 0 { " in a plain stretch" } else { "" });
        }
        for &tok in copy[..acc].iter().chain(std::iter::once(&pick)) {
            if let Some(r) = self.emit(&mut a, tok) {
                self.done(l, a, r);
                return Ok(());
            }
        }
        self.lanes[l].act = Some(a);
        Ok(())
    }

    /// Start `job` on a lane, or give it back when it has to wait.
    fn admit(&mut self, m: &mut Model<'_>, job: Job) -> Result<Option<Job>> {
        let n = job.req.prompt_ids.len();
        if n == 0 || n >= self.ctx {
            job.sink.finish(Finish::new(FinishReason::Error(format!("prompt of {n} tokens does not fit the context {}", self.ctx))));
            return Ok(None);
        }
        let free: Vec<usize> = (0..self.lanes.len()).filter(|&l| self.lanes[l].act.is_none()).collect();
        if free.is_empty() {
            return Ok(Some(job));
        }
        let need = (n + job.req.params.max_tokens).min(self.ctx) * self.per_pos;
        let active: usize = self.lanes.iter().filter_map(|l| l.act.as_ref().map(|a| a.need)).sum();
        let others_active = self.lanes.iter().any(|l| l.act.is_some());
        if others_active && active + need > self.budget {
            return Ok(Some(job));
        }
        let prompt = &job.req.prompt_ids;
        let lru = *free.iter().min_by_key(|&&l| (self.pc.resume_point(l, prompt) > 0, self.lanes[l].used)).unwrap();
        let best = *free.iter().max_by_key(|&&l| (self.pc.resume_point(l, prompt), std::cmp::Reverse(self.lanes[l].used))).unwrap();
        let lane_mark = self.pc.resume_point(best, prompt);
        let parked = self.pc.best_parked(prompt).filter(|&(_, mk)| mk > lane_mark);
        let t0 = Instant::now();
        let mut how = "new";
        let lane = if let Some((pi, _)) = parked {
            let e = self.pc.take_parked(pi);
            self.give_up(m, lru)?;
            let (id, _, _) = self.pc.adopt(lru, e);
            m.unpark(lru, id)?;
            how = "unparked";
            lru
        } else if lane_mark > 0 {
            how = "resumed";
            best
        } else {
            self.give_up(m, lru)?;
            lru
        };
        // memory: parked conversations first, then idle lanes' conversations
        loop {
            let held: usize = (0..self.lanes.len()).filter(|&l| l != lane && self.lanes[l].act.is_none()).map(|l| m.lane_kv_bytes(l)).sum();
            if active + held + m.parked_bytes() + need <= self.budget {
                break;
            }
            if let Some(id) = self.pc.drop_oldest_parked() {
                m.park_drop(id)?;
                continue;
            }
            let idle = (0..self.lanes.len()).filter(|&l| l != lane && self.lanes[l].act.is_none() && m.lane_kv_bytes(l) > 0)
                .min_by_key(|&l| self.lanes[l].used);
            match idle {
                Some(l) => {
                    self.pc.clear(l);
                    m.serve_reset(l)?;
                }
                None => break,
            }
        }
        let mut resume_draft: Option<(usize, usize)> = None;
        let from = match self.pc.begin(lane, prompt) {
            Begin::Reset => {
                m.serve_reset(lane)?;
                0
            }
            Begin::Restore { mark, slot, draft } => {
                m.snap_restore(lane, mark, slot)?;
                resume_draft = draft.filter(|&e| e == self.draft_epoch).map(|_| (mark, slot));
                mark
            }
        };
        if from == 0 {
            how = "new";
        }
        // the request's pictures for this lane (rank 0 encodes; the rows go to rank 1 with Call::Images); a text request
        // clears the lane's pictures
        if let Err(e) = self.place_images(m, lane, &job.req, from) {
            job.sink.finish(Finish::new(FinishReason::Error(format!("{e:#}"))));
            return Ok(None);
        }
        let marks = self.pc.marks(from, n);
        let p = &job.req.params;
        let sampler = Sampler::new(p, prompt);
        let greedy = sampler.is_plain_greedy();
        // drafting: greedy, no banned stop tokens, prefilled from position 0 (the draft context covers the whole prompt), and
        // alone on the server (INKS_DRAFT=0: never)
        let eligible = m.draft_block() > 0 && greedy && p.min_tokens == 0 && !others_active && n + m.draft_block() < self.ctx;
        let spec = eligible && (from == 0 || resume_draft.is_some());
        if spec {
            match resume_draft {
                // a resumed prompt whose snapshot carries the current draft context: the head resumes at the mark too
                Some((mark, slot)) if from > 0 => m.draft_resume(lane, mark, slot)?,
                _ => {
                    self.draft_epoch += 1;
                    m.draft_begin(lane)?;
                }
            }
        }
        self.clock += 1;
        self.lanes[lane].used = self.clock;
        let restore_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.lanes[lane].act = Some(Act { job, n, from, len: from, need, phase: Phase::Prefill { pos: from, marks, mi: 0 }, sampler, greedy, generated: 0, cur: 0,
            t0, prompt_ms: 0.0, t1: t0, restore_ms, snaps: 0, snap_ms: 0.0, how, spec, drafts: None, spec_passes: 0, spec_ms: 0.0, spec_tokens: 0,
            pol: spec.then(|| fe_inks::spec::Policy::new(m.draft_block() - 1, POLICY_PLAIN_MS, POLICY_COST)), plain_left: 0,
            copier: (spec && self.copy_on).then(|| fe_copy::Copier::new(COPY_ROWS, COPY_ROWS)), reply: Vec::new() });
        Ok(None)
    }

    /// The pictures of a request once the prompt cache has given the resume point `from` (Mini's ink.rs place_images):
    /// rows for every picture the prefill still reaches (row cache, or one encode each, under the memory guard).
    fn place_images(&mut self, m: &mut Model<'_>, lane: usize, req: &GenRequest, from: usize) -> Result<()> {
        if req.images.is_empty() {
            return m.set_images(lane, Vec::new());
        }
        let placed: Vec<fe_ink::images::Placed> = req.images.iter()
            .map(|i| fe_ink::images::Placed { pos: i.pos, key: i.key, width: i.width, height: i.height, rgb: i.rgb.as_slice() }).collect();
        let (spans, rep) = self.images.prepare(m.ld.st, &m.eng.s, &placed, from)?;
        m.set_images(lane, spans)?;
        tracing::info!("inks vision ({}, lane {lane}): {} picture(s): {} inside the resumed prompt cache (no encode), {} from the row cache (no encode), {} encoded ({} image tokens, {:.0} ms)",
            req.id, req.images.len(), rep.in_prompt_cache, rep.from_row_cache, rep.encoded, rep.encoded_tokens, rep.encode_ms);
        Ok(())
    }

    /// The lane's idle conversation leaves it: parked when it holds a snapshot and fits the pool, else dropped.
    fn give_up(&mut self, m: &mut Model<'_>, lane: usize) -> Result<()> {
        let bytes = m.lane_kv_bytes(lane);
        let mut dropped = vec![];
        let r = self.pc.park(lane, bytes, &mut dropped);
        for id in dropped {
            m.park_drop(id)?;
        }
        match r {
            Some(id) => m.park(lane, id),
            None => m.serve_reset(lane),
        }
    }

    fn done(&mut self, lane: usize, a: Act, reason: FinishReason) {
        let t = a.timings();
        if self.pick_check {
            tracing::info!("inks pick check: {} of {} greedy picks differ from the tanh rule", self.pick_differ, self.pick_checked);
        }
        if let Some(p) = a.pol.as_ref() {
            let (st, cp) = (&p.stats, &p.copy);
            tracing::info!("inks spec policy ({}, lane {lane}): {} passes, {} plain tokens, {} suspensions; {} copy passes ({} of {} copied rows kept)",
                a.job.req.id, st.passes, st.plain_tokens, st.suspensions, cp.passes, cp.accepted, cp.proposed);
        }
        if let Some((dn, da)) = a.drafts {
            tracing::info!("inks spec ({}, lane {lane}): {} passes, {da} drafts accepted of {dn} ({:.2} tokens a pass)", a.job.req.id, a.spec_passes,
                (da + a.spec_passes) as f64 / a.spec_passes.max(1) as f64);
        }
        tracing::info!("inks ({}, lane {lane}): {} prompt tokens, {} from the cache ({}, restore {:.1} ms), {} prefilled in {:.0} ms; {} generated in {:.0} ms ({:.1} tok/s); {} snapshots ({:.1} ms); {:?}",
            a.job.req.id, a.n, a.from, a.how, a.restore_ms, a.n - a.from, a.prompt_ms, a.generated, t.predicted_ms,
            if a.generated > 1 { (a.generated - 1) as f64 * 1e3 / t.predicted_ms.max(1e-3) } else { 0.0 }, a.snaps, a.snap_ms, reason);
        let f = a.fin(reason);
        a.job.sink.finish(f);
        self.clock += 1;
        self.lanes[lane].used = self.clock;
    }

    /// The next token from logit row `r` of the last forward: greedy requests the pick of the softcapped row
    /// (Model::pick_greedy), sampled ones the softcapped f32 row through the sampler.
    fn draw(&mut self, m: &Model<'_>, a: &mut Act, r: usize) -> Result<u32> {
        let p = &a.job.req.params;
        let banned: &[u32] = if a.generated < p.min_tokens { &p.stop_token_ids } else { &[] };
        if a.greedy && banned.is_empty() {
            return self.pick(m, r);
        }
        let mut f = m.logits(r)?;
        for &t in banned {
            if let Some(v) = f.get_mut(t as usize) {
                *v = f32::NEG_INFINITY;
            }
        }
        Ok(a.sampler.sample(&mut f))
    }

    /// The greedy pick of logit row `r`: the lowest index of the largest softcapped logit through the table
    /// (Model::pick_greedy); INKS_PICK=raw the largest raw bf16 logit. INKS_PICK_CHECK=1 compares it with the pick of the
    /// row softcapped with tanh on the host (the rule before the table).
    fn pick(&mut self, m: &Model<'_>, r: usize) -> Result<u32> {
        let argmax = |it: &mut dyn Iterator<Item = f32>| -> u32 {
            let mut best = (0usize, f32::NEG_INFINITY);
            for (i, v) in it.enumerate() {
                if v > best.1 {
                    best = (i, v);
                }
            }
            best.0 as u32
        };
        let t = if self.pick_raw {
            argmax(&mut m.logits_raw(r)?.into_iter().map(|b| f32::from_bits((b as u32) << 16)))
        } else {
            m.pick_greedy(r)?
        };
        if self.pick_check {
            let cap = self.softcap;
            let old = argmax(&mut m.logits_raw(r)?.into_iter().map(|b| cap * (f32::from_bits((b as u32) << 16) / cap).tanh()));
            self.pick_checked += 1;
            if old != t {
                self.pick_differ += 1;
                tracing::warn!("inks pick check: {t} against {old} by the tanh rule; {} of {} picks so far", self.pick_differ, self.pick_checked);
            }
        }
        Ok(t)
    }

    /// Hand a sampled token to the client; Some(reason) when the request ends.
    fn emit(&self, a: &mut Act, tok: u32) -> Option<FinishReason> {
        let p = &a.job.req.params;
        if p.stop_token_ids.contains(&tok) {
            return Some(FinishReason::Stop(tok));
        }
        if !a.job.sink.send_tokens(vec![tok]) || a.job.req.cancel.is_cancelled() {
            return Some(FinishReason::Cancelled);
        }
        a.generated += 1;
        a.sampler.accept(tok);
        a.cur = tok;
        if a.copier.is_some() {
            a.reply.push(tok);
        }
        if a.generated >= p.max_tokens || a.n + a.generated >= self.ctx {
            return Some(FinishReason::Length);
        }
        None
    }

    /// One forward: a row of every decoding lane and a chunk of the oldest prefilling lane.
    fn pass(&mut self, m: &mut Model<'_>) -> Result<()> {
        let dec: Vec<usize> = (0..self.lanes.len()).filter(|&l| matches!(self.lanes[l].act.as_ref().map(|a| &a.phase), Some(Phase::Decode))).collect();
        let pre = (0..self.lanes.len()).filter(|&l| matches!(self.lanes[l].act.as_ref().map(|a| &a.phase), Some(Phase::Prefill { .. })))
            .min_by_key(|&l| self.lanes[l].act.as_ref().unwrap().t0);
        let mut segs: Vec<Seg> = dec.iter().map(|&l| {
            let a = self.lanes[l].act.as_ref().unwrap();
            Seg { lane: l, pos0: a.len, toks: vec![a.cur], nlog: 1, prefill: false }
        }).collect();
        let mut chunk_end = 0;
        if let Some(l) = pre {
            let a = self.lanes[l].act.as_ref().unwrap();
            let rows = if dec.is_empty() { self.cap } else { self.pre_rows };
            if let Phase::Prefill { pos, marks, mi } = &a.phase {
                let next_mark = marks.get(*mi).copied();
                let e = chunk_end_at(*pos, a.n, rows, self.cap - dec.len(), next_mark);
                chunk_end = e;
                segs.push(Seg { lane: l, pos0: *pos, toks: a.job.req.prompt_ids[*pos..e].to_vec(), nlog: (e == a.n) as usize, prefill: true });
                if *pos > a.from {
                    a.job.sink.ping();
                }
            }
        }
        if self.stages && pre.is_some() && m.eng.stages.borrow().is_none() {
            *m.eng.stages.borrow_mut() = Some(Vec::new());
        }
        let tp = Instant::now();
        let outs = m.forward_serve(&segs).context("inks forward")?;
        if dec.len() == 1 && pre.is_none() {
            // a plain one-lane decode step: the drafting break-even reference
            self.plain_ms = 0.8 * self.plain_ms + 0.2 * tp.elapsed().as_secs_f64() * 1e3;
        }
        for (k, &l) in dec.iter().enumerate() {
            let mut a = self.lanes[l].act.take().unwrap();
            a.len += 1;
            let tok = self.draw(m, &mut a, outs[k])?;
            match self.emit(&mut a, tok) {
                Some(r) => self.done(l, a, r),
                None => self.lanes[l].act = Some(a),
            }
        }
        if let Some(l) = pre {
            let mut a = self.lanes[l].act.take().unwrap();
            a.len = chunk_end;
            let mut snap = None;
            if let Phase::Prefill { pos, marks, mi } = &mut a.phase {
                *pos = chunk_end;
                if marks.get(*mi) == Some(&chunk_end) {
                    *mi += 1;
                    snap = Some(chunk_end);
                }
            }
            if let Some(mark) = snap {
                let ts = Instant::now();
                let mut dropped = vec![];
                let slot = self.pc.take_slot(l, &mut dropped);
                for id in dropped {
                    m.park_drop(id)?;
                }
                if let Some(slot) = slot {
                    m.snap_save(l, mark, slot)?;
                    // a snapshot taken while the lane drafts carries the draft head's state of the current context
                    let dr = (a.spec && m.draft_lane == Some(l)).then_some(self.draft_epoch);
                    self.pc.push_snap(l, mark, slot, dr);
                    a.snaps += 1;
                }
                a.snap_ms += ts.elapsed().as_secs_f64() * 1e3;
            }
            if chunk_end == a.n {
                a.prompt_ms = a.t0.elapsed().as_secs_f64() * 1e3;
                if let Some(st) = m.eng.stages.borrow_mut().take() {
                    let total: f64 = st.iter().map(|x| x.1).sum();
                    let parts: Vec<String> = st.iter().map(|(n, ms)| format!("{n} {ms:.0}")).collect();
                    tracing::info!("inks prefill stages ({}, {} rows, rank 0, each stage synced): {:.0} ms in stages: {}", a.job.req.id, a.n - a.from, total,
                        parts.join(", "));
                }
                a.t1 = Instant::now();
                a.phase = Phase::Decode;
                let r = *outs.last().context("prefill logits")?;
                let tok = self.draw(m, &mut a, r)?;
                match self.emit(&mut a, tok) {
                    Some(r) => self.done(l, a, r),
                    None => self.lanes[l].act = Some(a),
                }
            } else {
                self.lanes[l].act = Some(a);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::*;

    fn cuts(from: usize, n: usize, rows: usize, room: usize, marks: &[usize]) -> Vec<usize> {
        let (mut pos, mut v, mut mi) = (from, vec![], 0);
        while pos < n {
            while mi < marks.len() && marks[mi] <= pos {
                mi += 1;
            }
            let e = chunk_end_at(pos, n, rows, room, marks.get(mi).copied());
            assert!(e > pos && e - pos <= room, "{pos} -> {e}");
            v.push(e);
            pos = e;
        }
        v
    }

    #[test]
    fn chunks_on_the_grid() {
        // alone, 2048-row chunks: no 1-row tail (the prompt-end mark is n)
        let a = cuts(0, 16040, 2048, 2048, &[8192, 16039]);
        assert_eq!(&a[a.len() - 3..], &[14336, 16039, 16040]);
        // beside decoding lanes: every cut on the grid or the end, no chunk of SMALL_ROWS or fewer
        let b = cuts(0, 16040, 256, 2045, &[8192, 16039]);
        assert!(b.iter().all(|&e| e % GRID == 0 || e >= 16039));
        // the cut at the prompt-end mark leaves one row (prompt family, exact); no other short chunk
        assert!(b[..b.len() - 1].windows(2).all(|w| w[1] - w[0] > SMALL_ROWS));
        // a prompt ending 10 past a grid point: the tail is merged
        let c = cuts(0, 15882, 256, 2045, &[8192, 15881]);
        assert_eq!(&c[c.len() - 2..], &[15881, 15882]);
        assert!(c[..c.len() - 1].windows(2).all(|w| w[1] - w[0] > SMALL_ROWS));
        // a resume 8 before a grid point: the first chunk is not 8 rows
        let d = cuts(16120, 17000, 2048, 2048, &[16999]);
        assert!(d[0] - 16120 > SMALL_ROWS);
        // a resume with 40 new rows: one chunk (unavoidably small)
        assert_eq!(cuts(16040, 16080, 2048, 2048, &[16079]), vec![16079, 16080]);
    }
}
