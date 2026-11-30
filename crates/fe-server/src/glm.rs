//! `--engine glm`: GLM-5.3 (model folder `glm53-t-v1`) through fe-glm: the layers split over the visible cards, the cold routed
//! experts in RAM on the CPU pool. One engine thread owns the cards; ONE request at a time (the server queues the rest).
//!
//! - Prompt: the tokens go through `fe_glm::Engine::feed`: decode steps below `GLM_HYBRID_ROWS` rows, the prompt path (streamed
//!   experts on the cards) above. Same bits either way.
//! - Decode: one CUDA graph a card and step (`GLM_GRAPH=0`: eager launches). The logits row comes to the host: a greedy request
//!   takes its first largest value, a sampled one goes through `crate::sampler`.
//! - Protections: `crate::guard::PhaseGuard` (reasoning cap, loop breaker), fed every token the client gets.
//! - The model keeps only position-indexed rows, so a request that starts with the tokens of the one before it could resume at
//!   the common prefix (`GLM_PREFIX=1`; off by default until the prompt-cache milestone has gated it).
//!
//! Environment: `GLM_CARDS` (CUDA ordinals in chain order, default all visible), `GLM_CUTS` (first layer of every card but the
//! first), `GLM_PF_ROWS` (most rows of a prompt pass, default the context), `GLM_LAYERS` (dev subsets), `GLM_RESERVE_MIB`,
//! `GLM_MIN_FREE_MIB`, `GLM_SELFCHECK=1` (after a request: its tokens teacher-forced through 8-row eager steps, every greedy
//! token must be the top-1 there), `GLM_CTL=FILE` (a control file read between requests: `key=value` lines `graph`, `hybrid`, `cpu_rows`, `cpu_min`, `cpu_m`, `pf_pass`,
//! `prefix`, `selfcheck`; and one-shot measurements, see [`ctl`]).
//! `GLM_PARK=RAM_MIB[,DISK_MIB]` (with `GLM_PREFIX=1`, one lane): the park pool of `fe_glm::park`, rows of conversations the cards no
//! longer hold, restored at the longest common prefix; control file `park=0` / `park=1`, `park=clear` (drops every entry).
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use fe_glm::dec::{argmax, Path as FeedPath};
use fe_glm::engine::{Engine as Glm, Opts};
use fe_glm::plan::Force;

use crate::engine::{Engine, EngineInfo, Finish, FinishReason, GenRequest, SamplingParams, Timings, TokenSink};
use crate::guard::{Act, PhaseGuard};
use crate::sampler::Sampler;

pub(crate) struct Job {
    pub(crate) req: GenRequest,
    pub(crate) sink: TokenSink,
}

pub struct GlmEngine {
    tx: Mutex<mpsc::Sender<Job>>,
    ctx: usize,
    lanes: usize,
    dead: Arc<Mutex<Option<String>>>,
}

fn env_list(k: &str) -> Option<Vec<usize>> {
    std::env::var(k).ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
}
fn env_usize(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|v| v.parse().ok())
}

/// What the control file can change between requests.
pub(crate) struct State {
    /// the tokens whose rows the cards hold (positions 0 ..)
    seq: Vec<u32>,
    prefix: bool,
    selfcheck: bool,
    /// lanes: passes of two or more rows as the pipelined step (GLM_PIPE, `pipe=`)
    pub(crate) pipe: bool,
    ctl: Option<PathBuf>,
    ctl_seen: Option<std::time::SystemTime>,
    /// Drafted decode (GLM_DRAFT, ctl `draft=`): MTP drafts (the engine was opened with GLM_MTP=1) and copy drafts, verified in
    /// one pipelined pass; the output equals plain decode. The drafter keeps its cost model across requests.
    pub(crate) draft: Option<fe_glm::spec::Drafter>,
    /// GLM_PARK: rows of conversations the cards no longer hold (fe_glm::park), one lane, with the prefix cache on
    park: Option<fe_glm::park::Pool>,
}

/// The drafting options from the environment: GLM_DRAFT_K (fixed drafts a pass; unset = adaptive), GLM_DRAFT_KMAX (adaptive
/// limit, 4), GLM_DRAFT_COPY (copy-draft rows, 0 = off), GLM_DRAFT_CONF (confidence bar in percent, 0 = off).
/// Saves the router pick counts (GLM_PICKS) when due; a failed save is logged and counting goes on.
pub(crate) fn picks_tick(e: &mut Glm) {
    if let Some(p) = e.picks.as_mut() {
        if let Err(x) = p.tick() {
            tracing::warn!("glm engine: saving the pick counts to {}: {x:#}", p.path.display());
        }
    }
}

fn draft_opts() -> fe_glm::spec::SpecOpts {
    let mut so = fe_glm::spec::SpecOpts::default();
    so.k = env_usize("GLM_DRAFT_K");
    if let Some(k) = env_usize("GLM_DRAFT_KMAX") { so.kmax = k.min(fe_glm::spec::KMAX); }
    if let Some(c) = env_usize("GLM_DRAFT_COPY") { so.copy = c.min(fe_glm::spec::KMAX); }
    if let Some(c) = env_usize("GLM_DRAFT_CONF") { so.conf_min = c as f32 / 100.0; }
    // GLM_DRAFT_POLICY=conf: confidence-gated chains (GLM_DRAFT_KMAXC, default 7; GLM_DRAFT_STOP = percent, default 15)
    so.conf_policy = std::env::var("GLM_DRAFT_POLICY").is_ok_and(|v| v == "conf");
    if let Some(k) = env_usize("GLM_DRAFT_KMAXC") { so.kmax_conf = k.clamp(1, fe_glm::spec::KMAX); }
    if let Some(c) = env_usize("GLM_DRAFT_STOP") { so.stop_cum = c as f32 / 100.0; }
    if let Some(k) = env_usize("GLM_DRAFT_KMIN") { so.kmin = k.min(fe_glm::spec::KMAX); }
    // GLM_FILL=1: start each pass with [pending token, first draft] while the deeper drafts are made (default off)
    so.fill = std::env::var("GLM_FILL").is_ok_and(|v| v == "1");
    // GLM_DRAFT_COST=1: the gated chain's cost-aware stop (default off: the stop_cum bar alone)
    so.cost = std::env::var("GLM_DRAFT_COST").is_ok_and(|v| v == "1");
    // GLM_DRAFT_CAL=1: the gate's hit chances from the measured prior, monotone in the confidence (default off)
    so.cal = std::env::var("GLM_DRAFT_CAL").is_ok_and(|v| v == "1");
    // GLM_DRAFT_COPY2=1: copy runs by match-length class, copy against chain by expected tokens per ms (default off; with GLM_DRAFT_COPY)
    so.copy2 = std::env::var("GLM_DRAFT_COPY2").is_ok_and(|v| v == "1");
    // GLM_FAST_CONF=1: draft confidences by a vectorised exp (default off: the scalar one); drafts only, same output
    so.fast_conf = std::env::var("GLM_FAST_CONF").is_ok_and(|v| v == "1");
    // GLM_DRAFT_PROBE=0: no probe draft every 4th pass with a fixed k (GLM_DRAFT_K); default: probe as before
    so.noprobe = std::env::var("GLM_DRAFT_PROBE").is_ok_and(|v| v == "0");
    // GLM_MTP_EARLYCU=1|2: the next catch-up rows beside the end of each pass (2: with the guess row); drafts only
    so.early = env_usize("GLM_MTP_EARLYCU").unwrap_or(0).min(2) as u8;
    // GLM_PRELAUNCH=1: a fixed-k pass's graphs launched during the drafting (needs GLM_DRAFT_K, no GLM_FILL / copy)
    so.prelaunch = std::env::var("GLM_PRELAUNCH").is_ok_and(|v| v == "1");
    so
}

impl GlmEngine {
    /// Load the model on the visible cards and start the engine thread. `ctx` = context window.
    pub fn start(model_dir: PathBuf, ctx: usize) -> Result<GlmEngine> {
        let lanes = env_usize("GLM_LANES").unwrap_or(1).max(1);
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let dead = Arc::new(Mutex::new(None));
        let dead2 = dead.clone();
        std::thread::Builder::new().name("glm-engine".into()).spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                // GLM_ENGINE_CPU: this thread spins on the cards' flags; the launcher gives it a hardware thread of the head card's node
                let ecpu = fe_glm::engine::engine_cpu_before_load();
                let cards: Vec<i32> = match env_list("GLM_CARDS") {
                    Some(c) if !c.is_empty() => c.into_iter().map(|x| x as i32).collect(),
                    _ => (0..fe_glm::engine::device_count().unwrap_or(1)).collect(),
                };
                let opts = Opts {
                    ctx,
                    nl: env_usize("GLM_LAYERS").unwrap_or(usize::MAX),
                    force: Force::None,
                    reserve: (env_usize("GLM_RESERVE_MIB").unwrap_or(768) as u64) << 20,
                    min_free_mib: env_usize("GLM_MIN_FREE_MIB").unwrap_or(512) as u64,
                    topk_layers: Vec::new(),
                    cuts: env_list("GLM_CUTS").filter(|c| !c.is_empty()),
                    pf_rows: env_usize("GLM_PF_ROWS").unwrap_or(ctx).min(ctx),
                    p2p: std::env::var("GLM_P2P").map_or(true, |v| v != "0"),
                    lanes: env_usize("GLM_LANES").unwrap_or(1).max(1),
                    mtp: std::env::var("GLM_MTP").is_ok_and(|v| v != "0"),
                };
                let t0 = Instant::now();
                let mut e = match Glm::new(&model_dir, &cards, &opts) {
                    Ok(e) => e,
                    Err(x) => {
                        let _ = ready_tx.send(Err(format!("{x:#}")));
                        return Ok(());
                    }
                };
                fe_glm::engine::engine_cpu_after_load(ecpu);
                tracing::info!("glm engine: {}", fe_glm::proc_mem());
                tracing::info!("glm engine: loaded in {:.0} s; cards {cards:?} take layers {:?}; context {ctx}, prompt passes of up to {} rows, additions below {} rows through decode steps, decode graphs {}",
                    t0.elapsed().as_secs_f64(), e.ranges(), e.pf_rows(), e.hybrid_rows, if e.graphs { "on" } else { "off" });
                // drafting: on by default when the MTP layer is loaded (GLM_DRAFT=0 switches it off), one lane only
                let draft_on = e.lanes == 1 && (e.has_mtp() || draft_opts().copy > 0) && std::env::var("GLM_DRAFT").map_or(true, |v| v != "0");
                e.set_mtp(draft_on);
                let mut st = State { seq: Vec::new(), prefix: std::env::var("GLM_PREFIX").is_ok_and(|v| v == "1"), selfcheck: std::env::var("GLM_SELFCHECK").is_ok_and(|v| v == "1"),
                    pipe: std::env::var("GLM_PIPE").map_or(true, |v| v != "0"), ctl: std::env::var_os("GLM_CTL").map(PathBuf::from), ctl_seen: None,
                    draft: draft_on.then(|| fe_glm::spec::Drafter::new(draft_opts(), fe_glm::spec::Model::default())), park: None };
                if e.lanes == 1 && st.prefix {
                    match fe_glm::park::Pool::from_env() {
                        Ok(Some(p)) => {
                            tracing::info!("glm engine: park pool on (rows of at least {}, MemAvailable kept above {} MiB): {}", p.min_rows, p.reserve >> 20, p.state());
                            st.park = Some(p);
                        }
                        Ok(None) => {}
                        Err(x) => tracing::warn!("glm engine: park pool off: {x:#}"),
                    }
                }
                if let Some(d) = &st.draft {
                    tracing::info!("glm engine: drafted decode on ({:?}; MTP layer {})", d.so, if e.has_mtp() { "loaded" } else { "not loaded" });
                }
                let _ = ready_tx.send(Ok(()));
                if e.lanes > 1 {
                    crate::glm_lanes::run_lanes(&mut e, &mut st, &rx);
                    return Ok(());
                }
                loop {
                    ctl(&mut e, &mut st);
                    picks_tick(&mut e);
                    match rx.recv_timeout(Duration::from_millis(500)) {
                        Ok(job) if st.draft.is_some() => run_drafted(&mut e, &mut st, job),
                        Ok(job) => run(&mut e, &mut st, job),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
                if let Some(p) = e.picks.as_mut() {
                    let _ = p.save();
                }
                Ok(())
            }));
            let why = match r {
                Ok(Ok(())) => "engine thread ended".to_string(),
                Ok(Err(e)) => format!("engine error: {e:#}"),
                Err(_) => "engine thread panicked".to_string(),
            };
            *dead2.lock().unwrap() = Some(why);
        })?;
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => anyhow::bail!("glm engine: {e}"),
            Err(_) => anyhow::bail!("glm engine thread died while loading"),
        }
        Ok(GlmEngine { tx: Mutex::new(tx), ctx: if lanes > 1 { ctx / lanes } else { ctx }, lanes, dead })
    }
}

impl Engine for GlmEngine {
    fn info(&self) -> EngineInfo {
        EngineInfo { name: "glm (GLM-5.3)".into(), max_batch: self.lanes, max_context: self.ctx }
    }

    fn submit(&self, req: GenRequest, sink: TokenSink) {
        if let Err(e) = self.tx.lock().unwrap().send(Job { req, sink }) {
            e.0.sink.finish(Finish::new(FinishReason::Error("the glm engine is not running".into())));
        }
    }

    fn dead(&self) -> Option<String> {
        self.dead.lock().unwrap().clone()
    }
}

/// The control file (`GLM_CTL`), read when it changed. Settings: `graph=0|1`, `hybrid=ROWS`, `prefix=0|1`, `selfcheck=0|1`,
/// `direct=0|1` (the CPU rows of a one-row step written into the mailbox in place, or through a copy), `chain=0|1` (all cards'
/// graphs launched at the start of a step), `kcp=0|1` (picks and activation record to the mailbox by a copy kernel),
/// `tqdyn=0|1` (CPU experts: the executor and kernels before glm53-dec / the in-node dynamic executor and faster kernels),
/// `tqrec=0|1` (CPU lane: x conversion and result copy on the engine thread / fe-tq reads and writes the mailbox).
/// A line `run=NAME ...` runs a measurement once, on the tokens of `tokens=FILE` (u32 little endian) from `off=` for `len=`:
/// `account` (`prompt=`, `n=`), `hybrid` (`pre=`, `sizes=a:b:c`), `ttft` (`sizes=a:b`), `upload` (`reps=`), `kprof` (`layers=a:b`),
/// `selftest`. `stage=0|1` turns the host stage of the uploads off / on. The report goes to the log and to FILE.out (ends with
/// `== END`); the sequence on the cards is gone afterwards.
pub(crate) fn ctl(e: &mut Glm, st: &mut State) {
    let Some(path) = st.ctl.clone() else { return };
    let Ok(m) = std::fs::metadata(&path).and_then(|m| m.modified()) else { return };
    if st.ctl_seen == Some(m) {
        return;
    }
    st.ctl_seen = Some(m);
    let Ok(text) = std::fs::read_to_string(&path) else { return };
    let mut out = String::new();
    let mut o = path.clone().into_os_string();
    o.push(".out");
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let kv: std::collections::HashMap<&str, &str> = line.split_whitespace().filter_map(|x| x.split_once('=')).collect();
        let num = |k: &str, d: usize| kv.get(k).and_then(|v| v.parse().ok()).unwrap_or(d);
        let lst = |k: &str, d: &[usize]| kv.get(k).map_or(d.to_vec(), |v| v.split(':').filter_map(|x| x.parse().ok()).collect());
        if let Some(v) = kv.get("graph") { e.graphs = *v != "0"; }
        if kv.get("picks") == Some(&"save") {
            if let Some(p) = e.picks.as_mut() {
                out += &match p.save() { Ok(()) => format!("pick counts saved to {}\n", p.path.display()), Err(x) => format!("saving the pick counts: {x:#}\n") };
            }
        }
        if let Some(v) = kv.get("hybrid") { if let Ok(n) = v.parse() { e.hybrid_rows = n; } }
        // RAM experts on the CPU in prompt passes (fe_glm::cpupf): A up to cpu_rows rows (0: off), decode steps below cpu_min, B threshold cpu_m (0: off)
        if let Some(v) = kv.get("cpu_rows") { if let Ok(n) = v.parse() { e.pf_cpu_rows = n; } }
        if let Some(v) = kv.get("cpu_min") { if let Ok(n) = v.parse() { e.pf_cpu_min = n; } }
        if let Some(v) = kv.get("cpu_m") { if let Ok(n) = v.parse() { e.pf_cpu_m = n; } }
        if let Some(v) = kv.get("pf_pass") { if let Ok(n) = v.parse() { e.pf_pass = n; } }
        if let Some(v) = kv.get("prefix") { st.prefix = *v != "0"; }
        // the park pool (GLM_PARK) on / off between requests; its entries stay
        if let Some(v) = kv.get("park") {
            match st.park.as_mut() {
                Some(p) => {
                    // park=clear drops every entry (RAM freed, files removed) and keeps the on / off state; park=0 / park=1 switch it
                    if *v == "clear" { p.clear(); } else { p.enabled = *v != "0"; }
                    out += &format!("park pool {}: {}\n", if p.enabled { "on" } else { "off" }, p.state());
                }
                None => out += "park pool: not loaded (GLM_PARK)\n",
            }
        }
        if let Some(v) = kv.get("selfcheck") { st.selfcheck = *v != "0"; }
        if let Some(v) = kv.get("direct") { e.mb_direct = *v != "0"; }
        if let Some(v) = kv.get("chain") { e.chain = *v != "0"; }
        if let Some(v) = kv.get("kcp") { e.mb_kcp = *v != "0"; }
        if let Some(v) = kv.get("kflag") { e.set_kflag(v.parse().unwrap_or(0)); }
        if let Some(v) = kv.get("flagflush") { fe_glm::engine::FLAG_FLUSH.store(*v != "0", std::sync::atomic::Ordering::Relaxed); }
        if let Some(v) = kv.get("xsteal") { e.set_tq_xsteal(*v != "0"); }
        if let Some(v) = kv.get("ksb") { out += &format!("fe-tq superblock-pass kernel row mask: {}\n", e.set_tq_ksb(v.parse::<u8>().unwrap_or(0))); }
        if let Some(v) = kv.get("tqmerge") { e.tq_merge = *v != "0"; }
        if let Some(v) = kv.get("smt") { out += &format!("CPU pool SMT helpers: {}\n", e.set_tq_smt(*v != "0")); }
        if let Some(v) = kv.get("msteal") { out += &format!("socket-0 tails shared: {}\n", e.set_tq_msteal(*v != "0")); }
        if let Some(v) = kv.get("xpf") { e.set_tq_xpf(*v != "0"); }
        if let Some(v) = kv.get("tqchain") { e.tq_chain = *v != "0"; out += &format!("CPU lane chain: {}\n", if e.tq_chain { "on" } else { "off" }); }
        if let Some(v) = kv.get("dflags") { out += &format!("GLM_DFLAGS mode: {}\n", e.set_dflags(v.parse().unwrap_or(0))); }
        if let Some(v) = kv.get("tqidle") { out += &format!("CPU pool idle wait mode: {}\n", e.set_tq_idle(v.parse().unwrap_or(0))); }
        if let Some(v) = kv.get("hostcpus") { out += &format!("CUDA driver threads moved: {}\n", fe_glm::engine::place_cuda_threads(*v != "0")); }
        if let Some(v) = kv.get("tqrec") { e.tq_rec = *v != "0"; out += &format!("CPU lane: run_rec {}\n", if e.tq_rec { "on" } else { "off" }); }
        if let Some(v) = kv.get("tqdyn") { out += &format!("CPU experts: glm53-dec path {}\n", if e.set_tq_dyn(*v != "0") { "on" } else { "off" }); }
        if let Some(v) = kv.get("pipe") { st.pipe = *v != "0"; }
        if let Some(v) = kv.get("draft") {
            // draft=0 | 1 | K (fixed drafts a pass) | auto
            // only a change does something: drafting already on with the same k keeps everything (the rows on the cards stay
            // reusable); a new k keeps the rows too; switching on after it was off feeds the next request in full, because the
            // MTP layer did not follow the requests in between
            if *v == "0" {
                st.draft = None;
                e.set_mtp(false);
            } else if e.lanes == 1 && (e.has_mtp() || draft_opts().copy > 0) {
                let k: Option<usize> = v.parse().ok().filter(|_| *v != "1");
                match st.draft.as_mut() {
                    Some(d) => d.so.k = k,
                    None => {
                        let mut so = draft_opts();
                        so.k = k;
                        st.draft = Some(fe_glm::spec::Drafter::new(so, fe_glm::spec::Model::default()));
                        e.set_mtp(true);
                        st.seq.clear();
                    }
                }
            }
        }
        if let Some(v) = kv.get("copy") { if let Some(d) = st.draft.as_mut() { d.so.copy = v.parse().unwrap_or(0); } }
        if let Some(v) = kv.get("dkmax") { if let Some(d) = st.draft.as_mut() { d.so.kmax = v.parse().unwrap_or(4); } }
        if let Some(v) = kv.get("dpolicy") { if let Some(d) = st.draft.as_mut() { d.so.conf_policy = *v == "conf"; } }
        if let Some(v) = kv.get("dstop") { if let Some(d) = st.draft.as_mut() { d.so.stop_cum = v.parse::<f32>().unwrap_or(15.0) / 100.0; } }
        if let Some(v) = kv.get("dfill") { if let Some(d) = st.draft.as_mut() { d.so.fill = *v == "1"; } }
        if let Some(v) = kv.get("dcost") { if let Some(d) = st.draft.as_mut() { d.so.cost = *v == "1"; } }
        if let Some(v) = kv.get("dcal") { if let Some(d) = st.draft.as_mut() { d.so.cal = *v == "1"; } }
        if let Some(v) = kv.get("dcopy2") { if let Some(d) = st.draft.as_mut() { d.so.copy2 = *v == "1"; } }
        if let Some(v) = kv.get("dfconf") { if let Some(d) = st.draft.as_mut() { d.so.fast_conf = *v == "1"; } }
        if let Some(v) = kv.get("dprobe") { if let Some(d) = st.draft.as_mut() { d.so.noprobe = *v == "0"; } }
        if let Some(v) = kv.get("dearly") { if let Some(d) = st.draft.as_mut() { d.so.early = v.parse::<u8>().unwrap_or(0).min(2); } }
        if let Some(v) = kv.get("dprel") { if let Some(d) = st.draft.as_mut() { d.so.prelaunch = *v == "1"; } }
        if let Some(v) = kv.get("dkmin") { if let Some(d) = st.draft.as_mut() { d.so.kmin = v.parse().unwrap_or(0); } }
        if let Some(v) = kv.get("dkmaxc") { if let Some(d) = st.draft.as_mut() { d.so.kmax_conf = v.parse().unwrap_or(7); } }
        if let Some(v) = kv.get("side") { e.pipe_side = *v != "0"; }
        if let Some(v) = kv.get("shared_side") { out += &format!("prompt-path shared expert on the side stream: {}\n", e.set_shared_side(*v != "0")); }
        if let Some(v) = kv.get("async_y") { out += &format!("event-ordered result copies: {}\n", e.set_async_y(*v != "0")); }
        if let Some(v) = kv.get("deal") {
            let w: Vec<f64> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            out += &match e.set_deal(&w) { Ok(r) => r + "\n", Err(x) => format!("deal: {x:#}\n") };
        }
        if let Some(v) = kv.get("stage_direct") { out += &format!("near expert uploads by the copy threads: {}\n", e.set_stage_direct(*v != "0")); }
        if let Some(v) = kv.get("stage") { out += &format!("upload staging {}\n", if e.set_staging(*v != "0") { "on" } else { "off" }); }
        let Some(name) = kv.get("run") else {
            out += &format!("settings: graphs {}, hybrid {} rows, cpu_rows {}, cpu_min {}, cpu_m {}, pf_pass {}, prefix {}, selfcheck {}, lanes {}, pipeline {}, drafting {}\n", e.graphs,
                e.hybrid_rows, e.pf_cpu_rows, e.pf_cpu_min, e.pf_cpu_m, e.pf_pass, st.prefix, st.selfcheck,
                e.lanes, st.pipe, st.draft.as_ref().map_or("off".to_string(), |d| format!("{:?}", d.so)));
            continue;
        };
        st.seq.clear();
        let toks: Vec<u32> = match kv.get("tokens").map(std::fs::read) {
            Some(Ok(b)) => b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            _ => Vec::new(),
        };
        let off = num("off", 0).min(toks.len());
        let toks = &toks[off..(off + num("len", usize::MAX - off)).min(toks.len())];
        let t0 = Instant::now();
        let r: Result<String> = (|| match *name {
            "selftest" => e.selftest(toks),
            "pipetest" => e.pipe_test(toks, num("lanes", e.lanes), num("prompt", 256).min(toks.len()), num("n", 24)),
            "lanes" => e.lanes_bench(toks, &lst("streams", &[1, 2, 3, 4]), num("prompt", 256).min(toks.len()), num("n", 32), num("reps", 2)),
            "account" => e.account(&toks[..num("prompt", 256).min(toks.len())], num("n", 64), &[]),
            "gen" => Ok(e.gen_check(&toks[..num("prompt", 256).min(toks.len())], num("n", 64), &[], 8)?.0),
            "hybrid" => e.hybrid_bench(toks, num("pre", 0), &lst("sizes", &[16, 64, 128, 256, 512])),
            "ttft" => {
                let mut s = String::new();
                for n in lst("sizes", &[2048]) {
                    if n > toks.len() || n > e.ctx { continue; }
                    for rep in 0..num("reps", 2) {
                        let f = e.feed(&toks[..n], 0, FeedPath::Auto)?;
                        s += &format!("prompt of {n} tokens, run {}: {:.3} s to the first token's logits ({} path){}\n", rep + 1, f.secs,
                            if f.card_path { "prompt" } else { "decode" }, f.pf.map_or(String::new(), |p| format!(": {}", p.line())));
                    }
                }
                Ok(s)
            }
            "upload" => e.upload_bench(num("reps", 2)),
            "xup" => e.xup_bench(num("reps", 20)),
            "kprof" => {
                let mut s = String::new();
                for l in lst("layers", &[0, 3]) {
                    for rows in [1usize, 8] {
                        s += &e.kprof(l, rows, num("pos", 256), 200)?;
                        s.push('\n');
                    }
                }
                Ok(s)
            }
            x => anyhow::bail!("unknown measurement {x}"),
        })();
        let rep = match r {
            Ok(s) => s,
            Err(x) => format!("FAILED: {x:#}\n"),
        };
        for l in rep.lines() {
            tracing::info!("glm ctl {name}: {l}");
        }
        out += &format!("== {line}\n{rep}== {name} took {:.1} s\n", t0.elapsed().as_secs_f64());
        let _ = std::fs::write(&o, &out);
    }
    out += "== END\n";
    let _ = std::fs::write(&o, out);
}

/// GLM_PARK: park the held rows / restore a parked conversation before the request's common prefix is taken.
fn park_prepare(e: &mut Glm, st: &mut State, req: &GenRequest) {
    let Some(pk) = st.park.as_mut() else { return };
    if !st.prefix {
        return;
    }
    match pk.prepare(e, &mut st.seq, &req.prompt_ids) {
        Ok(l) if !l.is_empty() => tracing::info!("glm ({}): park: {l}", req.id),
        Ok(_) => {}
        Err(x) => {
            // the cards' rows are unknown now: nothing is kept
            tracing::warn!("glm ({}): park failed, the request starts from row 0: {x:#}", req.id);
            st.seq.clear();
        }
    }
}

fn run(e: &mut Glm, st: &mut State, job: Job) {
    let Job { req, sink } = job;
    let p = &req.params;
    let n = req.prompt_ids.len();
    if n == 0 || n + 1 >= e.ctx {
        return sink.finish(Finish::new(FinishReason::Error(format!("prompt of {n} tokens does not fit the context {}", e.ctx))));
    }
    if let Some(&t) = req.prompt_ids.iter().find(|&&t| t as usize >= e.cfg.vocab) {
        return sink.finish(Finish::new(FinishReason::Error(format!("token {t} is outside the vocabulary"))));
    }
    let t0 = Instant::now();
    // the longest common prefix with the rows the cards hold; at least one token is fed (its logits start the reply)
    park_prepare(e, st, &req);
    let from = if st.prefix { st.seq.iter().zip(&req.prompt_ids).take_while(|(a, b)| a == b).count().min(n - 1) } else { 0 };
    // rows the cards held past the common prefix (a prompt that re-renders the last reply differently, or another conversation)
    let dropped = st.seq.len() - from;
    st.seq.truncate(from);
    let mut events = Default::default();
    let fin = |reason: FinishReason, t: Option<Timings>, ev: &crate::loopdet::PhaseEvents| Finish { reason, cached_prompt_tokens: from, timings: t, events: ev.clone() };
    if req.cancel.is_cancelled() || sink.is_closed() {
        return sink.finish(fin(FinishReason::Cancelled, None, &events));
    }
    e.cancel = Some(req.cancel.flag());
    let fed = e.feed(&req.prompt_ids[from..], from, FeedPath::Auto);
    e.cancel = None;
    let fs = match fed {
        Ok(f) => f,
        Err(x) => {
            st.seq.clear();
            let why = format!("{x:#}");
            return sink.finish(fin(if why.contains("cancelled") { FinishReason::Cancelled } else { FinishReason::Error(why) }, None, &events));
        }
    };
    st.seq.extend_from_slice(&req.prompt_ids[from..]);
    let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
    tracing::info!("glm ({}): prompt {n} tokens, {from} kept on the cards ({dropped} held rows past them dropped), {} fed in {:.0} ms through {}{}", req.id, n - from, prompt_ms,
        if fs.card_path { "the prompt path" } else { "decode steps" }, fs.pf.map_or(String::new(), |s| format!(": {}", s.line())));
    let (mut guard, mut cur): (Option<PhaseGuard<SamplingParams>>, SamplingParams) = match PhaseGuard::new(p, |q| q.clone()) {
        Some((g, m)) => (Some(g), m),
        None => (None, p.clone()),
    };
    let mut sampler = Sampler::new(&cur, &req.prompt_ids);
    let mut phase = 0u64;
    let t1 = Instant::now();
    e.reset_dstats();
    let mut generated = 0usize;
    let mut out: Vec<u32> = Vec::new();
    // which of them were the greedy pick of their row (GLM_SELFCHECK)
    let mut greedy: Vec<bool> = Vec::new();
    let mut forced: Option<u32> = None;
    let mut pos = n;
    let mut work: Vec<f32> = Vec::new();
    let timings = |g: usize| Timings { prompt_n: n - from, cache_n: from, prompt_ms, predicted_n: g, predicted_ms: t1.elapsed().as_secs_f64() * 1e3, draft: None };
    let reason = loop {
        let (tok, was_greedy) = match forced.take() {
            Some(t) => (t, false),
            None => {
                let banned: &[u32] = if generated < p.min_tokens.max(1) { &p.stop_token_ids } else { &[] };
                if sampler.is_plain_greedy() && banned.is_empty() {
                    (argmax(e.last_logits()), true)
                } else if sampler.is_plain_greedy() && !banned.contains(&argmax(e.last_logits())) {
                    // the first token may not be a stop token: the greedy pick is none
                    (argmax(e.last_logits()), true)
                } else {
                    work.clear();
                    work.extend_from_slice(e.last_logits());
                    if work.iter().any(|v| !v.is_finite()) {
                        break FinishReason::Error("a logits row holds a value that is not finite".into());
                    }
                    for &t in banned {
                        if let Some(l) = work.get_mut(t as usize) {
                            *l = f32::NEG_INFINITY;
                        }
                    }
                    let g = sampler.is_plain_greedy();
                    (sampler.sample(&mut work), g && banned.is_empty())
                }
            }
        };
        if p.stop_token_ids.contains(&tok) {
            break FinishReason::Stop(tok);
        }
        sampler.accept(tok);
        generated += 1;
        out.push(tok);
        greedy.push(was_greedy);
        if !sink.send_tokens(vec![tok]) || req.cancel.is_cancelled() {
            break FinishReason::Cancelled;
        }
        let act = guard.as_mut().map_or(Act::None, |g| g.feed(tok));
        match act {
            Act::None => {}
            Act::Force(t) => forced = Some(t),
            Act::Sampling(s) => {
                phase += 1;
                cur = s;
                if let Some(seed) = cur.seed {
                    cur.seed = Some(seed.wrapping_add(phase));
                }
                sampler = Sampler::new(&cur, &st.seq);
            }
            // no rows are held back here, so the tool-call rewind is never armed
            Act::End | Act::Rewind(..) => break FinishReason::Length,
        }
        if generated >= p.max_tokens || pos + 1 >= e.ctx {
            break FinishReason::Length;
        }
        if let Err(x) = e.decode(tok, pos) {
            st.seq.clear();
            break FinishReason::Error(format!("{x:#}"));
        }
        st.seq.push(tok);
        pos += 1;
    };
    if let Some(g) = guard.as_ref() {
        events = g.events();
    }
    let t = timings(generated);
    let d = e.dstats;
    tracing::info!("glm ({}): {generated} tokens in {:.0} ms after the first ({:.2} tokens/s); decode steps: {}", req.id, t.predicted_ms,
        if generated > 1 { (generated - 1) as f64 * 1e3 / t.predicted_ms } else { 0.0 }, d.line());
    sink.finish(fin(reason, Some(t), &events));
    if st.selfcheck && !out.is_empty() {
        // the request's tokens teacher-forced through 8-row eager steps: every greedy token must be the first largest logit of the row
        // before it. The rows on the cards are written again with the same bits.
        let all: Vec<u32> = req.prompt_ids.iter().chain(&out).copied().collect();
        let v = e.cfg.vocab;
        let (mut checked, mut bad) = (0, 0);
        let mut pp = 0;
        let r: Result<()> = (|| {
            while pp < all.len() {
                let m = fe_glm::RMAX.min(all.len() - pp);
                e.step(&all[pp..pp + m], pp)?;
                for r in 0..m {
                    let i = pp + r + 1;
                    if i >= n && i < all.len() && greedy[i - n] {
                        checked += 1;
                        if argmax(&e.logits.as_slice()[r * v..(r + 1) * v]) != all[i] {
                            bad += 1;
                        }
                    }
                }
                pp += m;
            }
            Ok(())
        })();
        match &r {
            // every row of the prompt and the reply is on the cards now
            Ok(()) => st.seq = all.clone(),
            Err(_) => st.seq.clear(),
        }
        match r {
            Ok(()) => tracing::info!("glm selfcheck ({}): {} prompt + {} generated tokens teacher-forced; {checked} greedy tokens checked against the top-1 of their row, {bad} differ: {}",
                req.id, n, out.len(), if bad == 0 { "PASS" } else { "FAIL" }),
            Err(x) => tracing::warn!("glm selfcheck ({}): failed to run: {x:#}", req.id),
        }
    }
}

/// One request with drafted decode (State::draft). Every pass feeds the pending token and the drafts after it as consecutive rows
/// of one pipelined step; the reply's tokens are then picked row after row exactly as [`run`] picks them (forced tokens of the
/// guard, banned stop tokens, the greedy pick or the request's sampler with one draw a token) while each picked token equals the
/// draft fed after it. Rows are row-invariant, so the reply equals [`run`]'s token for token (greedy and seeded sampling).
fn run_drafted(e: &mut Glm, st: &mut State, job: Job) {
    let Job { req, sink } = job;
    let p = &req.params;
    let n = req.prompt_ids.len();
    if n == 0 || n + 1 >= e.ctx {
        return sink.finish(Finish::new(FinishReason::Error(format!("prompt of {n} tokens does not fit the context {}", e.ctx))));
    }
    if let Some(&t) = req.prompt_ids.iter().find(|&&t| t as usize >= e.cfg.vocab) {
        return sink.finish(Finish::new(FinishReason::Error(format!("token {t} is outside the vocabulary"))));
    }
    let t0 = Instant::now();
    let mut dr = st.draft.take().expect("drafting is on");
    dr.new_seq();
    let s0 = dr.st.clone();
    // the longest common prefix; the MTP layer may need one more row fed again (its row before the addition takes the new token)
    park_prepare(e, st, &req);
    let mut from = if st.prefix { st.seq.iter().zip(&req.prompt_ids).take_while(|(a, b)| a == b).count().min(n - 1) } else { 0 };
    from = e.mtp_resume_from(from).min(from);
    let dropped = st.seq.len() - from;
    st.seq.truncate(from);
    let mut events = Default::default();
    let fin = |reason: FinishReason, t: Option<Timings>, ev: &crate::loopdet::PhaseEvents| Finish { reason, cached_prompt_tokens: from, timings: t, events: ev.clone() };
    if req.cancel.is_cancelled() || sink.is_closed() {
        st.draft = Some(dr);
        return sink.finish(fin(FinishReason::Cancelled, None, &events));
    }
    e.cancel = Some(req.cancel.flag());
    let fed = e.feed(&req.prompt_ids[from..], from, FeedPath::Auto);
    e.cancel = None;
    let fs = match fed {
        Ok(f) => f,
        Err(x) => {
            st.seq.clear();
            st.draft = Some(dr);
            let why = format!("{x:#}");
            return sink.finish(fin(if why.contains("cancelled") { FinishReason::Cancelled } else { FinishReason::Error(why) }, None, &events));
        }
    };
    st.seq.extend_from_slice(&req.prompt_ids[from..]);
    let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
    tracing::info!("glm ({}): prompt {n} tokens, {from} kept on the cards ({dropped} held rows past them dropped), {} fed in {:.0} ms through {} (drafted decode){}", req.id, n - from, prompt_ms,
        if fs.card_path { "the prompt path" } else { "decode steps" }, fs.pf.map_or(String::new(), |s| format!(": {}", s.line())));
    let (mut guard, mut cur): (Option<PhaseGuard<SamplingParams>>, SamplingParams) = match PhaseGuard::new(p, |q| q.clone()) {
        Some((g, m)) => (Some(g), m),
        None => (None, p.clone()),
    };
    let mut sampler = Sampler::new(&cur, &req.prompt_ids);
    let mut phase = 0u64;
    let t1 = Instant::now();
    e.reset_dstats();
    e.reset_pstats();
    let mut generated = 0usize;
    let mut out: Vec<u32> = Vec::new();
    let mut greedy: Vec<bool> = Vec::new();
    let mut forced: Option<u32> = None;
    // every token of the sequence by position (prompt, then the reply), for the drafts
    let mut seq: Vec<u32> = req.prompt_ids.clone();
    let mut work: Vec<f32> = Vec::new();
    let timings = |g: usize, d: (u64, u64)| Timings { prompt_n: n - from, cache_n: from, prompt_ms, predicted_n: g, predicted_ms: t1.elapsed().as_secs_f64() * 1e3, draft: Some(d) };
    // base: position of the token row 0 of the current logits picks (the prompt's last row: n; after a pass that fed the pending
    // token at fed_at: fed_at + 1). Row i picks the token at base + i.
    let mut base = n;
    let mut fed_at = n;
    let mut plan: Option<fe_glm::spec::Plan> = None;
    let reason = 'req: loop {
        let mut i = 0usize;
        loop {
            let (tok, was_greedy) = match forced.take() {
                Some(t) => (t, false),
                None => {
                    let lg: &[f32] = match &plan { None => e.last_logits(), Some(pl) => dr.logits(e, pl, i) };
                    let banned: &[u32] = if generated < p.min_tokens.max(1) { &p.stop_token_ids } else { &[] };
                    if sampler.is_plain_greedy() && (banned.is_empty() || !banned.contains(&argmax(lg))) {
                        (argmax(lg), true)
                    } else {
                        work.clear();
                        work.extend_from_slice(lg);
                        if work.iter().any(|v| !v.is_finite()) {
                            break 'req FinishReason::Error("a logits row holds a value that is not finite".into());
                        }
                        for &t in banned {
                            if let Some(l) = work.get_mut(t as usize) {
                                *l = f32::NEG_INFINITY;
                            }
                        }
                        let g = sampler.is_plain_greedy();
                        (sampler.sample(&mut work), g && banned.is_empty())
                    }
                }
            };
            if p.stop_token_ids.contains(&tok) {
                if let Some(pl) = &plan { dr.done(&seq, fed_at, pl, i); }
                break 'req FinishReason::Stop(tok);
            }
            sampler.accept(tok);
            generated += 1;
            out.push(tok);
            greedy.push(was_greedy);
            seq.push(tok);
            if !sink.send_tokens(vec![tok]) || req.cancel.is_cancelled() {
                if let Some(pl) = &plan { dr.done(&seq, fed_at, pl, i); }
                break 'req FinishReason::Cancelled;
            }
            let act = guard.as_mut().map_or(Act::None, |g| g.feed(tok));
            match act {
                Act::None => {}
                Act::Force(t) => forced = Some(t),
                Act::Sampling(s) => {
                    phase += 1;
                    cur = s;
                    if let Some(seed) = cur.seed {
                        cur.seed = Some(seed.wrapping_add(phase));
                    }
                    sampler = Sampler::new(&cur, &st.seq);
                }
                Act::End | Act::Rewind(..) => {
                    if let Some(pl) = &plan { dr.done(&seq, fed_at, pl, i); }
                    break 'req FinishReason::Length;
                }
            }
            // tok is the token at base + i: plain decode would check the limits and feed it now
            if generated >= p.max_tokens || base + i + 1 >= e.ctx {
                if let Some(pl) = &plan { dr.done(&seq, fed_at, pl, i); }
                break 'req FinishReason::Length;
            }
            match &plan {
                // the pass fed tok after row i already: row i + 1 holds the logits after it
                Some(pl) if i < pl.k && tok == pl.drafts[i] => {
                    st.seq.push(tok);
                    i += 1;
                }
                _ => break,
            }
        }
        if let Some(pl) = plan.take() {
            dr.done(&seq, fed_at, &pl, i);
        }
        // the pending token: the last one picked, at base + i
        let q = base + i;
        let tok = *seq.last().unwrap();
        debug_assert_eq!(seq.len(), q + 1);
        let room = (p.max_tokens - generated).min(e.ctx - q).min(fe_glm::spec::KMAX + 1).max(1);
        let r = (|| -> Result<fe_glm::spec::Plan> {
            let pl = dr.plan(e, &seq, q, room)?;
            dr.pass(e, tok, q, &pl)?;
            Ok(pl)
        })();
        match r {
            Ok(pl) => plan = Some(pl),
            Err(x) => {
                st.seq.clear();
                break 'req FinishReason::Error(format!("{x:#}"));
            }
        }
        st.seq.push(tok);
        fed_at = q;
        base = q + 1;
    };
    if let Some(g) = guard.as_ref() {
        events = g.events();
    }
    let ds = &dr.st;
    let d = (ds.fed - s0.fed, ds.accepted - s0.accepted);
    let t = timings(generated, d);
    tracing::info!("glm ({}): {generated} tokens in {:.0} ms after the first ({:.2} tokens/s), drafted: {} passes, drafts fed {} accepted {} | {} | {}", req.id, t.predicted_ms,
        if generated > 1 { (generated - 1) as f64 * 1e3 / t.predicted_ms } else { 0.0 }, ds.passes - s0.passes, d.0, d.1, ds.line(), e.pstats.line());
    if let Some(m) = e.mtp.as_ref() {
        tracing::info!("glm ({}): MTP since the start: {}", req.id, m.stats.line());
    }
    st.draft = Some(dr);
    sink.finish(fin(reason, Some(t), &events));
    if st.selfcheck && !out.is_empty() {
        let all: Vec<u32> = req.prompt_ids.iter().chain(&out).copied().collect();
        let v = e.cfg.vocab;
        let (mut checked, mut bad) = (0, 0);
        let mut pp = 0;
        let r: Result<()> = (|| {
            while pp < all.len() {
                let m = fe_glm::RMAX.min(all.len() - pp);
                e.step(&all[pp..pp + m], pp)?;
                for r in 0..m {
                    let i = pp + r + 1;
                    if i >= n && i < all.len() && greedy[i - n] {
                        checked += 1;
                        if argmax(&e.logits.as_slice()[r * v..(r + 1) * v]) != all[i] {
                            bad += 1;
                        }
                    }
                }
                pp += m;
            }
            Ok(())
        })();
        match &r {
            Ok(()) => st.seq = all.clone(),
            Err(_) => st.seq.clear(),
        }
        match r {
            Ok(()) => tracing::info!("glm selfcheck ({}): {} prompt + {} generated tokens teacher-forced; {checked} greedy tokens checked against the top-1 of their row, {bad} differ: {}",
                req.id, n, out.len(), if bad == 0 { "PASS" } else { "FAIL" }),
            Err(x) => tracing::warn!("glm selfcheck ({}): failed to run: {x:#}", req.id),
        }
    }
}
