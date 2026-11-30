//! The pipelined step: the rows of a pass (several lanes, or several rows of one sequence) in two row groups A and B, so
//! the cards and the CPU work at the same time. Every card's stream runs, for each of its layers l,
//!
//! ```text
//! post(A, l-1)  pre(A, l)  post(B, l-1)  pre(B, l)
//! ```
//!
//! where `pre` = attention (o_proj with its helper cards), router, picks + int8 x to the mailbox, the ready flag, shared
//! expert and this card's picks, and `post` = waiting for the CPU's done flag and the weighted sum. The CPU lane serves
//! A(l), B(l), A(l+1), B(l+1), ... in that order: while it runs the RAM experts of A(l) the card runs B's attention of
//! layer l; while it runs B(l) the card runs A's sum of layer l and A's attention of layer l + 1. One group = the plain
//! step (no overlap) through the same code.
//!
//! Bits: every kernel takes a row's values from that row alone (contract K2) and group B has its own work set,
//! card-expert buffers, mailbox rows, flags and staging rows, so a row gets the same bits in either group, in a step of
//! its own, or in a step with any other rows. Causal order: a lane with rows in both groups has its earlier positions in
//! A, and A's part of layer l (which writes A's K/V rows of layer l) comes before B's on the same stream.
//!
//! Graphs: one graph a card for the whole step (its own layers, its parts of the other cards' o_proj and head). The key
//! holds what a graph bakes in: the groups' row counts and every lane's run (rows, first cell, rows below 2,048 keys,
//! key bounds). Below 2,048 keys a run's attention is captured for keys up to the next multiple of GLM_PIPE_BOUND
//! (default 256) above its rows, the latent rows past them being kept zero (as in the one-row graph, crate::dec); past
//! 2,048 keys the index-score grid runs to the next multiple of 4,096.
use crate::dec::{argmax, fnv, Path};
use crate::engine::{enq_head_help, enq_head_lead, enq_post, enq_pre, flag_set, flag_wait, wk, Engine, EnqOpt, Gp, Hp, Run, Wsel, GMAX, LATW,
    TOPK};
use crate::RMAX;
use anyhow::{bail, Result};
use std::collections::VecDeque;
use std::time::Instant;

/// One row of a pipelined step: token `tok` of lane `lane` at position `pos`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub lane: usize,
    pub tok: u32,
    pub pos: usize,
}

/// A pass whose group A started before its other rows were known (GLM_FILL, crate::spec): group A's rows, and how far they went on
/// card 0 ahead of the rest: through `pre` of card 0's layer index `lim` (its first MoE layer: A's picks of that layer wait for the
/// CPU lane), or through card 0's last layer and the hand-over out of it (`out`: card 0 has no MoE layer).
#[derive(Debug)]
pub struct Pfx {
    pub rows: Vec<Row>,
    pub lim: usize,
    pub out: bool,
    /// GLM_FILL_DEPTH > 0: group A's MoE layers of the started part (layer numbers, in order) the CPU lane serves while the MTP
    /// chain drafts (Engine::pfx_serve_one), and how many of them it has served.
    pub moe: Vec<usize>,
    pub next: usize,
}

/// Which part of a pass the items are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PMode {
    Normal,
    /// Group A alone through card 0's layers ..= lim (and the hand-over out of card 0 when the bool is set).
    Prefix(usize, bool),
    /// The rest of a pass whose group A ran its Prefix(lim, out).
    Main(usize, bool),
    /// GLM_PRELAUNCH: the graphs of a pass of known positions go up before its tokens are known (card 0's graph starts with a
    /// wait for the host's start flag of each group and takes the group's rows from pinned host memory): GLaunch launches them,
    /// Gated is the pass itself (host rows, the flags, the CPU lane, the waits). Same items and graphs as Normal plus It::Gate.
    GLaunch,
    Gated,
}

/// A pass launched early (GLM_PRELAUNCH): its rows' (lane, position) and split; the pass must bring the same.
#[derive(Debug)]
pub struct Pre {
    pub(crate) rows: Vec<(usize, usize)>,
    pub(crate) split: usize,
}

/// GLM_DENSE_JOIN=1: card 0's dense layers run the FFN of both row groups in one call (passes of two groups, not a started
/// pass or its rest: a started pass has group A's dense layers done before group B's rows exist).
fn join_on(ng: usize, mode: PMode) -> bool {
    ng == 2 && matches!(mode, PMode::Normal | PMode::GLaunch | PMode::Gated) && std::env::var("GLM_DENSE_JOIN").is_ok_and(|v| v == "1")
}

/// GLM_CUT_HELP=1: at a card cut, the previous card's o_proj help for the next card's first layer of group g goes on that card's
/// stream right after its own hand-over of group g, instead of after its whole part of the pass (where it waited for the other
/// group's last CPU job and sum).
fn cuth_on() -> bool {
    std::env::var("GLM_CUT_HELP").is_ok_and(|v| v == "1")
}

/// GLM_FILL_B2=1: in the rest of a started pass (Main), group B's card-0 part runs on the cards' second streams beside group A's
/// part on the main streams: card 0's B items (every layer of card 0, its sum and hand-over) on card 0's second stream, the other
/// cards' o_proj helps of card 0's layers for B on their second streams (on the main streams they would queue behind A's), each B
/// layer's attention after A's done flag of that layer (A's K/V rows of that layer are written: causal order across the streams).
fn b2_on(nc: usize, ng: usize, mode: PMode) -> bool {
    nc > 1 && ng == 2 && matches!(mode, PMode::Main(..)) && std::env::var("GLM_FILL_B2").is_ok_and(|v| v == "1")
}

/// GLM_FILL_B2: the items of a rest-of-pass that go to the second streams (see [`b2_on`]).
fn b2_alt(it: &It, cuth: bool) -> bool {
    match *it {
        It::Pre(0, _, 1) | It::PreN(0, _, 1) | It::Post(0, _, 1) | It::Out(0, 1) | It::Help(0, _, _, 1) => true,
        It::Help(1, 0, 0, 1) => cuth,
        _ => false,
    }
}

/// GLM_LANE_DYN=1 (implied by GLM_FILL_B2=1): the CPU lane serves the groups' MoE layers in the order their picks arrive.
fn lane_dyn_on() -> bool {
    std::env::var("GLM_LANE_DYN").is_ok_and(|v| v == "1") || std::env::var("GLM_FILL_B2").is_ok_and(|v| v == "1")
}

/// A row group of a step: its flags / host rows, its row count, the lanes' runs in row order.
#[derive(Clone, Debug)]
pub(crate) struct Grp {
    pub gp: Gp,
    pub rows: usize,
    pub runs: Vec<Run>,
}

/// What a step enqueues, in the order of the chain (each card's stream takes its items in this order).
#[derive(Clone, Copy, Debug)]
enum It {
    /// Card c takes group g's row states from the card before it.
    In(usize, usize),
    /// Card j's o_proj rows of layer li of card c for group g.
    Help(usize, usize, usize, usize),
    Pre(usize, usize, usize),
    /// Pre without the dense FFN (GLM_DENSE_JOIN: It::Join runs it for both groups).
    PreN(usize, usize, usize),
    /// GLM_DENSE_JOIN: the dense FFN of card 0's layer index li for both groups' rows in one call.
    Join(usize),
    /// GLM_PRELAUNCH: card 0 waits for the host's start flag of group g, then takes the group's rows from pinned host memory.
    Gate(usize),
    Post(usize, usize, usize),
    /// Post without the side-stream join: group A's post of the started part's last layer in the rest of a started pass. The
    /// started part ran A's shared expert and card experts on the main stream (one group: no side stream), so the rest of the pass
    /// has no fork of A to join; a wait on A's join event that this capture never recorded invalidates the capture
    /// (CUDA_ERROR_INVALID_VALUE in cuStreamWaitEvent, w10 a2_d3b: card 0 holds a MoE layer).
    PostNs(usize, usize, usize),
    /// Group g leaves card c: the head (last card), or the staged hand-over and the next card's start flag.
    Out(usize, usize),
    /// Card j's vocabulary rows for group g.
    HeadHelp(usize, usize),
}
impl It {
    /// The card whose stream runs the item.
    fn card(&self) -> usize {
        match *self {
            It::In(c, _) | It::Pre(c, _, _) | It::PreN(c, _, _) | It::Post(c, _, _) | It::PostNs(c, _, _) | It::Out(c, _) => c,
            It::Help(_, _, j, _) | It::HeadHelp(j, _) => j,
            It::Join(_) | It::Gate(_) => 0,
        }
    }
}

/// Sums over the pipelined steps since the last reset (seconds).
#[derive(Default, Clone, Copy, Debug)]
pub struct PipeStats {
    pub steps: u64,
    pub rows: u64,
    pub t_total: f64,
    /// Host work before the CPU lane starts: host rows, copies into the cards, graph launches.
    pub t_pre: f64,
    pub t_capture: f64,
    pub captures: u64,
    /// The CPU lane: in the RAM experts (with the pick lists and mailbox copies), waiting for a group's picks.
    pub t_cpu: f64,
    pub t_wait: f64,
    /// Waiting for the cards' streams to end after the last CPU job.
    pub t_sync: f64,
    /// Of t_pre: embeddings and host rows, row uploads and latent-row clears, graph launches (captures are t_capture).
    pub t_rows: f64,
    pub t_up: f64,
    pub t_launch: f64,
    /// Passes started early (GLM_FILL).
    pub prefixes: u64,
    /// GLM_FILL_DEPTH: A's layers served by the CPU lane during the MTP chain (not in t_cpu of their pass).
    pub pfx_served: u64,
    /// Of t_wait (graph passes): the waits at the pass's first MoE layer (both groups: the cards' fill before the CPU lane has
    /// work), at the first MoE layer of every later card (the hand-over between cards), at the other layers.
    pub w_start: f64,
    pub w_cut: f64,
    pub w_rest: f64,
    /// `Stats::tq` of the steps (tq[6] = fe-tq calls: the pool's busy time).
    pub tq: [f64; 8],
    pub ram_bytes: u64,
    pub ram_picks: u64,
}
impl PipeStats {
    pub fn line(&self) -> String {
        let n = self.steps.max(1) as f64;
        let ms = |t: f64| 1e3 * t / n;
        format!("{} passes, {} rows ({:.2} a pass): {:.2} ms a pass ({:.2} rows/s); CPU lane in the experts {:.2} ms (fe-tq calls {:.2} = pool busy {:.0}%), \
            waiting for picks {:.2} ms, host before the CPU lane {:.2} ms (rows {:.2}, uploads + clears {:.2}, graph launches {:.2}), end-of-stream waits {:.2} ms, captures {} ({:.2} ms a pass); RAM picks a pass {:.1}, {:.1} MB",
            self.steps, self.rows, self.rows as f64 / n, ms(self.t_total), self.rows as f64 / self.t_total.max(1e-9), ms(self.t_cpu), ms(self.tq[6]),
            100.0 * self.tq[6] / self.t_total.max(1e-9), ms(self.t_wait), ms(self.t_pre), ms(self.t_rows), ms(self.t_up), ms(self.t_launch), ms(self.t_sync), self.captures, ms(self.t_capture),
            self.ram_picks as f64 / n, self.ram_bytes as f64 / 1e6 / n)
    }
}

/// The key bound of a graph below 2,048 keys (GLM_PIPE_BOUND): 256 with several lanes; one lane (drafted passes) 2,048, so a pass
/// shape is captured once a row count below 2,048 keys instead of every 256 positions (the attention reads at most 2,048 latent
/// rows a layer, zero past the rows, which costs far less than a capture of about 30-40 ms; the bits do not depend on the bound).
fn pipe_bound(lanes: usize) -> usize {
    let d = if lanes == 1 { TOPK } else { 256 };
    std::env::var("GLM_PIPE_BOUND").ok().and_then(|v| v.parse::<usize>().ok()).filter(|b| *b >= 64 && b % 64 == 0 && TOPK % b == 0).unwrap_or(d)
}

/// Launches executable graphs from one short-lived thread per entry: (context, stream, graphs in stream order), raw handles. The
/// thread gets every CPU but the caller's (a new thread inherits the engine thread's single-CPU affinity). Returns the handles to
/// join; each yields the first failing CUresult or 0.
pub(crate) fn spawn_launches<'s, 'e>(sc: &'s std::thread::Scope<'s, 'e>, v: Vec<(usize, usize, Vec<usize>)>) -> Vec<std::thread::ScopedJoinHandle<'s, i32>> {
    v.into_iter().map(|(c, s, gs)| sc.spawn(move || unsafe {
        let me = libc::sched_getcpu();
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for i in 0..(libc::CPU_SETSIZE as usize).min(1024) {
            if i as i32 != me {
                libc::CPU_SET(i, &mut set);
            }
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        let mut r = fe_cuda::ffi::cuCtxSetCurrent(c as _);
        for g in gs {
            if r != 0 {
                break;
            }
            r = fe_cuda::ffi::cuGraphLaunch(g as _, s as _);
        }
        r as i32
    })).collect()
}

/// Launches one executable graph from the calling thread (context c, graph g, stream s: raw handles) after moving the thread off
/// the CPU it runs on (a new thread inherits the engine thread's single-CPU affinity, where the engine spins on the cards' flags).
unsafe fn launch_off_cpu(c: usize, g: usize, s: usize) -> i32 {
    unsafe {
        let me = libc::sched_getcpu();
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for i in 0..(libc::CPU_SETSIZE as usize).min(1024) {
            if i as i32 != me {
                libc::CPU_SET(i, &mut set);
            }
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        let mut r = fe_cuda::ffi::cuCtxSetCurrent(c as _);
        if r == 0 {
            r = fe_cuda::ffi::cuGraphLaunch(g as _, s as _);
        }
        r as i32
    }
}

/// GLM_PAR_LAUNCH=2: the launch threads of a started pass (GLM_FILL), not waited for by the drafting chain that follows; joined
/// before the rest of the pass enqueues anything (so every stream has the started part first), when the pass is dropped, and by
/// Engine::unstick. One engine a process drafts.
static PFX_LAUNCH: std::sync::Mutex<Vec<std::thread::JoinHandle<i32>>> = std::sync::Mutex::new(Vec::new());

/// Waits for the started pass's launch threads (GLM_PAR_LAUNCH=2); the first failing CUresult is the error.
pub(crate) fn join_pfx_launches() -> Result<()> {
    let hs: Vec<std::thread::JoinHandle<i32>> = std::mem::take(&mut *PFX_LAUNCH.lock().unwrap_or_else(|e| e.into_inner()));
    let mut bad = 0i32;
    for h in hs {
        let rc = h.join().unwrap_or(-1);
        if rc != 0 && bad == 0 {
            bad = rc;
        }
    }
    if bad != 0 {
        bail!("a started pass's graph launch failed (CUresult {bad})");
    }
    Ok(())
}

/// Rows of a run below 2,048 keys.
fn dense_rows(u: &Run) -> usize {
    if u.pos0 >= TOPK { 0 } else { u.n.min(TOPK - u.pos0) }
}

impl Engine {
    /// The logits of row `i` of the last step (f32 [vocab]).
    pub fn row_logits(&self, i: usize) -> &[f32] {
        let v = self.cfg.vocab;
        &self.logits.as_slice()[i * v..(i + 1) * v]
    }

    pub fn reset_pstats(&mut self) {
        self.pstats = PipeStats::default();
    }

    /// The row groups of a step (rows[..split] = A, the rest B), checked.
    pub(crate) fn pipe_groups(&self, rows: &[Row], split: usize, graph: bool) -> Result<Vec<Grp>> {
        let n = rows.len();
        if n == 0 || n > RMAX || split == 0 || split > n {
            bail!("pipelined step of {n} rows split at {split} (1 to {RMAX} rows, 1 to {n} rows in group A)");
        }
        let pb = pipe_bound(self.lanes);
        let parts: Vec<(usize, usize)> = if split == n { vec![(0, n)] } else { vec![(0, split), (split, n)] };
        let mut gs: Vec<Grp> = Vec::new();
        for (g, &(a, b)) in parts.iter().enumerate() {
            let mut runs: Vec<Run> = Vec::new();
            let mut seen: Vec<usize> = Vec::new();
            for i in a..b {
                let r = rows[i];
                if r.lane >= self.lanes || r.pos >= self.ctx {
                    bail!("row {i}: lane {} position {} (lanes {}, {} cells a lane)", r.lane, r.pos, self.lanes, self.ctx);
                }
                match runs.last_mut() {
                    Some(u) if rows[a + u.r0].lane == r.lane => {
                        if r.pos != u.pos0 + u.n {
                            bail!("lane {}: its rows of a group must have consecutive positions", r.lane);
                        }
                        u.n += 1;
                    }
                    _ => {
                        if seen.contains(&r.lane) {
                            bail!("lane {}: its rows of a group must be next to each other", r.lane);
                        }
                        seen.push(r.lane);
                        runs.push(Run { r0: i - a, n: 1, pos0: r.pos, kv: r.lane * self.ctx, bound: 0, bound_s: 0 });
                    }
                }
            }
            if graph {
                for u in runs.iter_mut() {
                    let nd = dense_rows(u);
                    if nd > 0 {
                        u.bound = (u.pos0 + nd).next_multiple_of(pb).min(TOPK).min(self.ctx);
                    }
                    if u.n > nd {
                        u.bound_s = (u.pos0 + u.n).next_multiple_of(4096).min(self.ctx);
                    }
                }
            }
            gs.push(Grp { gp: Gp { g, a }, rows: b - a, runs });
        }
        if gs.len() == 2 {
            for ub in &gs[1].runs {
                if let Some(ua) = gs[0].runs.iter().find(|u| u.kv == ub.kv) {
                    if ub.pos0 != ua.pos0 + ua.n {
                        bail!("lane {}: its rows in group B must continue its rows in group A", ub.kv / self.ctx);
                    }
                }
            }
        }
        debug_assert!(gs.len() <= GMAX);
        Ok(gs)
    }

    fn pipe_items(&self, ng: usize) -> Vec<It> {
        self.pipe_items_mode(ng, PMode::Normal)
    }

    /// The items of a pass, or of its started part / the rest (see [`PMode`]). Prefix: group A's items of card 0 up to its pre of
    /// layer `lim` (+ its post and hand-over out of card 0 when `out`), with the other cards' o_proj helps of those layers. Main: on
    /// card 0 the other groups' items of layers ..= lim first, then the usual order; every other card as usual; a card's helps
    /// follow card 0's order of go flags.
    pub(crate) fn pipe_items_mode(&self, ng: usize, mode: PMode) -> Vec<It> {
        let nc = self.cards.len();
        let join = join_on(ng, mode);
        let cuth = cuth_on() && !matches!(mode, PMode::Prefix(..));
        let mut v = Vec::new();
        let push_layer = |v: &mut Vec<It>, ci: usize, li: usize, g: usize, pre_n: bool| {
            let l = self.cards[ci].layers[li].l;
            if li == 0 {
                if ci > 0 {
                    v.push(It::In(ci, g));
                }
            } else {
                v.push(It::Post(ci, li - 1, g));
            }
            for x in self.tp.osplit[l].iter().filter(|x| x.0 != ci) {
                // GLM_CUT_HELP: the card before this one pushed it right after its hand-over (push_cut_help)
                if cuth && li == 0 && ci > 0 && x.0 == ci - 1 {
                    continue;
                }
                v.push(It::Help(ci, li, x.0, g));
            }
            v.push(if pre_n { It::PreN(ci, li, g) } else { It::Pre(ci, li, g) });
        };
        // GLM_CUT_HELP: card ci's o_proj help for card ci + 1's first layer of group g, right after card ci's hand-over of g
        let push_cut_help = |v: &mut Vec<It>, ci: usize, g: usize| {
            if cuth && ci + 1 < nc {
                let l = self.cards[ci + 1].layers[0].l;
                if self.tp.osplit[l].iter().any(|x| x.0 == ci) {
                    v.push(It::Help(ci + 1, 0, ci, g));
                }
            }
        };
        if let PMode::Prefix(lim, out) = mode {
            for li in 0..=lim {
                push_layer(&mut v, 0, li, 0, false);
            }
            if out {
                v.push(It::Post(0, lim, 0));
                v.push(It::Out(0, 0));
            }
            return v;
        }
        if matches!(mode, PMode::GLaunch | PMode::Gated) {
            for g in 0..ng {
                v.push(It::Gate(g));
            }
        }
        for ci in 0..nc {
            let card = &self.cards[ci];
            let nlc = card.layers.len();
            let (start, out) = match mode {
                PMode::Main(lim, out) if ci == 0 => {
                    for li in 0..=lim {
                        for g in 1..ng {
                            push_layer(&mut v, 0, li, g, false);
                        }
                    }
                    (lim + 1, out)
                }
                _ => (0, false),
            };
            for li in start..nlc {
                let jn = join && ci == 0 && self.cfg.dense[card.layers[li].l];
                for g in 0..ng {
                    push_layer(&mut v, ci, li, g, jn);
                }
                if jn {
                    v.push(It::Join(li));
                }
            }
            for g in 0..ng {
                if out && g == 0 {
                    push_cut_help(&mut v, ci, g);
                    continue;
                }
                v.push(It::Post(ci, nlc - 1, g));
                v.push(It::Out(ci, g));
                push_cut_help(&mut v, ci, g);
            }
        }
        for j in 0..nc - 1 {
            if self.tp.head_rows(j) > 0 {
                for g in 0..ng {
                    v.push(It::HeadHelp(j, g));
                }
            }
        }
        // the rest of a started pass: A's post of the started part's last layer joins no side stream (see It::PostNs)
        if let PMode::Main(lim, false) = mode {
            for it in v.iter_mut() {
                if let It::Post(0, li, 0) = *it {
                    if li == lim {
                        *it = It::PostNs(0, li, 0);
                    }
                }
            }
        }
        v
    }

    fn pipe_key(&self, gs: &[Grp], mode: PMode) -> Vec<u64> {
        let side = self.pipe_side && gs.len() > 1;
        let mt = match mode {
            PMode::Normal => 0u64,
            PMode::Prefix(l, o) => 1 << 32 | (l as u64) << 1 | o as u64,
            PMode::Main(l, o) => 2 << 32 | (l as u64) << 1 | o as u64,
            PMode::GLaunch | PMode::Gated => 3 << 32,
        };
        let jc = (join_on(gs.len(), mode) as u64) << 12 | (cuth_on() as u64) << 13 | (b2_on(self.cards.len(), gs.len(), mode) as u64) << 14;
        let mut k = vec![mt, gs.len() as u64, self.mb_direct as u64 | (self.mb_kcp as u64) << 1 | (self.tp.kflag as u64) << 2 | (side as u64) << 4 | (self.tp.df as u64) << 5 | jc];
        for g in gs {
            k.push(g.rows as u64);
            for u in &g.runs {
                k.extend([u.r0, u.n, u.kv, u.bound, u.bound_s, dense_rows(u)].map(|x| x as u64));
            }
        }
        k
    }

    /// Enqueues one item on its card's stream (that card's context is current).
    unsafe fn enq_item(&self, it: It, gs: &[Grp], hps: &[Hp], o: &EnqOpt) -> Result<()> {
        let (cfg, cards, tp, p2p) = (&self.cfg, &self.cards, &self.tp, &self.p2p);
        let hid = cfg.hid;
        unsafe {
            match it {
                It::In(ci, g) => {
                    let card = &cards[ci];
                    let (w, n) = (wk(card, Wsel::G(g)), gs[g].rows);
                    flag_wait(&card.k, &card.s, tp.kflag, crate::engine::start_flag(cards, tp, p2p, g, ci), 1)?;
                    if p2p[ci - 1][ci] {
                        let pw = wk(&cards[ci - 1], Wsel::G(g));
                        if o.cap {
                            let nw = (n * hid / 2) as u32;
                            card.s.launch(&card.k.cp16, nw.div_ceil(1024), 256u32, 0, (w.x.ptr(), pw.x.ptr(), nw))?;
                        } else {
                            card.ctx.copy_peer(w.x.ptr(), &cards[ci - 1].ctx, pw.x.ptr(), n * hid * 2, &card.s)?;
                        }
                    } else {
                        crate::engine::st_htod(&card.k, &card.s, w.x.ptr(), hps[g].px as *const u16, n * hid)?;
                    }
                }
                It::Help(ci, li, j, g) => crate::engine::enq_o_help_s(cfg, cards, tp, p2p, ci, li, j, gs[g].rows, Wsel::G(g), gs[g].gp, o.cap, o.alt)?,
                It::Pre(ci, li, g) | It::PreN(ci, li, g) => {
                    // GLM_FILL_B2: group B's layer on card 0's second stream reads group A's K/V rows of the layer, which A's part of
                    // the layer on the main stream writes before its picks: wait for A's done flag of the layer (dense layers of a
                    // started pass ran A's part in the started part)
                    let l = cards[ci].layers[li].l;
                    if o.alt && ci == 0 && g == 1 && !cfg.dense[l] {
                        let card = &cards[0];
                        flag_wait(&card.k, &card.s2, tp.kflag, hps[0].flags.add::<u32>(crate::engine::fi(hps[0].nlmax + l)), 1)?;
                    }
                    let on = EnqOpt { noffn: matches!(it, It::PreN(..)), ..*o };
                    enq_pre(cfg, cards, tp, p2p, ci, li, gs[g].gp, gs[g].rows, &gs[g].runs, &hps[g], None, &on)?
                }
                It::Join(li) => crate::engine::enq_dense_join(cfg, &cards[0], li, gs[0].rows, gs[1].rows)?,
                It::Gate(g) => {
                    let card = &cards[0];
                    let (w, n) = (wk(card, Wsel::G(g)), gs[g].rows);
                    flag_wait(&card.k, &card.s, tp.kflag, tp.start(g, 0), 1)?;
                    crate::engine::st_htod(&card.k, &card.s, w.x.ptr(), hps[g].px as *const u16, n * hid)?;
                }
                It::Post(ci, li, g) => enq_post(cfg, &cards[ci], tp, li, gs[g].gp, gs[g].rows, &hps[g], o)?,
                It::PostNs(ci, li, g) => {
                    let on = EnqOpt { side: false, ..*o };
                    enq_post(cfg, &cards[ci], tp, li, gs[g].gp, gs[g].rows, &hps[g], &on)?
                }
                It::Out(ci, g) => {
                    let card = &cards[ci];
                    let (w, n) = (wk(card, Wsel::G(g)), gs[g].rows);
                    if card.head.is_some() {
                        enq_head_lead(cfg, card, tp, ci, Wsel::G(g), gs[g].gp, w.x.ptr(), n, hps[g].logits)?;
                    } else {
                        let st = if o.alt { &card.s2 } else { &card.s };
                        if !p2p[ci][ci + 1] {
                            crate::engine::st_dtoh(&card.k, st, hps[g].px, w.x.ptr(), n * hid)?;
                        }
                        flag_set(&card.k, st, tp.kflag, crate::engine::start_flag(cards, tp, p2p, g, ci + 1), 1)?;
                    }
                }
                It::HeadHelp(j, g) => enq_head_help(cfg, &cards[j], tp, j, gs[g].gp, gs[g].rows, hps[g].logits)?,
            }
        }
        Ok(())
    }

    /// One pipelined step: `rows` (at most RMAX; a lane's rows next to each other, consecutive positions), group A =
    /// rows[..split], group B = the rest (`split` = rows.len(): one group, the plain step). `graph`: one CUDA graph a card
    /// (captured when the step's shape changes), else eager launches interleaved with the CPU lane. Afterwards
    /// [`Engine::row_logits`] holds every row's logits; every row has the bits of the same row in a one-row step.
    pub fn step_rows(&mut self, rows: &[Row], split: usize, graph: bool) -> Result<()> {
        if let Some(q) = self.pre.take() {
            let pos: Vec<(usize, usize)> = rows.iter().map(|r| (r.lane, r.pos)).collect();
            if self.pfx.is_some() || !graph || split != q.split || pos != q.rows {
                bail!("a pass launched early (GLM_PRELAUNCH, split {}, {} rows) does not come with its rows (split {split}, {} rows)", q.split, q.rows.len(), rows.len());
            }
            return self.step_rows_m(rows, split, graph, PMode::Gated);
        }
        let mode = match self.pfx.take() {
            None => PMode::Normal,
            Some(p) => {
                let na = p.rows.len();
                if !graph || split != na || rows.len() < na || rows[..na] != p.rows[..] {
                    bail!("a pass whose first {na} rows started early does not continue with them (split {split}, {} rows)", rows.len());
                }
                // GLM_FILL_DEPTH: A's layers the CPU served during the drafting are not served again
                self.pfx_served = p.moe[..p.next].to_vec();
                PMode::Main(p.lim, p.out)
            }
        };
        let r = self.step_rows_m(rows, split, graph, mode);
        self.pfx_served.clear();
        r
    }

    /// Where a started pass stops on card 0: its first MoE layer (A's picks wait there for the CPU lane), or all of card 0's layers.
    /// GLM_FILL_DEPTH=n (default 0 = that): through card 0's (n + 1)-th MoE layer (at most its last), and the CPU lane serves A's
    /// MoE layers of the started part while the MTP chain drafts (their layer numbers are the third value; empty for n = 0).
    fn pfx_plan(&self) -> (usize, bool, Vec<usize>) {
        let c0 = &self.cards[0];
        let moe: Vec<usize> = (0..c0.layers.len()).filter(|&li| !self.cfg.dense[c0.layers[li].l]).collect();
        if moe.is_empty() {
            return (c0.layers.len() - 1, true, Vec::new());
        }
        let depth = std::env::var("GLM_FILL_DEPTH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        if depth == 0 {
            return (moe[0], false, Vec::new());
        }
        let k = depth.min(moe.len() - 1);
        (moe[k], false, moe[..=k].iter().map(|&li| c0.layers[li].l).collect())
    }

    /// GLM_FILL_DEPTH: serves the started part's next MoE layer of group A when its picks are in (the CPU lane's job beside the MTP
    /// chain, whose own waits call this). Returns whether it ran one. Legal: A's jobs read and write A's own mailbox rows and flags
    /// (the chain uses flag set GMAX and rows RMAX ..), in A's layer order, exactly the calls the rest of the pass would make.
    pub(crate) fn pfx_serve_one(&mut self) -> Result<bool> {
        let (l, rows) = match self.pfx.as_ref() {
            Some(p) if p.next < p.moe.len() => (p.moe[p.next], p.rows.len()),
            _ => return Ok(false),
        };
        let gp = Gp { g: 0, a: 0 };
        if !self.picks_ready(gp, l) {
            return Ok(false);
        }
        self.cpu_layer_g(gp, l, rows, false)?;
        if let Some(p) = self.pfx.as_mut() {
            p.next += 1;
        }
        self.pstats.pfx_served += 1;
        Ok(true)
    }

    /// Whether a started pass has A layers left for the chain's waits to serve.
    pub(crate) fn pfx_pending(&self) -> bool {
        self.pfx.as_ref().is_some_and(|p| p.next < p.moe.len())
    }

    /// GLM_FILL_DEPTH: waits until row group `gp`'s picks of layer `l` are in, serving the started part's A layers meanwhile.
    pub(crate) fn wait_picks_serving(&mut self, gp: Gp, l: usize) -> Result<()> {
        let t0 = Instant::now();
        let mut spins = 0u64;
        while self.pfx_pending() && !self.picks_ready(gp, l) {
            if !self.pfx_serve_one()? {
                spins += 1;
                if spins & 0xf_ffff == 0 && t0.elapsed().as_secs_f64() > Self::wait_s() {
                    bail!("layer {l} (flag set {}): no picks within {:.0} s while serving the started pass: {}", gp.g, Self::wait_s(), self.flag_state());
                }
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    /// GLM_FILL_DEPTH: waits for card `ci`'s (second) stream like Engine::sync_card, serving the started part's A layers meanwhile.
    pub(crate) fn sync_serving(&mut self, ci: usize, alt: bool, what: &str) -> Result<()> {
        if !self.pfx_pending() {
            return self.sync_card(ci, alt, what);
        }
        let s = {
            let c = &self.cards[ci];
            (if alt { &c.s2 } else { &c.s }).raw() as usize
        };
        let t0 = Instant::now();
        loop {
            let r = unsafe { fe_cuda::ffi::cuStreamQuery(s as _) };
            if r == 0 {
                return Ok(());
            }
            if r != 600 {
                bail!("card {ci}: cuStreamQuery {r} ({what})");
            }
            if !self.pfx_serve_one()? {
                if t0.elapsed().as_secs_f64() > Self::wait_s() {
                    bail!("card {ci} did not finish {what} within {:.0} s: {}", Self::wait_s(), self.flag_state());
                }
                std::hint::spin_loop();
            }
        }
    }

    /// Starts a pass with group A = `rows_a` only (graph mode, one lane): its card-0 layers up to the first MoE layer run (and pick)
    /// while the host does other work (MTP drafts on the second streams, Engine::mtp_alt); the next [`Engine::step_rows`] must be
    /// the pass with rows_a first and split = rows_a.len(). The flags are cleared here, not there; so are the stale latent rows.
    pub fn step_rows_prefix(&mut self, rows_a: &[Row]) -> Result<()> {
        if self.pfx.is_some() || self.lanes != 1 || !self.graphs || rows_a.is_empty() {
            bail!("a pass cannot be started early here");
        }
        let (lim, out, moe) = self.pfx_plan();
        self.step_rows_m(rows_a, rows_a.len(), true, PMode::Prefix(lim, out))?;
        self.pfx = Some(Pfx { rows: rows_a.to_vec(), lim, out, moe, next: 0 });
        self.pstats.prefixes += 1;
        Ok(())
    }

    /// GLM_PRELAUNCH: launches the graphs of the pass `rows` / `split` (graph mode, one lane) before its tokens are known: only the
    /// positions of `rows` count (their tokens are placeholders). The flags are cleared, every card's positions, cos / sin and
    /// stale latent-row clears are enqueued, and every card's graph goes up from its own thread (joined before the pass enqueues
    /// anything); card 0's graph starts by waiting for the host's start flag of each group and takes the group's rows from pinned
    /// host memory (It::Gate). The next [`Engine::step_rows`] must bring the same positions and split; until then every card's
    /// main stream is taken, so the MTP chain drafts on the second streams (Engine::mtp_alt). Legal: the graphs read the rows'
    /// tokens only through card 0's input rows, which the host writes before it raises the flags.
    pub fn step_rows_prelaunch(&mut self, rows: &[Row], split: usize) -> Result<()> {
        if self.pfx.is_some() || self.pre.is_some() || self.lanes != 1 || !self.graphs || rows.is_empty() {
            bail!("a pass cannot be launched early here");
        }
        self.step_rows_m(rows, split, true, PMode::GLaunch)?;
        self.pre = Some(Pre { rows: rows.iter().map(|r| (r.lane, r.pos)).collect(), split });
        Ok(())
    }

    /// Drops a pass launched early that will not follow (an error between): its graphs wait on flags nobody raises, so the
    /// streams are released by Engine::unstick (the sequence starts again, as after any watchdog error).
    pub fn drop_prelaunch(&mut self) -> Result<()> {
        let _ = join_pfx_launches();
        if self.pre.take().is_some() {
            self.unstick()?;
        }
        Ok(())
    }

    /// Drops a started pass (its graphs run to their end by themselves; the next pass clears the flags).
    pub fn drop_prefix(&mut self) {
        let _ = join_pfx_launches();
        // GLM_FILL_DEPTH: the started part waits for A's done flags of its MoE layers: serve them first, or its streams never end
        let t0 = Instant::now();
        while self.pfx_pending() && t0.elapsed().as_secs_f64() < Self::wait_s() {
            match self.pfx_serve_one() {
                Ok(true) => {}
                Ok(false) => std::hint::spin_loop(),
                Err(_) => break,
            }
        }
        if self.pfx.take().is_some() {
            for ci in 0..self.cards.len() {
                let _ = self.cards[ci].ctx.bind();
                let _ = self.cards[ci].s.sync();
            }
        }
    }

    fn step_rows_m(&mut self, rows: &[Row], split: usize, graph: bool, mode: PMode) -> Result<()> {
        // a started pass's own launch threads (GLM_PAR_LAUNCH=2) are done before this pass enqueues or evicts anything
        join_pfx_launches()?;
        let t0 = Instant::now();
        let main = matches!(mode, PMode::Main(..));
        let prefix = matches!(mode, PMode::Prefix(..));
        let gl = matches!(mode, PMode::GLaunch);
        let gated = matches!(mode, PMode::Gated);
        // a prelaunch's host time is the drafting's, not the pass's (its captures stay counted)
        let ps0 = self.pstats;
        let gs = self.pipe_groups(rows, split, graph)?;
        let s0 = self.stats;
        let hid = self.cfg.hid;
        let toks: Vec<u32> = rows.iter().map(|r| r.tok).collect();
        self.preload_embeddings(&toks)?;
        let th0 = Instant::now();
        // the rest of a started pass (GLM_FILL) leaves group A's host rows alone: when card 0 has no MoE layer the started part
        // already handed A over to card 1 through these pinned rows (Out(0, A) writes them with A's state when the link has no
        // peer copies), and card 1 reads them in this pass; writing A's embeddings here again overwrote that state (w7 dev: every
        // k3.f run DIFFERS from token 1). A's positions / cos / sin went to every card in the started part.
        for (i, r) in rows.iter().enumerate() {
            if main && i < split {
                continue;
            }
            self.host_row(i, r.tok, r.pos);
        }
        // the lanes of the step: (lane, first position, last position)
        let mut lanes: Vec<(usize, usize, usize)> = Vec::new();
        for r in rows {
            match lanes.iter_mut().find(|x| x.0 == r.lane) {
                Some(x) => {
                    x.1 = x.1.min(r.pos);
                    x.2 = x.2.max(r.pos);
                }
                None => lanes.push((r.lane, r.pos, r.pos)),
            }
        }
        let hps: Vec<Hp> = gs.iter().map(|g| self.hp_g(g.gp)).collect();
        // a started pass cleared the flags; its group A's flags are live now (a prelaunched pass: cleared at its launch)
        if !main && !gated {
            self.reset_flags();
        }
        let th1 = Instant::now();
        self.pstats.t_rows += (th1 - th0).as_secs_f64();
        let nc = self.cards.len();
        // a graph reads keys past a run's rows: those latent rows must be zero
        let zero: Vec<(usize, usize)> = if graph && !main && !gated {
            lanes.iter().filter(|x| self.dirty[x.0] > x.1).map(|x| (x.0 * self.ctx + x.1, x.0 * self.ctx + self.dirty[x.0])).collect()
        } else {
            Vec::new()
        };
        let b2 = graph && b2_on(nc, gs.len(), mode);
        for ci in (0..nc).filter(|_| !gated) {
            let card = &self.cards[ci];
            card.ctx.bind()?;
            // GLM_FILL_B2: group B's card-0 part reads its rows on the second stream
            let st = if b2 && ci == 0 { &card.s2 } else { &card.s };
            for gr in gs.iter().filter(|gr| !(main && gr.gp.g == 0)) {
                let w = wk(card, Wsel::G(gr.gp.g));
                let (a, n) = (gr.gp.a, gr.rows);
                unsafe {
                    // a prelaunched pass: card 0's graph takes its rows itself (It::Gate)
                    if ci == 0 && !gl {
                        st.memcpy_htod(w.x.ptr(), &self.px.as_slice()[a * hid..(a + n) * hid])?;
                    }
                    st.memcpy_htod(w.pos.ptr(), &self.pos_h.as_slice()[a..a + n])?;
                    st.memcpy_htod(w.cs.ptr(), &self.cs_h.as_slice()[a * 64..(a + n) * 64])?;
                }
            }
            // GLM_FILL_B2: a helper's help on its second stream may read the rows' cos / sin (q split): they are on the card first
            if b2 && ci > 0 {
                card.s.sync()?;
            }
            for &(a, b) in &zero {
                for lw in &card.layers {
                    card.s.memset_d8(lw.lat.ptr().add::<u16>(a * LATW), 0, (b - a) * LATW * 2)?;
                }
            }
        }
        // a prelaunched pass: the rows are in pinned host memory now; raise card 0's start flag of every group
        if gated {
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            for gr in &gs {
                let ix = self.tp.start_ix(gr.gp.g, 0);
                unsafe { std::ptr::write_volatile(self.tp.flags.as_mut_ptr().add(ix), 1) };
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                crate::engine::flush_flags(unsafe { self.tp.flags.as_ptr().add(ix) } as *const u8, 4);
            }
        }
        self.pstats.t_up += th1.elapsed().as_secs_f64();
        let items_all = self.pipe_items_mode(gs.len(), mode);
        // GLM_FILL_B2: group B's card-0 part (and its helps) to the second streams, the rest as usual
        let cuth = cuth_on();
        let items: Vec<It> = items_all.iter().copied().filter(|it| !(b2 && b2_alt(it, cuth))).collect();
        let items2: Vec<It> = if b2 { items_all.iter().copied().filter(|it| b2_alt(it, cuth)).collect() } else { Vec::new() };
        let o = EnqOpt { dump: false, bound: 0, ev: None, direct: self.mb_direct, reset: false, cap: graph, kcp: self.mb_kcp, kv: 0,
            side: self.pipe_side && gs.len() > 1, mtp: false, alt: false, noffn: false };
        if (prefix || gl || gated) && !graph {
            bail!("a started or prelaunched pass needs graph mode");
        }
        let lane_dyn = lane_dyn_on();
        let moe = |e: &Engine, ci: usize, li: usize| -> Option<usize> {
            let l = e.cards[ci].layers[li].l;
            if e.cfg.dense[l] { None } else { Some(l) }
        };
        if graph {
            let key = self.pipe_key(&gs, mode);
            let have = self.pkey.iter().position(|k| *k == key);
            if gated && have.is_none() {
                bail!("a prelaunched pass lost its graphs before it ran");
            }
            let gi = if let Some(i) = have {
                // least recently used last
                let k = self.pkey.remove(i);
                self.pkey.push(k);
                for c in self.cards.iter_mut() {
                    let g = c.pg.remove(i);
                    c.pg.push(g);
                }
                self.pkey.len() - 1
            } else {
                let tc = Instant::now();
                let cap = std::env::var("GLM_PIPE_GRAPHS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16).max(1);
                if self.pkey.len() >= cap {
                    self.pkey.remove(0);
                    for c in self.cards.iter_mut() {
                        c.ctx.bind()?;
                        if !c.pg.is_empty() {
                            c.pg.remove(0);
                        }
                    }
                }
                // a failed capture leaves no shape behind
                let n_have = self.pkey.len();
                for j in 0..nc {
                    self.cards[j].ctx.bind()?;
                    self.cards[j].pg.truncate(n_have);
                    let s = &self.cards[j].s;
                    s.begin_capture()?;
                    let r = (|| -> Result<()> {
                        for it in items.iter().filter(|it| it.card() == j) {
                            unsafe { self.enq_item(*it, &gs, &hps, &o)? };
                        }
                        Ok(())
                    })();
                    let g = crate::engine::end_capture_log(s, &format!("pipelined pass card {j} shape {} of {cap}", n_have + 1));
                    r?;
                    let g = g?;
                    self.cards[j].pg.push(g);
                }
                self.pkey.push(key);
                self.pstats.captures += 1;
                self.pstats.t_capture += tc.elapsed().as_secs_f64();
                n_have
            };
            // GLM_FILL_B2: the second-stream graphs of this shape (own small cache), launched first: card 0's B part can start at once
            if b2 {
                let key2 = self.pipe_key(&gs, mode);
                let i2 = match self.pg2.iter().position(|x| x.0 == key2) {
                    Some(i) => {
                        let x = self.pg2.remove(i);
                        self.pg2.push(x);
                        self.pg2.len() - 1
                    }
                    None => {
                        let cap = std::env::var("GLM_PIPE_GRAPHS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16).max(1);
                        if self.pg2.len() >= cap {
                            self.pg2.remove(0);
                        }
                        let o2 = EnqOpt { alt: true, ..o };
                        let mut gv: Vec<Option<fe_cuda::Graph>> = Vec::new();
                        for j in 0..nc {
                            if !items2.iter().any(|it| it.card() == j) {
                                gv.push(None);
                                continue;
                            }
                            self.cards[j].ctx.bind()?;
                            let s2 = &self.cards[j].s2;
                            s2.begin_capture()?;
                            let r = (|| -> Result<()> {
                                for it in items2.iter().filter(|it| it.card() == j) {
                                    unsafe { self.enq_item(*it, &gs, &hps, &o2)? };
                                }
                                Ok(())
                            })();
                            let g = crate::engine::end_capture_log(s2, &format!("rest of a started pass, second stream, card {j}"));
                            r?;
                            gv.push(Some(g?));
                        }
                        self.pg2.push((key2, gv));
                        self.pstats.captures += 1;
                        self.pg2.len() - 1
                    }
                };
                for j in 0..nc {
                    if let Some(g) = &self.pg2[i2].1[j] {
                        self.cards[j].ctx.bind()?;
                        g.launch(&self.cards[j].s2)?;
                    }
                }
            }
            let tl = Instant::now();
            // GLM_PAR_LAUNCH (default on): the graphs of cards 1 .. go up from one short-lived thread each while this thread launches
            // card 0's and goes straight on to the CPU lane: a launch of a whole-card graph takes ~1.6 ms of host time (w2: 6.3 ms for
            // four, in front of the CPU lane every pass). The cards wait on each other through flags in pinned memory, so the order
            // of the launches does not matter; the threads only carry raw handles and are joined before the pass ends.
            // GLM_PAR_LAUNCH=2: card 0's graph too from its own thread (the engine thread goes straight to the CPU lane: in the rest
            // of a started pass group A's picks of the first MoE layer are ready, so its CPU job runs during the launches); a started
            // pass's launches are not waited for at all (the drafting chain goes on at once; join_pfx_launches). Card 0's stream has
            // its inputs enqueued above, before the thread exists, so the stream order is the same as with serial launches.
            let plv = std::env::var("GLM_PAR_LAUNCH").unwrap_or_default();
            let par = nc > 1 && (plv == "1" || plv == "2");
            // GLM_PRELAUNCH: GLaunch sends every card's graph up from its own thread, not waited for (joined at the pass); Gated
            // launches nothing
            let all = (par && plv == "2") || gl;
            let j0 = if all { 0 } else { 1 };
            let raws: Vec<(usize, usize, usize)> = if gated {
                Vec::new()
            } else {
                (j0..nc).map(|j| (self.cards[j].ctx.raw() as usize, self.cards[j].pg[gi].raw_exec(), self.cards[j].s.raw() as usize)).collect()
            };
            if (all && prefix) || gl {
                let mut q = PFX_LAUNCH.lock().unwrap_or_else(|e| e.into_inner());
                for &(c, g, s) in &raws {
                    q.push(std::thread::spawn(move || unsafe { launch_off_cpu(c, g, s) }));
                }
            }
            let detached = (all && prefix) || gl || gated;
            let r: Result<()> = std::thread::scope(|sc| {
                let hs: Vec<_> = if par && !detached {
                    raws.iter().map(|&(c, g, s)| sc.spawn(move || unsafe { launch_off_cpu(c, g, s) })).collect()
                } else {
                    Vec::new()
                };
                let js: Vec<usize> = if all || gated { Vec::new() } else if par { vec![0] } else { (0..nc).collect() };
                for j in js {
                    self.cards[j].ctx.bind()?;
                    self.cards[j].pg[gi].launch(&self.cards[j].s)?;
                }
                self.pstats.t_launch += tl.elapsed().as_secs_f64();
                self.pstats.t_pre += t0.elapsed().as_secs_f64();
                let lane = (|| -> Result<()> {
                    if prefix || gl {
                        return Ok(());
                    }
                    // glm53-tail GLM_TQ_CHAIN: the same calls in the same order as one fe-tq chain
                    if self.tq_chain && self.tq_rec && self.exec.as_ref().is_some_and(|x| x.chain_ok()) {
                        let mut calls = Vec::new();
                        for ci in 0..nc {
                            for li in 0..self.cards[ci].layers.len() {
                                if let Some(l) = moe(self, ci, li) {
                                    for gr in &gs {
                                        // GLM_FILL_DEPTH: A's layers served during the drafting
                                        if gr.gp.g == 0 && self.pfx_served.contains(&l) {
                                            continue;
                                        }
                                        calls.push((gr.gp, l, gr.rows));
                                    }
                                }
                            }
                        }
                        return self.cpu_lane_chain(&calls);
                    }
                    if lane_dyn {
                        return self.cpu_lane_dyn(&gs);
                    }
                    let served = std::mem::take(&mut self.pfx_served);
                    // the picks waits by place (PipeStats::w_start / w_cut / w_rest): timing only
                    let mut first = true;
                    for ci in 0..nc {
                        let mut card_first = true;
                        for li in 0..self.cards[ci].layers.len() {
                            if let Some(l) = moe(self, ci, li) {
                                let w0 = self.stats.t_wait;
                                for gr in &gs {
                                    // GLM_FILL_DEPTH: A's layers served during the drafting
                                    if gr.gp.g == 0 && served.contains(&l) {
                                        continue;
                                    }
                                    self.cpu_layer_g(gr.gp, l, gr.rows, false)?;
                                }
                                let dw = self.stats.t_wait - w0;
                                if first {
                                    self.pstats.w_start += dw;
                                } else if card_first {
                                    self.pstats.w_cut += dw;
                                } else {
                                    self.pstats.w_rest += dw;
                                }
                                first = false;
                                card_first = false;
                            }
                        }
                    }
                    Ok(())
                })();
                for h in hs {
                    let rc = h.join().map_err(|_| anyhow::anyhow!("a graph launch thread panicked"))?;
                    if rc != 0 {
                        bail!("a card's graph launch failed (CUresult {rc})");
                    }
                }
                lane
            });
            r?;
            // GLM_MTP_EARLYCU: the next pass's catch-up rows of the fed drafts, beside the end of this one (crate::mtp::mtp_early)
            if !prefix && !gl {
                if let Some(req) = self.mtp.as_mut().and_then(|m| m.early_req.take()) {
                    self.mtp_early(&gs, req)?;
                }
            }
        } else {
            self.pstats.t_pre += t0.elapsed().as_secs_f64();
            // at most two CPU jobs behind the enqueued work: the launch queues stay short and the cards never wait for the host's launches
            let mut pend: VecDeque<(Gp, usize, usize)> = VecDeque::new();
            for it in &items {
                self.cards[it.card()].ctx.bind()?;
                unsafe { self.enq_item(*it, &gs, &hps, &o)? };
                if let It::Pre(ci, li, g) = *it {
                    if let Some(l) = moe(self, ci, li) {
                        pend.push_back((gs[g].gp, l, gs[g].rows));
                    }
                }
                while pend.len() > 2 {
                    let (gp, l, n) = pend.pop_front().unwrap();
                    self.cpu_layer_g(gp, l, n, false)?;
                }
            }
            while let Some((gp, l, n)) = pend.pop_front() {
                self.cpu_layer_g(gp, l, n, false)?;
            }
        }
        if prefix || gl {
            if gl {
                let (c, tc) = (self.pstats.captures, self.pstats.t_capture);
                self.pstats = ps0;
                self.pstats.captures = c;
                self.pstats.t_capture = tc;
            }
            // the started (prelaunched) part runs on (waits); the rest of the pass follows in Engine::step_rows
            return Ok(());
        }
        let ts = Instant::now();
        for ci in (0..nc).rev() {
            self.cards[ci].ctx.bind()?;
            self.sync_card(ci, false, "a pipelined pass")?;
        }
        // GLM_FILL_B2: the second streams' part of the pass
        if graph && b2_on(nc, gs.len(), mode) {
            for ci in 0..nc {
                if items_all.iter().any(|it| it.card() == ci && b2_alt(it, cuth_on())) {
                    self.cards[ci].ctx.bind()?;
                    self.sync_card(ci, true, "the second-stream part of a pipelined pass")?;
                }
            }
        }
        self.pstats.t_sync += ts.elapsed().as_secs_f64();
        // the rows' states after the last layer, for the MTP layer (one lane)
        if self.mtp_live() {
            for gr in &gs {
                let r0 = gr.gp.a;
                self.mtp_grab(Wsel::G(gr.gp.g), 0, rows[r0].pos, gr.rows)?;
            }
        }
        for &(ln, _, b) in &lanes {
            self.dirty[ln] = if graph { (b + 1).min(TOPK) } else { self.dirty[ln].max((b + 1).min(TOPK)) };
        }
        let st = self.stats;
        let p = &mut self.pstats;
        p.steps += 1;
        p.rows += rows.len() as u64;
        p.t_total += t0.elapsed().as_secs_f64();
        p.t_cpu += st.t_cpu - s0.t_cpu;
        p.t_wait += st.t_wait - s0.t_wait;
        for i in 0..8 {
            p.tq[i] += st.tq[i] - s0.tq[i];
        }
        p.ram_bytes += st.ram_bytes - s0.ram_bytes;
        p.ram_picks += st.ram_picks - s0.ram_picks;
        self.stats.steps += 1;
        self.stats.rows += rows.len() as u64;
        Ok(())
    }

    /// GLM_LANE_DYN (and GLM_FILL_B2): the CPU lane of a graph pass serves the groups' MoE layers in the order their picks arrive,
    /// each group in layer order, group A first when both are ready. Every job reads and writes its own group's mailbox rows and
    /// flags only (and fe-tq's results do not depend on the call order), so the order changes no value. Waits: the first one is
    /// the pass start (PipeStats::w_start), the rest w_rest.
    fn cpu_lane_dyn(&mut self, gs: &[Grp]) -> Result<()> {
        let mut ls: Vec<usize> = Vec::new();
        for c in &self.cards {
            for lw in &c.layers {
                if !self.cfg.dense[lw.l] {
                    ls.push(lw.l);
                }
            }
        }
        let n = gs.len();
        let mut cur = vec![0usize; n];
        // GLM_FILL_DEPTH: A's first layers were served during the drafting (card 0's MoE layers come first in `ls`)
        let served = std::mem::take(&mut self.pfx_served);
        while cur[0] < ls.len() && served.contains(&ls[cur[0]]) {
            cur[0] += 1;
        }
        let mut first = true;
        while (0..n).any(|g| cur[g] < ls.len()) {
            let ready = (0..n).find(|&g| cur[g] < ls.len() && self.picks_ready(gs[g].gp, ls[cur[g]]));
            match ready {
                Some(g) => {
                    self.cpu_layer_g(gs[g].gp, ls[cur[g]], gs[g].rows, false)?;
                    cur[g] += 1;
                    first = false;
                }
                None => {
                    let ts = Instant::now();
                    let mut spins = 0u64;
                    while !(0..n).any(|g| cur[g] < ls.len() && self.picks_ready(gs[g].gp, ls[cur[g]])) {
                        spins += 1;
                        if spins & 0xf_ffff == 0 && ts.elapsed().as_secs_f64() > Self::wait_s() {
                            bail!("dynamic CPU lane: no group's picks within {:.0} s (next layers {:?}): {}", Self::wait_s(),
                                (0..n).map(|g| ls.get(cur[g]).copied()).collect::<Vec<_>>(), self.flag_state());
                        }
                        std::hint::spin_loop();
                    }
                    let dw = ts.elapsed().as_secs_f64();
                    self.stats.t_wait += dw;
                    if first {
                        self.pstats.w_start += dw;
                    } else {
                        self.pstats.w_rest += dw;
                    }
                }
            }
        }
        Ok(())
    }

    /// One token for each row (lane, token, position). One row: the one-row decode step of its lane ([`Engine::decode`]);
    /// more: one pipelined step, two groups when `pipe` (A = the first half), else one. Logits in [`Engine::row_logits`].
    pub fn decode_rows(&mut self, rows: &[Row], pipe: bool) -> Result<()> {
        if rows.len() == 1 {
            self.select_lane(rows[0].lane)?;
            return self.decode(rows[0].tok, rows[0].pos);
        }
        let split = if pipe { rows.len().div_ceil(2) } else { rows.len() };
        let g = self.graphs;
        self.step_rows(rows, split, g)
    }

    /// Bit checks of the pipelined step against one-row eager steps (the plain decode step of M2, no pipeline): `nl`
    /// lanes with prompts of `plen` tokens (lane i from toks[i * stride]), `k` teacher-forced positions after them. Shapes:
    /// one row a lane in one group and in two groups, eager and graph; one lane with three rows a step (two in A, one in
    /// B: the verify-row shape); two lanes with two rows each; past 2,048 keys a run across the switch. Every row's
    /// logits are compared bit for bit (FNV of the f32 row).
    pub fn pipe_test(&mut self, toks: &[u32], nl: usize, plen: usize, k: usize) -> Result<String> {
        let nl = nl.min(self.lanes).max(1);
        if plen + k > self.ctx {
            bail!("pipe test: prompt {plen} + {k} positions do not fit the {} cells of a lane", self.ctx);
        }
        let stride = (toks.len().saturating_sub(plen + k) / nl.max(1)).max(1);
        if (nl - 1) * stride + plen + k > toks.len() {
            bail!("pipe test: {} tokens are too few", toks.len());
        }
        let keep = self.lane;
        let seq = |i: usize| &toks[i * stride..i * stride + plen + k];
        let mut rep = String::new();
        let mut bad = 0usize;
        // references: prompt, then one-row eager steps
        let mut refs: Vec<Vec<u64>> = Vec::new();
        for i in 0..nl {
            self.select_lane(i)?;
            let s = seq(i);
            self.feed(&s[..plen], 0, Path::Auto)?;
            let mut h = Vec::new();
            for t in 0..k {
                self.step_opt(&s[plen + t..plen + t + 1], plen + t, false, true, None)?;
                h.push(fnv(self.row_logits(0)));
            }
            refs.push(h);
        }
        rep += &format!("references: {nl} lanes, prompts of {plen} tokens, {k} one-row eager steps each\n");
        let mut shape = |e: &mut Engine, name: &str, per: &[(usize, usize)], split_of: &dyn Fn(usize) -> usize, graph: bool| -> Result<()> {
            // per: (lane, rows a step); steps until a lane's k positions are used
            let steps = per.iter().map(|x| k / x.1).min().unwrap_or(0);
            let (mut n, mut d) = (0usize, 0usize);
            for st in 0..steps {
                let mut rows = Vec::new();
                for &(ln, m) in per {
                    for j in 0..m {
                        let t = st * m + j;
                        rows.push(Row { lane: ln, tok: seq(ln)[plen + t], pos: plen + t });
                    }
                }
                e.step_rows(&rows, split_of(rows.len()), graph)?;
                let mut i = 0;
                for &(ln, m) in per {
                    for j in 0..m {
                        n += 1;
                        if fnv(e.row_logits(i)) != refs[ln][st * m + j] {
                            d += 1;
                        }
                        i += 1;
                    }
                }
            }
            bad += d;
            rep += &format!("{name} ({}): {d} of {n} logit rows differ\n", if graph { "graph" } else { "eager" });
            Ok(())
        };
        let one: Vec<(usize, usize)> = (0..nl).map(|i| (i, 1)).collect();
        for graph in [false, true] {
            shape(self, &format!("{nl} lanes, one row each, one group"), &one, &|n| n, graph)?;
            if nl >= 2 {
                shape(self, &format!("{nl} lanes, one row each, two groups"), &one, &|n| n.div_ceil(2), graph)?;
            }
            shape(self, "lane 0, three rows a step, two in A and one in B", &[(0, 3)], &|_| 2, graph)?;
            if nl >= 2 {
                shape(self, "lanes 0 and 1, two rows each, a lane a group", &[(0, 2), (1, 2)], &|_| 2, graph)?;
                shape(self, "lanes 0 and 1, two rows each, one group", &[(0, 2), (1, 2)], &|n| n, graph)?;
            }
        }
        // past 2,048 keys: one run across the switch (rows 2045-2048 in A), two rows after it in B
        let ln = nl - 1;
        if self.ctx >= 2112 && toks.len() >= ln * stride + 2060 {
            let s = &toks[ln * stride..ln * stride + 2060];
            self.select_lane(ln)?;
            self.feed(&s[..2045], 0, Path::Auto)?;
            let mut h = Vec::new();
            for p in 2045..2051 {
                self.step_opt(&s[p..p + 1], p, false, true, None)?;
                h.push(fnv(self.row_logits(0)));
            }
            for graph in [false, true] {
                let rows: Vec<Row> = (2045..2051).map(|p| Row { lane: ln, tok: s[p], pos: p }).collect();
                self.step_rows(&rows, 4, graph)?;
                let d = (0..6).filter(|&i| fnv(self.row_logits(i)) != h[i]).count();
                bad += d;
                rep += &format!("lane {ln}, rows 2045-2048 in A (across 2,048 keys), 2049-2050 in B ({}): {d} of 6 differ\n", if graph { "graph" } else { "eager" });
            }
        } else {
            rep += "past 2,048 keys: skipped (a lane needs 2,112 cells and the tokens)\n";
        }
        self.lane = keep;
        rep += &format!("pipe test: {}\n", if bad == 0 { "PASS" } else { "FAIL" });
        if bad > 0 {
            bail!("{rep}");
        }
        Ok(rep)
    }

    /// Greedy streams on lanes 0 .. s - 1 for each s of `streams`: lane i's prompt is toks[i * stride ..][..plen]. First
    /// every stream alone (its lane, one-row decode steps: the single-stream speed and the reference), then for s >= 2 all
    /// of them at once: a warm-up of 8 passes, then 4 stretches of `n` passes, pipeline on, off, off, on (each continues the
    /// streams). Every stream's tokens must equal its tokens alone. Report lines with epoch times (for card samples).
    pub fn lanes_bench(&mut self, toks: &[u32], streams: &[usize], plen: usize, n: usize, reps: usize) -> Result<String> {
        let smax = streams.iter().copied().max().unwrap_or(1).min(self.lanes).max(1);
        let warm = 8usize;
        let reps = reps.max(1);
        let total = warm + 4 * n * reps;
        if plen + total + 1 > self.ctx {
            bail!("lanes bench: prompt {plen} + {total} tokens do not fit the {} cells of a lane", self.ctx);
        }
        let stride = (toks.len().saturating_sub(plen) / smax).max(1);
        if (smax - 1) * stride + plen > toks.len() {
            bail!("lanes bench: {} tokens are too few", toks.len());
        }
        let keep = self.lane;
        let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let mut rep = String::new();
        let mut alone: Vec<Vec<u32>> = Vec::new();
        let mut bad = 0usize;
        for i in 0..smax {
            self.select_lane(i)?;
            let p = &toks[i * stride..i * stride + plen];
            let tf = Instant::now();
            let f = self.feed(p, 0, Path::Auto)?;
            let ft = tf.elapsed().as_secs_f64();
            let mut out = Vec::new();
            let mut t = argmax(self.last_logits());
            let mut pos = plen;
            for _ in 0..warm {
                out.push(t);
                self.decode(t, pos)?;
                pos += 1;
                t = argmax(self.last_logits());
            }
            let mut rates = Vec::new();
            for _ in 0..4 * reps {
                self.reset_dstats();
                let (t1, e1) = (Instant::now(), now());
                for _ in 0..n {
                    out.push(t);
                    self.decode(t, pos)?;
                    pos += 1;
                    t = argmax(self.last_logits());
                }
                let secs = t1.elapsed().as_secs_f64();
                rates.push(n as f64 / secs);
                if i == 0 {
                    rep += &format!("stream 0 alone, a stretch of {n} tokens: {:.2} tokens/s [epoch {e1:.1}-{:.1}] | {}\n", n as f64 / secs, now(), self.dstats.line());
                }
            }
            out.push(t);
            let mean = rates.iter().sum::<f64>() / rates.len() as f64;
            let (lo, hi) = rates.iter().fold((f64::MAX, 0f64), |a, &r| (a.0.min(r), a.1.max(r)));
            rep += &format!("stream {i} alone (lane {i}, one-row graph steps): prompt {plen} tokens {ft:.3} s ({} path); {} stretches of {n} tokens: {mean:.2} tokens/s \
                (spread {lo:.2}-{hi:.2})\n", if f.card_path { "prompt" } else { "decode" }, rates.len());
            alone.push(out);
        }
        for &s in streams.iter().filter(|&&s| s >= 2 && s <= smax) {
            let mut cur: Vec<u32> = Vec::new();
            let mut pos = vec![plen; s];
            let mut got: Vec<Vec<u32>> = vec![Vec::new(); s];
            let tf = Instant::now();
            for i in 0..s {
                self.select_lane(i)?;
                self.feed(&toks[i * stride..i * stride + plen], 0, Path::Auto)?;
                cur.push(argmax(self.last_logits()));
            }
            let ft = tf.elapsed().as_secs_f64();
            let pass = |e: &mut Engine, pipe: bool, cur: &mut Vec<u32>, pos: &mut Vec<usize>, got: &mut Vec<Vec<u32>>| -> Result<()> {
                let rows: Vec<Row> = (0..s).map(|i| Row { lane: i, tok: cur[i], pos: pos[i] }).collect();
                e.decode_rows(&rows, pipe)?;
                for i in 0..s {
                    got[i].push(cur[i]);
                    cur[i] = argmax(e.row_logits(i));
                    pos[i] += 1;
                }
                Ok(())
            };
            for _ in 0..warm {
                pass(self, true, &mut cur, &mut pos, &mut got)?;
            }
            let mut res = Vec::new();
            let order: Vec<bool> = (0..reps).flat_map(|_| [true, false, false, true]).collect();
            for pipe in order {
                self.reset_pstats();
                let (t1, e1) = (Instant::now(), now());
                for _ in 0..n {
                    pass(self, pipe, &mut cur, &mut pos, &mut got)?;
                }
                let secs = t1.elapsed().as_secs_f64();
                rep += &format!("{s} streams, pipeline {}: {n} passes in {secs:.3} s = {:.2} tokens/s in total, {:.2} a stream [epoch {e1:.1}-{:.1}] | {}\n",
                    if pipe { "on " } else { "off" }, (s * n) as f64 / secs, n as f64 / secs, now(), self.pstats.line());
                res.push((pipe, secs, self.pstats));
            }
            let mut d = 0;
            for i in 0..s {
                got[i].push(cur[i]);
                let m = got[i].len().min(alone[i].len());
                if got[i][..m] != alone[i][..m] {
                    d += 1;
                    let at = (0..m).find(|&j| got[i][j] != alone[i][j]).unwrap_or(m);
                    rep += &format!("  stream {i}: DIFFERS from its run alone at token {at}\n");
                }
            }
            bad += d;
            let avg = |on: bool| -> (f64, f64, f64, f64) {
                let v: Vec<&(bool, f64, crate::pipe::PipeStats)> = res.iter().filter(|r| r.0 == on).collect();
                let t: f64 = v.iter().map(|r| r.1).sum();
                let tq: f64 = v.iter().map(|r| r.2.tq[6]).sum();
                let (lo, hi) = v.iter().map(|r| (s * n) as f64 / r.1).fold((f64::MAX, 0f64), |a, x| (a.0.min(x), a.1.max(x)));
                ((s * n * v.len()) as f64 / t, 100.0 * tq / t, lo, hi)
            };
            let (a_on, p_on, l_on, h_on) = avg(true);
            let (a_off, p_off, l_off, h_off) = avg(false);
            rep += &format!("{s} streams: prompts fed one after another in {ft:.2} s; pipeline on {a_on:.2} tokens/s in total (spread {l_on:.2}-{h_on:.2}; {:.2} a stream, CPU pool busy {p_on:.0}%), \
                off {a_off:.2} (spread {l_off:.2}-{h_off:.2}; {:.2} a stream, pool busy {p_off:.0}%); streams equal to their runs alone: {} of {s}\n", a_on / s as f64, a_off / s as f64, s - d);
        }
        self.lane = keep;
        rep += &format!("lanes bench: {}\n", if bad == 0 { "every stream equals its run alone" } else { "SOME STREAMS DIFFER" });
        Ok(rep)
    }
}
