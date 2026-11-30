//! The MTP (nextn) layer of GLM-5.3 (model layer 78) as a drafter for single-stream decode.
//!
//! One MTP row at position j takes the main model's state after its last layer at j, through the final norm (`h_j`, bf16, the
//! state the lm_head reads) and the embedding of the token at j + 1, and predicts the token at j + 2:
//!
//! ```text
//! x = eh_proj([enorm(emb(t[j+1])), hnorm(h_j)])        (bf16 GEMM 12288 -> 6144)
//! x = decoder layer 78 (MLA with its own DSA indexer and K/V cells, router, shared expert, 256 routed experts in RAM)
//! logits = lm_head(shared_head.norm(x))                 (the model's head, split over the cards as for the main rows)
//! ```
//!
//! (DeepSeek-V3 shape; the concatenation order and the post-final-norm state follow exllamav3's glm_moe_dsa_mtp, which measured
//! 70% greedy acceptance for the post-norm state against 52% for the pre-norm residual on GLM-5.2; GLM_MTP_TAP=pre selects
//! the residual for comparison.) Deeper drafts run the layer on its own output: the next row takes shared_head.norm(x) as its
//! state (exllamav3, DeepSeek style).
//!
//! The layer keeps its own latent K/V and indexer keys per position, as the main layers do, so it runs over the prompt too
//! (decode-step additions: after every step here; prompt passes: crate::pf, a layer of its own after layer 77). Its rows lag the
//! main rows by one: the row of position j needs the token at j + 1. The main rows' states come through a ring on the last card
//! (`mtp_grab` after every step).
//!
//! The MTP layer only proposes tokens: a draft that is wrong costs speed, never output. Its arithmetic is the decode path's
//! (same kernels, eager launches, exact key counts), its CPU experts go through the engine's CPU lane under their own layer index.
use crate::cfg::Cfg;
use crate::dec::argmax;
use crate::engine::{enq_head_help, enq_head_rows, enq_post, enq_pre, flag_set, Engine, EnqOpt, Gp, Run, Work, Wsel, BGEMM_SMEM1, BGEMM_SMEM4, MTP_LI};
use crate::load::{self, LayerW};
use crate::st::StFile;
use crate::RMAX;
use anyhow::{bail, Context as _, Result};
use fe_cuda::{DevPtr, DeviceBuffer, HostBuffer};
use fe_glmt::{Glmt, Ws};
use fe_tq::model::Entry;
use std::path::Path;
use std::time::Instant;

/// Rows of the ring of main-model states (positions mod RING).
pub(crate) const RING: usize = 64;
/// Rows of the input tiles (decode steps use up to RMAX of them, the prompt pass this many at a time).
pub(crate) const PT: usize = 256;

/// The MTP layer on the last card.
pub(crate) struct MtpCard {
    pub(crate) lw: LayerW,
    enorm: DeviceBuffer<u16>,
    hnorm: DeviceBuffer<u16>,
    shn: DeviceBuffer<u16>,
    /// eh_proj [hid][2 hid] bf16.
    eh: DeviceBuffer<u16>,
    pub(crate) w: Work,
    pub(crate) gws: Ws,
    /// Main-model rows after the last layer (before the final norm) [RING][hid].
    ring: DeviceBuffer<u16>,
    /// Input tiles: embeddings, post-norm states, the concatenation [PT][2 hid].
    emb: DeviceBuffer<u16>,
    hp: DeviceBuffer<u16>,
    cat: DeviceBuffer<u16>,
    /// shared_head.norm of the last MTP row (bf16): the state of the next draft row.
    hch: DeviceBuffer<u16>,
    /// The prompt pass (crate::pf): the layer's input rows of a window, positions, cos / sin.
    pub(crate) mx: DeviceBuffer<u16>,
    pub(crate) mpos: DeviceBuffer<i32>,
    pub(crate) mcs: DeviceBuffer<f32>,
}

/// Bytes the MTP layer takes on its card: its tensors (`base` = the model folder's bytes; kv_b_proj is held as bf16 twice the
/// size), its K/V cells, work sets and tiles.
pub fn card_bytes(cfg: &Cfg, base: u64, ctx: usize) -> u64 {
    let kvb = (cfg.heads * (cfg.nope + cfg.vdim) * cfg.kv_lora) as u64;
    base + kvb + (ctx * cfg.kv_bytes(cfg.nl)) as u64 + (64u64 << 20)
}

impl MtpCard {
    /// Layer `cfg.nl` of the model folder to the current card. `entries`: its routed experts (all in RAM). `pf_rows`: the prompt
    /// path's rows (0: none), for the window buffers.
    pub(crate) fn load(cfg: &Cfg, model: &Path, ctx: usize, entries: &[Entry], glmt: &Glmt, pf_rows: usize) -> Result<MtpCard> {
        let l = cfg.nl;
        let hid = cfg.hid;
        let off = vec![false; entries.len()];
        let (lw, _, _) = load::load_layer(cfg, model, l, ctx, entries, &off, (0, hid)).with_context(|| format!("MTP layer {l}"))?;
        let st = StFile::open(&model.join(format!("base/L{l:02}.safetensors")))?;
        let p = format!("model.layers.{l}.");
        let wrows = if pf_rows > 0 { std::env::var("GLM_PF_W").ok().and_then(|v| v.parse().ok()).unwrap_or(2048usize).clamp(8, pf_rows.max(8)) } else { 0 };
        let tile = PT.max(RMAX);
        Ok(MtpCard {
            enorm: load::bf16(&st, &format!("{p}enorm.weight"), hid)?,
            hnorm: load::bf16(&st, &format!("{p}hnorm.weight"), hid)?,
            shn: load::bf16(&st, &format!("{p}shared_head.norm.weight"), hid)?,
            eh: load::bf16(&st, &format!("{p}eh_proj.weight"), hid * 2 * hid)?,
            w: Work::new(cfg, RMAX, RMAX, ctx, cfg.moe_inter, true, true)?,
            gws: glmt.ws(RMAX, RMAX * cfg.topk)?,
            ring: DeviceBuffer::zeroed(RING * hid)?,
            emb: DeviceBuffer::zeroed(tile * hid)?,
            hp: DeviceBuffer::zeroed(tile * hid)?,
            cat: DeviceBuffer::zeroed(tile * 2 * hid)?,
            hch: DeviceBuffer::zeroed(hid)?,
            mx: DeviceBuffer::zeroed((wrows * hid).max(1))?,
            mpos: DeviceBuffer::zeroed(wrows.max(1))?,
            mcs: DeviceBuffer::zeroed((wrows * 64).max(1))?,
            lw,
        })
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct MtpStats {
    /// MTP steps (decode-step path) and their rows, of them draft-chain rows; heads run.
    pub steps: u64,
    pub rows: u64,
    pub chain_rows: u64,
    pub heads: u64,
    /// Seconds in those steps, of it in the CPU experts.
    pub t: f64,
    pub t_cpu: f64,
    /// Prompt passes of the layer: rows and seconds.
    pub pf_rows: u64,
    pub t_pf: f64,
    /// Rows that could not be run (the main state was no longer in the ring): their cells keep what they had.
    pub skipped: u64,
    /// Seconds of the steps: host until the CPU lane (inputs, enqueues), the CPU lane (waiting for the picks + experts), the cards'
    /// tail after it (sum, head, logits copies).
    pub t_enq: f64,
    pub t_lane: f64,
    pub t_end: f64,
    /// GLM_MTP_EARLYCU: early catch-up steps run, of them with a guess row, guess rows whose draft was used (no catch-up step at all
    /// in the next plan), rows the early steps made right (kept), and seconds in the early steps.
    pub early: u64,
    pub early_guess: u64,
    pub early_hit: u64,
    pub early_kept: u64,
    pub t_early: f64,
}
impl MtpStats {
    /// The early catch-up part of the line (empty when none ran, so the default line is unchanged).
    pub fn early_line(&self) -> String {
        if self.early == 0 {
            return String::new();
        }
        format!("; early catch-ups {} ({:.2} ms each; guess rows {}, used {}), rows kept {}", self.early, 1e3 * self.t_early / self.early as f64,
            self.early_guess, self.early_hit, self.early_kept)
    }
    pub fn line(&self) -> String {
        format!("MTP: {} steps, {} rows ({} draft-chain rows), {} heads, {:.1} ms ({:.2} ms a step, CPU experts {:.2}); prompt passes {} rows {:.2} s; skipped rows {}",
            self.steps, self.rows, self.chain_rows, self.heads, 1e3 * self.t, 1e3 * self.t / self.steps.max(1) as f64,
            1e3 * self.t_cpu / self.steps.max(1) as f64, self.pf_rows, self.t_pf, self.skipped)
            + &format!("; a step: host until the CPU lane {:.2} ms, CPU lane (picks wait + experts) {:.2}, cards after it {:.2}",
                1e3 * self.t_enq / self.steps.max(1) as f64, 1e3 * self.t_lane / self.steps.max(1) as f64, 1e3 * self.t_end / self.steps.max(1) as f64)
            + &self.early_line()
    }
}

/// GLM_MTP_EARLYCU (spec suffix .e / .g): the drafter's request for the pass it is about to run (pending token at p0, the fed drafts
/// `toks` = the tokens at p0 + 1 .., and with .g the first unfed draft as a guess of the token the pass picks after them).
#[derive(Clone, Debug)]
pub struct EarlyReq {
    pub p0: usize,
    pub toks: Vec<u32>,
    pub guess: Option<u32>,
}

/// What an early catch-up ran: rows p0 .. p0 + k - 1 (and p0 + k with the guess), the guess row's draft and confidence, and the
/// layer's `next` when it ran (the rows below p0 were real then).
#[derive(Clone, Debug)]
pub(crate) struct EarlyDone {
    p0: usize,
    k: usize,
    guess: Option<u32>,
    draft: Option<(u32, f32)>,
    next0: usize,
}

/// Host side of the MTP layer.
pub struct Mtp {
    /// The layer's cells hold rows made from real main-model states for the positions below this one.
    pub next: usize,
    /// Position held by every ring row (-1: none).
    ring_pos: Vec<i64>,
    /// Logits of the MTP rows of the last step that ran the head [RMAX][vocab].
    pub logits: HostBuffer<f32>,
    px: HostBuffer<u16>,
    pos_h: HostBuffer<i32>,
    cs_h: HostBuffer<f32>,
    pub stats: MtpStats,
    /// GLM_MTP_TAP=pre: the main state before the final norm goes into hnorm (default: after it).
    pub tap_pre: bool,
    /// GLM_MTP_MASK0=1: the embedding of the row at position 0 is zero (vLLM's DeepSeek MTP does it).
    pub mask0: bool,
    /// The layer follows the sequence ([`Engine::mtp_live`]).
    pub on: bool,
    /// GLM_MTP_EARLYCU: the request for the pass being run, what ran, the guess row's draft for the next plan (pending position,
    /// draft, confidence); the early rows' sum is still on the last card's second stream (the next MTP step waits for it first);
    /// mtp_step runs its rows on the second streams with flag set GMAX.
    pub(crate) early_req: Option<EarlyReq>,
    pub(crate) early: Option<EarlyDone>,
    pub(crate) pre: Option<(usize, u32, f32)>,
    pub(crate) s2_pending: bool,
    pub(crate) alt_rows: bool,
}

impl Mtp {
    pub(crate) fn new(cfg: &Cfg) -> Result<Mtp> {
        Ok(Mtp { next: 0, ring_pos: vec![-1; RING], logits: HostBuffer::alloc(RMAX * cfg.vocab)?, px: HostBuffer::alloc(PT.max(RMAX) * cfg.hid)?,
            pos_h: HostBuffer::alloc(PT.max(RMAX))?, cs_h: HostBuffer::alloc(PT.max(RMAX) * 64)?, stats: MtpStats::default(),
            tap_pre: std::env::var("GLM_MTP_TAP").is_ok_and(|v| v == "pre"), mask0: std::env::var("GLM_MTP_MASK0").is_ok_and(|v| v == "1"), on: true,
            early_req: None, early: None, pre: None, s2_pending: false, alt_rows: false })
    }
    /// Whether the ring holds the main state of position `p`.
    /// After a park-pool restore: the layer's real rows are those below `next`; ring rows from position `keep` on were another
    /// sequence's main states and are forgotten.
    pub(crate) fn park_restored(&mut self, keep: usize, next: usize) {
        self.next = next;
        for p in self.ring_pos.iter_mut() {
            if *p >= keep as i64 {
                *p = -1;
            }
        }
    }
    pub fn has(&self, p: usize) -> bool {
        self.ring_pos[p % RING] == p as i64
    }
}

/// The largest softmax probability of a logits row (the draft's confidence).
pub fn top_prob(l: &[f32]) -> f32 {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f32 = l.iter().map(|&v| (v - m).exp()).sum();
    1.0 / s
}

/// GLM_DRAFT_TRACE (set by the drafter every pass): the chain also keeps every draft's second-best token in [`TOP2`] (one more
/// pass over the logits row, only while tracing; u32::MAX for a draft without a head row of its own).
pub static TRACE_TOP2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static TOP2: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
/// The second-largest entry's index of a logits row.
pub fn second_of(l: &[f32]) -> u32 {
    let (mut a, mut b) = ((f32::NEG_INFINITY, 0usize), (f32::NEG_INFINITY, 0usize));
    for (i, &x) in l.iter().enumerate() {
        if x > a.0 {
            b = a;
            a = (x, i);
        } else if x > b.0 {
            b = (x, i);
        }
    }
    b.1 as u32
}
fn top2_push(l: Option<&[f32]>) {
    if TRACE_TOP2.load(std::sync::atomic::Ordering::Relaxed) {
        if let Ok(mut t) = TOP2.lock() {
            t.push(l.map_or(u32::MAX, second_of));
        }
    }
}
/// GLM_FAST_CONF (SpecOpts::fast_conf, set by the drafter every pass): the draft confidences from [`top_prob_fast`].
pub static FAST_CONF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 2^t for t <= 0 (clamped at -126): t rounded to the nearest integer n by adding and taking away 1.5 * 2^23 (no floor call, so
/// the loop vectorises with plain SSE2), 2^(t - n) = e^f by its Taylor series to degree 6 (|f| <= 0.347: relative error below
/// 1.2e-7), 2^n put into the exponent bits.
#[inline(always)]
fn exp2_neg(t: f32) -> f32 {
    let t = if t < -126.0 { -126.0 } else { t };
    let n = (t + 12_582_912.0) - 12_582_912.0;
    let f = (t - n) * std::f32::consts::LN_2;
    let p = 1.0 + f * (1.0 + f * (0.5 + f * (1.0 / 6.0 + f * (1.0 / 24.0 + f * (1.0 / 120.0 + f * (1.0 / 720.0))))));
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// [`top_prob`] with the max and the sum of exps in 16 lanes (the loops vectorise): the same quantity up to the f32 rounding of
/// another summation order and the exp's ~1e-7 relative error. Steers drafting only.
pub fn top_prob_fast(l: &[f32]) -> f32 {
    const W: usize = 16;
    let ch = l.chunks_exact(W);
    let rem = ch.remainder();
    let mut mx = [f32::NEG_INFINITY; W];
    for c in ch.clone() {
        let c: &[f32; W] = c.try_into().unwrap();
        for i in 0..W {
            mx[i] = if c[i] > mx[i] { c[i] } else { mx[i] };
        }
    }
    let mut m = f32::NEG_INFINITY;
    for &v in mx.iter().chain(rem.iter()) {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return top_prob(l);
    }
    let k = std::f32::consts::LOG2_E;
    let mut s = [0f32; W];
    for c in ch {
        let c: &[f32; W] = c.try_into().unwrap();
        for i in 0..W {
            s[i] += exp2_neg((c[i] - m) * k);
        }
    }
    let mut t: f32 = s.iter().sum();
    for &v in rem {
        t += exp2_neg((v - m) * k);
    }
    1.0 / t
}

/// A draft's confidence: [`top_prob_fast`] under [`FAST_CONF`], else [`top_prob`].
fn conf_of(l: &[f32]) -> f32 {
    if FAST_CONF.load(std::sync::atomic::Ordering::Relaxed) { top_prob_fast(l) } else { top_prob(l) }
}

impl Engine {
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The states of `n` rows of the last card's work set `ws` (rows r0 ..) after the last layer, for positions pos0 .., into the
    /// ring (stream order: before the next step writes the work set).
    pub(crate) fn mtp_grab(&mut self, ws: Wsel, r0: usize, pos0: usize, n: usize) -> Result<()> {
        let ci = self.cards.len() - 1;
        let x = crate::engine::wk(&self.cards[ci], ws).x.ptr().add::<u16>(r0 * self.cfg.hid);
        self.mtp_grab_ptr(x, pos0, n)
    }

    /// The same from the rows at `x` (bf16 [n][hid] on the last card).
    pub(crate) fn mtp_grab_ptr(&mut self, x: DevPtr, pos0: usize, n: usize) -> Result<()> {
        let hid = self.cfg.hid;
        let ci = self.cards.len() - 1;
        let card = &self.cards[ci];
        let Some(mc) = card.mtp.as_ref() else { return Ok(()) };
        card.ctx.bind()?;
        let r0 = 0usize;
        let mt = self.mtp.as_mut().unwrap();
        for i in 0..n {
            let p = pos0 + i;
            let slot = p % RING;
            card.s.memcpy_dtod(mc.ring.ptr().add::<u16>(slot * hid), x.add::<u16>((r0 + i) * hid), hid * 2)?;
            mt.ring_pos[slot] = p as i64;
        }
        Ok(())
    }

    /// Given main-model states (bf16 [n][hid], before the final norm) for the positions pos0 .. into the ring (tests).
    pub fn mtp_put_states(&mut self, h: &[u16], pos0: usize) -> Result<()> {
        let hid = self.cfg.hid;
        let ci = self.cards.len() - 1;
        let card = &self.cards[ci];
        let mc = card.mtp.as_ref().context("no MTP layer")?;
        card.ctx.bind()?;
        let mt = self.mtp.as_mut().unwrap();
        for (i, row) in h.chunks_exact(hid).enumerate() {
            let p = pos0 + i;
            fe_cuda::memcpy_htod(mc.ring.ptr().add::<u16>((p % RING) * hid), row)?;
            mt.ring_pos[p % RING] = p as i64;
        }
        Ok(())
    }

    /// Forgets the layer's rows from position `p` on (a sequence that keeps only its first p tokens); the ring keeps its rows.
    pub fn mtp_truncate(&mut self, p: usize) {
        if let Some(m) = self.mtp.as_mut() {
            m.next = m.next.min(p.saturating_sub(1));
            m.early_req = None;
            m.early = None;
            m.pre = None;
        }
    }

    /// GLM_MTP_EARLYCU: asks for the early catch-up of the pass about to run (crate::spec; taken by the pass, see mtp_early).
    pub fn mtp_early_ask(&mut self, req: EarlyReq) {
        if let Some(m) = self.mtp.as_mut() {
            m.early_req = Some(req);
        }
    }

    /// GLM_MTP_EARLYCU, inside a graph pass after its CPU lane: the MTP rows of the positions p0 .. p0 + k - 1 with the fed drafts as
    /// their tokens (+ row p0 + k with the guess and its head), from this pass's states after the last layer, on the last card's
    /// second stream while the pass's last sum and head finish on the main streams. Legal: row j of the MTP layer needs the main
    /// state of row j after the last layer and the token at j + 1; rows below p0 + a (a = drafts the pass accepts) got exactly
    /// those, the others are written again by a later catch-up before any row reads them (mtp_settle; causal attention). Drafts
    /// only: the output is the same.
    pub(crate) fn mtp_early(&mut self, gs: &[crate::pipe::Grp], req: EarlyReq) -> Result<()> {
        let nc = self.cards.len();
        let ci = nc - 1;
        let k = req.toks.len();
        let Some(next0) = self.mtp.as_ref().map(|m| m.next) else { return Ok(()) };
        let nrow = k + req.guess.is_some() as usize;
        let rows_total: usize = gs.iter().map(|g| g.rows).sum();
        // the rows below p0 must be real (the drafter's catch-up of this pass's plan), the head go flag must exist (head helpers)
        if k == 0 || nrow > RMAX || nrow > rows_total || next0 != req.p0 || !self.mtp_live() || self.cards[ci].mtp.is_none()
            || !(0..nc - 1).any(|j| self.tp.head_rows(j) > 0) {
            return Ok(());
        }
        let t0 = Instant::now();
        // the last group's state after the last layer exists once the last card raised its head go flag (enq_head_lead raises
        // it after the final norm read that state; the earlier groups' states came before it on the same stream)
        let gl = gs.last().map(|g| g.gp.g).unwrap_or(0);
        let ix = self.tp.hgo_ix(gl);
        let mut spins = 0u64;
        while unsafe { std::ptr::read_volatile(self.tp.flags.as_ptr().add(ix)) } == 0 {
            spins += 1;
            if spins & 0xf_ffff == 0 && t0.elapsed().as_secs_f64() > Self::wait_s() {
                bail!("early MTP catch-up: the last card did not raise the head go flag of group {gl} within {:.0} s: {}", Self::wait_s(), self.flag_state());
            }
            std::hint::spin_loop();
        }
        // those states into the ring on the last card's second stream (row r of the pass = position p0 + r)
        let hid = self.cfg.hid;
        {
            let card = &self.cards[ci];
            card.ctx.bind()?;
            let mc = card.mtp.as_ref().unwrap();
            let mt = self.mtp.as_mut().unwrap();
            for gr in gs {
                let x = crate::engine::wk(card, Wsel::G(gr.gp.g)).x.ptr();
                for i in 0..gr.rows {
                    let r = gr.gp.a + i;
                    if r >= nrow {
                        continue;
                    }
                    let p = req.p0 + r;
                    let slot = p % RING;
                    card.s2.memcpy_dtod(mc.ring.ptr().add::<u16>(slot * hid), x.add::<u16>(i * hid), hid * 2)?;
                    mt.ring_pos[slot] = p as i64;
                }
            }
        }
        let mut toks = req.toks.clone();
        if let Some(g) = req.guess {
            toks.push(g);
        }
        let head = req.guess.is_some();
        self.mtp.as_mut().unwrap().alt_rows = true;
        let r = self.mtp_step(req.p0, &toks, false, head, false);
        self.mtp.as_mut().unwrap().alt_rows = false;
        let out = r?;
        let v = self.cfg.vocab;
        let draft = out.map(|d| (d, conf_of(&self.mtp.as_ref().unwrap().logits.as_slice()[..v])));
        let m = self.mtp.as_mut().unwrap();
        m.early = Some(EarlyDone { p0: req.p0, k, guess: req.guess, draft, next0 });
        m.stats.early += 1;
        m.stats.early_guess += head as u64;
        m.stats.t_early += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// GLM_MTP_EARLYCU, at the next plan (pending token at p, tokens tail from tail0): the pass accepted a = p - p0 - 1 drafts, so
    /// the early rows below p0 + a are right; row p0 + k too when every draft was accepted and the pick is the guess (then its head's
    /// draft is the first draft of this plan and no catch-up step runs). Sets `next` accordingly.
    fn mtp_settle(&mut self, tail: &[u32], tail0: usize, p: usize) {
        let Some(m) = self.mtp.as_mut() else { return };
        let Some(ed) = m.early.take() else { return };
        m.pre = None;
        if m.next != ed.next0 || p <= ed.p0 || p - ed.p0 - 1 > ed.k {
            return;
        }
        let a = p - ed.p0 - 1;
        let tok_p = p.checked_sub(tail0).and_then(|i| tail.get(i)).copied();
        if let (true, Some(g), Some((d, c))) = (a == ed.k, ed.guess, ed.draft) {
            if tok_p == Some(g) {
                m.next = p;
                m.pre = Some((p, d, c));
                m.stats.early_hit += 1;
                m.stats.early_kept += a as u64 + 1;
                return;
            }
        }
        m.next = ed.p0 + a;
        m.stats.early_kept += a as u64;
    }

    /// The first position a sequence that keeps its first `s` tokens must feed again so the MTP layer gets every row (its row
    /// s - 1 needs the main state of s - 1, which is in the ring only if it was computed lately). `s` without the MTP layer.
    pub fn mtp_resume_from(&self, s: usize) -> usize {
        let Some(m) = self.mtp.as_ref() else { return s };
        if s == 0 {
            return 0;
        }
        let nx = m.next.min(s - 1);
        if (nx..s).all(|j| m.has(j)) { s } else { nx }
    }

    /// One MTP step on the decode path: rows at the consecutive positions j0 .., with the tokens `toks` (the tokens at j0 + 1 ..).
    /// `chain`: one row whose state is the shared_head.norm output of the previous MTP row (a draft chain); else every row's state
    /// is the main model's from the ring. `head`: logits of the rows (`all`) or of the last row into `Mtp::logits`; the last row's
    /// shared_head.norm output becomes the chain state. Returns the first largest logit of the last row (when `head`).
    fn mtp_step(&mut self, j0: usize, toks: &[u32], chain: bool, head: bool, all: bool) -> Result<Option<u32>> {
        let m = toks.len();
        if m == 0 || m > RMAX || (chain && m != 1) {
            bail!("MTP step of {m} rows");
        }
        if j0 + m > self.cells {
            bail!("MTP step at position {j0}: the layer has {} cells", self.cells);
        }
        let t0 = Instant::now();
        let (hid, nc, eps) = (self.cfg.hid, self.cards.len(), self.cfg.eps);
        let ci = nc - 1;
        // an early catch-up's sum still on the second stream (GLM_MTP_EARLYCU): it writes the layer's work set this step uses
        if self.mtp.as_ref().unwrap().s2_pending {
            self.mtp.as_mut().unwrap().s2_pending = false;
            self.cards[ci].ctx.bind()?;
            self.sync_card(ci, true, "the early MTP catch-up rows")?;
        }
        self.preload_embeddings(toks)?;
        {
            let (px, pos_h, cs_h, mask0) = {
                let mt = self.mtp.as_mut().unwrap();
                (mt.px.as_mut_ptr(), mt.pos_h.as_mut_ptr(), mt.cs_h.as_mut_ptr(), mt.mask0)
            };
            for (r, &t) in toks.iter().enumerate() {
                let p = j0 + r;
                unsafe {
                    if p == 0 && mask0 {
                        std::ptr::write_bytes(px.add(r * hid), 0, hid);
                    } else {
                        std::ptr::copy_nonoverlapping(self.emb_row(t).as_ptr(), px.add(r * hid), hid);
                    }
                    *pos_h.add(r) = p as i32;
                    for i in 0..32 {
                        let a = p as f32 * self.inv_freq[i];
                        *cs_h.add(r * 64 + i) = crate::engine::bf16_round((a as f64).cos() as f32);
                        *cs_h.add(r * 64 + 32 + i) = crate::engine::bf16_round((a as f64).sin() as f32);
                    }
                }
            }
        }
        if !chain {
            let mt = self.mtp.as_ref().unwrap();
            for r in 0..m {
                if !mt.has(j0 + r) {
                    bail!("MTP row {}: the main state is not in the ring", j0 + r);
                }
            }
        }
        let tap_pre = self.mtp.as_ref().unwrap().tap_pre;
        // beside a started pass (Engine::mtp_alt): the second streams, flag set GMAX, mailbox rows from RMAX on
        let alt = (self.mtp_alt && chain) || self.mtp.as_ref().unwrap().alt_rows;
        let early_async = self.mtp.as_ref().unwrap().alt_rows && !head;
        let gp = if alt { Gp { g: crate::engine::GMAX, a: RMAX } } else { Gp::default() };
        {
            let card = &self.cards[ci];
            let mc = card.mtp.as_ref().unwrap();
            let mt = self.mtp.as_ref().unwrap();
            card.ctx.bind()?;
            let (k, s) = (&card.k, if alt { &card.s2 } else { &card.s });
            let norm = card.head.as_ref().context("the last card has no final norm")?;
            unsafe {
                s.memcpy_htod(mc.emb.ptr(), std::slice::from_raw_parts(mt.px.as_ptr(), m * hid))?;
                s.memcpy_htod(mc.w.pos.ptr(), std::slice::from_raw_parts(mt.pos_h.as_ptr(), m))?;
                s.memcpy_htod(mc.w.cs.ptr(), std::slice::from_raw_parts(mt.cs_h.as_ptr(), m * 64))?;
                if chain {
                    s.memcpy_dtod(mc.hp.ptr(), mc.hch.ptr(), hid * 2)?;
                } else {
                    // the main states through the final norm (bf16, as the head reads them), ring rows in runs without the wrap
                    let mut r = 0;
                    while r < m {
                        let slot = (j0 + r) % RING;
                        let n = (m - r).min(RING - slot);
                        let src = mc.ring.ptr().add::<u16>(slot * hid);
                        if tap_pre {
                            s.memcpy_dtod(mc.hp.ptr().add::<u16>(r * hid), src, n * hid * 2)?;
                        } else {
                            s.launch(&k.rms, n as u32, 256u32, 0, (mc.hp.ptr().add::<u16>(r * hid), 0u32, hid as u32, src, hid as u32, norm.ptr(), hid as u32, eps))?;
                        }
                        r += n;
                    }
                }
                mtp_input(k, s, mc, m, hid, eps, mc.w.x.ptr())?;
            }
        }
        if alt {
            self.reset_flags_g(gp.g);
        } else {
            self.reset_flags();
        }
        let hp = self.hp_g(gp);
        let kv = self.kv0();
        let o = EnqOpt { dump: false, bound: 0, ev: None, direct: self.mb_direct, reset: false, cap: false, kcp: false, kv, side: false, mtp: true, alt, noffn: false };
        let run = [Run { r0: 0, n: m, pos0: j0, kv, bound: 0, bound_s: 0 }];
        unsafe { enq_pre(&self.cfg, &self.cards, &self.tp, &self.p2p, ci, MTP_LI, gp, m, &run, &hp, None, &o)? };
        // GLM_MTP_EARLY=1: the sum and the head go into the streams BEFORE the CPU lane runs (afb60914). Off by default: w4's dev
        // load hung in the first drafted MTP step with it ("layer 78: the card did not hand over its picks"); the default is the
        // order that passed every dev check (sum and head enqueued after the CPU lane).
        let late = !std::env::var("GLM_MTP_EARLY").is_ok_and(|v| v == "1");
        let mut tcpu = 0.0;
        if late {
            let c0 = self.stats.t_cpu;
            // GLM_FILL_DEPTH: beside a started pass the CPU lane serves its A layers while this row waits for its picks
            if alt {
                self.wait_picks_serving(gp, self.cfg.nl)?;
            }
            self.cpu_layer_g(gp, self.cfg.nl, m, false)?;
            tcpu = self.stats.t_cpu - c0;
        }
        unsafe { enq_post(&self.cfg, &self.cards[ci], &self.tp, MTP_LI, gp, m, &hp, &o)? };
        let mut out = None;
        if head {
            let (r0, nh) = if all { (0, m) } else { (m - 1, 1) };
            let logits = self.mtp.as_mut().unwrap().logits.as_mut_ptr();
            {
                let card = &self.cards[ci];
                let mc = card.mtp.as_ref().unwrap();
                let (k, s) = (&card.k, if alt { &card.s2 } else { &card.s });
                let x = mc.w.x.ptr();
                unsafe {
                    s.launch(&k.rms, 1u32, 256u32, 0, (mc.hch.ptr(), 0u32, hid as u32, x.add::<u16>((m - 1) * hid), hid as u32, mc.shn.ptr(), hid as u32, eps))?;
                    s.launch(&k.rms, nh as u32, 256u32, 0, (mc.w.hn.ptr(), 1u32, hid as u32, x.add::<u16>(r0 * hid), hid as u32, mc.shn.ptr(), hid as u32, eps))?;
                    if (0..nc).any(|i| i != ci && self.tp.head_rows(i) > 0) {
                        s.memcpy_dtoh(std::slice::from_raw_parts_mut((self.tp.hn.dev().0 as *mut f32).add(gp.a * hid), nh * hid), mc.w.hn.ptr())?;
                        flag_set(k, s, self.tp.kflag, self.tp.hgo(gp.g), 1)?;
                    }
                    crate::engine::enq_head_rows_s(&self.cfg, card, s, &self.tp, ci, Wsel::M, nh, logits)?;
                }
            }
            for j in 0..nc - 1 {
                if self.tp.head_rows(j) > 0 {
                    self.cards[j].ctx.bind()?;
                    // the early catch-up's guess row (GLM_MTP_EARLYCU=2) runs beside the end of a pass whose head rows on this card
                    // use the same group-0 head buffers: after them
                    if self.mtp.as_ref().unwrap().alt_rows {
                        self.sync_card(j, false, "a pass's head rows before the early guess row's")?;
                    }
                    let c = &self.cards[j];
                    unsafe { crate::engine::enq_head_help_s(&self.cfg, c, if alt { &c.s2 } else { &c.s }, &self.tp, j, gp, Wsel::G(0), nh, logits)? };
                }
            }
        }
        let tq = Instant::now();
        if !late {
            let c0 = self.stats.t_cpu;
            // GLM_FILL_DEPTH: beside a started pass the CPU lane serves its A layers while this row waits for its picks
            if alt {
                self.wait_picks_serving(gp, self.cfg.nl)?;
            }
            self.cpu_layer_g(gp, self.cfg.nl, m, false)?;
            tcpu = self.stats.t_cpu - c0;
        }
        let tw = Instant::now();
        self.cards[ci].ctx.bind()?;
        if early_async {
            // GLM_MTP_EARLYCU without a guess row: nothing waits for these rows' sum before the next MTP step (which syncs first)
            self.mtp.as_mut().unwrap().s2_pending = true;
        } else if alt {
            self.sync_serving(ci, true, "an MTP draft row")?;
            if head {
                for j in 0..nc - 1 {
                    if self.tp.head_rows(j) > 0 {
                        self.cards[j].ctx.bind()?;
                        self.sync_serving(j, true, "an MTP draft head")?;
                    }
                }
            }
        } else {
            self.sync_card(ci, false, "an MTP row")?;
            if head {
                self.sync_head()?;
            }
        }
        let th = Instant::now();
        if head {
            let v = self.cfg.vocab;
            let nh = if all { m } else { 1 };
            out = Some(argmax(&self.mtp.as_ref().unwrap().logits.as_slice()[(nh - 1) * v..nh * v]));
        }
        {
            let st = &mut self.mtp.as_mut().unwrap().stats;
            st.t_enq += (tq - t0).as_secs_f64();
            st.t_lane += (tw - tq).as_secs_f64();
            st.t_end += (th - tw).as_secs_f64();
        }
        let mt = self.mtp.as_mut().unwrap();
        mt.stats.steps += 1;
        mt.stats.rows += m as u64;
        mt.stats.chain_rows += chain as u64;
        mt.stats.heads += head as u64;
        mt.stats.t += t0.elapsed().as_secs_f64();
        mt.stats.t_cpu += tcpu;
        Ok(out)
    }

    /// The MTP rows of a prompt addition fed through decode steps: rows [next, upto), the token of row j being toks[j + 1 - pos0]
    /// (rows whose main state left the ring are skipped).
    pub(crate) fn mtp_feed(&mut self, toks: &[u32], pos0: usize, upto: usize) -> Result<()> {
        let Some(mt) = self.mtp.as_ref() else { return Ok(()) };
        let mut j = mt.next.max(pos0.saturating_sub(1));
        if mt.next < j {
            let sk = (j - mt.next) as u64;
            self.mtp.as_mut().unwrap().stats.skipped += sk;
        }
        while j < upto {
            if !self.mtp.as_ref().unwrap().has(j) {
                self.mtp.as_mut().unwrap().stats.skipped += 1;
                j += 1;
                continue;
            }
            let mut m = 1;
            while m < RMAX && j + m < upto && self.mtp.as_ref().unwrap().has(j + m) {
                m += 1;
            }
            let t: Vec<u32> = (j..j + m).map(|q| toks[q + 1 - pos0]).collect();
            self.mtp_step(j, &t, false, false, false)?;
            j += m;
        }
        let mt = self.mtp.as_mut().unwrap();
        mt.next = mt.next.max(upto);
        Ok(())
    }

    /// Drafts for the sequence whose rows below position p are on the cards and whose token at p is known: the MTP rows still
    /// missing below p (main states from the ring; the token of row q is tail[q + 1 - tail0]) with the head on the last one (the
    /// first draft, for position p + 1), then k - 1 draft-chain rows. Returns the k drafts and their confidences (the largest
    /// softmax probability, `conf` only). k = 0: the missing rows only.
    pub fn mtp_draft(&mut self, tail: &[u32], tail0: usize, p: usize, k: usize, conf: bool) -> Result<(Vec<u32>, Vec<f32>)> {
        self.mtp_draft_while(tail, tail0, p, k, conf, &mut |_, _, _, _| true)
    }

    /// [`Engine::mtp_draft`] that asks `more(depth, confidence)` after every draft whether to make the next one (depth 0 = the
    /// first draft); at most k drafts.
    pub fn mtp_draft_while(&mut self, tail: &[u32], tail0: usize, p: usize, k: usize, conf: bool,
        more: &mut dyn FnMut(&mut Engine, usize, f32, u32) -> bool)
        -> Result<(Vec<u32>, Vec<f32>)> {
        if self.mtp.is_none() {
            bail!("no MTP layer");
        }
        // GLM_MTP_EARLYCU: the rows the last pass's early catch-up made right, and its guess row's draft when it was the pick
        self.mtp_settle(tail, tail0, p);
        let next = self.mtp.as_ref().context("no MTP layer")?.next;
        if p == 0 || next > p || tail0 > next + 1 || tail0 + tail.len() < p + 1 {
            bail!("MTP draft at {p}: layer rows below {next}, tokens from {tail0} ({} of them)", tail.len());
        }
        let mut drafts = Vec::new();
        let mut confs = Vec::new();
        if TRACE_TOP2.load(std::sync::atomic::Ordering::Relaxed) {
            if let Ok(mut t) = TOP2.lock() {
                t.clear();
            }
        }
        let v = self.cfg.vocab;
        let pre = self.mtp.as_mut().unwrap().pre.take().filter(|x| x.0 == p && next == p && k > 0);
        let mut j = next;
        if let Some((_, d, c)) = pre {
            // the first draft is the early guess row's (the chain state is that row's too): no catch-up step
            drafts.push(d);
            if conf {
                confs.push(c);
            }
            top2_push(None);
            j = p;
        } else if j == p {
            // nothing new since the last draft (cannot happen in a draft loop): run the last row again for its head
            j = p - 1;
        }
        while j < p {
            let m = (p - j).min(RMAX);
            let t: Vec<u32> = (j..j + m).map(|q| tail[q + 1 - tail0]).collect();
            let last = j + m == p;
            let d = self.mtp_step(j, &t, false, last && k > 0, false)?;
            if let Some(d) = d {
                drafts.push(d);
                if conf {
                    confs.push(conf_of(&self.mtp.as_ref().unwrap().logits.as_slice()[..v]));
                }
                top2_push(Some(&self.mtp.as_ref().unwrap().logits.as_slice()[..v]));
            }
            j += m;
        }
        self.mtp.as_mut().unwrap().next = p;
        for i in 1..k {
            if drafts.is_empty() || !more(self, i - 1, confs.get(i - 1).copied().unwrap_or(1.0), drafts[i - 1]) {
                break;
            }
            let d = self.mtp_step(p + i - 1, &[drafts[i - 1]], true, true, false)?.unwrap();
            drafts.push(d);
            if conf {
                confs.push(conf_of(&self.mtp.as_ref().unwrap().logits.as_slice()[..v]));
            }
            top2_push(Some(&self.mtp.as_ref().unwrap().logits.as_slice()[..v]));
        }
        Ok((drafts, confs))
    }

    /// Teacher-forced MTP rows over a whole sequence `toks` from position 0 whose main states are already in the ring row by row:
    /// see [`Engine::mtp_eval`]. Runs rows [a, b) with the head on every row; `out(j, logits)` gets each row's logits.
    pub fn mtp_rows_logits(&mut self, toks: &[u32], a: usize, b: usize, out: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
        let v = self.cfg.vocab;
        let mut j = a;
        while j < b {
            let m = (b - j).min(RMAX);
            let t: Vec<u32> = (j..j + m).map(|q| toks[q + 1]).collect();
            self.mtp_step(j, &t, false, true, true)?;
            for r in 0..m {
                out(j + r, &self.mtp.as_ref().unwrap().logits.as_slice()[r * v..(r + 1) * v])?;
            }
            j += m;
        }
        let mt = self.mtp.as_mut().unwrap();
        mt.next = mt.next.max(b);
        Ok(())
    }
}

/// The layer's input rows: x[r] = eh_proj([enorm(emb[r]), hnorm(hp[r])]) for m rows (bf16 [m][hid] at `x`).
pub(crate) unsafe fn mtp_input(k: &crate::engine::Kern, s: &fe_cuda::Stream, mc: &MtpCard, m: usize, hid: usize, eps: f32, x: DevPtr) -> Result<()> {
    let (r, h2) = (m as u32, (2 * hid) as u32);
    unsafe {
        s.launch(&k.rms, r, 256u32, 0, (mc.cat.ptr(), 0u32, h2, mc.emb.ptr(), hid as u32, mc.enorm.ptr(), hid as u32, eps))?;
        s.launch(&k.rms, r, 256u32, 0, (mc.cat.ptr().add::<u16>(hid), 0u32, h2, mc.hp.ptr(), hid as u32, mc.hnorm.ptr(), hid as u32, eps))?;
        let null = DevPtr(0);
        let (f, sm, mt) = if m <= 16 { (&k.bgemm_b1, BGEMM_SMEM1, 16u32) } else { (&k.bgemm_b4, BGEMM_SMEM4, 64u32) };
        s.launch(f, ((hid as u32).div_ceil(32), r.div_ceil(mt), 1u32), 128u32, sm, (x, mc.cat.ptr(), mc.eh.ptr(), null, r, hid as u32, h2, h2, h2,
            hid as u32, 0u32, 0u32, 0u32, 0u32))?;
    }
    Ok(())
}

impl Engine {
    /// The MTP layer over a prompt pass (crate::pf, after its last layer): the rows [max(next, pos0 - 1), pos0 + n - 1) in windows
    /// of the prompt path, layer-major like any other layer: the experts streamed to the cards, attention on the last card. The
    /// state of the pass's last row goes into the ring (its row waits for the next token).
    pub(crate) fn mtp_prompt(&mut self, toks: &[u32], pos0: usize, st: &mut crate::pf::PfStats) -> Result<()> {
        let t0 = Instant::now();
        let n = toks.len();
        let (hid, nc, eps, nl) = (self.cfg.hid, self.cards.len(), self.cfg.eps, self.cfg.nl);
        let ci = nc - 1;
        let kv = self.kv0();
        let pcx = self.cards[ci].pf.as_ref().context("no prompt path")?.x.ptr();
        let (next, mask0, tap_pre) = {
            let m = self.mtp.as_ref().unwrap();
            (m.next, m.mask0, m.tap_pre)
        };
        let mut a = next.max(pos0.saturating_sub(1));
        if a < pos0 && !self.mtp.as_ref().unwrap().has(a) {
            // the state of the row before the pass is gone: that row stays as it was
            self.mtp.as_mut().unwrap().stats.skipped += 1;
            a = pos0;
        }
        let b = pos0 + n - 1;
        if a < b {
            self.pf_stream(nl, st)?;
            let wrows = self.pf.as_ref().unwrap().wrows;
            let mut j = a;
            while j < b {
                let rows = wrows.min(b - j);
                let mut t = 0;
                while t < rows {
                    let m = PT.min(rows - t);
                    let q0 = j + t;
                    {
                        let (px, pos_h, cs_h) = {
                            let mt = self.mtp.as_mut().unwrap();
                            (mt.px.as_mut_ptr(), mt.pos_h.as_mut_ptr(), mt.cs_h.as_mut_ptr())
                        };
                        let need: Vec<u32> = (q0..q0 + m).map(|q| toks[q + 1 - pos0]).collect();
                        self.preload_embeddings(&need)?;
                        for (r, &tk) in need.iter().enumerate() {
                            let p = q0 + r;
                            unsafe {
                                if p == 0 && mask0 {
                                    std::ptr::write_bytes(px.add(r * hid), 0, hid);
                                } else {
                                    std::ptr::copy_nonoverlapping(self.emb_row(tk).as_ptr(), px.add(r * hid), hid);
                                }
                                *pos_h.add(r) = p as i32;
                                for i in 0..32 {
                                    let ang = p as f32 * self.inv_freq[i];
                                    *cs_h.add(r * 64 + i) = crate::engine::bf16_round((ang as f64).cos() as f32);
                                    *cs_h.add(r * 64 + 32 + i) = crate::engine::bf16_round((ang as f64).sin() as f32);
                                }
                            }
                        }
                    }
                    let card = &self.cards[ci];
                    let mc = card.mtp.as_ref().unwrap();
                    let mt = self.mtp.as_ref().unwrap();
                    card.ctx.bind()?;
                    let (k, s) = (&card.k, &card.s);
                    let norm = card.head.as_ref().context("the last card has no final norm")?;
                    unsafe {
                        s.memcpy_htod(mc.emb.ptr(), std::slice::from_raw_parts(mt.px.as_ptr(), m * hid))?;
                        s.memcpy_htod(mc.mpos.ptr().add::<i32>(t), std::slice::from_raw_parts(mt.pos_h.as_ptr(), m))?;
                        s.memcpy_htod(mc.mcs.ptr().add::<f32>(t * 64), std::slice::from_raw_parts(mt.cs_h.as_ptr(), m * 64))?;
                        // the main states: the row before the pass from the ring, the pass's rows from its row states
                        let mut r = 0;
                        if q0 < pos0 {
                            let src = mc.ring.ptr().add::<u16>((q0 % RING) * hid);
                            if tap_pre {
                                s.memcpy_dtod(mc.hp.ptr(), src, hid * 2)?;
                            } else {
                                s.launch(&k.rms, 1u32, 256u32, 0, (mc.hp.ptr(), 0u32, hid as u32, src, hid as u32, norm.ptr(), hid as u32, eps))?;
                            }
                            r = 1;
                        }
                        if r < m {
                            let src = pcx.add::<u16>((q0 + r - pos0) * hid);
                            if tap_pre {
                                s.memcpy_dtod(mc.hp.ptr().add::<u16>(r * hid), src, (m - r) * hid * 2)?;
                            } else {
                                s.launch(&k.rms, (m - r) as u32, 256u32, 0, (mc.hp.ptr().add::<u16>(r * hid), 0u32, hid as u32, src, hid as u32, norm.ptr(),
                                    hid as u32, eps))?;
                            }
                        }
                        mtp_input(k, s, mc, m, hid, eps, mc.mx.ptr().add::<u16>(t * hid))?;
                    }
                    // the next tile rewrites the pinned host rows these copies read
                    s.sync()?;
                    t += m;
                }
                let (mx, mpos, mcs, list) = {
                    let card = &self.cards[ci];
                    let mc = card.mtp.as_ref().unwrap();
                    (mc.mx.ptr(), mc.mpos.ptr(), mc.mcs.ptr(), card.pf.as_ref().unwrap().list.ptr())
                };
                let rs = crate::engine::RowSet { x: mx, pos: mpos, cs: mcs, list, rows, pos0: j, bound: 0, bound_s: 0, r0: 0, kv };
                self.pf_window_rs(ci, MTP_LI, 0, &rs, st)?;
                self.pf_experts_x(ci, nl, 0, rows, mx, st)?;
                j += rows;
            }
        }
        // the last row's state waits in the ring for the next token
        self.mtp_grab_ptr(pcx.add::<u16>((n - 1) * hid), pos0 + n - 1, 1)?;
        self.cards[ci].ctx.bind()?;
        self.sync_card(ci, false, "the MTP prompt pass")?;
        let mt = self.mtp.as_mut().unwrap();
        mt.next = b.max(mt.next.min(b));
        mt.next = b;
        mt.stats.pf_rows += b.saturating_sub(a) as u64;
        mt.stats.t_pf += t0.elapsed().as_secs_f64();
        Ok(())
    }
}

impl Engine {
    /// Whether the MTP layer follows the sequence (loaded, switched on, one lane): steps put their rows' states into the ring,
    /// prompt additions run the layer's rows.
    pub fn mtp_live(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.on) && self.lanes == 1
    }
    /// Switches the MTP layer's work on or off (off: no ring copies, no MTP rows in prompts; its rows fall behind and are made
    /// again from the ring when it is switched on, or skipped).
    pub fn set_mtp(&mut self, on: bool) {
        if let Some(m) = self.mtp.as_mut() {
            m.on = on;
        }
    }

    /// Forgets the MTP layer's rows and the ring (a new sequence from position 0).
    pub fn mtp_reset(&mut self) {
        if let Some(m) = self.mtp.as_mut() {
            m.next = 0;
            m.ring_pos.fill(-1);
            m.early_req = None;
            m.early = None;
            m.pre = None;
        }
    }
}

impl Engine {
    /// FNV of the first logits row of the last MTP head (checks).
    pub fn mtp_logits_fnv(&self) -> u64 {
        let v = self.cfg.vocab;
        self.mtp.as_ref().map_or(0, |m| crate::dec::fnv(&m.logits.as_slice()[..v]))
    }
}

#[cfg(test)]
mod tests {
    use super::{top_prob, top_prob_fast};

    /// The fast confidence equals an f64 reference within 2e-4 relative (the scalar f32 one within 2e-3) over logits rows of the vocabulary's size and odd sizes
    /// (peaked, flat, wide ranges, one huge value, lengths that leave a remainder of the 16 lanes).
    #[test]
    fn fast_conf_matches() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32
        };
        for &(n, scale, peak) in &[(154_880usize, 8.0f32, 0.0f32), (154_880, 30.0, 25.0), (1_000, 1.0, 0.0), (17, 5.0, 3.0), (5, 100.0, 0.0), (154_879, 0.01, 0.0)] {
            let mut l: Vec<f32> = (0..n).map(|_| scale * (rnd() - 0.5)).collect();
            l[n / 3] += peak;
            // f64 reference; the scalar f32 sum of 154,880 terms has its own rounding (order), so the two f32 ones meet more loosely
            let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let r = 1.0 / l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>();
            let (a, b) = (top_prob(&l) as f64, top_prob_fast(&l) as f64);
            assert!(((b - r) / r).abs() < 2e-4, "n {n} scale {scale} peak {peak}: fast {b} vs f64 {r}");
            assert!(((a - b) / a).abs() < 2e-3, "n {n} scale {scale} peak {peak}: scalar {a} vs fast {b}");
        }
    }
}
