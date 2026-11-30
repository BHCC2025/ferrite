//! Serving-side entry points of the engine: the one-row decode step as one CUDA graph a card, the choice between
//! decode steps and the prompt path for a prompt addition, a profiled step, and the measurements of M3.
//!
//! The decode graph. A captured graph holds the kernels' arguments, and three of the attention kernels take the
//! number of keys of the row. Two things make one graph serve many positions without changing a bit of the result:
//! - below 2,048 keys the graph is captured for the next multiple of 64 above the row's position (the tile the
//!   softmax and the output GEMM run to anyway). The output GEMM then loads the latent rows between the position
//!   and that bound instead of filling zeros, so those rows ARE zero: the engine clears them before a graph step
//!   whenever an earlier, longer sequence left something there (`Engine::dirty`).
//! - past 2,048 keys only the index-score grid depends on the position; its blocks past the row's position return
//!   at once, so the graph is captured for the next multiple of 4,096.
//! A graph is captured again when the bound changes: every 64 tokens below 2,048 keys, every 4,096 after.
use crate::cfg::Cfg;
use crate::engine::{enq_head_lead, enq_help_seg, enqueue_layer, flag_set, flag_wait, Card, Engine, EnqOpt, Gp, Hp, Tp, Wsel, LATW, TOPK};
// (Wsel is also used by the MTP grab after a graph step)
use crate::load::Mlp;
use crate::pf::PfStats;
use crate::RMAX;
use anyhow::{bail, Result};
use fe_cuda::Graph;
use std::time::Instant;

/// Event marks a layer in a profiled step.
pub(crate) const EV_L: usize = 6;
/// Default of `Engine::hybrid_rows`: where decode steps (28.8 ms a row) meet the prompt path (4.65 s + 2.2 ms a row) on the 4-card box (M3, STATUS-M3.md).
pub const HYBRID_ROWS: usize = 176;

/// Sums over the decode steps since the last reset (seconds).
#[derive(Default, Clone, Copy, Debug)]
pub struct DecStats {
    pub tokens: u64,
    pub t_total: f64,
    /// Host work before a card runs: embedding row, input copies, graph launch (or the eager launches).
    pub t_pre: f64,
    /// Waiting for a layer's picks (the card's attention and router are running).
    pub t_wait: f64,
    /// The CPU experts.
    pub t_cpu: f64,
    /// Waiting for the end of a card's stream (its last layer's sum, the hand-over, the head).
    pub t_sync: f64,
    pub captures: u64,
    pub t_capture: f64,
    pub ram_picks: u64,
    pub card_picks: u64,
    /// `Stats::tq` and `Stats::ram_bytes` of the steps.
    pub tq: [f64; 8],
    pub ram_bytes: u64,
}
impl DecStats {
    pub fn line(&self) -> String {
        let n = self.tokens.max(1) as f64;
        let ms = |t: f64| 1e3 * t / n;
        format!("{} tokens, {:.2} ms a token ({:.2} tokens/s): CPU experts {:.2} ms, waiting for the cards' picks {:.2} ms, end-of-card waits {:.2} ms, \
            host before the cards {:.2} ms, graph captures {:.2} ms ({} captures); picks a token RAM {:.1} / card {:.1}",
            self.tokens, ms(self.t_total), n / self.t_total.max(1e-9), ms(self.t_cpu), ms(self.t_wait), ms(self.t_sync), ms(self.t_pre),
            ms(self.t_capture), self.captures, self.ram_picks as f64 / n, self.card_picks as f64 / n)
            + &format!(" | CPU lane a token: pick list + x {:.2} ms, fe-tq call {:.2} ms (x codes {:.2}; marks from the job's start: last thread awake {:.2}, gate / up done {:.2}, h ready {:.2}, down done {:.2}), result copy {:.2} ms; {:.1} MB of RAM experts a token",
                ms(self.tq[0]), ms(self.tq[6]), ms(self.tq[1]), ms(self.tq[2]), ms(self.tq[3]), ms(self.tq[4]), ms(self.tq[5]), ms(self.tq[7]), self.ram_bytes as f64 / 1e6 / n)
    }
}

/// Card-side times of profiled steps (milliseconds, from event marks on the cards' streams; eager launches).
#[derive(Default, Clone, Copy, Debug)]
pub struct Prof {
    pub steps: u64,
    /// Attention of every layer (norm, projections, K/V store, indexer and top-k, MLA, o_proj, residual, post norm).
    pub attn: f64,
    /// FFN of the dense layers.
    pub dense: f64,
    /// Router, int8 activation record, the copy of picks and record to the host and the ready flag.
    pub route: f64,
    /// Shared expert and the card's own routed experts (the CPU experts run at the same time).
    pub card_exp: f64,
    /// From the end of the card's experts to the CPU's answer.
    pub wait: f64,
    /// The weighted sum (reads the CPU's rows from pinned host memory).
    pub fin: f64,
    /// Row states into a card (from the host or the card before it), positions.
    pub hand: f64,
    /// Final norm, logits, their copy to the host (or the staged hand-over out of a card without a peer link).
    pub head: f64,
    /// First mark to last mark of every card.
    pub span: f64,
    /// Host: step time, CPU experts, waiting for picks.
    pub host_step: f64,
    pub host_cpu: f64,
    pub host_wait: f64,
}
impl Prof {
    pub(crate) fn add_card(&mut self, cfg: &Cfg, card: &Card) -> Result<()> {
        let e = &card.evs;
        let d = |a: usize, b: usize| -> Result<f64> { Ok(e[b].elapsed_since(&e[a])? as f64) };
        let n = card.layers.len();
        for (li, lw) in card.layers.iter().enumerate() {
            let b = li * EV_L;
            self.attn += d(b, b + 1)?;
            if cfg.dense[lw.l] {
                self.dense += d(b + 1, b + 5)?;
            } else {
                self.route += d(b + 1, b + 2)?;
                self.card_exp += d(b + 2, b + 3)?;
                self.wait += d(b + 3, b + 4)?;
                self.fin += d(b + 4, b + 5)?;
            }
        }
        let b = n * EV_L;
        self.hand += d(b, b + 1)?;
        self.head += d(b + 2, b + 3)?;
        self.span += d(b, b + 3)?;
        Ok(())
    }
    pub fn table(&self) -> String {
        let n = self.steps.max(1) as f64;
        let p = |t: f64| t / n;
        format!("profiled steps {} (eager launches, event marks): host step {:.2} ms a token | cards: attention {:.2}, dense FFN {:.2}, router + record + \
            copy to the CPU {:.2}, shared + card experts {:.2}, waiting for the CPU after them {:.2}, sums {:.2}, hand-overs in {:.2}, head / staged \
            hand-over out {:.2}; marks span {:.2} | host: CPU experts {:.2}, waiting for picks {:.2}",
            self.steps, p(self.host_step), p(self.attn), p(self.dense), p(self.route), p(self.card_exp), p(self.wait), p(self.fin), p(self.hand),
            p(self.head), p(self.span), p(self.host_cpu), p(self.host_wait))
    }
}

/// Which path a prompt addition takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Path {
    /// By `Engine::hybrid_rows`.
    Auto,
    Decode,
    Card,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct FeedStats {
    pub rows: usize,
    pub card_path: bool,
    pub secs: f64,
    pub pf: Option<PfStats>,
}

/// The first largest value (the greedy pick).
pub fn argmax(l: &[f32]) -> u32 {
    let (mut b, mut bi) = (f32::NEG_INFINITY, 0u32);
    for (i, &v) in l.iter().enumerate() {
        if v > b {
            b = v;
            bi = i as u32;
        }
    }
    bi
}

pub(crate) fn fnv(l: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in l {
        h = (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// What a captured step bakes in besides the key bound.
#[derive(Clone, Copy)]
struct CapOpt {
    stage_out: bool,
    direct: bool,
    reset: bool,
    kcp: bool,
    /// The graph waits for the card before it, takes the row state itself and starts the card after it.
    chain: bool,
    /// The lane's first K/V cell.
    kv: usize,
}

/// The one-row decode step of a card as a graph: its layers with the CPU hand-shake, then the head or the staged
/// hand-over. Position and cos / sin are copied in before the launch; so is the row's state, unless the step is
/// chained: then the graph waits for the start flag of its card, takes the state from the card before it (a copy
/// kernel reading that card's memory, or the pinned stage) and raises the next card's flag at its end.
fn capture(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, hp: &Hp, pos: usize, bound: usize, c: CapOpt) -> Result<Graph> {
    let card = &cards[ci];
    let (s, w) = (&card.s, &card.w);
    let hid = cfg.hid;
    s.begin_capture()?;
    let r = (|| -> Result<()> {
        unsafe {
            if c.chain && ci > 0 {
                flag_wait(&card.k, s, tp.kflag, crate::engine::start_flag(cards, tp, p2p, 0, ci), 1)?;
                if p2p[ci - 1][ci] {
                    let nw = (hid / 2) as u32;
                    s.launch(&card.k.cp16, nw.div_ceil(1024), 256u32, 0, (w.x.ptr(), cards[ci - 1].w.x.ptr(), nw))?;
                } else {
                    crate::engine::st_htod(&card.k, s, w.x.ptr(), hp.px as *const u16, hid)?;
                }
            }
            let o = EnqOpt { dump: false, bound, ev: None, direct: c.direct, reset: c.reset, cap: true, kcp: c.kcp, kv: c.kv, side: false, mtp: false, alt: false, noffn: false };
            for li in 0..card.layers.len() {
                enqueue_layer(cfg, cards, tp, p2p, ci, li, 1, pos, hp, None, &o)?;
            }
            if card.head.is_some() {
                enq_head_lead(cfg, card, tp, ci, Wsel::G(0), Gp::default(), w.x.ptr(), 1, hp.logits)?;
            } else if c.stage_out {
                crate::engine::st_dtoh(&card.k, s, hp.px, w.x.ptr(), hid)?;
            }
            if c.chain && ci + 1 < cards.len() {
                flag_set(&card.k, s, tp.kflag, crate::engine::start_flag(cards, tp, p2p, 0, ci + 1), 1)?;
            }
        }
        Ok(())
    })();
    let g = crate::engine::end_capture_log(s, &format!("one-row step card {ci} bound {bound}"));
    r?;
    Ok(g?)
}

/// Card `j`'s part of card `ci`'s one-row step as a graph (card j's context is current): its o_proj rows of every
/// layer of card ci, and its head rows when card ci is the last. None when it has no part.
fn capture_help(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, j: usize, hp: &Hp) -> Result<Option<Graph>> {
    let head = ci + 1 == cards.len() && tp.head_rows(j) > 0;
    if !tp.helps(&cards[ci].range, j) && !head {
        return Ok(None);
    }
    let s = &cards[j].s;
    s.begin_capture()?;
    let r = unsafe { enq_help_seg(cfg, cards, tp, p2p, ci, j, 1, Wsel::G(0), ci + 1 == cards.len(), hp.logits, true) };
    let g = crate::engine::end_capture_log(s, &format!("card {j} helping card {ci}"));
    r?;
    Ok(Some(g?))
}

impl Engine {
    /// The logits of the last token fed or decoded (f32 [vocab]).
    pub fn last_logits(&self) -> &[f32] {
        let v = self.cfg.vocab;
        &self.logits.as_slice()[self.logit_row * v..(self.logit_row + 1) * v]
    }

    pub fn reset_dstats(&mut self) {
        self.dstats = DecStats::default();
    }

    /// One token at position `pos` (the next position of the sequence): its K/V rows are stored and
    /// [`Engine::last_logits`] holds its logits. Same bits as [`Engine::step`] with one row.
    pub fn decode(&mut self, tok: u32, pos: usize) -> Result<()> {
        if pos >= self.ctx {
            bail!("decode at position {pos}: the context has {} cells", self.ctx);
        }
        let t0 = Instant::now();
        let (w0, c0, rp0, cp0) = (self.stats.t_wait, self.stats.t_cpu, self.stats.ram_picks, self.stats.card_picks);
        let (q0, b0) = (self.stats.tq, self.stats.ram_bytes);
        if !self.graphs || self.ctx < TOPK {
            self.step_opt(&[tok], pos, false, true, None)?;
        } else {
            self.host_rows(&[tok], pos)?;
            let hid = self.cfg.hid;
            let hp = self.hp();
            let dense = pos < TOPK;
            let bound = if dense { (pos + 1).next_multiple_of(64) } else { (pos + 1).next_multiple_of(4096).min(self.ctx) };
            let chain = self.chain && (self.cfg.hid / 2) % 4 == 0;
            let (kv, ln) = (self.kv0(), self.lane);
            let key = (kv as u64) << 24 | (bound as u64) << 6 | (self.tp.kflag as u64) << 4 | (self.mb_kcp as u64) << 3 | (chain as u64) << 2 | (self.mb_direct as u64) << 1 | dense as u64 | (self.tp.df as u64) << 60;
            let _ = ln;
            self.reset_flags();
            let zero = if dense && self.dirty[ln] > pos + 1 { Some((kv + pos + 1, kv + self.dirty[ln])) } else { None };
            let nc = self.cards.len();
            // graphs: a card's own step when the key changed, the helpers' parts once
            let tg = Instant::now();
            for ci in 0..nc {
                if self.cards[ci].dg.as_ref().map(|g| g.0) != Some(key) {
                    self.cards[ci].ctx.bind()?;
                    let c = CapOpt { stage_out: ci + 1 < nc && !self.p2p[ci][ci + 1], direct: self.mb_direct, reset: self.done_reset, kcp: self.mb_kcp, chain, kv };
                    self.cards[ci].dg = None;
                    let g = capture(&self.cfg, &self.cards, &self.tp, &self.p2p, ci, &hp, pos, bound, c)?;
                    self.cards[ci].dg = Some((key, g));
                    self.dstats.captures += 1;
                }
                if self.cards[ci].hg_key != Some(self.tp.kflag | (self.tp.df as u32) << 8) {
                    for j in (0..nc).filter(|&j| j != ci) {
                        self.cards[j].ctx.bind()?;
                        let g = capture_help(&self.cfg, &self.cards, &self.tp, &self.p2p, ci, j, &hp)?;
                        self.cards[j].hg[ci] = g;
                    }
                    self.cards[ci].hg_key = Some(self.tp.kflag | (self.tp.df as u32) << 8);
                }
            }
            let tcap = tg.elapsed().as_secs_f64();
            self.dstats.t_capture += tcap;
            if chain {
                let tc = Instant::now();
                // positions (and the first card's row state) into every card, stale rows cleared
                for ci in 0..nc {
                    let card = &self.cards[ci];
                    card.ctx.bind()?;
                    let (s, w) = (&card.s, &card.w);
                    unsafe {
                        if ci == 0 {
                            s.memcpy_htod(w.x.ptr(), &self.px.as_slice()[..hid])?;
                        }
                        s.memcpy_htod(w.pos.ptr(), &self.pos_h.as_slice()[..1])?;
                        s.memcpy_htod(w.cs.ptr(), &self.cs_h.as_slice()[..64])?;
                    }
                    if let Some((a, b)) = zero {
                        for lw in &card.layers {
                            s.memset_d8(lw.lat.ptr().add::<u16>(a * LATW), 0, (b - a) * LATW * 2)?;
                        }
                    }
                }
                // every card's part of the step, in the order of the chain: the helpers of a card before the card itself. Per card
                // stream that order is hg[0..j), dg, hg[j+1..). GLM_PAR_LAUNCH=1 (default off): cards 1 .. launch from their own
                // threads while this one launches card 0 and runs the CPU lane (same graphs, same order on every stream)
                let par = nc > 1 && std::env::var("GLM_PAR_LAUNCH").is_ok_and(|v| v == "1");
                let seq_of = |e: &Engine, j: usize| -> Vec<usize> {
                    let mut v = Vec::new();
                    for ci in 0..nc {
                        if ci == j {
                            v.push(e.cards[j].dg.as_ref().unwrap().1.raw_exec());
                        } else if let Some(g) = &e.cards[j].hg[ci] {
                            v.push(g.raw_exec());
                        }
                    }
                    v
                };
                if par {
                    let work: Vec<(usize, usize, Vec<usize>)> = (1..nc).map(|j| (self.cards[j].ctx.raw() as usize, self.cards[j].s.raw() as usize, seq_of(self, j))).collect();
                    let r: Result<()> = std::thread::scope(|sc| {
                        let hs = crate::pipe::spawn_launches(sc, work);
                        self.cards[0].ctx.bind()?;
                        for g in seq_of(self, 0) {
                            let rc = unsafe { fe_cuda::ffi::cuGraphLaunch(g as _, self.cards[0].s.raw() as _) };
                            if rc as i32 != 0 {
                                bail!("card 0 graph launch failed ({rc:?})");
                            }
                        }
                        self.dstats.t_pre += tc.elapsed().as_secs_f64();
                        if crate::engine::glog() && self.stats.steps % 256 == 128 {
                            eprintln!("glm: graph launches of a one-row step (parallel; host us before the CPU lane): {:.0}", tc.elapsed().as_secs_f64() * 1e6);
                        }
                        let lane = (|| -> Result<()> {
                            for l in 0..self.nl {
                                if !self.cfg.dense[l] {
                                    self.cpu_layer(l, 1, false)?;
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
                } else {
                    let mut lt = vec![0.0f64; 2 * nc];
                    for ci in 0..nc {
                        for j in (0..nc).filter(|&j| j != ci) {
                            if let Some(g) = &self.cards[j].hg[ci] {
                                let t = Instant::now();
                                self.cards[j].ctx.bind()?;
                                g.launch(&self.cards[j].s)?;
                                lt[nc + ci] += t.elapsed().as_secs_f64();
                            }
                        }
                        let t = Instant::now();
                        self.cards[ci].ctx.bind()?;
                        self.cards[ci].dg.as_ref().unwrap().1.launch(&self.cards[ci].s)?;
                        lt[ci] += t.elapsed().as_secs_f64();
                    }
                    self.dstats.t_pre += tc.elapsed().as_secs_f64();
                    if crate::engine::glog() && self.stats.steps % 256 == 128 {
                        eprintln!("glm: graph launches of a one-row step (host us): own graphs {:?}, helper graphs for each card {:?}, all before the cards {:.0}",
                            lt[..nc].iter().map(|x| (x * 1e6) as u64).collect::<Vec<_>>(), lt[nc..].iter().map(|x| (x * 1e6) as u64).collect::<Vec<_>>(),
                            tc.elapsed().as_secs_f64() * 1e6);
                    }
                    for l in 0..self.nl {
                        if !self.cfg.dense[l] {
                            self.cpu_layer(l, 1, false)?;
                        }
                    }
                }
                let ts = Instant::now();
                for ci in (0..nc).rev() {
                    self.cards[ci].ctx.bind()?;
                    self.sync_card(ci, false, "a one-row step")?;
                }
                self.dstats.t_sync += ts.elapsed().as_secs_f64();
            } else {
                // every card's positions first: a helper's part of another card's layer (the q split's RoPE) reads its own copy
                for ci in 0..nc {
                    let card = &self.cards[ci];
                    card.ctx.bind()?;
                    unsafe {
                        card.s.memcpy_htod(card.w.pos.ptr(), &self.pos_h.as_slice()[..1])?;
                        card.s.memcpy_htod(card.w.cs.ptr(), &self.cs_h.as_slice()[..64])?;
                    }
                }
                for ci in 0..nc {
                    let tc = Instant::now();
                    // the helpers first: they wait on this card's flags
                    for j in (0..nc).filter(|&j| j != ci) {
                        if let Some(g) = &self.cards[j].hg[ci] {
                            self.cards[j].ctx.bind()?;
                            g.launch(&self.cards[j].s)?;
                        }
                    }
                    self.cards[ci].ctx.bind()?;
                    let prev = if ci > 0 && self.p2p[ci - 1][ci] { Some((self.cards[ci - 1].ctx.clone(), self.cards[ci - 1].w.x.ptr())) } else { None };
                    let range = {
                        let card = &self.cards[ci];
                        let (s, w) = (&card.s, &card.w);
                        unsafe {
                            match &prev {
                                Some((pc, px)) => card.ctx.copy_peer(w.x.ptr(), pc, *px, hid * 2, s)?,
                                None => s.memcpy_htod(w.x.ptr(), &self.px.as_slice()[..hid])?,
                            }
                            s.memcpy_htod(w.pos.ptr(), &self.pos_h.as_slice()[..1])?;
                            s.memcpy_htod(w.cs.ptr(), &self.cs_h.as_slice()[..64])?;
                        }
                        if let Some((a, b)) = zero {
                            for lw in &card.layers {
                                s.memset_d8(lw.lat.ptr().add::<u16>(a * LATW), 0, (b - a) * LATW * 2)?;
                            }
                        }
                        card.dg.as_ref().unwrap().1.launch(s)?;
                        card.range.clone()
                    };
                    self.dstats.t_pre += tc.elapsed().as_secs_f64();
                    for l in range {
                        if !self.cfg.dense[l] {
                            self.cpu_layer(l, 1, false)?;
                        }
                    }
                    let ts = Instant::now();
                    self.sync_card(ci, false, "a one-row step")?;
                    self.dstats.t_sync += ts.elapsed().as_secs_f64();
                }
                let ts = Instant::now();
                self.sync_head()?;
                self.dstats.t_sync += ts.elapsed().as_secs_f64();
            }
            self.dirty[ln] = if dense { pos + 1 } else { TOPK };
            if self.mtp_live() {
                self.mtp_grab(Wsel::G(0), 0, pos, 1)?;
            }
            self.logit_row = 0;
            self.stats.steps += 1;
            self.stats.rows += 1;
        }
        let d = &mut self.dstats;
        d.tokens += 1;
        d.t_total += t0.elapsed().as_secs_f64();
        d.t_wait += self.stats.t_wait - w0;
        d.t_cpu += self.stats.t_cpu - c0;
        d.ram_picks += self.stats.ram_picks - rp0;
        d.card_picks += self.stats.card_picks - cp0;
        for i in 0..8 {
            d.tq[i] += self.stats.tq[i] - q0[i];
        }
        d.ram_bytes += self.stats.ram_bytes - b0;
        Ok(())
    }

    /// One token as an eager step with event marks; the times are added to `p`.
    pub fn decode_prof(&mut self, tok: u32, pos: usize, p: &mut Prof) -> Result<()> {
        let t0 = Instant::now();
        let (w0, c0) = (self.stats.t_wait, self.stats.t_cpu);
        self.step_opt(&[tok], pos, false, true, Some(p))?;
        p.steps += 1;
        p.host_step += 1e3 * t0.elapsed().as_secs_f64();
        p.host_cpu += 1e3 * (self.stats.t_cpu - c0);
        p.host_wait += 1e3 * (self.stats.t_wait - w0);
        Ok(())
    }

    /// A prompt addition: `toks` at the positions pos0 .. . Afterwards [`Engine::last_logits`] holds the logits of
    /// the last of them. Decode steps (8 rows a step, CPU experts) or the prompt path (streamed experts on the
    /// cards); the K/V rows and the logits have the same bits either way.
    pub fn feed(&mut self, toks: &[u32], pos0: usize, path: Path) -> Result<FeedStats> {
        let n = toks.len();
        if n == 0 || pos0 + n > self.ctx {
            bail!("a prompt addition of {n} tokens at position {pos0} does not fit the context ({})", self.ctx);
        }
        let t0 = Instant::now();
        // the MTP layer's rows from pos0 - 1 on are made again (the row of pos0 - 1 takes the token at pos0)
        if let Some(m) = self.mtp.as_mut() {
            m.next = m.next.min(pos0.saturating_sub(1));
        }
        let card = self.pf.is_some() && match path {
            Path::Auto => if self.pf_cpu_rows > 0 && self.exec.is_some() { n >= self.pf_cpu_min } else { n >= self.hybrid_rows },
            Path::Card => true,
            Path::Decode => false,
        };
        let mut st = FeedStats { rows: n, card_path: card, ..Default::default() };
        if card {
            let cap = if self.pf_pass > 0 { self.pf_pass.min(self.pf_rows()) } else { self.pf_rows() };
            let (mut p, mut last) = (0, 0);
            while p < n {
                let m = cap.min(n - p);
                let s = self.prefill(&toks[p..p + m], pos0 + p, None)?;
                st.pf = Some(match st.pf {
                    None => s,
                    Some(mut a) => {
                        a.rows += s.rows; a.t_total += s.t_total; a.t_dense += s.t_dense; a.t_attn += s.t_attn; a.t_routed += s.t_routed;
                        a.t_stream_wait += s.t_stream_wait; a.t_stream_busy += s.t_stream_busy; a.t_xfer += s.t_xfer; a.t_fin += s.t_fin;
                        a.t_handoff += s.t_handoff; a.t_cpu += s.t_cpu; a.stream_bytes += s.stream_bytes; a.xfer_bytes += s.xfer_bytes;
                        a.staged_bytes += s.staged_bytes; a.handoff_bytes += s.handoff_bytes; a.t_dump += s.t_dump; a.sub_windows += s.sub_windows;
                        a.jobs += s.jobs; a.pairs_home += s.pairs_home; a.pairs_peer += s.pairs_peer; a.t_cpux += s.t_cpux; a.pairs_cpu += s.pairs_cpu;
                        a.jobs_cpu += s.jobs_cpu; a.plan_cpu += s.plan_cpu; a.plan_up += s.plan_up; a.xa_bytes += s.xa_bytes;
                        a
                    }
                });
                last = m;
                p += m;
            }
            self.head_rows(last - 1, 1)?;
            self.logit_row = 0;
        } else {
            let mut p = 0;
            while p < n {
                if self.cancel.as_ref().is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                    bail!("cancelled");
                }
                let m = RMAX.min(n - p);
                self.step_opt(&toks[p..p + m], pos0 + p, false, p + m == n, None)?;
                p += m;
                // the MTP rows whose token after them is known now (the last row of the addition waits for the next token)
                if self.mtp_live() {
                    self.mtp_feed(toks, pos0, (pos0 + p).min(pos0 + n - 1))?;
                }
            }
        }
        st.secs = t0.elapsed().as_secs_f64();
        Ok(st)
    }

    /// Greedy continuation of the sequence that ends at position `pos - 1` (whose logits are in `last_logits`):
    /// `n` tokens, or fewer when one of `stop` comes. Returns the tokens.
    pub fn greedy(&mut self, mut pos: usize, n: usize, stop: &[u32]) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut t = argmax(self.last_logits());
        while out.len() < n && !stop.contains(&t) && pos < self.ctx {
            out.push(t);
            self.decode(t, pos)?;
            pos += 1;
            t = argmax(self.last_logits());
        }
        Ok(out)
    }

    /// M3 checks that need no reference: the decode graph against eager steps (same logits bits) below and past
    /// 2,048 keys, and a prompt addition through the prompt path against decode steps. Returns the report; an error
    /// when something differs.
    pub fn selftest(&mut self, toks: &[u32]) -> Result<String> {
        let mut rep = String::new();
        let mut bad = 0;
        let keep = self.graphs;
        // 1. graph against eager, positions 0 ..
        let n = toks.len().min(200).min(self.ctx);
        let run = |e: &mut Engine, graph: bool, a: usize, b: usize| -> Result<Vec<u64>> {
            e.graphs = graph;
            let mut h = Vec::new();
            for p in a..b {
                e.decode(toks[p], p)?;
                h.push(fnv(e.last_logits()));
            }
            Ok(h)
        };
        let he = run(self, false, 0, n)?;
        let hg = run(self, true, 0, n)?;
        let d = he.iter().zip(&hg).filter(|(a, b)| a != b).count();
        bad += d;
        rep += &format!("graph against eager steps, positions 0-{}: {} of {} logit rows differ\n", n - 1, d, n);
        // a shorter sequence after a longer one (the cleared rows)
        let m = n / 3;
        let hg2 = run(self, true, 0, m)?;
        let d = he[..m].iter().zip(&hg2).filter(|(a, b)| a != b).count();
        bad += d;
        rep += &format!("graph steps again from position 0 after the longer run (stale rows cleared): {} of {} differ\n", d, m);
        // 2. prompt addition: prompt path against decode steps, at position 0 and after a prefix
        if self.pf.is_some() && toks.len() >= 400 && self.pf_rows() >= 300 {
            let mut hs = Vec::new();
            for (pre, add) in [(0usize, 300usize), (300, 41), (341, 59)] {
                self.feed(&toks[pre..pre + add], pre, Path::Card)?;
                let a = fnv(self.last_logits());
                self.feed(&toks[pre..pre + add], pre, Path::Decode)?;
                let b = fnv(self.last_logits());
                bad += (a != b) as usize;
                hs.push(a);
                rep += &format!("addition of {add} rows at position {pre}: prompt path {} decode steps\n", if a == b { "==" } else { "DIFFERS from" });
            }
            // and one row after them through the graph against the eager step
            let p = 400.min(toks.len() - 1);
            let a = run(self, false, p, p + 1)?;
            let b = run(self, true, p, p + 1)?;
            bad += (a != b) as usize;
            rep += &format!("one decode step at position {p} after the additions: graph {} eager\n", if a == b { "==" } else { "DIFFERS from" });
        }
        // 3. past 2,048 keys
        if toks.len() >= 2300 && self.ctx >= 2300 {
            self.feed(&toks[..2100], 0, Path::Auto)?;
            let he = run(self, false, 2100, 2140)?;
            let hg = run(self, true, 2100, 2140)?;
            let d = he.iter().zip(&hg).filter(|(a, b)| a != b).count();
            bad += d;
            rep += &format!("graph against eager steps, positions 2100-2139 (top-k keys): {} of 40 differ\n", d);
            // across the switch at 2,048
            self.feed(&toks[..2040], 0, Path::Auto)?;
            let he = run(self, false, 2040, 2056)?;
            self.feed(&toks[..2040], 0, Path::Auto)?;
            let hg = run(self, true, 2040, 2056)?;
            let d = he.iter().zip(&hg).filter(|(a, b)| a != b).count();
            bad += d;
            rep += &format!("graph against eager steps, positions 2040-2055 (across 2,048): {} of 16 differ\n", d);
        }
        self.graphs = keep;
        rep += &format!("selftest: {}\n", if bad == 0 { "PASS" } else { "FAIL" });
        if bad > 0 {
            bail!("{rep}");
        }
        Ok(rep)
    }

    /// Greedy generation after `prompt`, timed, then the same tokens teacher-forced through 8-row eager steps:
    /// every generated token must be the top-1 of the teacher-forced row before it. Returns the report and the tokens.
    pub fn gen_check(&mut self, prompt: &[u32], n: usize, stop: &[u32], warm: usize) -> Result<(String, Vec<u32>)> {
        let f = self.feed(prompt, 0, Path::Auto)?;
        let first = argmax(self.last_logits());
        let t0 = Instant::now();
        let mut out = self.greedy(prompt.len(), warm.min(n), stop)?;
        let warm_s = t0.elapsed().as_secs_f64();
        self.reset_dstats();
        if out.len() == warm.min(n) && n > warm {
            let more = self.greedy(prompt.len() + out.len(), n - warm, stop)?;
            out.extend(more);
        }
        let ds = self.dstats;
        let _ = first;
        // teacher-forced
        let all: Vec<u32> = prompt.iter().chain(&out).copied().collect();
        let v = self.cfg.vocab;
        let mut top: Vec<u32> = Vec::with_capacity(all.len());
        let mut p = 0;
        while p < all.len() {
            let m = RMAX.min(all.len() - p);
            self.step(&all[p..p + m], p)?;
            for r in 0..m {
                top.push(argmax(&self.logits.as_slice()[r * v..(r + 1) * v]));
            }
            p += m;
        }
        let mut bad = 0;
        for (i, t) in out.iter().enumerate() {
            if top[prompt.len() - 1 + i] != *t {
                bad += 1;
            }
        }
        let rep = format!("prompt {} tokens ({} path, {:.2} s), {} generated (warm-up {} tokens {:.2} s): {} | teacher-forced top-1 differs at {} of {} positions",
            prompt.len(), if f.card_path { "prompt" } else { "decode" }, f.secs, out.len(), warm.min(out.len()), warm_s, ds.line(), bad, out.len());
        if bad > 0 {
            bail!("{rep}");
        }
        Ok((rep, out))
    }

    /// Times a prompt addition of each of `sizes` rows after a prefix of `pre` tokens, through decode steps and
    /// through the prompt path (order A B B A, the mean of the two runs each). Lines of the report: rows, seconds.
    pub fn hybrid_bench(&mut self, toks: &[u32], pre: usize, sizes: &[usize]) -> Result<String> {
        let mut rep = String::new();
        if pre > 0 {
            self.feed(&toks[..pre], 0, Path::Auto)?;
        }
        for &n in sizes {
            if pre + n > toks.len() || pre + n > self.ctx {
                continue;
            }
            let t = &toks[pre..pre + n];
            let mut s = [0f64; 4];
            for (i, path) in [Path::Decode, Path::Card, Path::Card, Path::Decode].into_iter().enumerate() {
                if path == Path::Card && (self.pf.is_none() || n > self.pf_rows()) {
                    s[i] = f64::NAN;
                    continue;
                }
                s[i] = self.feed(t, pre, path)?.secs;
            }
            rep += &format!("addition of {n} rows after {pre}: decode steps {:.3} s ({:.3}, {:.3}), prompt path {:.3} s ({:.3}, {:.3})\n",
                (s[0] + s[3]) / 2.0, s[0], s[3], (s[1] + s[2]) / 2.0, s[1], s[2]);
        }
        Ok(rep)
    }

    /// TTFT of prompt additions with the RAM experts' place switched (crate::cpupf), every comparison in the order A B B A
    /// (base, variant, variant, base): for each of `sizes` rows after a prefix of `pre` tokens of `toks`, the base is today's
    /// prompt path (cpu_rows 0, cpu_m 0); the variants are decode steps (up to 1,024 rows), A (cpu_rows = n; up to 4,096 rows
    /// or with `a_big`) and B with every m* of `ms` (from 500 rows on). Every run's line carries its wall-clock epoch window ([epoch a-b]) for
    /// the card / CPU busy samplers, the pass statistics and the CPU executor's share of the time. Settings are restored.
    pub fn pf_ab(&mut self, toks: &[u32], pre: usize, sizes: &[usize], ms: &[usize], a_big: bool) -> Result<String> {
        let keep = (self.pf_cpu_rows, self.pf_cpu_m, self.pf_cpu_min);
        let mut rep = String::new();
        let epoch = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        self.pf_cpu_rows = 0;
        self.pf_cpu_m = 0;
        if pre > 0 {
            self.feed(&toks[..pre], 0, Path::Auto)?;
        }
        let res = (|| -> Result<()> {
            for &n in sizes {
                if pre + n > toks.len() || pre + n > self.ctx {
                    rep += &format!("{n} rows: skipped (context {} / tokens {})\n", self.ctx, toks.len());
                    continue;
                }
                let t = &toks[pre..pre + n];
                let mut vars: Vec<(String, usize, usize, Path)> = Vec::new();
                // GLM_PFAB_VARS (measurement): the variant kinds to run, a comma list of decode, A, B (default all three)
                let want = |k: &str| std::env::var("GLM_PFAB_VARS").map_or(true, |v| v.split(',').any(|x| x.trim() == k));
                if n <= 1024 && want("decode") {
                    vars.push(("decode".into(), 0, 0, Path::Decode));
                }
                if (n <= 4096 || a_big) && want("A") {
                    vars.push(("A".into(), n, 0, Path::Card));
                }
                // B is for upload passes: from 500 rows on
                if n >= 500 && want("B") {
                    for &m in ms {
                        vars.push((format!("B{m}"), 0, m, Path::Card));
                    }
                }
                // GLM_PFAB_RUNS (measurement): 1 = the base run alone, 2 = base + variant, else base, variant, variant, base
                let runs = std::env::var("GLM_PFAB_RUNS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).clamp(1, 4);
                let runs = if runs == 3 { 4 } else { runs };
                for (name, rows, m, path) in vars {
                    let mut secs = [0f64; 4];
                    let order = [(0, 0, Path::Card, "base"), (rows, m, path, name.as_str()), (rows, m, path, name.as_str()), (0, 0, Path::Card, "base")];
                    for (i, (vrows, vm, vpath, vname)) in order.into_iter().take(runs).enumerate() {
                        self.pf_cpu_rows = vrows;
                        self.pf_cpu_m = vm;
                        let e0 = epoch();
                        let f = self.feed(t, pre, vpath)?;
                        let e1 = epoch();
                        secs[i] = f.secs;
                        let cpu_share = f.pf.map_or(0.0, |p| p.t_cpux / f.secs.max(1e-9) * 100.0);
                        rep += &format!("{n} rows {name} run {} ({vname}): {:.3} s, {:.1} rows/s, CPU executor {cpu_share:.0}% of the time [epoch {e0:.3}-{e1:.3}]; {}\n", i + 1, f.secs,
                            n as f64 / f.secs, f.pf.map_or("decode steps".to_string(), |p| p.line()));
                    }
                    let (b, v) = match runs { 1 => (secs[0], secs[0]), 2 => (secs[0], secs[1]), _ => ((secs[0] + secs[3]) / 2.0, (secs[1] + secs[2]) / 2.0) };
                    rep += &format!("{n} rows after {pre}: base (upload pass) {b:.3} s ({:.3}, {:.3}), {name} {v:.3} s ({:.3}, {:.3}): {name} / base = {:.3}\n",
                        secs[0], secs[3], secs[1], secs[2], v / b.max(1e-9));
                }
            }
            Ok(())
        })();
        (self.pf_cpu_rows, self.pf_cpu_m, self.pf_cpu_min) = keep;
        res?;
        Ok(rep)
    }

    /// TTFT of one prompt size under the current settings: `reps` additions of `n` rows after `pre` tokens of `toks`, through the prompt
    /// path (`a` false: the upload pass, cpu_rows 0 for the time of the item; true: A); one line a run with its epoch window and pass
    /// statistics, for A B B A sequences with switch items between them.
    pub fn ttft_rows(&mut self, toks: &[u32], pre: usize, n: usize, reps: usize, a: bool) -> Result<String> {
        let keep = self.pf_cpu_rows;
        let epoch = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let mut rep = String::new();
        let res = (|| -> Result<()> {
            if pre + n > toks.len() || pre + n > self.ctx {
                bail!("{n} rows after {pre}: context {} / tokens {}", self.ctx, toks.len());
            }
            if pre > 0 {
                self.feed(&toks[..pre], 0, Path::Auto)?;
            }
            self.pf_cpu_rows = if a { n } else { 0 };
            let mut tot = 0.0;
            for i in 0..reps {
                let e0 = epoch();
                let f = self.feed(&toks[pre..pre + n], pre, Path::Card)?;
                let e1 = epoch();
                tot += f.secs;
                rep += &format!("{n} rows {} run {}: {:.3} s, {:.1} rows/s [epoch {e0:.3}-{e1:.3}]; {}\n", if a { "A" } else { "upload" }, i + 1, f.secs, n as f64 / f.secs,
                    f.pf.map_or(String::new(), |p| p.line()));
            }
            rep += &format!("{n} rows {}: mean {:.3} s of {reps}\n", if a { "A" } else { "upload" }, tot / reps.max(1) as f64);
            Ok(())
        })();
        self.pf_cpu_rows = keep;
        res?;
        Ok(rep)
    }

    /// Per-token accounting over `n` greedy tokens after `prompt`: graph steps and eager steps in the order A B B A
    /// (each stretch continues the text), then profiled steps.
    pub fn account(&mut self, prompt: &[u32], n: usize, stop: &[u32]) -> Result<String> {
        let keep = self.graphs;
        let mut rep = String::new();
        self.feed(prompt, 0, Path::Auto)?;
        let mut pos = prompt.len();
        let warm = self.greedy(pos, 24, stop)?;
        pos += warm.len();
        let epoch = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        for (name, g) in [("graph", true), ("eager", false), ("eager", false), ("graph", true)] {
            self.graphs = g;
            self.reset_dstats();
            let e0 = epoch();
            let o = self.greedy(pos, n, stop)?;
            let e1 = epoch();
            pos += o.len();
            // CPU pool busy: the fe-tq calls' share of the step time (the spec item's definition); the epoch window is for
            // card / CPU samplers outside the process
            let pool = 100.0 * self.dstats.tq[6] / self.dstats.t_total.max(1e-9);
            rep += &format!("{name}: {} | CPU pool busy {pool:.0}% [epoch {e0:.3}-{e1:.3}]\n", self.dstats.line());
            if o.len() < n {
                rep += "(the text ended)\n";
                break;
            }
        }
        self.graphs = keep;
        let mut pr = Prof::default();
        let mut t = argmax(self.last_logits());
        for _ in 0..n.min(64) {
            if stop.contains(&t) || pos >= self.ctx {
                break;
            }
            self.decode_prof(t, pos, &mut pr)?;
            pos += 1;
            t = argmax(self.last_logits());
        }
        rep += &pr.table();
        rep.push('\n');
        Ok(rep)
    }
}

/// Whether a layer hands rows to the CPU (kept for callers that walk the layers).
pub fn is_moe(m: &Mlp) -> bool {
    matches!(m, Mlp::Moe { .. })
}
