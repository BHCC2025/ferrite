//! Draft and verify for one stream (crate::mtp drafts, optional copy drafts), on top of the pipelined step (crate::pipe).
//!
//! A pass feeds the pending token and k drafts as k + 1 consecutive rows of the lane in ONE `step_rows` pass. Rows are
//! row-invariant (contract K2), so every row's logits have the bits of the same row in a one-row decode step. The tokens are
//! then picked row after row exactly as plain decode picks them (greedy, or the sampler with its own sequence of draws); the
//! pass keeps going while the picked token equals the draft fed after it. So the output equals plain decode bit for bit, for
//! greedy and for seeded sampling (each picked token costs the sampler one draw in both). Rejected rows leave K/V and indexer
//! keys at positions the next pass writes again before any row reads them (decode graphs below 2,048 keys clear the latent rows
//! past a step's rows: `Engine::dirty`).
//!
//! Acceptance is counted for every draft against the tokens that came later, verified or not, so the estimates per depth stay
//! current when fewer rows are verified (the adaptive choice of k uses them).
use crate::dec::{argmax, fnv, Path};
use crate::engine::Engine;
use crate::pipe::Row;
use anyhow::{bail, Result};
#[allow(unused_imports)]
use crate::dec::argmax as _argmax;
use std::collections::HashMap;
use std::time::Instant;

/// Most drafts a pass.
pub const KMAX: usize = crate::RMAX - 1;

#[derive(Clone, Debug)]
pub struct SpecOpts {
    /// Drafts a pass: Some(k) fixed (0 = plain decode steps with the MTP layer kept current), None = chosen per pass by the cost model.
    pub k: Option<usize>,
    /// Most drafts the adaptive choice takes.
    pub kmax: usize,
    /// Rows of group A of a pass of r rows (pipelined step); None = r.div_ceil(2); Some(r) = one group.
    pub split: Option<fn(usize) -> usize>,
    /// Stop drafting deeper once a draft's confidence (largest softmax probability) is below this (0 = never).
    pub conf_min: f32,
    /// Copy drafts (suffix lookup over the prompt and the output): rows they may take, 0 = off.
    pub copy: usize,
    /// N-gram size of the copy index.
    pub copy_min: usize,
    /// Least match (tokens before the copy point equal to the sequence's last ones) for a copy run; the run is used only when its
    /// first token is also the MTP layer's first draft (when the layer is loaded).
    pub copy_match: usize,
    /// Confidence-gated drafting (GLM_DRAFT_POLICY=conf): every draft's acceptance is estimated from its confidence (hit rate of
    /// its depth and confidence bucket, measured on every draft so far); the chain stops when the chance that all drafts so far
    /// are accepted falls below `stop_cum`, and the pass feeds the k of the most expected tokens per millisecond of its pass time.
    pub conf_policy: bool,
    pub kmax_conf: usize,
    pub stop_cum: f32,
    /// Least drafts a pass for the adaptive and gated choices (GLM_DRAFT_KMIN; 0 = the cost model decides alone): a pass of 2 rows
    /// is pipelined, a one-row step is not.
    pub kmin: usize,
    /// GLM_FILL: once the first draft is known, the pass starts with group A = [pending token, first draft] (its card-0 layers up
    /// to the first MoE layer and that layer's picks) while the deeper drafts are made on the cards' second streams; the rest of
    /// the pass follows with split 2. Only when the first draft would be fed (fixed k >= 1, or its hit chance >= fill_min).
    pub fill: bool,
    pub fill_min: f32,
    /// GLM_DRAFT_COST (glm-tf suffix .x, ctl dcost=, default off): the gated chain also stops when one or two more drafts cannot
    /// raise the pass's expected tokens per ms (pass time by rows + drafting time). Off: the stop_cum bar alone (w3's rule).
    pub cost: bool,
    /// GLM_DRAFT_CAL (glm-tf suffix .m, ctl dcal=, default off): the gate's hit chance per depth and confidence bucket starts from
    /// the measured table [`CAL_PRIOR`] (weight [`CAL_W`] drafts) instead of the depth's mean, and is kept monotone in the
    /// confidence (pool adjacent violators over the buckets), so a low-confidence draft is not fed on a few lucky hits.
    pub cal: bool,
    /// GLM_FAST_CONF=1 (glm-tf suffix .q, ctl dfconf=, default off): a draft's confidence (largest softmax probability) from a
    /// vectorised exp over the logits row ([`crate::mtp::top_prob_fast`], about 1e-7 relative from the scalar one) instead of
    /// [`crate::mtp::top_prob`] (scalar libm exp over the vocabulary, ~0.6 ms a draft head on the engine thread, inside the drafting
    /// chain). Drafts only (which drafts are made and fed): the output is the same.
    pub fast_conf: bool,
    /// GLM_DRAFT_PROBE=0 (glm-tf suffix .n, ctl dprobe=0, default off = probe as before): with a fixed k, no probe draft one deeper
    /// than fed every 4th pass (it estimates the acceptance of depth k + 1 for the adaptive choice, which a fixed k never makes; it
    /// costs one MTP chain row, ~3.5 ms, every 4th pass). Drafts only: the output is the same.
    pub noprobe: bool,
    /// GLM_MTP_EARLYCU=1|2 (glm-tf suffix .e / .g, ctl dearly=, default 0): the next plan's MTP catch-up rows of the fed drafts run
    /// beside the end of the pass (crate::mtp::mtp_early), so the catch-up step of the next plan has one row; 2 also runs the row
    /// after them with the first unfed draft as a guess of the pick (and its head: on a hit the next plan has no catch-up step).
    pub early: u8,
    /// GLM_PRELAUNCH=1 (glm-tf suffix .p, ctl dprel=, default off): with a fixed k (no fill, no copy), the pass's graphs go up once
    /// the first draft is known, the chain drafts on the second streams, and the pass then only writes its rows and raises a flag
    /// (Engine::step_rows_prelaunch). A chain that stops short is padded with placeholder drafts (fed and checked like any draft).
    pub prelaunch: bool,
    /// GLM_DRAFT_COPY2=1 (glm-tf suffix .y, ctl dcopy2=, default off; needs copy rows, e.g. .c7): copy runs by match length. A run
    /// is looked up from a 3-token match (instead of copy_match); its acceptance per depth is kept per class of the backward match
    /// length ([`copy_class`]: 3-7, 8-15, 16-31, 32+ tokens; prior [`COPY_PRIOR`]); the MTP chain stops at its agreeing first draft
    /// only for a run of 8+ matched tokens, and the pass feeds the copy run or the chain, whichever has more expected tokens per
    /// millisecond. Drafts only (which tokens are fed): the output is the same.
    pub copy2: bool,
}

/// Classes of a copy run's backward match length (tokens before the copy point equal to the sequence's last ones).
pub const COPY_CLASSES: usize = 4;
pub fn copy_class(ml: usize) -> usize {
    match ml { 0..=7 => 0, 8..=15 => 1, 16..=31 => 2, _ => 3 }
}
/// Teacher-forced acceptance of copy runs by class and depth (chance that the copied token at depth d equals the main model's
/// greedy pick given the ones before it did): the m0 dump, engine-arithmetic top-1 (top_i), Copier rule (3-token index, 16 latest
/// candidates, match <= 64), assistant spans of the Pi sessions + code + general + wikitext; 5,933 / 1,690 / 1,182 / 1,146 runs.
/// Not conditioned on the MTP layer agreeing with the first token (the engine also requires that), so low for depth 1.
pub const COPY_PRIOR: [[f64; 7]; COPY_CLASSES] = [
    [0.553, 0.632, 0.704, 0.752, 0.786, 0.839, 0.868],
    [0.811, 0.855, 0.875, 0.893, 0.904, 0.909, 0.916],
    [0.933, 0.938, 0.941, 0.938, 0.939, 0.939, 0.937],
    [0.951, 0.955, 0.962, 0.963, 0.965, 0.966, 0.967],
];

/// Confidence buckets (upper edges) of the calibration.
pub const CB: [f32; 8] = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.01];
/// Measured hit chance by depth (d1, d2, d3; deeper depths take d3's row) and confidence bucket of an MTP draft whose earlier
/// drafts all matched: the full model at 128K (windows w1, w2, w4b, every k3 run on code / Pi / prose, 1,500-3,600 drafts a depth),
/// made monotone in the confidence (pool adjacent violators). Prior of the opt-in calibration (SpecOpts::cal).
pub const CAL_PRIOR: [[f64; 8]; 3] = [
    [0.038, 0.443, 0.443, 0.573, 0.851, 0.851, 0.851, 0.963],
    [0.021, 0.170, 0.170, 0.170, 0.300, 0.465, 0.563, 0.921],
    [0.043, 0.108, 0.330, 0.330, 0.330, 0.761, 0.761, 0.911],
];
/// Weight of [`CAL_PRIOR`] in drafts a bucket.
pub const CAL_W: f64 = 8.0;
/// Pool adjacent violators: the least-squares non-decreasing fit of h[b] / n[b] (weights n[b] > 0).
pub fn monotone(n: &[f64; 8], h: &[f64; 8]) -> [f64; 8] {
    // blocks of (weight, hits, buckets)
    let mut bl: Vec<(f64, f64, usize)> = Vec::with_capacity(8);
    for b in 0..8 {
        bl.push((n[b], h[b], 1));
        while bl.len() > 1 {
            let (x, y) = (bl[bl.len() - 2], bl[bl.len() - 1]);
            if x.1 / x.0.max(1e-12) <= y.1 / y.0.max(1e-12) {
                break;
            }
            bl.pop();
            *bl.last_mut().unwrap() = (x.0 + y.0, x.1 + y.1, x.2 + y.2);
        }
    }
    let mut r = [0.0; 8];
    let mut i = 0;
    for (w, hh, c) in bl {
        for _ in 0..c {
            r[i] = hh / w.max(1e-12);
            i += 1;
        }
    }
    r
}
pub fn bucket(c: f32) -> usize {
    CB.iter().position(|&e| c < e).unwrap_or(CB.len() - 1)
}
impl Default for SpecOpts {
    fn default() -> Self {
        SpecOpts { k: None, kmax: 4, split: None, conf_min: 0.0, copy: 0, copy_min: 3, copy_match: 5, conf_policy: false, kmax_conf: KMAX, stop_cum: 0.15, kmin: 0, fill: false, fill_min: 0.6, cost: false, cal: false, fast_conf: false, noprobe: false, early: 0, prelaunch: false, copy2: false }
    }
}

#[derive(Default, Clone, Debug)]
pub struct SpecStats {
    pub passes: u64,
    pub tokens: u64,
    /// Rows fed in passes (k + 1 each), drafts fed, drafts accepted.
    pub rows: u64,
    pub fed: u64,
    pub accepted: u64,
    /// Per depth d (0 = first draft): drafts made, and of them the ones whose earlier drafts all matched and that matched too.
    pub made: [u64; KMAX + 1],
    pub hit: [u64; KMAX + 1],
    /// Passes by drafts fed.
    pub by_k: [u64; KMAX + 1],
    /// Seconds: whole run (after the prompt), drafting (MTP rows + heads), the passes (step_rows / decode), picking.
    pub t_total: f64,
    pub t_draft: f64,
    pub t_pass: f64,
    pub t_pick: f64,
    /// Pass seconds by rows.
    pub t_by_rows: [f64; KMAX + 2],
    pub n_by_rows: [u64; KMAX + 2],
    /// Copy drafts: passes that used them, drafts fed, accepted.
    pub copy_passes: u64,
    pub copy_fed: u64,
    pub copy_acc: u64,
    /// Copy runs dropped because the MTP layer's first draft differed from the run's first token: how many (with a known
    /// outcome), and in how many of them the copy's token / the MTP draft was the token picked.
    pub copy_veto: u64,
    pub copy_veto_copy: u64,
    pub copy_veto_mtp: u64,
    /// Confidence of drafts by outcome (sum, count) for the depth-0 draft: matched, missed.
    pub conf_hit: (f64, u64),
    pub conf_miss: (f64, u64),
    /// Passes started early (fill).
    pub filled: u64,
    /// Epoch seconds at the start and end of the run (after the prompt), for system samples.
    pub ep: (f64, f64),
    /// Per depth and confidence bucket ([`CB`]): drafts whose earlier drafts all matched, and of them the ones that matched.
    pub cmade: [[u64; 8]; KMAX + 1],
    pub chit: [[u64; 8]; KMAX + 1],
}

/// The fixed time of a drafted pass (glm-tf, after the pipelined-passes line): everything outside the main pass's CPU lane, a pass.
/// `fixed` = (drafting + step + picks) - CPU lane (in the experts, PipeStats::t_cpu), over the drafted run's passes; then its parts:
/// drafting (MTP steps, of them their CPU experts, and the drafter's own time outside the steps: confidences, copy lookup, choice),
/// picks, and per pipelined pass the step's time outside the CPU lane: host before the lane (graph launches), waiting for picks
/// (the pass's first MoE layer, the first MoE layer of each later card, the other layers), end-of-stream waits, the rest.
pub fn fixed_line(st: &SpecStats, p: &crate::pipe::PipeStats, m: &crate::mtp::MtpStats) -> String {
    let n = st.passes.max(1) as f64;
    let ns = p.steps.max(1) as f64;
    let ms = |t: f64| 1e3 * t / n;
    let mp = |t: f64| 1e3 * t / ns;
    let cycle = ms(st.t_draft + st.t_pass + st.t_pick);
    let lane = ms(p.t_cpu);
    let pfix = mp(p.t_total - p.t_cpu);
    let w = mp(p.t_wait);
    let other = pfix - mp(p.t_pre) - w - mp(p.t_sync);
    format!("fixed a pass: {:.2} ms (cycle {cycle:.2} - CPU lane {lane:.2}) = drafting {:.2} (MTP steps {:.2}: {:.2} a pass, their CPU experts {:.2}; \
        outside the steps {:.2}) + picks {:.2} + in the pass {pfix:.2} a pipelined pass: host before the CPU lane {:.2} (graph launches {:.2}), \
        picks wait {w:.2} (pass start {:.2}, card cuts {:.2}, other layers {:.2}), end-of-stream waits {:.2}, other {other:.2}",
        cycle - lane, ms(st.t_draft), ms(m.t), m.steps as f64 / n, ms(m.t_cpu), ms(st.t_draft - m.t), ms(st.t_pick),
        mp(p.t_pre), mp(p.t_launch), mp(p.w_start), mp(p.w_cut), mp(p.w_rest), mp(p.t_sync))
}

fn epoch() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}
impl SpecStats {
    pub fn line(&self) -> String {
        let mut s = format!("{} tokens in {} passes ({:.2} a pass) in {:.2} s = {:.2} tokens/s; drafts fed {} accepted {} ({:.1}%); a pass: drafting {:.2} ms, step {:.2} ms, picks {:.2} ms",
            self.tokens, self.passes, self.tokens as f64 / self.passes.max(1) as f64, self.t_total, self.tokens as f64 / self.t_total.max(1e-9),
            self.fed, self.accepted, 100.0 * self.accepted as f64 / self.fed.max(1) as f64, 1e3 * self.t_draft / self.passes.max(1) as f64,
            1e3 * self.t_pass / self.passes.max(1) as f64, 1e3 * self.t_pick / self.passes.max(1) as f64);
        s += "; conditional acceptance by depth:";
        for d in 0..=KMAX {
            if self.made[d] > 0 {
                s += &format!(" {}:{:.3} ({})", d + 1, self.hit[d] as f64 / self.made[d] as f64, self.made[d]);
            }
        }
        s += "; passes by drafts:";
        for k in 0..=KMAX {
            if self.by_k[k] > 0 {
                s += &format!(" k{k}={}", self.by_k[k]);
            }
        }
        s += "; ms a pass by rows:";
        for r in 1..=KMAX + 1 {
            if self.n_by_rows[r] > 0 {
                s += &format!(" {r}:{:.1}", 1e3 * self.t_by_rows[r] / self.n_by_rows[r] as f64);
            }
        }
        if self.filled > 0 {
            s += &format!("; passes started early {}", self.filled);
        }
        if self.copy_passes > 0 {
            s += &format!("; copy drafts: {} passes, fed {}, accepted {}", self.copy_passes, self.copy_fed, self.copy_acc);
        }
        let mut cb = String::new();
        for d in 0..4 {
            let parts: Vec<String> = (0..8).filter(|&b| self.cmade[d][b] > 0)
                .map(|b| format!("<{:.2}:{}/{:.0}%", CB[b].min(1.0), self.cmade[d][b], 100.0 * self.chit[d][b] as f64 / self.cmade[d][b] as f64)).collect();
            if !parts.is_empty() {
                cb += &format!(" d{} {}", d + 1, parts.join(" "));
            }
        }
        if !cb.is_empty() {
            s += &format!("; hit rate by depth and confidence (bucket:drafts/hit%):{cb}");
        }
        if self.conf_hit.1 + self.conf_miss.1 > 0 {
            s += &format!("; first-draft confidence: matched {:.3} ({}), missed {:.3} ({})", self.conf_hit.0 / self.conf_hit.1.max(1) as f64, self.conf_hit.1,
                self.conf_miss.0 / self.conf_miss.1.max(1) as f64, self.conf_miss.1);
        }
        if self.copy_veto > 0 {
            s += &format!("; copy runs vetoed by the MTP draft {}: copy token right {}, MTP token right {}", self.copy_veto, self.copy_veto_copy, self.copy_veto_mtp);
        }
        // tokens the passes produced (accepted drafts + one each) per row fed
        if self.rows > 0 {
            s += &format!("; tokens a row {:.3} (rows {})", (self.passes + self.accepted) as f64 / self.rows as f64, self.rows);
        }
        s
    }
}

/// The cost model of the adaptive choice: pass time by rows and drafting time by depth (moving averages, measured), acceptance by
/// depth (moving averages over every draft, verified or not).
#[derive(Clone, Debug)]
pub struct Model {
    pub t_rows: [f64; KMAX + 2],
    pub t_draft: [f64; KMAX + 1],
    pub acc: [f64; KMAX + 1],
    /// Calibration: per depth and confidence bucket, drafts and hits (with the depth's acceptance as a prior of weight 4).
    pub cal_n: [[f64; 8]; KMAX + 1],
    pub cal_h: [[f64; 8]; KMAX + 1],
    /// Milliseconds of one MTP draft row (drafting time is spent before the pass and counts against it).
    pub t_row_draft: f64,
    /// Copy runs: chance that the copied token at depth d is accepted given the ones before it were (verified copy rows only).
    pub cacc: [f64; KMAX + 1],
    /// SpecOpts::cal (set by Drafter::plan from its options): p_hit from the measured prior, monotone in the confidence.
    pub cal: bool,
    /// SpecOpts::copy2: copy acceptance by match-length class and depth (verified copy rows; prior [`COPY_PRIOR`]).
    pub cacc2: [[f64; KMAX + 1]; COPY_CLASSES],
}
impl Default for Model {
    fn default() -> Self {
        // priors (ms): the live 128K server (2026-11-28: 1 row 63, 2 rows 101, 4 rows 128) and, past 4 rows, the CPU-bound growth
        // of ~410 RAM picks a row x ~13 MB at ~230 GB/s = ~23 ms a row
        let mut t_rows = [0.0; KMAX + 2];
        // (w3's priors; measured pass times replace them as passes run)
        let known = [0.0, 63.0, 101.0, 115.0, 128.0];
        for r in 1..=KMAX + 1 {
            t_rows[r] = if r < known.len() { known[r] } else { 128.0 + 23.0 * (r - 4) as f64 };
        }
        Model { t_rows, t_draft: [3.5; KMAX + 1], acc: [0.75; KMAX + 1], cal_n: [[0.0; 8]; KMAX + 1], cal_h: [[0.0; 8]; KMAX + 1], t_row_draft: 3.5, cacc: [0.9; KMAX + 1], cal: false, cacc2: copy_prior() }
    }
}
/// [`COPY_PRIOR`] widened to KMAX + 1 depths (deeper depths take the last one).
pub fn copy_prior() -> [[f64; KMAX + 1]; COPY_CLASSES] {
    let mut r = [[0.0; KMAX + 1]; COPY_CLASSES];
    for c in 0..COPY_CLASSES {
        for d in 0..=KMAX {
            r[c][d] = COPY_PRIOR[c][d.min(COPY_PRIOR[c].len() - 1)];
        }
    }
    r
}
impl Model {
    /// The best (k, expected tokens per millisecond) over k = 0 ..= cum.len(), `cum[i]` = chance that drafts 0 ..= i are all accepted.
    pub fn best_cum(&self, cum: &[f64], spent_ms: f64) -> (usize, f64) {
        let (mut best, mut bk) = (0.0, 0);
        let mut e = 1.0;
        for k in 0..=cum.len().min(KMAX) {
            if k > 0 {
                e += cum[k - 1];
            }
            let v = e / (self.t_rows[k + 1] + spent_ms);
            if v > best {
                best = v;
                bk = k;
            }
        }
        (bk, best)
    }
    /// Chance that a draft of depth d with confidence c is accepted given the drafts before it were.
    pub fn p_hit(&self, d: usize, c: f32) -> f64 {
        let b = bucket(c);
        let d = d.min(KMAX);
        if self.cal {
            return self.p_cal(d)[b];
        }
        (self.cal_h[d][b] + 4.0 * self.acc[d]) / (self.cal_n[d][b] + 4.0)
    }
    /// The calibrated hit chances of depth d by bucket: the drafts so far plus the measured prior, monotone in the confidence.
    pub fn p_cal(&self, d: usize) -> [f64; 8] {
        let d = d.min(KMAX);
        let pr = &CAL_PRIOR[d.min(CAL_PRIOR.len() - 1)];
        let mut n = [0.0; 8];
        let mut h = [0.0; 8];
        for b in 0..8 {
            n[b] = self.cal_n[d][b] + CAL_W;
            h[b] = self.cal_h[d][b] + CAL_W * pr[b];
        }
        monotone(&n, &h)
    }
    /// The k (0 ..= cum.len()) of the most expected tokens per millisecond, `cum[i]` = chance that drafts 0 ..= i are all accepted.
    pub fn choose_cum(&self, cum: &[f64], spent_ms: f64) -> usize {
        let (mut best, mut bk) = (0.0, 0);
        let mut e = 1.0;
        for k in 0..=cum.len().min(KMAX) {
            if k > 0 {
                e += cum[k - 1];
            }
            let v = e / (self.t_rows[k + 1] + spent_ms);
            if v > best {
                best = v;
                bk = k;
            }
        }
        bk
    }
    /// The k of the highest expected tokens per millisecond (k <= kmax).
    pub fn choose(&self, kmax: usize) -> usize {
        let (mut best, mut bk) = (0.0, 0);
        for k in 0..=kmax.min(KMAX) {
            let mut e = 1.0;
            let mut p = 1.0;
            for d in 0..k {
                p *= self.acc[d];
                e += p;
            }
            let t = self.t_rows[k + 1] + self.t_draft[k.max(1)];
            if e / t > best {
                best = e / t;
                bk = k;
            }
        }
        bk
    }
}

/// Picks a token from a logits row (greedy, or a seeded sampler).
pub trait Picker {
    fn pick(&mut self, logits: &[f32]) -> u32;
}
pub struct Greedy;
impl Picker for Greedy {
    fn pick(&mut self, l: &[f32]) -> u32 {
        argmax(l)
    }
}
/// Temperature sampling over the whole vocabulary with a SplitMix64 stream (one draw a token), for the engine's own checks.
pub struct Seeded {
    pub state: u64,
    pub temp: f32,
    w: Vec<f64>,
}
impl Seeded {
    pub fn new(seed: u64, temp: f32) -> Seeded {
        Seeded { state: seed, temp, w: Vec::new() }
    }
    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}
impl Picker for Seeded {
    fn pick(&mut self, l: &[f32]) -> u32 {
        let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let t = self.temp.max(1e-6) as f64;
        self.w.clear();
        let mut s = 0.0;
        for &v in l {
            s += ((v as f64 - m) / t).exp();
            self.w.push(s);
        }
        let u = self.next_f64() * s;
        self.w.partition_point(|&c| c <= u).min(l.len() - 1) as u32
    }
}

/// Copy drafts: the tokens that followed the latest earlier occurrence of the sequence's last `min` tokens.
#[derive(Default)]
pub struct Copier {
    /// Positions after every `min`-gram (latest last).
    idx: HashMap<u64, Vec<u32>>,
    upto: usize,
    pub min: usize,
}
impl Copier {
    pub fn new(min: usize) -> Copier {
        Copier { idx: HashMap::new(), upto: 0, min: min.max(1) }
    }
    fn key(t: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &x in t {
            h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
    /// Indexes seq up to its end (the n-grams that end before the last token: their followers are known).
    pub fn add(&mut self, seq: &[u32]) {
        let m = self.min;
        while self.upto + m < seq.len() {
            let a = self.upto;
            self.idx.entry(Self::key(&seq[a..a + m])).or_default().push((a + m) as u32);
            self.upto += 1;
        }
    }
    /// Up to `k` tokens after the latest earlier occurrence of the last `min` tokens of seq (longest match among the candidates),
    /// and the match length.
    pub fn propose(&mut self, seq: &[u32], k: usize) -> (Vec<u32>, usize) {
        self.add(seq);
        let m = self.min;
        if seq.len() <= m || k == 0 {
            return (Vec::new(), 0);
        }
        let tail = &seq[seq.len() - m..];
        let Some(c) = self.idx.get(&Self::key(tail)) else { return (Vec::new(), 0) };
        // the candidate with the longest match backwards, latest first on ties
        let (mut best, mut bl) = (None, 0usize);
        for &f in c.iter().rev().take(16) {
            let f = f as usize;
            if f >= seq.len() || seq[f - m..f] != *tail {
                continue;
            }
            let mut l = m;
            while l < f && l < 64 && seq[f - l - 1] == seq[seq.len() - l - 1] {
                l += 1;
            }
            if l > bl {
                bl = l;
                best = Some(f);
            }
        }
        match best {
            Some(f) => (seq[f..(f + k).min(seq.len())].to_vec(), bl),
            None => (Vec::new(), 0),
        }
    }
}

/// One pass's drafts: the tokens proposed (MTP chain or a copy run), how many of them are fed, their confidences, the source.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub drafts: Vec<u32>,
    pub k: usize,
    pub confs: Vec<f32>,
    pub copy: bool,
    pub t_draft: f64,
    pub t_pass: f64,
    /// The pass was started early with its first two rows (fill): it runs with split 2.
    pub pfx: bool,
    /// The pass's graphs were launched during the drafting (GLM_PRELAUNCH): it feeds exactly the launched rows.
    pub prel: bool,
    /// Copy run: backward match length and its class (copy_class).
    pub ml: usize,
    pub cclass: usize,
    /// GLM_DRAFT_TRACE: the MTP chain's drafts and their second-best tokens (kept for the trace when a copy run replaced them).
    pub mtp_drafts: Vec<u32>,
    pub top2: Vec<u32>,
}

/// The draft side of a drafted decode (crate::mtp drafts, copy drafts, the adaptive k), shared by the engine's runs and the server.
/// Per pass: `plan` (drafts for the pending token at p), `pass` (the step that feeds it and the drafts), the caller picks tokens
/// row after row from `logits` while they match the drafts, then `done` with the number of drafts accepted.
pub struct Drafter {
    pub so: SpecOpts,
    pub model: Model,
    pub st: SpecStats,
    cp: Copier,
    /// Drafts waiting for their outcome: (position of the pending token they follow, drafts, their confidences).
    pend: Vec<(usize, Vec<u32>, Vec<f32>)>,
    /// Vetoed copy runs waiting for their outcome: (position of the pending token, the copy's first token, the MTP draft).
    vpend: Vec<(usize, u32, u32)>,
    /// GLM_DRAFT_TRACE=FILE: one line a pass (appended, mode 0600; token ids, so private like the text): see Drafter::done.
    trace: Option<std::io::BufWriter<std::fs::File>>,
    ntrace: u64,
}
fn open_trace() -> Option<std::io::BufWriter<std::fs::File>> {
    use std::os::unix::fs::OpenOptionsExt;
    let p = std::env::var("GLM_DRAFT_TRACE").ok().filter(|p| !p.is_empty())?;
    match std::fs::OpenOptions::new().create(true).append(true).mode(0o600).open(&p) {
        Ok(f) => Some(std::io::BufWriter::new(f)),
        Err(x) => {
            eprintln!("GLM_DRAFT_TRACE {p}: {x}");
            None
        }
    }
}
impl Drafter {
    pub fn new(so: SpecOpts, model: Model) -> Drafter {
        let cp = Copier::new(so.copy_min);
        let mut trace = open_trace();
        if let Some(t) = trace.as_mut() {
            use std::io::Write;
            let _ = writeln!(t, "# drafter {:?}", so);
        }
        Drafter { so, model, st: SpecStats::default(), cp, pend: Vec::new(), vpend: Vec::new(), trace, ntrace: 0 }
    }
    /// Whether the engine can draft.
    pub fn check(&self, e: &Engine) -> Result<()> {
        if e.mtp.is_none() && self.so.copy == 0 {
            bail!("drafting needs the MTP layer (Opts::mtp) or copy drafts");
        }
        if e.lanes != 1 {
            bail!("drafting runs on one lane");
        }
        Ok(())
    }
    /// A new sequence (the copy index and the waiting drafts are dropped; the statistics and the model stay).
    pub fn new_seq(&mut self) {
        self.cp = Copier::new(self.so.copy_min);
        self.pend.clear();
        self.vpend.clear();
    }
    /// Drafts for the pending token at p (`seq` = the tokens of positions 0 ..= p), at most room - 1 fed.
    pub fn plan(&mut self, e: &mut Engine, seq: &[u32], p: usize, room: usize) -> Result<Plan> {
        self.model.cal = self.so.cal;
        crate::mtp::FAST_CONF.store(self.so.fast_conf, std::sync::atomic::Ordering::Relaxed);
        crate::mtp::TRACE_TOP2.store(self.trace.is_some(), std::sync::atomic::Ordering::Relaxed);
        let so = &self.so;
        let kwant = so.k.unwrap_or_else(|| self.model.choose(so.kmax)).min(room.saturating_sub(1));
        let td = Instant::now();
        let mut pl = Plan::default();
        // a copy run (the text repeats an earlier part), looked up before drafting: when the MTP layer's first draft agrees with its
        // first token, the chain stops there (a copy costs no MTP rows) and the run is fed instead
        let mut cml = 0usize;
        let cprop: Option<Vec<u32>> = if so.copy > 0 {
            let (c, ml) = self.cp.propose(seq, so.copy.min(KMAX).min(room.saturating_sub(1)));
            cml = ml;
            let need = if so.copy2 { 3 } else { so.copy_match };
            (c.len() >= 2 && ml >= need).then_some(c)
        } else {
            None
        };
        let c0 = cprop.as_ref().map(|c| c[0]);
        // the chain stops at a first draft that agrees with the copy run (no MTP rows past it): always, or (copy2) for a run of 8+
        // matched tokens only, so a short-match run competes with the whole chain
        let stop_agree = !so.copy2 || copy_class(cml) >= 1;
        // the MTP chain; every 4th pass one deeper than fed (the estimate of the next depth; a chain row costs about 3 ms)
        let mut cum: Vec<f64> = Vec::new();
        let mut started = false;
        let mut ferr: Option<anyhow::Error> = None;
        if e.mtp.is_some() && so.conf_policy {
            // as deep as the chance that every draft so far is accepted stays above stop_cum
            let kd = so.kmax_conf.min(KMAX).min(room.saturating_sub(1)).max(1);
            // stop rule: the chance that every draft so far is accepted stays above stop_cum, AND one or two more drafts could still
            // raise the pass's expected tokens per millisecond (each draft row costs its drafting time and the pass time of one more
            // row; measured pass times by rows decide, so a cheap third row and a dear fifth one are judged on their own)
            let (model, stop) = (&self.model, so.stop_cum as f64);
            let mut c = 1.0f64;
            let mut e_sum = 1.0f64;
            let t_dr = model.t_row_draft;
            let fill = so.fill && e.graphs && e.lanes == 1 && room >= 2 && so.k.is_none_or(|k| k >= 1);
            let (lane, tok_p, fmin) = (e.lane, seq[p], so.fill_min as f64);
            let (started, ferr) = (&mut started, &mut ferr);
            let mut more = |e: &mut Engine, d: usize, conf: f32, tok: u32| -> bool {
                if d == 0 && fill && (so.k.is_some() || model.p_hit(0, conf) >= fmin) {
                    match e.step_rows_prefix(&[Row { lane, tok: tok_p, pos: p }, Row { lane, tok, pos: p + 1 }]) {
                        Ok(()) => {
                            e.mtp_alt = true;
                            *started = true;
                        }
                        Err(x) => {
                            *ferr = Some(x);
                            return false;
                        }
                    }
                }
                c *= model.p_hit(d, conf);
                cum.push(c);
                e_sum += c;
                if d == 0 && c0 == Some(tok) && stop_agree {
                    return false;
                }
                if c < stop {
                    return false;
                }
                if !so.cost {
                    return true;
                }
                let n = cum.len();
                let spent = 1e3 * td.elapsed().as_secs_f64();
                let best = (0..=n).map(|k| (1.0 + cum[..k].iter().sum::<f64>()) / (model.t_rows[k + 1] + spent)).fold(0.0, f64::max);
                let p_opt = (0..8).map(|b| model.p_hit(d + 1, CB[b] - 1e-3)).fold(0.0, f64::max);
                let look = |m: usize| -> f64 {
                    if n + m > KMAX { return 0.0; }
                    let mut e = e_sum;
                    let mut cc = c;
                    for _ in 0..m {
                        cc *= p_opt;
                        e += cc;
                    }
                    e / (model.t_rows[n + m + 1] + spent + m as f64 * t_dr)
                };
                look(1).max(look(2)) > best
            };
            let r = e.mtp_draft_while(seq, 0, p, kd, true, &mut more);
            e.mtp_alt = false;
            if let Some(x) = ferr.take() {
                e.drop_prefix();
                return Err(x);
            }
            let (d, cf) = match r {
                Ok(v) => v,
                Err(x) => {
                    e.drop_prefix();
                    return Err(x);
                }
            };
            // the last draft's own chance (the callback runs before each next draft, not after the last one)
            while cum.len() < d.len() {
                let i = cum.len();
                let prev = cum.last().copied().unwrap_or(1.0);
                cum.push(prev * self.model.p_hit(i, cf[i]));
            }
            pl.drafts = d;
            pl.confs = cf;
        } else if e.mtp.is_some() {
            // the probe one deeper than fed (every 4th pass) feeds the adaptive choice only: none with a fixed k under noprobe
            let probe = self.st.passes % 4 == 0 && !(so.noprobe && so.k.is_some());
            let kd = if probe { kwant + 1 } else { kwant.max(1) }.min(KMAX);
            let fill = so.fill && e.graphs && e.lanes == 1 && room >= 2 && kwant >= 1 && kd >= 2;
            // GLM_PRELAUNCH: the pass of kwant + 1 rows at p .. (its split as in pass()) launched once the first draft is known
            let prel = so.prelaunch && !fill && so.copy == 0 && so.conf_min == 0.0 && so.k.is_some() && kwant >= 1 && kd >= 2 && e.graphs
                && e.lanes == 1 && room >= kwant + 1;
            let pr_split = self.so.split.map_or((kwant + 1).div_ceil(2), |f| f(kwant + 1)).clamp(1, kwant + 1);
            let mut launched = false;
            let (lane, tok_p) = (e.lane, seq[p]);
            let (st2, fe2, la2) = (&mut started, &mut ferr, &mut launched);
            let mut more = |e: &mut Engine, d: usize, _conf: f32, tok: u32| -> bool {
                if d == 0 && prel {
                    let rows: Vec<Row> = (0..=kwant).map(|i| Row { lane, tok: if i == 0 { tok_p } else { tok }, pos: p + i }).collect();
                    match e.step_rows_prelaunch(&rows, pr_split) {
                        Ok(()) => {
                            e.mtp_alt = true;
                            *la2 = true;
                        }
                        Err(x) => {
                            *fe2 = Some(x);
                            return false;
                        }
                    }
                }
                if d == 0 && fill {
                    match e.step_rows_prefix(&[Row { lane, tok: tok_p, pos: p }, Row { lane, tok, pos: p + 1 }]) {
                        Ok(()) => {
                            e.mtp_alt = true;
                            *st2 = true;
                        }
                        Err(x) => {
                            *fe2 = Some(x);
                            return false;
                        }
                    }
                }
                !(d == 0 && c0 == Some(tok) && stop_agree)
            };
            let r = e.mtp_draft_while(seq, 0, p, kd, true, &mut more);
            e.mtp_alt = false;
            if let Some(x) = ferr.take() {
                e.drop_prefix();
                let _ = e.drop_prelaunch();
                return Err(x);
            }
            let (d, c) = match r {
                Ok(v) => v,
                Err(x) => {
                    e.drop_prefix();
                    let _ = e.drop_prelaunch();
                    return Err(x);
                }
            };
            pl.drafts = d;
            pl.confs = c;
            if launched {
                // the launched shape feeds exactly kwant drafts: a chain that stopped short gets placeholders (the last draft again)
                while pl.drafts.len() < kwant {
                    let t = pl.drafts.last().copied().unwrap_or(tok_p);
                    pl.drafts.push(t);
                    pl.confs.push(0.0);
                }
                pl.prel = true;
            }
        }
        if !pl.drafts.is_empty() {
            self.pend.push((p, pl.drafts.clone(), pl.confs.clone()));
        }
        if self.trace.is_some() {
            pl.mtp_drafts = pl.drafts.clone();
            pl.top2 = crate::mtp::TOP2.lock().map(|t| t.clone()).unwrap_or_default();
        }
        // a copy run instead, when the text repeats an earlier part (and the MTP layer agrees on its first token)
        let mut ck2 = 0usize;
        if let Some(c) = cprop {
            let agree = e.mtp.is_none() || pl.drafts.first() == c.first();
            // copy2: the copy run only when it has more expected tokens per ms than the chain (class acceptance by depth)
            let take = agree && (!so.copy2 || {
                let cls = copy_class(cml);
                let spent = 1e3 * td.elapsed().as_secs_f64();
                let n = c.len().min(room.saturating_sub(1));
                let mut cc = 1.0;
                // the run's first token is the chain's first draft (they agree): its chance is at least the chain's for it
                let c1 = cum.first().copied().unwrap_or(0.0);
                let cumc: Vec<f64> = (0..n).map(|d| { cc *= if d == 0 { self.model.cacc2[cls][0].max(c1) } else { self.model.cacc2[cls][d] }; cc }).collect();
                let (kc, vc) = self.model.best_cum(&cumc, spent);
                let vm = if so.conf_policy && so.k.is_none() {
                    self.model.best_cum(&cum[..cum.len().min(room.saturating_sub(1))], spent).1
                } else {
                    let k = kwant.min(pl.drafts.len());
                    let mut pr = 1.0;
                    let mut ex = 1.0;
                    for d in 0..k { pr *= self.model.acc[d]; ex += pr; }
                    ex / (self.model.t_rows[k + 1] + spent)
                };
                ck2 = kc.max(1);
                vc >= vm
            });
            if take {
                pl.drafts = c;
                pl.confs.clear();
                pl.copy = true;
                pl.ml = cml;
                pl.cclass = copy_class(cml);
            } else if !agree {
                if let (Some(&m0), Some(&c0)) = (pl.drafts.first(), c.first()) {
                    // the MTP layer vetoed the run: counted afterwards (which first token was right), behaviour unchanged
                    self.vpend.push((p, c0, m0));
                }
            }
        }
        pl.k = if pl.copy {
            // copy rows by their measured acceptance per depth and the pass time by rows
            let n = pl.drafts.len().min(room.saturating_sub(1));
            let mut cc = 1.0;
            let cumc: Vec<f64> = (0..n).map(|d| { cc *= self.model.cacc[d]; cc }).collect();
            let spent = 1e3 * td.elapsed().as_secs_f64();
            if so.copy2 { ck2.min(n) } else { self.model.choose_cum(&cumc, spent).max(1).min(n) }
        } else if so.conf_policy && so.k.is_none() {
            let spent = 1e3 * td.elapsed().as_secs_f64();
            self.model.choose_cum(&cum[..cum.len().min(room.saturating_sub(1))], spent)
        } else {
            kwant.min(pl.drafts.len())
        };
        if !pl.copy && so.k.is_none() {
            pl.k = pl.k.max(so.kmin.min(pl.drafts.len()).min(room.saturating_sub(1)));
        }
        // a started pass holds [pending token, first draft] (a copy run starts with the same token): it feeds at least that one
        if started {
            pl.k = pl.k.max(1).min(pl.drafts.len());
            pl.pfx = true;
            self.st.filled += 1;
        }
        if !pl.copy && so.conf_min > 0.0 {
            if let Some(i) = pl.confs.iter().take(pl.k).position(|&c| c < so.conf_min) {
                pl.k = i;
            }
        }
        if pl.prel {
            pl.k = kwant;
        }
        pl.t_draft = td.elapsed().as_secs_f64();
        Ok(pl)
    }
    /// The pass: the pending token `tok` at p and the plan's k drafts after it (one row: a decode step).
    pub fn pass(&mut self, e: &mut Engine, tok: u32, p: usize, pl: &Plan) -> Result<()> {
        let tp = Instant::now();
        if pl.k == 0 {
            e.decode(tok, p)?;
        } else {
            let mut rows = vec![Row { lane: e.lane, tok, pos: p }];
            for i in 0..pl.k {
                rows.push(Row { lane: e.lane, tok: pl.drafts[i], pos: p + 1 + i });
            }
            let r = rows.len();
            let split = if pl.pfx { 2 } else { self.so.split.map_or(r.div_ceil(2), |f| f(r)).clamp(1, r) };
            let g = e.graphs;
            // GLM_MTP_EARLYCU: the next plan's catch-up rows of these drafts beside the end of this pass (graph passes only)
            if self.so.early > 0 && g && e.lanes == 1 && e.mtp_live() {
                let guess = if self.so.early >= 2 && !pl.copy { pl.drafts.get(pl.k).copied() } else { None };
                e.mtp_early_ask(crate::mtp::EarlyReq { p0: p, toks: pl.drafts[..pl.k].to_vec(), guess });
            }
            e.step_rows(&rows, split, g)?;
        }
        let t = tp.elapsed().as_secs_f64();
        let st = &mut self.st;
        st.t_pass += t;
        st.t_by_rows[pl.k + 1] += t;
        st.n_by_rows[pl.k + 1] += 1;
        let a = 0.2;
        self.model.t_rows[pl.k + 1] = (1.0 - a) * self.model.t_rows[pl.k + 1] + a * 1e3 * t;
        Ok(())
    }
    /// Row i's logits after the pass.
    pub fn logits<'a>(&self, e: &'a Engine, pl: &Plan, i: usize) -> &'a [f32] {
        if pl.k == 0 { e.last_logits() } else { e.row_logits(i) }
    }
    /// After the picks: `acc` drafts were accepted; `seq` holds every token picked so far (positions 0 .. on).
    pub fn done(&mut self, seq: &[u32], _p: usize, pl: &Plan, acc: usize) {
        let st = &mut self.st;
        st.passes += 1;
        st.rows += (pl.k + 1) as u64;
        st.fed += pl.k as u64;
        st.accepted += acc.min(pl.k) as u64;
        st.by_k[pl.k] += 1;
        st.t_draft += pl.t_draft;
        if pl.copy {
            st.copy_passes += 1;
            st.copy_fed += pl.k as u64;
            st.copy_acc += acc.min(pl.k) as u64;
            for d in 0..pl.k.min(acc + 1) {
                let hit = (d < acc) as u8 as f64;
                self.model.cacc[d] = 0.9 * self.model.cacc[d] + 0.1 * hit;
                if self.so.copy2 {
                    let c = &mut self.model.cacc2[pl.cclass.min(COPY_CLASSES - 1)][d];
                    *c = 0.95 * *c + 0.05 * hit;
                }
            }
        } else {
            let kd = pl.drafts.len().max(1).min(KMAX);
            self.model.t_draft[kd] = 0.8 * self.model.t_draft[kd] + 0.2 * 1e3 * pl.t_draft;
        }
        let model = &mut self.model;
        self.pend.retain(|(q, d, cs)| {
            let mut ok = true;
            for (j, &x) in d.iter().enumerate() {
                let at = q + 1 + j;
                if at >= seq.len() {
                    return true;
                }
                if !ok {
                    break;
                }
                st.made[j] += 1;
                let hit = seq[at] == x;
                if hit {
                    st.hit[j] += 1;
                }
                let cj = cs.get(j).copied().unwrap_or(0.0);
                if j == 0 {
                    if hit { st.conf_hit.0 += cj as f64; st.conf_hit.1 += 1 } else { st.conf_miss.0 += cj as f64; st.conf_miss.1 += 1 }
                }
                let b = bucket(cj);
                st.cmade[j][b] += 1;
                st.chit[j][b] += hit as u64;
                // the calibration forgets slowly (a moving window of a few hundred drafts a bucket)
                let f = 0.995;
                model.cal_n[j][b] = f * model.cal_n[j][b] + 1.0;
                model.cal_h[j][b] = f * model.cal_h[j][b] + hit as u8 as f64;
                model.acc[j] = 0.95 * model.acc[j] + 0.05 * hit as u8 as f64;
                ok = hit;
            }
            false
        });
        self.vpend.retain(|&(q, c0, m0)| {
            if q + 1 >= seq.len() {
                return true;
            }
            st.copy_veto += 1;
            st.copy_veto_copy += (seq[q + 1] == c0) as u64;
            st.copy_veto_mtp += (seq[q + 1] == m0) as u64;
            false
        });
        // trace line: p, source (m = MTP chain, c = copy run), copy class, match length, k fed, accepted, drafts made, then
        // "|" the drafts' confidences, "|" the drafts, "|" the tokens this pass produced (positions p + 1 ..= p + 1 + accepted),
        // "|" the MTP chain's drafts, "|" their second-best tokens (u32::MAX: none)
        if let Some(t) = self.trace.as_mut() {
            use std::io::Write;
            let a = (_p + 1).min(seq.len());
            let b = (_p + 2 + acc.min(pl.k)).min(seq.len());
            let j = |v: &mut dyn Iterator<Item = String>| v.collect::<Vec<_>>().join(" ");
            let _ = writeln!(t, "{} {} {} {} {} {} {} | {} | {} | {} | {} | {}", _p, if pl.copy { 'c' } else { 'm' }, pl.cclass, pl.ml, pl.k,
                acc.min(pl.k), pl.drafts.len(), j(&mut pl.confs.iter().map(|c| format!("{c:.3}"))), j(&mut pl.drafts.iter().map(|x| x.to_string())),
                j(&mut seq[a..b].iter().map(|x| x.to_string())), j(&mut pl.mtp_drafts.iter().map(|x| x.to_string())),
                j(&mut pl.top2.iter().map(|x| x.to_string())));
            self.ntrace += 1;
            if self.ntrace % 64 == 0 {
                let _ = t.flush();
            }
        }
    }
}

/// Result of a run: the tokens, the FNV of every token's logits row, the statistics.
pub struct SpecOut {
    pub toks: Vec<u32>,
    pub fnv: Vec<u64>,
    pub stats: SpecStats,
    pub pipe: crate::pipe::PipeStats,
    pub mtp: crate::mtp::MtpStats,
}

impl Engine {
    /// Plain decode (one-row steps) of `n` tokens after `prompt`: the reference of [`Engine::spec_run`].
    pub fn plain_run(&mut self, prompt: &[u32], n: usize, pk: &mut dyn Picker) -> Result<SpecOut> {
        self.feed(prompt, 0, Path::Auto)?;
        let t0 = Instant::now();
        let mut toks = Vec::new();
        let mut fv = Vec::new();
        let mut pos = prompt.len();
        let mut st = SpecStats::default();
        st.ep.0 = epoch();
        self.reset_dstats();
        loop {
            let l = self.last_logits();
            fv.push(fnv(l));
            let t = pk.pick(l);
            toks.push(t);
            if toks.len() >= n || pos + 1 >= self.ctx {
                break;
            }
            let tp = Instant::now();
            self.decode(t, pos)?;
            st.t_pass += tp.elapsed().as_secs_f64();
            st.passes += 1;
            st.rows += 1;
            pos += 1;
        }
        st.tokens = toks.len() as u64;
        st.t_total = t0.elapsed().as_secs_f64();
        st.ep.1 = epoch();
        Ok(SpecOut { toks, fnv: fv, stats: st, pipe: Default::default(), mtp: self.mtp.as_ref().map(|m| m.stats).unwrap_or_default() })
    }

    /// Drafted decode of `n` tokens after `prompt` (see the module text). `model`: the adaptive choice's state (kept by the caller
    /// across runs).
    pub fn spec_run(&mut self, prompt: &[u32], n: usize, so: &SpecOpts, pk: &mut dyn Picker, model: &mut Model) -> Result<SpecOut> {
        let mut dr = Drafter::new(so.clone(), model.clone());
        dr.check(self)?;
        self.feed(prompt, 0, Path::Auto)?;
        let t0 = Instant::now();
        let mut seq: Vec<u32> = prompt.to_vec();
        let mut toks = Vec::new();
        let mut fv = Vec::new();
        let m0 = self.mtp.as_ref().map(|m| m.stats).unwrap_or_default();
        self.reset_pstats();
        self.reset_dstats();
        let ep0 = epoch();
        // the first token from the prompt's logits
        {
            let l = self.last_logits();
            fv.push(fnv(l));
            let t = pk.pick(l);
            toks.push(t);
            seq.push(t);
        }
        let mut p = prompt.len();
        while toks.len() < n && p + 1 < self.ctx {
            let room = (n - toks.len()).min(self.ctx - p - 1).min(KMAX + 1);
            let plan = dr.plan(self, &seq, p, room)?;
            dr.pass(self, seq[p], p, &plan)?;
            // picks, row after row
            let tk = Instant::now();
            let mut i = 0;
            loop {
                let l = dr.logits(self, &plan, i);
                fv.push(fnv(l));
                let t = pk.pick(l);
                toks.push(t);
                seq.push(t);
                if toks.len() >= n {
                    break;
                }
                if i < plan.k && t == plan.drafts[i] {
                    i += 1;
                    continue;
                }
                break;
            }
            dr.st.t_pick += tk.elapsed().as_secs_f64();
            dr.done(&seq, p, &plan, i);
            p += i + 1;
        }
        let mut st = dr.st.clone();
        st.tokens = toks.len() as u64;
        st.t_total = t0.elapsed().as_secs_f64();
        st.ep = (ep0, epoch());
        *model = dr.model.clone();
        let mut ms = self.mtp.as_ref().map(|m| m.stats).unwrap_or_default();
        ms.steps -= m0.steps; ms.rows -= m0.rows; ms.chain_rows -= m0.chain_rows; ms.heads -= m0.heads; ms.t -= m0.t; ms.t_cpu -= m0.t_cpu;
        ms.pf_rows -= m0.pf_rows; ms.t_pf -= m0.t_pf; ms.skipped -= m0.skipped;
        ms.t_enq -= m0.t_enq; ms.t_lane -= m0.t_lane; ms.t_end -= m0.t_end;
        ms.early -= m0.early; ms.early_guess -= m0.early_guess; ms.early_hit -= m0.early_hit; ms.early_kept -= m0.early_kept; ms.t_early -= m0.t_early;
        Ok(SpecOut { toks, fnv: fv, stats: st, pipe: self.pstats, mtp: ms })
    }

    /// Teacher-forced acceptance of the MTP layer over `toks` from position 0: the main rows in steps of 8 (their first largest
    /// logits = what greedy decode would pick), the MTP rows with their heads. Depth 1: the MTP row of j against the main pick of
    /// row j + 1 (and against the text's token at j + 2). Returns (rows compared, agree with the main pick, agree with the text).
    pub fn mtp_eval(&mut self, toks: &[u32]) -> Result<(u64, u64, u64)> {
        if self.mtp.is_none() {
            bail!("no MTP layer");
        }
        let n = toks.len().min(self.ctx);
        let v = self.cfg.vocab;
        let mut main_top = vec![0u32; n];
        let mut mtp_top = vec![u32::MAX; n];
        if let Some(m) = self.mtp.as_mut() {
            m.next = 0;
        }
        let mut p = 0;
        while p < n {
            let m = crate::RMAX.min(n - p);
            self.step_opt(&toks[p..p + m], p, false, true, None)?;
            for r in 0..m {
                main_top[p + r] = argmax(&self.logits.as_slice()[r * v..(r + 1) * v]);
            }
            // the MTP rows whose next token is known: up to p + m - 2
            let a = p.saturating_sub(1);
            let b = (p + m).min(n) - 1;
            if b > a {
                let mut got: Vec<(usize, u32)> = Vec::new();
                self.mtp_rows_logits(toks, a, b, &mut |j, l| {
                    got.push((j, argmax(l)));
                    Ok(())
                })?;
                for (j, t) in got {
                    mtp_top[j] = t;
                }
            }
            p += m;
        }
        let (mut c, mut am, mut at) = (0u64, 0u64, 0u64);
        for j in 0..n.saturating_sub(2) {
            if mtp_top[j] == u32::MAX {
                continue;
            }
            c += 1;
            am += (mtp_top[j] == main_top[j + 1]) as u64;
            at += (mtp_top[j] == toks[j + 2]) as u64;
        }
        Ok((c, am, at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotone_fit() {
        let n = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0];
        let h = [0.0, 9.0, 4.0, 4.0, 10.0, 10.0, 4.0, 9.0];
        let r = monotone(&n, &h);
        for b in 1..8 {
            assert!(r[b] >= r[b - 1] - 1e-12, "{r:?}");
        }
        // the weighted mean is kept
        let m0: f64 = h.iter().sum::<f64>() / 80.0;
        let m1: f64 = r.iter().sum::<f64>() / 8.0;
        assert!((m0 - m1).abs() < 1e-9);
        // already monotone: unchanged
        let h2 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let r2 = monotone(&n, &h2);
        for b in 0..8 {
            assert!((r2[b] - h2[b] / 10.0).abs() < 1e-12);
        }
    }

    #[test]
    fn cal_off_is_the_old_rule() {
        let mut m = Model::default();
        m.cal_n[1][3] = 5.0;
        m.cal_h[1][3] = 4.0;
        assert_eq!(m.p_hit(1, 0.75), (4.0 + 4.0 * 0.75) / (5.0 + 4.0));
        m.cal = true;
        // no drafts yet at depth 0: the measured prior itself
        for (b, &e) in CB.iter().enumerate() {
            assert!((m.p_hit(0, e - 1e-3) - CAL_PRIOR[0][b]).abs() < 1e-12);
        }
        // a lucky low bucket does not rise above the buckets over it
        m.cal_n[0][1] = 20.0;
        m.cal_h[0][1] = 20.0;
        let p = m.p_cal(0);
        for b in 1..8 {
            assert!(p[b] >= p[b - 1] - 1e-12, "{p:?}");
        }
        // deeper depths take d3's row of the prior
        assert!((m.p_cal(6)[7] - CAL_PRIOR[2][7]).abs() < 1e-12);
    }

    #[test]
    fn copy_classes_and_choice() {
        assert_eq!([copy_class(3), copy_class(7), copy_class(8), copy_class(15), copy_class(16), copy_class(31), copy_class(32), copy_class(64)],
            [0, 0, 1, 1, 2, 2, 3, 3]);
        let pr = copy_prior();
        for c in 0..COPY_CLASSES {
            assert_eq!(pr[c][KMAX], COPY_PRIOR[c][6]);
            assert_eq!(pr[c][0], COPY_PRIOR[c][0]);
        }
        let m = Model::default();
        for cum in [vec![], vec![0.9], vec![0.9, 0.8, 0.7], vec![0.3, 0.1], vec![0.99; 7]] {
            let (k, v) = m.best_cum(&cum, 4.0);
            assert_eq!(k, m.choose_cum(&cum, 4.0));
            let e = 1.0 + cum[..k].iter().sum::<f64>();
            assert!((v - e / (m.t_rows[k + 1] + 4.0)).abs() < 1e-12);
        }
        // a long-match run is fed deeper than a short-match one
        let run = |c: usize| { let mut cc = 1.0; (0..7).map(|d| { cc *= pr[c][d]; cc }).collect::<Vec<f64>>() };
        assert!(m.best_cum(&run(3), 2.0).0 >= m.best_cum(&run(0), 2.0).0);
    }
}
