//! The drafting policy of one lane (host logic only, no device state): how many drafts a verify pass takes, and when the lane
//! decodes plainly instead. Started as a port of Mini's (crates/fe-ink spec.rs); tightened so that drafting never costs more
//! than a few percent against plain decode on text it cannot predict:
//! - per-depth acceptance q_i (the chance draft i is accepted when drafts 1..i-1 were): decayed counts with a weak prior;
//! - a pass of d drafts costs a + b d ms (draft + verify, decayed least squares over measured passes, seeded by the caller)
//!   and yields E(d) = 1 + sum_j prod_{i<=j} q_i tokens; the lane drafts the d with the most tokens a ms, and only while that
//!   beats plain decode (1 / plain_ms) by the margin: else it decodes plainly without probing;
//! - exploration (the first passes spread d so the slope is identified) stops after 3 passes when they accept under half of
//!   their drafts, and those 3 draft at most 2 once the passes so far accept under half (short prose pays little for them);
//! - plainly decoded stretches back off exponentially (32 .. 512 tokens) while trials fail; a trial drafts at most 2 a pass
//!   until one of its passes accepts every draft, and is judged on its measured tokens a ms against plain decode; a trial that
//!   accepted a whole pass and runs faster than plain after TRIAL_MIN passes ends the back-off (short answers, prose then code).
//! - copy drafts (fe-copy proposals: what followed the latest longest earlier match of the stream's last tokens) are verified
//!   as a chain without running the draft head: their own per-depth acceptance by match length, and the verify cost alone
//!   (a fit over the measured verify times of every pass, head or copy); a copy pass runs when its tokens a ms beat both
//!   plain decode and the head's best pass (`copy_choice`), inside plain stretches too, and leaves the head's state alone.
//! Greedy acceptance compares drafts with the target's own picks on rows of the decode family, so every choice here changes
//! speed only, never the output. At two ranks rank 0 decides (`agreed`; in the server rank 1 only follows the calls).

/// Drafting must beat plain decode by this factor (tokens a ms) to run.
const SUSPEND_MARGIN: f64 = 1.0;
/// Passes between plain-decode calibrations at long contexts, and the context from which they run.
const CALIB_EVERY: usize = 128;
const CALIB_MIN_CTX: usize = 16384;
/// Exploration: the d schedule of the first passes, cut after EXPLORE_CHECK passes accepting under EXPLORE_MIN of their drafts.
const EXPLORE: [usize; 8] = [2, 6, 4, 1, 7, 3, 5, 2];
const EXPLORE_CHECK: usize = 3;
const EXPLORE_MIN: f64 = 0.5;
/// A trial after a plain stretch: judged from TRIAL_MIN passes on (2 drafts at most until a pass accepts all), steady after
/// STEADY_MIN passes, or after TRIAL_MIN once a pass accepted all its drafts.
const TRIAL_MIN: usize = 2;
const STEADY_MIN: usize = 12;
/// Plain stretches: SUSP_FIRST tokens, doubling to SUSP_MAX while trials fail.
const SUSP_FIRST: usize = 32;
const SUSP_MAX: usize = 512;
/// Copy drafts: match-length buckets (5..12, 12..24, 24..) and the per-depth acceptance prior of each (accepted, reached).
const COPY_BUCKETS: [usize; 2] = [12, 24];
const COPY_PRIOR: [(f64, f64); 3] = [(1.2, 2.0), (1.6, 2.0), (1.8, 2.0)];
/// While the stream decodes without copying, the copy counts drift back toward the prior (x COPY_AGE_DECAY every
/// COPY_AGE tokens), so misses on prose do not shut copying off for a later rewrite in the same answer.
const COPY_AGE: usize = 32;
const COPY_AGE_DECAY: f64 = 0.95;
/// A first guess of a verify pass of 1 + m rows without the draft head (decode-path verify, pick, commit): a + b m ms
/// (WP5's TP2 log of 2026-12-01: verify 33 + 6.6 m, commit 1.3, pick ~0.5).
pub const VERIFY_SEED: (f64, f64) = (35.0, 6.6);
/// Decay of the per-depth acceptance counts, and their prior (accepted, reached).
const Q_DECAY: f64 = 0.95;
const Q_PRIOR: (f64, f64) = (0.5, 1.0);

/// What the lane does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// a stretch of up to `n` plain decode rows (drafting suspended, or calibration tokens): the caller runs them without
    /// asking again (at two ranks one broadcast covers the stretch), calling `after_plain` for each
    Plain { n: usize },
    /// a verify pass of the anchor and `d` drafts; `explore`: a pass that tries this d on purpose (not counted in the rate)
    Spec { d: usize, explore: bool },
}

impl Plan {
    /// The plan as one u32 for the rank exchange: d | explore << 8 for a verify pass, n << 16 for a plain stretch (d = 0).
    pub fn code(self) -> u32 {
        match self {
            Plan::Plain { n } => (n.clamp(1, 0xffff) as u32) << 16,
            Plan::Spec { d, explore } => d as u32 | (explore as u32) << 8,
        }
    }

    pub fn from_code(c: u32) -> Plan {
        if c & 0xff == 0 {
            Plan::Plain { n: (c >> 16).max(1) as usize }
        } else {
            Plan::Spec { d: (c & 0xff) as usize, explore: (c >> 8) & 1 != 0 }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub passes: usize,
    pub accepted: usize,
    pub drafted: usize,
    pub rows: usize,
    pub tokens: usize,
    pub plain_tokens: usize,
    pub suspensions: usize,
    pub hist: Vec<usize>,
}

/// The match-length bucket of a copy proposal.
fn copy_bucket(match_len: usize) -> usize {
    COPY_BUCKETS.iter().filter(|&&b| match_len >= b).count()
}

/// Least-squares sums seeded with two virtual passes (weight 2 in all) on the line a + b d at d = 1 and d = `nd`.
fn seed_reg((a, b): (f64, f64), nd: usize) -> [f64; 5] {
    let (d1, d2) = (1.0, nd.max(2) as f64);
    let (m1, m2) = (a + b * d1, a + b * d2);
    [2.0, d1 + d2, m1 + m2, d1 * d1 + d2 * d2, d1 * m1 + d2 * m2]
}

/// (a, b) of the line through decayed least-squares sums (w, sum x, sum y, sum x^2, sum x y), b clamped to 0.5 .. 20.
fn fit(reg: &[f64; 5]) -> (f64, f64) {
    let [w, wd, wy, wdd, wdy] = *reg;
    let det = w * wdd - wd * wd;
    let b = if det > 1e-6 { (w * wdy - wd * wy) / det } else { 4.0 };
    let b = b.clamp(0.5, 20.0);
    ((wy - b * wd) / w, b)
}

#[derive(Clone, Debug)]
pub struct Policy {
    ndraft: usize,
    /// decayed (accepted, reached) counts per depth
    qa: Vec<f64>,
    qn: Vec<f64>,
    /// decayed sums for the cost fit: w, sum d, sum ms, sum d^2, sum d ms
    reg: [f64; 5],
    passes_run: usize,
    explore_done: bool,
    acc_tok: f64,
    acc_ms: f64,
    acc_n: usize,
    pub plain_ms: f64,
    plain_known: bool,
    calib: bool,
    calib_pending: bool,
    since_calib: usize,
    susp_left: usize,
    susp_k: usize,
    /// passes of the running trial (0: no trial)
    trial: usize,
    /// a pass of the running trial accepted all its drafts: the 2-draft cap is off and the trial may end early
    trial_hot: bool,
    /// INKS_DRAFT_FIXED=n: always n drafts, never suspended (tests)
    pub fixed: Option<usize>,
    /// suspension allowed (INKS_DRAFT_SUSPEND=0: never)
    pub suspend: bool,
    pub stats: Stats,
    /// copy drafts: decayed (accepted, reached) counts per match-length bucket and depth
    cqa: [Vec<f64>; 3],
    cqn: [Vec<f64>; 3],
    /// decayed sums of the verify cost fit (draft excluded): w, sum m, sum ms, sum m^2, sum m ms
    vreg: [f64; 5],
    /// tokens decoded (plain or head) since the copy counts last aged
    copy_aged: usize,
    pub copy: CopyStats,
}

/// Copy passes of a request.
#[derive(Clone, Debug, Default)]
pub struct CopyStats {
    pub passes: usize,
    pub proposed: usize,
    pub accepted: usize,
}

impl Policy {
    /// `ndraft` = block size - 1; `plain_ms` a first guess of the plain decode time; `cost` = (a, b) a first guess of the pass
    /// cost a + b d ms (draft + verify of 1 + d rows).
    pub fn new(ndraft: usize, plain_ms: f64, cost: (f64, f64)) -> Policy {
        let fixed = std::env::var("INKS_DRAFT_FIXED").ok().and_then(|v| v.trim().parse().ok()).filter(|&n: &usize| n >= 1).map(|n| n.min(ndraft));
        let suspend = fixed.is_none() && !std::env::var("INKS_DRAFT_SUSPEND").is_ok_and(|v| v == "0");
        // seed the fit with two virtual passes on the guessed line (weight 2 in all), d = 1 and d = ndraft
        let (a, b) = cost;
        let (d1, d2) = (1.0, ndraft as f64);
        let (m1, m2) = (a + b * d1, a + b * d2);
        Policy {
            ndraft,
            qa: vec![0.0; ndraft],
            qn: vec![0.0; ndraft],
            reg: [2.0, d1 + d2, m1 + m2, d1 * d1 + d2 * d2, d1 * m1 + d2 * m2],
            passes_run: 0,
            explore_done: false,
            acc_tok: 0.0,
            acc_ms: 0.0,
            acc_n: 0,
            plain_ms,
            plain_known: false,
            calib: false,
            calib_pending: true,
            since_calib: 0,
            susp_left: 0,
            susp_k: SUSP_FIRST,
            trial: 0,
            trial_hot: false,
            fixed,
            suspend,
            stats: Stats { hist: vec![0; ndraft + 1], ..Default::default() },
            cqa: std::array::from_fn(|_| vec![0.0; ndraft]),
            cqn: std::array::from_fn(|_| vec![0.0; ndraft]),
            vreg: seed_reg(VERIFY_SEED, ndraft),
            copy_aged: 0,
            copy: CopyStats::default(),
        }
    }

    /// (a, b) of the pass cost model a + b d (ms).
    pub fn cost_model(&self) -> (f64, f64) {
        let [w, wd, wy, wdd, wdy] = self.reg;
        let det = w * wdd - wd * wd;
        let b = if det > 1e-6 { (w * wdy - wd * wy) / det } else { 4.0 };
        let b = b.clamp(0.5, 20.0);
        ((wy - b * wd) / w, b)
    }

    /// The acceptance estimate of depth i (1-based).
    pub fn q(&self, i: usize) -> f64 {
        (self.qa[i - 1] + Q_PRIOR.0) / (self.qn[i - 1] + Q_PRIOR.1)
    }

    /// The best d up to `cap` and its tokens a ms.
    pub fn best(&self, cap: usize) -> (usize, f64) {
        let (ca, cb) = self.cost_model();
        let (mut best, mut cum, mut pj) = ((1usize, 0.0f64), 1.0, 1.0);
        for d in 1..=cap {
            pj *= self.q(d);
            cum += pj;
            let v = cum / (ca + cb * d as f64);
            if v > best.1 {
                best = (d, v);
            }
        }
        best
    }

    fn exploring(&self) -> bool {
        !self.explore_done && self.stats.passes < EXPLORE.len()
    }

    fn start_plain_stretch(&mut self) {
        self.susp_left = self.susp_k;
        self.susp_k = (self.susp_k * 2).min(SUSP_MAX);
        self.trial = 0;
        self.trial_hot = false;
        self.stats.suspensions += 1;
    }

    /// The next step of the lane at context length `ctx` (positions processed).
    pub fn next(&mut self, ctx: usize) -> Plan {
        if let Some(f) = self.fixed {
            return Plan::Spec { d: f, explore: false };
        }
        if self.susp_left > 0 {
            return Plan::Plain { n: self.susp_left };
        }
        let in_trial = self.trial > 0 && self.trial <= TRIAL_MIN;
        let capped = in_trial && !self.trial_hot;
        if self.exploring() {
            let st = &self.stats;
            // the check passes after one that accepted under half of its drafts: 2 at most (prose pays little for them)
            let low = st.passes > 0 && st.passes < EXPLORE_CHECK && (st.accepted as f64) < EXPLORE_MIN * st.drafted as f64;
            let cap = if capped || low { 2.min(self.ndraft) } else { self.ndraft };
            return Plan::Spec { d: EXPLORE[st.passes].min(cap), explore: true };
        }
        // plain decode time: 3 tokens once exploration is over, then re-measured at long contexts
        if self.suspend && !in_trial && (!self.plain_known || ctx >= CALIB_MIN_CTX && (self.calib_pending || self.since_calib >= CALIB_EVERY)) {
            self.calib = true;
            self.susp_left = if !self.plain_known || self.calib_pending { 3 } else { 2 };
            if self.plain_known {
                self.calib_pending = false;
                self.since_calib = 0;
            }
            return Plan::Plain { n: self.susp_left };
        }
        let cap = if capped { 2.min(self.ndraft) } else { self.ndraft };
        let (d, v) = self.best(cap);
        // the model says no d pays: decode plainly (no probing pass), outside a trial's first passes
        if self.suspend && !in_trial && v * SUSPEND_MARGIN < 1.0 / self.plain_ms {
            self.start_plain_stretch();
            return Plan::Plain { n: self.susp_left };
        }
        let n = self.stats.passes;
        if n % 24 == 23 && !in_trial {
            // keep the slope identified: another d now and then
            return Plan::Spec { d: if (n / 24) % 2 == 0 { cap } else { 2.min(cap) }, explore: true };
        }
        Plan::Spec { d, explore: false }
    }

    /// The plan of the next pass when several ranks run it: every choice that changes the call sequence (plain or verify, d)
    /// is rank 0's. `exchange` sends this rank's plan code and returns rank 0's (a one-word broadcast over the fabric); the
    /// other ranks run that plan whatever their own policy said. Nothing rank-local (their times) can make the ranks run
    /// different passes.
    pub fn agreed(&mut self, ctx: usize, exchange: impl FnOnce(u32) -> anyhow::Result<u32>) -> anyhow::Result<Plan> {
        let mine = self.next(ctx);
        let p = Plan::from_code(exchange(mine.code())?);
        if let Plan::Plain { n } = p {
            if mine != p {
                // a plain stretch this rank did not plan: its bookkeeping follows (as calibration tokens)
                self.calib = true;
                self.susp_left = n;
            }
        }
        Ok(p)
    }

    /// After a plain row that took `ms`.
    pub fn after_plain(&mut self, ms: f64) {
        self.age_copy(1);
        self.stats.plain_tokens += 1;
        self.stats.tokens += 1;
        self.plain_ms = if self.calib || !self.plain_known { ms } else { 0.8 * self.plain_ms + 0.2 * ms };
        self.susp_left = self.susp_left.saturating_sub(1);
        if self.susp_left == 0 {
            if self.calib {
                self.calib = false;
                self.plain_known = true;
            } else {
                // a plain stretch is over: a trial, judged on its own passes
                self.trial = 1;
                self.acc_tok = 0.0;
                self.acc_ms = 0.0;
                self.acc_n = 0;
            }
        }
    }

    /// After a verify pass of `d` drafts of which `k` were accepted (k + 1 tokens emitted), draft + verify + commit in `ms`.
    pub fn after_spec(&mut self, d: usize, k: usize, ms: f64, explore: bool) {
        self.age_copy(k + 1);
        for i in 1..=d.min(k + 1) {
            self.qa[i - 1] = Q_DECAY * self.qa[i - 1] + if k >= i { 1.0 } else { 0.0 };
            self.qn[i - 1] = Q_DECAY * self.qn[i - 1] + 1.0;
        }
        let st = &mut self.stats;
        st.passes += 1;
        st.accepted += k;
        st.drafted += d;
        st.rows += d + 1;
        st.tokens += k + 1;
        st.hist[k] += 1;
        if !self.explore_done && st.passes == EXPLORE_CHECK && (st.accepted as f64) < EXPLORE_MIN * st.drafted as f64 {
            self.explore_done = true;
        }
        if st.passes >= EXPLORE.len() {
            self.explore_done = true;
        }
        let n = (k + 1) as f64;
        if self.passes_run >= 2 {
            for x in self.reg.iter_mut() {
                *x *= 0.96;
            }
            let df = d as f64;
            self.reg[0] += 1.0;
            self.reg[1] += df;
            self.reg[2] += ms;
            self.reg[3] += df * df;
            self.reg[4] += df * ms;
        }
        if !explore {
            self.acc_tok += n;
            self.acc_ms += ms;
            self.acc_n += 1;
            if self.acc_n >= 64 {
                self.acc_tok *= 0.5;
                self.acc_ms *= 0.5;
                self.acc_n = 32;
            }
        }
        self.passes_run += 1;
        self.since_calib += 1;
        if !self.suspend || !self.plain_known {
            return;
        }
        if self.trial > 0 && k == d {
            self.trial_hot = true;
        }
        let slow = self.acc_ms > 0.0 && self.acc_tok / self.acc_ms * SUSPEND_MARGIN < 1.0 / self.plain_ms;
        if self.trial > 0 {
            self.trial += 1;
            if self.trial > TRIAL_MIN && slow {
                self.start_plain_stretch();
            } else if self.trial > STEADY_MIN || self.trial_hot && self.trial > TRIAL_MIN {
                self.trial = 0;
                self.susp_k = SUSP_FIRST;
            }
        } else if self.acc_n >= STEADY_MIN && slow {
            self.start_plain_stretch();
        }
    }

    /// (a, b) of the verify cost a + b m (ms) of 1 + m rows without the draft head.
    pub fn verify_model(&self) -> (f64, f64) {
        fit(&self.vreg)
    }

    /// A verify pass of 1 + `m` rows (head or copy) took `ms` without the draft head: into the verify cost fit.
    pub fn note_verify(&mut self, m: usize, ms: f64) {
        for x in self.vreg.iter_mut() {
            *x *= 0.96;
        }
        let mf = m as f64;
        self.vreg[0] += 1.0;
        self.vreg[1] += mf;
        self.vreg[2] += ms;
        self.vreg[3] += mf * mf;
        self.vreg[4] += mf * ms;
    }

    /// The acceptance estimate of copied row i (1-based) of a proposal from a match of `match_len` tokens.
    pub fn copy_q(&self, match_len: usize, i: usize) -> f64 {
        let b = copy_bucket(match_len);
        (self.cqa[b][i - 1] + COPY_PRIOR[b].0) / (self.cqn[b][i - 1] + COPY_PRIOR[b].1)
    }

    /// Copy drafts on offer (`avail` tokens from a match of `match_len`): the rows of the copy pass to run now, or None when
    /// a copy pass would produce fewer tokens a ms than the lane's alternative: plain decode inside a plain stretch
    /// (`in_stretch`), else the better of plain decode and the head's best pass. Never with INKS_DRAFT_FIXED (tests).
    pub fn copy_choice(&self, match_len: usize, avail: usize, in_stretch: bool) -> Option<usize> {
        if self.fixed.is_some() || avail == 0 {
            return None;
        }
        let (va, vb) = self.verify_model();
        let (mut best, mut cum, mut pj) = ((0usize, 0.0f64), 1.0, 1.0);
        for m in 1..=avail.min(self.ndraft) {
            pj *= self.copy_q(match_len, m);
            cum += pj;
            let v = cum / (va + vb * m as f64);
            if v > best.1 {
                best = (m, v);
            }
        }
        let mut alt = 1.0 / self.plain_ms;
        if !in_stretch && self.susp_left == 0 {
            alt = alt.max(self.best(self.ndraft).1);
        }
        (best.0 > 0 && best.1 > alt).then_some(best.0)
    }

    fn age_copy(&mut self, n: usize) {
        self.copy_aged += n;
        while self.copy_aged >= COPY_AGE {
            self.copy_aged -= COPY_AGE;
            for b in 0..3 {
                for x in self.cqa[b].iter_mut().chain(self.cqn[b].iter_mut()) {
                    *x *= COPY_AGE_DECAY;
                }
            }
        }
    }

    /// After a copy pass of `m` copied rows (from a match of `match_len`) of which `k` were accepted, verify + pick +
    /// commit in `ms`. The head's state (its rate, trials, plain stretches) is left as it was.
    pub fn after_copy(&mut self, match_len: usize, m: usize, k: usize, ms: f64) {
        let b = copy_bucket(match_len);
        for i in 1..=m.min(k + 1) {
            self.cqa[b][i - 1] = Q_DECAY * self.cqa[b][i - 1] + if k >= i { 1.0 } else { 0.0 };
            self.cqn[b][i - 1] = Q_DECAY * self.cqn[b][i - 1] + 1.0;
        }
        self.note_verify(m, ms);
        self.copy.passes += 1;
        self.copy.proposed += m;
        self.copy.accepted += k;
        self.stats.tokens += k + 1;
    }

    /// Tokens a ms of the counted drafted passes (0 before any).
    pub fn spec_rate(&self) -> f64 {
        if self.acc_ms > 0.0 { self.acc_tok / self.acc_ms } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A simulated lane: each draft accepted with probability `p` (given the earlier ones were), a pass of d drafts costs
    /// a + b d ms, a plain token `plain` ms. Returns (tokens a ms with the policy) / (tokens a ms of plain decode).
    fn simulate(p: f64, a: f64, b: f64, plain: f64, tokens: usize) -> (f64, Policy) {
        let mut pol = Policy::new(7, plain, (a, b));
        pol.fixed = None;
        pol.suspend = true;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (p * 1e6) as u64);
        let (mut t, mut ms) = (0usize, 0f64);
        while t < tokens {
            match pol.next(1000) {
                Plan::Plain { .. } => {
                    pol.after_plain(plain);
                    t += 1;
                    ms += plain;
                }
                Plan::Spec { d, explore } => {
                    let mut k = 0;
                    while k < d && rng.unit() < p {
                        k += 1;
                    }
                    let c = a + b * d as f64;
                    pol.after_spec(d, k, c, explore);
                    t += k + 1;
                    ms += c;
                }
            }
        }
        (t as f64 / ms / (1.0 / plain), pol)
    }

    /// The prose case of the 2026-12-01 TP2 run (cost fit 53.6 + 7.26 d ms with the draft, plain 37.4 ms, about 0.35-0.4 a
    /// draft): drafting never pays, the policy must stay within 3 % of plain decode; easy text (0.85) must still draft d = 7
    /// and run well above plain.
    #[test]
    fn low_acceptance_costs_little() {
        for p in [0.0, 0.2, 0.35, 0.45, 0.55, 0.65] {
            let (r, pol) = simulate(p, 53.6, 7.26, 37.4, 4000);
            eprintln!("p {p}: {r:.3} of plain, {} passes, {} plain tokens, {} suspensions", pol.stats.passes, pol.stats.plain_tokens, pol.stats.suspensions);
            if p > 0.5 {
                continue;
            }
            assert!(r > 0.97, "p {p}: {r:.3} of plain ({} passes, {} suspensions)", pol.stats.passes, pol.stats.suspensions);
        }
        let (r, pol) = simulate(0.85, 53.6, 7.26, 37.4, 4000);
        eprintln!("p 0.85: {r:.3} of plain, best d {}", pol.best(7).0);
        assert!(r > 1.5, "p 0.85: {r:.3} of plain");
        // d 5..7 are within a percent of each other at this cost slope
        assert!(pol.best(7).0 >= 5);
    }

    /// `simulate` over segments of (tokens, p): acceptance changes inside one answer (prose, then code). A pass never drafts past
    /// the answer. Returns (tokens a ms with the policy) / (tokens a ms of plain decode) and the plain token count.
    fn simulate_segs(segs: &[(usize, f64)], a: f64, b: f64, plain: f64, seed: u64) -> (f64, usize) {
        let mut pol = Policy::new(7, plain, (a, b));
        pol.fixed = None;
        pol.suspend = true;
        let ps: Vec<f64> = segs.iter().flat_map(|&(n, p)| std::iter::repeat(p).take(n)).collect();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (seed + 1).wrapping_mul(0x2545_F491_4F6C_DD1D));
        let (mut t, mut ms) = (0usize, 0f64);
        while t < ps.len() {
            match pol.next(1000) {
                Plan::Plain { n } => {
                    for _ in 0..n.min(ps.len() - t) {
                        pol.after_plain(plain);
                        t += 1;
                        ms += plain;
                    }
                }
                Plan::Spec { d, explore } => {
                    let mut k = 0;
                    while k < d && t + k + 1 < ps.len() && rng.unit() < ps[t + k] {
                        k += 1;
                    }
                    let c = a + b * d as f64;
                    pol.after_spec(d, k, c, explore);
                    t += k + 1;
                    ms += c;
                }
            }
        }
        (ps.len() as f64 / ms / (1.0 / plain), pol.stats.plain_tokens)
    }

    /// Short answers and answers that turn from prose to code: a short code answer drafts nearly all of its tokens, and an
    /// answer of 600 prose tokens then 1400 code tokens gets back to drafting soon after the code starts (64 .. 2048 stretches
    /// without the whole-pass early end: about 1.02x of plain in a Python port of this policy; this policy about 1.2x). The
    /// slow-pass costs of the 2026-12-01 TP2 run (53.6 + 7.26 d, plain 37.4) for the switch, the decode-path costs (32 + 7.4 d,
    /// plain 33) for the short answer.
    #[test]
    fn short_and_switching_answers() {
        let n = 8;
        let mut sw = 0.0;
        for seed in 0..n {
            let (r, plain) = simulate_segs(&[(256, 0.85)], 32.0, 7.4, 33.0, seed);
            eprintln!("code 256 seed {seed}: {r:.3} of plain, {plain} plain tokens");
            assert!(r > 1.4 && plain < 40, "code 256 seed {seed}: {r:.3} of plain, {plain} plain tokens");
            let (r, plain) = simulate_segs(&[(600, 0.35), (1400, 0.85)], 53.6, 7.26, 37.4, seed);
            eprintln!("prose 600 + code 1400 seed {seed}: {r:.3} of plain, {plain} plain tokens");
            sw += r / n as f64;
        }
        assert!(sw > 1.1, "prose then code: {sw:.3} of plain on average");
    }

    /// Copy choice: a long match is copied at full depth on the prior; after its rows keep missing, copying stops; while
    /// the stream decodes without copying the counts age back and copying is tried again.
    #[test]
    fn copy_choice_follows_copy_acceptance() {
        let mut pol = Policy::new(7, 31.6, (46.6, 5.4));
        pol.fixed = None;
        assert_eq!(copy_bucket(5), 0);
        assert_eq!(copy_bucket(12), 1);
        assert_eq!(copy_bucket(64), 2);
        let m = pol.copy_choice(30, 7, true).expect("a long match on the prior");
        assert!(m >= 5, "{m} rows");
        assert_eq!(pol.copy_choice(30, 0, true), None);
        let (susp, passes) = (pol.susp_left, pol.stats.passes);
        for _ in 0..12 {
            pol.after_copy(30, 7, 0, 81.0);
        }
        assert_eq!((pol.susp_left, pol.stats.passes), (susp, passes), "a copy pass leaves the head's state alone");
        assert_eq!(pol.copy_choice(30, 7, true), None, "q1 {:.3}", pol.copy_q(30, 1));
        for _ in 0..800 {
            pol.after_plain(31.6);
        }
        assert!(pol.copy_choice(30, 7, true).is_some(), "aged back: q1 {:.3}", pol.copy_q(30, 1));
        assert_eq!(pol.copy.passes, 12);
        let (va, vb) = pol.verify_model();
        assert!((60.0..100.0).contains(&(va + 7.0 * vb)), "verify fit {va:.1} + {vb:.2} m");
    }

    /// The head policy with copy offers, on the measured TP2 costs (draft 13 + 0.4 d, verify 33 + 6.6 m, pick 0.3 a row,
    /// commit 1.3, plain 31.6): a stream that is all copy (an echo or a rewrite) runs well above the head alone; prose with
    /// spurious short matches (4 % of steps, first row right 15 %) stays within a percent of the head alone. Returns
    /// tokens a ms / plain tokens a ms.
    fn simulate_copy(n: usize, copy_on: bool, echo: bool, seed: u64) -> f64 {
        let mut pol = Policy::new(7, 30.2, (46.6, 5.4));
        pol.fixed = None;
        pol.suspend = true;
        let plain = 31.6;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (seed + 11).wrapping_mul(0x2545_F491_4F6C_DD1D));
        let p_head = if echo { 0.9 } else { 0.35 };
        let (mut t, mut ms, mut plain_left) = (0usize, 0f64, 0usize);
        while t < n {
            let rem = n - t;
            let offer = if echo { Some((30usize, 0.985)) } else if rng.unit() < 0.04 { Some((6usize, 0.15)) } else { None };
            if let (true, Some((ml, qa)), true) = (copy_on, offer, rem > 1) {
                if let Some(m) = pol.copy_choice(ml, 7.min(rem - 1), plain_left > 0) {
                    let mut k = 0;
                    while k < m && (echo || k < 1) && rng.unit() < qa {
                        k += 1;
                    }
                    let c = 33.0 + 6.6 * m as f64 + 0.3 * (k + 1) as f64 + 1.3;
                    pol.after_copy(ml, m, k, c);
                    t += k + 1;
                    ms += c;
                    continue;
                }
            }
            if plain_left == 0 {
                match pol.next(1000) {
                    Plan::Plain { n } => plain_left = n,
                    Plan::Spec { d, explore } => {
                        let d = d.min((rem - 1).max(1));
                        let mut k = 0;
                        while k < d && t + k + 1 < n && rng.unit() < p_head {
                            k += 1;
                        }
                        let draft = 13.0 + 0.4 * d as f64;
                        let c = draft + 33.0 + 6.6 * d as f64 + 0.3 * (k + 1) as f64 + 1.3;
                        pol.after_spec(d, k, c, explore);
                        pol.note_verify(d, c - draft);
                        t += k + 1;
                        ms += c;
                        continue;
                    }
                }
            }
            pol.after_plain(plain);
            plain_left -= 1;
            t += 1;
            ms += plain;
        }
        n as f64 / ms / (1.0 / plain)
    }

    #[test]
    fn copies_pay_on_echoes_and_cost_little_on_prose() {
        let (mut echo, mut echo0, mut prose, mut prose0) = (0.0, 0.0, 0.0, 0.0);
        let n = 8;
        for seed in 0..n {
            echo += simulate_copy(400, true, true, seed) / n as f64;
            echo0 += simulate_copy(400, false, true, seed) / n as f64;
            prose += simulate_copy(400, true, false, seed) / n as f64;
            prose0 += simulate_copy(400, false, false, seed) / n as f64;
        }
        eprintln!("echo {echo:.3} (head only {echo0:.3}), prose {prose:.3} (head only {prose0:.3}) of plain");
        assert!(echo > 2.4 && echo > echo0 + 0.6, "echo {echo:.3}, head only {echo0:.3}");
        assert!(prose > prose0 - 0.012 && prose > 0.96, "prose {prose:.3}, head only {prose0:.3}");
    }

    /// Two ranks fed different times: rank 1 runs rank 0's plans through `agreed` (here the exchange returns the leader's
    /// code), so the executed plan sequences are identical even where rank 1's own policy would have chosen otherwise.
    #[test]
    fn follower_runs_leader_plans() {
        let mut lead = Policy::new(7, 31.0, (46.6, 5.4));
        let mut fol = Policy::new(7, 31.0, (46.6, 5.4));
        for p in [&mut lead, &mut fol] {
            p.fixed = None;
            p.suspend = true;
        }
        let (mut diverged, mut seq_lead, mut seq_fol) = (0, Vec::new(), Vec::new());
        for i in 0..400 {
            let a = lead.agreed(2000, |c| Ok(c)).unwrap();
            let own = fol.clone().next(2000);
            let b = fol.agreed(2000, |_| Ok(a.code())).unwrap();
            if own != b {
                diverged += 1;
            }
            seq_lead.push(a);
            seq_fol.push(b);
            let k = if i % 5 == 0 { 0 } else { 3 };
            match a {
                Plan::Plain { .. } => {
                    lead.after_plain(31.0);
                    fol.after_plain(45.0);
                }
                Plan::Spec { d, explore } => {
                    lead.after_spec(d, k.min(d), 46.6 + 5.4 * d as f64, explore);
                    fol.after_spec(d, k.min(d), 20.0 + 15.0 * d as f64, explore);
                }
            }
        }
        assert_eq!(seq_lead, seq_fol);
        assert!(diverged > 0, "the follower never wanted another plan: the test does not exercise the broadcast");
    }
}
