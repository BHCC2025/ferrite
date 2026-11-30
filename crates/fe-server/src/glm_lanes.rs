//! `--engine glm` with GLM_LANES > 1: several requests decode at once. Every lane is a sequence slot of the engine (its own K/V
//! cells: the context split into equal slots), and one pass carries one row of every decoding lane (`fe_glm::Engine::decode_rows`):
//! with two or more rows the pass is the pipelined step (two row groups: the CPU experts of one group beside the cards' work on the
//! other; GLM_PIPE=0 or the control file's `pipe=0`: one group), a lone lane takes the one-row decode graph. Every row has the bits
//! of the same row run alone, so every stream equals the same request alone (greedy and seeded sampling: the sampler is per request).
//!
//! Scheduling, one pass at a time: requests take free lanes in arrival order; a new request's prompt goes through
//! `fe_glm::Engine::feed` of its lane at once (the other lanes wait for it: its time is their pause); then it decodes in the passes.
//! Per request the rules are those of `crate::glm::run`: the same first token, the same sampling and protections, the same stop /
//! length / cancel rules. Not in lanes mode: prefix reuse (GLM_PREFIX) and the self-check (GLM_SELFCHECK).
use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use fe_glm::dec::{argmax, Path as FeedPath};
use fe_glm::engine::Engine as Glm;
use fe_glm::pipe::Row;

use crate::engine::{Finish, FinishReason, SamplingParams, Timings};
use crate::glm::{ctl, Job, State};
use crate::guard::{Act, PhaseGuard};
use crate::sampler::Sampler;

struct Live {
    job: Job,
    n: usize,
    prompt_ms: f64,
    t1: Instant,
    guard: Option<PhaseGuard<SamplingParams>>,
    cur: SamplingParams,
    sampler: Sampler,
    phase: u64,
    generated: usize,
    forced: Option<u32>,
    /// the tokens on the lane's cells (prompt, then the decoded ones), as `crate::glm::run` keeps `State::seq`
    seq: Vec<u32>,
    pos: usize,
    work: Vec<f32>,
    /// the token the next pass decodes
    next: Option<u32>,
    events: crate::loopdet::PhaseEvents,
}

impl Live {
    fn timings(&self) -> Timings {
        Timings { prompt_n: self.n, cache_n: 0, prompt_ms: self.prompt_ms, predicted_n: self.generated, predicted_ms: self.t1.elapsed().as_secs_f64() * 1e3, draft: None }
    }

    /// The logits of the lane's last row: the next token as `crate::glm::run` picks it. Some(reason) when the request ends.
    fn on_logits(&mut self, logits: &[f32], ctx: usize) -> Option<FinishReason> {
        let p = &self.job.req.params;
        let (tok, _greedy) = match self.forced.take() {
            Some(t) => (t, false),
            None => {
                let banned: &[u32] = if self.generated < p.min_tokens.max(1) { &p.stop_token_ids } else { &[] };
                if self.sampler.is_plain_greedy() && banned.is_empty() {
                    (argmax(logits), true)
                } else if self.sampler.is_plain_greedy() && !banned.contains(&argmax(logits)) {
                    (argmax(logits), true)
                } else {
                    self.work.clear();
                    self.work.extend_from_slice(logits);
                    if self.work.iter().any(|v| !v.is_finite()) {
                        return Some(FinishReason::Error("a logits row holds a value that is not finite".into()));
                    }
                    for &t in banned {
                        if let Some(l) = self.work.get_mut(t as usize) {
                            *l = f32::NEG_INFINITY;
                        }
                    }
                    let g = self.sampler.is_plain_greedy();
                    (self.sampler.sample(&mut self.work), g && banned.is_empty())
                }
            }
        };
        if p.stop_token_ids.contains(&tok) {
            return Some(FinishReason::Stop(tok));
        }
        self.sampler.accept(tok);
        self.generated += 1;
        if !self.job.sink.send_tokens(vec![tok]) || self.job.req.cancel.is_cancelled() {
            return Some(FinishReason::Cancelled);
        }
        let act = self.guard.as_mut().map_or(Act::None, |g| g.feed(tok));
        match act {
            Act::None => {}
            Act::Force(t) => self.forced = Some(t),
            Act::Sampling(s) => {
                self.phase += 1;
                self.cur = s;
                if let Some(seed) = self.cur.seed {
                    self.cur.seed = Some(seed.wrapping_add(self.phase));
                }
                self.sampler = Sampler::new(&self.cur, &self.seq);
            }
            Act::End | Act::Rewind(..) => return Some(FinishReason::Length),
        }
        if self.generated >= p.max_tokens || self.pos + 1 >= ctx {
            return Some(FinishReason::Length);
        }
        self.next = Some(tok);
        None
    }

    fn finish(mut self, reason: FinishReason, lane: usize, pipe: bool) {
        if let Some(g) = self.guard.as_ref() {
            self.events = g.events();
        }
        let t = self.timings();
        tracing::info!("glm lane {lane} ({}): {} tokens in {:.0} ms after the first ({:.2} tokens/s), pipeline {}", self.job.req.id, self.generated, t.predicted_ms,
            if self.generated > 1 { (self.generated - 1) as f64 * 1e3 / t.predicted_ms } else { 0.0 }, if pipe { "on" } else { "off" });
        self.job.sink.finish(Finish { reason, cached_prompt_tokens: 0, timings: Some(t), events: self.events.clone() });
    }
}

/// Starts a request on lane `l`: its prompt fed, its first token picked. None when it ended at once.
fn start(e: &mut Glm, l: usize, job: Job) -> Option<Live> {
    let n = job.req.prompt_ids.len();
    let fail = |job: Job, r: FinishReason| {
        job.sink.finish(Finish { reason: r, cached_prompt_tokens: 0, timings: None, events: Default::default() });
        None
    };
    if n == 0 || n + 1 >= e.ctx {
        return fail(job, FinishReason::Error(format!("prompt of {n} tokens does not fit the context {} of a lane", e.ctx)));
    }
    if let Some(&t) = job.req.prompt_ids.iter().find(|&&t| t as usize >= e.cfg.vocab) {
        return fail(job, FinishReason::Error(format!("token {t} is outside the vocabulary")));
    }
    if job.req.cancel.is_cancelled() || job.sink.is_closed() {
        return fail(job, FinishReason::Cancelled);
    }
    let t0 = Instant::now();
    if let Err(x) = e.select_lane(l) {
        return fail(job, FinishReason::Error(format!("{x:#}")));
    }
    e.cancel = Some(job.req.cancel.flag());
    let fed = e.feed(&job.req.prompt_ids, 0, FeedPath::Auto);
    e.cancel = None;
    let fs = match fed {
        Ok(f) => f,
        Err(x) => {
            let why = format!("{x:#}");
            return fail(job, if why.contains("cancelled") { FinishReason::Cancelled } else { FinishReason::Error(why) });
        }
    };
    let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
    tracing::info!("glm lane {l} ({}): prompt {n} tokens fed in {prompt_ms:.0} ms through {}", job.req.id, if fs.card_path { "the prompt path" } else { "decode steps" });
    let p = job.req.params.clone();
    let (guard, cur) = match PhaseGuard::new(&p, |q| q.clone()) {
        Some((g, m)) => (Some(g), m),
        None => (None, p.clone()),
    };
    let sampler = Sampler::new(&cur, &job.req.prompt_ids);
    let seq = job.req.prompt_ids.clone();
    let mut lv = Live { job, n, prompt_ms, t1: Instant::now(), guard, cur, sampler, phase: 0, generated: 0, forced: None, seq, pos: n, work: Vec::new(),
        next: None, events: Default::default() };
    let ctx = e.ctx;
    match lv.on_logits(e.last_logits(), ctx) {
        None => Some(lv),
        Some(r) => {
            lv.finish(r, l, false);
            None
        }
    }
}

pub(crate) fn run_lanes(e: &mut Glm, st: &mut State, rx: &mpsc::Receiver<Job>) {
    let nl = e.lanes;
    let mut lanes: Vec<Option<Live>> = (0..nl).map(|_| None).collect();
    let mut queue: VecDeque<Job> = VecDeque::new();
    tracing::info!("glm engine: {nl} lanes of {} context cells each; pipelined passes {}", e.ctx, if st.pipe { "on" } else { "off" });
    loop {
        // 1. arrivals; the control file while nothing runs
        if lanes.iter().all(|l| l.is_none()) && queue.is_empty() {
            ctl(e, st);
            crate::glm::picks_tick(e);
            match rx.recv_timeout(Duration::from_millis(500)) {
                Ok(j) => queue.push_back(j),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
        while let Ok(j) = rx.try_recv() {
            queue.push_back(j);
        }
        // 2. free lanes for waiting requests, in arrival order
        while let Some(l) = lanes.iter().position(|x| x.is_none()) {
            let Some(job) = queue.pop_front() else { break };
            lanes[l] = start(e, l, job);
        }
        // 3. one pass over the decoding lanes
        let mut rows = Vec::new();
        let mut who = Vec::new();
        for (l, x) in lanes.iter().enumerate() {
            if let Some(lv) = x {
                if let Some(t) = lv.next {
                    rows.push(Row { lane: l, tok: t, pos: lv.pos });
                    who.push(l);
                }
            }
        }
        if rows.is_empty() {
            continue;
        }
        let pipe = st.pipe;
        if let Err(x) = e.decode_rows(&rows, pipe) {
            let why = format!("{x:#}");
            tracing::warn!("glm lanes: pass of {} rows failed: {why}", rows.len());
            for &l in &who {
                if let Some(lv) = lanes[l].take() {
                    lv.finish(FinishReason::Error(why.clone()), l, pipe);
                }
            }
            continue;
        }
        let ctx = e.ctx;
        for (i, &l) in who.iter().enumerate() {
            let lv = lanes[l].as_mut().unwrap();
            let t = lv.next.take().unwrap();
            lv.seq.push(t);
            lv.pos += 1;
            if let Some(r) = lv.on_logits(e.row_logits(i), ctx) {
                lanes[l].take().unwrap().finish(r, l, pipe);
            }
        }
    }
}
