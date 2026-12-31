//! A CPU stand-in for fe-q4 with the semantics the q4 scheduler relies on (crate::q4::Q4Model), for tests without the
//! model: every position's state is a hash chain over the tokens; a prompt call that starts off the 32-row grid mixes
//! a cut marker into the chain (a cut changes the bits, as a GDN chunk restart does), decode / verify rows mix a row
//! kind marker (prompt rows and decode rows round differently); logits are a function of the state; snapshots are
//! (length, state) and a restore checks that the slot still holds the cells below it; `mtp_draft` predicts the
//! greedy continuation and is wrong about one time in four.
use anyhow::{Result, bail};

use crate::q4::{Item, ItemOut, Q4Model};

pub const VOCAB: usize = 50;

fn mix(h: u64, x: u64) -> u64 {
    let mut z = h ^ x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const CUT: u64 = 0xC0FFEE;
const DECODE: u64 = 0xDEC0DE;

#[derive(Default, Clone)]
struct Slot {
    /// the state after each position (the "K / V" cells)
    cells: Vec<u64>,
    /// a verify's states not yet committed
    pending: Vec<u64>,
}

impl Slot {
    fn state(&self) -> u64 {
        self.cells.last().copied().unwrap_or(1)
    }
}

pub struct MockPark {
    cells: Vec<u64>,
}

#[derive(Clone, Debug)]
pub struct MockSnap {
    pos: usize,
    state: u64,
}

pub struct MockQ4 {
    slots: Vec<Slot>,
    ctx: usize,
    pub mtp: bool,
    /// replies loop (see logits_t)
    pub echo: bool,
    /// planted fault: a parked conversation loses its last cell
    pub park_fault: bool,
    /// calls seen, for tests: (prefill calls, step calls, rows verified)
    pub calls: (usize, usize, usize),
}

impl MockQ4 {
    pub fn new(slots: usize, ctx: usize) -> MockQ4 {
        MockQ4 { slots: vec![Slot::default(); slots], ctx, mtp: true, echo: false, park_fault: false, calls: (0, 0, 0) }
    }
}

/// The logits of a state.
pub fn logits(h: u64) -> Vec<f32> {
    (0..VOCAB as u64).map(|v| (mix(h, v + 1) >> 40) as f32 / (1u64 << 24) as f32 * 6.0).collect()
}

/// The logits of a state after token `t`; `echo` favours a fixed successor of `t` (replies fall into loops: copy drafts).
fn logits_t(h: u64, t: u32, echo: bool) -> Vec<f32> {
    let mut lg = logits(h);
    if echo {
        lg[((t as usize) * 7 + 3) % 48] += 5.0;
    }
    lg
}

impl Q4Model for MockQ4 {
    type Snap = MockSnap;
    fn n_slots(&self) -> usize {
        self.slots.len()
    }
    fn ctx(&self) -> usize {
        self.ctx
    }
    fn has_mtp(&self) -> bool {
        self.mtp
    }
    fn mem_available(&self) -> usize {
        64 << 30
    }
    fn snap_bytes(&self) -> usize {
        16
    }
    fn reset_slot(&mut self, s: usize) -> Result<()> {
        self.slots[s] = Slot::default();
        Ok(())
    }
    fn prefill(&mut self, s: usize, toks: &[u32], want: bool) -> Result<Option<Vec<f32>>> {
        self.calls.0 += 1;
        let sl = &mut self.slots[s];
        if !sl.pending.is_empty() {
            bail!("prefill with an uncommitted verify");
        }
        if sl.cells.len() + toks.len() > self.ctx {
            bail!("slot {s} overflow");
        }
        let mut h = sl.state();
        if sl.cells.len() % 32 != 0 {
            h = mix(h, CUT ^ sl.cells.len() as u64);
        }
        for &t in toks {
            h = mix(h, t as u64);
            sl.cells.push(h);
        }
        let echo = self.echo;
        Ok(want.then(|| logits_t(h, *toks.last().unwrap(), echo)))
    }
    fn step(&mut self, items: &[Item]) -> Result<Vec<ItemOut>> {
        self.calls.1 += 1;
        let mut outs = vec![];
        for it in items {
            self.calls.2 += it.rows.len();
            let sl = &mut self.slots[it.slot];
            if !sl.pending.is_empty() {
                bail!("step with an uncommitted verify on slot {}", it.slot);
            }
            if sl.cells.len() + it.rows.len() > self.ctx {
                bail!("slot {} overflow", it.slot);
            }
            let mut h = sl.state();
            let mut o = ItemOut::default();
            for &t in it.rows {
                h = mix(mix(h, t as u64), DECODE);
                sl.pending.push(h);
                let lg = logits_t(h, t, self.echo);
                o.argmax.push(crate::sampler::argmax(&lg));
                if it.logits {
                    o.logits.push(lg);
                }
            }
            outs.push(o);
        }
        Ok(outs)
    }
    fn commit(&mut self, s: usize, n: usize) -> Result<()> {
        let sl = &mut self.slots[s];
        if n == 0 || n > sl.pending.len() {
            bail!("commit {n} of {} rows", sl.pending.len());
        }
        let p = std::mem::take(&mut sl.pending);
        sl.cells.extend_from_slice(&p[..n]);
        Ok(())
    }
    fn mtp_draft(&mut self, items: &[(usize, u32)], ks: &[usize]) -> Result<Vec<Vec<u32>>> {
        let mut all = vec![];
        for (i, &(s, tok)) in items.iter().enumerate() {
            let sl = &self.slots[s];
            let mut h = sl.state();
            let mut t = tok;
            let mut out = vec![];
            for _ in 0..ks[i] {
                h = mix(mix(h, t as u64), DECODE);
                let g = crate::sampler::argmax(&logits_t(h, t, self.echo));
                // wrong one time in four
                t = if mix(h, 77) % 4 == 0 { (g + 1) % VOCAB as u32 } else { g };
                out.push(t);
            }
            all.push(out);
        }
        Ok(all)
    }
    /// The second drafter (Q4_DRAFT=both): wrong one time in two.
    fn mtp_only_draft(&mut self, items: &[(usize, u32)], ks: &[usize]) -> Result<Vec<Vec<u32>>> {
        let mut all = vec![];
        for (i, &(s, tok)) in items.iter().enumerate() {
            let mut h = self.slots[s].state();
            let mut t = tok;
            let mut out = vec![];
            for _ in 0..ks[i] {
                h = mix(mix(h, t as u64), DECODE);
                let g = crate::sampler::argmax(&logits_t(h, t, self.echo));
                t = if mix(h, 91) % 2 == 0 { (g + 1) % VOCAB as u32 } else { g };
                out.push(t);
            }
            all.push(out);
        }
        Ok(all)
    }
    fn snap_save(&mut self, s: usize) -> Result<MockSnap> {
        let sl = &self.slots[s];
        Ok(MockSnap { pos: sl.cells.len(), state: sl.state() })
    }
    fn snap_restore(&mut self, s: usize, sn: &MockSnap) -> Result<()> {
        let sl = &mut self.slots[s];
        if sl.cells.len() < sn.pos || (sn.pos > 0 && sl.cells[sn.pos - 1] != sn.state) {
            bail!("snapshot at {} does not match slot {s} (its cells were overwritten)", sn.pos);
        }
        sl.cells.truncate(sn.pos);
        sl.pending.clear();
        Ok(())
    }
    type Park = MockPark;
    fn park(&mut self, s: usize, sn: &MockSnap) -> Result<MockPark> {
        let sl = &self.slots[s];
        if sl.cells.len() < sn.pos || (sn.pos > 0 && sl.cells[sn.pos - 1] != sn.state) {
            bail!("park: snapshot at {} does not match slot {s}", sn.pos);
        }
        let mut cells = sl.cells[..sn.pos].to_vec();
        if self.park_fault && !cells.is_empty() {
            let x = cells.pop().unwrap();
            cells.push(x ^ 1);
        }
        Ok(MockPark { cells })
    }
    fn unpark(&mut self, s: usize, pk: &MockPark) -> Result<()> {
        self.slots[s] = Slot { cells: pk.cells.clone(), pending: vec![] };
        Ok(())
    }
    fn park_bytes(&self, pos: usize) -> usize {
        pos * 8 + 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{CancelToken, Engine, FinishReason, GenEvent, GenRequest, SamplingParams, TokenSink};
    use crate::q4::{Cfg, Q4Engine};

    const EOS: u32 = 49;

    fn engine(cfg: Cfg, slots: usize) -> Q4Engine {
        Q4Engine::start("q4-mock", cfg, move || Ok(MockQ4::new(slots, 8192))).unwrap()
    }

    fn engine_park_fault(cfg: Cfg, slots: usize) -> Q4Engine {
        Q4Engine::start("q4-mock", cfg, move || {
            let mut m = MockQ4::new(slots, 8192);
            m.park_fault = true;
            Ok(m)
        })
        .unwrap()
    }

    /// `k` conversations of `turns` turns taking turns round robin; returns every reply and its cached count
    fn round_robin(e: &Q4Engine, k: usize, turns: usize) -> Vec<Vec<Out>> {
        let mut ps: Vec<(Vec<u32>, Vec<usize>)> = (0..k).map(|c| { let mut p = prompt(13, 13); p.extend(prompt(200 + c as u64, 400)); (p, vec![13, 412]) }).collect();
        let mut outs = vec![vec![]; k];
        for t in 0..turns {
            for c in 0..k {
                let (p, pts) = &mut ps[c];
                let o = run(e, req(&format!("c{c}t{t}"), p.clone(), pts.clone(), 0.0, 30));
                p.extend(&o.0);
                p.push(EOS);
                p.extend(prompt(500 + (c * 10 + t) as u64, 50));
                pts.push(p.len() - 1);
                p.push(3);
                outs[c].push(o);
            }
        }
        outs
    }

    #[test]
    fn parked_conversations_resume_with_the_same_tokens() {
        let reference = engine(Cfg { restore: false, ..Cfg::default() }, 2);
        let want = round_robin(&reference, 6, 3);
        let e = engine(Cfg::default(), 2);
        let got = round_robin(&e, 6, 3);
        for c in 0..6 {
            for t in 0..3 {
                assert_eq!((&got[c][t].0, &got[c][t].1), (&want[c][t].0, &want[c][t].1), "conversation {c} turn {t}");
                if t > 0 {
                    // turn 1 resumes at turn 0's reply start (412, on the 32-row grid 384), later turns past it
                    assert!(got[c][t].2 >= 384 + (t > 1) as usize, "conversation {c} turn {t} resumed from the pool ({} cached)", got[c][t].2);
                }
            }
        }
        // no pool: later turns resume only the shared system prompt
        let small = engine(Cfg { park: 0, ..Cfg::default() }, 2);
        let got = round_robin(&small, 6, 2);
        assert!(got.iter().all(|c| c[1].2 <= 13));
        assert_eq!(got.iter().map(|c| c.iter().map(|o| o.0.clone()).collect::<Vec<_>>()).collect::<Vec<_>>(),
            want.iter().map(|c| c[..2].iter().map(|o| o.0.clone()).collect::<Vec<_>>()).collect::<Vec<_>>());
        // planted fault: a parked conversation that loses its last cell is caught
        let bad = engine_park_fault(Cfg::default(), 2);
        let got = round_robin(&bad, 6, 3);
        assert!((0..6).any(|c| (0..3).any(|t| got[c][t].0 != want[c][t].0)), "park fault not caught");
    }

    fn req(id: &str, prompt: Vec<u32>, points: Vec<usize>, temp: f32, max: usize) -> GenRequest {
        let params = SamplingParams { max_tokens: max, temperature: temp, top_k: if temp > 0.0 { 20 } else { 0 }, top_p: 0.95, seed: Some(7),
            stop_token_ids: vec![EOS], ..Default::default() };
        GenRequest { id: id.into(), prompt_ids: prompt, snapshots: points, params, cancel: CancelToken::new(), images: vec![] }
    }

    /// (tokens, finish reason, cached prompt tokens, (drafted, accepted))
    type Out = (Vec<u32>, FinishReason, usize, (u64, u64));

    fn submit(e: &Q4Engine, r: GenRequest) -> tokio::sync::mpsc::UnboundedReceiver<GenEvent> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        e.submit(r, TokenSink::new(tx));
        rx
    }

    fn collect(mut rx: tokio::sync::mpsc::UnboundedReceiver<GenEvent>) -> Out {
        let mut toks = vec![];
        loop {
            match rx.blocking_recv().expect("engine dropped the sink") {
                GenEvent::Tokens(t) => toks.extend(t),
                GenEvent::Finished(f) => {
                    let d = f.timings.as_ref().and_then(|t| t.draft).unwrap_or((0, 0));
                    return (toks, f.reason, f.cached_prompt_tokens, d);
                }
            }
        }
    }

    fn run(e: &Q4Engine, r: GenRequest) -> Out {
        collect(submit(e, r))
    }

    fn prompt(seed: u64, n: usize) -> Vec<u32> {
        (0..n as u64).map(|i| (mix(seed, i) % 48) as u32).collect()
    }

    fn cfg(draft: bool, drafts: usize) -> Cfg {
        Cfg { draft, drafts, ..Cfg::default() }
    }

    /// Requests of every kind: greedy and sampled, short and long prompts with snapshot points.
    fn mix_requests() -> Vec<GenRequest> {
        let mut v = vec![];
        for i in 0..6u64 {
            let n = [5, 70, 300, 1000, 2500, 64][i as usize];
            let pts = vec![3.min(n - 1), n / 2, n - 1].into_iter().filter(|&p| p > 0).collect();
            v.push(req(&format!("g{i}"), prompt(i, n), pts, 0.0, 60));
            v.push(req(&format!("s{i}"), prompt(100 + i, n), vec![], 1.0, 60));
        }
        v
    }

    #[test]
    fn drafting_does_not_change_the_tokens() {
        let off = engine(cfg(false, 3), 4);
        let base: Vec<Out> = mix_requests().into_iter().map(|r| run(&off, r)).collect();
        for (d, adapt, verify_rows) in [(1, false, 0), (3, false, 0), (5, false, 0), (7, true, 0), (7, false, 10)] {
            let on = engine(Cfg { adapt, verify_rows, ..cfg(true, d) }, 4);
            let mut acc = 0;
            for (r, b) in mix_requests().into_iter().zip(&base) {
                let id = r.id.clone();
                let o = run(&on, r);
                assert_eq!((&o.0, &o.1), (&b.0, &b.1), "{id} drafts {d}");
                acc += o.3 .1;
            }
            assert!(acc > 0, "drafts were accepted");
        }
    }

    /// Q4_DRAFT=both: streams that switch drafter mid-request (forced every few steps, and by acceptance) keep every
    /// token.
    #[test]
    fn switching_drafters_keeps_the_tokens() {
        let off = engine(cfg(false, 3), 4);
        let base: Vec<Out> = mix_requests().into_iter().map(|r| run(&off, r)).collect();
        for (flip, down, up) in [(3, 2.0, 2.6), (1, 2.0, 2.6), (0, 9.0, 0.5)] {
            let before = crate::q4::SWITCHES.load(std::sync::atomic::Ordering::Relaxed);
            let on = engine(Cfg { both: true, adapt: true, auto_flip: flip, auto_down: down, auto_up: up, auto_dwell: 2, ..cfg(true, 7) }, 4);
            let mut acc = 0;
            for (r, b) in mix_requests().into_iter().zip(&base) {
                let id = r.id.clone();
                let o = run(&on, r);
                assert_eq!((&o.0, &o.1), (&b.0, &b.1), "{id} flip {flip}");
                acc += o.3 .1;
            }
            assert!(acc > 0, "drafts were accepted");
            let n = crate::q4::SWITCHES.load(std::sync::atomic::Ordering::Relaxed) - before;
            assert!(n >= 4, "streams switched drafter ({n} switches, flip {flip})");
        }
    }

    #[test]
    fn copy_drafts_keep_the_tokens() {
        let echo = |cfg: Cfg| {
            Q4Engine::start("q4-mock", cfg, move || {
                let mut m = MockQ4::new(4, 8192);
                m.echo = true;
                Ok(m)
            })
            .unwrap()
        };
        let reqs = || mix_requests().into_iter().map(|mut r| { r.params.max_tokens = 200; r }).collect::<Vec<_>>();
        let off = echo(cfg(false, 3));
        let base: Vec<Out> = reqs().into_iter().map(|r| run(&off, r)).collect();
        let mtp = echo(Cfg { copy: false, ..Cfg::default() });
        let with_mtp: Vec<Out> = reqs().into_iter().map(|r| run(&mtp, r)).collect();
        let copy = echo(Cfg { copy_min: 5, ..Cfg::default() });
        let with_copy: Vec<Out> = reqs().into_iter().map(|r| run(&copy, r)).collect();
        for ((b, m), c) in base.iter().zip(&with_mtp).zip(&with_copy) {
            assert_eq!((&m.0, &m.1), (&b.0, &b.1));
            assert_eq!((&c.0, &c.1), (&b.0, &b.1));
        }
        let acc = |v: &[Out]| v.iter().map(|o| o.3 .1).sum::<u64>();
        assert!(acc(&with_copy) > acc(&with_mtp), "copy rows land more tokens on looping replies ({} vs {})", acc(&with_copy), acc(&with_mtp));
    }

    /// A reasoning cap: the guard closes the block itself (a forced `</think>`) and switches sampling; drafting must not
    /// change a token of it.
    #[test]
    fn forced_think_end_with_and_without_drafts() {
        const THINK_END: u32 = 30;
        let reqs = || {
            mix_requests().into_iter().map(|mut r| {
                r.params.think_end = Some(THINK_END);
                r.params.max_reasoning = 9;
                let mut rp = r.params.clone();
                rp.temperature = if r.params.temperature > 0.0 { 0.6 } else { 0.0 };
                r.params.reasoning = Some(Box::new(rp));
                r
            }).collect::<Vec<_>>()
        };
        let off = engine(cfg(false, 3), 4);
        let base: Vec<Out> = reqs().into_iter().map(|r| run(&off, r)).collect();
        let long: Vec<&Out> = base.iter().filter(|b| b.0.len() > 10).collect();
        assert!(long.len() >= 6);
        for b in long {
            assert!(b.0.iter().take(11).any(|&t| t == THINK_END), "the block closes by the cap: {:?}", &b.0[..12]);
        }
        for d in [1, 3, 7] {
            let on = engine(cfg(true, d), 4);
            for (r, b) in reqs().into_iter().zip(&base) {
                let id = r.id.clone();
                let o = run(&on, r);
                assert_eq!((&o.0, &o.1), (&b.0, &b.1), "{id} drafts {d}");
            }
        }
    }

    #[test]
    fn four_lanes_at_once_equal_each_alone() {
        let e = engine(cfg(true, 3), 4);
        let reqs = mix_requests();
        let alone: Vec<Out> = reqs.iter().cloned().map(|r| run(&e, r)).collect();
        // all at once (12 requests on 4 lanes: the queue too)
        let rxs: Vec<_> = reqs.iter().cloned().map(|r| submit(&e, r)).collect();
        for (rx, a) in rxs.into_iter().zip(&alone) {
            let o = collect(rx);
            assert_eq!((&o.0, &o.1), (&a.0, &a.1));
        }
    }

    /// A conversation of `turns` turns: each prompt = the previous prompt + its reply + a new user message; snapshot
    /// points at the system end (13) and at every reply start.
    fn conversation(e: &Q4Engine, turns: usize, temp: f32) -> Vec<Out> {
        let mut p = prompt(9, 300);
        let mut pts = vec![13, 299];
        let mut outs = vec![];
        for t in 0..turns {
            let o = run(e, req(&format!("t{t}"), p.clone(), pts.clone(), temp, 40));
            p.extend(&o.0);
            p.push(EOS);
            p.extend(prompt(50 + t as u64, 77));
            pts.push(p.len() - 1);
            p.push(3);
            outs.push(o);
        }
        outs
    }

    #[test]
    fn cached_turns_equal_the_uncached_reference() {
        for temp in [0.0, 1.0] {
            let reference = engine(Cfg { restore: false, ..Cfg::default() }, 4);
            let want = conversation(&reference, 5, temp);
            assert!(want.iter().all(|o| o.2 == 0));
            let cached = engine(Cfg::default(), 4);
            let got = conversation(&cached, 5, temp);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!((&g.0, &g.1), (&w.0, &w.1), "turn {i} temp {temp}");
                if i > 1 {
                    assert!(g.2 > 300, "turn {i} resumed from the previous turn's reply start ({} cached)", g.2);
                } else if i == 1 {
                    assert_eq!(g.2, 288, "the reply start 299, rounded down to the 32-row grid");
                }
            }
            // and the same tokens as a server without the prompt cache (no cuts at all)
            let cold = engine(Cfg { cache: false, ..Cfg::default() }, 4);
            let c = conversation(&cold, 5, temp);
            for (i, (g, w)) in c.iter().zip(&want).enumerate() {
                assert_eq!((&g.0, &g.1), (&w.0, &w.1), "cache off, turn {i} temp {temp}");
            }
        }
    }

    #[test]
    fn interleaved_conversations_keep_their_lanes() {
        // two conversations alternating on 4 lanes, beside a long unrelated prompt: each turn resumes, same tokens
        let e = engine(Cfg::default(), 4);
        let r = engine(Cfg { restore: false, ..Cfg::default() }, 4);
        let a = conversation(&e, 3, 0.0);
        let _ = run(&e, req("other", prompt(1234, 3000), vec![13], 1.0, 20));
        let b = conversation(&r, 3, 0.0);
        assert_eq!(a.iter().map(|o| &o.0).collect::<Vec<_>>(), b.iter().map(|o| &o.0).collect::<Vec<_>>());
    }

    /// Every planted fault turns a check red.
    #[test]
    fn planted_faults_are_caught() {
        let reference = engine(Cfg { restore: false, ..Cfg::default() }, 4);
        let want_conv: Vec<Vec<u32>> = conversation(&reference, 4, 0.0).into_iter().map(|o| o.0).collect();
        let off = engine(cfg(false, 3), 4);
        let want_mix: Vec<Vec<u32>> = mix_requests().into_iter().map(|r| run(&off, r).0).collect();
        let want_cached: Vec<usize> = conversation(&engine(Cfg::default(), 4), 4, 0.0).into_iter().map(|o| o.2).collect();
        for f in ["cache-cut", "cache-pos", "draft-commit", "draft-accept"] {
            let e = engine(Cfg { fault: Some(f.into()), ..Cfg::default() }, 4);
            let co = conversation(&e, 4, 0.0);
            let cached: Vec<usize> = co.iter().map(|o| o.2).collect();
            let conv: Vec<Vec<u32>> = co.into_iter().map(|o| o.0).collect();
            let mix: Vec<Vec<u32>> = mix_requests().into_iter().map(|r| run(&e, r).0).collect();
            // a lost cut keeps the tokens on a chunk-invariant model: it shows as less cache
            assert!(conv != want_conv || mix != want_mix || cached != want_cached, "fault {f} not caught");
        }
    }

    #[test]
    fn cancelled_requests_free_their_lane() {
        let e = engine(Cfg::default(), 1);
        let r = req("c", prompt(5, 3000), vec![], 0.0, 1000);
        let cancel = r.cancel.clone();
        let rx = submit(&e, r);
        cancel.cancel();
        let o = collect(rx);
        assert!(matches!(o.1, FinishReason::Cancelled | FinishReason::Stop(_) | FinishReason::Length));
        let o = run(&e, req("after", prompt(6, 10), vec![], 0.0, 5));
        assert!(!o.0.is_empty() || matches!(o.1, FinishReason::Stop(_)));
    }
}
