//! TP2 serving: rank 0 drives the model (the server's scheduler), rank 1 follows. Every state-changing call of
//! [`crate::model::Model`] on rank 0 (a forward, a lane reset, a prompt-cache snapshot or restore, parking) is sent over
//! the fabric's bootstrap link before rank 0 runs it; rank 1's `Model::follow` replays the calls in order, so both
//! ranks hold identical sequence state and meet in every reduction. Sampling and scheduling stay on rank 0.
use anyhow::{bail, Result};

/// One segment of a forward: `toks` at positions `pos0..` of lane `lane`; logits for its last `nlog` rows. `prefill`:
/// prompt rows (the engine's prompt kernel family whatever their number), else a lane's generated-token rows (the
/// decode family).
#[derive(Clone, Debug, PartialEq)]
pub struct Seg {
    pub lane: usize,
    pub pos0: usize,
    pub toks: Vec<u32>,
    pub nlog: usize,
    pub prefill: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Call {
    Stop,
    Forward { segs: Vec<Seg> },
    /// a new sequence on the lane: convolution states to zero, the lazily mapped K / V released
    Reset { lane: usize },
    /// prompt cache: the lane's resumable state at position `mark` into snapshot slot `slot`
    SnapSave { lane: usize, mark: usize, slot: usize },
    /// prompt cache: back from slot `slot` (the lane's full-attention K / V of [0, mark) must be in place)
    SnapRestore { lane: usize, mark: usize, slot: usize },
    /// park pool: the lane's full-attention K / V memory leaves the lane (kept, unmapped) as entry `id`
    Park { lane: usize, id: usize },
    /// park pool: entry `id` mapped into the (reset) lane
    Unpark { lane: usize, id: usize },
    /// park pool: entry `id` released
    ParkDrop { id: usize },
    /// image input: the lane's pictures (position, bf16 rows [tokens][hidden]; rank 0's encode), sent before the forwards
    /// that need them; rank 1 sets them on its lane (`Model::set_images`)
    Images { lane: usize, spans: Vec<(usize, Vec<u16>)> },
    /// drafting: the lane's request drafts; the draft head starts a new context, fed by the lane's forwards from now on
    DraftBegin { lane: usize },
    /// drafting stops (the lane's request ended, or other lanes became active)
    DraftEnd,
    /// drafting on a resumed prompt: the draft head back to `mark` from snapshot slot `slot` (Model::draft_resume)
    DraftResume { lane: usize, mark: usize, slot: usize },
    /// drafting: the head drafts `d` tokens after `anchor` (both ranks: its TP split meets in all-gathers; `d` is rank 0's
    /// policy decision, rank 1 never runs the policy)
    DraftRun { anchor: u32, d: usize },
    /// drafting: verify rows [anchor, drafts] as speculative decode-family rows of `seg`
    Spec { seg: Seg },
    /// drafting: keep the first `keep` verified rows (the rest rolled back) and extend the draft context with them
    SpecCommit { lane: usize, keep: usize },
}

struct W(Vec<u8>);
impl W {
    fn u(&mut self, v: usize) {
        self.0.extend_from_slice(&(v as u64).to_le_bytes());
    }
}

struct R<'a>(&'a [u8], usize);
impl R<'_> {
    fn u(&mut self) -> Result<usize> {
        if self.1 + 8 > self.0.len() {
            bail!("inks follow: truncated message");
        }
        let v = u64::from_le_bytes(self.0[self.1..self.1 + 8].try_into()?) as usize;
        self.1 += 8;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32> {
        if self.1 + 4 > self.0.len() {
            bail!("inks follow: truncated message");
        }
        let v = u32::from_le_bytes(self.0[self.1..self.1 + 4].try_into()?);
        self.1 += 4;
        Ok(v)
    }
}

impl Call {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W(Vec::with_capacity(64));
        match self {
            Call::Stop => w.0.push(0),
            Call::Forward { segs } => {
                w.0.push(1);
                w.u(segs.len());
                for s in segs {
                    w.u(s.lane);
                    w.u(s.pos0);
                    w.u(s.nlog);
                    w.u(s.prefill as usize);
                    w.u(s.toks.len());
                    for &t in &s.toks {
                        w.0.extend_from_slice(&t.to_le_bytes());
                    }
                }
            }
            Call::Reset { lane } => {
                w.0.push(2);
                w.u(*lane);
            }
            Call::SnapSave { lane, mark, slot } | Call::SnapRestore { lane, mark, slot } => {
                w.0.push(if matches!(self, Call::SnapSave { .. }) { 3 } else { 4 });
                w.u(*lane);
                w.u(*mark);
                w.u(*slot);
            }
            Call::Park { lane, id } | Call::Unpark { lane, id } => {
                w.0.push(if matches!(self, Call::Park { .. }) { 5 } else { 6 });
                w.u(*lane);
                w.u(*id);
            }
            Call::ParkDrop { id } => {
                w.0.push(7);
                w.u(*id);
            }
            Call::DraftBegin { lane } => {
                w.0.push(9);
                w.u(*lane);
            }
            Call::DraftEnd => w.0.push(10),
            Call::DraftResume { lane, mark, slot } => {
                w.0.push(14);
                w.u(*lane);
                w.u(*mark);
                w.u(*slot);
            }
            Call::DraftRun { anchor, d } => {
                w.0.push(11);
                w.u(*anchor as usize);
                w.u(*d);
            }
            Call::Spec { seg } => {
                w.0.push(12);
                w.u(seg.lane);
                w.u(seg.pos0);
                w.u(seg.nlog);
                w.u(seg.prefill as usize);
                w.u(seg.toks.len());
                for &t in &seg.toks {
                    w.0.extend_from_slice(&t.to_le_bytes());
                }
            }
            Call::SpecCommit { lane, keep } => {
                w.0.push(13);
                w.u(*lane);
                w.u(*keep);
            }
            Call::Images { lane, spans } => {
                w.0.push(8);
                w.u(*lane);
                w.u(spans.len());
                for (pos, rows) in spans {
                    w.u(*pos);
                    w.u(rows.len());
                    w.0.reserve(rows.len() * 2);
                    for &v in rows {
                        w.0.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        w.0
    }

    pub fn decode(b: &[u8]) -> Result<Call> {
        let Some(&tag) = b.first() else { bail!("inks follow: empty message") };
        let mut r = R(b, 1);
        let c = match tag {
            0 => Call::Stop,
            1 => {
                let n = r.u()?;
                let mut segs = Vec::with_capacity(n);
                for _ in 0..n {
                    let (lane, pos0, nlog, prefill, nt) = (r.u()?, r.u()?, r.u()?, r.u()? != 0, r.u()?);
                    let toks = (0..nt).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
                    segs.push(Seg { lane, pos0, toks, nlog, prefill });
                }
                Call::Forward { segs }
            }
            2 => Call::Reset { lane: r.u()? },
            3 => Call::SnapSave { lane: r.u()?, mark: r.u()?, slot: r.u()? },
            4 => Call::SnapRestore { lane: r.u()?, mark: r.u()?, slot: r.u()? },
            5 => Call::Park { lane: r.u()?, id: r.u()? },
            6 => Call::Unpark { lane: r.u()?, id: r.u()? },
            7 => Call::ParkDrop { id: r.u()? },
            9 => Call::DraftBegin { lane: r.u()? },
            10 => Call::DraftEnd,
            11 => Call::DraftRun { anchor: r.u()? as u32, d: r.u()? },
            12 => {
                let (lane, pos0, nlog, prefill, nt) = (r.u()?, r.u()?, r.u()?, r.u()? != 0, r.u()?);
                let toks = (0..nt).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
                Call::Spec { seg: Seg { lane, pos0, toks, nlog, prefill } }
            }
            13 => Call::SpecCommit { lane: r.u()?, keep: r.u()? },
            14 => Call::DraftResume { lane: r.u()?, mark: r.u()?, slot: r.u()? },
            8 => {
                let lane = r.u()?;
                let n = r.u()?;
                let mut spans = Vec::with_capacity(n.min(1024));
                for _ in 0..n {
                    let (pos, len) = (r.u()?, r.u()?);
                    if r.1 + 2 * len > r.0.len() {
                        bail!("inks follow: truncated message");
                    }
                    let rows = r.0[r.1..r.1 + 2 * len].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    r.1 += 2 * len;
                    spans.push((pos, rows));
                }
                Call::Images { lane, spans }
            }
            t => bail!("inks follow: unknown call {t}"),
        };
        if r.1 != b.len() {
            bail!("inks follow: {} trailing bytes after call {tag}", b.len() - r.1);
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let calls = vec![
            Call::Stop,
            Call::Forward { segs: vec![Seg { lane: 2, pos0: 70000, toks: vec![1, 200006, 7], nlog: 1, prefill: true }, Seg { lane: 0, pos0: 5, toks: vec![9], nlog: 1, prefill: false }] },
            Call::Forward { segs: vec![] },
            Call::Reset { lane: 3 },
            Call::SnapSave { lane: 1, mark: 8191, slot: 4 },
            Call::SnapRestore { lane: 1, mark: 8191, slot: 4 },
            Call::Park { lane: 0, id: 17 },
            Call::Unpark { lane: 2, id: 17 },
            Call::ParkDrop { id: 17 },
            Call::Images { lane: 1, spans: vec![(40, vec![1, 2, 3, 0xffff]), (90, vec![7; 8])] },
            Call::Images { lane: 0, spans: vec![] },
            Call::DraftBegin { lane: 3 },
            Call::DraftEnd,
            Call::DraftResume { lane: 2, mark: 16039, slot: 5 },
            Call::DraftRun { anchor: 200005, d: 3 },
            Call::Spec { seg: Seg { lane: 1, pos0: 4097, toks: vec![5, 6, 7, 8, 9, 10, 11, 12], nlog: 8, prefill: false } },
            Call::SpecCommit { lane: 1, keep: 3 },
        ];
        for c in calls {
            assert_eq!(Call::decode(&c.encode()).unwrap(), c);
        }
        assert!(Call::decode(&[9]).is_err());
        assert!(Call::decode(&[2, 1]).is_err());
    }
}
