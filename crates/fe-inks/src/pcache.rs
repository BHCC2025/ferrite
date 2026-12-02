//! Prompt-cache bookkeeping of the served lanes (no device work: `crate::model::Model` runs what this decides).
//!
//! A lane keeps the prompt tokens of its last request and snapshots at marks inside that prompt (`Model::snap_save`):
//! the prompt end - 1 (chat: the next turn repeats the whole prompt, then the reply and the new message follow; one row
//! before the end also serves an identical request, which recomputes its last row for the logits; the 1-row chunk this
//! cut leaves runs on the prompt kernel family like every prompt row, so it has the bits of the uncut prompt) and every `every`
//! positions (a prompt that differs inside the history resumes at the last mark before the difference). A request
//! resumes at the longest mark that is <= its common prefix with the lane's tokens and < its length; the full-attention
//! K / V of the positions below the mark is still in the lane (positions are only appended to, and a resume drops the
//! snapshots above its mark, whose positions it overwrites). Only prompt rows are reused: the reply that the template
//! renders into the next prompt is prefilled again.
//!
//! The park pool keeps conversations a lane gives up for another request: the lane's newest snapshot plus its
//! full-attention K / V memory (detached, `Model::park`), up to a byte limit, least recently used dropped first.
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Snap {
    pub mark: usize,
    pub slot: usize,
    /// the snapshot holds the draft head's state too, of draft context `Some(epoch)` (the scheduler's count of draft
    /// contexts started; a resume with drafting needs the current one)
    pub draft: Option<u64>,
}

#[derive(Default, Debug)]
pub struct LaneCache {
    pub toks: Vec<u32>,
    /// ascending marks
    pub snaps: Vec<Snap>,
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl LaneCache {
    /// Index of the snapshot a prompt resumes from.
    fn pick(&self, prompt: &[u32]) -> Option<usize> {
        if prompt.is_empty() {
            return None;
        }
        let limit = common(&self.toks, prompt).min(prompt.len() - 1);
        self.snaps.iter().rposition(|s| s.mark > 0 && s.mark <= limit)
    }
    pub fn resume_point(&self, prompt: &[u32]) -> usize {
        self.pick(prompt).map_or(0, |i| self.snaps[i].mark)
    }
}

#[derive(Debug)]
pub struct Parked {
    pub id: usize,
    pub toks: Vec<u32>,
    pub snap: Snap,
    /// K / V memory it holds (one rank)
    pub bytes: usize,
}

impl Parked {
    pub fn resume_point(&self, prompt: &[u32]) -> usize {
        if prompt.is_empty() {
            return 0;
        }
        let limit = common(&self.toks, prompt).min(prompt.len() - 1);
        if self.snap.mark > 0 && self.snap.mark <= limit { self.snap.mark } else { 0 }
    }
}

/// How a request starts on its lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Begin {
    /// a new sequence from position 0 (`Model::reset`)
    Reset,
    /// `Model::snap_restore(lane, mark, slot)`; prefill from `mark`
    Restore { mark: usize, slot: usize, draft: Option<u64> },
}

pub struct PCache {
    pub on: bool,
    /// periodic marks; 0 = only the prompt-end mark
    pub every: usize,
    pub lanes: Vec<LaneCache>,
    /// snapshot slots at most (lanes and parked entries together)
    pub max_slots: usize,
    free: Vec<usize>,
    next_slot: usize,
    /// least recently used first
    pub parked: VecDeque<Parked>,
    pub park_limit: usize,
    next_id: usize,
}

impl PCache {
    pub fn new(on: bool, every: usize, lanes: usize, max_slots: usize, park_limit: usize) -> PCache {
        PCache { on, every, lanes: (0..lanes).map(|_| LaneCache::default()).collect(), max_slots: max_slots.max(2 * lanes), free: vec![],
            next_slot: 0, parked: VecDeque::new(), park_limit, next_id: 0 }
    }

    /// Snapshot slots in use (lanes + parked).
    pub fn slots_used(&self) -> usize {
        self.next_slot - self.free.len()
    }

    pub fn parked_bytes(&self) -> usize {
        self.parked.iter().map(|p| p.bytes).sum()
    }

    /// The resume point `prompt` gets on `lane` (0 = none).
    pub fn resume_point(&self, lane: usize, prompt: &[u32]) -> usize {
        if self.on { self.lanes[lane].resume_point(prompt) } else { 0 }
    }

    /// The parked conversation `prompt` resumes furthest from: (index in `parked`, mark).
    pub fn best_parked(&self, prompt: &[u32]) -> Option<(usize, usize)> {
        if !self.on {
            return None;
        }
        self.parked.iter().enumerate().map(|(i, p)| (i, p.resume_point(prompt))).filter(|&(_, m)| m > 0).max_by_key(|&(i, m)| (m, i))
    }

    /// Start `prompt` on `lane` (its cache as left by the last request, or a parked entry given back with `unparked`).
    pub fn begin(&mut self, lane: usize, prompt: &[u32]) -> Begin {
        let pick = if self.on { self.lanes[lane].pick(prompt) } else { None };
        let lc = &mut self.lanes[lane];
        let b = match pick {
            Some(i) => {
                for s in lc.snaps.drain(i + 1..) {
                    self.free.push(s.slot);
                }
                let s = lc.snaps[i];
                Begin::Restore { mark: s.mark, slot: s.slot, draft: s.draft }
            }
            None => {
                for s in lc.snaps.drain(..) {
                    self.free.push(s.slot);
                }
                Begin::Reset
            }
        };
        lc.toks = prompt.to_vec();
        b
    }

    /// Forget a lane's conversation (its K / V was released).
    pub fn clear(&mut self, lane: usize) {
        let lc = &mut self.lanes[lane];
        for s in lc.snaps.drain(..) {
            self.free.push(s.slot);
        }
        lc.toks.clear();
    }

    /// Marks of a prefill of `n` prompt tokens from position `from`.
    pub fn marks(&self, from: usize, n: usize) -> Vec<usize> {
        let mut v = vec![];
        if !self.on || n == 0 {
            return v;
        }
        if self.every > 0 {
            let mut m = (from / self.every + 1) * self.every;
            while m < n - 1 {
                v.push(m);
                m += self.every;
            }
        }
        if n - 1 > from {
            v.push(n - 1);
        }
        v
    }

    /// A slot for a new snapshot of `lane`: a free one, a new one below the limit, else one of the lane's own snapshots
    /// is evicted (the one whose removal leaves the smallest gap between marks; never the newest), else the least recently
    /// parked entry's (returned in `dropped` so its K / V is released too). None: no room.
    pub fn take_slot(&mut self, lane: usize, dropped: &mut Vec<usize>) -> Option<usize> {
        if let Some(s) = self.free.pop() {
            return Some(s);
        }
        if self.next_slot < self.max_slots {
            self.next_slot += 1;
            return Some(self.next_slot - 1);
        }
        let lc = &mut self.lanes[lane];
        if lc.snaps.len() > 1 {
            let mut best = (usize::MAX, 0usize);
            for i in 0..lc.snaps.len() - 1 {
                let prev = if i == 0 { 0 } else { lc.snaps[i - 1].mark };
                let gap = lc.snaps[i + 1].mark - prev;
                if gap < best.0 {
                    best = (gap, i);
                }
            }
            return Some(lc.snaps.remove(best.1).slot);
        }
        let p = self.parked.pop_front()?;
        dropped.push(p.id);
        Some(p.snap.slot)
    }

    pub fn push_snap(&mut self, lane: usize, mark: usize, slot: usize, draft: Option<u64>) {
        let lc = &mut self.lanes[lane];
        debug_assert!(lc.snaps.last().is_none_or(|s| s.mark < mark));
        lc.snaps.push(Snap { mark, slot, draft });
    }

    /// The lane gives up its conversation: its newest snapshot goes to the park pool with `bytes` of K / V (the caller then
    /// runs `Model::park(lane, id)`). Least recently parked entries are dropped (their ids in `dropped`, for
    /// `Model::park_drop`) to keep the pool within its limit. None: nothing worth parking (no snapshot, parking off, or
    /// larger than the whole pool): the caller resets the lane instead.
    pub fn park(&mut self, lane: usize, bytes: usize, dropped: &mut Vec<usize>) -> Option<usize> {
        let lc = &mut self.lanes[lane];
        if !self.on || lc.snaps.is_empty() || bytes > self.park_limit || bytes == 0 {
            self.clear(lane);
            return None;
        }
        let snap = lc.snaps.pop().unwrap();
        let toks = std::mem::take(&mut lc.toks);
        self.clear(lane);
        while self.parked_bytes() + bytes > self.park_limit {
            let p = self.parked.pop_front().unwrap();
            self.free.push(p.snap.slot);
            dropped.push(p.id);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.parked.push_back(Parked { id, toks, snap, bytes });
        Some(id)
    }

    /// Take parked entry `i` out of the pool (before the lane that will hold it gives up its own conversation, which may
    /// park it and drop older entries).
    pub fn take_parked(&mut self, i: usize) -> Parked {
        self.parked.remove(i).unwrap()
    }

    /// The lane (cleared or parked) takes conversation `p` (the caller runs `Model::unpark(lane, p.id)`): returns
    /// (id, mark, slot).
    pub fn adopt(&mut self, lane: usize, p: Parked) -> (usize, usize, usize) {
        self.clear(lane);
        let lc = &mut self.lanes[lane];
        lc.toks = p.toks;
        lc.snaps.push(p.snap);
        (p.id, p.snap.mark, p.snap.slot)
    }

    /// Drop the least recently parked entry (memory pressure): its id, or None when the pool is empty.
    pub fn drop_oldest_parked(&mut self) -> Option<usize> {
        let p = self.parked.pop_front()?;
        self.free.push(p.snap.slot);
        Some(p.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_and_resume() {
        let mut pc = PCache::new(true, 8, 2, 8, 1000);
        assert_eq!(pc.marks(0, 20), vec![8, 16, 19]);
        assert_eq!(pc.marks(16, 20), vec![19]);
        assert_eq!(pc.marks(19, 20), Vec::<usize>::new());
        let p1: Vec<u32> = (0..20).collect();
        assert_eq!(pc.begin(0, &p1), Begin::Reset);
        let mut d = vec![];
        for m in pc.marks(0, 20) {
            let s = pc.take_slot(0, &mut d).unwrap();
            pc.push_snap(0, m, s, None);
        }
        // next turn: the whole prompt + more
        let mut p2 = p1.clone();
        p2.extend(100..110);
        assert_eq!(pc.resume_point(0, &p2), 19);
        assert_eq!(pc.resume_point(1, &p2), 0);
        // identical prompt: the last row is recomputed
        assert_eq!(pc.resume_point(0, &p1), 19);
        // differs at 10: the mark at 8
        let mut p3 = p1.clone();
        p3[10] = 999;
        assert_eq!(pc.resume_point(0, &p3), 8);
        assert_eq!(pc.begin(0, &p3), Begin::Restore { mark: 8, slot: 0, draft: None });
        assert_eq!(pc.lanes[0].snaps.len(), 1);
        assert_eq!(pc.slots_used(), 1);
        // off
        let mut off = PCache::new(false, 8, 1, 8, 0);
        assert!(off.marks(0, 20).is_empty());
        assert_eq!(off.begin(0, &p1), Begin::Reset);
    }

    #[test]
    fn slots_evict_and_park() {
        let mut pc = PCache::new(true, 4, 1, 3, 100);
        assert_eq!(pc.max_slots, 3);
        let p: Vec<u32> = (0..30).collect();
        pc.begin(0, &p);
        let mut d = vec![];
        for m in pc.marks(0, 30) {
            let s = pc.take_slot(0, &mut d).unwrap();
            pc.push_snap(0, m, s, None);
        }
        // 4, 8, ..., 28, 29 through 3 slots: the newest is always kept
        assert_eq!(pc.lanes[0].snaps.len(), 3);
        assert_eq!(pc.lanes[0].snaps.last().unwrap().mark, 29);
        assert!(d.is_empty());
        // park it: the newest snapshot moves, the rest are freed
        let id = pc.park(0, 60, &mut d).unwrap();
        assert_eq!(pc.parked.len(), 1);
        assert_eq!(pc.slots_used(), 1);
        assert!(pc.lanes[0].toks.is_empty());
        let mut q = p.clone();
        q.push(77);
        assert_eq!(pc.best_parked(&q), Some((0, 29)));
        // a second conversation parked over the limit drops the first
        let p2: Vec<u32> = (500..520).collect();
        pc.begin(0, &p2);
        let s = pc.take_slot(0, &mut d).unwrap();
        pc.push_snap(0, 19, s, None);
        let id2 = pc.park(0, 60, &mut d).unwrap();
        assert_eq!(d, vec![id]);
        assert_eq!(pc.parked.len(), 1);
        let e = pc.take_parked(0);
        let (gid, mark, _) = pc.adopt(0, e);
        assert_eq!((gid, mark), (id2, 19));
        assert_eq!(pc.resume_point(0, &[p2.clone(), vec![1]].concat()), 19);
        // too big for the pool: not parked
        let mut d2 = vec![];
        assert_eq!(pc.park(0, 1000, &mut d2), None);
        assert!(pc.lanes[0].snaps.is_empty());
    }
}
