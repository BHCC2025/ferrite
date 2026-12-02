//! What each rank reads of the checkpoint: for every tensor, the rule's byte spans on that rank (relative to the
//! tensor's data), and the totals per group.
use crate::config::InksConfig;
use crate::map::{Entry, Group, Rule};
use crate::split::{exl3_part_sharded, exl3_spans, inkling_small_split, linear_shape, share, Linear};
use crate::st::{MultiSt, Span, TensorInfo};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, HashMap};

/// How one rank holds one tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// a slice; the ranks' slices are disjoint and cover the tensor
    Shard,
    /// the whole tensor
    Whole,
    /// not loaded on this rank
    Skip,
}

#[derive(Clone, Debug)]
pub struct Piece {
    pub how: How,
    pub spans: Vec<Span>,
}

impl Piece {
    pub fn bytes(&self) -> u64 {
        self.spans.iter().map(Span::bytes).sum()
    }
}

/// The spans of a bf16 / f32 tensor under a dim rule.
fn dense_piece(info: &TensorInfo, rule: Rule, rank: usize, world: usize) -> Result<Piece> {
    let es = info.dtype.size() as u64;
    let whole = || Piece { how: How::Whole, spans: vec![Span::range(0, info.bytes)] };
    Ok(match rule {
        Rule::Replicate => whole(),
        Rule::Rank0 if rank == 0 => whole(),
        Rule::Rank0 => Piece { how: How::Skip, spans: vec![] },
        _ if world == 1 => whole(),
        Rule::Dim0 => {
            let rows = info.shape[0];
            let row = info.bytes / rows as u64;
            let (a, b) = share(rows, 0, rank, world, 1)?;
            Piece { how: How::Shard, spans: vec![Span::range(a as u64 * row, (b - a) as u64 * row)] }
        }
        Rule::LastDim => {
            ensure!(info.shape.len() == 2, "last-dim split of {:?}", info.shape);
            let (r, cols) = (info.shape[0] as u64, info.shape[1]);
            let (a, b) = share(cols, 0, rank, world, 1)?;
            Piece { how: How::Shard, spans: vec![Span { off: a as u64 * es, len: (b - a) as u64 * es, stride: cols as u64 * es, count: r }] }
        }
        Rule::Exl3(..) => unreachable!(),
    })
}

/// The piece of tensor `name` that rank `rank` of `world` loads; `head_rows` is the output head's padded
/// vocabulary (the rows of `unembed_q.svh`).
pub fn piece(c: &InksConfig, name: &str, info: &TensorInfo, en: &Entry, head_rows: usize, rank: usize, world: usize) -> Result<Piece> {
    match en.rule {
        Rule::Exl3(lin, part) => {
            let (k, mut n) = linear_shape(&c.text, lin)?;
            if lin == Linear::Head {
                n = head_rows;
            }
            let base = name.rsplit_once('.').map(|x| x.0).unwrap_or(name);
            let sp = inkling_small_split(&c.text, base, k, n, rank, world).with_context(|| name.to_string())?;
            let how = if exl3_part_sharded(part, &sp) { How::Shard } else { How::Whole };
            Ok(Piece { how, spans: exl3_spans(part, &info.shape, &sp)? })
        }
        r => dense_piece(info, r, rank, world).with_context(|| name.to_string()),
    }
}

/// One rank's whole plan.
pub struct RankPlan {
    pub rank: usize,
    pub world: usize,
    pub pieces: HashMap<String, Piece>,
    /// bytes per group
    pub bytes: BTreeMap<Group, u64>,
}

impl RankPlan {
    pub fn build(c: &InksConfig, st: &MultiSt, map: &HashMap<String, Entry>, rank: usize, world: usize) -> Result<RankPlan> {
        let mut pieces = HashMap::with_capacity(map.len());
        let mut bytes = BTreeMap::new();
        let head_rows = st.info("model.llm.unembed_q.svh")?.shape[0];
        for (name, en) in map {
            let info = st.info(name)?;
            let p = piece(c, name, info, en, head_rows, rank, world)?;
            for s in &p.spans {
                ensure!(s.count == 0 || s.off + (s.count - 1) * s.stride + s.len <= info.bytes, "{name}: span past the end");
            }
            *bytes.entry(en.group).or_insert(0) += p.bytes();
            pieces.insert(name.clone(), p);
        }
        Ok(RankPlan { rank, world, pieces, bytes })
    }
    pub fn total(&self) -> u64 {
        self.bytes.values().sum()
    }
    pub fn gib(&self, g: Group) -> f64 {
        *self.bytes.get(&g).unwrap_or(&0) as f64 / (1u64 << 30) as f64
    }
}

/// Every tensor of `st` assigned on every rank: Whole on all ranks (or rank 0 only, Skip elsewhere), or Shard on all
/// ranks with the ranks' runs tiling the tensor's bytes exactly once. Returns the number of sharded tensors.
pub fn check_partition(st: &MultiSt, plans: &[RankPlan]) -> Result<usize> {
    let mut sharded = 0;
    for (name, info) in &st.tensors {
        let ps: Vec<&Piece> = plans.iter().map(|p| p.pieces.get(name).with_context(|| format!("{name}: no piece on rank {}", p.rank))).collect::<Result<_>>()?;
        let hows: Vec<How> = ps.iter().map(|p| p.how).collect();
        if hows.iter().all(|&h| h == How::Shard) {
            sharded += 1;
            let mut runs: Vec<(u64, u64)> = ps.iter().flat_map(|p| p.spans.iter().flat_map(|s| s.runs().collect::<Vec<_>>())).collect();
            runs.sort_unstable();
            let mut at = 0;
            for (o, l) in runs {
                ensure!(o == at, "{name}: ranks leave a gap or overlap at byte {at} ({o})");
                at = o + l;
            }
            ensure!(at == info.bytes, "{name}: ranks cover {at} of {} bytes", info.bytes);
        } else {
            ensure!(hows.iter().all(|&h| h != How::Shard), "{name}: sharded on some ranks only ({hows:?})");
            ensure!(hows.contains(&How::Whole), "{name}: loaded on no rank");
            for p in ps.iter().filter(|p| p.how == How::Whole) {
                ensure!(p.spans == vec![Span::range(0, info.bytes)], "{name}: whole but spans {:?}", p.spans);
            }
        }
    }
    Ok(sharded)
}
