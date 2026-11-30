//! Placement: a chain of cards, each with a range of layers (cuts on full-indexer layers, so no top-k list crosses a
//! card), the routed experts of the model's card pool on their layer's card as far as they fit, the rest in RAM.
use crate::cfg::Cfg;
use fe_tq::model::Entry;
use std::ops::Range;

pub struct Plan {
    /// Layers of each card.
    pub ranges: Vec<Range<usize>>,
    /// `on_card[layer][expert]`.
    pub on_card: Vec<Vec<bool>>,
    /// Bytes each card needs (weights, K/V, experts, workspace).
    pub need: Vec<u64>,
    /// Expert bytes of each card.
    pub card_experts: Vec<u64>,
    /// Card-pool expert bytes that went to RAM, and all RAM expert bytes.
    pub demoted: u64,
    pub ram: u64,
}

/// What forces the pool choice of the model folder (tests of executor independence).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Force {
    None,
    Cpu,
    Card,
}

/// `nl`: layers in use (the first `nl` of the model). `base[l]`: bytes of layer l's non-expert tensors.
/// `experts[l]`: the layer's index (empty for a dense layer). `budget[c]`: bytes card c may use.
/// `cuts`: the first layer of every card but the first, when the caller fixes the split.
/// `fixed`: workspace bytes a card, `head`: bytes of the output head (last card), `ctx`: context cells.
pub fn plan(cfg: &Cfg, nl: usize, base: &[u64], experts: &[Vec<Entry>], budget: &[u64], fixed: u64, head: u64, ctx: usize,
    force: Force, cuts: Option<&[usize]>, extra: &[u64]) -> Plan {
    let nc = budget.len();
    let pool = |e: &Entry| match force {
        Force::None => !e.ram,
        Force::Cpu => false,
        Force::Card => true,
    };
    let lay_fixed: Vec<u64> = (0..nl).map(|l| base[l] + (ctx * cfg.kv_bytes(l)) as u64).collect();
    let lay_exp: Vec<u64> = (0..nl).map(|l| experts[l].iter().filter(|e| pool(e)).map(|e| e.bytes).sum()).collect();
    let cuts_ok: Vec<usize> = (1..nl).filter(|&l| cfg.full[l]).collect();
    let need_of = |c: usize, r: &Range<usize>, last: bool| -> (u64, u64) {
        let f: u64 = r.clone().map(|l| lay_fixed[l]).sum::<u64>() + fixed + extra.get(c).copied().unwrap_or(0) + if last { head } else { 0 };
        (f, r.clone().map(|l| lay_exp[l]).sum())
    };
    // every way to cut the layers into nc ranges; least overflow, then the smallest largest fill
    let mut best: Option<(u64, f64, Vec<Range<usize>>)> = None;
    let mut cur: Vec<usize> = Vec::new();
    fn rec(k: usize, from: usize, cuts_ok: &[usize], cur: &mut Vec<usize>, visit: &mut dyn FnMut(&[usize])) {
        if k == 0 {
            visit(cur);
            return;
        }
        for (i, &c) in cuts_ok.iter().enumerate().skip(from) {
            cur.push(c);
            rec(k - 1, i + 1, cuts_ok, cur, visit);
            cur.pop();
        }
    }
    let mut visit = |cuts: &[usize]| {
        let mut ranges = Vec::with_capacity(nc);
        let mut a = 0;
        for &c in cuts {
            ranges.push(a..c);
            a = c;
        }
        ranges.push(a..nl);
        let (mut over, mut fill) = (0u64, 0f64);
        for (c, r) in ranges.iter().enumerate() {
            let (f, e) = need_of(c, r, c == nc - 1);
            over += (f + e).saturating_sub(budget[c]);
            if f > budget[c] {
                over += 1 << 50;
            }
            fill = fill.max((f + e) as f64 / budget[c] as f64);
        }
        if best.as_ref().is_none_or(|b| (over, fill) < (b.0, b.1)) {
            best = Some((over, fill, ranges));
        }
    };
    if let Some(c) = cuts {
        // given cuts: one fewer than the cards, rising, each a full-indexer layer
        // GLM_ANY_CUTS=1 (tests on a few layers, positions below 2,048 only): a cut may fall on any layer
        let any = std::env::var("GLM_ANY_CUTS").is_ok_and(|v| v == "1");
        assert!(c.len() == nc - 1 && c.windows(2).all(|w| w[0] < w[1]) && c.iter().all(|l| (any && *l > 0 && *l < nl) || cuts_ok.contains(l)),
            "cuts {c:?}: need {} rising full-indexer layers below {nl}", nc - 1);
        visit(c);
    } else if nc == 1 || cuts_ok.len() < nc - 1 {
        visit(&[]);
    } else {
        rec(nc - 1, 0, &cuts_ok, &mut cur, &mut visit);
    }
    let ranges = best.map(|b| b.2).unwrap_or_else(|| vec![0..nl]);
    let nc = ranges.len();
    let mut on_card: Vec<Vec<bool>> = (0..nl).map(|l| experts[l].iter().map(pool).collect()).collect();
    let (mut need, mut card_experts, mut demoted) = (vec![0u64; nc], vec![0u64; nc], 0u64);
    for (c, r) in ranges.iter().enumerate() {
        let (f, mut e) = need_of(c, r, c == nc - 1);
        // coldest card experts leave first
        let mut cand: Vec<(f64, usize, usize)> = Vec::new();
        for l in r.clone() {
            for (i, x) in experts[l].iter().enumerate() {
                if on_card[l][i] {
                    cand.push((x.picks / x.bytes as f64, l, i));
                }
            }
        }
        cand.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (_, l, i) in cand {
            if f + e <= budget[c.min(budget.len() - 1)] {
                break;
            }
            on_card[l][i] = false;
            e -= experts[l][i].bytes;
            demoted += experts[l][i].bytes;
        }
        need[c] = f + e;
        card_experts[c] = e;
    }
    let ram = (0..nl).map(|l| experts[l].iter().zip(&on_card[l]).filter(|(_, c)| !**c).map(|(e, _)| e.bytes).sum::<u64>()).sum();
    Plan { ranges, on_card, need, card_experts, demoted, ram }
}
