//! The two-rank split of Inkling-2-Small (PLAN-INKLING-SMALL-TP2 section 3), as pure functions of the config.
//!
//! - Attention by whole KV groups: rank r keeps query heads [q/w r, q/w (r+1)) and KV heads [kv/w r, ..) (24 and 4
//!   at TP2, GQA 6 on both ranks): column strips of `wqgkv` (= [wq | gate | wk | wv]), `wqg` (= [wq | gate]), `wk`,
//!   `wv`; `wo` input rows [3072 r, +3072); and the per-head small tensors (sinks, clip scales, `wr_du` rows, K/V
//!   conv channels and dynamic-tap rows).
//! - Experts width-split (TP inside every expert): gate / up output columns [1152 r, +1152), down input rows.
//! - Output head by vocabulary: columns [100608 r, +100608) of the 201,216 padded rows.
//! - Everything after the reduce is replicated (router, norms, short convs of the residual, attention-residual
//!   queries, embedding); the vision tower is on rank 0 only.
//!
//! Not yet checked by decoding: the column order of the fused `wqgkv` / `wqg` as plain concatenated segments (the
//! pack README says the sliding layers' query, gate, key and value projections form one tensor; the widths
//! 6144 + 6144 + 1024 + 1024 = 14336 fit). WP1 / WP4 confirm it by decoding a rank's strip against the source.
//!
//! An EXL3 linear `y = x W` is stored as `diag(suh) H_k What H_n diag(svh)`: a cut at 128 columns slices `svh` and
//! the trellis tile columns, a cut at 128 rows slices `suh` and the tile rows; the other vector stays whole.
use crate::config::TextCfg;
use crate::st::Span;
use anyhow::{bail, ensure, Context, Result};

/// What rank `r` of `world` keeps of an EXL3 linear: fe-exl3's type (one definition for the loader, fe-moe and the
/// byte plan).
pub use fe_exl3::tp::Split;

/// The rank's share [rank len / world, (rank + 1) len / world) of a length, shifted by `off`; refused unless it is
/// whole and (with `align`) a multiple of `align`.
pub fn share(len: usize, off: usize, rank: usize, world: usize, align: usize) -> Result<(usize, usize)> {
    ensure!(world > 0 && rank < world, "rank {rank} of {world}");
    ensure!(len % world == 0, "{len} does not split into {world}");
    let w = len / world;
    ensure!(align <= 1 || (w % align == 0 && off % align == 0), "share {w} at {off} is not {align}-aligned");
    Ok((off + rank * w, off + (rank + 1) * w))
}

/// Parsed name of an EXL3 linear's base (`<base>.trellis` / `.suh` / `.svh` / `.mul1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Linear {
    /// `model.llm.layers.L.attn.{wqgkv,wqg,wk,wv,wo}`
    Attn { layer: usize, which: AttnLin },
    /// `model.llm.layers.L.mlp.experts.E.{gate,up,down}_proj`
    Expert { layer: usize, expert: usize, proj: Proj },
    /// `model.llm.unembed_q`
    Head,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnLin {
    Wqgkv,
    Wqg,
    Wk,
    Wv,
    Wo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Gate,
    Up,
    Down,
}

impl Linear {
    pub fn parse(base: &str) -> Option<Linear> {
        if base == "model.llm.unembed_q" {
            return Some(Linear::Head);
        }
        let rest = base.strip_prefix("model.llm.layers.")?;
        let (l, rest) = rest.split_once('.')?;
        let layer: usize = l.parse().ok()?;
        if let Some(w) = rest.strip_prefix("attn.") {
            let which = match w {
                "wqgkv" => AttnLin::Wqgkv,
                "wqg" => AttnLin::Wqg,
                "wk" => AttnLin::Wk,
                "wv" => AttnLin::Wv,
                "wo" => AttnLin::Wo,
                _ => return None,
            };
            return Some(Linear::Attn { layer, which });
        }
        let rest = rest.strip_prefix("mlp.experts.")?;
        let (e, p) = rest.split_once('.')?;
        let proj = match p {
            "gate_proj" => Proj::Gate,
            "up_proj" => Proj::Up,
            "down_proj" => Proj::Down,
            _ => return None,
        };
        Some(Linear::Expert { layer, expert: e.parse().ok()?, proj })
    }
}

/// The expected [k, n] of an EXL3 linear (`n` of the head is checked by the map: it is padded).
pub fn linear_shape(t: &TextCfg, lin: Linear) -> Result<(usize, usize)> {
    let (q, kv) = (t.q_width(), t.kv_width());
    Ok(match lin {
        Linear::Attn { layer, which } => {
            let g = t.is_global(layer);
            match which {
                AttnLin::Wqgkv if !g => (t.hidden, 2 * q + 2 * kv),
                AttnLin::Wqg if g => (t.hidden, 2 * q),
                AttnLin::Wk | AttnLin::Wv if g => (t.hidden, kv),
                AttnLin::Wo => (q, t.hidden),
                _ => bail!("layer {layer} ({}): {which:?} does not belong to this kind of layer", if g { "global" } else { "sliding" }),
            }
        }
        Linear::Expert { proj: Proj::Down, .. } => (t.inter, t.hidden),
        Linear::Expert { .. } => (t.hidden, t.inter),
        Linear::Head => (t.hidden, t.vocab),
    })
}

/// What rank `rank` of `world` keeps of the EXL3 linear `base` ([k, n]): `fe_exl3::tp::inkling_small_split` (the one
/// implementation of the cuts), after checking that this config has the geometry that function is written for and
/// that every cut is a whole share on 128 boundaries.
pub fn inkling_small_split(t: &TextCfg, base: &str, k: usize, n: usize, rank: usize, world: usize) -> Result<Split> {
    ensure!(world > 0 && rank < world, "rank {rank} of {world}");
    let Some(lin) = Linear::parse(base) else { bail!("{base}: not an EXL3 linear of Inkling-2-Small") };
    ensure!(
        t.q_width() == fe_exl3::tp::INKS_Q && t.kv_width() == fe_exl3::tp::INKS_KV,
        "fe-exl3's Inkling split is written for {} q / {} kv columns, this config has {} / {}",
        fe_exl3::tp::INKS_Q, fe_exl3::tp::INKS_KV, t.q_width(), t.kv_width()
    );
    if world > 1 {
        ensure!(t.kv_heads % world == 0, "{} KV heads do not split into {world}", t.kv_heads);
        let (ek, en) = linear_shape(t, lin)?;
        match lin {
            Linear::Head => ensure!(k == ek && n >= en, "{base}: {k}x{n}"),
            _ => ensure!((k, n) == (ek, en), "{base}: {k}x{n}, expected {ek}x{en}"),
        }
    }
    let sp = fe_exl3::tp::inkling_small_split(base, k, n, rank, world).with_context(|| format!("{base}: no split for rank {rank} of {world}"))?;
    let cuts: Vec<usize> = match &sp {
        Split::Cols(r) => r.iter().flat_map(|&(a, b)| [a, b]).collect(),
        Split::Rows(a, b) => vec![*a, *b],
        Split::Replicate => vec![],
    };
    ensure!(cuts.iter().all(|c| c % 128 == 0), "{base}: cuts {sp:?} not 128-aligned");
    Ok(sp)
}

/// One stored part of an EXL3 linear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl3Part {
    Trellis,
    Suh,
    Svh,
    Mul1,
}

impl Exl3Part {
    pub fn parse(leaf: &str) -> Option<Exl3Part> {
        Some(match leaf {
            "trellis" => Exl3Part::Trellis,
            "suh" => Exl3Part::Suh,
            "svh" => Exl3Part::Svh,
            "mul1" => Exl3Part::Mul1,
            _ => return None,
        })
    }
}

/// Byte spans (relative to the tensor's data) of `part` that a rank keeps under `split`. `shape` is the part's
/// stored shape: trellis [k/16, n/16, 16 bits] int16, suh [k] / svh [n] fp16, mul1 [] int32.
pub fn exl3_spans(part: Exl3Part, shape: &[usize], split: &Split) -> Result<Vec<Span>> {
    let whole = |bytes: usize| vec![Span::range(0, bytes as u64)];
    Ok(match (part, split) {
        (Exl3Part::Mul1, _) => whole(4),
        (Exl3Part::Trellis, _) => {
            ensure!(shape.len() == 3, "trellis shape {shape:?}");
            let (kt, nt, w) = (shape[0], shape[1], shape[2]);
            let tile = (w * 2) as u64;
            match split {
                Split::Replicate => whole(kt * nt * w * 2),
                Split::Rows(a, b) => {
                    ensure!(a % 16 == 0 && b % 16 == 0 && *b <= kt * 16 && a < b, "rows {a}..{b} of {}", kt * 16);
                    vec![Span::range((a / 16 * nt) as u64 * tile, ((b - a) / 16 * nt) as u64 * tile)]
                }
                Split::Cols(cs) => cs
                    .iter()
                    .map(|&(a, b)| {
                        ensure!(a % 16 == 0 && b % 16 == 0 && b <= nt * 16 && a < b, "cols {a}..{b} of {}", nt * 16);
                        Ok(Span { off: (a / 16) as u64 * tile, len: ((b - a) / 16) as u64 * tile, stride: nt as u64 * tile, count: kt as u64 })
                    })
                    .collect::<Result<_>>()?,
            }
        }
        (Exl3Part::Suh | Exl3Part::Svh, _) => {
            ensure!(shape.len() == 1, "{part:?} shape {shape:?}");
            let len = shape[0];
            let cut = match (part, split) {
                (Exl3Part::Suh, Split::Rows(a, b)) => Some(vec![(*a, *b)]),
                (Exl3Part::Svh, Split::Cols(cs)) => Some(cs.clone()),
                _ => None,
            };
            match cut {
                None => whole(len * 2),
                Some(cs) => cs
                    .iter()
                    .map(|&(a, b)| {
                        ensure!(a < b && b <= len, "{part:?} {a}..{b} of {len}");
                        Ok(Span::range(a as u64 * 2, (b - a) as u64 * 2))
                    })
                    .collect::<Result<_>>()?,
            }
        }
    })
}

/// Is the part sharded (only a slice kept) under `split`, or kept whole on every rank?
pub fn exl3_part_sharded(part: Exl3Part, split: &Split) -> bool {
    matches!(
        (part, split),
        (Exl3Part::Trellis, Split::Rows(..) | Split::Cols(_)) | (Exl3Part::Suh, Split::Rows(..)) | (Exl3Part::Svh, Split::Cols(_))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::InksConfig;

    fn t() -> TextCfg {
        InksConfig::from_str(include_str!("../fixtures/orig-885d78bf-config.json")).unwrap().text
    }

    #[test]
    fn plan_cuts_at_tp2() {
        let t = t();
        let r = |b: &str, k, n, rank| inkling_small_split(&t, b, k, n, rank, 2).unwrap();
        // sliding: [wq 6144 | gate 6144 | wk 1024 | wv 1024]
        assert_eq!(
            r("model.llm.layers.0.attn.wqgkv", 4608, 14336, 1),
            Split::Cols(vec![(3072, 6144), (9216, 12288), (12800, 13312), (13824, 14336)])
        );
        assert_eq!(r("model.llm.layers.0.attn.wqgkv", 4608, 14336, 0), Split::Cols(vec![(0, 3072), (6144, 9216), (12288, 12800), (13312, 13824)]));
        assert_eq!(r("model.llm.layers.5.attn.wqg", 4608, 12288, 1), Split::Cols(vec![(3072, 6144), (9216, 12288)]));
        assert_eq!(r("model.llm.layers.5.attn.wk", 4608, 1024, 1), Split::Cols(vec![(512, 1024)]));
        assert_eq!(r("model.llm.layers.47.attn.wo", 6144, 4608, 1), Split::Rows(3072, 6144));
        assert_eq!(r("model.llm.layers.3.mlp.experts.383.gate_proj", 4608, 2304, 1), Split::Cols(vec![(1152, 2304)]));
        assert_eq!(r("model.llm.layers.3.mlp.experts.0.up_proj", 4608, 2304, 0), Split::Cols(vec![(0, 1152)]));
        assert_eq!(r("model.llm.layers.3.mlp.experts.7.down_proj", 2304, 4608, 1), Split::Rows(1152, 2304));
        assert_eq!(r("model.llm.unembed_q", 4608, 201216, 1), Split::Cols(vec![(100608, 201216)]));
        assert_eq!(inkling_small_split(&t, "model.llm.layers.0.attn.wo", 6144, 4608, 0, 1).unwrap(), Split::Replicate);
        // the unpadded 201,024 rows do not split at 128
        assert!(inkling_small_split(&t, "model.llm.unembed_q", 4608, 201024, 0, 2).is_err());
        assert!(inkling_small_split(&t, "model.llm.layers.0.attn.wq", 4608, 6144, 0, 2).is_err());
        assert!(inkling_small_split(&t, "model.llm.layers.0.attn.wo", 6144, 4608, 0, 3).is_err());
        // 4 ranks: 2 KV heads (256 columns) a rank cut at 128, but 576 expert columns a rank do not
        assert_eq!(inkling_small_split(&t, "model.llm.layers.5.attn.wv", 4608, 1024, 3, 4).unwrap(), Split::Cols(vec![(768, 1024)]));
        assert!(inkling_small_split(&t, "model.llm.layers.1.mlp.experts.1.gate_proj", 4608, 2304, 3, 4).is_err());
        let ls = |b: &str| linear_shape(&t, Linear::parse(b).unwrap()).unwrap();
        assert_eq!(ls("model.llm.layers.0.attn.wqgkv"), (4608, 14336));
        assert_eq!(ls("model.llm.layers.11.attn.wqg"), (4608, 12288));
        assert_eq!(ls("model.llm.layers.11.attn.wv"), (4608, 1024));
        assert_eq!(ls("model.llm.layers.12.attn.wo"), (6144, 4608));
        assert_eq!(ls("model.llm.layers.1.mlp.experts.5.down_proj"), (2304, 4608));
        assert_eq!(ls("model.llm.unembed_q"), (4608, 201024));
        assert!(linear_shape(&t, Linear::parse("model.llm.layers.5.attn.wqgkv").unwrap()).is_err());
        assert!(linear_shape(&t, Linear::parse("model.llm.layers.4.attn.wk").unwrap()).is_err());
    }

    /// Every byte of each part goes to exactly one rank (sharded parts) or to both (whole parts).
    #[test]
    fn spans_partition_each_part() {
        let t = t();
        for (base, k, n, w) in [
            ("model.llm.layers.0.attn.wqgkv", 4608, 14336, 96),
            ("model.llm.layers.11.attn.wqg", 4608, 12288, 96),
            ("model.llm.layers.11.attn.wv", 4608, 1024, 96),
            ("model.llm.layers.2.attn.wo", 6144, 4608, 96),
            ("model.llm.layers.2.mlp.experts.9.gate_proj", 4608, 2304, 24),
            ("model.llm.layers.2.mlp.experts.9.down_proj", 2304, 4608, 40),
            ("model.llm.unembed_q", 4608, 201216, 128),
        ] {
            for (part, shape) in [
                (Exl3Part::Trellis, vec![k / 16, n / 16, w]),
                (Exl3Part::Suh, vec![k]),
                (Exl3Part::Svh, vec![n]),
                (Exl3Part::Mul1, vec![]),
            ] {
                let full = match part {
                    Exl3Part::Trellis => (k / 16 * n / 16 * w * 2) as u64,
                    Exl3Part::Suh => (k * 2) as u64,
                    Exl3Part::Svh => (n * 2) as u64,
                    Exl3Part::Mul1 => 4,
                };
                let mut runs = Vec::new();
                let mut sharded = None;
                for rank in 0..2 {
                    let sp = inkling_small_split(&t, base, k, n, rank, 2).unwrap();
                    let sh = exl3_part_sharded(part, &sp);
                    assert!(sharded.is_none() || sharded == Some(sh));
                    sharded = Some(sh);
                    let spans = exl3_spans(part, &shape, &sp).unwrap();
                    let got: u64 = spans.iter().map(|s| s.bytes()).sum();
                    if sh {
                        assert_eq!(got * 2, full, "{base} {part:?}");
                        for s in &spans {
                            runs.extend(s.runs());
                        }
                    } else {
                        assert_eq!(got, full, "{base} {part:?}");
                    }
                }
                if sharded == Some(true) {
                    runs.sort();
                    let mut at = 0;
                    for (o, l) in runs {
                        assert_eq!(o, at, "{base} {part:?}: gap or overlap");
                        at = o + l;
                    }
                    assert_eq!(at, full);
                }
            }
        }
    }
}
