//! The canonical two-rank split of Qwen3.5 (qwen3_5) EXL3 linears, by attention / GDN head and MLP column, so
//! each rank owns whole heads (its KV cache, GDN state and conv channels) and needs one reduction after each
//! of o_proj / linear_attn.out_proj / mlp.down_proj, plus a logits gather after lm_head. DeepSeek-V4.1's and
//! Inkling-2-Small's splits below.

/// What rank `r` of `world` keeps of a linear.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Split {
    /// output columns, concatenated in order (each range 128-aligned)
    Cols(Vec<(usize, usize)>),
    /// input rows k0..k1 (the rank's partial is summed over the ranks)
    Rows(usize, usize),
    /// the whole tensor on every rank
    Replicate,
}

/// Qwen3.5-27B shapes: 24 q heads / 4 kv heads x 256 (q_proj packs q and the output gate a head: 512 cols a
/// head), GDN 16 key heads / 48 value heads x 128 (in_proj_qkv = [q 2048 | k 2048 | v 6144]), MLP 17408.
pub fn qwen35_split(base: &str, k: usize, n: usize, rank: usize, world: usize) -> Split {
    let part = |len: usize, off: usize| {
        let w = len / world;
        (off + rank * w, off + (rank + 1) * w)
    };
    if world == 1 {
        return Split::Replicate;
    }
    let leaf = base.rsplit('.').next().unwrap_or("");
    match leaf {
        "q_proj" | "k_proj" | "v_proj" | "gate_proj" | "up_proj" | "in_proj_z" => Split::Cols(vec![part(n, 0)]),
        "in_proj_qkv" => {
            // q and k: 16 heads x 128 each, v: the rest (48 heads x 128)
            let qk = (n - (n * 3) / 5) / 2;
            Split::Cols(vec![part(qk, 0), part(qk, qk), part(n - 2 * qk, 2 * qk)])
        }
        "o_proj" | "out_proj" | "down_proj" => {
            let (a, b) = part(k, 0);
            Split::Rows(a, b)
        }
        "lm_head" => Split::Cols(vec![part(n, 0)]),
        _ => Split::Replicate, // mtp.fc and anything unknown
    }
}


/// The split of a checkpoint's linear for rank `rank` of `world`: DeepSeek-V4.1 (`head.trellis` present),
/// Inkling-2-Small (`model.llm.unembed_q.trellis`) or Qwen3.5. None: the rank does not keep the tensor (or, for
/// Inkling, it is not a linear of the model).
pub fn split_for(ck: &crate::st::Checkpoint, base: &str, k: usize, n: usize, rank: usize, world: usize) -> Option<Split> {
    if ck.has("model.llm.unembed_q.trellis") {
        inkling_small_split(base, k, n, rank, world)
    } else if ck.has("head.trellis") {
        dsv41_split(base, k, n, rank, world)
    } else {
        Some(qwen35_split(base, k, n, rank, world))
    }
}

/// DeepSeek-V4.1-Flash's split (as TensorFold's): rank r of `world` keeps
/// - attention heads 64 r / world ..: `attn.wq_b` output columns (not the indexer's), `attn.wo_a.slice.g` for its
///   groups g (8 / world of them, whole; the others return None: the rank does not load them), `attn.wo_b` input rows;
/// - the expert intermediate (routed and shared, the target's and DSpark's): `w1` / `w3` output columns, `w2` input rows;
/// - the head's vocabulary columns; Engram `engram.wkv` input rows (its 12 of the 24 hash columns x 256);
/// - everything else (wq_a, wkv, compressor, indexer, main_proj) replicated.
///
/// Ranges are 128-aligned for world 2 (wq_b 16384, w1 1152, w2 rows 1152, head 64640, engram 3072).
pub fn dsv41_split(base: &str, k: usize, n: usize, rank: usize, world: usize) -> Option<Split> {
    let part = |len: usize| (rank * len / world, (rank + 1) * len / world);
    if world == 1 {
        return Some(Split::Replicate);
    }
    let leaf = base.rsplit('.').next().unwrap_or("");
    if let Some(g) = base.split(".attn.wo_a.slice.").nth(1) {
        let g: usize = g.parse().ok()?;
        let per = 8 / world;
        return (g / per == rank).then_some(Split::Replicate);
    }
    let ffn = base.contains(".ffn.experts.") || base.contains(".ffn.shared_experts.");
    Some(match leaf {
        "wq_b" if base.contains(".attn.wq_b") && !base.contains(".indexer.") => Split::Cols(vec![part(n)]),
        "wo_b" => {
            let (a, b) = part(k);
            Split::Rows(a, b)
        }
        "w1" | "w3" if ffn => Split::Cols(vec![part(n)]),
        "w2" if ffn => {
            let (a, b) = part(k);
            Split::Rows(a, b)
        }
        "head" => Split::Cols(vec![part(n)]),
        "wkv" if base.contains(".engram.") => {
            let (a, b) = part(k);
            Split::Rows(a, b)
        }
        _ => Split::Replicate,
    })
}

/// Inkling-2-Small's attention widths: 48 query heads and 8 KV heads of 128.
pub const INKS_Q: usize = 6144;
pub const INKS_KV: usize = 1024;

/// Inkling-2-Small's split (PLAN-INKLING-SMALL-TP2 section 3) of the E255 pack's EXL3 linears for rank `rank` of
/// `world` (W is [k = in, n = out]):
/// - attention by whole KV groups (rank r: query heads [48 r / world ..), KV heads [8 r / world ..); GQA 6 on every
///   rank): column strips of `attn.wqgkv` (= [wq | gate | wk | wv], 6144 + 6144 + 1024 + 1024), `attn.wqg`
///   (= [wq | gate]), `attn.wk`, `attn.wv`; `attn.wo` input rows;
/// - the experts width-split, not expert-parallel: `mlp.experts.E.gate_proj` / `up_proj` output columns, `down_proj`
///   input rows ([1152 r, +1152) at TP2: 9 whole Hadamard blocks), so each rank reads half of every picked expert;
/// - the head `model.llm.unembed_q` by vocabulary columns (201,216 padded: [100608 r, +100608)).
///
/// None: not an EXL3 linear of the model, a shape that does not match it, or shares that are not whole 128-column
/// blocks. The same cuts as crates/fe-inks `split::inkling_small_split` (which takes them from the config).
pub fn inkling_small_split(base: &str, k: usize, n: usize, rank: usize, world: usize) -> Option<Split> {
    if world == 0 || rank >= world {
        return None;
    }
    // [off + rank len / world, ..): whole 128-column blocks only
    let share = |len: usize, off: usize| -> Option<(usize, usize)> {
        (len % world == 0 && (len / world) % 128 == 0 && off % 128 == 0).then(|| (off + rank * len / world, off + (rank + 1) * len / world))
    };
    let rest = if base == "model.llm.unembed_q" { None } else { Some(base.strip_prefix("model.llm.layers.")?.split_once('.')?.1) };
    if world == 1 {
        return Some(Split::Replicate);
    }
    let (q, kv) = (INKS_Q, INKS_KV);
    Some(match rest {
        None => Split::Cols(vec![share(n, 0)?]),
        Some("attn.wqgkv") if n == 2 * q + 2 * kv => Split::Cols(vec![share(q, 0)?, share(q, q)?, share(kv, 2 * q)?, share(kv, 2 * q + kv)?]),
        Some("attn.wqg") if n == 2 * q => Split::Cols(vec![share(q, 0)?, share(q, q)?]),
        Some("attn.wk" | "attn.wv") if n == kv => Split::Cols(vec![share(kv, 0)?]),
        Some("attn.wo") if k == q => {
            let (a, b) = share(k, 0)?;
            Split::Rows(a, b)
        }
        Some(r) if r.starts_with("mlp.experts.") => match r.rsplit('.').next()? {
            "gate_proj" | "up_proj" => Split::Cols(vec![share(n, 0)?]),
            "down_proj" => {
                let (a, b) = share(k, 0)?;
                Split::Rows(a, b)
            }
            _ => return None,
        },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen35_tp2() {
        assert_eq!(qwen35_split("model.language_model.layers.3.self_attn.q_proj", 5120, 12288, 1, 2), Split::Cols(vec![(6144, 12288)]));
        assert_eq!(qwen35_split("x.self_attn.k_proj", 5120, 1024, 0, 2), Split::Cols(vec![(0, 512)]));
        assert_eq!(qwen35_split("x.self_attn.o_proj", 6144, 5120, 1, 2), Split::Rows(3072, 6144));
        assert_eq!(
            qwen35_split("x.linear_attn.in_proj_qkv", 5120, 10240, 1, 2),
            Split::Cols(vec![(1024, 2048), (3072, 4096), (7168, 10240)])
        );
        assert_eq!(qwen35_split("x.mlp.down_proj", 17408, 5120, 0, 2), Split::Rows(0, 8704));
        assert_eq!(qwen35_split("lm_head", 5120, 248320, 1, 2), Split::Cols(vec![(124160, 248320)]));
        assert_eq!(qwen35_split("mtp.fc", 10240, 5120, 1, 2), Split::Replicate);
    }

    #[test]
    fn inkling_small_tp2() {
        let r = |b: &str, k, n, rank| inkling_small_split(b, k, n, rank, 2);
        let l = "model.llm.layers.";
        // sliding attention: [wq 6144 | gate 6144 | wk 1024 | wv 1024], rank 1 takes heads 24.. and KV heads 4..
        assert_eq!(
            r(&format!("{l}0.attn.wqgkv"), 4608, 14336, 1),
            Some(Split::Cols(vec![(3072, 6144), (9216, 12288), (12800, 13312), (13824, 14336)]))
        );
        assert_eq!(
            r(&format!("{l}0.attn.wqgkv"), 4608, 14336, 0),
            Some(Split::Cols(vec![(0, 3072), (6144, 9216), (12288, 12800), (13312, 13824)]))
        );
        // global attention
        assert_eq!(r(&format!("{l}5.attn.wqg"), 4608, 12288, 1), Some(Split::Cols(vec![(3072, 6144), (9216, 12288)])));
        assert_eq!(r(&format!("{l}5.attn.wk"), 4608, 1024, 1), Some(Split::Cols(vec![(512, 1024)])));
        assert_eq!(r(&format!("{l}5.attn.wv"), 4608, 1024, 0), Some(Split::Cols(vec![(0, 512)])));
        assert_eq!(r(&format!("{l}7.attn.wo"), 6144, 4608, 1), Some(Split::Rows(3072, 6144)));
        // experts width-split
        assert_eq!(r(&format!("{l}21.mlp.experts.383.gate_proj"), 4608, 2304, 1), Some(Split::Cols(vec![(1152, 2304)])));
        assert_eq!(r(&format!("{l}21.mlp.experts.0.up_proj"), 4608, 2304, 0), Some(Split::Cols(vec![(0, 1152)])));
        assert_eq!(r(&format!("{l}47.mlp.experts.9.down_proj"), 2304, 4608, 1), Some(Split::Rows(1152, 2304)));
        // head: vocabulary halves of the 201,216 padded rows
        assert_eq!(r("model.llm.unembed_q", 4608, 201216, 1), Some(Split::Cols(vec![(100608, 201216)])));
        // TP1, refusals
        assert_eq!(inkling_small_split(&format!("{l}3.attn.wo"), 6144, 4608, 0, 1), Some(Split::Replicate));
        assert_eq!(r(&format!("{l}0.attn.wqgkv"), 4608, 12288, 0), None); // not the sliding layer's width
        assert_eq!(r(&format!("{l}0.attn.wqg"), 4608, 14336, 0), None);
        assert_eq!(r(&format!("{l}0.mlp.router"), 4608, 384, 0), None);
        assert_eq!(r("model.llm.embed", 4608, 201024, 0), None);
        assert_eq!(r("model.llm.unembed_q", 4608, 201024, 0), None); // 100512 is not 128-aligned
        assert_eq!(inkling_small_split(&format!("{l}0.attn.wk"), 4608, 1024, 2, 2), None);
        // every cut is a whole 128-column block, and the ranks tile each tensor
        for (b, k, n) in [(format!("{l}0.attn.wqgkv"), 4608, 14336), (format!("{l}1.mlp.experts.4.gate_proj"), 4608, 2304), ("model.llm.unembed_q".to_string(), 4608, 201216)] {
            let mut cols: Vec<(usize, usize)> = Vec::new();
            for rank in 0..2 {
                let Some(Split::Cols(c)) = r(&b, k, n, rank) else { panic!("{b}") };
                assert!(c.iter().all(|&(a, z)| a % 128 == 0 && z % 128 == 0));
                cols.extend(c);
            }
            cols.sort();
            assert_eq!(cols.first().unwrap().0, 0);
            assert_eq!(cols.last().unwrap().1, n);
            assert!(cols.windows(2).all(|w| w[0].1 == w[1].0), "{b}: {cols:?}");
        }
    }

    #[test]
    fn dsv41_tp2() {
        let r1 = |b: &str, k, n| dsv41_split(b, k, n, 1, 2);
        assert_eq!(r1("layers.3.attn.wq_b", 1280, 32768), Some(Split::Cols(vec![(16384, 32768)])));
        assert_eq!(r1("layers.2.attn.indexer.wq_b", 1280, 4096), Some(Split::Replicate));
        assert_eq!(r1("layers.3.attn.wo_a.slice.2", 4096, 1024), None);
        assert_eq!(r1("layers.3.attn.wo_a.slice.5", 4096, 1024), Some(Split::Replicate));
        assert_eq!(dsv41_split("layers.3.attn.wo_a.slice.3", 4096, 1024, 0, 2), Some(Split::Replicate));
        assert_eq!(r1("layers.3.attn.wo_b", 8192, 5120), Some(Split::Rows(4096, 8192)));
        assert_eq!(r1("layers.3.ffn.experts.17.w1", 5120, 2304), Some(Split::Cols(vec![(1152, 2304)])));
        assert_eq!(r1("layers.3.ffn.shared_experts.w3", 5120, 2304), Some(Split::Cols(vec![(1152, 2304)])));
        assert_eq!(r1("mtp.1.ffn.experts.5.w2", 2304, 5120), Some(Split::Rows(1152, 2304)));
        assert_eq!(r1("head", 5120, 129280), Some(Split::Cols(vec![(64640, 129280)])));
        assert_eq!(r1("layers.1.engram.wkv", 6144, 25600), Some(Split::Rows(3072, 6144)));
        assert_eq!(r1("layers.0.attn.wkv", 5120, 512), Some(Split::Replicate));
        assert_eq!(r1("layers.2.attn.compressor.wkv", 5120, 512), Some(Split::Replicate));
        assert_eq!(r1("mtp.0.main_proj", 15360, 5120), Some(Split::Replicate));
        for (a, b) in [(16384, 32768), (1152, 2304), (64640, 129280), (3072, 6144)] {
            assert!(a % 128 == 0 && b % 128 == 0);
        }
    }
}
