//! The tensor map of the E255 pack: every stored tensor name, its expected dtype and shape (computed from the
//! config), the group it is counted in and the rule by which the ranks hold it. A name the map does not know, a
//! shape that does not match, or a missing tensor is refused.
use crate::config::{InksConfig, Quant};
use crate::split::{linear_shape, Exl3Part, Linear, Proj};
use crate::st::{Dtype, MultiSt, TensorInfo};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;

/// Where a tensor's bytes are counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
    /// routed experts (EXL3, a rate each)
    Experts,
    /// attention projections (EXL3 6-bit)
    Attention,
    /// output head (EXL3 8-bit, padded vocabulary)
    Head,
    /// `wr_du` (bf16)
    WrDu,
    /// router weight + bias
    Router,
    /// sinks, clip scales, relative-position projection, K/V convs, residual convs, norms
    LayerSmall,
    /// attention-residual queries
    AttnRes,
    /// input embedding (bf16)
    Embed,
    /// embed_norm, final norm
    Final,
    /// vision tower and projector (rank 0)
    Vision,
    /// MTP draft head (bf16)
    Mtp,
}

/// How the ranks hold a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// a part of an EXL3 linear: see `split::inkling_small_split`
    Exl3(Linear, Exl3Part),
    /// the whole tensor on every rank
    Replicate,
    /// rank 0 only
    Rank0,
    /// rows of dim 0 split evenly (each rank a contiguous slice)
    Dim0,
    /// the last dim split evenly (2-D [R, C]: R strided runs a rank)
    LastDim,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub group: Group,
    pub rule: Rule,
    pub dtype: Dtype,
    /// expected shape; for an expert trellis the last dim is checked against the allowed rates instead
    pub shape: Vec<usize>,
}

/// Rates (bits per weight) an expert may have in the pack: 1.5 to 4.0 in half-bit steps; trellis last dim = 16 x bits.
pub const EXPERT_BITS_X2: std::ops::RangeInclusive<usize> = 3..=8;

fn exl3_bits(c: &InksConfig) -> Result<(f64, f64)> {
    match c.quant {
        Quant::Exl3 { attention_bits, head_bits, .. } => Ok((attention_bits, head_bits)),
        _ => bail!("not an EXL3 pack"),
    }
}

fn idx(s: &str) -> Option<usize> {
    s.parse().ok()
}

/// The map entry of one stored tensor (`info` gives the head's padded rows and an expert trellis's rate).
pub fn classify(c: &InksConfig, name: &str, info: &TensorInfo) -> Result<Entry> {
    let t = &c.text;
    let (h, taps) = (t.hidden, t.sconv_taps);
    let e = |group, rule, dtype, shape: Vec<usize>| Ok(Entry { group, rule, dtype, shape });
    use Dtype::*;
    use Group::*;
    use Rule::*;
    if let Some((base, leaf)) = name.rsplit_once('.') {
        if let (Some(lin), Some(part)) = (Linear::parse(base), Exl3Part::parse(leaf)) {
            let (abits, hbits) = exl3_bits(c)?;
            if let Linear::Attn { layer, .. } | Linear::Expert { layer, .. } = lin {
                ensure!(layer < t.layers, "{name}: layer {layer}");
            }
            if let Linear::Expert { expert, .. } = lin {
                ensure!(expert < t.experts, "{name}: expert {expert}");
            }
            let (k, mut n) = linear_shape(t, lin).with_context(|| name.to_string())?;
            let group = match lin {
                Linear::Attn { .. } => Attention,
                Linear::Expert { .. } => Experts,
                Linear::Head => Head,
            };
            if lin == Linear::Head {
                // padded vocabulary rows: at least vocab_size, a whole number of 128-row blocks per rank (TP2)
                // (suh and mul1 do not depend on n)
                let padded = match part {
                    Exl3Part::Svh => Some(info.shape.first().copied().unwrap_or(0)),
                    Exl3Part::Trellis => Some(info.shape.get(1).copied().unwrap_or(0) * 16),
                    _ => None,
                };
                if let Some(padded) = padded {
                    ensure!(padded >= n && padded % 256 == 0, "{name}: {padded} head rows for a {n} vocabulary");
                    n = padded;
                }
            }
            let (dtype, shape) = match part {
                Exl3Part::Mul1 => (I32, vec![]),
                Exl3Part::Suh => (F16, vec![k]),
                Exl3Part::Svh => (F16, vec![n]),
                Exl3Part::Trellis => {
                    let w = match lin {
                        Linear::Attn { .. } => (abits * 16.0) as usize,
                        Linear::Head => (hbits * 16.0) as usize,
                        Linear::Expert { .. } => {
                            let w = info.shape.get(2).copied().unwrap_or(0);
                            ensure!(w % 8 == 0 && EXPERT_BITS_X2.contains(&(w / 8)), "{name}: trellis width {w} (rate {} bits) outside 1.5-4.0", w as f64 / 16.0);
                            w
                        }
                    };
                    (I16, vec![k / 16, n / 16, w])
                }
            };
            return e(group, Exl3(lin, part), dtype, shape);
        }
    }
    if name.starts_with("model.visual.") {
        // the tower is the source checkpoint's (vision.rs in fe-ink); the projector must land on the text width
        if name == "model.visual.proj_out.weight" {
            return e(Vision, Rank0, BF16, vec![h, c.vision.proj_hidden]);
        }
        return e(Vision, Rank0, info.dtype, info.shape.clone());
    }
    if !name.starts_with("model.") {
        // mtp.safetensors stores its tensors without a prefix
        return mtp_entry(c, name, info);
    }
    match name {
        "model.llm.embed.weight" => return e(Embed, Replicate, BF16, vec![t.vocab, h]),
        "model.llm.embed_norm.weight" | "model.llm.norm.weight" => return e(Final, Replicate, BF16, vec![h]),
        "model.llm.attn_res.output_query" => return e(AttnRes, Replicate, F32, vec![h]),
        _ => {}
    }
    if let Some(i) = name.strip_prefix("model.llm.attn_res.attn_queries.").and_then(idx) {
        // the queries of layer i + 1 (layer 0 reads the embedding only); a full-attention layer has 3 (q, k, v inputs)
        ensure!(i + 1 < t.layers, "{name}: no layer {}", i + 1);
        let shape = if t.is_global(i + 1) { vec![3, h] } else { vec![h] };
        return e(AttnRes, Replicate, F32, shape);
    }
    if let Some(i) = name.strip_prefix("model.llm.attn_res.mlp_queries.").and_then(idx) {
        ensure!(i < t.layers, "{name}: no layer {i}");
        return e(AttnRes, Replicate, F32, vec![h]);
    }
    let Some(rest) = name.strip_prefix("model.llm.layers.") else { bail!("{name}: unknown tensor") };
    let Some((l, leaf)) = rest.split_once('.') else { bail!("{name}: unknown tensor") };
    let Some(layer) = idx(l).filter(|&l| l < t.layers) else { bail!("{name}: layer {l}") };
    let g = t.is_global(layer);
    let (qh, kvw) = (t.q_heads, t.kv_width());
    match (leaf, g) {
        ("attn.attn_sink_proj.weight", _) => e(LayerSmall, Dim0, BF16, vec![qh, h]),
        ("attn.q_l2_clip.scale", _) => e(LayerSmall, Dim0, BF16, vec![qh, t.head_dim]),
        ("attn.rel_l2_clip.scale", _) => e(LayerSmall, Dim0, BF16, vec![qh, t.d_rel]),
        ("attn.rel_logits_proj.proj", _) => e(LayerSmall, Replicate, BF16, vec![t.d_rel, t.rel_extent]),
        ("attn.wr_du.weight", _) => e(WrDu, Dim0, BF16, vec![t.rel_width(), h]),
        ("attn.k_sconv.weight" | "attn.v_sconv.weight", false) => e(LayerSmall, Dim0, BF16, vec![kvw, 1, taps]),
        // dynamic taps (full-attention layers): static [lag][channel], weight_proj rows kv_head x 4 + lag
        ("attn.k_sconv.static_w" | "attn.v_sconv.static_w", true) => e(LayerSmall, LastDim, BF16, vec![taps, kvw]),
        ("attn.k_sconv.weight_proj" | "attn.v_sconv.weight_proj", true) => e(LayerSmall, Dim0, BF16, vec![t.kv_heads * taps, h]),
        ("attn_norm.weight", false) => e(LayerSmall, Replicate, BF16, vec![h]),
        ("q_input_norm.weight" | "k_input_norm.weight" | "v_input_norm.weight", true) => e(LayerSmall, Replicate, BF16, vec![h]),
        ("attn_sconv.weight" | "mlp_sconv.weight", _) => e(LayerSmall, Replicate, BF16, vec![h, 1, taps]),
        ("mlp_norm.weight", _) => e(LayerSmall, Replicate, BF16, vec![h]),
        ("mlp.gate.weight", _) => e(Router, Replicate, BF16, vec![t.experts, h]),
        ("mlp.gate.bias", _) => e(Router, Replicate, F32, vec![t.experts]),
        _ => bail!("{name}: unknown tensor for a {} layer", if g { "full-attention" } else { "sliding" }),
    }
}

/// Names every layer of the pack must hold (bf16 parts and EXL3 bases), from the config.
pub fn expected_names(c: &InksConfig) -> Vec<String> {
    let t = &c.text;
    let mut v = vec![
        "model.llm.embed.weight".to_string(),
        "model.llm.embed_norm.weight".into(),
        "model.llm.norm.weight".into(),
        "model.llm.attn_res.output_query".into(),
        "model.visual.proj_in.weight".into(),
        "model.visual.proj_out.weight".into(),
    ];
    let ex = |v: &mut Vec<String>, base: &str| {
        for p in ["trellis", "suh", "svh", "mul1"] {
            v.push(format!("{base}.{p}"));
        }
    };
    ex(&mut v, "model.llm.unembed_q");
    for l in 0..t.layers {
        let p = format!("model.llm.layers.{l}.");
        if l > 0 {
            v.push(format!("model.llm.attn_res.attn_queries.{}", l - 1));
        }
        v.push(format!("model.llm.attn_res.mlp_queries.{l}"));
        for n in ["attn.attn_sink_proj.weight", "attn.q_l2_clip.scale", "attn.rel_l2_clip.scale", "attn.rel_logits_proj.proj",
            "attn.wr_du.weight", "attn_sconv.weight", "mlp_sconv.weight", "mlp_norm.weight", "mlp.gate.weight", "mlp.gate.bias"]
        {
            v.push(format!("{p}{n}"));
        }
        if t.is_global(l) {
            for n in ["attn.k_sconv.static_w", "attn.v_sconv.static_w", "attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj",
                "q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"]
            {
                v.push(format!("{p}{n}"));
            }
            for w in ["wqg", "wk", "wv", "wo"] {
                ex(&mut v, &format!("{p}attn.{w}"));
            }
        } else {
            for n in ["attn.k_sconv.weight", "attn.v_sconv.weight", "attn_norm.weight"] {
                v.push(format!("{p}{n}"));
            }
            for w in ["wqgkv", "wo"] {
                ex(&mut v, &format!("{p}attn.{w}"));
            }
        }
        for e in 0..t.experts {
            for pr in ["gate_proj", "up_proj", "down_proj"] {
                ex(&mut v, &format!("{p}mlp.experts.{e}.{pr}"));
            }
        }
    }
    v
}

/// Every tensor of the checkpoint classified, with dtype and shape checked; every expected name present; gate and
/// up of one expert at the same rate. Returns the map.
pub fn check(c: &InksConfig, st: &MultiSt) -> Result<HashMap<String, Entry>> {
    c.require_exl3()?;
    let mut m = HashMap::with_capacity(st.tensors.len());
    for (name, info) in &st.tensors {
        let en = classify(c, name, info).with_context(|| format!("{} ({})", name, st.files[info.file].name))?;
        ensure!(en.dtype == info.dtype && en.shape == info.shape, "{name}: stored {:?} {:?}, expected {:?} {:?}", info.dtype, info.shape, en.dtype, en.shape);
        m.insert(name.clone(), en);
    }
    for n in expected_names(c) {
        ensure!(m.contains_key(&n), "{n}: missing from the checkpoint");
    }
    for n in mtp_expected_names(c) {
        ensure!(m.contains_key(&n), "{n}: missing from the checkpoint");
    }
    for l in 0..c.text.layers {
        for x in 0..c.text.experts {
            let w = |p: &str| st.info(&format!("model.llm.layers.{l}.mlp.experts.{x}.{p}.trellis")).map(|i| i.shape[2]);
            ensure!(w("gate_proj")? == w("up_proj")?, "layer {l} expert {x}: gate and up at different rates");
        }
    }
    Ok(m)
}

/// The rate (bits) of each expert's gate/up and down trellis: [layer][expert] = (gate_up_bits, down_bits).
pub fn expert_bits(c: &InksConfig, st: &MultiSt) -> Result<Vec<Vec<(f64, f64)>>> {
    (0..c.text.layers)
        .map(|l| {
            (0..c.text.experts)
                .map(|x| {
                    let w = |p: Proj| {
                        let n = match p {
                            Proj::Gate => "gate_proj",
                            Proj::Up => "up_proj",
                            Proj::Down => "down_proj",
                        };
                        st.info(&format!("model.llm.layers.{l}.mlp.experts.{x}.{n}.trellis")).map(|i| i.shape[2] as f64 / 16.0)
                    };
                    Ok((w(Proj::Gate)?, w(Proj::Down)?))
                })
                .collect()
        })
        .collect()
}

/// The MTP draft head (mtp.safetensors, bf16, names without a prefix). Its dense layers split like the base
/// attention and an MLP: q / k / v (and the context k / v) rows by head, o_proj columns, gate / up rows and down
/// columns of the 18,432-wide MLP (9,216 a rank); the Markov head, norms and the tap fuse weights are replicated.
pub fn mtp_entry(c: &InksConfig, name: &str, info: &TensorInfo) -> Result<Entry> {
    let m = &c.mtp;
    let h = m.hidden;
    let e = |rule, shape: Vec<usize>| Ok(Entry { group: Group::Mtp, rule, dtype: Dtype::BF16, shape });
    use Rule::*;
    match name {
        "fuse_weight" => {
            ensure!(info.shape.len() == 2 && info.shape[1] == m.taps.len(), "{name}: shape {:?} for {} taps", info.shape, m.taps.len());
            return e(Replicate, info.shape.clone());
        }
        "mask_embed" | "norm.weight" | "markov_head.dflare_norm.weight" | "markov_head.hidden_out.bias" => return e(Replicate, vec![h]),
        "markov_head.hidden_out.weight" => return e(Replicate, vec![h, m.markov_rank]),
        "markov_head.markov_w1.weight" => return e(Replicate, vec![c.text.vocab, m.markov_rank]),
        "markov_head.rnn_proj.bias" => return e(Replicate, vec![3 * m.markov_rank]),
        "markov_head.rnn_proj.weight" => {
            ensure!(info.shape.len() == 2 && info.shape[0] == 3 * m.markov_rank, "{name}: shape {:?}", info.shape);
            return e(Replicate, info.shape.clone());
        }
        _ => {}
    }
    let Some(rest) = name.strip_prefix("layers.") else { bail!("{name}: unknown tensor") };
    let Some((l, leaf)) = rest.split_once('.') else { bail!("{name}: unknown tensor") };
    ensure!(idx(l).is_some_and(|l| l < m.layers), "{name}: draft layer {l}");
    let (q, kv) = (m.q_heads * m.head_dim, m.kv_heads * m.head_dim);
    match leaf {
        "dflare_norm.weight" | "input_layernorm.weight" | "post_attention_layernorm.weight" => e(Replicate, vec![h]),
        "self_attn.q_norm.weight" | "self_attn.k_norm.weight" | "self_attn.k_norm_ctx.weight" => e(Replicate, vec![m.head_dim]),
        "self_attn.q_proj.weight" => e(Dim0, vec![q, h]),
        "self_attn.k_proj.weight" | "self_attn.v_proj.weight" | "self_attn.k_proj_ctx.weight" | "self_attn.v_proj_ctx.weight" => {
            e(Dim0, vec![kv, h])
        }
        "self_attn.o_proj.weight" => e(LastDim, vec![h, q]),
        "mlp.gate_proj.weight" | "mlp.up_proj.weight" => e(Dim0, vec![m.inter, h]),
        "mlp.down_proj.weight" => e(LastDim, vec![h, m.inter]),
        _ => bail!("{name}: unknown draft tensor"),
    }
}

pub fn mtp_expected_names(c: &InksConfig) -> Vec<String> {
    let mut v: Vec<String> = ["fuse_weight", "mask_embed", "norm.weight", "markov_head.dflare_norm.weight", "markov_head.hidden_out.bias",
        "markov_head.hidden_out.weight", "markov_head.markov_w1.weight", "markov_head.rnn_proj.bias", "markov_head.rnn_proj.weight"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    for l in 0..c.mtp.layers {
        for n in ["dflare_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
            "self_attn.k_norm.weight", "self_attn.k_norm_ctx.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.v_proj.weight", "self_attn.k_proj_ctx.weight", "self_attn.v_proj_ctx.weight", "self_attn.o_proj.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
        {
            v.push(format!("layers.{l}.{n}"));
        }
    }
    v
}
