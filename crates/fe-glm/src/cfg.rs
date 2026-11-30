//! Model configuration (config/config.json of the model folder).
use anyhow::{bail, Context as _, Result};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Cfg {
    /// Decoder layers (78; the MTP layer 78 is not part of this count).
    pub nl: usize,
    pub hid: usize,
    pub heads: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub nope: usize,
    pub rope: usize,
    pub vdim: usize,
    /// FFN width of the dense layers.
    pub inter: usize,
    /// Inner width of the routed and shared experts.
    pub moe_inter: usize,
    pub n_exp: usize,
    pub topk: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f64,
    pub scaling: f32,
    /// Per layer: dense FFN (true) or MoE.
    pub dense: Vec<bool>,
    /// Per layer: own indexer (true) or the top-k of the last full layer. Both lists have one more entry, for the MTP layer
    /// (index `nl`: a MoE layer with its own indexer).
    pub full: Vec<bool>,
    /// MTP (nextn) layers in the model folder (`num_nextn_predict_layers`).
    pub mtp: usize,
}

impl Cfg {
    pub fn load(model: &Path) -> Result<Cfg> {
        let p = model.join("config/config.json");
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).with_context(|| format!("reading {p:?}"))?)?;
        let u = |k: &str| -> Result<usize> { Ok(v[k].as_u64().with_context(|| format!("config.json: {k}"))? as usize) };
        let nl = u("num_hidden_layers")?;
        let names = |k: &str, yes: &str| -> Result<Vec<bool>> {
            let a = v[k].as_array().with_context(|| format!("config.json: {k}"))?;
            if a.len() != nl {
                bail!("config.json: {k} has {} entries for {nl} layers", a.len());
            }
            Ok(a.iter().map(|x| x.as_str() == Some(yes)).collect())
        };
        let mut c = Cfg {
            nl,
            hid: u("hidden_size")?,
            heads: u("num_attention_heads")?,
            q_lora: u("q_lora_rank")?,
            kv_lora: u("kv_lora_rank")?,
            nope: u("qk_nope_head_dim")?,
            rope: u("qk_rope_head_dim")?,
            vdim: u("v_head_dim")?,
            inter: u("intermediate_size")?,
            moe_inter: u("moe_intermediate_size")?,
            n_exp: u("n_routed_experts")?,
            topk: u("num_experts_per_tok")?,
            idx_heads: u("index_n_heads")?,
            idx_dim: u("index_head_dim")?,
            idx_topk: u("index_topk")?,
            vocab: u("vocab_size")?,
            eps: v["rms_norm_eps"].as_f64().context("rms_norm_eps")? as f32,
            theta: v["rope_parameters"]["rope_theta"].as_f64().context("rope_theta")?,
            scaling: v["routed_scaling_factor"].as_f64().context("routed_scaling_factor")? as f32,
            dense: names("mlp_layer_types", "dense")?,
            full: names("indexer_types", "full")?,
            mtp: v["num_nextn_predict_layers"].as_u64().unwrap_or(0) as usize,
        };
        // the kernels (k-glm, k-glmt) and fe-tq are written for these shapes
        let want = [("hidden_size", c.hid, 6144), ("num_attention_heads", c.heads, 64), ("q_lora_rank", c.q_lora, 2048),
            ("kv_lora_rank", c.kv_lora, 512), ("qk_nope_head_dim", c.nope, 192), ("qk_rope_head_dim", c.rope, 64),
            ("v_head_dim", c.vdim, 256), ("moe_intermediate_size", c.moe_inter, 2048), ("n_routed_experts", c.n_exp, 256),
            ("num_experts_per_tok", c.topk, 8), ("index_n_heads", c.idx_heads, 32), ("index_head_dim", c.idx_dim, 128),
            ("index_topk", c.idx_topk, 2048)];
        for (k, have, w) in want {
            if have != w {
                bail!("config.json: {k} = {have}; this engine is built for {w}");
            }
        }
        if v["n_group"].as_u64() != Some(1) || v["n_shared_experts"].as_u64() != Some(1) || !c.full[0] || !c.dense[0] {
            bail!("config.json: unexpected router groups, shared experts or first layer");
        }
        // the MTP layer (index nl): MoE, own indexer
        c.dense.push(false);
        c.full.push(true);
        Ok(c)
    }
    /// Bytes of K/V a token on layer `l` (bf16 latent row, + the indexer key on a full layer).
    pub fn kv_bytes(&self, l: usize) -> usize {
        2 * (self.kv_lora + self.rope) + if self.full[l] { 2 * self.idx_dim } else { 0 }
    }
}
