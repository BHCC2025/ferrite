//! Qwen4-35B-A3B hyper-parameters from the checkpoint's config.json (`text_config`).
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize, // 40
    pub d: usize,       // hidden 2048
    pub vocab: usize,   // 248320
    pub eps: f32,
    pub hc: usize,    // 4 streams
    pub hc_lr: usize, // 256
    // attention (QSA)
    pub n_head: usize,   // 16
    pub n_kv: usize,     // 2
    pub head_dim: usize, // 256
    pub n_rot: usize,    // 64
    pub rope_base: f32,
    pub idx_heads: usize,  // 4
    pub idx_dim: usize,    // 128
    pub idx_budget: usize, // 2048 tokens
    pub kpool: usize,      // 4
    // GDN
    pub conv_k: usize, // 4
    pub gk: usize,     // 16 key heads
    pub gv: usize,     // 32 value heads
    pub ghd: usize,    // 128
    // MoE
    pub n_expert: usize, // 256
    pub topk: usize,     // 8
    pub ff: usize,       // 512
    pub ff_sh: usize,    // 512
    // PLE
    pub ple_layer: usize, // layer index (ple_layer_ids [2] -> 1)
    pub ngram: usize,     // 3
    pub heads_per_ngram: usize,
    pub ple_conv: usize,
    pub ple_dim: usize, // 2048 (16 heads x 128)
    pub eos: u32,
    pub layer_types: Vec<bool>, // true = attention
    pub mtp_layers: usize,
}

impl Config {
    pub fn load(dir: &std::path::Path) -> Result<Config> {
        let v: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("config.json")?)?;
        let t = v.get("text_config").unwrap_or(&v);
        let u = |k: &str| t[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("config: {k} missing"));
        let lt: Vec<bool> = t["layer_types"].as_array().ok_or_else(|| anyhow!("layer_types"))?.iter()
            .map(|x| x.as_str() == Some("full_attention")).collect();
        let rp = &t["rope_parameters"];
        let ple_ids: Vec<usize> = t["ple_layer_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_default();
        if ple_ids.len() != 1 {
            bail!("one PLE layer supported, got {ple_ids:?}");
        }
        let head_dim = u("head_dim")?;
        let prf = rp["partial_rotary_factor"].as_f64().unwrap_or(0.25);
        let eos = match &t["eos_token_id"] { Value::Array(a) => a[0].as_u64(), x => x.as_u64() }.ok_or_else(|| anyhow!("eos"))? as u32;
        let c = Config {
            n_layer: u("num_hidden_layers")?,
            d: u("hidden_size")?,
            vocab: u("vocab_size")?,
            eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            hc: u("hc_count")?,
            hc_lr: u("hc_lowrank")?,
            n_head: u("num_attention_heads")?,
            n_kv: u("num_key_value_heads")?,
            head_dim,
            n_rot: (head_dim as f64 * prf) as usize,
            rope_base: rp["rope_theta"].as_f64().ok_or_else(|| anyhow!("rope_theta"))? as f32,
            idx_heads: u("indexer_n_heads")?,
            idx_dim: u("indexer_head_dim")?,
            idx_budget: u("indexer_budget")?,
            kpool: u("indexer_compress_ratio")?,
            conv_k: u("linear_conv_kernel_dim")?,
            gk: u("linear_num_key_heads")?,
            gv: u("linear_num_value_heads")?,
            ghd: u("linear_key_head_dim")?,
            n_expert: u("num_experts")?,
            topk: u("num_experts_per_tok")?,
            ff: u("moe_intermediate_size")?,
            ff_sh: u("shared_expert_intermediate_size")?,
            ple_layer: ple_ids[0] - 1,
            ngram: u("ngram_size")?,
            heads_per_ngram: u("heads_per_ngram")?,
            ple_conv: u("ple_conv_kernel_size")?,
            ple_dim: u("ple_embed_dim")?,
            eos,
            layer_types: lt,
            mtp_layers: t["mtp_num_hidden_layers"].as_u64().unwrap_or(0) as usize,
        };
        if c.layer_types.len() != c.n_layer || u("linear_value_head_dim")? != c.ghd || c.idx_dim != 128 || c.head_dim != 256
            || c.ghd != 128 || c.conv_k != 4 || c.ple_conv != 4 || c.gv % c.gk != 0 {
            bail!("unsupported Qwen4 shape: {c:?}");
        }
        if !t["norm_topk_prob"].as_bool().unwrap_or(true) || t["output_gate_type"].as_str().unwrap_or("sigmoid") != "sigmoid" {
            bail!("unsupported router / output gate config");
        }
        Ok(c)
    }
    pub fn is_attn(&self, il: usize) -> bool {
        il >= self.n_layer || self.layer_types[il]
    }
    pub fn hc_dim(&self) -> usize {
        self.hc * self.d
    }
    pub fn key_dim(&self) -> usize {
        self.gk * self.ghd
    }
    pub fn value_dim(&self) -> usize {
        self.gv * self.ghd
    }
    /// GDN conv channels: q, k, v
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// stacked GDN projection rows: qkv, z, a, b
    pub fn gdn_proj(&self) -> usize {
        self.conv_dim() + self.value_dim() + 2 * self.gv
    }
    pub fn ple_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }
    pub fn n_attn(&self) -> usize {
        (0..self.n_layer).filter(|&i| self.is_attn(i)).count()
    }
    pub fn n_gdn(&self) -> usize {
        self.n_layer - self.n_attn()
    }
}
