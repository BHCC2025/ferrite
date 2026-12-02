//! Inkling-2-Small's config.json, read into the geometry the engine works from. Everything is computed from the
//! file; anything this crate does not implement is refused by name instead of being ignored.
use anyhow::{bail, Context, Result};
use serde_json::{Map, Value};
use std::path::Path;

/// `log_scaling_n_floor` of the released model, which Ferrite runs: 8192, the source config's value since commit
/// 1df2d97d (2026-11-17). The E255 pack was made from source revision 2ad1157 and its config.json still carries
/// that revision's 128000. `InksConfig::for_pack` sets 8192 when the pack or the source config states it and fails
/// when neither does; it never takes the value from the pack blindly.
pub const LOG_SCALING_N_FLOOR: f64 = 8192.0;

/// The source model's config.json (thinkingmachines/Inkling-2-Small, main 885d78bf), the default source config of
/// `InksConfig::load_pack` (`INKS_SOURCE_CONFIG` names another file).
pub static SOURCE_CONFIG: &str = include_str!("../fixtures/orig-885d78bf-config.json");

/// The text model (48 layers, no loop).
#[derive(Clone, Debug, PartialEq)]
pub struct TextCfg {
    pub hidden: usize,
    pub layers: usize,
    /// rows of the embedding / output head in the source checkpoint (201,024)
    pub vocab: usize,
    /// rows that are real tokens (200,058); the rest are padding
    pub vocab_used: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    /// As read by `parse`; `LOG_SCALING_N_FLOOR` (8192) after `for_pack`.
    pub log_scaling_n_floor: f64,
    pub log_scaling_alpha: f64,
    pub rms_eps: f64,
    pub qk_clip: f64,
    pub rel_clip: f64,
    /// sliding-window layers, ascending
    pub local_layers: Vec<usize>,
    /// full-attention layers, ascending (the complement of `local_layers`)
    pub global_layers: Vec<usize>,
    pub window: usize,
    pub sconv_taps: usize,
    pub final_softcap: f64,
    /// layers per attention-residual block
    pub block_layers: usize,
    pub experts: usize,
    pub topk: usize,
    pub inter: usize,
    pub gate_softcap: f64,
    pub up_softcap: f64,
    pub route_scale: f64,
    pub max_len: usize,
}

/// The MTP draft head (dense layers, Markov head).
#[derive(Clone, Debug, PartialEq)]
pub struct MtpCfg {
    pub hidden: usize,
    pub layers: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub local_layers: Vec<usize>,
    pub window: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub rope_theta: f64,
    pub rms_eps: f64,
    /// base-model layers whose outputs feed the draft (the last one, == text layers, is the final hidden state)
    pub taps: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VisionCfg {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub mlp_ratio: f64,
    pub patch: usize,
    pub temporal_patch: usize,
    pub merge: usize,
    pub proj_hidden: usize,
    pub posemb_grid: usize,
    pub ln_eps: f64,
}

/// How the checkpoint's weights are stored.
#[derive(Clone, Debug, PartialEq)]
pub enum Quant {
    /// EXL3 (mul1 codebook): experts a rate each, attention and head at fixed rates, the rest bf16.
    Exl3 { bpw: f64, attention_bits: f64, head_bits: f64 },
    /// The source release (NVFP4 / MXFP8 experts); fe-inks does not load it.
    ModelOpt { algo: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct InksConfig {
    pub text: TextCfg,
    pub mtp: MtpCfg,
    pub vision: VisionCfg,
    pub quant: Quant,
    pub eos: u32,
    /// values of the file that were replaced (logged at load)
    pub overrides: Vec<String>,
}

const TEXT_KEYS: &[&str] = &[
    "model_max_length", "torch_dtype", "hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads",
    "num_key_value_heads", "head_dim", "d_rel", "rel_extent", "q_bias", "o_bias", "log_scaling_n_floor",
    "log_scaling_alpha", "rms_norm_eps", "pre_norm_pre_affine", "final_norm_pre_affine", "use_value_norm_no_gamma",
    "qk_l2_clip_threshold", "rel_l2_clip_threshold", "local_layer_ids", "sconv_kernel_size", "unpadded_vocab_size",
    "final_logit_softcapping", "swa_head_dim", "swa_num_attention_heads", "swa_num_key_value_heads",
    "sliding_window_size", "n_layers_per_attn_res_block", "attn_res_normalize_values", "n_routed_experts",
    "num_experts_per_tok", "n_shared_experts", "intermediate_size", "mlp_gate_softcap", "mlp_up_softcap",
    "route_scale", "use_gate_bias",
];
const MTP_KEYS: &[&str] = &[
    "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
    "max_position_embeddings", "torch_dtype", "q_bias", "o_bias", "rms_norm_eps", "rope_theta", "local_layer_ids",
    "sliding_window_size", "block_size", "markov_rank", "markov_head_type", "target_layer_ids",
];
const VISION_KEYS: &[&str] = &[
    "temporal_patch_size", "native_patch_size", "adapter_merge_size", "projection_hidden_dim", "projector_bias",
    "hidden_size", "num_hidden_layers", "num_attention_heads", "mlp_ratio", "posemb_grid_size", "layer_norm_eps",
];
const TOP_KEYS: &[&str] =
    &["architectures", "model_type", "eos_token_id", "text_config", "vision_config", "mtp_config", "quantization_config"];

struct Obj<'a> {
    what: &'a str,
    m: &'a Map<String, Value>,
}

impl<'a> Obj<'a> {
    fn new(what: &'a str, v: &'a Value) -> Result<Self> {
        Ok(Obj { what, m: v.as_object().with_context(|| format!("{what}: not an object"))? })
    }
    fn only(&self, keys: &[&str]) -> Result<()> {
        for k in self.m.keys() {
            if !keys.contains(&k.as_str()) {
                if k == "loop_config" {
                    bail!("{}: loop_config: a looped (Inkling-2-Mini) checkpoint; fe-inks runs the 48-layer model without a loop (Mini is fe-ink)", self.what);
                }
                bail!("{}: unsupported key {k:?} (fe-inks does not know what it changes)", self.what);
            }
        }
        Ok(())
    }
    fn get(&self, k: &str) -> Result<&'a Value> {
        self.m.get(k).with_context(|| format!("{}: {k} missing", self.what))
    }
    fn us(&self, k: &str) -> Result<usize> {
        let v = self.get(k)?;
        v.as_u64().map(|x| x as usize).with_context(|| format!("{}: {k} = {v} is not a non-negative integer", self.what))
    }
    fn f(&self, k: &str) -> Result<f64> {
        let v = self.get(k)?;
        v.as_f64().with_context(|| format!("{}: {k} = {v} is not a number", self.what))
    }
    fn b(&self, k: &str) -> Result<bool> {
        let v = self.get(k)?;
        v.as_bool().with_context(|| format!("{}: {k} = {v} is not a bool", self.what))
    }
    fn s(&self, k: &str) -> Result<&'a str> {
        let v = self.get(k)?;
        v.as_str().with_context(|| format!("{}: {k} = {v} is not a string", self.what))
    }
    fn list(&self, k: &str) -> Result<Vec<usize>> {
        let v = self.get(k)?;
        v.as_array()
            .with_context(|| format!("{}: {k} is not a list", self.what))?
            .iter()
            .map(|x| x.as_u64().map(|y| y as usize).with_context(|| format!("{}: {k}: {x} is not an index", self.what)))
            .collect()
    }
    /// `k` must hold exactly `want`.
    fn need_b(&self, k: &str, want: bool) -> Result<()> {
        let got = self.b(k)?;
        if got != want {
            bail!("{}: {k} = {got} unsupported (fe-inks implements {want} only)", self.what);
        }
        Ok(())
    }
    fn need_s(&self, k: &str, want: &str) -> Result<()> {
        let got = self.s(k)?;
        if got != want {
            bail!("{}: {k} = {got:?} unsupported (fe-inks implements {want:?} only)", self.what);
        }
        Ok(())
    }
}

fn ascending_unique(what: &str, v: &[usize], below: usize) -> Result<()> {
    for w in v.windows(2) {
        if w[0] >= w[1] {
            bail!("{what}: not ascending and unique at {} {}", w[0], w[1]);
        }
    }
    if let Some(&m) = v.last() {
        if m >= below {
            bail!("{what}: layer {m} out of range (< {below})");
        }
    }
    Ok(())
}

impl TextCfg {
    fn parse(v: &Value) -> Result<Self> {
        let o = Obj::new("text_config", v)?;
        o.only(TEXT_KEYS)?;
        o.need_s("torch_dtype", "bfloat16")?;
        o.need_b("q_bias", false)?;
        o.need_b("o_bias", false)?;
        o.need_b("pre_norm_pre_affine", false)?;
        o.need_b("final_norm_pre_affine", false)?;
        o.need_b("use_value_norm_no_gamma", true)?;
        o.need_b("attn_res_normalize_values", true)?;
        o.need_b("use_gate_bias", true)?;
        if o.us("n_shared_experts")? != 0 {
            bail!("text_config: n_shared_experts = {} unsupported (fe-inks has routed experts only)", o.us("n_shared_experts")?);
        }
        let (hidden, layers) = (o.us("hidden_size")?, o.us("num_hidden_layers")?);
        let (q_heads, kv_heads, head_dim) = (o.us("num_attention_heads")?, o.us("num_key_value_heads")?, o.us("head_dim")?);
        if o.us("swa_head_dim")? != head_dim
            || o.us("swa_num_attention_heads")? != q_heads
            || o.us("swa_num_key_value_heads")? != kv_heads
        {
            bail!("text_config: sliding layers with their own head geometry (swa_*) unsupported");
        }
        if head_dim != 128 {
            bail!("text_config: head_dim {head_dim} unsupported (the attention kernels are 128 wide)");
        }
        if hidden == 0 || hidden % 128 != 0 {
            bail!("text_config: hidden_size {hidden} is not a multiple of 128 (EXL3 Hadamard blocks)");
        }
        if kv_heads == 0 || q_heads % kv_heads != 0 {
            bail!("text_config: {q_heads} query heads over {kv_heads} KV heads");
        }
        let taps = o.us("sconv_kernel_size")?;
        if taps != 4 {
            bail!("text_config: sconv_kernel_size {taps} unsupported (the short convolutions have 4 taps)");
        }
        let block_layers = o.us("n_layers_per_attn_res_block")?;
        if block_layers == 0 || layers % block_layers != 0 {
            bail!("text_config: {layers} layers do not make whole attention-residual blocks of {block_layers}");
        }
        let local_layers = o.list("local_layer_ids")?;
        ascending_unique("text_config.local_layer_ids", &local_layers, layers)?;
        let global_layers: Vec<usize> = (0..layers).filter(|l| !local_layers.contains(l)).collect();
        // the full-attention layer closes each attention-residual block (5, 11, ..., 47 on Small and Mini)
        let rule: Vec<usize> = (0..layers).filter(|l| l % block_layers == block_layers - 1).collect();
        if global_layers != rule {
            bail!("text_config: full-attention layers {global_layers:?} are not the last layer of each block of {block_layers} ({rule:?})");
        }
        let (vocab, vocab_used) = (o.us("vocab_size")?, o.us("unpadded_vocab_size")?);
        if vocab_used == 0 || vocab_used > vocab {
            bail!("text_config: unpadded_vocab_size {vocab_used} vs vocab_size {vocab}");
        }
        let (experts, topk, inter) = (o.us("n_routed_experts")?, o.us("num_experts_per_tok")?, o.us("intermediate_size")?);
        if topk == 0 || topk > experts {
            bail!("text_config: top-{topk} of {experts} experts");
        }
        if inter % 128 != 0 {
            bail!("text_config: intermediate_size {inter} is not a multiple of 128");
        }
        let n_floor = o.f("log_scaling_n_floor")?;
        if n_floor <= 0.0 {
            bail!("text_config: log_scaling_n_floor {n_floor}");
        }
        let t = TextCfg {
            hidden,
            layers,
            vocab,
            vocab_used,
            q_heads,
            kv_heads,
            head_dim,
            d_rel: o.us("d_rel")?,
            rel_extent: o.us("rel_extent")?,
            log_scaling_n_floor: n_floor,
            log_scaling_alpha: o.f("log_scaling_alpha")?,
            rms_eps: o.f("rms_norm_eps")?,
            qk_clip: o.f("qk_l2_clip_threshold")?,
            rel_clip: o.f("rel_l2_clip_threshold")?,
            local_layers,
            global_layers,
            window: o.us("sliding_window_size")?,
            sconv_taps: taps,
            final_softcap: o.f("final_logit_softcapping")?,
            block_layers,
            experts,
            topk,
            inter,
            gate_softcap: o.f("mlp_gate_softcap")?,
            up_softcap: o.f("mlp_up_softcap")?,
            route_scale: o.f("route_scale")?,
            max_len: o.us("model_max_length")?,
        };
        Ok(t)
    }

    pub fn is_global(&self, layer: usize) -> bool {
        self.global_layers.binary_search(&layer).is_ok()
    }
    /// Attention-residual blocks (8 on Small).
    pub fn blocks(&self) -> usize {
        self.layers / self.block_layers
    }
    pub fn block_of(&self, layer: usize) -> usize {
        layer / self.block_layers
    }
    /// Query heads per KV head (6 on Small).
    pub fn gqa(&self) -> usize {
        self.q_heads / self.kv_heads
    }
    /// Width of the query (and of the attention output gate): q_heads x head_dim.
    pub fn q_width(&self) -> usize {
        self.q_heads * self.head_dim
    }
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Rows of `wr_du` (relative-position queries): q_heads x d_rel.
    pub fn rel_width(&self) -> usize {
        self.q_heads * self.d_rel
    }
}

impl MtpCfg {
    fn parse(v: &Value, text: &TextCfg) -> Result<Self> {
        let o = Obj::new("mtp_config", v)?;
        o.only(MTP_KEYS)?;
        o.need_s("torch_dtype", "bfloat16")?;
        o.need_b("q_bias", false)?;
        o.need_b("o_bias", false)?;
        o.need_s("markov_head_type", "rnn_hidden")?;
        let (hidden, layers) = (o.us("hidden_size")?, o.us("num_hidden_layers")?);
        if hidden != text.hidden {
            bail!("mtp_config: hidden_size {hidden} differs from the text model's {}", text.hidden);
        }
        let (q_heads, kv_heads, head_dim) = (o.us("num_attention_heads")?, o.us("num_key_value_heads")?, o.us("head_dim")?);
        if head_dim != 128 || kv_heads == 0 || q_heads % kv_heads != 0 {
            bail!("mtp_config: {q_heads} q / {kv_heads} kv heads of {head_dim} unsupported");
        }
        let local_layers = o.list("local_layer_ids")?;
        ascending_unique("mtp_config.local_layer_ids", &local_layers, layers)?;
        let taps = o.list("target_layer_ids")?;
        ascending_unique("mtp_config.target_layer_ids", &taps, text.layers + 1)?;
        let inter = o.us("intermediate_size")?;
        if inter % 128 != 0 {
            bail!("mtp_config: intermediate_size {inter} is not a multiple of 128");
        }
        Ok(MtpCfg {
            hidden,
            layers,
            q_heads,
            kv_heads,
            head_dim,
            inter,
            local_layers,
            window: o.us("sliding_window_size")?,
            block_size: o.us("block_size")?,
            markov_rank: o.us("markov_rank")?,
            rope_theta: o.f("rope_theta")?,
            rms_eps: o.f("rms_norm_eps")?,
            taps,
        })
    }
    pub fn is_global(&self, layer: usize) -> bool {
        !self.local_layers.contains(&layer)
    }
}

impl VisionCfg {
    fn parse(v: &Value) -> Result<Self> {
        let o = Obj::new("vision_config", v)?;
        o.only(VISION_KEYS)?;
        o.need_b("projector_bias", false)?;
        Ok(VisionCfg {
            hidden: o.us("hidden_size")?,
            layers: o.us("num_hidden_layers")?,
            heads: o.us("num_attention_heads")?,
            mlp_ratio: o.f("mlp_ratio")?,
            patch: o.us("native_patch_size")?,
            temporal_patch: o.us("temporal_patch_size")?,
            merge: o.us("adapter_merge_size")?,
            proj_hidden: o.us("projection_hidden_dim")?,
            posemb_grid: o.us("posemb_grid_size")?,
            ln_eps: o.f("layer_norm_eps")?,
        })
    }
}

impl Quant {
    fn parse(v: &Value) -> Result<Self> {
        let o = Obj::new("quantization_config", v)?;
        match o.s("quant_method")? {
            "exl3" => {
                o.only(&["quant_method", "bits_per_weight", "head_bits", "codebook", "out_scales", "note", "attention_bits"])?;
                o.need_s("codebook", "mul1")?;
                o.need_s("out_scales", "always")?;
                Ok(Quant::Exl3 { bpw: o.f("bits_per_weight")?, attention_bits: o.f("attention_bits")?, head_bits: o.f("head_bits")? })
            }
            "modelopt" => {
                o.only(&["quant_method", "quant_algo"])?;
                Ok(Quant::ModelOpt { algo: o.s("quant_algo")?.to_string() })
            }
            m => bail!("quantization_config: quant_method {m:?} unsupported"),
        }
    }
}

impl InksConfig {
    pub fn parse(v: &Value) -> Result<Self> {
        let o = Obj::new("config.json", v)?;
        o.only(TOP_KEYS)?;
        o.need_s("model_type", "inkling2")?;
        let arch = o.get("architectures")?;
        if arch.as_array().map(|a| a.len() == 1 && a[0] == "Inkling2ForConditionalGeneration") != Some(true) {
            bail!("config.json: architectures {arch} unsupported");
        }
        let text = TextCfg::parse(o.get("text_config")?)?;
        let mtp = MtpCfg::parse(o.get("mtp_config")?, &text)?;
        let vision = VisionCfg::parse(o.get("vision_config")?)?;
        let quant = Quant::parse(o.get("quantization_config")?)?;
        let eos = o.us("eos_token_id")? as u32;
        Ok(InksConfig { text, mtp, vision, quant, eos, overrides: Vec::new() })
    }

    /// The config path the engine uses: the pack's config.json checked against the source model's, with
    /// `log_scaling_n_floor` set to `LOG_SCALING_N_FLOOR` (8192). Taken from the pack when it says 8192, else from
    /// the source config (recorded in `overrides`); fails when neither says 8192. Everything else must agree
    /// (`check_same_model`).
    pub fn for_pack(pack: &str, source: &str) -> Result<InksConfig> {
        let mut p = Self::from_str(pack).context("pack config.json")?;
        let mut s = Self::from_str(source).context("source config.json")?;
        let (pn, sn) = (p.text.log_scaling_n_floor, s.text.log_scaling_n_floor);
        if pn != LOG_SCALING_N_FLOOR {
            if sn != LOG_SCALING_N_FLOOR {
                bail!("log_scaling_n_floor: the pack says {pn} and the source config {sn}; neither is the released {LOG_SCALING_N_FLOOR}");
            }
            p.overrides.push(format!(
                "text_config.log_scaling_n_floor {pn} (pack) -> {LOG_SCALING_N_FLOOR} (source config; the released value since source 1df2d97d)"
            ));
        }
        p.text.log_scaling_n_floor = LOG_SCALING_N_FLOOR;
        s.text.log_scaling_n_floor = LOG_SCALING_N_FLOOR;
        p.check_same_model(&s)?;
        Ok(p)
    }

    /// `for_pack` on `<dir>/config.json` and the source config: `INKS_SOURCE_CONFIG` if set, else `SOURCE_CONFIG`.
    pub fn load_pack(dir: &Path) -> Result<InksConfig> {
        let path = dir.join("config.json");
        let pack = std::fs::read_to_string(&path).with_context(|| format!("read {path:?}"))?;
        let source = match std::env::var("INKS_SOURCE_CONFIG") {
            Ok(f) => std::fs::read_to_string(&f).with_context(|| format!("read {f}"))?,
            Err(_) => SOURCE_CONFIG.to_string(),
        };
        Self::for_pack(&pack, &source).with_context(|| format!("{path:?}"))
    }
    /// A pack's config against the source model's: everything but the storage format must agree (after the
    /// overrides). On the E255 pack the only other differences are `quantization_config` and the stale
    /// `log_scaling_n_floor`.
    pub fn check_same_model(&self, source: &InksConfig) -> Result<()> {
        if self.text != source.text {
            bail!("text_config differs from the source model's:
{:?}
{:?}", self.text, source.text);
        }
        if self.mtp != source.mtp || self.vision != source.vision || self.eos != source.eos {
            bail!("mtp_config, vision_config or eos_token_id differ from the source model's");
        }
        Ok(())
    }
    pub fn from_str(s: &str) -> Result<Self> {
        Self::parse(&serde_json::from_str(s).context("config.json: not JSON")?)
    }
    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("read {path:?}"))?;
        Self::from_str(&s).with_context(|| format!("{path:?}"))
    }
    /// The checkpoint must be the EXL3 pack (the source release's NVFP4 / MXFP8 experts are not loaded here).
    pub fn require_exl3(&self) -> Result<()> {
        match &self.quant {
            Quant::Exl3 { .. } => Ok(()),
            Quant::ModelOpt { algo } => bail!("quantization {algo} (modelopt): fe-inks loads the EXL3 pack only"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const ORIG: &str = include_str!("../fixtures/orig-885d78bf-config.json");
    pub(crate) const E255: &str = include_str!("../fixtures/e255-70442b51-config.json");

    #[test]
    fn small_geometry_from_the_source_config() {
        let c = InksConfig::from_str(ORIG).unwrap();
        let t = &c.text;
        assert_eq!((t.hidden, t.layers, t.q_heads, t.kv_heads, t.gqa(), t.head_dim), (4608, 48, 48, 8, 6, 128));
        assert_eq!((t.experts, t.topk, t.inter), (384, 8, 2304));
        assert_eq!(t.global_layers, (0..8).map(|b| 6 * b + 5).collect::<Vec<_>>());
        assert_eq!(t.local_layers.len(), 40);
        assert_eq!((t.blocks(), t.block_of(47), t.block_of(6)), (8, 7, 1));
        assert_eq!((t.d_rel, t.rel_extent, t.window), (16, 1024, 1024));
        assert_eq!(t.log_scaling_n_floor, 8192.0);
        assert!(c.overrides.is_empty());
        assert_eq!((t.vocab, t.vocab_used), (201024, 200058));
        assert_eq!((t.q_width(), t.kv_width(), t.rel_width()), (6144, 1024, 768));
        assert_eq!((t.gate_softcap, t.up_softcap, t.route_scale, t.final_softcap), (4.0, 25.0, 8.0, 30.0));
        assert_eq!((c.mtp.layers, c.mtp.inter, c.mtp.block_size, c.mtp.markov_rank), (5, 18432, 8, 256));
        assert_eq!(c.mtp.taps, vec![5, 11, 17, 23, 29, 35, 41, 48]);
        assert_eq!(c.mtp.local_layers, vec![0, 1, 3, 4]);
        assert!(c.mtp.is_global(2) && !c.mtp.is_global(3));
        assert_eq!((c.vision.hidden, c.vision.layers, c.vision.heads, c.vision.proj_hidden), (1024, 23, 16, 4096));
        assert_eq!(c.quant, Quant::ModelOpt { algo: "NVFP4".into() });
        assert!(c.require_exl3().is_err());
    }

    #[test]
    fn e255_pack_config_differs_from_the_source_only_in_quantization_and_n_floor() {
        let o = InksConfig::from_str(ORIG).unwrap();
        assert_eq!(InksConfig::from_str(E255).unwrap().text.log_scaling_n_floor, 128000.0);
        let e = InksConfig::for_pack(E255, ORIG).unwrap();
        e.require_exl3().unwrap();
        assert_eq!(e.quant, Quant::Exl3 { bpw: 2.549, attention_bits: 6.0, head_bits: 8.0 });
        // the pack's file says 128000 (copied from source revision 2ad1157); Ferrite runs the released 8192
        let raw: Value = serde_json::from_str(E255).unwrap();
        assert_eq!(raw["text_config"]["log_scaling_n_floor"], 128000);
        assert_eq!(e.text.log_scaling_n_floor, LOG_SCALING_N_FLOOR);
        assert_eq!(e.text.log_scaling_n_floor, 8192.0);
        assert_eq!(e.overrides.len(), 1);
        assert!(e.overrides[0].contains("log_scaling_n_floor 128000 (pack) -> 8192 (source config"));
        // after the override the two configs describe the same model
        e.check_same_model(&o).unwrap();
        // raw JSON: apart from quantization_config, log_scaling_n_floor is the only field that differs
        let mut a: Value = serde_json::from_str(ORIG).unwrap();
        let mut b = raw.clone();
        for v in [&mut a, &mut b] {
            v.as_object_mut().unwrap().remove("quantization_config");
            v["text_config"]["log_scaling_n_floor"] = 0.into();
        }
        assert_eq!(a, b);
    }

    #[test]
    fn n_floor_is_8192_or_the_config_path_fails() {
        let with = |v: i64| {
            let mut x: Value = serde_json::from_str(ORIG).unwrap();
            x["text_config"]["log_scaling_n_floor"] = v.into();
            x.to_string()
        };
        // neither the pack nor the source config says 8192: refused
        let e = format!("{:#}", InksConfig::for_pack(E255, E255).unwrap_err());
        assert!(e.contains("neither is the released 8192"), "{e}");
        assert!(InksConfig::for_pack(&with(4096), &with(4096)).is_err());
        // the pack says 8192: no override, whatever the source says
        let c = InksConfig::for_pack(ORIG, &with(128000)).unwrap();
        assert_eq!((c.text.log_scaling_n_floor, c.overrides.len()), (8192.0, 0));
        // the source config shipped in the crate says 8192
        assert_eq!(InksConfig::from_str(SOURCE_CONFIG).unwrap().text.log_scaling_n_floor, LOG_SCALING_N_FLOOR);
        // a pack that is another model is refused even with the right n_floor
        let mut k7: Value = serde_json::from_str(E255).unwrap();
        k7["text_config"]["num_experts_per_tok"] = 7.into();
        assert!(InksConfig::for_pack(&k7.to_string(), ORIG).is_err());
        let o = InksConfig::from_str(ORIG).unwrap();
        let m = edit(|v| v["mtp_config"]["markov_rank"] = 128.into()).unwrap();
        assert!(m.check_same_model(&o).is_err());
    }

    fn edit(f: impl FnOnce(&mut Value)) -> Result<InksConfig> {
        let mut v: Value = serde_json::from_str(ORIG).unwrap();
        f(&mut v);
        InksConfig::parse(&v)
    }

    #[test]
    fn unsupported_settings_are_refused_by_name() {
        let err = |f: fn(&mut Value)| format!("{:#}", edit(f).unwrap_err());
        assert!(err(|v| v["text_config"]["loop_config"] = serde_json::json!({"num_passes": 3})).contains("looped"));
        assert!(err(|v| v["text_config"]["n_shared_experts"] = 1.into()).contains("n_shared_experts"));
        assert!(err(|v| v["text_config"]["q_bias"] = true.into()).contains("q_bias"));
        assert!(err(|v| v["text_config"]["swa_num_key_value_heads"] = 4.into()).contains("swa_"));
        assert!(err(|v| {
            v["text_config"]["head_dim"] = 64.into();
            v["text_config"]["swa_head_dim"] = 64.into();
        })
        .contains("head_dim"));
        assert!(err(|v| v["text_config"]["sconv_kernel_size"] = 3.into()).contains("sconv_kernel_size"));
        assert!(err(|v| v["text_config"]["new_thing"] = 1.into()).contains("new_thing"));
        assert!(err(|v| v["text_config"]["attn_res_normalize_values"] = false.into()).contains("attn_res_normalize_values"));
        assert!(err(|v| v["text_config"]["local_layer_ids"][5] = 5.into()).contains("full-attention layers"));
        assert!(err(|v| v["text_config"]["num_hidden_layers"] = 47.into()).contains("blocks"));
        assert!(err(|v| v["mtp_config"]["markov_head_type"] = "linear".into()).contains("markov_head_type"));
        assert!(err(|v| v["vision_config"]["projector_bias"] = true.into()).contains("projector_bias"));
        assert!(err(|v| v["model_type"] = "inkling".into()).contains("model_type"));
        assert!(err(|v| v["quantization_config"]["quant_method"] = "gptq".into()).contains("gptq"));
        // geometry is read, not assumed: a 4-block model with 24 layers parses
        let c = edit(|v| {
            v["text_config"]["num_hidden_layers"] = 24.into();
            v["text_config"]["local_layer_ids"] = serde_json::json!([0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]);
            v["mtp_config"]["target_layer_ids"] = serde_json::json!([5, 11, 17, 24]);
        })
        .unwrap();
        assert_eq!((c.text.blocks(), c.text.global_layers.clone()), (4, vec![5, 11, 17, 23]));
    }
}
