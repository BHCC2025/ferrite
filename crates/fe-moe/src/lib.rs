//! fe-moe: DeepSeek-V4.1's MoE (routed EXL3 experts top-k + one shared expert) and Inkling-2-Small's (one EXL3 width
//! per expert, the softcapped SwiGLU, no shared expert) for ferrite.
//!
//! One `MoeLayer` holds a layer's experts on this rank (TP2: columns `width r ..` of w1 / w3, rows of w2), packed
//! into one device buffer per projection. `forward` computes this rank's partial of
//! `sum_s wts[r][s] * expert_s(x[r]) + shared(x[r])` for 1..max rows, with no host sync (graph-capturable), each
//! row's bits independent of the window. See `moe` for the launches and the math.
//!
//! The expert plans are TensorFold's grouped-expert settings (Apache-2.0); the experts run kernels/k-moe, which
//! decodes exllamav3's EXL3 format (MIT) with k-exl3's code. See NOTICE.

pub mod moe;

pub use anyhow::{Error, Result};
pub use moe::{
    b2_of, mix_table, pack_offsets, prompt_work_max, prompt_work_max_bm, Act, ExpertWidth, Kernels, MoeLayer, MoePromptWorkspace,
    MoeShape, MoeWorkspace, Path, MIX_B2, ROUTE_MAX,
};

/// The k-moe cubin for sm_121a.
pub static K_MOE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_moe.cubin"));
