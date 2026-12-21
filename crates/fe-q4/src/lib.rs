//! Qwen4-35B-A3B (RadixArk NVFP4 ModelOpt checkpoint) on one DGX Spark: config, weights, the multi-slot forward
//! (engine.rs, the correct path with taps for the oracle check). Kernels: kernels/k-q4s (simple / exact) and
//! kernels/k-q4f (fast). Architecture notes: the family is Flash-Next's (crates/fe-fnext).
#![allow(unsafe_op_in_unsafe_fn)]

pub mod config;
pub mod cpumoe;
pub mod dflash;
pub mod dump;
pub mod engine;
pub mod kvpool;
pub mod snap;
pub mod stage;
pub mod tp;
pub mod weights;

pub static K_Q4S_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_q4s.cubin"));
/// DFlash2 drafter kernels (kernels/k-q4df)
pub static K_Q4DF_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_q4df.cubin"));

/// The GPU architecture this crate's kernels were built for (FE_KARCH).
pub const KARCH: &str = env!("FE_KARCH_BUILT");

/// Fail fast when the card cannot run this build's kernels.
pub fn check_arch() -> Result<(), String> {
    fe_cuda::check_arch(KARCH, Some(1), "cargo build --release -p fe-q4")
}

/// The model folder: Q4_MODEL, else FERRITE_MODELS (default /var/tmp/models)/Qwen4-35B-A3B-NVFP4.
pub fn default_model() -> std::path::PathBuf {
    std::env::var("Q4_MODEL").map(Into::into).unwrap_or_else(|_| {
        let root = std::env::var("FERRITE_MODELS").unwrap_or_else(|_| "/var/tmp/models".into());
        format!("{root}/Qwen4-35B-A3B-NVFP4").into()
    })
}
