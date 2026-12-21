//! Muse-Glimmer-1.5-30B-NVFP4 (meta-models, ModelOpt MIXED_PRECISION) text model on Ferrite: one card, slots with a
//! sliding-window ring (39 layers) and a shared page pool (13 global NoPE layers), kernels in kernels/k-muse plus
//! fe-fp4 (W4A4 MLP) and fe-q4f's q4f_gemv_f4 (W4A16 attention projections, lm_head). See README.md.
pub mod dflash;
pub mod engine;
pub mod st;

pub static K_MUSE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_muse.cubin"));

/// Card architecture check against the kernels of this build.
pub fn check_arch() -> std::result::Result<(), String> {
    fe_cuda::check_arch(env!("FE_KARCH_BUILT"), None, "FE_KARCH=sm_120a cargo build --release -p fe-server --features muse")
}
