//! GLM-5.3 (transformers `glm_moe_dsa`) on Ferrite: model folder format `glm53-t-v1`.
//!
//! - [`cfg`]: the model configuration and the checks of the shapes the kernels are written for.
//! - [`st`]: a small safetensors reader (pread, page cache dropped behind each read).
//! - [`plan`]: which layers and which routed experts go to which card, what stays in RAM.
//! - [`load`]: weights to the cards, RAM experts into fe-tq's striped store through one sequential reader.
//! - [`engine`]: the decode-row forward (1-8 rows a step): embeddings, MLA attention in absorbed form with the DSA
//!   indexer, router, shared expert, routed experts on the layer's card and on the CPU, final norm and head.
//!
//! The CPU experts are handed over inside the card's stream without a host sync: flags in pinned memory
//! (`Stream::write_value32` / `wait_value32`), the pattern of fe-fnext `fast`, so the same sequence can later be
//! captured into one CUDA graph a step.
pub mod cfg;
pub mod cpupf;
pub mod dec;
pub mod engine;
pub mod load;
pub mod mtp;
pub mod park;
pub mod pf;
pub mod picks;
pub mod pipe;
pub mod plan;
pub mod spec;
pub mod st;

/// The process's memory after the load, for the log: resident, swapped out, in transparent huge pages (from
/// /proc/self/status and /proc/self/smaps_rollup). Swapped-out or split pages of the RAM store show up here.
pub fn proc_mem() -> String {
    let kb = |f: &str, k: &str| -> f64 {
        std::fs::read_to_string(f).ok().and_then(|t| t.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())).unwrap_or(-1.0)
    };
    let g = |v: f64| v / (1u64 << 20) as f64;
    format!("process memory: resident {:.1} GiB, swapped out {:.3} GiB, anonymous huge pages {:.1} GiB, locked {:.1} GiB",
        g(kb("/proc/self/status", "VmRSS:")), g(kb("/proc/self/status", "VmSwap:")), g(kb("/proc/self/smaps_rollup", "AnonHugePages:")),
        g(kb("/proc/self/status", "VmLck:")))
}

pub static K_GLM_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_glm.cubin"));
/// The architecture the kernels were built for.
pub const KARCH: &str = env!("FE_KARCH_BUILT");
/// Most rows one step takes (fe-tq and k-glmt take 8 activation rows a call).
pub const RMAX: usize = 8;
