//! Inkling-2-Small on Ferrite (48 layers, no loop, 384 experts), skeleton: the config read from config.json, a
//! reader for the many-file EXL3 pack (Evanguo12/Inkling-2-Small-EXL3-2.55bpw-2Spark, "E255"), its tensor map
//! and the two-rank split; the layer on one rank (engine.rs) with the width-generic kernels of k-inkm (src/inks.rs).
pub mod config;
pub mod draft;
pub mod dec;
pub mod engine;
pub mod follow;
pub mod images;
pub mod kern;
pub mod map;
pub mod model;
pub mod moe;
pub mod pcache;
pub mod plan;
pub mod refmoe;
pub mod snapplan;
pub mod spec;
pub mod split;
pub mod st;
pub mod taps;
pub mod weights;

pub use config::InksConfig;

/// Folder with the model files: `INKS_DIR`, else `$FERRITE_MODELS/Inkling-2-Small-E255` (`FERRITE_MODELS` default
/// /var/tmp/models).
pub fn model_dir() -> std::path::PathBuf {
    if let Ok(d) = std::env::var("INKS_DIR") {
        return d.into();
    }
    let base = std::env::var("FERRITE_MODELS").unwrap_or_else(|_| "/var/tmp/models".into());
    std::path::Path::new(&base).join("Inkling-2-Small-E255")
}

/// Rank 0's fabric address for a two-rank tool run: `--fabric HOST:PORT`, else `INKS_FABRIC`. There is no default
/// address (it is the site's: rank 0's address on the link between the two nodes).
pub fn fabric_addr(arg: &str) -> anyhow::Result<String> {
    anyhow::ensure!(!arg.is_empty(), "--world 2 needs rank 0's fabric address: --fabric HOST:PORT (or INKS_FABRIC=HOST:PORT), the same on both ranks");
    Ok(arg.to_string())
}
