//! Minimal sharded safetensors reader: the index, each shard's header, tensor bytes by positioned reads.
//! (fe-model has the engine's loader; this one keeps fe-exl3 testable on its own.)

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::{Error, Result};
use anyhow::Context as _;

/// What to do about a missing or short checkpoint file.
const DAMAGED: &str = "the model folder is incomplete or damaged: check it with scripts/fetch-models.sh --verify-only";

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file: usize,
    /// Absolute byte offset in the shard file.
    pub offset: u64,
    pub len: u64,
}

pub struct Checkpoint {
    pub dir: PathBuf,
    files: Vec<File>,
    names: Vec<PathBuf>,
    pub tensors: HashMap<String, TensorInfo>,
}

impl Checkpoint {
    /// Open `dir` holding `model.safetensors.index.json`, or a single `model.safetensors`, or else every `*.safetensors`
    /// file in it (packs shipped without an index, e.g. Inkling-2-Small E255's per-layer files).
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let idx = dir.join("model.safetensors.index.json");
        let mut shard_names: Vec<String> = Vec::new();
        if idx.exists() {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&idx).with_context(|| format!("reading {idx:?}"))?)
                .with_context(|| format!("parsing {idx:?}: {DAMAGED}"))?;
            let map = v["weight_map"].as_object().ok_or_else(|| Error::msg("index without weight_map"))?;
            for f in map.values() {
                let f = f.as_str().ok_or_else(|| Error::msg("weight_map value"))?.to_string();
                if !shard_names.contains(&f) {
                    shard_names.push(f);
                }
            }
            shard_names.sort();
        } else if dir.join("model.safetensors").exists() {
            shard_names.push("model.safetensors".into());
        } else {
            for e in std::fs::read_dir(&dir).with_context(|| format!("listing {dir:?}"))? {
                let name = e?.file_name().to_string_lossy().to_string();
                if name.ends_with(".safetensors") && !name.starts_with('.') {
                    shard_names.push(name);
                }
            }
            shard_names.sort();
            if shard_names.is_empty() {
                return Err(Error::msg(format!("{dir:?}: no model.safetensors.index.json and no .safetensors files")));
            }
        }
        let mut files = Vec::new();
        let mut names = Vec::new();
        let mut tensors = HashMap::new();
        for (fi, name) in shard_names.iter().enumerate() {
            let path = dir.join(name);
            let f = File::open(&path).with_context(|| format!("opening {path:?}: {DAMAGED}"))?;
            let mut n = [0u8; 8];
            f.read_exact_at(&mut n, 0).with_context(|| format!("reading {path:?}: {DAMAGED}"))?;
            let hlen = u64::from_le_bytes(n);
            let mut h = vec![0u8; hlen as usize];
            f.read_exact_at(&mut h, 8).with_context(|| format!("reading {path:?}: {DAMAGED}"))?;
            let v: serde_json::Value = serde_json::from_slice(&h).with_context(|| format!("parsing {path:?}: {DAMAGED}"))?;
            for (k, t) in v.as_object().ok_or_else(|| Error::msg("header"))? {
                if k == "__metadata__" {
                    continue;
                }
                let dtype = t["dtype"].as_str().unwrap_or("").to_string();
                let shape = t["shape"]
                    .as_array()
                    .ok_or_else(|| Error::msg("shape"))?
                    .iter()
                    .map(|d| d.as_u64().unwrap_or(0) as usize)
                    .collect();
                let off = t["data_offsets"].as_array().ok_or_else(|| Error::msg("data_offsets"))?;
                let (a, b) = (off[0].as_u64().unwrap_or(0), off[1].as_u64().unwrap_or(0));
                tensors.insert(k.clone(), TensorInfo { dtype, shape, file: fi, offset: 8 + hlen + a, len: b - a });
            }
            files.push(f);
            names.push(path);
        }
        Ok(Self { dir, files, names, tensors })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| Error::msg(format!("tensor {name} not in checkpoint")))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.info(name)?;
        let mut v = vec![0u8; t.len as usize];
        self.files[t.file].read_exact_at(&mut v, t.offset)
            .with_context(|| format!("reading {name} from {:?}: {DAMAGED}", self.names[t.file]))?;
        Ok(v)
    }

    /// A 16-bit tensor (f16 / bf16 / i16 / u16) as little-endian u16 words.
    pub fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        let b = self.read_bytes(name)?;
        if b.len() % 2 != 0 {
            return Err(Error::msg(format!("{name}: odd byte length")));
        }
        Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    pub fn read_u32(&self, name: &str) -> Result<Vec<u32>> {
        let b = self.read_bytes(name)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}
