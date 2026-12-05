//! Minimal safetensors reader (mmap, header JSON) for the expert tensors.
use anyhow::{bail, Context, Result};
use std::collections::HashMap;

pub struct Tensor {
    pub file: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub off: usize,
    pub len: usize,
}

pub struct Checkpoint {
    maps: Vec<memmap2::Mmap>,
    pub tensors: HashMap<String, Tensor>,
}

impl Checkpoint {
    pub fn open(dir: &std::path::Path) -> Result<Checkpoint> {
        let mut files: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
        files.sort();
        if files.is_empty() {
            bail!("{}: no safetensors", dir.display());
        }
        let mut maps = vec![];
        let mut tensors = HashMap::new();
        for (fi, p) in files.iter().enumerate() {
            let f = std::fs::File::open(p).with_context(|| p.display().to_string())?;
            let m = unsafe { memmap2::Mmap::map(&f)? };
            let hl = u64::from_le_bytes(m[..8].try_into().unwrap()) as usize;
            let h: serde_json::Value = serde_json::from_slice(&m[8..8 + hl])?;
            for (k, v) in h.as_object().context("header")? {
                if k == "__metadata__" {
                    continue;
                }
                let o = v["data_offsets"].as_array().context("offsets")?;
                let (a, b) = (o[0].as_u64().unwrap() as usize, o[1].as_u64().unwrap() as usize);
                tensors.insert(k.clone(), Tensor {
                    file: fi,
                    dtype: v["dtype"].as_str().unwrap_or("").into(),
                    shape: v["shape"].as_array().map(|s| s.iter().map(|x| x.as_u64().unwrap() as usize).collect()).unwrap_or_default(),
                    off: 8 + hl + a,
                    len: b - a,
                });
            }
            maps.push(m);
        }
        Ok(Checkpoint { maps, tensors })
    }
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        Ok(&self.maps[t.file][t.off..t.off + t.len])
    }
    pub fn scalar(&self, name: &str) -> Result<f32> {
        let b = self.bytes(name)?;
        let t = &self.tensors[name];
        match t.dtype.as_str() {
            "F32" => Ok(f32::from_le_bytes(b[..4].try_into().unwrap())),
            "BF16" => Ok(f32::from_bits((u16::from_le_bytes(b[..2].try_into().unwrap()) as u32) << 16)),
            d => bail!("{name}: scalar dtype {d}"),
        }
    }
}
