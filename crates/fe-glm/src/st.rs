//! Minimal safetensors reader for one file (pread; the page cache is dropped behind each read).
use anyhow::{bail, Context as _, Result};
use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub bytes: usize,
}

pub struct StFile {
    f: File,
    pub tensors: HashMap<String, Tensor>,
}

impl StFile {
    pub fn open(p: &Path) -> Result<StFile> {
        let f = File::open(p).with_context(|| format!("open {p:?}"))?;
        let mut n8 = [0u8; 8];
        f.read_exact_at(&mut n8, 0)?;
        let n = u64::from_le_bytes(n8) as usize;
        let mut hb = vec![0u8; n];
        f.read_exact_at(&mut hb, 8)?;
        let h: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&hb)?;
        let mut tensors = HashMap::new();
        for (k, v) in h {
            if k == "__metadata__" {
                continue;
            }
            let (a, b) = (v["data_offsets"][0].as_u64().unwrap_or(0), v["data_offsets"][1].as_u64().unwrap_or(0));
            tensors.insert(k, Tensor {
                dtype: v["dtype"].as_str().unwrap_or("").to_string(),
                shape: v["shape"].as_array().map(|s| s.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect())
                    .unwrap_or_default(),
                offset: 8 + n as u64 + a,
                bytes: (b - a) as usize,
            });
        }
        Ok(StFile { f, tensors })
    }
    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).with_context(|| format!("tensor {name} not in the file"))
    }
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    /// The tensor's bytes; `dtype` and the element count are checked.
    pub fn read(&self, name: &str, dtype: &str, elems: usize) -> Result<Vec<u8>> {
        let t = self.get(name)?;
        let n: usize = t.shape.iter().product();
        if t.dtype != dtype || n != elems {
            bail!("tensor {name}: {} {:?}, expected {dtype} with {elems} elements", t.dtype, t.shape);
        }
        let mut v = vec![0u8; t.bytes];
        self.f.read_exact_at(&mut v, t.offset)?;
        unsafe { libc::posix_fadvise(self.f.as_raw_fd(), t.offset as i64, t.bytes as i64, libc::POSIX_FADV_DONTNEED) };
        Ok(v)
    }
    /// `len` bytes at `off` inside a tensor (rows of the embedding table).
    pub fn read_at(&self, name: &str, off: u64, dst: &mut [u8]) -> Result<()> {
        let t = self.get(name)?;
        if off as usize + dst.len() > t.bytes {
            bail!("tensor {name}: read past the end");
        }
        self.f.read_exact_at(dst, t.offset + off)?;
        Ok(())
    }
}
