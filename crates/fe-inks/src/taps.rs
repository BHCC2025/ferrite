//! Reader of the oracle's tap files (`<dir>/taps.json` + `taps.bin`, the format of /data2/inks/ref/scripts/tapio.py):
//! named tensors, bf16 / f16 / f32 / i32, row-major at 64-byte aligned offsets.
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct TapEnt {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
}

pub struct TapFile {
    pub set: String,
    pub n_tokens: usize,
    pub ents: HashMap<String, TapEnt>,
    f: File,
}

impl TapFile {
    pub fn open(dir: &Path) -> Result<TapFile> {
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("taps.json")).with_context(|| format!("{dir:?}/taps.json"))?)?;
        let mut ents = HashMap::new();
        for e in j["tensors"].as_array().context("tensors")? {
            let name = e["name"].as_str().context("name")?.to_string();
            let shape = e["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            ents.insert(name, TapEnt {
                dtype: e["dtype"].as_str().context("dtype")?.to_string(),
                shape,
                offset: e["offset"].as_u64().context("offset")?,
                nbytes: e["nbytes"].as_u64().context("nbytes")?,
            });
        }
        Ok(TapFile {
            set: j["set"].as_str().unwrap_or("").to_string(),
            n_tokens: j["n_tokens"].as_u64().unwrap_or(0) as usize,
            ents,
            f: File::open(dir.join("taps.bin")).with_context(|| format!("{dir:?}/taps.bin"))?,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.ents.contains_key(name)
    }

    fn raw(&self, name: &str) -> Result<(&TapEnt, Vec<u8>)> {
        let e = self.ents.get(name).with_context(|| format!("tap {name} not in {}", self.set))?;
        let mut b = vec![0u8; e.nbytes as usize];
        self.f.read_exact_at(&mut b, e.offset)?;
        Ok((e, b))
    }

    /// The tensor as f32 (bf16 / f16 widened, i32 converted) with its shape.
    pub fn f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (e, b) = self.raw(name)?;
        let v = match e.dtype.as_str() {
            "bf16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            "f32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "i32" => b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
            "f16" => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            d => bail!("{name}: dtype {d}"),
        };
        Ok((v, e.shape.clone()))
    }

    /// bf16 bits of a bf16 tensor.
    pub fn bf16(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        let (e, b) = self.raw(name)?;
        if e.dtype != "bf16" {
            bail!("{name}: {} not bf16", e.dtype);
        }
        Ok((b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), e.shape.clone()))
    }

    pub fn i32(&self, name: &str) -> Result<(Vec<i32>, Vec<usize>)> {
        let (e, b) = self.raw(name)?;
        if e.dtype != "i32" {
            bail!("{name}: {} not i32", e.dtype);
        }
        Ok((b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), e.shape.clone()))
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal
            let mut e2 = 113u32;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Round to nearest even bf16.
pub fn f32_to_bf16(f: f32) -> u16 {
    let b = f.to_bits();
    if f.is_nan() {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// ||a - b|| / ||b|| and max |a - b|.
pub fn rel_l2(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64) - (*y as f64);
        num += d * d;
        den += (*y as f64) * (*y as f64);
        mx = mx.max(d.abs());
    }
    ((num / den.max(1e-300)).sqrt(), mx)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conversions() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.960464477539063e-8);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(bf16_to_f32(0x4049)), 0x4049);
        // ties to even
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        let (r, m) = rel_l2(&[1.0, 2.0], &[1.0, 2.0]);
        assert_eq!((r, m), (0.0, 0.0));
    }
}

/// Writer of a tap folder in the same format (for engine dumps the oracle's scorer reads).
pub struct TapWriter {
    dir: std::path::PathBuf,
    set: String,
    n_tokens: usize,
    bin: Vec<u8>,
    ents: Vec<serde_json::Value>,
}

impl TapWriter {
    pub fn new(dir: &Path, set: &str, n_tokens: usize) -> TapWriter {
        TapWriter { dir: dir.to_path_buf(), set: set.to_string(), n_tokens, bin: Vec::new(), ents: Vec::new() }
    }
    fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        while self.bin.len() % 64 != 0 {
            self.bin.push(0);
        }
        self.ents.push(serde_json::json!({"name": name, "dtype": dtype, "shape": shape, "offset": self.bin.len(), "nbytes": bytes.len()}));
        self.bin.extend(bytes);
    }
    pub fn add_f32(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        self.add(name, "f32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    pub fn add_i32(&mut self, name: &str, shape: &[usize], v: &[i32]) {
        self.add(name, "i32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    pub fn add_bf16(&mut self, name: &str, shape: &[usize], v: &[u16]) {
        self.add(name, "bf16", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    pub fn close(self) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        std::fs::write(self.dir.join("taps.bin"), &self.bin)?;
        let j = serde_json::json!({"set": self.set, "n_tokens": self.n_tokens, "file": "taps.bin", "alignment": 64, "byte_order": "little",
            "tensors": self.ents});
        std::fs::write(self.dir.join("taps.json"), serde_json::to_vec(&j)?)?;
        Ok(())
    }
}
