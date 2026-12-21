//! Minimal safetensors writer for the reference dumps (F32 / I32 tensors).
use anyhow::Result;
use std::io::Write;

pub enum T<'a> {
    F32(&'a [f32], Vec<usize>),
    I32(&'a [i32], Vec<usize>),
}

pub fn save(path: &std::path::Path, ts: &[(&str, T)]) -> Result<()> {
    let mut hdr = serde_json::Map::new();
    let mut off = 0usize;
    for (name, t) in ts {
        let (dt, shape, n) = match t {
            T::F32(v, s) => ("F32", s.clone(), v.len() * 4),
            T::I32(v, s) => ("I32", s.clone(), v.len() * 4),
        };
        hdr.insert(name.to_string(), serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}));
        off += n;
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&(h.len() as u64).to_le_bytes())?;
    f.write_all(&h)?;
    for (_, t) in ts {
        match t {
            T::F32(v, _) => {
                for x in v.iter() {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
            T::I32(v, _) => {
                for x in v.iter() {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
        }
    }
    f.flush()?;
    Ok(())
}
