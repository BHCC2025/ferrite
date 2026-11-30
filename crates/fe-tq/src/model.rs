//! The expert index of a `glm53-t-v1` model folder (`experts/Lxx.json`) and of the test pack made from it.
use crate::{Fmt, HID, INTER};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

/// One routed expert of an index file.
#[derive(Clone, Debug)]
pub struct Entry {
    pub layer: u32,
    pub expert: u32,
    /// `pool` is `ram` (false: `card`).
    pub ram: bool,
    /// NUMA node hint (0-7) of a RAM expert, -1 for a card expert.
    pub node: i32,
    pub fmt: Fmt,
    /// Position and size of the blob in the experts file.
    pub offset: u64,
    pub bytes: u64,
    /// Router picks of this expert per token on the calibration text (0 if the index has none).
    pub picks: f64,
}

/// Offsets inside an expert blob: `(q, meta)` of gate, up and down, and the q / meta bytes per weight row of each.
/// Parts follow each other, each padded to 64 bytes.
pub fn blob_layout(f: Fmt) -> [(usize, usize); 3] {
    let mut o = [(0, 0); 3];
    let mut off = 0usize;
    for (t, part) in o.iter_mut().enumerate() {
        let (rows, cols) = if t < 2 { (INTER, HID) } else { (HID, INTER) };
        let q = rows * (cols / 256) * f.q_sb();
        let m = rows * (cols / 256) * f.meta_sb();
        *part = (off, (off + q).next_multiple_of(64));
        off = (part.1 + m).next_multiple_of(64);
    }
    o
}

fn entry(layer: u32, e: &Value) -> Result<Entry> {
    let tag = e["format"].as_str().context("format")?;
    let fmt = Fmt::parse(tag).with_context(|| format!("unknown format {tag}"))?;
    let lay = blob_layout(fmt);
    for (t, name) in ["gate", "up", "down"].iter().enumerate() {
        let p = &e["parts"][*name];
        if p["q_off"].as_u64() != Some(lay[t].0 as u64) || p["meta_off"].as_u64() != Some(lay[t].1 as u64) {
            bail!("expert {} of layer {layer}: part {name} is not where the {tag} layout puts it", e["expert"]);
        }
    }
    Ok(Entry {
        layer: e["layer"].as_u64().map(|l| l as u32).unwrap_or(layer),
        expert: e["expert"].as_u64().context("expert")? as u32,
        ram: e["pool"].as_str() == Some("ram"),
        node: e["node"].as_i64().unwrap_or(-1) as i32,
        fmt,
        offset: e["offset"].as_u64().context("offset")?,
        bytes: e["bytes"].as_u64().context("bytes")?,
        picks: e["pi_picks_per_token"].as_f64().unwrap_or(0.0),
    })
}

/// Reads `experts/Lxx.json`.
pub fn read_layer(path: &Path) -> Result<Vec<Entry>> {
    let v: Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
    let layer = v["layer"].as_u64().context("layer")? as u32;
    v["experts"].as_array().context("experts")?.iter().map(|e| entry(layer, e)).collect()
}

/// Reads the test pack index (`pack.json`): experts by format tag, each list stored in `<tag>.bin`.
pub fn read_pack(path: &Path) -> Result<Vec<(Fmt, Vec<Entry>)>> {
    let v: Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
    let mut out = Vec::new();
    for (tag, list) in v["formats"].as_object().context("formats")? {
        let fmt = Fmt::parse(tag).with_context(|| format!("unknown format {tag}"))?;
        out.push((fmt, list.as_array().context("list")?.iter().map(|e| entry(0, e)).collect::<Result<Vec<_>>>()?));
    }
    Ok(out)
}
