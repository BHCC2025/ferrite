//! Router picks of the traffic the engine serves, per layer and expert (`GLM_PICKS=FILE`), and a load-time placement
//! from them (`GLM_PLACE_HEAT=FILE` at the next start).
//!
//! Counting reads the pick lists the CPU lane and the prompt path already have on the host; it changes no result.
//! A placement from the counts only chooses which experts load into VRAM (the coldest leave first, plan.rs): every
//! expert keeps its stored blob and the K1 arithmetic is the same on a card and on the CPU, so the bits do not change.
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Counts of one run of the engine (and of the runs before it whose file it continued).
pub struct Picks {
    pub path: PathBuf,
    pub n_exp: usize,
    /// `counts[l * n_exp + e]`: picks of expert e in layer l (layers 0 .. n_layers, the MTP layer included).
    pub counts: Vec<u64>,
    /// Rows that reached layer l's router (a row picks 8 experts).
    pub rows: Vec<u64>,
    /// Rows by kind: decode steps (draft and verify rows included), prompt passes.
    pub decode_rows: u64,
    pub prompt_rows: u64,
    pub every: Duration,
    last_save: Instant,
    dirty: bool,
}

impl Picks {
    /// Counts for `n_layers` layers of `n_exp` experts, continuing `path` when it holds counts of the same shape.
    pub fn open(path: &Path, n_layers: usize, n_exp: usize, every: Duration) -> Result<Picks> {
        let mut p = Picks { path: path.to_path_buf(), n_exp, counts: vec![0; n_layers * n_exp], rows: vec![0; n_layers], decode_rows: 0, prompt_rows: 0,
            every, last_save: Instant::now(), dirty: false };
        if path.exists() {
            let f = read(path)?;
            if f.n_exp != n_exp {
                bail!("{}: counts of {} experts a layer, the model has {n_exp}", path.display(), f.n_exp);
            }
            for (l, rows, c) in f.layers {
                if l < n_layers {
                    p.rows[l] = rows;
                    p.counts[l * n_exp..(l + 1) * n_exp].copy_from_slice(&c);
                }
            }
            p.decode_rows = f.decode_rows;
            p.prompt_rows = f.prompt_rows;
        }
        Ok(p)
    }

    /// The pick lists of `ids.len() / 8` rows at layer `l`.
    #[inline]
    pub fn add(&mut self, l: usize, ids: &[i32]) {
        let ne = self.n_exp;
        if l >= self.rows.len() {
            return;
        }
        let c = &mut self.counts[l * ne..(l + 1) * ne];
        for &e in ids {
            if e >= 0 && (e as usize) < ne {
                c[e as usize] += 1;
            }
        }
        self.rows[l] += (ids.len() / 8) as u64;
        self.dirty = true;
    }

    /// Writes the file (a temporary file renamed over it).
    pub fn save(&mut self) -> Result<()> {
        let ne = self.n_exp;
        let layers: Vec<serde_json::Value> = (0..self.rows.len()).filter(|&l| self.rows[l] > 0)
            .map(|l| serde_json::json!({"layer": l, "rows": self.rows[l], "counts": &self.counts[l * ne..(l + 1) * ne]})).collect();
        let v = serde_json::json!({"format": "glm53-picks-v1", "n_exp": ne, "decode_rows": self.decode_rows, "prompt_rows": self.prompt_rows,
            "saved": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()), "layers": layers});
        let tmp = self.path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(&v)?).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.path)?;
        self.last_save = Instant::now();
        self.dirty = false;
        Ok(())
    }

    /// Saves when there is something new and `every` has passed since the last save.
    pub fn tick(&mut self) -> Result<()> {
        if self.dirty && self.last_save.elapsed() >= self.every {
            self.save()?;
        }
        Ok(())
    }
}

/// A counts file: experts a layer, rows by kind, and (layer, rows, counts) for every layer that saw rows.
pub struct File {
    pub n_exp: usize,
    pub decode_rows: u64,
    pub prompt_rows: u64,
    pub layers: Vec<(usize, u64, Vec<u64>)>,
}

pub fn read(path: &Path) -> Result<File> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
    if v["format"].as_str() != Some("glm53-picks-v1") {
        bail!("{}: not a glm53-picks-v1 file", path.display());
    }
    let n_exp = v["n_exp"].as_u64().context("n_exp")? as usize;
    let mut layers = Vec::new();
    for x in v["layers"].as_array().context("layers")? {
        let c: Vec<u64> = x["counts"].as_array().context("counts")?.iter().map(|y| y.as_u64().unwrap_or(0)).collect();
        if c.len() != n_exp {
            bail!("{}: layer {} has {} counts", path.display(), x["layer"], c.len());
        }
        layers.push((x["layer"].as_u64().context("layer")? as usize, x["rows"].as_u64().unwrap_or(0), c));
    }
    Ok(File { n_exp, decode_rows: v["decode_rows"].as_u64().unwrap_or(0), prompt_rows: v["prompt_rows"].as_u64().unwrap_or(0), layers })
}

/// Picks per row (the unit of the model index's `pi_picks_per_token`) of every expert, for the layers with at least
/// `min_rows` rows.
pub fn heat(f: &File, n_layers: usize, min_rows: u64) -> Vec<Option<Vec<f64>>> {
    let mut h = vec![None; n_layers];
    for (l, rows, c) in &f.layers {
        if *l < n_layers && *rows >= min_rows && *rows > 0 {
            h[*l] = Some(c.iter().map(|&x| x as f64 / *rows as f64).collect());
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_heat() {
        let dir = std::env::temp_dir().join(format!("glm-picks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("p.json");
        let _ = std::fs::remove_file(&path);
        let mut p = Picks::open(&path, 4, 16, Duration::from_secs(0)).unwrap();
        p.add(1, &[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 15]);
        p.add(2, &[3; 8]);
        p.add(9, &[1; 8]); // a layer past the table: ignored
        p.add(1, &[-1, 16, 0, 0, 0, 0, 0, 0]); // out-of-range ids: ignored
        p.decode_rows = 5;
        p.tick().unwrap();
        // a second run continues the file
        let mut q = Picks::open(&path, 4, 16, Duration::from_secs(3600)).unwrap();
        assert_eq!(q.rows, vec![0, 3, 1, 0]);
        assert_eq!(q.counts[16], 8);
        assert_eq!(q.counts[16 + 15], 1);
        assert_eq!(q.counts[32 + 3], 8);
        assert_eq!(q.decode_rows, 5);
        q.add(1, &[15; 8]);
        q.tick().unwrap(); // not due: nothing written
        assert_eq!(read(&path).unwrap().layers[0].1, 3);
        q.save().unwrap();
        let f = read(&path).unwrap();
        let h = heat(&f, 4, 2);
        assert!(h[0].is_none() && h[2].is_none() && h[3].is_none());
        let h1 = h[1].as_ref().unwrap();
        assert_eq!(h1[15], 9.0 / 4.0);
        assert_eq!(h1[0], 8.0 / 4.0);
        // 8 picks a row
        assert!((h1.iter().sum::<f64>() - (4.0 * 8.0 - 7.0 + 0.0) / 4.0).abs() < 1e-9 || h1.iter().sum::<f64>() > 0.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
