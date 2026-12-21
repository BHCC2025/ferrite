//! Engine-side dump in the PyTorch reference implementation's layout (a development tool, not in this repository):
//! `<out>/<prompt>/{meta.json, logits.safetensors, taps.safetensors, decode.safetensors, mtp.safetensors}`.
//!
//!   ferrite q4-dump --prompts DIR|FILE.ids.json[,..] --out DIR [--chunk 256] [--gen 64] [--only name,..]
use crate::engine::Model;
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// The oracle's tapped layers (streams after decoder layer i) and its top-k width.
pub const TAP_LAYERS: [i32; 7] = [0, 1, 2, 9, 19, 29, 39];
pub const TOPK: usize = 64;
/// Full logits / all tap positions / MTP only up to this many prompt tokens (else the last 256 tap positions).
pub const SHORT: usize = 1024;

/// A safetensors tensor: dtype ("F32" | "I32"), shape, little-endian bytes.
pub struct T(pub &'static str, pub Vec<usize>, pub Vec<u8>);

pub fn tf32(shape: Vec<usize>, v: &[f32]) -> T {
    T("F32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect())
}
pub fn ti32(shape: Vec<usize>, v: &[i32]) -> T {
    T("I32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect())
}

/// Write a safetensors file (header JSON padded to 8 bytes, then the tensors in name order).
pub fn write_st(path: &Path, ts: BTreeMap<String, T>) -> Result<()> {
    let mut hdr = serde_json::Map::new();
    let mut off = 0usize;
    for (k, t) in &ts {
        hdr.insert(k.clone(), serde_json::json!({"dtype": t.0, "shape": t.1, "data_offsets": [off, off + t.2.len()]}));
        off += t.2.len();
    }
    let mut h = serde_json::to_string(&hdr)?.into_bytes();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + off);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for t in ts.values() {
        out.extend_from_slice(&t.2);
    }
    std::fs::write(path, out).with_context(|| path.display().to_string())
}

/// Top-k ids / values (descending, lower id first on ties) and logsumexp (f64 accumulate) of one logits row.
pub fn top_lse(row: &[f32], k: usize) -> (Vec<i32>, Vec<f32>, f32) {
    let mut o: Vec<u32> = (0..row.len() as u32).collect();
    let cmp = |a: &u32, b: &u32| row[*b as usize].partial_cmp(&row[*a as usize]).unwrap().then(a.cmp(b));
    o.select_nth_unstable_by(k, cmp);
    o.truncate(k);
    o.sort_by(cmp);
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
    (o.iter().map(|&i| i as i32).collect(), o.iter().map(|&i| row[i as usize]).collect(), (m + s.ln()) as f32)
}

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b as u32
}

#[derive(Default)]
struct Rows {
    ids: Vec<i32>,
    vals: Vec<f32>,
    lse: Vec<f32>,
    full: Vec<f32>,
    n: usize,
}
impl Rows {
    fn push(&mut self, lg: &[f32], vocab: usize, keep_full: bool) {
        for r in lg.chunks(vocab) {
            let (i, v, l) = top_lse(r, TOPK);
            self.ids.extend(i);
            self.vals.extend(v);
            self.lse.push(l);
            if keep_full {
                self.full.extend_from_slice(r);
            }
            self.n += 1;
        }
    }
    fn save(self, prefix: &str, ts: &mut BTreeMap<String, T>, vocab: usize) {
        ts.insert(format!("{prefix}top_ids"), ti32(vec![self.n, TOPK], &self.ids));
        ts.insert(format!("{prefix}top_vals"), tf32(vec![self.n, TOPK], &self.vals));
        ts.insert(format!("{prefix}lse"), tf32(vec![self.n], &self.lse));
        if !self.full.is_empty() {
            ts.insert(format!("{prefix}logits"), tf32(vec![self.n, vocab], &self.full));
        }
    }
}

/// Dump one prompt (slot 0) into `dir`.
pub fn dump_prompt(m: &mut Model, name: &str, ids: &[u32], dir: &Path, chunk: usize, ngen: usize) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let vocab = m.c.vocab;
    let t_n = ids.len();
    let short = t_n <= SHORT;
    let tap0 = if short { 0 } else { t_n.saturating_sub(256) };
    m.reset_slot(0)?;
    m.taps.only = vec!["after_mlp".into(), "final_mixed".into()];
    m.taps.layers = TAP_LAYERS.iter().cloned().chain([-1]).collect();
    let mtp = m.has_mtp() && short;
    m.mtp_collect = if mtp { Some(vec![]) } else { None };
    m.idx_cap = if short { None } else { Some((t_n.saturating_sub(256), BTreeMap::new())) };
    // Q4_TP: the attention layers (and their indexers) sit on the ranks that hold their KV groups: every rank captures
    if let (Some(tp), Some((from, _))) = (m.tp.as_ref(), m.idx_cap.as_ref()) {
        let from = *from;
        tp.send(|| crate::tp::Cmd::IdxCap(Some(from)))?;
        tp.collect()?;
    }
    let mut lg_rows = Rows::default();
    let mut taps: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut last = vec![];
    let t0 = Instant::now();
    let mut p0 = 0;
    for ch in ids.chunks(chunk) {
        let n = ch.len();
        m.taps.on = p0 + n > tap0;
        let lr: Vec<usize> = (0..n).collect();
        let lg = m.forward_pf(&[(0, ch)], &lr)?;
        lg_rows.push(&lg, vocab, short);
        last = lg[(n - 1) * vocab..].to_vec();
        for (tn, il, cols, v) in std::mem::take(&mut m.taps.list) {
            let key = match (tn.as_str(), il) {
                ("after_mlp", l) if l >= 0 => format!("layer{l}"),
                ("final_mixed", -1) => "mixer".into(),
                _ => continue,
            };
            let skip = tap0.saturating_sub(p0).min(n);
            taps.entry(key).or_default().extend_from_slice(&v[skip * cols..]);
        }
        p0 += n;
    }
    m.taps.on = false;
    let prefill_s = t0.elapsed().as_secs_f64();
    let mut cap = m.idx_cap.take();
    if let (Some(tp), Some((_, map))) = (m.tp.as_ref(), cap.as_mut()) {
        // the workers' picks; a layer two ranks hold must have the same picks on both
        tp.send(|| crate::tp::Cmd::IdxCap(None))?;
        for (i, o) in tp.collect()?.into_iter().enumerate() {
            for (l, v) in o.idx.unwrap_or_default() {
                match map.get(&l) {
                    None => {
                        map.insert(l, v);
                    }
                    Some(v0) => anyhow::ensure!(*v0 == v, "Q4_TP: the indexer picks of layer {l} differ between rank {} and an earlier rank", i + 1),
                }
            }
        }
    }
    if let Some((_, map)) = cap {
        let mut ts = BTreeMap::new();
        for (l, v) in map {
            let pos: Vec<i32> = v.iter().map(|x| x.0 as i32).collect();
            let w = v.first().map_or(0, |x| x.1.len());
            let g: Vec<i32> = v.iter().flat_map(|x| x.1.iter().cloned()).collect();
            ts.insert(format!("layer{l}_positions"), ti32(vec![pos.len()], &pos));
            ts.insert(format!("layer{l}_groups"), ti32(vec![pos.len(), w], &g));
        }
        if !ts.is_empty() {
            write_st(&dir.join("indexer.safetensors"), ts)?;
        }
    }
    let mtp_rows = m.mtp_collect.take();
    let mut ts = BTreeMap::new();
    ts.insert("ids".to_string(), ti32(vec![t_n], &ids.iter().map(|&v| v as i32).collect::<Vec<_>>()));
    lg_rows.save("", &mut ts, vocab);
    write_st(&dir.join("logits.safetensors"), ts)?;
    let mut ts = BTreeMap::new();
    let pos: Vec<i32> = (tap0..t_n).map(|p| p as i32).collect();
    let np = pos.len();
    ts.insert("tap_positions".to_string(), ti32(vec![np], &pos));
    for (k, v) in taps {
        let cols = v.len() / np.max(1);
        ts.insert(k, tf32(vec![np, cols], &v));
    }
    write_st(&dir.join("taps.safetensors"), ts)?;
    // MTP: step 1 at every prompt position (positions 0..T-2 from the cache catch-up, T-1 from the first draft)
    let mut gen_ids = vec![argmax(&last)];
    let mut mtp_info = serde_json::Value::Null;
    if let Some(rows) = mtp_rows {
        let d = m.mtp_draft(&[(0, gen_ids[0])], 3)?;
        let (drafts, dl) = &d[0];
        let mut mr = Rows::default();
        mr.push(&rows, vocab, true);
        mr.push(&dl[0], vocab, true);
        let mut ch = Rows::default();
        for s in &dl[1..] {
            ch.push(s, vocab, false);
        }
        let mut ts = BTreeMap::new();
        mr.save("", &mut ts, vocab);
        ts.insert("chain_draft_ids".into(), ti32(vec![drafts.len()], &drafts.iter().map(|&v| v as i32).collect::<Vec<_>>()));
        ts.insert("chain_top_ids".into(), ti32(vec![ch.n, TOPK], &ch.ids));
        ts.insert("chain_lse".into(), tf32(vec![ch.n], &ch.lse));
        write_st(&dir.join("mtp.safetensors"), ts)?;
        mtp_info = serde_json::json!({"chain_draft_ids": drafts, "pos_offset": 0});
    }
    let t1 = Instant::now();
    let mut dr = Rows::default();
    while gen_ids.len() < ngen {
        let lg = m.forward(&[(0, &[*gen_ids.last().unwrap()])], &[0])?;
        dr.push(&lg, vocab, false);
        gen_ids.push(argmax(&lg));
    }
    let decode_s = t1.elapsed().as_secs_f64();
    let mut ts = BTreeMap::new();
    ts.insert("gen_ids".into(), ti32(vec![gen_ids.len()], &gen_ids.iter().map(|&v| v as i32).collect::<Vec<_>>()));
    dr.save("", &mut ts, vocab);
    write_st(&dir.join("decode.safetensors"), ts)?;
    let meta = serde_json::json!({
        "name": name, "n_tokens": t_n, "engine": "ferrite fe-q4 (engine.rs slow path)",
        "act_quant": std::env::var("Q4_EXPERT_INSCALE").unwrap_or_else(|_| "max (native)".into()),
        "tap_layers": TAP_LAYERS, "tap_positions": [tap0, t_n], "gen_ids": gen_ids,
        "timings": {"prefill_s": prefill_s, "decode_s": decode_s, "chunk": chunk}, "mtp": mtp_info,
    });
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    m.reset_slot(0)?;
    eprintln!("q4-dump: {name}: {t_n} tokens, prefill {prefill_s:.1} s, {} decode steps {decode_s:.1} s -> {}",
        gen_ids.len() - 1, dir.display());
    Ok(())
}

fn read_ids(p: &Path) -> Result<Vec<u32>> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).with_context(|| p.display().to_string())?)?;
    let arr = v.as_array().or_else(|| v.get("ids").and_then(|x| x.as_array())).context("ids.json: expected a list or {ids: [...]}")?;
    Ok(arr.iter().map(|x| x.as_u64().unwrap() as u32).collect())
}

/// `ferrite q4-dump ...` / `q4-run --dump`: args after the subcommand name.
pub fn cli(args: &[String]) -> Result<()> {
    let get = |k: &str| args.iter().position(|x| x == k).and_then(|i| args.get(i + 1)).cloned();
    let src = get("--prompts").context("--prompts DIR|FILE.ids.json[,..]")?;
    let out = get("--out").context("--out DIR")?;
    let chunk: usize = get("--chunk").and_then(|v| v.parse().ok()).unwrap_or(256);
    let ngen: usize = get("--gen").and_then(|v| v.parse().ok()).unwrap_or(64);
    let only: Vec<String> = get("--only").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    let mut files = vec![];
    for s in src.split(',') {
        let p = Path::new(s);
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(p)?.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|f| f.to_string_lossy().ends_with(".ids.json")).collect();
            v.sort();
            files.extend(v);
        } else {
            files.push(p.to_path_buf());
        }
    }
    let mut prompts = vec![];
    for f in files {
        let name = f.file_name().unwrap().to_string_lossy().trim_end_matches(".ids.json").to_string();
        if only.is_empty() || only.contains(&name) {
            prompts.push((name, read_ids(&f)?));
        }
    }
    anyhow::ensure!(!prompts.is_empty(), "no prompts");
    let longest = prompts.iter().map(|p| p.1.len()).max().unwrap();
    crate::check_arch().map_err(anyhow::Error::msg)?;
    let mut m = Model::load(&crate::default_model(), 1, longest + ngen + 64, chunk, chunk)?;
    for (name, ids) in &prompts {
        dump_prompt(&mut m, name, ids, &Path::new(&out).join(name), chunk, ngen)?;
    }
    Ok(())
}
