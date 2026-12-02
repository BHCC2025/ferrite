//! A whole forward over token sets (teacher forced from position 0), one or two ranks: embedding, the 48 layers, the
//! final attention residual and norm, the EXL3 head (vocabulary halves gathered), softcap 30 and the log-softmax over
//! the used vocabulary. Rank 0 writes `<out>/<set>/taps.{json,bin}` with top-128 ids and log-probs for the oracle's
//! scorer (score_kl.py ENGINE_DIR --sets ...).
//!
//! inks-run --sets code0,prose0 --tokdir DIR --out DIR [--pack DIR] [--rows N] [--chunk C]
//!          [--rank R --world 2 --fabric HOST:PORT] [--image-rows ref | own=DIR]
//!
//! Picture sets (the processor's placeholder 200054 repeated rows x cols times a picture): `--image-rows ref` takes the
//! oracle's picture rows (`<set>.imgrows.f32` in the token folder, bf16 values as f32: the text model alone);
//! `own=DIR` encodes the picture (`image_file` of the token folder's manifest.json, its file name looked up in DIR) with
//! the engine's tower on each rank (tower + text model). The rows replace the placeholders' rows after embed_norm.
use anyhow::{bail, ensure, Context, Result};
use fe_inks::model::{open, Model};
use fe_inks::taps::TapWriter;
use fe_inks::weights::Loader;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut pack = fe_inks::model_dir();
    let mut tokdir: PathBuf = std::env::var("INKS_TOKDIR").unwrap_or_default().into();
    let mut out: Option<PathBuf> = None;
    let mut sets: Vec<String> = Vec::new();
    let mut rows_arg: Option<usize> = None;
    let mut chunk: Option<usize> = None;
    let mut cmp_chunk: Option<usize> = None;
    let mut decode_steps: Option<usize> = None;
    let mut use_dec = false;
    let (mut rank, mut world, mut fab_addr) = (0usize, 1usize, std::env::var("INKS_FABRIC").unwrap_or_default());
    let mut image_rows: Option<String> = None;
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--pack" => pack = a.next().context("--pack")?.into(),
            "--tokdir" => tokdir = a.next().context("--tokdir")?.into(),
            "--out" => out = Some(a.next().context("--out")?.into()),
            "--sets" => sets = a.next().context("--sets")?.split(',').map(|s| s.to_string()).collect(),
            "--rows" => rows_arg = Some(a.next().context("--rows")?.parse()?),
            "--chunk" => chunk = Some(a.next().context("--chunk")?.parse()?),
            "--cmp-chunk" => cmp_chunk = Some(a.next().context("--cmp-chunk")?.parse()?),
            "--decode-steps" => decode_steps = Some(a.next().context("--decode-steps")?.parse()?),
            "--dec" => use_dec = true,
            "--rank" => rank = a.next().context("--rank")?.parse()?,
            "--world" => world = a.next().context("--world")?.parse()?,
            "--fabric" => fab_addr = a.next().context("--fabric")?,
            "--image-rows" => image_rows = Some(a.next().context("--image-rows ref | own=DIR")?),
            o => bail!("unknown argument {o}"),
        }
    }
    ensure!(!sets.is_empty(), "--sets");
    ensure!(!tokdir.as_os_str().is_empty(), "--tokdir DIR (or INKS_TOKDIR): the folder of the token sets (<set>.u32)");
    let out = out.context("--out DIR")?;
    let mut toks: Vec<Vec<u32>> = sets
        .iter()
        .map(|s| -> Result<Vec<u32>> {
            let b = std::fs::read(tokdir.join(format!("{s}.u32"))).with_context(|| format!("{s}.u32 in {tokdir:?}"))?;
            let v: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            Ok(match rows_arg {
                Some(r) => v[..r.min(v.len())].to_vec(),
                None => v,
            })
        })
        .collect::<Result<_>>()?;
    let ctx_n = toks.iter().map(|t| t.len()).max().unwrap_or(1);
    let cap = chunk.unwrap_or(ctx_n).min(ctx_n);
    let (c, st) = open(&pack)?;
    let ld = Loader::new(&c, &st, rank, world)?;
    let ctx = fe_cuda::Context::new(0)?;
    let fab = if world > 1 { Some(fe_fabric::Fabric::connect(rank as u32, &fe_inks::fabric_addr(&fab_addr)?)?) } else { None };
    let blocks_n = fe_exl3::linear::default_blocks(ctx.sm_count()? as u32);
    let mut m = Model::load(&ld, fab, cap, ctx_n, blocks_n)?;
    let t = c.text.clone();
    // picture sets: the placeholder runs as image ids, and their rows (the oracle's, or the engine's own encode)
    let mut pics: Vec<Vec<fe_ink::engine::ImageSpan>> = Vec::new();
    let mut vis: Option<fe_ink::vision::Vision> = None;
    for (set, ids) in sets.iter().zip(toks.iter_mut()) {
        let runs = fe_inks::images::image_runs(ids);
        if runs.is_empty() {
            pics.push(Vec::new());
            continue;
        }
        let d = t.hidden;
        let how = image_rows.as_deref().with_context(|| format!("{set}: a picture set needs --image-rows ref | own=DIR"))?;
        let spans: Vec<fe_ink::engine::ImageSpan> = if how == "ref" {
            let p = tokdir.join(format!("{set}.imgrows.f32"));
            let b = std::fs::read(&p).with_context(|| format!("{p:?}"))?;
            let f: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let total: usize = runs.iter().map(|r| r.1).sum();
            ensure!(f.len() == total * d, "{p:?}: {} values for {total} image rows of {d}", f.len());
            ensure!(f.iter().all(|v| v & 0xffff == 0), "{p:?}: not bf16 values");
            let mut at = 0;
            runs.iter().map(|&(pos, n)| {
                let rows: Vec<u16> = f[at * d..(at + n) * d].iter().map(|v| (v >> 16) as u16).collect();
                at += n;
                fe_ink::engine::ImageSpan { pos, rows: std::sync::Arc::new(rows) }
            }).collect()
        } else if let Some(dir) = how.strip_prefix("own=") {
            ensure!(runs.len() == 1, "{set}: own encode takes one picture a set");
            let man: serde_json::Value = serde_json::from_slice(&std::fs::read(tokdir.join("manifest.json")).context("manifest.json")?)?;
            let list = man.get("sets").and_then(|v| v.as_array()).context("manifest sets")?;
            let e = list.iter().find(|e| e["name"] == set.as_str()).with_context(|| format!("{set} in manifest.json"))?;
            let name = std::path::Path::new(e["image_file"].as_str().context("image_file")?).file_name().unwrap().to_owned();
            let rgb = fe_ink::vision::decode(&std::fs::read(std::path::Path::new(dir).join(&name))?)?;
            let pt = fe_ink::vision::preprocess(&rgb);
            ensure!(pt.tokens() == runs[0].1, "{set}: {} image tokens from the picture, {} placeholders", pt.tokens(), runs[0].1);
            if vis.is_none() {
                vis = Some(fe_inks::images::load_vision(&st, d)?);
            }
            let enc = vis.as_ref().unwrap().encode(&m.eng.s, &pt, false)?;
            vec![fe_ink::engine::ImageSpan { pos: runs[0].0, rows: std::sync::Arc::new(enc.bf16()) }]
        } else {
            bail!("--image-rows {how}: ref or own=DIR");
        };
        eprintln!("{set}: {} picture(s), {} image rows ({how})", spans.len(), runs.iter().map(|r| r.1).sum::<usize>());
        pics.push(spans);
    }
    drop(vis);
    if let Some(nd) = decode_steps {
        // decode KL: each set's first rows - nd tokens as one prefill, then its last nd tokens one decode row a step
        // (teacher forced: the reference token is fed, not the engine's pick); the nd decode rows are scored
        // (logit_positions). --dec routes the 1-row passes through the decode path (Model::enable_dec), as served.
        if use_dec {
            m.enable_dec(1)?;
        }
        for ((set, ids), spans) in sets.iter().zip(&toks).zip(&pics) {
            let rows = ids.len();
            ensure!(nd >= 1 && nd < rows, "{set}: {nd} decode steps of {rows} rows");
            let t1 = std::time::Instant::now();
            m.reset()?;
            m.set_images(0, spans.clone())?;
            // the prefill in chunks of the forward capacity (prompt family)
            let mut p0 = 0;
            while p0 < rows - nd {
                let n = cap.min(rows - nd - p0);
                m.forward_segs(&[(0, &ids[p0..p0 + n], true)])?;
                p0 += n;
            }
            let k = 128;
            let (mut tid, mut tlp) = (Vec::with_capacity(nd * k), Vec::with_capacity(nd * k));
            for i in rows - nd..rows {
                m.forward_segs(&[(0, &ids[i..i + 1], false)])?;
                if rank == 0 {
                    let (a, b) = top_k(&m.logits(0)?, k);
                    tid.extend(a);
                    tlp.extend(b);
                }
            }
            if rank == 0 {
                let mut w = TapWriter::new(&out.join(set), set, rows);
                w.add_i32("top128_ids", &[nd, k], &tid);
                w.add_f32("top128_logprobs", &[nd, k], &tlp);
                w.add_i32("logit_positions", &[nd], &((rows - nd) as i32..rows as i32).collect::<Vec<_>>());
                w.close()?;
                eprintln!("{set}: {} prefill rows, {nd} decode steps{}, {:.1} s", rows - nd, if use_dec { " (decode path)" } else { "" },
                    t1.elapsed().as_secs_f64());
            }
        }
        return Ok(());
    }
    for ((set, ids), spans) in sets.iter().zip(&toks).zip(&pics) {
        let rows = ids.len();
        let k = 128;
        let mut passes: Vec<(Vec<i32>, Vec<f32>)> = Vec::new();
        for (pi, ck) in std::iter::once(cap).chain(cmp_chunk).enumerate() {
        let t1 = std::time::Instant::now();
        m.reset()?;
        m.set_images(0, spans.clone())?;
        let (mut tid, mut tlp) = (Vec::with_capacity(rows * k), Vec::with_capacity(rows * k));
        let mut p0 = 0;
        while p0 < rows {
            let n = ck.min(cap).min(rows - p0);
            // every chunk on the prompt family (a 1-row tail too)
            m.forward_segs(&[(0, &ids[p0..p0 + n], true)])?;
            if rank == 0 {
                for r in 0..n {
                    let row = m.logits(r)?;
                    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let lse = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
                    let mut idx: Vec<usize> = (0..row.len()).collect();
                    idx.select_nth_unstable_by(k, |&a, &b| row[b].partial_cmp(&row[a]).unwrap());
                    let mut top: Vec<usize> = idx[..k].to_vec();
                    top.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
                    for &i in &top {
                        tid.push(i as i32);
                        tlp.push((row[i] as f64 - lse) as f32);
                    }
                }
            }
            p0 += n;
        }
        if rank == 0 && pi == 0 {
            let mut w = TapWriter::new(&out.join(set), set, rows);
            w.add_i32("top128_ids", &[rows, k], &tid);
            w.add_f32("top128_logprobs", &[rows, k], &tlp);
            w.close()?;
            eprintln!("{set}: {rows} rows, forward {:.1} s", t1.elapsed().as_secs_f64());
        }
        passes.push((tid, tlp));
        }
        if let (Some(c), true) = (cmp_chunk, rank == 0) {
            let (a, b) = (&passes[0], &passes[1]);
            let same = a.0 == b.0 && a.1.iter().zip(&b.1).all(|(x, y)| x.to_bits() == y.to_bits());
            let first = (0..rows).find(|&r| a.0[r * k..(r + 1) * k] != b.0[r * k..(r + 1) * k]
                || a.1[r * k..(r + 1) * k].iter().zip(&b.1[r * k..(r + 1) * k]).any(|(x, y)| x.to_bits() != y.to_bits()));
            eprintln!("{set}: chunks of {c} vs one pass of {cap}: {}", if same { "bitwise equal".to_string() } else { format!("DIFFERENT from row {first:?}") });
        }
        let _ = &t;
    }
    Ok(())
}

/// The k largest log-probabilities of a softcapped logits row (descending; ties: the lower id).
fn top_k(row: &[f32], k: usize) -> (Vec<i32>, Vec<f32>) {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.select_nth_unstable_by(k, |&a, &b| row[b].partial_cmp(&row[a]).unwrap());
    let mut top: Vec<usize> = idx[..k].to_vec();
    top.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    (top.iter().map(|&i| i as i32).collect(), top.iter().map(|&i| (row[i] as f64 - lse) as f32).collect())
}
