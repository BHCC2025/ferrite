//! Inkling-2-Small's vision tower against a reference (Mini's `ink-run vision-check`, the Small projector):
//!
//!   inks-vision check REF_DIR [--model PACK] [--reps R] [--strict-decode]
//!
//! REF_DIR holds manifest.json ({"images": [{name, file, tokens, rows, cols}]}) and, a picture, NAME.pixels.f32 (the
//! processor's patches), NAME.embeds.f32 (the projector rows, [tokens][4608] f32) and NAME.h_last.f32 (the backbone's last
//! hidden state, [1 + 4 tokens][1024]) of the HF reference (fp32 tower). Bar: min cosine of the projector rows >= 0.999
//! (for a picture whose decoded pixels differ from the reference's, a JPEG: the encoder on the reference's pixels).
//! Rank 0's encode only: no text model, the GPU memory of one encode.
use anyhow::{bail, Context, Result};
use fe_ink::vision;
use serde_json::Value;
use std::path::PathBuf;

fn rd(p: PathBuf) -> Result<Vec<f32>> {
    let b = std::fs::read(&p).with_context(|| format!("{p:?}"))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// (min cosine, mean cosine, max abs error) over rows of `d` values.
fn cmp(x: &[f32], y: &[f32], d: usize) -> (f64, f64, f64) {
    let (mut mn, mut sum, mut mx) = (f64::MAX, 0.0, 0.0f64);
    for (a, b) in x.chunks_exact(d).zip(y.chunks_exact(d)) {
        let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
        for (&u, &v) in a.iter().zip(b) {
            ab += u as f64 * v as f64;
            aa += u as f64 * u as f64;
            bb += v as f64 * v as f64;
            mx = mx.max((u as f64 - v as f64).abs());
        }
        let c = ab / (aa.sqrt() * bb.sqrt()).max(1e-30);
        mn = mn.min(c);
        sum += c;
    }
    (mn, sum / (x.len() / d).max(1) as f64, mx)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    if args.get(1).map(String::as_str) != Some("check") {
        bail!("usage: inks-vision check REF_DIR [--model PACK] [--reps R] [--strict-decode]");
    }
    let refdir = PathBuf::from(args.get(2).context("check REF_DIR")?);
    let pack = opt("--model").map(PathBuf::from).unwrap_or_else(fe_inks::model_dir);
    let reps: usize = opt("--reps").map(|s| s.parse().unwrap()).unwrap_or(2);
    let strict_decode = args.iter().any(|a| a == "--strict-decode");
    let man: Value = serde_json::from_slice(&std::fs::read(refdir.join("manifest.json")).context("manifest.json")?)?;
    let (cfg, st) = fe_inks::model::open(&pack)?;
    let d = cfg.text.hidden;
    let ctx = fe_cuda::Context::new(0)?;
    ctx.bind()?;
    let vis = fe_inks::images::load_vision(&st, d)?;
    let s = fe_cuda::Stream::new()?;
    let mut failed = 0;
    let (mut worst_cos, mut worst_err) = (f64::MAX, 0.0f64);
    let images = man["images"].as_array().context("manifest images")?;
    for im in images {
        let name = im["name"].as_str().unwrap();
        let ref_tokens = im["tokens"].as_u64().unwrap() as usize;
        let bytes = std::fs::read(refdir.join(im["file"].as_str().unwrap()))?;
        let rgb = vision::decode(&bytes)?;
        let pt = vision::preprocess(&rgb);
        let tokens = pt.tokens();
        let grid_ok = tokens == ref_tokens && pt.rows as u64 == im["rows"].as_u64().unwrap() && pt.cols as u64 == im["cols"].as_u64().unwrap();
        print!("{name}: {}x{} -> {} x {} = {tokens} tokens (reference {ref_tokens})", rgb.width, rgb.height, pt.rows, pt.cols);
        if !grid_ok {
            println!("  TOKEN COUNT DIFFERS\n  FAIL");
            failed += 1;
            continue;
        }
        let ref_px = rd(refdir.join(format!("{name}.pixels.f32")))?;
        let px_diff = pt.pixels.iter().zip(&ref_px).filter(|(a, b)| (**a - **b).abs() > 1e-6).count();
        println!("; pixels: {px_diff} of {} values differ; encoder needs {:.0} MiB", ref_px.len(), vis.work_bytes(tokens) as f64 / 1048576.0);
        let mut enc = None;
        let mut ms = vec![];
        for _ in 0..reps.max(1) {
            let t = std::time::Instant::now();
            enc = Some(vis.encode(&s, &pt, true)?);
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let enc = enc.unwrap();
        let ref_emb = rd(refdir.join(format!("{name}.embeds.f32")))?;
        let ref_h = rd(refdir.join(format!("{name}.h_last.f32")))?;
        anyhow::ensure!(ref_emb.len() == tokens * d, "{name}: reference rows {} values, expected {tokens} x {d}", ref_emb.len());
        let (mn, mean, mx) = cmp(&enc.embeds, &ref_emb, d);
        let (hmn, _, hmx) = cmp(enc.hidden.as_ref().unwrap(), &ref_h, vision::VD);
        let bfv: Vec<f32> = enc.bf16().iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let (bmn, _, bmx) = cmp(&bfv, &ref_emb, d);
        println!("  projector rows vs fp32 reference: min cosine {mn:.6}, mean {mean:.6}, max abs error {mx:.3e} (as bf16: min cosine {bmn:.6}, max abs error {bmx:.3e})");
        println!("  last hidden state: min cosine {hmn:.6}, max abs error {hmx:.3e}; encode {} ms", ms.iter().map(|m| format!("{m:.0}")).collect::<Vec<_>>().join(" / "));
        let mut ok = mn >= 0.999 || (px_diff > 0 && !strict_decode);
        if px_diff > 0 {
            let rp = vision::Patches { rows: pt.rows, cols: pt.cols, pixels: ref_px };
            let e2 = vis.encode(&s, &rp, false)?;
            let (mn2, mean2, mx2) = cmp(&e2.embeds, &ref_emb, d);
            println!("  encoder on the reference's pixels: min cosine {mn2:.6}, mean {mean2:.6}, max abs error {mx2:.3e}");
            ok = ok && mn2 >= 0.999;
            worst_cos = worst_cos.min(mn2);
            worst_err = worst_err.max(mx2);
        } else {
            worst_cos = worst_cos.min(mn);
            worst_err = worst_err.max(mx);
        }
        println!("  {}", if ok { "ok" } else { "FAIL" });
        if !ok {
            failed += 1;
        }
    }
    println!("inks-vision check: {} images, {failed} failed; encoder worst min cosine {worst_cos:.6}, worst max abs error {worst_err:.3e}", images.len());
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}
