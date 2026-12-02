//! The draft head against reference blocks (the reference script's `dump`: one dir per block with manifest.json and raw .bin
//! tensors: n, anchor, ctx_taps [n-1][8][hidden] bf16, block_in, Y, f_rnn, base_logits, draft_tokens, step*.top8_ids). Loads only
//! what the head needs (the mtp weights, embedding, the EXL3 head), extends the draft context with the block's taps, drafts,
//! and compares: the block input bitwise, Y and f_rnn by relative error, the drafted tokens. Rank 0 prints.
//!
//! inks-draft-check --blocks DIR[,DIR..] [--pack DIR] [--fold FILE] [--rank R --world 2 --fabric HOST:PORT]
use anyhow::{bail, ensure, Context, Result};
use fe_inks::draft::{Draft, Target};
use fe_inks::model::open;
use fe_inks::weights::Loader;
use std::path::{Path, PathBuf};

fn bf(h: u16) -> f64 {
    f32::from_bits((h as u32) << 16) as f64
}

struct Ref {
    dir: PathBuf,
    man: Vec<serde_json::Value>,
}

impl Ref {
    fn open(dir: &Path) -> Result<Ref> {
        let man: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).with_context(|| format!("{dir:?}"))?)?;
        Ok(Ref { dir: dir.to_path_buf(), man: man.as_array().context("manifest")?.clone() })
    }
    fn raw(&self, name: &str) -> Result<Vec<u8>> {
        ensure!(self.man.iter().any(|e| e["name"] == name), "{name} not in {:?}", self.dir);
        Ok(std::fs::read(self.dir.join(format!("{name}.bin")))?)
    }
    fn u16(&self, name: &str) -> Result<Vec<u16>> {
        Ok(self.raw(name)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }
    fn i32(&self, name: &str) -> Result<Vec<i32>> {
        Ok(self.raw(name)?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

/// (max |a - b| / rms(b), rms(a - b) / rms(b), bitwise-equal count)
fn cmp(a: &[u16], b: &[u16]) -> (f64, f64, usize) {
    let n = a.len().min(b.len());
    let rms = (b[..n].iter().map(|&x| bf(x) * bf(x)).sum::<f64>() / n as f64).sqrt().max(1e-30);
    let (mut mx, mut sq, mut eq) = (0f64, 0f64, 0usize);
    for i in 0..n {
        let d = (bf(a[i]) - bf(b[i])).abs();
        mx = mx.max(d);
        sq += d * d;
        eq += (a[i] == b[i]) as usize;
    }
    (mx / rms, (sq / n as f64).sqrt() / rms, eq)
}

fn main() -> Result<()> {
    let mut pack = fe_inks::model_dir();
    let mut blocks: Vec<PathBuf> = Vec::new();
    let mut fold: Option<PathBuf> = None;
    let (mut rank, mut world, mut fab_addr) = (0usize, 1usize, std::env::var("INKS_FABRIC").unwrap_or_default());
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--pack" => pack = a.next().context("--pack")?.into(),
            "--blocks" => blocks = a.next().context("--blocks")?.split(',').map(PathBuf::from).collect(),
            "--fold" => fold = Some(a.next().context("--fold")?.into()),
            "--rank" => rank = a.next().context("--rank")?.parse()?,
            "--world" => world = a.next().context("--world")?.parse()?,
            "--fabric" => fab_addr = a.next().context("--fabric")?,
            o => bail!("unknown argument {o}"),
        }
    }
    ensure!(!blocks.is_empty(), "--blocks");
    let refs: Vec<Ref> = blocks.iter().map(|b| Ref::open(b)).collect::<Result<_>>()?;
    let cap = refs.iter().map(|r| r.i32("n").map(|v| v[0] as usize)).collect::<Result<Vec<_>>>()?.into_iter().max().unwrap_or(1) + 64;
    let (c, st) = open(&pack)?;
    let ld = Loader::new(&c, &st, rank, world)?;
    let ctx = fe_cuda::Context::new(0)?;
    let fab = if world > 1 { Some(fe_fabric::Fabric::connect(rank as u32, &fe_inks::fabric_addr(&fab_addr)?)?) } else { None };
    let blocks_n = fe_exl3::linear::default_blocks(ctx.sm_count()? as u32);
    let s = fe_cuda::Stream::new()?;
    let k = fe_inks::kern::Kern::load()?;
    let xk = fe_exl3::gpu::Kernels::load()?;
    let head = ld.linear(&xk, "model.llm.unembed_q", blocks_n)?;
    let en = ld.dev("model.llm.embed_norm.weight")?;
    let t = Target { ld: &ld, s: &s, k: &k, xk: &xk, head: &head, embed_norm: en.ptr(), fab: fab.as_ref() };
    let t0 = std::time::Instant::now();
    let mut dr = Draft::load(&t, cap, fold.as_deref())?;
    let d = c.text.hidden;
    let nt = c.mtp.taps.len();
    if rank == 0 {
        eprintln!("draft loaded in {:.1} s (fold {})", t0.elapsed().as_secs_f64(), if fold.is_some() { "from file" } else { "from the head" });
    }
    let mut bad = 0;
    for r in &refs {
        let n = r.i32("n")?[0] as usize;
        let anchor = r.i32("anchor")?[0] as u32;
        let taps = r.u16("ctx_taps")?;
        ensure!(taps.len() == (n - 1) * nt * d, "{:?}: ctx_taps {} values for {} positions", r.dir, taps.len(), n - 1);
        let tdev = fe_cuda::DeviceBuffer::from_slice(&taps)?;
        dr.reset();
        let t1 = std::time::Instant::now();
        dr.extend(&t, tdev.ptr(), n - 1, 0)?;
        s.sync()?;
        let t2 = std::time::Instant::now();
        let toks = dr.draft(&t, anchor, tdev.ptr().add::<u16>((n - 2) * nt * d))?;
        let t3 = std::time::Instant::now();
        let (x0, y, fr) = dr.probes();
        let get = |p: fe_cuda::DevPtr, len: usize| -> Result<Vec<u16>> {
            let mut v = vec![0u16; len];
            fe_cuda::memcpy_dtoh(&mut v, p)?;
            Ok(v)
        };
        let bs = c.mtp.block_size;
        let (xb, yb, fb) = (get(x0, bs * d)?, get(y, bs * d)?, get(fr, d)?);
        let (bin, yr, frr) = (r.u16("block_in")?, r.u16("Y")?, r.u16("f_rnn")?);
        let truth: Vec<u32> = r.i32("draft_tokens")?.iter().map(|&v| v as u32).collect();
        let cx = cmp(&xb, &bin);
        let cy = cmp(&yb, &yr);
        let cf = cmp(&fb, &frr);
        let same = toks.iter().zip(&truth).take_while(|(a, b)| a == b).count();
        if rank == 0 {
            println!(
                "{} n {n}: block_in eq {}/{} rms {:.1e} | Y max {:.2e} rms {:.2e} eq {:.1}% | f_rnn max {:.2e} rms {:.2e} | drafts {:?} ref {:?} (first {same} equal) | extend {:.1} ms draft {:.1} ms",
                r.dir.display(), cx.2, xb.len(), cx.1, cy.0, cy.1, 100.0 * cy.2 as f64 / yb.len() as f64, cf.0, cf.1, toks, truth,
                (t2 - t1).as_secs_f64() * 1e3, (t3 - t2).as_secs_f64() * 1e3
            );
        }
        // the block input to bf16 rounding of the anchor row (its rms runs in another sum order than torch), Y and f_rnn to
        // a few bf16 roundings of matmul order noise; the tokens are reported (an FP8 head may pick differently at near ties)
        if cx.1 > 1e-3 || cy.1 > 2e-2 || cf.1 > 2e-2 {
            bad += 1;
        }
    }
    if rank == 0 {
        println!("{}", if bad == 0 { "draft blocks within tolerance" } else { "DRAFT BLOCKS OFF" });
    }
    if bad > 0 {
        std::process::exit(1);
    }
    Ok(())
}
