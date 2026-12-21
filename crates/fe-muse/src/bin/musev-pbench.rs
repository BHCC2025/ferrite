//! musev-pbench --model DIR [--lens 4096,32768] [--ctx 131072] [--dflash DIR]: prefill speed of random-token prompts on one
//! slot (Model::prefill, the logits of the last row only): seconds and tokens a second, and of each 4096-row stretch.
//! --dflash: with the DFlash2 drafter loaded (its prompt context as served), and a hash of its first 15 drafts.
use anyhow::{Context, Result};
use fe_muse::engine::Model;
use std::path::PathBuf;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let dir = PathBuf::from(arg("--model").context("--model")?);
    let lens: Vec<usize> = arg("--lens").unwrap_or("4096,32768".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let ctx: usize = arg("--ctx").map_or(131072, |v| v.parse().unwrap());
    let _cu = fe_cuda::Context::new(0)?;
    let mut m = Model::load(&dir, 1, ctx, None)?;
    if let Some(dd) = arg("--dflash") {
        let (taps, en) = fe_muse::dflash::env_conv();
        m.load_dflash(std::path::Path::new(&dd), taps, en)?;
    }
    let mut seed = 0x1234_5678_9abc_def1u64;
    for n in lens {
        let toks: Vec<u32> = (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % 150000) as u32 + 1000 }).collect();
        m.reset_slot(0)?;
        let t0 = std::time::Instant::now();
        let mut marks = vec![];
        let mut i = 0;
        while i < n {
            let e = (i + 4096).min(n);
            let want: Vec<usize> = if e == n { vec![e - i - 1] } else { vec![] };
            let (am, lg) = m.prefill(0, &toks[i..e], &want)?;
            if e == n { println!("last row: argmax {:?}, logits hash {:016x}", am, lg.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3))); }
            if e == n && m.dfl.is_some() {
                // the context first: a draft block writes its own cells
                let ch = m.dfl_ctx_hash(0)?;
                let t1 = std::time::Instant::now();
                let d = m.dflash_draft(&[(0, am[0])])?;
                println!("drafts {:?} ({:.1} ms), drafter context hash {ch:016x}", d[0], t1.elapsed().as_secs_f64() * 1e3);
            }
            marks.push((e, t0.elapsed().as_secs_f64()));
            i = e;
        }
        let dt = t0.elapsed().as_secs_f64();
        let last = marks.len().saturating_sub(1);
        let lp = if last > 0 { 4096.0 / (marks[last].1 - marks[last - 1].1) } else { n as f64 / dt };
        println!("prefill {n}: {dt:.2} s, {:.0} tok/s overall; first 4096 {:.0} tok/s, last piece {lp:.0} tok/s", n as f64 / dt, marks[0].0 as f64 / marks[0].1);
    }
    Ok(())
}
