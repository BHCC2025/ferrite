//! muse-tppbench (musev-pbench with MUSE_TP_LOCAL=N ranks, fe-musetp local.rs; or across hosts as rank 0 of
//! tools/tp2.sh FOLLOW=<model>, the fabric of fe-musetp connect_env, rank 1 = muse-follow) --model DIR [--lens 4096,32768] [--ctx 131072] [--dflash DIR]: prefill speed of random-token prompts on one slot
//! (Model::prefill, the logits of the last row only): seconds and tokens a second, and of each 4096-row stretch.
use anyhow::{Context, Result};
use fe_muse::engine::Model;
use fe_muse::engine::tp::{Shape, Tp};
use std::path::PathBuf;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let dir = PathBuf::from(arg("--model").context("--model")?);
    let lens: Vec<usize> = arg("--lens").unwrap_or("4096,32768".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let ctx: usize = arg("--ctx").map_or(131072, |v| v.parse().unwrap());
    let _cu = fe_cuda::Context::new(0)?;
    let (mut c, fabric) = match fe_musetp::connect_local(&dir)? {
        Some(c) => (c, false),
        None => (fe_musetp::connect_env()?.context("set MUSE_TP_LOCAL (one host) or run as rank 0 of tools/tp2.sh FOLLOW=<model>")?, true),
    };
    Shape { slots: 1, ctx, pages: None }.send(c.as_mut())?;
    let mut m = Model::load_tp(&dir, 1, ctx, None, Some(Tp::new(c)?))?;
    if let Some(dd) = arg("--dflash") {
        // the drafter on rank 0 (as fe-server), its prompt context pass included
        let (taps, en) = fe_muse::dflash::env_conv();
        m.load_dflash(std::path::Path::new(&dd), taps, en)?;
    }
    m.tp.as_mut().unwrap().comm.barrier()?;
    let mut seed = 0x1234_5678_9abc_def1u64;
    for n in lens {
        let toks: Vec<u32> = (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % 150000) as u32 + 1000 }).collect();
        m.tp_reset_slot(0)?;
        let t0 = std::time::Instant::now();
        let mut marks = vec![];
        let mut i = 0;
        while i < n {
            let e = (i + 4096).min(n);
            let want: Vec<usize> = if e == n { vec![e - i - 1] } else { vec![] };
            let (am, lg) = m.tp_prefill(0, &toks[i..e], &want, &[])?;
            if e == n { println!("last row: argmax {:?}, logits hash {:016x}", am, lg.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3))); }
            marks.push((e, t0.elapsed().as_secs_f64()));
            i = e;
        }
        let dt = t0.elapsed().as_secs_f64();
        let last = marks.len().saturating_sub(1);
        let lp = if last > 0 { 4096.0 / (marks[last].1 - marks[last - 1].1) } else { n as f64 / dt };
        println!("prefill {n}: {dt:.2} s, {:.0} tok/s overall; first 4096 {:.0} tok/s, last piece {lp:.0} tok/s", n as f64 / dt, marks[0].0 as f64 / marks[0].1);
        if m.dfl.is_some() {
            println!("drafter context hash {:016x}", m.dfl_ctx_hash(0)?);
        }
    }
    if fabric {
        // the follower leaves its replay loop
        m.tp_stop()?;
    }
    Ok(())
}
