//! musev-gbench --model DIR [--reps 200]: the decode / verify linears of layer 0 (and lm_head) at M = 1, 4, 8, 16, 32, 64
//! rows: microseconds a call and achieved weight GB/s, muse's GEMVs and (with MUSE_SMG=1) muse_gemv4m, and how many
//! output words differ between the two. --drafter: the DFlash2 drafter's shapes too (random weights).
use anyhow::{Context, Result};
use fe_muse::engine::Model;
use std::path::PathBuf;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let dir = PathBuf::from(arg("--model").context("--model")?);
    let reps: usize = arg("--reps").map_or(200, |v| v.parse().unwrap());
    let _cu = fe_cuda::Context::new(0)?;
    let m = Model::load(&dir, 1, 4096, None)?;
    if a.iter().any(|x| x == "--pf") {
        println!("{:<6} {:>5} {:>5} {:>10} {:>10} {:>8} {:>8}", "linear", "layer", "M", "q4f ms", "pf416 ms", "x", "diff");
        for li in [0usize, 5] {
            for rows in [64, 200, 512, 1000, 1024] {
                for (name, a0, a1, diff) in m.bench_pf(li, rows, reps.min(30))? {
                    println!("{name:<6} {li:>5} {rows:>5} {a0:>10.3} {a1:>10.3} {:>8.2} {diff:>8}", a0 / a1);
                }
            }
        }
        return Ok(());
    }
    println!("{:<14} {:>3} {:>7} {:>9} {:>6} {:>9} {:>6} {:>6}", "linear", "M", "MB", "us", "GB/s", "smg us", "GB/s", "diff");
    for rows in [1, 2, 4, 8, 16, 24, 32, 48, 64] {
        for (name, bytes, us, us2, diff) in m.bench_linears(0, rows, reps)? {
            let gb = |u: f64| if u > 0.0 { format!("{:.0}", bytes as f64 / u / 1e3) } else { "-".into() };
            println!("{name:<14} {rows:>3} {:>7.1} {us:>9.1} {:>6} {us2:>9.1} {:>6} {diff:>6}", bytes as f64 / 1e6, gb(us), gb(us2));
        }
    }
    // the DFlash2 drafter's W4A16 linears (fe-muse dflash.rs), random weights: fc over the 5 captures, kv, qkv, o,
    // gate_up, down at its row counts (1 + accepted rows, 16 a lane's draft block)
    let d = 6656;
    let shapes = [("d.fc", d, 5 * d), ("d.kv", 2048, d), ("d.qkv", 6144, d), ("d.o", d, 4096), ("d.gate_up", 2 * 19968, d), ("d.down", d, 19968)];
    if a.iter().any(|x| x == "--drafter") {
        for rows in [1, 4, 8, 16, 32, 48, 64] {
            for (name, n, k) in shapes {
                let (bytes, us, us2, diff) = m.bench_shape(n, k, rows, reps)?;
                let gb = |u: f64| if u > 0.0 { format!("{:.0}", bytes as f64 / u / 1e3) } else { "-".into() };
                println!("{name:<14} {rows:>3} {:>7.1} {us:>9.1} {:>6} {us2:>9.1} {:>6} {diff:>6}", bytes as f64 / 1e6, gb(us), gb(us2));
            }
        }
    }
    Ok(())
}
