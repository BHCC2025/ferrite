//! TP2 slicing check on real E255 tensors (one GPU): for the EXL3 linears of a layer, the two ranks' column slices
//! must give the TP1 output's columns, and the two ranks' row-slice partials must sum to the TP1 output.
//!
//! inks-tpcheck [--pack DIR] [--layers 0,5,47] [--rows 8]
use anyhow::{bail, Context, Result};
use fe_cuda::{memcpy_dtoh, DeviceBuffer, Stream};
use fe_exl3::linear::{Dtype, Workspace};
use fe_inks::split::Split;
use fe_inks::st::MultiSt;
use fe_inks::taps::{f32_to_bf16, rel_l2};
use fe_inks::weights::Loader;
use fe_inks::InksConfig;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut pack = fe_inks::model_dir();
    let mut layers = vec![0usize, 5, 47];
    let mut rows = 8usize;
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--pack" => pack = a.next().context("--pack")?.into(),
            "--layers" => layers = a.next().context("--layers")?.split(',').map(|v| v.parse()).collect::<Result<_, _>>()?,
            "--rows" => rows = a.next().context("--rows")?.parse()?,
            o => bail!("unknown argument {o}"),
        }
    }
    let c = InksConfig::load_pack(&pack)?;
    let st = MultiSt::open_dir(&pack)?;
    let ctx = fe_cuda::Context::new(0)?;
    let blocks = fe_exl3::linear::default_blocks(ctx.sm_count()? as u32);
    let xk = fe_exl3::gpu::Kernels::load()?;
    let s = Stream::new()?;
    let lds: Vec<Loader> = vec![Loader::new(&c, &st, 0, 1)?, Loader::new(&c, &st, 0, 2)?, Loader::new(&c, &st, 1, 2)?];
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut worst = 0f64;
    for l in layers {
        let p = format!("model.llm.layers.{l}.attn.");
        let names: Vec<String> = if c.text.is_global(l) { vec!["wqg", "wk", "wv", "wo"] } else { vec!["wqgkv", "wo"] }
            .into_iter()
            .map(|n| format!("{p}{n}"))
            .chain(["gate_proj", "down_proj"].iter().map(|n| format!("model.llm.layers.{l}.mlp.experts.0.{n}")))
            .collect();
        for base in names {
            let lins: Vec<(fe_exl3::linear::Linear, Split)> = match lds
                .iter()
                .map(|ld| -> Result<_> {
                    let (t, sp) = ld.exl3_tensor(&base)?;
                    Ok((fe_exl3::linear::Linear::new(&xk, fe_exl3::gpu::DeviceExl3::upload_strips(&t)?, blocks)?, sp))
                })
                .collect::<Result<Vec<_>>>()
            {
                Ok(v) => v,
                Err(e) => {
                    println!("{base:<52} skipped: {e:#}");
                    continue;
                }
            };
            let (k, n) = (lins[0].0.k as usize, lins[0].0.n as usize);
            let x: Vec<u16> = (0..rows * k)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    f32_to_bf16(((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
                })
                .collect();
            let refs: Vec<&fe_exl3::linear::Linear> = lins.iter().map(|x| &x.0).collect();
            let ws = Workspace::new(&refs, rows as u32)?;
            let run = |lin: &fe_exl3::linear::Linear, xs: &[u16]| -> Result<Vec<f32>> {
                let dx = DeviceBuffer::from_slice(xs)?;
                let y = DeviceBuffer::<f32>::alloc(rows * lin.n as usize)?;
                lin.forward_rows(&xk, &s, dx.ptr(), Dtype::Bf16, y.ptr(), Dtype::F32, rows as u32, &ws)?;
                s.sync()?;
                let mut h = vec![0f32; rows * lin.n as usize];
                memcpy_dtoh(&mut h, y.ptr())?;
                Ok(h)
            };
            let full = run(&lins[0].0, &x)?;
            let (got, want) = match &lins[1].1 {
                Split::Cols(_) => {
                    let mut got = Vec::new();
                    let mut want = Vec::new();
                    for (lin, sp) in &lins[1..] {
                        let Split::Cols(rs) = sp else { bail!("{base}: mixed splits") };
                        let y = run(lin, &x)?;
                        let w = lin.n as usize;
                        for r in 0..rows {
                            got.extend_from_slice(&y[r * w..(r + 1) * w]);
                            for &(a0, b0) in rs {
                                want.extend_from_slice(&full[r * n + a0..r * n + b0]);
                            }
                        }
                    }
                    (got, want)
                }
                Split::Rows(..) => {
                    let mut sum = vec![0f32; rows * n];
                    for (lin, sp) in &lins[1..] {
                        let Split::Rows(a0, b0) = *sp else { bail!("{base}: mixed splits") };
                        let xs: Vec<u16> = (0..rows).flat_map(|r| x[r * k + a0..r * k + b0].to_vec()).collect();
                        for (o, v) in sum.iter_mut().zip(run(lin, &xs)?) {
                            *o += v;
                        }
                    }
                    (sum, full.clone())
                }
                Split::Replicate => bail!("{base}: replicated at TP2"),
            };
            let (r, m) = rel_l2(&got, &want);
            let bitwise = got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("{base:<52} {:?} rel_l2 {r:.3e} max {m:.3e}{}", lins[1].1, if bitwise { " (bitwise)" } else { "" });
            worst = worst.max(r);
        }
    }
    println!("worst rel_l2 {worst:.3e}");
    if worst > 1e-5 {
        bail!("TP2 slices disagree with TP1 above 1e-5");
    }
    Ok(())
}
