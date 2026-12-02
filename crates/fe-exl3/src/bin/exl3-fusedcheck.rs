//! The fused-rotation decode GEMV (Linear::forward_fused, rows <= 8) vs Linear::forward (rot_in + the g1 GEMV): bitwise
//! at rows 1..8 for bf16 and f32 inputs, then us a call of each over L2-cold weight copies (back-to-back PDL calls,
//! the decode round's pattern). One tensor per (kind, bits), a TP2 rank's slice with FE_FUSED_TP2=1 (rank 0).
//! usage: exl3-fusedcheck <model dir> [name filter] [iters]
use std::collections::BTreeMap;

use fe_cuda::{Context, DeviceBuffer, Stream};
use fe_exl3::gpu::{DeviceExl3, Kernels};
use fe_exl3::half::f32_to_bf16;
use fe_exl3::linear::{default_blocks, Dtype, Linear, Workspace};
use fe_exl3::st::Checkpoint;
use fe_exl3::{exl3_bases, Exl3Tensor};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ck = Checkpoint::open(&a[1]).unwrap();
    let filter = a.get(2).cloned().unwrap_or_default();
    let iters: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(200);
    let tp2 = std::env::var("FE_FUSED_TP2").is_ok_and(|v| v == "1");
    let ctx = Context::new(0).unwrap();
    let blocks = default_blocks(ctx.sm_count().unwrap() as u32);
    let kern = Kernels::load().unwrap();
    let s = Stream::new().unwrap();
    let mut picked: BTreeMap<(String, u32), String> = BTreeMap::new();
    for b in exl3_bases(&ck) {
        if b.starts_with("model.visual") || !b.contains(&filter) || b.contains(".ffn.experts.") {
            continue;
        }
        let bits = fe_exl3::format::code_from_tile_i16(ck.info(&format!("{b}.trellis")).unwrap().shape[2]).unwrap_or(0);
        let kind: String = b.split('.').filter(|p| p.parse::<u32>().is_err()).collect::<Vec<_>>().join(".");
        picked.entry((kind, bits)).or_insert(b);
    }
    let mut fails = 0;
    let (mut tu, mut tf) = ([0f64; 3], [0f64; 3]);
    for (_, base) in picked {
        let mut t = Exl3Tensor::load(&ck, &base).unwrap();
        if tp2 {
            let Some(sp) = fe_exl3::tp::split_for(&ck, &base, t.k, t.n, 0, 2) else { continue };
            t = t.split(&sp).unwrap();
        }
        let copies = (96usize << 20).div_ceil(t.trellis_bytes()).clamp(1, 64);
        let devs: Vec<DeviceExl3> = (0..copies).map(|_| DeviceExl3::upload_strips(&t).unwrap()).collect();
        let lins: Vec<Linear> = devs.iter().map(|d| Linear::from_view(&kern, &d.name, d.view, Linear::plan_for(t.k as u32, t.n as u32, t.bits, blocks)).unwrap()).collect();
        let l = &lins[0];
        if !l.fused_rot(1) {
            println!("SKIP {base}: plan {:?} (k {} / sk not a multiple of 128 or no fused form)", l.plan, t.k);
            continue;
        }
        let refs: Vec<&Linear> = lins.iter().collect();
        let ws = Workspace::new(&refs[..1], 8).unwrap();
        let (k, n) = (t.k, t.n);
        let xb: Vec<u16> = (0..8 * k).map(|i| f32_to_bf16(((i * 7919 % 2003) as f32 / 1001.0) - 1.0 + (i % 7) as f32 * 0.01)).collect();
        let xf: Vec<f32> = (0..8 * k).map(|i| ((i * 7919 % 2003) as f32 / 1001.0) - 1.0 + (i % 5) as f32 * 0.013).collect();
        let xd = DeviceBuffer::from_slice(&xb).unwrap();
        let xfd = DeviceBuffer::from_slice(&xf).unwrap();
        let ya = DeviceBuffer::<f32>::alloc(8 * n).unwrap();
        let yb = DeviceBuffer::<f32>::alloc(8 * n).unwrap();
        let mut diff = 0usize;
        for (x, dt) in [(xd.ptr(), Dtype::Bf16), (xfd.ptr(), Dtype::F32)] {
            for rows in 1..=8u32 {
                l.forward(&kern, &s, x, dt, ya.ptr(), Dtype::F32, rows, &ws).unwrap();
                l.forward_fused(&s, x, dt, yb.ptr(), Dtype::F32, rows, &ws).unwrap();
                s.sync().unwrap();
                let (p, q): (Vec<f32>, Vec<f32>) = (ya.to_vec().unwrap(), yb.to_vec().unwrap());
                let m = rows as usize * n;
                diff += p[..m].iter().zip(&q[..m]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
        }
        // bf16 / add outputs too (one row)
        let yh = DeviceBuffer::<u16>::zeroed(8 * n).unwrap();
        let yh2 = DeviceBuffer::<u16>::zeroed(8 * n).unwrap();
        l.forward(&kern, &s, xd.ptr(), Dtype::Bf16, yh.ptr(), Dtype::Bf16Add, 3, &ws).unwrap();
        l.forward_fused(&s, xd.ptr(), Dtype::Bf16, yh2.ptr(), Dtype::Bf16Add, 3, &ws).unwrap();
        s.sync().unwrap();
        let (p, q): (Vec<u16>, Vec<u16>) = (yh.to_vec().unwrap(), yh2.to_vec().unwrap());
        diff += p.iter().zip(&q).filter(|(a, b)| a != b).count();
        let mut line = format!("{base:<40} {}b {k:>5}x{n:<6} sk{} wk{} | diff {diff} |", t.bits, l.plan.sk, l.plan.wk);
        if diff > 0 {
            fails += 1;
        }
        for (ri, rows) in [1u32, 4, 8].into_iter().enumerate() {
            let time = |fused: bool| {
                for c in lins.iter().take(4) {
                    if fused { c.forward_fused(&s, xd.ptr(), Dtype::Bf16, yb.ptr(), Dtype::Bf16, rows, &ws).unwrap() } else { c.forward(&kern, &s, xd.ptr(), Dtype::Bf16, yb.ptr(), Dtype::Bf16, rows, &ws).unwrap() }
                }
                s.time(|s| {
                    for i in 0..iters {
                        let c = &lins[i % copies];
                        if fused { c.forward_fused(s, xd.ptr(), Dtype::Bf16, yb.ptr(), Dtype::Bf16, rows, &ws).unwrap() } else { c.forward(&kern, s, xd.ptr(), Dtype::Bf16, yb.ptr(), Dtype::Bf16, rows, &ws).unwrap() }
                    }
                    Ok(())
                }).unwrap() as f64 * 1e3 / iters as f64
            };
            let (u, f) = (time(false), time(true));
            tu[ri] += u;
            tf[ri] += f;
            line += &format!(" {rows}r {u:.1} -> {f:.1} us");
        }
        println!("{} {line}", if diff == 0 { "PASS" } else { "FAIL" });
    }
    println!("sum over the kinds (one each): 1r {:.1} -> {:.1} us, 4r {:.1} -> {:.1}, 8r {:.1} -> {:.1}", tu[0], tf[0], tu[1], tf[1], tu[2], tf[2]);
    if fails > 0 {
        println!("{fails} FAILED");
        std::process::exit(1);
    }
    println!("all PASS");
}
