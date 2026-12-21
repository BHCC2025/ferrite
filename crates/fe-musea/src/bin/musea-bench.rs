//! musea-bench [MAX_CTX]: time of one sliding layer (0) and one global layer (3) of fe-musea for prefill chunks,
//! decode rows and 16-row verify blocks at several context lengths, 1 and 4 streams (random inputs; the cache
//! holds whatever earlier steps wrote, timing does not depend on it).
use anyhow::Result;
use fe_cuda::{DeviceBuffer, Stream};
use fe_musea::{Attn, Io, Seq, HD, NKV, NQ};
use std::time::Instant;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let max_ctx: usize = a.get(1).and_then(|x| x.parse().ok()).unwrap_or(65536);
    let _ctx = fe_cuda::Context::new(0)?;
    let (max_chunk, max_rows) = (2048, 2048);
    let at = Attn::new(4, max_ctx, max_chunk, max_rows)?;
    println!("Attn: 4 slots x {max_ctx} positions, global KV {:?}, {:.0} MB", at.global_kv(), at.vram_bytes() as f64 / 1e6);
    for (c, mc) in [(262144usize, 2048usize), (262144, 512), (131072, 512)] {
        println!("  KV bytes per slot at {c} positions, max_chunk {mc}: bf16 {:.0} MB, NVFP4 global {:.0} MB", 
            fe_musea::Attn::kv_bytes_with(1, c, mc, fe_musea::GlobalKv::Bf16) as f64 / 1e6,
            fe_musea::Attn::kv_bytes_with(1, c, mc, fe_musea::GlobalKv::Nvfp4) as f64 / 1e6);
    }
    let s = Stream::new()?;
    let dq = NQ * HD;
    let dk = NKV * HD;
    let mut x = 0x1234_5678u32;
    let mut rnd = |n: usize| -> Vec<u16> {
        (0..n).map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let f = (x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            (f.to_bits() >> 16) as u16
        }).collect()
    };
    let q = DeviceBuffer::from_slice(&rnd(max_rows * dq))?;
    let k = DeviceBuffer::from_slice(&rnd(max_rows * dk))?;
    let v = DeviceBuffer::from_slice(&rnd(max_rows * dk))?;
    let g = DeviceBuffer::from_slice(&rnd(max_rows * dq))?;
    let o = DeviceBuffer::<u16>::alloc(max_rows * dq)?;
    let io = Io { q: q.ptr(), ldq: dq, k: k.ptr(), ldk: dk, v: v.ptr(), ldv: dk, gate: g.ptr(), ldg: dq, out: o.ptr(), ldo: dq };
    let time = |seqs: &[Seq], layer: usize| -> Result<f64> {
        at.plan(&s, seqs)?;
        for _ in 0..3 {
            at.attend(&s, layer, &io)?;
        }
        s.sync()?;
        let reps = 20;
        let t = Instant::now();
        for _ in 0..reps {
            at.attend(&s, layer, &io)?;
        }
        s.sync()?;
        Ok(t.elapsed().as_secs_f64() / reps as f64 * 1e6)
    };
    println!("{:44} {:>12} {:>12} {:>12}", "step", "sliding us", "global us", "global graph");
    let mut ctxs = vec![2048usize, 8192, 32768];
    if max_ctx >= 65536 {
        ctxs.push(65536 - 2048);
    }
    for &c in &ctxs {
        let c = c.min(max_ctx - 2048);
        for (name, seqs) in [
            (format!("prefill 2048 rows at pos {c}"), vec![Seq { slot: 0, pos0: c as u32, t: 2048 }]),
            (format!("prefill 512 rows at pos {c}"), vec![Seq { slot: 0, pos0: c as u32, t: 512 }]),
            (format!("decode 1 row at pos {c}"), vec![Seq { slot: 0, pos0: c as u32, t: 1 }]),
            (format!("decode 4 streams x 1 row at pos {c}"), (0..4).map(|k| Seq { slot: k, pos0: c as u32, t: 1 }).collect()),
            (format!("verify 16 rows at pos {c}"), vec![Seq { slot: 0, pos0: c as u32, t: 16 }]),
            (format!("verify 4 streams x 16 rows at pos {c}"), (0..4).map(|k| Seq { slot: k, pos0: c as u32, t: 16 }).collect()),
        ] {
            let a = time(&seqs, 0)?;
            let b = time(&seqs, 3)?;
            // the same step through a captured graph (plan_fixed), the global layer
            at.plan_fixed(&s, &seqs)?;
            s.sync()?;
            s.begin_capture()?;
            at.attend(&s, 3, &io)?;
            let gr = s.end_capture()?;
            gr.launch(&s)?;
            s.sync()?;
            let t = Instant::now();
            for _ in 0..20 {
                gr.launch(&s)?;
            }
            s.sync()?;
            let gt = t.elapsed().as_secs_f64() / 20.0 * 1e6;
            println!("{name:44} {a:12.1} {b:12.1} {gt:12.1}");
        }
    }
    Ok(())
}
