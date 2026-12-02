//! DeepSeek-V4.1's TP2 exchange check + latency: out f32 = rank 0's partial + rank 1's for f32 and bf16 partials,
//! RoCE one-shot vs NCCL (all-gather + sum), decode rows 1..64 x 5120 and Engram-sized messages.
//! Run `fabric-f32 0 <ip:port> [iters] [cap MB]` on node A and `fabric-f32 1 <ip:port> ..` on node B.
use fe_cuda::{Context, DeviceBuffer, Stream};
use fe_fabric::Fabric;

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rank: u32 = args[1].parse().unwrap();
    let addr = &args[2];
    let iters: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1000);
    let cap_mb: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(2);
    let _ctx = Context::new(0).unwrap();
    let s = Stream::new().unwrap();
    let mut fab = Fabric::connect(rank, addr).unwrap();
    let roce = fab.enable_roce(cap_mb << 20).unwrap();
    if rank == 0 {
        println!("RoCE {} cap {cap_mb} MB (NCCL {})", if roce { fab.roce.as_ref().unwrap().hca.clone() } else { "off".into() }, fab.nccl_version());
        println!("| rows x width | f32 bytes a rank | RoCE f32 us | NCCL gather+sum us | graph of 83 RoCE f32 us/call | RoCE bf16 partials us |\n|---|---|---|---|---|---|");
    }
    let shapes: Vec<(usize, usize)> =
        vec![(1, 5120), (2, 5120), (4, 5120), (8, 5120), (16, 5120), (32, 5120), (48, 5120), (64, 5120), (1, 25600), (8, 25600)];
    for (rows, width) in shapes {
        let n = rows * width;
        let make = |r: u32| -> Vec<f32> { (0..n).map(|i| ((i * 7 + r as usize * 13) % 1001) as f32 / 101.0 - 3.0 + (i % 3) as f32 * 1e-4).collect() };
        let part = make(rank);
        let peer = make(1 - rank);
        let want: Vec<u32> = (0..n).map(|i| (part[i] + peer[i]).to_bits()).collect();
        let p = DeviceBuffer::from_slice(&part).unwrap();
        let out = DeviceBuffer::<f32>::zeroed(n).unwrap();
        let scratch = DeviceBuffer::<f32>::zeroed(2 * n).unwrap();
        let mut times = [0f64; 4];
        for path in 0..2 {
            fab.use_roce = path == 0 && roce;
            if path == 0 && !roce {
                continue;
            }
            s.memset_d32(out.ptr(), 0x7fc0_0000, n).unwrap();
            fab.reduce_f32(&s, p.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
            s.sync().unwrap();
            fab.check().unwrap();
            let got: Vec<f32> = out.to_vec().unwrap();
            let bad = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != **b).count();
            assert_eq!(bad, 0, "path {path} {rows}x{width}: {bad} wrong");
            fab.barrier().unwrap();
            let t = s.time(|s| {
                for _ in 0..iters {
                    fab.reduce_f32(s, p.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
                }
                Ok(())
            }).unwrap() as f64 * 1e3 / iters as f64;
            s.sync().unwrap();
            fab.check().unwrap();
            fab.barrier().unwrap();
            times[path] = t;
            if path == 0 {
                // a decode round's 83 exchanges in one graph
                s.begin_capture().unwrap();
                for _ in 0..83 {
                    fab.reduce_f32(&s, p.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
                }
                let g = s.end_capture().unwrap();
                g.launch(&s).unwrap();
                s.sync().unwrap();
                fab.barrier().unwrap();
                let tg = s.time(|s| { for _ in 0..10 { g.launch(s)?; } Ok(()) }).unwrap() as f64 * 1e3 / (10.0 * 83.0);
                s.sync().unwrap();
                fab.check().unwrap();
                fab.barrier().unwrap();
                times[2] = tg;
            }
        }
        if roce && n % 8 == 0 {
            fab.use_roce = true;
            let p16: Vec<u16> = part.iter().map(|&v| bf16(v)).collect();
            let q16: Vec<u16> = peer.iter().map(|&v| bf16(v)).collect();
            let f = |h: u16| f32::from_bits((h as u32) << 16);
            let want16: Vec<u32> = (0..n).map(|i| (f(p16[i]) + f(q16[i])).to_bits()).collect();
            let pd = DeviceBuffer::from_slice(&p16).unwrap();
            s.memset_d32(out.ptr(), 0x7fc0_0000, n).unwrap();
            fab.reduce_bf16_to_f32(&s, pd.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
            s.sync().unwrap();
            fab.check().unwrap();
            let got: Vec<f32> = out.to_vec().unwrap();
            let bad = got.iter().zip(&want16).filter(|(a, b)| a.to_bits() != **b).count();
            assert_eq!(bad, 0, "bf16 partials {rows}x{width}: {bad} wrong");
            // and the NCCL path of the bf16 form
            fab.use_roce = false;
            s.memset_d32(out.ptr(), 0x7fc0_0000, n).unwrap();
            fab.reduce_bf16_to_f32(&s, pd.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
            s.sync().unwrap();
            let got: Vec<f32> = out.to_vec().unwrap();
            let bad = got.iter().zip(&want16).filter(|(a, b)| a.to_bits() != **b).count();
            assert_eq!(bad, 0, "bf16 partials NCCL {rows}x{width}: {bad} wrong");
            fab.use_roce = true;
            fab.barrier().unwrap();
            times[3] = s.time(|s| {
                for _ in 0..iters {
                    fab.reduce_bf16_to_f32(s, pd.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
                }
                Ok(())
            }).unwrap() as f64 * 1e3 / iters as f64;
            s.sync().unwrap();
            fab.check().unwrap();
            fab.barrier().unwrap();
        }
        if rank == 0 {
            println!("| {rows} x {width} | {} | {:.1} | {:.1} | {:.1} | {:.1} |", n * 4, times[0], times[1], times[2], times[3]);
        }
    }
    if rank == 0 {
        println!("all exact (f32 and bf16 partials, both paths)");
    }
    // prompt-pass sizes (above the RoCE cap: NCCL all-gather + the sum kernel), f32 and bf16 partials
    if std::env::var("FE_FABRIC_PROMPT").is_ok_and(|v| v == "1") {
        // FE_FABRIC_PROMPT_ROCE=1: the one-shot RoCE path at these sizes too (needs a cap above the message: the 4th
        // argument in MB), checked exactly first
        let pr = std::env::var("FE_FABRIC_PROMPT_ROCE").is_ok_and(|v| v == "1") && roce;
        fab.use_roce = pr;
        let label = if pr { "RoCE" } else { "NCCL" };
        if rank == 0 {
            println!("| prompt rows x 5120 | f32 MB a rank | {label} f32 ms | GB/s a rank | {label} bf16 ms | GB/s |\n|---|---|---|---|---|---|");
        }
        for rows in [256usize, 1024, 2048, 4096] {
            let n = rows * 5120;
            let p = DeviceBuffer::<f32>::zeroed(n).unwrap();
            let p16 = DeviceBuffer::<u16>::zeroed(n).unwrap();
            let out = DeviceBuffer::<f32>::zeroed(n).unwrap();
            let scratch = DeviceBuffer::<f32>::zeroed(2 * n).unwrap();
            let it = 10;
            if pr {
                // exactness of the big one-shot exchange
                let part: Vec<f32> = (0..n).map(|i| ((i * 7 + rank as usize * 13) % 1001) as f32 / 101.0 - 3.0).collect();
                let peer: Vec<f32> = (0..n).map(|i| ((i * 7 + (1 - rank) as usize * 13) % 1001) as f32 / 101.0 - 3.0).collect();
                let pp = DeviceBuffer::from_slice(&part).unwrap();
                fab.reduce_f32(&s, pp.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
                s.sync().unwrap();
                fab.check().unwrap();
                let got: Vec<f32> = out.to_vec().unwrap();
                let bad = got.iter().enumerate().filter(|(i, v)| v.to_bits() != (part[*i] + peer[*i]).to_bits()).count();
                assert_eq!(bad, 0, "RoCE prompt-size exchange {rows} rows: {bad} wrong");
                // and bf16 partials (f32 out)
                let q16: Vec<u16> = part.iter().map(|&v| bf16(v)).collect();
                let r16: Vec<u16> = peer.iter().map(|&v| bf16(v)).collect();
                let f = |h: u16| f32::from_bits((h as u32) << 16);
                let pq = DeviceBuffer::from_slice(&q16).unwrap();
                s.memset_d32(out.ptr(), 0x7fc0_0000, n).unwrap();
                fab.reduce_bf16_to_f32(&s, pq.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
                s.sync().unwrap();
                fab.check().unwrap();
                let got: Vec<f32> = out.to_vec().unwrap();
                let bad = got.iter().enumerate().filter(|(i, v)| v.to_bits() != (f(q16[*i]) + f(r16[*i])).to_bits()).count();
                assert_eq!(bad, 0, "RoCE prompt-size exchange of bf16 partials {rows} rows: {bad} wrong");
                if rank == 0 && rows == 256 {
                    println!("(prompt sizes exact on RoCE, f32 and bf16 partials; chunked from {} bytes)", fab.chunk_min);
                }
            }
            fab.reduce_f32(&s, p.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap();
            s.sync().unwrap();
            fab.barrier().unwrap();
            let t32 = s.time(|s| { for _ in 0..it { fab.reduce_f32(s, p.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap(); } Ok(()) }).unwrap() as f64 / it as f64;
            s.sync().unwrap();
            fab.barrier().unwrap();
            let t16 = s.time(|s| { for _ in 0..it { fab.reduce_bf16_to_f32(s, p16.ptr(), out.ptr(), None, n, scratch.ptr()).unwrap(); } Ok(()) }).unwrap() as f64 / it as f64;
            s.sync().unwrap();
            fab.barrier().unwrap();
            if rank == 0 {
                println!("| {rows} | {:.1} | {t32:.2} | {:.1} | {t16:.2} | {:.1} |", n as f64 * 4.0 / 1e6, n as f64 * 4.0 / (t32 * 1e-3) / 1e9,
                    n as f64 * 2.0 / (t16 * 1e-3) / 1e9);
            }
        }
    }
}
