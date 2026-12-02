//! all_reduce_sum's RoCE routing (f32 sums up to the slot) vs NCCL on real TP2 partials: each rank runs its slice of
//! row-parallel DeepSeek-V4.1 linears (attn.wo_b, ffn.shared_experts.w2) on a rank-local input, rows 1..64, and
//! all-reduces the f32 partial three ways: NCCL in place, RoCE in place, RoCE out of place. All three must equal, bit
//! for bit, rank 0's partial + rank 1's computed on the host (the partials swapped over the bootstrap link), and both
//! ranks must hold the same bits. Then us a call of each path at decode row counts.
//! Run `fabric-allreduce 0 <ip:port> <model dir> [layers=3,20,40] [cap MB=2] [iters=500]` on node A and
//! `fabric-allreduce 1 ...` on node B.
use fe_cuda::{Context, DeviceBuffer, Stream};
use fe_exl3::gpu::{DeviceExl3, Kernels};
use fe_exl3::half::f32_to_bf16;
use fe_exl3::linear::{default_blocks, Dtype, Linear, Workspace};
use fe_exl3::st::Checkpoint;
use fe_exl3::tp::dsv41_split;
use fe_exl3::Exl3Tensor;
use fe_fabric::{DataType, Fabric};

/// rank 0 sends first, rank 1 receives first (no both-sides-blocked write of a large message)
fn swap(fab: &mut Fabric, mine: &[u8]) -> Vec<u8> {
    if fab.rank == 0 {
        fab.link.send(mine).unwrap();
        fab.link.recv().unwrap()
    } else {
        let t = fab.link.recv().unwrap();
        fab.link.send(mine).unwrap();
        t
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rank: u32 = a[1].parse().unwrap();
    let ck = Checkpoint::open(&a[3]).unwrap();
    let layers: Vec<usize> = a.get(4).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![3, 20, 40]);
    let cap_mb: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(2);
    let iters: usize = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(500);
    // FE_DRY_RUN=1: the arguments and the tensors the layers name, no GPU, no peer
    if std::env::var("FE_DRY_RUN").is_ok_and(|v| v == "1") {
        let have: Vec<String> = layers
            .iter()
            .flat_map(|l| ["attn.wo_b", "ffn.shared_experts.w2"].map(|m| format!("layers.{l}.{m}")))
            .filter(|b| ck.has(&format!("{b}.trellis")))
            .collect();
        println!("DRY fabric-allreduce: rank {rank} addr {} layers {layers:?} cap {cap_mb} MB iters {iters}; tensors {have:?}", a[2]);
        assert!(rank < 2 && !have.is_empty() && cap_mb > 0, "bad arguments");
        return;
    }
    let ctx = Context::new(0).unwrap();
    let blocks = default_blocks(ctx.sm_count().unwrap() as u32);
    let kern = Kernels::load().unwrap();
    let s = Stream::new().unwrap();
    let mut fab = Fabric::connect(rank, &a[2]).unwrap();
    let roce = fab.enable_roce(cap_mb << 20).unwrap();
    assert!(roce && fab.roce_allreduce, "RoCE all-reduce routing is off (FE_ROCE / FE_ROCE_ALLREDUCE)");
    let max_rows = 64usize;
    let mut lins = Vec::new();
    for l in &layers {
        for m in ["attn.wo_b", "ffn.shared_experts.w2"] {
            let b = format!("layers.{l}.{m}");
            if !ck.has(&format!("{b}.trellis")) {
                continue;
            }
            let t = Exl3Tensor::load(&ck, &b).unwrap();
            let sp = dsv41_split(&b, t.k, t.n, rank as usize, 2).unwrap_or_else(|| panic!("{b}: no TP2 split"));
            lins.push(Linear::new(&kern, DeviceExl3::upload_strips(&t.split(&sp).unwrap()).unwrap(), blocks).unwrap());
        }
    }
    let refs: Vec<&Linear> = lins.iter().collect();
    let ws = Workspace::new(&refs, max_rows as u32).unwrap();
    let mut fails = 0usize;
    let mut checked = 0usize;
    let mut checked_ps = 0usize;
    for l in &lins {
        let (k, n) = (l.k as usize, l.n as usize);
        assert!(n * max_rows * 4 <= cap_mb << 20, "cap too small for {} rows of {n}", max_rows);
        // a rank-local input (each rank holds a different slice of the activations)
        let xb: Vec<u16> = (0..max_rows * k)
            .map(|i| f32_to_bf16((((i * 7919 + rank as usize * 104_729) % 2003) as f32 / 1001.0 - 1.0) * (1.0 + (i % 13) as f32 * 0.07)))
            .collect();
        let x = DeviceBuffer::from_slice(&xb).unwrap();
        let bufs: Vec<DeviceBuffer<f32>> = (0..6).map(|_| DeviceBuffer::<f32>::zeroed(max_rows * n).unwrap()).collect();
        let (p, a_n, b_r, c_src, d_r, e_ps) = (&bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5]);
        let mut bad = 0usize;
        for rows in 1..=max_rows {
            let cnt = rows * n;
            for y in [p, a_n, b_r, c_src] {
                l.forward(&kern, &s, x.ptr(), Dtype::Bf16, y.ptr(), Dtype::F32, rows as u32, &ws).unwrap();
            }
            s.memset_d32(d_r.ptr(), 0x7fc0_0000, cnt).unwrap();
            assert!(fab.allreduce_on_roce(cnt, DataType::F32));
            fab.use_roce = false; // NCCL
            fab.all_reduce_sum(&s, a_n.ptr(), a_n.ptr(), cnt, DataType::F32).unwrap();
            fab.use_roce = true;
            fab.all_reduce_sum(&s, b_r.ptr(), b_r.ptr(), cnt, DataType::F32).unwrap();
            fab.all_reduce_sum(&s, c_src.ptr(), d_r.ptr(), cnt, DataType::F32).unwrap();
            // presend (up to 16 rows): the GEMV writes its partial into the send slot, presend_sum_f32 finishes
            let ps = l.presend_ok(rows as u32);
            if ps {
                s.memset_d32(e_ps.ptr(), 0x7fc0_0000, cnt).unwrap();
                let pd = fab.presend(cnt * 4).unwrap();
                l.forward_presend(&kern, &s, x.ptr(), Dtype::Bf16, rows as u32, &ws, &pd).unwrap();
                fab.presend_sum_f32(&s, e_ps.ptr(), None, cnt).unwrap();
            }
            s.sync().unwrap();
            fab.check().unwrap();
            let mine: Vec<f32> = p.to_vec().unwrap();
            let mine = &mine[..cnt];
            let bytes: Vec<u8> = mine.iter().flat_map(|v| v.to_le_bytes()).collect();
            let theirs: Vec<f32> = swap(&mut fab, &bytes).chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let (p0, p1) = if rank == 0 { (mine, &theirs[..]) } else { (&theirs[..], mine) };
            let want: Vec<u32> = p0.iter().zip(p1).map(|(a, b)| (a + b).to_bits()).collect();
            let mut digest = 0u64;
            let outs: Vec<&DeviceBuffer<f32>> = if ps { vec![a_n, b_r, d_r, e_ps] } else { vec![a_n, b_r, d_r] };
            if ps {
                checked_ps += cnt;
            }
            for buf in outs {
                let got: Vec<f32> = buf.to_vec().unwrap();
                bad += got[..cnt].iter().zip(&want).filter(|(g, w)| g.to_bits() != **w).count();
                for v in &got[..cnt] {
                    digest = digest.wrapping_mul(0x100_0000_01b3).wrapping_add(v.to_bits() as u64);
                }
            }
            let peer = swap(&mut fab, &digest.to_le_bytes());
            if peer != digest.to_le_bytes() {
                bad += 1;
                println!("rank {rank} {} rows {rows}: the ranks' results differ", l.name);
            }
            checked += 3 * cnt;
        }
        if bad > 0 {
            fails += 1;
        }
        if rank == 0 {
            println!("{} {:<36} {k:>5}x{n} rows 1..{max_rows}: NCCL / RoCE in place / RoCE out of place / presend (rows <= 16, {}) vs p0 + p1: {bad} differ",
                if bad == 0 { "PASS" } else { "FAIL" }, l.name, if l.presend_ok(1) { "on" } else { "no form" });
        }
    }
    // a wo_b layer's producer + exchange, us a call: forward + all_reduce_sum (RoCE) vs forward_presend + presend_sum_f32
    if let Some(l) = lins.iter().find(|l| l.presend_ok(1)) {
        let n = l.n as usize;
        let xb: Vec<u16> = (0..max_rows * l.k as usize).map(|i| f32_to_bf16(((i * 31 % 997) as f32 / 500.0) - 1.0)).collect();
        let x = DeviceBuffer::from_slice(&xb).unwrap();
        let y = DeviceBuffer::<f32>::zeroed(max_rows * n).unwrap();
        if rank == 0 {
            println!("| {} rows | forward + all_reduce_sum us | forward_presend + presend_sum us |\n|---|---|---|", l.name);
        }
        for rows in [1usize, 2, 4, 8, 16] {
            let cnt = rows * n;
            let mut t = [0f64; 2];
            for (i, ps) in [false, true].into_iter().enumerate() {
                fab.use_roce = true;
                let run = |fab: &Fabric, s: &Stream| {
                    if ps {
                        let pd = fab.presend(cnt * 4).unwrap();
                        l.forward_presend(&kern, s, x.ptr(), Dtype::Bf16, rows as u32, &ws, &pd).unwrap();
                        fab.presend_sum_f32(s, y.ptr(), None, cnt).unwrap();
                    } else {
                        l.forward(&kern, s, x.ptr(), Dtype::Bf16, y.ptr(), Dtype::F32, rows as u32, &ws).unwrap();
                        fab.all_reduce_sum(s, y.ptr(), y.ptr(), cnt, DataType::F32).unwrap();
                    }
                };
                fab.barrier().unwrap();
                for _ in 0..20 {
                    run(&fab, &s);
                }
                s.sync().unwrap();
                fab.barrier().unwrap();
                t[i] = s
                    .time(|s| {
                        for _ in 0..iters {
                            run(&fab, s);
                        }
                        Ok(())
                    })
                    .unwrap() as f64
                    * 1e3
                    / iters as f64;
                s.sync().unwrap();
                fab.check().unwrap();
            }
            if rank == 0 {
                println!("| {rows} | {:.1} | {:.1} |", t[0], t[1]);
            }
        }
    }
    // us a call, back to back (the forward's pattern without the kernels in between)
    if rank == 0 {
        println!("| rows x 5120 f32 | NCCL us | RoCE us |\n|---|---|---|");
    }
    let buf = DeviceBuffer::<f32>::zeroed(max_rows * 5120).unwrap();
    for rows in [1usize, 2, 4, 6, 8, 16, 32, 64] {
        let cnt = rows * 5120;
        let mut t = [0f64; 2];
        for (i, roce_on) in [false, true].into_iter().enumerate() {
            fab.use_roce = roce_on;
            fab.barrier().unwrap();
            for _ in 0..20 {
                fab.all_reduce_sum(&s, buf.ptr(), buf.ptr(), cnt, DataType::F32).unwrap();
            }
            s.sync().unwrap();
            fab.barrier().unwrap();
            t[i] = s
                .time(|s| {
                    for _ in 0..iters {
                        fab.all_reduce_sum(s, buf.ptr(), buf.ptr(), cnt, DataType::F32).unwrap();
                    }
                    Ok(())
                })
                .unwrap() as f64
                * 1e3
                / iters as f64;
            s.sync().unwrap();
            fab.check().unwrap();
        }
        if rank == 0 {
            println!("| {rows} | {:.1} | {:.1} |", t[0], t[1]);
        }
    }
    fab.use_roce = true;
    // above the slot: NCCL
    assert!(!fab.allreduce_on_roce((cap_mb << 20) / 4 + 4, DataType::F32));
    assert!(!fab.allreduce_on_roce(5120, DataType::Bf16));
    fab.barrier().unwrap();
    if rank == 0 {
        println!("{} values checked a rank ({} of them presend); {}", checked + checked_ps, checked_ps, if fails == 0 { "all PASS" } else { "FAILED" });
    }
    if fails > 0 {
        std::process::exit(1);
    }
}
