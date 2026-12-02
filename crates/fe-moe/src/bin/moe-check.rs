//! MoE layer check on real experts of the DeepSeek-V4.1 pack or of Inkling-2-Small's E255 pack (a few experts of one
//! layer, never the whole pack).
//!
//! usage: moe-check <model dir> [layer=3 | m0..m2 (DSpark)] [experts=16] [rank/world=0/1] [rows=64] [iters=20] [prompt rows=0]
//!
//! Inkling-2-Small (the pack has `model.llm.unembed_q`): top 8, no shared expert, the softcapped SwiGLU, one width per
//! expert (a mixed-width layer, `MoeLayer::new_mixed`). The layer's first `experts` experts are taken (FE_MOE_CHECK_B2=4,6,8:
//! only those with these gate / up b2 codes; FE_MOE_CHECK_FIRST=e: start at expert e); routing weights sum to 8 (route_scale). The prompt leg runs the mixed split path (one GEMM
//! launch per width).
//!
//! 1. every expert output of the per-item launches is bit-identical to fe-exl3 `Linear::forward` of that expert
//!    (gate / up from x, down from the MoE's own rotated down input), shared expert included; the grouped launches'
//!    output is bit-identical to the per-item launches' (all rows, then windows with repeated experts);
//! 2. the layer output vs an f64 CPU reference (fe-exl3's trellis decoder, exact SwiGLU) for 8 rows;
//! 3. row invariance: each row of the `rows`-row call == the same row alone (1-row call), bitwise;
//! 4. determinism: `iters` repeats bit-identical;
//! 5. timing at 1, 2, 4, 8, 16, 32, 64 rows (CUDA events, ids drawn afresh each call) and the trellis GB/s;
//! 6. with prompt rows > 0: the prompt path vs the grouped path (64-row calls) at fp32 tolerance, and its speed at
//!    the prompt row count.

use fe_cuda::{Context, DeviceBuffer, Event, Stream};
use fe_exl3::cpu::linear_f64;
use fe_exl3::gpu::{DeviceExl3, Kernels as XKernels};
use fe_exl3::half::{bf16_to_f32, f16_to_f64, f32_to_bf16};
use fe_exl3::linear::{default_blocks, Dtype, Linear, Workspace};
use fe_exl3::st::Checkpoint;
use fe_exl3::tp::{dsv41_split, inkling_small_split};
use fe_exl3::Exl3Tensor;
use fe_moe::{Act, ExpertWidth, Kernels, MoeLayer, MoePromptWorkspace, MoeShape, MoeWorkspace, Path, MIX_B2};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn act(&mut self) -> f64 {
        let g = (0..4).map(|_| self.next()).sum::<f64>() - 2.0;
        if self.next() < 0.002 { g * 30.0 } else { g }
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() * n as f64) as u32 % n
    }
}

fn load(ck: &Checkpoint, base: &str, rank: usize, world: usize) -> Exl3Tensor {
    let t = Exl3Tensor::load(ck, base).unwrap();
    let s = if base.starts_with("model.llm.") { inkling_small_split(base, t.k, t.n, rank, world) } else { dsv41_split(base, t.k, t.n, rank, world) };
    t.split(&s.expect("kept")).unwrap()
}

/// The width code (2 K) of an Inkling expert projection from its trellis shape [k/16, n/16, 16 K].
fn ink_b2(ck: &Checkpoint, base: &str) -> u32 {
    let sh = &ck.info(&format!("{base}.trellis")).unwrap().shape;
    (sh[2] / 8) as u32
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = &a[1];
    // a layer index, or m0 / m1 / m2 for a DSpark block (128 experts, top 3)
    let layer_arg = a.get(2).cloned().unwrap_or_else(|| "3".into());
    let (layer, mtp): (usize, bool) = match layer_arg.strip_prefix('m') {
        Some(b) => (b.parse().unwrap(), true),
        None => (layer_arg.parse().unwrap(), false),
    };
    let ne: u32 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(16);
    let (rank, world) = a
        .get(4)
        .map(|s| {
            let v: Vec<usize> = s.split('/').map(|x| x.parse().unwrap()).collect();
            (v[0], v[1])
        })
        .unwrap_or((0, 1));
    let max_rows: u32 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(64);
    let iters: usize = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(20);
    let prows: u32 = a.get(7).map(|s| s.parse().unwrap()).unwrap_or(0);
    let ink = !mtp && Checkpoint::open(model).map(|c| c.has("model.llm.unembed_q.trellis")).unwrap_or(false);
    let topk = if mtp { 3u32 } else if ink { 8 } else { 6 };
    // FE_DRY_RUN=1: the arguments and the switches as parsed, the checkpoint's tensors for the layer, no GPU
    if std::env::var("FE_DRY_RUN").is_ok_and(|v| v == "1") {
        let ck = Checkpoint::open(model).unwrap();
        let pfx = if mtp { format!("mtp.{layer}.ffn") } else { format!("layers.{layer}.ffn") };
        let have = if ink {
            ck.has(&format!("model.llm.layers.{layer}.mlp.experts.0.gate_proj.trellis"))
        } else {
            ck.has(&format!("{pfx}.shared_experts.w1.trellis")) && ck.has(&format!("{pfx}.experts.0.w1.trellis"))
        };
        let env: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("FE_")).map(|(k, v)| format!("{k}={v}")).collect();
        println!("DRY moe-check: layer {layer} (mtp {mtp}) experts {ne} rank {rank}/{world} max_rows {max_rows} iters {iters} \
                  prompt rows {prows} topk {topk} inkling {ink}; tensors present {have}; {}", env.join(" "));
        assert!(have && ne > 0 && max_rows > 0 && rank < world, "bad arguments");
        return;
    }
    let ctx = Context::new(0).unwrap();
    let blocks = default_blocks(ctx.sm_count().unwrap() as u32);
    let xk = XKernels::load().unwrap();
    let mk = Kernels::load().unwrap();
    let s = Stream::new().unwrap();
    let ck = Checkpoint::open(model).unwrap();
    let pfx = if mtp { format!("mtp.{layer}.ffn") } else { format!("layers.{layer}.ffn") };

    // experts 0..ne of the layer (Inkling: ne experts with widths the mixed launches handle), this rank's slices
    let t0 = std::time::Instant::now();
    let mut ex: Vec<[Exl3Tensor; 3]> = Vec::new();
    let mut picked: Vec<usize> = Vec::new();
    if ink {
        let want: Vec<u32> = std::env::var("FE_MOE_CHECK_B2")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|_| MIX_B2.to_vec());
        let first: usize = std::env::var("FE_MOE_CHECK_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let lp = format!("model.llm.layers.{layer}.mlp.experts");
        let mut e = first;
        while picked.len() < ne as usize {
            assert!(ck.has(&format!("{lp}.{e}.gate_proj.trellis")), "layer {layer}: fewer than {ne} experts with width codes {want:?} from {first}");
            let (g, d) = (ink_b2(&ck, &format!("{lp}.{e}.gate_proj")), ink_b2(&ck, &format!("{lp}.{e}.down_proj")));
            if want.contains(&g) && MIX_B2.contains(&d) {
                picked.push(e);
            }
            e += 1;
        }
        for &e in &picked {
            let f = |p: &str| load(&ck, &format!("{lp}.{e}.{p}"), rank, world);
            ex.push([f("gate_proj"), f("up_proj"), f("down_proj")]);
        }
    } else {
        for e in 0..ne {
            let f = |p: &str| load(&ck, &format!("{pfx}.experts.{e}.{p}"), rank, world);
            ex.push([f("w1"), f("w3"), f("w2")]);
        }
    }
    let sh: Option<[Exl3Tensor; 3]> = (!ink).then(|| {
        let shf = |p: &str| load(&ck, &format!("{pfx}.shared_experts.{p}"), rank, world);
        [shf("w1"), shf("w3"), shf("w2")]
    });
    let (dims, width, bits) = (ex[0][0].k as u32, ex[0][0].n as u32, ex[0][0].bits);
    // FE_MOE_CHECK_ACT=bf16: Inkling's activation with HF's bf16 roundings (Act::INKLING_BF16)
    let act = match (ink, std::env::var("FE_MOE_CHECK_ACT").as_deref()) {
        (true, Ok("bf16")) => Act::INKLING_BF16,
        (true, _) => Act::INKLING,
        _ => Act::Clamp(10.0),
    };
    if ink {
        println!("activation {act:?}");
    }
    let shape = MoeShape { experts: ne, topk, dims, width, bits, act };
    let mut moe = if ink {
        let widths: Vec<ExpertWidth> = ex.iter().map(|w| ExpertWidth { gu: fe_moe::b2_of(&w[0]), down: fe_moe::b2_of(&w[2]) }).collect();
        let mut hist = std::collections::BTreeMap::new();
        for w in &widths {
            *hist.entry((w.gu, w.down)).or_insert(0) += 1;
        }
        println!("inkling layer {layer}: experts {}..{}; (gate/up, down) b2 codes (2 K): {hist:?}", picked[0], picked[picked.len() - 1]);
        MoeLayer::new_mixed(shape, &widths).unwrap()
    } else {
        MoeLayer::new(shape).unwrap()
    };
    for (e, w) in ex.iter().enumerate() {
        moe.set_expert(e as u32, &w[0], &w[1], &w[2]).unwrap();
    }
    if let Some(sh) = &sh {
        moe.set_shared(&sh[0], &sh[1], &sh[2]).unwrap();
    }
    assert_eq!(moe.missing(), 0);
    let ws = MoeWorkspace::new(&moe, max_rows).unwrap();
    println!(
        "layer {layer} rank {rank}/{world}: {ne} experts {dims}x{width} {}, shared {}, plans gu {:?} d {:?}, \
         {:.2} GB on device, {:.1} MB a row, loaded in {:.1} s",
        if ink { "mixed widths".to_string() } else { format!("{bits} bits") },
        sh.as_ref().map_or("none".to_string(), |sh| format!("{}/{}/{} bits", sh[0].bits, sh[1].bits, sh[2].bits)),
        moe.plan_gu, moe.plan_d, moe.bytes() as f64 / 1e9, moe.row_bytes() as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
    // the routing weights' sum: DeepSeek's 1.5, Inkling's route_scale 8
    let wsum = if ink { 8.0 } else { 1.5 };
    let slots_used = if ink { topk as usize } else { topk as usize + 1 };

    // inputs: bf16 rows, 6 distinct ids a row, weights normalized x 1.5 (DeepSeek's)
    let mr = max_rows as usize;
    let mut rng = Rng(0x2545_F491_4F6C_DD1D ^ layer as u64);
    let xb: Vec<u16> = (0..mr * dims as usize).map(|_| f32_to_bf16(rng.act() as f32)).collect();
    let draw = |rng: &mut Rng| {
        let mut ids = Vec::with_capacity(mr * topk as usize);
        let mut wts = Vec::with_capacity(mr * topk as usize);
        for _ in 0..mr {
            let mut row: Vec<i32> = Vec::new();
            while row.len() < topk as usize {
                let e = rng.below(ne) as i32;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            let w: Vec<f64> = (0..topk).map(|_| 0.05 + rng.next()).collect();
            let sum: f64 = w.iter().sum();
            ids.extend(row);
            wts.extend(w.iter().map(|v| (v / sum * wsum) as f32));
        }
        (ids, wts)
    };
    let (ids, wts) = draw(&mut rng);
    let xd = DeviceBuffer::from_slice(&xb).unwrap();
    let idd = DeviceBuffer::from_slice(&ids).unwrap();
    let wtd = DeviceBuffer::from_slice(&wts).unwrap();
    let out = DeviceBuffer::<f32>::alloc(mr * dims as usize).unwrap();
    let fwd_path = |path: Path, rows: u32, x: fe_cuda::DevPtr, ids: fe_cuda::DevPtr, wts: fe_cuda::DevPtr, out: fe_cuda::DevPtr| {
        moe.forward_path(path, &mk, &s, x, Dtype::Bf16, dims, ids, wts, out, rows, &ws).unwrap();
    };
    let fwd = |rows: u32, x: fe_cuda::DevPtr, ids: fe_cuda::DevPtr, wts: fe_cuda::DevPtr, out: fe_cuda::DevPtr| {
        fwd_path(Path::Grouped, rows, x, ids, wts, out);
    };
    let mut fails = 0;

    // 1. expert outputs == Linear::forward bitwise (per-item path), then grouped == per-item
    fwd_path(Path::PerItem, max_rows, xd.ptr(), idd.ptr(), wtd.ptr(), out.ptr());
    s.sync().unwrap();
    let yg: Vec<f32> = ws.yg.to_vec().unwrap();
    let yu: Vec<f32> = ws.yu.to_vec().unwrap();
    let ydv: Vec<f32> = ws.yd.to_vec().unwrap();
    let o_full: Vec<f32> = out.to_vec().unwrap();
    {
        let lin = |t: &Exl3Tensor| Linear::new(&xk, DeviceExl3::upload_strips(t).unwrap(), blocks).unwrap();
        let mut diff = [0usize; 3];
        let slots = (topk + 1) as usize;
        let check_rows = mr.min(8);
        let one = DeviceBuffer::<f32>::alloc(dims.max(width) as usize).unwrap();
        for r in 0..check_rows {
            for sl in 0..slots_used {
                let w = if sl < topk as usize { &ex[ids[r * topk as usize + sl] as usize] } else { sh.as_ref().unwrap() };
                let ls = [lin(&w[0]), lin(&w[1]), lin(&w[2])];
                let wsl = Workspace::new(&[&ls[0], &ls[1], &ls[2]], 1).unwrap();
                let i = r * slots + sl;
                for (m, ybuf) in [(0usize, &yg), (1, &yu)] {
                    ls[m].forward(&xk, &s, xd.ptr().add::<u16>(r * dims as usize), Dtype::Bf16, one.ptr(), Dtype::F32, 1, &wsl).unwrap();
                    s.sync().unwrap();
                    let v: Vec<f32> = one.to_vec().unwrap();
                    let want = &ybuf[i * width as usize..(i + 1) * width as usize];
                    diff[m] += v[..width as usize].iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                }
                // down from the MoE's own rotated input
                ls[2].gemv_rotated(&s, ws.xd.ptr().add::<u16>(i * width as usize), one.ptr(), Dtype::F32, 1, &wsl).unwrap();
                s.sync().unwrap();
                let v: Vec<f32> = one.to_vec().unwrap();
                let want = &ydv[i * dims as usize..(i + 1) * dims as usize];
                diff[2] += v[..dims as usize].iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
        }
        let ok = diff == [0, 0, 0];
        if !ok {
            fails += 1;
        }
        println!("{} expert outputs vs Linear::forward ({check_rows} rows x {slots_used} slots): gate {} up {} down {} values differ",
            if ok { "PASS" } else { "FAIL" }, diff[0], diff[1], diff[2]);
    }

    {
        // grouped == per-item: the random window, then windows where every row picks from 7 experts (big places)
        let og = DeviceBuffer::<f32>::alloc(mr * dims as usize).unwrap();
        let mut diff = 0usize;
        fwd_path(Path::Grouped, max_rows, xd.ptr(), idd.ptr(), wtd.ptr(), og.ptr());
        s.sync().unwrap();
        let v: Vec<f32> = og.to_vec().unwrap();
        diff += v.iter().zip(&o_full).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let mut rng2 = Rng(77);
        for _ in 0..4 {
            let mut ids2 = Vec::new();
            for _ in 0..mr {
                let mut row: Vec<i32> = Vec::new();
                while row.len() < topk as usize {
                    let e = rng2.below((topk + 1).min(ne)) as i32;
                    if !row.contains(&e) {
                        row.push(e);
                    }
                }
                ids2.extend(row);
            }
            // one invalid slot in row 1
            if mr > 1 {
                ids2[topk as usize + 2] = -1;
            }
            let i2 = DeviceBuffer::from_slice(&ids2).unwrap();
            for rows in [max_rows, 3.min(max_rows)] {
                fwd_path(Path::PerItem, rows, xd.ptr(), i2.ptr(), wtd.ptr(), out.ptr());
                fwd_path(Path::Grouped, rows, xd.ptr(), i2.ptr(), wtd.ptr(), og.ptr());
                s.sync().unwrap();
                let a: Vec<f32> = out.to_vec().unwrap();
                let b: Vec<f32> = og.to_vec().unwrap();
                let n = rows as usize * dims as usize;
                diff += a[..n].iter().zip(&b[..n]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
        }
        if diff > 0 {
            fails += 1;
        }
        println!("{} grouped == per-item (random window + 8 windows of rows drawn from topk + 1 experts, an invalid id): {diff} values differ",
            if diff == 0 { "PASS" } else { "FAIL" });
    }

    // 2. f64 reference for 8 rows
    {
        let rows = mr.min(8);
        let (mut maxd, mut sq, mut rr) = (0f64, 0f64, 0f64);
        for r in 0..rows {
            let x: Vec<f64> = xb[r * dims as usize..(r + 1) * dims as usize].iter().map(|&h| bf16_to_f32(h) as f64).collect();
            let mut acc = vec![0f64; dims as usize];
            for sl in 0..slots_used {
                let (w, wt) = if sl < topk as usize {
                    (&ex[ids[r * topk as usize + sl] as usize], wts[r * topk as usize + sl] as f64)
                } else {
                    (sh.as_ref().unwrap(), 1.0)
                };
                let g = linear_f64(&w[0], &x, 1);
                let u = linear_f64(&w[1], &x, 1);
                let h: Vec<f64> = g.iter().zip(&u).map(|(&g, &u)| act.reference(g, u)).collect();
                let y = linear_f64(&w[2], &h, 1);
                for (a, b) in acc.iter_mut().zip(&y) {
                    *a += wt * b;
                }
            }
            for (c, want) in acc.iter().enumerate() {
                let got = o_full[r * dims as usize + c] as f64;
                let d = (got - want).abs();
                maxd = if d.is_nan() { f64::INFINITY } else { maxd.max(d) };
                sq += d * d;
                rr += want * want;
            }
        }
        let rms = (rr / (rows * dims as usize) as f64).sqrt();
        let rel_max = maxd / rms;
        let rel_rms = (sq / (rows * dims as usize) as f64).sqrt() / rms;
        let ok = rel_max < 2e-2 && rel_rms < 2e-3;
        if !ok {
            fails += 1;
        }
        println!("{} layer output vs f64 reference ({rows} rows): max |d| / rms {rel_max:.2e}, rms error / rms {rel_rms:.2e} (rms {rms:.3e})",
            if ok { "PASS" } else { "FAIL" });
    }

    // 3. row invariance: each row alone == the row inside the max-row call (and inside a 5-row call)
    {
        let one = DeviceBuffer::<f32>::alloc(5 * dims as usize).unwrap();
        let mut diff = 0;
        for r in 0..mr {
            let d = dims as usize;
            let t = topk as usize;
            fwd(1, xd.ptr().add::<u16>(r * d), idd.ptr().add::<i32>(r * t), wtd.ptr().add::<f32>(r * t), one.ptr());
            s.sync().unwrap();
            let v: Vec<f32> = one.to_vec().unwrap();
            diff += v[..d].iter().zip(&o_full[r * d..(r + 1) * d]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        if mr >= 5 {
            fwd(5, xd.ptr(), idd.ptr(), wtd.ptr(), one.ptr());
            s.sync().unwrap();
            let v: Vec<f32> = one.to_vec().unwrap();
            diff += v.iter().zip(&o_full[..5 * dims as usize]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        if diff > 0 {
            fails += 1;
        }
        println!("{} row invariance ({mr} rows alone and a 5-row call vs the {mr}-row call): {diff} values differ",
            if diff == 0 { "PASS" } else { "FAIL" });
    }

    // 4. determinism
    {
        let mut diff = 0;
        for _ in 0..iters {
            fwd(max_rows, xd.ptr(), idd.ptr(), wtd.ptr(), out.ptr());
            s.sync().unwrap();
            let v: Vec<f32> = out.to_vec().unwrap();
            diff += v.iter().zip(&o_full).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        if diff > 0 {
            fails += 1;
        }
        println!("{} determinism: {iters} repeats, {diff} values differ", if diff == 0 { "PASS" } else { "FAIL" });
    }

    // 4a. (mixed layers) the fused router pick: forward_from_logits == forward on the ids / wts it wrote (bitwise), and
    // its picks / weights == an f64 pick (sigmoid + bias, top-k, ties to the lower expert; weights to 1e-5)
    if moe.is_mixed() {
        let ne_ = ne as usize;
        let t = topk as usize;
        let mut rng3 = Rng(0x5eed_1234);
        let logits: Vec<f32> = (0..mr * ne_).map(|_| (rng3.act() * 2.0) as f32).collect();
        let bias: Vec<f32> = (0..ne_).map(|_| ((rng3.next() - 0.5) * 0.02) as f32).collect();
        let (ld, bd) = (DeviceBuffer::from_slice(&logits).unwrap(), DeviceBuffer::from_slice(&bias).unwrap());
        let (pid, pwt) = (DeviceBuffer::<i32>::alloc(mr * t).unwrap(), DeviceBuffer::<f32>::alloc(mr * t).unwrap());
        let (oa, ob) = (DeviceBuffer::<f32>::alloc(mr * dims as usize).unwrap(), DeviceBuffer::<f32>::alloc(mr * dims as usize).unwrap());
        moe.forward_from_logits(&mk, &s, xd.ptr(), Dtype::Bf16, dims, ld.ptr(), bd.ptr(), wsum as f32, pid.ptr(), pwt.ptr(), oa.ptr(), max_rows, &ws, None).unwrap();
        fwd(max_rows, xd.ptr(), pid.ptr(), pwt.ptr(), ob.ptr());
        s.sync().unwrap();
        let (a, b): (Vec<f32>, Vec<f32>) = (oa.to_vec().unwrap(), ob.to_vec().unwrap());
        let d_out = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let (gi, gw): (Vec<i32>, Vec<f32>) = (pid.to_vec().unwrap(), pwt.to_vec().unwrap());
        let (mut bad_ids, mut near_ties, mut max_w) = (0usize, 0usize, 0f64);
        for r in 0..mr {
            let sg = |e: usize| 1.0 / (1.0 + (-(logits[r * ne_ + e] as f64)).exp());
            let mut order: Vec<usize> = (0..ne_).collect();
            order.sort_by(|&x, &y| (sg(y) + bias[y] as f64).partial_cmp(&(sg(x) + bias[x] as f64)).unwrap().then(x.cmp(&y)));
            let mut want: Vec<usize> = order[..t].to_vec();
            want.sort();
            let got: Vec<usize> = gi[r * t..(r + 1) * t].iter().map(|&e| e as usize).collect();
            if got != want {
                // only a near tie at the cut may differ between f32 and f64
                let (va, vb) = (sg(order[t - 1]) + bias[order[t - 1]] as f64, sg(order[t]) + bias[order[t]] as f64);
                if (va - vb).abs() < 1e-6 { near_ties += 1 } else { bad_ids += 1 }
                continue;
            }
            let sum: f64 = got.iter().map(|&e| sg(e)).sum();
            for (q, &e) in got.iter().enumerate() {
                let w = sg(e) / sum * wsum;
                max_w = max_w.max((gw[r * t + q] as f64 - w).abs() / w);
            }
        }
        let ok = d_out == 0 && bad_ids == 0 && max_w < 1e-5;
        if !ok {
            fails += 1;
        }
        println!("{} fused router pick ({mr} rows): forward_from_logits vs forward on its ids / wts: {d_out} values differ; picks vs f64: {bad_ids} rows differ ({near_ties} near ties), weights max rel error {max_w:.1e}",
            if ok { "PASS" } else { "FAIL" });
    }

    // 4b. presend: the grouped path's combine written into a TP2 exchange's send slot (a stand-in region; the slot of the
    // next exchange from the epoch word) == the same call's out, bitwise, for both slot parities
    {
        let d = dims as usize;
        let slot = (mr * d * 4).div_ceil(256) * 256;
        let region = DeviceBuffer::<u8>::zeroed(4 * slot + 256 + 512).unwrap();
        let mut diff = 0usize;
        for (ep, sl) in [(0u32, 1usize), (1, 0)] {
            let epoch = DeviceBuffer::from_slice(&[ep]).unwrap();
            let p = fe_exl3::linear::Presend { region: region.ptr(), slot_bytes: slot as u32, epoch: epoch.ptr() };
            for rows in [1u32, 3, 8, max_rows] {
                if rows > max_rows {
                    continue;
                }
                fwd(rows, xd.ptr(), idd.ptr(), wtd.ptr(), out.ptr());
                moe.forward_presend(&mk, &s, xd.ptr(), Dtype::Bf16, dims, idd.ptr(), wtd.ptr(), rows, &ws, &p).unwrap();
                s.sync().unwrap();
                let a: Vec<f32> = out.to_vec().unwrap();
                let r: Vec<u8> = region.to_vec().unwrap();
                let off = 2 * slot + 256 + sl * slot;
                let n = rows as usize * d;
                let b: Vec<f32> = r[off..off + 4 * n].chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                diff += a[..n].iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            }
        }
        if diff > 0 {
            fails += 1;
        }
        println!("{} presend: the combine into the exchange's send slot (both parities) == out: {diff} values differ",
            if diff == 0 { "PASS" } else { "FAIL" });
    }

    // 5. timing: ids redrawn each call (a cycle of 16 draws), L2 holds a few experts at most (FE_MOE_CHECK_QUICK=1:
    // skipped, and the prompt path timed once: for compute-sanitizer runs)
    let quick = std::env::var("FE_MOE_CHECK_QUICK").is_ok_and(|v| v == "1");
    if !quick {
        // FE_MOE_IDS=<route_ids.bin> (an oracle dump: i64 [tokens][topk]): 16 windows of consecutive tokens instead
        // (a spec-verify window's real expert overlap)
        let draws: Vec<DeviceBuffer<i32>> = match std::env::var("FE_MOE_IDS") {
            Ok(path) => {
                let b = std::fs::read(&path).unwrap();
                let all: Vec<i32> = b.chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect();
                let tokens = all.len() / topk as usize;
                assert!(tokens > mr && all.iter().all(|&e| (e as u32) < ne), "{path}: {tokens} tokens, ids < {ne}");
                println!("timing windows: consecutive tokens of {path} ({tokens} tokens)");
                (0..16)
                    .map(|i| {
                        let t0 = i * 97 % (tokens - mr);
                        DeviceBuffer::from_slice(&all[t0 * topk as usize..(t0 + mr) * topk as usize]).unwrap()
                    })
                    .collect()
            }
            Err(_) => (0..16).map(|_| DeviceBuffer::from_slice(&draw(&mut rng).0).unwrap()).collect(),
        };
        let (e0, e1) = (Event::new().unwrap(), Event::new().unwrap());
        // bytes a window reads once each expert is read once: the distinct experts of each draw + the shared one
        let ids_h: Vec<Vec<i32>> = draws.iter().map(|d| d.to_vec().unwrap()).collect();

        for path in [Path::PerItem, Path::Grouped] {
            let mut line = format!("{path:?}: ms (GB/s of the distinct experts read):");
            for rows in [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 24, 32, 48, 64] {
                if rows > max_rows {
                    break;
                }
                for d in draws.iter().take(4) {
                    fwd_path(path, rows, xd.ptr(), d.ptr(), wtd.ptr(), out.ptr());
                }
                let n = 48;
                s.record(&e0).unwrap();
                for it in 0..n {
                    fwd_path(path, rows, xd.ptr(), draws[it % draws.len()].ptr(), wtd.ptr(), out.ptr());
                }
                s.record(&e1).unwrap();
                s.sync().unwrap();
                let ms = e1.elapsed_since(&e0).unwrap() as f64 / n as f64;
                let mut bytes = 0f64;
                for it in 0..n {
                    let mut ex: Vec<i32> = ids_h[it % ids_h.len()][..(rows * topk) as usize].to_vec();
                    ex.sort();
                    ex.dedup();
                    bytes += (ex.iter().map(|&e| moe.expert_bytes(e as u32)).sum::<usize>() + moe.shared_bytes()) as f64;
                }
                let gbs = bytes / n as f64 / (ms * 1e-3) / 1e9;
                line += &format!(" {rows}r {ms:.3} ({gbs:.0})");
            }
            println!("{line}");
        }
    }
    // 6. prompt path
    if prows > 0 {
        let pr = prows as usize;
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let xp: Vec<u16> = (0..pr * dims as usize).map(|_| f32_to_bf16(rng.act() as f32)).collect();
        let mut pids = Vec::with_capacity(pr * topk as usize);
        let mut pw = Vec::with_capacity(pr * topk as usize);
        for _ in 0..pr {
            let mut row: Vec<i32> = Vec::new();
            while row.len() < topk as usize {
                let e = rng.below(ne) as i32;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            let w: Vec<f64> = (0..topk).map(|_| 0.05 + rng.next()).collect();
            let sum: f64 = w.iter().sum();
            pids.extend(row);
            pw.extend(w.iter().map(|v| (v / sum * wsum) as f32));
        }
        let xpd = DeviceBuffer::from_slice(&xp).unwrap();
        let pidd = DeviceBuffer::from_slice(&pids).unwrap();
        let pwd = DeviceBuffer::from_slice(&pw).unwrap();
        let o_ref = DeviceBuffer::<f32>::alloc(pr * dims as usize).unwrap();
        let o_p = DeviceBuffer::<f32>::alloc(pr * dims as usize).unwrap();
        let pws = MoePromptWorkspace::new(&moe, prows).unwrap();
        let d = dims as usize;
        let t = topk as usize;
        let mut r0 = 0;
        while r0 < pr {
            let rr = (pr - r0).min(mr);
            fwd(rr as u32, xpd.ptr().add::<u16>(r0 * d), pidd.ptr().add::<i32>(r0 * t), pwd.ptr().add::<f32>(r0 * t), o_ref.ptr().add::<f32>(r0 * d));
            r0 += rr;
        }
        s.memset_d32(o_p.ptr(), 0x7fc0_0000, pr * d).unwrap();
        moe.forward_prompt(&mk, &s, xpd.ptr(), Dtype::Bf16, dims, pidd.ptr(), pwd.ptr(), o_p.ptr(), prows, &pws).unwrap();
        s.sync().unwrap();
        let a: Vec<f32> = o_ref.to_vec().unwrap();
        let b: Vec<f32> = o_p.to_vec().unwrap();
        let rms = (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
        let (mut md, mut sq) = (0f64, 0f64);
        for (x, y) in a.iter().zip(&b) {
            let dd = (*x as f64 - *y as f64).abs();
            md = if dd.is_nan() { f64::INFINITY } else { md.max(dd) };
            sq += dd * dd;
        }
        let (rel_max, rel_rms) = (md / rms, (sq / a.len() as f64).sqrt() / rms);
        // f32 slot outputs: fp32-order differences; bf16 ones (FE_MOE_PROMPT_BF16=1, the oracle's rounding): bf16 noise
        // (also bf16 noise with the bf16-rounded activation: an fp32-order difference can flip a bf16 rounding of h)
        let bf16_noise = pws.ybf16 || act == Act::INKLING_BF16;
        let ok = if bf16_noise { rel_max < 1e-1 && rel_rms < 4e-3 } else { rel_max < 5e-3 && rel_rms < 2e-4 };
        if !ok {
            fails += 1;
        }
        // twice more: same bits (the order inside a place varies, the arithmetic of a row does not)
        let mut diff = 0;
        for _ in 0..2 {
            moe.forward_prompt(&mk, &s, xpd.ptr(), Dtype::Bf16, dims, pidd.ptr(), pwd.ptr(), o_ref.ptr(), prows, &pws).unwrap();
            s.sync().unwrap();
            let c: Vec<f32> = o_ref.to_vec().unwrap();
            diff += c.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        }
        if diff > 0 {
            fails += 1;
        }
        // prompt-path row invariance: rows in calls of other sizes and at other chunk boundaries (1, 5, 63, 64, 65 rows,
        // and the rows split into chunks of 1000 + the rest) == the same rows inside the full call, bitwise
        {
            let d = dims as usize;
            let t = topk as usize;
            let mut rdiff = 0usize;
            let mut cases: Vec<(usize, usize)> = [1usize, 5, 63, 64, 65].iter().map(|&m| (pr / 3, m.min(pr - pr / 3))).collect();
            let mut r0 = 0;
            while r0 < pr {
                let m = 1000.min(pr - r0);
                cases.push((r0, m));
                r0 += m;
            }
            for &(r0, m) in &cases {
                s.memset_d32(o_ref.ptr(), 0x7fc0_0000, m * d).unwrap();
                moe.forward_prompt(&mk, &s, xpd.ptr().add::<u16>(r0 * d), Dtype::Bf16, dims, pidd.ptr().add::<i32>(r0 * t),
                    pwd.ptr().add::<f32>(r0 * t), o_ref.ptr(), m as u32, &pws).unwrap();
                s.sync().unwrap();
                let c: Vec<f32> = o_ref.to_vec().unwrap();
                rdiff += c[..m * d].iter().zip(&b[r0 * d..(r0 + m) * d]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            }
            if rdiff > 0 {
                fails += 1;
            }
            println!("{} prompt path row invariance (calls of 1, 5, 63, 64, 65 rows and {prows} rows in 1000-row chunks vs the {prows}-row call): {rdiff} values differ",
                if rdiff == 0 { "PASS" } else { "FAIL" });
        }
        let (e0, e1) = (Event::new().unwrap(), Event::new().unwrap());
        s.record(&e0).unwrap();
        let n = if quick { 1 } else { 5 };
        for _ in 0..n {
            moe.forward_prompt(&mk, &s, xpd.ptr(), Dtype::Bf16, dims, pidd.ptr(), pwd.ptr(), o_p.ptr(), prows, &pws).unwrap();
        }
        s.record(&e1).unwrap();
        s.sync().unwrap();
        let ms = e1.elapsed_since(&e0).unwrap() as f64 / n as f64;
        let flops = 2.0 * pr as f64 * slots_used as f64 * 3.0 * dims as f64 * width as f64;
        println!(
            "{} prompt path {prows} rows vs grouped ({mr}-row calls): max |d| / rms {rel_max:.2e}, rms {rel_rms:.2e}; repeats {diff} diffs; \
             {ms:.2} ms = {:.1} TFLOPS, {:.0} rows/s a layer ({:.2} GB workspace)",
            if ok && diff == 0 { "PASS" } else { "FAIL" },
            flops / (ms * 1e-3) / 1e12,
            pr as f64 / (ms * 1e-3),
            pws.bytes() as f64 / 1e9
        );
        // the split path's fused forms (moe_prot, moe_pmmgu) vs their separate kernels (moe_rot, moe_pact): the same bits
        // mixed layers: the one-launch small-row-tile form (default) vs one 128-row-tile launch per width, bitwise
        if moe.is_mixed() && pws.wide {
            let mut old = MoePromptWorkspace::new(&moe, prows).unwrap();
            old.wide = false;
            moe.forward_prompt(&mk, &s, xpd.ptr(), Dtype::Bf16, dims, pidd.ptr(), pwd.ptr(), o_ref.ptr(), prows, &old).unwrap();
            s.sync().unwrap();
            let c: Vec<f32> = o_ref.to_vec().unwrap();
            let d = c.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            if d > 0 {
                fails += 1;
            }
            // A B B A, 3 calls each
            let mut t = [0f64; 2];
            for (i, w) in [&old, &pws, &pws, &old].into_iter().enumerate() {
                s.record(&e0).unwrap();
                for _ in 0..3 {
                    moe.forward_prompt(&mk, &s, xpd.ptr(), Dtype::Bf16, dims, pidd.ptr(), pwd.ptr(), o_ref.ptr(), prows, w).unwrap();
                }
                s.record(&e1).unwrap();
                s.sync().unwrap();
                t[(i == 1 || i == 2) as usize] += e1.elapsed_since(&e0).unwrap() as f64 / 6.0;
            }
            println!(
                "{} prompt path one launch, small-row tile vs per-width 128-row launches: {d} values differ; {:.2} -> {:.2} ms (A B B A)",
                if d == 0 { "PASS" } else { "FAIL" }, t[0], t[1]
            );
        }
        if pws.split && !moe.is_mixed() {
            // the reference path is not lean (the default since w11b2): built with FE_MOE_LEAN=0
            let lean_env = std::env::var("FE_MOE_LEAN").ok();
            unsafe { std::env::set_var("FE_MOE_LEAN", "0") };
            let mut old = MoePromptWorkspace::new(&moe, prows).unwrap();
            match &lean_env {
                Some(v) => unsafe { std::env::set_var("FE_MOE_LEAN", v) },
                None => unsafe { std::env::remove_var("FE_MOE_LEAN") },
            }
            old.fuse_act = false;
            old.prot = false;
            old.pf = false;
            old.wide = false;
            old.ring = 0;
            old.xrot = false;
            old.diag = String::new();
            let (fa, pr_, pf, wd, ln_) = (pws.fuse_act, pws.prot, pws.pf, pws.wide, pws.lean);
            moe.forward_prompt(&mk, &s, xpd.ptr(), Dtype::Bf16, dims, pidd.ptr(), pwd.ptr(), o_ref.ptr(), prows, &old).unwrap();
            s.sync().unwrap();
            let c: Vec<f32> = o_ref.to_vec().unwrap();
            let d = c.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            if d > 0 {
                fails += 1;
            }
            s.record(&e0).unwrap();
            for _ in 0..n {
                moe.forward_prompt(&mk, &s, xpd.ptr(), Dtype::Bf16, dims, pidd.ptr(), pwd.ptr(), o_ref.ptr(), prows, &old).unwrap();
            }
            s.record(&e1).unwrap();
            s.sync().unwrap();
            let ms_old = e1.elapsed_since(&e0).unwrap() as f64 / n as f64;
            println!(
                "{} prompt path (fused act {fa}, prot {pr_}, pf {pf}, wide {wd}, lean {ln_}, ring {}, xrot {}) vs moe_rot + moe_pact, no prefetch, 128-row tiles: {d} values differ; {ms_old:.2} -> {ms:.2} ms ({:.0} -> {:.0} KB a row)",
                if d == 0 { "PASS" } else { "FAIL" },
                pws.ring,
                pws.xrot,
                old.bytes() as f64 / prows as f64 / 1e3,
                pws.bytes() as f64 / prows as f64 / 1e3,
            );
        }
    }
    let _ = f16_to_f64;
    if fails > 0 {
        println!("{fails} FAILED");
        std::process::exit(1);
    }
    println!("all PASS");
}
