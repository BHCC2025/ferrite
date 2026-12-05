//! q4cpu-bench: correctness of the AVX2 expert kernel against fe-q4f's CPU references (same arithmetic as the GPU
//! kernels) and timings per expert at 1..8 rows, node-local.
//!   q4cpu-bench check MODEL LAYER [N]        kernel vs refs::moe_gu / moe_dn (bitwise), row independence
//!   q4cpu-bench one MODEL LAYER NODE         one core of NODE, 256 experts of LAYER in NODE's memory: us/expert
//!   q4cpu-bench par MODEL NODES THREADS SECS [ROWS]  THREADS cores per node on each node, each node holds one layer
//!   q4cpu-bench gpu MODEL LAYER [N]         kernel vs q4f_moe_gu / q4f_moe_dn on CUDA device 0 (device rcp tables)
//!   q4cpu-bench pool MODEL CPU_PCT [HEAT.json]  pool + mailbox: per-layer latency at 1/4/8/16/32 rows over 40 layers,
//!                                            outputs checked against kern::expert_rows on one thread
//!   q4cpu-bench unpack MODEL LAYER [N]      pack::card_expert (card prompt-path format) vs the checkpoint
//!   q4cpu-bench piece MODEL PLACE.json ROWS [LAYERS]  a prompt piece: 64-row mailbox batches vs one Job (ms/layer, bits)
//!   q4cpu-bench jobfit MODEL PLACE.json ROWS,ROWS.. [LAYERS]  job cost samples (experts, items, ms) for the split model
//!   q4cpu-bench handoff MODEL PLACE.json [ITERS]  decode hand-off: card-driven vs host-driven 1-row calls (card 0)
//!   q4cpu-bench h2d [GIB] [REPS]            pinned node-local arenas -> CUDA device 0: GB/s per node and chunk size
//!   q4cpu-bench team MODEL LAYER NODE T       one expert split over T cores of NODE (gate/up rows, then down cols)
use anyhow::{bail, Result};
use fe_q4cpu::{kern, numa, pack, st};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unif(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.unif().max(1e-7), self.unif());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos()
    }
}

/// Rows with the scale the expert's calibration expects (amax ~ input_scale * 448 * 6 at ~4 sigma).
fn rows_for(src: &fe_q4cpu::ExpertSrc, n: usize, seed: u64) -> Vec<Vec<f32>> {
    let sd = src.ins[0].max(src.ins[1]) * 2688.0 / 4.0;
    let mut r = Rng(seed | 1);
    (0..n).map(|_| (0..pack::D).map(|_| r.normal() * sd).collect()).collect()
}

fn load_layer(ck: &st::Checkpoint, layer: usize, node: usize, n: usize) -> Result<(numa::Arena, Vec<kern::ExpertCpu>)> {
    let mut ar = numa::Arena::new(node, n * pack::EXPERT_BYTES.next_multiple_of(64) + (4 << 20))?;
    let mut ex = vec![];
    for e in 0..n {
        let src = fe_q4cpu::expert_src(ck, layer, e)?;
        let dst = ar.take(pack::EXPERT_BYTES)?;
        ex.push(fe_q4cpu::make_expert(&src, dst, &mut |x| 1.0 / x));
    }
    Ok((ar, ex))
}

fn check(dir: &str, layer: usize, n: usize) -> Result<()> {
    let ck = st::Checkpoint::open(dir.as_ref())?;
    numa::pin(&numa::node_cores(3))?;
    let (_ar, ex) = load_layer(&ck, layer, 3, n)?;
    let mut sc = kern::Scratch::new(8);
    let (mut bad_a, mut bad_y, mut tot_a, mut tot_y, mut bad_ri) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut max_ulp = 0i32;
    for e in 0..n {
        let src = fe_q4cpu::expert_src(&ck, layer, e)?;
        let gu_c: Vec<u8> = [src.g_c, src.u_c].concat();
        let gu_s: Vec<u8> = [src.g_s, src.u_s].concat();
        let r = fe_q4f::refs::ExpertRef { gu_c: &gu_c, gu_s: &gu_s, gs: [src.gs[0], src.gs[1]], in_gu: src.ins[0].max(src.ins[1]),
            dn_c: src.d_c, dn_s: src.d_s, gs_dn: src.gs[2], in_dn: src.ins[2] };
        let xs = rows_for(&src, 8, 1234 + e as u64);
        let xr: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut yb = vec![vec![0u16; pack::D]; 8];
        {
            let mut ym: Vec<&mut [u16]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
            kern::expert_rows(&ex[e], &xr, &mut ym, &mut sc);
        }
        let acts: Vec<Vec<f32>> = (0..8).map(|i| kern::last_act(&sc, i).to_vec()).collect();
        for i in 0..8 {
            let (_hg, _hu, a) = fe_q4f::refs::moe_gu(&xs[i], &r, fe_q4f::refs::exp_mufu);
            tot_a += a.len();
            bad_a += a.iter().zip(&acts[i]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            let y = fe_q4f::refs::moe_dn(&acts[i], &r);
            for (c, &v) in y.iter().enumerate() {
                tot_y += 1;
                let want = fe_q4cpu::quant::to_bf16(v);
                if want != yb[i][c] {
                    bad_y += 1;
                    max_ulp = max_ulp.max((want as i16 as i32 - yb[i][c] as i16 as i32).abs());
                }
            }
            // row independence: row i alone
            let mut y1 = vec![0u16; pack::D];
            {
                let mut ym = [y1.as_mut_slice()];
                kern::expert_rows(&ex[e], &[xr[i]], &mut ym, &mut sc);
            }
            if y1 != yb[i] {
                bad_ri += 1;
            }
        }
    }
    println!("check layer {layer}, {n} experts x 8 rows: act {bad_a} of {tot_a} differ from refs::moe_gu; y {bad_y} of {tot_y} \
        differ from refs::moe_dn (max {max_ulp} bf16 ulp); rows alone != in batch: {bad_ri}");
    if bad_a + bad_y + bad_ri > 0 {
        bail!("MISMATCH");
    }
    Ok(())
}

fn one(dir: &str, layer: usize, node: usize) -> Result<()> {
    let ck = st::Checkpoint::open(dir.as_ref())?;
    let cores = numa::node_cores(node);
    numa::pin(&cores[..1])?;
    let (ar, ex) = load_layer(&ck, layer, node, 256)?;
    println!("node {node} core {} | arena page node {}", cores[0], numa::node_of(ar.ptr));
    let mut sc = kern::Scratch::new(8);
    let xs = rows_for(&fe_q4cpu::expert_src(&ck, layer, 0)?, 8, 99);
    let mut yb = vec![vec![0u16; pack::D]; 8];
    let mut rng = Rng(7);
    for &rows in &[1usize, 2, 4, 8] {
        let xr: Vec<&[f32]> = xs[..rows].iter().map(|v| v.as_slice()).collect();
        let mut ts = vec![];
        for rep in 0..4 {
            let n = 256;
            let t = Instant::now();
            for _ in 0..n {
                let e = (rng.next() % 256) as usize;
                let mut ym: Vec<&mut [u16]> = yb[..rows].iter_mut().map(|v| v.as_mut_slice()).collect();
                kern::expert_rows(&ex[e], &xr, &mut ym, &mut sc);
            }
            if rep > 0 {
                ts.push(t.elapsed().as_secs_f64() / n as f64 * 1e6);
            }
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = ts[ts.len() / 2];
        println!("rows {rows}: {:7.1} us/expert (runs {:?}) = {:5.1} GB/s weights, {:5.1} us/row", med,
            ts.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(), pack::EXPERT_BYTES as f64 / med / 1e3, med / rows as f64);
    }
    Ok(())
}

fn par(dir: &str, nodes: usize, threads: usize, secs: f64, rows: usize) -> Result<()> {
    let ck = std::sync::Arc::new(st::Checkpoint::open(dir.as_ref())?);
    let mut hs = vec![];
    let start = std::sync::Arc::new(std::sync::Barrier::new(nodes * threads));
    for node in 0..nodes {
        let cores = numa::node_cores(node);
        let ck = ck.clone();
        let (ar, ex) = {
            numa::pin(&cores)?;
            load_layer(&ck, node, node, 256)?
        };
        let ex = std::sync::Arc::new((ar, ex));
        for t in 0..threads {
            let (ck, ex, start) = (ck.clone(), ex.clone(), start.clone());
            let core = cores[t % cores.len()];
            let cpu = if t < cores.len() { core } else { numa::node_cpus(node)[t] };
            hs.push(std::thread::spawn(move || -> (usize, f64) {
                numa::pin(&[cpu]).unwrap();
                let mut sc = kern::Scratch::new(8);
                let xs = rows_for(&fe_q4cpu::expert_src(&ck, node, 0).unwrap(), 8, 5 + t as u64);
                let xr: Vec<&[f32]> = xs[..rows].iter().map(|v| v.as_slice()).collect();
                let mut yb = vec![vec![0u16; pack::D]; 8];
                let mut rng = Rng(11 + (node * 64 + t) as u64);
                start.wait();
                let t0 = Instant::now();
                let mut n = 0;
                while t0.elapsed().as_secs_f64() < secs {
                    let e = (rng.next() % 256) as usize;
                    let mut ym: Vec<&mut [u16]> = yb[..rows].iter_mut().map(|v| v.as_mut_slice()).collect();
                    kern::expert_rows(&ex.1[e], &xr, &mut ym, &mut sc);
                    n += 1;
                }
                (n, t0.elapsed().as_secs_f64())
            }));
        }
    }
    let res: Vec<(usize, f64)> = hs.into_iter().map(|h| h.join().unwrap()).collect();
    let n: usize = res.iter().map(|r| r.0).sum();
    let dt = res.iter().map(|r| r.1).fold(0.0, f64::max);
    println!("{nodes} nodes x {threads} threads, rows {rows}: {:.0} experts/s, {:.1} GB/s weights, {:.1} us/expert/thread",
        n as f64 / dt, n as f64 * pack::EXPERT_BYTES as f64 / dt / 1e9, dt * (nodes * threads) as f64 / n as f64 * 1e6);
    Ok(())
}


fn gpu(dir: &str, layer: usize, n: usize) -> Result<()> {
    use fe_cuda::{DevPtr, DeviceBuffer, Stream};
    let _cu = fe_cuda::Context::new(0)?;
    let q = fe_q4f::Q4f::load()?;
    let s = Stream::new()?;
    let ck = st::Checkpoint::open(dir.as_ref())?;
    numa::pin(&numa::node_cores(3))?;
    let mut ar = numa::Arena::new(3, n * pack::EXPERT_BYTES.next_multiple_of(64) + (4 << 20))?;
    let rows = 8usize;
    let items = rows * 8;
    let (mut n_a, mut bad_a, mut n_y, mut bad_y, mut max_ulp) = (0usize, 0usize, 0usize, 0usize, 0i32);
    let mut hist = [0usize; 4];
    let mut sc = kern::Scratch::new(rows);
    for e in 0..n {
        let src = fe_q4cpu::expert_src(&ck, layer, e)?;
        // device rcp values for this expert: round 1 = 6, g_gu, g_dn; round 2 = e4m3(c) * rcp(g)
        let in_gu = src.ins[0].max(src.ins[1]);
        let (g_gu, g_dn) = (1.0 / in_gu, 1.0 / src.ins[2]);
        let r1 = q.rcp_values(&s, &[6.0, g_gu, g_dn])?;
        let xs2: Vec<f32> = [r1[1], r1[2]].iter().flat_map(|&rg| (1..127u8).map(move |c| fe_q4cpu::quant::e4m3_to_f32(c) * rg)).collect();
        let r2 = q.rcp_values(&s, &xs2)?;
        let mut tab = std::collections::HashMap::new();
        for (x, y) in [6.0, g_gu, g_dn].iter().zip(&r1).chain(xs2.iter().zip(&r2)) {
            tab.insert(x.to_bits(), *y);
        }
        let mut miss = 0;
        let dst = ar.take(pack::EXPERT_BYTES)?;
        let ex = fe_q4cpu::make_expert(&src, dst, &mut |x| match tab.get(&x.to_bits()) { Some(&y) => y, None => { miss += 1; 1.0 / x } });
        anyhow::ensure!(miss == 0, "rcp table misses {miss}");
        // GPU: one expert as E = 1, row r's slot 0 uses it, other slots skipped
        let gu_c = DeviceBuffer::from_slice(&[src.g_c, src.u_c].concat())?;
        let gu_s = DeviceBuffer::from_slice(&[src.g_s, src.u_s].concat())?;
        let gs_gu = DeviceBuffer::from_slice(&[src.gs[0], src.gs[1]])?;
        let d_in_gu = DeviceBuffer::from_slice(&[in_gu])?;
        let dn_c = DeviceBuffer::from_slice(src.d_c)?;
        let dn_s = DeviceBuffer::from_slice(src.d_s)?;
        let gs_dn = DeviceBuffer::from_slice(&[src.gs[2]])?;
        let in_dn = DeviceBuffer::from_slice(&[src.ins[2]])?;
        let xs = rows_for(&src, rows, 4321 + e as u64);
        let xflat: Vec<f32> = xs.concat();
        let dx = DeviceBuffer::from_slice(&xflat)?;
        let ids: Vec<i32> = (0..items).map(|i| if i % 8 == 0 { 0 } else { -1 }).collect();
        let order: Vec<u32> = (0..items as u32).collect();
        let (dids, dord) = (DeviceBuffer::from_slice(&ids)?, DeviceBuffer::from_slice(&order)?);
        let da = DeviceBuffer::<f32>::zeroed(items * pack::F)?;
        let dy = DeviceBuffer::<f32>::zeroed(items * pack::D)?;
        unsafe {
            s.launch(&q.gu, (pack::F as u32 / 16, items as u32), 256, 0, (da.ptr(), dx.ptr(), pack::D as u32, dids.ptr(), dord.ptr(),
                gu_c.ptr(), gu_s.ptr(), gs_gu.ptr(), d_in_gu.ptr(), DevPtr::NULL, DevPtr::NULL))?;
            s.launch(&q.dn, (pack::D as u32 / 32, items as u32), 256, 0, (dy.ptr(), da.ptr(), dids.ptr(), dord.ptr(),
                dn_c.ptr(), dn_s.ptr(), gs_dn.ptr(), in_dn.ptr()))?;
        }
        s.sync()?;
        let (ga, gy) = (da.to_vec()?, dy.to_vec()?);
        let xr: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut yb = vec![vec![0u16; pack::D]; rows];
        {
            let mut ym: Vec<&mut [u16]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
            kern::expert_rows(&ex, &xr, &mut ym, &mut sc);
        }
        for r in 0..rows {
            let ca = kern::last_act(&sc, r);
            for j in 0..pack::F {
                n_a += 1;
                if ca[j].to_bits() != ga[r * 8 * pack::F + j].to_bits() {
                    bad_a += 1;
                }
            }
            for c in 0..pack::D {
                n_y += 1;
                let want = fe_q4cpu::quant::to_bf16(gy[r * 8 * pack::D + c]);
                let d = (want as i16 as i32 - yb[r][c] as i16 as i32).abs();
                if d != 0 {
                    bad_y += 1;
                    max_ulp = max_ulp.max(d);
                }
                hist[(d as usize).min(3)] += 1;
            }
        }
    }
    println!("gpu check layer {layer}, {n} experts x {rows} rows on device 0: act f32 {bad_a} of {n_a} differ (exp: MUFU vs exact 2^t); \
        y bf16 {bad_y} of {n_y} differ, max {max_ulp} ulp, |d| histogram 0/1/2/>=3 ulp: {hist:?}");
    Ok(())
}

/// Placement for benches: per layer the CPU_PCT % coldest experts (by HEAT counts if given, else random) go to the
/// CPU, spread over the nodes hottest-first round robin so every layer's CPU work is balanced across nodes.
fn bench_place(pct: usize, heat: Option<&str>) -> Result<fe_q4cpu::pool::Placement> {
    let layers = 40;
    let nodes = numa::nodes();
    let counts: Vec<u64> = match heat {
        Some(f) => {
            let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f)?)?;
            let mut c = vec![0u64; layers * 256];
            for (_, v) in j.as_object().unwrap() {
                for (i, x) in v["counts"].as_array().unwrap().iter().enumerate().take(layers * 256) {
                    c[i] += x.as_u64().unwrap();
                }
            }
            c
        }
        None => {
            let mut r = Rng(42);
            (0..layers * 256).map(|_| r.next() % 1000).collect()
        }
    };
    let mut node = vec![-1i8; layers * 256];
    for l in 0..layers {
        let mut es: Vec<usize> = (0..256).collect();
        es.sort_by_key(|&e| (std::cmp::Reverse(counts[l * 256 + e]), e));
        let ncpu = 256 * pct / 100;
        for (k, &e) in es[256 - ncpu..].iter().enumerate() {
            node[l * 256 + e] = (k % nodes) as i8;
        }
    }
    Ok(fe_q4cpu::pool::Placement { layers, node })
}

fn pool(dir: &str, pct: usize, heat: Option<&str>) -> Result<()> {
    use fe_q4cpu::pool::*;
    let place = bench_place(pct, heat)?;
    let t = Instant::now();
    // the driver thread stays on node 3 cpu 12 (the card's node); no worker there
    numa::pin(&[12])?;
    let m = std::sync::Arc::new(CpuMoe::load(dir.as_ref(), place.clone(), None, 4, &[12])?);
    println!("pool: {} CPU experts loaded in {:.1} s, {} workers", m.n_cpu(), t.elapsed().as_secs_f64(), m.workers.len());
    let mut mb = Mailbox::boxed();
    let mbp = &mut *mb as *mut Mailbox;
    let hs = m.start(mbp);
    let mut rng = Rng(9);
    let mut sc = kern::Scratch::new(ROWS_MAX);
    let ck = st::Checkpoint::open(dir.as_ref())?;
    let sds: Vec<f32> = (0..40).map(|l| fe_q4cpu::expert_src(&ck, l, 0).map(|s| s.ins[0].max(s.ins[1]) * 2688.0 / 4.0).unwrap_or(1.0)).collect();
    for &rows in &[1usize, 4, 8, 16, 32] {
        let mut lat = vec![];
        let mut cpu_items = 0usize;
        let mut bad = 0usize;
        for it in 0..120 {
            let layer = it % 40;
            let mbr = unsafe { &mut *mbp };
            // x rows at the scale of this layer's expert 0
            let sd = sds[layer];
            for r in 0..rows {
                for i in 0..pack::D {
                    mbr.x[r][i] = rng.normal() * sd;
                }
            }
            let mut n = 0;
            for r in 0..rows {
                let mut picked = [false; 256];
                for s in 0..8 {
                    let mut e = (rng.next() % 256) as usize;
                    while picked[e] {
                        e = (rng.next() % 256) as usize;
                    }
                    picked[e] = true;
                    if place.node[layer * 256 + e] >= 0 {
                        mbr.items[n] = Item { row: r as u16, expert: e as u16, dest: (r * 8 + s) as u32 };
                        n += 1;
                    }
                }
            }
            mbr.layer = layer as u32;
            mbr.n_rows = rows as u32;
            mbr.n_items = n as u32;
            cpu_items += n;
            let s = mbr.seq.load(std::sync::atomic::Ordering::Relaxed) + 1;
            let t0 = Instant::now();
            mbr.seq.store(s, std::sync::atomic::Ordering::Release);
            while mbr.done.load(std::sync::atomic::Ordering::Acquire) != s {
                std::hint::spin_loop();
            }
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            if it >= 40 {
                lat.push(dt);
            }
            // check a few items against one thread
            if it % 20 == 0 && n > 0 {
                let k = it % n;
                let item = mbr.items[k];
                let e = m.expert(layer, item.expert as usize).unwrap();
                let mut y = vec![0u16; pack::D];
                {
                    let mut ym = [y.as_mut_slice()];
                    kern::expert_rows(e, &[&mbr.x[item.row as usize][..]], &mut ym, &mut sc);
                }
                if y[..] != mbr.y[item.dest as usize][..] {
                    bad += 1;
                }
            }
        }
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p = |q: f64| lat[((lat.len() - 1) as f64 * q) as usize];
        println!("pool rows {rows:2}: {:.1} CPU items/layer, latency us p10 {:.0} p50 {:.0} p90 {:.0} max {:.0}; check mismatches {bad}",
            cpu_items as f64 / 120.0, p(0.1), p(0.5), p(0.9), p(1.0));
    }
    m.stop();
    for h in hs {
        h.join().unwrap();
    }
    Ok(())
}

struct SpinBarrier {
    n: usize,
    count: std::sync::atomic::AtomicUsize,
    epoch: std::sync::atomic::AtomicUsize,
}
impl SpinBarrier {
    fn wait(&self) {
        use std::sync::atomic::Ordering::*;
        let g = self.epoch.load(Acquire);
        if self.count.fetch_add(1, AcqRel) + 1 == self.n {
            self.count.store(0, Relaxed);
            self.epoch.store(g + 1, Release);
        } else {
            while self.epoch.load(Acquire) == g {
                std::hint::spin_loop();
            }
        }
    }
}

fn team(dir: &str, layer: usize, node: usize, t: usize) -> Result<()> {
    let ck = std::sync::Arc::new(st::Checkpoint::open(dir.as_ref())?);
    let cpus = numa::node_cpus(node);
    numa::pin(&cpus)?;
    let (ar, ex) = load_layer(&ck, layer, node, 256)?;
    let ex = std::sync::Arc::new((ar, ex));
    for &rows in &[1usize, 2, 4, 8] {
        let bar = std::sync::Arc::new(SpinBarrier { n: t, count: 0.into(), epoch: 0.into() });
        let a = std::sync::Arc::new(std::sync::Mutex::new(vec![0f32; 8 * pack::F]));
        let ap = a.lock().unwrap().as_mut_ptr() as usize;
        let iters = 400;
        let mut hs = vec![];
        for k in 0..t {
            let (ck, ex, bar, cpu) = (ck.clone(), ex.clone(), bar.clone(), cpus[k]);
            hs.push(std::thread::spawn(move || -> f64 {
                numa::pin(&[cpu]).unwrap();
                let mut sc = kern::Scratch::new(8);
                let xs = rows_for(&fe_q4cpu::expert_src(&ck, layer, 0).unwrap(), 8, 77);
                let xr: Vec<&[f32]> = xs[..rows].iter().map(|v| v.as_slice()).collect();
                let mut yb = vec![vec![0u16; pack::D]; 8];
                let yp: Vec<*mut u16> = yb.iter_mut().map(|v| v.as_mut_ptr()).collect();
                let ap = ap as *mut f32;
                let (j0, j1) = (pack::F * k / t, pack::F * (k + 1) / t);
                let (c0, c1) = (pack::D * k / t, pack::D * (k + 1) / t);
                let mut rng = Rng(3);
                let mut t0 = Instant::now();
                for it in 0..iters {
                    if it == 50 {
                        bar.wait();
                        t0 = Instant::now();
                    }
                    let e = &ex.1[(rng.next() % 256) as usize];
                    kern::quant_gu(e, &xr, &mut sc);
                    unsafe { kern::gu_range(e, rows, &sc, j0, j1, ap) };
                    bar.wait();
                    let av = unsafe { std::slice::from_raw_parts(ap, rows * pack::F) };
                    kern::quant_dn(e, av, rows, &mut sc);
                    unsafe { kern::dn_range(e, rows, &sc, c0, c1, &yp[..rows]) };
                    bar.wait();
                }
                t0.elapsed().as_secs_f64() / (iters - 50) as f64 * 1e6
            }));
        }
        let us: Vec<f64> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        let _ = a;
        println!("team node {node} T {t} rows {rows}: {:7.1} us/expert ({:.1} GB/s)", us[0], pack::EXPERT_BYTES as f64 / us[0] / 1e3);
    }
    Ok(())
}

/// H2D from node-local pinned (cuMemHostRegister'ed in place) arenas to CUDA device 0: per node, chunk sizes of one
/// expert, 32 experts and 256 MiB, best and worst of REPS; then a layer-like pattern (one expert at a time, nodes
/// in turn). Prints the registration time per GiB.
fn h2d(gib: usize, reps: usize) -> Result<()> {
    use fe_cuda::{DeviceBuffer, Event, Stream};
    let _cu = fe_cuda::Context::new(0)?;
    let s = Stream::new()?;
    let nodes = numa::nodes();
    let len = gib << 30;
    let mut ars = vec![];
    for n in 0..nodes {
        numa::pin(&numa::node_cpus(n))?;
        let ar = numa::Arena::new(n, len)?;
        unsafe { std::ptr::write_bytes(ar.ptr, (n as u8) ^ 0x5a, len) };
        let t = Instant::now();
        let r = unsafe { fe_cuda::ffi::cuMemHostRegister_v2(ar.ptr as *mut std::ffi::c_void, len, 0x01) };
        anyhow::ensure!(r == 0, "cuMemHostRegister node {n}: {r}");
        let reg = t.elapsed().as_secs_f64();
        println!("node {n}: {gib} GiB registered in {:.3} s ({:.3} s/GiB), page node {}", reg, reg / gib as f64, numa::node_of(ar.ptr));
        ars.push(ar);
    }
    let gpu_node: usize = std::env::var("H2D_PIN_NODE").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    numa::pin(&numa::node_cpus(gpu_node))?;
    let chunk_max = 256usize << 20;
    let dst: DeviceBuffer<u8> = DeviceBuffer::alloc(chunk_max)?;
    let (e0, e1) = (Event::new()?, Event::new()?);
    let mut run = |src: &[(*const u8, usize)]| -> Result<f64> {
        s.record(&e0)?;
        let mut tot = 0usize;
        for &(p, n) in src {
            unsafe {
                let r = fe_cuda::ffi::cuMemcpyHtoDAsync_v2(dst.ptr().0, p as *const std::ffi::c_void, n, s.raw());
                anyhow::ensure!(r == 0, "copy: {r}");
            }
            tot += n;
        }
        s.record(&e1)?;
        e1.sync()?;
        Ok(tot as f64 / (e1.elapsed_since(&e0)? as f64 * 1e-3) / 1e9)
    };
    let sizes = [("1 expert", pack::EXPERT_BYTES), ("32 experts", 32 * pack::EXPERT_BYTES), ("256 MiB", chunk_max)];
    for (n, ar) in ars.iter().enumerate() {
        let mut line = format!("node {n} -> card:");
        for (name, sz) in sizes {
            let list: Vec<(*const u8, usize)> = (0..len / sz).map(|i| (unsafe { ar.ptr.add(i * sz) } as *const u8, sz)).collect();
            run(&list)?;
            let v: Vec<f64> = (0..reps).map(|_| run(&list)).collect::<Result<_>>()?;
            let (lo, hi) = v.iter().fold((f64::MAX, 0f64), |(a, b), &x| (a.min(x), b.max(x)));
            line += &format!("  {name} {hi:.2} GB/s (low {lo:.2})");
        }
        println!("{line}");
    }
    // layer-like: experts one at a time from nodes in turn
    let per = len / pack::EXPERT_BYTES;
    let list: Vec<(*const u8, usize)> = (0..per).flat_map(|i| ars.iter().map(move |ar| (unsafe { ar.ptr.add(i * pack::EXPERT_BYTES) } as *const u8, pack::EXPERT_BYTES))).collect();
    run(&list)?;
    let v: Vec<f64> = (0..reps).map(|_| run(&list)).collect::<Result<_>>()?;
    let (lo, hi) = v.iter().fold((f64::MAX, 0f64), |(a, b), &x| (a.min(x), b.max(x)));
    println!("all {nodes} nodes in turn, 1 expert each: {hi:.2} GB/s (low {lo:.2}), {:.2} GB", list.len() as f64 * pack::EXPERT_BYTES as f64 / 1e9);
    for ar in &ars {
        unsafe { fe_cuda::ffi::cuMemHostUnregister(ar.ptr as *mut std::ffi::c_void) };
    }
    Ok(())
}

/// The card-format reference (pack::card_expert) against the checkpoint: codes byte-equal, scales equal after
/// fe-q4's tile_scales, for N experts of LAYER.
fn unpack(dir: &str, layer: usize, n: usize) -> Result<()> {
    let ck = st::Checkpoint::open(dir.as_ref())?;
    let mut buf = vec![0u8; pack::EXPERT_BYTES];
    let tile = |src: &[u8], rows: usize, kb: usize| {
        let mut o = vec![0u8; rows * kb];
        for r in 0..rows {
            for b in 0..kb {
                o[pack::tiled(r, b, kb)] = src[r * kb + b];
            }
        }
        o
    };
    let mut bad = 0;
    for e in 0..n {
        let src = fe_q4cpu::expert_src(&ck, layer, e)?;
        pack::pack_expert(src.g_c, src.g_s, src.u_c, src.u_s, src.d_c, src.d_s, &mut buf);
        let x = pack::card_expert(&buf);
        let gu_c: Vec<u8> = src.g_c.iter().chain(src.u_c).copied().collect();
        let gu_s: Vec<u8> = src.g_s.iter().chain(src.u_s).copied().collect();
        let ok = x.gu_c == gu_c && x.gu_s == gu_s && x.dn_s == src.d_s && x.gu_st == tile(&gu_s, 2 * pack::F, pack::GU_NB) && x.dn_c == src.d_c
            && x.dn_st == tile(src.d_s, pack::D, pack::DN_NB);
        bad += !ok as usize;
    }
    println!("unpack layer {layer}: {n} experts, {bad} differ from the checkpoint (codes + tiled scales)");
    anyhow::ensure!(bad == 0);
    Ok(())
}

/// A prompt piece of ROWS rows through the pool two ways, every layer: the 64-row mailbox batches host_run uses
/// today, and one whole-piece Job (CpuMoe::run). Routing: top-8 by heat-weighted random picks (or uniform).
/// Prints ms per layer for both and checks every y row is bit-equal between the two.
fn piece(dir: &str, place_path: &str, rows: usize, layers: usize) -> Result<()> {
    use fe_q4cpu::pool::*;
    let place = Placement::load(place_path.as_ref())?;
    numa::pin(&[12])?;
    let t = Instant::now();
    let m = std::sync::Arc::new(CpuMoe::load(dir.as_ref(), place.clone(), None, 4, &[12])?);
    println!("piece: {} CPU experts in {:.1} s, {} workers, {rows} rows", m.n_cpu(), t.elapsed().as_secs_f64(), m.workers.len());
    let mut mb = Mailbox::boxed();
    let mbp = &mut *mb as *mut Mailbox;
    let hs = m.start(mbp);
    let ck = st::Checkpoint::open(dir.as_ref())?;
    let mut rng = Rng(17);
    let (mut t_mb, mut t_job, mut bad, mut tot_items) = (0f64, 0f64, 0usize, 0usize);
    for layer in 0..layers {
        let sd = fe_q4cpu::expert_src(&ck, layer, 0).map(|s| s.ins[0].max(s.ins[1]) * 2688.0 / 4.0)?;
        let x: Vec<f32> = (0..rows * pack::D).map(|_| rng.normal() * sd).collect();
        // routing: 8 distinct experts a row; CPU ones become items (dest = compact index, row-major like host_run)
        let mut items = vec![];
        for r in 0..rows {
            let mut picked = [false; 256];
            for _ in 0..8 {
                let mut e = (rng.next() % 256) as usize;
                while picked[e] {
                    e = (rng.next() % 256) as usize;
                }
                picked[e] = true;
                if place.node[layer * 256 + e] >= 0 {
                    items.push(Item { row: r as u16, expert: e as u16, dest: items.len() as u32 });
                }
            }
        }
        tot_items += items.len();
        // a: mailbox batches of 64 rows (host_run)
        let mut y_mb = vec![0u16; items.len() * pack::D];
        let t0 = Instant::now();
        let mut k = 0;
        for r0 in (0..rows).step_by(ROWS_MAX) {
            let n = (rows - r0).min(ROWS_MAX);
            let mbr = unsafe { &mut *mbp };
            let k0 = k;
            let mut j = 0;
            while k < items.len() && (items[k].row as usize) < r0 + n {
                mbr.items[j] = Item { row: items[k].row - r0 as u16, expert: items[k].expert, dest: j as u32 };
                j += 1;
                k += 1;
            }
            if j == 0 {
                continue;
            }
            for r in 0..n {
                mbr.x[r].copy_from_slice(&x[(r0 + r) * pack::D..(r0 + r + 1) * pack::D]);
            }
            mbr.layer = layer as u32;
            mbr.n_rows = n as u32;
            mbr.n_items = j as u32;
            let s = mbr.seq.load(std::sync::atomic::Ordering::Relaxed) + 1;
            mbr.seq.store(s, std::sync::atomic::Ordering::Release);
            while mbr.done.load(std::sync::atomic::Ordering::Acquire) != s {
                std::hint::spin_loop();
            }
            for q in 0..j {
                y_mb[(k0 + q) * pack::D..(k0 + q + 1) * pack::D].copy_from_slice(&mbr.y[q]);
            }
        }
        let d_mb = t0.elapsed().as_secs_f64();
        // b: one job
        let mut y_job = vec![0u16; items.len() * pack::D];
        let t1 = Instant::now();
        m.run(Job { layer, x: x.as_ptr(), n_rows: rows, items: items.as_ptr(), n_items: items.len(), y: y_job.as_mut_ptr() });
        let d_job = t1.elapsed().as_secs_f64();
        if layer > 0 {
            t_mb += d_mb;
            t_job += d_job;
        }
        bad += (0..items.len()).filter(|&i| y_mb[i * pack::D..(i + 1) * pack::D] != y_job[i * pack::D..(i + 1) * pack::D]).count();
        if layer < 3 || layer + 1 == layers {
            println!("layer {layer:2}: {} CPU items, mailbox {:.1} ms, job {:.1} ms", items.len(), d_mb * 1e3, d_job * 1e3);
        }
    }
    let nl = (layers - 1).max(1) as f64;
    println!("piece {rows} rows, layers 1..{layers}: {:.0} CPU items/layer; mailbox {:.1} ms/layer, job {:.1} ms/layer ({:.2}x); y rows differing {bad}",
        tot_items as f64 / layers as f64, t_mb / nl * 1e3, t_job / nl * 1e3, t_mb / t_job.max(1e-9));
    m.stop();
    for h in hs {
        h.join().unwrap();
    }
    anyhow::ensure!(bad == 0, "job path differs from the mailbox path");
    Ok(())
}

/// Job cost samples for the split model: for each ROWS in the list and each layer, uniform top-8 routing, one
/// CpuMoe::run of the CPU items (after one warm-up); prints "fit rows R layer L experts E items I ms T" lines.
fn jobfit(dir: &str, place_path: &str, rows_list: &str, layers: usize) -> Result<()> {
    use fe_q4cpu::pool::*;
    let place = Placement::load(place_path.as_ref())?;
    // JF_MAIN_CPU: the submitting thread's cpu [12]; JF_SKIP: cpus kept free of workers [12] (empty = none)
    let main_cpu: usize = std::env::var("JF_MAIN_CPU").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let skip: Vec<usize> = std::env::var("JF_SKIP").unwrap_or_else(|_| "12".into()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
    numa::pin(&[main_cpu])?;
    let m = std::sync::Arc::new(CpuMoe::load(dir.as_ref(), place.clone(), None, 4, &skip)?);
    println!("jobfit: {} workers (skip {skip:?}), submitting thread on cpu {main_cpu}", m.workers.len());
    let mut mb = Mailbox::boxed();
    let hs = m.start(&mut *mb as *mut Mailbox);
    let ck = st::Checkpoint::open(dir.as_ref())?;
    let dma_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let dma = match std::env::var("JF_DMA") {
        Ok(spec) if !spec.is_empty() => Some(dma_loop(spec, dma_stop.clone())?),
        _ => None,
    };
    let mut rng = Rng(23);
    let heat: Option<Vec<f64>> = match std::env::var("JF_HEAT") {
        Ok(p) => {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p)?)?;
            let mut h = vec![0f64; 40 * 256];
            for (_, c) in v.as_object().unwrap() {
                for (i, x) in c["counts"].as_array().unwrap().iter().enumerate() {
                    h[i] += x.as_f64().unwrap();
                }
            }
            Some(h)
        }
        Err(_) => None,
    };
    let tail: Option<Vec<Vec<usize>>> = match std::env::var("JF_ORDER") {
        Ok(p) => {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p)?)?;
            let cut: usize = std::env::var("JF_CUT").ok().and_then(|c| c.parse().ok()).unwrap_or(0);
            Some(v["layers"].as_array().unwrap().iter().map(|l| l.as_array().unwrap().iter().skip(cut * 32)
                .map(|x| x.as_u64().unwrap() as usize).collect()).collect())
        }
        Err(_) => None,
    };
    for rs in rows_list.split(',') {
        let rows: usize = rs.parse()?;
        for layer in 0..layers {
            let sd = fe_q4cpu::expert_src(&ck, layer, 0).map(|s| s.ins[0].max(s.ins[1]) * 2688.0 / 4.0)?;
            let x: Vec<f32> = (0..rows * pack::D).map(|_| rng.normal() * sd).collect();
            let mut items = vec![];
            let mut seen = [false; 256];
            // JF_HEAT: routing drawn from the heat counts (all categories summed); JF_ORDER + JF_CUT: only the tail
            // order[layer][cut * 32 ..] stays on the CPU (the staged split's pool share)
            let wsum: Vec<f64> = {
                let w: Vec<f64> = (0..256).map(|e| heat.as_ref().map_or(1.0, |h| h[layer * 256 + e] + 0.5)).collect();
                w.iter().scan(0.0, |a, &x| { *a += x; Some(*a) }).collect()
            };
            let keep = |e: usize| tail.as_ref().is_none_or(|t| t[layer].contains(&e));
            for r in 0..rows {
                let mut picked = [false; 256];
                for _ in 0..8 {
                    let pick = |rng: &mut Rng| {
                        let u = (rng.next() % 1_000_000_007) as f64 / 1_000_000_007.0 * wsum[255];
                        wsum.partition_point(|&c| c <= u).min(255)
                    };
                    let mut e = pick(&mut rng);
                    while picked[e] {
                        e = pick(&mut rng);
                    }
                    picked[e] = true;
                    if place.node[layer * 256 + e] >= 0 && keep(e) {
                        seen[e] = true;
                        items.push(Item { row: r as u16, expert: e as u16, dest: items.len() as u32 });
                    }
                }
            }
            let mut y = vec![0u16; items.len().max(1) * pack::D];
            let job = Job { layer, x: x.as_ptr(), n_rows: rows, items: items.as_ptr(), n_items: items.len(), y: y.as_mut_ptr() };
            // JF_COLD=1: time the job's first run (this layer's experts not in cache, as in the engine), else warm-up + 5
            if std::env::var("JF_COLD").is_ok_and(|v| v == "1") {
                let t = Instant::now();
                m.run(job);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                println!("fit rows {rows} layer {layer} experts {} items {} ms {ms:.3} min {ms:.3} max {ms:.3}", seen.iter().filter(|&&b| b).count(),
                    items.len());
                continue;
            }
            m.run(job);
            let mut ts: Vec<f64> = (0..5).map(|_| {
                let t = Instant::now();
                m.run(job);
                t.elapsed().as_secs_f64() * 1e3
            }).collect();
            ts.sort_by(f64::total_cmp);
            println!("fit rows {rows} layer {layer} experts {} items {} ms {:.3} min {:.3} max {:.3}", seen.iter().filter(|&&b| b).count(),
                items.len(), ts[2], ts[0], ts[4]);
        }
    }
    dma_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = dma {
        let (gb, s) = h.join().unwrap()?;
        println!("dma {gb:.2} GB in {s:.2} s = {:.2} GB/s", gb / s);
    }
    m.stop();
    for h in hs {
        h.join().unwrap();
    }
    Ok(())
}

/// JF_DMA=node:N | il: a host-to-card copy loop on card 0 beside the pool, from a 2 GiB pinned buffer bound to node N
/// or interleaved over all nodes, 64 MiB copies throttled to JF_DMA_GBS GB/s [15; 0 = unthrottled], on its own thread
/// (pinned to JF_DMA_CPU [44], the sibling of the submitting cpu 12) until `stop`. Returns (GB copied, seconds).
fn dma_loop(spec: String, stop: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Result<std::thread::JoinHandle<Result<(f64, f64)>>> {
    let gbs: f64 = std::env::var("JF_DMA_GBS").ok().and_then(|v| v.parse().ok()).unwrap_or(15.0);
    let cpu: usize = std::env::var("JF_DMA_CPU").ok().and_then(|v| v.parse().ok()).unwrap_or(44);
    let (tx, rx) = std::sync::mpsc::channel::<std::result::Result<(), String>>();
    let h = std::thread::spawn(move || -> Result<(f64, f64)> {
        let r = (|| -> Result<(f64, f64)> {
            numa::pin(&[cpu])?;
            let _cu = fe_cuda::Context::new(0)?;
            let s = fe_cuda::Stream::new()?;
            let len = 2usize << 30;
            let ar = match spec.strip_prefix("node:") {
                Some(n) => numa::Arena::new(n.parse()?, len)?,
                None => {
                    anyhow::ensure!(spec == "il", "JF_DMA={spec}: node:N or il");
                    numa::Arena::interleave(len)?
                }
            };
            unsafe { std::ptr::write_bytes(ar.ptr, 0x5a, len) };
            let r = unsafe { fe_cuda::ffi::cuMemHostRegister_v2(ar.ptr as *mut std::ffi::c_void, len, 0x01) };
            anyhow::ensure!(r == 0, "cuMemHostRegister: {r}");
            let chunk = 64usize << 20;
            let dst: fe_cuda::DeviceBuffer<u8> = fe_cuda::DeviceBuffer::alloc(chunk)?;
            let ev = fe_cuda::Event::new()?;
            println!("dma: {spec} buffer (first page on node {}), {gbs} GB/s target, thread on cpu {cpu}", numa::node_of(ar.ptr));
            tx.send(Ok(())).ok();
            let t0 = Instant::now();
            let (mut bytes, mut off) = (0usize, 0usize);
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let r = unsafe { fe_cuda::ffi::cuMemcpyHtoDAsync_v2(dst.ptr().0, ar.ptr.add(off) as *const std::ffi::c_void, chunk, s.raw()) };
                anyhow::ensure!(r == 0, "copy: {r}");
                s.record(&ev)?;
                ev.sync()?;
                bytes += chunk;
                off = (off + chunk) % len;
                if gbs > 0.0 {
                    let ahead = bytes as f64 / (gbs * 1e9) - t0.elapsed().as_secs_f64();
                    if ahead > 0.0 {
                        std::thread::sleep(std::time::Duration::from_secs_f64(ahead));
                    }
                }
            }
            let el = t0.elapsed().as_secs_f64();
            unsafe { fe_cuda::ffi::cuMemHostUnregister(ar.ptr as *mut std::ffi::c_void) };
            Ok((bytes as f64 / 1e9, el))
        })();
        if let Err(e) = &r {
            tx.send(Err(format!("{e:#}"))).ok();
        }
        r
    });
    rx.recv()?.map_err(|e| anyhow::anyhow!("dma setup: {e}"))?;
    Ok(h)
}

/// Decode hand-off on card 0: a 1-row call with N CPU items (random CPU experts of a layer) is started by the card's
/// stream (cuStreamWriteValue32 of seq into the pinned, mapped mailbox) and waited for (cuStreamWaitValue32 on done),
/// timed with events, as the engine's decode does; then the same calls started and waited for by the host (spin), the
/// CPU side alone. N = 0 is the bare hand-off. Prints median / p90 in us.
fn handoff(dir: &str, place_path: &str, iters: usize) -> Result<()> {
    use fe_cuda::{Event, HostBuffer, Stream};
    use fe_q4cpu::pool::*;
    let _cu = fe_cuda::Context::new(0)?;
    let place = Placement::load(place_path.as_ref())?;
    numa::pin(&[12])?;
    let m = std::sync::Arc::new(CpuMoe::load(dir.as_ref(), place.clone(), None, 4, &[12])?);
    let mut hb = HostBuffer::<u8>::alloc(std::mem::size_of::<Mailbox>())?;
    hb.as_mut_slice().fill(0);
    let mbp = hb.as_mut_ptr() as *mut Mailbox;
    let hs = m.start(mbp);
    let mb = unsafe { &mut *mbp };
    let st = Stream::new()?;
    let seq_p = hb.dev().byte_add(std::mem::offset_of!(Mailbox, seq));
    let done_p = hb.dev().byte_add(std::mem::offset_of!(Mailbox, done));
    let ck = st::Checkpoint::open(dir.as_ref())?;
    let layers = place.layers;
    let cpu_e: Vec<Vec<usize>> = (0..layers).map(|l| (0..256).filter(|&e| place.node[l * 256 + e] >= 0).collect()).collect();
    let sds: Vec<f32> = (0..layers).map(|l| fe_q4cpu::expert_src(&ck, l, cpu_e[l][0]).map(|s| s.ins[0].max(s.ins[1]) * 2688.0 / 4.0))
        .collect::<Result<_>>()?;
    let mut rng = Rng(29);
    let mut seq = 0u32;
    let q = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[v.len() * 9 / 10])
    };
    for n in [0usize, 1, 2, 3, 4, 5, 6] {
        let (mut card, mut host) = (vec![], vec![]);
        for pass in 0..2 {
            for it in 0..iters + 20 {
                let l = it % layers;
                let mut es: Vec<usize> = vec![];
                while es.len() < n {
                    let e = cpu_e[l][(rng.next() % cpu_e[l].len() as u64) as usize];
                    if !es.contains(&e) {
                        es.push(e);
                    }
                }
                mb.layer = l as u32;
                mb.n_rows = 1;
                mb.n_items = n as u32;
                for (j, &e) in es.iter().enumerate() {
                    mb.items[j] = Item { row: 0, expert: e as u16, dest: j as u32 };
                }
                for v in mb.x[0].iter_mut() {
                    *v = rng.normal() * sds[l];
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                seq = seq.wrapping_add(1).max(1);
                if pass == 0 {
                    let (e0, e1) = (Event::new()?, Event::new()?);
                    st.record(&e0)?;
                    st.write_value32(seq_p, seq)?;
                    st.wait_value32(done_p, seq, true)?;
                    st.record(&e1)?;
                    st.sync()?;
                    if it >= 20 {
                        card.push(e1.elapsed_since(&e0)? as f64 * 1e3);
                    }
                } else {
                    let t = Instant::now();
                    mb.seq.store(seq, std::sync::atomic::Ordering::Release);
                    while mb.done.load(std::sync::atomic::Ordering::Acquire) != seq {
                        std::hint::spin_loop();
                    }
                    if it >= 20 {
                        host.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
            }
        }
        let ((c50, c90), (h50, h90)) = (q(&mut card), q(&mut host));
        println!("handoff items {n}: card-driven median {c50:.1} us p90 {c90:.1}; host-driven median {h50:.1} us p90 {h90:.1}; card extra {:.1} us",
            c50 - h50);
    }
    m.stop();
    for h in hs {
        h.join().unwrap();
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("check") => check(&a[2], a[3].parse()?, a.get(4).map_or(Ok(16), |v| v.parse())?),
        Some("one") => one(&a[2], a[3].parse()?, a[4].parse()?),
        Some("gpu") => gpu(&a[2], a[3].parse()?, a.get(4).map_or(Ok(16), |v| v.parse())?),
        Some("pool") => pool(&a[2], a[3].parse()?, a.get(4).map(|s| s.as_str())),
        Some("unpack") => unpack(&a[2], a[3].parse()?, a.get(4).map_or(Ok(256), |v| v.parse())?),
        Some("piece") => piece(&a[2], &a[3], a[4].parse()?, a.get(5).map_or(Ok(40), |v| v.parse())?),
        Some("jobfit") => jobfit(&a[2], &a[3], &a[4], a.get(5).map_or(Ok(40), |v| v.parse())?),
        Some("handoff") => handoff(&a[2], &a[3], a.get(4).map_or(Ok(400), |v| v.parse())?),
        Some("h2d") => h2d(a.get(2).map_or(Ok(1), |v| v.parse())?, a.get(3).map_or(Ok(5), |v| v.parse())?),
        Some("team") => team(&a[2], a[3].parse()?, a[4].parse()?, a[5].parse()?),
        Some("par") => par(&a[2], a[3].parse()?, a[4].parse()?, a[5].parse()?, a.get(6).map_or(Ok(1), |v| v.parse())?),
        _ => bail!("usage: q4cpu-bench check|one|par ..."),
    }
}
