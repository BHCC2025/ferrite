//! Timing of the t-format CPU experts (measurement tool).
//!
//!   tq-bench latency    per-layer latency of the executor, whole against striped placement, on real layers
//!   tq-bench throughput every core runs whole experts on its node's pool (the mode of the format bench)
//!   tq-bench wake       cost of waking the pool and of one wait of all threads inside a job
use anyhow::{Context, Result, bail};
use fe_tq::exec::{Exec, Pick, Placement, Src, Store, Trace, now_ns, out_rows};
use fe_tq::kern::{Act, Serial};
use fe_tq::mem::anon_huge_bytes;
use fe_tq::model::{Entry, read_layer, read_pack};
use fe_tq::pool::{Pool, Topo, pin};
use fe_tq::{Fmt, HID, RMAX, spec};
use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    fn gauss(&mut self) -> f32 {
        let (u1, u2) = (self.unit() + 1e-12, self.unit());
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

struct Args(HashMap<String, String>);
impl Args {
    fn parse() -> Result<(String, Args)> {
        let mut it = std::env::args().skip(1);
        let cmd = it.next().context("usage: tq-bench latency|throughput|wake [--key value ...]")?;
        let mut m = HashMap::new();
        while let Some(k) = it.next() {
            let k = k.strip_prefix("--").with_context(|| format!("option {k}?"))?.to_string();
            m.insert(k, it.next().context("option without a value")?);
        }
        Ok((cmd, Args(m)))
    }
    fn get(&self, k: &str, d: &str) -> String {
        self.0.get(k).cloned().unwrap_or_else(|| d.to_string())
    }
    fn num(&self, k: &str, d: u64) -> u64 {
        self.0.get(k).map(|v| v.parse().expect("number")).unwrap_or(d)
    }
    fn list(&self, k: &str, d: &str) -> Vec<String> {
        self.get(k, d).split(',').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect()
    }
}

fn drop_caches() {
    let ok = std::process::Command::new("sudo").args(["-n", "sysctl", "-q", "vm.drop_caches=3"]).status().map(|s| s.success()).unwrap_or(false);
    println!("drop_caches: {}", if ok { "done" } else { "FAILED (timings may include page-cache pressure)" });
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn spin_for(us: u64) {
    if us > 0 {
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(us) {
            std::hint::spin_loop();
        }
    }
}

fn hash(out: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for v in out {
        h = (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
    }
    h
}

/// 8 distinct experts of a layer drawn with probability proportional to their pick rate.
fn draw8(layer: &[Entry], rng: &mut Rng, uniform: bool) -> Vec<usize> {
    let mut keys: Vec<(f64, usize)> = layer.iter().enumerate().map(|(i, e)| (-(rng.unit() + 1e-300).ln() / if uniform { 1.0 } else { e.picks.max(1e-9) }, i)).collect();
    keys.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    keys[..8].iter().map(|k| k.1).collect()
}

struct Call {
    r: usize,
    picks: Vec<Pick>,
    bytes: usize,
}

struct Scenario {
    name: String,
    r: usize,
    calls: Vec<Call>,
}

fn latency(a: &Args) -> Result<()> {
    let model = PathBuf::from(a.get("model", "model"));
    let layers: Vec<u32> = a.list("layers", "20,40,60").iter().map(|s| s.parse().unwrap()).collect();
    let rows: Vec<usize> = a.list("rows", "1,6").iter().map(|s| s.parse().unwrap()).collect();
    let (ncalls, nsweep) = (a.num("calls", 600) as usize, a.num("sweep", 200) as usize);
    let (gap, spin_us) = (a.num("gap-us", 0), a.num("spin-us", 20000));
    let huge = a.num("huge", 1) != 0;
    let uniform = a.num("uniform", 0) != 0;
    let modes = a.list("modes", "whole,striped");
    pin(a.num("main-cpu", 63) as usize);
    let topo = Topo::detect();
    println!("topology: {} nodes x {} cores; idle threads spin {spin_us} us; gap between calls {gap} us; huge pages {huge}; picks {}", topo.nodes(), topo.tpn(), if uniform { "uniform" } else { "by pick rate" });

    // the RAM experts of the layers
    let mut files = Vec::new();
    let mut srcs = Vec::new();
    let mut index: Vec<Vec<Entry>> = Vec::new();
    let mut store_ix: Vec<Vec<Option<u32>>> = Vec::new();
    for (li, l) in layers.iter().enumerate() {
        let ents = read_layer(&model.join(format!("experts/L{l:02}.json")))?;
        files.push(File::open(model.join(format!("experts/L{l:02}.bin")))?);
        let mut ix = Vec::new();
        for e in &ents {
            if e.ram {
                ix.push(Some(srcs.len() as u32));
                srcs.push(Src { file: li, offset: e.offset, src: e.fmt, fmt: e.fmt, node: (e.node.max(0) as usize) % topo.nodes() });
            } else {
                ix.push(None);
            }
        }
        let ram: Vec<&Entry> = ents.iter().filter(|e| e.ram).collect();
        println!("layer {l}: {} RAM experts, {:.2} GB, RAM picks per token {:.2}", ram.len(), ram.iter().map(|e| e.fmt.expert_bytes()).sum::<usize>() as f64 / 1e9, ram.iter().map(|e| e.picks).sum::<f64>());
        index.push(ents);
        store_ix.push(ix);
    }
    let bytes_of = |picks: &[Pick]| picks.iter().map(|p| srcs[p.expert as usize].fmt.expert_bytes()).sum::<usize>();

    // scenarios, the same calls for both placements
    let mut rng = Rng(a.num("seed", 20261126));
    let mut scen: Vec<Scenario> = Vec::new();
    for &r in &rows {
        let all = ((1u16 << r) - 1) as u8;
        let mut calls = Vec::new();
        for c in 0..ncalls {
            let li = c % layers.len();
            let picks: Vec<Pick> = draw8(&index[li], &mut rng, uniform).into_iter().filter_map(|i| store_ix[li][i]).map(|e| Pick { expert: e, rows: all }).collect();
            if !picks.is_empty() {
                calls.push(Call { r, bytes: bytes_of(&picks), picks });
            }
        }
        scen.push(Scenario { name: format!("R={r} routed (8 picks, RAM ones)"), r, calls });
        for k in [1usize, 2, 4, 6, 8] {
            let mut calls = Vec::new();
            for c in 0..nsweep {
                let li = c % layers.len();
                let ram: Vec<Entry> = index[li].iter().filter(|e| e.ram).cloned().collect();
                let ids: Vec<u32> = store_ix[li].iter().flatten().copied().collect();
                let mut keys: Vec<(f64, usize)> = ram.iter().enumerate().map(|(i, e)| (-(rng.unit() + 1e-300).ln() / e.picks.max(1e-9), i)).collect();
                keys.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let picks: Vec<Pick> = keys[..k].iter().map(|x| Pick { expert: ids[x.1], rows: all }).collect();
                calls.push(Call { r, bytes: bytes_of(&picks), picks });
            }
            scen.push(Scenario { name: format!("R={r} exactly {k} experts"), r, calls });
        }
        if r > 1 {
            // every row routes on its own: the union of the rows' picks, each expert on the rows that picked it
            let mut calls = Vec::new();
            for c in 0..nsweep {
                let li = c % layers.len();
                let mut picks: Vec<Pick> = Vec::new();
                for row in 0..r {
                    for e in draw8(&index[li], &mut rng, uniform).into_iter().filter_map(|i| store_ix[li][i]) {
                        match picks.iter_mut().find(|p| p.expert == e) {
                            Some(p) => p.rows |= 1 << row,
                            None => picks.push(Pick { expert: e, rows: 1 << row }),
                        }
                    }
                }
                calls.push(Call { r, bytes: bytes_of(&picks), picks });
            }
            scen.push(Scenario { name: format!("R={r} each row its own 8 picks"), r, calls });
        }
    }
    // activations as the card hands them over: int8 codes and one step per 256
    let xs: Vec<f32> = (0..RMAX * HID).map(|_| rng.gauss()).collect();
    let mut xq = vec![0i8; RMAX * HID];
    let dx: Vec<f32> = (0..RMAX * HID / 256).map(|b| spec::quant_block(&xs[b * 256..], &mut xq[b * 256..])).collect();
    let max_out = scen.iter().flat_map(|s| s.calls.iter()).map(|c| out_rows(&c.picks)).max().unwrap_or(1);

    let mut pool = Some(Pool::new(&topo.flat(), Duration::from_micros(spin_us)));
    let mut sums: Vec<Vec<u64>> = Vec::new();
    for mode in &modes {
        let placement = match mode.as_str() {
            "whole" => Placement::Whole,
            "striped" => Placement::Striped,
            _ => bail!("mode {mode}?"),
        };
        let t = Instant::now();
        let mut p = pool.take().unwrap();
        let store = Store::load(&mut p, &topo, placement, &files, &srcs, huge)?;
        let (pages, wrong) = store.check_nodes(256);
        println!("\n=== {placement:?}: {} experts, {:.2} GB loaded in {:.1} s; {pages} pages sampled, {wrong} on another node; {} MB in huge pages ===", srcs.len(), store.bytes as f64 / 1e9, t.elapsed().as_secs_f64(), anon_huge_bytes() >> 20);
        if a.num("drop-caches", 1) != 0 {
            drop_caches();
        }
        let mut ex = Exec::new(p, store);
        let mut out = vec![0f32; max_out * HID];
        let mut msum = Vec::new();
        println!("{:<34} {:>5} {:>6} {:>7} | {:>7} {:>7} {:>7} {:>7} | {:>6} {:>8} | {:>5} {:>5} {:>6} {:>6} {:>6} {:>6}", "scenario", "calls", "exp", "MB", "med us", "p90 us", "p99 us", "min us", "GB/s", "at343 us", "xq", "wake", "gateup", "hready", "down", "end");
        let mut fit: HashMap<usize, Vec<(f64, f64)>> = HashMap::new();
        for sc in &scen {
            // warm-up: the first calls of the scenario, not timed
            for c in sc.calls.iter().take(30) {
                ex.run(&xq, &dx, c.r, &c.picks, &mut out);
            }
            let mut dts = Vec::new();
            let mut tr: Vec<Trace> = Vec::new();
            let mut h = 0u64;
            let (mut tb, mut tt, mut te) = (0f64, 0f64, 0usize);
            for c in &sc.calls {
                spin_for(gap);
                let t0 = now_ns();
                ex.run(&xq, &dx, c.r, &c.picks, &mut out);
                let dt = (now_ns() - t0) as f64 / 1e3;
                h = h.rotate_left(7) ^ hash(&out[..out_rows(&c.picks) * HID]);
                dts.push(dt);
                tr.push(ex.last);
                tb += c.bytes as f64;
                tt += dt;
                te += c.picks.len();
                if sc.name.contains("exactly") {
                    fit.entry(sc.r).or_default().push((c.bytes as f64, dt));
                }
            }
            msum.push(h);
            let n = dts.len().max(1) as f64;
            let med = |f: &dyn Fn(&Trace) -> u64| pct(&mut tr.iter().map(|t| f(t) as f64 / 1e3).collect::<Vec<_>>(), 0.5);
            let mut d = dts.clone();
            println!(
                "{:<34} {:>5} {:>6.2} {:>7.1} | {:>7.0} {:>7.0} {:>7.0} {:>7.0} | {:>6.1} {:>8.0} | {:>5.1} {:>5.1} {:>6.0} {:>6.0} {:>6.0} {:>6.0}",
                sc.name, dts.len(), te as f64 / n, tb / n / 1e6, pct(&mut d, 0.5), pct(&mut d, 0.9), pct(&mut d, 0.99), pct(&mut d, 0.0), tb / tt / 1e3, tb / n / 343e9 * 1e6,
                med(&|t| t.quant_x), med(&|t| t.wake), med(&|t| t.gate_up), med(&|t| t.h_ready), med(&|t| t.down), med(&|t| t.end)
            );
        }
        for &r in &rows {
            // least squares: latency = fixed + bytes / rate over the calls with exactly 1, 2, 4, 6, 8 experts
            let pts = &fit[&r];
            let n = pts.len() as f64;
            let (sx, sy) = (pts.iter().map(|p| p.0).sum::<f64>(), pts.iter().map(|p| p.1).sum::<f64>());
            let (sxx, sxy) = (pts.iter().map(|p| p.0 * p.0).sum::<f64>(), pts.iter().map(|p| p.0 * p.1).sum::<f64>());
            let b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
            let fixed = (sy - b * sx) / n;
            println!("fit R={r}: latency = {fixed:.0} us + bytes / {:.1} GB/s   ({} calls with exactly 1, 2, 4, 6, 8 experts)", 1e-3 / b, pts.len());
        }
        sums.push(msum);
        let (p, store) = ex.into_parts();
        drop(store);
        pool = Some(p);
    }
    if sums.len() == 2 {
        let same = sums[0] == sums[1];
        println!("\noutputs of the two placements: {}", if same { "identical bits in every scenario" } else { "DIFFERENT" });
        if !same {
            std::process::exit(1);
        }
    }
    Ok(())
}

fn throughput(a: &Args) -> Result<()> {
    let pack = PathBuf::from(a.get("pack", "pack"));
    let rows: Vec<usize> = a.list("rows", "1,6").iter().map(|s| s.parse().unwrap()).collect();
    let (secs, per_node) = (a.num("secs", 4), a.num("per-node", 32) as usize);
    let huge = a.num("huge", 1) != 0;
    let want = a.list("formats", "t2g32,t2g16,t2g8,t3g32,t3g16,t3g8,t4g32,t4g16,t4g8");
    pin(a.num("main-cpu", 63) as usize);
    let topo = Topo::detect();
    let index = read_pack(&pack.join("pack.json"))?;
    let mut pool = Pool::new(&topo.flat(), Duration::from_millis(2));
    println!("throughput: every core runs whole experts picked at random from its node's {per_node}; {secs} s per run; huge pages {huge}");
    println!("{:<7} {:>6} {:>4} {:>10} {:>8} {:>9} {:>9} {:>14}", "format", "bpw", "rows", "experts/s", "GB/s", "socket0", "socket1", "ms/expert/core");
    for tag in &want {
        let f = Fmt::parse(tag).with_context(|| format!("format {tag}?"))?;
        let src = if index.iter().any(|(g, _)| *g == f) { f } else { Fmt { bits: 3, group: f.group } };
        let ents = &index.iter().find(|(g, _)| *g == src).context("format not in the pack")?.1;
        let files = [File::open(pack.join(format!("{}.bin", src.tag())))?];
        let mut srcs = Vec::new();
        for node in 0..topo.nodes() {
            for i in 0..per_node {
                srcs.push(Src { file: 0, offset: ents[i % ents.len()].offset, src, fmt: f, node });
            }
        }
        let store = Store::load(&mut pool, &topo, Placement::Whole, &files, &srcs, huge)?;
        let (_, wrong) = store.check_nodes(64);
        if wrong != 0 {
            println!("  note: {wrong} sampled pages are not on their node");
        }
        if a.num("drop-caches", 1) != 0 {
            std::process::Command::new("sudo").args(["-n", "sysctl", "-q", "vm.drop_caches=3"]).status().ok();
        }
        let nt = topo.threads();
        let tpn = topo.tpn();
        for &r in &rows {
            for read in [false, true] {
                if read && !(r == rows[0] && a.num("read", 1) != 0) {
                    continue;
                }
                let phase = AtomicU32::new(0);
                let cnt: Vec<AtomicU64> = (0..nt).map(|_| AtomicU64::new(0)).collect();
                let span: Vec<AtomicU64> = (0..nt).map(|_| AtomicU64::new(1)).collect();
                std::thread::scope(|s| {
                    s.spawn(|| {
                        std::thread::sleep(Duration::from_millis(700));
                        phase.store(1, SeqCst);
                        std::thread::sleep(Duration::from_secs(secs));
                        phase.store(2, SeqCst);
                    });
                    pool.run(&|t: usize| {
                        let mut rng = Rng(0x9E3779B97F4A7C15u64.wrapping_mul(t as u64 + 1));
                        let x: Vec<f32> = (0..r * HID).map(|_| rng.gauss()).collect();
                        let mut ax = Act::new(HID);
                        ax.quant(&x, r);
                        let ar = ax.rows(((1u16 << r) - 1) as u8);
                        let mut ser = Serial::new();
                        let mut y = vec![0f32; RMAX * HID];
                        let (mut n, mut t0, mut counting) = (0u64, 0u64, false);
                        let mut sink = 0u64;
                        loop {
                            let ph = phase.load(Relaxed);
                            if ph == 2 {
                                break;
                            }
                            if ph == 1 && !counting {
                                counting = true;
                                n = 0;
                                t0 = now_ns();
                            }
                            let e = (t / tpn) * per_node + (rng.next() % per_node as u64) as usize;
                            if read {
                                sink = sink.wrapping_add(unsafe { store.read_serial(e) });
                            } else {
                                unsafe { store.run_serial(e, &ar, r, &mut ser, y.as_mut_ptr()) };
                            }
                            n += 1;
                        }
                        std::hint::black_box(sink);
                        cnt[t].store(n, SeqCst);
                        span[t].store(now_ns() - t0, SeqCst);
                    });
                });
                let rate: Vec<f64> = (0..nt).map(|t| cnt[t].load(SeqCst) as f64 / (span[t].load(SeqCst) as f64 / 1e9)).collect();
                let tot: f64 = rate.iter().sum();
                let gb = |x: f64| x * f.expert_bytes() as f64 / 1e9;
                let s0: f64 = rate[..nt / 2].iter().sum();
                println!("{:<7} {:>6.4} {:>4} {:>10.0} {:>8.1} {:>9.1} {:>9.1} {:>14.3}", if read { format!("rd:{tag}") } else { tag.clone() }, f.bpw(), if read { 0 } else { r }, tot, gb(tot), gb(s0), gb(tot - s0), nt as f64 / tot * 1e3);
            }
        }
        drop(store);
    }
    Ok(())
}

fn wake(a: &Args) -> Result<()> {
    let n = a.num("n", 3000) as usize;
    pin(a.num("main-cpu", 63) as usize);
    let topo = Topo::detect();
    let nt = topo.threads() as u32;
    println!("pool of {nt} pinned threads; round trip of one job as the caller sees it, microseconds ({n} jobs each)");
    println!("{:<34} {:>10} {:>8} {:>8} {:>8} {:>8}", "job", "gap us", "median", "p90", "p99", "max");
    for (label, spin_us) in [("idle threads spin", 1_000_000u64), ("idle threads sleep (futex)", 0)] {
        let mut pool = Pool::new(&topo.flat(), Duration::from_micros(spin_us));
        std::thread::sleep(Duration::from_millis(50));
        for gap in a.list("gaps", "0,200,2000").iter().map(|s| s.parse::<u64>().unwrap()) {
            for barrier in [false, true] {
                let ctr = AtomicU32::new(0);
                let mut d = Vec::with_capacity(n);
                for i in 0..n + 50 {
                    ctr.store(0, SeqCst);
                    if spin_us == 0 {
                        // give the threads time to fall asleep
                        std::thread::sleep(Duration::from_micros(gap.max(50)));
                    } else {
                        spin_for(gap);
                    }
                    let t0 = now_ns();
                    if barrier {
                        pool.run(&|_t: usize| {
                            ctr.fetch_add(1, AcqRel);
                            while ctr.load(Acquire) != nt {
                                std::hint::spin_loop();
                            }
                        });
                    } else {
                        pool.run(&|_t: usize| {});
                    }
                    if i >= 50 {
                        d.push((now_ns() - t0) as f64 / 1e3);
                    }
                }
                println!("{:<34} {:>10} {:>8.1} {:>8.1} {:>8.1} {:>8.1}", format!("{label}{}", if barrier { " + 1 wait" } else { "" }), gap, pct(&mut d, 0.5), pct(&mut d, 0.9), pct(&mut d, 0.99), pct(&mut d, 1.0));
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let (cmd, a) = Args::parse()?;
    match cmd.as_str() {
        "latency" => latency(&a),
        "throughput" => throughput(&a),
        "wake" => wake(&a),
        _ => bail!("usage: tq-bench latency|throughput|wake [--key value ...]"),
    }
}
