#![allow(unsafe_op_in_unsafe_fn)]
//! Decode-shaped timing of the RAM experts (agent glm53-dec, measurement tool).
//!
//! A small striped store of real model-v1 experts (the format mix of the RAM picks), picks drawn by the index heat
//! of all 75 MoE layers (8 a row, the RAM ones kept, rows of a pass route on their own), and after every call each
//! thread flushes its slices of the experts it used from the caches: in the live server 74 other layers pass
//! between two uses of an expert, so every byte comes from memory.
//!
//!   tq-dec run  --modes r1,r2,r4 --secs 6     executor calls (`Exec::run`), one per layer, breakdown per pass
//!   tq-dec kern --secs 2                      the kernel alone: hot (in L2), cold one core, cold all cores without
//!                                             the executor's waits, plain read of the same bytes
//! Common: --model DIR --store t2g8:6,t3g16:9,... --huge 0|1 --gap-us 300 --main-cpu 63 --seed N.
//! TQ_HOOK="cmd" runs cmd (e.g. a perf sampler) once per mode while the mode runs.
use anyhow::{Context, Result, bail};
use fe_tq::exec::{ChainCall, ChainPoll, ChainSrc, Exec, Pick, Placement, Src, Store, flush_experts, now_ns, out_rows};
use fe_tq::kern::{Act, MatRows, gemv_dyn};
use fe_tq::model::{Entry, read_layer};
use fe_tq::pool::{Pool, Topo, pin};
use fe_tq::{Fmt, HID, INTER, RMAX, spec};
use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::*};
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
        let cmd = it.next().context("usage: tq-dec run|kern [--key value ...]")?;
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
    fn f(&self, k: &str, d: f64) -> f64 {
        self.0.get(k).map(|v| v.parse().expect("number")).unwrap_or(d)
    }
    fn list(&self, k: &str, d: &str) -> Vec<String> {
        self.get(k, d).split(',').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect()
    }
}

fn spin_for(us: u64) {
    if us > 0 {
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(us) {
            std::hint::spin_loop();
        }
    }
}

/// 8 distinct experts of a layer, drawn with probability by their pick rate (without replacement).
fn draw8(layer: &[Entry], rng: &mut Rng) -> Vec<usize> {
    let mut keys: Vec<(f64, usize)> = layer.iter().enumerate().map(|(i, e)| (-(rng.unit() + 1e-300).ln() / e.picks.max(1e-9), i)).collect();
    keys.select_nth_unstable_by(7, |a, b| a.0.partial_cmp(&b.0).unwrap());
    keys[..8].iter().map(|k| k.1).collect()
}

static REPEATS: AtomicU64 = AtomicU64::new(0);

struct Call {
    r: usize,
    picks: Vec<Pick>,
    bytes: usize,
    pairs: usize,
}

/// The test store and the map from a model pick to a store expert of the same format.
struct Bed {
    topo: Topo,
    srcs: Vec<Src>,
    by_fmt: HashMap<Fmt, Vec<u32>>,
    index: Vec<Vec<Entry>>,
    /// Chance that a pick of row k > 0 repeats row 0's pick in the same place (consecutive tokens of a drafting
    /// pass route alike; 0 = independent rows).
    share: f64,
}

impl Bed {
    /// A store expert for each distinct RAM pick of a call: same format, not used twice in the call.
    fn assign(&self, wanted: &[(Fmt, u64)], used: &mut Vec<u32>) -> Vec<u32> {
        let mut out = Vec::new();
        for &(f, h) in wanted {
            let mut cands: Vec<u32> = self.by_fmt.get(&f).cloned().unwrap_or_default();
            if cands.is_empty() {
                cands = self.by_fmt.iter().filter(|(g, _)| g.bits == f.bits).flat_map(|(_, v)| v.clone()).collect();
            }
            let n = cands.len();
            let mut pick = None;
            for k in 0..n {
                let c = cands[(h as usize + k) % n];
                if !used.contains(&c) {
                    pick = Some(c);
                    break;
                }
            }
            let c = pick.unwrap_or_else(|| {
                // all of that format taken: any unused expert, else one used already (counted: a repeat reads from cache)
                (0..self.srcs.len() as u32).find(|c| !used.contains(c)).unwrap_or_else(|| {
                    REPEATS.fetch_add(1, Relaxed);
                    cands[h as usize % n]
                })
            });
            used.push(c);
            out.push(c);
        }
        out
    }

    /// One pass: 75 calls (one a MoE layer), r rows, each row its own 8 picks by heat.
    fn pass(&self, r: usize, rng: &mut Rng) -> Vec<Call> {
        let mut calls = Vec::new();
        for (li, layer) in self.index.iter().enumerate() {
            // distinct RAM experts of the layer and their row masks
            let mut ids: Vec<(usize, u8)> = Vec::new();
            let mut pairs = 0;
            let first = draw8(layer, rng);
            for row in 0..r {
                let mut mine = if row == 0 { first.clone() } else { draw8(layer, rng) };
                if row > 0 {
                    for (j, m) in mine.iter_mut().enumerate() {
                        if rng.unit() < self.share {
                            *m = first[j];
                        }
                    }
                    mine.sort_unstable();
                    mine.dedup();
                }
                for i in mine {
                    if layer[i].ram {
                        pairs += 1;
                        match ids.iter_mut().find(|x| x.0 == i) {
                            Some(x) => x.1 |= 1 << row,
                            None => ids.push((i, 1 << row)),
                        }
                    }
                }
            }
            if ids.is_empty() {
                continue;
            }
            let wanted: Vec<(Fmt, u64)> = ids.iter().map(|&(i, _)| (layer[i].fmt, (li as u64 * 256 + i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40)).collect();
            let mut used = Vec::new();
            let st = self.assign(&wanted, &mut used);
            let picks: Vec<Pick> = st.iter().zip(&ids).map(|(&e, &(_, m))| Pick { expert: e, rows: m }).collect();
            let bytes = picks.iter().map(|p| self.srcs[p.expert as usize].fmt.expert_bytes()).sum();
            calls.push(Call { r, picks, bytes, pairs });
        }
        calls
    }
}

/// Real router picks (M2 full1 prompt-pass dump: `route/r_Lxx.idx.u8`, [rows][8] per MoE layer), rows 0..n of the first
/// dumped sequence.
struct Routes {
    ids: Vec<Vec<u8>>,
    rows: usize,
}

fn load_routes(dir: &str, rows: usize) -> Result<Routes> {
    let mut ids = Vec::new();
    for l in 3..=77u32 {
        let v = std::fs::read(format!("{dir}/r_L{l:02}.idx.u8"))?;
        ids.push(v[..rows * 8].to_vec());
    }
    Ok(Routes { ids, rows })
}

impl Bed {
    /// One drafted pass the way the live engine runs it: rows t..t+g*w of the real routing, in `g` groups of `w` rows;
    /// per MoE layer one call per group (A(l), B(l), ...), the RAM experts of the group's rows; a model expert maps to the
    /// same store expert in every group of the layer. Returns the calls in order.
    fn live_pass(&self, rt: &Routes, t: usize, g: usize, w: usize) -> Vec<Call> {
        let mut calls = Vec::new();
        for (li, layer) in self.index.iter().enumerate() {
            let id = &rt.ids[li];
            let mut all: Vec<usize> = Vec::new();
            for r in t..t + g * w {
                for k in 0..8 {
                    let e = id[r * 8 + k] as usize;
                    if layer[e].ram && !all.contains(&e) {
                        all.push(e);
                    }
                }
            }
            let wanted: Vec<(Fmt, u64)> = all.iter().map(|&e| (layer[e].fmt, (li as u64 * 256 + e as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40)).collect();
            let mut used = Vec::new();
            let st = self.assign(&wanted, &mut used);
            for gi in 0..g {
                let mut picks: Vec<Pick> = Vec::new();
                let mut pairs = 0;
                for (ri, r) in (t + gi * w..t + (gi + 1) * w).enumerate() {
                    for k in 0..8 {
                        let e = id[r * 8 + k] as usize;
                        if !layer[e].ram {
                            continue;
                        }
                        pairs += 1;
                        let se = st[all.iter().position(|&x| x == e).unwrap()];
                        match picks.iter_mut().find(|p| p.expert == se) {
                            Some(p) => p.rows |= 1 << ri,
                            None => picks.push(Pick { expert: se, rows: 1 << ri }),
                        }
                    }
                }
                if !picks.is_empty() {
                    let bytes = picks.iter().map(|p| self.srcs[p.expert as usize].fmt.expert_bytes()).sum();
                    calls.push(Call { r: w, picks, bytes, pairs });
                }
            }
        }
        calls
    }
}

fn setup(a: &Args) -> Result<(Bed, Vec<File>)> {
    let model = PathBuf::from(a.get("model", "glm53-t-v1"));
    let mut topo = Topo::detect();
    // --nodes 4,5,6,7: only these NUMA nodes (kernel numbering), e.g. to keep off nodes that are short of memory
    if let Some(list) = a.0.get("nodes") {
        let keep: Vec<usize> = list.split(',').filter_map(|x| x.parse().ok()).collect();
        let (mut c2, mut i2) = (Vec::new(), Vec::new());
        for (c, id) in topo.cpus.iter().zip(&topo.ids) {
            if keep.contains(id) {
                c2.push(c.clone());
                i2.push(*id);
            }
        }
        topo.cpus = c2;
        topo.ids = i2;
    }
    let smt = a.num("smt", 0);
    if smt != 0 {
        // both hardware threads of every core: node n = its cores and their SMT siblings (cpu + 32 on this box);
        // --smt 2 leaves out the sibling of each node's last core (the main thread's cpu 35 stays free)
        let off = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(64) / 2;
        for c in topo.cpus.iter_mut() {
            let mut sib: Vec<usize> = c.iter().map(|&x| x + off).collect();
            if smt == 2 {
                sib.pop();
            }
            c.extend(sib);
        }
    }
    let mut index = Vec::new();
    for l in 3..=77u32 {
        index.push(read_layer(&model.join(format!("experts/L{l:02}.json")))?);
    }
    // store: per format a count of experts, taken from layers 40, 20, 60, 30, 50, ...
    let mut want: Vec<(Fmt, usize)> = Vec::new();
    for item in a.list("store", "t2g8:12,t3g16:18,t3g32:9,t3g8:6,t4g16:2,t4g32:1") {
        let (t, n) = item.split_once(':').context("--store tag:count,...")?;
        want.push((Fmt::parse(t).with_context(|| format!("format {t}?"))?, n.parse()?));
    }
    let order: Vec<u32> = vec![40, 20, 60, 30, 50, 10, 70, 25, 45, 65];
    let mut files: Vec<File> = Vec::new();
    let mut file_of: HashMap<u32, usize> = HashMap::new();
    let mut srcs = Vec::new();
    let mut by_fmt: HashMap<Fmt, Vec<u32>> = HashMap::new();
    for (f, n) in want {
        let mut got = 0;
        'outer: for &l in &order {
            for e in index[(l - 3) as usize].iter().filter(|e| e.ram && e.fmt == f) {
                if got == n {
                    break 'outer;
                }
                let fi = match file_of.get(&l) {
                    Some(&i) => i,
                    None => {
                        files.push(File::open(model.join(format!("experts/L{l:02}.bin")))?);
                        file_of.insert(l, files.len() - 1);
                        files.len() - 1
                    }
                };
                by_fmt.entry(f).or_default().push(srcs.len() as u32);
                srcs.push(Src { file: fi, offset: e.offset, src: f, fmt: f, node: 0 });
                got += 1;
            }
        }
        if got < n {
            bail!("only {got} RAM experts of {} found", f.tag());
        }
    }
    Ok((Bed { topo, srcs, by_fmt, index, share: a.f("share", 0.15) }, files))
}

/// Drops the page cache of the model files read for the store (the box is short of free memory; the live server's
/// store is anonymous memory and does not use these pages).
fn drop_file_cache(files: &[File]) {
    use std::os::fd::AsRawFd;
    for f in files {
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
}

fn flush_buf(b: &[u8]) {
    let mut o = b.as_ptr() as usize & !63;
    let end = b.as_ptr() as usize + b.len();
    while o < end {
        unsafe { std::arch::asm!("clflushopt [{p}]", p = in(reg) o, options(nostack, preserves_flags)) };
        o += 64;
    }
    unsafe { std::arch::asm!("sfence", options(nostack, preserves_flags)) };
}

fn flush_buf_f(b: &[f32]) {
    flush_buf(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * 4) });
}

fn hook_start() -> Option<std::process::Child> {
    let h = std::env::var("TQ_HOOK").ok()?;
    std::process::Command::new("sh").args(["-c", &h]).spawn().ok()
}

fn hook_wait(h: &mut Option<std::process::Child>) -> bool {
    match h {
        None => true,
        Some(c) => matches!(c.try_wait(), Ok(Some(_))),
    }
}

#[derive(Default)]
struct Acc {
    calls: usize,
    passes: usize,
    bytes: f64,
    picks: usize,
    rows: usize,
    pairs: usize,
    total: f64,
    xq: f64,
    wake: f64,
    ga_max: f64,
    ga_mean: f64,
    hq: f64,
    dn_max: f64,
    dn_mean: f64,
    end: f64,
    /// per thread: gate/up busy, down busy
    th_ga: Vec<f64>,
    th_dn: Vec<f64>,
    /// per node: latest end of its threads
    node_end: Vec<f64>,
    /// sum over calls of (max - min) of the gate/up busy time and of the down busy time
    skew_ga: f64,
    skew_dn: f64,
    lat: Vec<f64>,
    wake_max: f64,
    wake_mean: f64,
    prep_mean: f64,
    prep_max: f64,
}

fn run(a: &Args) -> Result<()> {
    let (bed, files) = setup(a)?;
    let topo = bed.topo.clone();
    let nt = topo.threads();
    let huge = a.num("huge", 0) != 0;
    let gap = a.num("gap-us", 300);
    let secs = a.f("secs", 6.0);
    pin(a.num("main-cpu", 63) as usize);
    let mut pool = Pool::new(&topo.flat(), Duration::from_millis(20));
    let t = Instant::now();
    let store = Store::load(&mut pool, &topo, Placement::Striped, &files, &bed.srcs, huge)?;
    drop_file_cache(&files);
    let (pages, wrong) = store.check_nodes(256);
    println!(
        "store: {} experts, {:.0} MB, striped over {} nodes x {} threads, huge pages {huge}, loaded in {:.1} s; {pages} pages sampled, {wrong} off their node",
        bed.srcs.len(), store.bytes as f64 / 1e6, topo.nodes(), topo.tpn(), t.elapsed().as_secs_f64()
    );
    let mut fm: Vec<String> = bed.by_fmt.iter().map(|(f, v)| format!("{}:{}", f.tag(), v.len())).collect();
    fm.sort();
    println!("formats: {}; gap between calls {gap} us; main thread on cpu {}", fm.join(" "), a.num("main-cpu", 63));
    let mut ex = Exec::new(pool, store);
    // --noise CPU:BUSY_US:IDLE_US[,...]: threads pinned to CPU that spin BUSY_US then sleep IDLE_US, over and over (other
    // threads of an engine sharing the caller's or the pool's CPUs)
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut noise = Vec::new();
    for spec in a.list("noise", "") {
        let v: Vec<u64> = spec.split(':').filter_map(|x| x.parse().ok()).collect();
        if v.len() != 3 {
            bail!("--noise CPU:BUSY_US:IDLE_US");
        }
        let st = stop.clone();
        let (nc, nb, ni) = (v[0], v[1], v[2]);
        println!("noise thread on cpu {nc}: busy {nb} us, idle {ni} us");
        noise.push(std::thread::spawn(move || {
            pin(v[0] as usize);
            while !st.load(Relaxed) {
                spin_for(v[1]);
                if v[2] > 0 {
                    std::thread::sleep(Duration::from_micros(v[2]));
                }
            }
        }));
    }
    let mut rng = Rng(a.num("seed", 20261127));
    let xs: Vec<f32> = (0..RMAX * HID).map(|_| rng.gauss()).collect();
    let mut xq = vec![0i8; RMAX * HID];
    let dx: Vec<f32> = (0..RMAX * HID / 256).map(|b| spec::quant_block(&xs[b * 256..], &mut xq[b * 256..])).collect();
    let mut out = vec![0f32; 64 * HID];
    let tpn = topo.tpn();
    // --engine 1|2: the engine's CPU lane around each call (see the loop)
    let eng = a.num("engine", 0);
    let ld = HID + HID / 64;
    let mut rec = vec![0u8; RMAX * ld];
    for k in 0..RMAX {
        for j in 0..HID {
            rec[k * ld + j] = xq[k * HID + j] as u8;
        }
        for q in 0..HID / 256 {
            rec[k * ld + HID + q * 4..k * ld + HID + q * 4 + 4].copy_from_slice(&dx[k * (HID / 256) + q].to_le_bytes());
        }
    }
    let mut mb = vec![0f32; RMAX * 8 * HID];
    let mut ex_xq = vec![0i8; RMAX * HID];
    let mut ex_dx = vec![0f32; RMAX * HID / 256];
    let mut dest: Vec<u32> = Vec::new();
    for mode in a.list("modes", "r1,r4") {
        let npass = a.num("passes", 40) as usize;
        // rN: N rows a call, heat picks; lGxW: real routing, G groups of W rows a pass (live drafted pass: l2x2; one row: l1x1)
        let (passes, flush_every): (Vec<Vec<Call>>, usize) = if let Some(gw) = mode.strip_prefix('l') {
            let (g, w) = gw.split_once('x').with_context(|| format!("mode {mode}?"))?;
            let (g, w): (usize, usize) = (g.parse()?, w.parse()?);
            let rt = load_routes(&a.get("routes", "route"), a.num("route-rows", 1800) as usize)?;
            (( 0..npass).map(|_| bed.live_pass(&rt, (rng.next() as usize) % (rt.rows - g * w), g, w)).collect(), g)
        } else {
            let r: usize = mode.strip_prefix('r').and_then(|s| s.parse().ok()).with_context(|| format!("mode {mode}?"))?;
            ((0..npass).map(|_| bed.pass(r, &mut rng)).collect(), 1)
        };
        // warm-up pass, not counted
        for c in &passes[0] {
            ex.run(&xq, &dx, c.r, &c.picks, &mut out);
            ex.flush(&c.picks);
        }
        let _ = flush_every;
        let mut s = Acc { th_ga: vec![0.0; nt], th_dn: vec![0.0; nt], node_end: vec![0.0; topo.nodes()], ..Acc::default() };
        let mut hook = hook_start();
        let t0 = Instant::now();
        let mut pi = 1;
        let mut eng_ns = 0u64;
        while t0.elapsed().as_secs_f64() < secs || !hook_wait(&mut hook) {
            let pass = &passes[pi % npass];
            pi += 1;
            let mut pt = 0.0;
            let mut pend: Vec<Pick> = Vec::new();
            let mut ci = 0usize;
            for c in pass {
                spin_for(gap);
                if eng == 0 {
                    ex.run(&xq, &dx, c.r, &c.picks, &mut out);
                } else {
                    // the engine's CPU lane around the call: the mailbox records (cold, as the card wrote them) and
                    // the mailbox rows (cold); 1 = the engine thread converts x and copies the rows, 2 = run_rec
                    flush_buf(&rec[..c.r * ld]);
                    flush_buf_f(&mb[..c.r * 8 * HID]);
                    let n = out_rows(&c.picks);
                    dest.clear();
                    for r in 0..c.r {
                        let mut k = 0;
                        for p in &c.picks {
                            if p.rows >> r & 1 == 1 {
                                dest.push((r * 8 + k) as u32);
                                k += 1;
                            }
                        }
                    }
                    // dest in out_rows order (pick-major)
                    let mut d2 = Vec::with_capacity(n);
                    for p in &c.picks {
                        for r in 0..c.r {
                            if p.rows >> r & 1 == 1 {
                                let k = c.picks.iter().filter(|q| q.rows >> r & 1 == 1).position(|q| q.expert == p.expert).unwrap();
                                d2.push((r * 8 + k) as u32);
                            }
                        }
                    }
                    let te = now_ns();
                    if eng == 1 {
                        for k in 0..c.r {
                            for (d, sv) in ex_xq[k * HID..(k + 1) * HID].iter_mut().zip(&rec[k * ld..k * ld + HID]) {
                                *d = *sv as i8;
                            }
                            for q in 0..HID / 256 {
                                let b = &rec[k * ld + HID + q * 4..k * ld + HID + q * 4 + 4];
                                ex_dx[k * (HID / 256) + q] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                            }
                        }
                        ex.run(&ex_xq, &ex_dx, c.r, &c.picks, &mut out);
                        for (i, &d) in d2.iter().enumerate() {
                            mb[d as usize * HID..(d as usize + 1) * HID].copy_from_slice(&out[i * HID..(i + 1) * HID]);
                        }
                    } else {
                        ex.run_rec(&rec, ld, c.r, &c.picks, &mut mb, Some(&d2));
                    }
                    eng_ns += now_ns() - te;
                }
                let tr = ex.last;
                let mk = ex.marks();
                let pm = ex.prep_marks();
                s.wake_max += pm.iter().map(|x| x[0]).max().unwrap_or(0) as f64;
                s.wake_mean += pm.iter().map(|x| x[0] as f64).sum::<f64>() / nt as f64;
                s.prep_mean += pm.iter().map(|x| x[1].saturating_sub(x[0]) as f64).sum::<f64>() / nt as f64;
                s.prep_max += pm.iter().map(|x| x[1].saturating_sub(x[0])).max().unwrap_or(0) as f64;
                s.calls += 1;
                s.bytes += c.bytes as f64;
                s.picks += c.picks.len();
                s.rows += out_rows(&c.picks);
                s.pairs += c.pairs;
                s.total += tr.total as f64;
                pt += tr.total as f64;
                s.xq += tr.quant_x as f64;
                s.wake += tr.wake as f64;
                s.ga_max += tr.gate_up as f64;
                s.hq += tr.h_ready as f64;
                s.dn_max += tr.down as f64;
                s.end += tr.end as f64;
                let (mut gmin, mut gmax, mut dmin, mut dmax) = (f64::MAX, 0f64, f64::MAX, 0f64);
                for (t, m) in mk.iter().enumerate() {
                    let ga = m[1].saturating_sub(m[0]) as f64;
                    let dn = m[3].saturating_sub(m[2]) as f64;
                    s.th_ga[t] += ga;
                    s.th_dn[t] += dn;
                    s.ga_mean += m[1] as f64 / nt as f64;
                    s.dn_mean += m[3] as f64 / nt as f64;
                    gmin = gmin.min(ga);
                    gmax = gmax.max(ga);
                    dmin = dmin.min(dn);
                    dmax = dmax.max(dn);
                }
                s.skew_ga += gmax - gmin;
                s.skew_dn += dmax - dmin;
                for n in 0..topo.nodes() {
                    s.node_end[n] += (0..tpn).map(|j| mk[n * tpn + j][3]).max().unwrap() as f64;
                }
                pend.extend(c.picks.iter().copied());
                ci += 1;
                if ci % flush_every == 0 {
                    ex.flush(&pend);
                    pend.clear();
                }
            }
            s.passes += 1;
            s.lat.push(pt / 1e6);
        }
        let np = s.passes as f64;
        let ms = |v: f64| v / np / 1e6;
        let mut lat = s.lat.clone();
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("\n== {mode}: {} passes, {} calls; per call {:.2} experts, {:.2} rows a pick, {:.2} pairs; per pass {:.0} MB, {:.1} pairs",
            s.passes, s.calls, s.picks as f64 / s.calls as f64, s.rows as f64 / s.picks as f64, s.pairs as f64 / s.calls as f64, s.bytes / np / 1e6, s.pairs as f64 / np);
        println!("   pass: {:.2} ms (p10 {:.2} p50 {:.2} p90 {:.2}) = {:.1} GB/s; at 343 GB/s {:.2} ms",
            ms(s.total), lat[lat.len() / 10], lat[lat.len() / 2], lat[lat.len() * 9 / 10], s.bytes / s.total, s.bytes / np / 343e6);
        println!("   ms a pass: x codes {:.2}, last awake {:.2}, gate/up done max {:.2} (mean thread {:.2}), h ready {:.2}, down done max {:.2} (mean thread {:.2}), hand-back {:.2}",
            ms(s.xq), ms(s.wake), ms(s.ga_max), ms(s.ga_mean), ms(s.hq), ms(s.dn_max), ms(s.dn_mean), ms(s.end));
        if eng != 0 {
            println!("   engine-side emulation {eng} ({}): CPU lane per pass {:.2} ms (fe-tq calls {:.2} ms)", if eng == 1 { "x converted and rows copied on the caller" } else { "run_rec" }, eng_ns as f64 / np / 1e6, ms(s.total));
        }
        println!("   dynamic executor start, ms a pass: pool wake latest {:.2} (mean thread {:.2}); own share of the node copy of x: mean {:.2}, longest {:.2}",
            ms(s.wake_max), ms(s.wake_mean), ms(s.prep_mean), ms(s.prep_max));
        let ga: f64 = s.th_ga.iter().sum::<f64>() / nt as f64;
        let dn: f64 = s.th_dn.iter().sum::<f64>() / nt as f64;
        let b3 = s.bytes / 3.0;
        println!("   mean thread busy: gate/up {:.2} ms = {:.1} GB/s, down {:.2} ms = {:.1} GB/s, busy {:.0}% of the pool time; skew a call (max-min busy) gate/up {:.2} ms, down {:.2} ms a pass",
            ga / np / 1e6, 2.0 * b3 / ga, dn / np / 1e6, b3 / dn, 100.0 * (ga + dn) / s.end, s.skew_ga / np / 1e6, s.skew_dn / np / 1e6);
        let ne: Vec<String> = s.node_end.iter().map(|v| format!("{:.2}", ms(*v))).collect();
        println!("   store experts used twice in a call (store too small): {}", REPEATS.swap(0, Relaxed));
        println!("   node done (ms a pass, latest thread): {}", ne.join(" "));
        let tg: Vec<String> = (0..nt).map(|t| format!("{:.0}", (s.th_ga[t] + s.th_dn[t]) / np / 1e3)).collect();
        println!("   thread busy us a pass: {}", tg.join(" "));
    }
    stop.store(true, Relaxed);
    for h in noise {
        let _ = h.join();
    }
    Ok(())
}

/// glm53-tail: Exec::node_bench on a dev store, outside the engine (the live run is glm-tf nodebw@SECS:MODE): each node alone,
/// socket 0 alone, socket 1 alone, all nodes, for --modes (0 plain reads of the arenas, 1 the 1-row kernel, 2 the 2-row kernel).
/// The store is --store (as for kern; scale the counts for big arenas) with --huge 1 for 2 MiB pages (the live store's).
fn nodebw(a: &Args) -> Result<()> {
    let (bed, files) = setup(a)?;
    let topo = bed.topo.clone();
    let huge = a.num("huge", 1) != 0;
    let secs = a.f("secs", 3.0);
    pin(a.num("main-cpu", 63) as usize);
    let mut pool = Pool::new(&topo.flat(), Duration::from_millis(20));
    let t0 = Instant::now();
    let store = Store::load(&mut pool, &topo, Placement::Striped, &files, &bed.srcs, huge)?;
    drop_file_cache(&files);
    let (pages, off) = store.check_nodes(256);
    println!("store {:.1} GiB ({:.2} GiB a node), {} experts, huge pages {huge}, loaded in {:.0} s; {off} of {pages} sampled pages off their node",
        store.bytes as f64 / (1u64 << 30) as f64, store.bytes as f64 / (1u64 << 30) as f64 / topo.nodes() as f64, bed.srcs.len(), t0.elapsed().as_secs_f64());
    let mut ex = Exec::new(pool, store);
    let nodes = topo.nodes();
    let half = nodes / 2;
    let all: u16 = ((1u32 << nodes) - 1) as u16;
    let s0: u16 = ((1u32 << half) - 1) as u16;
    let ep = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    for mode in a.list("modes", "0,1,2").iter().map(|s| s.parse::<u32>().unwrap()) {
        let mut phases: Vec<(String, u16)> = if a.num("alone", 1) != 0 { (0..nodes).map(|n| (format!("node {n} alone"), 1u16 << n)).collect() } else { Vec::new() };
        if half > 0 {
            phases.push(("socket 0 alone".into(), s0));
            phases.push(("socket 1 alone".into(), all & !s0));
        }
        phases.push(("all nodes".into(), all));
        println!("mode {mode} ({}), {secs} s a phase", ["plain reads", "1-row kernel", "2-row kernel"][mode.min(2) as usize]);
        for (name, m) in phases {
            let e0 = ep();
            let v = ex.node_bench(secs, mode, m);
            let e1 = ep();
            let act: Vec<usize> = (0..nodes).filter(|&n| (m >> n) & 1 == 1).collect();
            let mean = |r: std::ops::Range<usize>| { let x: Vec<f64> = r.filter(|&n| (m >> n) & 1 == 1).map(|n| v[n] / 1e9).collect(); if x.is_empty() { f64::NAN } else { x.iter().sum::<f64>() / x.len() as f64 } };
            println!("  {name}: {} | total {:.1} GB/s, socket means {:.1} / {:.1} [epoch {e0:.1}-{e1:.1}]",
                act.iter().map(|&n| format!("n{n} {:.1}", v[n] / 1e9)).collect::<Vec<_>>().join(" "), v.iter().sum::<f64>() / 1e9, mean(0..half), mean(half..nodes));
        }
    }
    Ok(())
}

/// Kernel-only rates. Thread t's slice of expert e (striped: gate/up rows INTER/nt, down rows HID/nt).
fn kern(a: &Args) -> Result<()> {
    let (bed, files) = setup(a)?;
    let topo = bed.topo.clone();
    let nt = topo.threads();
    let huge = a.num("huge", 0) != 0;
    let secs = a.f("secs", 2.0);
    pin(a.num("main-cpu", 63) as usize);
    let mut pool = Pool::new(&topo.flat(), Duration::from_millis(20));
    let store = Store::load(&mut pool, &topo, Placement::Striped, &files, &bed.srcs, huge)?;
    drop_file_cache(&files);
    let ne = bed.srcs.len();
    let mut rng = Rng(a.num("seed", 20261127));
    let xs: Vec<f32> = (0..RMAX * HID).map(|_| rng.gauss()).collect();
    let mut ax = Act::new(HID);
    ax.quant(&xs, RMAX);
    let mut ah = Act::new(INTER);
    ah.quant(&xs[..RMAX * INTER], RMAX);
    let (gr, dr) = (INTER / nt, HID / nt);
    let outs: Vec<fe_tq::mem::ABuf<f32>> = (0..nt).map(|_| fe_tq::mem::ABuf::new(RMAX * HID)).collect();
    let all: Vec<u32> = (0..ne as u32).collect();
    // one thread's whole slice of expert e at r rows; returns bytes
    let slice = |e: usize, t: usize, r: usize| -> usize {
        let f = bed.srcs[e].fmt;
        let (p, _) = store.piece(e, t).unwrap();
        let mask = ((1u16 << r) - 1) as u8;
        let (x, h) = (ax.rows(mask), ah.rows(mask));
        let o = outs[t].ptr();
        unsafe {
            gemv_dyn(f, r, &MatRows { q: p[0], meta: p[1], rows: gr, nsb: HID / 256 }, &x, o, gr);
            gemv_dyn(f, r, &MatRows { q: p[2], meta: p[3], rows: gr, nsb: HID / 256 }, &x, o, gr);
            gemv_dyn(f, r, &MatRows { q: p[4], meta: p[5], rows: dr, nsb: INTER / 256 }, &h, o, dr);
        }
        f.expert_bytes() / nt
    };
    println!("kernel alone; {} experts; thread slices: gate/up {gr} rows, down {dr} rows; huge pages {huge}", ne);
    for r in a.list("rows", "1,2,4").iter().map(|s| s.parse::<usize>().unwrap()) {
        // hot: thread 0, one expert's slice over and over (fits L2)
        let mut line = format!("R={r}: hot 1 core (GB/s by format):");
        for (f, ids) in {
            let mut v: Vec<_> = bed.by_fmt.iter().collect();
            v.sort_by_key(|x| x.0.tag());
            v
        } {
            let e = ids[0] as usize;
            let res = AtomicU64::new(0);
            pool.run(&|t: usize| {
                if t != 0 {
                    return;
                }
                let t0 = now_ns();
                let mut b = 0usize;
                let f = bed.srcs[e].fmt;
                let (p, _) = store.piece(e, 0).unwrap();
                let mask = ((1u16 << r) - 1) as u8;
                let x = ax.rows(mask);
                while now_ns() - t0 < (secs * 0.15e9) as u64 {
                    unsafe { gemv_dyn(f, r, &MatRows { q: p[0], meta: p[1], rows: gr, nsb: HID / 256 }, &x, outs[0].ptr(), gr) };
                    b += f.expert_bytes() / 3 / nt;
                }
                res.store((b as f64 / (now_ns() - t0) as f64 * 1000.0) as u64, Relaxed);
            });
            line += &format!(" {} {:.1}", f.tag(), res.load(Relaxed) as f64 / 1000.0);
        }
        println!("{line}");
        // cold, the given cores per node (1 or all), all experts in turn, flushed after each round
        for per_node in [1usize, topo.tpn()] {
            let busy = AtomicU64::new(0);
            let bytes = AtomicU64::new(0);
            let t0 = Instant::now();
            let mut hook = if per_node == topo.tpn() && r == 1 { hook_start() } else { None };
            while t0.elapsed().as_secs_f64() < secs || !hook_wait(&mut hook) {
                pool.run(&|t: usize| {
                    if t % topo.tpn() >= per_node {
                        return;
                    }
                    let s0 = now_ns();
                    let mut b = 0;
                    for e in 0..ne {
                        b += slice(e, t, r);
                    }
                    busy.fetch_add(now_ns() - s0, Relaxed);
                    bytes.fetch_add(b as u64, Relaxed);
                });
                flush_experts(&mut pool, &store, &all);
            }
            let n = (per_node * topo.nodes()) as f64;
            let (b, bz) = (bytes.load(Relaxed) as f64, busy.load(Relaxed) as f64);
            println!("R={r}: cold, {per_node} core(s) a node: {:.2} GB/s a core = {:.1} GB/s for those cores ({:.1} GB/s if all {} cores ran like this)",
                b / bz, b / bz * n, b / bz * nt as f64, nt);
        }
    }
    // plain read of the same bytes, all cores, flushed
    let busy = AtomicU64::new(0);
    let bytes = AtomicU64::new(0);
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < secs {
        pool.run(&|t: usize| {
            let s0 = now_ns();
            let mut b = 0;
            let mut x = 0u64;
            for e in 0..ne {
                let (p, len) = store.piece(e, t).unwrap();
                x ^= unsafe { read(p[0], len) };
                b += len;
            }
            std::hint::black_box(x);
            busy.fetch_add(now_ns() - s0, Relaxed);
            bytes.fetch_add(b as u64, Relaxed);
        });
        flush_experts(&mut pool, &store, &all);
    }
    let (b, bz) = (bytes.load(Relaxed) as f64, busy.load(Relaxed) as f64);
    println!("plain read, all cores: {:.2} GB/s a core = {:.1} GB/s", b / bz, b / bz * nt as f64);
    // per node: the kernel (one row) and plain reads, all cores at once, busy time per node
    for what in ["kernel R=1", "plain read"] {
        let nb: Vec<AtomicU64> = (0..topo.nodes()).map(|_| AtomicU64::new(0)).collect();
        let nby: Vec<AtomicU64> = (0..topo.nodes()).map(|_| AtomicU64::new(0)).collect();
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < secs {
            pool.run(&|t: usize| {
                let s0 = now_ns();
                let mut b = 0;
                let mut x = 0u64;
                for e in 0..ne {
                    if what == "plain read" {
                        let (p, len) = store.piece(e, t).unwrap();
                        x ^= unsafe { read(p[0], len) };
                        b += len;
                    } else {
                        b += slice(e, t, 1);
                    }
                }
                std::hint::black_box(x);
                nb[t / topo.tpn()].fetch_add(now_ns() - s0, Relaxed);
                nby[t / topo.tpn()].fetch_add(b as u64, Relaxed);
            });
            flush_experts(&mut pool, &store, &all);
        }
        let v: Vec<String> = (0..topo.nodes()).map(|n| format!("{:.1}", nby[n].load(Relaxed) as f64 / nb[n].load(Relaxed) as f64 * topo.tpn() as f64)).collect();
        println!("per node, {what} (GB/s of the node's {} cores): {}", topo.tpn(), v.join(" "));
    }
    Ok(())
}

#[target_feature(enable = "avx2")]
unsafe fn read(p: *const u8, n: usize) -> u64 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut o = 0;
    while o + 64 <= n {
        a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(p.add(o) as *const __m256i));
        a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(p.add(o + 32) as *const __m256i));
        o += 64;
    }
    _mm256_extract_epi64::<0>(_mm256_xor_si256(a0, a1)) as u64
}

/// Bits: the kernels as dispatched now (`gemv_dyn`) against the frozen kernel from before glm53-dec (`gemv_ref_dyn`)
/// on every thread slice of every store expert (all rows of gate, up and down), 1-8 activation rows, several
/// activation sets (Gaussian of 3 sizes, all +127, all -127, alternating extremes, sparse), whole slices and row
/// ranges that end off a multiple of 8; then whole executor calls with the new and the old one-row kernel.
fn check(a: &Args) -> Result<()> {
    let (bed, files) = setup(a)?;
    let topo = bed.topo.clone();
    let nt = topo.threads();
    let mut pool = Pool::new(&topo.flat(), Duration::from_millis(20));
    let store = Store::load(&mut pool, &topo, Placement::Striped, &files, &bed.srcs, false)?;
    drop_file_cache(&files);
    let mut rng = Rng(a.num("seed", 7));
    let mut sets: Vec<(String, Vec<f32>)> = Vec::new();
    for (name, sc) in [("gauss1", 1.0f32), ("gauss30", 30.0), ("gauss1e-3", 1e-3)] {
        sets.push((name.to_string(), (0..RMAX * HID).map(|_| rng.gauss() * sc).collect()));
    }
    sets.push(("plus".into(), vec![1.0; RMAX * HID]));
    sets.push(("minus".into(), vec![-1.0; RMAX * HID]));
    sets.push(("alt".into(), (0..RMAX * HID).map(|i| if (i / 3) % 2 == 0 { 1.0 } else { -1.0 }).collect()));
    sets.push(("sparse".into(), (0..RMAX * HID).map(|i| if i % 97 == 0 { rng.gauss() * 5.0 } else { 0.0 }).collect()));
    let (gr, dr) = (INTER / nt, HID / nt);
    let mut n = 0u64;
    let mut bad = 0u64;
    let mut o1 = vec![0f32; RMAX * HID];
    let mut o2 = vec![0f32; RMAX * HID];
    for (name, xs) in &sets {
        let mut ax = Act::new(HID);
        ax.quant(xs, RMAX);
        let mut ah = Act::new(INTER);
        ah.quant(&xs[..RMAX * INTER], RMAX);
        let mut nset = 0u64;
        let mut bset = 0u64;
        for e in 0..bed.srcs.len() {
            let f = bed.srcs[e].fmt;
            for t in 0..nt {
                let (p, _) = store.piece(e, t).unwrap();
                for r in 1..=RMAX {
                    // the one-row kernel is new: every slice; 2-8 rows (kernel unchanged) on every 8th thread's slices
                    if r > 1 && t % 8 != 0 {
                        continue;
                    }
                    // rows chosen at random from the 8 (any subset must give the same rows)
                    let mut mask = 0u8;
                    while (mask.count_ones() as usize) < r {
                        mask |= 1 << (rng.next() % 8);
                    }
                    let (x, h) = (ax.rows(mask), ah.rows(mask));
                    for (q, mt, rows, nsb, act) in [(p[0], p[1], gr, HID / 256, &x), (p[2], p[3], gr, HID / 256, &x), (p[4], p[5], dr, INTER / 256, &h)] {
                        // whole slice, and a range that starts at row 3 and ends off a multiple of 8
                        for (r0, nr) in [(0usize, rows), (3, rows - 8)] {
                            let mrow = MatRows { q: unsafe { q.add(r0 * nsb * f.q_sb()) }, meta: unsafe { mt.add(r0 * nsb * f.meta_sb()) }, rows: nr, nsb };
                            o1[..r * nr].fill(f32::NAN);
                            o2[..r * nr].fill(f32::NAN);
                            unsafe {
                                gemv_dyn(f, r, &mrow, act, o1.as_mut_ptr(), nr);
                                fe_tq::kern::gemv_ref_dyn(f, r, &mrow, act, o2.as_mut_ptr(), nr);
                            }
                            for k in 0..r * nr {
                                nset += 1;
                                if o1[k].to_bits() != o2[k].to_bits() {
                                    bset += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        println!("kernel {name}: {nset} values, {bset} differ");
        n += nset;
        bad += bset;
    }
    // whole executor calls: new one-row kernel against the old one
    let mut ex = Exec::new(pool, store);
    let xs = &sets[0].1;
    let mut xq = vec![0i8; RMAX * HID];
    let dx: Vec<f32> = (0..RMAX * HID / 256).map(|b| spec::quant_block(&xs[b * 256..], &mut xq[b * 256..])).collect();
    let mut y1 = vec![0f32; 64 * HID];
    let mut y2 = vec![0f32; 64 * HID];
    let (mut ne, mut be) = (0u64, 0u64);
    for r in [1usize, 2, 3, 4, 8] {
        for _ in 0..3 {
            for c in bed.pass(r, &mut rng) {
                let k = out_rows(&c.picks) * HID;
                // new: in-node dynamic executor + new one-row kernel; old: the executor and kernel before glm53-dec
                fe_tq::kern::REF_KERNEL.store(false, Relaxed);
                ex.dyn_exec = true;
                y1[..k].fill(f32::NAN);
                ex.run(&xq, &dx, c.r, &c.picks, &mut y1);
                fe_tq::kern::REF_KERNEL.store(true, Relaxed);
                ex.dyn_exec = false;
                y2[..k].fill(f32::NAN);
                ex.run(&xq, &dx, c.r, &c.picks, &mut y2);
                for i in 0..k {
                    ne += 1;
                    if y1[i].to_bits() != y2[i].to_bits() {
                        be += 1;
                    }
                }
            }
        }
    }
    fe_tq::kern::REF_KERNEL.store(false, Relaxed);
    ex.dyn_exec = true;
    // run_rec: the activations as mailbox records (codes then steps, rows LD apart), outputs to scattered rows
    let ld = HID + HID / 64;
    let mut rec = vec![0u8; RMAX * ld];
    for k in 0..RMAX {
        for j in 0..HID {
            rec[k * ld + j] = xq[k * HID + j] as u8;
        }
        for c in 0..HID / 256 {
            rec[k * ld + HID + c * 4..k * ld + HID + c * 4 + 4].copy_from_slice(&dx[k * (HID / 256) + c].to_le_bytes());
        }
    }
    let (mut nr, mut br) = (0u64, 0u64);
    let mut y3 = vec![0f32; 80 * HID];
    for r in [1usize, 2, 3, 4, 8] {
        for _ in 0..2 {
            for c in bed.pass(r, &mut rng) {
                let n = out_rows(&c.picks);
                // destinations: a random injection into 80 rows
                let mut pool_rows: Vec<u32> = (0..80).collect();
                for i in (1..pool_rows.len()).rev() {
                    pool_rows.swap(i, (rng.next() % (i as u64 + 1)) as usize);
                }
                let dest: Vec<u32> = pool_rows[..n].to_vec();
                fe_tq::kern::REF_KERNEL.store(true, Relaxed);
                ex.dyn_exec = false;
                ex.run(&xq, &dx, c.r, &c.picks, &mut y2);
                for (tq, dynx) in [(false, true), (true, false)] {
                    fe_tq::kern::REF_KERNEL.store(tq, Relaxed);
                    ex.dyn_exec = dynx;
                    y3.fill(f32::NAN);
                    ex.run_rec(&rec, ld, c.r, &c.picks, &mut y3, Some(&dest));
                    for (i, &d) in dest.iter().enumerate() {
                        for j in 0..HID {
                            nr += 1;
                            if y3[d as usize * HID + j].to_bits() != y2[i * HID + j].to_bits() {
                                br += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    fe_tq::kern::REF_KERNEL.store(false, Relaxed);
    ex.dyn_exec = true;
    println!("run_rec (mailbox records, scattered destination rows; new and old path) against the old executor: {nr} values, {br} differ");
    be += br;
    ne += nr;
    // run_chain (glm53-tail GLM_TQ_CHAIN): every call of a pass as one chain (handed over at random moments, two in flight),
    // each call into its own buffer at scattered rows; plain, with FE_TQ_XSTEAL and with FE_TQ_XPF; against the old executor
    struct TSrc {
        calls: Vec<Option<ChainCall>>,
        next: usize,
        done: Vec<bool>,
        rng: Rng,
    }
    impl ChainSrc for TSrc {
        fn poll(&mut self) -> ChainPoll {
            if self.next >= self.calls.len() {
                return ChainPoll::End;
            }
            if self.rng.next() % 4 == 0 {
                return ChainPoll::NotYet;
            }
            self.next += 1;
            ChainPoll::Ready(self.calls[self.next - 1].take().unwrap())
        }
        fn done(&mut self, i: usize, _bytes: u64, _experts: usize) {
            assert!(!self.done[i] && self.done[..i].iter().all(|&d| d), "chain: call {i} reported out of order");
            self.done[i] = true;
        }
    }
    let (mut nc, mut bc) = (0u64, 0u64);
    for (xs_on, xpf_on) in [(false, false), (true, false), (false, true)] {
        ex.set_xsteal(xs_on);
        ex.set_xpf(xpf_on);
        for r in [1usize, 2, 3, 4, 8] {
            let calls = bed.pass(r, &mut rng);
            let mut refs: Vec<Vec<f32>> = Vec::new();
            let mut dests: Vec<Vec<u32>> = Vec::new();
            let mut outs: Vec<Vec<f32>> = Vec::new();
            fe_tq::kern::REF_KERNEL.store(true, Relaxed);
            ex.dyn_exec = false;
            for c in &calls {
                let n = out_rows(&c.picks);
                let mut y = vec![0f32; n.max(1) * HID];
                ex.run(&xq, &dx, c.r, &c.picks, &mut y);
                refs.push(y);
                let mut rows: Vec<u32> = (0..n as u32).collect();
                for i in (1..rows.len()).rev() {
                    rows.swap(i, (rng.next() % (i as u64 + 1)) as usize);
                }
                dests.push(rows);
                outs.push(vec![f32::NAN; n.max(1) * HID]);
            }
            fe_tq::kern::REF_KERNEL.store(false, Relaxed);
            ex.dyn_exec = true;
            let mut src = TSrc { calls: Vec::new(), next: 0, done: vec![false; calls.len()], rng: Rng(rng.next() | 1) };
            for (k, c) in calls.iter().enumerate() {
                src.calls.push(Some(ChainCall { rec: rec.as_ptr(), ld, r: c.r, picks: c.picks.clone(), out: outs[k].as_mut_ptr(), dest: Some(dests[k].clone()) }));
            }
            let tm = ex.run_chain(&mut src);
            assert!(src.done.iter().all(|&d| d) && tm.calls as usize == calls.len(), "chain: not every call reported done");
            for k in 0..calls.len() {
                for (i, &d) in dests[k].iter().enumerate() {
                    for j in 0..HID {
                        nc += 1;
                        if outs[k][d as usize * HID + j].to_bits() != refs[k][i * HID + j].to_bits() {
                            bc += 1;
                        }
                    }
                }
            }
        }
    }
    ex.set_xsteal(false);
    ex.set_xpf(false);
    println!("run_chain (a pass as one chain; plain, FE_TQ_XSTEAL, FE_TQ_XPF) against the old executor: {nc} values, {bc} differ");
    be += bc;
    ne += nc;
    println!("executor, new (in-node dynamic + new kernel) against old (1, 2, 4, 8 rows, 3 passes each, 75 calls a pass): {ne} values, {be} differ");
    println!("{}: kernel {n} values {bad} differ; executor {ne} values {be} differ", if bad == 0 && be == 0 { "BIT CHECK PASS" } else { "BIT CHECK FAILED" });
    Ok(())
}

fn main() -> Result<()> {
    let (cmd, a) = Args::parse()?;
    fe_tq::kern::init_from_env();
    match cmd.as_str() {
        "run" => run(&a),
        "kern" => kern(&a),
        "nodebw" => nodebw(&a),
        "check" => check(&a),
        _ => bail!("usage: tq-dec run|kern [--key value ...]"),
    }
}
