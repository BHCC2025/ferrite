//! The batched t-format kernel (prompt path): bit check against the per-row kernel and timing (measurement tool).
//!
//!   tq-batch check   real experts of the test pack, all nine formats: batched expert (kbat) vs the serial per-row
//!                    expert (kern::Serial, 8 rows a call) and the scalar reference (spec) for many row counts; then
//!                    the striped prompt executor (pexec) vs the decode executor (exec) on the same store
//!   tq-batch peak    register-only loop of the kernel's instruction mix on one core (the per-core ceiling)
//!   tq-batch core    one core, whole experts of one format: batched vs per-row kernel for row counts 16-1024
//!   tq-batch layer   the prompt executor on a striped store over N nodes, real routing of a layer (pick rates of
//!                    the model index), window of W rows
use anyhow::{Context, Result, bail};
use fe_tq::exec::{Exec, Pick, Placement, Src, Store, now_ns};
use fe_tq::kbat::{Geo, OB, Tile, gemm, mode, prep};
use fe_tq::kern::{Act, ExpertParts, MatRows, Serial, quant_block, silu_mul};
use fe_tq::mem::{ABuf, Arena};
use fe_tq::model::{Entry, blob_layout, read_layer, read_pack};
use fe_tq::pexec::{PExec, PJob};
use fe_tq::pool::{Pool, Topo, pin};
use fe_tq::{Fmt, HID, INTER, RMAX, spec};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const MAC_EXPERT: f64 = 3.0 * (HID * INTER) as f64;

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
        let cmd = it.next().context("usage: tq-batch check|peak|core|layer [--key value ...]")?;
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
    fn nums(&self, k: &str, d: &str) -> Vec<usize> {
        self.list(k, d).iter().map(|s| s.parse().expect("number")).collect()
    }
}

/// One expert as three contiguous (q, meta) parts in memory touched by the calling thread.
struct Blob {
    fmt: Fmt,
    q: [ABuf<u8>; 3],
    meta: [ABuf<u8>; 3],
}

impl Blob {
    fn read(f: &File, e: &Entry, fmt: Fmt) -> Result<Blob> {
        let lay = blob_layout(e.fmt);
        let mut q: Vec<ABuf<u8>> = Vec::new();
        let mut meta: Vec<ABuf<u8>> = Vec::new();
        for t in 0..3 {
            let (rows, nsb) = if t < 2 { (INTER, HID / 256) } else { (HID, INTER / 256) };
            let mut src = vec![0u8; rows * nsb * e.fmt.q_sb()];
            f.read_exact_at(&mut src, e.offset + lay[t].0 as u64)?;
            let mut qb = ABuf::<u8>::new(rows * nsb * fmt.q_sb() + 64);
            for (d, c) in qb.as_mut_slice().chunks_exact_mut(fmt.q_sb()).zip(src.chunks_exact(e.fmt.q_sb())) {
                d.copy_from_slice(&c[..fmt.q_sb()]);
            }
            let mut mb = ABuf::<u8>::new(rows * nsb * fmt.meta_sb() + 64);
            f.read_exact_at(&mut mb.as_mut_slice()[..rows * nsb * fmt.meta_sb()], e.offset + lay[t].1 as u64)?;
            q.push(qb);
            meta.push(mb);
        }
        let mut qi = q.into_iter();
        let mut mi = meta.into_iter();
        Ok(Blob { fmt, q: [qi.next().unwrap(), qi.next().unwrap(), qi.next().unwrap()], meta: [mi.next().unwrap(), mi.next().unwrap(), mi.next().unwrap()] })
    }
    fn parts(&self) -> ExpertParts {
        ExpertParts { fmt: self.fmt, q: [self.q[0].ptr(), self.q[1].ptr(), self.q[2].ptr()], meta: [self.meta[0].ptr(), self.meta[1].ptr(), self.meta[2].ptr()] }
    }
}

/// `m` activation rows: Gaussian with row scales over 4 decades, every 7th row with one block of zeros; returns the
/// int8 codes and steps (ARITH.md section 1).
fn make_rows(rng: &mut Rng, m: usize) -> (Vec<i8>, Vec<f32>) {
    let nsb = HID / 256;
    let mut xq = vec![0i8; m * HID];
    let mut dx = vec![0f32; m * nsb];
    let mut v = vec![0f32; HID];
    for r in 0..m {
        let sc = 10f32.powf((rng.unit() * 4.0 - 2.0) as f32);
        for x in v.iter_mut() {
            *x = rng.gauss() * sc;
        }
        if r % 7 == 3 {
            let b = (r / 7) % nsb;
            v[b * 256..b * 256 + 256].fill(0.0);
        }
        for s in 0..nsb {
            dx[r * nsb + s] = unsafe { quant_block(v.as_ptr().add(s * 256), xq.as_mut_ptr().add(r * HID + s * 256)) };
        }
    }
    (xq, dx)
}

/// Scratch of the single-thread batched expert.
struct BScratch {
    tile: Tile,
    xu: ABuf<u8>,
    g: ABuf<f32>,
    u: ABuf<f32>,
    h: ABuf<f32>,
    hu: ABuf<u8>,
    hd: ABuf<f32>,
    t_unpack: u64,
}

impl BScratch {
    fn new(max_m: usize) -> BScratch {
        BScratch {
            tile: Tile::new(OB, HID / 256),
            xu: ABuf::new(3 * max_m * HID),
            g: ABuf::new(max_m * INTER),
            u: ABuf::new(max_m * INTER),
            h: ABuf::new(max_m * INTER),
            hu: ABuf::new(3 * max_m * INTER),
            hd: ABuf::new(max_m * INTER / 256),
            t_unpack: 0,
        }
    }
}

/// One whole expert on the calling thread with the batched kernel for `m` rows: y `[m][HID]`; h left in `sc.h`.
fn batch_expert(e: &ExpertParts, xq: &[i8], dx: &[f32], m: usize, sc: &mut BScratch, y: *mut f32) {
    let (ng, nd) = (HID / 256, INTER / 256);
    let lay = mode(e.fmt).0 as usize;
    let xl = |l: usize, r: usize| unsafe { sc.xu.ptr().add((l * m + r) * HID) };
    for r in 0..m {
        unsafe { prep(xq.as_ptr().add(r * HID), ng, [xl(0, r), xl(1, r), xl(2, r)]) };
    }
    let xs: Vec<*const u8> = (0..m).map(|r| xl(lay, r) as *const u8).collect();
    let ds: Vec<*const f32> = (0..m).map(|r| unsafe { dx.as_ptr().add(r * ng) }).collect();
    let (qs, ms) = (e.fmt.q_sb(), e.fmt.meta_sb());
    for (mi, dst) in [(0usize, sc.g.ptr()), (1, sc.u.ptr())] {
        let os: Vec<*mut f32> = (0..m).map(|r| unsafe { dst.add(r * INTER) }).collect();
        for blk in 0..INTER / OB {
            let t0 = now_ns();
            let mr = unsafe { MatRows { q: e.q[mi].add(blk * OB * ng * qs), meta: e.meta[mi].add(blk * OB * ng * ms), rows: OB, nsb: ng } };
            sc.tile.unpack(e.fmt, &mr);
            sc.t_unpack += now_ns() - t0;
            gemm(&sc.tile, &xs, &ds, &os, Geo::rows(blk * OB));
        }
    }
    unsafe {
        silu_mul(sc.g.ptr(), sc.u.ptr(), sc.h.ptr(), m * INTER);
        let mut tmp = [0i8; 256];
        for r in 0..m {
            for s in 0..nd {
                *sc.hd.ptr().add(r * nd + s) = quant_block(sc.h.ptr().add(r * INTER + s * 256), tmp.as_mut_ptr());
                prep(tmp.as_ptr(), 1, [0, 1, 2].map(|l| sc.hu.ptr().add((l * m + r) * INTER + s * 256)));
            }
        }
    }
    let hs: Vec<*const u8> = (0..m).map(|r| unsafe { sc.hu.ptr().add((lay * m + r) * INTER) as *const u8 }).collect();
    let hds: Vec<*const f32> = (0..m).map(|r| unsafe { sc.hd.ptr().add(r * nd) as *const f32 }).collect();
    let os: Vec<*mut f32> = (0..m).map(|r| unsafe { y.add(r * HID) }).collect();
    for blk in 0..HID / OB {
        let t0 = now_ns();
        let mr = unsafe { MatRows { q: e.q[2].add(blk * OB * nd * qs), meta: e.meta[2].add(blk * OB * nd * ms), rows: OB, nsb: nd } };
        sc.tile.unpack(e.fmt, &mr);
        sc.t_unpack += now_ns() - t0;
        gemm(&sc.tile, &hs, &hds, &os, Geo::rows(blk * OB));
    }
}

/// The per-row (decode) kernel on the same rows, 8 rows a call: y `[m][HID]`, h `[m][INTER]`.
fn serial_expert(e: &ExpertParts, xq: &[i8], dx: &[f32], m: usize, ser: &mut Serial, act: &mut Act, y: &mut [f32], h: Option<&mut [f32]>) {
    let nsb = HID / 256;
    let mut hh = h;
    let mut r = 0;
    while r < m {
        let k = (m - r).min(RMAX);
        act.set_codes(&xq[r * HID..(r + k) * HID], &dx[r * nsb..(r + k) * nsb], k);
        let ar = act.rows(((1u16 << k) - 1) as u8);
        unsafe { ser.run(e, &ar, k, y.as_mut_ptr().add(r * HID)) };
        if let Some(h) = hh.as_deref_mut() {
            h[r * INTER..(r + k) * INTER].copy_from_slice(&ser.h.as_slice()[..k * INTER]);
        }
        r += k;
    }
}

fn diff(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn pack_list(a: &Args) -> Result<(PathBuf, Vec<(Fmt, Fmt, Entry)>)> {
    let pack = PathBuf::from(a.get("pack", "pack"));
    let per = a.num("per", 2) as usize;
    let mut v = Vec::new();
    for (f, list) in read_pack(&pack.join("pack.json"))? {
        for e in list.iter().take(per) {
            v.push((f, f, e.clone()));
        }
        // t2g16 / t2g32 from the low two bit planes of t3g16 / t3g32 blobs
        if f.bits == 3 && f.group != 8 {
            for e in list.iter().skip(per).take(per) {
                v.push((f, Fmt { bits: 2, group: f.group }, e.clone()));
            }
        }
    }
    Ok((pack, v))
}

fn check(a: &Args) -> Result<()> {
    let (pack, list) = pack_list(a)?;
    let ms = a.nums("ms", "1,2,3,5,6,7,8,13,16,31,64,100,257");
    let nspec = a.num("spec-rows", 2) as usize;
    let mmax = *ms.iter().max().unwrap();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let (xq, dx) = make_rows(&mut rng, mmax);
    let nsb = HID / 256;
    let mut sc = BScratch::new(mmax);
    let mut ser = Serial::new();
    let mut act = Act::new(HID);
    let (mut tot, mut bad) = (0usize, 0usize);
    let mut files: HashMap<String, File> = HashMap::new();
    for (src, fmt, e) in &list {
        let fname = format!("{}.bin", src.tag());
        if !files.contains_key(&fname) {
            files.insert(fname.clone(), File::open(pack.join(&fname))?);
        }
        let b = Blob::read(&files[&fname], e, *fmt)?;
        let p = b.parts();
        // reference: the per-row kernel on all rows
        let mut yr = vec![0f32; mmax * HID];
        let mut hr = vec![0f32; mmax * INTER];
        serial_expert(&p, &xq, &dx, mmax, &mut ser, &mut act, &mut yr, Some(&mut hr));
        // scalar reference on the first rows
        let xr: Vec<&[i8]> = (0..nspec).map(|r| &xq[r * HID..(r + 1) * HID]).collect();
        let dr: Vec<&[f32]> = (0..nspec).map(|r| &dx[r * nsb..(r + 1) * nsb]).collect();
        let qv: Vec<&[u8]> = (0..3).map(|t| b.q[t].as_slice()).collect();
        let mv: Vec<&[u8]> = (0..3).map(|t| b.meta[t].as_slice()).collect();
        let (hs, ys) = spec::expert(*fmt, [qv[0], qv[1], qv[2]], [mv[0], mv[1], mv[2]], &xr, &dr);
        let mut spec_bad = 0;
        for r in 0..nspec {
            spec_bad += diff(&ys[r], &yr[r * HID..(r + 1) * HID]) + diff(&hs[r], &hr[r * INTER..(r + 1) * INTER]);
        }
        // batched: the first m rows, and m rows taken from the end (other neighbours in the register tile)
        let mut line = format!("{} expert {:3} ({}): spec rows {nspec} diff {spec_bad}; batched", fmt.tag(), e.expert, src.tag());
        let mut yb = vec![0f32; mmax * HID];
        for &m in &ms {
            let mut d = 0;
            for start in [0, mmax - m] {
                batch_expert(&p, &xq[start * HID..], &dx[start * nsb..], m, &mut sc, yb.as_mut_ptr());
                d += diff(&yb[..m * HID], &yr[start * HID..(start + m) * HID]);
                d += diff(&sc.h.as_slice()[..m * INTER], &hr[start * INTER..(start + m) * INTER]);
                tot += m * (HID + INTER);
            }
            bad += d;
            line += &format!(" m{m}:{d}");
        }
        bad += spec_bad;
        tot += nspec * (HID + INTER);
        println!("{line}");
    }
    println!("KERNEL: {tot} values compared, {bad} differ");
    // executor: striped store of the same experts, prompt executor vs decode executor
    let topo = Topo::detect();
    let pool = Pool::new(&topo.flat(), Duration::from_millis(50));
    let mut pool = pool;
    let mut fl: Vec<File> = Vec::new();
    let mut srcs = Vec::new();
    let mut tags: Vec<String> = Vec::new();
    for (src, fmt, e) in &list {
        let fname = format!("{}.bin", src.tag());
        let fi = match tags.iter().position(|t| *t == fname) {
            Some(i) => i,
            None => {
                tags.push(fname.clone());
                fl.push(File::open(pack.join(&fname))?);
                fl.len() - 1
            }
        };
        srcs.push(Src { file: fi, offset: e.offset, src: *src, fmt: *fmt, node: 0 });
    }
    let store = Store::load(&mut pool, &topo, Placement::Striped, &fl, &srcs, true)?;
    let ne = srcs.len();
    // a window of rows, every row picks 8 random experts (distinct)
    let n = a.num("window", 300) as usize;
    let (wq, wd) = make_rows(&mut rng, n);
    let mut picks: Vec<Vec<u32>> = Vec::new();
    for _ in 0..n {
        let mut s: Vec<u32> = Vec::new();
        while s.len() < 8.min(ne) {
            let e = (rng.next() % ne as u64) as u32;
            if !s.contains(&e) {
                s.push(e);
            }
        }
        picks.push(s);
    }
    let mut rows: Vec<u32> = Vec::new();
    let mut jobs: Vec<PJob> = Vec::new();
    for e in 0..ne as u32 {
        let r0 = rows.len() as u32;
        for (r, s) in picks.iter().enumerate() {
            if s.contains(&e) {
                rows.push(r as u32);
            }
        }
        let cnt = rows.len() as u32 - r0;
        if cnt > 0 {
            jobs.push(PJob { expert: e, r0, n: cnt, p0: r0 });
        }
    }
    let pairs = rows.len();
    let mut pe = PExec::new(topo.threads(), n, pairs, n);
    let mut outb = ABuf::<f32>::new(pairs * HID);
    let out = outb.as_mut_slice();
    let (pool2, store2) = {
        pe.run(&mut pool, &store, &wq, &wd, n, &jobs, &rows, out)?;
        (pool, store)
    };
    // decode executor, 8 rows a call, the same pairs
    let mut ex = Exec::new(pool2, store2);
    let mut refo = vec![0f32; pairs * HID];
    let mut r = 0;
    let mut tmp = vec![0f32; 64 * RMAX * HID];
    while r < n {
        let k = (n - r).min(RMAX);
        let mut pk: Vec<Pick> = Vec::new();
        for e in 0..ne as u32 {
            let mut mask = 0u8;
            for i in 0..k {
                if picks[r + i].contains(&e) {
                    mask |= 1 << i;
                }
            }
            if mask != 0 {
                pk.push(Pick { expert: e, rows: mask });
            }
        }
        ex.run(&wq[r * HID..(r + k) * HID], &wd[r * nsb..(r + k) * nsb], k, &pk, &mut tmp);
        // place each (pick, row) into the pair numbering of the jobs
        let mut o = 0;
        for p in &pk {
            let jb = jobs.iter().find(|j| j.expert == p.expert).unwrap();
            for i in 0..k {
                if p.rows >> i & 1 == 1 {
                    let row = (r + i) as u32;
                    let pos = rows[jb.r0 as usize..(jb.r0 + jb.n) as usize].iter().position(|&x| x == row).unwrap();
                    let pr = jb.p0 as usize + pos;
                    refo[pr * HID..(pr + 1) * HID].copy_from_slice(&tmp[o * HID..(o + 1) * HID]);
                    o += 1;
                }
            }
        }
        r += k;
    }
    let d = diff(out, &refo);
    println!("EXECUTOR: window {n} rows, {} experts, {pairs} pairs, {} values compared, {d} differ (prompt executor vs decode executor)", jobs.len(), pairs * HID);
    // the same window given as activation records (the cards' layout: codes, then the f32 steps; ld = HID + HID / 64)
    let ld = HID + HID / 64;
    let mut recb = ABuf::<u8>::new(n * ld);
    for r in 0..n {
        let rb = &mut recb.as_mut_slice()[r * ld..(r + 1) * ld];
        for (d, q) in rb[..HID].iter_mut().zip(&wq[r * HID..(r + 1) * HID]) {
            *d = *q as u8;
        }
        for (k, v) in wd[r * nsb..(r + 1) * nsb].iter().enumerate() {
            rb[HID + 4 * k..HID + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let mut outr = ABuf::<f32>::new(pairs * HID);
    let (pool3, store3) = ex.into_parts();
    let (mut pool3, store3) = (pool3, store3);
    unsafe { pe.run_rec(&mut pool3, &store3, recb.ptr(), ld, n, &jobs, &rows, outr.ptr(), pairs * HID)? };
    let d2 = diff(outr.as_slice(), &refo);
    println!("EXECUTOR (activation records, ld {ld}): {} values compared, {d2} differ", pairs * HID);
    let d = d + d2;
    if bad + d != 0 {
        bail!("BIT CHECK FAILED");
    }
    println!("BIT CHECK PASS");
    Ok(())
}

/// Mean of the kernel's reported clock of `cpu` (scaling_cur_freq, MHz) while `f` runs.
fn with_clock<T>(cpu: usize, f: impl FnOnce() -> T) -> (T, f64) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let s2 = stop.clone();
    let h = std::thread::spawn(move || {
        pin(cpu ^ 32);
        let (mut sum, mut n) = (0f64, 0f64);
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
        while !s2.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(100));
            if let Some(v) = std::fs::read_to_string(&path).ok().and_then(|x| x.trim().parse::<f64>().ok()) {
                sum += v / 1000.0;
                n += 1.0;
            }
        }
        if n > 0.0 { sum / n } else { 0.0 }
    });
    let r = f();
    stop.store(true, Ordering::Relaxed);
    (r, h.join().unwrap())
}

fn peak(a: &Args) -> Result<()> {
    let cpu = a.num("cpu", 16) as usize;
    pin(cpu);
    let iters = a.num("iters", 400_000_000) as usize / 8 * 8;
    let x = ABuf::<u8>::new(16384);
    let w = ABuf::<u8>::new(16384);
    use fe_tq::kbat::peak_tile;
    let tiles: [(&str, usize, unsafe fn(usize, *const u8, *const u8) -> i32); 7] = [
        ("6x2", 12, peak_tile::<6, 2>), ("4x3", 12, peak_tile::<4, 3>), ("3x4", 12, peak_tile::<3, 4>), ("2x6", 12, peak_tile::<2, 6>),
        ("1x12", 12, peak_tile::<1, 12>), ("2x7", 14, peak_tile::<2, 7>), ("1x14", 14, peak_tile::<1, 14>)];
    for (name, acc, f) in tiles {
        let t = Instant::now();
        let (r, mhz) = with_clock(cpu, || unsafe { f(iters, x.ptr(), w.ptr()) });
        let s = t.elapsed().as_secs_f64();
        let macs = iters as f64 * 4.0 * 8.0 * acc as f64;
        println!("tile {name:5}: {:.1} GMAC/s at {mhz:.0} MHz = {:.1} MAC/cycle (sum {r})", macs / s / 1e9, macs / s / (mhz * 1e6));
    }
    Ok(())
}

fn core(a: &Args) -> Result<()> {
    let cpu = a.num("cpu", 16) as usize;
    pin(cpu);
    let (pack, list) = pack_list(a)?;
    let fmts = a.list("fmts", "t2g8,t3g16,t3g32,t4g16");
    let ms = a.nums("ms", "8,16,32,64,128,256,512,1024");
    let nexp = a.num("experts", 4) as usize;
    let secs = a.num("ms-per-point", 1500) as f64 / 1000.0;
    let old = a.num("old", 1) != 0;
    let mmax = *ms.iter().max().unwrap();
    let mut rng = Rng(7);
    let (xq, dx) = make_rows(&mut rng, mmax);
    let mut sc = BScratch::new(mmax);
    let mut ser = Serial::new();
    let mut act = Act::new(HID);
    let mut y = vec![0f32; mmax * HID];
    println!("one core (cpu {cpu}), {nexp} experts a format cycled (weights from DRAM), per point ~{secs} s");
    for tag in &fmts {
        let f = Fmt::parse(tag).context("format")?;
        let mut blobs = Vec::new();
        let all: Vec<&(Fmt, Fmt, Entry)> = list.iter().filter(|(_, d, _)| *d == f).collect();
        // read more than the check list holds
        let src = all.first().map(|x| x.0).context("format not in the pack")?;
        let pl = read_pack(&pack.join("pack.json"))?;
        let ents = &pl.iter().find(|(g, _)| *g == src).unwrap().1;
        let file = File::open(pack.join(format!("{}.bin", src.tag())))?;
        for e in ents.iter().take(nexp) {
            blobs.push(Blob::read(&file, e, f)?);
        }
        for &m in &ms {
            for (name, batched) in [("batched", true), ("per-row", false)] {
                if !batched && !old {
                    continue;
                }
                let t = Instant::now();
                let mut n = 0usize;
                sc.t_unpack = 0;
                let ((), mhz) = with_clock(cpu, || {
                    while t.elapsed().as_secs_f64() < secs || n < nexp {
                        let p = blobs[n % nexp].parts();
                        if batched {
                            batch_expert(&p, &xq, &dx, m, &mut sc, y.as_mut_ptr());
                        } else {
                            serial_expert(&p, &xq, &dx, m, &mut ser, &mut act, &mut y, None);
                        }
                        n += 1;
                    }
                });
                let s = t.elapsed().as_secs_f64();
                let per = s / n as f64;
                let gm = MAC_EXPERT * m as f64 / per / 1e9;
                println!("{tag} m {m:5} {name:8}: {:8.3} ms/expert, {:8.0} expert-rows/s, {:6.1} GMAC/s, {mhz:.0} MHz, {:.1} MAC/cycle{}", per * 1e3, m as f64 / per, gm, gm * 1e3 / mhz,
                    if batched { format!(", unpack {:.1}%", sc.t_unpack as f64 / 1e9 / s * 100.0) } else { String::new() });
            }
        }
    }
    Ok(())
}

/// 8 distinct experts drawn with probability proportional to their pick rate.
fn draw8(w: &[f64], rng: &mut Rng) -> [usize; 8] {
    let mut keys: Vec<(f64, usize)> = w.iter().enumerate().map(|(i, p)| (-(rng.unit() + 1e-300).ln() / p.max(1e-9), i)).collect();
    keys.select_nth_unstable_by(7, |a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut o = [0usize; 8];
    for k in 0..8 {
        o[k] = keys[k].1;
    }
    o
}

fn layer(a: &Args) -> Result<()> {
    let model = PathBuf::from(a.get("model", "glm53-t-v1"));
    let l = a.num("layer", 40) as u32;
    let node_ids = a.nums("nodes", "0,1,2,3,4,5,6,7");
    let tpn = a.num("tpn", 4) as usize;
    let per = a.num("per", 6) as usize;
    let windows = a.nums("window", "512,1024,2048,4096");
    let reps = a.num("reps", 3) as usize;
    let old = a.num("old", 0) != 0;
    let smt = a.num("smt", 0) != 0;
    pin(a.num("main-cpu", 63) as usize);
    let full = Topo::detect();
    // --smt 1: both hardware threads of every core (sibling = cpu + 32 on this box)
    let topo = Topo {
        cpus: node_ids.iter().map(|&n| { let mut v = full.cpus[n][..tpn].to_vec(); if smt { v.extend(full.cpus[n][..tpn].iter().map(|c| c + 32)); } v }).collect(),
        ids: node_ids.iter().map(|&n| full.ids[n]).collect(),
    };
    let clk_cpu = topo.cpus[topo.nodes() / 2][1];
    let ents = read_layer(&model.join(format!("experts/L{l:02}.json")))?;
    let file = File::open(model.join(format!("experts/L{l:02}.bin")))?;
    // load up to `per` RAM experts of every format the layer has; every RAM expert of the layer runs as one of the
    // loaded experts of its format (aliases keep their own row lists, so the row counts are the real ones)
    let mut srcs = Vec::new();
    let mut loaded: HashMap<Fmt, Vec<u32>> = HashMap::new();
    for e in ents.iter().filter(|e| e.ram) {
        let v = loaded.entry(e.fmt).or_default();
        if v.len() < per {
            v.push(srcs.len() as u32);
            srcs.push(Src { file: 0, offset: e.offset, src: e.fmt, fmt: e.fmt, node: 0 });
        }
    }
    let mut alias: Vec<Option<u32>> = vec![None; ents.len()];
    let mut cnt: HashMap<Fmt, usize> = HashMap::new();
    for (i, e) in ents.iter().enumerate() {
        if e.ram {
            let c = cnt.entry(e.fmt).or_default();
            let v = &loaded[&e.fmt];
            alias[i] = Some(v[*c % v.len()]);
            *c += 1;
        }
    }
    let mut pool = Pool::new(&topo.flat(), Duration::from_millis(50));
    let t = Instant::now();
    let store = Store::load(&mut pool, &topo, Placement::Striped, &[file], &srcs, true)?;
    let picks: Vec<f64> = ents.iter().map(|e| e.picks).collect();
    let ram_pt: f64 = ents.iter().filter(|e| e.ram).map(|e| e.picks).sum();
    let mut fm: Vec<(String, usize)> = cnt.iter().map(|(f, n)| (f.tag(), *n)).collect();
    fm.sort();
    println!("layer {l}: {} RAM experts ({fm:?}), {} loaded ({:.2} GB) in {:.1} s; {} nodes x {tpn} threads; RAM picks per token (index) {ram_pt:.2}",
        alias.iter().filter(|a| a.is_some()).count(), srcs.len(), store.bytes as f64 / 1e9, t.elapsed().as_secs_f64(), topo.nodes());
    let mut rng = Rng(0x1234567);
    let wmax = *windows.iter().max().unwrap();
    let (xq, dx) = make_rows(&mut rng, wmax);
    let mut pe = PExec::new(topo.threads(), wmax, wmax * 8, wmax);
    let mut outb = ABuf::<f32>::new(wmax * 8 * HID);
    let out = outb.as_mut_slice();
    let mut ex_opt: Option<Exec> = None;
    let mut pool_opt = Some(pool);
    let mut store_opt = Some(store);
    for &w in &windows {
        // routing of the window: real pick rates of all 256 experts, RAM picks become jobs
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); ents.len()];
        for r in 0..w {
            for e in draw8(&picks, &mut rng) {
                if alias[e].is_some() {
                    lists[e].push(r as u32);
                }
            }
        }
        let mut rows = Vec::new();
        let mut jobs = Vec::new();
        let mut msz: Vec<usize> = Vec::new();
        for (e, li) in lists.iter().enumerate() {
            if !li.is_empty() {
                jobs.push(PJob { expert: alias[e].unwrap(), r0: rows.len() as u32, n: li.len() as u32, p0: rows.len() as u32 });
                rows.extend_from_slice(li);
                msz.push(li.len());
            }
        }
        msz.sort();
        let pairs = rows.len();
        let pct = |p: f64| msz[((msz.len() - 1) as f64 * p) as usize];
        let mut times = Vec::new();
        let mut mhz = 0.0;
        if let (Some(pool), Some(store)) = (pool_opt.as_mut(), store_opt.as_ref()) {
            let (r, m) = with_clock(clk_cpu, || -> Result<()> {
                for _ in 0..reps {
                    pe.run(pool, store, &xq, &dx, w, &jobs, &rows, out)?;
                    times.push(pe.last);
                }
                Ok(())
            });
            r?;
            mhz = m;
        }
        times.sort_by_key(|t| t.total);
        let b = times[times.len() / 2];
        let s = b.total as f64 / 1e9;
        let gmac = pairs as f64 * MAC_EXPERT / s / 1e9;
        println!("window {w:5}: {} jobs, {pairs} pairs ({:.2} a row), rows a job p10/p50/p90/max {}/{}/{}/{}: median of {reps} {:.1} ms (wake {:.2}, conv {:.1}, gate+up {:.1}, quant {:.1}, down {:.1}), \
            {:.0} pairs/s, {:.0} GMAC/s ({:.1} a thread, cpu {clk_cpu} at {mhz:.0} MHz), unpack {:.1}% of thread time; {:.0} window rows/s for this layer",
            jobs.len(), pairs as f64 / w as f64, pct(0.1), pct(0.5), pct(0.9), msz[msz.len() - 1], s * 1e3, b.wake as f64 / 1e6, b.conv as f64 / 1e6, (b.gate_up - b.conv) as f64 / 1e6,
            (b.quant - b.gate_up) as f64 / 1e6, (b.down - b.quant) as f64 / 1e6, pairs as f64 / s, gmac, gmac / topo.threads() as f64,
            b.unpack_ns as f64 / (b.unpack_ns + b.gemm_ns).max(1) as f64 * 100.0, w as f64 / s);
        println!("    quant loop a thread {:.2}-{:.2} ms, barrier-2 release after the last arrival {:.3} ms", b.q_min as f64 / 1e6, b.q_max as f64 / 1e6, b.b2_wait as f64 / 1e6);
        println!("    quant ms by thread (last call): {}", pe.q_threads.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "));
        if old {
            // the decode executor on the same window, 8 rows a call
            if ex_opt.is_none() {
                ex_opt = Some(Exec::new(pool_opt.take().unwrap(), store_opt.take().unwrap()));
            }
            let ex = ex_opt.as_mut().unwrap();
            let nsb = HID / 256;
            let mut tmp = vec![0f32; 64 * RMAX * HID];
            let t = Instant::now();
            let mut r = 0;
            while r < w {
                let k = (w - r).min(RMAX);
                let mut pk: Vec<Pick> = Vec::new();
                for jb in &jobs {
                    let mut mask = 0u8;
                    for &row in &rows[jb.r0 as usize..(jb.r0 + jb.n) as usize] {
                        if (row as usize) >= r && (row as usize) < r + k {
                            mask |= 1 << (row as usize - r);
                        }
                    }
                    if mask != 0 {
                        pk.push(Pick { expert: jb.expert, rows: mask });
                    }
                }
                ex.run(&xq[r * HID..(r + k) * HID], &dx[r * nsb..(r + k) * nsb], k, &pk, &mut tmp);
                r += k;
            }
            let s = t.elapsed().as_secs_f64();
            println!("window {w:5} decode executor (8 rows a call): {:.1} ms, {:.0} GMAC/s", s * 1e3, pairs as f64 * MAC_EXPERT / s / 1e9);
            // back for the next window
            let (p, st) = ex_opt.take().unwrap().into_parts();
            pool_opt = Some(p);
            store_opt = Some(st);
        }
    }
    let _ = Arena::new(1, false);
    Ok(())
}

fn micro(a: &Args) -> Result<()> {
    pin(a.num("cpu", 16) as usize);
    let n = a.num("blocks", 20000) as usize;
    let mut rng = Rng(3);
    let mut h = vec![0f32; n * 256];
    for v in h.iter_mut() {
        *v = rng.gauss();
    }
    let mut q = vec![0i8; n * 256];
    let o = ABuf::<u8>::new(3 * n * 256);
    let mut d = vec![0f32; n];
    for rep in 0..3 {
        let t = Instant::now();
        for b in 0..n {
            d[b] = unsafe { quant_block(h.as_ptr().add(b * 256), q.as_mut_ptr().add(b * 256)) };
        }
        let t1 = t.elapsed().as_secs_f64();
        let t = Instant::now();
        for b in 0..n {
            unsafe { prep(q.as_ptr().add(b * 256), 1, [0, 1, 2].map(|l| o.ptr().add((l * n + b) * 256))) };
        }
        let t2 = t.elapsed().as_secs_f64();
        println!("rep {rep}: quant_block {:.1} ns a block, prep {:.1} ns a block ({n} blocks; check {})", t1 / n as f64 * 1e9, t2 / n as f64 * 1e9, o.as_slice()[7] as u32 + d[3] as u32);
    }
    Ok(())
}

fn main() -> Result<()> {
    let (cmd, a) = Args::parse()?;
    match cmd.as_str() {
        "check" => check(&a),
        "peak" => peak(&a),
        "core" => core(&a),
        "layer" => layer(&a),
        "micro" => micro(&a),
        _ => bail!("unknown command {cmd}"),
    }
}
