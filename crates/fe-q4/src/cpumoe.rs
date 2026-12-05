//! Recipe B: routed experts that are not on the card are computed on the CPU. The card side (this crate + fe-q4f)
//! keeps a resident subset of each layer's experts (Q4_RESIDENT), maps the route's expert ids to card slots (1024 +
//! expert for the others, which the card kernels skip) and talks to the CPU executor through one mailbox in pinned,
//! mapped host memory, the layout of fe-q4cpu's pool.rs (the CPU expert pool):
//!   writer: x[r][..2048] f32, items[j] = (row, expert, dest = j) for the CPU items in row-major order, layer,
//!   n_rows, n_items, then seq = next value (release). Workers: y[dest][..2048] bf16, then done = seq (release).
//! Decode / verify rows (<= 32 a call): the card's stream is the writer (copy, q4f_off_items, cuStreamWriteValue32)
//! and waits with cuStreamWaitValue32(done == seq) before the combine, which reads y in place. Prompt rows: the
//! engine thread is the writer, in pieces of <= 64 rows, while the card runs the resident groups.
//!
//! Executors: [`RefWorker`] (scalar f32 reference, here, for checks of the card side) or fe-q4cpu's pool (feature
//! later). Both obey the protocol above, so the card side does not know which one runs.
use anyhow::{ensure, Result};
use fe_cuda::{DevPtr, HostBuffer};
use fe_fp4::st::Checkpoint;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Arc;

pub const D: usize = 2048;
pub const F: usize = 512;
pub const TOPK: usize = 8;
/// ids at or above this are CPU items: expert = id - CPU_ID
pub const CPU_ID: i32 = 1024;
pub use fe_q4cpu::pool::{Item, Mailbox, Placement, ITEMS_MAX, ROWS_MAX};

/// The pinned, mapped mailbox and the call counter.
pub struct CpuSide {
    buf: HostBuffer<u8>,
    pub seq: u32,
    worker: Option<Worker>,
    /// the two-piece wavefront's in-flight jobs: their item lists live here until the next submit of the same set
    jobs: [Vec<Item>; 2],
}

enum Worker {
    Ref(RefWorker),
    Pool(Arc<fe_q4cpu::pool::CpuMoe>, Vec<std::thread::JoinHandle<()>>),
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Worker::Pool(p, hs) = self {
            p.stop();
            for h in hs.drain(..) {
                let _ = h.join();
            }
        }
    }
}

impl CpuSide {
    /// The mailbox with its executor: Q4_CPU_EXEC=pool (default: fe-q4cpu's NUMA pool, Q4_CPU_CORES workers a node
    /// [4], Q4_CPU_SKIP cpus never used) or ref (the scalar reference here). `res[l]`: trunk layer l's card experts;
    /// `place`: the placement file (None: CPU experts spread over the nodes by id). `q` / `s`: the device rcp.
    #[allow(clippy::too_many_arguments)]
    pub fn start(dir: &std::path::Path, ck: &Checkpoint, lm: &str, res: &[Vec<usize>], ne: usize, place: Option<Placement>,
        q: Option<&fe_q4f::Q4f>, s: &fe_cuda::Stream) -> Result<(CpuSide, String)> {
        let mut cs = CpuSide::new()?;
        let off: Vec<Vec<usize>> = res.iter().map(|r| (0..ne).filter(|e| !r.contains(e)).collect()).collect();
        let exec = std::env::var("Q4_CPU_EXEC").unwrap_or_else(|_| "pool".into());
        let what = if exec == "ref" {
            let ex = Arc::new(RefCpuMoe::load(ck, lm, &off)?);
            cs.worker = Some(Worker::Ref(RefWorker::start(ex, cs.mb_addr())?));
            "reference executor".to_string()
        } else {
            let nodes = fe_q4cpu::numa::nodes();
            let place = match place {
                Some(p) => p,
                None => Placement { layers: res.len(), node: (0..res.len() * 256).map(|i| if res[i / 256].contains(&(i % 256)) { -1 }
                    else { ((i % 256) % nodes) as i8 }).collect() },
            };
            let q = q.ok_or_else(|| anyhow::anyhow!("CPU experts: the device rcp needs the q4f kernels"))?;
            let sck = fe_q4cpu::st::Checkpoint::open(dir)?;
            let tab = fe_q4cpu::pool::rcp_table(&sck, &place, &mut |xs| q.rcp_values(s, xs))?;
            let cores = std::env::var("Q4_CPU_CORES").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
            let skip: Vec<usize> = std::env::var("Q4_CPU_SKIP").unwrap_or_default().split(',').filter_map(|v| v.trim().parse().ok()).collect();
            let pool = Arc::new(fe_q4cpu::pool::CpuMoe::load(dir, place, Some(&tab), cores, &skip)?);
            let nw = pool.workers.len();
            let hs = pool.start(cs.buf.as_mut_ptr() as *mut Mailbox);
            cs.worker = Some(Worker::Pool(pool, hs));
            format!("fe-q4cpu pool, {nw} workers on {nodes} nodes")
        };
        Ok((cs, what))
    }
    /// A bare mailbox (an external executor is started on [`CpuSide::mb_addr`]).
    pub fn new() -> Result<CpuSide> {
        let n = std::mem::size_of::<Mailbox>();
        let mut buf = HostBuffer::<u8>::alloc(n)?;
        ensure!(buf.as_ptr() as usize % 4096 == 0, "mailbox not page-aligned");
        buf.as_mut_slice().fill(0);
        Ok(CpuSide { buf, seq: 0, worker: None, jobs: [vec![], vec![]] })
    }
    pub fn mb_addr(&self) -> usize {
        self.buf.as_ptr() as usize
    }
    fn mb(&self) -> &Mailbox {
        unsafe { &*(self.buf.as_ptr() as *const Mailbox) }
    }
    fn dev_at(&self, off: usize) -> DevPtr {
        self.buf.dev().byte_add(off)
    }
    fn next_seq(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        self.seq
    }
    /// The next call made by a card's stream (decode / verify rows of trunk layer `layer`).
    pub fn dev_call(&mut self, layer: usize) -> fe_q4f::Offload {
        let seq = self.next_seq();
        fe_q4f::Offload { seq_p: self.dev_at(std::mem::offset_of!(Mailbox, seq)), done_p: self.dev_at(std::mem::offset_of!(Mailbox, done)),
            hdr: self.dev_at(std::mem::offset_of!(Mailbox, layer)), items: self.dev_at(std::mem::offset_of!(Mailbox, items)),
            x: self.dev_at(std::mem::offset_of!(Mailbox, x)), y: self.dev_at(std::mem::offset_of!(Mailbox, y)), layer: layer as u32, seq }
    }
    /// Host-driven calls (prompt rows): `ids` [rows][8] (CPU items = 1024 + expert, others < 1024 or -1), `x`
    /// [rows][2048]; the j-th CPU item's bf16 output goes to y[j * 2048 ..]. Pieces of <= 64 rows; waits for each.
    /// Non-blocking host call (the pool's whole-piece job, Q4_WAVE): as [`host_run`], but returns at once with the
    /// job's seq (None without the pool's job path; 0 = no CPU items). The last worker stores the seq into `flag` (pinned,
    /// mapped) after every y row is written, for a cuStreamWaitValue32 on the card. `set` (0 / 1) keeps the item list
    /// alive until the next submit of that set; x and y must stay valid until [`host_wait`] says done. One job in flight.
    pub fn host_submit(&mut self, set: usize, layer: usize, rows: usize, x: *const f32, ids: &[i32], y: *mut u16, y_len: usize,
        flag: *const std::sync::atomic::AtomicU32) -> Result<Option<u32>> {
        let Some(Worker::Pool(p, _)) = &self.worker else { return Ok(None) };
        if std::env::var("Q4_CPU_JOB").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        ensure!(rows <= u16::MAX as usize + 1, "host_submit: {rows} rows");
        let items = &mut self.jobs[set];
        items.clear();
        for r in 0..rows {
            for k in 0..TOPK {
                let e = ids[r * TOPK + k];
                if e >= CPU_ID {
                    let j = items.len();
                    items.push(Item { row: r as u16, expert: (e - CPU_ID) as u16, dest: j as u32 });
                }
            }
        }
        if items.is_empty() {
            return Ok(Some(0));
        }
        ensure!(y_len >= items.len() * D, "host_submit: y holds {} rows, {} items", y_len / D, items.len());
        Ok(Some(p.submit_flag(fe_q4cpu::pool::Job { layer, x, n_rows: rows, items: items.as_ptr(), n_items: items.len(), y }, flag)))
    }

    /// Wait for a [`host_submit`] job (0: nothing to wait for).
    pub fn host_wait(&self, seq: u32) {
        if let (Some(Worker::Pool(p, _)), true) = (&self.worker, seq != 0) {
            p.wait(seq);
        }
    }

    pub fn host_run(&mut self, layer: usize, rows: usize, x: &[f32], ids: &[i32], y: &mut [u16]) -> Result<()> {
        // fe-q4cpu's pool takes the whole piece as one job (each RAM expert's weights read once a piece); the
        // reference executor and Q4_CPU_JOB=0 keep the 64-row mailbox batches. Same items, same dest order, same bits.
        if let Some(Worker::Pool(p, _)) = &self.worker {
            if std::env::var("Q4_CPU_JOB").map_or(true, |v| v != "0") {
                ensure!(rows <= u16::MAX as usize + 1 && x.len() >= rows * D, "host_run: {rows} rows");
                let mut items = Vec::with_capacity(rows * TOPK);
                for r in 0..rows {
                    for k in 0..TOPK {
                        let e = ids[r * TOPK + k];
                        if e >= CPU_ID {
                            let j = items.len();
                            items.push(Item { row: r as u16, expert: (e - CPU_ID) as u16, dest: j as u32 });
                        }
                    }
                }
                ensure!(y.len() >= items.len() * D, "host_run: y holds {} rows, {} items", y.len() / D, items.len());
                p.run(fe_q4cpu::pool::Job { layer, x: x.as_ptr(), n_rows: rows, items: items.as_ptr(), n_items: items.len(),
                    y: y.as_mut_ptr() });
                return Ok(());
            }
        }
        let mut j0 = 0;
        for r0 in (0..rows).step_by(ROWS_MAX) {
            let n = (rows - r0).min(ROWS_MAX);
            let seq = self.next_seq();
            let mb = unsafe { &mut *(self.buf.as_mut_ptr() as *mut Mailbox) };
            let mut j = 0;
            for r in 0..n {
                for k in 0..TOPK {
                    let e = ids[(r0 + r) * TOPK + k];
                    if e >= CPU_ID {
                        mb.items[j] = Item { row: r as u16, expert: (e - CPU_ID) as u16, dest: j as u32 };
                        j += 1;
                    }
                }
            }
            if j == 0 {
                continue;
            }
            for r in 0..n {
                mb.x[r].copy_from_slice(&x[(r0 + r) * D..(r0 + r + 1) * D]);
            }
            mb.layer = layer as u32;
            mb.n_rows = n as u32;
            mb.n_items = j as u32;
            mb.seq.store(seq, Release);
            let mut spins = 0u64;
            while mb.done.load(Acquire) != seq {
                spins += 1;
                if spins < 1 << 22 { std::hint::spin_loop() } else { std::thread::yield_now() }
            }
            for q in 0..j {
                y[(j0 + q) * D..(j0 + q + 1) * D].copy_from_slice(&mb.y[q]);
            }
            j0 += j;
        }
        Ok(())
    }
}

impl Drop for CpuSide {
    fn drop(&mut self) {
        // the worker reads the mailbox: stop it before the buffer goes
        self.worker.take();
    }
}

/// The reference executor's thread on a mailbox (pool.rs protocol).
pub struct RefWorker {
    stop: Arc<AtomicBool>,
    h: Option<std::thread::JoinHandle<()>>,
}

impl RefWorker {
    pub fn start(ex: Arc<RefCpuMoe>, mb: usize) -> Result<RefWorker> {
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let h = std::thread::Builder::new().name("q4-ref-moe".into()).spawn(move || {
            let mb = unsafe { &mut *(mb as *mut Mailbox) };
            let mut seen = mb.seq.load(Acquire);
            let mut idle = std::time::Instant::now();
            loop {
                let s = mb.seq.load(Acquire);
                if s == seen {
                    if st.load(Relaxed) {
                        return;
                    }
                    if idle.elapsed().as_millis() < 20 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                    continue;
                }
                seen = s;
                let (layer, n) = (mb.layer as usize, mb.n_items as usize);
                let items: Vec<Item> = mb.items[..n].to_vec();
                let x = &mb.x;
                let outs: Vec<(usize, Vec<u16>)> = items.par_iter().map(|it| {
                    let mut o = vec![0f32; D];
                    ex.one(layer, it.expert as usize, &x[it.row as usize], &mut o);
                    (it.dest as usize, o.iter().map(|&v| (bf16r(v).to_bits() >> 16) as u16).collect())
                }).collect();
                for (d, o) in outs {
                    mb.y[d].copy_from_slice(&o);
                }
                mb.done.store(s, Release);
                idle = std::time::Instant::now();
            }
        })?;
        Ok(RefWorker { stop, h: Some(h) })
    }
}

impl Drop for RefWorker {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(h) = self.h.take() {
            let _ = h.join();
        }
    }
}

// ---- reference executor ------------------------------------------------------------------------------------------

const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

pub fn e4m3_to_f32(b: u8) -> f32 {
    let b = b as u32;
    let e = (b >> 3) & 15;
    let m = b & 7;
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}

/// f32 -> e4m3, round to nearest even, saturating at 448.
pub fn to_e4m3(x: f32) -> u8 {
    let s = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return 0x7f;
    }
    if a >= 448.0 {
        return s | 0x7e;
    }
    // codes 0..=0x7e are increasing in value: nearest, ties to the even code
    let (mut lo, mut hi) = (0u8, 0x7eu8);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if e4m3_to_f32(mid) <= a { lo = mid } else { hi = mid }
    }
    let (vl, vh) = (e4m3_to_f32(lo), e4m3_to_f32(hi));
    let c = if a - vl < vh - a { lo } else if a - vl > vh - a { hi } else if lo % 2 == 0 { lo } else { hi };
    s | c
}

fn e2m1_rne(v: f32) -> f32 {
    let a = v.abs();
    let q = if a <= 0.25 { 0.0 } else if a < 0.75 { 0.5 } else if a <= 1.25 { 1.0 } else if a < 1.75 { 1.5 } else if a <= 2.5 { 2.0 }
        else if a < 3.5 { 3.0 } else if a <= 5.0 { 4.0 } else { 6.0 };
    if v < 0.0 { -q } else { q }
}

pub fn bf16r(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

/// NVFP4 activations of n values (n % 16 == 0), bf16-rounded first: (code values, block scale values)
fn quant(x: &[f32], g: f32) -> (Vec<f32>, Vec<f32>) {
    let n = x.len();
    let mut q = vec![0f32; n];
    let mut sv = vec![0f32; n / 16];
    for b in 0..n / 16 {
        let f: Vec<f32> = x[b * 16..b * 16 + 16].iter().map(|&v| bf16r(v)).collect();
        let amax = f.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = e4m3_to_f32(to_e4m3(g * (amax * (1.0 / 6.0))));
        let mul = if s != 0.0 { 1.0 / (s * (1.0 / g)) } else { 0.0 };
        for j in 0..16 {
            q[b * 16 + j] = e2m1_rne(f[j] * mul);
        }
        sv[b] = s;
    }
    (q, sv)
}

/// out[j] = sum_b (sum_i w[j][16 b + i] q[16 b + i]) sw[j][b] sa[b], NVFP4 rows of k values
fn gemv(codes: &[u8], scales: &[u8], rows: usize, k: usize, q: &[f32], sa: &[f32], out: &mut [f32]) {
    let (rb, sb) = (k / 2, k / 16);
    for j in 0..rows {
        let cr = &codes[j * rb..(j + 1) * rb];
        let sr = &scales[j * sb..(j + 1) * sb];
        let mut t = 0f32;
        for b in 0..sb {
            let mut acc = 0f32;
            for i in 0..8 {
                let byte = cr[b * 8 + i];
                acc += E2M1[(byte & 15) as usize] * q[b * 16 + 2 * i] + E2M1[(byte >> 4) as usize] * q[b * 16 + 2 * i + 1];
            }
            t += acc * (e4m3_to_f32(sr[b]) * sa[b]);
        }
        out[j] = t;
    }
}

struct RefEx {
    gu_c: Vec<u8>,
    gu_s: Vec<u8>,
    dn_c: Vec<u8>,
    dn_s: Vec<u8>,
    gs: [f32; 3],
    in_gu: f32,
    in_dn: f32,
}

/// Reference CPU experts: the experts of each layer that are not on the card, read from the checkpoint.
pub struct RefCpuMoe {
    layers: Vec<std::collections::HashMap<usize, RefEx>>,
}

impl RefCpuMoe {
    /// `off[l]`: the experts of trunk layer l that are computed on the CPU.
    pub fn load(ck: &Checkpoint, lm: &str, off: &[Vec<usize>]) -> Result<RefCpuMoe> {
        let mode = std::env::var("Q4_EXPERT_INSCALE").unwrap_or_else(|_| "max".into());
        let mut layers = vec![];
        for (l, es) in off.iter().enumerate() {
            let pre = format!("{lm}.layers.{l}.mlp.experts");
            let v: Vec<(usize, RefEx)> = es.par_iter().map(|&e| -> Result<(usize, RefEx)> {
                let p = |m: &str, s: &str| format!("{pre}.{e}.{m}.{s}");
                let mut gu_c = ck.read(&p("gate_proj", "weight"))?;
                gu_c.extend_from_slice(&ck.read(&p("up_proj", "weight"))?);
                let mut gu_s = ck.read(&p("gate_proj", "weight_scale"))?;
                gu_s.extend_from_slice(&ck.read(&p("up_proj", "weight_scale"))?);
                let (dn_c, dn_s) = (ck.read(&p("down_proj", "weight"))?, ck.read(&p("down_proj", "weight_scale"))?);
                ensure!(gu_c.len() == 2 * F * D / 2 && dn_c.len() == D * F / 2, "{pre}.{e}: NVFP4 sizes");
                let gs = [ck.scalar(&p("gate_proj", "weight_scale_2"))?, ck.scalar(&p("up_proj", "weight_scale_2"))?,
                    ck.scalar(&p("down_proj", "weight_scale_2"))?];
                let (ig, iu) = (ck.scalar(&p("gate_proj", "input_scale"))?, ck.scalar(&p("up_proj", "input_scale"))?);
                let in_gu = match mode.as_str() { "gate" => ig, "up" => iu, _ => ig.max(iu) };
                Ok((e, RefEx { gu_c, gu_s, dn_c, dn_s, gs, in_gu, in_dn: ck.scalar(&p("down_proj", "input_scale"))? }))
            }).collect::<Result<_>>()?;
            layers.push(v.into_iter().collect());
        }
        Ok(RefCpuMoe { layers })
    }

    /// Expert `e` of trunk layer `layer` on one row (y before the routing weight).
    pub fn one(&self, layer: usize, e: usize, x: &[f32], y: &mut [f32]) {
        let ex = self.layers[layer].get(&e).unwrap_or_else(|| panic!("ref cpu moe: layer {layer} expert {e} not loaded"));
        Self::one_ex(x, ex, y)
    }

    fn one_ex(x: &[f32], ex: &RefEx, y: &mut [f32]) {
        let (q, sa) = quant(x, 1.0 / ex.in_gu);
        let mut h = vec![0f32; 2 * F];
        gemv(&ex.gu_c, &ex.gu_s, 2 * F, D, &q, &sa, &mut h);
        let mut a = vec![0f32; F];
        for j in 0..F {
            let hg = bf16r(h[j] * (ex.in_gu * ex.gs[0]));
            let hu = bf16r(h[F + j] * (ex.in_gu * ex.gs[1]));
            a[j] = hg / (1.0 + (-hg).exp()) * hu;
        }
        let (q2, s2) = quant(&a, 1.0 / ex.in_dn);
        gemv(&ex.dn_c, &ex.dn_s, D, F, &q2, &s2, y);
        let al = ex.in_dn * ex.gs[2];
        for v in y.iter_mut() {
            *v *= al;
        }
    }
}
