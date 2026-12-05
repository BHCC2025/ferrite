//! The CPU side of Recipe B's MoE: RAM experts stored once on their NUMA node, one worker per physical core, a
//! mailbox in host memory the card writes (x rows + the CPU items of one layer) and reads back (y rows, bf16).
//!
//! Protocol (one layer at a time, any number of rows up to ROWS_MAX):
//!   writer (the card, or a host driver): x[r][0..2048] f32, items[i] = (row, expert, dest), layer, n_rows, n_items,
//!   then seq += 1 (release; from a kernel: st.release.sys after __threadfence_system).
//!   workers: see seq change, all run the same deterministic plan (below), write y[dest][0..2048] bf16, then the
//!   last one to finish stores done = seq (release). The card waits for done == seq (cuStreamWaitValue32) and reads y.
//! Plan: items grouped by expert (an expert's rows go through it together, rows in item order); each expert runs
//! on its node's workers. A node with k experts and c workers gives each expert max(1, c / k) workers (gate / up
//! rows and down columns split between them, a per-expert counter between the two halves); experts beyond that go
//! to the least loaded worker of the node (rows as the cost). Every output value is computed by one worker with the
//! fixed arithmetic of crate::kern, so the result does not depend on the plan, the rows next to it or timing.
use crate::kern::{self, ExpertCpu, Scratch};
use crate::pack::{D, EXPERT_BYTES, F};
use crate::{numa, st};
use anyhow::Result;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
use std::sync::Arc;

pub const ROWS_MAX: usize = 64;
pub const ITEMS_MAX: usize = ROWS_MAX * 8;
pub const NE: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Item {
    pub row: u16,
    pub expert: u16,
    /// y row index this item's output goes to (e.g. row * 8 + slot)
    pub dest: u32,
}

/// Host-memory mailbox (allocate it pinned + mapped so a kernel can write it; plain memory for host drivers).
#[repr(C, align(4096))]
pub struct Mailbox {
    pub seq: AtomicU32,
    _p0: [u32; 15],
    pub done: AtomicU32,
    _p1: [u32; 15],
    pub layer: u32,
    pub n_rows: u32,
    pub n_items: u32,
    _p2: [u32; 13],
    pub items: [Item; ITEMS_MAX],
    pub x: [[f32; D]; ROWS_MAX],
    pub y: [[u16; D]; ITEMS_MAX],
}

impl Mailbox {
    /// A zeroed mailbox on the heap (host drivers / tests).
    pub fn boxed() -> Box<Mailbox> {
        unsafe {
            let l = std::alloc::Layout::new::<Mailbox>();
            Box::from_raw(std::alloc::alloc_zeroed(l) as *mut Mailbox)
        }
    }
}

impl Mailbox {
    /// Byte offsets of the fields a kernel writes / reads: (seq, done, hdr = layer, items, x, y).
    pub fn offsets() -> [usize; 6] {
        [std::mem::offset_of!(Mailbox, seq), std::mem::offset_of!(Mailbox, done), std::mem::offset_of!(Mailbox, layer),
            std::mem::offset_of!(Mailbox, items), std::mem::offset_of!(Mailbox, x), std::mem::offset_of!(Mailbox, y)]
    }
}

/// Where each routed expert lives: node[layer * 256 + e] = NUMA node, or -1 = on the card.
#[derive(Clone)]
pub struct Placement {
    pub layers: usize,
    pub node: Vec<i8>,
}

impl Placement {
    /// The Recipe B placement file, shared with the card side (fe-q4 Q4_RESIDENT):
    /// {"layers": [[card experts of layer 0], .. one list per layer], "node": [L * 256: -1 card, else NUMA node]}.
    /// "node" is optional: without it the RAM experts of each layer go round robin over the nodes. When both are
    /// given they must agree.
    pub fn load(path: &std::path::Path) -> Result<Placement> {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let lists = j["layers"].as_array().ok_or_else(|| anyhow::anyhow!("{}: \"layers\" must be a list of lists", path.display()))?;
        let layers = lists.len();
        let mut card = vec![false; layers * NE];
        for (l, v) in lists.iter().enumerate() {
            for e in v.as_array().ok_or_else(|| anyhow::anyhow!("{}: layer {l} is not a list", path.display()))? {
                let e = e.as_u64().filter(|&e| (e as usize) < NE).ok_or_else(|| anyhow::anyhow!("{}: layer {l}: bad expert", path.display()))?;
                card[l * NE + e as usize] = true;
            }
        }
        let nn = numa::nodes();
        let node: Vec<i8> = match j.get("node").and_then(|v| v.as_array()) {
            Some(a) => {
                anyhow::ensure!(a.len() == layers * NE, "{}: {} node entries for {layers} layers", path.display(), a.len());
                let node: Vec<i8> = a.iter().map(|v| v.as_i64().unwrap_or(-1) as i8).collect();
                anyhow::ensure!(node.iter().all(|&n| n >= -1 && (n as i64) < nn as i64), "{}: node out of range (0..{nn})", path.display());
                anyhow::ensure!(node.iter().zip(&card).all(|(&n, &c)| (n < 0) == c), "{}: node and layers disagree", path.display());
                node
            }
            None => {
                let mut node = vec![-1i8; layers * NE];
                for l in 0..layers {
                    let mut k = 0;
                    for e in 0..NE {
                        if !card[l * NE + e] {
                            node[l * NE + e] = (k % nn) as i8;
                            k += 1;
                        }
                    }
                }
                node
            }
        };
        Ok(Placement { layers, node })
    }
    /// The card-resident experts of a layer, in slot order (all 256 for layers past the placement, e.g. MTP).
    pub fn resident(&self, layer: usize) -> Vec<usize> {
        if layer >= self.layers {
            return (0..NE).collect();
        }
        (0..NE).filter(|&e| self.node[layer * NE + e] < 0).collect()
    }
}

/// The device rcp values every CPU expert of `place` needs (see quant::Rcp), from a batched device rcp function
/// (fe_q4f::Q4f::rcp_values), as a table keyed by the input's bits.
pub fn rcp_table(ck: &st::Checkpoint, place: &Placement, dev: &mut dyn FnMut(&[f32]) -> Result<Vec<f32>>)
    -> Result<std::collections::HashMap<u32, f32>> {
    let mut g = vec![6.0f32];
    for i in 0..place.layers * NE {
        if place.node[i] >= 0 {
            let src = crate::expert_src(ck, i / NE, i % NE)?;
            g.push(1.0 / src.ins[0].max(src.ins[1]));
            g.push(1.0 / src.ins[2]);
        }
    }
    g.sort_by_key(|x| x.to_bits());
    g.dedup_by_key(|x| x.to_bits());
    let r1 = dev(&g)?;
    let mut xs2: Vec<f32> = r1[..].iter().flat_map(|&rg| (1..127u8).map(move |c| crate::quant::e4m3_to_f32(c) * rg)).collect();
    xs2.sort_by_key(|x| x.to_bits());
    xs2.dedup_by_key(|x| x.to_bits());
    let r2 = dev(&xs2)?;
    let mut tab = std::collections::HashMap::new();
    for (x, y) in g.iter().zip(&r1).chain(xs2.iter().zip(&r2)) {
        tab.insert(x.to_bits(), *y);
    }
    Ok(tab)
}

/// A whole prompt piece for the pool (host driver, `CpuMoe::run`): x [n_rows][2048] f32, items (row < n_rows,
/// expert on the CPU, dest), y [max dest + 1][2048] bf16. Each expert's rows go through it together (its weights read
/// once for the piece, not once per 64-row mailbox batch); the per-row arithmetic is the mailbox path's, so the
/// bits are the same.
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub layer: usize,
    pub x: *const f32,
    pub n_rows: usize,
    pub items: *const Item,
    pub n_items: usize,
    pub y: *mut u16,
}
unsafe impl Send for Job {}
impl Default for Job {
    fn default() -> Job {
        Job { layer: 0, x: std::ptr::null(), n_rows: 0, items: std::ptr::null(), n_items: 0, y: std::ptr::null_mut() }
    }
}

/// The job slot workers watch next to the mailbox (one job at a time; never at the same time as a mailbox layer).
struct BigSlot {
    seq: AtomicU32,
    done: AtomicU32,
    job: std::cell::UnsafeCell<Job>,
    a: std::cell::UnsafeCell<Vec<f32>>,
    /// submit_flag: a u32 the last worker also stores the job's seq into (release), e.g. in pinned, mapped host
    /// memory so a card stream can wait on it (cuStreamWaitValue32); null = none
    flag: std::cell::UnsafeCell<*const AtomicU32>,
}

/// Raw pointers of one request (mailbox layer or job) for run_task.
#[derive(Clone, Copy)]
struct View {
    x: *const f32,
    items: *const Item,
    y: *mut u16,
    a: *mut f32,
    a_len: usize,
}

/// Host source of one RAM expert for the card's prompt path (staging): its packed bytes in place in the node arena
/// (EXPERT_BYTES, pack layout; pinned once `pin_for_card` ran, so cuMemcpyHtoDAsync reads them directly) and the
/// alphas of the card GEMMs (alpha_gu rows 0..512 = al_g, 512..1024 = al_u; alpha_dn = al_d).
#[derive(Clone, Copy, Debug)]
pub struct StageSrc {
    pub ptr: *const u8,
    pub node: usize,
    pub al_g: f32,
    pub al_u: f32,
    pub al_d: f32,
}
unsafe impl Send for StageSrc {}
unsafe impl Sync for StageSrc {}

pub struct CpuMoe {
    pub place: Placement,
    pinned: AtomicBool,
    big: BigSlot,
    /// experts[layer * 256 + e] (None = on the card)
    experts: Vec<Option<ExpertCpu>>,
    /// the placement copies (pinned for the card by pin_for_card); replicas live in _rep_arenas, never pinned
    _arenas: Vec<numa::Arena>,
    _rep_arenas: Vec<numa::Arena>,
    pub workers: Vec<(usize, usize)>, // (node, cpu)
    stop: Arc<AtomicBool>,
    /// Q4_CPU_JOB_PLAN=global (experiment, default node = the mailbox's per-node plan): a whole-piece job of at
    /// least 32 items a worker is planned over all workers (heaviest experts split into column parts first, then
    /// LPT, another node's worker at a read cost). Bit-equal either way; slower below ~1,000 items (remote reads)
    job_global: bool,
    /// Q4_CPU_REPLICAS (default 1; 2, 4 or 8): each CPU expert held on this many nodes (its placement node and the
    /// ones nodes / R apart), so a decode call can spread its experts over idle nodes' memory channels.
    /// reps[node * layers * 256 + i]: the copy on that node (empty when R = 1)
    nrep: usize,
    reps: Vec<Option<ExpertCpu>>,
}
unsafe impl Send for CpuMoe {}
unsafe impl Sync for CpuMoe {}

impl CpuMoe {
    /// Load every CPU expert of `place` onto its node (packing threads pinned to the node, in parallel), with the
    /// device rcp table (rcp_table; `None` = exact 1 / x, CPU-only runs). `cores` = workers per node (physical
    /// cores, first ones of the node), `skip` = cpus never used for workers (the engine's thread).
    pub fn load(dir: &std::path::Path, place: Placement, rcp: Option<&std::collections::HashMap<u32, f32>>, cores: usize,
        skip: &[usize]) -> Result<CpuMoe> {
        #[cfg(not(target_arch = "x86_64"))]
        anyhow::bail!("CPU experts (Q4_CPU_EXPERTS, Recipe B) need an x86_64 host with AVX2");
        #[cfg_attr(not(target_arch = "x86_64"), allow(unreachable_code))]
        let ck = st::Checkpoint::open(dir)?;
        let nodes = numa::nodes();
        let nrep: usize = std::env::var("Q4_CPU_REPLICAS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, nodes.max(1));
        anyhow::ensure!(nodes % nrep == 0, "Q4_CPU_REPLICAS={nrep} must divide the {nodes} nodes");
        let on = |i: usize, n: usize| place.node[i] >= 0 && (0..nrep).any(|k| (place.node[i] as usize + k * nodes / nrep) % nodes == n);
        let per: Vec<Vec<usize>> = (0..nodes).map(|n| (0..place.layers * NE).filter(|&i| on(i, n)).collect()).collect();
        let mut reps: Vec<Option<ExpertCpu>> = (0..if nrep > 1 { nodes * place.layers * NE } else { 0 }).map(|_| None).collect();
        let mut experts: Vec<Option<ExpertCpu>> = (0..place.layers * NE).map(|_| None).collect();
        let mut arenas = vec![];
        let mut rep_arenas = vec![];
        let place_ref = &place;
        let results: Vec<Result<(usize, numa::Arena, Option<numa::Arena>, Vec<(usize, ExpertCpu)>)>> = std::thread::scope(|s| {
            let hs: Vec<_> = per.iter().enumerate().filter(|(_, v)| !v.is_empty()).map(|(node, list)| {
                let ck = &ck;
                s.spawn(move || -> Result<(usize, numa::Arena, Option<numa::Arena>, Vec<(usize, ExpertCpu)>)> {
                    numa::pin(&numa::node_cpus(node))?;
                    let np = list.iter().filter(|&&i| place_ref.node[i] as usize == node).count();
                    let mut ar = numa::Arena::new(node, np.max(1) * EXPERT_BYTES.next_multiple_of(64) + (2 << 20))?;
                    let mut ar_r = if np < list.len() {
                        Some(numa::Arena::new(node, (list.len() - np) * EXPERT_BYTES.next_multiple_of(64) + (2 << 20))?)
                    } else {
                        None
                    };
                    let mut out = vec![];
                    for &i in list {
                        let src = crate::expert_src(ck, i / NE, i % NE)?;
                        let dst = if place_ref.node[i] as usize == node { ar.take(EXPERT_BYTES)? } else { ar_r.as_mut().unwrap().take(EXPERT_BYTES)? };
                        let mut miss = 0;
                        let e = match rcp {
                            Some(t) => crate::make_expert(&src, dst, &mut |x| match t.get(&x.to_bits()) {
                                Some(&y) => y,
                                None => {
                                    miss += 1;
                                    1.0 / x
                                }
                            }),
                            None => crate::make_expert(&src, dst, &mut |x| 1.0 / x),
                        };
                        anyhow::ensure!(miss == 0, "expert {i}: {miss} rcp values missing from the device table");
                        out.push((i, e));
                    }
                    Ok((node, ar, ar_r, out))
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let li = place.layers * NE;
        for r in results {
            let (node, ar, ar_r, v) = r?;
            arenas.push(ar);
            rep_arenas.extend(ar_r);
            for (i, e) in v {
                if place.node[i] as usize == node {
                    experts[i] = Some(e.clone());
                }
                if nrep > 1 {
                    reps[node * li + i] = Some(e);
                }
            }
        }
        let mut workers = vec![];
        for n in 0..nodes {
            let cs: Vec<usize> = numa::node_cores(n).into_iter().filter(|c| !skip.contains(c)).take(cores).collect();
            workers.extend(cs.into_iter().map(|c| (n, c)));
        }
        Ok(CpuMoe { place, pinned: AtomicBool::new(false), big: BigSlot { seq: AtomicU32::new(0), done: AtomicU32::new(0), flag: std::cell::UnsafeCell::new(std::ptr::null()),
            job: std::cell::UnsafeCell::new(Job::default()), a: std::cell::UnsafeCell::new(vec![]) }, experts, _arenas: arenas, _rep_arenas: rep_arenas, workers, stop: Arc::new(AtomicBool::new(false)),
            job_global: std::env::var("Q4_CPU_JOB_PLAN").is_ok_and(|v| v == "global"), nrep, reps })
    }

    pub fn expert(&self, layer: usize, e: usize) -> Option<&ExpertCpu> {
        self.experts[layer * NE + e].as_ref()
    }

    /// The copy of (layer, e) on `node` if it holds one, else the placement node's.
    pub fn expert_on(&self, layer: usize, e: usize, node: usize) -> Option<&ExpertCpu> {
        if self.nrep > 1 {
            if let Some(x) = self.reps[node * self.place.layers * NE + layer * NE + e].as_ref() {
                return Some(x);
            }
        }
        self.expert(layer, e)
    }

    /// The nodes holding (layer, e): its placement node first.
    fn rep_nodes(&self, layer: usize, e: usize, nodes: usize) -> impl Iterator<Item = usize> + '_ {
        let n0 = self.place.node[layer * NE + e] as usize;
        (0..self.nrep).map(move |k| (n0 + k * nodes / self.nrep) % nodes)
    }

    /// Page-lock every node arena in place for the card (cuMemHostRegister, PORTABLE; needs a current CUDA
    /// context). Returns (bytes, seconds). Idempotent; unregistered when the pool is dropped.
    pub fn pin_for_card(&self) -> Result<(usize, f64)> {
        let t = std::time::Instant::now();
        let mut n = 0;
        if !self.pinned.swap(true, AcqRel) {
            for ar in &self._arenas {
                let r = unsafe { fe_cuda::ffi::cuMemHostRegister_v2(ar.ptr as *mut std::ffi::c_void, ar.len, 0x01) };
                anyhow::ensure!(r == 0, "cuMemHostRegister of {} bytes: CUresult {r}", ar.len);
                n += ar.len;
            }
        }
        Ok((n, t.elapsed().as_secs_f64()))
    }

    /// The staging source of (layer, expert), None when it is on the card.
    pub fn stage_src(&self, layer: usize, e: usize) -> Option<StageSrc> {
        let x = self.experts[layer * NE + e].as_ref()?;
        Some(StageSrc { ptr: x.w, node: self.place.node[layer * NE + e] as usize, al_g: x.al_g, al_u: x.al_u, al_d: x.al_d })
    }

    pub fn n_cpu(&self) -> usize {
        self.experts.iter().filter(|e| e.is_some()).count()
    }

    /// Start the workers on `mb` (must outlive them; stop with `stop`).
    pub fn start(self: &Arc<Self>, mb: *mut Mailbox) -> Vec<std::thread::JoinHandle<()>> {
        let mbp = mb as usize;
        let shared = Arc::new(Shared { left: AtomicUsize::new(self.workers.len()), gu: (0..ITEMS_MAX).map(|_| AtomicU32::new(0)).collect(),
            a: (0..ITEMS_MAX).map(|_| std::cell::UnsafeCell::new([0f32; F])).collect::<Vec<_>>().into_boxed_slice() });
        (0..self.workers.len()).map(|w| {
            let (me, sh) = (self.clone(), shared.clone());
            std::thread::spawn(move || me.worker(w, mbp as *mut Mailbox, &sh))
        }).collect()
    }

    pub fn stop(&self) {
        self.stop.store(true, Release);
    }

    /// Run one prompt piece of `job.layer` on the started workers and wait for it. One caller at a time, never
    /// while a mailbox layer is in flight.
    pub fn run(&self, job: Job) {
        let s = self.submit(job);
        self.wait(s);
    }

    /// Start a job and return at once with its sequence number (0 = nothing to do: no items). At most one job in
    /// flight: wait for it (or see its flag) before the next submit; job.x / items / y must stay valid until then.
    pub fn submit(&self, job: Job) -> u32 {
        self.submit_flag(job, std::ptr::null())
    }

    /// [`CpuMoe::submit`], and when the job is done the last worker also stores its sequence number into `*flag`
    /// (release) after y is written: give a u32 in pinned, mapped host memory and a card stream can wait on it with
    /// cuStreamWaitValue32(flag, seq, EQ). A job with no items stores seq into the flag at once.
    pub fn submit_flag(&self, job: Job, flag: *const AtomicU32) -> u32 {
        let s = self.big.seq.load(Relaxed).wrapping_add(1).max(1);
        if job.n_items == 0 {
            if !flag.is_null() {
                unsafe { (*flag).store(s, Release) };
            }
            return 0;
        }
        unsafe {
            let a = &mut *self.big.a.get();
            if a.len() < job.n_items * F {
                a.resize(job.n_items * F, 0.0);
            }
            *self.big.job.get() = job;
            *self.big.flag.get() = flag;
        }
        self.big.seq.store(s, Release);
        s
    }

    /// Whether job `s` (from submit) is done; 0 is always done.
    pub fn is_done(&self, s: u32) -> bool {
        s == 0 || self.big.done.load(Acquire) == s
    }

    /// Wait for job `s` (from submit): spins, then yields.
    pub fn wait(&self, s: u32) {
        let mut spins = 0u64;
        while !self.is_done(s) {
            spins += 1;
            if spins < 1 << 22 { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
    }

    fn worker(&self, w: usize, mb: *mut Mailbox, sh: &Shared) {
        let cpu = self.workers[w].1;
        let _ = numa::pin(&[cpu]);
        let mut sc = Scratch::new(ROWS_MAX);
        let mb = unsafe { &*mb };
        let mut seen = mb.seq.load(Acquire);
        let mut seen_big = self.big.seq.load(Acquire);
        let mut idle = std::time::Instant::now();
        let mut plan = Plan::default();
        loop {
            let sb = self.big.seq.load(Acquire);
            if sb != seen_big {
                seen_big = sb;
                let job = unsafe { *self.big.job.get() };
                let a = unsafe { &mut *self.big.a.get() };
                let items = unsafe { std::slice::from_raw_parts(job.items, job.n_items) };
                let v = View { x: job.x, items: job.items, y: job.y, a: a.as_mut_ptr(), a_len: a.len() / F };
                if self.job_global && items.len() >= 32 * self.workers.len() {
                    plan.build_global(self, job.layer, items);
                } else {
                    plan.build(self, job.layer, items);
                }
                for t in plan.tasks.iter().filter(|t| t.worker == w) {
                    self.run_task(t, &plan, job.layer, v, sh, &mut sc);
                }
                if sh.left.fetch_sub(1, AcqRel) == 1 {
                    for g in 0..plan.groups.len() {
                        sh.gu[g].store(0, Relaxed);
                    }
                    sh.left.store(self.workers.len(), Relaxed);
                    self.big.done.store(sb, Release);
                    let fl = unsafe { *self.big.flag.get() };
                    if !fl.is_null() {
                        unsafe { (*fl).store(sb, Release) };
                    }
                }
                idle = std::time::Instant::now();
                continue;
            }
            let s = mb.seq.load(Acquire);
            if s == seen {
                if self.stop.load(Relaxed) {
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
            let layer = mb.layer as usize;
            let items = &mb.items[..mb.n_items as usize];
            plan.build(self, layer, items);
            let v = View { x: mb.x.as_ptr() as *const f32, items: mb.items.as_ptr(), y: mb.y.as_ptr() as *mut u16,
                a: sh.a.as_ptr() as *mut f32, a_len: sh.a.len() };
            for t in plan.tasks.iter().filter(|t| t.worker == w) {
                self.run_task(t, &plan, layer, v, sh, &mut sc);
            }
            if sh.left.fetch_sub(1, AcqRel) == 1 {
                // last worker: reset the per-expert counters for the next layer, then publish
                for g in 0..plan.groups.len() {
                    sh.gu[g].store(0, Relaxed);
                }
                sh.left.store(self.workers.len(), Relaxed);
                mb.done.store(s, Release);
            }
            idle = std::time::Instant::now();
        }
    }

    fn run_task(&self, t: &Task, plan: &Plan, layer: usize, v: View, sh: &Shared, sc: &mut Scratch) {
        let g = &plan.groups[t.group];
        let e = self.expert_on(layer, g.expert, self.workers[t.worker].0).expect("plan: expert not on the CPU");
        let n = g.items.len();
        if n > sc.rows() {
            *sc = Scratch::new(n.next_power_of_two());
        }
        let it = |i: usize| unsafe { *v.items.add(i) };
        let xr: Vec<&[f32]> = g.items.iter().map(|&i| unsafe { std::slice::from_raw_parts(v.x.add(it(i).row as usize * D), D) }).collect();
        kern::quant_gu(e, &xr, sc);
        // the group's act rows [n][512] in the request's act slots abase .. abase + n
        assert!(g.abase + n <= v.a_len);
        let abuf = unsafe { v.a.add(g.abase * F) };
        let (j0, j1) = (F * t.part / t.parts, F * (t.part + 1) / t.parts);
        unsafe { kern::gu_range(e, n, sc, j0, j1, abuf) };
        if t.parts > 1 {
            sh.gu[t.group].fetch_add(1, AcqRel);
            while sh.gu[t.group].load(Acquire) < t.parts as u32 {
                std::hint::spin_loop();
            }
        }
        let av = unsafe { std::slice::from_raw_parts(abuf, n * F) };
        kern::quant_dn(e, av, n, sc);
        let (c0, c1) = (D * t.part / t.parts, D * (t.part + 1) / t.parts);
        let yp: Vec<*mut u16> = g.items.iter().map(|&i| unsafe { v.y.add(it(i).dest as usize * D) }).collect();
        unsafe { kern::dn_range(e, n, sc, c0, c1, &yp) };
    }
}

impl Drop for CpuMoe {
    fn drop(&mut self) {
        if self.pinned.load(Acquire) {
            for ar in &self._arenas {
                unsafe { fe_cuda::ffi::cuMemHostUnregister(ar.ptr as *mut std::ffi::c_void) };
            }
        }
    }
}

struct Shared {
    left: AtomicUsize,
    gu: Vec<AtomicU32>,
    a: Box<[std::cell::UnsafeCell<[f32; F]>]>,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

#[derive(Default)]
struct Group {
    expert: usize,
    abase: usize,
    node: usize,
    items: Vec<usize>,
}
struct Task {
    worker: usize,
    group: usize,
    part: usize,
    parts: usize,
}
#[derive(Default)]
struct Plan {
    groups: Vec<Group>,
    tasks: Vec<Task>,
}

impl Plan {
    /// Groups in order of first appearance, act slots consecutive in group order.
    fn groups_of(&mut self, m: &CpuMoe, layer: usize, items: &[Item]) {
        self.groups.clear();
        self.tasks.clear();
        let mut gid = [usize::MAX; NE];
        for (i, it) in items.iter().enumerate() {
            let e = it.expert as usize;
            if gid[e] == usize::MAX {
                gid[e] = self.groups.len();
                self.groups.push(Group { expert: e, abase: 0, node: m.place.node[layer * NE + e] as usize, items: vec![] });
            }
            self.groups[gid[e]].items.push(i);
        }
        let mut base = 0;
        for g in self.groups.iter_mut() {
            g.abase = base;
            base += g.items.len();
        }
    }

    /// Whole-piece job plan over every worker. Cost of a group = 2 + items (the fixed per-expert work is ~2 items).
    /// Groups heavier than a fair share (total / workers) are split into column parts (at most the node's worker
    /// count, one part of a group per worker); all split groups come first on every worker in one global order, so
    /// the parts' gate|up barrier cannot deadlock. The rest go longest first to the least loaded worker. A worker
    /// on another node pays REMOTE item-equivalents (the weight read; a part reads 1 / parts of it), so small
    /// groups stay home and only real imbalance moves work. Same per-expert arithmetic as `build`: the plan only
    /// changes which worker computes which rows or columns, never the bits.
    fn build_global(&mut self, m: &CpuMoe, layer: usize, items: &[Item]) {
        const REMOTE: f64 = 6.0;
        self.groups_of(m, layer, items);
        let nw = m.workers.len();
        let cost = |g: &Group| 2.0 + g.items.len() as f64;
        let total: f64 = self.groups.iter().map(cost).sum();
        let fair = total / nw as f64;
        let mut order: Vec<usize> = (0..self.groups.len()).collect();
        order.sort_by(|&a, &b| cost(&self.groups[b]).total_cmp(&cost(&self.groups[a])).then(a.cmp(&b)));
        let mut load = vec![0f64; nw];
        let key = |load: &[f64], w: usize, node: usize, c: f64, p: usize| {
            load[w] + c + if m.workers[w].0 == node { 0.0 } else { REMOTE / p as f64 }
        };
        let mut light = vec![];
        for &g in &order {
            let (c, node) = (cost(&self.groups[g]), self.groups[g].node);
            let per_node = m.workers.iter().filter(|w| w.0 == node).count().max(1);
            let p = ((c / fair).ceil() as usize).min(per_node).min(nw);
            if p < 2 {
                light.push(g);
                continue;
            }
            // the p cheapest workers for one part, ties to the lower id
            let cp = c / p as f64 + 1.0;
            let mut ws: Vec<usize> = (0..nw).collect();
            ws.sort_by(|&a, &b| key(&load, a, node, cp, p).total_cmp(&key(&load, b, node, cp, p)).then(a.cmp(&b)));
            for (part, &w) in ws[..p].iter().enumerate() {
                load[w] = key(&load, w, node, cp, p);
                self.tasks.push(Task { worker: w, group: g, part, parts: p });
            }
        }
        for g in light {
            let (c, node) = (cost(&self.groups[g]), self.groups[g].node);
            let w = (0..nw).min_by(|&a, &b| key(&load, a, node, c, 1).total_cmp(&key(&load, b, node, c, 1)).then(a.cmp(&b))).unwrap();
            load[w] = key(&load, w, node, c, 1);
            self.tasks.push(Task { worker: w, group: g, part: 0, parts: 1 });
        }
    }

    /// Q4_CPU_REPLICAS > 1, mailbox calls. At most one group a node: every group gets a node of its own among its
    /// copies (heaviest first), the free nodes then go to the group with the most work per node that has a copy
    /// there, and each group is split by output columns over all workers of its nodes (each reads its node's copy;
    /// every output keeps its whole K-sum on one worker, so the bits do not change). Returns true when it planned.
    /// More groups than nodes: each group moves to its least loaded copy, then the per-node plan runs (false).
    fn replicated(&mut self, m: &CpuMoe, layer: usize, nodes: usize) -> bool {
        let ng = self.groups.len();
        let mut ord: Vec<usize> = (0..ng).collect();
        ord.sort_by_key(|&g| (std::cmp::Reverse(self.groups[g].items.len()), g));
        let has_w = |n: usize| m.workers.iter().any(|w| w.0 == n);
        if ng <= nodes {
            let mut owner = vec![usize::MAX; nodes];
            let mut gn: Vec<Vec<usize>> = vec![vec![]; ng];
            let mut ok = true;
            for &g in &ord {
                match m.rep_nodes(layer, self.groups[g].expert, nodes).find(|&n| owner[n] == usize::MAX && has_w(n)) {
                    Some(n) => {
                        owner[n] = g;
                        gn[g].push(n);
                    }
                    None => ok = false,
                }
            }
            if ok {
                for n in 0..nodes {
                    if owner[n] != usize::MAX || !has_w(n) {
                        continue;
                    }
                    let best = ord.iter().copied().filter(|&g| m.rep_nodes(layer, self.groups[g].expert, nodes).any(|x| x == n))
                        .max_by(|&a, &b| {
                            let wa = (2 + self.groups[a].items.len()) as f64 / gn[a].len() as f64;
                            let wb = (2 + self.groups[b].items.len()) as f64 / gn[b].len() as f64;
                            wa.total_cmp(&wb).then(b.cmp(&a))
                        });
                    if let Some(g) = best {
                        owner[n] = g;
                        gn[g].push(n);
                    }
                }
                for g in 0..ng {
                    let ws: Vec<usize> = (0..m.workers.len()).filter(|&w| gn[g].contains(&m.workers[w].0)).collect();
                    let p = ws.len();
                    for (part, &w) in ws.iter().enumerate() {
                        self.tasks.push(Task { worker: w, group: g, part, parts: p });
                    }
                }
                return true;
            }
        }
        let mut nl = vec![0usize; nodes];
        for &g in &ord {
            let n = m.rep_nodes(layer, self.groups[g].expert, nodes).filter(|&n| has_w(n)).min_by_key(|&n| (nl[n], n))
                .unwrap_or(self.groups[g].node);
            nl[n] += 2 + self.groups[g].items.len();
            self.groups[g].node = n;
        }
        false
    }

    fn build(&mut self, m: &CpuMoe, layer: usize, items: &[Item]) {
        self.groups.clear();
        self.tasks.clear();
        // groups in order of first appearance; act slots: consecutive ranges in group order
        let mut gid = [usize::MAX; NE];
        for (i, it) in items.iter().enumerate() {
            let e = it.expert as usize;
            if gid[e] == usize::MAX {
                gid[e] = self.groups.len();
                self.groups.push(Group { expert: e, abase: 0, node: m.place.node[layer * NE + e] as usize, items: vec![] });
            }
            self.groups[gid[e]].items.push(i);
        }
        let mut base = 0;
        for g in self.groups.iter_mut() {
            g.abase = base;
            base += g.items.len();
        }
        let nodes = m.workers.iter().map(|w| w.0).max().map_or(0, |n| n + 1);
        if m.nrep > 1 && self.replicated(m, layer, nodes) {
            return;
        }
        for node in 0..nodes {
            let ws: Vec<usize> = (0..m.workers.len()).filter(|&w| m.workers[w].0 == node).collect();
            let mut gs: Vec<usize> = (0..self.groups.len()).filter(|&g| self.groups[g].node == node).collect();
            if gs.is_empty() || ws.is_empty() {
                continue;
            }
            gs.sort_by_key(|&g| (std::cmp::Reverse(self.groups[g].items.len()), g));
            if gs.len() < ws.len() {
                let p = ws.len() / gs.len();
                for (k, &g) in gs.iter().enumerate() {
                    for part in 0..p {
                        self.tasks.push(Task { worker: ws[k * p + part], group: g, part, parts: p });
                    }
                }
            } else {
                let mut load = vec![0usize; ws.len()];
                for &g in &gs {
                    let k = (0..ws.len()).min_by_key(|&k| (load[k], k)).unwrap();
                    load[k] += 2 + self.groups[g].items.len();
                    self.tasks.push(Task { worker: ws[k], group: g, part: 0, parts: 1 });
                }
            }
        }
    }
}
