//! Recipe B prompt pieces (Q4_STAGE=1): a piece of Q4_STAGE_MIN_ROWS+ rows runs its CPU experts on the card instead of
//! the CPU pool. The weights are copied to the card group by group and run through q4f's decode-semantics kernels
//! (q4f_moe_gu_g / dn_g, the arithmetic the CPU pool is bit-exact against) with the bf16 store of the CPU pool, so
//! a staged row has the CPU path's bits: the switch never changes a prompt's output (chunk sizes, cached resumes).
//!
//! Each layer's CPU experts, in id order, form fixed groups of 32. Host: one pinned block per group in the kernels'
//! layout (gate|up codes [32][1 MiB], gate|up scales [32][128 KiB], down codes [32][512 KiB], down scales [32][64 KiB]).
//! Card: a ring of Q4_STAGE_RING group slots. Every group of every layer is copied in order, one copy stream running
//! up to the ring's depth ahead of the compute, across layers: layer L + 1's first groups copy while layer L computes.
//! Events per slot: ready (copy done), free (compute done). A piece of 512+ rows uses every expert of a layer
//! (P(unused) = (1 - 8/256)^512 ~ 1e-7), so copying whole layers costs nothing extra.
//!
//! Split (Q4_STAGE_SPLIT, default on): each layer's CPU experts are ordered hottest first (Q4_STAGE_ORDER, a json
//! {"layers": [[expert ids, hottest first], ...]}; id order if unset), and once a layer's routing is known the CPU
//! pool takes whole tail groups (the coldest) while items x Q4_STAGE_CPU_US + touched experts x Q4_STAGE_CPU_US_EXPERT <= the staged experts left x
//! Q4_STAGE_COPY_US; it runs them while the card runs the staged groups. Tail groups are not copied unless the copy
//! stream already queued them. Both sides have the decode bits, so the split never changes a result.
use anyhow::{bail, ensure, Context, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Event, HostBuffer, Stream};
use fe_fp4::st::Checkpoint;
use rayon::prelude::*;
use std::cell::Cell;

/// Experts a group.
pub const GROUP: usize = 32;
const GUC: usize = 1024 * 1024;
const GUS: usize = 1024 * 128;
const DNC: usize = 2048 * 256;
const DNS: usize = 2048 * 32;
/// Byte offsets of the four arrays in a group block, and its size.
pub const O_GUS: usize = GROUP * GUC;
pub const O_DNC: usize = O_GUS + GROUP * GUS;
pub const O_DNS: usize = O_DNC + GROUP * DNC;
pub const GB: usize = O_DNS + GROUP * DNS;
/// Scalars a group on the card: gs_gu [64], in_gu [32], gs_dn [32], in_dn [32].
pub const TBL: usize = 160;
/// Most items one launch of the staged kernels takes (the compact work buffers).
pub const CAP: usize = 4096;

pub struct SLayer {
    /// [n_expert]: the expert's position among the layer's CPU experts, -1 = on the card
    pub pos: Vec<i32>,
    pub n: usize,
    pub groups: usize,
    /// first group's index in the scalar table
    pub t0: usize,
    host: Option<SHost>,
}

pub struct Stage {
    /// pieces of at least this many rows are staged (Q4_STAGE_MIN_ROWS, default 512)
    pub min_rows: usize,
    pub layers: Vec<SLayer>,
    ring_n: usize,
    ring: DeviceBuffer<u8>,
    tbl: DeviceBuffer<f32>,
    cs: Stream,
    ready: Vec<Event>,
    free: Vec<Event>,
    /// the copy order: (layer, group) over every layer with CPU experts
    seq: Vec<(usize, usize)>,
    /// global group counters: copies queued, computes queued (copy c uses slot c % ring_n once compute c - ring_n
    /// is queued)
    issued: Cell<u64>,
    done: Cell<u64>,
    pub iota: DeviceBuffer<u32>,
    pub ids: DeviceBuffer<i32>,
    pub rowof: DeviceBuffer<u32>,
    pub dst: DeviceBuffer<u32>,
    /// the two-piece wavefront's second piece's lists (Q4_WAVE; empty otherwise)
    pub ids_b: DeviceBuffer<i32>,
    pub rowof_b: DeviceBuffer<u32>,
    pub dst_b: DeviceBuffer<u32>,
    pub pxq: DeviceBuffer<u32>,
    pub pxs: DeviceBuffer<f32>,
    pub a: DeviceBuffer<f32>,
    pub y: DeviceBuffer<f32>,
    /// Q4_STAGE_T: per layer copy / wait / compute times (events per (layer, group), syncs each layer)
    pub timing: bool,
    tev: Vec<[Event; 2]>,
    /// the split: on, CPU us per item (wall over the pool), copy us per expert; the current layer's cut (layer, first
    /// tail group), usize::MAX when none
    split: bool,
    cpu_us: f64,
    cpu_us_expert: f64,
    copy_us: f64,
    cut: Cell<(usize, usize)>,
    /// Q4_STAGE_PCAP (split only): copies run ahead into a layer that is not planned yet only up to that layer's cut in
    /// the previous piece (its later groups would likely go to the pool, so copying them wastes the copy engine)
    pcap: bool,
    pcut: Vec<Cell<usize>>,
    /// Q4_STAGE_ADAPT: the plan's costs from this run's measurements instead of the constants: the pool's us an item
    /// (host_run wall, less the per-expert part) and the card's staged ms a group (events around the staged groups),
    /// both EWMA; the cut then balances the pool against the card's staged work. Only the cut moves (both sides have
    /// the decode bits).
    pub adapt: bool,
    item_us: Cell<f64>,
    group_ms: Cell<f64>,
    /// the last plan's tail: touched experts
    tail_ex: Cell<usize>,
    /// PLANTED FAULT (gate suite only, Q4_FAULT=stage-stale): every second group is not copied, so it runs on what
    /// its ring slot held before
    fault_stale: bool,
}

/// The pinned host copies of one layer: cuMemHostAlloc (the loading thread's node, or the process policy), or with
/// Q4_STAGE_NODES (e.g. "0-3": the card's socket) anonymous memory interleaved over those nodes, then page-locked with
/// cuMemHostRegister. The copy engine reads them at ~15 GB/s, so where they sit matters: a process-wide interleave over
/// both sockets cost the staged prompt path 13% (numactl --interleave=all).
pub(crate) enum SHost {
    Cuda(HostBuffer<u8>),
    Reg { ptr: *mut u8, len: usize },
}
impl SHost {
    fn alloc(len: usize, nodes: Option<u64>) -> Result<SHost> {
        let Some(mask) = nodes else { return Ok(SHost::Cuda(HostBuffer::alloc(len)?)) };
        let map = len.next_multiple_of(2 << 20);
        unsafe {
            let p = libc::mmap(std::ptr::null_mut(), map, libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            ensure!(p != libc::MAP_FAILED, "stage: mmap of {map} bytes failed");
            libc::madvise(p, map, libc::MADV_HUGEPAGE);
            // mbind(addr, len, MPOL_INTERLEAVE = 3, nodemask, maxnode, flags 0), before any page exists
            let r = libc::syscall(libc::SYS_mbind, p, map, 3i64, &mask as *const u64, 64u64, 0u64);
            ensure!(r == 0, "stage: mbind interleave {mask:#x} failed");
            // portable | devicemap, as HostBuffer::alloc
            let r = fe_cuda::ffi::cuMemHostRegister_v2(p, map, 0x01 | 0x02);
            ensure!(r == 0, "stage: cuMemHostRegister of {map} bytes: CUresult {r}");
            Ok(SHost::Reg { ptr: p as *mut u8, len })
        }
    }
    fn len(&self) -> usize {
        match self {
            SHost::Cuda(h) => h.len(),
            SHost::Reg { len, .. } => *len,
        }
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            SHost::Cuda(h) => h.as_mut_ptr(),
            SHost::Reg { ptr, .. } => *ptr,
        }
    }
    fn as_slice(&self) -> &[u8] {
        match self {
            SHost::Cuda(h) => h.as_slice(),
            SHost::Reg { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}
impl Drop for SHost {
    fn drop(&mut self) {
        if let SHost::Reg { ptr, len } = *self {
            unsafe {
                fe_cuda::ffi::cuMemHostUnregister(ptr as *mut std::ffi::c_void);
                libc::munmap(ptr as *mut libc::c_void, len.next_multiple_of(2 << 20));
            }
        }
    }
}
unsafe impl Send for SHost {}
unsafe impl Sync for SHost {}

/// Q4_STAGE_NODES: "0-3" or "0,1,2,3" -> node mask; "none" -> None (cuMemHostAlloc); unset -> the nodes of the card's
/// socket (sysfs: the card's numa_node, then every node at distance < 20 from it), None if sysfs does not say.
fn stage_nodes(card: i32) -> Result<Option<u64>> {
    let v = match std::env::var("Q4_STAGE_NODES") {
        Ok(v) if v == "none" => return Ok(None),
        Ok(v) => v,
        Err(_) => {
            let bus = fe_cuda::pci_bus_id(card)?;
            let node: i32 = std::fs::read_to_string(format!("/sys/bus/pci/devices/{bus}/numa_node"))
                .ok().and_then(|s| s.trim().parse().ok()).unwrap_or(-1);
            if node < 0 {
                return Ok(None);
            }
            let d = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/distance")).unwrap_or_default();
            let near: Vec<String> = d.split_whitespace().enumerate()
                .filter(|(_, x)| x.parse::<u32>().is_ok_and(|x| x < 20)).map(|(i, _)| i.to_string()).collect();
            if near.is_empty() {
                return Ok(None);
            }
            near.join(",")
        }
    };
    let mut m = 0u64;
    for part in v.split(',').filter(|s| !s.is_empty()) {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let (a, b): (u32, u32) = (a.trim().parse().context("Q4_STAGE_NODES")?, b.trim().parse().context("Q4_STAGE_NODES")?);
        ensure!(a <= b && b < 64, "Q4_STAGE_NODES: bad range {part}");
        for n in a..=b {
            m |= 1 << n;
        }
    }
    ensure!(m != 0, "Q4_STAGE_NODES: no nodes");
    Ok(Some(m))
}

pub fn wanted() -> bool {
    std::env::var("Q4_STAGE").is_ok_and(|v| v == "1")
}

impl Stage {
    /// `layers`: per model layer, its checkpoint expert prefix and h_emap (expert -> card slot, >= 1024 = CPU); None
    /// for a layer without NVFP4 CPU experts. `items_max`: rows_max * topk.
    pub fn load(ck: &Checkpoint, layers: &[Option<(String, Vec<i32>)>], ne: usize, items_max: usize, card: i32) -> Result<Stage> {
        let nodes = stage_nodes(card)?;
        eprintln!("q4: staging host copies: {}", nodes.map_or("cuMemHostAlloc (process policy)".to_string(),
            |m| format!("interleaved over nodes {:?} (Q4_STAGE_NODES, default the card's socket)", (0..64).filter(|n| m >> n & 1 == 1).collect::<Vec<_>>())));
        let mode = std::env::var("Q4_EXPERT_INSCALE").unwrap_or_else(|_| "max".into());
        let order: Option<Vec<Vec<usize>>> = match std::env::var("Q4_STAGE_ORDER") {
            Ok(p) if !p.is_empty() && p != "0" => {
                let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("Q4_STAGE_ORDER {p}"))?)?;
                let ls = v["layers"].as_array().ok_or_else(|| anyhow::anyhow!("Q4_STAGE_ORDER {p}: no layers"))?;
                ensure!(ls.len() == layers.len(), "Q4_STAGE_ORDER {p}: {} layers, the model has {}", ls.len(), layers.len());
                Some(ls.iter().map(|x| x.as_array().map_or(vec![], |a| a.iter().filter_map(|e| e.as_u64().map(|e| e as usize)).collect())).collect())
            }
            _ => None,
        };
        let mut out = vec![];
        let mut seq = vec![];
        let mut tbl_h: Vec<f32> = vec![];
        for (l, ly) in layers.iter().enumerate() {
            let Some((pre, emap)) = ly else {
                out.push(SLayer { pos: vec![-1; ne], n: 0, groups: 0, t0: tbl_h.len() / TBL, host: None });
                continue;
            };
            ensure!(emap.len() == ne, "{pre}: h_emap of {} experts", emap.len());
            // hottest first (Q4_STAGE_ORDER), then any CPU expert the order leaves out, in id order
            let mut cpu: Vec<usize> = vec![];
            let mut seen = vec![false; ne];
            for e in order.as_ref().map_or(&[][..], |o| o[l].as_slice()).iter().copied().chain(0..ne) {
                if e < ne && emap[e] >= 1024 && !seen[e] {
                    seen[e] = true;
                    cpu.push(e);
                }
            }
            let mut pos = vec![-1i32; ne];
            for (p, &e) in cpu.iter().enumerate() {
                pos[e] = p as i32;
            }
            let groups = cpu.len().div_ceil(GROUP);
            let t0 = tbl_h.len() / TBL;
            let mut hb = SHost::alloc((groups * GB).max(1), nodes)?;
            let base = hb.as_mut_ptr() as usize;
            let sc: Vec<[f32; 5]> = cpu.par_iter().enumerate().map(|(p, &e)| {
                let (g, i) = (p / GROUP, p % GROUP);
                let at = |o: usize, sz: usize| unsafe { std::slice::from_raw_parts_mut((base + g * GB + o + i * sz) as *mut u8, sz) };
                fill(ck, pre, e, &mode, at(0, GUC), at(O_GUS, GUS), at(O_DNC, DNC), at(O_DNS, DNS))
            }).collect::<Result<_>>().with_context(|| format!("staging copies of {pre}"))?;
            tbl_h.resize((t0 + groups) * TBL, 0.0);
            for (p, s) in sc.iter().enumerate() {
                let (g, i) = (p / GROUP, p % GROUP);
                let t = &mut tbl_h[(t0 + g) * TBL..(t0 + g + 1) * TBL];
                t[2 * i] = s[0];
                t[2 * i + 1] = s[1];
                t[64 + i] = s[2];
                t[96 + i] = s[3];
                t[128 + i] = s[4];
            }
            for g in 0..groups {
                seq.push((l, g));
            }
            out.push(SLayer { pos, n: cpu.len(), groups, t0, host: Some(hb) });
        }
        ensure!(!seq.is_empty(), "Q4_STAGE: no CPU experts");
        let ring_n: usize = std::env::var("Q4_STAGE_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        ensure!(ring_n >= 2, "Q4_STAGE_RING={ring_n}: at least 2");
        let timing = std::env::var("Q4_STAGE_T").is_ok_and(|v| v == "1");
        let iota: Vec<u32> = (0..CAP as u32).collect();
        let st = Stage {
            min_rows: std::env::var("Q4_STAGE_MIN_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(512),
            ring: DeviceBuffer::zeroed(ring_n * GB)?,
            tbl: DeviceBuffer::from_slice(&tbl_h)?,
            cs: Stream::new()?,
            ready: (0..ring_n).map(|_| Ok(Event::new_no_timing()?)).collect::<Result<_>>()?,
            free: (0..ring_n).map(|_| Ok(Event::new_no_timing()?)).collect::<Result<_>>()?,
            issued: Cell::new(0),
            done: Cell::new(0),
            iota: DeviceBuffer::from_slice(&iota)?,
            ids: DeviceBuffer::zeroed(items_max)?,
            rowof: DeviceBuffer::zeroed(items_max)?,
            dst: DeviceBuffer::zeroed(items_max)?,
            ids_b: DeviceBuffer::zeroed(if std::env::var("Q4_WAVE").is_ok_and(|v| v == "1") { items_max } else { 1 })?,
            rowof_b: DeviceBuffer::zeroed(if std::env::var("Q4_WAVE").is_ok_and(|v| v == "1") { items_max } else { 1 })?,
            dst_b: DeviceBuffer::zeroed(if std::env::var("Q4_WAVE").is_ok_and(|v| v == "1") { items_max } else { 1 })?,
            pxq: DeviceBuffer::zeroed(CAP * 128 * 8)?,
            pxs: DeviceBuffer::zeroed(CAP * 128)?,
            a: DeviceBuffer::zeroed(CAP * 512)?,
            y: DeviceBuffer::zeroed(CAP * 2048)?,
            tev: if timing { (0..2 * seq.len()).map(|_| Ok([Event::new()?, Event::new()?])).collect::<Result<_>>()? } else { vec![] },
            timing,
            fault_stale: std::env::var("Q4_FAULT").is_ok_and(|v| v == "stage-stale"),
            split: std::env::var("Q4_STAGE_SPLIT").is_ok_and(|v| v != "0"),
            // the pool's tail cost (measured: 2048 rows, whole-piece job): ~3.0 us an item + <= 5 us an expert
            cpu_us: std::env::var("Q4_STAGE_CPU_US").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0),
            cpu_us_expert: std::env::var("Q4_STAGE_CPU_US_EXPERT").ok().and_then(|v| v.parse().ok()).unwrap_or(5.0),
            copy_us: std::env::var("Q4_STAGE_COPY_US").ok().and_then(|v| v.parse().ok()).unwrap_or(130.0),
            cut: Cell::new((usize::MAX, 0)),
            pcap: std::env::var("Q4_STAGE_PCAP").is_ok_and(|v| v == "1"),
            adapt: std::env::var("Q4_STAGE_ADAPT").is_ok_and(|v| v == "1"),
            item_us: Cell::new(0.0),
            group_ms: Cell::new(0.0),
            tail_ex: Cell::new(0),
            pcut: out.iter().map(|l| Cell::new(l.groups)).collect(),
            layers: out,
            ring_n,
            seq,
        };
        Ok(st)
    }

    /// Where the host copies' pages sit: node counts over a page sample of every layer (move_pages).
    pub fn host_nodes(&self) -> String {
        let mut n = std::collections::BTreeMap::new();
        for h in self.layers.iter().filter_map(|l| l.host.as_ref()) {
            let s = h.as_slice();
            for o in (0..s.len()).step_by((s.len() / 16).max(4096)) {
                *n.entry(fe_q4cpu::numa::node_of(s[o..].as_ptr())).or_insert(0usize) += 1;
            }
        }
        n.iter().map(|(k, v)| format!("node {k}: {v}")).collect::<Vec<_>>().join(", ")
    }

    pub fn host_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.host.as_ref().map_or(0, |h| h.len())).sum()
    }
    /// Wait for the copy stream (before the buffers are dropped).
    pub fn quiesce(&self) -> Result<()> {
        self.cs.sync()?;
        Ok(())
    }

    pub fn card_bytes(&self) -> usize {
        self.ring.bytes() + self.tbl.bytes() + self.iota.bytes() + 3 * self.ids.bytes() + self.pxq.bytes() + self.pxs.bytes()
            + self.a.bytes() + self.y.bytes()
    }
    pub fn ring_n(&self) -> usize {
        self.ring_n
    }

    /// Queue copies until the ring is full (copy c needs compute c - ring_n queued).
    fn top_up(&self) -> Result<()> {
        while self.issued.get() < self.done.get() + self.ring_n as u64 {
            let c = self.issued.get();
            let slot = (c % self.ring_n as u64) as usize;
            let k = (c % self.seq.len() as u64) as usize;
            let (l, g) = self.seq[k];
            if self.split && self.pcap && self.cut.get().0 != l && g >= self.pcut[l].get() {
                // not planned yet and past its last cut: wait for plan (begin tops up again)
                break;
            }
            let ly = &self.layers[l];
            let hb = ly.host.as_ref().unwrap();
            self.cs.wait(&self.free[slot])?;
            if self.timing {
                self.cs.record(&self.tev[2 * k][0])?;
            }
            let (cl, cg) = self.cut.get();
            if !(self.fault_stale && c % 2 == 1) && !(l == cl && g >= cg) {
                let n = (ly.n - g * GROUP).min(GROUP);
                let src = &hb.as_slice()[g * GB..(g + 1) * GB];
                let dst = self.ring.ptr().byte_add(slot * GB);
                unsafe {
                    if n == GROUP {
                        self.cs.memcpy_htod(dst, src)?;
                    } else {
                        for (o, sz) in [(0, GUC), (O_GUS, GUS), (O_DNC, DNC), (O_DNS, DNS)] {
                            self.cs.memcpy_htod(dst.byte_add(o), &src[o..o + n * sz])?;
                        }
                    }
                }
            }
            if self.timing {
                self.cs.record(&self.tev[2 * k][1])?;
            }
            self.cs.record(&self.ready[slot])?;
            self.issued.set(c + 1);
        }
        Ok(())
    }

    /// Start of a staged layer: the next compute must be (l, 0). If the queue is elsewhere (a piece that stopped
    /// part way), drain it and restart at (l, 0). Returns the global index of (l, 0).
    /// Q4_STAGE_SPLIT (the CPU pool takes tail groups).
    pub fn split_on(&self) -> bool {
        self.split
    }

    pub fn begin(&self, l: usize) -> Result<u64> {
        let s = self.seq.len() as u64;
        let d = self.done.get();
        if self.seq[(d % s) as usize] != (l, 0) {
            let Some(k) = self.seq.iter().position(|&x| x == (l, 0)) else { bail!("stage: layer {l} has no CPU experts") };
            self.cs.sync()?;
            let i = self.issued.get();
            let mut c = i;
            while (c % s) as usize != k {
                c += 1;
            }
            self.issued.set(c);
            self.done.set(c);
        }
        self.top_up()?;
        Ok(self.done.get())
    }

    /// Group (l, g)'s card pointers, waited for on `st`: gu_c, gu_s, dn_c, dn_s, gs_gu, in_gu, gs_dn, in_dn.
    pub fn group(&self, st: &Stream, l: usize, g: usize) -> Result<[DevPtr; 8]> {
        let c = self.done.get();
        ensure!(self.seq[(c % self.seq.len() as u64) as usize] == (l, g), "stage: compute order (layer {l} group {g})");
        let slot = (c % self.ring_n as u64) as usize;
        if self.timing {
            st.record(&self.tev[2 * (c % self.seq.len() as u64) as usize + 1][0])?;
        }
        st.wait(&self.ready[slot])?;
        if self.timing {
            st.record(&self.tev[2 * (c % self.seq.len() as u64) as usize + 1][1])?;
        }
        let r = self.ring.ptr().byte_add(slot * GB);
        let t = self.tbl.ptr().add::<f32>((self.layers[l].t0 + g) * TBL);
        Ok([r, r.byte_add(O_GUS), r.byte_add(O_DNC), r.byte_add(O_DNS), t, t.add::<f32>(64), t.add::<f32>(96), t.add::<f32>(128)])
    }

    /// The current group's compute is queued on `st`: hand its slot back to the copy stream, queue more copies.
    pub fn group_done(&self, st: &Stream) -> Result<()> {
        let c = self.done.get();
        st.record(&self.free[(c % self.ring_n as u64) as usize])?;
        self.done.set(c + 1);
        self.top_up()
    }

    /// The split of layer l's CPU items (ids_c: 1024 + expert, -1 elsewhere): the first tail group (groups from it go
    /// to the CPU pool); tail groups not queued yet are not copied. Call before [`Stage::begin`].
    pub fn plan(&self, l: usize, ids_c: &[i32]) -> usize {
        let ly = &self.layers[l];
        // per group: items, and experts with at least one item (the pool's per-expert cost)
        let mut gi = vec![0usize; ly.groups];
        let mut ge = vec![0usize; ly.groups];
        let mut seen = vec![false; ly.n];
        for &e in ids_c {
            if e >= 1024 {
                let p = ly.pos[(e - 1024) as usize];
                if p >= 0 {
                    gi[p as usize / GROUP] += 1;
                    if !seen[p as usize] {
                        seen[p as usize] = true;
                        ge[p as usize / GROUP] += 1;
                    }
                }
            }
        }
        let mut cut = ly.groups;
        let mut ex = 0usize;
        if self.split {
            // measured costs once there are some (Q4_STAGE_ADAPT), else the constants
            let (iu, gu) = if self.adapt && self.item_us.get() > 0.0 && self.group_ms.get() > 0.0 {
                (self.item_us.get(), self.group_ms.get() * 1e3)
            } else {
                (self.cpu_us, GROUP as f64 * self.copy_us)
            };
            let mut cpu = 0usize;
            while cut > 1 {
                let (c2, e2) = (cpu + gi[cut - 1], ex + ge[cut - 1]);
                // the pool's tail (items + touched experts) against the card's work on the groups still staged
                if c2 as f64 * iu + e2 as f64 * self.cpu_us_expert <= (cut - 1) as f64 * gu {
                    cpu = c2;
                    ex = e2;
                    cut -= 1;
                } else {
                    break;
                }
            }
        }
        self.cut.set((l, cut));
        self.pcut[l].set(cut);
        self.tail_ex.set(ex);
        cut
    }

    /// Q4_STAGE_ADAPT: one layer's measurements: the pool's host_run (ms, items; its touched experts are the last
    /// plan's) and the card's span over the staged groups (ms, groups).
    pub fn observe(&self, pool_ms: f64, items: usize, staged_ms: f64, groups: usize) {
        let ew = |c: &Cell<f64>, v: f64| c.set(if c.get() > 0.0 { 0.7 * c.get() + 0.3 * v } else { v });
        if items >= 64 {
            let us = (pool_ms * 1e3 - self.tail_ex.get() as f64 * self.cpu_us_expert).max(0.0) / items as f64;
            ew(&self.item_us, us);
        }
        if groups > 0 && staged_ms > 0.0 {
            ew(&self.group_ms, staged_ms / groups as f64);
        }
    }

    /// Q4_STAGE_ADAPT: the current estimates (us an item, ms a group), for diagnostics.
    pub fn estimates(&self) -> (f64, f64) {
        (self.item_us.get(), self.group_ms.get())
    }

    /// The item lists of piece `set` (0 = ids / rowof / dst, 1 = the wavefront's second piece).
    pub fn lists(&self, set: usize) -> (DevPtr, DevPtr, DevPtr) {
        if set == 0 { (self.ids.ptr(), self.rowof.ptr(), self.dst.ptr()) } else { (self.ids_b.ptr(), self.rowof_b.ptr(), self.dst_b.ptr()) }
    }

    /// Whether expert e of layer l goes to the CPU pool under cut `cut`.
    pub fn tail(&self, l: usize, e: usize, cut: usize) -> bool {
        let p = self.layers[l].pos[e];
        p < 0 || p as usize / GROUP >= cut
    }

    /// After layer l's staged groups (0 .. cut): step over its tail groups (queued copies of them are wasted), clear
    /// the cut, queue more copies.
    pub fn skip_rest(&self, l: usize, cut: usize) -> Result<()> {
        for g in cut..self.layers[l].groups {
            let c = self.done.get();
            ensure!(self.seq[(c % self.seq.len() as u64) as usize] == (l, g), "stage: skip order (layer {l} group {g})");
            if self.issued.get() <= c {
                self.issued.set(c + 1);
            }
            self.done.set(c + 1);
        }
        self.cut.set((usize::MAX, 0));
        self.top_up()
    }

    /// Q4_STAGE_T: after the layer's compute (stream synced): (copy ms, wait ms) summed over layer l's groups.
    pub fn times(&self, l: usize, cut: usize) -> Result<(f32, f32)> {
        let (mut cp, mut wt) = (0.0, 0.0);
        for (k, &(ll, g)) in self.seq.iter().enumerate() {
            if ll == l && g < cut {
                cp += self.tev[2 * k][1].elapsed_since(&self.tev[2 * k][0])?;
                wt += self.tev[2 * k + 1][1].elapsed_since(&self.tev[2 * k + 1][0])?;
            }
        }
        Ok((cp, wt))
    }
}

/// One expert's decode-layout arrays (the bytes weights::Experts::load puts on the card) and scalars
/// [gs_gate, gs_up, in_gu, gs_dn, in_dn].
#[allow(clippy::too_many_arguments)]
fn fill(ck: &Checkpoint, pre: &str, e: usize, mode: &str, guc: &mut [u8], gus: &mut [u8], dnc: &mut [u8], dns: &mut [u8])
    -> Result<[f32; 5]> {
    let p = |m: &str, s: &str| format!("{pre}.{e}.{m}.{s}");
    let put = |dst: &mut [u8], parts: &[&str], s: &str| -> Result<()> {
        let mut o = 0;
        for m in parts {
            let v = ck.read(&p(m, s))?;
            ensure!(o + v.len() <= dst.len(), "{pre}.{e}.{m}.{s}: {} bytes", v.len());
            dst[o..o + v.len()].copy_from_slice(&v);
            o += v.len();
        }
        ensure!(o == dst.len(), "{pre}.{e} {s}: {o} bytes, want {}", dst.len());
        Ok(())
    };
    put(guc, &["gate_proj", "up_proj"], "weight")?;
    put(gus, &["gate_proj", "up_proj"], "weight_scale")?;
    put(dnc, &["down_proj"], "weight")?;
    put(dns, &["down_proj"], "weight_scale")?;
    let gs = [ck.scalar(&p("gate_proj", "weight_scale_2"))?, ck.scalar(&p("up_proj", "weight_scale_2"))?,
        ck.scalar(&p("down_proj", "weight_scale_2"))?];
    let ins = [ck.scalar(&p("gate_proj", "input_scale"))?, ck.scalar(&p("up_proj", "input_scale"))?,
        ck.scalar(&p("down_proj", "input_scale"))?];
    let in_gu = match mode {
        "gate" => ins[0],
        "up" => ins[1],
        _ => ins[0].max(ins[1]),
    };
    Ok([gs[0], gs[1], in_gu, gs[2], ins[2]])
}
