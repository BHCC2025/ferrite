//! The prompt path: all rows of a prompt through layer l before layer l + 1 (layer-major), on the cards only.
//!
//! - Inside a layer the rows go in windows of `wrows` rows on the layer's card (attention in tiles inside a window),
//!   with the same kernels a decode step uses (crate::engine `enq_*`), so a prompt row has the bits of a decode row.
//! - Routed experts: the layer's RAM experts are streamed once to all cards, each card a contiguous range of experts,
//!   one copy per store thread (the store keeps an expert as 32 row slices, the slices of consecutive experts follow
//!   each other in a thread's memory). The cards address experts through a pointer table (fe-glmt `GTab`), so the
//!   layer's own card runs its resident experts through the same grouped kernel.
//! - A window's int8 activation records go to the other cards, every card runs its experts for the rows that picked
//!   them, the per-pair results come back and the layer's card adds a row's 8 picks in ascending expert order
//!   (`glm_moe_fin_p`, the arithmetic of the decode path).
//! - Card-to-card copies are peer copies where the start-up self-test passed, else they go through pinned host memory.
//! - RAM experts that a pass does not upload (crate::cpupf: A, every one in a pass of at most `GLM_PF_CPU_ROWS` rows; B,
//!   those expecting fewer than `GLM_PF_CPU_M` rows) run on the CPU pool where they are stored (fe-tq `PExec`): the window's
//!   activation records go to pinned host memory, the CPU writes the pairs' rows into mapped pinned memory, and the
//!   weighted sum reads them there (same kernel, same order of adds), while the cards run their experts.
use crate::cfg::Cfg;
use crate::engine::{enq_a1, enq_a2, enq_a3, enq_dense, enq_head_lead, enq_o_help, enq_router, enq_shared, lay, Card, Engine, Gp, RowSet, Work, Wsel, TOPK};
use crate::load::Mlp;
use crate::RMAX;
use anyhow::{bail, Context as _, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Event, HostBuffer, Stream};
use fe_glmt::{GJob, GTab};
use crate::cpupf::{self, Bases, Caps, LayerPlan, RamExp, CPU};
use fe_tq::exec::Store;
use fe_tq::pexec::PExec;
use std::time::Instant;

/// One card's buffers of the prompt path.
pub(crate) struct PfCard {
    pub(crate) w: Work,
    /// Row states [n][hid], positions, cos / sin and top-k lists of the pass.
    pub(crate) x: DeviceBuffer<u16>,
    pub(crate) pos: DeviceBuffer<i32>,
    pub(crate) cs: DeviceBuffer<f32>,
    pub(crate) list: DeviceBuffer<i32>,
    /// A window's activation records.
    xa: DeviceBuffer<u8>,
    tab: DeviceBuffer<GTab>,
    jobs: DeviceBuffer<GJob>,
    arow: DeviceBuffer<u32>,
    hf: DeviceBuffer<f32>,
    ha: DeviceBuffer<u8>,
    y: DeviceBuffer<f32>,
    /// Results of the other cards' pairs (the layer's card), and the address of every pair's result row.
    yrecv: DeviceBuffer<f32>,
    src: DeviceBuffer<u64>,
    /// The streamed experts of one layer, their upload stream and its start / end marks.
    slots: DeviceBuffer<u8>,
    su: Stream,
    ev0: Event,
    ev1: Event,
    /// The upload stream of the staged part ([`Stager`]).
    su2: Stream,
    /// GLM_PF_ASYNC_Y: this card's experts done (`evy`), its results in the host stage (`evh`); on the layer's card the copy
    /// stream `sy` that takes the other cards' results and its mark `evc`.
    evy: Event,
    evh: Event,
    evc: Event,
    sy: Stream,
    /// GLM_PF_SHARED_SIDE: router done (`evr`), the shared expert done on the card's side stream (`evs`).
    evr: Event,
    evs: Event,
    /// GLM_PF_REORDER_ROWS: the router's outputs of every window of a layer (residual x1, shared expert ys, records xa, weights),
    /// so all windows' attention runs before the layer's experts.
    rx1: DeviceBuffer<u16>,
    rys: DeviceBuffer<u16>,
    rxa: DeviceBuffer<u8>,
    rwts: DeviceBuffer<f32>,
    /// GLM_PF_HALVES: the last grouped launch of the slot set's first / second half is done.
    eva: Event,
    evb: Event,
    /// Bytes of one slot set.
    scap: usize,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct PfStats {
    pub rows: u64,
    /// Seconds: whole pass; dense GEMMs (projections, router, shared expert, dense FFN); attention (K/V store, indexer,
    /// top-k, MLA); routed experts on all cards; waiting for streamed experts; the cards' upload time summed;
    /// card-to-card copies inside layers; the weighted sums; hand-over of the rows between cards; host work
    /// (embeddings, pair lists, small uploads); dumps.
    pub t_total: f64,
    pub t_dense: f64,
    pub t_attn: f64,
    pub t_routed: f64,
    pub t_stream_wait: f64,
    pub t_stream_busy: f64,
    /// Bytes that went through the host stage ([`Stager`]).
    pub staged_bytes: u64,
    pub t_xfer: f64,
    pub t_fin: f64,
    pub t_handoff: f64,
    pub t_cpu: f64,
    pub t_dump: f64,
    pub stream_bytes: u64,
    pub xfer_bytes: u64,
    pub handoff_bytes: u64,
    pub sub_windows: u64,
    /// CPU side (crate::cpupf): time in the CPU executor, the pairs and the RAM experts it ran (summed over layers and windows),
    /// RAM experts the pass left on the CPU (summed over layers), activation records downloaded.
    pub t_cpux: f64,
    pub pairs_cpu: u64,
    pub jobs_cpu: u64,
    pub plan_cpu: u64,
    pub plan_up: u64,
    pub xa_bytes: u64,
    /// CPU result rows copied to the layer's card during the CPU run (GLM_PF_CPU_STAGE).
    pub cpu_stage_bytes: u64,
    pub pairs_home: u64,
    pub pairs_peer: u64,
    pub jobs: u64,
}
impl PfStats {
    pub fn line(&self) -> String {
        let g = |b: u64| b as f64 / 1e9;
        format!("{} rows in {:.3} s ({:.0} rows/s): streaming wait {:.3} s (cards busy {:.3} s for {:.2} GB, {:.2} GB of it staged), routed GEMM {:.3} s, dense GEMM {:.3} s, \
            attention {:.3} s, CPU {:.3} s, card-to-card copies {:.3} s ({:.2} GB), sums {:.3} s, hand-over {:.4} s ({:.3} GB), dumps {:.3} s; \
            {} sub-windows, {} jobs, pairs on the layer's card {} / other cards {}; CPU experts {:.3} s for {} pairs ({} jobs; experts kept in RAM {} \
            / uploaded {}, {:.3} GB of records, {:.3} GB of results staged to the card during the CPU run)",
            self.rows, self.t_total, self.rows as f64 / self.t_total.max(1e-9), self.t_stream_wait, self.t_stream_busy, g(self.stream_bytes), g(self.staged_bytes),
            self.t_routed, self.t_dense, self.t_attn, self.t_cpu, self.t_xfer, g(self.xfer_bytes), self.t_fin, self.t_handoff,
            g(self.handoff_bytes), self.t_dump, self.sub_windows, self.jobs, self.pairs_home, self.pairs_peer, self.t_cpux, self.pairs_cpu, self.jobs_cpu,
            self.plan_cpu, self.plan_up, g(self.xa_bytes), g(self.cpu_stage_bytes))
    }
}

/// Host side of the prompt path.
pub(crate) struct Pf {
    /// Most rows of a pass, rows a window, most pairs a card takes per sub-window, most pairs of other cards.
    n: usize,
    pub(crate) wrows: usize,
    pcap: usize,
    rcap: usize,
    /// `deal[l][c]`: the store indices [a, b) of layer l's RAM experts that card c takes.
    deal: Vec<Vec<(usize, usize)>>,
    /// `card_of[l][e]`: the card that runs expert e of layer l for prompt rows.
    card_of: Vec<Vec<u8>>,
    /// `store_ix[l]`: expert number of every store index of layer l (first index, numbers).
    exp_of: Vec<(usize, Vec<u32>)>,
    /// The layers whose experts are in the slot sets (or on their way), and the cards whose upload is not waited for yet.
    streamed: Vec<Option<usize>>,
    /// Slot set of every layer.
    slot_ix: Vec<usize>,
    up: Vec<bool>,
    ids: Vec<i32>,
    wts: Vec<f32>,
    mrg: Vec<f32>,
    pos_h: Vec<i32>,
    cs_h: Vec<f32>,
    stager: Option<Stager>,
    /// Shares of the uploaded experts per card (GLM_PF_DEAL).
    deal_w: Vec<f64>,
    /// `ram[l]`: layer l's RAM experts in store order, with their picks per token.
    ram: Vec<Vec<RamExp>>,
    /// The current pass's plan of every layer (None: every RAM expert as `deal` says; the upload bench).
    plan: Vec<Option<LayerPlan>>,
    /// The CPU side of the pass, made at the first pass that needs it, and the pairs it takes a sub-window.
    cpu: Option<CpuSide>,
    ycap: usize,
    /// GLM_PF_ASYNC_Y=1: the other cards' results go to the layer's card on its copy stream, each as soon as that card's experts
    /// are done, ordered by events (no host wait a copy); results of a card without a peer link to the layer's card go through
    /// `ystage` (pinned, a region per card) on both cards' streams.
    pub(crate) async_y: bool,
    ystage: Option<HostBuffer<f32>>,
    /// GLM_PF_SHARED_SIDE=1: a MoE window's shared expert on the layer card's side stream, beside the routed experts and the
    /// copies; the sums wait for it (the same kernels on the same inputs: same bits).
    pub(crate) shared_side: bool,
    /// GLM_PF_REORDER_ROWS: most rows of a pass whose windows' attention all run before the layer's experts (0: off; set by the
    /// buffers made at the start), and while a window's experts run from those buffers, where its records / x1 / ys / weights are.
    pub(crate) reorder_rows: usize,
    /// Rows the reorder buffers hold (made at the start; `reorder_rows` can be lowered / raised up to this at run time).
    reorder_cap: usize,
    src_over: Option<(DevPtr, DevPtr, DevPtr, DevPtr)>,
    /// GLM_PF_HALVES=1 (one slot set): every card's share of a layer in two halves (regions A / B of the slot set); during
    /// layer l's last window the next MoE layer `pf_next`'s first half uploads into A as soon as l's first-half experts are done,
    /// its second half into B after l's second half, so the upload of l + 1 runs beside l's experts and sums. Tables
    /// alternate (`tab_ix`) and go from pinned memory (`tabh`). Needs every store thread's uploads off the engine thread
    /// (GLM_PF_STAGE_ALL=1 or 2).
    pub(crate) halves: bool,
    pub(crate) pf_next: Option<usize>,
    tab_ix: Vec<usize>,
    tabh: Vec<HostBuffer<GTab>>,
}

/// Buffers of the RAM experts computed on the CPU: the executor, a window's activation records (pinned) and the pairs'
/// result rows (pinned, mapped: the weighted sum reads them in place).
pub(crate) struct CpuSide {
    pexec: PExec,
    xa: HostBuffer<u8>,
    y: HostBuffer<f32>,
}

/// One copy for the stager: `len` bytes at `src` to the host stage at `stage`, then from there to `dev` on card `card`.
struct Item {
    card: usize,
    src: usize,
    len: usize,
    stage: usize,
    dev: u64,
}

struct StShared {
    q: std::sync::Mutex<std::collections::VecDeque<Item>>,
    cv: std::sync::Condvar,
    pending: std::sync::atomic::AtomicUsize,
    failed: std::sync::atomic::AtomicI32,
    stop: std::sync::atomic::AtomicBool,
    /// Per card: the raw context and upload stream.
    cards: Vec<(usize, usize)>,
}

/// The far half of an upload. A card reads host memory of its own socket at the speed of its link, also with the
/// other cards busy; three cards reading the other socket's memory at once share about 14 GB/s (M3, STATUS-M3.md).
/// So the slices of the store threads on the other socket ("far") are first copied by CPU threads of that socket
/// into pinned memory on the cards' socket and uploaded from there; the near slices go straight from the store.
/// `GLM_PF_NEAR` = the NUMA nodes of the cards' socket (the launcher sets it); unset: no staging.
pub(crate) struct Stager {
    /// `far[t]`: store thread t's slices go through the copy threads; `direct[t]`: without the stage (the copy thread itself
    /// uploads straight from the store; GLM_PF_STAGE_ALL=2 for the near threads).
    far: Vec<bool>,
    direct: Vec<bool>,
    /// The near store threads (the cards' socket), and whether they have copy threads (loaded with GLM_PF_STAGE_ALL=2).
    near_t: Vec<bool>,
    near_workers: bool,
    /// Off: every slice goes straight from the store (measurements).
    on: bool,
    /// Per card: the stage (address, bytes).
    stage: Vec<(usize, usize)>,
    sh: std::sync::Arc<StShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl Stager {
    fn setup(e: &mut Engine) -> Result<()> {
        use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize};
        let Ok(near) = std::env::var("GLM_PF_NEAR") else { return Ok(()) };
        let near: Vec<usize> = near.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let Some(store) = e.exec.as_ref().map(|x| x.store()) else { return Ok(()) };
        let topo = &store.topo;
        let tpn = topo.tpn();
        // GLM_PF_STAGE_ALL: the near threads' slices go through the copy threads too. Without the store's registration (GLM_PF_REG=0, the
        // live setting) a near slice is pageable memory: its upload runs through the driver's own staging and holds the engine thread
        // for the whole copy (the "CPU" time of a pass, ~8.7 s for 241 GB, serial with the cards' work). Posted to the copy threads, every
        // upload runs beside attention / dense; the bytes that arrive are the same.
        //   1: through this stage as well (pinned memory for a card's whole share of a layer: about twice today's stage);
        //   2: the copy thread of the near store thread uploads its pageable slice itself (no more pinned memory; the driver stages it).
        let all = std::env::var("GLM_PF_STAGE_ALL").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0).min(2);
        let is_near = |t: usize| near.contains(&topo.ids[t / tpn]);
        let far: Vec<bool> = (0..topo.threads()).map(|t| all > 0 || !is_near(t)).collect();
        let direct: Vec<bool> = (0..topo.threads()).map(|t| all == 2 && is_near(t)).collect();
        if near.is_empty() || !far.iter().any(|f| *f) {
            return Ok(());
        }
        let pf = e.pf.as_ref().unwrap();
        let nc = e.cards.len();
        let mut stage = Vec::new();
        let mut mask = 0u64;
        for n in &near {
            mask |= 1 << n;
        }
        for c in 0..nc {
            let mut need = 0usize;
            // the MTP layer is a layer of the pass too (its share is larger: every one of its experts is in RAM)
            for l in (0..e.nl).chain(e.mtp.is_some().then_some(e.cfg.nl)) {
                let (a, b) = pf.deal[l][c];
                if b > a {
                    need = need.max(regions(store, a, b)?.iter().enumerate().filter(|(t, _)| far[*t] && !direct[*t]).map(|(_, r)| r.1).sum());
                }
            }
            let len = pf.streamed.len() * need.next_multiple_of(2 << 20).max(2 << 20);
            unsafe {
                let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
                if p == libc::MAP_FAILED {
                    bail!("no memory for the upload stage of card {c} ({len} bytes)");
                }
                // interleaved over the near nodes (MPOL_INTERLEAVE = 3), touched here
                libc::syscall(libc::SYS_mbind, p, len, 3usize, &mask as *const u64, 65usize, 0usize);
                std::ptr::write_bytes(p as *mut u8, 0, len);
                e.cards[0].ctx.bind()?;
                let r = fe_cuda::ffi::cuMemHostRegister_v2(p, len, 0x01);
                if r != 0 {
                    eprintln!("glm: WARNING: the driver refused to register the upload stage ({r:?}): no staging");
                    return Ok(());
                }
                stage.push((p as usize, len));
            }
        }
        let cards: Vec<(usize, usize)> = e.cards.iter().map(|c| (c.ctx.raw() as usize, c.pf.as_ref().unwrap().su2.raw() as usize)).collect();
        let sh = std::sync::Arc::new(StShared { q: Default::default(), cv: std::sync::Condvar::new(), pending: AtomicUsize::new(0),
            failed: AtomicI32::new(0), stop: AtomicBool::new(false), cards });
        // one worker on the CPU of every far store thread (the pool's threads sleep during a prompt pass)
        let cpus: Vec<usize> = topo.flat().into_iter().enumerate().filter(|(t, _)| far[*t]).map(|(_, c)| c).collect();
        let mut workers = Vec::new();
        for (i, cpu) in cpus.iter().copied().enumerate() {
            let sh = sh.clone();
            workers.push(std::thread::Builder::new().name(format!("glm-stage-{i}")).spawn(move || {
                fe_tq::pool::pin(cpu);
                loop {
                    let it = {
                        let mut q = sh.q.lock().unwrap();
                        loop {
                            if sh.stop.load(std::sync::atomic::Ordering::Acquire) {
                                return;
                            }
                            if let Some(it) = q.pop_front() {
                                break it;
                            }
                            q = sh.cv.wait(q).unwrap();
                        }
                    };
                    unsafe {
                        // stage 0: straight from the store (GLM_PF_STAGE_ALL=2; the driver stages the pageable source)
                        let from = if it.stage == 0 { it.src } else {
                            std::ptr::copy_nonoverlapping(it.src as *const u8, it.stage as *mut u8, it.len);
                            it.stage
                        };
                        let (ctx, s) = sh.cards[it.card];
                        let mut r = fe_cuda::ffi::cuCtxSetCurrent(ctx as _);
                        if r == 0 {
                            r = fe_cuda::ffi::cuMemcpyHtoDAsync_v2(it.dev, from as *const std::ffi::c_void, it.len, s as _);
                        }
                        if r != 0 {
                            sh.failed.store(r as i32, std::sync::atomic::Ordering::Release);
                        }
                    }
                    sh.pending.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                }
            })?);
        }
        eprintln!("glm: upload staging on{}: {} of {} store threads staged (cards' nodes {near:?}); stages {:?} MiB a card, {} copy threads", ["", " (GLM_PF_STAGE_ALL=1: every store thread through the stage)", " (GLM_PF_STAGE_ALL=2: near threads uploaded by the copy threads, no stage)"][all as usize],
            far.iter().zip(&direct).filter(|(f, d)| **f && !**d).count(), far.len(), stage.iter().map(|s| s.1 >> 20).collect::<Vec<_>>(), workers.len());
        let near_t: Vec<bool> = (0..topo.threads()).map(is_near).collect();
        e.pf.as_mut().unwrap().stager = Some(Stager { far, direct, near_t, near_workers: all == 2, on: true, stage, sh, workers });
        Ok(())
    }
    fn post(&self, it: Item) {
        self.sh.pending.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.sh.q.lock().unwrap().push_back(it);
        self.sh.cv.notify_one();
    }
    /// Returns when every posted copy is staged and its upload enqueued.
    fn wait(&self) -> Result<()> {
        while self.sh.pending.load(std::sync::atomic::Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        let f = self.sh.failed.load(std::sync::atomic::Ordering::Acquire);
        if f != 0 {
            bail!("a staged expert upload failed (CUDA error {f})");
        }
        Ok(())
    }
}
impl Drop for Stager {
    fn drop(&mut self) {
        self.sh.stop.store(true, std::sync::atomic::Ordering::Release);
        self.sh.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// What a dump callback gets after every layer.
pub struct PfOut<'a> {
    pub layer: usize,
    pub rows: usize,
    /// Row states after the layer, bf16 [rows][hid].
    pub hid: &'a [u16],
    /// Router picks, weights and margins of a MoE layer ([rows][8], [rows][8], [rows]); empty for a dense layer.
    pub ids: &'a [i32],
    pub wts: &'a [f32],
    pub mrg: &'a [f32],
    /// Top-k lists [rows][2048] of a full-indexer layer in the engine's `topk_layers` (rows past position 2,047 are valid).
    pub lists: Option<&'a [i32]>,
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Per store thread: where the slices of the experts [a, b) start in host memory, their length (with the spare bytes
/// the kernels may read after the last part) and their offset in a card's slot buffer.
fn regions(store: &Store, a: usize, b: usize) -> Result<Vec<(usize, usize, usize)>> {
    let nt = store.topo.threads();
    let mut v = Vec::with_capacity(nt);
    let mut off = 0usize;
    for t in 0..nt {
        let (pa, _) = store.piece(a, t).context("the RAM store is not striped")?;
        let (pb, span) = store.piece(b - 1, t).context("the RAM store is not striped")?;
        let (start, end) = (pa[0] as usize, pb[0] as usize + span);
        let len = (end - start + 64).next_multiple_of(64);
        v.push((start, len, off));
        off += len;
    }
    Ok(v)
}

impl Engine {
    /// Single-stream question: could a card take some of a decode layer's RAM picks? Times the upload of picked RAM experts
    /// (their 32 slices, straight from the registered store) into the slots of the prompt path: k = 1, 2 experts of a layer
    /// to the layer's card; one expert's slices dealt over all cards at once (8 slices each). `reps` random experts each.
    /// Against it: the CPU's time a pick (fe-tq call / RAM picks of the decode accounting).
    pub fn xup_bench(&mut self, reps: usize) -> Result<String> {
        let nc = self.cards.len();
        let Some(exec) = self.exec.as_ref() else { bail!("no RAM experts") };
        let st = exec.store();
        let mut rep = String::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % n as u64) as usize
        };
        // RAM experts by card (the layers of the card)
        let by_card: Vec<Vec<usize>> = (0..nc).map(|c| self.cards[c].range.clone().flat_map(|l| self.ram_ix[l].iter().copied().filter(|&i| i >= 0).map(|i| i as usize)).collect()).collect();
        let up = |e: &Engine, c: usize, ex: &[usize], part: Option<(usize, usize)>| -> Result<(f64, usize)> {
            let card = &e.cards[c];
            let pc = card.pf.as_ref().context("no prompt path buffers")?;
            card.ctx.bind()?;
            let base = pc.slots.ptr().0;
            let mut off = 0usize;
            let mut bytes = 0usize;
            unsafe {
                pc.su.record(&pc.ev0)?;
                for &x in ex {
                    for (t, &(src, len, _)) in regions(st, x, x + 1)?.iter().enumerate() {
                        if let Some((a, b)) = part {
                            if t < a || t >= b {
                                continue;
                            }
                        }
                        pc.su.memcpy_htod(DevPtr(base + off as u64), std::slice::from_raw_parts(src as *const u8, len))?;
                        off += len.next_multiple_of(256);
                        bytes += len;
                    }
                }
                pc.su.record(&pc.ev1)?;
            }
            Ok((0.0, bytes))
        };
        let wait = |e: &Engine, c: usize| -> Result<f64> {
            let pc = e.cards[c].pf.as_ref().unwrap();
            e.cards[c].ctx.bind()?;
            pc.su.sync()?;
            Ok(pc.ev1.elapsed_since(&pc.ev0)? as f64)
        };
        for k in [1usize, 2] {
            for c in 0..nc {
                if by_card[c].is_empty() {
                    continue;
                }
                let (mut ms, mut by) = (Vec::new(), 0usize);
                for _ in 0..reps {
                    let ex: Vec<usize> = (0..k).map(|_| by_card[c][next(by_card[c].len())]).collect();
                    by = up(self, c, &ex, None)?.1;
                    ms.push(wait(self, c)?);
                }
                ms.sort_by(|a, b| a.total_cmp(b));
                rep += &format!("{k} picked RAM expert(s) to card {c} (its layers' experts, {:.1} MB): median {:.3} ms, best {:.3}, worst {:.3} = {:.1} GB/s\n", by as f64 / 1e6,
                    ms[ms.len() / 2], ms[0], ms[ms.len() - 1], by as f64 / 1e6 / ms[ms.len() / 2]);
            }
        }
        // per-copy cost: 1 and 8 neighbouring experts of the store as 32 copies (one a store thread), card 1 (or the last card)
        {
            let c = 1.min(nc - 1);
            let x0 = by_card[c].first().copied().unwrap_or(0);
            for k in [1usize, 8] {
                let card = &self.cards[c];
                let pc = card.pf.as_ref().unwrap();
                card.ctx.bind()?;
                let rg = regions(st, x0, x0 + k)?;
                let by: usize = rg.iter().map(|r| r.1).sum();
                let mut ms = Vec::new();
                for _ in 0..reps {
                    unsafe {
                        pc.su.record(&pc.ev0)?;
                        for &(src, len, off) in &rg {
                            pc.su.memcpy_htod(DevPtr(pc.slots.ptr().0 + off as u64), std::slice::from_raw_parts(src as *const u8, len))?;
                        }
                        pc.su.record(&pc.ev1)?;
                    }
                    pc.su.sync()?;
                    ms.push(pc.ev1.elapsed_since(&pc.ev0)? as f64);
                }
                ms.sort_by(|a, b| a.total_cmp(b));
                rep += &format!("{k} neighbouring store experts to card {c} as 32 copies ({:.1} MB, {:.0} KB a copy): median {:.3} ms = {:.1} GB/s\n", by as f64 / 1e6,
                    by as f64 / 32e3, ms[ms.len() / 2], by as f64 / 1e6 / ms[ms.len() / 2]);
            }
        }
        // one expert dealt over all cards (8 store threads' slices each), all copies in flight together
        let all: Vec<usize> = by_card.iter().flatten().copied().collect();
        let mut ms = Vec::new();
        let mut by = 0;
        for _ in 0..reps {
            let x = all[next(all.len())];
            by = 0;
            for c in 0..nc {
                by += up(self, c, &[x], Some((c * 32 / nc, (c + 1) * 32 / nc)))?.1;
            }
            let mut m = 0f64;
            for c in 0..nc {
                m = m.max(wait(self, c)?);
            }
            ms.push(m);
        }
        ms.sort_by(|a, b| a.total_cmp(b));
        rep += &format!("1 RAM expert dealt over {nc} cards ({:.1} MB, a quarter each, at once): median {:.3} ms (slowest card), best {:.3}, worst {:.3} = {:.1} GB/s\n",
            by as f64 / 1e6, ms[ms.len() / 2], ms[0], ms[ms.len() - 1], by as f64 / 1e6 / ms[ms.len() / 2]);
        Ok(rep)
    }
}

/// What [`alloc`] decided, for [`finish`].
pub(crate) struct PfPlan {
    n: usize,
    wrows: usize,
    pcap: usize,
    rcap: usize,
    deal: Vec<Vec<(usize, usize)>>,
    card_of: Vec<Vec<u8>>,
    exp_of: Vec<(usize, Vec<u32>)>,
    slot_cap: Vec<usize>,
    nslot: usize,
    deal_w: Vec<f64>,
    ram: Vec<Vec<RamExp>>,
    slot_fit: bool,
}

/// First half of the prompt path's set-up, before the RAM experts are read (so a card that is too small stops the
/// start early): the split of every layer's RAM experts over the cards and the buffers on every card.
/// `ram_ix[l][e]` = store index of a RAM expert (-1: on a card), `ram_bytes[i]` = blob bytes of store index i.
/// `mtp`: the MTP layer (index cfg.nl, every expert in RAM) is a layer of the pass too (crate::mtp). The tables are indexed by layer
/// number and have cfg.nl + 1 entries.
/// `heat[i]`: router picks per token of store index i (crate::cpupf B). GLM_PF_SLOT_FIT=1 with GLM_PF_CPU_M=m* sizes the slots for
/// the experts a pass of `n` rows uploads under B (fewer than all): a later pass with more busy experts keeps the excess on the CPU.
pub(crate) fn alloc(cfg: &Cfg, nl: usize, ctx: usize, cards: &mut [Card], ram_ix: &[Vec<i32>], ram_bytes: &[u64], heat: &[f64], n: usize, mtp: bool) -> Result<PfPlan> {
    let nc = cards.len();
    let (hid, nff) = (cfg.hid, cfg.moe_inter);
    let n = n.min(ctx);
    let wrows = env_usize("GLM_PF_W", 2048).clamp(8, n.max(8));
    let tile = env_usize("GLM_PF_T", 256).clamp(1, wrows);
    let pcap = env_usize("GLM_PF_PCAP", 4096).max(64);
    let rcap = if nc > 1 { 2 * pcap } else { 0 };
    // GLM_PF_REORDER_ROWS=R: passes of more than one window and at most R rows run all of a layer's windows' attention first
    // (buffers for R rows a card: ~30 KB a row)
    let rrows = { let r = env_usize("GLM_PF_REORDER_ROWS", 0).min(n); if r > wrows { r } else { 0 } };
    // GLM_PF_SLOTS=2: a second set of expert slots a card, so the next layer's upload starts while this layer's experts run
    let nslot = env_usize("GLM_PF_SLOTS", 1).clamp(1, 2);
    // shares of a layer's RAM experts per card (GLM_PF_DEAL=1,2,2,1: by link width; default equal)
    let wts: Vec<f64> = match std::env::var("GLM_PF_DEAL") {
        Ok(s) => {
            let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if v.len() != nc || v.iter().any(|x| *x < 0.0) || v.iter().sum::<f64>() <= 0.0 {
                bail!("GLM_PF_DEAL={s}: need {nc} shares");
            }
            v
        }
        Err(_) => vec![1.0; nc],
    };
    let nt = cfg.nl + 1;
    let mut deal = vec![vec![(0usize, 0usize); nc]; nt];
    let mut card_of = vec![Vec::new(); nt];
    let mut exp_of = vec![(0usize, Vec::new()); nt];
    let mut slot_cap = vec![0usize; nc];
    let mut ram_l: Vec<Vec<RamExp>> = vec![Vec::new(); nt];
    let m_fit = cpupf::env_or("GLM_PF_CPU_M", cpupf::CPU_M);
    let slot_fit = std::env::var("GLM_PF_SLOT_FIT").is_ok_and(|v| v == "1") && m_fit > 0;
    let mut full_cap = vec![0usize; nc];
    for l in (0..nl).chain(mtp.then_some(cfg.nl)) {
        if cfg.dense[l] {
            continue;
        }
        let h = cards.iter().position(|c| c.range.contains(&l)).unwrap_or(nc - 1) as u8;
        card_of[l] = vec![h; cfg.n_exp];
        let ram: Vec<(usize, u32)> = ram_ix[l].iter().enumerate().filter(|(_, s)| **s >= 0).map(|(i, s)| (*s as usize, i as u32)).collect();
        if ram.is_empty() {
            continue;
        }
        let (a0, m) = (ram[0].0, ram.len());
        if ram.iter().enumerate().any(|(j, r)| r.0 != a0 + j) {
            bail!("layer {l}: the RAM experts are not consecutive in the store");
        }
        exp_of[l] = (a0, ram.iter().map(|r| r.1).collect());
        ram_l[l] = ram.iter().map(|r| RamExp { si: r.0, e: r.1, heat: heat[r.0] }).collect();
        if slot_fit {
            let h = cards.iter().position(|c| c.range.contains(&l)).unwrap_or(nc - 1) as u8;
            let bp = cpupf::plan_layer(cfg.n_exp, h, &ram_l[l], nc, &wts, n, m_fit, false);
            for c in 0..nc {
                let bytes: usize = bp.up[c].iter().map(|&si| ram_bytes[si] as usize + 32 * 6 * 128).sum::<usize>() + bp.runs(c).len() * 32 * 128;
                slot_cap[c] = slot_cap[c].max(if bp.up[c].is_empty() { 0 } else { bytes });
            }
        }
        let total: f64 = wts.iter().sum();
        let (mut cum, mut a) = (0.0, a0);
        for c in 0..nc {
            cum += wts[c];
            let b = (if c == nc - 1 { a0 + m } else { a0 + (m as f64 * cum / total).round() as usize }).max(a);
            deal[l][c] = (a, b);
            for si in a..b {
                card_of[l][exp_of[l].1[si - a0] as usize] = c as u8;
            }
            // blob bytes + the store's padding (64 spare bytes and rounding for each of 6 parts in 32 slices) + slack
            let bytes: usize = (a..b).map(|si| ram_bytes[si] as usize + 32 * 6 * 128).sum::<usize>() + 32 * 128;
            full_cap[c] = full_cap[c].max(if b > a { bytes } else { 0 });
            if !slot_fit {
                slot_cap[c] = full_cap[c];
            }
            a = b;
        }
    }
    // what B would need: the slot set a card needs for a pass of n rows at m* = 16 / 32 / 64, against every RAM expert
    {
        let mut need = Vec::new();
        for m in [16usize, 32, 64] {
            let mut cap = vec![0usize; nc];
            for l in (0..nl).chain(mtp.then_some(cfg.nl)) {
                if cfg.dense[l] || ram_l[l].is_empty() {
                    continue;
                }
                let h = cards.iter().position(|c| c.range.contains(&l)).unwrap_or(nc - 1) as u8;
                let bp = cpupf::plan_layer(cfg.n_exp, h, &ram_l[l], nc, &wts, n, m, false);
                for c in 0..nc {
                    let bytes: usize = bp.up[c].iter().map(|&si| ram_bytes[si] as usize + 32 * 6 * 128).sum::<usize>() + bp.runs(c).len() * 32 * 128;
                    cap[c] = cap[c].max(bytes);
                }
            }
            need.push(format!("m* {m}: {:?}", cap.iter().map(|b| b >> 20).collect::<Vec<_>>()));
        }
        eprintln!("glm: B slot sets for a pass of {n} rows (MiB a card): {}; every RAM expert: {:?}", need.join(", "), full_cap.iter().map(|b| b >> 20).collect::<Vec<_>>());
    }
    if slot_fit {
        eprintln!("glm: slots sized for B (GLM_PF_SLOT_FIT, m* {m_fit}, {n} rows): {:?} MiB a card against {:?} for every RAM expert",
            slot_cap.iter().map(|b| b >> 20).collect::<Vec<_>>(), full_cap.iter().map(|b| b >> 20).collect::<Vec<_>>());
    }
    let lmax = if ctx > TOPK { n } else { 1 };
    let mut need = Vec::new();
    for c in 0..nc {
        let card = &mut cards[c];
        card.ctx.bind()?;
        let (free0, _) = fe_cuda::mem_info()?;
        let ff = if card.range.clone().any(|l| cfg.dense[l]) { cfg.inter } else { cfg.moe_inter };
        let mk = || -> Result<PfCard> {
            Ok(PfCard {
                w: Work::new(cfg, wrows, tile, ctx, ff, false, false)?,
                x: DeviceBuffer::zeroed(n * hid)?,
                pos: DeviceBuffer::zeroed(n)?,
                cs: DeviceBuffer::zeroed(n * 64)?,
                list: DeviceBuffer::zeroed(lmax * TOPK)?,
                xa: DeviceBuffer::zeroed(wrows * fe_glmt::act_ld(hid))?,
                tab: DeviceBuffer::zeroed(nslot.max(2) * cfg.n_exp)?,
                jobs: DeviceBuffer::zeroed(pcap + cfg.n_exp)?,
                arow: DeviceBuffer::zeroed(pcap)?,
                hf: DeviceBuffer::zeroed(pcap * nff)?,
                ha: DeviceBuffer::zeroed(pcap * fe_glmt::act_ld(nff))?,
                y: DeviceBuffer::zeroed(pcap * hid)?,
                yrecv: DeviceBuffer::zeroed((rcap * hid).max(1))?,
                src: DeviceBuffer::zeroed(wrows * 8)?,
                rx1: DeviceBuffer::zeroed(rrows * hid)?,
                rys: DeviceBuffer::zeroed(rrows * hid)?,
                rxa: DeviceBuffer::zeroed(rrows * fe_glmt::act_ld(hid))?,
                rwts: DeviceBuffer::zeroed(rrows * 8)?,
                slots: DeviceBuffer::zeroed(nslot * (slot_cap[c] + 4096))?,
                scap: slot_cap[c] + 4096,
                su: Stream::new()?,
                ev0: Event::new()?,
                ev1: Event::new()?,
                su2: Stream::new()?,
                evy: Event::new_no_timing()?,
                evh: Event::new_no_timing()?,
                evc: Event::new_no_timing()?,
                sy: Stream::new()?,
                evr: Event::new_no_timing()?,
                evs: Event::new_no_timing()?,
                eva: Event::new_no_timing()?,
                evb: Event::new_no_timing()?,
            })
        };
        let pc = mk().with_context(|| format!("card {}: the prompt path's buffers for {n} rows do not fit ({:.2} GiB free before them; \
            smaller windows GLM_PF_W / tiles GLM_PF_T / pairs GLM_PF_PCAP need less)", card.ctx.ordinal(), free0 as f64 / (1u64 << 30) as f64))?;
        let (free1, _) = fe_cuda::mem_info()?;
        need.push(format!("card {}: {:.2} GiB ({:.2} for streamed experts), {:.2} GiB left", card.ctx.ordinal(),
            (free0 - free1) as f64 / (1u64 << 30) as f64, slot_cap[c] as f64 / (1u64 << 30) as f64, free1 as f64 / (1u64 << 30) as f64));
        card.pf = Some(pc);
    }
    eprintln!("glm: prompt path for {n} rows, windows of {wrows}, attention tiles of {tile}, {pcap} pairs a card and sub-window, expert shares {wts:?}: {}",
        need.join("; "));
    Ok(PfPlan { n, wrows, pcap, rcap, deal, card_of, exp_of, slot_cap, nslot, deal_w: wts, ram: ram_l, slot_fit })
}

/// Second half, after the RAM experts are in memory: their memory is registered with the driver, so uploads go
/// straight from it, and the slot sizes are checked against the store's real layout.
pub(crate) fn finish(e: &mut Engine, p: PfPlan) -> Result<()> {
    let nc = e.cards.len();
    let hid = e.cfg.hid;
    if let Some(st) = e.exec.as_ref().map(|x| x.store()) {
        if st.topo.threads() != 32 {
            bail!("the prompt path needs a RAM store of 32 threads (has {})", st.topo.threads());
        }
        for l in (0..e.nl).chain(e.mtp.is_some().then_some(e.cfg.nl)) {
            for c in 0..nc {
                let (a, b) = p.deal[l][c];
                if b > a && !p.slot_fit {
                    let need: usize = regions(st, a, b)?.iter().map(|r| r.1).sum();
                    if need > p.slot_cap[c] + 4096 {
                        bail!("layer {l}: card {c}'s share of the RAM experts takes {need} bytes, {} were set aside", p.slot_cap[c]);
                    }
                }
            }
        }
        if std::env::var("GLM_PF_REG").map_or(true, |v| v != "0") {
            e.cards[0].ctx.bind()?;
            let t0 = Instant::now();
            let (mut bytes, mut bad) = (0usize, 0);
            // the MTP experts lie at the end of every arena: they stay out of the registration (3.6 GiB less pinned memory; their
            // uploads in the MTP layer's prompt pass go through the driver's staging); GLM_PF_REG_MTP=1 registers them too
            let mtp_first = if e.mtp.is_some() && std::env::var("GLM_PF_REG_MTP").map_or(true, |v| v != "1") {
                e.ram_ix.get(e.cfg.nl).and_then(|v| v.first()).map(|&x| x as usize).filter(|&f| f > 0)
            } else {
                None
            };
            // a watchdog: an arena whose registration does not return within GLM_PF_REG_STALL seconds (default 180) stops the
            // process with a log line (seen: the kernel stuck in reclaim / compaction while pinning, the load hanging for hours)
            let prog = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let fin = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stall = std::env::var("GLM_PF_REG_STALL").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(180);
            let nth = st.topo.threads();
            {
                let (prog, fin) = (prog.clone(), fin.clone());
                std::thread::spawn(move || {
                    let (mut last, mut since) = (usize::MAX, Instant::now());
                    let tw = Instant::now();
                    while !fin.load(std::sync::atomic::Ordering::Acquire) {
                        std::thread::sleep(std::time::Duration::from_secs(2));
                        let p = prog.load(std::sync::atomic::Ordering::Acquire);
                        if p != last {
                            last = p;
                            since = Instant::now();
                        } else if since.elapsed().as_secs() >= stall {
                            eprintln!("glm: ERROR: registering the RAM store with the driver made no progress for {stall} s ({p} of {nth} arenas done, \
                                {:.0} s in): stopping. GLM_PF_REG=0 starts without the registration (slower prompt uploads).", tw.elapsed().as_secs_f64());
                            std::process::exit(3);
                        }
                        if tw.elapsed().as_secs() % 30 < 2 {
                            eprintln!("glm: registration: {p} of {nth} arenas, {:.0} s", tw.elapsed().as_secs_f64());
                        }
                    }
                });
            }
            // Which arenas: with the far-socket stage (GLM_PF_NEAR) the far threads' slices are copied by CPU threads into the pinned
            // stage and uploaded from there, never straight from the store, so only the near threads' arenas are registered
            // (GLM_PF_REG_FAR=1: all). The driver's bookkeeping of a registration measured about 4-5% of the pinned bytes in kernel
            // memory on the arena's node (f1 / 128K loads: ~1.2 GiB a node for 4 arenas of 7 GiB); a node short of memory then stalls in
            // reclaim / compaction inside the call. So an arena is registered only while every node keeps GLM_PF_REG_NODE_MIB (default
            // 768) and the machine GLM_PF_REG_RESERVE_MIB (default 4096) beyond the estimate; the others take the unpinned path (correct,
            // slower uploads), and the log says which.
            let near: Option<Vec<usize>> = std::env::var("GLM_PF_NEAR").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect());
            let far_too = std::env::var("GLM_PF_REG_FAR").is_ok_and(|v| v == "1");
            let tpn = st.topo.tpn();
            let node_of = |t: usize| st.topo.ids[t / tpn];
            let node_min = std::env::var("GLM_PF_REG_NODE_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(768);
            let reserve = std::env::var("GLM_PF_REG_RESERVE_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4096);
            let free0 = crate::load::node_free_mib();
            let mem_free = || -> u64 {
                std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| s.lines().find(|l| l.starts_with("MemFree:"))
                    .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())).unwrap_or(0) / 1024
            };
            let mf0 = mem_free();
            let (mut skipped_far, mut skipped_mem) = (0usize, Vec::new());
            for t in 0..nth {
                let (ptr, len0) = st.arena(t);
                let len = match mtp_first.and_then(|f| st.piece(f - 1, t)) {
                    Some((p, b)) => (p[0] as usize + b - ptr as usize).next_multiple_of(4096).min(len0),
                    None => len0,
                };
                let staged = near.as_ref().is_some_and(|n| !n.is_empty() && !n.contains(&node_of(t)));
                if staged && !far_too {
                    skipped_far += 1;
                    prog.store(t + 1, std::sync::atomic::Ordering::Release);
                    continue;
                }
                let est = (len as u64 >> 20) * 5 / 100;
                let nf = crate::load::node_free_mib();
                let n = node_of(t);
                if nf.get(n).copied().unwrap_or(0) < est + node_min || mem_free() < est + reserve {
                    skipped_mem.push(t);
                    prog.store(t + 1, std::sync::atomic::Ordering::Release);
                    continue;
                }
                let r = unsafe { fe_cuda::ffi::cuMemHostRegister_v2(ptr as *mut std::ffi::c_void, len, 0x01) };
                if r != 0 {
                    bad = r as i32;
                    break;
                }
                bytes += len;
                prog.store(t + 1, std::sync::atomic::Ordering::Release);
            }
            fin.store(true, std::sync::atomic::Ordering::Release);
            let free1 = crate::load::node_free_mib();
            eprintln!("glm: registration: {} arenas left to the far-socket stage, {} left out for memory {:?}; free MiB before {mf0} / after {} \
                (per node before {free0:?}, after {free1:?})", skipped_far, skipped_mem.len(), skipped_mem, mem_free());
            if bad == 0 {
                eprintln!("glm: RAM store registered with the driver for direct uploads: {:.1} GiB in {:.1} s", bytes as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f64());
            } else {
                eprintln!("glm: WARNING: the driver refused to register the RAM store (error {bad} after {:.1} GiB): expert uploads go through \
                    the driver's own staging (slower)", bytes as f64 / (1u64 << 30) as f64);
            }
        }
    }
    let n = p.n;
    e.tp.size_for(p.wrows.max(RMAX), e.cfg.heads * e.cfg.vdim, hid)?;
    let stage_bytes = (n * hid * 2).max(p.pcap * hid * 4).max(p.wrows * fe_glmt::act_ld(hid)).max(RMAX * hid * 2);
    e.stage = HostBuffer::<u8>::alloc(stage_bytes)?;
    let (nl, nlm) = (e.nl, e.cfg.nl);
    e.pf = Some(Pf { n, wrows: p.wrows, pcap: p.pcap, rcap: p.rcap, deal: p.deal, card_of: p.card_of, exp_of: p.exp_of, streamed: vec![None; p.nslot], slot_ix: {
            let mut k = 0;
            (0..nlm + 1).map(|l| if e.cfg.dense[l] || (l >= nl && l != nlm) { 0 } else { k += 1; (k - 1) % p.nslot }).collect()
        },
        up: vec![false; nc], ids: vec![0; n * 8], wts: vec![0.0; n * 8], mrg: vec![0.0; n], pos_h: vec![0; n], cs_h: vec![0.0; n * 64], stager: None,
        deal_w: p.deal_w, ram: p.ram, plan: vec![None; nlm + 1], cpu: None, ycap: cpupf::env_or("GLM_PF_CPU_PCAP", 4 * p.wrows).max(64),
        async_y: std::env::var("GLM_PF_ASYNC_Y").is_ok_and(|v| v == "1"), ystage: None,
        shared_side: std::env::var("GLM_PF_SHARED_SIDE").is_ok_and(|v| v == "1"),
        halves: std::env::var("GLM_PF_HALVES").is_ok_and(|v| v == "1") && p.nslot == 1, pf_next: None,
        reorder_rows: { let r = env_usize("GLM_PF_REORDER_ROWS", 0).min(n); if r > p.wrows { r } else { 0 } },
        reorder_cap: { let r = env_usize("GLM_PF_REORDER_ROWS", 0).min(n); if r > p.wrows { r } else { 0 } }, src_over: None,
        tab_ix: {
            let mut k = 0;
            (0..nlm + 1).map(|l| if e.cfg.dense[l] || (l >= nl && l != nlm) { 0 } else { k += 1; (k - 1) % 2 }).collect()
        },
        tabh: Vec::new() });
    Stager::setup(e)?;
    if e.pf.as_ref().unwrap().halves {
        let ok = e.pf.as_ref().unwrap().stager.as_ref().is_some_and(|s| s.far.iter().all(|f| *f));
        if !ok {
            eprintln!("glm: WARNING: GLM_PF_HALVES needs every store thread's uploads on the copy threads (GLM_PF_STAGE_ALL=1 or 2, with GLM_PF_NEAR): halves off");
            e.pf.as_mut().unwrap().halves = false;
        } else {
            let ne = e.cfg.n_exp;
            let mut th = Vec::new();
            for c in e.cards.iter() {
                c.ctx.bind()?;
                th.push(HostBuffer::<GTab>::alloc(2 * ne)?);
            }
            e.pf.as_mut().unwrap().tabh = th;
            eprintln!("glm: prompt path: expert uploads in two halves a layer, the next layer's halves beside this layer's experts (GLM_PF_HALVES)");
        }
    }
    Ok(())
}

fn bf16_round(f: f32) -> f32 {
    let b = f.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

impl Engine {
    /// Turns the host stage of the far uploads on or off (it exists when GLM_PF_NEAR was set at the start). Returns whether it is on.
    pub fn set_staging(&mut self, on: bool) -> bool {
        match self.pf.as_mut().and_then(|p| p.stager.as_mut()) {
            Some(s) => {
                s.on = on;
                on
            }
            None => false,
        }
    }

    /// With the stage loaded for GLM_PF_STAGE_ALL=2: the near store threads' uploads by the copy threads (true) or by the engine thread
    /// as before (false). Returns the setting in force (false when the copy threads for them were not made at the start).
    pub fn set_stage_direct(&mut self, on: bool) -> bool {
        match self.pf.as_mut().and_then(|p| p.stager.as_mut()) {
            Some(s) if s.near_workers => {
                for t in 0..s.far.len() {
                    s.direct[t] = on && s.near_t[t];
                    s.far[t] = !s.near_t[t] || on;
                }
                on
            }
            _ => false,
        }
    }

    /// Most rows a prompt pass takes (0 without the prompt path).
    pub fn pf_rows(&self) -> usize {
        self.pf.as_ref().map_or(0, |p| p.n)
    }

    /// `bytes` from `src` on card `sc` to `dst` on card `dc`: a peer copy where the link has one, else through the
    /// pinned stage. The source card's stream must be idle. Returns when the copy is done.
    pub(crate) fn pf_xfer(&mut self, dc: usize, dst: DevPtr, sc: usize, src: DevPtr, bytes: usize) -> Result<()> {
        if self.p2p[sc][dc] {
            let d = &self.cards[dc];
            d.ctx.bind()?;
            d.ctx.copy_peer(dst, &self.cards[sc].ctx, src, bytes, &d.s)?;
            d.s.sync()?;
        } else {
            if bytes > self.stage.len() {
                bail!("a card-to-card copy of {bytes} bytes does not fit the host stage");
            }
            let s = &self.cards[sc];
            s.ctx.bind()?;
            unsafe { s.s.memcpy_dtoh(&mut self.stage.as_mut_slice()[..bytes], src)? };
            s.s.sync()?;
            let d = &self.cards[dc];
            d.ctx.bind()?;
            unsafe { d.s.memcpy_htod(dst, &self.stage.as_slice()[..bytes])? };
            d.s.sync()?;
        }
        Ok(())
    }

    /// The plan of a pass of `n` rows (crate::cpupf): A (nothing uploaded) when `n <= pf_cpu_rows`, else B with `pf_cpu_m`
    /// (0: every RAM expert uploaded, the pass of before). A card's uploads that do not fit its slot set (or its share of the
    /// host stage) leave the rest on the CPU. A changed plan empties the slot sets' bookkeeping.
    pub(crate) fn pf_plan(&mut self, n: usize, st: &mut PfStats) -> Result<()> {
        let have_cpu = self.exec.is_some();
        let all_cpu = have_cpu && self.pf_cpu_rows > 0 && n <= self.pf_cpu_rows;
        let m_star = if have_cpu { self.pf_cpu_m } else { 0 };
        let mtp_live = self.mtp_live();
        let Engine { cards, pf, exec, cfg, nl, .. } = self;
        let pf = pf.as_mut().unwrap();
        let nc = cards.len();
        let mut changed = false;
        for l in (0..*nl).chain(mtp_live.then_some(cfg.nl)) {
            if cfg.dense[l] || pf.ram[l].is_empty() {
                continue;
            }
            let home = cards.iter().position(|c| c.range.contains(&l)).unwrap_or(nc - 1) as u8;
            let mut p = cpupf::plan_layer(cfg.n_exp, home, &pf.ram[l], nc, &pf.deal_w, n, m_star, all_cpu);
            if let Some(store) = exec.as_ref().map(|x| x.store()) {
                let (a0, ex) = (pf.exp_of[l].0, &pf.exp_of[l].1);
                let exp_of = |si: usize| ex[si - a0];
                for c in 0..nc {
                    let scap = cards[c].pf.as_ref().unwrap().scap;
                    let stage = pf.stager.as_ref().filter(|s| s.on).map(|s| (s.far.iter().zip(&s.direct).map(|(f, d)| *f && !*d).collect::<Vec<bool>>(),
                        s.stage.get(c).map_or(0, |x| x.1 / pf.streamed.len())));
                    let fits = |rs: &[(usize, usize)]| -> bool {
                        let (mut tot, mut farb) = (0usize, 0usize);
                        for &(a, b) in rs {
                            let Ok(rg) = regions(store, a, b) else { return false };
                            for (t, r) in rg.iter().enumerate() {
                                tot += r.1;
                                if stage.as_ref().is_some_and(|s| s.0[t]) {
                                    farb += r.1;
                                }
                            }
                        }
                        tot <= scap && stage.as_ref().is_none_or(|s| farb <= s.1)
                    };
                    let k = cpupf::trim(&mut p, c, &exp_of, &fits);
                    if k > 0 {
                        eprintln!("glm: layer {l}: {k} experts of card {c}'s upload do not fit its slot set: they run on the CPU");
                    }
                    if pf.halves {
                        let half = (scap / 2) & !255;
                        let fits_half = |rs: &[(usize, usize)]| -> bool {
                            let mut tot = 0usize;
                            for &(a, b) in rs {
                                let Ok(rg) = regions(store, a, b) else { return false };
                                tot += rg.iter().map(|r| r.1).sum::<usize>();
                            }
                            tot <= half.min(scap - half)
                        };
                        let k = cpupf::halve(&mut p, c, &exp_of, &fits_half);
                        if k > 0 {
                            eprintln!("glm: layer {l}: {k} experts of card {c}'s upload do not fit the halves of its slot set: they run on the CPU");
                        }
                    }
                }
            }
            st.plan_cpu += p.cpu as u64;
            st.plan_up += p.up.iter().map(|u| u.len()).sum::<usize>() as u64;
            if pf.plan[l].as_ref() != Some(&p) {
                changed = true;
                pf.plan[l] = Some(p);
            }
        }
        if changed {
            // nothing of an earlier plan may still be on its way into the slots
            if let Some(sg) = pf.stager.as_ref() {
                sg.wait()?;
            }
            for (c, card) in cards.iter().enumerate() {
                if pf.up[c] {
                    card.ctx.bind()?;
                    let pc = card.pf.as_ref().unwrap();
                    pc.su2.sync()?;
                    pc.su.sync()?;
                    pf.up[c] = false;
                }
            }
            pf.streamed.fill(None);
        }
        Ok(())
    }

    /// The CPU side's buffers (made once, at the first pass that leaves experts on the CPU).
    fn pf_cpu_ready(&mut self) -> Result<()> {
        let hid = self.cfg.hid;
        let threads = self.exec.as_ref().context("RAM experts on the CPU without a RAM store")?.store().topo.threads();
        let pf = self.pf.as_mut().unwrap();
        if pf.cpu.is_none() {
            let (w, ycap) = (pf.wrows, pf.ycap);
            let t0 = Instant::now();
            self.cards[0].ctx.bind()?;
            let cpu = CpuSide { pexec: PExec::new(threads, w, ycap, w), xa: HostBuffer::alloc(w * fe_glmt::act_ld(hid))?, y: HostBuffer::alloc(ycap * hid)? };
            eprintln!("glm: CPU experts of the prompt path: windows of {w} rows, {ycap} pairs a sub-window, pinned {:.0} MiB ({:.2} s)",
                (cpu.xa.len() + cpu.y.len() * 4) as f64 / (1u64 << 20) as f64, t0.elapsed().as_secs_f64());
            pf.cpu = Some(cpu);
        }
        Ok(())
    }

    /// Starts the upload of layer `l`'s RAM experts to the cards (the ones the pass's plan uploads) and sets every card's
    /// expert table for the layer.
    pub(crate) fn pf_stream(&mut self, l: usize, st: &mut PfStats) -> Result<()> {
        self.pf_stream_h(l, 0, false, st)
    }

    /// [`pf_stream`](Self::pf_stream) by part. `part` 0: everything; with GLM_PF_HALVES 1 / 2: the first / second half of every
    /// card's share (slot regions A / B), and `wait`: each card's upload streams first wait for the card's mark that the
    /// region's previous experts are done (`eva` / `evb`, recorded after their last grouped launch). The table (both halves'
    /// addresses) is written with part 0 / 1; with halves it alternates between two tables by layer and goes asynchronously from
    /// pinned memory, so nothing on the host waits for the cards.
    pub(crate) fn pf_stream_h(&mut self, l: usize, part: u32, wait: bool, st: &mut PfStats) -> Result<()> {
        let Engine { cards, pf, exec, cfg, .. } = self;
        let pf = pf.as_mut().unwrap();
        if part != 2 && pf.streamed.contains(&Some(l)) {
            return Ok(());
        }
        let slot = pf.slot_ix[l];
        let halves = pf.halves && pf.plan.get(l).and_then(|p| p.as_ref()).is_some_and(|p| p.split.len() == cards.len());
        let t0 = Instant::now();
        let (hid, nff) = (cfg.hid, cfg.moe_inter);
        for (c, card) in cards.iter().enumerate() {
            let pc = card.pf.as_ref().unwrap();
            let mut tab = vec![GTab::default(); cfg.n_exp];
            if card.range.contains(&l) {
                if let Mlp::Moe { desc_h, .. } = &card.layers[l - card.range.start].mlp {
                    for (i, d) in desc_h.iter().enumerate() {
                        if d.base != 0 {
                            tab[i] = GTab::blob(d.base, fe_glmt::Fmt { bits: d.bits, group: d.group }, nff, hid);
                        }
                    }
                }
            }
            card.ctx.bind()?;
            // the parts of this card's share: (store indices, region offset in the slot set, region bytes)
            let list: Vec<usize> = match pf.plan.get(l).and_then(|p| p.as_ref()) {
                Some(p) => p.up[c].clone(),
                None => {
                    let (a, b) = pf.deal[l][c];
                    (a..b).collect()
                }
            };
            let half_off = (pc.scap / 2) & !255;
            let parts: Vec<(Vec<usize>, usize, usize)> = if halves {
                let sp = pf.plan[l].as_ref().unwrap().split[c].min(list.len());
                vec![(list[..sp].to_vec(), 0, half_off), (list[sp..].to_vec(), half_off, pc.scap - half_off)]
            } else {
                vec![(list, 0, pc.scap)]
            };
            let slot_base = pc.slots.ptr().0 + (slot * pc.scap) as u64;
            // segments a part: (source, bytes, offset in the slot set); the table gets every part's addresses
            let mut segs: Vec<Vec<(usize, usize, usize, usize)>> = Vec::new();
            for (pi, (pl, roff, rlen)) in parts.iter().enumerate() {
                let runs = cpupf::runs(pl);
                let mut v = Vec::new();
                if !runs.is_empty() {
                    let store = exec.as_ref().unwrap().store();
                    let (a0, ex) = &pf.exp_of[l];
                    let base = slot_base + *roff as u64;
                    let mut run_off = 0usize;
                    for &(a, b) in &runs {
                        let rg = regions(store, a, b)?;
                        for si in a..b {
                            let f = store.experts[si].fmt;
                            let mut g = GTab { bits: f.bits as u32, group: f.group as u32, ..Default::default() };
                            for (t, r) in rg.iter().enumerate() {
                                let (pp, _) = store.piece(si, t).unwrap();
                                for i in 0..6 {
                                    g.p[i][t] = base + (run_off + r.2 + pp[i] as usize - r.0) as u64;
                                }
                            }
                            tab[ex[si - a0] as usize] = g;
                        }
                        let len: usize = rg.iter().map(|r| r.1).sum();
                        if run_off + len > *rlen {
                            bail!("layer {l}: card {c}'s uploads (part {pi}) take more than their slot region ({rlen} bytes)");
                        }
                        v.extend(rg.iter().enumerate().map(|(t, r)| (t, r.0, r.1, roff + run_off + r.2)));
                        run_off += len;
                    }
                }
                segs.push(v);
            }
            if part != 2 {
                if halves {
                    // two tables, alternating by layer; written from pinned memory on the upload stream (no host wait)
                    let ti = pf.tab_ix[l];
                    let th = &mut pf.tabh[c];
                    th.as_mut_slice()[ti * cfg.n_exp..(ti + 1) * cfg.n_exp].copy_from_slice(&tab);
                    if wait {
                        pc.su.wait(&pc.eva)?;
                    }
                    unsafe { pc.su.memcpy_htod(pc.tab.ptr().add::<GTab>(ti * cfg.n_exp), &th.as_slice()[ti * cfg.n_exp..(ti + 1) * cfg.n_exp])? };
                } else {
                    // the table first: a blocking copy would wait for the uploads behind it
                    fe_cuda::memcpy_htod(pc.tab.ptr().add::<GTab>(slot * cfg.n_exp), &tab)?;
                }
            }
            let sel: Vec<usize> = match (halves, part) {
                (true, 1) => vec![0],
                (true, 2) => vec![1],
                (true, _) => vec![0, 1],
                (false, _) => vec![0],
            };
            if sel.iter().all(|&p| segs[p].is_empty()) {
                continue;
            }
            if wait && halves {
                let ev = if part == 2 { &pc.evb } else { &pc.eva };
                pc.su.wait(ev)?;
                pc.su2.wait(ev)?;
            }
            if part != 2 {
                pc.su.record(&pc.ev0)?;
            }
            // stage offsets: the first part's staged bytes come first (also when only the second part is posted now)
            let staged = |p: usize| -> usize {
                segs[p].iter().filter(|s| pf.stager.as_ref().is_some_and(|g| g.on && g.far[s.0] && !g.direct[s.0])).map(|s| s.2).sum()
            };
            let mut soff = if halves && part == 2 { staged(0) } else { 0 };
            for &p in &sel {
                for &(t, src, len, off) in &segs[p] {
                    let dev = slot_base + off as u64;
                    match pf.stager.as_ref().filter(|s| s.on && s.far[t]) {
                        Some(sg) if sg.direct[t] => sg.post(Item { card: c, src, len, stage: 0, dev }),
                        Some(sg) => {
                            sg.post(Item { card: c, src, len, stage: sg.stage[c].0 + slot * sg.stage[c].1 / pf.streamed.len() + soff, dev });
                            soff += len;
                            st.staged_bytes += len as u64;
                        }
                        None => unsafe { pc.su.memcpy_htod(DevPtr(dev), std::slice::from_raw_parts(src as *const u8, len))? },
                    }
                    st.stream_bytes += len as u64;
                }
            }
            pc.su.record(&pc.ev1)?;
            pf.up[c] = true;
        }
        if part != 1 {
            pf.streamed[slot] = Some(l);
        }
        st.t_cpu += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// One prompt pass: `toks` at the positions pos0 .. through every layer; the rows' K/V are stored as a decode step
    /// stores them and the last card keeps the final row states ([`Engine::head_rows`]). `dump` is called after every
    /// layer with the rows' states and router picks.
    pub fn prefill(&mut self, toks: &[u32], pos0: usize, mut dump: Option<&mut dyn FnMut(&PfOut) -> Result<()>>) -> Result<PfStats> {
        let n = toks.len();
        let (hid, nc) = (self.cfg.hid, self.cards.len());
        {
            let pf = self.pf.as_ref().context("the engine was opened without the prompt path (Opts::pf_rows)")?;
            if n == 0 || n > pf.n || pos0 + n > self.ctx {
                bail!("prompt pass of {n} rows at position {pos0}: at most {} rows, context {}", pf.n, self.ctx);
            }
        }
        let t_all = Instant::now();
        let ln = self.lane;
        self.dirty[ln] = self.dirty[ln].max((pos0 + n).min(TOPK));
        let mut st = PfStats { rows: n as u64, ..Default::default() };
        self.pf_plan(n, &mut st)?;
        if std::env::var("GLM_PF_FRESH").is_ok() {
            // measurements on a model of few layers: no layer's experts are left in a slot set from the pass before
            self.pf.as_mut().unwrap().streamed.fill(None);
        }
        self.preload_embeddings(toks)?;
        {
            let pf = self.pf.as_mut().unwrap();
            for r in 0..n {
                let p = pos0 + r;
                pf.pos_h[r] = p as i32;
                for i in 0..32 {
                    let a = p as f32 * self.inv_freq[i];
                    pf.cs_h[r * 64 + i] = bf16_round((a as f64).cos() as f32);
                    pf.cs_h[r * 64 + 32 + i] = bf16_round((a as f64).sin() as f32);
                }
            }
            let sg = unsafe { std::slice::from_raw_parts_mut(self.stage.as_mut_ptr() as *mut u16, n * hid) };
            for (r, t) in toks.iter().enumerate() {
                sg[r * hid..(r + 1) * hid].copy_from_slice(self.emb_row(*t));
            }
        }
        st.t_cpu += t_all.elapsed().as_secs_f64();
        // positions on every card and the rows on the first, before any expert upload is on its way (these copies block,
        // and a blocking copy waits for the card's upload stream too)
        let t0 = Instant::now();
        for ci in 0..nc {
            let (card, pf) = (&self.cards[ci], self.pf.as_ref().unwrap());
            let pc = card.pf.as_ref().unwrap();
            card.ctx.bind()?;
            fe_cuda::memcpy_htod(pc.pos.ptr(), &pf.pos_h[..n])?;
            fe_cuda::memcpy_htod(pc.cs.ptr(), &pf.cs_h[..n * 64])?;
            if ci == 0 {
                fe_cuda::memcpy_htod(pc.x.ptr(), &self.stage.as_slice()[..n * hid * 2])?;
            }
        }
        st.t_cpu += t0.elapsed().as_secs_f64();
        if let Some(l) = (0..self.nl).find(|&l| !self.cfg.dense[l]) {
            self.pf_stream(l, &mut st)?;
        }
        for ci in 0..nc {
            if ci > 0 {
                let t0 = Instant::now();
                let (dst, src) = (self.cards[ci].pf.as_ref().unwrap().x.ptr(), self.cards[ci - 1].pf.as_ref().unwrap().x.ptr());
                self.pf_xfer(ci, dst, ci - 1, src, n * hid * 2)?;
                st.t_handoff += t0.elapsed().as_secs_f64();
                st.handoff_bytes += (n * hid * 2) as u64;
            }
            let range = self.cards[ci].range.clone();
            for l in range.clone() {
                if self.cancel.as_ref().is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                    bail!("cancelled");
                }
                let li = l - range.start;
                let moe = !self.cfg.dense[l];
                if moe {
                    self.pf_stream(l, &mut st)?;
                }
                let wrows = self.pf.as_ref().unwrap().wrows;
                let reorder = moe && n > wrows && n <= self.pf.as_ref().unwrap().reorder_rows;
                if reorder {
                    // every window's attention, router and shared expert first, their outputs kept per row ...
                    let ld = fe_glmt::act_ld(hid);
                    let mut w0 = 0;
                    while w0 < n {
                        let rows = wrows.min(n - w0);
                        self.pf_window(ci, li, w0, rows, pos0, &mut st)?;
                        let card = &self.cards[ci];
                        let pc = card.pf.as_ref().unwrap();
                        card.ctx.bind()?;
                        if self.pf.as_ref().unwrap().shared_side {
                            card.s.wait(&pc.evs)?;
                        }
                        card.s.memcpy_dtod(pc.rx1.ptr().add::<u16>(w0 * hid), pc.w.x1.ptr(), rows * hid * 2)?;
                        card.s.memcpy_dtod(pc.rys.ptr().add::<u16>(w0 * hid), pc.w.ys.ptr(), rows * hid * 2)?;
                        card.s.memcpy_dtod(pc.rxa.ptr().add::<u8>(w0 * ld), pc.xa.ptr(), rows * ld)?;
                        card.s.memcpy_dtod(pc.rwts.ptr().add::<f32>(w0 * 8), pc.w.wts.ptr(), rows * 8 * 4)?;
                        card.s.sync()?;
                        w0 += rows;
                    }
                    // ... then the experts window by window from those (the upload of the layer ran beside all of the above)
                    let mut w0 = 0;
                    while w0 < n {
                        let rows = wrows.min(n - w0);
                        let pc = self.cards[ci].pf.as_ref().unwrap();
                        let o = (pc.rxa.ptr().add::<u8>(w0 * ld), pc.rx1.ptr().add::<u16>(w0 * hid), pc.rys.ptr().add::<u16>(w0 * hid), pc.rwts.ptr().add::<f32>(w0 * 8));
                        if w0 + rows >= n && self.pf.as_ref().unwrap().halves {
                            let nx = (l + 1..self.nl).find(|&x| !self.cfg.dense[x]).or((self.mtp_live()).then_some(self.cfg.nl));
                            self.pf.as_mut().unwrap().pf_next = nx;
                        }
                        self.pf.as_mut().unwrap().src_over = Some(o);
                        let r = self.pf_experts(ci, l, w0, rows, &mut st);
                        let pf = self.pf.as_mut().unwrap();
                        pf.src_over = None;
                        pf.pf_next = None;
                        r?;
                        w0 += rows;
                    }
                }
                let mut w0 = if reorder { n } else { 0 };
                while w0 < n {
                    let rows = wrows.min(n - w0);
                    self.pf_window(ci, li, w0, rows, pos0, &mut st)?;
                    if moe {
                        if w0 + rows >= n && self.pf.as_ref().unwrap().halves {
                            // GLM_PF_HALVES: the next layer's uploads go out during this last window's experts
                            let nx = (l + 1..self.nl).find(|&x| !self.cfg.dense[x]).or((self.mtp_live()).then_some(self.cfg.nl));
                            self.pf.as_mut().unwrap().pf_next = nx;
                        }
                        self.pf_experts(ci, l, w0, rows, &mut st)?;
                        self.pf.as_mut().unwrap().pf_next = None;
                    }
                    w0 += rows;
                }
                if moe {
                    if let Some(nx) = (l + 1..self.nl).find(|&x| !self.cfg.dense[x]).or((self.mtp_live()).then_some(self.cfg.nl)) {
                        self.pf_stream(nx, &mut st)?;
                    }
                }
                if let Some(d) = dump.as_mut() {
                    let t0 = Instant::now();
                    let (card, pf) = (&self.cards[ci], self.pf.as_ref().unwrap());
                    let pc = card.pf.as_ref().unwrap();
                    card.ctx.bind()?;
                    let sg = unsafe { std::slice::from_raw_parts_mut(self.stage.as_mut_ptr() as *mut u16, n * hid) };
                    fe_cuda::memcpy_dtoh(sg, pc.x.ptr())?;
                    let mut lists: Vec<i32> = Vec::new();
                    let want = self.topk_layers.contains(&l) && self.cfg.full[l] && pos0 + n > TOPK;
                    if want {
                        lists.resize(n * TOPK, 0);
                        fe_cuda::memcpy_dtoh(&mut lists, pc.list.ptr())?;
                    }
                    let e: &[i32] = &[];
                    let o = PfOut { layer: l, rows: n, hid: sg, ids: if moe { &pf.ids[..n * 8] } else { e }, wts: if moe { &pf.wts[..n * 8] } else { &[] },
                        mrg: if moe { &pf.mrg[..n] } else { &[] }, lists: if want { Some(&lists) } else { None } };
                    d(&o)?;
                    st.t_dump += t0.elapsed().as_secs_f64();
                }
            }
        }
        if self.mtp_live() {
            self.mtp_prompt(toks, pos0, &mut st)?;
        }
        st.t_total = t_all.elapsed().as_secs_f64();
        Ok(st)
    }

    /// One window of a layer on its card: attention, then the dense FFN, or router + activation records + shared expert.
    fn pf_window(&mut self, ci: usize, li: usize, w0: usize, rows: usize, pos0: usize, st: &mut PfStats) -> Result<()> {
        let kv = self.kv0();
        let hid = self.cfg.hid;
        let pc = self.cards[ci].pf.as_ref().unwrap();
        let rs = RowSet { x: pc.x.ptr().add::<u16>(w0 * hid), pos: pc.pos.ptr().add::<i32>(w0), cs: pc.cs.ptr().add::<f32>(w0 * 64),
            list: pc.list.ptr().add::<i32>(w0 * TOPK), rows, pos0: pos0 + w0, bound: 0, bound_s: 0, r0: 0, kv };
        self.pf_window_rs(ci, li, w0, &rs, st)
    }

    /// One window of a layer (`li`, or the MTP layer: [`crate::engine::MTP_LI`]) on its card over the rows `rs`; `w0`: the
    /// window's first row in the host pick lists.
    pub(crate) fn pf_window_rs(&mut self, ci: usize, li: usize, w0: usize, rs: &RowSet, st: &mut PfStats) -> Result<()> {
        let rows = rs.rows;
        let Engine { cards, pf, cfg, tp, p2p, .. } = self;
        let pf = pf.as_mut().unwrap();
        let card = &cards[ci];
        let pc = card.pf.as_ref().unwrap();
        let (k, s, w, lw) = (&card.k, &card.s, &pc.w, lay(card, li));
        card.ctx.bind()?;
        let kcp = std::env::var("GLM_PF_KCP").is_ok_and(|v| v == "1");
        // the helpers' flags of this layer start at zero (every stream is idle here)
        tp.reset();
        let x = rs.x;
        let rs = *rs;
        unsafe {
            let t0 = Instant::now();
            enq_a1(cfg, k, s, w, lw, &rs, None)?;
            s.sync()?;
            let t1 = Instant::now();
            enq_a2(cfg, k, s, w, lw, &rs, None)?;
            s.sync()?;
            let t2 = Instant::now();
            // o_proj: the other cards' rows on their streams (behind the go flag), then this card's part
            for j in 0..cards.len() {
                if j != ci && tp.osplit[lw.l].iter().any(|x| x.0 == j) {
                    cards[j].ctx.bind()?;
                    enq_o_help(cfg, cards, tp, p2p, ci, li, j, rows, Wsel::Pf, Gp::default(), kcp)?;
                }
            }
            card.ctx.bind()?;
            enq_a3(cfg, cards, tp, p2p, ci, li, &rs, Wsel::Pf, Gp::default(), kcp)?;
            match &lw.mlp {
                Mlp::Dense { gate, up, down } => enq_dense(cfg, k, s, w, gate, up, down, rows, x)?,
                Mlp::Moe { rgate, bias, sgu, sg, su, sd, .. } => {
                    enq_router(cfg, k, &card.glmt, s, w, rgate.ptr(), bias.ptr(), rows, pc.xa.ptr())?;
                    s.memcpy_dtoh(&mut pf.ids[w0 * 8..(w0 + rows) * 8], w.ids.ptr())?;
                    s.memcpy_dtoh(&mut pf.wts[w0 * 8..(w0 + rows) * 8], w.wts.ptr())?;
                    s.memcpy_dtoh(&mut pf.mrg[w0..w0 + rows], w.mrg.ptr())?;
                    if pf.shared_side {
                        s.record(&pc.evr)?;
                        card.s2.wait(&pc.evr)?;
                        enq_shared(cfg, k, &card.s2, w, sgu, sg, su, sd, rows)?;
                        card.s2.record(&pc.evs)?;
                    } else {
                        enq_shared(cfg, k, s, w, sgu, sg, su, sd, rows)?;
                    }
                }
            }
            s.sync()?;
            st.t_dense += (t1 - t0).as_secs_f64() + t2.elapsed().as_secs_f64();
            st.t_attn += (t2 - t1).as_secs_f64();
        }
        Ok(())
    }

    /// Waits until the streamed experts of the layer are on the cards.
    fn pf_arrived(&mut self, st: &mut PfStats) -> Result<()> {
        let nc = self.cards.len();
        let t0 = Instant::now();
        if let Some(sg) = self.pf.as_ref().unwrap().stager.as_ref() {
            sg.wait()?;
        }
        for c in 0..nc {
            if self.pf.as_ref().unwrap().up[c] {
                let card = &self.cards[c];
                let pc = card.pf.as_ref().unwrap();
                card.ctx.bind()?;
                pc.su2.sync()?;
                pc.su.sync()?;
                st.t_stream_busy += pc.ev1.elapsed_since(&pc.ev0)? as f64 / 1e3;
                self.pf.as_mut().unwrap().up[c] = false;
            }
        }
        st.t_stream_wait += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// The routed experts of one window of MoE layer `l` (card `ci` is the layer's): activation records to the other
    /// cards, every card's experts in sub-windows that fit the pair buffers, results back, weighted sums.
    fn pf_experts(&mut self, ci: usize, l: usize, w0: usize, rows: usize, st: &mut PfStats) -> Result<()> {
        let x = self.cards[ci].pf.as_ref().unwrap().x.ptr().add::<u16>(w0 * self.cfg.hid);
        self.pf_experts_x(ci, l, w0, rows, x, st)
    }

    /// The same with the window's row states at `xw` (the weighted sums land there).
    /// GLM_PF_ASYNC_Y: the other cards' results of a sub-window to the layer's card without a host wait a copy. Every other card
    /// with pairs marks the end of its experts on its own stream; the layer card's copy stream waits for that mark and pulls the rows
    /// with a peer copy, or, for a card without a peer link, waits for that card's copy of them into the pinned stage (on its stream,
    /// behind its experts) and takes them from there. The layer card's stream waits for the copy stream before the sums. Same bytes in
    /// the same places as the copies one by one, so the same bits.
    fn pf_results_async(&mut self, ci: usize, sub: &cpupf::Sub, st: &mut PfStats) -> Result<()> {
        let nc = self.cards.len();
        let hid = self.cfg.hid;
        let pcap = self.pf.as_ref().unwrap().pcap;
        if self.pf.as_ref().unwrap().ystage.is_none() && (0..nc).any(|c| c != ci && !self.p2p[c][ci]) {
            self.cards[0].ctx.bind()?;
            let b = HostBuffer::<f32>::alloc(nc * pcap * hid)?;
            eprintln!("glm: result stage of the prompt path (GLM_PF_ASYNC_Y): {} MiB pinned", (b.len() * 4) >> 20);
            self.pf.as_mut().unwrap().ystage = Some(b);
        }
        let Engine { cards, pf, p2p, .. } = self;
        let pf = pf.as_mut().unwrap();
        for c in 0..nc {
            if c == ci || sub.npairs[c] == 0 {
                continue;
            }
            let card = &cards[c];
            let pc = card.pf.as_ref().unwrap();
            card.ctx.bind()?;
            if p2p[c][ci] {
                card.s.record(&pc.evy)?;
            } else {
                let ys = pf.ystage.as_mut().unwrap();
                let reg = &mut ys.as_mut_slice()[c * pcap * hid..c * pcap * hid + sub.npairs[c] * hid];
                unsafe { card.s.memcpy_dtoh(reg, pc.y.ptr())? };
                card.s.record(&pc.evh)?;
            }
        }
        let home = &cards[ci];
        let hc = home.pf.as_ref().unwrap();
        home.ctx.bind()?;
        for c in 0..nc {
            if c == ci || sub.npairs[c] == 0 {
                continue;
            }
            let pc = cards[c].pf.as_ref().unwrap();
            let dst = hc.yrecv.ptr().add::<f32>(sub.recv_off[c] * hid);
            let bytes = sub.npairs[c] * hid * 4;
            if p2p[c][ci] {
                hc.sy.wait(&pc.evy)?;
                home.ctx.copy_peer(dst, &cards[c].ctx, pc.y.ptr(), bytes, &hc.sy)?;
            } else {
                hc.sy.wait(&pc.evh)?;
                let ys = pf.ystage.as_ref().unwrap();
                unsafe { hc.sy.memcpy_htod(dst, &ys.as_slice()[c * pcap * hid..c * pcap * hid + sub.npairs[c] * hid])? };
            }
            st.xfer_bytes += bytes as u64;
        }
        hc.sy.record(&hc.evc)?;
        home.s.wait(&hc.evc)?;
        Ok(())
    }

    /// Shares of the uploaded experts per card from the next pass on (GLM_PF_DEAL at run time; a share beyond a card's slot set
    /// leaves the excess on the CPU, see `pf_plan`). The sum order of a row's picks does not depend on where they ran.
    pub fn set_deal(&mut self, w: &[f64]) -> Result<String> {
        let nc = self.cards.len();
        let pf = self.pf.as_mut().context("no prompt path")?;
        if w.len() != nc || w.iter().any(|x| *x < 0.0) || w.iter().sum::<f64>() <= 0.0 {
            bail!("deal shares {w:?}: need {nc} non-negative shares");
        }
        pf.deal_w = w.to_vec();
        Ok(format!("expert shares of upload passes {:?}", pf.deal_w))
    }

    /// GLM_PF_HALVES at run time (only when it was on at the start: the pinned tables and the copy threads are made then).
    /// Returns the setting in force. A change empties the slot bookkeeping (the next pass uploads again).
    pub fn set_halves(&mut self, on: bool) -> bool {
        match self.pf.as_mut() {
            Some(p) if !p.tabh.is_empty() => {
                if p.halves != on {
                    p.halves = on;
                    p.streamed.fill(None);
                    for x in p.plan.iter_mut() {
                        *x = None;
                    }
                }
                on
            }
            _ => false,
        }
    }

    /// GLM_PF_REORDER_ROWS at run time, up to the rows its buffers were made for at the start (0: off). Returns the setting.
    pub fn set_reorder(&mut self, rows: usize) -> usize {
        match self.pf.as_mut() {
            Some(p) => {
                p.reorder_rows = rows.min(p.reorder_cap);
                p.reorder_rows
            }
            None => 0,
        }
    }

    /// GLM_PF_SHARED_SIDE at run time.
    pub fn set_shared_side(&mut self, on: bool) -> bool {
        match self.pf.as_mut() {
            Some(p) => {
                p.shared_side = on;
                on
            }
            None => false,
        }
    }

    /// GLM_PF_ASYNC_Y at run time.
    pub fn set_async_y(&mut self, on: bool) -> bool {
        match self.pf.as_mut() {
            Some(p) => {
                p.async_y = on;
                on
            }
            None => false,
        }
    }

    pub(crate) fn pf_experts_x(&mut self, ci: usize, l: usize, w0: usize, rows: usize, xw: DevPtr, st: &mut PfStats) -> Result<()> {
        let nc = self.cards.len();
        let hid = self.cfg.hid;
        // the layer's uploaded experts must have arrived
        self.pf_arrived(st)?;
        // a second slot set: the next layer's upload starts now, beside this layer's experts
        if self.pf.as_ref().unwrap().streamed.len() > 1 {
            if let Some(nx) = (l + 1..self.nl).find(|&x| !self.cfg.dense[x]).or((self.mtp_live() && l < self.cfg.nl).then_some(self.cfg.nl)) {
                self.pf_stream(nx, st)?;
            }
        }
        let card_of: Vec<u8> = {
            let pf = self.pf.as_ref().unwrap();
            match pf.plan.get(l).and_then(|p| p.as_ref()) {
                Some(p) => p.card_of.clone(),
                None => pf.card_of[l].clone(),
            }
        };
        let runs_on = |c: usize| card_of.iter().any(|&x| x as usize == c);
        let cpu_any = card_of.iter().any(|&x| x == CPU);
        let t0 = Instant::now();
        let ld = fe_glmt::act_ld(hid);
        let over = self.pf.as_ref().unwrap().src_over;
        let xa_home = over.map_or(self.cards[ci].pf.as_ref().unwrap().xa.ptr(), |o| o.0);
        for c in 0..nc {
            if c != ci && runs_on(c) {
                let dst = self.cards[c].pf.as_ref().unwrap().xa.ptr();
                self.pf_xfer(c, dst, ci, xa_home, rows * ld)?;
                st.xfer_bytes += (rows * ld) as u64;
            }
        }
        if cpu_any {
            // the window's activation records to pinned host memory, for the CPU's experts
            self.pf_cpu_ready()?;
            let Engine { cards, pf, .. } = self;
            let cpu = pf.as_mut().unwrap().cpu.as_mut().unwrap();
            let card = &cards[ci];
            card.ctx.bind()?;
            unsafe { card.s.memcpy_dtoh(&mut cpu.xa.as_mut_slice()[..rows * ld], xa_home)? };
            card.s.sync()?;
            st.xa_bytes += (rows * ld) as u64;
        }
        st.t_xfer += t0.elapsed().as_secs_f64();
        let (pcap, rcap, ycap) = {
            let pf = self.pf.as_ref().unwrap();
            (pf.pcap, pf.rcap, if cpu_any { pf.ycap } else { 0 })
        };
        let slot_l = self.pf.as_ref().unwrap().slot_ix[l];
        // GLM_PF_HALVES: which uploaded experts are their card's first half, and the layer's table
        let (halves_l, h1, tab_l) = {
            let pf = self.pf.as_ref().unwrap();
            match pf.plan.get(l).and_then(|p| p.as_ref()).filter(|p| pf.halves && p.split.len() == nc) {
                Some(p) => {
                    let mut h1 = vec![false; self.cfg.n_exp];
                    let (a0, ex) = (pf.exp_of[l].0, &pf.exp_of[l].1);
                    for c in 0..nc {
                        for &si in &p.up[c][..p.split[c].min(p.up[c].len())] {
                            h1[ex[si - a0] as usize] = true;
                        }
                    }
                    (true, h1, pf.tab_ix[l])
                }
                None => (false, Vec::new(), slot_l),
            }
        };
        let ids: Vec<i32> = self.pf.as_ref().unwrap().ids[w0 * 8..(w0 + rows) * 8].to_vec();
        if let Some(p) = self.picks.as_mut() {
            p.add(l, &ids);
            p.prompt_rows += rows as u64 * (l == self.first_moe) as u64;
        }
        let ne = self.cfg.n_exp;
        let store_ix: Vec<i32> = self.ram_ix.get(l).cloned().unwrap_or_else(|| vec![-1; ne]);
        let cpu_wait = cpupf::env_or("GLM_PF_CPU_WAIT", 1) as u32;
        let pf_cpu_stage = cpupf::env_or("GLM_PF_CPU_STAGE", 0) != 0;   // integration: off until the window's A / B (GLM_PF_CPU_STAGE=1)
        let mut r = 0;
        while r < rows {
            let t0 = Instant::now();
            // as many rows as the pair buffers take
            let r2 = cpupf::take_rows(&ids, r, rows, &card_of, nc, ci, Caps { pcap, rcap, ycap }).with_context(|| format!("layer {l}"))?;
            let bases = {
                let hc = self.cards[ci].pf.as_ref().unwrap();
                let y_cpu = self.pf.as_ref().unwrap().cpu.as_ref().map_or(0, |c| c.y.dev().0);
                Bases { y_home: hc.y.ptr().0, y_recv: hc.yrecv.ptr().0, y_cpu, row_bytes: (hid * 4) as u64 }
            };
            let mut sub = cpupf::build_h(&ids, r, r2, &card_of, &store_ix, nc, ci, bases, halves_l.then_some(h1.as_slice())).with_context(|| format!("layer {l}"))?;
            // GLM_PF_CPU_STAGE (=1; off by default in the integration branch): with no pairs from other cards (path A), the CPU's result rows go to the
            // layer's card by async copies while the later experts still run (watch callback), and fin reads them in
            // the card's memory (yrecv, unused then) instead of across the link from pinned host memory. Same values.
            let ncpu = sub.cpu_rows.len();
            let stage_up = pf_cpu_stage && ncpu > 0 && sub.recv_pairs == 0 && ncpu <= rcap
                && sub.cpu_jobs.first().is_some_and(|j| j.p0 == 0) && sub.cpu_jobs.windows(2).all(|w| w[0].p0 + w[0].n == w[1].p0);
            if stage_up {
                let (h0, h1) = (bases.y_cpu, bases.y_cpu + ncpu as u64 * bases.row_bytes);
                let dev = self.cards[ci].pf.as_ref().unwrap().yrecv.ptr().0;
                for x in sub.src.iter_mut() {
                    if *x >= h0 && *x < h1 {
                        *x = *x - h0 + dev;
                    }
                }
            }
            for c in 0..nc {
                if !sub.arow[c].is_empty() {
                    let card = &self.cards[c];
                    let pc = card.pf.as_ref().unwrap();
                    if sub.jobs[c].len() > pc.jobs.len() {
                        bail!("layer {l}: {} expert jobs in a sub-window", sub.jobs[c].len());
                    }
                    card.ctx.bind()?;
                    fe_cuda::memcpy_htod(pc.jobs.ptr(), &sub.jobs[c])?;
                    fe_cuda::memcpy_htod(pc.arow.ptr(), &sub.arow[c])?;
                }
                st.jobs += sub.jobs[c].len() as u64;
            }
            st.pairs_home += sub.npairs[ci] as u64;
            st.pairs_peer += sub.recv_pairs as u64;
            // where the layer's card finds every pair's result row
            {
                let hc = self.cards[ci].pf.as_ref().unwrap();
                self.cards[ci].ctx.bind()?;
                fe_cuda::memcpy_htod(hc.src.ptr(), &sub.src)?;
            }
            st.t_cpu += t0.elapsed().as_secs_f64();
            // every card's experts, and the CPU's meanwhile
            let t0 = Instant::now();
            if halves_l {
                // first halves, then (in the layer's last sub-window) the next layer's first halves into region A as each card is done
                // with it, then second halves and the next layer's second halves into region B
                let pre = if r2 == rows { self.pf.as_mut().unwrap().pf_next.take() } else { None };
                for half in 0..2 {
                    for c in 0..nc {
                        let card = &self.cards[c];
                        let pc = card.pf.as_ref().unwrap();
                        card.ctx.bind()?;
                        let (j0, j1, p0, p1) = if half == 0 { (0, sub.h1_jobs[c], 0, sub.h1_pairs[c]) } else { (sub.h1_jobs[c], sub.jobs[c].len(), sub.h1_pairs[c], sub.npairs[c]) };
                        if j1 > j0 {
                            unsafe {
                                card.glmt.grouped_range(&card.s, pc.tab.ptr().add::<GTab>(tab_l * ne), pc.jobs.ptr().add::<GJob>(j0), (j1 - j0) as u32, pc.arow.ptr(),
                                    p0 as u32, p1 as u32, if c == ci { xa_home } else { pc.xa.ptr() }, pc.hf.ptr(), pc.ha.ptr(), pc.y.ptr())?;
                            }
                        }
                        if pre.is_some() {
                            card.s.record(if half == 0 { &pc.eva } else { &pc.evb })?;
                        }
                    }
                    if let Some(nx) = pre {
                        self.pf_stream_h(nx, half + 1, true, st)?;
                    }
                }
            } else {
                for c in 0..nc {
                    if sub.npairs[c] > 0 {
                        let card = &self.cards[c];
                        let pc = card.pf.as_ref().unwrap();
                        card.ctx.bind()?;
                        unsafe {
                            card.glmt.grouped(&card.s, pc.tab.ptr().add::<GTab>(slot_l * ne), pc.jobs.ptr(), sub.jobs[c].len() as u32, pc.arow.ptr(), sub.npairs[c] as u32,
                                if c == ci { xa_home } else { pc.xa.ptr() }, pc.hf.ptr(), pc.ha.ptr(), pc.y.ptr())?;
                        }
                    }
                }
            }
            // the other cards' results start on their way as each card finishes (before the CPU's experts, which run meanwhile)
            let async_y = self.pf.as_ref().unwrap().async_y && (0..nc).any(|c| c != ci && sub.npairs[c] > 0);
            if async_y {
                self.pf_results_async(ci, &sub, st)?;
            }
            if !sub.cpu_jobs.is_empty() {
                let tc = Instant::now();
                let Engine { exec, pf, cards, .. } = self;
                let cpu = pf.as_mut().unwrap().cpu.as_mut().unwrap();
                let (pool, store) = exec.as_mut().context("RAM experts on the CPU without a RAM store")?.pool_store();
                // the engine thread waits without taking its core from a pool thread (it may be that thread's sibling)
                let w0m = pool.wait_mode();
                pool.set_wait(cpu_wait);
                let res = if stage_up {
                    let card = &cards[ci];
                    card.ctx.bind()?;
                    let dev = card.pf.as_ref().unwrap().yrecv.ptr();
                    let yh = cpu.y.as_mut_ptr();
                    let jobs = &sub.cpu_jobs;
                    let (mut sent_j, mut sent_p) = (0usize, 0usize);
                    let mut err: Option<anyhow::Error> = None;
                    let mut watch = |k: usize| {
                        if k > sent_j && err.is_none() {
                            let p_hi = (jobs[k - 1].p0 + jobs[k - 1].n) as usize;
                            if p_hi > sent_p {
                                let src = unsafe { std::slice::from_raw_parts(yh.add(sent_p * hid) as *const f32, (p_hi - sent_p) * hid) };
                                if let Err(e) = unsafe { card.s.memcpy_htod(dev.add::<f32>(sent_p * hid), src) } {
                                    err = Some(anyhow::anyhow!("staging copy of CPU rows: {e:?}"));
                                }
                                st.cpu_stage_bytes += ((p_hi - sent_p) * hid * 4) as u64;
                                sent_p = p_hi;
                            }
                            sent_j = k;
                        }
                    };
                    let r = unsafe { cpu.pexec.run_rec_watch(pool, store, cpu.xa.as_ptr(), ld, rows, &sub.cpu_jobs, &sub.cpu_rows, cpu.y.as_mut_ptr(), cpu.y.len(), &mut watch) };
                    match err {
                        Some(e) => Err(e),
                        None => r,
                    }
                } else {
                    unsafe { cpu.pexec.run_rec(pool, store, cpu.xa.as_ptr(), ld, rows, &sub.cpu_jobs, &sub.cpu_rows, cpu.y.as_mut_ptr(), cpu.y.len()) }
                };
                pool.set_wait(w0m);
                res.with_context(|| format!("layer {l}: CPU experts"))?;
                st.t_cpux += tc.elapsed().as_secs_f64();
                st.pairs_cpu += sub.cpu_rows.len() as u64;
                st.jobs_cpu += sub.cpu_jobs.len() as u64;
            }
            for c in 0..nc {
                if sub.npairs[c] > 0 {
                    self.cards[c].ctx.bind()?;
                    self.cards[c].s.sync()?;
                }
            }
            st.t_routed += t0.elapsed().as_secs_f64();
            // results of the other cards back to the layer's card
            let t0 = Instant::now();
            if async_y {
                // already on their way: the layer's card waits for them in stream order (the sums below), the host only for the copies' end
                let pc = self.cards[ci].pf.as_ref().unwrap();
                self.cards[ci].ctx.bind()?;
                pc.sy.sync()?;
            } else {
                for c in 0..nc {
                    if c != ci && sub.npairs[c] > 0 {
                        let dst = self.cards[ci].pf.as_ref().unwrap().yrecv.ptr().add::<f32>(sub.recv_off[c] * hid);
                        let src = self.cards[c].pf.as_ref().unwrap().y.ptr();
                        self.pf_xfer(ci, dst, c, src, sub.npairs[c] * hid * 4)?;
                        st.xfer_bytes += (sub.npairs[c] * hid * 4) as u64;
                    }
                }
            }
            st.t_xfer += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            {
                let card = &self.cards[ci];
                let pc = card.pf.as_ref().unwrap();
                card.ctx.bind()?;
                let nr = (r2 - r) as u32;
                if self.pf.as_ref().unwrap().shared_side {
                    // the shared expert's rows (ys) from the side stream
                    card.s.wait(&pc.evs)?;
                }
                unsafe {
                    card.s.launch(&card.k.moe_fin_p, ((hid as u32).div_ceil(256), nr), 256u32, 0, (xw.add::<u16>(r * hid),
                        over.map_or(pc.w.x1.ptr(), |o| o.1).add::<u16>(r * hid), over.map_or(pc.w.ys.ptr(), |o| o.2).add::<u16>(r * hid), pc.src.ptr(),
                        over.map_or(pc.w.wts.ptr(), |o| o.3).add::<f32>(r * 8),
                        hid as u32))?;
                }
                card.s.sync()?;
            }
            st.t_fin += t0.elapsed().as_secs_f64();
            st.sub_windows += 1;
            r = r2;
        }
        Ok(())
    }

    /// Upload rates of the streamed experts (M3): the first MoE layers' RAM experts to the cards' slots, as the prompt
    /// path sends them (every card its share, one copy per store thread), one card alone and all at once, with 1 to 32
    /// upload streams a card (the copies of different NUMA nodes then run side by side). `reps` runs each, the best
    /// and the mean are reported. A card's time is the longest of its streams (event marks), summed over the layers.
    pub fn upload_bench(&mut self, reps: usize) -> Result<String> {
        let Engine { cards, pf, exec, cfg, nl, .. } = self;
        let pf = pf.as_ref().context("the engine was opened without the prompt path")?;
        let store = exec.as_ref().context("no RAM experts")?.store();
        let layers: Vec<usize> = (0..*nl).filter(|&l| !cfg.dense[l] && pf.deal[l].iter().any(|d| d.1 > d.0)).take(6).collect();
        let nc = cards.len();
        const KMAX: usize = 32;
        let mut xs: Vec<Vec<(Stream, Event, Event)>> = Vec::new();
        for card in cards.iter() {
            card.ctx.bind()?;
            let mut v = Vec::new();
            for _ in 0..KMAX {
                v.push((Stream::new()?, Event::new()?, Event::new()?));
            }
            xs.push(v);
        }
        let tpn = store.topo.tpn();
        // (wall seconds, per card: bytes and seconds)
        let mut run = |sel: &[usize], k: usize, by_socket: bool, only: Option<usize>| -> Result<(f64, Vec<(u64, f64)>)> {
            let mut per = vec![(0u64, 0f64); nc];
            let t0 = Instant::now();
            for &l in &layers {
                for &c in sel {
                    let (a, b) = pf.deal[l][c];
                    if b <= a {
                        continue;
                    }
                    cards[c].ctx.bind()?;
                    let base = cards[c].pf.as_ref().unwrap().slots.ptr().0;
                    for x in &xs[c][..k] {
                        x.0.record(&x.1)?;
                    }
                    for (t, &(src, len, off)) in regions(store, a, b)?.iter().enumerate() {
                        let node = t / tpn;
                        if only.is_some_and(|h| node * 2 / store.topo.nodes() != h) {
                            continue;
                        }
                        let si = if k == KMAX { t % k } else if by_socket { (node * k / store.topo.nodes()) % k } else { node % k };
                        unsafe { xs[c][si].0.memcpy_htod(DevPtr(base + off as u64), std::slice::from_raw_parts(src as *const u8, len))? };
                        per[c].0 += len as u64;
                    }
                    for x in &xs[c][..k] {
                        x.0.record(&x.2)?;
                    }
                }
                for &c in sel {
                    cards[c].ctx.bind()?;
                    let mut m = 0f64;
                    for x in &xs[c][..k] {
                        x.0.sync()?;
                        m = m.max(x.2.elapsed_since(&x.1)? as f64 / 1e3);
                    }
                    per[c].1 += m;
                }
            }
            Ok((t0.elapsed().as_secs_f64(), per))
        };
        let mut rep = format!("upload bench: layers {layers:?}, {} store threads on {} NUMA nodes, cards {:?}\n", store.topo.threads(), store.topo.nodes(),
            cards.iter().map(|c| c.ctx.ordinal()).collect::<Vec<_>>());
        let all: Vec<usize> = (0..nc).collect();
        let mut sels: Vec<Vec<usize>> = (0..nc).map(|c| vec![c]).collect();
        if nc > 1 {
            sels.push(all.clone());
        }
        for sel in &sels {
            for (k, sock, only) in [(1usize, false, None), (2, true, None), (2, false, None), (4, false, None), (8, false, None), (32, false, None), (8, false, Some(0)), (8, false, Some(1))] {
                let mut best: Option<(f64, Vec<(u64, f64)>)> = None;
                let mut mean = 0.0;
                for _ in 0..reps.max(1) {
                    let r = run(sel, k, sock, only)?;
                    mean += r.0 / reps.max(1) as f64;
                    if best.as_ref().is_none_or(|b| r.0 < b.0) {
                        best = Some(r);
                    }
                }
                let (wall, per) = best.unwrap();
                let bytes: u64 = per.iter().map(|p| p.0).sum();
                let cardsr: Vec<String> = sel.iter().map(|&c| format!("card {} {:.1} GB/s", cards[c].ctx.ordinal(), per[c].0 as f64 / 1e9 / per[c].1.max(1e-9))).collect();
                rep += &format!("cards {:?}, {k} stream(s) a card{}: {:.2} GB in {:.3} s = {:.1} GB/s (mean of {} runs {:.3} s); {}\n",
                    sel.iter().map(|&c| cards[c].ctx.ordinal()).collect::<Vec<_>>(), match (only, sock, k) { (Some(h), _, _) => format!(" (by NUMA node), memory of socket {h} only"), (_, true, _) => " (one a socket)".to_string(), (_, _, 1) => String::new(), _ => " (by NUMA node)".to_string() },
                    bytes as f64 / 1e9, wall, bytes as f64 / 1e9 / wall, reps.max(1), mean, cardsr.join(", "));
            }
        }
        drop(run);
        // the way a prompt pass sends them (with the stage when it is on)
        let staged = self.pf.as_ref().unwrap().stager.as_ref().is_some_and(|s| s.on);
        let mut best = (f64::MAX, 0u64, 0u64);
        for _ in 0..reps.max(1) {
            let mut st = PfStats::default();
            let t0 = Instant::now();
            for &l in &layers {
                self.pf.as_mut().unwrap().streamed.fill(None);
                self.pf_stream(l, &mut st)?;
                self.pf_arrived(&mut st)?;
            }
            let t = t0.elapsed().as_secs_f64();
            if t < best.0 {
                best = (t, st.stream_bytes, st.staged_bytes);
            }
        }
        rep += &format!("as a prompt pass sends them (all cards, staging {}): {:.2} GB in {:.3} s = {:.1} GB/s ({:.2} GB staged)\n", if staged { "on" } else { "off" },
            best.1 as f64 / 1e9, best.0, best.1 as f64 / 1e9 / best.0, best.2 as f64 / 1e9);
        // the slots no longer hold the layers the pass thinks they hold
        self.pf.as_mut().unwrap().streamed.fill(None);
        Ok(rep)
    }

    /// Final norm and output head for the rows r0 .. r0 + n (n <= 8) of the last prompt pass: `logits` holds them.
    pub fn head_rows(&mut self, r0: usize, n: usize) -> Result<()> {
        let hid = self.cfg.hid;
        self.reset_flags();
        let nc = self.cards.len();
        let logits = self.logits.as_mut_ptr();
        let card = self.cards.last().unwrap();
        let pc = card.pf.as_ref().context("no prompt path")?;
        if n == 0 || n > RMAX || r0 + n > pc.x.len() / hid {
            bail!("head_rows({r0}, {n})");
        }
        // the other cards' vocabulary rows wait for the normed rows; none of them has o_proj rows here (an empty layer range)
        for j in 0..nc - 1 {
            if self.tp.head_rows(j) > 0 {
                self.cards[j].ctx.bind()?;
                let c = &self.cards[j];
                unsafe {
                    crate::engine::flag_wait(&c.k, &c.s, self.tp.kflag, self.tp.hgo(0), 1)?;
                    c.s.memcpy_htod(c.w.hn.ptr(), std::slice::from_raw_parts(self.tp.hn.dev().0 as *const f32, n * hid))?;
                    crate::engine::enq_head_rows(&self.cfg, c, &self.tp, j, Wsel::G(0), n, logits)?;
                }
            }
        }
        card.ctx.bind()?;
        unsafe { enq_head_lead(&self.cfg, card, &self.tp, nc - 1, Wsel::G(0), Gp::default(), pc.x.ptr().add::<u16>(r0 * hid), n, logits)? };
        card.s.sync()?;
        self.sync_head()?;
        Ok(())
    }

    /// Times the hand-over of `rows` row states (bf16 [rows][hid]) between neighbouring cards, as a peer copy (where
    /// the link has one) and through the pinned host stage: (from card, to card, peer seconds or NaN, host seconds).
    pub fn handoff_bench(&mut self, rows: usize, iters: usize) -> Result<Vec<(i32, i32, f64, f64)>> {
        let hid = self.cfg.hid;
        let bytes = rows * hid * 2;
        let mut out = Vec::new();
        for c in 0..self.cards.len().saturating_sub(1) {
            let (src, dst) = match (self.cards[c].pf.as_ref(), self.cards[c + 1].pf.as_ref()) {
                (Some(a), Some(b)) if rows * hid <= a.x.len() => (a.x.ptr(), b.x.ptr()),
                _ => (self.cards[c].w.x.ptr(), self.cards[c + 1].w.x.ptr()),
            };
            if bytes > self.stage.len() || (self.cards[c].pf.is_none() && rows > RMAX) {
                bail!("handoff_bench: {rows} rows do not fit");
            }
            let mut t = [f64::NAN; 2];
            for mode in 0..2 {
                let keep = self.p2p[c][c + 1];
                if mode == 0 && !keep {
                    continue;
                }
                self.p2p[c][c + 1] = mode == 0;
                self.pf_xfer(c + 1, dst, c, src, bytes)?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    self.pf_xfer(c + 1, dst, c, src, bytes)?;
                }
                t[mode] = t0.elapsed().as_secs_f64() / iters as f64;
                self.p2p[c][c + 1] = keep;
            }
            out.push((self.cards[c].ctx.ordinal(), self.cards[c + 1].ctx.ordinal(), t[0], t[1]));
        }
        Ok(out)
    }
}
