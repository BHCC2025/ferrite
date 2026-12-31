//! musev TP3: [`LocalComm`], the tensor-parallel transport between cards of one machine (tested: 3 x RTX PRO 4000 Blackwell),
//! all ranks in one process. Rank 0 is the server's thread; [`connect_local`] starts ranks 1.. as threads that load
//! their share and replay rank 0's calls (as muse-follow does over the fabric).
//!
//! Device collectives (P2P measured at 27 GB/s a direction between the x16 cards, twice the pinned-host
//! path): every rank copies its partial into its own send buffer (two of them, alternating), records `ready`, waits
//! for the other ranks' `ready`, then runs a k-muse tpx.rs kernel on its own stream that reads every rank's send
//! buffer in place over P2P and sums in rank order (the same bits on every rank), and records `done`. A rank reuses a
//! send buffer only after the other ranks' `done` of the call two back. Host generation counters make each event
//! wait see the recording of the right call (cuStreamWaitEvent takes the latest one). Host messages: in-process
//! queues from rank 0 to each follower.
use anyhow::{Context as _, Result, bail, ensure};
use fe_cuda::{Context, DevPtr, DeviceBuffer, Event, Function, Module, Stream};
use fe_muse::engine::tp::{Comm, Shape, Tp};
use fe_muse::engine::{D, Model, PF_MAX};
use std::cell::Cell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// bytes of one send buffer: a prompt piece's f32 partial (PF_MAX x D), or a rank's logits block (64 x 67,360 f32)
const SEND_BYTES: usize = {
    let a = PF_MAX * D * 4;
    let b = 64 * 67_360 * 4;
    if a > b { a } else { b }
};

/// u32 words of a rank's flag block (k-muse tpx.rs FL_WORDS)
const FL_WORDS: usize = 32;

/// default MUSE_TP_PUSH_MIN (bytes a rank)
const PUSH_MIN: usize = 0;

struct Ev(Event);
unsafe impl Sync for Ev {}

/// What a rank publishes to the others once at setup.
struct Pub {
    ord: i32,
    send: [u64; 2],
    /// push mode: the base of this rank's receive slots (world x SEND_BYTES) of each parity
    recv: [u64; 2],
    ready: [Arc<Ev>; 2],
    done: [Arc<Ev>; 2],
    /// this rank's flag block (k-muse tpx.rs FL_WORDS u32, MUSE_TP_SYNC=flags)
    fl: u64,
    /// last: fields drop in order, and the events must go before their context is released
    ctx: Arc<Context>,
}
unsafe impl Send for Pub {}
unsafe impl Sync for Pub {}

pub struct Shared {
    world: usize,
    pubs: Vec<OnceLock<Pub>>,
    ready_gen: Vec<AtomicU64>,
    done_gen: Vec<AtomicU64>,
    bar: AtomicU64,
    q: Vec<(Mutex<VecDeque<Vec<u8>>>, Condvar)>,
    closed: AtomicBool,
}

impl Shared {
    fn new(world: usize) -> Arc<Shared> {
        Arc::new(Shared {
            world,
            pubs: (0..world).map(|_| OnceLock::new()).collect(),
            ready_gen: (0..world).map(|_| AtomicU64::new(0)).collect(),
            done_gen: (0..world).map(|_| AtomicU64::new(0)).collect(),
            bar: AtomicU64::new(0),
            q: (0..world).map(|_| (Mutex::new(VecDeque::new()), Condvar::new())).collect(),
            closed: AtomicBool::new(false),
        })
    }
    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        for (m, c) in &self.q {
            let _g = m.lock().unwrap();
            c.notify_all();
        }
    }
}

pub struct LocalComm {
    rank: usize,
    world: usize,
    sh: Arc<Shared>,
    send: [DeviceBuffer<u8>; 2],
    recv: [DeviceBuffer<u8>; 2],
    /// collectives of more than this many bytes a rank push, the others pull
    push_min: usize,
    tabp: [DeviceBuffer<u64>; 2],
    /// push_early: the side stream of the early copies, the event the main stream records at the split and the one
    /// the side stream records after its copies; the open call (number, bytes already sent)
    cs: Stream,
    ev_split: Event,
    ev_pushed: Event,
    pending: Cell<Option<(u64, usize)>>,
    /// collectives split by push_early (printed by rank 0 at the end)
    early: Cell<u64>,
    tab: [DeviceBuffer<u64>; 2],
    ready: [Arc<Ev>; 2],
    done: [Arc<Ev>; 2],
    f_sum: Function,
    f_sumb: Function,
    f_gat: Function,
    /// MUSE_TP_SYNC=flags (off by default until the TP graph hang is found): the cross-card waits are device-side flag kernels (k-muse tpx.rs muse_tp_fl_*),
    /// with no host wait, so a decode pass can be captured as a CUDA graph; events (default): the event / host-generation path
    flags: bool,
    fl: DeviceBuffer<u32>,
    flp: DeviceBuffer<u64>,
    f_free: Function,
    f_ready: Function,
    f_done: Function,
    to_ns: u64,
    calls: Cell<u64>,
    bars: u64,
    timeout: Duration,
    /// last (fields drop in order: the buffers and events before the context)
    _ctx: Arc<Context>,
}

/// Spin (then yield) until `g` >= `want`; Err once the ranks are shut down or after `to`.
fn spin(sh: &Shared, g: &AtomicU64, want: u64, to: Duration) -> Result<()> {
    let t = Instant::now();
    let mut k = 0u32;
    while g.load(Ordering::Acquire) < want {
        if sh.closed.load(Ordering::Acquire) {
            bail!("tp local: ranks shut down");
        }
        k += 1;
        if k < 4096 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
            if k % 65536 == 0 && t.elapsed() > to {
                bail!("tp local: no peer after {:?} (generation {} < {want})", to, g.load(Ordering::Acquire));
            }
        }
    }
    Ok(())
}

impl LocalComm {
    /// This rank's transport, on the calling thread's current context `ctx`. Blocks until every rank has called it.
    fn new(rank: usize, sh: Arc<Shared>, ctx: Arc<Context>, ord: i32) -> Result<LocalComm> {
        let world = sh.world;
        let m = Module::load(fe_muse::K_MUSE_CUBIN)?;
        // pull: the ranks' kernels read each other's send buffers over P2P (fewer launches: the small decode sums).
        // push: every rank writes its partial into each rank's receive slot with the copy engine (P2P writes) and the
        // kernels read local memory only (prompt pieces; three-way P2P reads ran at about 1 GB/s on the test machine).
        // MUSE_TP_PUSH_MIN: bytes a rank above which a collective pushes (0: always; huge: never).
        let push_min: usize = std::env::var("MUSE_TP_PUSH_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(PUSH_MIN);
        let sb = push_min.min(SEND_BYTES).max(16);
        let rb = if push_min < SEND_BYTES { world * SEND_BYTES } else { 16 };
        let send = [DeviceBuffer::<u8>::zeroed(sb)?, DeviceBuffer::<u8>::zeroed(sb)?];
        let recv = [DeviceBuffer::<u8>::zeroed(rb)?, DeviceBuffer::<u8>::zeroed(rb)?];
        let ev = || -> Result<Arc<Ev>> { Ok(Arc::new(Ev(Event::new_no_timing()?))) };
        let (ready, done) = ([ev()?, ev()?], [ev()?, ev()?]);
        // MUSE_TP_SYNC=flags: muse's device-side sync (graph-capturable); default events until the TP graph hang is found
        let flags = std::env::var("MUSE_TP_SYNC").is_ok_and(|v| v == "flags");
        let fl = DeviceBuffer::<u32>::zeroed(FL_WORDS)?;
        let p = Pub { ctx: ctx.clone(), ord, send: [send[0].ptr().0, send[1].ptr().0],
            recv: [recv[0].ptr().0, recv[1].ptr().0], ready: ready.clone(), done: done.clone(), fl: fl.ptr().0 };
        if sh.pubs[rank].set(p).is_err() {
            bail!("tp local: rank {rank} twice");
        }
        let timeout = Duration::from_secs(std::env::var("MUSE_TP_TIMEOUT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(600));
        let mut c = LocalComm { rank, world, sh, _ctx: ctx, send, recv, push_min, tab: [DeviceBuffer::zeroed(world)?, DeviceBuffer::zeroed(world)?],
            tabp: [DeviceBuffer::zeroed(world)?, DeviceBuffer::zeroed(world)?],
            cs: Stream::new()?, ev_split: Event::new_no_timing()?, ev_pushed: Event::new_no_timing()?, pending: Cell::new(None), early: Cell::new(0),
            ready, done, f_sum: m.function("muse_tp_sum_f32")?, f_sumb: m.function("muse_tp_sum_bf16")?,
            f_gat: m.function("muse_tp_gather")?, flags, fl, flp: DeviceBuffer::zeroed(world)?,
            f_free: m.function("muse_tp_fl_free")?, f_ready: m.function("muse_tp_fl_ready")?,
            f_done: m.function("muse_tp_fl_done")?,
            // MUSE_TP_FLDBG (debug): the device waits give up after MUSE_TP_TIMEOUT_S and note the flag instead of trapping
            to_ns: timeout.as_nanos() as u64 | if std::env::var_os("MUSE_TP_FLDBG").is_some() { 1u64 << 63 } else { 0 },
            calls: Cell::new(0), bars: 0, timeout };
        c.barrier()?;
        for q in 0..world {
            if q != rank {
                let peer = c.sh.pubs[q].get().context("tp local: peer not published")?;
                if peer.ord == ord {
                    continue; // two ranks on one card (MUSE_TP_ORDINALS, a functional test)
                }
                c._ctx.enable_peer(&peer.ctx).with_context(|| format!("tp local: peer access rank {rank} -> {q}"))?;
            }
        }
        for par in 0..2 {
            let pull: Vec<u64> = (0..world).map(|q| c.sh.pubs[q].get().unwrap().send[par]).collect();
            fe_cuda::memcpy_htod(c.tab[par].ptr(), &pull)?;
            let push: Vec<u64> = (0..world).map(|q| c.recv[par].ptr().0 + (q * SEND_BYTES) as u64).collect();
            fe_cuda::memcpy_htod(c.tabp[par].ptr(), &push)?;
        }
        let fls: Vec<u64> = (0..world).map(|q| c.sh.pubs[q].get().unwrap().fl).collect();
        fe_cuda::memcpy_htod(c.flp.ptr(), &fls)?;
        if rank == 0 {
            eprintln!("tp local: cross-card sync {}", if c.flags { "flags (device-side, graph-capturable)" } else { "events" });
        }
        c.barrier()?;
        Ok(c)
    }

    /// One collective: `bytes` of `src` into this rank's send buffer, the cross-card waits, then `k(table)` on `s`.
    /// `full`: the bytes of a rank's part (the same on every rank: picks push or pull), `bytes`: what this rank sends
    /// (0 if it is masked out)
    fn exchange(&self, s: &Stream, src: DevPtr, full: usize, bytes: usize,
        k: impl FnOnce(DevPtr, DevPtr) -> Result<()>) -> Result<()> {
        ensure!(full <= SEND_BYTES && bytes <= full, "tp local: {bytes} bytes > send buffer {SEND_BYTES}");
        let push = full > self.push_min;
        let sh = &self.sh;
        // a call push_early opened: its free-slot wait and first copies are on the side stream
        let (c, sent) = match self.pending.take() {
            Some((c, sent)) => {
                s.wait(&self.ev_pushed)?;
                (c, sent)
            }
            None => {
                let c = self.calls.get() + 1;
                self.calls.set(c);
                self.wait_free(s, c)?;
                (c, 0)
            }
        };
        let par = (c % 2) as usize;
        if bytes > sent && push {
            // the peers' slots (P2P writes); this rank's own partial is read from src by the kernel
            for q in (0..self.world).map(|i| (self.rank + 1 + i) % self.world).filter(|&q| q != self.rank) {
                let base = sh.pubs[q].get().unwrap().recv[par];
                s.memcpy_dtod(DevPtr(base + (self.rank * SEND_BYTES + sent) as u64), src.add::<u8>(sent), bytes - sent)?;
            }
        } else if bytes > 0 && !push {
            s.memcpy_dtod(self.send[par].ptr(), src, bytes)?;
        }
        if self.flags {
            // device-side flags (muse): this rank's part is out, wait until every rank's is in, `k`, then done.
            // Launches and copies only (graph-capturable).
            let (w, r, p) = (self.world as u32, self.rank as u32, par as u32);
            unsafe { s.launch(&self.f_ready, 1, 32, 0, (self.fl.ptr(), self.flp.ptr(), p, w, r, self.to_ns))? };
            k(if push { self.tabp[par].ptr() } else { self.tab[par].ptr() }, if push { src } else { DevPtr(0) })?;
            unsafe { s.launch(&self.f_done, 1, 32, 0, (self.fl.ptr(), self.flp.ptr(), p, w, r))? };
            return Ok(());
        }
        s.record(&self.ready[par].0)?;
        sh.ready_gen[self.rank].store(c, Ordering::Release);
        for q in (0..self.world).filter(|&q| q != self.rank) {
            spin(sh, &sh.ready_gen[q], c, self.timeout)?;
            s.wait(&sh.pubs[q].get().unwrap().ready[par].0)?;
        }
        k(if push { self.tabp[par].ptr() } else { self.tab[par].ptr() }, if push { src } else { DevPtr(0) })?;
        s.record(&self.done[par].0)?;
        sh.done_gen[self.rank].store(c, Ordering::Release);
        Ok(())
    }

    /// stream `s` waits until the other ranks are done reading the buffers of call c's parity (their call c - 2):
    /// the device-side muse_tp_fl_free (flags), or the host generations and the peers' done events
    fn wait_free(&self, s: &Stream, c: u64) -> Result<()> {
        let par = (c % 2) as usize;
        if self.flags {
            let (w, r, p) = (self.world as u32, self.rank as u32, par as u32);
            unsafe { s.launch(&self.f_free, 1, 32, 0, (self.fl.ptr(), p, w, r, self.to_ns))? };
            return Ok(());
        }
        if c > 2 {
            for q in (0..self.world).filter(|&q| q != self.rank) {
                spin(&self.sh, &self.sh.done_gen[q], c - 2, self.timeout)?;
                s.wait(&self.sh.pubs[q].get().unwrap().done[par].0)?;
            }
        }
        Ok(())
    }

    fn all(&self) -> u32 {
        (1u32 << self.world) - 1
    }
}

impl Comm for LocalComm {
    fn rank(&self) -> usize {
        self.rank
    }
    fn world(&self) -> usize {
        self.world
    }
    fn sum_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, n: usize, scratch: DevPtr) -> Result<()> {
        self.sum_f32_mask(s, partial, out, n, scratch, self.all())
    }
    fn sum_f32_mask(&self, s: &Stream, partial: DevPtr, out: DevPtr, n: usize, _scratch: DevPtr, mask: u32) -> Result<()> {
        ensure!(n % 4 == 0, "tp local: sum_f32 of {n}");
        let mine = mask & (1 << self.rank) != 0;
        self.exchange(s, partial, n * 4, if mine { n * 4 } else { 0 }, |tab, mine| unsafe {
            s.launch(&self.f_sum, (n as u32).div_ceil(1024), 256, 0, (out, tab, mine, self.rank as u32, self.world as u32, mask, n as u32))?;
            Ok(())
        })
    }
    fn sum_bf16_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, n: usize, _scratch: DevPtr) -> Result<()> {
        ensure!(n % 8 == 0, "tp local: sum_bf16 of {n}");
        self.exchange(s, partial, n * 2, n * 2, |tab, mine| unsafe {
            s.launch(&self.f_sumb, (n as u32).div_ceil(2048), 256, 0, (out, tab, mine, self.rank as u32, self.world as u32, self.all(), n as u32))?;
            Ok(())
        })
    }
    fn gather_cols_u16(&self, s: &Stream, mine: DevPtr, out: DevPtr, scratch: DevPtr, rows: usize, w: usize) -> Result<()> {
        let ws = vec![w; self.world];
        self.gather_cols_var(s, mine, out, scratch, rows, &ws)
    }
    fn gather_cols_var(&self, s: &Stream, mine: DevPtr, out: DevPtr, _scratch: DevPtr, rows: usize, w: &[usize]) -> Result<()> {
        ensure!(w.len() == self.world && self.world <= 3 && w.iter().all(|&x| x % 2 == 0), "tp local: gather widths {w:?}");
        let w32: Vec<u32> = (0..3).map(|q| w.get(q).map_or(0, |&x| (x / 2) as u32)).collect();
        let total = w32.iter().sum::<u32>();
        let full = rows * w.iter().max().unwrap() * 2;
        self.exchange(s, mine, full, rows * w[self.rank] * 2, |tab, own| unsafe {
            s.launch(&self.f_gat, (total.div_ceil(256), rows as u32), 256, 0, (out, tab, own, self.rank as u32, w32[0], w32[1], w32[2]))?;
            Ok(())
        })
    }
    fn overlaps(&self) -> bool {
        true
    }
    fn splits_drafter(&self) -> bool {
        self.world == 2
    }
    fn push_early(&self, s: &Stream, src: DevPtr, full: usize, bytes: usize) -> Result<()> {
        ensure!(self.pending.get().is_none(), "tp local: push_early twice");
        if full <= self.push_min || bytes == 0 || bytes >= full {
            return Ok(()); // pull mode, or nothing to split: the collective sends it all
        }
        let c = self.calls.get() + 1;
        self.calls.set(c);
        let par = (c % 2) as usize;
        s.record(&self.ev_split)?;
        self.cs.wait(&self.ev_split)?;
        self.wait_free(&self.cs, c)?;
        for q in (0..self.world).map(|i| (self.rank + 1 + i) % self.world).filter(|&q| q != self.rank) {
            let base = self.sh.pubs[q].get().unwrap().recv[par];
            self.cs.memcpy_dtod(DevPtr(base + (self.rank * SEND_BYTES) as u64), src, bytes)?;
        }
        self.cs.record(&self.ev_pushed)?;
        self.pending.set(Some((c, bytes)));
        self.early.set(self.early.get() + 1);
        Ok(())
    }
    fn send(&mut self, b: &[u8]) -> Result<()> {
        ensure!(self.rank == 0, "tp local: only rank 0 sends");
        for q in 1..self.world {
            let (m, c) = &self.sh.q[q];
            m.lock().unwrap().push_back(b.to_vec());
            c.notify_one();
        }
        Ok(())
    }
    fn recv(&mut self) -> Result<Vec<u8>> {
        let (m, c) = &self.sh.q[self.rank];
        let mut g = m.lock().unwrap();
        loop {
            if let Some(b) = g.pop_front() {
                return Ok(b);
            }
            if self.sh.closed.load(Ordering::Acquire) {
                bail!("tp local: rank 0 closed the link");
            }
            g = c.wait_timeout(g, Duration::from_millis(200)).unwrap().0;
        }
    }
    fn barrier(&mut self) -> Result<()> {
        self.bars += 1;
        self.sh.bar.fetch_add(1, Ordering::AcqRel);
        spin(&self.sh, &self.sh.bar, self.bars * self.world as u64, self.timeout)
    }
    fn capturable(&self) -> bool {
        self.flags
    }
    fn set_calls(&self, c: u64) {
        // the event path's host generations count every call: only the flag path may renumber
        if self.flags {
            self.calls.set(c);
        }
    }
    fn check(&self) -> Result<()> {
        if self.flags && self.to_ns >> 63 != 0 {
            let v = self.fl.to_vec()?;
            if v[20] != 0 {
                bail!("tp local rank {}: device wait gave up at flag word {} (wanted {}, saw {}); flags {:?}, calls {}",
                    self.rank, v[20] - 1, v[21], v[22], &v[..18], self.calls.get());
            }
        }
        if self.sh.closed.load(Ordering::Acquire) && self.rank != 0 {
            bail!("tp local: closed");
        }
        Ok(())
    }
}

impl Drop for LocalComm {
    fn drop(&mut self) {
        if self.rank == 0 {
            eprintln!("tp local: {} collectives, {} of them started early (prompt halves)", self.calls.get(), self.early.get());
            self.sh.close();
        }
    }
}

/// Pin this thread to a CPU list like "8-11,40-43" (MUSE_TP_CPUS: one list a rank, ';' between ranks).
fn pin(rank: usize) {
    let Ok(v) = std::env::var("MUSE_TP_CPUS") else { return };
    let Some(list) = v.split(';').nth(rank) else { return };
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let mut any = false;
    for part in list.split(',').filter(|p| !p.is_empty()) {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
            for c in a..=b {
                unsafe { libc::CPU_SET(c, &mut set) };
                any = true;
            }
        }
    }
    if any {
        let r = unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) };
        eprintln!("muse tp rank {rank}: pinned to cpus {list} ({})", if r == 0 { "ok" } else { "failed" });
    }
}

/// MUSE_TP_LOCAL=N (2 or 3): rank 0's transport for N ranks on cards 0..N of this process (CUDA_VISIBLE_DEVICES
/// order; card 0's context must be current on this thread), with ranks 1.. started as threads that load `dir` in
/// the shape rank 0 sends and follow. None: MUSE_TP_LOCAL unset.
pub fn connect_local(dir: &std::path::Path) -> Result<Option<Box<dyn Comm>>> {
    let Ok(v) = std::env::var("MUSE_TP_LOCAL") else { return Ok(None) };
    let world: usize = v.parse().with_context(|| format!("MUSE_TP_LOCAL={v}"))?;
    ensure!((2..=3).contains(&world), "MUSE_TP_LOCAL={world}: 2 or 3 ranks");
    let sh = Shared::new(world);
    // card (CUDA ordinal) of each rank: 0, 1, 2 unless MUSE_TP_ORDINALS says otherwise (e.g. 0,0,0: every rank on
    // one card, to test the split without the cards)
    let ords: Vec<i32> = match std::env::var("MUSE_TP_ORDINALS") {
        Ok(v) => v.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>().with_context(|| format!("MUSE_TP_ORDINALS={v}"))?,
        Err(_) => (0..world as i32).collect(),
    };
    ensure!(ords.len() == world, "MUSE_TP_ORDINALS: {} cards for {world} ranks", ords.len());
    for r in 1..world {
        let ord = ords[r];
        let (sh, dir): (Arc<Shared>, PathBuf) = (sh.clone(), dir.to_path_buf());
        std::thread::Builder::new().name(format!("muse-tp{r}")).spawn(move || {
            pin(r);
            let run = || -> Result<u64> {
                let cx = Context::new(ord)?;
                let mut comm: Box<dyn Comm> = Box::new(LocalComm::new(r, sh.clone(), cx.clone(), ord)?);
                let shp = Shape::recv(comm.as_mut())?;
                let t = Instant::now();
                let tp = Tp::new(comm)?;
                let mut m = Model::load_tp(&dir, shp.slots, shp.ctx, shp.pages, Some(tp))?;
                eprintln!("muse tp rank {r}: loaded in {:.0} s ({:.2} GB of weights, {:.2} GB K/V)", t.elapsed().as_secs_f64(),
                    m.weight_bytes as f64 / 1e9, m.kv_bytes as f64 / 1e9);
                m.tp.as_mut().unwrap().comm.barrier()?;
                let n = m.follow()?;
                drop(m);
                drop(cx);
                Ok(n)
            };
            match run() {
                Ok(n) => eprintln!("muse tp rank {r}: {n} calls replayed, stopping"),
                Err(e) => {
                    eprintln!("muse tp rank {r}: {e:#}");
                    sh.close();
                }
            }
        })?;
    }
    pin(0);
    let cx = Context::new(ords[0])?;
    let c = LocalComm::new(0, sh, cx, ords[0])?;
    eprintln!("muse tp: {world} local ranks on cards {ords:?} (CUDA order), P2P collectives");
    Ok(Some(Box::new(c)))
}

/// Collective timing (musev TP3 step 1, the decode latency): ranks on cards `ords` (CUDA order) in threads; for each
/// row count, sum_f32 of rows x D partials, `iters` times, (a) synchronised after each (latency) and (b) enqueued
/// back to back (throughput). Rank 0 prints µs a collective. Device memory: about 2 x 27 MB a rank.
pub fn bench(ords: &[i32], rows: &[usize], iters: usize) -> Result<()> {
    let world = ords.len();
    let sh = Shared::new(world);
    let mut hs = Vec::new();
    for r in 0..world {
        let (sh, ord, rows) = (sh.clone(), ords[r], rows.to_vec());
        hs.push(std::thread::spawn(move || -> Result<()> {
            pin(r);
            let cx = Context::new(ord)?;
            let mut c = LocalComm::new(r, sh, cx.clone(), ord)?;
            let s = Stream::new()?;
            let nmax = rows.iter().max().copied().unwrap_or(1) * D;
            let (a, o) = (DeviceBuffer::<f32>::zeroed(nmax)?, DeviceBuffer::<f32>::zeroed(nmax)?);
            for &n in &rows {
                let n = n * D;
                for _ in 0..50 {
                    c.sum_f32(&s, a.ptr(), o.ptr(), n, DevPtr(0))?;
                }
                s.sync()?;
                c.barrier()?;
                let t = Instant::now();
                for _ in 0..iters {
                    c.sum_f32(&s, a.ptr(), o.ptr(), n, DevPtr(0))?;
                    s.sync()?;
                }
                let lat = t.elapsed().as_secs_f64() / iters as f64;
                c.barrier()?;
                let t = Instant::now();
                for _ in 0..iters {
                    c.sum_f32(&s, a.ptr(), o.ptr(), n, DevPtr(0))?;
                }
                s.sync()?;
                let thr = t.elapsed().as_secs_f64() / iters as f64;
                c.barrier()?;
                if r == 0 {
                    println!("world {world} rows {:5} ({:8} B a rank): synced {:8.1} us, back to back {:8.1} us", n / D, n * 4,
                        lat * 1e6, thr * 1e6);
                }
            }
            drop(c);
            Ok(())
        }));
    }
    for h in hs {
        h.join().map_err(|_| anyhow::anyhow!("bench thread panicked"))??;
    }
    Ok(())
}
