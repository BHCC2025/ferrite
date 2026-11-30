//! A persistent pool of threads pinned one per CPU. `run` hands every thread the same closure with its index and
//! returns when all of them are done. Idle threads spin (`pause`) for a set time and then sleep on a futex, so a
//! call that follows the last one closely pays no wake-up from the kernel.
use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Keeps a value on its own cache lines.
#[repr(align(128))]
#[derive(Default)]
pub struct Pad<T>(pub T);

type Job = &'static (dyn Fn(usize) + Sync);

struct Shared {
    epoch: Pad<AtomicU32>,
    done: Pad<AtomicU32>,
    sleepers: Pad<AtomicU32>,
    job: UnsafeCell<Option<Job>>,
    spin_ns: AtomicU64,
    stop: AtomicBool,
    /// How the caller of `run` waits for the job: 0 = spin (`pause`), 1 = `mwaitx` on the done counter (AMD: the waiting
    /// hardware thread gives the core to its SMT sibling, a pool thread), 2 = sleep on a futex (a wake-up a job).
    wait: AtomicU32,
    /// How an idle pool thread waits for the next job before its futex sleep (FE_TQ_IDLE, glm-tf tqidle0|1|2, ctl
    /// tqidle=): 0 = spin (`pause`, the default), 1 = `mwaitx` on the epoch word in C0, 2 = `mwaitx` with the C1 hint.
    /// Waiting only (same bits); for the power / SMT question of the drafted passes (glm53-tail).
    idle: AtomicU32,
}

unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    sh: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    cpus: Vec<usize>,
}

fn futex(word: &AtomicU32, op: i32, val: u32) {
    unsafe {
        libc::syscall(libc::SYS_futex, word as *const AtomicU32, op | libc::FUTEX_PRIVATE_FLAG, val, std::ptr::null::<libc::timespec>());
    }
}

fn has_mwaitx() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // CPUID Fn8000_0001 ECX bit 29: MONITORX / MWAITX
        unsafe { core::arch::x86_64::__cpuid(0x8000_0001).ecx & (1 << 29) != 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn idle_mode_env() -> u32 {
    match std::env::var("FE_TQ_IDLE").as_deref() {
        Ok("mwaitx") if has_mwaitx() => 1,
        Ok("mwaitx1") if has_mwaitx() => 2,
        _ => 0,
    }
}

fn wait_mode_env() -> u32 {
    match std::env::var("FE_TQ_WAIT").as_deref() {
        Ok("mwaitx") if has_mwaitx() => 1,
        Ok("sleep") => 2,
        _ => 0,
    }
}

/// Waits until the word at `addr` is written (or `tsc` timestamp-counter ticks pass) unless it already differs from
/// `expect`: MONITORX on the word's cache line, then MWAITX in C0 with the timer. The hardware thread does no work
/// meanwhile, so its SMT sibling has the core.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn mwaitx_change(addr: *const u32, expect: u32, tsc: u32) {
    unsafe { mwaitx_hint(addr, expect, tsc, 0xf0) }
}

/// [`mwaitx_change`] with the C-state hint in EAX (0xf0 = stay in C0, 0x00 = C1).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn mwaitx_hint(addr: *const u32, expect: u32, tsc: u32, hint: u32) {
    use core::arch::asm;
    unsafe {
        // monitorx (0f 01 fa): rax = address, ecx = 0, edx = 0
        asm!(".byte 0x0f, 0x01, 0xfa", in("rax") addr, in("ecx") 0u32, in("edx") 0u32, options(nostack, preserves_flags));
        if core::ptr::read_volatile(addr) != expect {
            return;
        }
        // mwaitx (0f 01 fb): eax = hint (0xf0 no C-state), ecx = 2 (timer on), ebx = ticks
        asm!("xchg rbx, {t}", ".byte 0x0f, 0x01, 0xfb", "xchg rbx, {t}", t = inout(reg) tsc as u64 => _, in("eax") hint, in("ecx") 2u32,
            options(nostack, preserves_flags));
    }
}
#[cfg(not(target_arch = "x86_64"))]
#[inline]
unsafe fn mwaitx_change(_addr: *const u32, _expect: u32, _tsc: u32) {
    std::hint::spin_loop();
}
#[cfg(not(target_arch = "x86_64"))]
#[inline]
unsafe fn mwaitx_hint(_addr: *const u32, _expect: u32, _tsc: u32, _hint: u32) {
    std::hint::spin_loop();
}

/// Pins the calling thread to one CPU.
pub fn pin(cpu: usize) {
    unsafe {
        let mut cs: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut cs);
        libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &cs);
    }
}

impl Pool {
    /// One thread per entry of `cpus`, pinned to it. `spin`: how long an idle thread spins before it sleeps.
    pub fn new(cpus: &[usize], spin: Duration) -> Pool {
        let sh = Arc::new(Shared {
            epoch: Pad(AtomicU32::new(0)),
            done: Pad(AtomicU32::new(0)),
            sleepers: Pad(AtomicU32::new(0)),
            job: UnsafeCell::new(None),
            spin_ns: AtomicU64::new(spin.as_nanos() as u64),
            stop: AtomicBool::new(false),
            wait: AtomicU32::new(wait_mode_env()),
            idle: AtomicU32::new(idle_mode_env()),
        });
        let threads = cpus
            .iter()
            .enumerate()
            .map(|(t, &cpu)| {
                let sh = sh.clone();
                std::thread::Builder::new().name(format!("tq-{t}")).spawn(move || worker(&sh, t, cpu)).expect("fe-tq: could not start a pool thread")
            })
            .collect();
        Pool { sh, threads, cpus: cpus.to_vec() }
    }

    pub fn threads(&self) -> usize {
        self.cpus.len()
    }

    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    /// See `Shared::wait`. FE_TQ_WAIT=spin|mwaitx|sleep sets the start value (default spin).
    pub fn set_wait(&self, mode: u32) {
        self.sh.wait.store(if mode == 1 && !has_mwaitx() { 0 } else { mode }, Relaxed);
    }
    pub fn wait_mode(&self) -> u32 {
        self.sh.wait.load(Relaxed)
    }

    /// See `Shared::idle`. FE_TQ_IDLE=spin|mwaitx|mwaitx1 sets the start value (default spin).
    pub fn set_idle(&self, mode: u32) {
        self.sh.idle.store(if mode > 0 && !has_mwaitx() { 0 } else { mode.min(2) }, Relaxed);
    }
    pub fn idle_mode(&self) -> u32 {
        self.sh.idle.load(Relaxed)
    }

    pub fn set_spin(&self, spin: Duration) {
        self.sh.spin_ns.store(spin.as_nanos() as u64, Relaxed);
    }

    /// [`Pool::run`], calling `watch()` over and over on the caller's thread while the pool works (spin wait), e.g. to
    /// hand finished parts of the job on.
    pub fn run_watch<F: Fn(usize) + Sync>(&mut self, f: &F, watch: &mut dyn FnMut()) {
        let sh = &*self.sh;
        let job: &(dyn Fn(usize) + Sync) = f;
        unsafe { *sh.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job)) };
        sh.done.0.store(0, SeqCst);
        sh.epoch.0.fetch_add(1, SeqCst);
        if sh.sleepers.0.load(SeqCst) != 0 {
            futex(&sh.epoch.0, libc::FUTEX_WAKE, i32::MAX as u32);
        }
        let n = self.threads.len() as u32;
        let mw = sh.wait.load(Relaxed) == 1;
        loop {
            let d = sh.done.0.load(Acquire);
            if d == n {
                break;
            }
            watch();
            if mw {
                // wait mode mwaitx: a few microseconds between looks, the hardware thread idle meanwhile
                unsafe { mwaitx_change(&sh.done.0 as *const AtomicU32 as *const u32, d, 20_000) };
            } else {
                std::hint::spin_loop();
            }
        }
        unsafe { *sh.job.get() = None };
    }

    /// Runs `f(t)` on every thread t and waits for all of them. One call at a time (`&mut self`).
    pub fn run<F: Fn(usize) + Sync>(&mut self, f: &F) {
        let sh = &*self.sh;
        let job: &(dyn Fn(usize) + Sync) = f;
        // The borrow outlives the job: this function returns only after every thread has finished it.
        unsafe { *sh.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job)) };
        sh.done.0.store(0, SeqCst);
        sh.epoch.0.fetch_add(1, SeqCst);
        if sh.sleepers.0.load(SeqCst) != 0 {
            futex(&sh.epoch.0, libc::FUTEX_WAKE, i32::MAX as u32);
        }
        let n = self.threads.len() as u32;
        let mut spins = 0u32;
        let mut t0: Option<Instant> = None;
        match sh.wait.load(Relaxed) {
            1 => loop {
                let d = sh.done.0.load(Acquire);
                if d == n {
                    break;
                }
                unsafe { mwaitx_change(&sh.done.0 as *const AtomicU32 as *const u32, d, 200_000) };
            },
            2 => loop {
                let d = sh.done.0.load(Acquire);
                if d == n {
                    break;
                }
                futex(&sh.done.0, libc::FUTEX_WAIT, d);
            },
            _ => {}
        }
        while sh.done.0.load(Acquire) != n {
            std::hint::spin_loop();
            spins += 1;
            if spins & 1023 == 0 {
                let t = *t0.get_or_insert_with(Instant::now);
                if t.elapsed() > Duration::from_millis(20) {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        }
        unsafe { *sh.job.get() = None };
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.stop.store(true, SeqCst);
        self.sh.epoch.0.fetch_add(1, SeqCst);
        futex(&self.sh.epoch.0, libc::FUTEX_WAKE, i32::MAX as u32);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn worker(sh: &Shared, t: usize, cpu: usize) {
    pin(cpu);
    let mut seen = 0u32;
    loop {
        let mut spins = 0u32;
        let mut t0: Option<Instant> = None;
        loop {
            let e = sh.epoch.0.load(SeqCst);
            if e != seen {
                seen = e;
                break;
            }
            let idle = sh.idle.load(Relaxed);
            if idle > 0 {
                // mwaitx on the epoch word: the run's fetch_add on that line ends the wait; the timer (~30 us at a
                // 3 GHz TSC) bounds it so the sleep below still comes after spin_ns
                unsafe { mwaitx_hint(&sh.epoch.0 as *const AtomicU32 as *const u32, seen, 100_000, if idle == 2 { 0x00 } else { 0xf0 }) };
                spins = spins.wrapping_add(63) | 63;
            } else {
                std::hint::spin_loop();
            }
            spins = spins.wrapping_add(1);
            if spins & 63 == 0 {
                let start = *t0.get_or_insert_with(Instant::now);
                if start.elapsed().as_nanos() as u64 >= sh.spin_ns.load(Relaxed) {
                    sh.sleepers.0.fetch_add(1, SeqCst);
                    futex(&sh.epoch.0, libc::FUTEX_WAIT, seen);
                    sh.sleepers.0.fetch_sub(1, SeqCst);
                }
            }
        }
        if sh.stop.load(SeqCst) {
            return;
        }
        let job = unsafe { (*sh.job.get()).expect("fe-tq: pool woke without a job") };
        job(t);
        sh.done.0.fetch_add(1, SeqCst);
        if sh.wait.load(Relaxed) == 2 {
            futex(&sh.done.0, libc::FUTEX_WAKE, 1);
        }
    }
}

/// The machine's physical cores by NUMA node, from sysfs: one CPU per core (the lowest SMT sibling), node by node.
#[derive(Clone, Debug)]
pub struct Topo {
    /// `cpus[node]` = the CPUs of that node used by the pool, the same count on every node.
    pub cpus: Vec<Vec<usize>>,
    /// The kernel's number of each node.
    pub ids: Vec<usize>,
}

fn parse_list(s: &str) -> Vec<usize> {
    let mut v = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => v.extend(a.parse::<usize>().unwrap_or(0)..=b.parse::<usize>().unwrap_or(0)),
            None => v.push(part.parse().unwrap_or(0)),
        }
    }
    v
}

impl Topo {
    pub fn detect() -> Topo {
        let mut cpus = Vec::new();
        let mut ids = Vec::new();
        for node in 0.. {
            let Ok(s) = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist")) else { break };
            let mut cores: Vec<usize> = parse_list(&s)
                .into_iter()
                .filter(|&c| {
                    let sib = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")).unwrap_or_default();
                    parse_list(&sib).into_iter().min().unwrap_or(c) == c
                })
                .collect();
            cores.sort();
            if !cores.is_empty() {
                cpus.push(cores);
                ids.push(node);
            }
        }
        if cpus.is_empty() {
            let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            cpus.push((0..n).collect());
            ids.push(0);
        }
        // FE_TQ_NODES=4,5,6,7: only these NUMA nodes (kernel numbering); for test tools on a box whose other nodes are short
        // of memory. The engine never sets it.
        if let Ok(list) = std::env::var("FE_TQ_NODES") {
            let keep: Vec<usize> = list.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if !keep.is_empty() {
                let (c2, i2): (Vec<_>, Vec<_>) = cpus.into_iter().zip(ids).filter(|(_, id)| keep.contains(id)).unzip();
                cpus = c2;
                ids = i2;
            }
        }
        let per = cpus.iter().map(|c| c.len()).min().unwrap();
        for c in &mut cpus {
            c.truncate(per);
        }
        Topo { cpus, ids }
    }

    pub fn nodes(&self) -> usize {
        self.cpus.len()
    }

    /// Threads per node.
    pub fn tpn(&self) -> usize {
        self.cpus[0].len()
    }

    pub fn threads(&self) -> usize {
        self.nodes() * self.tpn()
    }

    /// Pool thread t runs on node `t / tpn`.
    pub fn flat(&self) -> Vec<usize> {
        self.cpus.iter().flatten().copied().collect()
    }
}
