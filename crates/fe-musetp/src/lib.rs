//! Muse-Glimmer-1.5-30B tensor parallel over fe-fabric (crates/fe-muse engine/tp.rs has the split): [`FabricComm`],
//! the RoCE / NCCL transport between two nodes, and [`connect_env`], which both ranks call the same way (tools/tp2.sh
//! sets FE_TP_RANK, FE_TP_WORLD, FE_TP_ADDR). The follower rank is `muse-follow` (src/bin).
use anyhow::{Context, Result, ensure};
use fe_cuda::{DevPtr, Stream};
use fe_fabric::Fabric;
use fe_muse::engine::tp::Comm;
use fe_muse::engine::{D, PF_MAX};
use std::time::Duration;

pub mod local;

/// blocks of a prompt exchange (fe_fabric::Fabric::chunk_grid; fe-fabric's own default is one block an SM)
pub const CHUNK_GRID: u32 = 6;
pub use local::connect_local;

pub struct FabricComm {
    pub fab: Fabric,
    /// follower: spin this long on the link before a blocking read (FE_FOLLOW_SPIN_MS, 200; a blocking read pays the
    /// GB10's deep-idle wake-up) and pin to the CPU taking the link's interrupts (FE_FOLLOW_PIN, 1; 0 = no)
    spin: Duration,
    pin: bool,
    calls: u64,
    pinned: Option<usize>,
}

impl Comm for FabricComm {
    fn rank(&self) -> usize {
        self.fab.rank as usize
    }
    fn world(&self) -> usize {
        self.fab.world as usize
    }
    fn sum_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, n: usize, scratch: DevPtr) -> Result<()> {
        self.fab.reduce_f32(s, partial, out, None, n, scratch)
    }
    fn sum_bf16_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, n: usize, scratch: DevPtr) -> Result<()> {
        self.fab.reduce_bf16_to_f32(s, partial, out, None, n, scratch)
    }
    fn gather_cols_u16(&self, s: &Stream, mine: DevPtr, out: DevPtr, scratch: DevPtr, rows: usize, w: usize) -> Result<()> {
        self.fab.gather_halves(s, mine, out, scratch, rows, w)
    }
    fn sum_to_bf16(&self, s: &Stream, partial: DevPtr, out16: DevPtr, n: usize, bf16in: bool) -> Result<bool> {
        self.fab.reduce_to_bf16_chunked(s, partial, out16, n, bf16in)
    }
    fn send(&mut self, b: &[u8]) -> Result<()> {
        self.fab.link.send(b)
    }
    fn recv(&mut self) -> Result<Vec<u8>> {
        self.calls += 1;
        if self.pin && (self.calls == 4 || self.calls % 1024 == 1023) {
            if let Some(c) = self.fab.link.incoming_cpu().filter(|&c| self.pinned != Some(c)) {
                // only onto a big core (a little one makes every call slower than the wake-up it saves)
                if fe_fabric::boot::cpu_capacity(c).is_none_or(|k| k >= 900) && fe_fabric::boot::pin_thread(c) {
                    eprintln!("muse follow: link interrupts on cpu {c}, follower pinned there");
                    self.pinned = Some(c);
                }
            }
        }
        if self.spin.is_zero() { self.fab.link.recv() } else { self.fab.link.recv_spin(self.spin) }
    }
    fn barrier(&mut self) -> Result<()> {
        self.fab.barrier()
    }
    fn splits_drafter(&self) -> bool {
        true
    }
    fn check(&self) -> Result<()> {
        self.fab.check()
    }
}

/// The fabric of this rank when FE_TP_RANK is set (None: one card). The CUDA context must be current. Both ranks
/// bring up the RoCE path for reductions of up to a prompt piece (MUSE_TP_ROCE_ROWS rows of D f32, PF_MAX).
pub fn connect_env() -> Result<Option<Box<dyn Comm>>> {
    let Ok(r) = std::env::var("FE_TP_RANK") else { return Ok(None) };
    let rank: u32 = r.parse().with_context(|| format!("FE_TP_RANK={r}"))?;
    let world: u32 = std::env::var("FE_TP_WORLD").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    ensure!(world == 2 && rank < 2, "muse tp: two ranks over fe-fabric (FE_TP_RANK={rank}, FE_TP_WORLD={world})");
    let addr = std::env::var("FE_TP_ADDR").context("FE_TP_ADDR (rank 0's fabric address:port) is not set")?;
    let mut fab = Fabric::connect(rank, &addr).with_context(|| format!("fabric rank {rank} at {addr}"))?;
    let rows: usize = std::env::var("MUSE_TP_ROCE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(PF_MAX);
    let roce = fab.enable_roce(rows.max(16) * D * 4)?;
    // prompt exchanges run beside the other half's compute (fe-muse engine/split.rs): a few blocks keep up with the
    // wire and leave the card to the compute (FE_ROCE_CHUNK_GRID sets another count)
    if std::env::var_os("FE_ROCE_CHUNK_GRID").is_none() {
        fab.chunk_grid = CHUNK_GRID;
    }
    eprintln!("muse tp rank {rank}: fabric up (RoCE {roce} for up to {} rows, NCCL {})", rows.max(16), fab.nccl_version());
    let spin = Duration::from_micros(
        (std::env::var("FE_FOLLOW_SPIN_MS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(200.0).max(0.0) * 1e3) as u64);
    let pin = !spin.is_zero() && std::env::var("FE_FOLLOW_PIN").map_or(true, |v| v != "0");
    Ok(Some(Box::new(FabricComm { fab, spin, pin, calls: 0, pinned: None })))
}
