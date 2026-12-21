//! fe-fabric: the two-Spark TP2 collectives. A TCP bootstrap between the ranks (rank 0 listens), NCCL as the
//! baseline (dlopen'd), and the RoCE one-shot gather-sum (Rust kernel + ibverbs proxy) for decode-sized
//! reductions.
//!
//! ```ignore
//! let mut fab = fe_fabric::Fabric::connect(rank, "10.0.0.1:29511")?;     // both ranks, rank 0's fabric address
//! fab.enable_roce(1 << 20)?;                                             // both ranks (FE_ROCE=0: NCCL only)
//! fab.all_reduce_sum(&stream, buf.ptr(), buf.ptr(), n, DataType::F32)?;  // NCCL, in place
//! fab.reduce_to_bf16(&stream, partial_f32, hidden_bf16, Some(hidden_bf16), n)?;  // hidden += sum of partials
//! ```

pub mod boot;
pub mod nccl;
pub mod roce;

use anyhow::{bail, Result};
use fe_cuda::{DevPtr, Function, Module, Stream};

pub use nccl::DataType;

pub static K_FABRIC_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_fabric.cubin"));

/// Exchange grid by size (the kernel counts arrivals per grid-size class): small messages are latency-bound
/// (fewer blocks fence and poll less), large ones staging-bound. Measured on the two Sparks: 1 block 10.6 us
/// at 4 KB, 4 blocks 13.7 us at 20 KB / 36 us at 160 KB, 16 blocks 131 us at 1 MB.
pub fn exchange_grid(bytes: usize) -> (u32, u32) {
    if bytes <= 8 << 10 {
        (1, 0)
    } else if bytes <= 192 << 10 {
        (4, 1)
    } else {
        (16, 2)
    }
}

/// Pipelined exchanges: chunk bytes at least (more chunks pipeline finer; each is one RDMA write + flag).
pub const CHUNK_BYTES: usize = 2 << 20;
/// Pipelined exchanges: blocks (grid class 3).
pub const CHUNK_GRID: u32 = 48;

pub struct Fabric {
    pub rank: u32,
    pub world: u32,
    nccl: nccl::Nccl,
    comm: nccl::NcclComm,
    /// the bootstrap link stays open for host-side exchanges (barriers, small control messages)
    pub link: boot::Link,
    pub roce: Option<roce::Roce>,
    /// route reductions through RoCE when it is up (true after `enable_roce`; false forces NCCL)
    pub use_roce: bool,
    /// `all_reduce_sum` sends f32 sums that fit the RoCE slot over RoCE (agreed by both ranks in `enable_roce`;
    /// FE_ROCE_ALLREDUCE=0 on either rank keeps them on NCCL)
    pub roce_allreduce: bool,
    _module: Module,
    k_gather_sum: Function,
    k_gather_sum16: Function,
    k_to_bf16: Function,
    k_interleave: Function,
    k_add: Function,
    k_gather_sum_f32: Function,
    k_gather_sum16_f32: Function,
    k_sum_halves_f32: Function,
    k_gather_sum_f32_chunked: Function,
    k_presend_sum_f32: Function,
    k_gather_sum16_f32_chunked: Function,
    k_gather_sum_f32_chunked_o16: Function,
    k_gather_sum16_chunked_o16: Function,
    /// f32-output exchanges of at least this many bytes go pipelined in chunks (agreed by both ranks in `enable_roce`:
    /// FE_ROCE_CHUNK_MIN bytes, default 4 MB; 0 = never)
    pub chunk_min: usize,
    /// pipelined exchanges: the smallest chunk (agreed in `enable_roce`: FE_ROCE_CHUNK_BYTES, default CHUNK_BYTES)
    pub chunk_bytes: usize,
    /// pipelined exchanges: blocks of the exchange kernel (FE_ROCE_CHUNK_GRID, default CHUNK_GRID; this rank only, the
    /// bits do not depend on it). Fewer leave the card to compute that runs beside the exchange on another stream.
    pub chunk_grid: u32,
    /// polls before an exchange gives up on the peer (poisoning the path)
    pub spin_limit: u32,
}

unsafe impl Send for Fabric {}
unsafe impl Sync for Fabric {}

impl Fabric {
    /// Two ranks: rank 0 listens on `addr` (ip:port), rank 1 connects to it; then the NCCL communicator.
    /// The CUDA context must be current (NCCL uses the current device).
    pub fn connect(rank: u32, addr: &str) -> Result<Self> {
        let nccl = nccl::Nccl::open()?;
        let mut link = boot::Link::connect(rank, addr)?;
        let id = if rank == 0 {
            let id = nccl.unique_id()?;
            link.send(&id.0)?;
            id
        } else {
            let mut id = nccl::UniqueId([0; 128]);
            id.0.copy_from_slice(&link.recv()?);
            id
        };
        let comm = nccl.comm_init_rank(2, id, rank as i32)?;
        let module = Module::load(K_FABRIC_CUBIN)?;
        let k_gather_sum = module.function("fab_gather_sum_bf16")?;
        let k_gather_sum16 = module.function("fab_gather_sum_bf16in")?;
        let k_to_bf16 = module.function("fab_to_bf16")?;
        let k_interleave = module.function("fab_interleave_halves")?;
        let k_add = module.function("fab_add_bf16")?;
        let k_gather_sum_f32 = module.function("fab_gather_sum_f32")?;
        let k_gather_sum16_f32 = module.function("fab_gather_sum_bf16in_f32")?;
        let k_sum_halves_f32 = module.function("fab_sum_halves_f32")?;
        let k_gather_sum_f32_chunked = module.function("fab_gather_sum_f32_chunked")?;
        let k_presend_sum_f32 = module.function("fab_presend_sum_f32")?;
        let k_gather_sum16_f32_chunked = module.function("fab_gather_sum_bf16in_f32_chunked")?;
        let k_gather_sum_f32_chunked_o16 = module.function("fab_gather_sum_f32_chunked_o16")?;
        let k_gather_sum16_chunked_o16 = module.function("fab_gather_sum_bf16in_chunked_o16")?;
        Ok(Self { rank, world: 2, nccl, comm, link, roce: None,
            use_roce: false,
            roce_allreduce: false,
            _module: module,
            k_gather_sum,
            k_gather_sum16,
            k_to_bf16,
            k_interleave,
            k_add,
            k_gather_sum_f32,
            k_gather_sum16_f32,
            k_sum_halves_f32,
            k_gather_sum_f32_chunked,
            k_presend_sum_f32,
            k_gather_sum16_f32_chunked,
            k_gather_sum_f32_chunked_o16,
            k_gather_sum16_chunked_o16,
            chunk_min: 0,
            chunk_bytes: CHUNK_BYTES,
            chunk_grid: CHUNK_GRID,
            spin_limit: 200_000_000,
        })
    }

    /// Bring up the RoCE one-shot path for reductions up to `cap` bytes of f32 partials (both ranks must call;
    /// FE_ROCE=0 on either side keeps NCCL for both). From then on `all_reduce_sum` of f32 up to `cap` bytes goes over
    /// RoCE too (FE_ROCE_ALLREDUCE=0 on either side: not).
    pub fn enable_roce(&mut self, cap: usize) -> Result<bool> {
        let mine = std::env::var("FE_ROCE").map(|v| v != "0").unwrap_or(true);
        let theirs = self.link.exchange(&[mine as u8])?;
        if !(mine && theirs[0] == 1) {
            return Ok(false);
        }
        self.roce = Some(roce::Roce::connect(&mut self.link, cap)?);
        self.use_roce = true;
        let ar = std::env::var("FE_ROCE_ALLREDUCE").map(|v| v != "0").unwrap_or(true);
        let theirs = self.link.exchange(&[ar as u8])?;
        self.roce_allreduce = ar && theirs[0] == 1;
        let cm: u64 = std::env::var("FE_ROCE_CHUNK_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4 << 20);
        let theirs = self.link.exchange(&cm.to_le_bytes())?;
        self.chunk_min = if theirs == cm.to_le_bytes() { cm as usize } else { 0 };
        let cb: u64 = std::env::var("FE_ROCE_CHUNK_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK_BYTES as u64);
        let theirs = self.link.exchange(&cb.to_le_bytes())?;
        if theirs != cb.to_le_bytes() || cb % 4096 != 0 || cb == 0 {
            self.chunk_min = 0; // the ranks disagree (or a size that is not a multiple of 4 KB): no pipelined exchanges
        }
        self.chunk_bytes = cb as usize;
        self.chunk_grid = std::env::var("FE_ROCE_CHUNK_GRID").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK_GRID).clamp(1, 1024);
        Ok(true)
    }

    /// Whether `all_reduce_sum(.., count, dt)` takes the RoCE one-shot exchange (both ranks decide alike: the same
    /// calls, the same agreed flags and slot).
    pub fn allreduce_on_roce(&self, count: usize, dt: DataType) -> bool {
        dt == DataType::F32
            && self.use_roce
            && self.roce_allreduce
            && count > 0
            && count % 4 == 0
            && self.roce.as_ref().is_some_and(|r| count * 4 <= r.layout.slot)
    }

    /// out (bf16 [n]) = [resid +] (rank 0's partial + rank 1's) for f32 partials [n] (n % 4 == 0): the TP2
    /// reduction after a row-parallel linear. RoCE when enabled and it fits, else NCCL (the partial is
    /// all-reduced in place) + a conversion kernel. Both ranks get identical bits. Enqueued on `s`.
    pub fn reduce_to_bf16(&self, s: &Stream, partial: DevPtr, out: DevPtr, resid: Option<DevPtr>, n: usize) -> Result<()> {
        if n % 4 != 0 {
            bail!("reduce_to_bf16: n = {n} not a multiple of 4");
        }
        let packs = (n / 4) as u32;
        let resid = resid.unwrap_or(DevPtr(0));
        match &self.roce {
            Some(r) if self.use_roce && n * 4 <= r.layout.slot => unsafe {
                let (blocks, klass) = exchange_grid(n * 4);
                s.launch(
                    &self.k_gather_sum,
                    blocks,
                    256,
                    0,
                    (partial, out, resid, packs, self.rank, r.region_ptr(), r.layout.slot as u32, r.counters.ptr(), self.spin_limit, klass,
                     r.split_min),
                )?;
            },
            _ => unsafe {
                self.nccl.all_reduce_sum(self.comm, partial.0, partial.0, n, DataType::F32, s.raw() as nccl::CuStream)?;
                s.launch(&self.k_to_bf16, packs.div_ceil(256).min(64), 256, 0, (partial, out, resid, packs))?;
            },
        }
        Ok(())
    }

    /// out (bf16 [n]) = [resid +] (rank 0's partial + rank 1's) for bf16 partials [n] (n % 8 == 0), summed in f32
    /// and rounded once: the decode-row reduction at half the bytes of `reduce_to_bf16`. RoCE when enabled and it
    /// fits, else NCCL (bf16 all-reduce in place, then out = bf16(resid + sum): out must equal resid then).
    pub fn reduce_bf16_to_bf16(&self, s: &Stream, partial: DevPtr, out: DevPtr, resid: Option<DevPtr>, n: usize) -> Result<()> {
        if n % 8 != 0 {
            bail!("reduce_bf16_to_bf16: n = {n} not a multiple of 8");
        }
        let packs = (n / 8) as u32;
        match &self.roce {
            Some(r) if self.use_roce && n * 2 <= r.layout.slot => unsafe {
                let (blocks, klass) = exchange_grid(n * 2);
                s.launch(&self.k_gather_sum16, blocks, 256, 0, (partial, out, resid.unwrap_or(DevPtr(0)), packs, self.rank,
                    r.region_ptr(), r.layout.slot as u32, r.counters.ptr(), self.spin_limit, klass, r.split_min))?;
            },
            _ => {
                if resid.map(|r| r.0) != Some(out.0) {
                    bail!("reduce_bf16_to_bf16: the NCCL path adds in place (out == resid)");
                }
                self.reduce_add_bf16(s, partial, out, n)?;
            }
        }
        Ok(())
    }

    /// out (f32 [n]) = rank 0's partial + rank 1's [+ resid f32] for f32 partials [n] (n % 4 == 0): DeepSeek-V4.1's
    /// TP2 reduction (the summed attention / MoE output is consumed in f32 by the hyper-connection post). RoCE when it
    /// fits, else an NCCL all-gather + the same sum (`scratch`: f32 room for 2 n, needed only then). Both ranks get
    /// identical bits; out may equal partial or resid. Enqueued on `s`.
    pub fn reduce_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, resid: Option<DevPtr>, n: usize, scratch: DevPtr) -> Result<()> {
        if n % 4 != 0 {
            bail!("reduce_f32: n = {n} not a multiple of 4");
        }
        self.reduce_to_f32(s, partial, out, resid, n, scratch, false)
    }

    /// `reduce_f32` for bf16 partials (half the fabric bytes; n % 8 == 0): out f32 = f32(p0) + f32(p1) [+ resid].
    /// `scratch`: bf16 room for 2 n (NCCL path only).
    pub fn reduce_bf16_to_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, resid: Option<DevPtr>, n: usize, scratch: DevPtr) -> Result<()> {
        if n % 8 != 0 {
            bail!("reduce_bf16_to_f32: n = {n} not a multiple of 8");
        }
        self.reduce_to_f32(s, partial, out, resid, n, scratch, true)
    }

    /// the pipelined RoCE `reduce_f32` / `reduce_bf16_to_f32` (no resid) with the sum written as bf16 to out16
    /// [n] (cvt.rn of the f32 sum: the same bits as rounding `reduce_*`'s f32 out). Only where the pipelined path takes
    /// the exchange: Ok(false) (nothing enqueued) otherwise, and the caller does the f32 one. bf16in: out16 may equal
    /// partial; f32 partials: out16 must not overlap partial.
    pub fn reduce_to_bf16_chunked(&self, s: &Stream, partial: DevPtr, out16: DevPtr, n: usize, bf16in: bool) -> Result<bool> {
        let esz = if bf16in { 2 } else { 4 };
        if n % 8 != 0 {
            return Ok(false);
        }
        match &self.roce {
            Some(r) if self.use_roce && self.chunk_min > 0 && n * esz >= self.chunk_min && n * esz <= r.layout.slot => unsafe {
                let bytes = n * esz;
                let cb = bytes.div_ceil(roce::MAX_CHUNKS).max(self.chunk_bytes).div_ceil(4096) * 4096;
                let k = if bf16in { &self.k_gather_sum16_chunked_o16 } else { &self.k_gather_sum_f32_chunked_o16 };
                s.launch(
                    k,
                    self.chunk_grid,
                    256,
                    0,
                    (partial, out16, DevPtr(0), (bytes / 16) as u32, self.rank, r.region_ptr(), r.layout.slot as u32,
                     r.counters.ptr(), self.spin_limit, 3u32, (cb / 16) as u32, r.nqp()),
                )?;
                Ok(true)
            },
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce_to_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, resid: Option<DevPtr>, n: usize, scratch: DevPtr, bf16in: bool) -> Result<()> {
        let esz = if bf16in { 2 } else { 4 };
        let resid = resid.unwrap_or(DevPtr(0));
        match &self.roce {
            Some(r) if self.use_roce && self.chunk_min > 0 && n * esz >= self.chunk_min && n * esz <= r.layout.slot => unsafe {
                // pipelined: chunks of >= CHUNK_BYTES (at most MAX_CHUNKS of them), grid class 3
                let bytes = n * esz;
                let cb = bytes.div_ceil(roce::MAX_CHUNKS).max(self.chunk_bytes).div_ceil(4096) * 4096;
                let k = if bf16in { &self.k_gather_sum16_f32_chunked } else { &self.k_gather_sum_f32_chunked };
                s.launch(
                    k,
                    self.chunk_grid,
                    256,
                    0,
                    (partial, out, resid, (bytes / 16) as u32, self.rank, r.region_ptr(), r.layout.slot as u32, r.counters.ptr(),
                     self.spin_limit, 3u32, (cb / 16) as u32, r.nqp()),
                )?;
            },
            Some(r) if self.use_roce && n * esz <= r.layout.slot => unsafe {
                let (blocks, klass) = exchange_grid(n * esz);
                let (k, packs) = if bf16in { (&self.k_gather_sum16_f32, n / 8) } else { (&self.k_gather_sum_f32, n / 4) };
                s.launch(
                    k,
                    blocks,
                    256,
                    0,
                    (partial, out, resid, packs as u32, self.rank, r.region_ptr(), r.layout.slot as u32, r.counters.ptr(),
                     self.spin_limit, klass, r.split_min),
                )?;
            },
            _ => unsafe {
                if scratch.is_null() {
                    bail!("reduce_to_f32: the NCCL path needs scratch for both ranks' partials");
                }
                let dt = if bf16in { DataType::Bf16 } else { DataType::F32 };
                self.nccl.all_gather(self.comm, partial.0, scratch.0, n, dt, s.raw() as nccl::CuStream)?;
                s.launch(&self.k_sum_halves_f32, (n as u32).div_ceil(256).min(1024), 256, 0, (scratch, out, resid, n as u32, bf16in as u32))?;
            },
        }
        Ok(())
    }

    /// The send slot for producers that write their f32 partial into it themselves (fe-exl3 `Linear::forward_presend`,
    /// fe-moe `MoeLayer::forward_presend`), when the RoCE path is up and `bytes` fit a slot; the exchange is then finished
    /// by `presend_sum_f32` (no staging copy). Every exchange of the fabric shares the device epoch: presend and plain ones
    /// mix freely, in the same order on both ranks, on one stream.
    pub fn presend(&self, bytes: usize) -> Option<fe_exl3::linear::Presend> {
        match &self.roce {
            Some(r) if self.use_roce && bytes <= r.layout.slot => Some(fe_exl3::linear::Presend {
                region: r.region_ptr(),
                slot_bytes: r.layout.slot as u32,
                epoch: r.counters.ptr(),
            }),
            _ => None,
        }
    }

    /// Finish an exchange whose f32 partial [n] a producer wrote into the send slot (`presend`): ring, wait for the peer,
    /// out (f32 [n]) = rank 0's partial + rank 1's [+ resid] (the bits of `reduce_f32` / `all_reduce_sum`), advance the
    /// epoch. Launched right after the producer on the same stream.
    pub fn presend_sum_f32(&self, s: &Stream, out: DevPtr, resid: Option<DevPtr>, n: usize) -> Result<()> {
        let r = match &self.roce {
            Some(r) if self.use_roce && n * 4 <= r.layout.slot && n % 4 == 0 => r,
            _ => bail!("presend_sum_f32: {n} f32 do not fit the RoCE slot (or RoCE is off)"),
        };
        self.check()?;
        let (blocks, klass) = exchange_grid(n * 4);
        unsafe {
            s.launch(
                &self.k_presend_sum_f32,
                blocks,
                256,
                0,
                (out, resid.unwrap_or(DevPtr(0)), (n / 4) as u32, self.rank, r.region_ptr(), r.layout.slot as u32, r.counters.ptr(),
                 self.spin_limit, klass, r.split_min),
            )?;
        }
        Ok(())
    }

    /// Prompt-row reduction of bf16 partials: x = bf16(x + bf16(p0 + p1)) (NCCL bf16 all-reduce of `partial`
    /// in place, then the add). `n` even.
    pub fn reduce_add_bf16(&self, s: &Stream, partial: DevPtr, x: DevPtr, n: usize) -> Result<()> {
        unsafe {
            self.nccl.all_reduce_sum(self.comm, partial.0, partial.0, n, DataType::Bf16, s.raw() as nccl::CuStream)?;
            let pairs = (n / 2) as u32;
            s.launch(&self.k_add, pairs.div_ceil(256).min(1024), 256, 0, (x, partial, pairs))?;
        }
        Ok(())
    }

    /// Vocabulary-parallel logits: every rank's [rows][half] bf16 block -> [rows][2 * half] on both ranks.
    /// `scratch`: bf16 room for 2 * rows * half. `half` % 8 == 0.
    pub fn gather_halves(&self, s: &Stream, mine: DevPtr, out: DevPtr, scratch: DevPtr, rows: usize, half: usize) -> Result<()> {
        unsafe {
            self.nccl.all_gather(self.comm, mine.0, scratch.0, rows * half, DataType::Bf16, s.raw() as nccl::CuStream)?;
            s.launch(&self.k_interleave, ((half as u32).div_ceil(2048), rows as u32, 2), 256, 0, (out, scratch, rows as u32, half as u32))?;
        }
        Ok(())
    }

    /// The RoCE path's error state (call after a synchronize that read a reduction).
    pub fn check(&self) -> Result<()> {
        match &self.roce {
            Some(r) => r.check(),
            None => Ok(()),
        }
    }

    pub fn nccl_version(&self) -> i32 {
        self.nccl.version
    }

    /// recv = send summed over the ranks (in place when equal), `count` elements, enqueued on `s`. After
    /// `enable_roce`, f32 sums of up to the slot (`allreduce_on_roce`) take the RoCE one-shot exchange: recv = rank 0's
    /// send + rank 1's, one IEEE add of the same two values as NCCL's two-rank sum, so the same bits (fabric-allreduce
    /// checks it on real partials); a timed-out earlier exchange is reported here. Everything else goes to NCCL.
    pub fn all_reduce_sum(&self, s: &Stream, send: DevPtr, recv: DevPtr, count: usize, dt: DataType) -> Result<()> {
        if self.allreduce_on_roce(count, dt) {
            self.check()?;
            return self.reduce_to_f32(s, send, recv, None, count, DevPtr(0), false);
        }
        unsafe { self.nccl.all_reduce_sum(self.comm, send.0, recv.0, count, dt, s.raw() as nccl::CuStream) }
    }

    /// recv = [rank 0's send | rank 1's send], `count` elements a rank, enqueued on `s`.
    pub fn all_gather(&self, s: &Stream, send: DevPtr, recv: DevPtr, count: usize, dt: DataType) -> Result<()> {
        unsafe { self.nccl.all_gather(self.comm, send.0, recv.0, count, dt, s.raw() as nccl::CuStream) }
    }

    /// Host barrier over the bootstrap link.
    pub fn barrier(&mut self) -> Result<()> {
        self.link.send(&[1u8])?;
        self.link.recv()?;
        Ok(())
    }
}

impl Drop for Fabric {
    fn drop(&mut self) {
        self.nccl.destroy(self.comm);
    }
}
