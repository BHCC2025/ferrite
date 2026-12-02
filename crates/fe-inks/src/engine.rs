//! The Inkling-2-Small layer on one rank, `rows` rows at positions pos0.. (a prompt chunk or decode rows) with a K / V
//! cache and short-convolution states per layer (the reference-arithmetic path): attention
//! residual input, norms, the EXL3 projections, Q / rel-state clips, K / V short convolutions and head norms,
//! reference attention with relative bias, sinks and the sliding window, output gate, o_proj (+ the TP reduce),
//! the residual and block states, the MLP residual input, the router and the MoE (through `Hooks::moe`), the MLP
//! convolution. Every intermediate the oracle records is offered to `Hooks::tap` by its oracle name.
use crate::config::InksConfig;
use crate::kern::Kern;
use crate::weights::{AttnLin, KvConv, LayerW};
use anyhow::{ensure, Result};
use fe_cuda::{memcpy_htod, DevPtr, DeviceBuffer, Stream};
use fe_exl3::linear::{Dtype, Workspace};

/// A device tensor offered to the hooks: `rows` rows of `cols` elements, `ld` elements apart. With `heads = Some(h)`
/// the engine row is [h][cols / h] while the oracle stores the tensor head-major ([h][rows][cols / h]).
#[derive(Clone, Copy, Debug)]
pub struct TapView {
    pub p: DevPtr,
    pub f32: bool,
    pub rows: usize,
    pub cols: usize,
    pub ld: usize,
    pub heads: Option<usize>,
}

pub trait Hooks {
    /// An intermediate: compare it, and (forced mode) overwrite it with the reference value.
    fn tap(&mut self, s: &Stream, name: &str, v: TapView) -> Result<()>;
    /// Sum an f32 partial [n] over the ranks (TP); nothing on one rank.
    fn reduce(&mut self, _s: &Stream, _p: DevPtr, _n: usize) -> Result<()> {
        Ok(())
    }
    /// The routed experts of layer `l`: out f32 [rows][hidden] (this rank's partial) from xm bf16 [rows][hidden],
    /// ids i32 / wts f32 [rows][topk].
    #[allow(clippy::too_many_arguments)]
    fn moe(&mut self, s: &Stream, l: usize, xm: DevPtr, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize) -> Result<()>;
    /// `moe` for rows of one family (prompt or decode path whatever the row count); default: `moe`.
    #[allow(clippy::too_many_arguments)]
    fn moe_family(&mut self, s: &Stream, l: usize, xm: DevPtr, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize, _prefill: bool) -> Result<()> {
        self.moe(s, l, xm, ids, wts, out, rows)
    }
}

type B<T> = DeviceBuffer<T>;

/// Rows of one lane in a layer call: `rows` rows at positions pos0.., of the prompt family (`prefill`: the EXL3
/// prompt GEMM and fe-moe's prompt path) or the decode family (the GEMV and fe-moe's grouped decode path) whatever the
/// number of rows in the call, so a row gets the same bits batched with anything or alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    pub lane: usize,
    pub pos0: usize,
    pub rows: usize,
    pub prefill: bool,
}

/// One EXL3 linear over rows of one family: the GEMV (decode family; rows bit-identical to their 1-row calls) or the
/// prompt GEMM (prompt family), never chosen by the row count.
#[allow(clippy::too_many_arguments)]
pub fn lin_family(lin: &fe_exl3::linear::Linear, xk: &fe_exl3::gpu::Kernels, s: &Stream, x: DevPtr, xd: Dtype, y: DevPtr, yd: Dtype, rows: usize,
    ws: &Workspace, prefill: bool) -> Result<()> {
    if prefill {
        lin.forward_prompt(xk, s, x, xd, y, yd, rows as u32, ws)?;
    } else if lin.fuse_rows(rows as u32) && matches!(xd, Dtype::Bf16 | Dtype::F32) {
        lin.forward_fused(s, x, xd, y, yd, rows as u32, ws)?;
    } else {
        lin.forward(xk, s, x, xd, y, yd, rows as u32, ws)?;
    }
    Ok(())
}

/// Contiguous row blocks of one family: (first row, rows, prefill).
pub fn family_blocks(segs: &[Seg]) -> Vec<(usize, usize, bool)> {
    let mut v: Vec<(usize, usize, bool)> = Vec::new();
    let mut r = 0;
    for g in segs {
        match v.last_mut() {
            Some(b) if b.2 == g.prefill => b.1 += g.rows,
            _ => v.push((r, g.rows, g.prefill)),
        }
        r += g.rows;
    }
    v
}

/// Rows a speculative (verify) segment takes at most: the convolution states stage that many input rows after their 3.
pub const SPEC_ROWS: usize = 8;

/// Segments a layer call takes at most.
pub const MAX_SEGS: usize = 64;

/// Rows of a segment from which the layer takes the tensor-core attention (when on).
pub const ATTN_TC_MIN_ROWS: usize = 1;

/// INKS_ATTN=tc (key groups of 512) or tc:<gkeys> (a multiple of 64): the tensor-core attention (k-inkm inks_tc.rs);
/// unset or ref: the reference kernels.
pub fn attn_tc_default() -> Option<usize> {
    match std::env::var("INKS_ATTN").as_deref() {
        Ok("tc") => Some(512),
        Ok(v) if v.starts_with("tc:") => v[3..].parse().ok().filter(|g: &usize| *g > 0 && g % 64 == 0),
        _ => None,
    }
}

/// The global layers' K / V format: 6-bit records (INKS_KV=6, the default) or bf16 rows (INKS_KV=16).
pub fn kv6_default() -> bool {
    std::env::var("INKS_KV").map(|v| v != "16" && v != "bf16").unwrap_or(true)
}

/// K or V cache memory of one layer: a plain allocation, or a reserved address range whose memory is mapped as the
/// sequence grows (`KvMem::grow`; the served lanes' full-attention layers, `Engine::lazy`), so a sequence holds only what
/// its positions use. Both cache forms are prefix-contiguous (bf16: slot-major rows; 6-bit: 64-slot chunks).
pub enum KvMem {
    Plain(B<u16>),
    Lazy(fe_cuda::VmBuffer),
}

impl KvMem {
    pub fn ptr(&self) -> DevPtr {
        match self {
            KvMem::Plain(b) => b.ptr(),
            KvMem::Lazy(v) => v.ptr(),
        }
    }
    /// Lazy: map memory for at least `bytes` from the base (plain: nothing to do). Returns the bytes newly mapped.
    pub fn grow(&mut self, bytes: usize) -> Result<usize> {
        match self {
            KvMem::Plain(_) => Ok(0),
            KvMem::Lazy(v) => Ok(v.grow(bytes)?),
        }
    }
    /// The held memory as u16 values (checks).
    pub fn to_vec(&self) -> Result<Vec<u16>> {
        let mut v = vec![0u16; self.held() / 2];
        if !v.is_empty() {
            fe_cuda::memcpy_dtoh(&mut v, self.ptr())?;
        }
        Ok(v)
    }
    /// Bytes of memory held (plain: the allocation; lazy: what is mapped).
    pub fn held(&self) -> usize {
        match self {
            KvMem::Plain(b) => b.len() * 2,
            KvMem::Lazy(v) => v.mapped(),
        }
    }
}

/// Bytes of a layer's K (or V) cache that hold positions [0, n) (this rank): bf16 rows, or whole 64-slot 6-bit chunks.
pub fn kv_prefix_bytes(st: &LayerState, kl: usize, kw: usize, n: usize) -> usize {
    if st.kv6 { n.div_ceil(64) * 64 * kl * 104 } else { n * kw * 2 }
}

/// Per-layer state of one sequence: the K / V cache (this rank's KV heads; full attention: `ctx` slots, sliding: a
/// ring of window + chunk slots) and the short-convolution states [3][channels]. With `kv6` (full-attention layers
/// under INKS_KV=6) k / v hold 6-bit records (k-inkm inks_kv_store6) instead of bf16 rows, and ring is a multiple of 64.
pub struct LayerState {
    pub k: KvMem,
    pub v: KvMem,
    pub ring: usize,
    pub kv6: bool,
    pub st_k: B<f32>,
    pub st_v: B<f32>,
    pub st_a: B<f32>,
    pub st_m: B<f32>,
}

/// Scratch of one rank for up to `cap` rows.
pub struct Engine {
    pub c: InksConfig,
    pub rank: usize,
    pub world: usize,
    pub k: Kern,
    pub xk: fe_exl3::gpu::Kernels,
    pub s: Stream,
    pub cap: usize,
    /// position of each segment's first row (one u32 a segment), written by `set_segments`
    posv: B<u32>,
    segs: Vec<Seg>,
    ones: B<u16>,
    ai: B<f32>,
    xq: B<u16>,
    xk_: B<u16>,
    xv: B<u16>,
    qkv: B<u16>,
    kl: B<u16>,
    vl: B<u16>,
    qb: B<u16>,
    rl: B<u16>,
    rs: B<u16>,
    sink: B<u16>,
    dw: B<u16>,
    kc: B<u16>,
    vc: B<u16>,
    kf: B<u16>,
    vf: B<u16>,
    att: B<u16>,
    projt: B<u16>,
    obuf: B<f32>,
    astat: B<f32>,
    /// tensor-core attention (key groups of this many keys), INKS_ATTN=tc[:gkeys]; None: the reference kernels
    pub attn_tc: Option<usize>,
    /// KL checks only: INKS_ATTN_DECODE=tc also runs decode segments through the tensor-core attention (with INKS_ATTN=tc);
    /// the served rule is tc for prefill segments only
    pub attn_tc_decode: bool,
    /// INKS_ATTN_DECODE=tcg: decode rows through tc on the full-attention (global) layers only, the reference decode
    /// attention on the sliding layers (with INKS_ATTN=tc); implies attn_tc_decode
    pub attn_tc_decode_global: bool,
    /// OPTION, off by default: INKS_ATTN=flash, the flash-style single pass (not the reference arithmetic)
    pub attn_flash: bool,
    o2: B<u16>,
    af: B<f32>,
    ab: B<u16>,
    ac: B<u16>,
    r: B<f32>,
    mi: B<f32>,
    xm: B<u16>,
    logits: B<f32>,
    ids: B<i32>,
    wts: B<f32>,
    moe: B<f32>,
    mo: B<u16>,
    mc: B<u16>,
    /// per lane, per layer: K / V cache and convolution states
    pub lanes: Vec<Vec<LayerState>>,
    /// context capacity (positions)
    pub ctx: usize,
    /// lanes map their full-attention K / V as they grow (`new_with`)
    pub lazy: bool,
    /// when Some: per-stage wall times (ms) summed over calls, each stage synced at its end
    pub stages: std::cell::RefCell<Option<Vec<(&'static str, f64)>>>,
    t_mark: std::cell::Cell<std::time::Instant>,
    /// the next layer calls are speculative (verify rows of a draft): the convolutions stage their rows instead of updating
    /// the states (see `rollback`); every segment at most SPEC_ROWS rows
    pub spec: bool,
}

impl Engine {
    /// `cap` rows a call, `ctx` positions of context.
    pub fn new(c: InksConfig, rank: usize, world: usize, cap: usize, ctx: usize) -> Result<Engine> {
        Self::new_with(c, rank, world, cap, ctx, false)
    }

    /// `new`; `lazy`: every lane's full-attention K / V reserves `ctx` positions of address space and maps memory as the
    /// lane grows (`KvMem::Lazy`; serving).
    pub fn new_with(c: InksConfig, rank: usize, world: usize, cap: usize, ctx: usize, lazy: bool) -> Result<Engine> {
        let t = &c.text;
        ensure!(rank < world && t.q_heads % world == 0 && t.kv_heads % world == 0, "rank {rank} of {world}");
        let (d, hl, kl) = (t.hidden, t.q_heads / world, t.kv_heads / world);
        let (qw, kw, rw) = (hl * t.head_dim, kl * t.head_dim, hl * t.d_rel);
        let z16 = |n: usize| B::<u16>::alloc(n.max(1));
        let states = Self::alloc_states(&c, world, cap, ctx, lazy)?;
        let z32 = |n: usize| B::<f32>::alloc(n.max(1));
        let e = Engine {
            posv: B::from_slice(&[0u32; MAX_SEGS])?,
            segs: vec![Seg { lane: 0, pos0: 0, rows: 0, prefill: true }],

            ones: B::from_slice(&vec![0x3f80u16; kw])?,
            ai: z32(cap * 3 * d)?,
            xq: z16(cap * d)?,
            xk_: z16(cap * d)?,
            xv: z16(cap * d)?,
            qkv: z16(cap * (2 * qw + 2 * kw))?,
            kl: z16(cap * kw)?,
            vl: z16(cap * kw)?,
            qb: z16(cap * qw)?,
            rl: z16(cap * rw)?,
            rs: z16(cap * rw)?,
            sink: z16(cap * hl)?,
            dw: z16(cap * kl * 4)?,
            kc: z16(cap * kw)?,
            vc: z16(cap * kw)?,
            kf: z16(cap * kw)?,
            vf: z16(cap * kw)?,
            att: z16(cap * qw)?,
            projt: z16(t.rel_extent * 16)?,
            obuf: B::<f32>::alloc(cap * qw)?,
            astat: B::<f32>::alloc(cap * hl * 2)?,
            attn_tc: attn_tc_default(),
            attn_flash: std::env::var("INKS_ATTN").as_deref() == Ok("flash"),
            attn_tc_decode: matches!(std::env::var("INKS_ATTN_DECODE").as_deref(), Ok("tc") | Ok("tcg")),
            attn_tc_decode_global: std::env::var("INKS_ATTN_DECODE").as_deref() == Ok("tcg"),
            o2: z16(cap * qw)?,
            af: z32(cap * d)?,
            ab: z16(cap * d)?,
            ac: z16(cap * d)?,
            r: z32(cap * d)?,
            mi: z32(cap * d)?,
            xm: z16(cap * d)?,
            logits: z32(cap * t.experts)?,
            ids: B::<i32>::alloc(cap * t.topk)?,
            wts: z32(cap * t.topk)?,
            moe: z32(cap * d)?,
            mo: z16(cap * d)?,
            mc: z16(cap * d)?,
            lanes: vec![states],
            ctx,
            lazy,
            stages: std::cell::RefCell::new(None),
            t_mark: std::cell::Cell::new(std::time::Instant::now()),
            spec: false,
            k: Kern::load()?,
            xk: fe_exl3::gpu::Kernels::load()?,
            s: Stream::new()?,
            cap,
            c,
            rank,
            world,
        };
        if let Some(gk) = e.attn_tc {
            e.k.pin_gkeys(gk);
        }
        Ok(e)
    }

    /// Workspace for the layer's EXL3 linears at `cap` rows.
    pub fn workspace(&self, lw: &LayerW) -> Result<Workspace> {
        Workspace::new(&lw.linears(), self.cap as u32)
    }

    fn mark(&self, name: &'static str) -> Result<()> {
        let mut g = self.stages.borrow_mut();
        let Some(v) = g.as_mut() else { return Ok(()) };
        self.s.sync()?;
        let now = std::time::Instant::now();
        let ms = (now - self.t_mark.get()).as_secs_f64() * 1e3;
        self.t_mark.set(now);
        match v.iter_mut().find(|x| x.0 == name) {
            Some(x) => x.1 += ms,
            None => v.push((name, ms)),
        }
        Ok(())
    }

    /// One lane's per-layer states for `ctx` positions (the sliding rings hold window + cap slots).
    pub fn alloc_states(c: &InksConfig, world: usize, cap: usize, ctx: usize, lazy: bool) -> Result<Vec<LayerState>> {
        let t = &c.text;
        let (d, kl) = (t.hidden, t.kv_heads / world);
        let kw = kl * t.head_dim;
        (0..t.layers)
            .map(|l| -> Result<LayerState> {
                let kv6 = t.is_global(l) && kv6_default();
                let ring = if t.is_global(l) { if kv6 { ctx.next_multiple_of(64) } else { ctx } } else { ctx.min(t.window + cap) };
                // 6-bit: 104 bytes a (slot, kv head) = 52 u16
                let slot_u16 = if kv6 { kl * 52 } else { kw };
                let kv = || -> Result<KvMem> {
                    Ok(if t.is_global(l) && lazy { KvMem::Lazy(fe_cuda::VmBuffer::reserve(ring * slot_u16 * 2, 0)?) } else { KvMem::Plain(B::alloc(ring * slot_u16)?) })
                };
                Ok(LayerState {
                    k: kv()?,
                    v: kv()?,
                    ring,
                    kv6,
                    st_k: B::zeroed((3 + SPEC_ROWS) * kw)?,
                    st_v: B::zeroed((3 + SPEC_ROWS) * kw)?,
                    st_a: B::zeroed((3 + SPEC_ROWS) * d)?,
                    st_m: B::zeroed((3 + SPEC_ROWS) * d)?,
                })
            })
            .collect::<Result<Vec<_>>>()
    }

    /// Add a lane (its own caches and convolution states); returns its index.
    pub fn add_lane(&mut self) -> Result<usize> {
        let st = Self::alloc_states(&self.c, self.world, self.cap, self.ctx, self.lazy)?;
        self.lanes.push(st);
        Ok(self.lanes.len() - 1)
    }

    /// Set the row segments of the next layer calls (one lane each, rows in order) and upload their positions once.
    pub fn set_segments(&mut self, segs: &[Seg]) -> Result<()> {
        ensure!(!segs.is_empty() && segs.len() <= MAX_SEGS, "{} segments", segs.len());
        let rows: usize = segs.iter().map(|g| g.rows).sum();
        ensure!(rows <= self.cap, "{rows} rows, capacity {}", self.cap);
        for g in segs {
            ensure!(g.lane < self.lanes.len(), "lane {} of {}", g.lane, self.lanes.len());
            ensure!(g.rows > 0 && g.pos0 + g.rows <= self.ctx, "lane {}: positions {}+{} beyond the context {}", g.lane, g.pos0, g.rows, self.ctx);
            ensure!(!self.spec || g.rows <= SPEC_ROWS, "speculative segment of {} rows (at most {SPEC_ROWS})", g.rows);
        }
        let mut lanes: Vec<usize> = segs.iter().map(|g| g.lane).collect();
        lanes.sort();
        lanes.dedup();
        ensure!(lanes.len() == segs.len(), "a lane twice in one call");
        self.s.sync()?;
        memcpy_htod(self.posv.ptr(), &segs.iter().map(|g| g.pos0 as u32).collect::<Vec<_>>())?;
        self.segs = segs.to_vec();
        Ok(())
    }

    /// Do decode rows of a layer (`global`: a full-attention layer) take the tensor-core attention? INKS_ATTN=tc with
    /// INKS_ATTN_DECODE=tc (every layer) or tcg (the full-attention layers only); otherwise the reference decode attention.
    pub fn tc_decode_layer(&self, global: bool) -> bool {
        self.attn_tc.is_some() && self.attn_tc_decode && (global || !self.attn_tc_decode_global)
    }

    /// A new sequence on every lane: every layer's convolution states to zero (the caches are overwritten as positions arrive).
    pub fn reset(&mut self) -> Result<()> {
        self.s.sync()?;
        for lane in 0..self.lanes.len() {
            self.reset_lane(lane)?;
        }
        Ok(())
    }

    /// After a speculative call on `lane` (`spec`): keep its first `keep` rows (1..=rows). The convolution states become the
    /// last 3 rows of [state rows 0..3, the first `keep` staged rows], i.e. rows keep..keep + 3 of the [3 + rows] buffer. The
    /// K / V caches need nothing: the global ones are position-indexed and the sliding rings (window + cap slots) are never
    /// read at a rejected row's slot before it is written again. Stream-ordered.
    pub fn rollback(&mut self, lane: usize, keep: usize) -> Result<()> {
        ensure!((1..=SPEC_ROWS).contains(&keep), "rollback keeping {keep} rows");
        let s = &self.s;
        for st in &self.lanes[lane] {
            for b in [&st.st_k, &st.st_v, &st.st_a, &st.st_m] {
                let c = b.len() / (3 + SPEC_ROWS);
                for j in 0..3 {
                    s.memcpy_dtod(b.ptr().add::<f32>(j * c), b.ptr().add::<f32>((keep + j) * c), c * 4)?;
                }
            }
        }
        Ok(())
    }

    /// A new sequence on `lane`.
    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        self.s.sync()?;
        for st in &self.lanes[lane] {
            for b in [&st.st_k, &st.st_v, &st.st_a, &st.st_m] {
                memcpy_htod(b.ptr(), &vec![0f32; b.len()])?;
            }
        }
        Ok(())
    }

    /// One layer over `rows` rows at positions pos0.. of the current sequence. `h` bf16 [rows][hidden] is the layer
    /// input; `blocks` bf16 [16][cap][hidden] holds the rows' `nb` block states before this layer (a boundary layer,
    /// l % block_layers == 0, adds `h` as block `nb`); `out` bf16 [rows][hidden]. Returns the block count after.
    /// (Lane 0; sets the one segment itself.)
    #[allow(clippy::too_many_arguments)]
    pub fn layer(&mut self, lw: &LayerW, ws: &Workspace, h: DevPtr, blocks: DevPtr, nb: usize, out: DevPtr, rows: usize, pos0: usize,
        hk: &mut dyn Hooks) -> Result<usize> {
        self.set_segments(&[Seg { lane: 0, pos0, rows, prefill: rows > fe_exl3::linear::Linear::prompt_rows() as usize }])?;
        self.layer_segs(lw, ws, h, blocks, nb, out, hk)
    }

    /// One layer over the rows of the segments set by `set_segments` (each at its lane's positions, rows of all
    /// segments contiguous in h / out / blocks). The projections, norms, router and experts run once over all rows;
    /// the position-dependent steps (q / rel log scaling, short convolutions, K / V store, attention) per segment.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_segs(&mut self, lw: &LayerW, ws: &Workspace, h: DevPtr, blocks: DevPtr, nb: usize, out: DevPtr,
        hk: &mut dyn Hooks) -> Result<usize> {
        let t = &self.c.text;
        let rows: usize = self.segs.iter().map(|g| g.rows).sum();
        // (segment, first row)
        let fams = family_blocks(&self.segs);
        let segs: Vec<(Seg, usize)> = self.segs.iter().scan(0usize, |r, g| {
            let at = *r;
            *r += g.rows;
            Some((*g, at))
        }).collect();
        let (d, l, g) = (t.hidden, lw.l, lw.global);
        let (hl, kl) = (t.q_heads / self.world, t.kv_heads / self.world);
        let (dh, qw, kw, rw) = (t.head_dim, hl * t.head_dim, kl * t.head_dim, hl * t.d_rel);
        let (k, s) = (&self.k, &self.s);
        let pre = format!("L{l:02}.");
        let tv = |p: DevPtr, f32: bool, cols: usize, ld: usize, heads: Option<usize>| TapView { p, f32, rows, cols, ld, heads };
        let bstride = self.cap * d;
        let boundary = l % t.block_layers == 0;
        self.mark("start")?;
        // 1. attention input
        let nq = if g { 3 } else { 1 };
        if let Some(q) = &lw.attn_q {
            k.blockres(s, self.ai.ptr(), blocks, bstride, nb, h, false, d, q.ptr(), nq, d, rows)?;
            for j in 0..nq {
                hk.tap(s, &format!("{pre}attn_res_out{j}"), tv(self.ai.ptr().add::<f32>(j * d), true, d, nq * d, None))?;
            }
        } else {
            ensure!(!g && l == 0, "layer {l} without attention queries");
        }
        let src = |j: usize| -> (DevPtr, bool, usize) {
            if lw.attn_q.is_some() { (self.ai.ptr().add::<f32>(j * d), true, nq * d) } else { (h, false, d) }
        };
        let (a0, f0, ld0) = src(0);
        k.rms(s, self.xq.ptr(), d, a0, f0, ld0, lw.norms[0].ptr(), d, rows)?;
        let (xk, xv) = if g {
            let (a1, f1, ld1) = src(1);
            let (a2, f2, ld2) = src(2);
            k.rms(s, self.xk_.ptr(), d, a1, f1, ld1, lw.norms[1].ptr(), d, rows)?;
            k.rms(s, self.xv.ptr(), d, a2, f2, ld2, lw.norms[2].ptr(), d, rows)?;
            (self.xk_.ptr(), self.xv.ptr())
        } else {
            (self.xq.ptr(), self.xq.ptr())
        };
        hk.tap(s, &format!("{pre}sa_in_q"), tv(self.xq.ptr(), false, d, d, None))?;
        hk.tap(s, &format!("{pre}sa_in_key"), tv(xk, false, d, d, None))?;
        hk.tap(s, &format!("{pre}sa_in_value"), tv(xv, false, d, d, None))?;
        self.mark("attn input (BAR + norms)")?;
        // 2. projections: (q, gate, k, v) with their row strides
        let (qp, gp, ldqg, kp, vp, ldkv) = match &lw.attn {
            AttnLin::Fused(f) => {
                for &(r0, n, pf) in &fams {
                    lin_family(f, &self.xk, s, self.xq.ptr().add::<u16>(r0 * d), Dtype::Bf16, self.qkv.ptr().add::<u16>(r0 * f.n as usize), Dtype::Bf16, n, ws, pf)?;
                }
                let ld = 2 * qw + 2 * kw;
                let q = self.qkv.ptr();
                (q, q.add::<u16>(qw), ld, q.add::<u16>(2 * qw), q.add::<u16>(2 * qw + kw), ld)
            }
            AttnLin::Split { qg, k: wk, v: wv } => {
                for &(r0, n, pf) in &fams {
                    lin_family(qg, &self.xk, s, self.xq.ptr().add::<u16>(r0 * d), Dtype::Bf16, self.qkv.ptr().add::<u16>(r0 * qg.n as usize), Dtype::Bf16, n, ws, pf)?;
                    lin_family(wk, &self.xk, s, xk.add::<u16>(r0 * d), Dtype::Bf16, self.kl.ptr().add::<u16>(r0 * kw), Dtype::Bf16, n, ws, pf)?;
                    lin_family(wv, &self.xk, s, xv.add::<u16>(r0 * d), Dtype::Bf16, self.vl.ptr().add::<u16>(r0 * kw), Dtype::Bf16, n, ws, pf)?;
                }
                let q = self.qkv.ptr();
                (q, q.add::<u16>(qw), 2 * qw, self.kl.ptr(), self.vl.ptr(), kw)
            }
        };
        self.mark("q/g/k/v EXL3")?;
        hk.tap(s, &format!("{pre}q_lin"), tv(qp, false, qw, ldqg, None))?;
        hk.tap(s, &format!("{pre}o_gate_logits"), tv(gp, false, qw, ldqg, None))?;
        hk.tap(s, &format!("{pre}k_lin"), tv(kp, false, kw, ldkv, None))?;
        hk.tap(s, &format!("{pre}v_lin"), tv(vp, false, kw, ldkv, None))?;
        // 3. q, rel states, sinks
        let (nf, al) = (t.log_scaling_n_floor as f32, t.log_scaling_alpha as f32);
        for (i, (sg, r0)) in segs.iter().enumerate() {
            k.headclip(s, self.qb.ptr().add::<u16>(r0 * qw), qp.add::<u16>(r0 * ldqg), ldqg, lw.qscale.ptr(), hl, dh, t.qk_clip as f32, g,
                self.posv.ptr().add::<u32>(i), sg.rows, nf, al)?;
        }
        hk.tap(s, &format!("{pre}q"), tv(self.qb.ptr(), false, qw, qw, Some(hl)))?;
        k.gemm(s, self.rl.ptr(), rw, false, self.xq.ptr(), d, lw.wr.ptr(), rows, rw, d)?;
        hk.tap(s, &format!("{pre}rel_lin"), tv(self.rl.ptr(), false, rw, rw, None))?;
        for (i, (sg, r0)) in segs.iter().enumerate() {
            k.headclip(s, self.rs.ptr().add::<u16>(r0 * rw), self.rl.ptr().add::<u16>(r0 * rw), rw, lw.rscale.ptr(), hl, t.d_rel, t.rel_clip as f32,
                g, self.posv.ptr().add::<u32>(i), sg.rows, nf, al)?;
        }
        hk.tap(s, &format!("{pre}rel_states"), tv(self.rs.ptr(), false, rw, rw, None))?;
        k.gemm(s, self.sink.ptr(), hl, false, self.xq.ptr(), d, lw.sink.ptr(), rows, hl, d)?;
        hk.tap(s, &format!("{pre}sink"), tv(self.sink.ptr(), false, hl, hl, None))?;
        // 4. k / v: short convolution, then the head norms (k: L2 clip, v: RMS without weight)
        match &lw.kv {
            KvConv::Static { k: wk, v: wv } => {
                for (sg, r0) in &segs {
                    let st = &self.lanes[sg.lane][l];
                    k.sconv(s, self.kc.ptr().add::<u16>(r0 * kw), kw, kp.add::<u16>(r0 * ldkv), ldkv, wk.ptr(), st.st_k.ptr(), sg.rows, kw, self.spec)?;
                    k.sconv(s, self.vc.ptr().add::<u16>(r0 * kw), kw, vp.add::<u16>(r0 * ldkv), ldkv, wv.ptr(), st.st_v.ptr(), sg.rows, kw, self.spec)?;
                }
            }
            KvConv::Dyn { kstat, vstat, kwp, vwp } => {
                k.gemm(s, self.dw.ptr(), kl * 4, false, xk, d, kwp.ptr(), rows, kl * 4, d)?;
                for (sg, r0) in &segs {
                    let st = &self.lanes[sg.lane][l];
                    k.sconv_dyn(s, self.kc.ptr().add::<u16>(r0 * kw), kw, kp.add::<u16>(r0 * ldkv), ldkv, kstat.ptr(), self.dw.ptr().add::<u16>(r0 * kl * 4),
                        kl * 4, st.st_k.ptr(), sg.rows, kw, self.spec)?;
                }
                k.gemm(s, self.dw.ptr(), kl * 4, false, xv, d, vwp.ptr(), rows, kl * 4, d)?;
                for (sg, r0) in &segs {
                    let st = &self.lanes[sg.lane][l];
                    k.sconv_dyn(s, self.vc.ptr().add::<u16>(r0 * kw), kw, vp.add::<u16>(r0 * ldkv), ldkv, vstat.ptr(), self.dw.ptr().add::<u16>(r0 * kl * 4),
                        kl * 4, st.st_v.ptr(), sg.rows, kw, self.spec)?;
                }
            }
        }
        hk.tap(s, &format!("{pre}k_conv"), tv(self.kc.ptr(), false, kw, kw, None))?;
        hk.tap(s, &format!("{pre}v_conv"), tv(self.vc.ptr(), false, kw, kw, None))?;
        k.headclip(s, self.kf.ptr(), self.kc.ptr(), kw, self.ones.ptr(), kl, dh, t.qk_clip as f32, false, self.posv.ptr(), rows, nf, al)?;
        k.rms(s, self.vf.ptr(), dh, self.vc.ptr(), false, dh, DevPtr(0), dh, rows * kl)?;
        hk.tap(s, &format!("{pre}k"), tv(self.kf.ptr(), false, kw, kw, Some(kl)))?;
        hk.tap(s, &format!("{pre}v"), tv(self.vf.ptr(), false, kw, kw, Some(kl)))?;
        self.mark("clips, wr/sink GEMMs, K/V convs + norms")?;
        for (sg, r0) in &segs {
            let st = &self.lanes[sg.lane][l];
            let (kf, vf) = (self.kf.ptr().add::<u16>(r0 * kw), self.vf.ptr().add::<u16>(r0 * kw));
            if st.kv6 {
                k.kv_store6(s, st.k.ptr(), kf, kl, sg.pos0, st.ring, sg.rows)?;
                k.kv_store6(s, st.v.ptr(), vf, kl, sg.pos0, st.ring, sg.rows)?;
            } else {
                k.kv_store(s, st.k.ptr(), kf, kw, sg.pos0, st.ring, sg.rows)?;
                k.kv_store(s, st.v.ptr(), vf, kw, sg.pos0, st.ring, sg.rows)?;
            }
        }
        // 5. attention, output gate, o_proj (+ reduce), attention convolution
        let window = if g { 0 } else { t.window };
        let mut projt_done = false;
        for (sg, r0) in &segs {
            let st = &self.lanes[sg.lane][l];
            let (o, q, r, sk) = (self.att.ptr().add::<u16>(r0 * qw), self.qb.ptr().add::<u16>(r0 * qw), self.rs.ptr().add::<u16>(r0 * rw),
                self.sink.ptr().add::<u16>(r0 * hl));
            // the attention family follows the segment's: the tensor-core / flash forms (INKS_ATTN) for prefill segments
            // only; decode segments keep the reference decode attention (the bits of the decode path), whether the pass
            // is all decode or mixed with another lane's prefill
            if self.attn_flash && sg.prefill {
                if !projt_done {
                    k.proj_t(s, self.projt.ptr(), lw.proj.ptr(), t.rel_extent)?;
                    projt_done = true;
                }
                k.attn_tcf(s, o, q, st.k.ptr(), st.v.ptr(), r, self.projt.ptr(), sk, hl, kl, t.rel_extent, window, sg.pos0, st.ring, sg.rows, st.kv6)?;
            } else if let Some(gk) = self.attn_tc.filter(|_| (sg.prefill || self.tc_decode_layer(g)) && sg.rows >= ATTN_TC_MIN_ROWS) {
                if !projt_done {
                    k.proj_t(s, self.projt.ptr(), lw.proj.ptr(), t.rel_extent)?;
                    projt_done = true;
                }
                k.attn_tc(s, o, self.astat.ptr().add::<f32>(r0 * hl * 2), self.obuf.ptr(), q, st.k.ptr(), st.v.ptr(), r, self.projt.ptr(), sk, hl, kl, t.rel_extent, window, sg.pos0, st.ring,
                    sg.rows, gk, st.kv6)?;
            } else if st.kv6 {
                k.attn_cache6(s, o, q, st.k.ptr(), st.v.ptr(), r, lw.proj.ptr(), sk, hl, kl, t.rel_extent, window, sg.pos0, st.ring, sg.rows)?;
            } else {
                k.attn_cache(s, o, q, st.k.ptr(), st.v.ptr(), r, lw.proj.ptr(), sk, hl, kl, t.rel_extent, window, sg.pos0, st.ring, sg.rows)?;
            }
        }
        self.mark("attention")?;
        hk.tap(s, &format!("{pre}attn_pre_o"), tv(self.att.ptr(), false, qw, qw, None))?;
        k.gate_mul(s, self.o2.ptr(), self.att.ptr(), gp, ldqg, qw, rows)?;
        for &(r0, n, pf) in &fams {
            lin_family(&lw.wo, &self.xk, s, self.o2.ptr().add::<u16>(r0 * qw), Dtype::Bf16, self.af.ptr().add::<f32>(r0 * d), Dtype::F32, n, ws, pf)?;
        }
        self.mark("gate + wo EXL3")?;
        hk.reduce(s, self.af.ptr(), rows * d)?;
        self.mark("all-reduce 1")?;
        k.to_bf16(s, self.ab.ptr(), self.af.ptr(), rows * d)?;
        hk.tap(s, &format!("{pre}attn_out"), tv(self.ab.ptr(), false, d, d, None))?;
        for (sg, r0) in &segs {
            let st = &self.lanes[sg.lane][l];
            k.sconv(s, self.ac.ptr().add::<u16>(r0 * d), d, self.ab.ptr().add::<u16>(r0 * d), d, lw.aconv.ptr(), st.st_a.ptr(), sg.rows, d, self.spec)?;
        }
        hk.tap(s, &format!("{pre}attn_conv"), tv(self.ac.ptr(), false, d, d, None))?;
        // 6. residual and block states (a boundary layer starts a new block: its input becomes a block state)
        let mut nb = nb;
        if boundary {
            // stream-ordered on the engine stream: a copy on the legacy NULL stream (as before) is not waited for by this
            // non-blocking stream, so the MLP blockres below could read the new block before the copy landed
            s.memcpy_dtod(blocks.add::<u16>(nb * bstride), h, rows * d * 2)?;
            nb += 1;
        }
        k.resid(s, self.r.ptr(), h, self.ac.ptr(), !boundary, rows * d)?;
        // 7. MLP input, router, experts, MLP convolution, output
        k.blockres(s, self.mi.ptr(), blocks, bstride, nb, self.r.ptr(), true, d, lw.mlp_q.ptr(), 1, d, rows)?;
        hk.tap(s, &format!("{pre}mlp_res_out"), tv(self.mi.ptr(), true, d, d, None))?;
        k.rms(s, self.xm.ptr(), d, self.mi.ptr(), true, d, lw.mlp_norm.ptr(), d, rows)?;
        hk.tap(s, &format!("{pre}moe_in"), tv(self.xm.ptr(), false, d, d, None))?;
        k.gemm(s, self.logits.ptr(), t.experts, true, self.xm.ptr(), d, lw.router.ptr(), rows, t.experts, d)?;
        hk.tap(s, &format!("{pre}router_logits"), tv(self.logits.ptr(), true, t.experts, t.experts, None))?;
        self.mark("conv, residual, MLP BAR + norm, router GEMM")?;
        k.router_pick(s, self.ids.ptr(), self.wts.ptr(), self.logits.ptr(), lw.rbias.ptr(), t.experts, t.topk, t.route_scale as f32, rows)?;
        hk.tap(s, &format!("{pre}router_idx"), TapView { p: self.ids.ptr(), f32: false, rows, cols: t.topk, ld: t.topk, heads: None })?;
        hk.tap(s, &format!("{pre}router_w"), TapView { p: self.wts.ptr(), f32: true, rows, cols: t.topk, ld: t.topk, heads: None })?;
        self.mark("router pick")?;
        for &(r0, n, pf) in &fams {
            hk.moe_family(s, l, self.xm.ptr().add::<u16>(r0 * d), self.ids.ptr().add::<i32>(r0 * t.topk), self.wts.ptr().add::<f32>(r0 * t.topk),
                self.moe.ptr().add::<f32>(r0 * d), n, pf)?;
        }
        self.mark("MoE (fe-moe)")?;
        hk.reduce(s, self.moe.ptr(), rows * d)?;
        self.mark("all-reduce 2")?;
        k.to_bf16(s, self.mo.ptr(), self.moe.ptr(), rows * d)?;
        hk.tap(s, &format!("{pre}moe_out"), tv(self.mo.ptr(), false, d, d, None))?;
        for (sg, r0) in &segs {
            let st = &self.lanes[sg.lane][l];
            k.sconv(s, self.mc.ptr().add::<u16>(r0 * d), d, self.mo.ptr().add::<u16>(r0 * d), d, lw.mconv.ptr(), st.st_m.ptr(), sg.rows, d, self.spec)?;
        }
        hk.tap(s, &format!("{pre}mlp_conv"), tv(self.mc.ptr(), false, d, d, None))?;
        k.final_add(s, out, self.r.ptr(), self.mc.ptr(), rows * d)?;
        self.mark("MLP conv + add")?;
        hk.tap(s, &format!("{pre}out"), tv(out, false, d, d, None))?;
        Ok(nb)
    }
}
