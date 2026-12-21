//! Muse Glimmer 1.5 text-model attention on Ferrite: one layer, between the q / k / v / gate projections and o_proj.
//! The semantics are those of museref.py `attn()` (HF transformers): see README.md.
//!
//! ```ignore
//! let at = fe_musea::Attn::new(n_slots, max_ctx, max_chunk, max_rows)?;
//! at.plan(&stream, &[Seq { slot: 0, pos0: 0, t: 512 }])?;      // once per step
//! for layer in 0..52 { /* q, k, v, gate GEMMs */ at.attend(&stream, layer, &io)?; /* o_proj */ }
//! ```
use anyhow::{anyhow, ensure, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};
use std::sync::Mutex;

pub static K_MUSEA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_musea.cubin"));

pub const N_LAYERS: usize = 52;
pub const NQ: usize = 32;
pub const NKV: usize = 2;
pub const HD: usize = 128;
pub const WINDOW: usize = 2048;
pub const ROPE_THETA: f64 = 500000.0;
pub const QK_SCALE: f32 = 3.87;
const ATTN_SMEM: u32 = 64 * 272 + 2 * 2 * 64 * 272;
const ATTN_SMEM_F4: u32 = 64 * 272 + 2 * 64 * 272 + 2 * 9216;
const MAX_PARTS: usize = 1024;
const DIRECT: u32 = u32::MAX;

/// Sliding-window layer (RoPE, window 2048) or global (NoPE, full causal): layers 3, 7, ..., 51 are global.
pub fn is_sliding(layer: usize) -> bool {
    layer % 4 != 3
}

/// Storage of the 13 global layers' KV cache. The 39 sliding layers are always bf16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalKv {
    Bf16,
    /// NVFP4: e2m1 with one e4m3 scale per 16 dims of a head row, unit global scale (the model card's QAT recipe
    /// "NVFP4-unit-global-KV"; quantized as flashinfer's nvfp4_kv_quant does it). 72 bytes per 128-dim row.
    Nvfp4,
}

impl GlobalKv {
    /// `MUSEA_GLOBAL_KV=nvfp4` selects NVFP4, anything else (or unset) bf16.
    pub fn from_env() -> GlobalKv {
        match std::env::var("MUSEA_GLOBAL_KV").as_deref() {
            Ok("nvfp4") | Ok("fp4") => GlobalKv::Nvfp4,
            _ => GlobalKv::Bf16,
        }
    }
    fn row_bytes(self) -> usize {
        match self {
            GlobalKv::Bf16 => HD * 2,
            GlobalKv::Nvfp4 => HD / 2 + HD / 16,
        }
    }
}

/// A sequence's rows in one step: positions `pos0 .. pos0 + t` of cache slot `slot`.
#[derive(Clone, Copy, Debug)]
pub struct Seq {
    pub slot: u32,
    pub pos0: u32,
    pub t: u32,
}

/// Device buffers of one layer call (bf16; row strides in elements). Rows are the step's rows in `plan` order.
#[derive(Clone, Copy, Debug)]
pub struct Io {
    /// `[rows][32 * 128]` q_proj output (raw).
    pub q: DevPtr,
    pub ldq: usize,
    /// `[rows][2 * 128]` k_proj output (raw).
    pub k: DevPtr,
    pub ldk: usize,
    /// `[rows][2 * 128]` v_proj output.
    pub v: DevPtr,
    pub ldv: usize,
    /// `[rows][32 * 128]` gate_proj output (before the sigmoid).
    pub gate: DevPtr,
    pub ldg: usize,
    /// `[rows][32 * 128]` the o_proj input.
    pub out: DevPtr,
    pub ldo: usize,
}

struct Kern {
    pre: Function,
    attn: Function,
    attn_f4: Function,
    combine: Function,
    rcp: Function,
}

#[derive(Default, Clone, Copy)]
struct List {
    o_items: usize,
    n_items: usize,
    o_comb: usize,
    n_comb: usize,
}

#[derive(Default)]
struct PlanState {
    rows: usize,
    fixed: Option<Vec<u32>>,
    swa: List,
    full: List,
}

pub struct Attn {
    k: Kern,
    n_slots: usize,
    max_ctx: usize,
    max_chunk: usize,
    max_rows: usize,
    ring_cap: usize,
    full_cap: usize,
    sm: usize,
    global_kv: GlobalKv,
    layers: Vec<DeviceBuffer<u8>>,
    cs: DeviceBuffer<u16>,
    qs: DeviceBuffer<u16>,
    part_o: DeviceBuffer<f32>,
    part_ml: DeviceBuffer<f32>,
    tab: DeviceBuffer<u32>,
    tab_words: usize,
    plan: Mutex<PlanState>,
    bytes: usize,
}

fn ring_cap(max_chunk: usize) -> usize {
    (WINDOW + max_chunk).div_ceil(64) * 64
}

/// HF `inv_freq`: 1 / theta^(2i / 128) in f32 (bit-identical to torch's for theta 5e5).
pub fn inv_freq() -> [f32; HD / 2] {
    let mut f = [0f32; HD / 2];
    for (i, x) in f.iter_mut().enumerate() {
        *x = 1.0f32 / (ROPE_THETA.powf((2 * i) as f64 / HD as f64) as f32);
    }
    f
}

fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

impl Attn {
    /// Device bytes of the KV cache for these sizes with the storage `MUSEA_GLOBAL_KV` selects (the budget, before
    /// `new`).
    pub fn kv_bytes(n_slots: usize, max_ctx: usize, max_chunk: usize) -> usize {
        Self::kv_bytes_with(n_slots, max_ctx, max_chunk, GlobalKv::from_env())
    }

    pub fn kv_bytes_with(n_slots: usize, max_ctx: usize, max_chunk: usize, global_kv: GlobalKv) -> usize {
        let per_pos = n_slots * 2 * NKV;
        let sw = (0..N_LAYERS).filter(|&l| is_sliding(l)).count();
        per_pos * (sw * ring_cap(max_chunk) * HD * 2 + (N_LAYERS - sw) * max_ctx.div_ceil(64) * 64 * global_kv.row_bytes())
    }

    /// KV cache for `n_slots` sequences of up to `max_ctx` positions; at most `max_chunk` rows of one sequence and
    /// `max_rows` rows in all per step; global layers stored as `MUSEA_GLOBAL_KV` selects. Call after the CUDA
    /// context exists.
    pub fn new(n_slots: usize, max_ctx: usize, max_chunk: usize, max_rows: usize) -> Result<Attn> {
        Self::with_kv(n_slots, max_ctx, max_chunk, max_rows, GlobalKv::from_env())
    }

    pub fn with_kv(n_slots: usize, max_ctx: usize, max_chunk: usize, max_rows: usize, global_kv: GlobalKv) -> Result<Attn> {
        ensure!(n_slots >= 1 && max_ctx >= 1 && max_chunk >= 1 && max_rows >= 1, "fe-musea: sizes must be positive");
        ensure!(max_ctx <= 1 << 24, "fe-musea: max_ctx too large");
        let m = Module::load(K_MUSEA_CUBIN)?;
        let k = Kern { pre: m.function("musea_pre")?, attn: m.function("musea_attn")?, attn_f4: m.function("musea_attn_f4")?,
            combine: m.function("musea_combine")?, rcp: m.function("musea_rcp_table")? };
        k.attn.set_max_dynamic_smem(ATTN_SMEM)?;
        k.attn_f4.set_max_dynamic_smem(ATTN_SMEM_F4)?;
        let rc = ring_cap(max_chunk);
        let fc = max_ctx.div_ceil(64) * 64;
        let mut bytes = 0;
        let mut layers = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let (cap, rb) = if is_sliding(l) { (rc, HD * 2) } else { (fc, global_kv.row_bytes()) };
            let n = n_slots * 2 * NKV * cap * rb;
            layers.push(DeviceBuffer::<u8>::zeroed(n)?);
            bytes += n;
        }
        // RoPE table [pos][cos 64 | sin 64], bf16, as HF: angle = pos * inv_freq (f32), cos / sin rounded to bf16
        let inv = inv_freq();
        let mut cs = vec![0u16; max_ctx * HD];
        for p in 0..max_ctx {
            for (i, &f) in inv.iter().enumerate() {
                let a = p as f32 * f;
                cs[p * HD + i] = bf16_bits(a.cos());
                cs[p * HD + 64 + i] = bf16_bits(a.sin());
            }
        }
        let cs = DeviceBuffer::from_slice(&cs)?;
        bytes += cs.bytes();
        let qs = DeviceBuffer::<u16>::alloc(max_rows * NQ * HD)?;
        let part_o = DeviceBuffer::<f32>::alloc(MAX_PARTS * NKV * 64 * HD)?;
        let part_ml = DeviceBuffer::<f32>::alloc(MAX_PARTS * NKV * 2 * 64)?;
        let max_blocks = max_rows.div_ceil(4) + n_slots;
        let tab_words = 2 * max_rows + 2 * (8 * (max_blocks + MAX_PARTS) + 4 * max_blocks) + 64;
        let tab = DeviceBuffer::<u32>::alloc(tab_words)?;
        bytes += qs.bytes() + part_o.bytes() + part_ml.bytes() + tab.bytes();
        let sm = (fe_cuda::current_sm_count().max(1)) as usize;
        Ok(Attn { k, n_slots, max_ctx, max_chunk, max_rows, ring_cap: rc, full_cap: fc, sm, global_kv, layers, cs, qs, part_o, part_ml, tab,
            tab_words, plan: Mutex::new(PlanState::default()), bytes })
    }

    pub fn vram_bytes(&self) -> usize {
        self.bytes
    }

    pub fn global_kv(&self) -> GlobalKv {
        self.global_kv
    }

    /// The GPU's rcp.approx.ftz of every e4m3 code and of 6 (f32 bits; [256] = 1/6): what the NVFP4 quantizer
    /// multiplies by, for a CPU oracle that quantizes identically.
    pub fn rcp_table(&self, s: &Stream) -> Result<Vec<u32>> {
        let b = DeviceBuffer::<u32>::alloc(260)?;
        unsafe { s.launch(&self.k.rcp, 1u32, 256u32, 0, (b.ptr(),))? };
        s.sync()?;
        let mut h = vec![0u32; 260];
        fe_cuda::memcpy_dtoh(&mut h, b.ptr())?;
        h.truncate(257);
        Ok(h)
    }

    /// The step's q after norm, scale and RoPE, `[rows][32][128]`, bf16 (f16 on NVFP4 global layers); valid after
    /// `attend`, for checks.
    pub fn q_rot(&self) -> DevPtr {
        self.qs.ptr()
    }

    /// Where position `pos` of `slot` sits in the layer's cache: (k row, v row) device pointers, 128 bf16 each.
    pub fn cache_rows(&self, layer: usize, slot: usize, head: usize, pos: usize) -> (DevPtr, DevPtr) {
        let cap = if is_sliding(layer) { self.ring_cap } else { self.full_cap };
        let phys = if is_sliding(layer) { pos % cap } else { pos };
        let at = |kv: usize| self.layers[layer].ptr().add::<u16>((((slot * 2 + kv) * NKV + head) * cap + phys) * HD);
        debug_assert!(is_sliding(layer) || self.global_kv == GlobalKv::Bf16, "cache_rows: bf16 layers only");
        (at(0), at(1))
    }

    /// Positions the sliding-layer ring holds (2048 + max_chunk, rounded up to 64).
    pub fn ring_positions(&self) -> usize {
        self.ring_cap
    }

    /// Work items of one layer type: 4-token blocks against their key range, split along the keys when the step has
    /// too few blocks to fill the GPU (decode); `items` (8 words) and `comb` (4 words) appended to `w`.
    fn list(&self, seqs: &[Seq], sliding: bool, fixed: bool, w: &mut Vec<u32>) -> List {
        let mut blocks = vec![];
        let mut row0 = 0u32;
        for s in seqs {
            let mut b = 0;
            while b < s.t {
                let ntok = (s.t - b).min(4);
                let qp0 = s.pos0 + b;
                let lo = if sliding { (qp0 as i64 - (WINDOW as i64 - 1)).max(0) as u32 / 64 * 64 } else { 0 };
                blocks.push([s.slot, qp0, row0 + b, ntok, lo, qp0 + ntok]);
                b += 4;
            }
            row0 += s.t;
        }
        let target = 2 * self.sm;
        let mut items = vec![];
        let mut comb = vec![];
        if fixed {
            // the same number of parts for every block, whatever the positions: the launch shape depends on the
            // sequences' row counts only; parts past the keys are empty
            let np = target.div_ceil(blocks.len() * NKV).min(MAX_PARTS / blocks.len().max(1)).clamp(1, 256);
            let mut part = 0u32;
            for b in &blocks {
                if np == 1 {
                    items.push([b[0], b[1], b[2], b[3], b[4], b[5], DIRECT, 0]);
                    continue;
                }
                let len = ((b[5] - b[4]) as usize).div_ceil(np).div_ceil(64) * 64;
                for i in 0..np {
                    let a = (b[4] as usize + i * len).min(b[5] as usize) as u32;
                    let e = (b[4] as usize + (i + 1) * len).min(b[5] as usize) as u32;
                    items.push([b[0], b[1], b[2], b[3], a, e, part + i as u32, 0]);
                }
                comb.push([b[2], b[3], part, np as u32]);
                part += np as u32;
            }
            let o_items = w.len();
            w.extend(items.iter().flatten());
            let o_comb = w.len();
            w.extend(comb.iter().flatten());
            return List { o_items, n_items: items.len(), o_comb, n_comb: comb.len() };
        }
        let mut split = 0usize; // keys a part; 0 = no split
        if blocks.len() * NKV < target {
            let total: usize = blocks.iter().map(|b| (b[5] - b[4]) as usize).sum();
            split = (total * NKV).div_ceil(target).div_ceil(64).max(4) * 64;
            while blocks.iter().map(|b| ((b[5] - b[4]) as usize).div_ceil(split)).filter(|&n| n > 1).sum::<usize>() > MAX_PARTS {
                split *= 2;
            }
        }
        let mut part = 0u32;
        for b in &blocks {
            let keys = (b[5] - b[4]) as usize;
            let n = if split == 0 { 1 } else { keys.div_ceil(split) };
            if n <= 1 {
                items.push([b[0], b[1], b[2], b[3], b[4], b[5], DIRECT, 0]);
            } else {
                for i in 0..n {
                    let a = b[4] + (i * split) as u32;
                    let e = (b[4] as usize + (i + 1) * split).min(b[5] as usize) as u32;
                    items.push([b[0], b[1], b[2], b[3], a, e, part + i as u32, 0]);
                }
                comb.push([b[2], b[3], part, n as u32]);
                part += n as u32;
            }
        }
        let o_items = w.len();
        w.extend(items.iter().flatten());
        let o_comb = w.len();
        w.extend(comb.iter().flatten());
        List { o_items, n_items: items.len(), o_comb, n_comb: comb.len() }
    }

    /// Once per step (the same for every layer): the rows of `seqs` are rows 0.. of the Io buffers, in order.
    /// Writes the step's tables on `s`; positions below a sequence's `pos0` must already be in its slot's cache.
    pub fn plan(&self, s: &Stream, seqs: &[Seq]) -> Result<()> {
        self.plan_with(s, seqs, false)
    }

    /// `plan` for CUDA graphs: the launches `attend` makes (count, grids, table offsets) depend only on the step's
    /// shape, the row count `t` of each sequence in order, not on slots or positions. Capture `attend` calls after a
    /// `plan_fixed` of a shape; before each replay call `plan_fixed` (outside the graph, same stream) with sequences of
    /// that same shape. Returns the shape (the t list), the graph's key.
    pub fn plan_fixed(&self, s: &Stream, seqs: &[Seq]) -> Result<Vec<u32>> {
        self.plan_with(s, seqs, true)?;
        Ok(seqs.iter().map(|q| q.t).collect())
    }

    fn plan_with(&self, s: &Stream, seqs: &[Seq], fixed: bool) -> Result<()> {
        let rows: usize = seqs.iter().map(|q| q.t as usize).sum();
        ensure!(rows >= 1 && rows <= self.max_rows, "fe-musea: {rows} rows in the step, max_rows {}", self.max_rows);
        for (i, q) in seqs.iter().enumerate() {
            ensure!((q.slot as usize) < self.n_slots, "fe-musea: slot {} >= {}", q.slot, self.n_slots);
            ensure!(q.t >= 1 && q.t as usize <= self.max_chunk, "fe-musea: {} rows of slot {} > max_chunk {}", q.t, q.slot,
                self.max_chunk);
            ensure!((q.pos0 + q.t) as usize <= self.max_ctx, "fe-musea: slot {} past max_ctx {}", q.slot, self.max_ctx);
            ensure!(!seqs[..i].iter().any(|p| p.slot == q.slot), "fe-musea: slot {} twice in one step", q.slot);
        }
        let mut w: Vec<u32> = Vec::with_capacity(2 * rows + 1024);
        for q in seqs {
            for p in q.pos0..q.pos0 + q.t {
                w.push(q.slot);
                w.push(p);
            }
        }
        while w.len() % 8 != 0 {
            w.push(0);
        }
        let swa = self.list(seqs, true, fixed, &mut w);
        let full = self.list(seqs, false, fixed, &mut w);
        ensure!(w.len() <= self.tab_words, "fe-musea: step table too large");
        let mut st = self.plan.lock().map_err(|_| anyhow!("fe-musea: plan lock poisoned"))?;
        unsafe { s.memcpy_htod(self.tab.ptr(), &w)? };
        let shape: Vec<u32> = seqs.iter().map(|q| q.t).collect();
        if let Some(prev) = &st.fixed {
            // a replay must see the captured layout: the same shape gives the same offsets and counts
            if fixed && *prev == shape {
                debug_assert!(st.swa.n_items == swa.n_items && st.full.n_items == full.n_items);
            }
        }
        *st = PlanState { rows, fixed: if fixed { Some(shape) } else { None }, swa, full };
        Ok(())
    }

    /// One layer for the planned step: k / v rows into the layer's cache, then attention + gate into `io.out`.
    pub fn attend(&self, s: &Stream, layer: usize, io: &Io) -> Result<()> {
        ensure!(layer < N_LAYERS, "fe-musea: layer {layer}");
        ensure!(io.ldg % 2 == 0 && io.ldo % 2 == 0, "fe-musea: gate / out strides must be even");
        let st = self.plan.lock().map_err(|_| anyhow!("fe-musea: plan lock poisoned"))?;
        ensure!(st.rows > 0, "fe-musea: attend before plan");
        let sliding = is_sliding(layer);
        let (cap, list) = if sliding { (self.ring_cap, st.swa) } else { (self.full_cap, st.full) };
        let f4 = !sliding && self.global_kv == GlobalKv::Nvfp4;
        let kv = self.layers[layer].ptr();
        let tab = |o: usize| self.tab.ptr().add::<u32>(o);
        let scale_log2 = std::f32::consts::LOG2_E / (HD as f32).sqrt();
        unsafe {
            s.launch(&self.k.pre, st.rows as u32, 128u32, 0, (self.qs.ptr(), kv, io.q, io.k, io.v, io.ldq as u32, io.ldk as u32,
                io.ldv as u32, tab(0), self.cs.ptr(), sliding as u32, cap as u32, sliding as u32, QK_SCALE, f4 as u32,
                self.n_slots as u32))?;
            if f4 {
                s.launch(&self.k.attn_f4, (list.n_items as u32, NKV as u32), 128u32, ATTN_SMEM_F4, (io.out, self.part_o.ptr(),
                    self.part_ml.ptr(), self.qs.ptr(), kv, io.gate, io.ldg as u32, io.ldo as u32, tab(list.o_items), cap as u32, 0u32,
                    0u32, scale_log2, self.n_slots as u32))?;
            } else {
                s.launch(&self.k.attn, (list.n_items as u32, NKV as u32), 128u32, ATTN_SMEM, (io.out, self.part_o.ptr(),
                    self.part_ml.ptr(), self.qs.ptr(), kv, io.gate, io.ldg as u32, io.ldo as u32, tab(list.o_items), cap as u32,
                    sliding as u32, sliding as u32, scale_log2))?;
            }
            if list.n_comb > 0 {
                s.launch(&self.k.combine, (list.n_comb as u32, NKV as u32), 256u32, 0, (io.out, self.part_o.ptr(), self.part_ml.ptr(),
                    io.gate, io.ldg as u32, io.ldo as u32, tab(list.o_comb)))?;
            }
        }
        Ok(())
    }
}
