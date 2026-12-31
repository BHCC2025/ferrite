//! Tensor parallelism of the Muse-Glimmer text model over `world` ranks (2 today: two DGX Sparks over fe-fabric's RoCE
//! link). The transport is the [`Comm`] trait, so another machine can bring its own (P2P / mapped host memory between
//! the cards of one box); crates/fe-musetp has the fabric one, the follower binary and the TP KL tool.
//!
//! The split, rank r of w:
//! - attention: kv head r (NKV / w heads a rank, so w <= 2) and its 16 q heads: the q_proj / k_proj / v_proj /
//!   gate_proj rows of those heads, the o_proj input columns of those heads (row-parallel). Every rank keeps the
//!   one-card buffer layouts (activations and K / V for 32 q / 2 kv heads) and puts its own heads where kv head 0's
//!   are, so the k-muse attention kernels run unchanged on one kv head (grid y = 1), and the prompt-cache snapshot and
//!   park code moves the same bytes as on one card (the other head's cells are unused: K / V memory as on one card).
//! - MLP: the gate / up rows of FF / w features and the down_proj input columns of the same features (row-parallel).
//!   NVFP4 blocks are 16 features, so the activation quantization of a rank's features is the one-card one.
//! - lm_head: vocabulary rows VOCAB / w; the logits are gathered on every rank (soft cap and argmax as on one card).
//! - two reductions a layer: after o_proj (f32 partials) and after down_proj (bf16 partials, summed in f32), the same
//!   bits on every rank; embedding, norms and the residual stream are replicated.
//! - rank 0 keeps the whole lm_head as well (its target rows are the first VOCAB / w) for a DFlash2 drafter on rank 0
//!   alone. Where the transport says so ([`Comm::splits_drafter`]) every rank runs the drafter (its context comes from the
//!   replicated residuals), each with its half of the MLP features and of the lm_head rows (MUSE_DF_TP=0: rank 0 alone).
//! - the vision encoder runs on rank 0 only (rank 0 sends the picture rows with the forward call).
//!
//! Serving: rank 0 runs the scheduler; each state-changing model call goes to the other ranks first ([`Call`], the
//! `tp_*` methods) and they replay it in order ([`Model::follow`]), so every rank holds the same sequence state and
//! meets the others in every collective. Global layers' K / V must be bf16 (MUSE_GLOBAL_KV=bf16) under TP.
use super::*;
use std::sync::{Arc, Mutex};

/// The transport between the ranks. Device collectives are enqueued on the given stream and give every rank the same
/// bits; the host messages go from rank 0 to every other rank.
pub trait Comm: Send {
    fn rank(&self) -> usize;
    fn world(&self) -> usize;
    /// out[n] (f32) = sum over the ranks of partial[n] (f32), in rank order; out may be partial. scratch: f32 room for
    /// world * n (used when the fast path does not take it).
    fn sum_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, n: usize, scratch: DevPtr) -> Result<()>;
    /// out[n] (f32) = sum over the ranks of partial[n] (bf16) in f32. scratch: bf16 room for world * n.
    fn sum_bf16_f32(&self, s: &Stream, partial: DevPtr, out: DevPtr, n: usize, scratch: DevPtr) -> Result<()>;
    /// every rank's [rows][w] u16 block -> out [rows][world * w] in rank order, on every rank. scratch: u16 room for
    /// world * rows * w.
    fn gather_cols_u16(&self, s: &Stream, mine: DevPtr, out: DevPtr, scratch: DevPtr, rows: usize, w: usize) -> Result<()>;
    /// rank 0: a control message to every other rank
    fn send(&mut self, b: &[u8]) -> Result<()>;
    /// rank > 0: the next control message from rank 0 (Err once the link is closed)
    fn recv(&mut self) -> Result<Vec<u8>>;
    /// host barrier of all ranks (after loading)
    fn barrier(&mut self) -> Result<()>;
    /// after a sync: errors of the transport's device path (timeouts)
    fn check(&self) -> Result<()>;
    /// sum_f32 over the ranks set in `mask` only (musev TP3: the ranks holding attention in a layer); the others'
    /// partials are not read. Default: every rank must be in the mask.
    fn sum_f32_mask(&self, s: &Stream, partial: DevPtr, out: DevPtr, n: usize, scratch: DevPtr, mask: u32) -> Result<()> {
        ensure!(mask == (1u32 << self.world()) - 1, "this transport sums every rank (mask {mask:#x})");
        self.sum_f32(s, partial, out, n, scratch)
    }
    /// out16 (bf16 [n]) = bf16 of sum_f32 (bf16in false) / sum_bf16_f32 (true) over every rank, the same bits
    /// as rounding their f32 out, where the transport has it for this size: Ok(false) (nothing enqueued) otherwise.
    /// bf16in: out16 may equal partial; f32 partials: no overlap. Default: never.
    fn sum_to_bf16(&self, _s: &Stream, _partial: DevPtr, _out16: DevPtr, _n: usize, _bf16in: bool) -> Result<bool> {
        Ok(false)
    }
    /// gather_cols_u16 with a width a rank (musev TP3: the vocabulary does not split in three equal parts). Default:
    /// equal widths only.
    fn gather_cols_var(&self, s: &Stream, mine: DevPtr, out: DevPtr, scratch: DevPtr, rows: usize, w: &[usize]) -> Result<()> {
        ensure!(w.iter().all(|&x| x == w[0]), "this transport gathers equal widths ({w:?})");
        self.gather_cols_u16(s, mine, out, scratch, rows, w[0])
    }
    /// musev: the transport can start sending the first rows of the next collective's partial while the rest is
    /// still being computed ([`Comm::push_early`]). Default: no.
    fn overlaps(&self) -> bool {
        false
    }
    /// The first `bytes` of the partial of the next collective (`full` bytes in all, as that collective will get)
    /// are ready on `s`: start sending them now, beside the stream. The next sum_* call sends the rest. Default:
    /// nothing (the next call sends everything).
    fn push_early(&self, _s: &Stream, _src: DevPtr, _full: usize, _bytes: usize) -> Result<()> {
        Ok(())
    }
    /// The device collectives can be captured in a CUDA graph (launches and copies only: no host wait, no host
    /// state a replay would skip), so a decode pass of every rank is one graph (Model::forward). Default: no.
    fn capturable(&self) -> bool {
        false
    }
    /// The DFlash2 drafter runs on both ranks, split (dflash.rs). Default: on rank 0 only.
    fn splits_drafter(&self) -> bool {
        false
    }
    /// Number the next collective c + 1 (every rank sets the same: Model::forward numbers a pass's collectives from 0,
    /// so a replayed graph and an eager pass use the same buffers). Default: nothing (the transport counts itself).
    fn set_calls(&self, _c: u64) {}
}

/// One layer's share of a rank (musev TP3): the kv head it holds (None: no attention in that layer), its MLP features
/// f0..f1, and the ranks holding attention in that layer (bit mask, for the o_proj reduction).
#[derive(Clone, Copy, Debug)]
pub struct LayerShare {
    pub grp: Option<usize>,
    pub ff: (usize, usize),
    pub mask: u32,
}

/// The serving shape rank 0 sends right after connecting; the other ranks load with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub slots: usize,
    pub ctx: usize,
    pub pages: Option<usize>,
}

impl Shape {
    pub fn send(&self, c: &mut dyn Comm) -> Result<()> {
        let mut w = W(vec![]);
        w.u(self.slots);
        w.u(self.ctx);
        w.u(self.pages.map_or(0, |p| p + 1));
        c.send(&w.0)
    }
    pub fn recv(c: &mut dyn Comm) -> Result<Shape> {
        let b = c.recv()?;
        let mut r = R(&b, 0);
        let (slots, ctx, p) = (r.u()?, r.u()?, r.u()?);
        Ok(Shape { slots, ctx, pages: (p > 0).then(|| p - 1) })
    }
}

pub struct Tp {
    pub comm: Box<dyn Comm>,
    pub rank: usize,
    pub world: usize,
    /// kv heads / q heads a rank
    pub(super) nkv: usize,
    pub(super) nq: usize,
    /// this rank's vocabulary rows (rank r's start at the sum of vhs[..r])
    pub vh: usize,
    /// every rank's vocabulary rows
    pub vhs: Vec<usize>,
    /// per layer: this rank's share (world 2: kv head = rank, FF halves; world 3: plan A below)
    pub lay: Vec<LayerShare>,
    /// reduction scratch (f32, world * rows * D)
    red: DeviceBuffer<f32>,
    /// this rank's logits [LOGIT_MAX][vh] and the gather's scratch
    lg: DeviceBuffer<f32>,
    lgs: DeviceBuffer<u16>,
    /// rank 0: the next snapshot / park id, and the ids whose rank-0 objects were dropped since the last call
    next_id: u64,
    drops: Arc<Mutex<Vec<u64>>>,
    /// collectives a forward (for the log)
    pub calls: u64,
}

impl Tp {
    pub fn new(comm: Box<dyn Comm>) -> Result<Tp> {
        let (rank, world) = (comm.rank(), comm.world());
        ensure!((2..=3).contains(&world) && rank < world, "tp: rank {rank} of {world} (2 or 3 ranks)");
        let rows = PF_MAX.max(DEC_MAX);
        let (lay, vhs) = shares(rank, world)?;
        let vh = vhs[rank];
        Ok(Tp { comm, rank, world, nkv: 1, nq: NQ / NKV, vh, vhs, lay,
            red: DeviceBuffer::zeroed(world * rows * D)?,
            lg: DeviceBuffer::zeroed(LOGIT_MAX * vh)?,
            lgs: DeviceBuffer::zeroed(world * LOGIT_MAX * VOCAB.div_ceil(world).next_multiple_of(32) * 2)?,
            next_id: 1, drops: Arc::new(Mutex::new(vec![])), calls: 0 })
    }

    /// q rows of kv head g's q heads in the q_proj / gate_proj weight, and its kv rows in k_proj / v_proj
    fn head_rows(&self, g: usize) -> ((usize, usize), (usize, usize)) {
        let q0 = g * self.nq * HD;
        let k0 = g * self.nkv * HD;
        ((q0, q0 + self.nq * HD), (k0, k0 + self.nkv * HD))
    }

    /// (kv heads, q heads) of this rank in layer li: (1, 16), or (0, 0) where it holds no attention (TP3)
    pub fn heads(&self, li: usize) -> (u32, u32) {
        if self.lay[li].grp.is_some() { (self.nkv as u32, self.nq as u32) } else { (0, 0) }
    }

    /// This rank's attention projections, o_proj, gate|up and down of layer `li`.
    pub(super) fn load_layer(&self, ck: &Checkpoint, li: usize) -> Result<(Nv4, Nv4, PromptLinear, PromptLinear)> {
        let p = format!("{P}layers.{li}.");
        let a = format!("{p}self_attn.");
        let sh = self.lay[li];
        let (qkvg, o) = if let Some(g) = sh.grp {
            let (qr, kr) = self.head_rows(g);
            let (qn, kn, vn, gn) = (format!("{a}q_proj"), format!("{a}k_proj"), format!("{a}v_proj"), format!("{a}gate_proj"));
            let qkvg = nv4_rows(ck, &[(qn.as_str(), qr), (kn.as_str(), kr), (vn.as_str(), kr), (gn.as_str(), qr)])?;
            ensure!(qkvg.n == 2 * self.nq * HD + 2 * self.nkv * HD && qkvg.k == D, "layer {li}: qkvg {}x{}", qkvg.n, qkvg.k);
            let o = nv4_cols(ck, &format!("{a}o_proj"), qr)?;
            ensure!(o.n == D && o.k == self.nq * HD, "layer {li}: o {}x{}", o.n, o.k);
            (qkvg, o)
        } else {
            (Nv4::empty()?, Nv4::empty()?)
        };
        let (f0, f1) = sh.ff;
        let ff = f1 - f0;
        let rows = fe_fp4::Slice { rows: vec![(f0, f1)], k: (0, D) };
        let gu = PromptLinear::load_swiglu_sliced(ck, &format!("{p}mlp.gate_proj"), &format!("{p}mlp.up_proj"),
            Some(&[rows.clone(), rows][..]))?;
        let down = PromptLinear::load_sliced(ck, &[&format!("{p}mlp.down_proj")], false,
            Some(&[fe_fp4::Slice { rows: vec![(0, D)], k: (f0, f1) }][..]))?;
        ensure!(gu.n == 2 * ff && down.k == ff && down.n == D, "layer {li}: mlp {}x{} / {}x{}", gu.n, gu.k, down.n, down.k);
        Ok((qkvg, o, gu, down))
    }

    /// lm_head: rank 0 the whole of it (the drafter's; its target rows are the first vh), the others their vh rows.
    pub(super) fn load_head(&self, ck: &Checkpoint) -> Result<Nv4> {
        if self.rank == 0 {
            return Nv4::load(ck, &["lm_head"]);
        }
        let r0: usize = self.vhs[..self.rank].iter().sum();
        nv4_rows(ck, &[("lm_head", (r0, r0 + self.vh))])
    }

    /// q / k / v / gate of n rows (hf) into the one-card qkvg layout at kv head 0's places: four GEMVs over the
    /// rank's [q | k | v | gate] rows.
    pub(super) unsafe fn qkvg(&self, m: &Model, l: &Layer, n: usize, prompt: bool) -> Result<()> {
        unsafe { self.qkvg_rows(m, l, 0, n, prompt) }
    }

    /// `qkvg` of rows r0..r0 + n
    pub(super) unsafe fn qkvg_rows(&self, m: &Model, l: &Layer, r0: usize, n: usize, prompt: bool) -> Result<()> {
        if l.qkvg.n == 0 {
            return Ok(());
        }
        let w = &l.qkvg;
        let (nq, nk) = (self.nq * HD, self.nkv * HD);
        let check = !prompt && std::env::var_os("MUSE_QKVG_CHECK").is_some();
        if !prompt && !check && unsafe { m.gemv_qkvg1(w, r0, n, nq, nk)? } {
            return Ok(());
        }
        // (first weight row, rows, column in the qkvg row)
        let parts = [(0, nq, 0), (nq, nk, 4096), (nq + nk, nk, 4096 + 256), (nq + 2 * nk, nq, 4096 + 512)];
        for (w0, rn, c0) in parts {
            let (codes, sf, ws) = (w.codes.at(w0 * D / 2), w.sf.at(w0 * D / 16), w.ws.at(w0));
            let (y, x) = (m.b.qkvg.at(r0 * LDQKVG + c0), m.b.hf.at(r0 * D));
            unsafe {
                if prompt {
                    m.gemv_f4_raw(y, LDQKVG, x, D, n, codes, sf, ws, rn, D)?;
                } else {
                    m.gemv_dec_raw(y, LDQKVG, x, D, n, codes, sf, ws, rn, D)?;
                }
            }
        }
        if check {
            // debug: the one-launch qkvg against the four calls, bit for bit (the four calls' values wiped in between)
            let (p, len) = (m.b.qkvg.at(r0 * LDQKVG), n * LDQKVG);
            let (mut want, mut got) = (vec![0f32; len], vec![0f32; len]);
            unsafe { m.s.memcpy_dtoh(&mut want, p)? };
            m.s.sync()?;
            let wipe: Vec<f32> = (0..len).map(|i| {
                let c = i % LDQKVG;
                let mine = c < nq || (4096..4096 + nk).contains(&c) || (4352..4352 + nk).contains(&c) || (4608..4608 + nq).contains(&c);
                if mine { f32::NAN } else { want[i] }
            }).collect();
            unsafe { m.s.memcpy_htod(p, &wipe)? };
            if unsafe { m.gemv_qkvg1(w, r0, n, nq, nk)? } {
                unsafe { m.s.memcpy_dtoh(&mut got, p)? };
                m.s.sync()?;
                let diff = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                static SEEN: std::sync::Mutex<std::collections::BTreeMap<usize, (usize, usize)>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
                let mut g = SEEN.lock().unwrap();
                let e = g.entry(n).or_default();
                e.0 += 1;
                e.1 += diff;
                if diff > 0 || e.0 % 208 == 0 {
                    eprintln!("qkvg check rank {} rows {n}: {} calls, {} differing words", self.rank, e.0, e.1);
                }
            } else {
                unsafe { m.s.memcpy_htod(p, &want)? };
            }
        }
        Ok(())
    }

    /// qkvg of n rows on stream `s` (musev halves): hf / qkvg / the bf16 x scratch xb at the half's rows; `pre`: xb
    /// already holds hf as bf16. The same four GEMMs as qkvg.
    pub(super) unsafe fn qkvg_on(&self, m: &Model, s: &Stream, l: &Layer, n: usize, hf: DevPtr, qkvg: DevPtr, xb: DevPtr,
        pre: bool) -> Result<()> {
        if l.qkvg.n == 0 {
            return Ok(());
        }
        let w = &l.qkvg;
        let (nq, nk) = (self.nq * HD, self.nkv * HD);
        let parts = [(0, nq, 0), (nq, nk, 4096), (nq + nk, nk, 4096 + 256), (nq + 2 * nk, nq, 4096 + 512)];
        for (r0, rn, c0) in parts {
            let (codes, sf, ws) = (w.codes.at(r0 * D / 2), w.sf.at(r0 * D / 16), w.ws.at(r0));
            unsafe { m.gemv_f4_on(s, qkvg.add::<f32>(c0), LDQKVG, hf, D, n, codes, sf, ws, rn, D, xb, pre)? };
        }
        Ok(())
    }

    /// sum_attn on stream `s` over the n rows at y (musev halves)
    pub(super) fn sum_attn_on(&self, s: &Stream, y: DevPtr, n: usize, li: usize) -> Result<()> {
        self.comm.sum_f32_mask(s, y, y, n * D, self.red.ptr(), self.lay[li].mask)
    }

    /// sum_mlp on stream `s`: y (f32) = the sum of every rank's yb (bf16), n rows (musev halves)
    pub(super) fn sum_mlp_on(&self, s: &Stream, yb: DevPtr, y: DevPtr, n: usize) -> Result<()> {
        self.comm.sum_bf16_f32(s, yb, y, n * D, self.red.ptr())
    }

    /// y (f32 [n][D]) = the sum of the o_proj partials of the ranks holding attention in layer li, in place
    pub(super) fn sum_attn(&self, m: &Model, n: usize, li: usize) -> Result<()> {
        self.sum_attn_rows(m, &m.s, 0, n, li)
    }

    /// `sum_attn` of rows r0..r0 + n on stream s
    pub(super) fn sum_attn_rows(&self, m: &Model, s: &Stream, r0: usize, n: usize, li: usize) -> Result<()> {
        let y = m.b.y.at(r0 * D);
        self.comm.sum_f32_mask(s, y, y, n * D, self.red.ptr(), self.lay[li].mask)
    }

    /// (split prompt halves) `sum_attn_rows` with the sum as bf16 in yb rows r0.. (Ok(false): not taken, nothing
    /// enqueued). MUSE_SUM16=0: never.
    pub(super) fn sum_attn_rows16(&self, m: &Model, s: &Stream, r0: usize, n: usize, li: usize) -> Result<bool> {
        if !sum16_on() || self.lay[li].mask != (1u32 << self.comm.world()) - 1 {
            return Ok(false);
        }
        self.comm.sum_to_bf16(s, m.b.y.at(r0 * D), m.b.yb.at(r0 * D), n * D, false)
    }

    /// (split prompt halves) `sum_mlp_rows` with the sum as bf16 in place in yb (Ok(false): not taken)
    pub(super) fn sum_mlp_rows16(&self, m: &Model, s: &Stream, r0: usize, n: usize) -> Result<bool> {
        if !sum16_on() {
            return Ok(false);
        }
        self.comm.sum_to_bf16(s, m.b.yb.at(r0 * D), m.b.yb.at(r0 * D), n * D, true)
    }

    /// Prompt rows of a piece computed and sent first, before the rest of its o_proj / down_proj rows (musev: the
    /// first half's copies to the other cards run beside the second half's GEMM; every row's bits are those of the
    /// whole piece). 0: no split (MUSE_TP_OVERLAP=0, a transport without push_early, or under 256 rows). A multiple
    /// of 128: the down_proj GEMM's row tiles and its tiled activation scales split there.
    pub(super) fn split_rows(&self, n: usize) -> usize {
        if n < 256 || !self.comm.overlaps() || std::env::var("MUSE_TP_OVERLAP").is_ok_and(|v| v == "0") {
            return 0;
        }
        n / 2 / 128 * 128
    }

    /// o_proj partial rows 0..h (of n) of layer li are on the stream
    pub(super) fn early_attn(&self, m: &Model, h: usize, n: usize, li: usize) -> Result<()> {
        if self.lay[li].mask & (1 << self.rank) == 0 {
            return Ok(());
        }
        self.comm.push_early(&m.s, m.b.y.ptr(), n * D * 4, h * D * 4)
    }

    /// MLP output rows 0..h (of n) are on the stream
    pub(super) fn early_mlp(&self, m: &Model, h: usize, n: usize) -> Result<()> {
        self.comm.push_early(&m.s, m.b.yb.ptr(), n * D * 2, h * D * 2)
    }

    /// y (f32 [n][D]) = the sum of every rank's MLP output yb (bf16 [n][D])
    pub(super) fn sum_mlp(&self, m: &Model, n: usize) -> Result<()> {
        self.sum_mlp_rows(m, &m.s, 0, n)
    }

    /// `sum_mlp` of rows r0..r0 + n on stream s
    pub(super) fn sum_mlp_rows(&self, m: &Model, s: &Stream, r0: usize, n: usize) -> Result<()> {
        self.comm.sum_bf16_f32(s, m.b.yb.at(r0 * D), m.b.y.at(r0 * D), n * D, self.red.ptr())
    }

    /// y (f32 [n]) = the sum of every rank's y, in place (the split drafter)
    pub(crate) fn sum_any(&self, s: &Stream, y: DevPtr, n: usize) -> Result<()> {
        self.comm.sum_f32(s, y, y, n, self.red.ptr())
    }

    /// this rank's logits scratch [LOGIT_MAX][vh]
    pub(crate) fn lg_ptr(&self) -> DevPtr {
        self.lg.ptr()
    }

    /// logits (f32 [rows][VOCAB], the shared logits buffer) of the normed rows hf: this rank's vocabulary rows, then
    /// gathered from every rank
    pub(super) unsafe fn logits(&self, m: &Model, rows: usize, prompt: bool) -> Result<()> {
        let h = &m.head;
        unsafe {
            if prompt {
                m.gemv_f4_raw(self.lg.ptr(), self.vh, m.b.hf.ptr(), D, rows, h.codes.ptr(), h.sf.ptr(), h.ws.ptr(), self.vh, D)?;
            } else {
                m.gemv_dec_raw(self.lg.ptr(), self.vh, m.b.hf.ptr(), D, rows, h.codes.ptr(), h.sf.ptr(), h.ws.ptr(), self.vh, D)?;
            }
        }
        // f32 as u16 pairs: the gather only moves bits
        let w: Vec<usize> = self.vhs.iter().map(|&v| 2 * v).collect();
        self.comm.gather_cols_var(&m.s, self.lg.ptr(), m.b.logits.ptr(), self.lgs.ptr(), rows, &w)
    }
}

/// MUSE_SUM16=0: the split prompt halves' sums stay f32 (default on: bf16, where the transport has it)
fn sum16_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MUSE_SUM16").map_or(true, |v| v != "0"))
}

/// Every rank's per-layer share and vocabulary rows. World 2: kv head = rank in every layer, FF halves, vocabulary
/// halves. World 3 (plan A): layer li is the t-th layer of its kind (sliding / global, so both
/// kinds spread evenly); its kv head g lives on rank (t + g) % 3 and rank (t + 2) % 3 holds no attention there and
/// takes MUSE_TP_IDLE_FF blocks of 128 MLP features (default 64), the other two half of the rest each (even block
/// counts: down_proj's KSD split stays in 64s). Vocabulary 67,360 / 67,360 / 67,328 rows.
fn shares(rank: usize, world: usize) -> Result<(Vec<LayerShare>, Vec<usize>)> {
    let blocks = FF / 128;
    if world == 2 {
        let ff = FF / 2;
        let l = LayerShare { grp: Some(rank), ff: (rank * ff, (rank + 1) * ff), mask: 3 };
        return Ok((vec![l; NL], vec![VOCAB / 2; 2]));
    }
    let idle: usize = std::env::var("MUSE_TP_IDLE_FF").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    ensure!(idle % 2 == 0 && idle <= blocks && (blocks - idle) % 4 == 0,
        "MUSE_TP_IDLE_FF={idle}: an even block count leaving the other two ranks even halves of {blocks}");
    let hold = (blocks - idle) / 2;
    let (mut si, mut gi) = (0, 0);
    let mut lay = Vec::with_capacity(NL);
    for li in 0..NL {
        let t = if is_sliding(li) { si += 1; si - 1 } else { gi += 1; gi - 1 };
        let holder = [t % 3, (t + 1) % 3];
        let nb = |r: usize| if holder.contains(&r) { hold } else { idle };
        let f0: usize = (0..rank).map(nb).sum::<usize>() * 128;
        let grp = holder.iter().position(|&h| h == rank);
        lay.push(LayerShare { grp, ff: (f0, f0 + nb(rank) * 128), mask: (1 << holder[0]) | (1 << holder[1]) });
    }
    Ok((lay, vec![67_360, 67_360, VOCAB - 2 * 67_360]))
}

/// An NVFP4 W4A16 weight of row ranges of several tensors (concatenated in order), all columns.
pub(crate) fn nv4_rows(ck: &Checkpoint, parts: &[(&str, (usize, usize))]) -> Result<Nv4> {
    let (mut codes, mut sf, mut ws) = (Vec::new(), Vec::new(), Vec::new());
    let mut k0 = 0;
    for &(p, (r0, r1)) in parts {
        let t = ck.get(&format!("{p}.weight"))?;
        ensure!(t.dtype == "U8" && t.shape.len() == 2, "{p}: {} {:?}", t.dtype, t.shape);
        let (n, k) = (t.shape[0], t.shape[1] * 2);
        ensure!(r0 < r1 && r1 <= n, "{p}: rows {r0}..{r1} of {n}");
        ensure!(k0 == 0 || k0 == k, "{p}: k {k} != {k0}");
        k0 = k;
        let c = ck.read(&format!("{p}.weight"))?;
        codes.extend_from_slice(&c[r0 * k / 2..r1 * k / 2]);
        let s = ck.read(&format!("{p}.weight_scale"))?;
        ensure!(s.len() == n * k / 16, "{p}: scales {} != {}", s.len(), n * k / 16);
        sf.extend_from_slice(&s[r0 * k / 16..r1 * k / 16]);
        ws.extend(std::iter::repeat_n(scale2(ck, p)?, r1 - r0));
    }
    let n = ws.len();
    Ok(Nv4 { n, k: k0, codes: DeviceBuffer::from_slice(&codes)?, sf: DeviceBuffer::from_slice(&sf)?, ws: DeviceBuffer::from_slice(&ws)? })
}

/// An NVFP4 W4A16 weight of input columns k0..k1 of one tensor (row-parallel linear).
pub(crate) fn nv4_cols(ck: &Checkpoint, p: &str, (k0, k1): (usize, usize)) -> Result<Nv4> {
    let t = ck.get(&format!("{p}.weight"))?;
    ensure!(t.dtype == "U8" && t.shape.len() == 2, "{p}: {} {:?}", t.dtype, t.shape);
    let (n, k) = (t.shape[0], t.shape[1] * 2);
    ensure!(k0 < k1 && k1 <= k && k0 % 64 == 0 && k1 % 64 == 0, "{p}: columns {k0}..{k1} of {k}");
    let c = ck.read(&format!("{p}.weight"))?;
    let s = ck.read(&format!("{p}.weight_scale"))?;
    ensure!(s.len() == n * k / 16, "{p}: scales {} != {}", s.len(), n * k / 16);
    let (mut codes, mut sf) = (Vec::with_capacity(n * (k1 - k0) / 2), Vec::with_capacity(n * (k1 - k0) / 16));
    for r in 0..n {
        codes.extend_from_slice(&c[r * k / 2 + k0 / 2..r * k / 2 + k1 / 2]);
        sf.extend_from_slice(&s[r * k / 16 + k0 / 16..r * k / 16 + k1 / 16]);
    }
    let ws = vec![scale2(ck, p)?; n];
    Ok(Nv4 { n, k: k1 - k0, codes: DeviceBuffer::from_slice(&codes)?, sf: DeviceBuffer::from_slice(&sf)?, ws: DeviceBuffer::from_slice(&ws)? })
}

fn scale2(ck: &Checkpoint, p: &str) -> Result<f32> {
    ck.scalar(&format!("{p}.weight_scale_2")).or_else(|_| -> Result<f32> {
        let b = ck.read(&format!("{p}.weight_scale_2"))?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    })
}

// ---- serving: the calls rank 0 sends, the followers' replay ----

/// One state-changing model call. `img`: picture rows of the forward (row index into its rows, 6656 bf16), which
/// rank 0's vision encoder made.
#[derive(Clone, Debug, PartialEq)]
pub enum Call {
    Stop,
    Prefill { slot: usize, toks: Vec<u32>, want: Vec<usize>, img: Vec<(usize, Vec<u16>)> },
    Step { items: Vec<(usize, Vec<u32>)>, logit_rows: Vec<usize>, img: Vec<(usize, Vec<u16>)> },
    Commit { slot: usize, n: usize },
    CommitMany { c: Vec<(usize, usize)> },
    Reset { slot: usize },
    SnapSave { slot: usize, id: u64 },
    SnapRestore { slot: usize, id: u64 },
    Park { slot: usize, snap: u64, id: u64 },
    Unpark { slot: usize, id: u64 },
    Drop { ids: Vec<u64> },
    /// load the split drafter (Model::load_dflash's arguments)
    Drafter { dir: String, taps: Vec<usize>, norm: bool },
    /// Model::dflash_draft_ks (per item drafts 1..=15)
    Draft { items: Vec<(usize, u32)>, ks: Vec<usize> },
}

struct W(Vec<u8>);
impl W {
    fn u(&mut self, v: usize) {
        self.0.extend_from_slice(&(v as u64).to_le_bytes());
    }
    fn us(&mut self, v: &[usize]) {
        self.u(v.len());
        v.iter().for_each(|&x| self.u(x));
    }
    fn toks(&mut self, v: &[u32]) {
        self.u(v.len());
        v.iter().for_each(|&x| self.0.extend_from_slice(&x.to_le_bytes()));
    }
    fn img(&mut self, v: &[(usize, Vec<u16>)]) {
        self.u(v.len());
        for (r, row) in v {
            self.u(*r);
            self.u(row.len());
            row.iter().for_each(|&x| self.0.extend_from_slice(&x.to_le_bytes()));
        }
    }
}

struct R<'a>(&'a [u8], usize);
impl R<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        ensure!(self.1 + n <= self.0.len(), "tp call: truncated message");
        let s = &self.0[self.1..self.1 + n];
        self.1 += n;
        Ok(s)
    }
    fn u(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize)
    }
    fn us(&mut self) -> Result<Vec<usize>> {
        let n = self.u()?;
        (0..n).map(|_| self.u()).collect()
    }
    fn toks(&mut self) -> Result<Vec<u32>> {
        let n = self.u()?;
        Ok(self.take(n * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn img(&mut self) -> Result<Vec<(usize, Vec<u16>)>> {
        let n = self.u()?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let r = self.u()?;
            let k = self.u()?;
            v.push((r, self.take(k * 2)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()));
        }
        Ok(v)
    }
}

impl Call {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W(vec![]);
        match self {
            Call::Stop => w.0.push(0),
            Call::Prefill { slot, toks, want, img } => {
                w.0.push(1);
                w.u(*slot);
                w.toks(toks);
                w.us(want);
                w.img(img);
            }
            Call::Step { items, logit_rows, img } => {
                w.0.push(2);
                w.u(items.len());
                for (s, t) in items {
                    w.u(*s);
                    w.toks(t);
                }
                w.us(logit_rows);
                w.img(img);
            }
            Call::Commit { slot, n } => {
                w.0.push(3);
                w.u(*slot);
                w.u(*n);
            }
            Call::CommitMany { c } => {
                w.0.push(4);
                w.u(c.len());
                for &(s, n) in c {
                    w.u(s);
                    w.u(n);
                }
            }
            Call::Reset { slot } => {
                w.0.push(5);
                w.u(*slot);
            }
            Call::SnapSave { slot, id } => {
                w.0.push(6);
                w.u(*slot);
                w.u(*id as usize);
            }
            Call::SnapRestore { slot, id } => {
                w.0.push(7);
                w.u(*slot);
                w.u(*id as usize);
            }
            Call::Park { slot, snap, id } => {
                w.0.push(8);
                w.u(*slot);
                w.u(*snap as usize);
                w.u(*id as usize);
            }
            Call::Unpark { slot, id } => {
                w.0.push(9);
                w.u(*slot);
                w.u(*id as usize);
            }
            Call::Drop { ids } => {
                w.0.push(10);
                w.u(ids.len());
                ids.iter().for_each(|&i| w.u(i as usize));
            }
            Call::Drafter { dir, taps, norm } => {
                w.0.push(11);
                w.u(dir.len());
                w.0.extend_from_slice(dir.as_bytes());
                w.us(taps);
                w.u(*norm as usize);
            }
            Call::Draft { items, ks } => {
                w.0.push(12);
                w.u(items.len());
                for &(s, a) in items {
                    w.u(s);
                    w.u(a as usize);
                }
                for &k in ks {
                    w.u(k);
                }
            }
        }
        w.0
    }

    pub fn decode(b: &[u8]) -> Result<Call> {
        let Some(&tag) = b.first() else { bail!("tp call: empty message") };
        let mut r = R(b, 1);
        let c = match tag {
            0 => Call::Stop,
            1 => Call::Prefill { slot: r.u()?, toks: r.toks()?, want: r.us()?, img: r.img()? },
            2 => {
                let n = r.u()?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push((r.u()?, r.toks()?));
                }
                Call::Step { items, logit_rows: r.us()?, img: r.img()? }
            }
            3 => Call::Commit { slot: r.u()?, n: r.u()? },
            4 => {
                let n = r.u()?;
                let mut c = Vec::with_capacity(n);
                for _ in 0..n {
                    c.push((r.u()?, r.u()?));
                }
                Call::CommitMany { c }
            }
            5 => Call::Reset { slot: r.u()? },
            6 => Call::SnapSave { slot: r.u()?, id: r.u()? as u64 },
            7 => Call::SnapRestore { slot: r.u()?, id: r.u()? as u64 },
            8 => Call::Park { slot: r.u()?, snap: r.u()? as u64, id: r.u()? as u64 },
            9 => Call::Unpark { slot: r.u()?, id: r.u()? as u64 },
            10 => {
                let n = r.u()?;
                Call::Drop { ids: (0..n).map(|_| r.u().map(|v| v as u64)).collect::<Result<_>>()? }
            }
            11 => {
                let n = r.u()?;
                let dir = String::from_utf8(r.take(n)?.to_vec())?;
                Call::Drafter { dir, taps: r.us()?, norm: r.u()? != 0 }
            }
            12 => {
                let n = r.u()?;
                let items: Vec<(usize, u32)> = (0..n).map(|_| Ok((r.u()?, r.u()? as u32))).collect::<Result<_>>()?;
                let ks = (0..n).map(|_| r.u()).collect::<Result<Vec<_>>>()?;
                Call::Draft { items, ks }
            }
            t => bail!("tp call: unknown tag {t}"),
        };
        ensure!(r.1 == b.len(), "tp call: {} trailing bytes after tag {tag}", b.len() - r.1);
        Ok(c)
    }
}

/// Rank 0's handle on a follower-side object: dropping it tells the followers (with the next call).
pub struct Tag {
    pub id: u64,
    drops: Arc<Mutex<Vec<u64>>>,
}
impl Drop for Tag {
    fn drop(&mut self) {
        if let Ok(mut d) = self.drops.lock() {
            d.push(self.id);
        }
    }
}

/// A prompt-cache snapshot (rank 0's; the followers hold theirs under the tag's id).
pub struct TpSnap {
    pub snap: Snap,
    pub tag: Option<Tag>,
}
/// A parked conversation (rank 0's; the followers hold theirs under the tag's id).
pub struct TpPark {
    pub park: Park,
    pub tag: Option<Tag>,
}

impl Model {
    /// Load the text model with rank `tp`'s share of the weights (None: the whole model, as `load`).
    pub fn load_tp(dir: &Path, slots: usize, ctx: usize, pages: Option<usize>, tp: Option<Tp>) -> Result<Model> {
        Model::load_with(dir, slots, ctx, pages, tp)
    }

    fn leader(&self) -> bool {
        self.tp.as_ref().is_some_and(|t| t.rank == 0)
    }

    /// rank 0: send `c` to the followers (after the drops of objects released since the last call)
    pub(crate) fn lead(&mut self, c: impl FnOnce() -> Result<Call>) -> Result<()> {
        let Some(t) = self.tp.as_mut().filter(|t| t.rank == 0) else { return Ok(()) };
        let ids: Vec<u64> = std::mem::take(&mut *t.drops.lock().unwrap());
        if !ids.is_empty() {
            t.comm.send(&Call::Drop { ids }.encode())?;
        }
        let c = c()?;
        t.comm.send(&c.encode())
    }

    fn new_tag(&mut self) -> Option<Tag> {
        let t = self.tp.as_mut().filter(|t| t.rank == 0)?;
        let id = t.next_id;
        t.next_id += 1;
        Some(Tag { id, drops: t.drops.clone() })
    }

    fn img_host(&self, rows: &[(usize, DevPtr)]) -> Result<Vec<(usize, Vec<u16>)>> {
        let mut v = Vec::with_capacity(rows.len());
        for &(r, p) in rows {
            let mut h = vec![0u16; D];
            unsafe { self.s.memcpy_dtoh(&mut h, p)? };
            v.push((r, h));
        }
        self.s.sync()?;
        Ok(v)
    }

    /// `prefill` / `prefill_spliced` (rows: picture rows, may be empty), on every rank.
    pub fn tp_prefill(&mut self, s: usize, toks: &[u32], want: &[usize], rows: &[(usize, DevPtr)]) -> Result<(Vec<u32>, Vec<f32>)> {
        if self.leader() {
            let img = self.img_host(rows)?;
            self.lead(|| Ok(Call::Prefill { slot: s, toks: toks.to_vec(), want: want.to_vec(), img }))?;
        }
        if rows.is_empty() { self.prefill(s, toks, want) } else { self.prefill_spliced(s, toks, want, rows) }
    }

    /// A decode / verify `forward` (prompt = false) of `items`, on every rank; picture rows in `img_rows` as for forward.
    pub fn tp_step(&mut self, items: &[(usize, &[u32])], logit_rows: &[usize], copy: &[bool]) -> Result<(Vec<u32>, Vec<f32>)> {
        if self.leader() {
            let img = self.img_host(&self.img_rows.clone())?;
            let its = items.iter().map(|&(s, t)| (s, t.to_vec())).collect();
            self.lead(|| Ok(Call::Step { items: its, logit_rows: logit_rows.to_vec(), img }))?;
        }
        self.forward(items, false, logit_rows, copy)
    }

    pub fn tp_commit_rows(&mut self, s: usize, n: usize) -> Result<()> {
        self.lead(|| Ok(Call::Commit { slot: s, n }))?;
        self.commit_rows(s, n)
    }

    pub fn tp_commit_rows_many(&mut self, c: &[(usize, usize)]) -> Result<()> {
        self.lead(|| Ok(Call::CommitMany { c: c.to_vec() }))?;
        self.commit_rows_many(c)
    }

    pub fn tp_reset_slot(&mut self, s: usize) -> Result<()> {
        self.lead(|| Ok(Call::Reset { slot: s }))?;
        self.reset_slot(s)
    }

    pub fn tp_snap_save(&mut self, s: usize) -> Result<TpSnap> {
        let tag = self.new_tag();
        if let Some(t) = &tag {
            let id = t.id;
            self.lead(|| Ok(Call::SnapSave { slot: s, id }))?;
        }
        Ok(TpSnap { snap: self.snap_save(s)?, tag })
    }

    pub fn tp_snap_restore(&mut self, s: usize, sn: &TpSnap) -> Result<()> {
        if let Some(t) = &sn.tag {
            let id = t.id;
            self.lead(|| Ok(Call::SnapRestore { slot: s, id }))?;
        }
        self.snap_restore(s, &sn.snap)
    }

    pub fn tp_park(&mut self, s: usize, sn: &TpSnap) -> Result<TpPark> {
        let tag = self.new_tag();
        if let (Some(t), Some(st)) = (&tag, &sn.tag) {
            let (id, snap) = (t.id, st.id);
            self.lead(|| Ok(Call::Park { slot: s, snap, id }))?;
        }
        Ok(TpPark { park: self.park(s, &sn.snap)?, tag })
    }

    pub fn tp_unpark(&mut self, s: usize, pk: &TpPark) -> Result<()> {
        if let Some(t) = &pk.tag {
            let id = t.id;
            self.lead(|| Ok(Call::Unpark { slot: s, id }))?;
        }
        self.unpark(s, &pk.park)
    }

    /// rank 0: the followers stop (their `follow` returns)
    pub fn tp_stop(&mut self) -> Result<()> {
        self.lead(|| Ok(Call::Stop))
    }

    /// Rank > 0: replay rank 0's calls until it stops or the link closes. Returns the calls replayed.
    pub fn follow(&mut self) -> Result<u64> {
        ensure!(self.tp.as_ref().is_some_and(|t| t.rank > 0), "follow: not a follower rank");
        let mut snaps: std::collections::HashMap<u64, Snap> = Default::default();
        let mut parks: std::collections::HashMap<u64, Park> = Default::default();
        let mut n = 0u64;
        loop {
            let b = match self.tp.as_mut().unwrap().comm.recv() {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("muse follow: link closed ({e:#}) after {n} calls");
                    return Ok(n);
                }
            };
            n += 1;
            match Call::decode(&b)? {
                Call::Stop => return Ok(n),
                Call::Prefill { slot, toks, want, img } => {
                    let (rows, _keep) = self.img_upload(&img)?;
                    if rows.is_empty() { self.prefill(slot, &toks, &want)?; } else { self.prefill_spliced(slot, &toks, &want, &rows)?; }
                }
                Call::Step { items, logit_rows, img } => {
                    let (rows, _keep) = self.img_upload(&img)?;
                    self.img_rows = rows;
                    let its: Vec<(usize, &[u32])> = items.iter().map(|(s, t)| (*s, t.as_slice())).collect();
                    let copy = vec![false; logit_rows.len()];
                    self.forward(&its, false, &logit_rows, &copy)?;
                }
                Call::Commit { slot, n } => self.commit_rows(slot, n)?,
                Call::CommitMany { c } => self.commit_rows_many(&c)?,
                Call::Reset { slot } => self.reset_slot(slot)?,
                Call::SnapSave { slot, id } => {
                    let sn = self.snap_save(slot)?;
                    snaps.insert(id, sn);
                }
                Call::SnapRestore { slot, id } => {
                    let sn = snaps.get(&id).with_context(|| format!("follow: no snapshot {id}"))?;
                    self.snap_restore(slot, sn)?;
                }
                Call::Park { slot, snap, id } => {
                    let sn = snaps.get(&snap).with_context(|| format!("follow: no snapshot {snap} to park"))?;
                    let pk = self.park(slot, sn)?;
                    parks.insert(id, pk);
                }
                Call::Unpark { slot, id } => {
                    let pk = parks.get(&id).with_context(|| format!("follow: no park {id}"))?;
                    self.unpark(slot, pk)?;
                }
                Call::Drafter { dir, taps, norm } => {
                    let taps = taps.try_into().map_err(|t| anyhow::anyhow!("follow: drafter taps {t:?}"))?;
                    self.load_dflash(Path::new(&dir), taps, norm)?;
                }
                Call::Draft { items, ks } => {
                    self.dflash_draft_ks(&items, &ks)?;
                }
                Call::Drop { ids } => {
                    for i in ids {
                        snaps.remove(&i);
                        parks.remove(&i);
                    }
                }
            }
        }
    }

    /// picture rows from rank 0 onto this rank's device: (row, device row) and the buffer holding them
    fn img_upload(&self, img: &[(usize, Vec<u16>)]) -> Result<(Vec<(usize, DevPtr)>, Option<DeviceBuffer<u16>>)> {
        if img.is_empty() {
            return Ok((vec![], None));
        }
        let mut h = Vec::with_capacity(img.len() * D);
        for (_, r) in img {
            ensure!(r.len() == D, "follow: picture row of {} values", r.len());
            h.extend_from_slice(r);
        }
        let buf = DeviceBuffer::from_slice(&h)?;
        let rows = img.iter().enumerate().map(|(j, (r, _))| (*r, buf.at(j * D))).collect();
        Ok((rows, Some(buf)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_round_trip() {
        let cs = vec![
            Call::Stop,
            Call::Prefill { slot: 2, toks: vec![1, 2, 200092], want: vec![2], img: vec![(2, vec![7u16; 5])] },
            Call::Step { items: vec![(0, vec![5, 6]), (3, vec![9])], logit_rows: vec![0, 1, 2], img: vec![] },
            Call::Commit { slot: 1, n: 3 },
            Call::CommitMany { c: vec![(0, 1), (2, 16)] },
            Call::Reset { slot: 3 },
            Call::SnapSave { slot: 0, id: 9 },
            Call::SnapRestore { slot: 1, id: 9 },
            Call::Park { slot: 1, snap: 9, id: 10 },
            Call::Unpark { slot: 2, id: 10 },
            Call::Drop { ids: vec![9, 10] },
            Call::Drafter { dir: "/m/x-assistant".into(), taps: vec![0, 12, 24, 36, 48], norm: false },
            Call::Draft { items: vec![(0, 7), (3, 201818)], ks: vec![5, 15] },
        ];
        for c in cs {
            assert_eq!(Call::decode(&c.encode()).unwrap(), c);
        }
    }
}
