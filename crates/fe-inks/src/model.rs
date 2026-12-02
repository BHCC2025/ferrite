//! The whole model on one rank of `world` (1 or 2): weights loaded once (attention, head, routed experts through
//! fe-moe), the engine's per-layer caches, the fabric for the reduces and the logits gather. `forward` runs rows at the
//! next positions of the current sequence; afterwards both ranks hold the full-vocabulary logits of those rows.
//!
//! Serving (fe-server `--engine inks`, `Model::load_serve` / `with_served`): the engine's lanes map their
//! full-attention K / V as they grow (`KvMem::Lazy`), so a lane holds only the memory its positions use, and a
//! conversation can leave its lane without a copy (the park pool: `VmBuffer::detach` / `attach`). `forward_serve` runs
//! the rows of several lanes in one pass at positions the scheduler gives and computes logits only for the last `nlog`
//! rows of each segment. The prompt cache's snapshots (`snap_save` / `snap_restore`) hold what a resume at a position
//! cannot reuse in place: the sliding layers' last `window` K / V rows (their rings are reused modulo) and every layer's
//! convolution states; the full-attention K / V of positions below the mark stays in the lane.
//!
//! TP2 serving: rank 0 (the server) sends every state-changing serving call to rank 1 before running it
//! (crate::follow); rank 1 runs `Model::follow` and replays them. Only rank 0 reads logits.
use crate::engine::{kv_prefix_bytes, Engine, Hooks, KvMem, Seg, TapView};
use crate::follow::{self, Call};
use crate::moe::Moe;
use crate::st::MultiSt;
use crate::weights::{embed_rows, Globals, LayerW, Loader};
use crate::InksConfig;
use anyhow::{bail, ensure, Context as _, Result};
use fe_cuda::{memcpy_dtoh, memcpy_htod, DevPtr, DeviceBuffer, Stream, VmHandles};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use fe_exl3::linear::{Dtype, Linear, Workspace};

/// Serving shape of a rank (both ranks must agree; checked at connect).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opts {
    /// rows of one segment at most (a prompt chunk)
    pub cap: usize,
    /// positions of a lane
    pub ctx: usize,
    pub lanes: usize,
    /// logit rows of one segment at most
    pub max_logit_rows: usize,
    /// 6-bit full-attention K / V (INKS_KV=6, the engine default; 16 = bf16)
    pub kvq6: bool,
    /// passes of 1-row decode segments through the decode path (crate::dec; INKS_DEC=0 turns it off)
    pub dec: bool,
    /// the model's draft head is loaded for drafting (INKS_DRAFT=0: not loaded)
    pub draft: bool,
}

impl Opts {
    /// INKS_CHUNK (2048), INKS_LANES (4), the context given.
    pub fn from_env(ctx: usize) -> Opts {
        let e = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(d);
        Opts { cap: e("INKS_CHUNK", 2048).clamp(16, 8192), ctx, lanes: e("INKS_LANES", 4).clamp(1, 8), max_logit_rows: 64,
            kvq6: crate::engine::kv6_default(), dec: std::env::var("INKS_DEC").map_or(true, |v| v.trim() != "0"),
            draft: std::env::var("INKS_DRAFT").map_or(true, |v| v.trim() != "0") }
    }
    fn words(&self) -> Vec<u8> {
        [self.cap, self.ctx, self.lanes, self.max_logit_rows, self.kvq6 as usize, self.dec as usize, self.draft as usize, attn_word()].iter().flat_map(|v| (*v as u64).to_le_bytes()).collect()
    }
}

/// The attention settings both ranks must share (INKS_ATTN, INKS_ATTN_DECODE: they pick kernels with other roundings), as
/// one word for the rank shape check.
fn attn_word() -> usize {
    let v = format!("{}|{}", std::env::var("INKS_ATTN").unwrap_or_default(), std::env::var("INKS_ATTN_DECODE").unwrap_or_default());
    v.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3)) as usize
}

/// The softcapped f32 value of every bf16 bit pattern, `cap * (bf16 / cap).tanh()` exactly as the logits were softcapped
/// row by row: a row is mapped through it (no tanh per logit), and the greedy pick (the lowest index of the largest
/// softcapped value) is bit for bit the pick of the softcapped row.
fn softcap_table(cap: f32) -> &'static [f32] {
    static T: std::sync::OnceLock<(u32, Vec<f32>)> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| (cap.to_bits(), (0..=u16::MAX).map(|b| cap * (crate::taps::bf16_to_f32(b) / cap).tanh()).collect()));
    assert_eq!(t.0, cap.to_bits(), "softcap table built for another cap");
    &t.1
}

/// Plain decode rows of the drafting lane staged before one draft-context extend.
const STAGE_ROWS: usize = 64;

/// The rows the decode path is planned for (its nmax): the lanes' one-row decode steps and a whole verify (the anchor and up
/// to SPEC_ROWS - 1 drafted or copied rows), at most the chunk. A verify of more rows than nmax falls back to the reference
/// layer path (with nmax = lanes = 4, every verify of more than 4 rows did, ~140 ms a pass instead of ~60-80).
pub fn dec_rows(lanes: usize, cap: usize) -> usize {
    lanes.max(crate::engine::SPEC_ROWS).min(cap)
}

struct Hk<'a> {
    fab: Option<&'a fe_fabric::Fabric>,
    moe: &'a Moe,
    hidden: usize,
    hashes: Option<&'a mut Vec<(String, u64)>>,
}

/// FNV-1a 64 over bytes.
pub fn fnv(b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Hash of a device tensor view (rows x cols elements, `ld` apart; 4-byte elements when f32, else 2).
pub fn hash_view(s: &Stream, v: &TapView, esz: usize) -> Result<u64> {
    s.sync()?;
    let mut raw = vec![0u8; ((v.rows - 1) * v.ld + v.cols) * esz];
    memcpy_dtoh(&mut raw, v.p)?;
    let mut h = Vec::with_capacity(v.rows * v.cols * esz);
    for r in 0..v.rows {
        h.extend_from_slice(&raw[r * v.ld * esz..(r * v.ld + v.cols) * esz]);
    }
    Ok(fnv(&h))
}

impl Hooks for Hk<'_> {
    fn tap(&mut self, s: &Stream, name: &str, v: TapView) -> Result<()> {
        if let Some(hs) = self.hashes.as_mut() {
            let esz = if v.f32 || name.ends_with("router_idx") { 4 } else { 2 };
            hs.push((name.to_string(), hash_view(s, &v, esz)?));
        }
        Ok(())
    }
    fn reduce(&mut self, s: &Stream, p: DevPtr, n: usize) -> Result<()> {
        if let Some(f) = self.fab {
            f.all_reduce_sum(s, p, p, n, fe_fabric::DataType::F32)?;
        }
        Ok(())
    }
    fn moe(&mut self, s: &Stream, l: usize, xm: DevPtr, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize) -> Result<()> {
        self.moe.forward(s, l, xm, self.hidden, ids, wts, out, rows)
    }
    fn moe_family(&mut self, s: &Stream, l: usize, xm: DevPtr, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize, prefill: bool) -> Result<()> {
        self.moe.forward_family(s, l, xm, self.hidden, ids, wts, out, rows, prefill)
    }
}

/// The draft head's taps of every row of a forward (`Model::enable_taps`): bf16 [cap][taps][hidden], slot t = the input of layer
/// mtp.taps[t] (the current attention-residual block's partial, SGLang's `state.partial`), the last slot the final-norm
/// output. Rows in segment order, as `logits`.
pub struct TapCap {
    pub buf: DeviceBuffer<u16>,
    /// tap slot of each layer (None: not tapped)
    slot: Vec<Option<usize>>,
    nt: usize,
    _m: fe_cuda::Module,
    copy: fe_cuda::Function,
}

/// Timings of the last forward (ms), when profiling is on.
#[derive(Default, Clone, Debug)]
pub struct Prof {
    pub layer_ms: Vec<f64>,
    pub head_ms: f64,
}

pub struct Model<'a> {
    pub ld: &'a Loader<'a>,
    pub eng: Engine,
    pub fab: Option<fe_fabric::Fabric>,
    pub layers: Vec<LayerW>,
    pub g: Globals,
    pub head: Linear,
    pub moe: Moe,
    ws: Workspace,
    blocks: DeviceBuffer<u16>,
    hb: [DeviceBuffer<u16>; 2],
    hf: DeviceBuffer<f32>,
    hn: DeviceBuffer<u16>,
    x: DeviceBuffer<u16>,
    lg: DeviceBuffer<u16>,
    /// [rank][rows][head rows a rank] after the gather
    pub lgall: DeviceBuffer<u16>,
    /// positions done in each lane's current sequence
    pub lane_pos: Vec<usize>,
    /// each lane's pictures (`set_images`): rows that replace the embedding of image ids (`fe_ink::images::IMG_ID_BASE | n`)
    pub lane_images: Vec<Vec<fe_ink::engine::ImageSpan>>,
    /// rows of the last forward
    pub rows: usize,
    pub prof: Option<Prof>,
    /// when Some: a hash of every intermediate of each forward (determinism checks), appended in order
    pub hashes: Option<Vec<(String, u64)>>,
    /// the draft taps of the last forward (None until `enable_taps`)
    pub taps: Option<TapCap>,
    /// when Some (`enable_dec`): passes whose segments are all 1-row decode segments run through the decode path
    /// (dec.rs: the same bits as the reference decode family, one captured graph per row count)
    pub dec: Option<crate::dec::Dec>,
    /// the decode path replays its captured graphs (INKS_DEC_GRAPH=0: plain launches)
    pub dec_graph: bool,
    /// serving shape (lanes 0: not loaded for serving)
    pub opts: Opts,
    /// rank 0 of two serving: calls go to the follower first
    mirror: bool,
    snaps: Vec<Option<DeviceBuffer<u8>>>,
    parked: HashMap<usize, Vec<VmHandles>>,
    /// the draft head (serving, `Opts::draft`)
    pub drafter: Option<crate::draft::Draft>,
    /// the lane whose forwards feed the draft context (between `draft_begin` and `draft_end`)
    pub draft_lane: Option<usize>,
    /// the last committed row's taps (the draft's f_rnn input): a row of the tap buffer or of the stage
    last_tap: DevPtr,
    /// taps of plain decode rows of the drafting lane, added to the draft context in one extend before the next draft
    stage: Option<DeviceBuffer<u16>>,
    staged: usize,
    /// first position of the last verify (`spec_verify`)
    spec_pos0: usize,
    /// MemAvailable after the load, the smaller of the two ranks (bytes; serving)
    pub mem_available: usize,
    pub load_s: f64,
}

impl<'a> Model<'a> {
    /// Load everything for rank `ld.rank` of `ld.world`; `cap` rows a forward, `ctx` positions a sequence.
    /// `blocks_n`: the EXL3 GEMV program target (`fe_exl3::linear::default_blocks(sm count)`).
    pub fn load(ld: &'a Loader<'a>, fab: Option<fe_fabric::Fabric>, cap: usize, ctx: usize, blocks_n: u32) -> Result<Model<'a>> {
        Self::load_with(ld, fab, cap, ctx, blocks_n, false, cap)
    }

    /// `load`; `lazy`: lanes map their full-attention K / V as they grow (serving).
    /// `logit_rows`: rows the head output and its gathered copy hold (cap for `load`: every row of a forward; serving:
    /// `Opts::max_logit_rows`, see `serve_logit_rows`).
    pub fn load_with(ld: &'a Loader<'a>, fab: Option<fe_fabric::Fabric>, cap: usize, ctx: usize, blocks_n: u32, lazy: bool,
        logit_rows: usize) -> Result<Model<'a>> {
        ensure!((ld.world == 1) == fab.is_none(), "a fabric for two ranks only");
        let t = ld.c.text.clone();
        let d = t.hidden;
        let eng = Engine::new_with(ld.c.clone(), ld.rank, ld.world, cap, ctx, lazy)?;
        let t0 = std::time::Instant::now();
        let layers: Vec<LayerW> = (0..t.layers).map(|l| LayerW::load(ld, &eng.xk, blocks_n, l)).collect::<Result<_>>()?;
        let g = Globals::load(ld)?;
        let head = ld.linear(&eng.xk, "model.llm.unembed_q", blocks_n)?;
        let mut moe = Moe::new(t.layers, cap)?;
        for l in 0..t.layers {
            moe.load(ld, l)?;
        }
        eprintln!("rank {}: weights loaded in {:.1} s", ld.rank, t0.elapsed().as_secs_f64());
        let mut all: Vec<&Linear> = layers.iter().flat_map(|lw| lw.linears()).collect();
        all.push(&head);
        let ws = Workspace::new(&all, cap as u32)?;
        let nv = head.n as usize;
        Ok(Model {
            blocks: DeviceBuffer::alloc(16 * cap * d)?,
            hb: [DeviceBuffer::alloc(cap * d)?, DeviceBuffer::alloc(cap * d)?],
            hf: DeviceBuffer::alloc(cap * d)?,
            hn: DeviceBuffer::alloc(cap * d)?,
            x: DeviceBuffer::alloc(cap * d)?,
            lg: DeviceBuffer::alloc(logit_rows.clamp(1, cap) * nv)?,
            lgall: DeviceBuffer::alloc(logit_rows.clamp(1, cap) * nv * ld.world)?,
            ld,
            eng,
            fab,
            layers,
            g,
            head,
            moe,
            ws,
            lane_pos: vec![0],
            lane_images: vec![Vec::new()],
            rows: 0,
            prof: None,
            hashes: None,
            taps: None,
            dec: None,
            dec_graph: std::env::var("INKS_DEC_GRAPH").map(|v| v != "0").unwrap_or(true),
            opts: Opts { cap, ctx, lanes: 0, max_logit_rows: cap, kvq6: crate::engine::kv6_default(), dec: false, draft: false },
            mirror: false,
            snaps: Vec::new(),
            parked: HashMap::new(),
            drafter: None,
            draft_lane: None,
            last_tap: DevPtr(0),
            stage: None,
            staged: 0,
            spec_pos0: 0,
            mem_available: 0,
            load_s: 0.0,
        })
    }

    /// Record the draft head's taps of every forward from now on (see `TapCap`).
    pub fn enable_taps(&mut self) -> Result<()> {
        let c = &self.ld.c;
        let (d, nt) = (c.text.hidden, c.mtp.taps.len());
        let mut slot = vec![None; c.text.layers];
        for (t, &l) in c.mtp.taps.iter().enumerate() {
            if l < c.text.layers {
                slot[l] = Some(t);
            } else {
                ensure!(t == nt - 1, "the final-norm tap must be the last");
            }
        }
        let m = fe_cuda::Module::load(crate::draft::K_DRAFT_CUBIN)?;
        let copy = m.function("drs_copy_rows")?;
        self.taps = Some(TapCap { buf: DeviceBuffer::alloc(self.eng.cap * nt * d)?, slot, nt, _m: m, copy });
        Ok(())
    }

    /// Run `ids` on lane 0 as speculative rows (the anchor and drafts of one verify: at most engine::SPEC_ROWS); afterwards
    /// `rollback(keep)` keeps the first `keep` of them.
    pub fn forward_spec(&mut self, ids: &[u32]) -> Result<()> {
        self.forward_spec_lane(0, ids)
    }

    /// `forward_spec` on `lane` (at its next positions). Engine::spec applies to every segment of a call, so one lane a call.
    pub fn forward_spec_lane(&mut self, lane: usize, ids: &[u32]) -> Result<()> {
        // with the decode path enabled (and room for the rows), the verify runs there: the same bits (rows, K / V, the
        // staged convolution inputs, taps; inks-dgen --spec)
        let fits = self.dec.as_ref().is_some_and(|d| ids.len() <= d.nmax) && ids.len() <= crate::engine::SPEC_ROWS;
        // (INKS_ATTN_DECODE=tcg: the decode path does not yet pick tc per layer type, so the verify stays on layer_segs)
        if fits && self.hashes.is_none() && self.prof.is_none() && self.eng.stages.borrow().is_none() {
            let mut dec = self.dec.take().unwrap();
            let g = self.dec_graph;
            let r = crate::dec::forward_spec_dec(self, &mut dec, lane, ids, g);
            self.dec = Some(dec);
            return r;
        }
        self.eng.spec = true;
        // verify rows are decode-family rows (the GEMV and grouped decode path), so drafting on == off
        let r = self.forward_segs(&[(lane, ids, false)]);
        self.eng.spec = false;
        r
    }

    /// After `forward_spec` of n rows on lane 0: keep its first `keep` rows (positions and convolution states).
    pub fn rollback(&mut self, keep: usize) -> Result<()> {
        self.rollback_lane(0, keep)
    }

    /// After `forward_spec_lane(lane, ..)` (the last forward, n rows): keep its first `keep` rows.
    pub fn rollback_lane(&mut self, lane: usize, keep: usize) -> Result<()> {
        let n = self.rows;
        ensure!(keep >= 1 && keep <= n, "rollback keeping {keep} of {n} rows");
        self.lane_pos[lane] = self.lane_pos[lane] - n + keep;
        self.roll_states(lane, keep)
    }

    /// The convolution states of the lane keeping the first keep verify rows: Engine::rollback, or with INKS_DEC_ROLLBACK=1 and the
    /// decode path up the same copies in one launch (dec.rs) instead of 4 x 3 memcpys a layer.
    fn roll_states(&mut self, lane: usize, keep: usize) -> Result<()> {
        if dec_switch("INKS_DEC_ROLLBACK") {
            if let Some(d) = self.dec.as_mut() {
                return d.rollback(&self.eng, lane, keep);
            }
        }
        self.eng.rollback(lane, keep)
    }

    /// Serving's greedy picks of rows 0..n of the last forward, each equal to `pick_greedy(r)`. INKS_DEC_PICK=1 (with the
    /// decode path): one device launch over the rows with the same softcap table, then one small copy (dec.rs).
    pub fn pick_rows(&mut self, n: usize) -> Result<Vec<u32>> {
        if dec_switch("INKS_DEC_PICK") {
            if let Some(mut d) = self.dec.take() {
                let tab = softcap_table(self.ld.c.text.final_softcap as f32);
                let r = d.argmax_rows(self, n, tab);
                self.dec = Some(d);
                return r;
            }
        }
        (0..n).map(|r| self.pick_greedy(r)).collect()
    }

    fn tap_rows(&self, slot: usize, x: DevPtr, n: usize) -> Result<()> {
        tap_rows_on(&self.taps, &self.eng.s, self.ld.c.text.hidden, slot, x, n)
    }

    /// Every lane to a new sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.lane_pos.iter_mut().for_each(|p| *p = 0);
        self.eng.reset()
    }

    /// `lane` to a new sequence.
    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        self.lane_pos[lane] = 0;
        self.eng.reset_lane(lane)
    }

    /// A new lane (caches and states of its own); returns its index.
    pub fn add_lane(&mut self) -> Result<usize> {
        let i = self.eng.add_lane()?;
        self.lane_pos.push(0);
        self.lane_images.push(Vec::new());
        Ok(i)
    }

    /// Route passes of up to `nmax` 1-row decode segments (one a lane) through the decode path from now on.
    pub fn enable_dec(&mut self, nmax: usize) -> Result<()> {
        self.dec = Some(crate::dec::for_model(self, nmax)?);
        Ok(())
    }

    /// The pictures of `lane`'s request: each span's rows (bf16 [tokens][hidden], rank 0's encode, sent to rank 1 with the
    /// forward) replace the embedding rows of the image ids at positions `pos..pos + tokens`. Both ranks get the same spans.
    /// On rank 0 of two the spans go to rank 1 first (`Call::Images`, the rows as activations over the link).
    pub fn set_images(&mut self, lane: usize, spans: Vec<fe_ink::engine::ImageSpan>) -> Result<()> {
        let d = self.ld.c.text.hidden;
        for sp in &spans {
            ensure!(sp.rows.len() % d == 0 && !sp.rows.is_empty(), "image rows: {} values, not whole rows of {d}", sp.rows.len());
        }
        if spans.is_empty() && self.lane_images[lane].is_empty() {
            return Ok(());
        }
        let same = spans.len() == self.lane_images[lane].len()
            && spans.iter().zip(&self.lane_images[lane]).all(|(a, b)| a.pos == b.pos && std::sync::Arc::ptr_eq(&a.rows, &b.rows));
        if !same {
            self.mirror(&Call::Images { lane, spans: spans.iter().map(|sp| (sp.pos, sp.rows.as_ref().clone())).collect() })?;
        }
        self.lane_images[lane] = spans;
        Ok(())
    }

    /// The embedding rows of a forward's segments (the table's row for a token; zeros for an image id), and the image
    /// rows that replace rows of the forward after embed_norm: (row of the forward, lane, span, first span row, count).
    /// HF `Inkling2NormedEmbedding` normalizes the token embeddings only; the pictures' rows enter as they are (Mini's
    /// engine does the same).
    fn embed_segs(&self, segs: &[(usize, usize, &[u32])]) -> Result<(Vec<u16>, Vec<(usize, usize, usize, usize, usize)>)> {
        let d = self.ld.c.text.hidden;
        let mut out = Vec::new();
        let mut over: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        let mut row = 0;
        for &(lane, pos0, ids) in segs {
            if !ids.iter().any(|&t| fe_ink::images::is_image_id(t)) {
                out.extend(embed_rows(self.ld, ids)?);
                row += ids.len();
                continue;
            }
            for (i, &t) in ids.iter().enumerate() {
                if fe_ink::images::is_image_id(t) {
                    let pos = pos0 + i;
                    let (si, src) = crate::images::image_at(&self.lane_images[lane], pos, d)
                        .ok_or_else(|| anyhow::anyhow!("lane {lane} position {pos}: image id {t:#x} without its picture rows"))?;
                    match over.last_mut() {
                        Some(o) if o.1 == lane && o.2 == si && o.0 + o.4 == row && o.3 + o.4 == src => o.4 += 1,
                        _ => over.push((row, lane, si, src, 1)),
                    }
                    out.extend(std::iter::repeat_n(0u16, d));
                } else {
                    out.extend(embed_rows(self.ld, &[t])?);
                }
                row += 1;
            }
        }
        Ok((out, over))
    }

    /// Rows `ids` of lane 0 at its next positions (at most `cap`): one row on the decode family, more on the prompt family.
    pub fn forward(&mut self, ids: &[u32]) -> Result<()> {
        self.forward_segs(&[(0, ids, ids.len() > 1)])
    }

    /// The rows of several lanes in one pass (each at its lane's next positions; the weights are read once for all
    /// rows); the gathered logits of all rows, in segment order, stay on the device (`logits`).
    /// Segments (lane, ids, prefill): `prefill` picks the prompt family (EXL3 prompt GEMM, fe-moe prompt path) for that
    /// segment's rows whatever their number, else the decode family.
    pub fn forward_segs(&mut self, segs: &[(usize, &[u32], bool)]) -> Result<()> {
        if let Some(mut dec) = self.dec.take() {
            let decode_only = segs.len() <= dec.nmax && self.hashes.is_none() && self.prof.is_none() && self.eng.stages.borrow().is_none() && !self.eng.spec
                && segs.iter().all(|&(_, x, prefill)| !prefill && x.len() == 1);
            let r = if decode_only {
                let rows: Vec<(usize, u32)> = segs.iter().map(|&(lane, x, _)| (lane, x[0])).collect();
                let g = self.dec_graph;
                Some(crate::dec::forward_lanes(self, &mut dec, &rows, g))
            } else {
                None
            };
            self.dec = Some(dec);
            if let Some(r) = r {
                return r;
            }
        }
        let t = &self.ld.c.text;
        let d = t.hidden;
        let ids: Vec<u32> = segs.iter().flat_map(|x| x.1.iter().copied()).collect();
        let n = ids.len();
        ensure!(n >= 1 && n <= self.eng.cap, "{n} rows a forward (capacity {})", self.eng.cap);
        let sg: Vec<Seg> = segs.iter().map(|&(lane, x, prefill)| Seg { lane, pos0: self.lane_pos[lane], rows: x.len(), prefill }).collect();
        self.eng.set_segments(&sg)?;
        let es: Vec<(usize, usize, &[u32])> = segs.iter().map(|&(lane, x, _)| (lane, self.lane_pos[lane], x)).collect();
        let (xe, over) = self.embed_segs(&es)?;
        memcpy_htod(self.x.ptr(), &xe)?;
        let mut hk = Hk { fab: self.fab.as_ref(), moe: &self.moe, hidden: d, hashes: self.hashes.as_mut() };
        let s = &self.eng.s;
        self.eng.k.rms(s, self.hb[0].ptr(), d, self.x.ptr(), false, d, self.g.embed_norm.ptr(), d, n)?;
        for &(row, lane, si, src, cnt) in &over {
            // image rows over the normalized placeholder rows (stream-ordered; the rows live in lane_images)
            let rows = &self.lane_images[lane][si].rows[src * d..(src + cnt) * d];
            unsafe { s.memcpy_htod(self.hb[0].ptr().byte_add(row * d * 2), rows)? };
        }
        let mut nb = 0;
        let mut cur = 0;
        let mut times = Vec::new();
        for (l, lw) in self.layers.iter().enumerate() {
            if let Some(slot) = self.taps.as_ref().and_then(|t| t.slot[l]) {
                tap_rows_on(&self.taps, &self.eng.s, d, slot, self.hb[cur].ptr(), n)?;
            }
            let t0 = std::time::Instant::now();
            nb = self.eng.layer_segs(lw, &self.ws, self.hb[cur].ptr(), self.blocks.ptr(), nb, self.hb[1 - cur].ptr(), &mut hk)?;
            if self.prof.is_some() {
                self.eng.s.sync()?;
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            cur = 1 - cur;
        }
        let t0 = std::time::Instant::now();
        let s = &self.eng.s;
        let cap = self.eng.cap;
        self.eng.k.blockres(s, self.hf.ptr(), self.blocks.ptr(), cap * d, nb, self.hb[cur].ptr(), false, d, self.g.out_q.ptr(), 1, d, n)?;
        self.eng.k.rms(s, self.hn.ptr(), d, self.hf.ptr(), true, d, self.g.norm.ptr(), d, n)?;
        if let Some(nt) = self.taps.as_ref().map(|t| t.nt) {
            self.tap_rows(nt - 1, self.hn.ptr(), n)?;
        }
        let nvh = self.head.n as usize;
        ensure!(n * nvh <= self.lg.len(), "{n} logit rows beyond the head buffers ({} rows)", self.lg.len() / nvh);
        for (r0, rn, pf) in crate::engine::family_blocks(&sg) {
            crate::engine::lin_family(&self.head, &self.eng.xk, s, self.hn.ptr().add::<u16>(r0 * d), Dtype::Bf16, self.lg.ptr().add::<u16>(r0 * nvh),
                Dtype::Bf16, rn, &self.ws, pf)?;
        }
        let nv = self.head.n as usize;
        if let Some(f) = self.fab.as_ref() {
            f.all_gather(s, self.lg.ptr(), self.lgall.ptr(), n * nv, fe_fabric::DataType::Bf16)?;
        } else {
            s.memcpy_dtod(self.lgall.ptr(), self.lg.ptr(), n * nv * 2)?;
        }
        s.sync()?;
        if let Some(p) = self.prof.as_mut() {
            p.layer_ms = times;
            p.head_ms = t0.elapsed().as_secs_f64() * 1e3;
        }
        for (lane, x, _) in segs {
            self.lane_pos[*lane] += x.len();
        }
        self.rows = n;
        Ok(())
    }

    /// What the draft head uses of this model (crate::draft).
    pub fn target(&self) -> crate::draft::Target<'_> {
        crate::draft::Target {
            ld: self.ld,
            s: &self.eng.s,
            k: &self.eng.k,
            xk: &self.eng.xk,
            head: &self.head,
            embed_norm: self.g.embed_norm.ptr(),
            fab: self.fab.as_ref(),
        }
    }

    /// Softcapped logits (f32) of row `r` of the last forward over the used vocabulary.
    pub fn logits(&self, r: usize) -> Result<Vec<f32>> {
        let t = &self.ld.c.text;
        let (n, nv, w) = (self.rows, self.head.n as usize, self.ld.world);
        ensure!(r < n, "row {r} of {n}");
        let mut raw = vec![0u16; nv * w];
        for wr in 0..w {
            memcpy_dtoh(&mut raw[wr * nv..(wr + 1) * nv], self.lgall.ptr().add::<u16>((wr * n + r) * nv))?;
        }
        let tab = softcap_table(t.final_softcap as f32);
        Ok(raw[..t.vocab_used].iter().map(|&b| tab[b as usize]).collect())
    }

    /// Serving's greedy pick of logit row `r` of the last forward: the lowest index of the largest softcapped logit over the
    /// used vocabulary (the pick of the softcapped row bit for bit, through the table: no tanh per logit).
    pub fn pick_greedy(&self, r: usize) -> Result<u32> {
        let t = &self.ld.c.text;
        let (n, nv, w) = (self.rows, self.head.n as usize, self.ld.world);
        ensure!(r < n, "row {r} of {n}");
        let mut raw = vec![0u16; nv * w];
        for wr in 0..w {
            memcpy_dtoh(&mut raw[wr * nv..(wr + 1) * nv], self.lgall.ptr().add::<u16>((wr * n + r) * nv))?;
        }
        Ok(greedy_of(&raw[..t.vocab_used], softcap_table(t.final_softcap as f32)))
    }

    /// The bf16 logits of row `r` of the last forward over the used vocabulary (raw, as the head wrote them).
    pub fn logits_raw(&self, r: usize) -> Result<Vec<u16>> {
        let t = &self.ld.c.text;
        let (n, nv, w) = (self.rows, self.head.n as usize, self.ld.world);
        ensure!(r < n, "row {r} of {n}");
        let mut raw = vec![0u16; nv * w];
        for wr in 0..w {
            memcpy_dtoh(&mut raw[wr * nv..(wr + 1) * nv], self.lgall.ptr().add::<u16>((wr * n + r) * nv))?;
        }
        raw.truncate(t.vocab_used);
        Ok(raw)
    }

    /// Greedy pick of row `r` (the lowest index on ties).
    pub fn argmax(&self, r: usize) -> Result<u32> {
        let l = self.logits(r)?;
        Ok(l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0 as u32)
    }

    /// Load rank `ld.rank` for serving with `opts` (lanes of lazily mapped state): with two ranks, check over `fab` that
    /// both serve the same shape, bring up RoCE for the decode-sized reductions (FE_ROCE=0 on either rank: NCCL only) and
    /// agree on the smaller MemAvailable. Rank 0 of two mirrors its serving calls to rank 1.
    pub fn load_serve(ld: &'a Loader<'a>, mut fab: Option<fe_fabric::Fabric>, opts: Opts, blocks_n: u32) -> Result<Model<'a>> {
        let t0 = Instant::now();
        ensure!(opts.lanes >= 1, "no lanes");
        if let Some(f) = fab.as_mut() {
            let theirs = f.link.exchange(&opts.words())?;
            ensure!(theirs == opts.words(), "the ranks serve different shapes: rank {} {opts:?} (INKS_CHUNK / INKS_LANES / INKS_KV / context)", ld.rank);
        }
        // serving reads at most max_logit_rows logit rows a forward (serve_logit_rows): the head output and its gathered copy
        // are sized for those, not for cap rows (2048 x 100,608 x 2 B and twice that gathered: ~1.2 GB a rank)
        let mut m = Self::load_with(ld, fab, opts.cap, opts.ctx, blocks_n, true, opts.max_logit_rows.max(64).min(opts.cap))?;
        for _ in 1..opts.lanes {
            m.add_lane()?;
        }
        m.opts = opts;
        m.mirror = ld.rank == 0 && ld.world > 1;
        // INKS_DEC=0: decode passes on the reference layer path too (both ranks must agree: part of the shape check). The
        // decode path takes up to nmax rows a step (dec_rows): the lanes' decode rows and a whole verify
        if opts.dec {
            m.enable_dec(dec_rows(opts.lanes, opts.cap))?;
        }
        if opts.draft {
            let t1 = Instant::now();
            m.enable_taps()?;
            let dr = crate::draft::Draft::load(&m.target(), opts.ctx, None)?;
            m.drafter = Some(dr);
            let row = m.ld.c.mtp.taps.len() * m.ld.c.text.hidden;
            m.stage = Some(DeviceBuffer::alloc(STAGE_ROWS * row)?);
            eprintln!("inks rank {}: draft head loaded in {:.1} s", ld.rank, t1.elapsed().as_secs_f64());
        }
        let d = ld.c.text.hidden;
        if let Some(f) = m.fab.as_mut() {
            let roce = f.enable_roce(opts.max_logit_rows.max(16) * d * 4)?;
            eprintln!("inks rank {}: fabric up (RoCE {roce}, NCCL {})", ld.rank, f.nccl_version());
        }
        m.eng.s.sync()?;
        let mine = mem_available();
        m.mem_available = match m.fab.as_mut() {
            Some(f) => {
                let theirs = f.link.exchange(&(mine as u64).to_le_bytes())?;
                ensure!(theirs.len() == 8, "memory exchange");
                mine.min(u64::from_le_bytes(theirs[..8].try_into()?) as usize)
            }
            None => mine,
        };
        m.load_s = t0.elapsed().as_secs_f64();
        eprintln!("inks rank {}: loaded in {:.1} s ({} lanes x {} positions, {} rows a chunk, K / V {}); MemAvailable {:.1} GiB here, {:.1} GiB the smaller of the ranks",
            ld.rank, m.load_s, opts.lanes, opts.ctx, opts.cap, if opts.kvq6 { "6-bit" } else { "bf16" }, mine as f64 / 1073741824.0,
            m.mem_available as f64 / 1073741824.0);
        Ok(m)
    }

    fn mirror(&mut self, c: &Call) -> Result<()> {
        if self.mirror {
            self.fab.as_mut().context("no fabric")?.link.send(&c.encode())?;
        }
        Ok(())
    }

    fn kl_kw(&self) -> (usize, usize) {
        let t = &self.ld.c.text;
        let kl = t.kv_heads / self.ld.world;
        (kl, kl * t.head_dim)
    }

    /// Bytes of full-attention K / V a lane holds a position (both K and V, this rank; 6-bit rounded to whole chunks).
    pub fn kv_bytes_per_pos(&self) -> usize {
        let (kl, kw) = self.kl_kw();
        let per = if self.opts.kvq6 { kl * 104 } else { kw * 2 };
        self.ld.c.text.global_layers.len() * 2 * per
    }

    /// Full-attention K / V memory a lane holds now (this rank).
    pub fn lane_kv_bytes(&self, lane: usize) -> usize {
        self.eng.lanes[lane].iter().flat_map(|s| [&s.k, &s.v]).filter(|k| matches!(k, KvMem::Lazy(_))).map(|k| k.held()).sum()
    }

    /// Memory of one lane that does not grow: the sliding layers' rings and the convolution states (this rank).
    pub fn lane_fixed_bytes(&self) -> usize {
        let l0 = &self.eng.lanes[0];
        l0.iter().flat_map(|s| [&s.k, &s.v]).filter(|k| matches!(k, KvMem::Plain(_))).map(|k| k.held()).sum::<usize>()
            + l0.iter().map(|s| (s.st_k.len() + s.st_v.len() + s.st_a.len() + s.st_m.len()) * 4).sum::<usize>()
    }

    /// Parked K / V memory (this rank).
    pub fn parked_bytes(&self) -> usize {
        self.parked.values().flat_map(|v| v.iter().map(|h| h.bytes())).sum()
    }

    /// Serving forward: the segments' rows in one pass, each at its lane's position `pos0` (as the scheduler tracks it).
    /// Returns, per segment, the softcapped f32 logits of its last `nlog` rows over the used vocabulary
    /// ([nlog][vocab_used]; empty on rank 1).
    pub fn forward_serve(&mut self, segs: &[follow::Seg]) -> Result<Vec<usize>> {
        self.mirror(&Call::Forward { segs: segs.to_vec() })?;
        self.run_serve_rows(segs, false, false)?;
        // logit rows of the forward, packed in segment order: each segment's first one
        Ok(segs.iter().scan(0usize, |k, g| { let at = *k; *k += g.nlog; Some(at) }).collect())
    }

    /// The draft block (anchor + drafts) of the loaded draft head; 0 without one, and 0 without the decode path
    /// (INKS_DEC=0): serving verifies drafts only on the decode path, whose rows have the bits of plain decode rows; the
    /// reference family takes a multi-row verify segment with other attention kernels (INKS_ATTN=tc), so no drafting there.
    pub fn draft_block(&self) -> usize {
        if self.drafter.is_some() && self.dec.is_some() { self.ld.c.mtp.block_size } else { 0 }
    }

    fn tap_row(&self, r: usize) -> Result<DevPtr> {
        let (d, nt) = (self.ld.c.text.hidden, self.ld.c.mtp.taps.len());
        Ok(self.taps.as_ref().context("taps")?.buf.ptr().add::<u16>(r * nt * d))
    }

    /// The staged taps of plain decode rows into the draft context (one extend).
    fn flush_stage(&mut self) -> Result<()> {
        if self.staged == 0 {
            return Ok(());
        }
        let mut dr = self.drafter.take().context("no draft head loaded")?;
        let sp = self.stage.as_ref().context("stage")?.ptr();
        let ctx = dr.ctx_len;
        let r = dr.extend(&self.target(), sp, self.staged, ctx);
        self.drafter = Some(dr);
        r?;
        self.staged = 0;
        Ok(())
    }

    /// A plain decode row of the drafting lane (its taps at row 0 of the tap buffer): staged for the draft context.
    fn stage_row(&mut self) -> Result<()> {
        if self.staged == STAGE_ROWS {
            self.flush_stage()?;
        }
        let (d, nt) = (self.ld.c.text.hidden, self.ld.c.mtp.taps.len());
        let dst = self.stage.as_ref().context("stage")?.ptr().add::<u16>(self.staged * nt * d);
        let src = self.tap_row(0)?;
        // stream-ordered: the extend and the next draft run on the same stream
        self.eng.s.memcpy_dtod(dst, src, nt * d * 2)?;
        self.last_tap = dst;
        self.staged += 1;
        Ok(())
    }

    /// Drafting: lane `lane`'s request drafts. The draft context starts empty; every forward of the lane from now on (its
    /// prompt chunks, alone in their passes) feeds it.
    pub fn draft_begin(&mut self, lane: usize) -> Result<()> {
        self.mirror(&Call::DraftBegin { lane })?;
        let dr = self.drafter.as_mut().context("no draft head loaded")?;
        dr.reset();
        self.draft_lane = Some(lane);
        self.last_tap = DevPtr(0);
        self.staged = 0;
        Ok(())
    }

    /// Drafting stops (the request ended, or other lanes became active: their rows must not feed the draft context).
    pub fn draft_end(&mut self) -> Result<()> {
        self.mirror(&Call::DraftEnd)?;
        self.draft_lane = None;
        Ok(())
    }

    /// Drafting: the head drafts `d` tokens after `anchor` (from the last committed row's taps; staged plain rows go into
    /// the draft context first). `d` is rank 0's policy decision, carried to rank 1 in the call.
    pub fn draft_run(&mut self, anchor: u32, d: usize) -> Result<Vec<u32>> {
        self.mirror(&Call::DraftRun { anchor, d })?;
        ensure!(self.draft_lane.is_some(), "draft_run without a drafting lane");
        self.flush_stage()?;
        let mut dr = self.drafter.take().context("no draft head loaded")?;
        let last = self.last_tap;
        let r = if d + 1 == dr.block { dr.draft(&self.target(), anchor, last) } else { dr.draft_n(&self.target(), anchor, last, d) };
        self.drafter = Some(dr);
        r
    }

    /// Drafting: verify `seg` (the anchor and the drafts) as speculative decode-family rows. Its logit rows stay on the
    /// device: rank 0 reads the ones the accept loop needs with `logits(r)`. Then `spec_commit`.
    pub fn spec_verify(&mut self, seg: follow::Seg) -> Result<()> {
        self.mirror(&Call::Spec { seg: seg.clone() })?;
        ensure!(!seg.prefill && seg.nlog == seg.toks.len() && seg.toks.len() <= crate::engine::SPEC_ROWS, "verify segment");
        self.spec_pos0 = seg.pos0;
        let k = seg.toks.len();
        // the decode path when it is enabled: the same bits as the reference verify (rows, K / V, staged convolution
        // inputs, taps; WP9's inks-dgen --spec), at decode-path speed
        if self.dec.as_ref().is_some_and(|d| k <= d.nmax) {
            self.grow_lane(seg.lane, seg.pos0 + k)?;
            self.lane_pos[seg.lane] = seg.pos0;
            let mut dec = self.dec.take().unwrap();
            let g = self.dec_graph;
            let r = crate::dec::forward_spec_dec(self, &mut dec, seg.lane, &seg.toks, g);
            self.dec = Some(dec);
            r?;
            return Ok(());
        }
        // never the reference family for a served verify: a multi-row segment there takes other attention kernels than the
        // plain decode rows it must equal (draft_block is 0 without the decode path, and dec_rows plans for a whole verify)
        bail!("verify of {k} rows: the decode path {} (plan for {:?} rows)", if self.dec.is_some() { "cannot take it" } else { "is off" },
            self.dec.as_ref().map(|d| d.nmax))
    }

    /// Map the lane's lazily mapped full-attention K / V for positions [0, end).
    fn grow_lane(&mut self, lane: usize, end: usize) -> Result<()> {
        let (kl, kw) = self.kl_kw();
        for st in self.eng.lanes[lane].iter_mut() {
            let b = kv_prefix_bytes(st, kl, kw, end);
            st.k.grow(b)?;
            st.v.grow(b)?;
        }
        Ok(())
    }

    /// Drafting: keep the first `keep` rows of the last verify (positions and convolution states; the rest rolled back) and
    /// extend the draft context with them.
    pub fn spec_commit(&mut self, lane: usize, keep: usize) -> Result<()> {
        self.mirror(&Call::SpecCommit { lane, keep })?;
        ensure!(self.draft_lane == Some(lane), "spec_commit on lane {lane}, drafting {:?}", self.draft_lane);
        self.roll_states(lane, keep)?;
        self.lane_pos[lane] = self.spec_pos0 + keep;
        // plain rows staged since the last draft first (a copy pass runs no draft_run, which would have flushed them): the
        // draft context then ends right before the verify's first row, where its kept rows go
        self.flush_stage()?;
        let mut dr = self.drafter.take().context("no draft head loaded")?;
        let taps = self.taps.as_ref().context("taps")?.buf.ptr();
        let ctx = dr.ctx_len;
        if ctx != self.spec_pos0 {
            self.drafter = Some(dr);
            bail!("draft context at {ctx}, the verify started at {}: committed rows out of order", self.spec_pos0);
        }
        let r = dr.extend(&self.target(), taps, keep, ctx);
        self.drafter = Some(dr);
        r?;
        self.last_tap = self.tap_row(keep - 1)?;
        Ok(())
    }

    fn run_serve(&mut self, segs: &[follow::Seg], spec: bool) -> Result<Vec<Vec<f32>>> {
        self.run_serve_rows(segs, spec, true)
    }

    fn run_serve_rows(&mut self, segs: &[follow::Seg], spec: bool, read: bool) -> Result<Vec<Vec<f32>>> {
        let o = self.opts;
        let t = &self.ld.c.text;
        let d = t.hidden;
        let (kl, kw) = self.kl_kw();
        let n: usize = segs.iter().map(|g| g.toks.len()).sum();
        ensure!(n > 0 && n <= o.cap, "{n} rows a forward (at most {})", o.cap);
        let klog = serve_logit_rows(segs, o.max_logit_rows)?;
        for g in segs {
            ensure!(g.lane < o.lanes && !g.toks.is_empty() && g.nlog <= g.toks.len(), "segment lane {} rows {} nlog {}", g.lane, g.toks.len(), g.nlog);
            ensure!(g.pos0 + g.toks.len() <= o.ctx, "positions {}+{} beyond the context {}", g.pos0, g.toks.len(), o.ctx);
            for st in self.eng.lanes[g.lane].iter_mut() {
                let b = kv_prefix_bytes(st, kl, kw, g.pos0 + g.toks.len());
                st.k.grow(b)?;
                st.v.grow(b)?;
            }
        }
        // a pass of 1-row decode segments only: the decode path (crate::dec; bitwise equal to the reference decode family,
        // one captured graph a row count), both ranks alike
        // drafting: the drafting lane's rows are alone in their pass and their taps feed the draft context
        let tap = self.draft_lane.is_some() && self.taps.is_some();
        if let Some(dl) = self.draft_lane {
            ensure!(segs.len() == 1 && segs[0].lane == dl, "a pass beside the drafting lane {dl}");
        }
        let all_decode = segs.iter().all(|g| !g.prefill && g.toks.len() == 1 && g.nlog == 1);
        if !spec && all_decode && self.dec.as_ref().is_some_and(|dc| segs.len() <= dc.nmax) {
            let mut dc = self.dec.take().unwrap();
            for g in segs {
                self.lane_pos[g.lane] = g.pos0;
            }
            let rows: Vec<(usize, u32)> = segs.iter().map(|g| (g.lane, g.toks[0])).collect();
            let gr = self.dec_graph;
            let r = crate::dec::forward_lanes(self, &mut dc, &rows, gr);
            self.dec = Some(dc);
            r?;
            if tap {
                // the drafting lane's plain row (the decode path recorded its taps): staged for the draft context
                self.stage_row()?;
            }
            let mut out = Vec::with_capacity(segs.len());
            for (k, _) in segs.iter().enumerate() {
                out.push(if self.ld.rank == 0 && read { self.logits(k)? } else { Vec::new() });
            }
            return Ok(out);
        }
        let sg: Vec<Seg> = segs.iter().map(|g| Seg { lane: g.lane, pos0: g.pos0, rows: g.toks.len(), prefill: g.prefill }).collect();
        self.eng.set_segments(&sg)?;
        let es: Vec<(usize, usize, &[u32])> = segs.iter().map(|g| (g.lane, g.pos0, g.toks.as_slice())).collect();
        let (xe, over) = self.embed_segs(&es)?;
        memcpy_htod(self.x.ptr(), &xe)?;
        let mut hk = Hk { fab: self.fab.as_ref(), moe: &self.moe, hidden: d, hashes: None };
        let s = &self.eng.s;
        self.eng.k.rms(s, self.hb[0].ptr(), d, self.x.ptr(), false, d, self.g.embed_norm.ptr(), d, n)?;
        for &(row, lane, si, src, cnt) in &over {
            // image rows over the normalized placeholder rows (as forward_segs)
            let rows = &self.lane_images[lane][si].rows[src * d..(src + cnt) * d];
            unsafe { s.memcpy_htod(self.hb[0].ptr().byte_add(row * d * 2), rows)? };
        }
        let (mut nb, mut cur) = (0, 0);
        for (l, lw) in self.layers.iter().enumerate() {
            if tap {
                if let Some(slot) = self.taps.as_ref().and_then(|t| t.slot[l]) {
                    tap_rows_on(&self.taps, &self.eng.s, d, slot, self.hb[cur].ptr(), n)?;
                }
            }
            nb = self.eng.layer_segs(lw, &self.ws, self.hb[cur].ptr(), self.blocks.ptr(), nb, self.hb[1 - cur].ptr(), &mut hk)?;
            cur = 1 - cur;
        }
        let s = &self.eng.s;
        let cap = self.eng.cap;
        if tap {
            // one segment: the final residual and norm of every row (the last tap), then the head on its last nlog rows
            let g = &segs[0];
            self.eng.k.blockres(s, self.hf.ptr(), self.blocks.ptr(), cap * d, nb, self.hb[cur].ptr(), false, d, self.g.out_q.ptr(), 1, d, n)?;
            self.eng.k.rms(s, self.hn.ptr(), d, self.hf.ptr(), true, d, self.g.norm.ptr(), d, n)?;
            let nt = self.taps.as_ref().map(|t| t.nt).unwrap_or(1);
            tap_rows_on(&self.taps, s, d, nt - 1, self.hn.ptr(), n)?;
            if klog > 0 {
                let nv = self.head.n as usize;
                crate::engine::lin_family(&self.head, &self.eng.xk, s, self.hn.ptr().add::<u16>((n - g.nlog) * d), Dtype::Bf16, self.lg.ptr(), Dtype::Bf16,
                    g.nlog, &self.ws, g.prefill)?;
                if let Some(f) = self.fab.as_ref() {
                    f.all_gather(s, self.lg.ptr(), self.lgall.ptr(), klog * nv, fe_fabric::DataType::Bf16)?;
                } else {
                    s.memcpy_dtod(self.lgall.ptr(), self.lg.ptr(), klog * nv * 2)?;
                }
            }
        } else if klog > 0 {
            // the final attention residual of each segment's last nlog rows, packed
            let (mut r, mut k) = (0usize, 0usize);
            for g in segs {
                if g.nlog > 0 {
                    let r0 = r + g.toks.len() - g.nlog;
                    self.eng.k.blockres(s, self.hf.ptr().add::<f32>(k * d), self.blocks.ptr().add::<u16>(r0 * d), cap * d, nb, self.hb[cur].ptr().add::<u16>(r0 * d),
                        false, d, self.g.out_q.ptr(), 1, d, g.nlog)?;
                    k += g.nlog;
                }
                r += g.toks.len();
            }
            self.eng.k.rms(s, self.hn.ptr(), d, self.hf.ptr(), true, d, self.g.norm.ptr(), d, klog)?;
            // the head in each segment's kernel family (packed logit rows: one-family runs, as the rows' own layers ran)
            let nv = self.head.n as usize;
            let lsegs: Vec<Seg> = segs.iter().filter(|g| g.nlog > 0).map(|g| Seg { lane: g.lane, pos0: 0, rows: g.nlog, prefill: g.prefill }).collect();
            for (r0, rn, pf) in crate::engine::family_blocks(&lsegs) {
                crate::engine::lin_family(&self.head, &self.eng.xk, s, self.hn.ptr().add::<u16>(r0 * d), Dtype::Bf16, self.lg.ptr().add::<u16>(r0 * nv),
                    Dtype::Bf16, rn, &self.ws, pf)?;
            }
            if let Some(f) = self.fab.as_ref() {
                f.all_gather(s, self.lg.ptr(), self.lgall.ptr(), klog * nv, fe_fabric::DataType::Bf16)?;
            } else {
                s.memcpy_dtod(self.lgall.ptr(), self.lg.ptr(), klog * nv * 2)?;
            }
        }
        s.sync()?;
        for g in segs {
            self.lane_pos[g.lane] = g.pos0 + g.toks.len();
        }
        self.rows = klog;
        if tap && !spec {
            // committed rows (a prompt chunk or a plain decode row): into the draft context, after any staged rows
            self.flush_stage()?;
            let mut dr = self.drafter.take().context("no draft head loaded")?;
            let taps = self.taps.as_ref().context("taps")?.buf.ptr();
            let r = dr.extend(&self.target(), taps, n, segs[0].pos0);
            self.drafter = Some(dr);
            r?;
            self.last_tap = self.tap_row(n - 1)?;
        }
        let mut out = Vec::with_capacity(segs.len());
        let mut k = 0;
        for g in segs {
            let mut v = Vec::new();
            if self.ld.rank == 0 && read {
                for r in k..k + g.nlog {
                    v.extend(self.logits(r)?);
                }
            }
            k += g.nlog;
            out.push(v);
        }
        Ok(out)
    }

    /// Serving: a new sequence on the lane (convolution states to zero, its full-attention K / V memory released).
    pub fn serve_reset(&mut self, lane: usize) -> Result<()> {
        self.mirror(&Call::Reset { lane })?;
        self.reset_local(lane)
    }

    fn reset_local(&mut self, lane: usize) -> Result<()> {
        ensure!(lane < self.eng.lanes.len(), "lane {lane}");
        self.reset_lane(lane)?;
        for st in self.eng.lanes[lane].iter_mut() {
            for kv in [&mut st.k, &mut st.v] {
                if let KvMem::Lazy(v) = kv {
                    v.shrink(0)?;
                }
            }
        }
        Ok(())
    }

    /// Bytes of one prompt-cache snapshot (this rank): the sliding layers' last `window` K / V rows and every layer's
    /// convolution states.
    pub fn snap_bytes(&self) -> usize {
        self.snap_target_bytes() + self.snap_draft_bytes()
    }

    fn snap_target_bytes(&self) -> usize {
        crate::snapplan::target_bytes(&self.ld.c.text, self.ld.world)
    }

    /// The draft part of a snapshot (with the draft head loaded): its sliding layers' rings and the taps of the row before
    /// the mark (f_rnn of the first draft after a resume). Written when the lane drafts at the time of the snapshot.
    fn snap_draft_bytes(&self) -> usize {
        match &self.drafter {
            Some(dr) => dr.snap_bytes() + self.ld.c.mtp.taps.len() * self.ld.c.text.hidden * 2,
            None => 0,
        }
    }

    /// Drafting on a resumed prompt: after `snap_restore(lane, mark, slot)` of a snapshot taken while the lane drafted (and
    /// no other draft context since: the draft head's full layer is position-indexed and reused in place), the draft head
    /// back to `mark` from the slot's draft part; the lane drafts from now on.
    pub fn draft_resume(&mut self, lane: usize, mark: usize, slot: usize) -> Result<()> {
        self.mirror(&Call::DraftResume { lane, mark, slot })?;
        let tb = self.snap_target_bytes();
        let base = self.snaps.get(slot).and_then(|b| b.as_ref()).with_context(|| format!("draft resume from empty slot {slot}"))?.ptr().byte_add(tb);
        let mut dr = self.drafter.take().context("no draft head loaded")?;
        let r = (|| -> Result<()> {
            dr.restore(&self.eng.s, base, mark)?;
            let row = self.ld.c.mtp.taps.len() * self.ld.c.text.hidden * 2;
            let taps = self.taps.as_ref().context("taps")?.buf.ptr();
            self.eng.s.memcpy_dtod(taps, base.byte_add(dr.snap_bytes()), row)?;
            self.eng.s.sync()?;
            Ok(())
        })();
        self.drafter = Some(dr);
        r?;
        self.draft_lane = Some(lane);
        self.last_tap = self.tap_row(0)?;
        self.staged = 0;
        Ok(())
    }

    /// Prompt cache: the lane's state at position `mark` (the lane has run positions [0, mark)) into slot `slot`.
    pub fn snap_save(&mut self, lane: usize, mark: usize, slot: usize) -> Result<()> {
        self.mirror(&Call::SnapSave { lane, mark, slot })?;
        self.snap_copy(lane, mark, slot, true)
    }

    /// Prompt cache: the lane back to position `mark` from slot `slot` (its full-attention K / V of [0, mark) must be in
    /// place: the same conversation, or a parked one taken back).
    pub fn snap_restore(&mut self, lane: usize, mark: usize, slot: usize) -> Result<()> {
        self.mirror(&Call::SnapRestore { lane, mark, slot })?;
        self.snap_copy(lane, mark, slot, false)?;
        self.lane_pos[lane] = mark;
        Ok(())
    }

    /// Release snapshot slots from `keep` on (their memory goes back).
    pub fn snap_trim(&mut self, keep: usize) {
        self.snaps.truncate(keep);
    }

    fn snap_copy(&mut self, lane: usize, mark: usize, slot: usize, save: bool) -> Result<()> {
        ensure!(lane < self.eng.lanes.len(), "lane {lane}");
        let bytes = self.snap_bytes();
        if self.snaps.len() <= slot {
            self.snaps.resize_with(slot + 1, || None);
        }
        if self.snaps[slot].is_none() {
            ensure!(save, "restore from empty snapshot slot {slot}");
            self.snaps[slot] = Some(DeviceBuffer::alloc(bytes)?);
        }
        self.eng.s.sync()?;
        let t = &self.ld.c.text;
        let base = self.snaps[slot].as_ref().unwrap().ptr();
        // stream-ordered on the engine stream (a copy on the legacy NULL stream is not ordered with the non-blocking engine
        // stream: the next forward could read a restored state before it landed, or change a saved one before it was read)
        let es = &self.eng.s;
        let cp = |dst: DevPtr, src: DevPtr, n: usize| -> Result<()> { if n > 0 { es.memcpy_dtod(dst, src, n)? } Ok(()) };
        // planted faults for the gate's control runs (INKS_PCACHE_PLANT=ring | conv): a restore leaves that part out
        let plant = if save { String::new() } else { std::env::var("INKS_PCACHE_PLANT").unwrap_or_default() };
        let states = &self.eng.lanes[lane];
        use crate::snapplan::Part;
        for o in crate::snapplan::plan(t, self.ld.world, |l| states[l].ring, mark) {
            let st = &states[o.layer];
            let (buf, what) = match o.part {
                Part::RingK => (st.k.ptr(), "ring"),
                Part::RingV => (st.v.ptr(), "ring"),
                Part::ConvK => (st.st_k.ptr(), "conv"),
                Part::ConvV => (st.st_v.ptr(), "conv"),
                Part::ConvA => (st.st_a.ptr(), "conv"),
                Part::ConvM => (st.st_m.ptr(), "conv"),
            };
            if save {
                cp(base.byte_add(o.snap), buf.byte_add(o.src), o.bytes)?;
            } else if plant != what {
                cp(buf.byte_add(o.src), base.byte_add(o.snap), o.bytes)?;
            }
        }
        if save && self.draft_lane == Some(lane) {
            // the draft part (see snap_draft_bytes): written only while this lane drafts
            self.flush_stage()?;
            if let Some(dr) = self.drafter.as_ref() {
                let at = base.byte_add(self.snap_target_bytes());
                let got = dr.snapshot(&self.eng.s, at)?;
                ensure!(got == mark, "draft context at {got}, snapshot mark {mark}");
                let row = self.ld.c.mtp.taps.len() * t.hidden * 2;
                let taps = self.last_tap;
                self.eng.s.memcpy_dtod(at.byte_add(dr.snap_bytes()), taps, row)?;
                self.eng.s.sync()?;
            }
        }
        Ok(())
    }

    /// Park pool: the lane's full-attention K / V memory leaves the lane (unmapped, kept) as entry `id`; the lane is
    /// reset. The entry's snapshot slot stays with the caller.
    pub fn park(&mut self, lane: usize, id: usize) -> Result<()> {
        self.mirror(&Call::Park { lane, id })?;
        ensure!(lane < self.opts.lanes && !self.parked.contains_key(&id), "park lane {lane} as {id}");
        self.eng.s.sync()?;
        let mut hs = Vec::new();
        for (l, st) in self.eng.lanes[lane].iter_mut().enumerate() {
            if !self.ld.c.text.is_global(l) {
                continue;
            }
            for kv in [&mut st.k, &mut st.v] {
                match kv {
                    KvMem::Lazy(v) => hs.push(v.detach()?),
                    KvMem::Plain(_) => bail!("park: layer {l} K / V is not lazily mapped"),
                }
            }
        }
        self.parked.insert(id, hs);
        self.reset_local(lane)
    }

    /// Park pool: entry `id` back into lane `lane` (reset first); then `snap_restore` its snapshot.
    pub fn unpark(&mut self, lane: usize, id: usize) -> Result<()> {
        self.mirror(&Call::Unpark { lane, id })?;
        self.reset_local(lane)?;
        let hs = self.parked.remove(&id).with_context(|| format!("no parked entry {id}"))?;
        if std::env::var("INKS_PARK_PLANT").is_ok_and(|v| v == "kv") {
            // planted fault for the gate's control run: the parked K / V is not mapped back (the lane grows zeroed memory)
            return Ok(());
        }
        let mut it = hs.into_iter();
        for (l, st) in self.eng.lanes[lane].iter_mut().enumerate() {
            if !self.ld.c.text.is_global(l) {
                continue;
            }
            for kv in [&mut st.k, &mut st.v] {
                match (kv, it.next()) {
                    (KvMem::Lazy(v), Some(h)) => v.attach(h)?,
                    _ => bail!("unpark {id}: layer {l} does not match the entry"),
                }
            }
        }
        Ok(())
    }

    /// Park pool: entry `id` released.
    pub fn park_drop(&mut self, id: usize) -> Result<()> {
        self.mirror(&Call::ParkDrop { id })?;
        self.parked.remove(&id);
        Ok(())
    }

    /// Rank 1: replay rank 0's calls until it stops (or the link closes). Returns the calls replayed.
    /// FE_FOLLOW_SPIN_MS (200; 0 = blocking reads) and FE_FOLLOW_PIN (3) as in fe-model's follower: spin on the link
    /// before blocking and pin to the CPU that takes its interrupts (a blocking read pays GB10's deep-idle wake-up,
    /// ~0.3-0.6 ms a call).
    pub fn follow(&mut self) -> Result<u64> {
        ensure!(self.ld.rank == 1 && self.ld.world == 2, "follow: rank {} of {}", self.ld.rank, self.ld.world);
        let spin = std::time::Duration::from_micros(
            (std::env::var("FE_FOLLOW_SPIN_MS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(200.0).max(0.0) * 1e3) as u64);
        let pin: u8 = if spin.is_zero() { 0 } else { std::env::var("FE_FOLLOW_PIN").ok().and_then(|v| v.parse().ok()).unwrap_or(3) };
        struct Keeper(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for Keeper {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let mut keeper: Option<Keeper> = None;
        let mut irq_cpu: Option<usize> = None;
        let (clock, busy) = (Instant::now(), Arc::new(std::sync::atomic::AtomicU64::new(0)));
        let mut n = 0u64;
        loop {
            let b = {
                let link = &mut self.fab.as_mut().context("follow: no fabric")?.link;
                let r = if spin.is_zero() { link.recv() } else { link.recv_spin(spin) };
                match r {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("inks follow: link closed ({e:#}) after {n} calls");
                        return Ok(n);
                    }
                }
            };
            if keeper.is_some() {
                busy.store(clock.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            if pin > 0 && (n == 4 || n % 1024 == 1023) {
                let cpu = self.fab.as_ref().and_then(|f| f.link.incoming_cpu());
                if let Some(c) = cpu.filter(|&c| irq_cpu != Some(c)) {
                    irq_cpu = Some(c);
                    let big = fe_fabric::boot::cpu_capacity(c).is_none_or(|k| k >= 900);
                    drop(keeper.take());
                    let how = if pin == 1 || (pin == 3 && big) {
                        if fe_fabric::boot::pin_thread(c) { "follower pinned there" } else { "pinning refused" }
                    } else {
                        if pin == 3 {
                            fe_fabric::boot::unpin_thread();
                        }
                        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
                        fe_fabric::boot::keep_awake(c, stop.clone(), busy.clone(), clock, spin);
                        keeper = Some(Keeper(stop));
                        "kept awake"
                    };
                    eprintln!("inks follow: link interrupts on cpu {c} ({how})");
                }
            }
            n += 1;
            match Call::decode(&b)? {
                Call::Stop => return Ok(n),
                Call::Forward { segs } => {
                    self.forward_serve(&segs)?;
                }
                Call::Reset { lane } => self.serve_reset(lane)?,
                Call::SnapSave { lane, mark, slot } => self.snap_save(lane, mark, slot)?,
                Call::SnapRestore { lane, mark, slot } => self.snap_restore(lane, mark, slot)?,
                Call::Park { lane, id } => self.park(lane, id)?,
                Call::Unpark { lane, id } => self.unpark(lane, id)?,
                Call::ParkDrop { id } => self.park_drop(id)?,
                Call::DraftBegin { lane } => self.draft_begin(lane)?,
                Call::DraftResume { lane, mark, slot } => self.draft_resume(lane, mark, slot)?,
                Call::DraftEnd => self.draft_end()?,
                Call::DraftRun { anchor, d } => {
                    self.draft_run(anchor, d)?;
                }
                Call::Spec { seg } => self.spec_verify(seg)?,
                Call::SpecCommit { lane, keep } => self.spec_commit(lane, keep)?,
                Call::Images { lane, spans } => {
                    let spans = spans.into_iter().map(|(pos, rows)| fe_ink::engine::ImageSpan { pos, rows: Arc::new(rows) }).collect();
                    self.set_images(lane, spans)?;
                }
            }
        }
    }
}

/// Open the pack and build the loader's inputs (config with the release n_floor, checkpoint).
pub fn open(pack: &std::path::Path) -> Result<(InksConfig, MultiSt)> {
    let c = InksConfig::load_pack(pack)?;
    for o in &c.overrides {
        eprintln!("config: {o}");
    }
    Ok((c, MultiSt::open_dir(pack)?))
}

/// Copy `n` rows of `x` (bf16 [n][hidden]) into draft-tap slot `slot` (stream-ordered).
fn tap_rows_on(taps: &Option<TapCap>, s: &Stream, d: usize, slot: usize, x: DevPtr, n: usize) -> Result<()> {
    if let Some(t) = taps {
        unsafe {
            s.launch(&t.copy, n as u32, 256u32, 0, (t.buf.ptr().add::<u16>(slot * d), (t.nt * d) as u32, x, d as u32, d as u32))?;
        }
    }
    Ok(())
}

/// The logit rows of a serving forward (each segment's last `nlog` rows, packed): refused above `max` (the head output
/// buffers hold that many rows in serving).
pub fn serve_logit_rows(segs: &[follow::Seg], max: usize) -> Result<usize> {
    let k: usize = segs.iter().map(|g| g.nlog).sum();
    ensure!(k <= max, "{k} logit rows (at most {max})");
    for g in segs {
        ensure!(g.nlog <= g.toks.len(), "segment of {} rows with {} logit rows", g.toks.len(), g.nlog);
    }
    Ok(k)
}

/// MemAvailable of this machine in bytes (0 if unknown).
pub fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<usize>().ok()))
        .map_or(0, |kb| kb * 1024)
}

/// Load rank `rank` of `world` for serving (the CUDA context, the fabric at `addr` with two ranks, the pack) and run `f`
/// on the model; everything lives on this thread's stack until `f` returns.
pub fn with_served<R>(pack: &std::path::Path, rank: usize, world: usize, addr: &str, opts: Opts, f: impl FnOnce(&mut Model) -> Result<R>) -> Result<R> {
    let cx = fe_cuda::Context::new(0)?;
    let fab = if world > 1 { Some(fe_fabric::Fabric::connect(rank as u32, addr).with_context(|| format!("fabric rank {rank} at {addr}"))?) } else { None };
    let (c, st) = open(pack)?;
    let ld = Loader::new(&c, &st, rank, world)?;
    let blocks_n = fe_exl3::linear::default_blocks(cx.sm_count()? as u32);
    let mut m = Model::load_serve(&ld, fab, opts, blocks_n)?;
    let r = f(&mut m);
    drop(m);
    drop(cx);
    r
}

impl Drop for Model<'_> {
    /// The decode plan's captured graphs (they hold the fabric's collectives) go before the fabric; a serving rank 0
    /// then tells the follower to stop.
    fn drop(&mut self) {
        self.dec = None;
        if self.mirror {
            let _ = self.mirror(&Call::Stop);
        }
    }
}

/// The lowest index of the largest softcapped value of a raw bf16 logit row through `tab` (softcap_table): bit for bit
/// `argmax` (fe-server sampler.rs: strict `>`, first of equal maxima, NaN never wins, index 0 when nothing beats -inf) of
/// the softcapped f32 row.
pub(crate) fn greedy_of(raw: &[u16], tab: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &b) in raw.iter().enumerate() {
        let v = tab[b as usize];
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0 as u32
}

#[cfg(test)]
mod tests {
    use crate::follow::Seg;

    /// The serving forward refuses more logit rows than its head buffers hold (max_logit_rows), and a segment cannot ask
    /// for more logit rows than it has rows: the scheduler's largest pass (8 decode lanes + a verify of 8 + a prompt chunk's
    /// last row) is far inside 64.
    #[test]
    fn serve_logit_rows_bound() {
        let seg = |rows: usize, nlog: usize| Seg { lane: 0, pos0: 0, toks: vec![1; rows], nlog, prefill: nlog == 0 };
        let busy: Vec<Seg> = (0..8).map(|_| seg(1, 1)).chain([seg(8, 8), seg(256, 1)]).collect();
        assert_eq!(super::serve_logit_rows(&busy, 64).unwrap(), 17);
        assert_eq!(super::serve_logit_rows(&[seg(2048, 0)], 64).unwrap(), 0);
        assert_eq!(super::serve_logit_rows(&[seg(64, 64)], 64).unwrap(), 64);
        assert!(super::serve_logit_rows(&[seg(65, 65)], 64).is_err());
        assert!(super::serve_logit_rows(&(0..65).map(|_| seg(1, 1)).collect::<Vec<_>>(), 64).is_err());
        assert!(super::serve_logit_rows(&[seg(1, 2)], 64).is_err());
    }

    /// The decode path takes a whole verify at any lane count, and never more rows than the chunk.
    #[test]
    fn dec_rows_take_a_whole_verify() {
        use crate::engine::SPEC_ROWS;
        assert_eq!(SPEC_ROWS, 8);
        for lanes in 1..=SPEC_ROWS {
            assert_eq!(super::dec_rows(lanes, 2048), SPEC_ROWS, "{lanes} lanes");
        }
        assert_eq!(super::dec_rows(12, 2048), 12);
        assert_eq!(super::dec_rows(4, 6), 6);
        // the draft block (anchor + drafts) fits: Inkling-Small's block_size is 8
        assert!(super::dec_rows(1, 2048) >= 8);
    }

    /// The row expression the engine softcapped logits with before the table (Model::logits up to 44fce3f).
    fn row_softcap(cap: f32, b: u16) -> f32 {
        cap * (crate::taps::bf16_to_f32(b) / cap).tanh()
    }

    /// The argmax the plain-decode sampler applied to the softcapped row (same rule as fe-server sampler::argmax).
    fn row_pick(cap: f32, raw: &[u16]) -> u32 {
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, &b) in raw.iter().enumerate() {
            let v = row_softcap(cap, b);
            if v > best.1 {
                best = (i, v);
            }
        }
        best.0 as u32
    }

    /// Every one of the 65536 bf16 bit patterns (NaNs, infinities, both zeros, subnormals included): the table entry has
    /// the bits of the row expression. The model's cap is 30 (final_logit_softcapping; config.rs asserts it).
    #[test]
    fn softcap_table_all_bf16() {
        let cap = 30.0f32;
        let tab = super::softcap_table(cap);
        assert_eq!(tab.len(), 1 << 16);
        let mut nan = 0;
        for b in 0..=u16::MAX {
            let (got, want) = (tab[b as usize], row_softcap(cap, b));
            if want.is_nan() {
                // NaN payloads may differ between two evaluations on some libms; NaN never wins a pick either way
                assert!(got.is_nan(), "bf16 {b:#06x}: {got} for NaN");
                nan += 1;
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "bf16 {b:#06x}: {got} vs {want}");
            }
        }
        assert_eq!(nan, 254, "bf16 NaN patterns");
    }

    /// The table pick equals the softcapped-row pick on rows built to tie: saturated logits (raw values from ~270 up all
    /// softcap to 30.0, so a larger raw value later in the row must NOT win), flat neighbours just below saturation, equal
    /// raw maxima, -0 / +0, +-inf and NaN, plus random rows over the whole bf16 range and over the top band.
    #[test]
    fn table_pick_is_the_softcapped_pick() {
        let cap = 30.0f32;
        let tab = super::softcap_table(cap);
        let bf = |x: f32| (x.to_bits() >> 16) as u16; // truncation: a bf16 pattern near x
        let fixed: Vec<Vec<u16>> = vec![
            vec![bf(300.0), bf(512.0)],                 // both saturate: softcap pick 0, raw argmax would say 1
            vec![bf(1.0), bf(300.0), bf(1e30), bf(400.0)],
            vec![bf(-0.0), bf(0.0)],
            vec![bf(0.0), bf(-0.0)],
            vec![0x7fc0, bf(1.0)],                      // NaN first
            vec![0xff80, 0xff80],                       // -inf only: index 0
            vec![0x7fc0, 0x7fc0],                       // NaN only: index 0
            vec![bf(5.0), 0x7f80, bf(300.0)],           // +inf and a saturated value tie at 30.0: index 1
            vec![bf(7.0), bf(7.0), bf(6.0)],
        ];
        for (n, raw) in fixed.iter().enumerate() {
            assert_eq!(super::greedy_of(raw, tab), row_pick(cap, raw), "fixed row {n}: {raw:04x?}");
        }
        assert_eq!(super::greedy_of(&fixed[0], tab), 0, "a saturated tie must keep the lowest index");
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for row in 0..3000 {
            let len = 1 + (next() % 4096) as usize;
            let raw: Vec<u16> = (0..len)
                .map(|_| {
                    let r = next();
                    match row % 3 {
                        0 => r as u16,                                    // any bit pattern
                        1 => 0x4300 + (r % 0x0400) as u16,                // 128 .. 32768: past saturation, all ties
                        _ => 0x42c0 + (r % 0x00d0) as u16,                // 96 .. 288: neighbours collapsing up to saturation
                    }
                })
                .collect();
            assert_eq!(super::greedy_of(&raw, tab), row_pick(cap, &raw), "random row {row}");
        }
    }
}

/// A decode-path switch read once (default off).
fn dec_switch(name: &'static str) -> bool {
    static M: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<&'static str, bool>>> = std::sync::OnceLock::new();
    let m = M.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    *m.lock().unwrap().entry(name).or_insert_with(|| std::env::var(name).is_ok_and(|v| v == "1"))
}
