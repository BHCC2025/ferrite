//! DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2) on fe-q4: the target's attention reads
//! of layers 20 / 24 / 28 / 32 / 36 are captured in every forward, turned into the draft's context K / V at their
//! positions (prompt rows at once, verify rows at commit), and a draft step runs the 5-layer block model over
//! [anchor, MASK x 7] and walks the candidate selector to 7 greedy drafts. Drafts only: the target verifies every row,
//! so the drafter never changes an output.
use anyhow::{ensure, Context, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module};
use fe_fp4::st::Checkpoint;

use crate::engine::{env_flag, g256, Model, Seg, VMAX};
use crate::weights::{read_bf16, vecf, Lin};

/// draft hidden, heads, head dim, kv width, MLP width, block rows, drafts a step, selector rank / top-k
const H: usize = 2048;
const HD: usize = 128;
const NQ: usize = 16;
const KVD: usize = 256;
const FF: usize = 6144;
const BLK: usize = 8;
pub const DRAFTS: usize = BLK - 1;
const RANK: usize = 256;
const TOPK: usize = 16;
const QKV: usize = NQ * HD + 2 * KVD;
/// context rows written per pass
const CH: usize = 256;

struct Layer {
    in_ln: DeviceBuffer<f32>,
    post_ln: DeviceBuffer<f32>,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    att_proj: Lin,
    att_base: DeviceBuffer<u16>,
    qkv: Lin,
    kv: Lin,
    o: Lin,
    mlp_proj: Lin,
    mlp_base: DeviceBuffer<u16>,
    gu: Lin,
    down: Lin,
    /// draft K / V cache: [slot][ctx][256] bf16
    kc: DeviceBuffer<u16>,
    vc: DeviceBuffer<u16>,
}

struct Fns {
    conv: Function,
    hnorm_rope: Function,
    vstore: Function,
    qkv_store: Function,
    attn: Function,
    top16: Function,
    select: Function,
    embed: Function,
    swiglu: Function,
}

/// Q4_DFLASH_GRAPH (default on; 0 = eager): the draft step's launches as one CUDA graph per item count, captured on a count's
/// second sighting and replayed after (the host uploads of ids / positions / rope rows and the read-back stay outside;
/// every launch reads the same device buffers whatever the step). Off for profile laps; a failed capture switches the
/// graphs off and the step runs eager.
struct DraftGraphs {
    on: std::cell::Cell<bool>,
    map: std::cell::RefCell<std::collections::HashMap<usize, fe_cuda::Graph>>,
    seen: std::cell::RefCell<std::collections::HashSet<usize>>,
    replays: std::cell::Cell<u64>,
    captures: std::cell::Cell<u64>,
    eager: std::cell::Cell<u64>,
    /// the embedding source the graphs were captured with
    src: std::cell::Cell<(DevPtr, DevPtr)>,
}

impl DraftGraphs {
    fn new() -> DraftGraphs {
        DraftGraphs { on: std::cell::Cell::new(std::env::var("Q4_DFLASH_GRAPH").map(|v| v != "0").unwrap_or(true)),
            map: Default::default(), seen: Default::default(), replays: Default::default(), captures: Default::default(),
            eager: Default::default(), src: Default::default() }
    }
}

impl Drop for DraftGraphs {
    fn drop(&mut self) {
        let (r, c, e) = (self.replays.get(), self.captures.get(), self.eager.get());
        if r + c + e > 0 {
            eprintln!("q4 drafter graphs: {r} steps replayed, {c} captured, {e} eager (first sighting): replay {:.1}%; {} graphs \
                cached", 100.0 * r as f64 / (r + c + e) as f64, self.map.borrow().len());
        }
    }
}

pub struct Dflash {
    /// Q4_DFLASH_VOCAB: the draft candidates come from the first `dv` tokens of the target lm_head (default 131072 with
    /// the q4f kernels since r9, all without them; 248320 = all)
    pub dv: usize,
    /// target layer (0-based) whose attention read is captured, in concat order
    pub taps: Vec<usize>,
    mask: u32,
    win: u32,
    /// draft K / V cells a slot: the window ring (Q4_DFLASH_RING, default on: win + a block, rounded up to 256) or ctx
    pub(crate) cps: usize,
    /// cps when it is a ring, else 0 (cells = positions)
    ring: u32,
    eps: f32,
    theta: f64,
    layers: Vec<Layer>,
    fc: Lin,
    hidden_norm: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    hproj: Lin,
    pred: DeviceBuffer<u16>,
    succ: DeviceBuffer<u16>,
    /// captured reads of the last forward: [rows_max][5 * 2048]
    pub cap: DeviceBuffer<f32>,
    /// several cards: captures from other cards land here first, [5][rows_max][2048] (tap, rows) pending
    pub capx: Option<DeviceBuffer<f32>>,
    pub capx_pend: Vec<(usize, usize)>,
    /// each slot's last verify rows until commit: [slot][VMAX][5 * 2048], with their first position
    pend: DeviceBuffer<f32>,
    pend_pos: Vec<usize>,
    // scratch
    ids: DeviceBuffer<u32>,
    pos: DeviceBuffer<u32>,
    cbase: DeviceBuffer<u64>,
    cs: DeviceBuffer<f32>,
    res: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    proj: DeviceBuffer<f32>,
    qkvb: DeviceBuffer<f32>,
    ao: DeviceBuffer<f32>,
    gub: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    hrows: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    vals: DeviceBuffer<f32>,
    cand: DeviceBuffer<u32>,
    g: DeviceBuffer<f32>,
    anchors: DeviceBuffer<u32>,
    out: DeviceBuffer<u32>,
    graphs: DraftGraphs,
    /// Q4_DFLASH_QKV (default on; 0 = the three launches): q / k norm + rope and the k / v cache stores as one launch (q4df_qkv_store, the
    /// same bits) instead of three (two in the context write)
    qkv1: std::cell::Cell<bool>,
    f: Fns,
    pub weight_bytes: usize,
    /// candidate head through fe-q4f's q4f_gemv_tc32 (weights read once for up to 32 draft rows; Q4_DFLASH_HEAD=lin:
    /// the old Lin path) and, by default (Q4_DFLASH_F8=0: the bf16 rows) over an e4m3 copy of the lm_head rows (drafter only)
    head_tc32: bool,
    head8: Option<(DeviceBuffer<u8>, DeviceBuffer<f32>)>,
    /// Q4_DFLASH_HEAD4=1: an NVFP4 copy of the lm_head rows (codes, e4m3 block scales, row scales) instead of
    /// e4m3, run by q4f_gemv_f4 (drafter only)
    head4: Option<(DeviceBuffer<u8>, DeviceBuffer<u8>, DeviceBuffer<f32>)>,
    /// e4m3 copies (per-row amax / 448) of each draft layer's att_proj, qkv, o, mlp_proj, gu, down, run by
    /// q4f_gemv_f8 in the draft pass (the context writes keep bf16); empty when off. Q4_DFLASH_F8L: multi (default)
    /// = only above 16 draft rows (where bf16 takes to_bf16 + q4_gemm_bf16f), 1 = always, 0 = off
    lay8: Vec<Vec<(DeviceBuffer<u8>, DeviceBuffer<f32>)>>,
    f8l_all: bool,
    /// two-pass top-16 over this many vocabulary slices a row (Q4_DFLASH_TOPK_PARTS, default 32; 0 = q4df_top16)
    topk_parts: usize,
    tkv: DeviceBuffer<f32>,
    tki: DeviceBuffer<u32>,
    // field order is drop order: the module after the graphs and buffers that use its kernels
    _module: Module,
}

impl Dflash {
    pub fn tap_slot(&self, layer: usize) -> Option<usize> {
        self.taps.iter().position(|&t| t == layer)
    }
    pub fn cap_ld(&self) -> usize {
        self.taps.len() * H
    }
    /// The draft K / V a conversation keeps at `pos` positions: with the ring, the slot's whole ring (it holds the
    /// last window, all the next draft reads; a snapshot carries it); without, the last window's cells.
    pub(crate) fn cell_parts(&self, slot: usize, pos: usize) -> Vec<(DevPtr, usize)> {
        let (lo, n) = if self.ring > 0 { (0, self.cps) } else {
            let lo = pos.saturating_sub(self.win as usize);
            (lo, pos - lo)
        };
        let mut v = vec![];
        for ly in &self.layers {
            v.push((ly.kc.ptr().add::<u16>((slot * self.cps + lo) * KVD), n * KVD * 2));
            v.push((ly.vc.ptr().add::<u16>((slot * self.cps + lo) * KVD), n * KVD * 2));
        }
        v
    }
}

fn base_buf(ck: &Checkpoint, name: &str) -> Result<DeviceBuffer<u16>> {
    let t = ck.get(name)?;
    ensure!(t.shape == [2, 2, H], "{name}: shape {:?}", t.shape);
    Ok(DeviceBuffer::from_slice(&read_bf16(ck, name)?)?)
}

impl Model {
    /// Load the DFlash2 drafter from `dir` (its own context K / V for every slot at the model's context) and turn the
    /// MTP catch-up off (one drafter at a time).
    pub fn load_dflash(&mut self, dir: &std::path::Path) -> Result<()> {
        self.to_dev(self.last_dev())?;
        let f0 = fe_cuda::mem_info().map_or(0, |x| x.0);
        let r = self.load_dflash_in(dir);
        if let Err(e) = r {
            // the K / V the drafter asks for (the usual reason it does not fit: Q4_DFLASH_RING=0 keeps every position)
            let ring = std::env::var("Q4_DFLASH_RING").map_or(true, |v| v != "0");
            return Err(e.context(format!("DFlash2 drafter: {:.2} GiB free on its card before it; Q4_DFLASH_RING={} \
                (0: K / V cells for all {} positions of {} lanes, 1: its window only)", f0 as f64 / 1073741824.0,
                if ring { 1 } else { 0 }, self.ctx, self.slots)));
        }
        if let Some(d) = self.dfl.as_ref() {
            let kv: usize = d.layers.iter().map(|l| (l.kc.len() + l.vc.len()) * 2).sum();
            let f1 = fe_cuda::mem_info().map_or(0, |x| x.0);
            crate::engine::memt(&format!("DFlash2 drafter took {:.2} GiB: weights {:.2} GB, K / V {:.2} GiB ({} cells a lane{}), \
                the rest (workspace) {:.2} GiB", f0.saturating_sub(f1) as f64 / 1073741824.0, d.weight_bytes as f64 / 1e9,
                kv as f64 / 1073741824.0, d.cps, if d.cps < self.ctx { ", window ring" } else { ", Q4_DFLASH_RING=0" },
                f0.saturating_sub(f1).saturating_sub(kv).saturating_sub(d.weight_bytes) as f64 / 1073741824.0));
        }
        Ok(())
    }

    fn load_dflash_in(&mut self, dir: &std::path::Path) -> Result<()> {
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("{}/config.json", dir.display()))?)?;
        let dc = &cfg["dflash_config"];
        let gi = |v: &serde_json::Value| v.as_u64().unwrap_or(0) as usize;
        ensure!(gi(&cfg["hidden_size"]) == H && gi(&cfg["num_attention_heads"]) == NQ && gi(&cfg["head_dim"]) == HD
            && gi(&cfg["num_key_value_heads"]) * HD == KVD && gi(&cfg["intermediate_size"]) == FF
            && gi(&dc["block_size"]) == BLK && gi(&dc["selector_rank"]) == RANK && gi(&dc["selector_top_k"]) == TOPK
            && gi(&dc["conv_kernel_size"]) == 2 && gi(&dc["conv_group_size"]) == 16 && cfg["is_causal"] == true,
            "{}: not the Qwen4-35B-A3B DFlash2 drafter layout", dir.display());
        ensure!(gi(&cfg["vocab_size"]) == self.c.vocab && self.c.d == H, "drafter vocab / width differ from the target");
        let taps: Vec<usize> = dc["target_layer_ids"].as_array().context("target_layer_ids")?.iter()
            .map(|v| gi(v) + 1).collect();
        ensure!(taps.len() * H == 10240 && taps.iter().all(|&t| t < self.n_trunk), "target layers {taps:?}");
        let nl = gi(&cfg["num_hidden_layers"]);
        let ck = Checkpoint::open(dir)?;
        let module = Module::load(crate::K_Q4DF_CUBIN)?;
        let fnn = |n: &str| module.function(n);
        let f = Fns { conv: fnn("q4df_conv")?, hnorm_rope: fnn("q4df_hnorm_rope")?, vstore: fnn("q4df_vstore")?, qkv_store: fnn("q4df_qkv_store")?,
            attn: fnn("q4df_attn")?, top16: fnn("q4df_top16")?, select: fnn("q4df_select")?, embed: fnn("q4df_embed")?,
            swiglu: fnn("q4df_swiglu")? };
        let win = gi(&cfg["sliding_window"]);
        ensure!(win > 0, "drafter sliding_window");
        // the ring: the window of the last draft row (win positions back from p0 + BLK - 1) plus the block, and at
        // least one context-write chunk (CH rows a launch land in distinct cells)
        let rg = (win + BLK).next_multiple_of(256).max(CH);
        let cps = if std::env::var("Q4_DFLASH_RING").map_or(true, |v| v != "0") && rg < self.ctx { rg } else { self.ctx };
        let cells = self.slots * cps * KVD;
        let mut layers = vec![];
        for l in 0..nl {
            let p = |s: &str| format!("layers.{l}.{s}");
            layers.push(Layer {
                in_ln: vecf(&ck, &p("input_layernorm.weight"), false)?,
                post_ln: vecf(&ck, &p("post_attention_layernorm.weight"), false)?,
                q_norm: vecf(&ck, &p("self_attn.q_norm.weight"), false)?,
                k_norm: vecf(&ck, &p("self_attn.k_norm.weight"), false)?,
                att_proj: Lin::one(&ck, &p("attention_conv.kernel_projection.weight"))?,
                att_base: base_buf(&ck, &p("attention_conv.base_kernel"))?,
                qkv: Lin::stacked(&ck, &[(&p("self_attn.q_proj.weight"), None), (&p("self_attn.k_proj.weight"), None),
                    (&p("self_attn.v_proj.weight"), None)])?,
                kv: Lin::stacked(&ck, &[(&p("self_attn.k_proj.weight"), None), (&p("self_attn.v_proj.weight"), None)])?,
                o: Lin::one(&ck, &p("self_attn.o_proj.weight"))?,
                mlp_proj: Lin::one(&ck, &p("mlp_conv.kernel_projection.weight"))?,
                mlp_base: base_buf(&ck, &p("mlp_conv.base_kernel"))?,
                gu: Lin::stacked(&ck, &[(&p("mlp.gate_proj.weight"), None), (&p("mlp.up_proj.weight"), None)])?,
                down: Lin::one(&ck, &p("mlp.down_proj.weight"))?,
                kc: DeviceBuffer::zeroed(cells)?,
                vc: DeviceBuffer::zeroed(cells)?,
            });
            let ly = layers.last().unwrap();
            ensure!(ly.att_proj.n == 512 && ly.qkv.n == QKV && ly.gu.n == 2 * FF && ly.down.k == FF, "layer {l} shapes");
        }
        let fc = Lin::one(&ck, "fc.weight")?;
        let hproj = Lin::one(&ck, "candidate_selector.hidden_projection.weight")?;
        ensure!(fc.k == taps.len() * H && fc.n == H && hproj.n == RANK, "fc / selector shapes");
        let pred = DeviceBuffer::from_slice(&read_bf16(&ck, "candidate_selector.predecessor_codebook")?)?;
        let succ = DeviceBuffer::from_slice(&read_bf16(&ck, "candidate_selector.successor_codebook")?)?;
        ensure!(pred.len() == self.c.vocab * RANK && succ.len() == pred.len(), "codebook shapes");
        let hidden_norm = vecf(&ck, "hidden_norm.weight", false)?;
        let norm = vecf(&ck, "norm.weight", false)?;
        let mut weight_bytes = fc.bytes() + hproj.bytes() + pred.bytes() + succ.bytes();
        for ly in &layers {
            weight_bytes += ly.att_proj.bytes() + ly.qkv.bytes() + ly.kv.bytes() + ly.o.bytes() + ly.mlp_proj.bytes()
                + ly.gu.bytes() + ly.down.bytes();
        }
        let fast = self.kn.fast.is_some();
        let head_tc32 = fast && std::env::var("Q4_DFLASH_HEAD").map(|v| v != "lin").unwrap_or(true);
        let head4 = match (&self.kn.fast, std::env::var("Q4_DFLASH_HEAD4").map(|v| v == "1").unwrap_or(false)) {
            (Some(q), true) => {
                let (n, k) = (self.c.vocab, self.c.d);
                let qb = DeviceBuffer::<u8>::zeroed(n * k / 2)?;
                let bs = DeviceBuffer::<u8>::zeroed(n * k / 16)?;
                let qs = DeviceBuffer::<f32>::zeroed(n)?;
                unsafe { q.f4_copy(&self.s, qb.ptr(), bs.ptr(), qs.ptr(), self.lm_head.w.ptr(), n, k)? };
                self.s.sync()?;
                weight_bytes += n * k / 2 + n * k / 16 + n * 4;
                Some((qb, bs, qs))
            }
            _ => None,
        };
        let head8 = match (&self.kn.fast, head4.is_none() && std::env::var("Q4_DFLASH_F8").map(|v| v != "0").unwrap_or(true)) {
            (Some(_), true) if self.lms.as_ref().is_some_and(|_| self.lms_dev == self.cur) => {
                // the lm screen's e4m3 copy: the same q4f_f8_quant rows (row-independent), held by the model
                let l = self.lms.as_ref().unwrap();
                unsafe { Some((DeviceBuffer::view(l.q8.ptr(), l.q8.len()), DeviceBuffer::view(l.qs.ptr(), l.qs.len()))) }
            }
            (Some(q), true) => {
                let (n, k) = (self.c.vocab, self.c.d);
                let qb = DeviceBuffer::<u8>::zeroed(n * k)?;
                let qs = DeviceBuffer::<f32>::zeroed(n)?;
                unsafe { q.f8_copy(&self.s, qb.ptr(), qs.ptr(), self.lm_head.w.ptr(), n, k)? };
                self.s.sync()?;
                weight_bytes += n * k + n * 4;
                Some((qb, qs))
            }
            _ => None,
        };
        let mut lay8 = vec![];
        let f8l = std::env::var("Q4_DFLASH_F8L").unwrap_or_else(|_| "multi".into());
        let f8l_all = f8l == "1";
        if let (Some(q), true) = (&self.kn.fast, f8l == "1" || (f8l == "multi" && self.slots * BLK > 16)) {
            for ly in &layers {
                let mut v = vec![];
                for l in [&ly.att_proj, &ly.qkv, &ly.o, &ly.mlp_proj, &ly.gu, &ly.down] {
                    ensure!(l.k % 256 == 0, "f8 drafter layer: k {}", l.k);
                    let qb = DeviceBuffer::<u8>::zeroed(l.n * l.k)?;
                    let qs = DeviceBuffer::<f32>::zeroed(l.n)?;
                    unsafe { q.f8_copy(&self.s, qb.ptr(), qs.ptr(), l.w.ptr(), l.n, l.k)? };
                    weight_bytes += l.n * l.k + l.n * 4;
                    v.push((qb, qs));
                }
                lay8.push(v);
            }
            self.s.sync()?;
        }
        let topk_parts = if fast {
            std::env::var("Q4_DFLASH_TOPK_PARTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(32usize).min(64)
        } else {
            0
        };
        let nb = self.slots * BLK;
        let nd = self.slots * DRAFTS;
        let rmax = nb.max(CH);
        let capw = taps.len() * H;
        let d = Dflash {
            dv: std::env::var("Q4_DFLASH_VOCAB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if fast { 131072 } else { self.c.vocab }).clamp(16, self.c.vocab),
            taps, mask: gi(&dc["mask_token_id"]) as u32, win: win as u32, cps, ring: if cps < self.ctx { cps as u32 } else { 0 },
            eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32, theta: cfg["rope_theta"].as_f64().unwrap_or(1e7),
            layers, fc, hidden_norm, norm, hproj, pred, succ,
            cap: DeviceBuffer::zeroed(self.rows_max * capw)?,
            capx: if self.cus.len() > 1 { Some(DeviceBuffer::zeroed(self.rows_max * capw)?) } else { None },
            capx_pend: vec![],
            pend: DeviceBuffer::zeroed(self.slots * VMAX * capw)?,
            pend_pos: vec![0; self.slots],
            ids: DeviceBuffer::zeroed(nb)?,
            pos: DeviceBuffer::zeroed(rmax)?,
            cbase: DeviceBuffer::zeroed(rmax)?,
            cs: DeviceBuffer::zeroed(rmax * HD)?,
            res: DeviceBuffer::zeroed(nb * H)?,
            h: DeviceBuffer::zeroed(rmax * H)?,
            x: DeviceBuffer::zeroed(rmax * H)?,
            proj: DeviceBuffer::zeroed(nb * 512)?,
            qkvb: DeviceBuffer::zeroed(rmax * QKV)?,
            ao: DeviceBuffer::zeroed(nb * H)?,
            gub: DeviceBuffer::zeroed(nb * 2 * FF)?,
            act: DeviceBuffer::zeroed(nb * FF)?,
            hrows: DeviceBuffer::zeroed(nd * H)?,
            logits: DeviceBuffer::zeroed(nd * self.c.vocab)?,
            vals: DeviceBuffer::zeroed(nd * TOPK)?,
            cand: DeviceBuffer::zeroed(nd * TOPK)?,
            g: DeviceBuffer::zeroed(nd * RANK)?,
            anchors: DeviceBuffer::zeroed(self.slots)?,
            out: DeviceBuffer::zeroed(nd)?,
            graphs: DraftGraphs::new(), qkv1: std::cell::Cell::new(std::env::var("Q4_DFLASH_QKV").map(|v| v != "0").unwrap_or(true)), f,
            _module: module, weight_bytes, head_tc32, head8, head4, lay8, f8l_all, topk_parts,
            tkv: DeviceBuffer::zeroed(nd * 64 * TOPK)?,
            tki: DeviceBuffer::zeroed(nd * 64 * TOPK)?,
        };
        self.dfl = Some(Box::new(d));
        self.mtp_on = false;
        crate::engine::memt("after the DFlash2 drafter");
        Ok(())
    }

    /// The one-launch q / k / v form on / off at run time (Q4_DFLASH_QKV sets the start value).
    pub fn dflash_qkv1(&self, on: bool) {
        if let Some(d) = &self.dfl {
            d.qkv1.set(on);
        }
    }

    /// Drafter graphs on / off at run time (Q4_DFLASH_GRAPH sets the start value); the cached graphs stay.
    pub fn dflash_graphs(&self, on: bool) {
        if let Some(d) = &self.dfl {
            d.graphs.on.set(on);
        }
    }

    pub fn has_dflash(&self) -> bool {
        self.dfl.is_some()
    }
    pub fn dflash_weight_bytes(&self) -> usize {
        self.dfl.as_ref().map_or(0, |d| d.weight_bytes)
    }

    /// cos[64] | sin[64] of each position (NeoX, full head), f32
    fn dfl_rope(theta: f64, pos: &[u32]) -> Vec<f32> {
        let half = HD / 2;
        let inv: Vec<f32> = (0..half).map(|i| (1.0 / theta.powf((2 * i) as f64 / HD as f64)) as f32).collect();
        let mut v = vec![0f32; pos.len() * HD];
        for (r, &p) in pos.iter().enumerate() {
            for k in 0..half {
                let a = p as f32 * inv[k];
                v[r * HD + k] = a.cos();
                v[r * HD + half + k] = a.sin();
            }
        }
        v
    }

    /// Context K / V of `n` captured rows (src [n][5 * 2048]) at positions pos0 .. pos0 + n of `slot`.
    unsafe fn dfl_ctx_write(&self, slot: usize, src: DevPtr, n: usize, pos0: usize) -> Result<()> {
        let d = self.dfl.as_ref().unwrap();
        let (kn, s) = (&self.kn, &self.s);
        let capw = d.cap_ld();
        ensure!(pos0 + n <= self.ctx, "drafter context: {} positions of {}", pos0 + n, self.ctx);
        let mut r0 = 0;
        while r0 < n {
            let c = (n - r0).min(CH);
            let pos: Vec<u32> = (0..c).map(|i| (pos0 + r0 + i) as u32).collect();
            let cb: Vec<u64> = vec![(slot * d.cps * KVD) as u64; c];
            let cs = Self::dfl_rope(d.theta, &pos);
            // Q4_DFL_HSYNC=0 (default): no host waits around the context write. Its uploads are stream-ordered (the
            // pageable source is staged before the call returns) and everything after it on the engine stream, so the
            // host can enqueue the draft (its graph launch costs ~90 us of host time) while the write still runs.
            let hsync = env_flag("Q4_DFL_HSYNC", false);
            if hsync {
                s.sync()?;
            }
            // q4-prof: stream-ordered uploads on the engine stream (the context-wide copies waited for the commit
            // replay on its own stream, Q4_GDN_OVL, and so serialised it in front of the drafter)
            s.memcpy_htod(d.pos.ptr(), &pos)?;
            s.memcpy_htod(d.cbase.ptr(), &cb)?;
            s.memcpy_htod(d.cs.ptr(), &cs)?;
            kn.lin(s, &d.fc, src.add::<f32>(r0 * capw), d.x.ptr(), c, 1.0, false)?;
            kn.rmsnorm(s, d.h.ptr(), d.x.ptr(), d.hidden_norm.ptr(), H, 1, c, d.eps)?;
            for ly in &d.layers {
                kn.lin(s, &ly.kv, d.h.ptr(), d.qkvb.ptr(), c, 1.0, false)?;
                if d.qkv1.get() {
                    s.launch(&d.f.qkv_store, (c as u32, (KVD / HD) as u32), 32, 0, (d.qkvb.ptr(), (2 * KVD) as u32, 0u32,
                        DevPtr::NULL, ly.k_norm.ptr(), d.eps, d.cs.ptr(), ly.kc.ptr(), ly.vc.ptr(), KVD as u32, d.pos.ptr(),
                        d.cbase.ptr(), d.ring))?;
                } else {
                    s.launch(&d.f.hnorm_rope, (c as u32, (KVD / HD) as u32), 32, 0, (d.qkvb.ptr(), (2 * KVD) as u32,
                        ly.k_norm.ptr(), d.eps, d.cs.ptr(), ly.kc.ptr(), KVD as u32, d.pos.ptr(), d.cbase.ptr(), d.ring))?;
                    s.launch(&d.f.vstore, (c as u32, (KVD / 256) as u32), 256, 0, (d.qkvb.ptr().add::<f32>(KVD),
                        (2 * KVD) as u32, ly.vc.ptr(), KVD as u32, KVD as u32, d.pos.ptr(), d.cbase.ptr(), d.ring))?;
                }
            }
            r0 += c;
        }
        if env_flag("Q4_DFL_HSYNC", false) {
            s.sync()?;
        }
        Ok(())
    }

    /// After a forward: prompt / plain rows go into the draft context now, verify rows wait for [`commit`].
    pub(crate) unsafe fn dfl_after_forward(&mut self, segs: &[Seg]) -> Result<()> {
        self.to_dev(self.last_dev())?;
        let pend = std::mem::take(&mut self.dfl.as_mut().unwrap().capx_pend);
        for (k, rows) in pend {
            let d = self.dfl.as_ref().unwrap();
            self.kn.copy2d(&self.s, d.cap.ptr().add::<f32>(k * H), d.cap_ld(), d.capx.as_ref().unwrap().ptr().add::<f32>(k * self.rows_max * H),
                H, rows, H)?;
        }
        let pf = self.kn.pf.get();
        self.kn.pf.set(false);
        let r = unsafe { self.dfl_after_forward_in(segs) };
        self.kn.pf.set(pf);
        r
    }

    unsafe fn dfl_after_forward_in(&mut self, segs: &[Seg]) -> Result<()> {
        let capw = self.dfl.as_ref().unwrap().cap_ld();
        for sg in segs {
            let src = self.dfl.as_ref().unwrap().cap.ptr().add::<f32>(sg.r0 * capw);
            if sg.ro {
                let d = self.dfl.as_mut().unwrap();
                self.s.memcpy_dtod(d.pend.ptr().add::<f32>(sg.slot * VMAX * capw), src, sg.n * capw * 4)?;
                d.pend_pos[sg.slot] = sg.pos0;
            } else {
                unsafe { self.dfl_ctx_write(sg.slot, src, sg.n, sg.pos0)? };
            }
        }
        self.s.sync()?;
        Ok(())
    }

    /// The first n rows of the slot's last verify item are kept: their reads become draft context.
    pub(crate) unsafe fn dfl_commit(&mut self, slot: usize, n: usize) -> Result<()> {
        self.to_dev(self.last_dev())?;
        let d = self.dfl.as_ref().unwrap();
        let src = d.pend.ptr().add::<f32>(slot * VMAX * d.cap_ld());
        let p0 = d.pend_pos[slot];
        let pf = self.kn.pf.get();
        self.kn.pf.set(false);
        let r = unsafe { self.dfl_ctx_write(slot, src, n, p0) };
        self.kn.pf.set(pf);
        r
    }

    /// DFlash2 drafts: for each (slot, anchor) — the token picked after the slot's last position — 7 greedy drafts.
    pub fn dflash_draft(&mut self, items: &[(usize, u32)]) -> Result<Vec<Vec<u32>>> {
        ensure!(self.dfl.is_some(), "no DFlash drafter loaded");
        crate::engine::memt_first(1, 4, "before a DFlash2 draft");
        ensure!(!items.is_empty() && items.len() <= self.slots, "dflash: {} items", items.len());
        self.to_dev(self.last_dev())?;
        let ni = items.len();
        let nb = ni * BLK;
        let nd = ni * DRAFTS;
        let pf = self.kn.pf.get();
        // more than one 16-row block of the decode GEMV: the tensor-core GEMM reads each weight once for all the rows
        // (the e4m3 layers read their weights once for 32 rows)
        let f8l = self.dfl.as_ref().is_some_and(|d| !d.lay8.is_empty() && (d.f8l_all || nb > 16));
        self.kn.pf.set(nb > 16 && !f8l);
        let d = self.dfl.as_ref().unwrap();
        let s = &self.s;
        let mut ids = vec![d.mask; nb];
        let mut pos = vec![0u32; nb];
        let mut cb = vec![0u64; nb];
        for (i, &(slot, a)) in items.iter().enumerate() {
            let p0 = self.tokens[slot].len();
            ensure!(p0 + BLK <= self.ctx, "dflash: slot {slot} at {p0} of {}", self.ctx);
            ids[i * BLK] = a;
            for j in 0..BLK {
                pos[i * BLK + j] = (p0 + j) as u32;
                cb[i * BLK + j] = (slot * d.cps * KVD) as u64;
            }
        }
        let anchors: Vec<u32> = items.iter().map(|i| i.1).collect();
        let cs = Self::dfl_rope(d.theta, &pos);
        let mut out = vec![0u32; nd];
        unsafe {
            // the host staging of a non-card embedding table (TokEmbed::src) is reused: wait for its last reader then
            if env_flag("Q4_DFL_HSYNC", false) || !matches!(&self.embed, crate::weights::TokEmbed::Dev(_)) {
                s.sync()?;
            }
            // q4-prof: the drafter's token ids on the engine stream too (TokEmbed::src's context-wide copy waited for
            // the overlapped commit replay)
            let (et, ei) = match &self.embed {
                crate::weights::TokEmbed::Dev(b) => {
                    s.memcpy_htod(d.ids.ptr(), &ids)?;
                    (b.ptr(), d.ids.ptr())
                }
                _ => self.embed.src(&ids, d.ids.ptr())?,
            };
            s.memcpy_htod(d.pos.ptr(), &pos)?;
            s.memcpy_htod(d.cbase.ptr(), &cb)?;
            s.memcpy_htod(d.cs.ptr(), &cs)?;
            s.memcpy_htod(d.anchors.ptr(), &anchors)?;
            self.dfl_steps(ni, et, ei)?;
            s.memcpy_dtoh(&mut out, d.out.ptr())?;
            s.sync()?;
        }
        self.kn.pf.set(pf);
        Ok(out.chunks(DRAFTS).map(|c| c.to_vec()).collect())
    }

    /// The draft step's launches for `ni` items (inputs already uploaded): the item count's graph replayed, captured
    /// (second sighting) or run eager.
    /// `et` / `ei`: the embedding source (TokEmbed::src: the card table + d.ids, or the pinned host staging + iota), the
    /// same two addresses on every call, so a captured graph may keep them; a change drops the graphs.
    unsafe fn dfl_steps(&self, ni: usize, et: DevPtr, ei: DevPtr) -> Result<()> {
        let d = self.dfl.as_ref().unwrap();
        let g = &d.graphs;
        // a graph per item count and launch form
        let key = 2 * ni + d.qkv1.get() as usize;
        if !g.on.get() || self.prof.is_some() {
            return unsafe { self.dfl_launch(ni, et, ei) };
        }
        if g.src.get() != (et, ei) {
            g.map.borrow_mut().clear();
            g.seen.borrow_mut().clear();
            g.src.set((et, ei));
        }
        if let Some(gr) = g.map.borrow().get(&key) {
            gr.launch(&self.s)?;
            g.replays.set(g.replays.get() + 1);
            return Ok(());
        }
        if g.seen.borrow_mut().insert(key) {
            g.eager.set(g.eager.get() + 1);
            return unsafe { self.dfl_launch(ni, et, ei) };
        }
        self.s.begin_capture()?;
        let r = unsafe { self.dfl_launch(ni, et, ei) };
        match (r, self.s.end_capture()) {
            (Ok(()), Ok(gr)) => {
                gr.launch(&self.s)?;
                g.map.borrow_mut().insert(key, gr);
                g.captures.set(g.captures.get() + 1);
                Ok(())
            }
            (r, c) => {
                // the launches were recorded, not run: run them eager
                let e = match (r, c) {
                    (Err(e), _) => format!("{e:#}"),
                    (_, Err(e)) => format!("{e:#}"),
                    _ => String::new(),
                };
                eprintln!("q4: drafter graph capture for {ni} items failed ({e}); drafter graphs switched off");
                g.on.set(false);
                unsafe { self.dfl_launch(ni, et, ei) }
            }
        }
    }

    /// The draft step's launches for `ni` items on the main stream, inputs (ids, pos, cbase, cs, anchors) already on
    /// the device: no host work, no sync (graph-capturable).
    unsafe fn dfl_launch(&self, ni: usize, et: DevPtr, ei: DevPtr) -> Result<()> {
        let d = self.dfl.as_ref().unwrap();
        let (kn, s) = (&self.kn, &self.s);
        let (nb, nd, vocab) = (ni * BLK, ni * DRAFTS, self.c.vocab);
        // e4m3 draft layers (Q4_DFLASH_F8L): the rule dflash_draft uses for the GEMM path, a function of ni only
        let f8l = !d.lay8.is_empty() && (d.f8l_all || nb > 16);
        unsafe {
            s.launch(&d.f.embed, nb as u32, 256, 0, (d.res.ptr(), et, ei, H as u32))?;
            let nbu = nb as u32;
            let conv = |x: DevPtr, proj: DevPtr, side: usize, base: DevPtr, out: DevPtr, res: DevPtr| -> Result<()> {
                s.launch(&d.f.conv, (nbu, (H / 256) as u32), 256, 0, (out, x, proj, 512u32, (side * 256) as u32,
                    base.add::<u16>(side * 2 * H), res))?;
                Ok(())
            };
            // a draft layer GEMV: e4m3 (Q4_DFLASH_F8L=1) or the bf16 rows
            let dl = |li: usize, j: usize, l: &Lin, x: DevPtr, y: DevPtr| -> Result<()> {
                match (&kn.fast, d.lay8.get(li).filter(|_| f8l)) {
                    (Some(q), Some(v)) => q.head_gemv(s, y, l.n, x, l.k, nb, l.k, v[j].0.ptr(), l.n, 1.0, Some(v[j].1.ptr())),
                    _ => kn.lin(s, l, x, y, nb, 1.0, false),
                }
            };
            for (li, ly) in d.layers.iter().enumerate() {
                kn.rmsnorm(s, d.h.ptr(), d.res.ptr(), ly.in_ln.ptr(), H, 1, nb, d.eps)?;
                dl(li, 0, &ly.att_proj, d.h.ptr(), d.proj.ptr())?;
                conv(d.h.ptr(), d.proj.ptr(), 0, ly.att_base.ptr(), d.x.ptr(), DevPtr::NULL)?;
                dl(li, 1, &ly.qkv, d.x.ptr(), d.qkvb.ptr())?;
                if d.qkv1.get() {
                    s.launch(&d.f.qkv_store, (nbu, (NQ + KVD / HD) as u32), 32, 0, (d.qkvb.ptr(), QKV as u32, NQ as u32,
                        ly.q_norm.ptr(), ly.k_norm.ptr(), d.eps, d.cs.ptr(), ly.kc.ptr(), ly.vc.ptr(), KVD as u32,
                        d.pos.ptr(), d.cbase.ptr(), d.ring))?;
                } else {
                    s.launch(&d.f.hnorm_rope, (nbu, NQ as u32), 32, 0, (d.qkvb.ptr(), QKV as u32, ly.q_norm.ptr(), d.eps,
                        d.cs.ptr(), DevPtr::NULL, 0u32, d.pos.ptr(), d.cbase.ptr(), d.ring))?;
                    s.launch(&d.f.hnorm_rope, (nbu, (KVD / HD) as u32), 32, 0, (d.qkvb.ptr().add::<f32>(NQ * HD),
                        QKV as u32, ly.k_norm.ptr(), d.eps, d.cs.ptr(), ly.kc.ptr(), KVD as u32, d.pos.ptr(), d.cbase.ptr(), d.ring))?;
                    s.launch(&d.f.vstore, (nbu, (KVD / 256) as u32), 256, 0, (d.qkvb.ptr().add::<f32>(NQ * HD + KVD),
                        QKV as u32, ly.vc.ptr(), KVD as u32, KVD as u32, d.pos.ptr(), d.cbase.ptr(), d.ring))?;
                }
                s.launch(&d.f.attn, (NQ as u32, nbu), 128, 0, (d.ao.ptr(), d.qkvb.ptr(), QKV as u32, ly.kc.ptr(),
                    ly.vc.ptr(), d.win, 1.0f32 / (HD as f32).sqrt(), d.pos.ptr(), d.cbase.ptr(), d.ring))?;
                dl(li, 2, &ly.o, d.ao.ptr(), d.x.ptr())?;
                conv(d.x.ptr(), d.proj.ptr(), 1, ly.att_base.ptr(), DevPtr::NULL, d.res.ptr())?;
                kn.rmsnorm(s, d.h.ptr(), d.res.ptr(), ly.post_ln.ptr(), H, 1, nb, d.eps)?;
                dl(li, 3, &ly.mlp_proj, d.h.ptr(), d.proj.ptr())?;
                conv(d.h.ptr(), d.proj.ptr(), 0, ly.mlp_base.ptr(), d.x.ptr(), DevPtr::NULL)?;
                dl(li, 4, &ly.gu, d.x.ptr(), d.gub.ptr())?;
                s.launch(&d.f.swiglu, (g256(FF), nbu), 256, 0, (d.act.ptr(), d.gub.ptr(), FF as u32))?;
                dl(li, 5, &ly.down, d.act.ptr(), d.x.ptr())?;
                conv(d.x.ptr(), d.proj.ptr(), 1, ly.mlp_base.ptr(), DevPtr::NULL, d.res.ptr())?;
            }
            kn.rmsnorm(s, d.h.ptr(), d.res.ptr(), d.norm.ptr(), H, 1, nb, d.eps)?;
            for i in 0..ni {
                kn.copy2d(s, d.hrows.ptr().add::<f32>(i * DRAFTS * H), H, d.h.ptr().add::<f32>((i * BLK + 1) * H), H,
                    DRAFTS, H)?;
            }
            // the head over the first hv rows (Q4_DFLASH_VOCAB) of the NVFP4 / e4m3 copy or the bf16 rows (rows are
            // independent: a vocabulary cut is the same GEMV over a prefix)
            let hv = d.dv.min(vocab);
            match (&kn.fast, &d.head4, &d.head8) {
                (Some(q), Some((qb, bs, qs)), _) => {
                    q.head_gemv_f4(s, d.logits.ptr(), hv, d.hrows.ptr(), H, nd, H, qb.ptr(), bs.ptr(), qs.ptr(), hv, 1.0)?;
                }
                (Some(q), None, Some((b, s8))) => {
                    q.head_gemv(s, d.logits.ptr(), hv, d.hrows.ptr(), H, nd, H, b.ptr(), hv, 1.0, Some(s8.ptr()))?;
                }
                (Some(q), None, None) if d.head_tc32 => {
                    q.head_gemv(s, d.logits.ptr(), hv, d.hrows.ptr(), H, nd, H, self.lm_head.w.ptr(), hv, 1.0, None)?;
                }
                (Some(q), None, None) if hv < vocab => {
                    q.gemv(s, d.logits.ptr(), hv, d.hrows.ptr(), H, nd, H, &[(self.lm_head.w.ptr(), hv)],
                        fe_q4f::ks_for(hv, H), 1.0, fe_q4f::Epi::Set)?;
                }
                _ => {
                    ensure!(hv == vocab, "Q4_DFLASH_VOCAB needs the q4f kernels");
                    kn.lin(s, &self.lm_head, d.hrows.ptr(), d.logits.ptr(), nd, 1.0, false)?;
                }
            }
            match &kn.fast {
                Some(q) if d.topk_parts > 0 => q.top16(s, d.vals.ptr(), d.cand.ptr(), d.logits.ptr(), hv, hv, nd, d.topk_parts,
                    d.tkv.ptr(), d.tki.ptr())?,
                _ => s.launch(&d.f.top16, nd as u32, 256, 0, (d.vals.ptr(), d.cand.ptr(), d.logits.ptr(), hv as u32))?,
            }
            kn.lin(s, &d.hproj, d.hrows.ptr(), d.g.ptr(), nd, 1.0, false)?;
            s.launch(&d.f.select, ni as u32, 512, 0, (d.out.ptr(), d.cand.ptr(), d.vals.ptr(), d.g.ptr(), d.pred.ptr(),
                d.succ.ptr(), d.anchors.ptr()))?;
        }
        Ok(())
    }
}
