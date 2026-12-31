//! DFlash2 drafter of Muse-Glimmer-1.5 (meta-models Muse-Glimmer-1.5-30B-NVFP4-assistant, 5 layers, W4A16 NVFP4):
//! blocks of 16 rows (the anchor + 15 mask rows), attention non-causal inside the block over a 2048 sliding window of
//! its own K / V (made from the target's residuals at 5 layers through `fc`), two-tap grouped dynamic convs around
//! attention and MLP, the target's embedding and lm_head, a top-16 + low-rank candidate selector walked greedily.
//! The structure follows fe-q4's dflash.rs (Qwen4); the kernels are k-muse's muse_df_*. Drafts only: the target
//! verifies every draft, so the drafter never changes an output.
use anyhow::{Context, Result, ensure};
use fe_cuda::{DevPtr, DeviceBuffer, Function};
use fe_fp4::Checkpoint;

use crate::engine::tp::{Call, nv4_cols, nv4_rows};
use crate::engine::{D, FF, HD, LOGIT_MAX, Model, Nv4, VOCAB, bf16s_f32};

pub const BLK: usize = 16;
pub const DRAFTS: usize = BLK - 1;
const DNQ: usize = 32;
const DNKV: usize = 8;
const KVD: usize = DNKV * HD; // 1024
const QKV: usize = DNQ * HD + 2 * KVD; // 6144
const G: usize = D / 16; // 416 conv groups
const PROJ: usize = 2 * 2 * G; // 1664
const RANK: usize = 256;
const TOPK: usize = 16;
const NTAP: usize = 5;
const WIN: usize = 2048;
/// draft K / V cells a slot: the window of the block's last row plus the block, rounded up
pub const CPS: usize = 2304;
/// rows of one context write (prompt pieces are at most this)
const CH: usize = 1024;
const MASK: u32 = 201818;
/// muse_df_gemvb: K splits of the D-wide bf16 linears (8 k64 steps each), rows a pass, its x staging bytes
const GB_KS: usize = D / 64 / 8;
const GB_ROWS: usize = 32;
const GB_SMEM: usize = GB_ROWS * (32 * 8 + 4) * 4;

/// The capture convention from the environment: MUSE_DFLASH_TAPS = after (the residual after target layers
/// target_layer_ids, the HF hidden_states[id + 1]) or before (before them, sglang's muse_glimmer capture);
/// MUSE_DFLASH_EMBNORM = 1 (the block rows through the target's embed norm) or 0.
pub fn env_conv() -> ([usize; NTAP], bool) {
    let after = std::env::var("MUSE_DFLASH_TAPS").map_or(DEFAULT_AFTER, |v| v != "before");
    let en = std::env::var("MUSE_DFLASH_EMBNORM").map_or(DEFAULT_EMBNORM, |v| v != "0");
    let tl = [1usize, 13, 25, 37, 49];
    (if after { tl } else { tl.map(|t| t - 1) }, en)
}
// 2026-12-20 CPU reference (dref.py, 3 prompts x 24 anchors, mean accepted drafts of 15): before / raw 13.71 code,
// 0.96 prose, 4.17 agent; after / raw 12.54, 1.00, 3.21; after / norm 11.83, 1.00, 2.71; before / norm 9.58, 0.92,
// 2.62. Before / raw is also what sglang's muse_glimmer.py + dflash.py do (capture before layer id, the target's
// embed_tokens without its norm).
const DEFAULT_AFTER: bool = false;
const DEFAULT_EMBNORM: bool = false;

pub struct DLayer {
    in_ln: DeviceBuffer<f32>,
    post_ln: DeviceBuffer<f32>,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    att_proj: DeviceBuffer<u16>,
    att_base: DeviceBuffer<u16>,
    qkv: Nv4,
    o: Nv4,
    mlp_proj: DeviceBuffer<u16>,
    mlp_base: DeviceBuffer<u16>,
    gu: Nv4,
    down: Nv4,
    pub kc: DeviceBuffer<u16>,
    pub vc: DeviceBuffer<u16>,
}

pub(crate) struct DFns {
    embed: Function,
    rms: Function,
    conv: Function,
    qkv_store: Function,
    attn: Function,
    attn2: Function,
    swiglu: Function,
    gemv_bf16: Function,
    gemvb: Function,
    gred: Function,
    top16: Function,
    toppk: Function,
    topmg: Function,
    select: Function,
    pub cap: Function,
}

pub struct Dflash {
    /// target layers (0-based) after which the residual is captured, in fc's concat order
    pub taps: [usize; NTAP],
    /// the block's token rows through the target's embed norm (weightless RMSNorm) or raw
    pub embed_norm: bool,
    layers: Vec<DLayer>,
    fc: Nv4,
    hidden_norm: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    hproj: DeviceBuffer<u16>,
    pred: DeviceBuffer<u16>,
    succ: DeviceBuffer<u16>,
    /// the captures of the last target forward [rows][5 * D]
    pub cap: DeviceBuffer<f32>,
    /// each slot's last verify rows until commit [slot][BLK][5 * D], their first position and count
    pend: DeviceBuffer<f32>,
    pend_pos: Vec<usize>,
    pend_n: Vec<usize>,
    gath: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    pos: DeviceBuffer<u32>,
    cbase: DeviceBuffer<u64>,
    cs: DeviceBuffer<f32>,
    res: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    proj: DeviceBuffer<f32>,
    qkvb: DeviceBuffer<f32>,
    ao: DeviceBuffer<f32>,
    gub: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    hrows: DeviceBuffer<f32>,
    vals: DeviceBuffer<f32>,
    cand: DeviceBuffer<u32>,
    g: DeviceBuffer<f32>,
    /// muse_df_gemvb partials [GB_KS][GB_ROWS][PROJ], and the unit column scales muse_gemv416_red multiplies by
    gbp: DeviceBuffer<f32>,
    ones: DeviceBuffer<f32>,
    /// tensor parallel: this rank holds MLP features ff0..ff0 + ff of every drafter layer and scores its lm_head rows;
    /// pk: the top-16 exchange [rows][64]
    pub split: bool,
    ff: usize,
    pk: DeviceBuffer<f32>,
    anchors: DeviceBuffer<u32>,
    out: DeviceBuffer<u32>,
    /// selector per-item draft counts and row offsets (active post-layer rows)
    sks: DeviceBuffer<u32>,
    soff: DeviceBuffer<u32>,
    pub(crate) f: DFns,
    pub weight_bytes: usize,
    pub kv_bytes: usize,
    /// drafts made / steps (for the log)
    pub n_drafts: std::cell::Cell<usize>,
    _m: fe_cuda::Module,
}

fn bf16buf(ck: &Checkpoint, name: &str, n: usize) -> Result<DeviceBuffer<u16>> {
    let b = ck.read(name)?;
    ensure!(b.len() == n * 2, "{name}: {} bytes, want {}", b.len(), n * 2);
    let v: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    Ok(DeviceBuffer::from_slice(&v)?)
}

fn f32buf(ck: &Checkpoint, name: &str, n: usize) -> Result<DeviceBuffer<f32>> {
    let v = bf16s_f32(&ck.read(name)?);
    ensure!(v.len() == n, "{name}: {} values, want {n}", v.len());
    Ok(DeviceBuffer::from_slice(&v)?)
}

impl Dflash {
    /// The drafter K / V cells of positions lo..hi of slot s, as contiguous (first cell, cells) runs.
    pub fn runs(s: usize, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let mut v = vec![];
        let mut p = lo;
        while p < hi {
            let c = p % CPS;
            let n = (CPS - c).min(hi - p);
            v.push((s * CPS + c, n));
            p += n;
        }
        v
    }
    /// Host bytes of a slot's drafter window (in a snapshot)
    pub fn snap_bytes(&self) -> usize {
        self.layers.len() * 2 * WIN * KVD * 2
    }
    pub fn layers(&self) -> &[DLayer] {
        &self.layers
    }
}

impl Model {
    /// Load the DFlash2 drafter of `dir`. taps: target layers after which the residual is captured; embed_norm: the
    /// block rows through the target's embed norm.
    pub fn load_dflash(&mut self, dir: &std::path::Path, taps: [usize; NTAP], embed_norm: bool) -> Result<()> {
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("{}/config.json", dir.display()))?)?;
        let dc = &cfg["dflash_config"];
        let gi = |v: &serde_json::Value| v.as_u64().unwrap_or(0) as usize;
        ensure!(gi(&cfg["hidden_size"]) == D && gi(&cfg["num_attention_heads"]) == DNQ && gi(&cfg["head_dim"]) == HD
            && gi(&cfg["num_key_value_heads"]) == DNKV && gi(&cfg["intermediate_size"]) == FF && gi(&cfg["vocab_size"]) == VOCAB
            && gi(&dc["block_size"]) == BLK && gi(&dc["selector_rank"]) == RANK && gi(&dc["selector_top_k"]) == TOPK
            && gi(&dc["conv_kernel_size"]) == 2 && gi(&dc["conv_group_size"]) == 16 && cfg["is_causal"] == false
            && gi(&dc["mask_token_id"]) == MASK as usize && gi(&cfg["sliding_window"]) == WIN,
            "{}: not the Muse-Glimmer-1.5 DFlash2 drafter layout", dir.display());
        let tl: Vec<usize> = dc["target_layer_ids"].as_array().context("target_layer_ids")?.iter().map(gi).collect();
        ensure!(tl.len() == NTAP, "target layers {tl:?}");
        // tensor parallel over a transport that splits the drafter: every rank loads it, with its share of the MLPs
        // (MUSE_DF_TP=0 on rank 0: rank 0 alone, whole)
        let (rank, split) = self.tp.as_ref().map_or((0, false), |t| (t.rank, t.world == 2 && t.comm.splits_drafter()
            && (t.rank > 0 || std::env::var("MUSE_DF_TP").map_or(true, |v| v != "0"))));
        if split {
            let d = dir.to_str().context("drafter path")?.to_string();
            self.lead(|| Ok(Call::Drafter { dir: d, taps: taps.to_vec(), norm: embed_norm }))?;
        }
        let ff = if split { FF / 2 } else { FF };
        let ffr = (rank * ff, (rank + 1) * ff);
        let ck = Checkpoint::open(dir)?;
        let m = fe_cuda::Module::load(crate::K_MUSE_CUBIN)?;
        let fnn = |n: &str| m.function(n);
        let f = DFns { embed: fnn("muse_df_embed")?, rms: fnn("muse_df_rms")?, conv: fnn("muse_df_conv")?,
            qkv_store: fnn("muse_df_qkv_store")?, attn: fnn("muse_df_attn")?, attn2: fnn("muse_df_attn2")?, swiglu: fnn("muse_df_swiglu")?,
            gemv_bf16: fnn("muse_df_gemv_bf16")?,
            gemvb: { let f = fnn("muse_df_gemvb")?; f.set_max_dynamic_smem(GB_SMEM as u32)?; f }, gred: fnn("muse_gemv416_red")?, top16: fnn("muse_df_top16")?, toppk: fnn("muse_df_toppk")?, topmg: fnn("muse_df_topmg")?, select: fnn("muse_df_select")?,
            cap: fnn("muse_df_cap")? };
        let cells = self.slots * CPS * KVD;
        let mut layers = vec![];
        let mut weight_bytes = 0;
        let mut kv_bytes = 0;
        for l in 0..5 {
            let p = |s: &str| format!("layers.{l}.{s}");
            let ly = DLayer {
                in_ln: f32buf(&ck, &p("input_layernorm.weight"), D)?,
                post_ln: f32buf(&ck, &p("post_attention_layernorm.weight"), D)?,
                q_norm: f32buf(&ck, &p("self_attn.q_norm.weight"), HD)?,
                k_norm: f32buf(&ck, &p("self_attn.k_norm.weight"), HD)?,
                att_proj: bf16buf(&ck, &p("attention_conv.kernel_projection.weight"), PROJ * D)?,
                att_base: bf16buf(&ck, &p("attention_conv.base_kernel"), 4 * D)?,
                qkv: Nv4::load(&ck, &[&p("self_attn.q_proj"), &p("self_attn.k_proj"), &p("self_attn.v_proj")])?,
                o: Nv4::load(&ck, &[&p("self_attn.o_proj")])?,
                mlp_proj: bf16buf(&ck, &p("mlp_conv.kernel_projection.weight"), PROJ * D)?,
                mlp_base: bf16buf(&ck, &p("mlp_conv.base_kernel"), 4 * D)?,
                gu: if split { nv4_rows(&ck, &[(&p("mlp.gate_proj"), ffr), (&p("mlp.up_proj"), ffr)])? }
                    else { Nv4::load(&ck, &[&p("mlp.gate_proj"), &p("mlp.up_proj")])? },
                down: if split { nv4_cols(&ck, &p("mlp.down_proj"), ffr)? } else { Nv4::load(&ck, &[&p("mlp.down_proj")])? },
                kc: DeviceBuffer::zeroed(cells)?,
                vc: DeviceBuffer::zeroed(cells)?,
            };
            ensure!(ly.qkv.n == QKV && ly.qkv.k == D && ly.o.n == D && ly.o.k == DNQ * HD && ly.gu.n == 2 * ff
                && ly.down.n == D && ly.down.k == ff, "drafter layer {l} shapes");
            weight_bytes += ly.qkv.bytes() + ly.o.bytes() + ly.gu.bytes() + ly.down.bytes() + ly.att_proj.bytes()
                + ly.mlp_proj.bytes();
            kv_bytes += ly.kc.bytes() + ly.vc.bytes();
            layers.push(ly);
        }
        let fc = Nv4::load(&ck, &["fc"])?;
        ensure!(fc.n == D && fc.k == NTAP * D, "fc {}x{}", fc.n, fc.k);
        let hproj = bf16buf(&ck, "candidate_selector.hidden_projection.weight", RANK * D)?;
        let pred = bf16buf(&ck, "candidate_selector.predecessor_codebook", VOCAB * RANK)?;
        let succ = bf16buf(&ck, "candidate_selector.successor_codebook", VOCAB * RANK)?;
        weight_bytes += fc.bytes() + hproj.bytes() + pred.bytes() + succ.bytes();
        let nb = self.slots * BLK;
        let nd = self.slots * DRAFTS;
        let rmax = nb.max(CH);
        let capw = NTAP * D;
        let d = Dflash {
            taps, embed_norm, layers, fc,
            hidden_norm: f32buf(&ck, "hidden_norm.weight", D)?,
            norm: f32buf(&ck, "norm.weight", D)?,
            hproj, pred, succ,
            cap: DeviceBuffer::zeroed(CH.max(crate::engine::DEC_MAX) * capw)?,
            pend: DeviceBuffer::zeroed(self.slots * BLK * capw)?,
            pend_pos: vec![0; self.slots],
            pend_n: vec![0; self.slots],
            gath: DeviceBuffer::zeroed(nb * capw)?,
            ids: DeviceBuffer::zeroed(nb)?,
            pos: DeviceBuffer::zeroed(rmax)?,
            cbase: DeviceBuffer::zeroed(rmax)?,
            cs: DeviceBuffer::zeroed(rmax * HD)?,
            res: DeviceBuffer::zeroed(rmax * D)?,
            h: DeviceBuffer::zeroed(rmax * D)?,
            x: DeviceBuffer::zeroed(nb * D)?,
            y: DeviceBuffer::zeroed(nb * D)?,
            proj: DeviceBuffer::zeroed(nb * PROJ)?,
            qkvb: DeviceBuffer::zeroed(rmax * 2 * KVD.max(QKV / 2))?,
            ao: DeviceBuffer::zeroed(nb * DNQ * HD)?,
            gub: DeviceBuffer::zeroed(nb * 2 * FF)?,
            act: DeviceBuffer::zeroed(nb * FF)?,
            hrows: DeviceBuffer::zeroed(nd * D)?,
            vals: DeviceBuffer::zeroed(nd * TOPK)?,
            cand: DeviceBuffer::zeroed(nd * TOPK)?,
            g: DeviceBuffer::zeroed(nd * RANK)?,
            gbp: DeviceBuffer::zeroed(GB_KS * GB_ROWS * PROJ)?,
            ones: DeviceBuffer::from_slice(&vec![1.0f32; PROJ])?,
            split, ff, pk: DeviceBuffer::zeroed(nd * 64)?,
            anchors: DeviceBuffer::zeroed(self.slots)?,
            out: DeviceBuffer::zeroed(nd)?,
            sks: DeviceBuffer::zeroed(self.slots)?,
            soff: DeviceBuffer::zeroed(self.slots)?,
            f, weight_bytes, kv_bytes, n_drafts: std::cell::Cell::new(0), _m: m,
        };
        eprintln!("muse: DFlash2 drafter {}: weights {:.2} GB, K / V {:.3} GB ({CPS} cells x {} lanes), captures after target \
            layers {taps:?} (checkpoint target_layer_ids {tl:?}), embed norm {}{}", dir.display(), weight_bytes as f64 / 1e9,
            kv_bytes as f64 / 1e9, self.slots, if embed_norm { "on" } else { "off" },
            if split { "; split over the ranks" } else { "" });
        self.dfl = Some(Box::new(d));
        // decode graphs hold the drafter tap buffers by address
        self.graphs_clear();
        self.s.sync()?;
        if split {
            self.tp.as_mut().unwrap().comm.barrier()?;
        }
        Ok(())
    }

    /// After a target forward over `items` (rows in order): prompt rows go into the draft context now (prefill commits
    /// them), decode / verify rows wait in the slot's pend for `commit_rows`.
    pub(crate) fn dfl_after_forward(&mut self, items: &[(usize, usize, usize)], prompt: bool) -> Result<()> {
        let capw = NTAP * D;
        let Some(d) = self.dfl.as_mut() else { return Ok(()) };
        if prompt {
            let rows: Vec<(usize, usize)> = items.iter().flat_map(|&(s, p0, n)| (0..n).map(move |i| (s, p0 + i))).collect();
            // one prompt item: its rows at positions a later row of the same prefill call writes again (cell = pos % CPS)
            // are left out; the ring ends the same (long prompts: only the last CPS rows of a call are projected)
            let end = self.pf_end.get();
            // MUSE_DFL_SKIP=0: every row, as before
            let on = std::env::var("MUSE_DFL_SKIP").map_or(true, |v| v != "0");
            let skip = if on && items.len() == 1 { rows.iter().take_while(|r| r.1 + CPS < end).count() } else { 0 };
            if skip == rows.len() {
                return Ok(());
            }
            let src = d.cap.at(skip * capw);
            return unsafe { self.dfl_ctx_write(src, &rows[skip..]) };
        }
        let mut r = 0;
        for &(s, p0, n) in items {
            ensure!(n <= BLK, "drafter: {n} verify rows > {BLK}");
            self.s.memcpy_dtod(d.pend.at(s * BLK * capw), d.cap.at(r * capw), n * capw * 4)?;
            d.pend_pos[s] = p0;
            d.pend_n[s] = n;
            r += n;
        }
        Ok(())
    }

    /// The first n rows of each listed slot's last verify forward become draft context.
    pub(crate) fn dfl_commit(&mut self, c: &[(usize, usize)]) -> Result<()> {
        let capw = NTAP * D;
        let Some(d) = self.dfl.as_ref() else { return Ok(()) };
        let mut rows = vec![];
        let mut r = 0;
        for &(s, n) in c {
            if n == 0 {
                continue;
            }
            ensure!(n <= d.pend_n[s], "drafter commit: {n} of {} rows (slot {s})", d.pend_n[s]);
            self.s.memcpy_dtod(d.gath.at(r * capw), d.pend.at(s * BLK * capw), n * capw * 4)?;
            rows.extend((0..n).map(|i| (s, d.pend_pos[s] + i)));
            r += n;
        }
        if rows.is_empty() {
            return Ok(());
        }
        let src = d.gath.ptr();
        unsafe { self.dfl_ctx_write(src, &rows) }
    }

    /// Draft context of captured rows src [rows.len()][5 * D]: fc, hidden_norm, every layer's k / v (normed, roped)
    /// into the slot's ring at the row's position.
    unsafe fn dfl_ctx_write(&self, src: DevPtr, rows: &[(usize, usize)]) -> Result<()> {
        let d = self.dfl.as_ref().unwrap();
        let s = &self.s;
        let capw = NTAP * D;
        for (ci, ch) in rows.chunks(CH).enumerate() {
            let n = ch.len();
            let pos: Vec<u32> = ch.iter().map(|r| r.1 as u32).collect();
            let cb: Vec<u64> = ch.iter().map(|r| (r.0 * CPS * KVD) as u64).collect();
            let cs = self.cs_rows(&pos);
            unsafe {
                s.memcpy_htod(d.pos.ptr(), &pos)?;
                s.memcpy_htod(d.cbase.ptr(), &cb)?;
                s.memcpy_htod(d.cs.ptr(), &cs)?;
                if n > 16 {
                    self.gemv_f4(d.res.ptr(), D, src.add::<f32>(ci * CH * capw), capw, n, &d.fc)?;
                } else {
                    self.gemv_dec(d.res.ptr(), D, src.add::<f32>(ci * CH * capw), capw, n, &d.fc)?;
                }
                s.launch(&d.f.rms, n as u32, 256, 0, (d.h.ptr(), d.res.ptr(), DevPtr(0), d.hidden_norm.ptr(), 1e-5f32))?;
                for ly in &d.layers {
                    // the k | v rows of the stacked q | k | v weight
                    let w = &ly.qkv;
                    let r0 = DNQ * HD;
                    let (c, f, g) = (w.codes.at(r0 * D / 2), w.sf.at(r0 * D / 16), w.ws.at(r0));
                    if n > 16 {
                        self.gemv_f4_raw(d.qkvb.ptr(), 2 * KVD, d.h.ptr(), D, n, c, f, g, 2 * KVD, D)?;
                    } else {
                        self.gemv_dec_raw(d.qkvb.ptr(), 2 * KVD, d.h.ptr(), D, n, c, f, g, 2 * KVD, D)?;
                    }
                    s.launch(&d.f.qkv_store, (n as u32, DNKV as u32), 32, 0, (d.qkvb.ptr(), (2 * KVD) as u32, 0u32, DevPtr(0),
                        ly.k_norm.ptr(), 1e-5f32, d.cs.ptr(), ly.kc.ptr(), ly.vc.ptr(), KVD as u32, d.pos.ptr(), d.cbase.ptr(),
                        CPS as u32))?;
                }
            }
        }
        Ok(())
    }

    /// FNV-1a hash of slot `s`'s drafter context (every layer's K and V cells of the slot), for bit checks (musev-pbench).
    pub fn dfl_ctx_hash(&self, s: usize) -> Result<u64> {
        let d = self.dfl.as_ref().context("no DFlash2 drafter loaded")?;
        let n = CPS * KVD;
        let mut h = 0xcbf29ce484222325u64;
        let mut v = vec![0u16; n];
        self.s.sync()?;
        for ly in &d.layers {
            for b in [&ly.kc, &ly.vc] {
                fe_cuda::memcpy_dtoh(&mut v, b.at(s * n))?;
                for &x in &v {
                    h = (h ^ x as u64).wrapping_mul(0x100000001b3);
                }
            }
        }
        Ok(h)
    }

    /// DFlash2 drafts: for each (slot, anchor) - the token picked after the slot's last position - up to 15 greedy drafts.
    pub fn dflash_draft(&mut self, items: &[(usize, u32)]) -> Result<Vec<Vec<u32>>> {
        if let Ok(v) = std::env::var("MUSE_DF_K") {
            if let Ok(k) = v.parse::<usize>() {
                let ks = vec![k; items.len()];
                return self.dflash_draft_ks(items, &ks);
            }
        }
        let ks = vec![DRAFTS; items.len()];
        self.dflash_draft_ks(items, &ks)
    }

    /// DFlash2 drafts with a per-item count `ks` (1..=15): the full 16-row blocks run (non-causal block attention),
    /// but the final lm_head / selector score only the first `ks` hidden rows of each lane. Bit-exact prefix of
    /// `dflash_draft` for the same item.
    pub fn dflash_draft_ks(&mut self, items: &[(usize, u32)], ks: &[usize]) -> Result<Vec<Vec<u32>>> {
        ensure!(self.dfl.is_some(), "no DFlash2 drafter loaded");
        ensure!(!items.is_empty() && items.len() <= self.slots, "dflash: {} items", items.len());
        ensure!(ks.len() == items.len(), "dflash: {} k of {} items", ks.len(), items.len());
        ensure!(ks.iter().all(|&k| k >= 1 && k <= DRAFTS), "dflash: k {ks:?} out of 1..={DRAFTS}");
        let ni = items.len();
        let nb = ni * BLK;
        let sks: Vec<u32> = ks.iter().map(|&k| k as u32).collect();
        let mut hoff = Vec::with_capacity(ni + 1);
        let mut h0 = 0usize;
        for &k in ks {
            hoff.push(h0 as u32);
            h0 += k;
        }
        hoff.push(h0 as u32);
        let nd = h0;
        let mut ids = vec![MASK; nb];
        let mut pos = vec![0u32; nb];
        let mut cb = vec![0u64; nb];
        for (i, &(slot, a)) in items.iter().enumerate() {
            let p0 = self.lens[slot];
            ensure!(p0 + BLK <= self.ctx, "dflash: slot {slot} at {p0} of {}", self.ctx);
            ids[i * BLK] = a;
            for j in 0..BLK {
                pos[i * BLK + j] = (p0 + j) as u32;
                cb[i * BLK + j] = (slot * CPS * KVD) as u64;
            }
        }
        let anchors: Vec<u32> = items.iter().map(|i| i.1).collect();
        if self.dfl.as_ref().unwrap().split {
            self.lead(|| Ok(Call::Draft { items: items.to_vec(), ks: ks.to_vec() }))?;
        }
        let cs = self.cs_rows(&pos);
        let d = self.dfl.as_ref().unwrap();
        let tp = self.tp.as_ref().filter(|_| d.split);
        let ff = d.ff;
        let s = &self.s;
        let b = self.bufs();
        let mut out = vec![0u32; nd];
        let nbu = nb as u32;
        let probe = std::env::var_os("MUSE_DF_TIME").is_some() && tp.map_or(true, |t| t.rank == 0);
        let mut pt = std::time::Instant::now();
        let mut t_embed = 0f64;
        let mut t_layers = 0f64;
        let mut t_final = 0f64;
        let mut t_head = 0f64;
        let mut t_select = 0f64;
        let mut t_tail = 0f64;
        let ops = probe && std::env::var_os("MUSE_DF_OPS").is_some();
        let mut op_t = [0f64; 9];
        let mut ot = std::time::Instant::now();
        unsafe {
            macro_rules! tick { ($i:expr) => { if ops { s.sync()?; op_t[$i] += ot.elapsed().as_secs_f64() * 1000.0; ot = std::time::Instant::now(); } } }
            s.memcpy_htod(d.ids.ptr(), &ids)?;
            s.memcpy_htod(d.pos.ptr(), &pos)?;
            s.memcpy_htod(d.cbase.ptr(), &cb)?;
            s.memcpy_htod(d.cs.ptr(), &cs)?;
            s.memcpy_htod(d.anchors.ptr(), &anchors)?;
            let (ec, es, e2) = self.embed_parts();
            s.launch(&d.f.embed, nbu, 256, 0, (d.res.ptr(), d.ids.ptr(), ec, es, e2, 1e-5f32, d.embed_norm as u32))?;
            let conv = |x: DevPtr, side: usize, base: &DeviceBuffer<u16>, out: DevPtr, res: DevPtr| -> Result<()> {
                s.launch(&d.f.conv, (nbu, (D / 256) as u32), 256, 0, (out, x, d.proj.ptr(), PROJ as u32, (side * 2 * G) as u32,
                    base.at(side * 2 * D), res))?;
                Ok(())
            };
            // MUSE_DF_GEMVB=0: the scalar kernel (drafts may differ in near-ties; the target's picks do not)
            let gemvb = std::env::var("MUSE_DF_GEMVB").map_or(true, |v| v != "0");
            let bf = |y: DevPtr, ldy: usize, x: DevPtr, rows: usize, w: &DeviceBuffer<u16>, n: usize| -> Result<()> {
                if gemvb {
                    let mut r0 = 0;
                    while r0 < rows {
                        let m = (rows - r0).min(GB_ROWS);
                        s.launch(&d.f.gemvb, (n.div_ceil(128) as u32, GB_KS as u32), 256, (m * (32 * 8 + 4) * 4) as u32, (d.gbp.ptr(),
                            x.add::<f32>(r0 * D), D as u32, m as u32, D as u32, w.ptr(), n as u32, GB_KS as u32))?;
                        s.launch(&d.f.gred, ((m * n) as u32).div_ceil(256), 256, 0, (y.add::<f32>(r0 * ldy), ldy as u32, d.gbp.ptr(),
                            GB_KS as u32, m as u32, n as u32, d.ones.ptr(), 1.0f32))?;
                        r0 += m;
                    }
                    if std::env::var_os("MUSE_DF_CHECK").is_some() {
                        // debug: against the scalar kernel, the worst |difference| over the row's rms
                        let t = DeviceBuffer::<f32>::zeroed(rows * n)?;
                        s.launch(&d.f.gemv_bf16, ((n as u32).div_ceil(8), (rows as u32).div_ceil(16)), 256, 0, (t.ptr(), n as u32, x,
                            D as u32, rows as u32, D as u32, w.ptr(), n as u32))?;
                        let (mut want, mut got) = (vec![0f32; rows * n], vec![0f32; rows * n]);
                        s.memcpy_dtoh(&mut want, t.ptr())?;
                        for r in 0..rows {
                            s.memcpy_dtoh(&mut got[r * n..(r + 1) * n], y.add::<f32>(r * ldy))?;
                        }
                        s.sync()?;
                        let mut worst = 0f32;
                        for (a, b) in want.chunks(n).zip(got.chunks(n)) {
                            let rms = (a.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt().max(1e-20);
                            worst = a.iter().zip(b).fold(worst, |m, (p, q)| m.max(if q.is_finite() { (p - q).abs() / rms } else { f32::INFINITY }));
                        }
                        eprintln!("df check n {n} rows {rows}: worst difference {worst:.2e} of the row rms");
                    }
                    return Ok(());
                }
                s.launch(&d.f.gemv_bf16, ((n as u32).div_ceil(8), (rows as u32).div_ceil(16)), 256, 0, (y, ldy as u32, x,
                    D as u32, rows as u32, D as u32, w.ptr(), n as u32))?;
                Ok(())
            };
            if probe { s.sync()?; t_embed = pt.elapsed().as_secs_f64() * 1000.0; pt = std::time::Instant::now(); }
            for _li in 0..5 {
                let ly = &d.layers[_li];
                ot = std::time::Instant::now();
                s.launch(&d.f.rms, nbu, 256, 0, (d.h.ptr(), d.res.ptr(), DevPtr(0), ly.in_ln.ptr(), 1e-5f32))?;
                tick!(0);
                bf(d.proj.ptr(), PROJ, d.h.ptr(), nb, &ly.att_proj, PROJ)?;
                conv(d.h.ptr(), 0, &ly.att_base, d.x.ptr(), DevPtr(0))?;
                tick!(1);
                self.gemv_dec(d.qkvb.ptr(), QKV, d.x.ptr(), D, nb, &ly.qkv)?;
                tick!(2);
                s.launch(&d.f.qkv_store, (nbu, (DNQ + DNKV) as u32), 32, 0, (d.qkvb.ptr(), QKV as u32, DNQ as u32,
                    ly.q_norm.ptr(), ly.k_norm.ptr(), 1e-5f32, d.cs.ptr(), ly.kc.ptr(), ly.vc.ptr(), KVD as u32, d.pos.ptr(),
                    d.cbase.ptr(), CPS as u32))?;
                tick!(3);
                if nbu >= 48 {
                    s.launch(&d.f.attn2, (DNKV as u32, nbu / 2), 128, 0, (d.ao.ptr(), d.qkvb.ptr(), QKV as u32, ly.kc.ptr(), ly.vc.ptr(),
                        WIN as u32, 1.0f32 / (HD as f32).sqrt(), d.pos.ptr(), d.cbase.ptr(), CPS as u32))?;
                } else {
                    s.launch(&d.f.attn, (DNKV as u32, nbu), 128, 0, (d.ao.ptr(), d.qkvb.ptr(), QKV as u32, ly.kc.ptr(), ly.vc.ptr(),
                        WIN as u32, 1.0f32 / (HD as f32).sqrt(), d.pos.ptr(), d.cbase.ptr(), CPS as u32))?;
                }
                tick!(4);
                self.gemv_dec(d.y.ptr(), D, d.ao.ptr(), DNQ * HD, nb, &ly.o)?;
                conv(d.y.ptr(), 1, &ly.att_base, DevPtr(0), d.res.ptr())?;
                tick!(5);
                s.launch(&d.f.rms, nbu, 256, 0, (d.h.ptr(), d.res.ptr(), DevPtr(0), ly.post_ln.ptr(), 1e-5f32))?;
                tick!(0);
                bf(d.proj.ptr(), PROJ, d.h.ptr(), nb, &ly.mlp_proj, PROJ)?;
                conv(d.h.ptr(), 0, &ly.mlp_base, d.x.ptr(), DevPtr(0))?;
                tick!(1);
                self.gemv_dec(d.gub.ptr(), 2 * ff, d.x.ptr(), D, nb, &ly.gu)?;
                s.launch(&d.f.swiglu, ((ff as u32).div_ceil(256), nbu), 256, 0, (d.act.ptr(), d.gub.ptr(), ff as u32))?;
                self.gemv_dec(d.y.ptr(), D, d.act.ptr(), ff, nb, &ly.down)?;
                tick!(7);
                if let Some(t) = tp {
                    t.sum_any(s, d.y.ptr(), nb * D)?;
                }
                conv(d.y.ptr(), 1, &ly.mlp_base, DevPtr(0), d.res.ptr())?;
                tick!(8);
                if probe { s.sync()?; t_layers += pt.elapsed().as_secs_f64() * 1000.0; pt = std::time::Instant::now(); }
            }
            s.launch(&d.f.rms, nbu, 256, 0, (d.h.ptr(), d.res.ptr(), DevPtr(0), d.norm.ptr(), 1e-5f32))?;
            if probe { s.sync()?; t_final = pt.elapsed().as_secs_f64() * 1000.0; pt = std::time::Instant::now(); }
            s.memcpy_htod(d.sks.ptr(), &sks)?;
            s.memcpy_htod(d.soff.ptr(), &hoff[..ni])?;
            for i in 0..ni {
                s.memcpy_dtod(d.hrows.at(hoff[i] as usize * D), d.h.at((i * BLK + 1) * D), ks[i] * D * 4)?;
            }
            // unary logits over the target's lm_head (no output multiplier / soft cap: dflash_config has none)
            if let Some(t) = tp {
                // each rank scores its lm_head rows and takes their top 16; the two lists are exchanged and merged
                let (h, vh) = (self.head(), t.vh);
                let mut r0 = 0;
                while r0 < nd {
                    let m = (nd - r0).min(LOGIT_MAX);
                    self.gemv_dec_raw(t.lg_ptr(), vh, d.hrows.at(r0 * D), D, m, h.codes.ptr(), h.sf.ptr(), h.ws.ptr(), vh, D)?;
                    s.launch(&d.f.top16, m as u32, 256, 0, (d.vals.at(r0 * TOPK), d.cand.at(r0 * TOPK), t.lg_ptr(), vh as u32, vh as u32))?;
                    r0 += m;
                }
                let base: usize = t.vhs[..t.rank].iter().sum();
                s.launch(&d.f.toppk, (nd as u32).div_ceil(4), 256, 0, (d.pk.ptr(), d.vals.ptr(), d.cand.ptr(), nd as u32, base as u32, t.rank as u32))?;
                t.sum_any(s, d.pk.ptr(), nd * 64)?;
                s.launch(&d.f.topmg, (nd as u32).div_ceil(256), 256, 0, (d.vals.ptr(), d.cand.ptr(), d.pk.ptr(), nd as u32, VOCAB as u32))?;
                if probe { s.sync()?; t_head = pt.elapsed().as_secs_f64() * 1000.0; pt = std::time::Instant::now(); }
                if t.rank == 0 && nd <= LOGIT_MAX && std::env::var_os("MUSE_DF_CHECK").is_some() {
                    // debug: rank 0's whole lm_head on the same rows, bit for bit
                    let (tv, tc) = (DeviceBuffer::<f32>::zeroed(nd * TOPK)?, DeviceBuffer::<u32>::zeroed(nd * TOPK)?);
                    self.gemv_dec(b.0, VOCAB, d.hrows.ptr(), D, nd, h)?;
                    s.launch(&d.f.top16, nd as u32, 256, 0, (tv.ptr(), tc.ptr(), b.0, VOCAB as u32, VOCAB as u32))?;
                    let (mut v0, mut v1, mut c0, mut c1) = (vec![0f32; nd * TOPK], vec![0f32; nd * TOPK], vec![0u32; nd * TOPK], vec![0u32; nd * TOPK]);
                    s.memcpy_dtoh(&mut v0, tv.ptr())?;
                    s.memcpy_dtoh(&mut v1, d.vals.ptr())?;
                    s.memcpy_dtoh(&mut c0, tc.ptr())?;
                    s.memcpy_dtoh(&mut c1, d.cand.ptr())?;
                    s.sync()?;
                    let bad = (0..nd * TOPK).filter(|&i| v0[i].to_bits() != v1[i].to_bits() || c0[i] != c1[i]).count();
                    let hi = c0.iter().filter(|&&c| c as usize >= vh).count();
                    eprintln!("df top16 check rows {nd}: {bad} of {} differ ({hi} from rank 1)", nd * TOPK);
                }
            } else {
                self.gemv_dec(b.0, VOCAB, d.hrows.ptr(), D, nd, self.head())?;
                s.launch(&d.f.top16, nd as u32, 256, 0, (d.vals.ptr(), d.cand.ptr(), b.0, VOCAB as u32, VOCAB as u32))?;
                if probe { s.sync()?; t_head = pt.elapsed().as_secs_f64() * 1000.0; pt = std::time::Instant::now(); }
            }
            bf(d.g.ptr(), RANK, d.hrows.ptr(), nd, &d.hproj, RANK)?;
            s.launch(&d.f.select, ni as u32, 512, 0, (d.out.ptr(), d.cand.ptr(), d.vals.ptr(), d.g.ptr(), d.pred.ptr(),
                d.succ.ptr(), d.anchors.ptr(), d.sks.ptr(), d.soff.ptr()))?;
            if probe { s.sync()?; t_select = pt.elapsed().as_secs_f64() * 1000.0; pt = std::time::Instant::now(); }
            s.memcpy_dtoh(&mut out, d.out.ptr())?;
        }
        s.sync()?;
        if probe { t_tail = pt.elapsed().as_secs_f64() * 1000.0; }
        if probe {
            eprintln!("df time: ni={ni} nd={nd} embed={t_embed:.2} layers={t_layers:.2} final={t_final:.2} head={t_head:.2} select={t_select:.2} tail={t_tail:.2} sum={:.2} ms", t_embed+t_layers+t_final+t_head+t_select+t_tail);
            if ops { eprintln!("df ops: rms {:.2} projconv {:.2} qkv {:.2} store {:.2} attn {:.2} oconv {:.2} gu_down {:.2} sumconv {:.2} ms", op_t[0], op_t[1], op_t[2], op_t[3], op_t[4], op_t[5], op_t[7], op_t[8]); }
        }
        if let Some(t) = tp {
            t.comm.check()?;
        }
        d.n_drafts.set(d.n_drafts.get() + ni);
        Ok((0..ni).map(|i| out[hoff[i] as usize..hoff[i + 1] as usize].to_vec()).collect())
    }

    /// Debug: the drafter's final hidden rows and top-16 of the last draft (host copies).
    pub fn dflash_debug(&self, ni: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>)> {
        let d = self.dfl.as_ref().context("no drafter")?;
        let mut h = vec![0f32; ni * BLK * D];
        let mut v = vec![0f32; ni * DRAFTS * TOPK];
        let mut c = vec![0u32; ni * DRAFTS * TOPK];
        unsafe {
            self.s.memcpy_dtoh(&mut h, d.h.ptr())?;
            self.s.memcpy_dtoh(&mut v, d.vals.ptr())?;
            self.s.memcpy_dtoh(&mut c, d.cand.ptr())?;
        }
        self.s.sync()?;
        Ok((h, v, c))
    }
}
