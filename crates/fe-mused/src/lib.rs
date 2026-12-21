//! fe-mused: the Muse Glimmer 1.5 DFlash-2 drafter (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) on Ferrite.
//! 5 Qwen3-style layers (hidden 6656, GQA 32 / 8, head 128) over a 16-row block [anchor, mask x 15], non-causal
//! inside the block, sliding window 2048 over the context; two-tap grouped dynamic convolutions around attention and
//! MLP; context K / V from the target's taps (fc over the 5 concatenated taps, hidden_norm, per-layer k / v + k_norm +
//! RoPE); the target's NVFP4 embedding (raw, no embed norm) and lm_head (raw logits); top 16 + a rank-256 candidate
//! selector walk -> 15 greedy drafts. W4A16 NVFP4 linears (fe-q4f q4f_gemv_f4_x1), bf16 conv / selector projections
//! (q4f_gemv_tc32), f32 activations, bf16 draft K / V rings. See README.md.
use anyhow::{ensure, Context as _, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};
use fe_fp4::Checkpoint;
use std::cell::{Cell, RefCell};
use std::path::Path;

const K_MUSED_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_mused.cubin"));

pub const H: usize = 6656;
pub const NQ: usize = 32;
pub const NKV: usize = 8;
pub const HD: usize = 128;
pub const KVD: usize = NKV * HD;
pub const FF: usize = 19968;
pub const NL: usize = 5;
pub const CONV: usize = 1664; // kernel projection: [side][tap][416 groups]
pub const RANK: usize = 256;
pub const TOPK: usize = 16;
pub const VOCAB: usize = 202048;
/// Target layers whose INPUT (the residual stream before the layer) is tapped, concatenated in this order.
pub const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
/// bf16 values in one feature row (the 5 taps).
pub const FEAT: usize = NL * H;
pub const BLOCK: usize = 16;
pub const DRAFT: usize = BLOCK - 1;
pub const WINDOW: usize = 2048;
pub const MASK_ID: u32 = 201818;
pub const MAX_SLOTS: usize = 4;
pub const ROPE_THETA: f64 = 500000.0;
/// Draft K / V ring per slot and layer: positions P - 2047 .. P + 15 must be live.
pub const RING: usize = WINDOW + 64;
const EPS: f32 = 1e-5;
const QKV: usize = (NQ + 2 * NKV) * HD; // 6144
const CTXKV: usize = NL * 2 * KVD; // 10240
const CH: usize = 128; // prompt absorb rows a chunk
const MAXR: usize = MAX_SLOTS * BLOCK; // 64
const TOPK_PARTS: usize = 32;
const GM: usize = 64; // rows a mused_gemv4 pass
const GPART: usize = 8 * GM * CTXKV; // split-K partials (f32)

/// The target's NVFP4 tensors, checkpoint layout: codes [n][k/2] u8 (low nibble first), block scales [n][k/16] e4m3.
#[derive(Clone, Copy, Debug)]
pub struct TargetHead {
    pub emb_codes: DevPtr,
    pub emb_sf: DevPtr,
    /// embed_tokens.weight_scale_2
    pub emb_s2: f32,
    pub head_codes: DevPtr,
    pub head_sf: DevPtr,
    /// f32 [VOCAB]: lm_head weight_scale_2 per column
    pub head_ws: DevPtr,
}

/// The target's embedding and lm_head loaded by fe-mused itself (checks, or a target that does not hold them).
pub struct OwnedHead {
    _b: Vec<DeviceBuffer<u8>>,
    _ws: DeviceBuffer<f32>,
    pub head: TargetHead,
}

impl OwnedHead {
    pub fn load(target_dir: &Path) -> Result<OwnedHead> {
        let ck = Checkpoint::open(target_dir)?;
        let e = "model.language_model.embed_tokens";
        let ec = DeviceBuffer::from_slice(&ck.read(&format!("{e}.weight"))?)?;
        let es = DeviceBuffer::from_slice(&ck.read(&format!("{e}.weight_scale"))?)?;
        let es2 = ck.scalar(&format!("{e}.weight_scale_2"))?;
        let hc = DeviceBuffer::from_slice(&ck.read("lm_head.weight")?)?;
        let hs = DeviceBuffer::from_slice(&ck.read("lm_head.weight_scale")?)?;
        ensure!(hc.len() == VOCAB * H / 2 && hs.len() == VOCAB * H / 16, "lm_head shape");
        let ws = DeviceBuffer::from_slice(&vec![ck.scalar("lm_head.weight_scale_2")?; VOCAB])?;
        let head = TargetHead { emb_codes: ec.ptr(), emb_sf: es.ptr(), emb_s2: es2, head_codes: hc.ptr(), head_sf: hs.ptr(),
            head_ws: ws.ptr() };
        Ok(OwnedHead { _b: vec![ec, es, hc, hs], _ws: ws, head })
    }
}

/// One slot's decode step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Req {
    pub slot: u32,
    /// first of this slot's n_acc rows in the feats buffer given to `step`
    pub row0: u32,
    /// 0..=16 feature rows to absorb first, at positions pos0 .. pos0 + n_acc
    pub n_acc: u32,
    /// the slot's context length before this step
    pub pos0: u32,
    /// the last token (not yet through the target), drafted from at position pos0 + n_acc
    pub anchor: u32,
}

/// NVFP4 weight for q4f_gemv_f4: codes [n][k/2], block scales [n][k/16], per-column global scale [n].
struct Nv {
    n: usize,
    k: usize,
    codes: DeviceBuffer<u8>,
    sf: DeviceBuffer<u8>,
    ws: DeviceBuffer<f32>,
}

impl Nv {
    fn load(ck: &Checkpoint, parts: &[&str]) -> Result<Nv> {
        let (mut codes, mut sf, mut ws) = (vec![], vec![], vec![]);
        let mut k0 = 0;
        for p in parts {
            let t = ck.get(&format!("{p}.weight"))?;
            ensure!(t.dtype == "U8" && t.shape.len() == 2, "{p}: {} {:?}", t.dtype, t.shape);
            let (n, k) = (t.shape[0], t.shape[1] * 2);
            ensure!(k0 == 0 || k0 == k, "{p}: k {k} != {k0}");
            k0 = k;
            codes.extend(ck.read(&format!("{p}.weight"))?);
            let s = ck.read(&format!("{p}.weight_scale"))?;
            ensure!(s.len() == n * k / 16, "{p}: scales {}", s.len());
            sf.extend(s);
            ws.extend(std::iter::repeat_n(ck.scalar(&format!("{p}.weight_scale_2"))?, n));
        }
        let n = ws.len();
        Ok(Nv { n, k: k0, codes: DeviceBuffer::from_slice(&codes)?, sf: DeviceBuffer::from_slice(&sf)?, ws: DeviceBuffer::from_slice(&ws)? })
    }
    fn bytes(&self) -> usize {
        self.codes.bytes() + self.sf.bytes() + self.ws.bytes()
    }
}

/// bf16 weight [n][k] for q4f_gemv_tc32.
struct Bf {
    n: usize,
    k: usize,
    w: DeviceBuffer<u16>,
}

fn bf16s(ck: &Checkpoint, name: &str, numel: usize) -> Result<Vec<u16>> {
    let t = ck.get(name)?;
    ensure!(t.dtype == "BF16" && t.bytes == numel * 2, "{name}: {} {:?}", t.dtype, t.shape);
    Ok(ck.read(name)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

fn f32s_of_bf16(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
}

impl Bf {
    fn load(ck: &Checkpoint, name: &str, n: usize, k: usize) -> Result<Bf> {
        Ok(Bf { n, k, w: DeviceBuffer::from_slice(&bf16s(ck, name, n * k)?)? })
    }
}

struct Layer {
    qkv: Nv,
    o: Nv,
    gu: Nv,
    down: Nv,
    akp: Bf,
    mkp: Bf,
    abase: DeviceBuffer<u16>,
    mbase: DeviceBuffer<u16>,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
    inln: DeviceBuffer<f32>,
    paln: DeviceBuffer<f32>,
    kc: DeviceBuffer<u16>,
    vc: DeviceBuffer<u16>,
}

struct Kern {
    embed: Function,
    rms: Function,
    conv: Function,
    qkv_store: Function,
    ctx_store: Function,
    attn: Function,
    swiglu: Function,
    gather: Function,
    select: Function,
    g4: Function,
    g4r: Function,
}

/// Device scratch for `rows` rows of a pass.
struct Bufs {
    rt: DeviceBuffer<u32>,
    cs: DeviceBuffer<f32>,
    src: DeviceBuffer<u32>,
    xa: DeviceBuffer<f32>,
    hc: DeviceBuffer<f32>,
    hcn: DeviceBuffer<f32>,
    kv: DeviceBuffer<f32>,
}

impl Bufs {
    fn new(rows: usize) -> Result<Bufs> {
        Ok(Bufs {
            rt: DeviceBuffer::zeroed(rows * 4)?,
            cs: DeviceBuffer::zeroed(rows * HD)?,
            src: DeviceBuffer::zeroed(rows)?,
            xa: DeviceBuffer::zeroed(rows * FEAT)?,
            hc: DeviceBuffer::zeroed(rows * H)?,
            hcn: DeviceBuffer::zeroed(rows * H)?,
            kv: DeviceBuffer::zeroed(rows * CTXKV)?,
        })
    }
    fn bytes(&self) -> usize {
        self.rt.bytes() + self.cs.bytes() + self.src.bytes() + self.xa.bytes() + self.hc.bytes() + self.hcn.bytes() + self.kv.bytes()
    }
}

pub struct Drafter {
    /// split-K partials of mused_gemv4
    gpart: DeviceBuffer<f32>,
    gctas: usize,
    /// MUSED_OWN_GEMV=1: NVFP4 linears on mused_gemv4 (experimental; slower than q4f_gemv_f4 today)
    own_g4: bool,
    q: fe_q4f::Q4f,
    k: Kern,
    _m: Module,
    slots: usize,
    head: TargetHead,
    fc: Nv,
    ctxkv: Nv,
    kn_all: DeviceBuffer<f32>,
    hnorm: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    hproj: Bf,
    cb_pred: DeviceBuffer<u16>,
    cb_succ: DeviceBuffer<u16>,
    layers: Vec<Layer>,
    kcs: DeviceBuffer<u64>,
    vcs: DeviceBuffer<u64>,
    inv_freq: [f32; HD / 2],
    // the decode step (MAXR rows)
    ab: Bufs,
    rt_b: DeviceBuffer<u32>,
    cs_b: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    anchors: DeviceBuffer<u32>,
    res: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    proj: DeviceBuffer<f32>,
    qkvb: DeviceBuffer<f32>,
    ao: DeviceBuffer<f32>,
    gub: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    vals: DeviceBuffer<f32>,
    cand: DeviceBuffer<u32>,
    tkv: DeviceBuffer<f32>,
    tki: DeviceBuffer<u32>,
    g: DeviceBuffer<f32>,
    out: DeviceBuffer<u32>,
    // the prompt absorb (CH rows)
    pb: Bufs,
    nreq: Cell<usize>,
    /// checks only: when set, eager `step` syncs and copies the residual after the embedding and after every layer, then
    /// the final normed hidden, each f32 [rows][H]
    pub debug: RefCell<Option<Vec<Vec<f32>>>>,
    weight_bytes: usize,
    bytes: usize,
}

fn f32buf(v: &[f32]) -> Result<DeviceBuffer<f32>> {
    Ok(DeviceBuffer::from_slice(v)?)
}

impl Drafter {
    /// Load the drafter from `dir` for `slots` (1..=4) sequences, on the current context.
    pub fn load(dir: &Path, head: TargetHead, slots: usize) -> Result<Drafter> {
        ensure!((1..=MAX_SLOTS).contains(&slots), "fe-mused: slots {slots} (1..=4)");
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("drafter config.json")?)?;
        let dc = &cfg["dflash_config"];
        let tl: Vec<usize> = dc["target_layer_ids"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
            .unwrap_or_default();
        ensure!(tl == TAP_LAYERS, "fe-mused: target_layer_ids {tl:?}, built for {TAP_LAYERS:?}");
        ensure!(dc["block_size"].as_u64() == Some(BLOCK as u64) && dc["mask_token_id"].as_u64() == Some(MASK_ID as u64)
            && cfg["hidden_size"].as_u64() == Some(H as u64) && cfg["num_hidden_layers"].as_u64() == Some(NL as u64)
            && cfg["sliding_window"].as_u64() == Some(WINDOW as u64), "fe-mused: unexpected drafter config");
        let ck = Checkpoint::open(dir)?;
        let m = Module::load(K_MUSED_CUBIN)?;
        let f = |n: &str| m.function(n);
        let k = Kern { embed: f("mused_embed")?, rms: f("mused_rms")?, conv: f("mused_conv")?, qkv_store: f("mused_qkv_store")?,
            ctx_store: f("mused_ctx_store")?, attn: f("mused_attn")?, swiglu: f("mused_swiglu")?, gather: f("mused_gather")?,
            select: f("mused_select")?, g4: f("mused_gemv4")?, g4r: f("mused_gemv4_red")? };
        let q = fe_q4f::Q4f::load()?;
        q.head_x1.set(true); // NVFP4 W4A16: inputs rounded once to bf16
        let fc = Nv::load(&ck, &["fc"])?;
        ensure!(fc.n == H && fc.k == FEAT, "fc {}x{}", fc.n, fc.k);
        let mut kvparts = vec![];
        for l in 0..NL {
            kvparts.push(format!("layers.{l}.self_attn.k_proj"));
            kvparts.push(format!("layers.{l}.self_attn.v_proj"));
        }
        let ctxkv = Nv::load(&ck, &kvparts.iter().map(|s| s.as_str()).collect::<Vec<_>>())?;
        ensure!(ctxkv.n == CTXKV && ctxkv.k == H, "ctx kv {}x{}", ctxkv.n, ctxkv.k);
        let mut layers = Vec::with_capacity(NL);
        let mut kn_all = vec![];
        let mut wb = fc.bytes() + ctxkv.bytes();
        let mut kvb = 0;
        for l in 0..NL {
            let p = format!("layers.{l}.");
            let a = format!("{p}self_attn.");
            let qkv = Nv::load(&ck, &[&format!("{a}q_proj"), &format!("{a}k_proj"), &format!("{a}v_proj")])?;
            let o = Nv::load(&ck, &[&format!("{a}o_proj")])?;
            let gu = Nv::load(&ck, &[&format!("{p}mlp.gate_proj"), &format!("{p}mlp.up_proj")])?;
            let down = Nv::load(&ck, &[&format!("{p}mlp.down_proj")])?;
            ensure!(qkv.n == QKV && o.n == H && o.k == NQ * HD && gu.n == 2 * FF && down.k == FF, "layer {l} shapes");
            let akp = Bf::load(&ck, &format!("{p}attention_conv.kernel_projection.weight"), CONV, H)?;
            let mkp = Bf::load(&ck, &format!("{p}mlp_conv.kernel_projection.weight"), CONV, H)?;
            let abase = DeviceBuffer::from_slice(&bf16s(&ck, &format!("{p}attention_conv.base_kernel"), 4 * H)?)?;
            let mbase = DeviceBuffer::from_slice(&bf16s(&ck, &format!("{p}mlp_conv.base_kernel"), 4 * H)?)?;
            let nw = |n: &str, len: usize| -> Result<Vec<f32>> { Ok(f32s_of_bf16(&bf16s(&ck, &format!("{p}{n}.weight"), len)?)) };
            let knv = nw("self_attn.k_norm", HD)?;
            kn_all.extend_from_slice(&knv);
            let kc = DeviceBuffer::<u16>::zeroed(slots * RING * KVD)?;
            let vc = DeviceBuffer::<u16>::zeroed(slots * RING * KVD)?;
            kvb += kc.bytes() + vc.bytes();
            wb += qkv.bytes() + o.bytes() + gu.bytes() + down.bytes() + akp.w.bytes() + mkp.w.bytes() + abase.bytes() + mbase.bytes();
            layers.push(Layer { qkv, o, gu, down, akp, mkp, abase, mbase, qn: f32buf(&nw("self_attn.q_norm", HD)?)?, kn: f32buf(&knv)?,
                inln: f32buf(&nw("input_layernorm", H)?)?, paln: f32buf(&nw("post_attention_layernorm", H)?)?, kc, vc });
        }
        let hnorm = f32buf(&f32s_of_bf16(&bf16s(&ck, "hidden_norm.weight", H)?))?;
        let norm = f32buf(&f32s_of_bf16(&bf16s(&ck, "norm.weight", H)?))?;
        let hproj = Bf::load(&ck, "candidate_selector.hidden_projection.weight", RANK, H)?;
        let cb_pred = DeviceBuffer::from_slice(&bf16s(&ck, "candidate_selector.predecessor_codebook", VOCAB * RANK)?)?;
        let cb_succ = DeviceBuffer::from_slice(&bf16s(&ck, "candidate_selector.successor_codebook", VOCAB * RANK)?)?;
        wb += hproj.w.bytes() + cb_pred.bytes() + cb_succ.bytes();
        let kcs = DeviceBuffer::from_slice(&layers.iter().map(|l| l.kc.ptr().0).collect::<Vec<u64>>())?;
        let vcs = DeviceBuffer::from_slice(&layers.iter().map(|l| l.vc.ptr().0).collect::<Vec<u64>>())?;
        let mut inv_freq = [0f32; HD / 2];
        for (i, x) in inv_freq.iter_mut().enumerate() {
            *x = (1.0 / ROPE_THETA.powf((2 * i) as f64 / HD as f64)) as f32;
        }
        let r = MAXR;
        let ab = Bufs::new(r)?;
        let pb = Bufs::new(CH)?;
        let d = Drafter {
            q, k, _m: m, slots, head, fc, ctxkv, kn_all: f32buf(&kn_all)?, hnorm, norm, hproj, cb_pred, cb_succ, layers, kcs, vcs,
            inv_freq, ab,
            rt_b: DeviceBuffer::zeroed(r * 4)?, cs_b: DeviceBuffer::zeroed(r * HD)?, ids: DeviceBuffer::zeroed(r)?,
            anchors: DeviceBuffer::zeroed(MAX_SLOTS)?, res: DeviceBuffer::zeroed(r * H)?, h: DeviceBuffer::zeroed(r * H)?,
            x: DeviceBuffer::zeroed(r * H)?, proj: DeviceBuffer::zeroed(r * CONV)?, qkvb: DeviceBuffer::zeroed(r * QKV)?,
            ao: DeviceBuffer::zeroed(r * NQ * HD)?, gub: DeviceBuffer::zeroed(r * 2 * FF)?, act: DeviceBuffer::zeroed(r * FF)?,
            logits: DeviceBuffer::zeroed(r * VOCAB)?, vals: DeviceBuffer::zeroed(r * TOPK)?, cand: DeviceBuffer::zeroed(r * TOPK)?,
            tkv: DeviceBuffer::zeroed(r * TOPK_PARTS * TOPK)?, tki: DeviceBuffer::zeroed(r * TOPK_PARTS * TOPK)?,
            g: DeviceBuffer::zeroed(r * RANK)?, out: DeviceBuffer::zeroed(MAX_SLOTS * DRAFT)?, pb,
            nreq: Cell::new(0), gpart: DeviceBuffer::zeroed(GPART)?, gctas: 4 * fe_cuda::current_sm_count().max(1) as usize, own_g4: std::env::var_os("MUSED_OWN_GEMV").is_some(), debug: RefCell::new(None), weight_bytes: wb, bytes: 0,
        };
        let scratch = d.ab.bytes() + d.pb.bytes() + (d.res.bytes() * 3) + d.proj.bytes() + d.qkvb.bytes() + d.ao.bytes() + d.gub.bytes()
            + d.act.bytes() + d.logits.bytes() + d.g.bytes() + d.tkv.bytes() * 2;
        Ok(Drafter { bytes: wb + kvb + scratch, ..d })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Everything fe-mused allocated (weights, draft K / V rings, scratch); the target's head is not counted.
    pub fn vram_bytes(&self) -> usize {
        self.bytes
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// cos[64] | sin[64] (f32) of each position: angle = pos * inv_freq in f64.
    fn rope_rows(&self, pos: impl Iterator<Item = u32>) -> Vec<f32> {
        let mut v = vec![];
        for p in pos {
            let mut row = [0f32; HD];
            for (i, &f) in self.inv_freq.iter().enumerate() {
                let a = p as f64 * f as f64;
                row[i] = a.cos() as f32;
                row[64 + i] = a.sin() as f32;
            }
            v.extend_from_slice(&row);
        }
        v
    }

    unsafe fn gemv4(&self, s: &Stream, y: DevPtr, x: DevPtr, rows: usize, w: &Nv) -> Result<()> {
        if self.own_g4 {
            unsafe { self.gemv4_raw(s, y, w.n, x, w.k, rows, w.codes.ptr(), w.sf.ptr(), w.ws.ptr(), w.n, w.k) }
        } else {
            unsafe { self.q.head_gemv_f4(s, y, w.n, x, w.k, rows, w.k, w.codes.ptr(), w.sf.ptr(), w.ws.ptr(), w.n, 1.0) }
        }
    }

    /// NVFP4 W4A16 y[rows][ldy] = x[rows][ldx] . W^T * ws (mused_gemv4: 64 rows a weight pass, K split to fill the card;
    /// the same bits for a row whatever the other rows are).
    unsafe fn gemv4_raw(&self, s: &Stream, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, codes: DevPtr, sf: DevPtr,
        ws: DevPtr, n: usize, k: usize) -> Result<()> {
        ensure!(k % 64 == 0 && ldx % 4 == 0, "gemv4: k {k} ldx {ldx}");
        let ctas = n.div_ceil(128);
        let kst = k / 64;
        let mut ks = self.gctas.div_ceil(ctas).clamp(1, 8);
        while ks > 1 && (kst / ks < 8 || ks * GM * n > GPART) {
            ks -= 1;
        }
        let mut r0 = 0;
        while r0 < rows {
            let m = (rows - r0).min(GM);
            unsafe {
                s.launch(&self.k.g4, (ctas as u32, ks as u32), 256, 0, (y.add::<f32>(r0 * ldy), ldy as u32, self.gpart.ptr(),
                    x.add::<f32>(r0 * ldx), ldx as u32, m as u32, k as u32, codes, sf, ws, n as u32, ks as u32))?;
                if ks > 1 {
                    s.launch(&self.k.g4r, ((m * n) as u32).div_ceil(256), 256, 0, (y.add::<f32>(r0 * ldy), ldy as u32,
                        self.gpart.ptr(), ks as u32, m as u32, n as u32, ws))?;
                }
            }
            r0 += m;
        }
        Ok(())
    }

    /// bf16 weights, f32 inputs: q4f's split-K tensor-core GEMV (3-way bf16 split of x) for n >= 1024, else its
    /// CUDA-core GEMV.
    unsafe fn gemvb(&self, s: &Stream, y: DevPtr, x: DevPtr, rows: usize, w: &Bf) -> Result<()> {
        let ks = fe_q4f::ks_for(w.n, w.k);
        unsafe { self.q.gemv(s, y, w.n, x, w.k, rows, w.k, &[(w.w.ptr(), w.n)], ks, 1.0, fe_q4f::Epi::Set) }
    }

    /// Context rows through fc, hidden_norm and every layer's k / v into the rings (rows of b: rt / cs / src uploaded).
    unsafe fn absorb_launch(&self, s: &Stream, b: &Bufs, feats: DevPtr, ld: usize, rows: usize) -> Result<()> {
        let r = rows as u32;
        unsafe {
            s.launch(&self.k.gather, (r, FEAT.div_ceil(256) as u32), 256, 0, (b.xa.ptr(), feats, ld as u32, b.src.ptr(), b.rt.ptr()))?;
            self.gemv4(s, b.hc.ptr(), b.xa.ptr(), rows, &self.fc)?;
            s.launch(&self.k.rms, r, 256, 0, (b.hcn.ptr(), b.hc.ptr(), self.hnorm.ptr(), EPS, H as u32))?;
            self.gemv4(s, b.kv.ptr(), b.hcn.ptr(), rows, &self.ctxkv)?;
            s.launch(&self.k.ctx_store, (r, (NL * NKV) as u32), 32, 0, (b.kv.ptr(), self.kn_all.ptr(), EPS, b.cs.ptr(), self.kcs.ptr(),
                self.vcs.ptr(), b.rt.ptr(), RING as u32))?;
        }
        Ok(())
    }

    /// Eager: context rows feats[0..rows] (bf16, row stride ld >= FEAT) of `slot` at positions pos0 .. pos0 + rows. A
    /// prompt needs only its last 2047 positions; earlier rows cost time and change nothing. Returns when queued.
    pub fn absorb(&self, s: &Stream, slot: usize, feats: DevPtr, ld: usize, rows: usize, pos0: usize) -> Result<()> {
        ensure!(slot < self.slots && ld >= FEAT && ld % 4 == 0, "absorb: slot {slot} ld {ld}");
        let mut i = 0;
        while i < rows {
            let n = CH.min(rows - i);
            let mut rt = Vec::with_capacity(n * 4);
            for j in 0..n {
                rt.extend_from_slice(&[slot as u32, (pos0 + i + j) as u32, 1, 0]);
            }
            let src: Vec<u32> = (0..n as u32).collect();
            let cs = self.rope_rows((0..n).map(|j| (pos0 + i + j) as u32));
            unsafe {
                s.memcpy_htod(self.pb.rt.ptr(), &rt)?;
                s.memcpy_htod(self.pb.src.ptr(), &src)?;
                s.memcpy_htod(self.pb.cs.ptr(), &cs)?;
                self.absorb_launch(s, &self.pb, feats.add::<u16>(i * ld), ld, n)?;
            }
            s.sync()?;
            i += n;
        }
        Ok(())
    }

    /// Write the decode step's table (outside graph capture, on the stream that replays). Distinct slots.
    pub fn plan(&self, s: &Stream, reqs: &[Req]) -> Result<()> {
        ensure!(!reqs.is_empty() && reqs.len() <= self.slots, "plan: {} requests ({} slots)", reqs.len(), self.slots);
        let mut seen = [false; MAX_SLOTS];
        let (mut rta, mut src, mut posa) = (vec![], vec![], vec![]);
        let (mut rtb, mut posb, mut ids, mut anc) = (vec![], vec![], vec![], vec![]);
        for q in reqs {
            ensure!((q.slot as usize) < self.slots && !seen[q.slot as usize], "plan: slot {}", q.slot);
            seen[q.slot as usize] = true;
            ensure!(q.n_acc as usize <= BLOCK && (q.anchor as usize) < VOCAB, "plan: n_acc {} anchor {}", q.n_acc, q.anchor);
            let p = q.pos0 + q.n_acc;
            for i in 0..BLOCK as u32 {
                let valid = (i < q.n_acc) as u32;
                rta.extend_from_slice(&[q.slot, q.pos0 + i, valid, 0]);
                src.push(if valid != 0 { q.row0 + i } else { 0 });
                posa.push(q.pos0 + i);
                rtb.extend_from_slice(&[q.slot, p + i, 1, p]);
                posb.push(p + i);
                ids.push(if i == 0 { q.anchor } else { MASK_ID });
            }
            anc.push(q.anchor);
        }
        let csa = self.rope_rows(posa.into_iter());
        let csb = self.rope_rows(posb.into_iter());
        unsafe {
            s.memcpy_htod(self.ab.rt.ptr(), &rta)?;
            s.memcpy_htod(self.ab.src.ptr(), &src)?;
            s.memcpy_htod(self.ab.cs.ptr(), &csa)?;
            s.memcpy_htod(self.rt_b.ptr(), &rtb)?;
            s.memcpy_htod(self.cs_b.ptr(), &csb)?;
            s.memcpy_htod(self.ids.ptr(), &ids)?;
            s.memcpy_htod(self.anchors.ptr(), &anc)?;
        }
        self.nreq.set(reqs.len());
        Ok(())
    }

    /// The decode step for the planned requests: absorb each request's accepted rows (feats rows row0.., bf16, stride
    /// ld), then draft its block. Launches only (graph-capturable; one graph per request count).
    pub fn step(&self, s: &Stream, feats: DevPtr, ld: usize) -> Result<()> {
        let ni = self.nreq.get();
        ensure!(ni >= 1 && ld >= FEAT && ld % 4 == 0, "step: plan first ({ni} requests), ld {ld}");
        let nb = ni * BLOCK;
        let nbu = nb as u32;
        unsafe {
            self.absorb_launch(s, &self.ab, feats, ld, nb)?;
            s.launch(&self.k.embed, nbu, 256, 0, (self.res.ptr(), self.ids.ptr(), self.head.emb_codes, self.head.emb_sf, self.head.emb_s2))?;
            let conv = |x: DevPtr, side: u32, base: DevPtr, out: DevPtr, res: DevPtr| -> Result<()> {
                s.launch(&self.k.conv, (nbu, (H / 256) as u32), 256, 0, (out, x, self.proj.ptr(), side, base, res))?;
                Ok(())
            };
            let capw = |p: DevPtr, w: usize| -> Result<()> {
                if let Some(v) = self.debug.borrow_mut().as_mut() {
                    s.sync()?;
                    let mut h = vec![0f32; nb * w];
                    fe_cuda::memcpy_dtoh(&mut h, p)?;
                    v.push(h);
                }
                Ok(())
            };
            let cap = |p: DevPtr| capw(p, H);
            cap(self.res.ptr())?;
            for (li, l) in self.layers.iter().enumerate() {
                let c0 = |p: DevPtr, w: usize| if li == 0 { capw(p, w) } else { Ok(()) };
                s.launch(&self.k.rms, nbu, 256, 0, (self.h.ptr(), self.res.ptr(), l.inln.ptr(), EPS, H as u32))?;
                c0(self.h.ptr(), H)?;
                self.gemvb(s, self.proj.ptr(), self.h.ptr(), nb, &l.akp)?;
                c0(self.proj.ptr(), CONV)?;
                conv(self.h.ptr(), 0, l.abase.ptr(), self.x.ptr(), DevPtr::NULL)?;
                c0(self.x.ptr(), H)?;
                self.gemv4(s, self.qkvb.ptr(), self.x.ptr(), nb, &l.qkv)?;
                c0(self.qkvb.ptr(), QKV)?;
                s.launch(&self.k.qkv_store, (nbu, (NQ + NKV) as u32), 32, 0, (self.qkvb.ptr(), l.qn.ptr(), l.kn.ptr(), EPS,
                    self.cs_b.ptr(), l.kc.ptr(), l.vc.ptr(), self.rt_b.ptr(), RING as u32))?;
                s.launch(&self.k.attn, (NQ as u32, nbu), 128, 0, (self.ao.ptr(), self.qkvb.ptr(), l.kc.ptr(), l.vc.ptr(),
                    1.0f32 / (HD as f32).sqrt(), self.rt_b.ptr(), RING as u32))?;
                c0(self.qkvb.ptr(), QKV)?;
                c0(self.ao.ptr(), NQ * HD)?;
                self.gemv4(s, self.x.ptr(), self.ao.ptr(), nb, &l.o)?;
                c0(self.x.ptr(), H)?;
                conv(self.x.ptr(), 1, l.abase.ptr(), DevPtr::NULL, self.res.ptr())?;
                c0(self.res.ptr(), H)?;
                s.launch(&self.k.rms, nbu, 256, 0, (self.h.ptr(), self.res.ptr(), l.paln.ptr(), EPS, H as u32))?;
                self.gemvb(s, self.proj.ptr(), self.h.ptr(), nb, &l.mkp)?;
                conv(self.h.ptr(), 0, l.mbase.ptr(), self.x.ptr(), DevPtr::NULL)?;
                c0(self.x.ptr(), H)?;
                self.gemv4(s, self.gub.ptr(), self.x.ptr(), nb, &l.gu)?;
                c0(self.gub.ptr(), 2 * FF)?;
                s.launch(&self.k.swiglu, ((FF / 256) as u32, nbu), 256, 0, (self.act.ptr(), self.gub.ptr(), FF as u32))?;
                c0(self.act.ptr(), FF)?;
                self.gemv4(s, self.x.ptr(), self.act.ptr(), nb, &l.down)?;
                c0(self.x.ptr(), H)?;
                conv(self.x.ptr(), 1, l.mbase.ptr(), DevPtr::NULL, self.res.ptr())?;
                cap(self.res.ptr())?;
            }
            s.launch(&self.k.rms, nbu, 256, 0, (self.h.ptr(), self.res.ptr(), self.norm.ptr(), EPS, H as u32))?;
            cap(self.h.ptr())?;
            if self.own_g4 {
                self.gemv4_raw(s, self.logits.ptr(), VOCAB, self.h.ptr(), H, nb, self.head.head_codes, self.head.head_sf,
                    self.head.head_ws, VOCAB, H)?;
            } else {
                self.q.head_gemv_f4(s, self.logits.ptr(), VOCAB, self.h.ptr(), H, nb, H, self.head.head_codes, self.head.head_sf,
                    self.head.head_ws, VOCAB, 1.0)?;
            }
            self.q.top16(s, self.vals.ptr(), self.cand.ptr(), self.logits.ptr(), VOCAB, VOCAB, nb, TOPK_PARTS, self.tkv.ptr(),
                self.tki.ptr())?;
            self.gemvb(s, self.g.ptr(), self.h.ptr(), nb, &self.hproj)?;
            s.launch(&self.k.select, ni as u32, 512, 0, (self.out.ptr(), self.cand.ptr(), self.vals.ptr(), self.g.ptr(),
                self.cb_pred.ptr(), self.cb_succ.ptr(), self.anchors.ptr()))?;
        }
        Ok(())
    }

    /// Checks: time the NVFP4 linears (layer 0 gu, o; lm_head; fc) at `rows` rows, fe-mused's kernel vs q4f_gemv_f4,
    /// microseconds a call over `iters` calls: [(name, MB of weights, ours, q4f)].
    pub fn probe_gemv(&self, s: &Stream, rows: usize, iters: usize) -> Result<Vec<(&'static str, f64, f64, f64)>> {
        ensure!(rows <= MAXR, "probe rows");
        let l = &self.layers[0];
        let x = DeviceBuffer::<f32>::zeroed(MAXR * FEAT)?;
        let y = DeviceBuffer::<f32>::zeroed(MAXR * VOCAB)?;
        let w: [(&str, DevPtr, DevPtr, DevPtr, usize, usize); 4] = [
            ("gate_up", l.gu.codes.ptr(), l.gu.sf.ptr(), l.gu.ws.ptr(), l.gu.n, l.gu.k),
            ("o_proj", l.o.codes.ptr(), l.o.sf.ptr(), l.o.ws.ptr(), l.o.n, l.o.k),
            ("fc", self.fc.codes.ptr(), self.fc.sf.ptr(), self.fc.ws.ptr(), self.fc.n, self.fc.k),
            ("lm_head", self.head.head_codes, self.head.head_sf, self.head.head_ws, VOCAB, H)];
        let mut out = vec![];
        for (name, c, sf, ws, n, k) in w {
            let mb = (n * k / 2 + n * k / 16) as f64 / 1e6;
            let mut t = [0f64; 2];
            for (v, tv) in t.iter_mut().enumerate() {
                for it in 0..iters + 2 {
                    if it == 2 {
                        s.sync()?;
                        *tv = 0.0;
                    }
                    let t0 = std::time::Instant::now();
                    unsafe {
                        if v == 0 {
                            self.gemv4_raw(s, y.ptr(), n, x.ptr(), k, rows, c, sf, ws, n, k)?;
                        } else {
                            self.q.head_gemv_f4(s, y.ptr(), n, x.ptr(), k, rows, k, c, sf, ws, n, 1.0)?;
                        }
                    }
                    s.sync()?;
                    *tv += t0.elapsed().as_secs_f64();
                }
                *tv *= 1e6 / iters as f64;
            }
            out.push((name, mb, t[0], t[1]));
        }
        Ok(out)
    }

    /// [requests][15] u32 draft ids of the last step (device).
    pub fn draft_ids(&self) -> DevPtr {
        self.out.ptr()
    }

    /// Synchronize `s` and copy the drafts of the last step's `n` requests.
    pub fn read_drafts(&self, s: &Stream, n: usize) -> Result<Vec<[u32; DRAFT]>> {
        s.sync()?;
        let mut h = vec![0u32; n * DRAFT];
        fe_cuda::memcpy_dtoh(&mut h, self.out.ptr())?;
        Ok(h.chunks_exact(DRAFT).map(|c| c.try_into().unwrap()).collect())
    }

    /// The last step's raw draft logits, f32 [requests * 16][VOCAB] (block row 0 = the anchor's, unused), for checks.
    pub fn logits(&self) -> DevPtr {
        self.logits.ptr()
    }

    /// The last step's top-16 (vals f32, ids u32) [requests * 16][16], for checks.
    pub fn top16(&self) -> (DevPtr, DevPtr) {
        (self.vals.ptr(), self.cand.ptr())
    }
}
