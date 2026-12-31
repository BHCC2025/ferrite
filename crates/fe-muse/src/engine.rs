//! The Muse-Glimmer-1.5-30B text model on one card: weights (NVFP4 everywhere), the slots' K / V (sliding layers in
//! a per-slot ring, global layers in a shared page pool), and the forward over prompt rows (one slot) or decode /
//! verify rows (any slots).
use anyhow::{Context as _, Result, bail, ensure};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};
use fe_fp4::{Checkpoint, PromptLinear, Workspace};
use std::path::Path;

mod bench;
mod smg;
mod pfg;
mod halves;
mod split;
pub mod tp;
use pfg::Pfg;
use split::Split;
use smg::Smg;

pub const D: usize = 6656;
pub const NL: usize = 52;
pub const NQ: usize = 32;
pub const NKV: usize = 2;
pub const HD: usize = 128;
pub const FF: usize = 19968;
pub const VOCAB: usize = 202048;
pub const WIN: u32 = 2048;
pub const LDQKVG: usize = 4096 + 512 + 4096;
/// most prompt rows a forward (the sliding ring holds WIN + this many cells)
pub const PF_MAX: usize = 1024;
pub const RING: usize = WIN as usize + PF_MAX;
/// cells a page of the global layers' pool
pub const PAGE: usize = 64;
/// most decode / verify rows a forward
pub const DEC_MAX: usize = 64;
/// most logit rows a forward computes at once
pub const LOGIT_MAX: usize = 64;
const TILE_B: u32 = 32 * 136 * 2;
const DEC_CHT: usize = 64 * 32; // keys a decode block
const P: &str = "model.language_model.";
/// floats of the W4A16 decode GEMV's split-K partials
const GPART: usize = 8 * 32 * LDQKVG;
/// rows of x a muse_gemv416 pass takes (the kernel's limit is 32). The decode MLP stays at 16 (muse_gemv44).
const GEMV_ROWS: usize = 32;
/// K splits of the decode MLP's gate|up and down GEMVs
const KSG: usize = 1;
const KSD: usize = 4;

/// most decode graphs kept (past it the cache starts again)
const GRAPH_MAX: usize = 256;

/// What one forward's layer pass needs (Model::run_layers).
#[derive(Clone, Copy)]
struct Pass {
    n: usize,
    prompt: bool,
    /// verify-row groups (muse_attn_dec_f4g); n: every item one row
    ng: usize,
    /// grid z of the global-layer decode attention (>= the tiles' need; a graph uses its bucket)
    zmax: u32,
    /// z slots of part (the kernels' layout)
    zalloc: u32,
    pos0: u32,
    slot0: u32,
    img: bool,
    sl2: f32,
    want_stage: bool,
    want_taps: bool,
}

fn gemv_ctas() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MUSE_GEMV_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(280))
}

pub fn is_sliding(li: usize) -> bool {
    li % 4 != 3
}

/// NVFP4 W4A16 weight for q4f_gemv_f4: codes [n][k/2], block scales [n][k/16], per-column global scale.
pub struct Nv4 {
    pub n: usize,
    pub k: usize,
    pub codes: DeviceBuffer<u8>,
    pub sf: DeviceBuffer<u8>,
    pub ws: DeviceBuffer<f32>,
}

impl Nv4 {
    /// No rows (a tensor-parallel rank's attention weights in a layer where it holds none, musev TP3)
    pub(crate) fn empty() -> Result<Nv4> {
        Ok(Nv4 { n: 0, k: D, codes: DeviceBuffer::zeroed(16)?, sf: DeviceBuffer::zeroed(16)?, ws: DeviceBuffer::zeroed(4)? })
    }
    pub(crate) fn load(ck: &Checkpoint, parts: &[&str]) -> Result<Nv4> {
        let (mut codes, mut sf, mut ws) = (Vec::new(), Vec::new(), Vec::new());
        let mut k0 = 0;
        for p in parts {
            let t = ck.get(&format!("{p}.weight"))?;
            ensure!(t.dtype == "U8" && t.shape.len() == 2, "{p}: {} {:?}", t.dtype, t.shape);
            let (n, k) = (t.shape[0], t.shape[1] * 2);
            ensure!(k0 == 0 || k0 == k, "{p}: k {k} != {k0}");
            k0 = k;
            codes.extend(ck.read(&format!("{p}.weight"))?);
            let s = ck.read(&format!("{p}.weight_scale"))?;
            ensure!(s.len() == n * k / 16, "{p}: scales {} != {}", s.len(), n * k / 16);
            sf.extend(s);
            let s2 = ck.scalar(&format!("{p}.weight_scale_2")).or_else(|_| -> Result<f32> {
                let b = ck.read(&format!("{p}.weight_scale_2"))?;
                Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })?;
            ws.extend(std::iter::repeat_n(s2, n));
        }
        let n = ws.len();
        Ok(Nv4 { n, k: k0, codes: DeviceBuffer::from_slice(&codes)?, sf: DeviceBuffer::from_slice(&sf)?,
            ws: DeviceBuffer::from_slice(&ws)? })
    }
    pub fn bytes(&self) -> usize {
        self.codes.bytes() + self.sf.bytes() + self.ws.bytes()
    }
}

pub struct Layer {
    pub qkvg: Nv4,
    pub o: Nv4,
    pub gu: PromptLinear,
    pub down: PromptLinear,
    /// 1 + w of input / post_attention / pre_feedforward / post_feedforward
    pub w_in: DeviceBuffer<f32>,
    pub w_pa: DeviceBuffer<f32>,
    pub w_pf: DeviceBuffer<f32>,
    pub w_ff: DeviceBuffer<f32>,
    pub k: DeviceBuffer<u16>,
    pub v: DeviceBuffer<u16>,
}

struct Fns {
    embed: Function,
    rms: Function,
    post_add: Function,
    /// musev muse_post_add_rms (k-muse fuse.rs)
    par: Function,
    qkv: Function,
    attn_pf: Function,
    /// muse_attn_pf_s_t480 (15 rows a block, loads ahead; the same bits); None with MUSE_PF_ATTN=base
    attn_pfs: Option<Function>,
    attn_dec: Function,
    attn_merge: Function,
    softcap: Function,
    argmax: Function,
    gemv_f4: Function,
    q4a: Function,
    gemv44: Function,
    gu_act: Function,
    gemv_out: Function,
    g416: Function,
    g416_red: Function,
    g432: Function,
    _m: (Module, Module),
}

/// Device scratch for up to `rows` rows.
struct Bufs {
    rows: usize,
    x: DeviceBuffer<u16>,
    hf: DeviceBuffer<f32>,
    hb: DeviceBuffer<u16>,
    qkvg: DeviceBuffer<f32>,
    q: DeviceBuffer<u16>,
    ao: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    yb: DeviceBuffer<u16>,
    ids: DeviceBuffer<u32>,
    pos: DeviceBuffer<u32>,
    slot: DeviceBuffer<u32>,
    /// verify-row groups of one slot (first row | count << 16) for muse_attn_dec_f4g
    grp: DeviceBuffer<u32>,
    cs: DeviceBuffer<f32>,
    rmap: DeviceBuffer<u32>,
    part: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    amax: DeviceBuffer<u32>,
    img_map: DeviceBuffer<i32>,
    /// decode MLP: quantized rows (codes [16][FF/2], scales [16][FF/16]) and the split-K partial sums
    dac: DeviceBuffer<u8>,
    dasf: DeviceBuffer<u8>,
    dpart: DeviceBuffer<f32>,
    /// split-K partials of the W4A16 decode GEMV (muse_gemv416)
    gpart: DeviceBuffer<f32>,
    ws: Workspace,
    act: Workspace,
}

pub struct Model {
    pub slots: usize,
    pub ctx: usize,
    pub s: Stream,
    f: Fns,
    fp4: fe_fp4::Kernels,
    emb_codes: DeviceBuffer<u8>,
    emb_sf: DeviceBuffer<u8>,
    emb_s2: f32,
    pub layers: Vec<Layer>,
    normf: DeviceBuffer<f32>,
    head: Nv4,
    b: Bufs,
    inv_freq: [f32; 64],
    // global layers' page pool
    maxp: usize,
    pub pages: usize,
    free: Vec<u32>,
    table: Vec<Vec<u32>>,
    pt: DeviceBuffer<u32>,
    pt_dirty: bool,
    pub lens: Vec<usize>,
    pub tokens: Vec<Vec<u32>>,
    pub weight_bytes: usize,
    pub kv_bytes: usize,
    /// image rows of the next prompt forward: (row index in the piece, device row of 6656 bf16)
    pub img_rows: Vec<(usize, DevPtr)>,
    img_buf: DeviceBuffer<u16>,
    /// Some: the residual after layers TAP_LAYERS of every prompt row is kept here (bf16 values as f32), for the oracle
    pub taps: Option<std::collections::BTreeMap<usize, Vec<f32>>>,
    /// Some: layer 0's intermediate buffers of the next forward (debug)
    pub stage: Option<Vec<(String, Vec<f32>)>>,
    dbg_gu: Option<PromptLinear>,
    /// rows of each slot's last decode / verify forward (kept by `commit_rows`)
    pub pending: Vec<Vec<u32>>,
    /// the DFlash2 drafter (load_dflash)
    pub dfl: Option<Box<crate::dflash::Dflash>>,
    /// NVFP4 K / V of the global layers (MUSE_GLOBAL_KV=nvfp4, the default; None: bf16)
    pub kvf4: Option<KvF4>,
    /// one-pass small-M W4A16 GEMV (engine/smg.rs, MUSE_SMG)
    smg: Option<Smg>,
    /// musev prefill W4A16 GEMM (MUSE_PFG)
    pfg: Option<Pfg>,
    /// the bf16 copy of b.hf (pfg / smg xb) the input RMSNorm wrote for the layer's qkvg; 0: none
    hf_xb: std::cell::Cell<DevPtr>,
    /// with hf_xb: the hf rows that bf16 copy is of, when not hf's first row (Split's second half)
    hf_src: std::cell::Cell<DevPtr>,
    /// musev: tensor-parallel prompt pieces in two row halves (engine/halves.rs; MUSE_TP_HALVES=0: off)
    halves: Option<halves::Halves>,
    /// prompt forwards in two halves, exchanges under compute (engine/split.rs; tensor parallel over a
    /// transport without overlap, fe-fabric; MUSE_PF_SPLIT=0: off)
    split: Option<Split>,
    /// tensor parallelism: this rank's share and the transport (engine/tp.rs; None: one card)
    pub tp: Option<tp::Tp>,
    /// decode / verify layer passes as CUDA graphs, by (rows, row groups, z bucket); MUSE_GRAPH=0: eager launches.
    /// Each Model (each TP rank) holds its own, captured on its own stream.
    graphs: std::collections::HashMap<(usize, usize, u32), fe_cuda::Graph>,
    graph_on: bool,
    graph_caps: usize,
    /// end position of the prefill call in progress (0: none): drafter context rows it overwrites later are skipped
    pub(crate) pf_end: std::cell::Cell<usize>,
    /// MUSE_TP_PROF: mlp_smg kernel times q4a/gu/gu_act/down/out
    mlp_p: std::cell::RefCell<[f64; 5]>,
}

/// The global layers' NVFP4 K / V (k-muse kvf4.rs): each global layer's k / v buffer holds codes [cell][2][64 bytes]
/// then scales [cell][2][8 bytes] (F4_CELL u16 a cell instead of CELL).
pub struct KvF4 {
    qkv: Function,
    attn_pf: Function,
    attn_dec: Function,
    /// muse_attn_dec_f4g: verify rows of one slot share the K / V tiles (MUSE_DECG=0: muse_attn_dec_f4 a row)
    attn_decg: Option<Function>,
    /// muse_attn_pf_f4s_t480 for prompts (15 rows a block, tile loads ahead; the same bits); None with
    /// MUSE_PF_ATTN=base: muse_attn_pf_f4 (8 rows a block)
    attn_pfs: Option<Function>,
    /// cells of a global layer's buffer (pages * PAGE)
    cells: usize,
}

/// u16 elements of one global cell (codes + scales of both heads) with NVFP4 K / V
/// rows of a muse_attn_dec_f4g group (k-muse DECG_ROWS)
const DECG_ROWS: usize = 4;
const F4_CELL: usize = (NKV * HD / 2 + NKV * HD / 16) / 2;
/// rows a muse_attn_pf_f4s_t480 block (k-muse PFS_ROWS) and its dynamic smem: two K + V tiles and 15 q copies
/// [16][136] bf16
const PFS_ROWS: usize = 15;
const PFS_SMEM: u32 = 4 * TILE_B + PFS_ROWS as u32 * 16 * 136 * 2;

/// MUSE_PF_ATTN=base: the prompt attention kernels of 8 rows a block (muse_attn_pf, muse_attn_pf_f4) instead of
/// the 15-row ones (muse_attn_pf_s_t480, muse_attn_pf_f4s_t480); the same bits.
fn pf_attn_base() -> Result<bool> {
    match std::env::var("MUSE_PF_ATTN").as_deref() {
        Err(_) | Ok("15") => Ok(false),
        Ok("base") => Ok(true),
        Ok(v) => bail!("MUSE_PF_ATTN={v}: 15 (default) or base"),
    }
}

impl KvF4 {
    /// MUSE_GLOBAL_KV: nvfp4 (default) or bf16.
    fn from_env(mm: &Module, cells: usize) -> Result<Option<KvF4>> {
        match std::env::var("MUSE_GLOBAL_KV").as_deref() {
            Err(_) | Ok("nvfp4") => {}
            Ok("bf16") => return Ok(None),
            Ok(v) => bail!("MUSE_GLOBAL_KV={v}: nvfp4 or bf16"),
        }
        let k = KvF4 { qkv: mm.function("muse_qkv_f4")?, attn_pf: mm.function("muse_attn_pf_f4")?,
            attn_dec: mm.function("muse_attn_dec_f4")?, cells,
            attn_decg: if std::env::var("MUSE_DECG").map_or(true, |v| v != "0") { Some(mm.function("muse_attn_dec_f4g_t512")?) } else { None },
            attn_pfs: if pf_attn_base()? { None } else { Some(mm.function("muse_attn_pf_f4s_t480")?) } };
        k.attn_pf.set_max_dynamic_smem(2 * TILE_B)?;
        if let Some(f) = &k.attn_pfs {
            f.set_max_dynamic_smem(PFS_SMEM)?;
        }
        k.attn_dec.set_max_dynamic_smem(8 * TILE_B)?;
        if let Some(f) = &k.attn_decg {
            f.set_max_dynamic_smem(8 * TILE_B)?;
        }
        Ok(Some(k))
    }

    /// (codes, scales) device pointers of a global layer buffer
    fn split(&self, b: &DeviceBuffer<u16>) -> (DevPtr, DevPtr) {
        (b.ptr(), b.at(self.cells * (NKV * HD / 2) / 2))
    }

    /// (u16 offset, u16 len) of the codes and the scales of cells c..c + k of a global layer buffer
    fn spans(&self, c: usize, k: usize) -> [(usize, usize); 2] {
        let (cw, sw) = ((NKV * HD / 2) / 2, (NKV * HD / 16) / 2);
        [(c * cw, k * cw), (self.cells * cw + c * sw, k * sw)]
    }
}

/// A slot's state at a position without the K / V that stays in the slot: the sliding layers' last WIN positions
/// (the ring cells a later forward may overwrite).
pub struct Snap {
    pub pos: usize,
    pub toks: Vec<u32>,
    /// [sliding layer][K, V][cells of positions max(0, pos - WIN)..pos][NKV][HD]
    pub ring: Vec<u16>,
    /// the drafter's K / V of the same positions: [layer][K, V][cells][8][128] (empty without a drafter)
    pub dring: Vec<u16>,
}

/// A conversation off its slot: the snapshot plus the global layers' K / V of positions 0..pos.
pub struct Park {
    pub snap: Snap,
    /// [global layer][K, V][pos][NKV][HD]
    pub glob: Vec<u16>,
}

const CELL: usize = NKV * HD;

unsafe fn grab_f32(s: &Stream, p: DevPtr, n: usize) -> Result<Vec<f32>> {
    let mut h = vec![0f32; n];
    unsafe { s.memcpy_dtoh(&mut h, p)? };
    Ok(h)
}
unsafe fn grab_bf16(s: &Stream, p: DevPtr, n: usize) -> Result<Vec<f32>> {
    let mut h = vec![0u16; n];
    unsafe { s.memcpy_dtoh(&mut h, p)? };
    Ok(h.iter().map(|&v| f32::from_bits((v as u32) << 16)).collect())
}

pub const TAP_LAYERS: [usize; 5] = [0, 1, 3, 25, 51];

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
pub(crate) fn bf16s_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
}

impl Model {
    /// Load the text model of `dir` (after the CUDA context of the card exists). `pages`: pages of the global layers'
    /// K / V pool (None: ctx / 64 + slots, i.e. `ctx` positions over all slots together).
    pub fn load(dir: &Path, slots: usize, ctx: usize, pages: Option<usize>) -> Result<Model> {
        Self::load_with(dir, slots, ctx, pages, None)
    }

    /// `load` of one tensor-parallel rank's share (engine/tp.rs; None: the whole model).
    fn load_with(dir: &Path, slots: usize, ctx: usize, pages: Option<usize>, tp: Option<tp::Tp>) -> Result<Model> {
        let t0 = std::time::Instant::now();
        let ck = Checkpoint::open(dir)?;
        let mm = Module::load(crate::K_MUSE_CUBIN)?;
        let mq = Module::load(fe_q4f::K_Q4F_CUBIN)?;
        let f = Fns {
            embed: mm.function("muse_embed")?,
            rms: mm.function("muse_rms")?,
            post_add: mm.function("muse_post_add")?,
            par: mm.function("muse_post_add_rms")?,
            qkv: mm.function("muse_qkv")?,
            attn_pf: mm.function("muse_attn_pf")?,
            attn_pfs: if pf_attn_base()? { None } else { Some(mm.function("muse_attn_pf_s_t480")?) },
            attn_dec: mm.function("muse_attn_dec")?,
            attn_merge: mm.function("muse_attn_merge")?,
            softcap: mm.function("muse_softcap")?,
            argmax: mm.function("muse_argmax")?,
            gemv_f4: mq.function("q4f_gemv_f4_x1")?,
            q4a: mm.function("muse_q4a")?,
            gemv44: mm.function("muse_gemv44")?,
            gu_act: mm.function("muse_gu_act")?,
            gemv_out: mm.function("muse_gemv_out")?,
            g416: mm.function("muse_gemv416")?,
            g416_red: mm.function("muse_gemv416_red")?,
            g432: mm.function("muse_gemv432")?,
            _m: (mm, mq),
        };
        f.attn_pf.set_max_dynamic_smem(4 * TILE_B)?;
        if let Some(g) = &f.attn_pfs {
            g.set_max_dynamic_smem(PFS_SMEM)?;
        }
        f.attn_dec.set_max_dynamic_smem(8 * TILE_B)?;
        let fp4 = fe_fp4::Kernels::load()?;
        let s = Stream::new()?;
        let mut weight_bytes = 0;
        // embedding: NVFP4 rows
        let e = format!("{P}embed_tokens");
        let emb_codes = DeviceBuffer::from_slice(&ck.read(&format!("{e}.weight"))?)?;
        let emb_sf = DeviceBuffer::from_slice(&ck.read(&format!("{e}.weight_scale"))?)?;
        let emb_s2 = f32s(&ck.read(&format!("{e}.weight_scale_2"))?)[0];
        weight_bytes += emb_codes.bytes() + emb_sf.bytes();
        let maxp = ctx.div_ceil(PAGE) + 1;
        let pages = pages.unwrap_or(ctx.div_ceil(PAGE) + slots);
        let nglob = (0..NL).filter(|&l| !is_sliding(l)).count();
        let kvf4 = KvF4::from_env(&f._m.0, pages * PAGE)?;
        let smg = Smg::from_env(&f._m.0)?;
        let pfg = Pfg::from_env(&f._m.0)?;
        let mut layers = Vec::with_capacity(NL);
        let mut kv_bytes = 0;
        for li in 0..NL {
            let p = format!("{P}layers.{li}.");
            let a = format!("{p}self_attn.");
            let (qkvg, o, gu, down) = if let Some(t) = &tp { t.load_layer(&ck, li)? } else {
            let qkvg = Nv4::load(&ck, &[&format!("{a}q_proj"), &format!("{a}k_proj"), &format!("{a}v_proj"), &format!("{a}gate_proj")])?;
            ensure!(qkvg.n == LDQKVG && qkvg.k == D, "layer {li}: qkvg {}x{}", qkvg.n, qkvg.k);
            let o = Nv4::load(&ck, &[&format!("{a}o_proj")])?;
            let gu = PromptLinear::load_swiglu(&ck, &format!("{p}mlp.gate_proj"), &format!("{p}mlp.up_proj"))?;
            let down = PromptLinear::load(&ck, &[&format!("{p}mlp.down_proj")])?;
            (qkvg, o, gu, down) };
            let nw = |n: &str, plus1: bool| -> Result<DeviceBuffer<f32>> {
                let w = bf16s_f32(&ck.read(&format!("{p}{n}.weight"))?);
                ensure!(w.len() == D, "{p}{n}: {}", w.len());
                let w: Vec<f32> = if plus1 { w.iter().map(|&x| 1.0f32 + x).collect() } else { w };
                Ok(DeviceBuffer::from_slice(&w)?)
            };
            let cells = if is_sliding(li) { slots * RING } else { pages * PAGE };
            let cw = if !is_sliding(li) && kvf4.is_some() { F4_CELL } else { NKV * HD };
            let k = DeviceBuffer::<u16>::zeroed(cells * cw)?;
            let v = DeviceBuffer::<u16>::zeroed(cells * cw)?;
            kv_bytes += k.bytes() + v.bytes();
            weight_bytes += qkvg.bytes() + o.bytes() + gu.w.bytes() + gu.sw.as_ref().map_or(0, |b| b.bytes())
                + down.w.bytes() + down.sw.as_ref().map_or(0, |b| b.bytes());
            layers.push(Layer { qkvg, o, gu, down, w_in: nw("input_layernorm", true)?, w_pa: nw("post_attention_layernorm", true)?,
                w_pf: nw("pre_feedforward_layernorm", true)?, w_ff: nw("post_feedforward_layernorm", true)?, k, v });
            if li % 13 == 12 {
                eprintln!("muse: {} layers loaded ({:.0} s)", li + 1, t0.elapsed().as_secs_f64());
            }
        }
        let _ = nglob;
        let normf = {
            let w = bf16s_f32(&ck.read(&format!("{P}norm.weight"))?);
            DeviceBuffer::from_slice(&w)?
        };
        let dbg_gu = if std::env::var_os("MUSE_STAGE").is_some() {
            let g = PromptLinear::load(&ck, &[&format!("{P}layers.0.mlp.gate_proj"), &format!("{P}layers.0.mlp.up_proj")])?;
            eprintln!("muse: debug gate|up alpha[0] {:?} g {}", g.alpha.to_vec()?.first(), g.g);
            Some(g)
        } else { None };
        let head = if let Some(t) = &tp { t.load_head(&ck)? } else { Nv4::load(&ck, &["lm_head"])? };
        ensure!((head.n == VOCAB || tp.as_ref().is_some_and(|t| head.n == t.vh)) && head.k == D, "lm_head {}x{}", head.n, head.k);
        weight_bytes += head.bytes();
        let rows = PF_MAX.max(DEC_MAX);
        let zmax = (ctx.div_ceil(DEC_CHT) + 1) as usize;
        let b = Bufs {
            rows,
            x: DeviceBuffer::zeroed(rows * D)?,
            hf: DeviceBuffer::zeroed(rows * D)?,
            hb: DeviceBuffer::zeroed(rows * D)?,
            qkvg: DeviceBuffer::zeroed(rows * LDQKVG)?,
            q: DeviceBuffer::zeroed(rows * NQ * HD)?,
            ao: DeviceBuffer::zeroed(rows * NQ * HD)?,
            y: DeviceBuffer::zeroed(rows * D)?,
            yb: DeviceBuffer::zeroed(rows * D)?,
            ids: DeviceBuffer::zeroed(rows)?,
            pos: DeviceBuffer::zeroed(rows)?,
            slot: DeviceBuffer::zeroed(rows)?,
            grp: DeviceBuffer::zeroed(DEC_MAX)?,
            cs: DeviceBuffer::zeroed(rows * HD)?,
            rmap: DeviceBuffer::zeroed(rows)?,
            part: DeviceBuffer::zeroed(DEC_MAX * NKV * zmax * 16 * 130)?,
            logits: DeviceBuffer::zeroed(LOGIT_MAX * VOCAB)?,
            amax: DeviceBuffer::zeroed(LOGIT_MAX)?,
            img_map: DeviceBuffer::zeroed(rows)?,
            dac: DeviceBuffer::zeroed(16 * FF / 2)?,
            dasf: DeviceBuffer::zeroed(16 * FF / 16)?,
            dpart: DeviceBuffer::zeroed((16 * 2 * FF * KSG).max(16 * D * KSD))?,
            gpart: DeviceBuffer::zeroed(GPART)?,
            ws: Workspace::new(rows, FF)?,
            act: Workspace::new(rows, FF)?,
        };
        let mut inv_freq = [0f32; 64];
        for (i, v) in inv_freq.iter_mut().enumerate() {
            let e = (2 * i) as f32 / HD as f32;
            *v = 1.0f32 / 500000.0f32.powf(e);
        }
        let pt = DeviceBuffer::<u32>::zeroed(slots * maxp)?;
        let mut tp = tp;
        let split = Split::agree(tp.as_mut())?;
        s.sync()?;
        eprintln!("muse: loaded in {:.0} s: weights {:.2} GB, K/V {:.2} GB ({pages} pages of {PAGE} for the {} global layers ({}), ring {RING} x {slots} slots)",
            t0.elapsed().as_secs_f64(), weight_bytes as f64 / 1e9, kv_bytes as f64 / 1e9, NL / 4, if kvf4.is_some() { "NVFP4" } else { "bf16" });
        Ok(Model { slots, ctx, s, f, fp4, emb_codes, emb_sf, emb_s2, layers, normf, head, b, inv_freq, maxp, pages,
            free: (0..pages as u32).rev().collect(), table: vec![vec![]; slots], pt, pt_dirty: true, lens: vec![0; slots],
            tokens: vec![vec![]; slots], weight_bytes, kv_bytes, img_rows: vec![], img_buf: DeviceBuffer::zeroed(D)?, taps: None, stage: None, dbg_gu, pending: vec![vec![]; slots], dfl: None, kvf4, smg, pfg, hf_xb: std::cell::Cell::new(DevPtr(0)), hf_src: std::cell::Cell::new(DevPtr(0)), halves: halves::Halves::from_env(tp.as_ref())?, split, tp,
            graphs: Default::default(), graph_caps: 0,
            // the debug compares sync inside the pass: no graphs with them
            graph_on: std::env::var("MUSE_GRAPH").map_or(true, |v| v != "0") && std::env::var_os("MUSE_DECG_CHECK").is_none()
                && std::env::var_os("MUSE_GEMV_CHECK").is_none(),
            pf_end: std::cell::Cell::new(0), mlp_p: std::cell::RefCell::new([0.0; 5]) })
    }

    /// the logits scratch (LOGIT_MAX rows of VOCAB f32; the drafter's unary logits reuse it)
    pub(crate) fn bufs(&self) -> (DevPtr,) {
        (self.b.logits.ptr(),)
    }
    pub(crate) fn embed_parts(&self) -> (DevPtr, DevPtr, f32) {
        (self.emb_codes.ptr(), self.emb_sf.ptr(), self.emb_s2)
    }
    pub(crate) fn head(&self) -> &Nv4 {
        &self.head
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }
    pub fn held_pages(&self, s: usize) -> usize {
        self.table[s].len()
    }

    pub fn reset_slot(&mut self, s: usize) -> Result<()> {
        let t = std::mem::take(&mut self.table[s]);
        self.free.extend(t.into_iter().rev());
        self.lens[s] = 0;
        self.tokens[s].clear();
        self.pending[s].clear();
        self.pt_dirty = true;
        Ok(())
    }

    /// Contiguous runs (first cell, cells) of the ring cells of positions lo..hi of slot s.
    fn ring_runs(s: usize, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let mut v = vec![];
        let mut p = lo;
        while p < hi {
            let c = p % RING;
            let n = (RING - c).min(hi - p);
            v.push((s * RING + c, n));
            p += n;
        }
        v
    }

    pub fn snap_bytes(&self) -> usize {
        NL / 4 * 3 * 2 * WIN as usize * CELL * 2 + self.dfl.as_ref().map_or(0, |d| d.snap_bytes())
    }

    /// The drafter's K / V of positions lo..hi of slot s to / from the host (to = true: device -> host).
    fn dring_io(&self, s: usize, lo: usize, hi: usize, h: &mut Vec<u16>, to: bool) -> Result<()> {
        let Some(d) = self.dfl.as_ref() else { return Ok(()) };
        let kvd = 8 * HD;
        let runs = crate::dflash::Dflash::runs(s, lo, hi);
        if to {
            *h = vec![0u16; d.layers().len() * 2 * (hi - lo) * kvd];
        }
        let mut off = 0;
        for l in d.layers() {
            for buf in [&l.kc, &l.vc] {
                for &(c, k) in &runs {
                    unsafe {
                        if to {
                            self.s.memcpy_dtoh(&mut h[off..off + k * kvd], buf.at(c * kvd))?;
                        } else {
                            self.s.memcpy_htod(buf.at(c * kvd), &h[off..off + k * kvd])?;
                        }
                    }
                    off += k * kvd;
                }
            }
        }
        ensure!(off == h.len(), "drafter snapshot size {off} != {}", h.len());
        Ok(())
    }

    pub fn snap_save(&mut self, s: usize) -> Result<Snap> {
        let pos = self.lens[s];
        let lo = pos.saturating_sub(WIN as usize);
        let runs = Self::ring_runs(s, lo, pos);
        let n = pos - lo;
        let nsl = (0..NL).filter(|&l| is_sliding(l)).count();
        let mut ring = vec![0u16; nsl * 2 * n * CELL];
        let mut off = 0;
        for l in self.layers.iter().enumerate().filter(|(i, _)| is_sliding(*i)).map(|x| x.1) {
            for buf in [&l.k, &l.v] {
                for &(c, k) in &runs {
                    unsafe { self.s.memcpy_dtoh(&mut ring[off..off + k * CELL], buf.at(c * CELL))? };
                    off += k * CELL;
                }
            }
        }
        let mut dring = vec![];
        self.dring_io(s, lo, pos, &mut dring, true)?;
        self.s.sync()?;
        Ok(Snap { pos, toks: self.tokens[s].clone(), ring, dring })
    }

    /// Back to a snapshot of slot s (its global K / V of positions < pos unchanged since: positions are only appended).
    pub fn snap_restore(&mut self, s: usize, sn: &Snap) -> Result<()> {
        ensure!(sn.pos <= self.lens[s], "snap_restore: slot {s} at {} < {}", self.lens[s], sn.pos);
        self.ring_put(s, sn)?;
        self.lens[s] = sn.pos;
        self.tokens[s] = sn.toks.clone();
        self.pending[s].clear();
        // pages past the position go back to the pool
        let keep = sn.pos.div_ceil(PAGE);
        while self.table[s].len() > keep {
            let p = self.table[s].pop().unwrap();
            self.free.push(p);
            self.pt_dirty = true;
        }
        Ok(())
    }

    fn ring_put(&mut self, s: usize, sn: &Snap) -> Result<()> {
        let lo = sn.pos.saturating_sub(WIN as usize);
        let runs = Self::ring_runs(s, lo, sn.pos);
        let mut off = 0;
        for l in self.layers.iter().enumerate().filter(|(i, _)| is_sliding(*i)).map(|x| x.1) {
            for buf in [&l.k, &l.v] {
                for &(c, k) in &runs {
                    unsafe { self.s.memcpy_htod(buf.at(c * CELL), &sn.ring[off..off + k * CELL])? };
                    off += k * CELL;
                }
            }
        }
        ensure!(off == sn.ring.len(), "snapshot size");
        if self.dfl.is_some() {
            ensure!(!sn.dring.is_empty() || sn.pos == 0, "snapshot without the drafter's K / V");
            let mut h = sn.dring.clone();
            self.dring_io(s, lo, sn.pos, &mut h, false)?;
        }
        self.s.sync()?;
        Ok(())
    }

    pub fn park_bytes(&self, pos: usize) -> usize {
        self.snap_bytes() + NL / 4 * 2 * pos * self.gcell() * 2
    }

    pub fn park(&mut self, s: usize, sn: &Snap) -> Result<Park> {
        let pos = sn.pos;
        ensure!(self.lens[s] >= pos && self.table[s].len() * PAGE >= pos, "park: slot {s} at {} < {pos}", self.lens[s]);
        let mut glob = vec![0u16; NL / 4 * 2 * pos * self.gcell()];
        let mut off = 0;
        for l in self.layers.iter().enumerate().filter(|(i, _)| !is_sliding(*i)).map(|x| x.1) {
            for buf in [&l.k, &l.v] {
                let mut p = 0;
                while p < pos {
                    let k = PAGE.min(pos - p);
                    let c = self.table[s][p / PAGE] as usize * PAGE;
                    for (o, n) in self.gspans(c, k) {
                        unsafe { self.s.memcpy_dtoh(&mut glob[off..off + n], buf.at(o))? };
                        off += n;
                    }
                    p += k;
                }
            }
        }
        self.s.sync()?;
        Ok(Park { snap: Snap { pos, toks: sn.toks.clone(), ring: sn.ring.clone(), dring: sn.dring.clone() }, glob })
    }

    /// u16 elements a global cell (K or V)
    fn gcell(&self) -> usize {
        if self.kvf4.is_some() { F4_CELL } else { CELL }
    }

    /// (u16 offset, len) runs of global cells c..c + k in a global layer buffer
    fn gspans(&self, c: usize, k: usize) -> Vec<(usize, usize)> {
        match &self.kvf4 {
            Some(g) => g.spans(c, k).to_vec(),
            None => vec![(c * CELL, k * CELL)],
        }
    }

    pub fn unpark(&mut self, s: usize, pk: &Park) -> Result<()> {
        self.reset_slot(s)?;
        let pos = pk.snap.pos;
        self.ensure_pages(s, pos)?;
        let mut off = 0;
        for l in self.layers.iter().enumerate().filter(|(i, _)| !is_sliding(*i)).map(|x| x.1) {
            for buf in [&l.k, &l.v] {
                let mut p = 0;
                while p < pos {
                    let k = PAGE.min(pos - p);
                    let c = self.table[s][p / PAGE] as usize * PAGE;
                    for (o, n) in self.gspans(c, k) {
                        unsafe { self.s.memcpy_htod(buf.at(o), &pk.glob[off..off + n])? };
                        off += n;
                    }
                    p += k;
                }
            }
        }
        self.ring_put(s, &pk.snap)?;
        self.lens[s] = pos;
        self.tokens[s] = pk.snap.toks.clone();
        Ok(())
    }

    /// Keep the first n rows of slot s's last decode / verify forward.
    pub fn commit_rows(&mut self, s: usize, n: usize) -> Result<()> {
        ensure!(n <= self.pending[s].len(), "commit {n} of {} rows (slot {s})", self.pending[s].len());
        let t: Vec<u32> = self.pending[s][..n].to_vec();
        self.dfl_commit(&[(s, n)])?;
        self.commit(s, &t);
        self.pending[s].clear();
        Ok(())
    }

    /// commit_rows of several slots (one drafter context write for all).
    pub fn commit_rows_many(&mut self, c: &[(usize, usize)]) -> Result<()> {
        for &(s, n) in c {
            ensure!(n <= self.pending[s].len(), "commit {n} of {} rows (slot {s})", self.pending[s].len());
        }
        self.dfl_commit(c)?;
        for &(s, n) in c {
            let t: Vec<u32> = self.pending[s][..n].to_vec();
            self.commit(s, &t);
            self.pending[s].clear();
        }
        Ok(())
    }

    pub fn kv_pool(&self) -> (usize, usize, usize) {
        (self.free.len(), PAGE, self.pages)
    }

    fn ensure_pages(&mut self, s: usize, upto: usize) -> Result<()> {
        ensure!(upto <= self.ctx, "slot {s}: {upto} positions > context {}", self.ctx);
        while self.table[s].len() * PAGE < upto {
            let Some(p) = self.free.pop() else { bail!("kv pool full ({} pages)", self.pages) };
            self.table[s].push(p);
            self.pt_dirty = true;
        }
        Ok(())
    }

    fn upload_pt(&mut self) -> Result<()> {
        if !self.pt_dirty {
            return Ok(());
        }
        let mut h = vec![0u32; self.slots * self.maxp];
        for (s, t) in self.table.iter().enumerate() {
            h[s * self.maxp..s * self.maxp + t.len()].copy_from_slice(t);
        }
        unsafe { self.s.memcpy_htod(self.pt.ptr(), &h)? };
        self.pt_dirty = false;
        Ok(())
    }

    pub(crate) fn cs_rows(&self, pos: &[u32]) -> Vec<f32> {
        let mut cs = vec![0f32; pos.len() * HD];
        for (r, &p) in pos.iter().enumerate() {
            let pf = p as f32;
            for i in 0..64 {
                let a = pf * self.inv_freq[i];
                cs[r * HD + i] = bf16r(a.cos());
                cs[r * HD + 64 + i] = bf16r(a.sin());
            }
        }
        cs
    }

    /// The MLP of `n` decode / verify rows (hb -> yb) on the k-muse W4A4 GEMVs, 16 rows a pass.
    unsafe fn mlp_dec(&self, l: &Layer, n: usize) -> Result<()> {
        if unsafe { self.mlp_smg(l, n)? } {
            return Ok(());
        }
        let (b, s, f) = (&self.b, &self.s, &self.f);
        let (gsw, dsw) = (l.gu.sw.as_ref().unwrap().ptr(), l.down.sw.as_ref().unwrap().ptr());
        // FF features (a tensor-parallel rank: its share)
        let (n2, ff) = (l.gu.n, l.down.k);
        let mut r0 = 0;
        while r0 < n {
            let m = (n - r0).min(16);
            let mu = m as u32;
            unsafe {
                s.launch(&f.q4a, ((m * D / 16) as u32).div_ceil(256), 256, 0, (b.dac.ptr(), b.dasf.ptr(), b.hb.at(r0 * D),
                    mu, D as u32, D as u32, l.gu.g))?;
                s.launch(&f.gemv44, (((n2 / 16) as u32).div_ceil(8), KSG as u32), 256, 0, (b.dpart.ptr(), b.dac.ptr(),
                    b.dasf.ptr(), mu, D as u32, l.gu.w.ptr(), gsw, n2 as u32, KSG as u32))?;
                s.launch(&f.gu_act, ((m * ff / 16) as u32).div_ceil(256), 256, 0, (b.dac.ptr(), b.dasf.ptr(), b.dpart.ptr(),
                    KSG as u32, mu, n2 as u32, l.gu.alpha.ptr(), l.down.g))?;
                s.launch(&f.gemv44, (((D / 16) as u32).div_ceil(8), KSD as u32), 256, 0, (b.dpart.ptr(), b.dac.ptr(), b.dasf.ptr(),
                    mu, ff as u32, l.down.w.ptr(), dsw, D as u32, KSD as u32))?;
                s.launch(&f.gemv_out, ((m * D) as u32).div_ceil(256), 256, 0, (b.yb.at(r0 * D), D as u32, b.dpart.ptr(),
                    KSD as u32, mu, D as u32, l.down.alpha.ptr()))?;
            }
            r0 += m;
        }
        Ok(())
    }

    pub(crate) unsafe fn gemv_f4(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, w: &Nv4) -> Result<()> {
        unsafe { self.gemv_f4_raw(y, ldy, x, ldx, rows, w.codes.ptr(), w.sf.ptr(), w.ws.ptr(), w.n, w.k) }
    }

    /// W4A16 GEMV of decode / verify rows (muse_gemv416, 16 rows a pass, split K to fill the card): the same bits for
    /// a row whatever the other rows are.
    pub(crate) unsafe fn gemv_dec(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, w: &Nv4) -> Result<()> {
        unsafe { self.gemv_dec_raw(y, ldy, x, ldx, rows, w.codes.ptr(), w.sf.ptr(), w.ws.ptr(), w.n, w.k) }
    }

    pub(crate) unsafe fn gemv_dec_raw(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, codes: DevPtr,
        sf: DevPtr, ws: DevPtr, n: usize, k: usize) -> Result<()> {
        ensure!(k % 64 == 0, "gemv_dec: k {k}");
        if std::env::var_os("MUSE_GEMV_CHECK").is_none() && unsafe { self.gemv_smg(y, ldy, x, ldx, rows, codes, sf, ws, n, k)? } {
            return Ok(());
        }
        let ctas = n.div_ceil(128);
        let kst = k / 64;
        let mut ks = gemv_ctas().div_ceil(ctas).clamp(1, 8);
        while ks > 1 && kst / ks < 8 {
            ks -= 1;
        }
        while ks > 1 && ks * rows.min(GEMV_ROWS) * n > GPART {
            ks -= 1;
        }
        let (b, s, f) = (&self.b, &self.s, &self.f);
        if std::env::var_os("MUSE_GEMV_CHECK").is_some() {
            // debug: the q4f result next to this one, worst relative difference per call
            let r = DeviceBuffer::<f32>::zeroed(rows * n)?;
            unsafe { self.gemv_f4_raw(r.ptr(), n, x, ldx, rows, codes, sf, ws, n, k)? };
            let mut want = vec![0f32; rows * n];
            unsafe { s.memcpy_dtoh(&mut want, r.ptr())? };
            let t = DeviceBuffer::<f32>::zeroed(rows * n)?;
            let mut r0 = 0;
            while r0 < rows {
                let m = (rows - r0).min(GEMV_ROWS);
                unsafe {
                    s.launch(if m > 16 { &f.g432 } else { &f.g416 }, (ctas as u32, ks as u32), 256, 0, (t.at(r0 * n), n as u32, b.gpart.ptr(),
                        x.add::<f32>(r0 * ldx), ldx as u32, m as u32, k as u32, codes, sf, ws, n as u32, 1.0f32, ks as u32))?;
                    if ks > 1 {
                        s.launch(&f.g416_red, ((m * n) as u32).div_ceil(256), 256, 0, (t.at(r0 * n), n as u32,
                            b.gpart.ptr(), ks as u32, m as u32, n as u32, ws, 1.0f32))?;
                    }
                }
                r0 += m;
            }
            let mut got = vec![0f32; rows * n];
            unsafe { s.memcpy_dtoh(&mut got, t.ptr())? };
            s.sync()?;
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-20);
            let (mut worst, mut wi) = (0f32, 0usize);
            for i in 0..rows * n {
                let d = (got[i] - want[i]).abs() / scale;
                if d > worst { worst = d; wi = i; }
            }
            eprintln!("gemv check n {n} k {k} rows {rows} ks {ks}: worst |diff| / max {worst:.2e} at {wi} (got {} want {})", got[wi], want[wi]);
        }
        let mut r0 = 0;
        while r0 < rows {
            let m = (rows - r0).min(GEMV_ROWS);
            unsafe {
                s.launch(if m > 16 { &f.g432 } else { &f.g416 }, (ctas as u32, ks as u32), 256, 0, (y.add::<f32>(r0 * ldy), ldy as u32, b.gpart.ptr(),
                    x.add::<f32>(r0 * ldx), ldx as u32, m as u32, k as u32, codes, sf, ws, n as u32, 1.0f32, ks as u32))?;
                if ks > 1 {
                    s.launch(&f.g416_red, ((m * n) as u32).div_ceil(256), 256, 0, (y.add::<f32>(r0 * ldy), ldy as u32,
                        b.gpart.ptr(), ks as u32, m as u32, n as u32, ws, 1.0f32))?;
                }
            }
            r0 += m;
        }
        Ok(())
    }

    /// q4f_gemv_f4 over raw weight pointers (n rows of k: codes [n][k/2], scales [n][k/16], per-row scales [n]).
    /// gemv_f4_raw's K split
    fn gemv_f4_ks(n: usize, k: usize) -> usize {
        let mut ks = 1usize;
        // split K inside the CTA until the grid has enough CTAs to keep the card's memory busy (MUSE_GEMV_CTAS, 280)
        let want = gemv_ctas();
        while ks < 8 && n.div_ceil(128 / ks) < want && k % (128 * ks * 2) == 0 {
            ks *= 2;
        }
        ks
    }

    /// gemv_f4 into bf16 y16 (bf16 of gemv_f4's f32 y, the same bits) where muse_pf416 takes it; false: not
    /// taken, nothing enqueued. MUSE_O16=0: never.
    pub(crate) unsafe fn gemv_f4_o16(&self, y16: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, w: &Nv4) -> Result<bool> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("MUSE_O16").map_or(true, |v| v != "0")) {
            return Ok(false);
        }
        let ks = Self::gemv_f4_ks(w.n, w.k);
        unsafe { self.gemv_pfg_o(y16, ldy, x, ldx, rows, w.codes.ptr(), w.sf.ptr(), w.ws.ptr(), w.n, w.k, ks, true) }
    }

    pub(crate) unsafe fn gemv_f4_raw(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, codes: DevPtr,
        sf: DevPtr, ws: DevPtr, n: usize, k: usize) -> Result<()> {
        let ks = Self::gemv_f4_ks(n, k);
        if unsafe { self.gemv_pfg(y, ldy, x, ldx, rows, codes, sf, ws, n, k, ks)? } {
            return Ok(());
        }
        unsafe {
            self.s.launch(&self.f.gemv_f4, (n.div_ceil(128 / ks) as u32, rows.div_ceil(32) as u32), 256, 0,
                (y, ldy as u32, x, ldx as u32, rows as u32, k as u32, codes, sf, ws, n as u32, 1.0f32, ks as u32))?;
        }
        Ok(())
    }

    /// Run rows through the model: `items` = (slot, tokens) at the slot's current length onwards (nothing is
    /// committed: `commit` keeps rows). prompt: one item, its rows on the prompt kernels. `logit_rows`: rows (indices
    /// into the concatenation) whose logits are computed; returns (argmax of each, logits of the rows `copy` flags).
    pub fn forward(&mut self, items: &[(usize, &[u32])], prompt: bool, logit_rows: &[usize], copy: &[bool])
        -> Result<(Vec<u32>, Vec<f32>)> {
        let n: usize = items.iter().map(|it| it.1.len()).sum();
        ensure!(n > 0, "forward: no rows");
        if prompt {
            ensure!(items.len() == 1 && n <= PF_MAX, "prompt forward: {} items {n} rows", items.len());
        } else {
            ensure!(n <= DEC_MAX, "decode forward: {n} rows > {DEC_MAX}");
        }
        let (mut ids, mut pos, mut slot) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut starts = Vec::with_capacity(items.len());
        for &(s, toks) in items {
            ensure!(s < self.slots, "slot {s}");
            let l0 = self.lens[s];
            starts.push(l0);
            self.ensure_pages(s, l0 + toks.len())?;
            for (i, &t) in toks.iter().enumerate() {
                ensure!((t as usize) < VOCAB, "token {t}");
                ids.push(t);
                pos.push((l0 + i) as u32);
                slot.push(s as u32);
            }
        }
        self.upload_pt()?;
        if !prompt {
            for &(s, toks) in items {
                self.pending[s] = toks.to_vec();
            }
        }
        let cs = self.cs_rows(&pos);
        let b = &self.b;
        let s = &self.s;
        unsafe {
            s.memcpy_htod(b.ids.ptr(), &ids)?;
            s.memcpy_htod(b.pos.ptr(), &pos)?;
            s.memcpy_htod(b.slot.ptr(), &slot)?;
            s.memcpy_htod(b.cs.ptr(), &cs)?;
        }
        // decode / verify: the rows of each item in groups of up to DECG_ROWS (muse_attn_dec_f4g)
        let mut grp: Vec<u32> = vec![];
        if !prompt {
            let mut r0 = 0usize;
            for &(_, toks) in items {
                let mut i = 0;
                while i < toks.len() {
                    let c = (toks.len() - i).min(DECG_ROWS);
                    grp.push(((r0 + i) as u32) | ((c as u32) << 16));
                    i += c;
                }
                r0 += toks.len();
            }
            unsafe { s.memcpy_htod(b.grp.ptr(), &grp)? };
        }
        let img = !self.img_rows.is_empty();
        if img {
            let mut m = vec![-1i32; n];
            for (j, &(r, _)) in self.img_rows.iter().enumerate() {
                ensure!(r < n, "image row {r} >= {n}");
                m[r] = j as i32;
            }
            // the image rows are gathered into one buffer [j][D]
            let need = self.img_rows.len() * D;
            if self.img_buf.len() < need {
                self.img_buf = DeviceBuffer::zeroed(need)?;
            }
            for (j, &(_, src)) in self.img_rows.iter().enumerate() {
                self.s.memcpy_dtod(self.img_buf.at(j * D), src, D * 2)?;
            }
            unsafe { self.s.memcpy_htod(self.b.img_map.ptr(), &m)? };
        }
        let sl2 = (1.0f32 / (HD as f32).sqrt()) * std::f32::consts::LOG2_E;
        let want_taps = self.taps.is_some();
        let mut tapv: Vec<(usize, Vec<u16>)> = vec![];
        let want_stage = self.stage.is_some();
        let mut st: Vec<(String, Vec<f32>)> = vec![];
        let zalloc = (self.ctx.div_ceil(DEC_CHT) + 1) as u32;
        let zmax = if prompt { 1 } else { pos.iter().map(|&p| ((p as usize) / DEC_CHT + 2) as u32).max().unwrap_or(1) };
        let zmax = zmax.min(zalloc);
        let lp = Pass { n, prompt, ng: grp.len(), zmax, zalloc, pos0: pos[0], slot0: slot[0], img, sl2, want_stage, want_taps };
        // tensor parallel: the layers' collectives are numbered from 0 in every forward, graph or not, on every rank
        // (a captured pass keeps the parities it was captured with), and the ones after the layers from 2 NL
        if let Some(t) = &self.tp {
            t.comm.set_calls(0);
        }
        let prof_fw = std::env::var_os("MUSE_TP_PROF").is_some();
        let t_fw0 = std::time::Instant::now();
        let mut t_fw_layers = 0f64;
        let mut t_fw_dfl = 0f64;
        let tp_graph = self.tp.as_ref().is_none_or(|t| t.comm.capturable());
        if !prompt && !img && !want_stage && !want_taps && self.graph_on && tp_graph {
            // decode / verify: the layers as one CUDA graph a shape (rows, row groups, z bucket), captured on first use.
            // A wider z grid gives the same bits: every attention block derives its own tile count from pos[r] and
            // returns for z past it, and part is laid out by zalloc
            let zb = if zmax <= 2 { 2 } else { zmax.div_ceil(8) * 8 }.min(zalloc);
            let key = (n, grp.len(), zb);
            if !self.graphs.contains_key(&key) {
                if self.graphs.len() >= GRAPH_MAX {
                    self.graphs.clear();
                }
                let lp = Pass { zmax: zb, ..lp };
                let t0 = std::time::Instant::now();
                self.s.begin_capture()?;
                let r = unsafe { self.run_layers(&lp, &mut st, &mut tapv) };
                let g = self.s.end_capture();
                r.context("decode graph capture")?;
                let g = g.context("decode graph instantiate")?;
                self.graph_caps += 1;
                if self.graph_caps.is_power_of_two() {
                    eprintln!("muse: decode graph {} captured: {n} rows, {} groups, z {zb}, {} nodes, {:.1} ms", self.graph_caps,
                        grp.len(), g.nodes(), t0.elapsed().as_secs_f64() * 1e3);
                }
                self.graphs.insert(key, g);
            }
            self.graphs[&key].launch(&self.s)?;
        } else {
            unsafe { self.run_layers(&lp, &mut st, &mut tapv)? };
        }
        if prof_fw { self.s.sync()?; t_fw_layers = t_fw0.elapsed().as_secs_f64() * 1000.0; }
        if let Some(t) = &self.tp {
            t.comm.set_calls(2 * NL as u64);
        }
        if want_stage {
            self.stage = Some(st);
        }
        if let Some(t) = &mut self.taps {
            for (li, h) in tapv {
                t.entry(li).or_default().extend(h.iter().map(|&v| f32::from_bits((v as u32) << 16)));
            }
        }
        self.img_rows.clear();
        if self.dfl.is_some() {
            let mut its = Vec::with_capacity(items.len());
            for (&(sl, toks), &l0) in items.iter().zip(&starts) {
                its.push((sl, l0, toks.len()));
            }
            self.dfl_after_forward(&its, prompt)?;
        }
        let t_fw1 = std::time::Instant::now();
        if prof_fw { self.s.sync()?; t_fw_dfl = t_fw1.elapsed().as_secs_f64() * 1000.0; }
        let res = self.logits(logit_rows, copy, prompt);
        if prof_fw && self.tp.as_ref().is_none_or(|t| t.rank == 0) {
            eprintln!("tp fwd n {n} prompt {prompt} logits {}: layers {:.2} dfl {:.2} logits {:.2} total {:.2} ms", logit_rows.len(), t_fw_layers, t_fw_dfl, t_fw1.elapsed().as_secs_f64() * 1000.0, t_fw0.elapsed().as_secs_f64() * 1000.0);
        }
        res
    }

    /// Decode graphs captured so far (the cache is per Model: each engine instance, a TP rank too, captures its own
    /// on its own stream).
    pub fn graph_captures(&self) -> usize {
        self.graph_caps
    }

    /// Drop the captured decode graphs (anything a graph holds by address changed: the drafter, a buffer).
    pub fn graphs_clear(&mut self) {
        self.graphs.clear();
    }

    /// The layers of one forward: embed, then each layer (and the drafter's tap copies). Launches only (no host
    /// sync, no allocation) unless staging / taps / MUSE_DECG_CHECK, so a decode pass can be captured as a graph.
    /// Tensor parallel: the two collectives a layer go through the transport, which must then be capturable.
    unsafe fn run_layers(&self, lp: &Pass, st: &mut Vec<(String, Vec<f32>)>, tapv: &mut Vec<(usize, Vec<u16>)>)
        -> Result<()> {
        let Pass { n, prompt, ng, zmax, zalloc, pos0, slot0, img, sl2, want_stage, want_taps } = *lp;
        if let (true, false, false, Some(hv)) = (prompt, want_stage, want_taps, &self.halves) {
            let h = hv.split(n);
            if h > 0 {
                return unsafe { self.run_halves(lp, hv, h) };
            }
        }
        let b = &self.b;
        let s = &self.s;
        let prof = std::env::var_os("MUSE_TP_PROF").is_some();
        if prof { *self.mlp_p.borrow_mut() = [0.0; 5]; }
        let mut ptm = [0f64; 10];
        let mut pt0 = std::time::Instant::now();
        macro_rules! lap { ($i:expr) => { if prof { s.sync()?; ptm[$i] += pt0.elapsed().as_secs_f64() * 1000.0; pt0 = std::time::Instant::now(); } } }
        unsafe {
            s.launch(&self.f.embed, n as u32, 256, 0, (b.x.ptr(), b.ids.ptr(), self.emb_codes.ptr(), self.emb_sf.ptr(),
                self.emb_s2, 1e-5f32, self.img_buf.ptr(), if img { b.img_map.ptr() } else { DevPtr(0) }))?;
            lap!(0);
            if want_stage { st.push(("emb".into(), grab_bf16(s, b.x.ptr(), n * D)?)); }
            // kv / q heads of this card (tensor parallel: the rank's, at kv head 0's places)
            // musev (k-muse fuse.rs): post_add + the next RMSNorm in one kernel, and the input RMSNorm also writing
            // qkvg's bf16 x; MUSE_FUSE=0 (or staging) runs the separate kernels
            let fuse = !want_stage && std::env::var("MUSE_FUSE").map_or(true, |v| v != "0");
            let xbo = if !fuse { DevPtr(0) } else if prompt { self.pfg.as_ref().map_or(DevPtr(0), |p| p.xb.ptr()) }
                else if n <= DEC_MAX { self.smg.as_ref().map_or(DevPtr(0), |g| g.xb.ptr()) } else { DevPtr(0) };
            let nl = self.layers.len();
            let mut normed = false;
            if prompt && fuse && !want_taps && self.split_takes(n) {
                self.layers_split(n, pos0, slot0, xbo, sl2)?;
            } else {
            for (li, l) in self.layers.iter().enumerate() {
                let sliding = is_sliding(li);
                let (ptp, ring, win) = if sliding { (DevPtr(0), RING as u32, WIN) } else { (self.pt.ptr(), 0u32, 0u32) };
                // kv / q heads of this card in this layer (tensor parallel: the rank's, at kv head 0's places; TP3:
                // (0, 0) where the rank holds no attention, its o_proj partial then not read)
                let (nkv, nq) = self.tp.as_ref().map_or((NKV as u32, NQ as u32), |t| t.heads(li));
                if !normed {
                    s.launch(&self.f.rms, n as u32, 256, 0, (b.hf.ptr(), xbo, b.x.ptr(), l.w_in.ptr(), 1e-5f32, DevPtr(0)))?;
                }
                normed = false;
                let ds = want_stage && li == 0;
                let mut o16 = false;
                if ds { st.push(("h".into(), grab_f32(s, b.hf.ptr(), n * D)?)); }
                if nkv > 0 {
                self.hf_xb.set(xbo);
                if let Some(t) = &self.tp {
                    t.qkvg(self, l, n, prompt)?;
                } else if prompt {
                    self.gemv_f4(b.qkvg.ptr(), LDQKVG, b.hf.ptr(), D, n, &l.qkvg)?;
                } else {
                    self.gemv_dec(b.qkvg.ptr(), LDQKVG, b.hf.ptr(), D, n, &l.qkvg)?;
                }
                self.hf_xb.set(DevPtr(0));
                lap!(1);
                if ds { st.push(("qkvg_raw".into(), grab_f32(s, b.qkvg.ptr(), n * LDQKVG)?)); }
                if let (false, Some(g)) = (sliding, &self.kvf4) {
                    // global layer, NVFP4 K / V (k-muse kvf4.rs)
                    let ((kc, ks), (vc, vs)) = (g.split(&l.k), g.split(&l.v));
                    s.launch(&g.qkv, (n as u32, (NQ + 2 * NKV) as u32), 32, 0, (b.qkvg.ptr(), b.q.ptr(), b.cs.ptr(),
                        0u32, 3.87f32, 1e-5f32, kc, ks, vc, vs, b.pos.ptr(), b.slot.ptr(), ptp, self.maxp as u32, ring))?;
                    if let (true, Some(f)) = (prompt, &g.attn_pfs) {
                        s.launch(f, (n.div_ceil(PFS_ROWS) as u32, nkv), 32 * PFS_ROWS as u32, PFS_SMEM, (b.ao.ptr(), b.q.ptr(),
                            b.qkvg.ptr(), kc, ks, vc, vs, n as u32, pos0, slot0, win, ptp, self.maxp as u32, ring, sl2))?;
                    } else if prompt {
                        s.launch(&g.attn_pf, (n.div_ceil(8) as u32, nkv), 256, 2 * TILE_B, (b.ao.ptr(), b.q.ptr(),
                            b.qkvg.ptr(), kc, ks, vc, vs, n as u32, pos0, slot0, win, ptp, self.maxp as u32, ring, sl2))?;
                    } else {
                        match &g.attn_decg {
                            Some(fg) if ng < n => s.launch(fg, (ng as u32, nkv, zmax),
                                128 * DECG_ROWS as u32, 8 * TILE_B, (b.ao.ptr(), b.part.ptr(), b.q.ptr(), b.qkvg.ptr(), kc, ks,
                                vc, vs, b.pos.ptr(), b.slot.ptr(), b.grp.ptr(), ptp, self.maxp as u32, ring, sl2, zalloc))?,
                            _ => s.launch(&g.attn_dec, (n as u32, nkv, zmax), 128, 8 * TILE_B, (b.ao.ptr(),
                                b.part.ptr(), b.q.ptr(), b.qkvg.ptr(), kc, ks, vc, vs, b.pos.ptr(), b.slot.ptr(), win, ptp,
                                self.maxp as u32, ring, sl2, zalloc))?,
                        }
                        s.launch(&self.f.attn_merge, (n as u32, nq), 128, 0, (b.ao.ptr(), b.part.ptr(), b.qkvg.ptr(),
                            b.pos.ptr(), win, zalloc))?;
                        if g.attn_decg.is_some() && ng < n && std::env::var_os("MUSE_DECG_CHECK").is_some() {
                            // debug: muse_attn_dec_f4 a row next to the grouped result, bit for bit
                            let mut want = vec![0f32; n * NQ * HD];
                            s.memcpy_dtoh(&mut want, b.ao.ptr())?;
                            s.launch(&g.attn_dec, (n as u32, NKV as u32, zmax), 128, 8 * TILE_B, (b.ao.ptr(),
                                b.part.ptr(), b.q.ptr(), b.qkvg.ptr(), kc, ks, vc, vs, b.pos.ptr(), b.slot.ptr(), win, ptp,
                                self.maxp as u32, ring, sl2, zalloc))?;
                            s.launch(&self.f.attn_merge, (n as u32, NQ as u32), 128, 0, (b.ao.ptr(), b.part.ptr(),
                                b.qkvg.ptr(), b.pos.ptr(), win, zalloc))?;
                            let mut got = vec![0f32; n * NQ * HD];
                            s.memcpy_dtoh(&mut got, b.ao.ptr())?;
                            s.sync()?;
                            let diff = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                            eprintln!("decg check layer {li} rows {n} groups {}: {diff} of {} values differ", ng, want.len());
                        }
                    }
                } else {
                s.launch(&self.f.qkv, (n as u32, (NQ + 2 * NKV) as u32), 32, 0, (b.qkvg.ptr(), b.q.ptr(), b.cs.ptr(),
                    sliding as u32, 3.87f32, 1e-5f32, l.k.ptr(), l.v.ptr(), b.pos.ptr(), b.slot.ptr(), ptp,
                    self.maxp as u32, ring))?;
                if let (true, Some(f)) = (prompt, &self.f.attn_pfs) {
                    s.launch(f, (n.div_ceil(PFS_ROWS) as u32, nkv), 32 * PFS_ROWS as u32, PFS_SMEM, (b.ao.ptr(), b.q.ptr(),
                        b.qkvg.ptr(), l.k.ptr(), l.v.ptr(), n as u32, pos0, slot0, win, ptp, self.maxp as u32, ring, sl2))?;
                } else if prompt {
                    s.launch(&self.f.attn_pf, (n.div_ceil(8) as u32, nkv), 256, 4 * TILE_B, (b.ao.ptr(), b.q.ptr(),
                        b.qkvg.ptr(), l.k.ptr(), l.v.ptr(), n as u32, pos0, slot0, win, ptp, self.maxp as u32, ring, sl2))?;
                } else {
                    let zm = if sliding { 2 } else { zmax };
                    s.launch(&self.f.attn_dec, (n as u32, nkv, zm), 128, 8 * TILE_B, (b.ao.ptr(), b.part.ptr(),
                        b.q.ptr(), b.qkvg.ptr(), l.k.ptr(), l.v.ptr(), b.pos.ptr(), b.slot.ptr(), win, ptp,
                        self.maxp as u32, ring, sl2, zalloc))?;
                    s.launch(&self.f.attn_merge, (n as u32, nq), 128, 0, (b.ao.ptr(), b.part.ptr(), b.qkvg.ptr(),
                        b.pos.ptr(), win, zalloc))?;
                }
                }
                lap!(2);
                let h = if prompt { self.tp.as_ref().map_or(0, |t| t.split_rows(n)) } else { 0 };
                // one card, prompt rows on muse_pf416: o as bf16 into yb (free until the MLP), read so by post_add
                if prompt && self.tp.is_none() && !ds && fuse {
                    o16 = self.gemv_f4_o16(b.yb.ptr(), D, b.ao.ptr(), NQ * HD, n, &l.o)?;
                }
                if o16 {
                } else if h > 0 {
                    let t = self.tp.as_ref().unwrap();
                    self.gemv_f4(b.y.ptr(), D, b.ao.ptr(), NQ * HD, h, &l.o)?;
                    t.early_attn(self, h, n, li)?;
                    self.gemv_f4(b.y.ptr().add::<f32>(h * D), D, b.ao.ptr().add::<f32>(h * NQ * HD), NQ * HD, n - h, &l.o)?;
                } else if prompt {
                    self.gemv_f4(b.y.ptr(), D, b.ao.ptr(), NQ * HD, n, &l.o)?;
                } else {
                    self.gemv_dec(b.y.ptr(), D, b.ao.ptr(), NQ * HD, n, &l.o)?;
                }
                }
                lap!(3);
                if let Some(t) = &self.tp {
                    t.sum_attn(self, n, li)?;
                }
                lap!(4);
                if ds { st.push(("q".into(), grab_bf16(s, b.q.ptr(), n * NQ * HD)?)); st.push(("ao".into(), grab_f32(s, b.ao.ptr(), n * NQ * HD)?)); st.push(("y".into(), grab_f32(s, b.y.ptr(), n * D)?)); }
                if fuse {
                    let (yfa, yba) = if o16 { (DevPtr(0), b.yb.ptr()) } else { (b.y.ptr(), DevPtr(0)) };
                    s.launch(&self.f.par, n as u32, 256, 0, (b.x.ptr(), yfa, yba, l.w_pa.ptr(), 1e-8f32, DevPtr(0),
                        b.hb.ptr(), l.w_pf.ptr(), 1e-5f32))?;
                } else {
                s.launch(&self.f.post_add, n as u32, 256, 0, (b.x.ptr(), b.y.ptr(), DevPtr(0), l.w_pa.ptr(), 1e-8f32))?;
                if ds { st.push(("x1".into(), grab_bf16(s, b.x.ptr(), n * D)?)); }
                s.launch(&self.f.rms, n as u32, 256, 0, (DevPtr(0), b.hb.ptr(), b.x.ptr(), l.w_pf.ptr(), 1e-5f32, DevPtr(0)))?;
                }
                lap!(5);
                if ds {
                    st.push(("h2".into(), grab_bf16(s, b.hb.ptr(), n * D)?));
                    if let Some(g) = &self.dbg_gu {
                        let yb = DeviceBuffer::<u16>::zeroed(n * 2 * FF)?;
                        g.forward(&self.fp4, s, &b.ws, yb.ptr(), 2 * FF, b.hb.ptr(), D, n, None)?;
                        st.push(("gu".into(), grab_bf16(s, yb.ptr(), n * 2 * FF)?));
                    }
                }
                if prompt {
                    l.gu.forward_swiglu(&self.fp4, s, &b.ws, &b.act, b.hb.ptr(), D, n, l.down.g)?;
                    let h = self.tp.as_ref().map_or(0, |t| t.split_rows(n));
                    if h > 0 {
                        let t = self.tp.as_ref().unwrap();
                        l.down.gemm_rows(&self.fp4, s, &b.act, 0, b.yb.ptr(), D, h)?;
                        t.early_mlp(self, h, n)?;
                        l.down.gemm_rows(&self.fp4, s, &b.act, h, b.yb.ptr().add::<u16>(h * D), D, n - h)?;
                    } else {
                        l.down.gemm(&self.fp4, s, &b.act, b.yb.ptr(), D, n, None)?;
                    }
                } else {
                    self.mlp_dec(l, n)?;
                }
                lap!(6);
                if ds { st.push(("mlp".into(), grab_bf16(s, b.yb.ptr(), n * D)?)); }
                // the MLP output: bf16 yb, or (tensor parallel) the f32 sum of every rank's yb in y
                let (yf, ybm) = if let Some(t) = &self.tp { t.sum_mlp(self, n)?; (b.y.ptr(), DevPtr(0)) } else { (DevPtr(0), b.yb.ptr()) };
                lap!(7);
                if fuse && li + 1 < nl {
                    // prefill on muse_pf416: the next qkvg reads the bf16 x only (MUSE_PF_HF=1: hf as well)
                    let hfo = if prompt && !xbo.is_null() && self.pf_takes_xb(n) { DevPtr(0) } else { b.hf.ptr() };
                    s.launch(&self.f.par, n as u32, 256, 0, (b.x.ptr(), yf, ybm, l.w_ff.ptr(), 1e-8f32, hfo,
                        xbo, self.layers[li + 1].w_in.ptr(), 1e-5f32))?;
                    normed = true;
                } else {
                    s.launch(&self.f.post_add, n as u32, 256, 0, (b.x.ptr(), yf, ybm, l.w_ff.ptr(), 1e-8f32))?;
                }
                if ds { st.push(("x2".into(), grab_bf16(s, b.x.ptr(), n * D)?)); }
                if let Some(d) = self.dfl.as_ref() {
                    if let Some(t) = d.taps.iter().position(|&t| t == li) {
                        s.launch(&d.f.cap, (n as u32, (D / 256) as u32), 256, 0, (d.cap.at(t * D), (5 * D) as u32, b.x.ptr(),
                            D as u32, D as u32))?;
                    }
                }
                lap!(8);
                if want_taps && TAP_LAYERS.contains(&li) {
                    let mut h = vec![0u16; n * D];
                    s.memcpy_dtoh(&mut h, b.x.ptr())?;
                    tapv.push((li, h));
                }
            }
            }
            if prof && self.tp.as_ref().is_none_or(|t| t.rank == 0) {
                s.sync()?;
                let m = *self.mlp_p.borrow();
                eprintln!("tp layers n {n} prompt {prompt}: embed {:.2} qkvg {:.2} attn {:.2} oproj {:.2} sum_attn {:.2} premlp {:.2} mlp {:.2} (q4a {:.2} gu {:.2} act {:.2} down {:.2} out {:.2}) sum_mlp {:.2} post {:.2} sum {:.2} ms", ptm[0], ptm[1], ptm[2], ptm[3], ptm[4], ptm[5], ptm[6], m[0], m[1], m[2], m[3], m[4], ptm[7], ptm[8], ptm.iter().sum::<f64>());
            }
        }
        Ok(())
    }

    /// Logits of rows `rows` of the last forward (final norm, lm_head, soft cap), in pieces of LOGIT_MAX rows:
    /// argmax of every row, and the logits of the rows with `copy[i]` concatenated.
    fn logits(&mut self, rows: &[usize], copy: &[bool], prompt: bool) -> Result<(Vec<u32>, Vec<f32>)> {
        let mut am = Vec::with_capacity(rows.len());
        let ncopy = copy.iter().filter(|&&c| c).count();
        let mut out = Vec::with_capacity(ncopy * VOCAB);
        let b = &self.b;
        let s = &self.s;
        for (ci, chunk) in rows.chunks(LOGIT_MAX).enumerate() {
            let m = chunk.len();
            let rm: Vec<u32> = chunk.iter().map(|&r| r as u32).collect();
            unsafe {
                s.memcpy_htod(b.rmap.ptr(), &rm)?;
                s.launch(&self.f.rms, m as u32, 256, 0, (b.hf.ptr(), DevPtr(0), b.x.ptr(), self.normf.ptr(), 1e-5f32, b.rmap.ptr()))?;
                if let Some(t) = &self.tp {
                    t.logits(self, m, prompt)?;
                } else if prompt {
                    self.gemv_f4(b.logits.ptr(), VOCAB, b.hf.ptr(), D, m, &self.head)?;
                } else {
                    self.gemv_dec(b.logits.ptr(), VOCAB, b.hf.ptr(), D, m, &self.head)?;
                }
                let nv = (m * VOCAB) as u32;
                s.launch(&self.f.softcap, nv.div_ceil(256), 256, 0, (b.logits.ptr(), nv, 0.19611613513818404f32, 20.0f32))?;
                s.launch(&self.f.argmax, m as u32, 256, 0, (b.amax.ptr(), b.logits.ptr(), VOCAB as u32, VOCAB as u32))?;
            }
            let mut a = vec![0u32; m];
            unsafe { s.memcpy_dtoh(&mut a, b.amax.ptr())? };
            am.extend(a);
            let base = ci * LOGIT_MAX;
            let want: Vec<usize> = (0..m).filter(|&i| copy.get(base + i).copied().unwrap_or(false)).collect();
            if !want.is_empty() {
                let mut h = vec![0f32; m * VOCAB];
                unsafe { s.memcpy_dtoh(&mut h, b.logits.ptr())? };
                for i in want {
                    out.extend_from_slice(&h[i * VOCAB..(i + 1) * VOCAB]);
                }
            }
        }
        s.sync()?;
        if let Some(t) = &self.tp {
            t.comm.check()?;
        }
        Ok((am, out))
    }

    /// Keep `n` rows of the slot's last forward.
    pub fn commit(&mut self, s: usize, toks: &[u32]) {
        self.lens[s] += toks.len();
        self.tokens[s].extend_from_slice(toks);
    }

    /// Prompt rows of slot `s` (pieces of PF_MAX), committed; logits of the rows in `want` (absolute indices into toks).
    pub fn prefill(&mut self, s: usize, toks: &[u32], want: &[usize]) -> Result<(Vec<u32>, Vec<f32>)> {
        let (mut am, mut lg) = (vec![], vec![]);
        self.pf_end.set(self.lens[s] + toks.len());
        let mut i = 0;
        while i < toks.len() {
            let e = (i + PF_MAX).min(toks.len());
            let lr: Vec<usize> = want.iter().filter(|&&w| w >= i && w < e).map(|&w| w - i).collect();
            let cp = vec![true; lr.len()];
            let (a, l) = self.forward(&[(s, &toks[i..e])], true, &lr, &cp).with_context(|| format!("prefill rows {i}..{e}"))?;
            am.extend(a);
            lg.extend(l);
            self.commit(s, &toks[i..e]);
            i = e;
        }
        self.pf_end.set(0);
        Ok((am, lg))
    }

    /// [`Model::prefill`] with input embeddings: `rows` = (index into `toks`, device pointer to that row's 6656 bf16
    /// values), ascending; those rows take the given embedding instead of the token's (images / video frames: fe-musev
    /// rows at the `<|patch|>` / `<|video|>` tokens). Each PF_MAX chunk gets its rows through `img_rows`.
    pub fn prefill_spliced(&mut self, s: usize, toks: &[u32], want: &[usize], rows: &[(usize, DevPtr)]) -> Result<(Vec<u32>, Vec<f32>)> {
        let (mut am, mut lg) = (vec![], vec![]);
        self.pf_end.set(self.lens[s] + toks.len());
        let mut i = 0;
        let mut ri = 0;
        while i < toks.len() {
            let e = (i + PF_MAX).min(toks.len());
            let lr: Vec<usize> = want.iter().filter(|&&w| w >= i && w < e).map(|&w| w - i).collect();
            let cp = vec![true; lr.len()];
            self.img_rows.clear();
            while ri < rows.len() && rows[ri].0 < e {
                ensure!(rows[ri].0 >= i, "prefill_spliced: rows not ascending");
                self.img_rows.push((rows[ri].0 - i, rows[ri].1));
                ri += 1;
            }
            let r = self.forward(&[(s, &toks[i..e])], true, &lr, &cp).with_context(|| format!("prefill rows {i}..{e}"));
            self.img_rows.clear();
            let (a, l) = r?;
            am.extend(a);
            lg.extend(l);
            self.commit(s, &toks[i..e]);
            i = e;
        }
        self.pf_end.set(0);
        Ok((am, lg))
    }
}

pub fn bf16r(x: f32) -> f32 {
    let b = x.to_bits();
    if x.is_nan() {
        return x;
    }
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    f32::from_bits(r & 0xffff_0000)
}
