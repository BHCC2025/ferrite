//! The Qwen4 forward on one card, f32 activations, several slots (streams) at once. Correctness path: bf16 weights
//! through a plain GEMV, NVFP4 experts through the exact slow kernels of k-q4, routing on the host. A forward takes
//! items (slot, tokens): weight ops run over all rows of all items, per-sequence ops (convs, recurrences, attention,
//! PLE conv, indexer) per item on that slot's state. Named intermediate tensors can be captured (taps) for the check
//! against the reference oracle.
use crate::config::Config;
use crate::weights::{read_f32, read_i64, vecf, Experts, Lin, PleTable, TokEmbed};
use anyhow::{bail, ensure, Context, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};
use std::sync::Arc;
use fe_fp4::st::Checkpoint;
use std::collections::HashMap;

pub(crate) fn g256(n: usize) -> u32 {
    n.div_ceil(256) as u32
}

pub struct Kern {
    _m: Module,
    /// the fast decode kernels (crates/fe-q4f); None = the slow exact kernels everywhere (Q4_FAST=0)
    pub(crate) fast: Option<fe_q4f::Q4f>,
    /// prompt mode: `lin` runs the bf16 tensor-core GEMM (activations rounded to bf16 into `xb`)
    pub(crate) pf: std::cell::Cell<bool>,
    pub(crate) xb: std::cell::Cell<DevPtr>,
    gemm: Function,
    gemm_grp: Function,
    hc_norm_b: Function,
    hc_mix_r: Function,
    silu_b: Function,
    pf_qx_t: Function,
    route_pf: Function,
    gdn_conv_p: Function,
    gdn_conv_adv: Function,
    round_bf16: Function,
    /// 1 = hc mix / combine / PLE add / MoE out follow the reference bf16 rounding points (Q4_HC_BF16, default on)
    hcbf: u32,
    /// 1 = the 4 hc streams stored as bf16 (Q4_RES_BF16; needs Q4_HC_BF16): half the stream traffic, same values
    pub(crate) rb: u32,
    res_f32: Function,
    /// 1 = GDN gated norm at the reference bf16 points (Q4_GNORM_BF16)
    gnbf: u32,
    /// 1 = GDN in_proj outputs and beta at the reference bf16 points (Q4_GDN_BF16; needs q4f gdn_bf16 for the
    /// decode / chunked kernels)
    pub(crate) gdbf: u32,
    /// 1 = QSA q / k / v / gate projections, norms and rope at the reference bf16 points (Q4_ATTN_BF16)
    pub(crate) atbf: u32,
    /// GDN flags, q4f's bit layout: 1 conv out bf16(silu(y)), 2 bf16(silu(bf16(y))), 4 beta bf16; passed to the k-q4s
    /// conv / rec kernels and set as Q4f::gdn_bf16
    pub(crate) gconv: u32,
    hc_comb_norm_b: Function,
    idx_score_tc: Function,
    to_bf16: Function,
    gemv: Function,
    rmsnorm: Function,
    silu: Function,
    hc_init: Function,
    hc_mix: Function,
    hc_combine: Function,
    ple_gate: Function,
    ple_conv: Function,
    gdn_conv: Function,
    gdn_rec: Function,
    gdn_gnorm: Function,
    attn_prep: Function,
    attn: Function,
    moe_out: Function,
    idx_score: Function,
    pub(crate) conv_shift: Function,
    embed: Function,
    ple_gather: Function,
    copy2d: Function,
    swiglu_ld: Function,
    moe_qx: Function,
    moe_gu: Function,
    moe_act: Function,
    moe_dn: Function,
    moe_comb: Function,
    bmoe_gu: Function,
    bmoe_dn: Function,
    bcast_add: Function,
    pf_qx: Function,
    pf_act: Function,
    pf_comb: Function,
    pf_gather_bf16: Function,
    pf_swiglu_bf16: Function,
    pf_comb_f32: Function,
    gather_ptrs: Function,
    qsa_select: Function,
    argmax: Function,
    idx_key_b: Function,
    idx_q_b: Function,
}

impl Kern {
    pub fn load() -> Result<Kern> {
        let m = Module::load(crate::K_Q4S_CUBIN)?;
        let f = |n: &str| m.function(n);
        Ok(Kern {
            gemv: f("q4_gemv_h")?,
            rmsnorm: f("q4_rmsnorm")?,
            silu: f("q4_silu")?,
            hc_init: f("q4_hc_init")?,
            hc_mix: f("q4_hc_mix")?,
            hc_combine: f("q4_hc_combine")?,
            ple_gate: f("q4_ple_gate")?,
            ple_conv: f("q4_ple_conv")?,
            gdn_conv: f("q4_gdn_conv")?,
            gdn_rec: f("q4_gdn_rec")?,
            gdn_gnorm: f("q4_gdn_gnorm")?,
            attn_prep: f("q4_attn_prep")?,
            attn: f("q4_attn")?,
            moe_out: f("q4_moe_out")?,
            idx_score: f("q4_idx_score")?,
            conv_shift: f("q4_conv_shift")?,
            embed: f("q4_embed")?,
            ple_gather: f("q4_ple_gather")?,
            copy2d: f("q4_copy2d")?,
            swiglu_ld: f("q4_swiglu_ld")?,
            moe_qx: f("q4_moe_qx")?,
            moe_gu: f("q4_moe_gu")?,
            moe_act: f("q4_moe_act")?,
            moe_dn: f("q4_moe_dn")?,
            moe_comb: f("q4_moe_comb")?,
            bmoe_gu: f("q4_bmoe_gu")?,
            bmoe_dn: f("q4_bmoe_dn")?,
            bcast_add: f("q4_bcast_add")?,
            pf_qx: f("q4_pf_qx")?,
            pf_act: f("q4_pf_act")?,
            pf_comb: f("q4_pf_comb")?,
            pf_gather_bf16: f("q4_pf_gather_bf16")?,
            pf_swiglu_bf16: f("q4_pf_swiglu_bf16")?,
            pf_comb_f32: f("q4_pf_comb_f32")?,
            gather_ptrs: f("q4_gather_ptrs")?,
            qsa_select: f("q4_qsa_select")?,
            argmax: f("q4_argmax")?,
            idx_key_b: f("q4_idx_key_b")?,
            idx_q_b: f("q4_idx_q_b")?,
            fast: if env_flag("Q4_FAST", true) { Some(fe_q4f::Q4f::load()?) } else { None },
            pf: std::cell::Cell::new(false),
            xb: std::cell::Cell::new(DevPtr::NULL),
            gemm: f("q4_gemm_bf16f")?,
            gemm_grp: f("q4_gemm_bf16f_grp")?,
            hc_norm_b: f("q4_hc_norm_b")?,
            hc_mix_r: f("q4_hc_mix_r")?,
            silu_b: f("q4_silu_b")?,
            pf_qx_t: f("q4_pf_qx_t")?,
            route_pf: f("q4_route_pf")?,
            gdn_conv_p: f("q4_gdn_conv_p")?,
            gdn_conv_adv: f("q4_gdn_conv_adv")?,
            round_bf16: f("q4_round_bf16")?,
            hcbf: env_flag("Q4_HC_BF16", true) as u32,
            rb: (env_flag("Q4_RES_BF16", true) && env_flag("Q4_HC_BF16", true)) as u32,
            res_f32: f("q4_res_f32")?,
            gnbf: env_flag("Q4_GNORM_BF16", true) as u32,
            gdbf: env_flag("Q4_GDN_BF16", false) as u32,
            atbf: env_flag("Q4_ATTN_BF16", false) as u32,
            // q4f's GDN flag bits: 2 = conv out bf16(silu(bf16(y))) (the oracle's torch conv; 1 = bf16(silu(y))), 4 = beta
            gconv: if env_flag("Q4_GDN_BF16", false) {
                std::env::var("Q4_GDN_CONV_FORM").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(2) | 4
            } else {
                0
            },
            hc_comb_norm_b: f("q4_hc_comb_norm_b")?,
            idx_score_tc: f("q4_idx_score_tc")?,
            to_bf16: f("q4_to_bf16")?,
            _m: m,
        })
    }
    /// y[rows][n] = (acc ? y : 0) + scale * W x[rows][k] (bf16 W, f32 x / y).
    /// As [`lin`] when the previous call on this stream converted the same x (same k, x unchanged since): the prompt
    /// kind reuses its bf16 copy (same bits, one conversion fewer).
    pub(crate) unsafe fn lin_same_x(&self, s: &Stream, l: &Lin, x: DevPtr, y: DevPtr, rows: usize, scale: f32, acc: bool) -> Result<()> {
        if self.pf.get() {
            s.launch(&self.gemm, (rows.div_ceil(128) as u32, l.n.div_ceil(128) as u32), 256, 48 * 1024,
                (y, self.xb.get(), l.w.ptr(), rows as u32, l.n as u32, l.k as u32, l.k as u32, l.n as u32, scale, acc as u32))?;
            return Ok(());
        }
        self.lin(s, l, x, y, rows, scale, acc)
    }

    pub(crate) unsafe fn lin(&self, s: &Stream, l: &Lin, x: DevPtr, y: DevPtr, rows: usize, scale: f32, acc: bool) -> Result<()> {
        if self.pf.get() {
            let xb = self.xb.get();
            s.launch(&self.to_bf16, (g256(l.k), rows as u32), 256, 0, (xb, l.k as u32, x, l.k as u32, l.k as u32))?;
            s.launch(&self.gemm, (rows.div_ceil(128) as u32, l.n.div_ceil(128) as u32), 256, 48 * 1024,
                (y, xb, l.w.ptr(), rows as u32, l.n as u32, l.k as u32, l.k as u32, l.n as u32, scale, acc as u32))?;
            return Ok(());
        }
        if let Some(q) = &self.fast {
            let epi = if acc { fe_q4f::Epi::Acc } else { fe_q4f::Epi::Set };
            return q.gemv(s, y, l.n, x, l.k, rows, l.k, &[(l.w.ptr(), l.n)], fe_q4f::ks_for(l.n, l.k), scale, epi);
        }
        s.launch(&self.gemv, (l.n.div_ceil(8) as u32, rows.div_ceil(4) as u32), 256, 0,
            (y, x, l.w.ptr(), l.k as u32, l.n as u32, rows as u32, scale, 1u32, acc as u32))?;
        Ok(())
    }
    /// Grouped RMSNorm over `groups` groups of d (weight period ngw groups); one block size for every group count
    /// (a row's bits never depend on the rows beside it).
    pub(crate) unsafe fn rmsnorm(&self, s: &Stream, y: DevPtr, x: DevPtr, w: DevPtr, d: usize, ngw: usize, groups: usize, eps: f32) -> Result<()> {
        self.rmsnorm_rb(s, y, x, w, d, ngw, groups, eps, 0)
    }
    /// As `rmsnorm` with x read as bf16 storage when rb != 0 (the hc streams).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn rmsnorm_rb(&self, s: &Stream, y: DevPtr, x: DevPtr, w: DevPtr, d: usize, ngw: usize, groups: usize, eps: f32,
        rb: u32) -> Result<()> {
        s.launch(&self.rmsnorm, groups as u32, 256, 0, (y, x, w, d as u32, ngw as u32, eps, rb))?;
        Ok(())
    }
    /// Flags of the stream kernels: 1 = reference bf16 points, 2 = streams stored as bf16.
    pub(crate) fn sflags(&self) -> u32 {
        self.hcbf | (self.rb << 1)
    }
    /// Bytes of one stream element.
    pub(crate) fn res_es(&self) -> usize {
        if self.rb != 0 { 2 } else { 4 }
    }
    /// dst bf16 = src f32 (n values, n % 256 == 0 not required).
    pub(crate) unsafe fn copy_to_bf16(&self, s: &Stream, dst: DevPtr, src: DevPtr, n: usize) -> Result<()> {
        s.launch(&self.to_bf16, (g256(n), 1), 256, 0, (dst, n as u32, src, n as u32, n as u32))?;
        Ok(())
    }
    pub(crate) unsafe fn copy2d(&self, s: &Stream, dst: DevPtr, ldd: usize, src: DevPtr, lds: usize, rows: usize, cols: usize) -> Result<()> {
        if rows > 0 {
            s.launch(&self.copy2d, (g256(cols), rows as u32), 256, 0, (dst, ldd as u32, src, lds as u32, cols as u32))?;
        }
        Ok(())
    }
}

/// Pinned upload arena: per-layer tables are copied in and uploaded on the engine stream (truly async). Reset at the
/// start of each prompt layer's MoE: the router readback before it drained the stream, so last layer's uploads landed.
/// Q4_LAYER_T: ev 0 = the router sync point, 1 = resident groups done, 2 = staged groups done, 3 = combine done;
/// host 0 = sync return, 1 = host_run start, 2 = host_run end. No extra syncs: read at the next router sync.
pub(crate) struct LayerT {
    ev: [fe_cuda::Event; 4],
    host: [std::time::Instant; 3],
    l: usize,
    armed: bool,
}

pub(crate) struct PinUp {
    buf: fe_cuda::HostBuffer<u8>,
    off: std::cell::Cell<usize>,
}
impl PinUp {
    fn new(bytes: usize) -> Result<PinUp> {
        Ok(PinUp { buf: fe_cuda::HostBuffer::alloc(bytes)?, off: std::cell::Cell::new(0) })
    }
    fn reset(&self) {
        self.off.set(0);
    }
    /// Copy `src` into the arena and queue its upload to `dst` on `s`: a stream-ordered copy (the copy engine), or
    /// with `pull` (Q4_ASYNC_UP=2) a copy kernel on `s` that reads the mapped arena (no copy engine, so a small table
    /// does not queue behind a staging group copy). The arena is reused after the next sync of `s`.
    unsafe fn up<T: Copy>(&self, s: &Stream, pull: Option<&Kern>, dst: DevPtr, src: &[T]) -> Result<()> {
        let b = std::mem::size_of_val(src);
        if b == 0 {
            return Ok(());
        }
        let o = self.off.get().next_multiple_of(256);
        ensure!(o + b <= self.buf.len(), "pinned upload arena: {} + {b} bytes > {}", o, self.buf.len());
        unsafe {
            let p = (self.buf.as_ptr() as *mut u8).add(o);
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, p, b);
            if let Some(kn) = pull {
                ensure!(b % 4 == 0, "pinned pull: {b} bytes is not a multiple of 4");
                kn.copy2d(s, dst, 0, self.buf.dev().byte_add(o), 0, 1, b / 4)?;
            } else {
                s.memcpy_htod(dst, std::slice::from_raw_parts(p as *const T, src.len()))?;
            }
        }
        self.off.set(o + b);
        Ok(())
    }
}

pub(crate) struct Hc {
    norm: DeviceBuffer<f32>,
    down: Lin,
    up: Lin,
    inject: Option<Lin>,
}
impl Hc {
    fn load(ck: &Checkpoint, pre: &str, inject: bool) -> Result<Hc> {
        Ok(Hc {
            norm: vecf(ck, &format!("{pre}.hc_norm.weight"), true)?,
            down: Lin::one(ck, &format!("{pre}.input_mix_weight_down.weight"))?,
            up: Lin::one(ck, &format!("{pre}.input_mix_weight_up.weight"))?,
            inject: if inject { Some(Lin::one(ck, &format!("{pre}.block_inject_weight.weight"))?) } else { None },
        })
    }
    fn bytes(&self) -> usize {
        self.down.bytes() + self.up.bytes() + self.inject.as_ref().map_or(0, |l| l.bytes())
    }
}

pub(crate) struct Gdn {
    /// stacked [qkv ; z ; a ; b]
    proj: Lin,
    conv_w: DeviceBuffer<f32>,
    dt: DeviceBuffer<f32>,
    /// -exp(A_log)
    a: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    out: Lin,
    /// per slot: conv state [3][conv_dim], recurrent state [gv][128][128]
    pub(crate) conv_state: DeviceBuffer<f32>,
    pub(crate) ssm: DeviceBuffer<f32>,
    /// per slot: the projection rows of the last verify item [VMAX][gdn_proj] (commit replays conv + recurrence)
    pub(crate) vgp: DeviceBuffer<f32>,
}

pub(crate) struct Attn {
    /// stacked [q (with gates) ; k ; v]
    qkv: Lin,
    wo: Lin,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
    /// indexer: [q 4 x 128 ; k 128]
    iqk: Lin,
    iqn: DeviceBuffer<f32>,
    ikn: DeviceBuffer<f32>,
    /// per slot: K / V [ctx][n_kv][256] bf16, raw indexer keys [ctx][128], pooled keys [ctx / kp + 1][128]
    pub(crate) kc: DeviceBuffer<u16>,
    pub(crate) vc: DeviceBuffer<u16>,
    pub(crate) raw: DeviceBuffer<f32>,
    pub(crate) pooled: DeviceBuffer<u16>,
}

pub(crate) enum Mixer {
    Gdn(Gdn),
    Attn(Attn),
    /// Q4_TP: an attention layer whose heads are all on other ranks (this rank adds a zero partial)
    None,
}

pub(crate) struct Ffn {
    router: Lin,
    /// stacked [gate ; up]
    sh_gu: Lin,
    sh_down: Lin,
    sh_gate: Lin,
    pub(crate) ex: Ex,
}

/// Routed experts: NVFP4 (the trunk) or BF16 fused tensors (the MTP layer: gate_up [E][2F][D], down [E][D][F]).
pub(crate) enum Ex {
    Fp4(Experts),
    Bf16 { gu: DeviceBuffer<u16>, dn: DeviceBuffer<u16> },
}
impl Ex {
    fn bytes(&self) -> usize {
        match self {
            Ex::Fp4(e) => e.bytes(),
            Ex::Bf16 { gu, dn } => gu.bytes() + dn.bytes(),
        }
    }
}

/// The MTP (NextN) block: input fusion, one QSA layer (in `layers` after the trunk), its own mixer.
pub(crate) struct Mtp {
    fc_e: Lin,
    fc_h: Lin,
    ne: DeviceBuffer<f32>,
    nh: DeviceBuffer<f32>,
    head: Hc,
    /// per slot: the trunk streams of the slot's last position [hc_dim], of its last verify item's rows [VMAX][hc_dim]
    pub(crate) last: DeviceBuffer<f32>,
    vh: DeviceBuffer<f32>,
    /// the MTP layer's output streams of the last MTP run [rows][hc_dim] (chained drafts)
    out: DeviceBuffer<f32>,
    /// trunk streams of the last forward's rows [rows_max][hc_dim]
    hrows: DeviceBuffer<f32>,
    /// MTP entry inputs [rows_max][hc_dim] and their source row pointers
    mh: DeviceBuffer<f32>,
    mptr: DeviceBuffer<u64>,
}

pub(crate) struct Ple {
    key: Lin,
    value: Lin,
    nk: DeviceBuffer<f32>,
    nq: DeviceBuffer<f32>,
    nc: DeviceBuffer<f32>,
    conv_w: DeviceBuffer<f32>,
    pub(crate) table: PleTable,
    pub(crate) mult: Vec<u64>,
    pub(crate) off: Vec<u64>,
    pub(crate) vocab: Vec<u64>,
    /// per slot: conv history [(K-1) dil][hc_dim]
    pub(crate) hist: DeviceBuffer<f32>,
    /// per slot: the conv inputs of the last verify item [VMAX][hc_dim]
    pub(crate) vcn: DeviceBuffer<f32>,
}

pub(crate) struct Layer {
    hca: Hc,
    hcf: Hc,
    pub(crate) mix: Mixer,
    pub(crate) ffn: Ffn,
    pub(crate) ple: Option<Ple>,
}

/// Captured intermediate tensors (rows x n floats), in capture order.
#[derive(Default)]
pub struct Taps {
    pub on: bool,
    /// capture only these names (empty: all)
    pub only: Vec<String>,
    /// capture only these layer indices (empty: all)
    pub layers: Vec<i32>,
    pub list: Vec<(String, i32, usize, Vec<f32>)>,
}

/// A typed view into [`Work::arena`]. A layer runs either a GDN or an attention mixer, and the PLE block runs before the
/// mixer with the stream synced: those three scratch sets are never live together, so by default (Q4_WS_UNION=1) they
/// share one allocation the size of the largest set (Q4_WS_UNION=0: three sets side by side, the old footprint).
#[derive(Clone, Copy)]
struct View<T> {
    p: DevPtr,
    _t: std::marker::PhantomData<T>,
}

impl<T> View<T> {
    fn ptr(&self) -> DevPtr {
        self.p
    }
}

fn view<T>(base: DevPtr, off: usize) -> View<T> {
    View { p: base.add::<u8>(off), _t: std::marker::PhantomData }
}

/// Q4_MEM_T=1: the card's free memory at a load step (the active context's card).
/// Q4_MEM_T=1: memt at the start of the first `n` calls of a kind (shows what the previous call grew)
/// Q4_MEM_T >= 2: the per-step free-memory trace (stream syncs at every phase; steps run eager).
fn mem_trace() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("Q4_MEM_T").ok().and_then(|v| v.parse::<u32>().ok()).is_some_and(|v| v >= 2))
}

pub(crate) fn memt_first(k: usize, n: usize, label: &str) {
    static C: [std::sync::atomic::AtomicUsize; 4] = [const { std::sync::atomic::AtomicUsize::new(0) }; 4];
    if C[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < n {
        memt(label);
    }
}

pub(crate) fn memt(label: &str) {
    if std::env::var("Q4_MEM_T").ok().and_then(|v| v.parse::<u32>().ok()).is_some_and(|v| v >= 1) || fe_cuda::memlog::after_load() {
        if let Ok((f, _)) = fe_cuda::mem_info() {
            let rk = crate::tp::RANK.with(|c| c.get()).map_or(String::new(), |r| format!(" (Q4_TP rank {})", r.0));
            eprintln!("q4 mem{rk}: {label}: {} MiB free (stack {} B a thread)", f >> 20, fe_cuda::stack_limit().unwrap_or(0));
        }
    }
}

struct Work {
    /// the GDN, attention and PLE scratch of a layer (gp .. sel below are views into it)
    #[allow(dead_code)]
    arena: DeviceBuffer<u8>,
    /// bf16 activations for the prompt GEMM
    #[allow(dead_code)]
    xb: DeviceBuffer<u16>,
    res: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    lo: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    inj: DeviceBuffer<f32>,
    mixed: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    gp: View<f32>,
    conv: View<f32>,
    o: View<f32>,
    y: DeviceBuffer<f32>,
    aq: View<f32>,
    q: View<f32>,
    att: View<f32>,
    rl: DeviceBuffer<f32>,
    sgu: DeviceBuffer<f32>,
    sact: DeviceBuffer<f32>,
    sh: DeviceBuffer<f32>,
    glog: DeviceBuffer<f32>,
    moe: DeviceBuffer<f32>,
    emb: DeviceBuffer<f32>,
    ids_tok: DeviceBuffer<u32>,
    pidx: DeviceBuffer<u32>,
    pemb: DeviceBuffer<f32>,
    pkey: View<f32>,
    pval: View<f32>,
    pkn: View<f32>,
    pqn: View<f32>,
    pgated: View<f32>,
    pcn: View<f32>,
    iqk: View<f32>,
    iqv: View<f32>,
    score: View<f32>,
    sel: View<u32>,
    seln: DeviceBuffer<u32>,
    /// fe-q4f's QSA: groups [rows][top], count [rows] (-1 dense), attention merge parts
    qsel: DeviceBuffer<u32>,
    qnsel: DeviceBuffer<i32>,
    /// prompt-kind hc mix: 1 / rms of each stream group [rows][hc]
    hinv: DeviceBuffer<f32>,
    /// prompt-kind hc: the silu'd down columns as bf16 for fe-q4f's fused up + mix
    lob: DeviceBuffer<u16>,
    /// argmax ids of the logit rows
    amax: DeviceBuffer<u32>,
    /// Q4_ARGMAX2 (default on; 0 = the one-block-a-row q4_argmax): the two-pass argmax (fe-q4f q4f_argmax_part / _fin, about 256 blocks) and its scratch
    amax2: bool,
    apv: DeviceBuffer<f32>,
    api: DeviceBuffer<u32>,
    qpart: DeviceBuffer<f32>,
    eids: DeviceBuffer<i32>,
    ewts: DeviceBuffer<f32>,
    qc: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
    eh: DeviceBuffer<f32>,
    ac: DeviceBuffer<u8>,
    as_: DeviceBuffer<u8>,
    ey: DeviceBuffer<f32>,
    lrows: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
}

/// One item of a forward: rows r0 .. r0 + n of the step belong to slot `slot`, positions pos0 ..
#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub slot: usize,
    pub r0: usize,
    pub n: usize,
    pub pos0: usize,
    /// verify rows: recurrent / conv states are read, not written, until commit
    pub ro: bool,
}

/// Prompt-kind grouped MoE buffers (rows grouped by expert, 128-row segments).
pub(crate) struct PfBufs {
    nd_max: usize,
    src: DeviceBuffer<u32>,
    g1: DeviceBuffer<f32>,
    g2: DeviceBuffer<f32>,
    dest: DeviceBuffer<i32>,
    c1: View<u8>,
    s1: View<u8>,
    h: View<u16>,
    c2: View<u8>,
    s2: View<u8>,
    y: View<u16>,
    /// BF16 experts (MTP layer): gathered rows bf16 [nd][d], gate|up f32 [nd][2f], act bf16 [nd][f], out f32 [nd][d]
    xg: View<u16>,
    hf: View<f32>,
    ag: View<u16>,
    yf: View<f32>,
    /// grouped GEMM tiles (expert, row0, rows) a 128-row tile
    tiles: DeviceBuffer<u32>,
}

/// Most rows a verify item may have (1 + drafts).
pub const VMAX: usize = 8;

/// One card's side of a model split over several cards (Q4_GPUS): its kernels, stream, workspaces and rope tables.
/// The active card's side lives in the Model's own fields; the others wait in `Model::devs` and `to_dev` swaps them in.
pub(crate) struct DevSide {
    s: Stream,
    w: Work,
    wss: Vec<fe_q4f::Ws>,
    pfb: Option<PfBufs>,
    aux: Vec<(Stream, fe_cuda::Event)>,
    ev_fork: fe_cuda::Event,
    wsp: Option<fe_q4f::WsP>,
    rope_cs: DeviceBuffer<f32>,
    rope_sn: DeviceBuffer<f32>,
    /// Q4_GDN_OVL: this card's replay stream, its event and conv rows
    rs: Stream,
    rev: fe_cuda::Event,
    rconv: DeviceBuffer<f32>,
    // field order is drop order: the kernel modules after the streams and buffers
    kn: Kern,
    pfk: Option<fe_fp4::Kernels>,
}

/// Q4_TP_SKEW: the second half's side (swapped in by Model::skew_swap): its card side (stream, workspace, kernels), its
/// pending hc combine, its pinned upload arena and its exchange regions; ev orders the halves (the first half's mixer
/// of a layer before the second half's).
pub(crate) struct Skew {
    side: DevSide,
    comb: bool,
    pin: Option<PinUp>,
    bases: [DevPtr; 3],
    ev: fe_cuda::Event,
    rows: usize,
}

/// Q4_SPLIT=a,b,..: the first trunk layer of cards 1, 2, ..; default: even by weight, with the last card's share
/// lowered by ~5 layers for the head, the MTP layer and the DFlash2 drafter it also holds.
fn layer_split(nl: usize, nd: usize) -> Result<Vec<usize>> {
    let cuts: Vec<usize> = match std::env::var("Q4_SPLIT") {
        Ok(v) if nd > 1 => v.split(',').map(|x| x.trim().parse::<usize>()).collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow::anyhow!("Q4_SPLIT: comma-separated layer numbers, not '{v}'"))?,
        _ => {
            let per = (nl as f64 + 5.0) / nd as f64;
            (1..nd).map(|i| ((per * i as f64).round() as usize).min(nl)).collect()
        }
    };
    ensure!(cuts.len() + 1 == nd && cuts.windows(2).all(|w| w[0] <= w[1]) && cuts.iter().all(|&x| x >= 1 && x <= nl),
        "Q4_SPLIT: {} cut(s) {cuts:?} for {nd} card(s) and {nl} layers", cuts.len());
    Ok((0..nl).map(|l| cuts.iter().filter(|&&x| x <= l).count()).collect())
}

pub struct Model {
    /// Q4_TP (tp.rs): this rank slice and exchange; on rank 0 also the worker ranks (dropped first: they stop before
    /// the exchange memory goes)
    pub(crate) tp: Option<Box<crate::tp::Tp>>,
    pub c: Config,
    pub s: Stream,
    pub(crate) embed: TokEmbed,
    pub(crate) layers: Vec<Layer>,
    /// trunk layers loaded (the MTP layer, when present, is layers[n_trunk])
    pub n_trunk: usize,
    pub(crate) mtp: Option<Mtp>,
    ids_only: bool,
    /// with `ids_only`: logit rows (indices into logit_rows) whose logits are copied to the host too (the server: the
    /// sampled requests' rows); taken by the next trunk logits_out, the copies land in `last_logits`
    copy_rows: Vec<usize>,
    last_logits: Vec<f32>,
    /// Q4_LMSCREEN: the certified lm_head screen (fe_q4f::LmScreen, on card lms_dev) for greedy steps with no logit
    /// copies and <= LMS_ROWS logit rows; lms_now: this step's head runs it (part of the graph key)
    pub(crate) lms: Option<fe_q4f::LmScreen>,
    pub(crate) lms_dev: usize,
    lms_now: bool,
    lms_st: LmsStats,
    /// prompt kind: the after-attention hc combine waits for the next mix's norm (fused)
    comb_pending: std::cell::Cell<bool>,
    /// greedy MTP drafts (mtp_draft_ids) score only the first draft_vocab tokens (Q4_DRAFT_VOCAB, default 32768; draft-only, verify keeps exact output)
    pub draft_vocab: usize,
    /// fe-q4f's prompt MoE workspace (Q4_PF_MOE=q4f)
    wsp: Option<fe_q4f::WsP>,
    last_ids: Vec<u32>,
    /// rope cos / sin of every position [ctx][n_rot / 2] (rope_tables' values)
    rope_cs: DeviceBuffer<f32>,
    rope_sn: DeviceBuffer<f32>,
    /// fe-q4f scratch, one per 32-row block of the workspace
    pub(crate) wss: Vec<fe_q4f::Ws>,
    /// side streams for the per-expert prompt GEMMs (one expert's GEMM fills only a few SMs): fork / join events
    pub(crate) aux: Vec<(Stream, fe_cuda::Event)>,
    pub(crate) ev_fork: fe_cuda::Event,
    pub(crate) pfb: Option<PfBufs>,
    /// MTP entries written per slot (MTP KV positions 0 .. mtp_len)
    pub mtp_len: Vec<usize>,
    /// keep the MTP layer's cache caught up in every forward (on when the MTP block is loaded)
    pub mtp_on: bool,
    /// when Some: the MTP catch-up also computes the logits of its entries and appends them here (oracle dumps)
    pub mtp_collect: Option<Vec<f32>>,
    /// Q4_PROF=1: wall seconds and calls per forward section (each section ends with a sync)
    pub prof: Option<std::collections::BTreeMap<&'static str, (f64, usize)>>,
    /// when Some((from, map)): QSA selections of query positions >= from, per trunk layer: (position, groups sorted,
    /// padded with -1) (oracle dumps)
    pub idx_cap: Option<(usize, std::collections::BTreeMap<usize, Vec<(u32, Vec<i32>)>>)>,
    head: Hc,
    pub(crate) lm_head: Lin,
    w: Work,
    pub(crate) cur: usize,
    pub ldev: Vec<usize>,
    pub rows_max: usize,
    pub logit_rows_max: usize,
    /// positions of a slot's raw indexer key ring (a multiple of kpool; ctx without the ring)
    pub rring: usize,
    pub ctx: usize,
    pub slots: usize,
    /// tokens of each slot (positions 0 .. len)
    pub tokens: Vec<Vec<u32>>,
    /// rows of each slot's last verify item (until commit)
    pub pending: Vec<Vec<u32>>,
    pub taps: Taps,
    pub weight_bytes: usize,
    /// Q4_RESIDENT (Recipe B): the CPU experts' executor and mailbox
    pub(crate) cpu: Option<crate::cpumoe::CpuSide>,
    /// Q4_STAGE=1 (Recipe B): prompt pieces run their CPU experts on the card (stage.rs)
    pub(crate) stage: Option<crate::stage::Stage>,
    /// prompt path, pinned host memory for stream-ordered copies (no context-wide syncs): the small per-layer tables
    /// (arena, reset each layer), the CPU pool's x download (own stream + event) and its y upload
    pin: Option<PinUp>,
    xpin: Option<(fe_cuda::HostBuffer<f32>, Stream, fe_cuda::Event)>,
    ypin: Option<fe_cuda::HostBuffer<u16>>,
    /// this layer's x download is queued on xpin's stream (ffn), for moe_pf
    x_queued: bool,
    /// Q4_LAYER_T (diagnostics, prompt pieces): events + host instants per layer, printed at the next router sync
    lt: Option<LayerT>,
    /// Q4_STAGE_ADAPT: events around the staged groups and the pool's (ms, items) and the cut, read at the next router
    /// sync
    adapt_ev: Option<(fe_cuda::Event, fe_cuda::Event)>,
    adapt_pend: Option<(f64, usize, usize)>,
    /// paged K / V (Q4_KV_PAGED / Q4_KV_PAGES; None = cells at slot * ctx)
    pub(crate) kv: Option<crate::kvpool::KvPool>,
    /// PLE rows of the step (host hashes of the token history; graph mode uploads them before the first span)
    ple_idx: Vec<u32>,
    /// Q4_GRAPH=1: CUDA graphs of the decode / verify step spans
    pub graphs: StepGraphs,
    /// Q4_GDN_PRE: a 1-row verify item (always kept) writes the GDN / PLE states in the forward, so its commit skips
    /// the replay (default on); per slot: the pending item was run that way
    gdn_pre: bool,
    pre: Vec<bool>,
    /// Q4_GDN_OVL: the commit replay runs on its own stream (conv rows into rconv), overlapping the drafter's context
    /// write and drafts (default on); every user of the states joins it first (rpend: a replay not yet joined)
    gdn_ovl: bool,
    /// the active card's replay stream, event and conv rows (swapped with the card's side like `s`)
    rs: Stream,
    rev: fe_cuda::Event,
    rconv: DeviceBuffer<f32>,
    /// per card: a replay on that card's stream not yet joined by its main stream
    rpend: Vec<bool>,
    /// Q4_REPLAY_LAY (default on, one card, fe-q4f kernels): the commit replay of all GDN layers in two launches; its
    /// layer table (8 addresses a layer) and per-layer conv rows, made at the first commit
    rlay: Option<(DeviceBuffer<u64>, DeviceBuffer<f32>, usize)>,
    /// Q4_TP_SKEW: the second half's side; skew_now: this step runs skewed (rank 0 decides, the workers get it in
    /// skew_req)
    pub(crate) skew: Option<Box<Skew>>,
    skew_now: bool,
    skew_req: Option<bool>,
    /// PLE gather source of the step (table, ids): set by ple_upload, read by ple_dev
    ple_src: (DevPtr, DevPtr),
    // Field order is drop order. The CUDA graphs hold kernels of these modules and the context holds everything: graphs,
    // streams and buffers drop first, then the drafter and the other cards (their own modules last), then kn / pfk, then
    // the card contexts (cus) and cu.
    /// DFlash2 drafter (dflash.rs): None unless loaded
    pub(crate) dfl: Option<Box<crate::dflash::Dflash>>,
    /// Q4_GPUS: the inactive cards' sides (None at the active card), the active card, each layer's card (trunk, then
    /// the MTP layer; the head, lm_head, MTP and DFlash2 drafter live on the last card)
    pub(crate) devs: Vec<Option<DevSide>>,
    pub kn: Kern,
    /// fe-fp4's block-scaled GEMMs + buffers for the prompt-kind MoE (None: Q4_PF_MOE=0)
    pub(crate) pfk: Option<fe_fp4::Kernels>,
    /// every card's context (cus[0] = cu); dropped after the graphs, replay streams and every buffer (a CUDA graph or
    /// buffer of a card whose context is already released crashes at exit)
    pub cus: Vec<Arc<fe_cuda::Context>>,
    /// last: dropped after every buffer
    pub cu: std::sync::Arc<fe_cuda::Context>,
}

/// What a span of the step does: eager launches, capture into a new graph, or replay of a cached graph.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Span {
    Eager,
    Capture,
    Replay,
}

/// CUDA graphs of decode / verify steps (Q4_GRAPH, default on; 0 = eager). A step is cut into spans at the
/// position-dependent attention launches (attn_prep, the QSA selection, the attention itself), which stay eager;
/// every span between them is one graph, keyed by the step layout (per lane: slot, first row, rows, verify) and the
/// logit rows. A key is captured on its second sighting (LRU cap Q4_GRAPH_MAX, default 512 graphs); first
/// sightings and prompt / tap / profile / host-QSA steps run eager. Same kernels and arguments either way.
pub struct StepGraphs {
    on: bool,
    max: usize,
    map: HashMap<u64, (fe_cuda::Graph, u64)>,
    seen: std::collections::HashSet<u64>,
    tick: u64,
    capturing: bool,
    pub replays: u64,
    pub captures: u64,
    pub eager: u64,
}

impl StepGraphs {
    fn new() -> StepGraphs {
        StepGraphs { on: env_flag("Q4_GRAPH", true),
            max: std::env::var("Q4_GRAPH_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(512).max(16),
            map: HashMap::new(), seen: Default::default(), tick: 0, capturing: false, replays: 0, captures: 0, eager: 0 }
    }
    /// Graphs cached now.
    pub fn len(&self) -> usize {
        self.map.len()
    }
    /// One line: span opens by outcome and the replay share.
    pub fn stats(&self) -> String {
        let tot = (self.replays + self.captures + self.eager).max(1);
        format!("q4 graphs: {} spans replayed, {} captured, {} eager (first sighting): replay {:.1}%; {} graphs cached",
            self.replays, self.captures, self.eager, 100.0 * self.replays as f64 / tot as f64, self.map.len())
    }
}

impl Drop for StepGraphs {
    fn drop(&mut self) {
        if self.on && self.replays + self.captures + self.eager > 0 {
            eprintln!("{}", self.stats());
        }
    }
}

/// Q4_LMSCREEN counters: one stderr line every Q4_LMSCREEN_LOG screened steps (default 1000; 0 = never).
#[derive(Default)]
struct LmsStats {
    steps: u64,
    rows: u64,
    fall: u64,
    over: u64,
    err: u64,
    max: u32,
    recent: Vec<u32>,
}

impl LmsStats {
    fn note(&mut self, nl: usize, cnt: u32, err: u32, cap: u32, ok: bool) {
        self.steps += 1;
        self.rows += nl as u64;
        self.fall += (!ok) as u64;
        self.over += (cnt > cap) as u64;
        self.err += (err != 0) as u64;
        self.max = self.max.max(cnt);
        self.recent.push(cnt);
        let every: usize = std::env::var("Q4_LMSCREEN_LOG").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
        if every > 0 && self.recent.len() >= every {
            let mut v = std::mem::take(&mut self.recent);
            v.sort_unstable();
            let q = |f: f64| v[((v.len() - 1) as f64 * f).round() as usize];
            eprintln!("q4 lmscreen: {} steps ({} rows), not certified {} (over cap {}, non-finite {}); candidates a step over the \
                last {}: median {} p90 {} p99 {} max {}; all-time max {}", self.steps, self.rows, self.fall, self.over, self.err,
                v.len(), q(0.5), q(0.9), q(0.99), v[v.len() - 1], self.max);
        }
    }
}

pub(crate) fn env_flag(k: &str, d: bool) -> bool {
    std::env::var(k).map(|v| v != "0").unwrap_or(d)
}

/// Recipe B: the experts of each trunk layer kept on the cards, and the placement of the others.
/// Q4_CPU_EXPERTS=<fe-q4cpu placement json> ({"layers": L, "node": [L * 256], -1 = card}); or Q4_RESIDENT=n (a test
/// form: experts 0..n on the cards in every layer, the rest on the CPU).
fn resident_lists(nl: usize, ne: usize) -> Result<Option<(Vec<Vec<usize>>, Option<crate::cpumoe::Placement>)>> {
    if let Ok(p) = std::env::var("Q4_CPU_EXPERTS") {
        if !p.is_empty() && p != "0" {
            let place = crate::cpumoe::Placement::load(std::path::Path::new(&p))?;
            ensure!(place.layers == nl, "Q4_CPU_EXPERTS {p}: {} layers, the model loads {nl}", place.layers);
            let lists: Vec<Vec<usize>> = (0..nl).map(|l| place.resident(l)).collect();
            ensure!(lists.iter().all(|r| !r.is_empty()), "Q4_CPU_EXPERTS {p}: every layer needs one card expert");
            return Ok(Some((lists, Some(place))));
        }
    }
    let Ok(v) = std::env::var("Q4_RESIDENT") else { return Ok(None) };
    if v.is_empty() || v == "all" {
        return Ok(None);
    }
    let n: usize = v.parse().map_err(|_| anyhow::anyhow!("Q4_RESIDENT={v}: a number (or Q4_CPU_EXPERTS=<placement json>)"))?;
    ensure!(n >= 1 && n <= ne, "Q4_RESIDENT={n}: 1..={ne}");
    Ok(Some((vec![(0..n).collect(); nl], None)))
}

impl Model {
    pub fn load(dir: &std::path::Path, slots: usize, ctx: usize, rows_max: usize, logit_rows_max: usize) -> Result<Model> {
        Self::load_with(dir, slots, ctx, rows_max, logit_rows_max, None)
    }

    /// [`Model::load`] with the MTP block forced on or off (`None` = Q4_MTP, default on). A server drafting with
    /// DFlash2 alone passes `Some(false)`: no MTP weights, no MTP buffers, no BF16-MoE prompt buffers on any card.
    pub fn load_with(dir: &std::path::Path, slots: usize, ctx: usize, rows_max: usize, logit_rows_max: usize,
        mtp: Option<bool>) -> Result<Model> {
        // Q4_TP=n (tp.rs): rank 0 (this thread) starts ranks 1 .. n on their own threads first; a rank loads one card
        let tpr = crate::tp::RANK.with(|c| c.get());
        if tpr.is_none() && crate::tp::ranks() > 1 {
            return Self::load_tp(dir, slots, ctx, rows_max, logit_rows_max);
        }
        let mtp = if tpr.is_some() { Some(false) } else { mtp };
        // Q4_GPUS=a,b,..: the cards (CUDA ordinals) the layers are split over, in layer order [0]
        let gpus: Vec<i32> = match std::env::var("Q4_GPUS") {
            Ok(v) => v.split(',').map(|x| x.trim().parse::<i32>()).collect::<std::result::Result<_, _>>()
                .map_err(|_| anyhow::anyhow!("Q4_GPUS: comma-separated CUDA ordinals, not '{v}'"))?,
            Err(_) => vec![0],
        };
        ensure!(!gpus.is_empty(), "Q4_GPUS: no cards");
        // Q4_TP: a rank on a card an earlier rank also uses gets a context of its own (development runs on one card:
        // the engine's context-wide synchronisations must not wait for another rank's exchange)
        let (gpus, private) = match tpr {
            Some((r, n, ..)) => {
                ensure!(gpus.len() == n, "Q4_TP={n}: Q4_GPUS must list {n} cards (one a rank), not {gpus:?}");
                (vec![gpus[r]], gpus[..r].contains(&gpus[r]))
            }
            None => (gpus, false),
        };
        let cus: Vec<Arc<fe_cuda::Context>> = gpus.iter().map(|&g| Ok(if private { fe_cuda::Context::new_private(g)? }
            else { fe_cuda::Context::new(g)? })).collect::<Result<_>>()?;
        let nd = cus.len();
        let mut peers = vec![];
        for a in 0..nd {
            for b in 0..nd {
                if a != b && cus[a].enable_peer(&cus[b]).is_ok() {
                    peers.push((a, b));
                }
            }
        }
        cus[0].bind()?;
        let cu = cus[0].clone();
        let mut c = Config::load(dir)?;
        // Q4_TP: the rank config holds its own GDN heads / attention heads (every size below follows it), cg the model
        let cg = c.clone();
        let tsl = match tpr {
            Some((r, n, ..)) => Some(crate::tp::Slice::new(r, n, cg.gk, cg.n_head, cg.n_kv, cg.vocab)?),
            None => None,
        };
        if let Some(sl) = tsl {
            c.gk = sl.k1 - sl.k0;
            c.gv = c.gk * (cg.gv / cg.gk);
            c.n_head = cg.n_head / cg.n_kv;
            c.n_kv = 1;
            let na = (0..cg.n_layer).filter(|&l| cg.is_attn(l)).count();
            let held: Vec<String> = (0..na).filter_map(|a| sl.attn(a).map(|(_, _, kv)| format!("{a}:{kv}"))).collect();
            eprintln!("q4: Q4_TP rank {} of {}: GDN key heads {}..{}, attention layer:KV group {}, vocabulary {}..{}", sl.rank, sl.n,
                sl.k0, sl.k1, held.join(" "), sl.v0, sl.v1);
        }
        let ck = Checkpoint::open(dir).with_context(|| format!("checkpoint {}", dir.display()))?;
        for (i, x) in cus.iter().enumerate() {
            eprintln!("q4: card {i} (CUDA {}): {} ({} SMs)", gpus[i], x.name(), x.sm_count()?);
        }
        if nd > 1 {
            eprintln!("q4: {} cards, peer access {:?} (others copy through the host)", nd, peers);
        }
        eprintln!("q4: {} tensors", ck.tensors.len());
        let ctx = ctx.next_multiple_of(c.kpool);
        let t0 = std::time::Instant::now();
        let lm = "model.language_model";
        // embedding rows a gather may ask for: a forward's rows, or a DFlash2 block per slot
        // several cards: the embedding is read by the first card (trunk) and the last (MTP, DFlash2): host RAM
        let embed = TokEmbed::load(crate::weights::read_bf16(&ck, &format!("{lm}.embed_tokens.weight"))?, c.d,
            rows_max.max(slots * 8), nd > 1)?;
        let mut wb = embed.bytes();
        let mut layers = vec![];
        // Q4_LAYERS=n: load only the first n layers (partial-load tests; the logits are then meaningless)
        let nl = std::env::var("Q4_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(c.n_layer).min(c.n_layer);
        let mut ldev = layer_split(nl, nd)?;
        if nd > 1 {
            let span = |d: usize| { let v: Vec<usize> = (0..nl).filter(|&l| ldev[l] == d).collect(); (v.first().copied(), v.last().copied()) };
            for d in 0..nd {
                eprintln!("q4: card {d}: layers {:?}{}", span(d), if d + 1 == nd { " + head, MTP, drafter" } else { "" });
            }
        }
        let resident = resident_lists(nl, c.n_expert)?;
        ensure!(tsl.is_none() || resident.is_none(), "Q4_TP and Q4_RESIDENT together");
        // Q4_TP: rank r holds the routed experts e % n == r (the others map to 1024 + e and are skipped)
        let tp_ex: Option<Vec<usize>> = tsl.map(|sl| (0..c.n_expert).filter(|e| e % sl.n == sl.rank).collect());
        // raw indexer keys: only the groups a forward can still pool are read (its rows + the open group before them),
        // so a ring of rows_max + kpool positions a slot; Q4_RAW_RING=0: the whole context (the old layout)
        let rring = if env_flag("Q4_RAW_RING", true) { (rows_max + c.kpool).next_multiple_of(c.kpool).min(ctx) } else { ctx };
        // K / V cells of every attention layer: slots x ctx, or the paged pool (crate::kvpool)
        let mut kvplan = crate::kvpool::Plan::from_env(slots, ctx)?;
        // Q4_KV_PAGES=auto: the pools are allocated after the load, from the memory left (below)
        let kv_auto = std::env::var("Q4_KV_PAGES").is_ok_and(|v| v.trim() == "auto");
        let kv_cells = if kv_auto { 0 } else { kvplan.map_or(slots * ctx, |p| p.cells()) };
        let load_one = |p: String, il: usize, wb: &mut usize| -> Result<Layer> {
            let hca = Hc::load(&ck, &format!("{p}.attn_hyper_connection"), true)?;
            let hcf = Hc::load(&ck, &format!("{p}.mlp_hyper_connection"), true)?;
            *wb += hca.bytes() + hcf.bytes();
            // Q4_TP: this layer's attention heads on this rank (by its index among the attention layers)
            let ta = tsl.map(|sl| sl.attn((0..il).filter(|&x| c.is_attn(x)).count()));
            let mix = if c.is_attn(il) && ta.is_some_and(|a| a.is_none()) {
                Mixer::None
            } else if c.is_attn(il) {
                let a = format!("{p}.self_attn");
                let kvd = c.n_kv * c.head_dim;
                let (qn, kn, vn, on) = (format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight"),
                    format!("{a}.o_proj.weight"));
                // Q4_TP: heads h0..h1 (q | gate rows of each head) with their KV head, o_proj input columns of those heads
                let (qkv, wo) = match ta.flatten() {
                    Some((h0, h1, kv)) => {
                        let hd = c.head_dim;
                        (Lin::stacked(&ck, &[(&qn, Some((h0 * 2 * hd, h1 * 2 * hd))), (&kn, Some((kv * hd, (kv + 1) * hd))),
                            (&vn, Some((kv * hd, (kv + 1) * hd)))])?, Lin::cols(&ck, &on, h0 * hd, h1 * hd)?)
                    }
                    None => (Lin::stacked(&ck, &[(&qn, None), (&kn, None), (&vn, None)])?, Lin::one(&ck, &on)?),
                };
                let at = Attn {
                    qkv,
                    wo,
                    qn: vecf(&ck, &format!("{a}.q_norm.weight"), true)?,
                    kn: vecf(&ck, &format!("{a}.k_norm.weight"), true)?,
                    iqk: Lin::one(&ck, &format!("{a}.indexer.index_qk_proj.weight"))?,
                    iqn: vecf(&ck, &format!("{a}.indexer.q_layernorm.weight"), true)?,
                    ikn: vecf(&ck, &format!("{a}.indexer.k_layernorm.weight"), true)?,
                    kc: DeviceBuffer::zeroed((kv_cells * kvd).max(1))?,
                    vc: DeviceBuffer::zeroed((kv_cells * kvd).max(1))?,
                    raw: DeviceBuffer::zeroed(slots * rring * c.idx_dim)?,
                    pooled: DeviceBuffer::zeroed(slots * (ctx / c.kpool + 1) * c.idx_dim)?,
                };
                ensure!(at.qkv.n == 2 * c.n_head * c.head_dim + 2 * kvd && at.iqk.n == (c.idx_heads + 1) * c.idx_dim,
                    "{a}: projection sizes");
                *wb += at.qkv.bytes() + at.wo.bytes() + at.iqk.bytes();
                Mixer::Attn(at)
            } else {
                let g = format!("{p}.linear_attn");
                // Q4_TP: key heads k0..k1 and their value heads v0..v1 (value head h reads key head h / (gv / gk)): the
                // q / k / v conv channels of those heads, z / a / b rows, A / dt, out_proj input columns (all heads: the
                // full ranges, the same values as before)
                let (hk, rv) = (cg.ghd, cg.gv / cg.gk);
                let (k0, k1) = tsl.map_or((0, cg.gk), |sl| (sl.k0, sl.k1));
                let (v0, v1) = (k0 * rv, k1 * rv);
                let chans = [(k0 * hk, k1 * hk), ((cg.gk + k0) * hk, (cg.gk + k1) * hk), ((2 * cg.gk + v0) * hk, (2 * cg.gk + v1) * hk)];
                let a_log = read_f32(&ck, &format!("{g}.A_log"))?;
                let a: Vec<f32> = a_log[v0..v1].iter().map(|v| -v.exp()).collect();
                let (pq, pz, pa, pb) = (format!("{g}.in_proj_qkv.weight"), format!("{g}.in_proj_z.weight"), format!("{g}.in_proj_a.weight"),
                    format!("{g}.in_proj_b.weight"));
                let proj = if tsl.is_some() {
                    Lin::stacked(&ck, &[(&pq, Some(chans[0])), (&pq, Some(chans[1])), (&pq, Some(chans[2])), (&pz, Some((v0 * hk, v1 * hk))),
                        (&pa, Some((v0, v1))), (&pb, Some((v0, v1)))])?
                } else {
                    Lin::stacked(&ck, &[(&pq, None), (&pz, None), (&pa, None), (&pb, None)])?
                };
                let conv_full = read_f32(&ck, &format!("{g}.conv1d.weight"))?;
                let kk = conv_full.len() / (2 * cg.gk * hk + cg.gv * hk);
                let conv: Vec<f32> = chans.iter().flat_map(|&(a, b)| conv_full[a * kk..b * kk].iter().copied()).collect();
                let dt = read_f32(&ck, &format!("{g}.dt_bias"))?;
                let nw = read_f32(&ck, &format!("{g}.norm.weight"))?;
                let nw = if nw.len() == cg.gv * hk { nw[v0 * hk..v1 * hk].to_vec() } else { nw };
                let gd = Gdn {
                    proj,
                    conv_w: DeviceBuffer::from_slice(&conv)?,
                    dt: DeviceBuffer::from_slice(&dt[v0..v1])?,
                    a: DeviceBuffer::from_slice(&a)?,
                    norm: DeviceBuffer::from_slice(&nw)?,
                    out: if tsl.is_some() { Lin::cols(&ck, &format!("{g}.out_proj.weight"), v0 * hk, v1 * hk)? }
                        else { Lin::one(&ck, &format!("{g}.out_proj.weight"))? },
                    conv_state: DeviceBuffer::zeroed(slots * (c.conv_k - 1) * c.conv_dim())?,
                    ssm: DeviceBuffer::zeroed(slots * c.gv * c.ghd * c.ghd)?,
                    vgp: DeviceBuffer::zeroed(slots * VMAX * c.gdn_proj())?,
                };
                ensure!(gd.proj.n == c.gdn_proj() && gd.conv_w.len() == c.conv_dim() * c.conv_k && a.len() == c.gv,
                    "{g}: GDN sizes");
                *wb += gd.proj.bytes() + gd.out.bytes();
                Mixer::Gdn(gd)
            };
            let m = format!("{p}.mlp");
            let ffn = Ffn {
                router: Lin::one(&ck, &format!("{m}.gate.weight"))?,
                sh_gu: Lin::stacked(&ck, &[(&format!("{m}.shared_expert.gate_proj.weight"), None),
                    (&format!("{m}.shared_expert.up_proj.weight"), None)])?,
                sh_down: Lin::one(&ck, &format!("{m}.shared_expert.down_proj.weight"))?,
                sh_gate: Lin::one(&ck, &format!("{m}.shared_expert_gate.weight"))?,
                ex: if ck.has(&format!("{m}.experts.gate_up_proj")) {
                    Ex::Bf16 {
                        gu: DeviceBuffer::from_slice(&crate::weights::read_bf16(&ck, &format!("{m}.experts.gate_up_proj"))?)?,
                        dn: DeviceBuffer::from_slice(&crate::weights::read_bf16(&ck, &format!("{m}.experts.down_proj"))?)?,
                    }
                } else {
                    Ex::Fp4(Experts::load(&ck, &format!("{m}.experts"), c.n_expert, c.d, c.ff,
                        resident.as_ref().and_then(|v| v.0.get(il)).map(|x| x.as_slice()).or(tp_ex.as_deref()))?)
                },
            };
            *wb += ffn.router.bytes() + ffn.sh_gu.bytes() + ffn.sh_down.bytes() + ffn.sh_gate.bytes() + ffn.ex.bytes();
            let ple = if il == c.ple_layer && !env_flag("Q4_NO_PLE", false) {
                let q = format!("{p}.ple");
                let pe = format!("{q}.ple_embedding");
                let table = PleTable::load(&ck, &format!("{pe}.ngram_embedding"), rows_max * c.ple_heads())?;
                let pl = Ple {
                    key: Lin::one(&ck, &format!("{q}.key_proj.weight"))?,
                    value: Lin::one(&ck, &format!("{q}.value_proj.weight"))?,
                    nk: vecf(&ck, &format!("{q}.norm_key.weight"), true)?,
                    nq: vecf(&ck, &format!("{q}.norm_query.weight"), true)?,
                    nc: vecf(&ck, &format!("{q}.norm_conv.weight"), true)?,
                    conv_w: vecf(&ck, &format!("{q}.conv1d.weight"), false)?,
                    mult: read_i64(&ck, &format!("{pe}.layer_multipliers"))?.iter().map(|&v| v as u64).collect(),
                    off: read_i64(&ck, &format!("{pe}.ngram_heads_offsets"))?.iter().map(|&v| v as u64).collect(),
                    vocab: read_i64(&ck, &format!("{pe}.ngram_heads_vocab_sizes"))?.iter().map(|&v| v as u64).collect(),
                    hist: DeviceBuffer::zeroed(slots * (c.ple_conv - 1) * c.ngram * c.hc_dim())?,
                    vcn: DeviceBuffer::zeroed(slots * VMAX * c.hc_dim())?,
                    table,
                };
                ensure!(pl.mult.len() == c.ngram && pl.off.len() == c.ple_heads() && pl.vocab.len() == c.ple_heads()
                    && pl.table.dd * c.ple_heads() == c.ple_dim && pl.key.n == c.hc_dim() && pl.value.n == c.d,
                    "PLE sizes");
                let last = c.ple_heads() - 1;
                ensure!((pl.off[last] + pl.vocab[last]) as usize <= pl.table.rows, "PLE table rows");
                *wb += pl.key.bytes() + pl.value.bytes() + if pl.table.host.is_some() { 0 } else { pl.table.buf.bytes() };
                eprintln!("q4: PLE table {} rows x {} fp8 ({:.1} GB, {}), scale {}", pl.table.rows, pl.table.dd,
                    (pl.table.rows * pl.table.dd) as f64 / 1e9, if pl.table.host.is_some() { "host RAM, CPU row gather" } else { "on the card" },
                    pl.table.scale);
                Some(pl)
            } else {
                None
            };
            Ok(Layer { hca, hcf, mix, ffn, ple })
        };
        for il in 0..nl {
            cus[ldev[il]].bind()?;
            layers.push(load_one(format!("{lm}.layers.{il}"), il, &mut wb)?);
            if il % 8 == 7 {
                eprintln!("q4: loaded layers 0..={il} ({:.1} s, {:.1} GB)", t0.elapsed().as_secs_f32(), wb as f64 / 1e9);
            }
        }
        let n_trunk = layers.len();
        cus[nd - 1].bind()?;
        ldev.push(nd - 1);
        let mtp = if c.mtp_layers > 0 && ck.has("mtp.fc_embedding.weight") && mtp.unwrap_or_else(|| env_flag("Q4_MTP", true)) {
            layers.push(load_one("mtp.layers.0".into(), c.n_layer, &mut wb)?);
            let m = Mtp {
                fc_e: Lin::one(&ck, "mtp.fc_embedding.weight")?,
                fc_h: Lin::one(&ck, "mtp.fc_hidden.weight")?,
                ne: vecf(&ck, "mtp.pre_fc_norm_embedding.weight", true)?,
                nh: vecf(&ck, "mtp.pre_fc_norm_hidden.weight", true)?,
                head: Hc::load(&ck, "mtp.hyper_connection_mixer", false)?,
                last: DeviceBuffer::zeroed(slots * c.hc_dim())?,
                vh: DeviceBuffer::zeroed(slots * VMAX * c.hc_dim())?,
                out: DeviceBuffer::zeroed(rows_max * c.hc_dim())?,
                hrows: DeviceBuffer::zeroed(rows_max * c.hc_dim())?,
                mh: DeviceBuffer::zeroed(rows_max * c.hc_dim())?,
                mptr: DeviceBuffer::zeroed(rows_max)?,
            };
            ensure!(m.nh.len() == c.hc_dim() && m.fc_h.k == c.d, "MTP sizes");
            wb += m.fc_e.bytes() + m.fc_h.bytes() + m.head.bytes();
            eprintln!("q4: MTP block loaded");
            Some(m)
        } else {
            None
        };
        let head = Hc::load(&ck, &format!("{lm}.hyper_connection_mixer"), false)?;
        // Q4_TP: ranks 1 .. n hold their vocabulary rows; rank 0 the whole lm_head (its rows 0 .. v1 are its slice, the
        // rest feeds the DFlash2 drafter)
        let lm_head = match tsl {
            Some(sl) if sl.rank > 0 => Lin::stacked(&ck, &[("lm_head.weight", Some((sl.v0, sl.v1)))])?,
            _ => Lin::one(&ck, "lm_head.weight")?,
        };
        wb += head.bytes() + lm_head.bytes();
        eprintln!("q4: weights on the card in {:.1} s ({:.2} GB)", t0.elapsed().as_secs_f32(), wb as f64 / 1e9);
        let (rcs, rsn) = rope_tables_c(&c, &(0..ctx).collect::<Vec<_>>());
        let mut sides = vec![];
        let mut skew_side: Option<(DevSide, usize)> = None;
        // Q4_GDN_OVL: every card replays its own GDN / PLE layers on its own stream (conv rows for every slot's VMAX rows)
        let gdn_ovl = env_flag("Q4_GDN_OVL", true);
        let rconv_n = if gdn_ovl { slots * VMAX * c.conv_dim() } else { 1 };
        for d in 0..nd {
            cus[d].bind()?;
            let ple_card = nl > c.ple_layer && ldev[c.ple_layer] == d && layers[c.ple_layer].ple.is_some();
            let bmoe_card = layers.iter().enumerate().any(|(i, ly)| ldev[i] == d && matches!(ly.ffn.ex, Ex::Bf16 { .. }));
            // the grouped prompt MoE pads each expert used to 128 rows: at most the card's experts of one layer
            let pad_e = layers.iter().enumerate().filter(|(i, _)| ldev[*i] == d)
                .map(|(i, ly)| match &ly.ffn.ex {
                    Ex::Fp4(_) => resident.as_ref().and_then(|v| v.0.get(i)).map_or(tp_ex.as_ref().map_or(c.n_expert, |x| x.len()),
                        |x| x.len()),
                    Ex::Bf16 { .. } => 0,
                }).max().unwrap_or(0);
            sides.push(Some(dev_side(&c, rows_max, logit_rows_max, ctx, &rcs, &rsn, ple_card, bmoe_card, pad_e, rconv_n)?));
            if d == 0 && tpr.is_some() && crate::tp::skew() {
                // Q4_TP_SKEW: the second half's side (half the rows + one 32-row chunk)
                let (f0, _) = cus[0].mem_info()?;
                let r2 = (rows_max / 2 + 32).min(rows_max);
                skew_side = Some((dev_side(&c, r2, logit_rows_max, ctx, &rcs, &rsn, ple_card, bmoe_card, pad_e, rconv_n)?, r2));
                let (f1, _) = cus[0].mem_info()?;
                eprintln!("q4: Q4_TP_SKEW: second half side ({r2} rows): {:.2} GiB, {:.2} GiB free", (f0 - f1) as f64 / 1073741824.0,
                    f1 as f64 / 1073741824.0);
            }
        }
        if kv_auto {
            // Q4_KV_PAGES=auto: pages from each card's free memory less Q4_KV_RESERVE_GB (2; the steps' own allocations,
            // graphs), the smallest over the cards (and over the Q4_TP ranks: every rank's pool takes the same pages)
            let p = kvplan.as_mut().unwrap();
            let kvd = c.n_kv * c.head_dim;
            let reserve = (std::env::var("Q4_KV_RESERVE_GB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(2.0) * 1073741824.0) as usize;
            let mut pages = p.pages;
            for d in 0..nd {
                let na = layers.iter().enumerate().filter(|(i, ly)| ldev[*i] == d && matches!(ly.mix, Mixer::Attn(_))).count();
                if na == 0 {
                    continue;
                }
                cus[d].bind()?;
                let (f, _) = cus[d].mem_info()?;
                pages = pages.min(f.saturating_sub(reserve) / (na * 2 * crate::kvpool::P * kvd * 2));
            }
            if let Some((_, n, ..)) = tpr {
                pages = crate::tp::agree_min(n, pages)?;
            }
            ensure!(pages >= p.per_slot.min(2), "Q4_KV_PAGES=auto: room for {pages} pages of {} cells only", crate::kvpool::P);
            p.pages = pages;
            p.fixed = pages == slots * p.per_slot;
            for (i, ly) in layers.iter_mut().enumerate() {
                if let Mixer::Attn(at) = &mut ly.mix {
                    cus[ldev[i]].bind()?;
                    at.kc = DeviceBuffer::zeroed(p.cells() * kvd)?;
                    at.vc = DeviceBuffer::zeroed(p.cells() * kvd)?;
                }
            }
            eprintln!("q4: Q4_KV_PAGES=auto: {pages} pages of {} cells a layer ({:.0}% of {} slots x {ctx}; {:.1} GiB reserve)",
                crate::kvpool::P, 100.0 * pages as f64 / (slots * p.per_slot) as f64, slots, reserve as f64 / 1073741824.0);
        }
        for (d, x) in cus.iter().enumerate() {
            x.bind()?;
            let (f, t) = x.mem_info()?;
            let rk = crate::tp::RANK.with(|c| c.get()).map_or(String::new(), |r| format!(" (Q4_TP rank {})", r.0));
            eprintln!("q4: card {d}{rk}: {:.2} GiB free of {:.2} after the load", f as f64 / 1073741824.0, t as f64 / 1073741824.0);
        }
        // Q4_MEM_LOG=1: this card thread's allocations from here on are logged (fe_cuda::memlog)
        if fe_cuda::memlog::after_load() {
            fe_cuda::memlog::mark();
            let rk = crate::tp::RANK.with(|c| c.get()).map_or(String::new(), |r| format!(" (Q4_TP rank {})", r.0));
            eprintln!("q4 mem{rk}: Q4_MEM_LOG=1: allocations after the load follow (fe-cuda mem lines, >= FE_MEM_LOG_MIN bytes){}",
                skew_side.as_ref().map_or(String::new(), |s| format!("; already in the load: the Q4_TP_SKEW second side ({} rows)", s.1)));
        }
        let kv = match kvplan {
            Some(p) => {
                let kv = crate::kvpool::KvPool::new(p, slots, nd, |d, flat| {
                    cus[d].bind()?;
                    Ok(DeviceBuffer::from_slice(flat)?)
                })?;
                eprintln!("q4: paged K / V: {} pages of {} cells{}{}", p.pages, crate::kvpool::P,
                    if p.fixed { ", every slot holds its pages" } else { ", handed out as positions grow" },
                    p.shuffle.map_or(String::new(), |s| format!(", shuffled (seed {s})")));
                Some(kv)
            }
            None => None,
        };
        crate::engine::memt("after the KV cache");
        cus[0].bind()?;
        let s0 = sides[0].take().unwrap();
        let cpu = if let Some((rl, place)) = resident {
            let ncard: usize = rl.iter().map(|r| r.len()).sum();
            let t = std::time::Instant::now();
            let (cs, what) = crate::cpumoe::CpuSide::start(dir, &ck, lm, &rl, c.n_expert, place, s0.kn.fast.as_ref(), &s0.s)?;
            eprintln!("q4: CPU experts: {ncard} of {} routed experts on the cards, {} on the CPU ({what}, ready in {:.1} s)",
                nl * c.n_expert, nl * c.n_expert - ncard, t.elapsed().as_secs_f32());
            Some(cs)
        } else {
            None
        };
        let stage = if crate::stage::wanted() && cpu.is_some() {
            ensure!(nd == 1, "Q4_STAGE: one card (Recipe B)");
            ensure!(s0.kn.fast.is_some(), "Q4_STAGE needs the q4f kernels (Q4_FAST)");
            let t = std::time::Instant::now();
            let ls: Vec<Option<(String, Vec<i32>)>> = layers.iter().enumerate().map(|(il, ly)| match &ly.ffn.ex {
                Ex::Fp4(ex) if !ex.h_emap.is_empty() => Some((format!("{lm}.layers.{il}.mlp.experts"), ex.h_emap.clone())),
                _ => None,
            }).collect();
            let st = crate::stage::Stage::load(&ck, &ls, c.n_expert, rows_max * c.topk, cus[0].ordinal())?;
            let (f, _) = cus[0].mem_info()?;
            eprintln!("q4: staging: {:.2} GB pinned copies of the CPU experts; {:.0} MB on the card (a ring of {} groups of {}); \
                pieces of {}+ rows; ready in {:.1} s, card {:.2} GiB free", st.host_bytes() as f64 / 1e9, st.card_bytes() as f64 / 1e6,
                st.ring_n(), crate::stage::GROUP, st.min_rows, t.elapsed().as_secs_f32(), f as f64 / 1073741824.0);
            eprintln!("q4: staging host pages (sampled): {}", st.host_nodes());
            Some(st)
        } else {
            None
        };
        let cpu_loaded = cpu.is_some();
        // the engine thread spins in the pool's host_run: keep it off the workers' cores (after the load, so the load's
        // rayon threads are not narrowed). Q4_ENGINE_CPUS=a,b / none; default with a CPU pool: the Q4_CPU_SKIP cpus and
        // their SMT siblings (an unpinned thread on a worker's core cost the pool up to 55%)
        let pin_cpus: Vec<usize> = match std::env::var("Q4_ENGINE_CPUS") {
            Ok(v) if v == "none" => vec![],
            Ok(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
            Err(_) if cpu_loaded => {
                let mut v = vec![];
                for c in std::env::var("Q4_CPU_SKIP").unwrap_or_default().split(',').filter_map(|x| x.trim().parse::<usize>().ok()) {
                    v.push(c);
                    let sib = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")).unwrap_or_default();
                    for s in sib.trim().split(',').filter_map(|x| x.trim().parse::<usize>().ok()) {
                        if !v.contains(&s) {
                            v.push(s);
                        }
                    }
                }
                v
            }
            Err(_) => vec![],
        };
        if !pin_cpus.is_empty() {
            fe_q4cpu::numa::pin(&pin_cpus)?;
            eprintln!("q4: engine thread pinned to cpus {pin_cpus:?}");
        }
        let tp = match (tpr, tsl) {
            (Some((_, _, bases, nmax)), Some(sl)) => Some(Box::new(crate::tp::Tp::new(sl, bases, nmax, cu.sm_count()? as usize, rows_max, c.d,
                logit_rows_max)?)),
            _ => None,
        };
        let skew = match (skew_side, tp.as_ref()) {
            (Some((side, rows)), Some(t)) => {
                let w = crate::tp::region_words(t.nmax);
                Some(Box::new(Skew { side, comb: false, pin: None, rows, ev: fe_cuda::Event::new_no_timing()?,
                    bases: t.bases.map(|b| if b.0 == 0 { b } else { b.add::<u32>(w) }) }))
            }
            _ => None,
        };
        let m = Model { tp, cu, c, kn: s0.kn, s: s0.s, w: s0.w, wss: s0.wss, pfk: s0.pfk, pfb: s0.pfb, aux: s0.aux,
            ev_fork: s0.ev_fork, wsp: s0.wsp, rope_cs: s0.rope_cs, rope_sn: s0.rope_sn, devs: sides, cur: 0, ldev, cus, kv,
            embed, layers, n_trunk, mtp_on: mtp.is_some(), mtp_collect: None, dfl: None, idx_cap: None,
            prof: if env_flag("Q4_PROF", false) { Some(Default::default()) } else { None }, mtp,
            ids_only: false,
            copy_rows: vec![],
            last_logits: vec![],
            lms: None,
            lms_dev: 0,
            lms_now: false,
            lms_st: LmsStats::default(),
            comb_pending: std::cell::Cell::new(false),
            draft_vocab: std::env::var("Q4_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(32768),
            last_ids: vec![],
            mtp_len: vec![0; slots], head, lm_head, rows_max, logit_rows_max, ctx, rring, slots,
            tokens: vec![vec![]; slots], pending: vec![vec![]; slots], taps: Taps::default(), weight_bytes: wb, cpu, stage,
            pin: None, xpin: None, ypin: None, x_queued: false, lt: None, adapt_ev: None, adapt_pend: None,
            ple_idx: vec![], ple_src: (DevPtr::NULL, DevPtr::NULL), graphs: StepGraphs::new(), gdn_pre: env_flag("Q4_GDN_PRE", true),
            pre: vec![false; slots],
            gdn_ovl, rs: s0.rs, rev: s0.rev, rconv: s0.rconv, rpend: vec![false; nd], rlay: None,
            skew, skew_now: false, skew_req: None };
        let mut m = m;
        m.lms_init()?;
        m.stage_guard()?;
        Ok(m)
    }

    /// Q4_TP=n: the exchange memory (mapped pinned host memory, every rank reads it), ranks 1 .. n on worker threads,
    /// rank 0 here; returns rank 0 once every rank is loaded.
    fn load_tp(dir: &std::path::Path, slots: usize, ctx: usize, rows_max: usize, logit_rows_max: usize) -> Result<Model> {
        let n = crate::tp::ranks();
        let g0: i32 = std::env::var("Q4_GPUS").ok().and_then(|v| v.split(',').next().and_then(|x| x.trim().parse().ok())).unwrap_or(0);
        let cu = fe_cuda::Context::new(g0)?;
        cu.bind()?;
        let nmax = rows_max * Config::load(dir)?.d;
        // the exchange regions (tp::numa): rank r's on the node of rank r's card (pinned while it is allocated and zeroed);
        // the thread is put back so the load's thread pools spread over every CPU, and pinned for good after the load
        let keep = crate::tp::affinity();
        // Q4_TP_SKEW: a second region a rank after the first (the second half's exchanges)
        let words = crate::tp::region_words(nmax) * if crate::tp::skew() { 2 } else { 1 };
        let mut host = vec![];
        let mut bases = [0u64; 3];
        let mut nodes = vec![];
        for r in 0..n {
            crate::tp::pin(if crate::tp::numa() { r } else { 0 });
            let mut h = fe_cuda::HostBuffer::<u32>::alloc(words)?;
            h.as_mut_slice().fill(0);
            nodes.push(crate::tp::page_node(h.as_ptr()));
            bases[r] = h.dev().0;
            host.push(h);
        }
        if let Some(k) = keep.as_ref() {
            crate::tp::set_affinity(k);
        }
        eprintln!("q4: Q4_TP={n}: tensor parallel over Q4_GPUS, exchange through {n} x {:.0} MB of mapped pinned host memory (rank \
            regions on NUMA nodes {nodes:?}{})", (words * 4) as f64 / 1e6, if crate::tp::numa() { "" } else { ", Q4_TP_NUMA=0" });
        let ws = crate::tp::start_workers(n, bases, nmax, dir, slots, ctx, rows_max, logit_rows_max)?;
        crate::tp::RANK.with(|c| c.set(Some((0, n, bases, nmax))));
        let r = Self::load_with(dir, slots, ctx, rows_max, logit_rows_max, Some(false));
        crate::tp::RANK.with(|c| c.set(None));
        let mut m = r?;
        crate::tp::wait_loaded(&ws)?;
        let tp = m.tp.as_mut().unwrap();
        tp.workers = ws;
        tp.host = host;
        crate::tp::pin(0);
        Ok(m)
    }

    /// Q4_LMSCREEN (default on; 0 = off): the certified lm_head screen on the head's card (an e4m3 copy of lm_head, 0.5 GB,
    /// shared with the DFlash2 drafter). Needs the q4f kernels with the tensor-core head (the screen recomputes its
    /// candidates with q4f_gemv_tc's arithmetic). Q4_LMSCREEN_CAP: candidates a step (8192); Q4_LMSCREEN_FAULT=bound:
    /// the planted fault (bound x 0.01, must turn the exactness checks red).
    fn lms_init(&mut self) -> Result<()> {
        if !env_flag("Q4_LMSCREEN", true) || self.tp.is_some() {
            return Ok(());
        }
        let cur = self.cur;
        let hd = self.ldev[self.n_trunk - 1];
        self.to_dev(hd)?;
        let (n, k) = (self.c.vocab, self.c.d);
        let r = match &self.kn.fast {
            None => {
                eprintln!("q4: lm screen off: it needs the q4f kernels");
                None
            }
            Some(q) if q.tc_min_n > n => {
                eprintln!("q4: lm screen off: the head is not the tensor-core GEMV (Q4F_TC_MIN_N {})", q.tc_min_n);
                None
            }
            Some(q) => {
                let cap = std::env::var("Q4_LMSCREEN_CAP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8192).max(16)
                    .div_ceil(16) * 16;
                let fault = if std::env::var("Q4_LMSCREEN_FAULT").is_ok_and(|v| v == "bound") {
                    eprintln!("q4: PLANTED FAULT lmscreen-bound: the screen bound x 0.01");
                    0.01
                } else {
                    1.0
                };
                let t = std::time::Instant::now();
                let l = fe_q4f::LmScreen::new(q, &self.s, self.lm_head.w.ptr(), n, k, cap, fault)?;
                eprintln!("q4: lm screen on: e4m3 copy of lm_head {:.2} GB, <= {cap} candidates a step, ks {} ({:.1} s)",
                    (n * k + 8 * n) as f64 / 1e9, l.ks, t.elapsed().as_secs_f64());
                self.weight_bytes += n * k + 8 * n;
                Some(l)
            }
        };
        self.lms = r;
        self.lms_dev = hd;
        self.to_dev(cur)?;
        Ok(())
    }

    /// A screened step's ids: true when every row is certified (last_ids set), false: run the full head.
    fn lms_take(&mut self, nl: usize) -> Result<bool> {
        let l = self.lms.as_ref().unwrap();
        self.s.sync()?;
        let mut v = vec![0u32; nl + 2];
        fe_cuda::memcpy_dtoh(&mut v, l.ids.ptr())?;
        let ok = v[..nl].iter().all(|&i| i != u32::MAX);
        let cap = l.cap as u32;
        self.lms_st.note(nl, v[nl], v[nl + 1], cap, ok);
        if ok {
            self.last_ids.clear();
            self.last_ids.extend_from_slice(&v[..nl]);
            self.copy_rows.clear();
            self.last_logits.clear();
        }
        Ok(ok)
    }

    /// Q4_STAGE free-memory floor: with the staging buffers in place the card must keep Q4_STAGE_MIN_FREE_MB (default
    /// 512 MiB) free; otherwise staging is switched off (its card buffers freed, prompt pieces back on the CPU pool, the
    /// same bits) with one line. Called at the end of the load and again by the server after the drafter is loaded (the
    /// last card allocation before serving); a no-op without staging.
    pub fn stage_guard(&mut self) -> Result<()> {
        let Some(st) = self.stage.as_ref() else { return Ok(()) };
        let min_mb: usize = std::env::var("Q4_STAGE_MIN_FREE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        self.cus[0].bind()?;
        let (f, _) = self.cus[0].mem_info()?;
        let ring = st.card_bytes();
        if f < min_mb << 20 {
            st.quiesce()?;
            eprintln!("q4: staging off: card has {} MiB free, the ring needs {} MiB + {min_mb} kept free", (f + ring) >> 20, ring >> 20);
            self.stage = None;
        }
        self.cus[self.cur].bind()?;
        Ok(())
    }

    /// Make card `d` (an index into Q4_GPUS) the active one: its context current, its kernels / stream / workspace in
    /// the model's fields. Waits for the active card's stream first: everything a card wrote is complete before
    /// another card's work starts (cross-card copies are ordered by that sync). One card: never switches.
    pub(crate) fn to_dev(&mut self, d: usize) -> Result<()> {
        if d == self.cur {
            return Ok(());
        }
        self.s.sync()?;
        self.cus[d].bind()?;
        let mut o = self.devs[d].take().ok_or_else(|| anyhow::anyhow!("to_dev: card {d} side missing"))?;
        std::mem::swap(&mut self.kn, &mut o.kn);
        std::mem::swap(&mut self.s, &mut o.s);
        std::mem::swap(&mut self.w, &mut o.w);
        std::mem::swap(&mut self.wss, &mut o.wss);
        std::mem::swap(&mut self.pfk, &mut o.pfk);
        std::mem::swap(&mut self.pfb, &mut o.pfb);
        std::mem::swap(&mut self.aux, &mut o.aux);
        std::mem::swap(&mut self.ev_fork, &mut o.ev_fork);
        std::mem::swap(&mut self.wsp, &mut o.wsp);
        std::mem::swap(&mut self.rope_cs, &mut o.rope_cs);
        std::mem::swap(&mut self.rope_sn, &mut o.rope_sn);
        std::mem::swap(&mut self.rs, &mut o.rs);
        std::mem::swap(&mut self.rev, &mut o.rev);
        std::mem::swap(&mut self.rconv, &mut o.rconv);
        // the kind (prompt / decode) and the GEMV form follow the forward, not the card
        self.kn.pf.set(o.kn.pf.get());
        if let (Some(a), Some(b)) = (self.kn.fast.as_mut(), o.kn.fast.as_ref()) {
            a.tc_min_n = b.tc_min_n;
        }
        self.devs[self.cur] = Some(o);
        self.cur = d;
        Ok(())
    }

    /// Upload changed page tables to every card (nothing in flight reads them: every stream synced first).
    pub(crate) fn kv_sync(&mut self) -> Result<()> {
        let Some(kv) = self.kv.as_mut() else { return Ok(()) };
        if !kv.dirty() {
            return Ok(());
        }
        self.s.sync()?;
        for o in self.devs.iter().flatten() {
            o.s.sync()?;
        }
        let cus = &self.cus;
        kv.sync(|d, b, flat| {
            cus[d].bind()?;
            fe_cuda::memcpy_htod(b.ptr(), flat)?;
            Ok(())
        })?;
        self.cus[self.cur].bind()?;
        Ok(())
    }

    /// K / V of `slot` for the kernels: (cell offset in elements, (table row, PSH)). `read`: for the reading
    /// kernels, which ignore the table under the planted fault Q4_FAULT=kv-pt (gate suite only).
    fn kv_at(&self, slot: usize, kvd: usize, read: bool) -> (usize, (DevPtr, u32)) {
        static FAULT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fault = *FAULT.get_or_init(|| std::env::var("Q4_FAULT").is_ok_and(|v| v == "kv-pt"));
        match &self.kv {
            Some(kv) if !(read && fault) => (0, (kv.row(self.cur, slot), crate::kvpool::PSH)),
            Some(kv) => (slot * kv.plan.per_slot * crate::kvpool::P * kvd, (DevPtr::NULL, 0)),
            None => (slot * self.ctx * kvd, (DevPtr::NULL, 0)),
        }
    }

    /// A shared K / V pool (Q4_KV_PAGES): (free pages, cells a page, pages). None: no pool, or every slot holds its
    /// pages from load (nothing to admit against).
    pub fn kv_pool(&self) -> Option<(usize, usize, usize)> {
        self.kv.as_ref().filter(|kv| !kv.plan.fixed).map(|kv| (kv.free_pages(), crate::kvpool::P, kv.plan.pages))
    }

    /// Pages `slot` holds in the pool.
    pub fn kv_held(&self, slot: usize) -> usize {
        self.kv.as_ref().map_or(0, |kv| kv.table[slot].len())
    }

    /// The card holding the head, the MTP layer and the drafter.
    pub fn last_dev(&self) -> usize {
        self.cus.len() - 1
    }

    /// Forget a slot's sequence (its states are zeroed; KV cells are simply overwritten later).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The main stream waits for an overlapped commit replay (Q4_GDN_OVL) before anything reads the states again.
    pub(crate) fn join_replay(&mut self) -> Result<()> {
        for d in 0..self.rpend.len() {
            if !std::mem::take(&mut self.rpend[d]) {
                continue;
            }
            if d == self.cur {
                self.s.wait(&self.rev)?;
            } else {
                // the card's own main stream waits for its own replay (bound to that card for the call)
                self.cus[d].bind()?;
                let o = self.devs[d].as_ref().ok_or_else(|| anyhow::anyhow!("join_replay: card {d} side missing"))?;
                let r = o.s.wait(&o.rev);
                self.cus[self.cur].bind()?;
                r?;
            }
        }
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if self.tp_lead() {
            return self.tp_mirror(crate::tp::Cmd::Reset(slot), |m| m.reset_slot_local(slot));
        }
        self.reset_slot_local(slot)
    }

    fn reset_slot_local(&mut self, slot: usize) -> Result<()> {
        self.join_replay()?;
        let c = self.c.clone();
        self.s.sync()?;
        for li in 0..self.layers.len() {
            self.to_dev(self.ldev[li])?;
            let l = &self.layers[li];
            if let Mixer::Gdn(gd) = &l.mix {
                let (cn, sn) = ((c.conv_k - 1) * c.conv_dim(), c.gv * c.ghd * c.ghd);
                self.s.memset_d8(gd.conv_state.ptr().add::<f32>(slot * cn), 0, cn * 4)?;
                self.s.memset_d8(gd.ssm.ptr().add::<f32>(slot * sn), 0, sn * 4)?;
            }
            if let Some(p) = &l.ple {
                let hn = (c.ple_conv - 1) * c.ngram * c.hc_dim();
                self.s.memset_d8(p.hist.ptr().add::<f32>(slot * hn), 0, hn * 4)?;
            }
        }
        self.s.sync()?;
        self.tokens[slot].clear();
        self.pending[slot].clear();
        self.pre[slot] = false;
        self.mtp_len[slot] = 0;
        if let Some(kv) = self.kv.as_mut() {
            kv.shrink(slot, 0);
        }
        Ok(())
    }

    /// The commit replay of every GDN layer in two launches (q4f_gdn_conv_lay + q4f_gdn_rec_lay, the seg kernels'
    /// arithmetic: same bits) plus the PLE conv shifts, on the replay stream with Q4_GDN_OVL. None: not this
    /// machine's form (several cards, no fe-q4f kernels, Q4_REPLAY_LAY=0, more than 8 slots or rows past the table).
    fn replay_lay(&mut self, keep: &[(usize, usize)]) -> Result<Option<()>> {
        let c = self.c.clone();
        let one_card = self.ldev.iter().all(|&d| d == self.ldev[0]) && self.ldev.first() == Some(&self.cur);
        if !one_card || self.kn.fast.is_none() || !env_flag("Q4_REPLAY_LAY", true) || keep.is_empty() || keep.len() > 8
            || keep.iter().any(|&(s, n)| s * VMAX + n > 1023 || s > 255) {
            return Ok(None);
        }
        let (cd, ldp, vd) = (c.conv_dim(), c.gdn_proj(), c.value_dim());
        let (cn, sn) = ((c.conv_k - 1) * cd, c.gv * c.ghd * c.ghd);
        let hd = c.hc_dim();
        if self.rlay.is_none() {
            let gl: Vec<usize> = (0..self.layers.len()).filter(|&i| matches!(self.layers[i].mix, Mixer::Gdn(_))).collect();
            let rows = self.slots * VMAX;
            let conv = DeviceBuffer::<f32>::zeroed(gl.len() * rows * cd)?;
            let mut t = Vec::with_capacity(gl.len() * 8);
            for (k, &i) in gl.iter().enumerate() {
                let Mixer::Gdn(gd) = &self.layers[i].mix else { unreachable!() };
                let out = conv.ptr().add::<f32>(k * rows * cd);
                t.extend([gd.vgp.ptr().0, gd.conv_w.ptr().0, gd.conv_state.ptr().0, out.0, gd.vgp.ptr().add::<f32>(cd + vd).0,
                    gd.dt.ptr().0, gd.a.ptr().0, gd.ssm.ptr().0]);
            }
            let tab = DeviceBuffer::from_slice(&t)?;
            self.rlay = Some((tab, conv, gl.len()));
        }
        for &(s, n) in keep {
            ensure!(n >= 1 && n <= self.pending[s].len(), "commit: {n} of {} pending rows", self.pending[s].len());
        }
        let sv: Vec<(usize, usize, usize, bool)> = keep.iter().map(|&(s, n)| (s * VMAX, n, s, false)).collect();
        let ovl = self.gdn_ovl;
        unsafe {
            if ovl {
                self.s.record(&self.ev_fork)?;
                self.rs.wait(&self.ev_fork)?;
            }
            let s = if ovl { &self.rs } else { &self.s };
            let (tab, _, nl) = self.rlay.as_ref().unwrap();
            let q = self.kn.fast.as_ref().unwrap();
            q.gdn_replay_lays(s, tab.ptr(), *nl, ldp, cn, sn, cd, c.gk, c.gv, c.eps, &sv)?;
            for l in &self.layers {
                if let Some(p) = &l.ple {
                    let hl = (c.ple_conv - 1) * c.ngram;
                    for &(slot, n) in keep {
                        s.launch(&self.kn.conv_shift, g256(hd), 256, 0, (p.hist.ptr().add::<f32>(slot * hl * hd),
                            p.vcn.ptr().add::<f32>(slot * VMAX * hd), hd as u32, n as u32, hd as u32, hl as u32))?;
                    }
                }
            }
            if ovl {
                self.rs.record(&self.rev)?;
                self.rpend[self.cur] = true;
            } else {
                self.s.sync()?;
            }
        }
        for &(s, n) in keep {
            self.commit_rest(s, n)?;
        }
        Ok(Some(()))
    }

    /// Keep the first n rows of the slot's last verify item: replay the GDN conv + recurrence and the PLE conv history
    /// over those rows (from the saved inputs), append the tokens. KV / indexer cells past them are overwritten later.
    pub fn commit(&mut self, slot: usize, n: usize) -> Result<()> {
        if self.tp_lead() {
            return self.tp_mirror(crate::tp::Cmd::Commit(slot, n), |m| m.commit_local(slot, n));
        }
        self.commit_local(slot, n)
    }

    fn commit_local(&mut self, slot: usize, n: usize) -> Result<()> {
        let c = self.c.clone();
        ensure!(n >= 1 && n <= self.pending[slot].len(), "commit: {n} of {} pending rows", self.pending[slot].len());
        if std::mem::take(&mut self.pre[slot]) {
            // the forward already advanced the states over its one row
            return self.commit_rest(slot, n);
        }
        if self.replay_lay(&[(slot, n)])?.is_some() {
            return Ok(());
        }
        let (cd, ldp, vd) = (c.conv_dim(), c.gdn_proj(), c.value_dim());
        let (cn, sn) = ((c.conv_k - 1) * cd, c.gv * c.ghd * c.ghd);
        let hd = c.hc_dim();
        let ovl = self.gdn_ovl;
        unsafe {
            // ovl: each card's replay runs on that card's replay stream, after the forward's writes on the card (vgp / vcn;
            // any earlier replay is on the same stream); `on` = the card whose replay stream has this commit's launches
            let mut on: Option<usize> = None;
            for li in 0..self.layers.len() {
                let d = self.ldev[li];
                if ovl && on.is_some_and(|x| x != d) {
                    self.rs.record(&self.rev)?;
                    self.rpend[self.cur] = true;
                    on = None;
                }
                self.to_dev(d)?;
                if ovl && on.is_none() {
                    self.s.record(&self.ev_fork)?;
                    self.rs.wait(&self.ev_fork)?;
                    on = Some(d);
                }
                let (kn, l) = (&self.kn, &self.layers[li]);
                let (s, conv) = if ovl { (&self.rs, self.rconv.ptr()) } else { (&self.s, self.w.conv.ptr()) };
                if let Mixer::Gdn(gd) = &l.mix {
                    let gp = gd.vgp.ptr().add::<f32>(slot * VMAX * ldp);
                    s.launch(&kn.gdn_conv, g256(cd), 256, 0, (conv, gp, ldp as u32, gd.conv_w.ptr(),
                        gd.conv_state.ptr().add::<f32>(slot * cn), n as u32, cd as u32, 0u32, kn.gconv))?;
                    s.launch(&kn.gdn_rec, c.gv as u32, 512, 0, (DevPtr::NULL, conv, gp.add::<f32>(cd + vd), ldp as u32,
                        gd.dt.ptr(), gd.a.ptr(), gd.ssm.ptr().add::<f32>(slot * sn), n as u32, c.gk as u32, c.gv as u32,
                        c.eps, 0u32, kn.gconv))?;
                }
                if let Some(p) = &l.ple {
                    let hl = (c.ple_conv - 1) * c.ngram;
                    s.launch(&kn.conv_shift, g256(hd), 256, 0, (p.hist.ptr().add::<f32>(slot * hl * hd),
                        p.vcn.ptr().add::<f32>(slot * VMAX * hd), hd as u32, n as u32, hd as u32, hl as u32))?;
                }
            }
            if ovl {
                if on.is_some() {
                    self.rs.record(&self.rev)?;
                    self.rpend[self.cur] = true;
                }
            } else {
                for o in self.devs.iter().flatten() {
                    o.s.sync()?;
                }
                self.s.sync()?;
            }
        }
        self.commit_rest(slot, n)
    }

    /// As [`commit`] for several slots at once (each slot once): the GDN conv + recurrence replay of every slot in one
    /// launch each per layer (fe-q4f's multi-segment kernels, the same bits as the per-slot launches) and one sync.
    pub fn commit_many(&mut self, keep: &[(usize, usize)]) -> Result<()> {
        if self.tp_lead() {
            let k = keep.to_vec();
            return self.tp_mirror(crate::tp::Cmd::CommitMany(k.clone()), |m| m.commit_many_local(&k));
        }
        self.commit_many_local(keep)
    }

    fn commit_many_local(&mut self, keep: &[(usize, usize)]) -> Result<()> {
        if keep.iter().any(|k| self.pre[k.0]) {
            // pre-committed slots need only the token list; the others replay (batched when two or more are left)
            let (pre, rest): (Vec<(usize, usize)>, Vec<(usize, usize)>) = keep.iter().partition(|k| self.pre[k.0]);
            for &(s, n) in &pre {
                ensure!(n == 1 && self.pending[s].len() == 1, "commit: {n} of {} pending rows (1-row item)", self.pending[s].len());
            }
            if !rest.is_empty() {
                self.commit_many_local(&rest)?;
            }
            for (s, n) in pre {
                self.pre[s] = false;
                self.commit_rest(s, n)?;
            }
            return Ok(());
        }
        for (i, &(s, n)) in keep.iter().enumerate() {
            ensure!(!keep[..i].iter().any(|k| k.0 == s), "commit_many: slot {s} twice");
            ensure!(n >= 1 && n <= self.pending[s].len(), "commit: {n} of {} pending rows", self.pending[s].len());
        }
        if self.replay_lay(keep)?.is_some() {
            return Ok(());
        }
        let c = self.c.clone();
        let ok = keep.len() >= 2 && keep.len() <= 8 && self.kn.fast.is_some() && env_flag("Q4_GDN_SEG", true)
            && keep.iter().all(|&(s, n)| s * VMAX + n <= self.rows_max.min(1023));
        if !ok {
            for &(s, n) in keep {
                self.commit_local(s, n)?;
            }
            return Ok(());
        }
        for (i, &(s, n)) in keep.iter().enumerate() {
            ensure!(n >= 1 && n <= self.pending[s].len(), "commit: {n} of {} pending rows", self.pending[s].len());
            ensure!(!keep[..i].iter().any(|k| k.0 == s), "commit_many: slot {s} twice");
        }
        let (cd, ldp, vd) = (c.conv_dim(), c.gdn_proj(), c.value_dim());
        let (cn, sn) = ((c.conv_k - 1) * cd, c.gv * c.ghd * c.ghd);
        let hd = c.hc_dim();
        let sv: Vec<(usize, usize, usize, bool)> = keep.iter().map(|&(s, n)| (s * VMAX, n, s, false)).collect();
        let ovl = self.gdn_ovl;
        unsafe {
            // ovl: each card's replay runs on that card's replay stream, after the forward's writes on the card (vgp / vcn;
            // any earlier replay is on the same stream); `on` = the card whose replay stream has this commit's launches
            let mut on: Option<usize> = None;
            for li in 0..self.layers.len() {
                let d = self.ldev[li];
                if ovl && on.is_some_and(|x| x != d) {
                    self.rs.record(&self.rev)?;
                    self.rpend[self.cur] = true;
                    on = None;
                }
                self.to_dev(d)?;
                if ovl && on.is_none() {
                    self.s.record(&self.ev_fork)?;
                    self.rs.wait(&self.ev_fork)?;
                    on = Some(d);
                }
                let (kn, l) = (&self.kn, &self.layers[li]);
                let (s, conv) = if ovl { (&self.rs, self.rconv.ptr()) } else { (&self.s, self.w.conv.ptr()) };
                let q = kn.fast.as_ref().unwrap();
                if let Mixer::Gdn(gd) = &l.mix {
                    q.gdn_conv_segs(s, conv, gd.vgp.ptr(), ldp, gd.conv_w.ptr(), gd.conv_state.ptr(), cn, cd, &sv)?;
                    q.gdn_rec_segs(s, DevPtr::NULL, conv, gd.vgp.ptr().add::<f32>(cd + vd), ldp, gd.dt.ptr(), gd.a.ptr(),
                        gd.ssm.ptr(), sn, c.gk, c.gv, c.eps, &sv)?;
                }
                if let Some(p) = &l.ple {
                    let hl = (c.ple_conv - 1) * c.ngram;
                    for &(slot, n) in keep {
                        s.launch(&kn.conv_shift, g256(hd), 256, 0, (p.hist.ptr().add::<f32>(slot * hl * hd),
                            p.vcn.ptr().add::<f32>(slot * VMAX * hd), hd as u32, n as u32, hd as u32, hl as u32))?;
                    }
                }
            }
            if ovl {
                if on.is_some() {
                    self.rs.record(&self.rev)?;
                    self.rpend[self.cur] = true;
                }
            } else {
                for o in self.devs.iter().flatten() {
                    o.s.sync()?;
                }
                self.s.sync()?;
            }
        }
        for &(s, n) in keep {
            self.commit_rest(s, n)?;
        }
        Ok(())
    }

    /// commit after the state replay: the MTP catch-up of the kept rows and the token list.
    fn commit_rest(&mut self, slot: usize, n: usize) -> Result<()> {
        let c = self.c.clone();
        let keep: Vec<u32> = self.pending[slot][..n].to_vec();
        if self.dfl.is_some() {
            unsafe { self.dfl_commit(slot, n)? };
        }
        if self.mtp.is_some() && self.mtp_on {
            self.to_dev(self.ldev[self.n_trunk])?;
            let hd = c.hc_dim();
            let n0 = self.tokens[slot].len();
            let m = self.mtp.as_ref().unwrap();
            let mut ent = vec![];
            if n0 > 0 {
                ent.push((m.last.ptr().add::<f32>(slot * hd), keep[0]));
            }
            for j in 0..n - 1 {
                ent.push((m.vh.ptr().add::<f32>((slot * VMAX + j) * hd), keep[j + 1]));
            }
            let start = if n0 > 0 { n0 - 1 } else { 0 };
            let (last, src) = (m.last.ptr().add::<f32>(slot * hd), m.vh.ptr().add::<f32>((slot * VMAX + n - 1) * hd));
            unsafe {
                if !ent.is_empty() {
                    let segs = [Seg { slot, r0: 0, n: ent.len(), pos0: start, ro: false }];
                    self.mtp_pass(&ent, &segs, &[])?;
                    self.mtp_len[slot] = start + ent.len();
                }
                self.s.memcpy_dtod(last, src, hd * 4)?;
                self.s.sync()?;
            }
        }
        self.tokens[slot].extend_from_slice(&keep);
        self.pending[slot].clear();
        Ok(())
    }

    /// After a trunk forward (w.res = the rows' pre-mixer streams): keep each slot's last streams; plain items feed the
    /// MTP layer the entries whose next token is now known (entry i = streams of position i + token i+1, at position
    /// i); verify items keep their rows' streams for commit.
    unsafe fn mtp_after_forward(&mut self, segs: &[Seg], toks: &[u32]) -> Result<()> {
        let hd = self.c.hc_dim();
        let (w, s) = (&self.w, &self.s);
        let m = self.mtp.as_ref().unwrap();
        let rows = toks.len();
        if self.kn.rb != 0 {
            s.launch(&self.kn.res_f32, g256(rows * hd), 256, 0, (m.hrows.ptr(), w.res.ptr(), (rows * hd) as u32, 1u32))?;
        } else {
            s.memcpy_dtod(m.hrows.ptr(), w.res.ptr(), rows * hd * 4)?;
        }
        let mut ent: Vec<(DevPtr, u32)> = vec![];
        let mut msegs = vec![];
        let mut lasts = vec![];
        for sg in segs {
            if sg.ro {
                s.memcpy_dtod(m.vh.ptr().add::<f32>(sg.slot * VMAX * hd), m.hrows.ptr().add::<f32>(sg.r0 * hd), sg.n * hd * 4)?;
                continue;
            }
            let r0 = ent.len();
            let start = if sg.pos0 > 0 {
                ent.push((m.last.ptr().add::<f32>(sg.slot * hd), toks[sg.r0]));
                sg.pos0 - 1
            } else {
                sg.pos0
            };
            for j in 0..sg.n - 1 {
                ent.push((m.hrows.ptr().add::<f32>((sg.r0 + j) * hd), toks[sg.r0 + j + 1]));
            }
            if ent.len() > r0 {
                msegs.push(Seg { slot: sg.slot, r0, n: ent.len() - r0, pos0: start, ro: false });
            }
            lasts.push((sg.slot, sg.r0 + sg.n - 1));
        }
        if !ent.is_empty() {
            let lr: Vec<usize> = if self.mtp_collect.is_some() { (0..ent.len()).collect() } else { vec![] };
            let lg = self.mtp_pass(&ent, &msegs, &lr)?;
            if let Some(v) = self.mtp_collect.as_mut() {
                v.extend_from_slice(&lg);
            }
        }
        let (s, m) = (&self.s, self.mtp.as_ref().unwrap());
        for (slot, r) in lasts {
            s.memcpy_dtod(m.last.ptr().add::<f32>(slot * hd), m.hrows.ptr().add::<f32>(r * hd), hd * 4)?;
        }
        for sg in &msegs {
            self.mtp_len[sg.slot] = sg.pos0 + sg.n;
        }
        s.sync()?;
        Ok(())
    }

    /// One MTP layer pass over entries (streams source, token), segments in MTP positions. Output streams -> mtp.out;
    /// returns the logits of `logit_rows`.
    unsafe fn mtp_pass(&mut self, ent: &[(DevPtr, u32)], segs: &[Seg], logit_rows: &[usize]) -> Result<Vec<f32>> {
        self.to_dev(self.ldev[self.n_trunk])?;
        let c = self.c.clone();
        let hd = c.hc_dim();
        let rows = ent.len();
        ensure!(rows <= self.rows_max && logit_rows.len() <= self.logit_rows_max, "mtp: {rows} rows outside the workspace");
        let l = self.n_trunk;
        let il = l as i32;
        {
            let (kn, s, w) = (&self.kn, &self.s, &self.w);
            let m = self.mtp.as_ref().unwrap();
            let tk: Vec<u32> = ent.iter().map(|e| e.1).collect();
            let ptrs: Vec<u64> = ent.iter().map(|e| e.0.0 as u64).collect();
            s.sync()?;
            let (et, ei) = self.embed.src(&tk, w.ids_tok.ptr())?;
            fe_cuda::memcpy_htod(m.mptr.ptr(), &ptrs)?;
            s.launch(&kn.gather_ptrs, (g256(hd), rows as u32), 256, 0, (m.mh.ptr(), m.mptr.ptr(), hd as u32))?;
            s.launch(&kn.embed, rows as u32, 256, 0, (w.emb.ptr(), et, ei, c.d as u32))?;
            kn.rmsnorm(s, w.out.ptr(), w.emb.ptr(), m.ne.ptr(), c.d, 1, rows, c.eps)?;
            kn.lin(s, &m.fc_e, w.out.ptr(), w.emb.ptr(), rows, 1.0, false)?;
            kn.rmsnorm(s, w.xn.ptr(), m.mh.ptr(), m.nh.ptr(), hd, 1, rows, c.eps)?;
            kn.lin(s, &m.fc_h, w.xn.ptr(), w.gate.ptr(), rows * c.hc, 1.0, false)?;
            let n = rows * hd;
            s.launch(&kn.bcast_add, g256(n), 256, 0, (w.res.ptr(), w.gate.ptr(), w.emb.ptr(), c.d as u32, c.hc as u32, n as u32,
                kn.sflags()))?;
        }
        let pe = self.w.res.ptr();
        self.tap("mtp.fused", il, pe, rows, hd)?;
        self.hc_mix(Some(l), false, rows, il)?;
        if !self.attn(l, segs, rows)? {
            self.hc_combine(rows, "after_attn", il)?;
        }
        self.hc_mix(Some(l), true, rows, il)?;
        self.ffn(l, rows)?;
        self.hc_combine(rows, "after_mlp", il)?;
        {
            let m = self.mtp.as_ref().unwrap();
            if self.kn.rb != 0 {
                self.s.launch(&self.kn.res_f32, g256(rows * hd), 256, 0, (m.out.ptr(), self.w.res.ptr(), (rows * hd) as u32, 1u32))?;
            } else {
                self.s.memcpy_dtod(m.out.ptr(), self.w.res.ptr(), rows * hd * 4)?;
            }
        }
        let nl = logit_rows.len();
        let mut lg = if self.ids_only { vec![] } else { vec![0f32; nl * c.vocab] };
        if nl > 0 {
            self.hc_mix(None, false, rows, -2)?;
            for (i, &r) in logit_rows.iter().enumerate() {
                self.s.memcpy_dtod(self.w.lrows.ptr().add::<f32>(i * c.d), self.w.mixed.ptr().add::<f32>(r * c.d), c.d * 4)?;
            }
            let dv = self.draft_vocab.min(c.vocab);
            match (&self.kn.fast, self.ids_only && dv < c.vocab) {
                // greedy drafts over the first dv tokens only (lm_head rows 0..dv, the same bf16 weights): fewer bytes
                // per draft step; the verify rows keep the exact output
                (Some(q), true) => {
                    q.gemv(&self.s, self.w.logits.ptr(), dv, self.w.lrows.ptr(), c.d, nl, c.d, &[(self.lm_head.w.ptr(), dv)],
                        fe_q4f::ks_for(dv, c.d), 1.0, fe_q4f::Epi::Set)?;
                    self.logits_out(&mut lg, nl, dv)?;
                }
                _ => {
                    self.kn.lin(&self.s, &self.lm_head, self.w.lrows.ptr(), self.w.logits.ptr(), nl, 1.0, false)?;
                    self.logits_out(&mut lg, nl, c.vocab)?;
                }
            }
        }
        self.s.sync()?;
        Ok(lg)
    }

    /// Greedy MTP drafts: for each (slot, next token) — the token sampled after the slot's last position — chain k
    /// draft steps. Returns per item the k draft tokens and per step the draft logits ([k][vocab] each item).
    pub fn mtp_draft(&mut self, items: &[(usize, u32)], k: usize) -> Result<Vec<(Vec<u32>, Vec<Vec<f32>>)>> {
        ensure!(self.mtp.is_some(), "mtp_draft: no MTP block loaded");
        if let Some(kv) = self.kv.as_mut() {
            // the MTP layer writes its cells up to k positions past the tokens of each slot
            for &(slot, _) in items {
                kv.grow(slot, self.tokens[slot].len() + k + 1)?;
            }
            self.kv_sync()?;
        }
        let c = self.c.clone();
        let hd = c.hc_dim();
        let mut out: Vec<(Vec<u32>, Vec<Vec<f32>>)> = vec![(vec![], vec![]); items.len()];
        let mut cur: Vec<u32> = items.iter().map(|i| i.1).collect();
        for step in 0..k {
            let mut ent = vec![];
            let mut segs = vec![];
            for (i, &(slot, _)) in items.iter().enumerate() {
                let n = self.tokens[slot].len();
                ensure!(n > 0, "mtp_draft: slot {slot} is empty");
                let m = self.mtp.as_ref().unwrap();
                let src = if step == 0 { m.last.ptr().add::<f32>(slot * hd) } else { m.out.ptr().add::<f32>(i * hd) };
                ent.push((src, cur[i]));
                segs.push(Seg { slot, r0: i, n: 1, pos0: n - 1 + step, ro: false });
            }
            let lr: Vec<usize> = (0..items.len()).collect();
            let lg = unsafe { self.mtp_pass(&ent, &segs, &lr)? };
            if self.ids_only {
                for i in 0..items.len() {
                    cur[i] = self.last_ids[i];
                    out[i].0.push(cur[i]);
                }
                continue;
            }
            for i in 0..items.len() {
                let row = &lg[i * c.vocab..(i + 1) * c.vocab];
                let mut b = 0;
                for j in 1..row.len() {
                    if row[j] > row[b] {
                        b = j;
                    }
                }
                cur[i] = b as u32;
                out[i].0.push(b as u32);
                out[i].1.push(row.to_vec());
            }
        }
        for &(slot, _) in items {
            self.mtp_len[slot] = self.mtp_len[slot].max(self.tokens[slot].len());
        }
        Ok(out)
    }

    /// The logit rows of the last lm_head GEMM: to the host (lg), or with `ids_only` their argmax ids only
    /// (self.last_ids, first index among equal maxima).
    fn logits_out(&mut self, lg: &mut [f32], nl: usize, n: usize) -> Result<()> {
        if std::mem::take(&mut self.lms_now) {
            if self.lms_take(nl)? {
                return Ok(());
            }
            // not certified: the full head over the same rows, then the plain argmax
            let pf = self.kn.pf.replace(false);
            unsafe { self.kn.lin(&self.s, &self.lm_head, self.w.lrows.ptr(), self.w.logits.ptr(), nl, 1.0, false)? };
            self.kn.pf.set(pf);
        }
        if self.ids_only {
            unsafe {
                match &self.kn.fast {
                    // the same ids (first index among equal maxima) for any slicing
                    Some(q) if self.w.amax2 => q.argmax(&self.s, self.w.amax.ptr(), self.w.logits.ptr(), n, n, nl,
                        fe_q4f::Q4f::argmax_parts(nl, n), self.w.apv.ptr(), self.w.api.ptr())?,
                    _ => self.s.launch(&self.kn.argmax, nl as u32, 1024, 0, (self.w.amax.ptr(), self.w.logits.ptr(), n as u32))?,
                }
            }
            self.s.sync()?;
            self.last_ids.resize(nl, 0);
            fe_cuda::memcpy_dtoh(&mut self.last_ids, self.w.amax.ptr())?;
            let rows = std::mem::take(&mut self.copy_rows);
            self.last_logits.resize(rows.len() * n, 0.0);
            for (j, &i) in rows.iter().enumerate() {
                fe_cuda::memcpy_dtoh(&mut self.last_logits[j * n..(j + 1) * n], self.w.logits.ptr().add::<f32>(i * n))?;
            }
        } else {
            self.s.sync()?;
            fe_cuda::memcpy_dtoh(lg, self.w.logits.ptr())?;
        }
        Ok(())
    }

    /// As [`forward_v`], greedy: returns the argmax token of each logit row (computed on the device; no logits copy).
    pub fn forward_ids(&mut self, items: &[(usize, &[u32], bool)], logit_rows: &[usize]) -> Result<Vec<u32>> {
        self.ids_only = true;
        let r = self.forward_v(items, logit_rows);
        self.ids_only = false;
        r?;
        Ok(self.last_ids[..logit_rows.len()].to_vec())
    }

    /// As [`forward_ids`], plus the full logits of the logit rows `copy` (indices into `logit_rows`), in that order.
    pub fn forward_ids_logits(&mut self, items: &[(usize, &[u32], bool)], logit_rows: &[usize], copy: &[usize])
        -> Result<(Vec<u32>, Vec<f32>)> {
        ensure!(copy.iter().all(|&i| i < logit_rows.len()), "forward_ids_logits: copy row outside the logit rows");
        self.copy_rows = copy.to_vec();
        let r = self.forward_ids(items, logit_rows);
        self.copy_rows.clear();
        let ids = r?;
        Ok((ids, std::mem::take(&mut self.last_logits)))
    }

    /// As [`mtp_draft`] without the draft logits (argmax on the device): per item the k draft tokens.
    pub fn mtp_draft_ids(&mut self, items: &[(usize, u32)], k: usize) -> Result<Vec<Vec<u32>>> {
        self.ids_only = true;
        if self.mtp.is_some() {
            self.to_dev(self.ldev[self.n_trunk])?;
        }
        // draft rows never reach the output: their GEMV form may follow the row count (Q4_DRAFT_TC_MIN_N, rows <= 2)
        let keep = self.kn.fast.as_ref().map(|q| q.tc_min_n);
        if let (Some(q), Some(v)) = (self.kn.fast.as_mut(), std::env::var("Q4_DRAFT_TC_MIN_N").ok().and_then(|v| v.parse().ok())) {
            if items.len() <= 2 {
                q.tc_min_n = v;
            }
        }
        let r = self.mtp_draft(items, k);
        if let (Some(q), Some(t)) = (self.kn.fast.as_mut(), keep) {
            q.tc_min_n = t;
        }
        self.ids_only = false;
        Ok(r?.into_iter().map(|x| x.0).collect())
    }

    /// fe-q4f's QSA selection + attention kernels (fast kernels on, no indexer capture; Q4_QATTN=0 for mine).
    fn qattn(&self) -> bool {
        self.kn.fast.is_some() && self.idx_cap.is_none() && env_flag("Q4_QATTN", true)
    }

    /// Q4_TP rank 0 with its workers.
    pub(crate) fn tp_lead(&self) -> bool {
        self.tp.as_ref().is_some_and(|t| !t.workers.is_empty())
    }

    /// Q4_TP rank 0: a state change on every rank (the workers first, then here; every answer is read).
    fn tp_mirror(&mut self, c: crate::tp::Cmd, f: impl FnOnce(&mut Model) -> Result<()>) -> Result<()> {
        let mut c = Some(c);
        self.tp.as_ref().unwrap().send(|| match c.as_ref().unwrap() {
            crate::tp::Cmd::Commit(s, n) => crate::tp::Cmd::Commit(*s, *n),
            crate::tp::Cmd::CommitMany(v) => crate::tp::Cmd::CommitMany(v.clone()),
            crate::tp::Cmd::Reset(s) => crate::tp::Cmd::Reset(*s),
            _ => crate::tp::Cmd::Stop,
        })?;
        c.take();
        let r = f(self);
        let o = self.tp.as_ref().unwrap().collect();
        r?;
        o.map(|_| ())
    }

    /// Q4_TP: y = the sum over the ranks of x (rows x d, rank order), exchange j of the step (2 l: the mixer of layer
    /// l, 2 l + 1: its MoE; parity slots j % 2).
    unsafe fn tp_ar(&self, y: DevPtr, x: DevPtr, rows: usize, j: usize) -> Result<()> {
        let tp = self.tp.as_ref().unwrap();
        let q = self.kn.fast.as_ref().ok_or_else(|| anyhow::anyhow!("Q4_TP needs the q4f kernels"))?;
        let n = rows * self.c.d;
        ensure!(n <= tp.nmax && n % 2 == 0 && j + 1 < 128, "Q4_TP exchange: {rows} rows, exchange {j}");
        self.tp_mark(if j % 2 == 0 { "mixer" } else { "moe" })?;
        let (p, me) = (j % 2, tp.sl.rank);
        let rd = |r: usize| if r < tp.sl.n && r != me { tp.slot(r, p) } else { DevPtr::NULL };
        let rf = |r: usize| if r < tp.sl.n && r != me { tp.fslot(r, p) } else { DevPtr::NULL };
        if tp.prof == 3 && self.kn.pf.get() && !self.graphs.capturing {
            // Q4_TP_PROF=3: a barrier first (4 floats, its own words and tags): the wait for the slowest rank
            let rb = |r: usize| if r < tp.sl.n && r != me { tp.bslot(r, p) } else { DevPtr::NULL };
            let b = tp.bar.ptr();
            self.s.launch(&q.tp_ar, 1, 256, 0, (b, b, 4u32, tp.bslot(me, p), DevPtr::NULL, rb(0), rb(1), rb(2), me as u32,
                tp.sl.n as u32, tp.tag.ptr(), (128 + j + 1) as u32))?;
            self.tp_mark(if j % 2 == 0 { "skew_mix" } else { "skew_moe" })?;
        }
        if rows >= crate::tp::bulk_rows() && n % 4 == 0 && crate::tp::rs() {
            // prompt rows, Q4_TP_RS: reduce-scatter + all-gather (the same sums in the same order; two blocks an SM at most,
            // so every block is resident and has stored its chunks before any block waits)
            let bm = if self.skew_now { tp.sms } else { 2 * tp.sms };
            self.s.launch(&q.tp_rs, n.div_ceil(4096).min(crate::tp::ar_blocks()).min(bm) as u32, 256, 0, (y, x, n as u32,
                tp.slot(me, p), tp.fslot(me, p), rd(0), rd(1), rd(2), rf(0), rf(1), rf(2), me as u32, tp.sl.n as u32, tp.tag.ptr(),
                (j + 1) as u32))?;
        } else if rows >= crate::tp::bulk_rows() && n % 4 == 0 {
            // prompt rows: the bulk exchange (plain data + a flag a chunk; the same sums in the same order)
            let bm = if self.skew_now { tp.sms } else { usize::MAX };
            self.s.launch(&q.tp_bulk, n.div_ceil(4096).min(crate::tp::ar_blocks()).min(bm) as u32, 256, 0, (y, x, n as u32, tp.slot(me, p),
                tp.fslot(me, p), rd(0), rd(1), rd(2), rf(0), rf(1), rf(2), me as u32, tp.sl.n as u32, tp.tag.ptr(), (j + 1) as u32))?;
        } else {
            self.s.launch(&q.tp_ar, n.div_ceil(512).min(crate::tp::ar_blocks()) as u32, 256, 0, (y, x, n as u32, tp.slot(me, p),
                DevPtr::NULL, rd(0), rd(1), rd(2), me as u32, tp.sl.n as u32, tp.tag.ptr(), (j + 1) as u32))?;
        }
        self.tp_mark(if j % 2 == 0 { "ar_mix" } else { "ar_moe" })?;
        if crate::tp::debug() && self.graphs.capturing {
            eprintln!("q4 tp: rank {me} epoch {} exchange {j} ({rows} rows) captured", tp.epoch);
        } else if crate::tp::debug() {
            // Q4_TP_DEBUG=1: each exchange waited for (eager steps), with its tag
            eprintln!("q4 tp: rank {me} epoch {} exchange {j} ({rows} rows) launched", tp.epoch);
            self.s.sync()?;
            eprintln!("q4 tp: rank {me} epoch {} exchange {j} done", tp.epoch);
        }
        Ok(())
    }

    /// Q4_TP_PROF (prompt steps at 1, every step at 2): an event at this point of the step; the card time since the
    /// previous mark counts as `label`.
    fn tp_mark(&self, label: &'static str) -> Result<()> {
        if self.skew_now {
            // two streams: no single sequence of parts
            return Ok(());
        }
        if let Some(tp) = self.tp.as_ref().filter(|t| (t.prof == 2 || (t.prof & 1 == 1 && self.kn.pf.get())) && !self.graphs.capturing) {
            let mut m = tp.marks.borrow_mut();
            if m.len() < tp.evs.len() {
                self.s.record(&tp.evs[m.len()])?;
                m.push(label);
            }
        }
        Ok(())
    }

    /// Q4_TP_PROF (after the step's sync): the card time between marks, by label, into tp.parts.
    fn tp_prof_sum(&mut self) -> Result<()> {
        let Some(tp) = self.tp.as_mut().filter(|t| t.prof >= 1) else { return Ok(()) };
        let m = tp.marks.borrow().clone();
        let mut parts = vec![];
        for i in 1..m.len() {
            parts.push((m[i], tp.evs[i].elapsed_since(&tp.evs[i - 1])? as f64));
        }
        tp.parts = parts;
        Ok(())
    }

    /// Q4_TP: this rank head slice of the step's nl logit rows (in w.logits, [nl][nv]) to tp.out_*: with ids_only the
    /// argmax (global id) and its value per row and the copy_rows rows, else every row.
    fn tp_head_out(&mut self, nl: usize) -> Result<()> {
        let copy = std::mem::take(&mut self.copy_rows);
        let tp = self.tp.as_mut().unwrap();
        let (v0, nv) = (tp.sl.v0, tp.sl.v1 - tp.sl.v0);
        tp.out_ids.clear();
        tp.out_vals.clear();
        tp.out_logits.clear();
        if nl == 0 {
            return Ok(());
        }
        let lgp = self.w.logits.ptr();
        if self.ids_only {
            let q = self.kn.fast.as_ref().unwrap();
            unsafe {
                if self.w.amax2 {
                    q.argmax(&self.s, self.w.amax.ptr(), lgp, nv, nv, nl, fe_q4f::Q4f::argmax_parts(nl, nv), self.w.apv.ptr(), self.w.api.ptr())?;
                } else {
                    self.s.launch(&self.kn.argmax, nl as u32, 1024, 0, (self.w.amax.ptr(), lgp, nv as u32))?;
                }
                self.s.launch(&q.tp_take, 1, 32, 0, (tp.vals.ptr(), lgp, nv as u32, self.w.amax.ptr(), nl as u32))?;
            }
            self.s.sync()?;
            tp.out_ids.resize(nl, 0);
            tp.out_vals.resize(nl, 0.0);
            fe_cuda::memcpy_dtoh(&mut tp.out_ids, self.w.amax.ptr())?;
            fe_cuda::memcpy_dtoh(&mut tp.out_vals, tp.vals.ptr())?;
            for i in tp.out_ids.iter_mut() {
                *i += v0 as u32;
            }
            tp.out_logits.resize(copy.len() * nv, 0.0);
            for (j, &i) in copy.iter().enumerate() {
                fe_cuda::memcpy_dtoh(&mut tp.out_logits[j * nv..(j + 1) * nv], lgp.add::<f32>(i * nv))?;
            }
        } else {
            self.s.sync()?;
            tp.out_logits.resize(nl * nv, 0.0);
            fe_cuda::memcpy_dtoh(&mut tp.out_logits, lgp)?;
        }
        Ok(())
    }

    /// Q4_TP worker: one forward as rank 0 asked, its head slice back.
    pub(crate) fn tp_worker_forward(&mut self, items: &[(usize, Vec<u32>, bool)], logit_rows: &[usize], ids_only: bool,
        copy: Vec<usize>, pf: bool, skew: bool) -> Result<crate::tp::Out> {
        let t0 = std::time::Instant::now();
        self.skew_req = Some(skew);
        let v: Vec<(usize, &[u32], bool)> = items.iter().map(|(s, t, ro)| (*s, t.as_slice(), *ro)).collect();
        self.ids_only = ids_only;
        self.copy_rows = copy;
        // the kind of rank 0's step (forward_pf: prompt kind)
        self.kn.pf.set(pf);
        let r = self.forward_v(&v, logit_rows);
        self.kn.pf.set(false);
        self.ids_only = false;
        self.copy_rows.clear();
        r?;
        let tp = self.tp.as_mut().unwrap();
        Ok(crate::tp::Out { ids: std::mem::take(&mut tp.out_ids), vals: std::mem::take(&mut tp.out_vals),
            logits: std::mem::take(&mut tp.out_logits), v0: tp.sl.v0, nv: tp.sl.v1 - tp.sl.v0,
            ms: t0.elapsed().as_secs_f64() * 1e3, parts: std::mem::take(&mut tp.parts), ..Default::default() })
    }

    /// Q4_TP rank 0: the step's output from every rank head slice (rank order): ids_only, per row the largest value
    /// (the lowest id among equal values: the first rank, then the slice argmax's own rule) to last_ids, the copied
    /// rows to last_logits; else the full logit rows (returned).
    fn tp_merge(&mut self, outs: Vec<crate::tp::Out>, nl: usize) -> Result<Vec<f32>> {
        let tp = self.tp.as_mut().unwrap();
        let mine = crate::tp::Out { ids: std::mem::take(&mut tp.out_ids), vals: std::mem::take(&mut tp.out_vals),
            logits: std::mem::take(&mut tp.out_logits), v0: tp.sl.v0, nv: tp.sl.v1 - tp.sl.v0, ..Default::default() };
        let all: Vec<crate::tp::Out> = std::iter::once(mine).chain(outs).collect();
        let vocab = self.c.vocab;
        ensure!(all.iter().map(|o| o.nv).sum::<usize>() == vocab, "Q4_TP: the vocabulary slices do not cover {vocab}");
        if nl == 0 {
            return Ok(vec![]);
        }
        let rows_of = |o: &crate::tp::Out| if o.nv == 0 { 0 } else { o.logits.len() / o.nv };
        let nr = rows_of(&all[0]);
        ensure!(all.iter().all(|o| rows_of(o) == nr), "Q4_TP: ranks returned different logit rows");
        let mut lg = vec![0f32; nr * vocab];
        for o in &all {
            for r in 0..nr {
                lg[r * vocab + o.v0..r * vocab + o.v0 + o.nv].copy_from_slice(&o.logits[r * o.nv..(r + 1) * o.nv]);
            }
        }
        if self.ids_only {
            ensure!(all.iter().all(|o| o.ids.len() == nl && o.vals.len() == nl), "Q4_TP: ranks returned different argmax rows");
            self.last_ids.resize(nl, 0);
            for i in 0..nl {
                let mut b = 0;
                for (k, o) in all.iter().enumerate().skip(1) {
                    if o.vals[i] > all[b].vals[i] {
                        b = k;
                    }
                }
                self.last_ids[i] = all[b].ids[i];
            }
            self.last_logits = lg;
            return Ok(vec![]);
        }
        Ok(lg)
    }

    /// Fuse the block's out projection with the hc combine (fe-q4f's GEMV epilogue): decode kind with the fast
    /// kernels and no taps of the block output.
    fn fuse_out(&self) -> bool {
        self.kn.fast.is_some() && !self.kn.pf.get() && self.tp.is_none()
            && !(self.taps.on && (self.taps.only.is_empty() || self.taps.only.iter().any(|n| n.ends_with(".out"))))
    }

    /// res[r][s][:] += (W y[r]) * 2 sigmoid(inj[r][s]) in one GEMV (bit-identical to lin + q4_hc_combine at ks 1).
    unsafe fn out_combine(&self, wl: &Lin, y: DevPtr, rows: usize) -> Result<()> {
        let c = &self.c;
        let q = self.kn.fast.as_ref().unwrap();
        q.gemv(&self.s, self.w.res.ptr(), c.hc * wl.n, y, wl.k, rows, wl.k, &[(wl.w.ptr(), wl.n)], fe_q4f::ks_for(wl.n, wl.k),
            1.0, fe_q4f::Epi::HcCombine { inj: self.w.inj.ptr(), ldi: c.hc })
    }

    fn tap_host(&mut self, name: &str, il: i32, v: Vec<f32>, n: usize) {
        if !self.taps.on || (!self.taps.only.is_empty() && !self.taps.only.iter().any(|o| o == name))
            || (!self.taps.layers.is_empty() && !self.taps.layers.contains(&il)) {
            return;
        }
        self.taps.list.push((name.to_string(), il, n, v));
    }

    fn tap(&mut self, name: &str, il: i32, p: DevPtr, rows: usize, n: usize) -> Result<()> {
        if !self.taps.on || (!self.taps.only.is_empty() && !self.taps.only.iter().any(|o| o == name))
            || (!self.taps.layers.is_empty() && !self.taps.layers.contains(&il)) {
            return Ok(());
        }
        let mut v = vec![0f32; rows * n];
        self.s.sync()?;
        if self.kn.rb != 0 && p == self.w.res.ptr() {
            let mut h = vec![0u16; rows * n];
            fe_cuda::memcpy_dtoh(&mut h, p)?;
            for (o, &b) in v.iter_mut().zip(&h) {
                *o = f32::from_bits((b as u32) << 16);
            }
        } else {
            fe_cuda::memcpy_dtoh(&mut v, p)?;
        }
        self.taps.list.push((name.to_string(), il, n, v));
        Ok(())
    }

    /// cos / sin of the rotary pairs at each position, as the reference computes them: inv_freq = 1 / base^(2i / nrot)
    /// in f32, angle = pos * inv_freq in f32, cos / sin rounded to bf16 (Q4_ROPE_F32=1 keeps f32).
    pub fn rope_tables(&self, pos: &[usize]) -> (Vec<f32>, Vec<f32>) {
        rope_tables_c(&self.c, pos)
    }

    /// The active card's 32-row decode blocks for `rows` decode-kind rows (allocated for logit_rows_max at load; a
    /// larger decode-kind forward, e.g. Q4_PF_GEMM=0, adds blocks on first use).
    fn grow_wss(&mut self, rows: usize) -> Result<()> {
        while self.wss.len() < rows.div_ceil(fe_q4f::MAXROWS) {
            self.wss.push(fe_q4f::Ws::new()?);
            memt(&format!("decode block {} grown ({rows} rows)", self.wss.len()));
        }
        Ok(())
    }

    /// The active card's per-item MoE buffers for `rows` rows (the MTP layer's decode rows, Q4_PF_MOE=0, MoE taps):
    /// allocated at load for logit_rows_max rows on the card holding BF16 experts, grown here past that.
    fn item_bufs(&mut self, rows: usize) -> Result<()> {
        let (c, it) = (&self.c, rows * self.c.topk);
        if self.w.ey.len() < it * c.d {
            let w = &mut self.w;
            w.qc = DeviceBuffer::zeroed(it * c.d / 2)?;
            w.qs = DeviceBuffer::zeroed(it * c.d / 16)?;
            w.eh = DeviceBuffer::zeroed(it * 2 * c.ff)?;
            w.ac = DeviceBuffer::zeroed(it * c.ff / 2)?;
            w.as_ = DeviceBuffer::zeroed(it * c.ff / 16)?;
            w.ey = DeviceBuffer::zeroed(it * c.d)?;
            memt(&format!("per-item MoE buffers grown to {rows} rows"));
        }
        Ok(())
    }

    unsafe fn hc_mix(&mut self, li: Option<usize>, ffn: bool, rows: usize, il: i32) -> Result<()> {
        if self.kn.fast.is_some() && !self.kn.pf.get() {
            self.grow_wss(rows)?;
        }
        let c = &self.c;
        let hc = match li {
            Some(l) => if ffn { &self.layers[l].hcf } else { &self.layers[l].hca },
            None if il == -2 => &self.mtp.as_ref().unwrap().head,
            None => &self.head,
        };
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        if let (Some(q), false) = (&kn.fast, kn.pf.get()) {
            let hw = fe_q4f::HcW { norm: hc.norm.ptr(), down: hc.down.w.ptr(), up: hc.up.w.ptr(),
                inject: hc.inject.as_ref().map_or(DevPtr::NULL, |l| l.w.ptr()) };
            let hd = c.hc_dim();
            for (b, r0) in (0..rows).step_by(fe_q4f::MAXROWS).enumerate() {
                let n = (rows - r0).min(fe_q4f::MAXROWS);
                let ws = &self.wss[b];
                let (pinj, ldinj) = if hc.inject.is_some() { (w.inj.ptr().add::<f32>(r0 * c.hc), c.hc) } else { (DevPtr::NULL, 0) };
                let done = q.hc_mix_inj(s, ws, &hw, w.res.ptr().byte_add(r0 * hd * kn.res_es()), w.mixed.ptr().add::<f32>(r0 * c.d),
                    c.d, n, c.eps, pinj, ldinj)?;
                if hc.inject.is_some() && !done {
                    kn.copy2d(s, w.inj.ptr().add::<f32>(r0 * c.hc), c.hc, ws.lo.ptr().add::<f32>(fe_q4f::LOWRANK),
                        fe_q4f::LO_LD, n, c.hc)?;
                }
            }
            let (pm, d) = (w.mixed.ptr(), c.d);
            return self.tap(if ffn { "mlp_hc.mixed" } else if li.is_some() { "attn_hc.mixed" } else { "final_mixed" }, il, pm, rows, d);
        }
        if kn.pf.get() && env_flag("Q4_HC_FUSE", true) {
            // prompt kind: norm straight to the bf16 GEMM input (no f32 normalised streams), the mix recomputes them
            if self.comb_pending.replace(false) {
                // the deferred after-attention combine (w.out, w.inj of the attention mix) fused with this norm
                s.launch(&kn.hc_comb_norm_b, (rows * c.hc) as u32, 256, 0, (kn.xb.get(), w.hinv.ptr(), w.res.ptr(),
                    w.out.ptr(), w.inj.ptr(), c.hc as u32, hc.norm.ptr(), c.d as u32, c.hc as u32, c.eps, kn.sflags()))?;
            } else {
                s.launch(&kn.hc_norm_b, (rows * c.hc) as u32, 256, 0, (kn.xb.get(), w.hinv.ptr(), w.res.ptr(), hc.norm.ptr(),
                    c.d as u32, c.hc as u32, c.eps, kn.rb))?;
            }
            if let (Some(q), true) = (&kn.fast, env_flag("Q4_HC_UPMIX", true)) {
                // fe-q4f's fused kernels: down + inject + silu in one launch, then up GEMM + mix (same bits)
                let winj = hc.inject.as_ref().map_or(DevPtr::NULL, |l| l.w.ptr());
                let ninj = if hc.inject.is_some() { c.hc } else { 0 };
                q.hc_down(s, w.lo.ptr(), c.hc_lr, w.inj.ptr(), c.hc, ninj, kn.xb.get(), hc.down.w.ptr(), winj, rows, c.hc_dim(),
                    1.0 / c.hc as f32, if kn.hcbf != 0 { 3 } else { 2 }, w.lob.ptr(), c.hc_lr)?;
                q.hc_upmix(s, w.mixed.ptr(), c.d, w.lob.ptr(), hc.up.w.ptr(), rows, c.hc_lr, c.d, w.res.ptr(), w.hinv.ptr(),
                    hc.norm.ptr(), if kn.hcbf != 0 { 31 } else { 0 })?;
                let (pm, d) = (w.mixed.ptr(), c.d);
                if hc.inject.is_some() {
                    let (pi, nh) = (w.inj.ptr(), c.hc);
                    self.tap(if ffn { "mlp_hc.inj" } else { "attn_hc.inj" }, il, pi, rows, nh)?;
                }
                return self.tap(if ffn { "mlp_hc.mixed" } else if li.is_some() { "attn_hc.mixed" } else { "final_mixed" }, il, pm, rows, d);
            }
            kn.lin_same_x(s, &hc.down, w.xn.ptr(), w.lo.ptr(), rows, 1.0 / c.hc as f32, false)?;
            if let Some(inj) = &hc.inject {
                kn.lin_same_x(s, inj, w.xn.ptr(), w.inj.ptr(), rows, 1.0 / c.hc as f32, false)?;
            }
            let sf = if kn.hcbf != 0 { &kn.silu_b } else { &kn.silu };
            s.launch(sf, g256(rows * c.hc_lr), 256, 0, (w.lo.ptr(), (rows * c.hc_lr) as u32))?;
            kn.lin(s, &hc.up, w.lo.ptr(), w.gate.ptr(), rows, 1.0, false)?;
            let n = rows * c.d;
            s.launch(&kn.hc_mix_r, g256(n), 256, 0, (w.mixed.ptr(), w.res.ptr(), w.hinv.ptr(), hc.norm.ptr(), w.gate.ptr(),
                c.d as u32, c.hc as u32, n as u32, kn.sflags()))?;
            let (pm, d) = (w.mixed.ptr(), c.d);
            if hc.inject.is_some() {
                let (pi, nh) = (w.inj.ptr(), c.hc);
                self.tap(if ffn { "mlp_hc.inj" } else { "attn_hc.inj" }, il, pi, rows, nh)?;
            }
            return self.tap(if ffn { "mlp_hc.mixed" } else if li.is_some() { "attn_hc.mixed" } else { "final_mixed" }, il, pm, rows, d);
        }
        kn.rmsnorm_rb(s, w.xn.ptr(), w.res.ptr(), hc.norm.ptr(), c.d, c.hc, rows * c.hc, c.eps, kn.rb)?;
        kn.lin(s, &hc.down, w.xn.ptr(), w.lo.ptr(), rows, 1.0 / c.hc as f32, false)?;
        if let Some(inj) = &hc.inject {
            kn.lin_same_x(s, inj, w.xn.ptr(), w.inj.ptr(), rows, 1.0 / c.hc as f32, false)?;
        }
        s.launch(&kn.silu, g256(rows * c.hc_lr), 256, 0, (w.lo.ptr(), (rows * c.hc_lr) as u32))?;
        kn.lin(s, &hc.up, w.lo.ptr(), w.gate.ptr(), rows, 1.0, false)?;
        let n = rows * c.d;
        s.launch(&kn.hc_mix, g256(n), 256, 0, (w.mixed.ptr(), w.xn.ptr(), w.gate.ptr(), c.d as u32, c.hc as u32, n as u32))?;
        let (pm, d) = (w.mixed.ptr(), c.d);
        if hc.inject.is_some() {
            let (pi, nh) = (w.inj.ptr(), c.hc);
            self.tap(if ffn { "mlp_hc.inj" } else { "attn_hc.inj" }, il, pi, rows, nh)?;
        }
        self.tap(if ffn { "mlp_hc.mixed" } else if li.is_some() { "attn_hc.mixed" } else { "final_mixed" }, il, pm, rows, d)?;
        Ok(())
    }

    unsafe fn hc_combine(&mut self, rows: usize, name: &str, il: i32) -> Result<()> {
        let c = &self.c;
        let n = rows * c.hc_dim();
        self.s.launch(&self.kn.hc_combine, g256(n), 256, 0,
            (self.w.res.ptr(), self.w.out.ptr(), self.w.inj.ptr(), c.d as u32, c.hc as u32, c.hc as u32, n as u32, self.kn.sflags()))?;
        let p = self.w.res.ptr();
        self.tap(name, il, p, rows, c.hc_dim())
    }

    unsafe fn ple(&mut self, l: usize, segs: &[Seg], toks: &[u32], rows: usize) -> Result<()> {
        self.ple_upload(l, segs, toks, rows)?;
        self.ple_dev(l, segs, rows)
    }

    /// PLE host part: the hashed n-gram rows of the step from the token history, copied to w.pidx.
    unsafe fn ple_upload(&mut self, l: usize, segs: &[Seg], toks: &[u32], rows: usize) -> Result<()> {
        let c = self.c.clone();
        let nh = c.ple_heads();
        let mut idx = vec![0u32; rows * nh];
        {
            let p = self.layers[l].ple.as_ref().unwrap();
            for sg in segs {
                let v = ple_rows(&c, &p.mult, &p.off, &p.vocab, &self.tokens[sg.slot], sg.pos0, &toks[sg.r0..sg.r0 + sg.n]);
                idx[sg.r0 * nh..(sg.r0 + sg.n) * nh].copy_from_slice(&v);
            }
        }
        self.s.sync()?;
        let p = self.layers[l].ple.as_ref().unwrap();
        self.ple_src = if let Some(h) = &p.table.host {
            // host table: rows gathered on the CPU into the staging buffer, read by the same kernel as rows 0..
            h.gather(&idx)?
        } else {
            fe_cuda::memcpy_htod(self.w.pidx.ptr(), &idx)?;
            (p.table.ptr(), self.w.pidx.ptr())
        };
        self.ple_idx = idx;
        Ok(())
    }

    /// PLE device part (launches only; w.pidx holds the step's rows).
    unsafe fn ple_dev(&mut self, l: usize, segs: &[Seg], rows: usize) -> Result<()> {
        let c = self.c.clone();
        let nh = c.ple_heads();
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        let p = self.layers[l].ple.as_ref().unwrap();
        let (tab, ids) = self.ple_src;
        s.launch(&kn.ple_gather, (rows as u32, nh as u32), p.table.dd as u32, 0,
            (w.pemb.ptr(), tab, ids, nh as u32, p.table.dd as u32, p.table.scale))?;
        let hd = c.hc_dim();
        // Q4_HC_BF16: every PLE op output rounded to bf16 like the reference (embedding, projections, norms)
        let rb = |p: DevPtr, n: usize| -> Result<()> {
            if kn.hcbf != 0 {
                s.launch(&kn.round_bf16, g256(n), 256, 0, (p, n as u32))?;
            }
            Ok(())
        };
        rb(w.pemb.ptr(), rows * c.ple_dim)?;
        kn.lin(s, &p.key, w.pemb.ptr(), w.pkey.ptr(), rows, 1.0, false)?;
        kn.lin(s, &p.value, w.pemb.ptr(), w.pval.ptr(), rows, 1.0, false)?;
        rb(w.pkey.ptr(), rows * hd)?;
        rb(w.pval.ptr(), rows * c.d)?;
        kn.rmsnorm(s, w.pkn.ptr(), w.pkey.ptr(), p.nk.ptr(), c.d, c.hc, rows * c.hc, c.eps)?;
        kn.rmsnorm_rb(s, w.pqn.ptr(), w.res.ptr(), p.nq.ptr(), c.d, c.hc, rows * c.hc, c.eps, kn.rb)?;
        rb(w.pkn.ptr(), rows * hd)?;
        rb(w.pqn.ptr(), rows * hd)?;
        s.launch(&kn.ple_gate, (rows * c.hc) as u32, 256, 0,
            (w.pgated.ptr(), w.pkn.ptr(), w.pqn.ptr(), w.pval.ptr(), c.d as u32, c.hc as u32, kn.hcbf))?;
        kn.rmsnorm(s, w.pcn.ptr(), w.pgated.ptr(), p.nc.ptr(), c.d, c.hc, rows * c.hc, c.eps)?;
        rb(w.pcn.ptr(), rows * hd)?;
        let hn = (c.ple_conv - 1) * c.ngram * hd;
        for sg in segs {
            let o = sg.r0 * hd;
            s.launch(&kn.ple_conv, g256(hd), 256, 0, (w.res.ptr().byte_add(o * kn.res_es()), w.pgated.ptr().add::<f32>(o),
                w.pcn.ptr().add::<f32>(o), p.conv_w.ptr(), p.hist.ptr().add::<f32>(sg.slot * hn), sg.n as u32, hd as u32,
                c.ngram as u32, DevPtr::NULL, sg.ro as u32, kn.sflags()))?;
            if sg.ro {
                kn.copy2d(s, p.vcn.ptr().add::<f32>(sg.slot * VMAX * hd), hd, w.pcn.ptr().add::<f32>(o), hd, sg.n, hd)?;
            }
        }
        if self.taps.on {
            self.taps.list.push(("ple.rows".into(), l as i32, nh, self.ple_idx.iter().map(|&v| v as f32).collect()));
            let (pe, pg, pr) = (self.w.pemb.ptr(), self.w.pgated.ptr(), self.w.res.ptr());
            self.tap("ple.embedding", l as i32, pe, rows, c.ple_dim)?;
            self.tap("ple.gated_value", l as i32, pg, rows, hd)?;
            self.tap("ple.after", l as i32, pr, rows, hd)?;
        }
        Ok(())
    }

    /// Returns true when the out projection was fused with the hc combine (w.res updated, w.out not written).
    unsafe fn gdn(&mut self, l: usize, segs: &[Seg], rows: usize) -> Result<bool> {
        let c = self.c.clone();
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        let Mixer::Gdn(gd) = &self.layers[l].mix else { unreachable!() };
        let (cd, ldp, vd) = (c.conv_dim(), c.gdn_proj(), c.value_dim());
        kn.lin(s, &gd.proj, w.mixed.ptr(), w.gp.ptr(), rows, 1.0, false)?;
        if kn.gdbf != 0 {
            // the reference in_proj outputs (qkv, z, a, b) are bf16 tensors; the conv state then holds bf16 values too
            s.launch(&kn.round_bf16, g256(rows * ldp), 256, 0, (w.gp.ptr(), (rows * ldp) as u32))?;
        }
        let (cn, sn) = ((c.conv_k - 1) * cd, c.gv * c.ghd * c.ghd);
        let gdn_chunked = kn.pf.get() && kn.fast.is_some() && env_flag("Q4_GDN_CHUNK", true);
        // decode kind: fe-q4f's multi-segment GDN conv + recurrence, every slot in one launch each (same bits as the
        // per-segment q4_gdn_conv / q4_gdn_rec loop below)
        let seg_ok = !gdn_chunked && kn.fast.is_some() && segs.len() <= 8 && segs.iter().all(|g| g.r0 < 1024 && g.n < 1024)
            && env_flag("Q4_GDN_SEG", true);
        let mut gn_done = false;
        if seg_ok && kn.fast.as_ref().unwrap().gdn_fused_on.get() && !self.taps.on {
            // fe-q4f's one-launch decode GDN: conv + recurrence + gated norm + the verify rows' copy (same bits)
            let q = kn.fast.as_ref().unwrap();
            let sv: Vec<(usize, usize, usize, bool)> = segs.iter().map(|g| (g.r0, g.n, g.slot, g.ro)).collect();
            q.gdn_fused_segs(s, w.y.ptr(), w.o.ptr(), w.gp.ptr(), ldp, gd.conv_w.ptr(), gd.conv_state.ptr(), cn, gd.dt.ptr(),
                gd.a.ptr(), gd.ssm.ptr(), sn, c.gk, c.gv, c.eps, gd.norm.ptr(), kn.gnbf, gd.vgp.ptr(), VMAX * ldp, &sv)?;
            gn_done = true;
        } else if seg_ok {
            let q = kn.fast.as_ref().unwrap();
            let sv: Vec<(usize, usize, usize, bool)> = segs.iter().map(|g| (g.r0, g.n, g.slot, g.ro)).collect();
            q.gdn_conv_segs(s, w.conv.ptr(), w.gp.ptr(), ldp, gd.conv_w.ptr(), gd.conv_state.ptr(), cn, cd, &sv)?;
            q.gdn_rec_segs(s, w.o.ptr(), w.conv.ptr(), w.gp.ptr().add::<f32>(cd + vd), ldp, gd.dt.ptr(), gd.a.ptr(), gd.ssm.ptr(),
                sn, c.gk, c.gv, c.eps, &sv)?;
            for sg in segs.iter().filter(|g| g.ro) {
                let gp = w.gp.ptr().add::<f32>(sg.r0 * ldp);
                kn.copy2d(s, gd.vgp.ptr().add::<f32>(sg.slot * VMAX * ldp), ldp, gp, ldp, sg.n, ldp)?;
            }
        }
        for sg in segs.iter().filter(|_| !seg_ok) {
            let gp = w.gp.ptr().add::<f32>(sg.r0 * ldp);
            if sg.n >= 64 && env_flag("Q4_CONV_PAR", true) {
                // prompt rows: rows in parallel (same bits), then the state advanced once
                let st = gd.conv_state.ptr().add::<f32>(sg.slot * cn);
                s.launch(&kn.gdn_conv_p, (g256(cd), sg.n.div_ceil(16) as u32), 256, 0, (w.conv.ptr().add::<f32>(sg.r0 * cd), gp,
                    ldp as u32, gd.conv_w.ptr(), st, sg.n as u32, cd as u32, kn.gconv))?;
                if !sg.ro {
                    s.launch(&kn.gdn_conv_adv, g256(cd), 256, 0, (st, gp, ldp as u32, sg.n as u32, cd as u32))?;
                }
            } else {
                s.launch(&kn.gdn_conv, g256(cd), 256, 0, (w.conv.ptr().add::<f32>(sg.r0 * cd), gp, ldp as u32, gd.conv_w.ptr(),
                    gd.conv_state.ptr().add::<f32>(sg.slot * cn), sg.n as u32, cd as u32, sg.ro as u32, kn.gconv))?;
            }
            if gdn_chunked && !sg.ro {
                // prompt kind: fe-q4f's chunked delta rule (chunks of 32 rows from the segment's first row; bit-invariant
                // under prompt cuts at multiples of 32 positions)
                kn.fast.as_ref().unwrap().gdn_prompt_k(s, c.gk, w.o.ptr().add::<f32>(sg.r0 * vd), w.conv.ptr().add::<f32>(sg.r0 * cd),
                    gp.add::<f32>(cd + vd), ldp, gd.a.ptr(), gd.dt.ptr(), gd.ssm.ptr().add::<f32>(sg.slot * sn), sg.n)?;
            } else {
                s.launch(&kn.gdn_rec, c.gv as u32, 512, 0, (w.o.ptr().add::<f32>(sg.r0 * vd), w.conv.ptr().add::<f32>(sg.r0 * cd),
                    gp.add::<f32>(cd + vd), ldp as u32, gd.dt.ptr(), gd.a.ptr(), gd.ssm.ptr().add::<f32>(sg.slot * sn),
                    sg.n as u32, c.gk as u32, c.gv as u32, c.eps, sg.ro as u32, kn.gconv))?;
            }
            if sg.ro {
                kn.copy2d(s, gd.vgp.ptr().add::<f32>(sg.slot * VMAX * ldp), ldp, gp, ldp, sg.n, ldp)?;
            }
        }
        if !gn_done {
            s.launch(&kn.gdn_gnorm, (rows as u32, c.gv.div_ceil(8) as u32), 256, 0, (w.y.ptr(), w.o.ptr(),
                w.gp.ptr().add::<f32>(cd), ldp as u32, gd.norm.ptr(), c.gv as u32, c.eps, kn.gnbf))?;
        }
        if self.fuse_out() {
            self.out_combine(&gd.out, w.y.ptr(), rows)?;
            return Ok(true);
        }
        kn.lin(s, &gd.out, w.y.ptr(), w.out.ptr(), rows, 1.0, false)?;
        if self.taps.on {
            let il = l as i32;
            let (cv, o, out) = (w.conv.ptr(), w.o.ptr(), w.out.ptr());
            self.tap("linear_attn.conv_out", il, cv, rows, cd)?;
            self.tap("linear_attn.core_out", il, o, rows, vd)?;
            self.tap("linear_attn.out", il, out, rows, c.d)?;
        }
        Ok(false)
    }

    /// Returns true when the out projection was fused with the hc combine (w.res updated, w.out not written).
    unsafe fn attn(&mut self, l: usize, segs: &[Seg], rows: usize) -> Result<bool> {
        self.attn_part(l, segs, rows, 7)
    }

    /// The attention layer in parts: 1 = q|gate, k, v projection (position-free), 2 = rope + cache store, indexer,
    /// QSA selection and attention (position-dependent: eager in graph mode), 4 = out projection (position-free;
    /// returns the fused flag). attn = all three in order.
    unsafe fn attn_part(&mut self, l: usize, segs: &[Seg], rows: usize, part: u8) -> Result<bool> {
        let c = self.c.clone();
        let qd = c.n_head * c.head_dim;
        let kvd = c.n_kv * c.head_dim;
        let ldq = 2 * qd + 2 * kvd;
        let half = c.n_rot / 2;
        for sg in segs.iter().filter(|_| part & 1 != 0) {
            if sg.pos0 + sg.n > self.ctx {
                bail!("context full ({} cells)", self.ctx);
            }
        }
        {
            let (kn, s, w) = (&self.kn, &self.s, &self.w);
            let Mixer::Attn(at) = &self.layers[l].mix else { unreachable!() };
            if part & 1 != 0 {
                kn.lin(s, &at.qkv, w.mixed.ptr(), w.aq.ptr(), rows, 1.0, false)?;
            }
            if kn.atbf != 0 && part & 1 != 0 {
                // the reference q|gate, k, v projections are bf16 tensors
                s.launch(&kn.round_bf16, g256(rows * ldq), 256, 0, (w.aq.ptr(), (rows * ldq) as u32))?;
            }
            for sg in segs.iter().filter(|_| part & 2 != 0) {
                let aq = w.aq.ptr().add::<f32>(sg.r0 * ldq);
                let (co, pg) = self.kv_at(sg.slot, kvd, false);
                s.launch(&kn.attn_prep, (sg.n as u32, (c.n_head + c.n_kv) as u32), c.head_dim as u32, 0,
                    (w.q.ptr().add::<f32>(sg.r0 * qd), at.kc.ptr().add::<u16>(co), at.vc.ptr().add::<u16>(co), aq, ldq as u32,
                        (2 * c.head_dim) as u32, aq.add::<f32>(2 * qd), aq.add::<f32>(2 * qd + kvd), ldq as u32, at.qn.ptr(),
                        at.kn.ptr(), self.rope_cs.ptr().add::<f32>(sg.pos0 * half), self.rope_sn.ptr().add::<f32>(sg.pos0 * half),
                        c.n_head as u32, c.n_kv as u32, c.n_rot as u32, sg.pos0 as u32, c.eps, pg.0, pg.1, kn.atbf))?;
            }
            let Mixer::Attn(at) = &self.layers[l].mix else { unreachable!() };
            if part & 2 != 0 {
                kn.lin_same_x(s, &at.iqk, w.mixed.ptr(), w.iqk.ptr(), rows, 1.0, false)?;
            }
        }
        for sg in segs.iter().filter(|_| part & 2 != 0) {
            let sel = self.qsa_select(l, sg)?;
            let (kn, s, w) = (&self.kn, &self.s, &self.w);
            let Mixer::Attn(at) = &self.layers[l].mix else { unreachable!() };
            let scale = 1.0 / (c.head_dim as f32).sqrt();
            let (co, pg) = self.kv_at(sg.slot, kvd, true);
            if self.qattn() {
                // fe-q4f's attention over groups + tail: decode kind 128 cells a block (+ merge), prompt kind one
                // block a row; a row's bits depend on its own cell count only
                let q = self.kn.fast.as_ref().unwrap();
                let pf = self.kn.pf.get();
                if pf && env_flag("Q4_ATTN_PTC", true) {
                    // prompt rows: fe-q4f's tensor-core attention (row-independent bits)
                    let qsa = (sel == 2).then(|| (w.qsel.ptr(), w.qnsel.ptr(), c.idx_budget / c.kpool, c.kpool));
                    q.attn_prompt_pg(s, w.att.ptr().add::<f32>(sg.r0 * qd), w.q.ptr().add::<f32>(sg.r0 * qd),
                        at.kc.ptr().add::<u16>(co), at.vc.ptr().add::<u16>(co), w.aq.ptr().add::<f32>(sg.r0 * ldq + c.head_dim),
                        ldq, 2 * c.head_dim, c.n_head, c.n_kv, sg.pos0, sg.n, scale, qsa, pg)?;
                    continue;
                }
                let chunk = if pf { 4096 } else { 128 };
                let step = if pf { sg.n } else { QATTN_ROWS };
                let mut r = 0;
                while r < sg.n {
                    let n = step.min(sg.n - r);
                    let rr = sg.r0 + r;
                    let qsa = (sel == 2).then(|| (w.qsel.ptr().add::<u32>(r * c.idx_budget / c.kpool),
                        w.qnsel.ptr().add::<i32>(r), c.idx_budget / c.kpool, c.kpool));
                    q.attn_pg(s, w.att.ptr().add::<f32>(rr * qd), w.q.ptr().add::<f32>(rr * qd), at.kc.ptr().add::<u16>(co),
                        at.vc.ptr().add::<u16>(co), w.aq.ptr().add::<f32>(rr * ldq + c.head_dim), ldq, 2 * c.head_dim,
                        c.n_head, c.n_kv, sg.pos0 + r, n, scale, qsa, chunk, w.qpart.ptr(), pg)?;
                    r += n;
                }
                continue;
            }
            let (selp, selnp) = if sel == 1 { (w.sel.ptr(), w.seln.ptr()) } else { (DevPtr::NULL, DevPtr::NULL) };
            s.launch(&kn.attn, (sg.n as u32, c.n_head as u32), 256, 0, (w.att.ptr().add::<f32>(sg.r0 * qd),
                w.q.ptr().add::<f32>(sg.r0 * qd), at.kc.ptr().add::<u16>(co), at.vc.ptr().add::<u16>(co),
                w.aq.ptr().add::<f32>(sg.r0 * ldq + c.head_dim), ldq as u32, (2 * c.head_dim) as u32, c.n_head as u32,
                c.n_kv as u32, sg.pos0 as u32, scale, selp, selnp, (c.idx_budget + c.kpool - 1) as u32, pg.0, pg.1, kn.atbf))?;
        }
        if part & 4 == 0 {
            return Ok(false);
        }
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        let Mixer::Attn(at) = &self.layers[l].mix else { unreachable!() };
        if self.fuse_out() {
            self.out_combine(&at.wo, w.att.ptr(), rows)?;
            return Ok(true);
        }
        kn.lin(s, &at.wo, w.att.ptr(), w.out.ptr(), rows, 1.0, false)?;
        if self.taps.on {
            let il = l as i32;
            let (q, att, out) = (w.q.ptr(), w.att.ptr(), w.out.ptr());
            self.tap("self_attn.q_roped", il, q, rows, qd)?;
            self.tap("self_attn.gated", il, att, rows, qd)?;
            self.tap("self_attn.out", il, out, rows, c.d)?;
        }
        Ok(false)
    }

    /// QSA for one item (layer l): store its raw indexer keys, pool the groups it completes, and when a row sees more
    /// than budget / kp complete groups select the top groups + the open tail into w.sel / w.seln (else dense, which
    /// is the same set). Returns whether a selection was made.
    unsafe fn qsa_select(&mut self, l: usize, sg: &Seg) -> Result<u8> {
        let c = self.c.clone();
        let (kp, dd) = (c.kpool, c.idx_dim);
        let ldi = (c.idx_heads + 1) * dd;
        let (pos0, rows) = (sg.pos0, sg.n);
        let b_lo = pos0 / kp;
        let b_hi = (pos0 + rows) / kp;
        let half = c.n_rot / 2;
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        let Mixer::Attn(at) = &self.layers[l].mix else { unreachable!() };
        let raw = at.raw.ptr().add::<f32>(sg.slot * self.rring * dd);
        let rr = self.rring;
        let pooled = at.pooled.ptr().add::<u16>(sg.slot * (self.ctx / kp + 1) * dd);
        let iqk = w.iqk.ptr().add::<f32>(sg.r0 * ldi);
        let p0 = pos0 % rr;
        let n1 = rows.min(rr - p0);
        kn.copy2d(s, raw.add::<f32>(p0 * dd), dd, iqk.add::<f32>(c.idx_heads * dd), ldi, n1, dd)?;
        if rows > n1 {
            kn.copy2d(s, raw, dd, iqk.add::<f32>(n1 * ldi + c.idx_heads * dd), ldi, rows - n1, dd)?;
        }
        let nb = b_hi - b_lo;
        if nb > 0 {
            // the reference's bf16 chain (round raw, mean, norm, rope) into bf16 pooled keys
            s.launch(&kn.idx_key_b, nb as u32, dd as u32, 0, (pooled.add::<u16>(b_lo * dd), raw, at.ikn.ptr(),
                self.rope_cs.ptr().add::<f32>(b_lo * kp * half), self.rope_sn.ptr().add::<f32>(b_lo * kp * half), b_lo as u32,
                kp as u32, c.n_rot as u32, (kp * half) as u32, c.eps, (rr / kp) as u32, kn.atbf))?;
        }
        let nv_max = (pos0 + rows) / kp;
        let top = c.idx_budget / kp;
        if nv_max <= top && !env_flag("Q4_QSA_FORCE", false) {
            return Ok(0);
        }
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        let Mixer::Attn(at) = &self.layers[l].mix else { unreachable!() };
        kn.copy2d(s, w.iqv.ptr(), c.idx_heads * dd, iqk, ldi, rows, c.idx_heads * dd)?;
        s.launch(&kn.idx_q_b, (rows as u32, c.idx_heads as u32), dd as u32, 0, (w.iqv.ptr(), at.iqn.ptr(),
            self.rope_cs.ptr().add::<f32>(pos0 * half), self.rope_sn.ptr().add::<f32>(pos0 * half), c.idx_heads as u32,
            c.n_rot as u32, half as u32, c.eps, kn.atbf))?;
        let tc = kn.pf.get() && c.idx_heads == 4 && dd == 128 && env_flag("Q4_IDX_TC", true);
        let qb = kn.xb.get();
        if tc {
            // prompt rows: scores on tensor cores (q is bf16-valued after the reference chain: exact as bf16)
            kn.copy_to_bf16(s, qb, w.iqv.ptr(), rows * c.idx_heads * dd)?;
        }
        let ldsel = c.idx_budget + kp - 1;
        // 0 = host selection, 1 = device cells (w.sel), 2 = device groups (w.qsel)
        let mode = if self.qattn() { 2u8 } else if self.idx_cap.is_none() && env_flag("Q4_QSA_DEV", true) { 1 } else { 0 };
        let mut sc = if mode == 0 { vec![0f32; rows * nv_max] } else { vec![] };
        // scores in pieces of score_rows() rows (a row's scores and selection read only that row: same bits), so
        // w.score holds score_rows x (ctx / kp + 1), not rows_max x it
        for r0 in (0..rows).step_by(score_rows()) {
            let n = (rows - r0).min(score_rows());
            let p0 = pos0 + r0;
            if tc {
                s.launch(&kn.idx_score_tc, ((n * 4).div_ceil(128) as u32, nv_max.div_ceil(128) as u32), 256, 48 * 1024,
                    (w.score.ptr(), qb.add::<u16>(r0 * c.idx_heads * dd), pooled, n as u32, p0 as u32, kp as u32,
                    nv_max as u32, 1.0 / (dd as f32).sqrt()))?;
            } else {
                s.launch(&kn.idx_score, (n as u32, nv_max.div_ceil(8) as u32), 256, 0, (w.score.ptr(),
                    w.iqv.ptr().add::<f32>(r0 * c.idx_heads * dd), pooled, c.idx_heads as u32, p0 as u32, kp as u32,
                    nv_max as u32, 1.0 / (dd as f32).sqrt()))?;
            }
            match mode {
                2 => {
                    let q = self.kn.fast.as_ref().unwrap();
                    q.qsa_topk(s, w.qsel.ptr().add::<u32>(r0 * top), w.qnsel.ptr().add::<i32>(r0), w.score.ptr(), nv_max,
                        p0, n, kp, top)?;
                }
                1 => {
                    // device selection: same cells, same order as the host path below
                    s.launch(&kn.qsa_select, n as u32, 1024, 0, (w.sel.ptr().add::<u32>(r0 * ldsel),
                        w.seln.ptr().add::<u32>(r0), w.score.ptr(), nv_max as u32, p0 as u32, kp as u32, top as u32,
                        ldsel as u32))?;
                }
                _ => {
                    s.sync()?;
                    fe_cuda::memcpy_dtoh(&mut sc[r0 * nv_max..(r0 + n) * nv_max], w.score.ptr())?;
                }
            }
        }
        if mode != 0 {
            return Ok(mode);
        }
        let mut sel = vec![0u32; rows * ldsel];
        let mut seln = vec![0u32; rows];
        // rows in parallel (each row's selection depends on its own scores only)
        let picked: Vec<Option<Vec<u32>>> = {
            use rayon::prelude::*;
            sel.par_chunks_mut(ldsel).zip(seln.par_iter_mut()).enumerate().map(|(r, (srow, sn))| {
                let p = pos0 + r;
                let nv = (p + 1) / kp;
                let mut n = 0;
                let mut out = None;
                if nv <= top {
                    for cell in 0..=p {
                        srow[n] = cell as u32;
                        n += 1;
                    }
                } else {
                    let row = &sc[r * nv_max..r * nv_max + nv];
                    let mut ord: Vec<u32> = (0..nv as u32).collect();
                    ord.select_nth_unstable_by(top - 1, |&a, &b| row[b as usize].partial_cmp(&row[a as usize]).unwrap().then(a.cmp(&b)));
                    let mut chosen = ord[..top].to_vec();
                    chosen.sort();
                    for &b in &chosen {
                        for k in 0..kp {
                            srow[n] = (b as usize * kp + k) as u32;
                            n += 1;
                        }
                    }
                    for k in (0..(p + 1) % kp).rev() {
                        srow[n] = (p - k) as u32;
                        n += 1;
                    }
                    out = Some(chosen);
                }
                *sn = n as u32;
                out
            }).collect()
        };
        if let Some((from, map)) = self.idx_cap.as_mut() {
            if l < self.n_trunk {
                for (r, ch) in picked.into_iter().enumerate() {
                    let p = pos0 + r;
                    if let (true, Some(ch)) = (p >= *from, ch) {
                        let mut g: Vec<i32> = ch.iter().map(|&b| b as i32).collect();
                        g.resize(top, -1);
                        map.entry(l).or_default().push((p as u32, g));
                    }
                }
            }
        }
        fe_cuda::memcpy_htod(self.w.sel.ptr(), &sel)?;
        fe_cuda::memcpy_htod(self.w.seln.ptr(), &seln)?;
        Ok(1)
    }

    /// The MoE block + hc combine with fe-q4f's kernels (device routing), 32-row blocks; the streams w.res are
    /// updated in place. Needs the mlp hc_mix of the same step (its injection logits in the blocks' ws.lo).
    /// Returns false (nothing done) when the fast path does not apply (slow kernels, BF16 experts, taps of the MoE).
    unsafe fn ffn_fast(&mut self, l: usize, rows: usize) -> Result<bool> {
        let c = self.c.clone();
        let tapping = self.taps.on && (self.taps.only.is_empty() || self.taps.only.iter().any(|n| n.starts_with("mlp.")));
        if self.kn.fast.is_some() && !self.kn.pf.get() {
            self.grow_wss(rows)?;
        }
        let (Some(q), Ex::Fp4(ex)) = (&self.kn.fast, &self.layers[l].ffn.ex) else { return Ok(false) };
        if tapping || (self.kn.pf.get() && self.wsp.is_none() && self.pfk.is_some() && ex.pf.is_some()) {
            return Ok(false);
        }
        let f = &self.layers[l].ffn;
        let mw = fe_q4f::MoeW { router: f.router.w.ptr(), sh_gate: f.sh_gate.w.ptr(), sh_gu: f.sh_gu.w.ptr(),
            sh_down: f.sh_down.w.ptr(), gu_c: ex.gu_c.ptr(), gu_s: ex.gu_s.ptr(), gs_gu: ex.gs_gu.ptr(), in_gu: ex.in_gu.ptr(),
            dn_c: ex.dn_c.ptr(), dn_s: ex.dn_s.ptr(), gs_dn: ex.gs_dn.ptr(), in_dn: ex.in_dn.ptr(),
            in_gu_full: ex.in_gu_full.as_ref().map_or(ex.in_gu.ptr(), |b| b.ptr()), emap: ex.emap.as_ref().map_or(DevPtr::NULL, |b| b.ptr()) };
        let hd = c.hc_dim();
        let off_on = !ex.h_emap.is_empty();
        let (s, w) = (&self.s, &self.w);
        if let (true, Some(wp)) = (self.kn.pf.get(), self.wsp.as_ref()) {
            ensure!(self.tp.is_none(), "Q4_TP: the prompt MoE is the grouped one (not Q4_PF_MOE=q4f)");
            ensure!(!off_on, "Q4_RESIDENT: the q4f prompt MoE (Q4_PF_MOE=q4f) does not take CPU experts");
            // prompt kind, Q4_PF_MOE=q4f: fe-q4f's sorted NVFP4 tensor-core MoE (device routing, no host sync);
            // a row's bits do not depend on the other rows
            for r0 in (0..rows).step_by(wp.rows) {
                let n = (rows - r0).min(wp.rows);
                self.kn.copy2d(s, wp.lo.ptr().add::<f32>(fe_q4f::LOWRANK), fe_q4f::LO_LD, w.inj.ptr().add::<f32>(r0 * c.hc),
                    c.hc, n, c.hc)?;
                q.moe_prompt(s, wp, &mw, w.mixed.ptr().add::<f32>(r0 * c.d), c.d, w.res.ptr().byte_add(r0 * hd * self.kn.res_es()), n,
                    None, None)?;
            }
            let p = self.w.res.ptr();
            self.tap("after_mlp", l as i32, p, rows, hd)?;
            return Ok(true);
        }
        if let Some(tp) = self.tp.as_ref() {
            // Q4_TP: this rank routed experts (the rest are mapped out) into tp.part, the all-reduce, then the combine
            // (shared expert, gate, stream update) from the summed routed output
            ensure!(!self.kn.pf.get(), "Q4_TP: decode kind only");
            q.tp_partial.set(true);
            let mut r = Ok(());
            for (b, r0) in (0..rows).step_by(fe_q4f::MAXROWS).enumerate() {
                let n = (rows - r0).min(fe_q4f::MAXROWS);
                r = q.moe_off(s, &self.wss[b], &mw, w.mixed.ptr().add::<f32>(r0 * c.d), c.d, w.res.ptr().byte_add(r0 * hd * self.kn.res_es()),
                    n, Some(tp.part.ptr().add::<f32>(r0 * c.d)), None, None);
                if r.is_err() {
                    break;
                }
            }
            q.tp_partial.set(false);
            r?;
            let (red, part) = (tp.red.ptr(), tp.part.ptr());
            self.tp_ar(red, part, rows, 2 * l + 1)?;
            for (b, r0) in (0..rows).step_by(fe_q4f::MAXROWS).enumerate() {
                let n = (rows - r0).min(fe_q4f::MAXROWS);
                let ws = &self.wss[b];
                self.s.launch(&q.tp_fin, ((c.d / 256) as u32, n as u32), 256, 0, (w.res.ptr().byte_add(r0 * hd * self.kn.res_es()),
                    red.add::<f32>(r0 * c.d), ws.sh.ptr(), ws.lg.ptr(), fe_q4f::LG_LD as u32, ws.lo.ptr().add::<f32>(fe_q4f::LOWRANK),
                    fe_q4f::LO_LD as u32, DevPtr::NULL, q.res_fl()))?;
            }
            let p = self.w.res.ptr();
            self.tap("after_mlp", l as i32, p, rows, hd)?;
            return Ok(true);
        }
        for (b, r0) in (0..rows).step_by(fe_q4f::MAXROWS).enumerate() {
            let n = (rows - r0).min(fe_q4f::MAXROWS);
            if self.kn.pf.get() {
                // prompt mode ran the slow hc mix: its injection logits are in w.inj
                self.kn.copy2d(s, self.wss[b].lo.ptr().add::<f32>(fe_q4f::LOWRANK), fe_q4f::LO_LD,
                    w.inj.ptr().add::<f32>(r0 * c.hc), c.hc, n, c.hc)?;
            }
            let o = if off_on {
                let cs = self.cpu.as_mut().ok_or_else(|| anyhow::anyhow!("Q4_RESIDENT without a CPU executor"))?;
                Some(cs.dev_call(l))
            } else {
                None
            };
            q.moe_off(s, &self.wss[b], &mw, w.mixed.ptr().add::<f32>(r0 * c.d), c.d, w.res.ptr().byte_add(r0 * hd * self.kn.res_es()), n,
                None, None, o.as_ref())?;
        }
        let p = self.w.res.ptr();
        self.tap("after_mlp", l as i32, p, rows, hd)?;
        Ok(true)
    }

    /// Fork: the side streams wait for the main stream's work so far.
    fn fork(&self) -> Result<()> {
        self.s.record(&self.ev_fork)?;
        for (a, _) in &self.aux {
            a.wait(&self.ev_fork)?;
        }
        Ok(())
    }
    /// Join: the main stream waits for every side stream.
    fn join(&self) -> Result<()> {
        for (a, e) in &self.aux {
            a.record(e)?;
            self.s.wait(e)?;
        }
        Ok(())
    }
    /// The stream for the i-th independent launch of a fork (main when there are no side streams).
    fn lane_stream(&self, i: usize) -> &Stream {
        if self.aux.is_empty() { &self.s } else { &self.aux[i % self.aux.len()].0 }
    }

    /// Routed experts of prompt rows, grouped by expert: gather + NVFP4 quant (decode's codes), per expert the fe-fp4
    /// block-scaled tensor-core GEMMs gate|up (bf16 out) and down, SwiGLU + quant between, combine in slot order into
    /// w.moe. Each expert segment starts on a 128-row tile; padding rows are zero. A row's result depends only on its
    /// own inputs (row-independent GEMMs), so chunking and batching keep the bits.
    unsafe fn moe_pf(&mut self, l: usize, rows: usize, ids: &[i32], wts: &[f32]) -> Result<()> {
        let c = self.c.clone();
        let (k, f, ne, tk) = (c.d, c.ff, c.n_expert, c.topk);
        let Ex::Fp4(ex) = &self.layers[l].ffn.ex else { unreachable!() };
        let xp = ex.pf.as_ref().unwrap();
        let t0 = std::time::Instant::now();
        // Q4_RESIDENT: card items by slot; the CPU items (id 1024 + expert in ids_c) go to rows nd.. of pb.y
        let cpu_on = !ex.h_emap.is_empty();
        // Q4_TP: the experts of the other ranks (1024 + e in the map) are theirs: skipped here, no CPU items
        let tp = self.tp.is_some();
        let (ids_m, ids_c): (Vec<i32>, Vec<i32>) = if cpu_on {
            ids.iter().map(|&e| {
                let m = if e < 0 { -1 } else { ex.h_emap[e as usize] };
                if m >= 1024 { (-1, if tp { -1 } else { m }) } else { (m, -1) }
            }).unzip()
        } else {
            (vec![], vec![])
        };
        let ids: &[i32] = if cpu_on { &ids_m } else { ids };
        let mut cnt = vec![0usize; ne];
        for &e in ids {
            if e >= 0 {
                cnt[e as usize] += 1;
            }
        }
        let mut off = vec![0usize; ne + 1];
        for e in 0..ne {
            off[e + 1] = off[e] + cnt[e].next_multiple_of(128);
        }
        let nd = off[ne];
        let ncpu = ids_c.iter().filter(|&&e| e >= 0).count();
        let pb = self.pfb.as_ref().unwrap();
        ensure!(nd + ncpu <= pb.nd_max, "moe_pf: {nd} grouped rows + {ncpu} CPU rows > {}", pb.nd_max);
        let mut src = vec![u32::MAX; nd];
        let mut g1 = vec![0f32; nd];
        let mut g2 = vec![0f32; nd];
        let mut dest = vec![-1i32; rows * tk];
        let mut fill = off.clone();
        for r in 0..rows {
            for sl in 0..tk {
                let e = ids[r * tk + sl];
                if e < 0 {
                    continue;
                }
                let e = e as usize;
                let d = fill[e];
                fill[e] += 1;
                src[d] = r as u32;
                dest[r * tk + sl] = d as i32;
            }
        }
        // Q4_STAGE: a staged piece splits its CPU items between the CPU pool (tail groups, rows nd ..) and the card
        // (rows after them); without staging every CPU item is the pool's
        let staged = ncpu > 0 && self.stage.as_ref().is_some_and(|sg| rows >= sg.min_rows);
        let cut = if staged { self.stage.as_ref().unwrap().plan(l, &ids_c) } else { 0 };
        let on_cpu = |e: i32| !staged || self.stage.as_ref().unwrap().tail(l, (e - 1024) as usize, cut);
        let mut j = nd;
        for pass in [true, false] {
            for (i, &e) in ids_c.iter().enumerate() {
                if e >= 0 && on_cpu(e) == pass {
                    dest[i] = j as i32;
                    j += 1;
                }
            }
        }
        let ids_h: Vec<i32> = ids_c.iter().map(|&e| if e >= 0 && on_cpu(e) { e } else { -1 }).collect();
        let ids_s: Vec<i32> = ids_c.iter().map(|&e| if e >= 0 && !on_cpu(e) { e } else { -1 }).collect();
        let ncpu_h = ids_h.iter().filter(|&&e| e >= 0).count();
        for e in 0..ne {
            for d in off[e]..off[e + 1] {
                g1[d] = 1.0 / ex.h_in_gu[e];
                g2[d] = 1.0 / ex.h_in_dn[e];
            }
        }
        let async_up = env_flag("Q4_ASYNC_UP", true);
        let pull = std::env::var("Q4_ASYNC_UP").map_or(true, |v| v == "2");
        if async_up && self.pin.is_none() {
            // src, g1, g2 (nd_max each), dest + wts (rows * topk each), the stage lists (3 x rows * topk), alignment
            let rm = self.rows_max;
            self.pin = Some(PinUp::new(4 * (3 * pb.nd_max + 5 * rm * tk) + 16 * 256)?);
        }
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        let fk = self.pfk.as_ref().unwrap();
        let t1 = std::time::Instant::now();
        if let (true, Some(pu)) = (async_up, self.pin.as_ref()) {
            // stream-ordered uploads from pinned memory: no context sync, so the staging copy stream keeps running
            let pk = pull.then_some(kn);
            pu.reset();
            pu.up(s, pk, pb.src.ptr(), &src)?;
            pu.up(s, pk, pb.g1.ptr(), &g1)?;
            pu.up(s, pk, pb.g2.ptr(), &g2)?;
            pu.up(s, pk, pb.dest.ptr(), &dest)?;
            pu.up(s, pk, w.ewts.ptr(), wts)?;
        } else {
            s.sync()?;
            fe_cuda::memcpy_htod(pb.src.ptr(), &src)?;
            fe_cuda::memcpy_htod(pb.g1.ptr(), &g1)?;
            fe_cuda::memcpy_htod(pb.g2.ptr(), &g2)?;
            fe_cuda::memcpy_htod(pb.dest.ptr(), &dest)?;
            fe_cuda::memcpy_htod(w.ewts.ptr(), wts)?;
        }
        let t2 = std::time::Instant::now();
        let x_async = self.x_queued && ncpu_h > 0;
        let xh = if ncpu_h > 0 && !x_async {
            let mut v = vec![0f32; rows * k];
            fe_cuda::memcpy_dtoh(&mut v, w.mixed.ptr())?;
            v
        } else {
            vec![]
        };
        if env_flag("Q4_HOST_T", false) {
            eprintln!("host_t moe_pf l{l}: prep {:.0} us, sync {:.0} us, htod {:.0} us (nd {nd})", (t1 - t0).as_secs_f64() * 1e6,
                (t2 - t1).as_secs_f64() * 1e6, t2.elapsed().as_secs_f64() * 1e6);
        }
        if nd == 0 {
            // every routed item of this piece is a CPU one (a 1-row piece hits it in ~0.5% of layers): no grouped
            // rows, so no x quant, GEMMs or activation; the CPU / staged items and the combine still run
        } else if env_flag("Q4_QX_T", true) {
            // token-major: each x row read once for its topk items (same codes / scales), padding rows untouched
            let nb = (rows * k / 16) as u32;
            s.launch(&kn.pf_qx_t, nb.div_ceil(256), 256, 0, (pb.c1.ptr(), pb.s1.ptr(), w.mixed.ptr(), pb.dest.ptr(), pb.g1.ptr(),
                k as u32, rows as u32, tk as u32))?;
        } else {
            let nb = (nd * k / 16) as u32;
            s.launch(&kn.pf_qx, nb.div_ceil(256), 256, 0, (pb.c1.ptr(), pb.s1.ptr(), w.mixed.ptr(), pb.src.ptr(), pb.g1.ptr(),
                k as u32, nd as u32))?;
        }
        let (kt1, kt2) = (k / 128, f / 128);
        self.fork()?;
        for (i, e) in (0..ne).filter(|&e| cnt[e] > 0).enumerate() {
            let d0 = off[e];
            fk.gemm_fp4(self.lane_stream(i), pb.h.ptr().add::<u16>(d0 * 2 * f), 2 * f, pb.c1.ptr().byte_add(d0 * k / 2),
                pb.s1.ptr().byte_add(d0 / 128 * kt1 * 1024), ex.gu_c.ptr().byte_add(e * 2 * f * k / 2),
                xp.gu_st.ptr().byte_add(e * (2 * f / 128) * kt1 * 1024), xp.alpha_gu.ptr().add::<f32>(e * 2 * f), None,
                cnt[e], 2 * f, k)?;
        }
        self.join()?;
        let nb2 = (nd * f / 16) as u32;
        if nb2 > 0 {
            s.launch(&kn.pf_act, nb2.div_ceil(256), 256, 0, (pb.c2.ptr(), pb.s2.ptr(), pb.h.ptr(), pb.src.ptr(), pb.g2.ptr(),
                f as u32, nd as u32))?;
        }
        self.fork()?;
        for (i, e) in (0..ne).filter(|&e| cnt[e] > 0).enumerate() {
            let d0 = off[e];
            fk.gemm_fp4(self.lane_stream(i), pb.y.ptr().add::<u16>(d0 * k), k, pb.c2.ptr().byte_add(d0 * f / 2),
                pb.s2.ptr().byte_add(d0 / 128 * kt2 * 1024), ex.dn_c.ptr().byte_add(e * k * f / 2),
                xp.dn_st.ptr().byte_add(e * (k / 128) * kt2 * 1024), xp.alpha_dn.ptr().add::<f32>(e * k), None,
                cnt[e], k, f)?;
        }
        self.join()?;
        if let Some(lt) = self.lt.as_ref() {
            self.s.record(&lt.ev[1])?;
        }
        let adapt = staged && self.stage.as_ref().is_some_and(|sg| sg.adapt);
        if adapt && self.adapt_ev.is_none() {
            self.adapt_ev = Some((fe_cuda::Event::new()?, fe_cuda::Event::new()?));
        }
        if adapt {
            self.s.record(&self.adapt_ev.as_ref().unwrap().0)?;
        }
        if staged {
            // queued on the card first: the pool's items below overlap the staged groups
            self.stage_items(l, rows, nd + ncpu_h, &ids_s, cut)?;
        }
        if adapt {
            self.s.record(&self.adapt_ev.as_ref().unwrap().1)?;
        }
        if let Some(lt) = self.lt.as_ref() {
            self.s.record(&lt.ev[2])?;
        }
        if ncpu_h > 0 {
            // the CPU items run while the card does the resident (and staged) groups; their bf16 rows go after the card's
            let tw = std::time::Instant::now();
            let xs: &[f32] = if x_async {
                let (xb, _, xe) = self.xpin.as_ref().unwrap();
                xe.sync()?;
                &xb.as_slice()[..rows * k]
            } else {
                &xh
            };
            let xwait = tw.elapsed().as_secs_f64() * 1e3;
            if async_up && self.ypin.as_ref().is_none_or(|y| y.len() < ncpu_h * k) {
                self.ypin = Some(fe_cuda::HostBuffer::alloc((self.rows_max * tk).max(ncpu_h) * k)?);
            }
            let mut yv = vec![];
            let yb: &mut [u16] = match (async_up, self.ypin.as_mut()) {
                (true, Some(y)) => &mut y.as_mut_slice()[..ncpu_h * k],
                _ => {
                    yv = vec![0u16; ncpu_h * k];
                    &mut yv
                }
            };
            let t0 = std::time::Instant::now();
            if let Some(lt) = self.lt.as_mut() {
                lt.host[1] = t0;
            }
            self.cpu.as_mut().ok_or_else(|| anyhow::anyhow!("Q4_RESIDENT without a CPU executor"))?
                .host_run(l, rows, xs, &ids_h, yb)?;
            if adapt {
                self.adapt_pend = Some((t0.elapsed().as_secs_f64() * 1e3, ncpu_h, cut));
            }
            if env_flag("Q4_CPU_T", false) {
                // diagnostics: the prompt piece's CPU items for this layer, wall time of host_run alone
                let est = self.stage.as_ref().filter(|sg| sg.adapt).map(|sg| sg.estimates());
                eprintln!("q4 cpu l{l}: {rows} rows, {ncpu_h} items, host_run {:.2} ms, x wait {xwait:.2} ms, cut {cut}{}",
                    t0.elapsed().as_secs_f64() * 1e3, est.map_or(String::new(), |(i, g)| format!(", est {i:.2} us/item {g:.2} ms/group")));
            }
            if async_up && pull && (ncpu_h * k) % 2 == 0 {
                // Q4_ASYNC_UP=2: a copy kernel reads the mapped pinned y (no copy engine, so it does not wait behind the
                // staging group copies already queued on the copy stream)
                let yd = self.ypin.as_ref().unwrap().dev();
                unsafe { self.kn.copy2d(&self.s, pb.y.ptr().add::<u16>(nd * k), 0, yd, 0, 1, ncpu_h * k / 2)? };
            } else if async_up {
                // pinned -> device on the engine stream, before the combine; the buffer is not written again until the
                // next layer's router readback has drained the stream
                unsafe { self.s.memcpy_htod(pb.y.ptr().add::<u16>(nd * k), yb)? };
            } else {
                fe_cuda::memcpy_htod(pb.y.ptr().add::<u16>(nd * k), yb)?;
            }
        }
        if let Some(lt) = self.lt.as_mut() {
            if ncpu_h > 0 {
                lt.host[2] = std::time::Instant::now();
            } else {
                lt.host[1] = std::time::Instant::now();
                lt.host[2] = lt.host[1];
            }
        }
        if adapt && self.adapt_pend.is_none() {
            self.adapt_pend = Some((0.0, 0, cut));
        }
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        s.launch(&kn.pf_comb, (g256(k), rows as u32), 256, 0, (w.moe.ptr(), pb.y.ptr(), pb.dest.ptr(), w.ewts.ptr(),
            k as u32, tk as u32))?;
        if let Some(lt) = self.lt.as_mut() {
            self.s.record(&lt.ev[3])?;
            lt.armed = true;
        }
        Ok(())
    }

    /// Q4_STAGE: layer l's CPU items (ids_c: 1024 + expert per item, -1 elsewhere; the j-th CPU item's bf16 row is
    /// y row nd + j) on the card, through the copied groups and q4f's decode-semantics kernels: per group the x quant
    /// of its items, gate|up + act (q4f_moe_gu_g), down (q4f_moe_dn_g), the bf16 store into y. The CPU pool's bits.
    unsafe fn stage_items(&self, l: usize, rows: usize, nd: usize, ids_c: &[i32], cut: usize) -> Result<()> {
        let c = self.c.clone();
        let (k, tk) = (c.d, c.topk);
        let sg = self.stage.as_ref().unwrap();
        let q = self.kn.fast.as_ref().unwrap();
        let ly = &sg.layers[l];
        // items bucketed by their expert's position in the layer's CPU list (group = pos / 32, slot = pos % 32)
        let mut cnt = vec![0usize; ly.n + 1];
        let mut its = vec![];
        let mut j = 0usize;
        for (i, &e) in ids_c.iter().enumerate() {
            if e >= 0 {
                let p = ly.pos[(e - 1024) as usize];
                ensure!(p >= 0, "stage: expert {} of layer {l} is not a CPU expert", e - 1024);
                its.push((p as usize, (i / tk) as u32, (nd + j) as u32));
                cnt[p as usize + 1] += 1;
                j += 1;
            }
        }
        for p in 0..ly.n {
            cnt[p + 1] += cnt[p];
        }
        let n = its.len();
        let mut ids = vec![0i32; n];
        let mut rowof = vec![0u32; n];
        let mut dst = vec![0u32; n];
        let mut fill = cnt.clone();
        for &(p, r, d) in &its {
            let o = fill[p];
            fill[p] += 1;
            ids[o] = (p % crate::stage::GROUP) as i32;
            rowof[o] = r;
            dst[o] = d;
        }
        let s = &self.s;
        if let Some(pu) = self.pin.as_ref() {
            let pk = std::env::var("Q4_ASYNC_UP").map_or(true, |v| v == "2").then_some(&self.kn);
            pu.up(s, pk, sg.ids.ptr(), &ids)?;
            pu.up(s, pk, sg.rowof.ptr(), &rowof)?;
            pu.up(s, pk, sg.dst.ptr(), &dst)?;
        } else {
            fe_cuda::memcpy_htod(sg.ids.ptr(), &ids)?;
            fe_cuda::memcpy_htod(sg.rowof.ptr(), &rowof)?;
            fe_cuda::memcpy_htod(sg.dst.ptr(), &dst)?;
        }
        let pb = self.pfb.as_ref().unwrap();
        let x = self.w.mixed.ptr();
        let gp = crate::stage::GROUP;
        let tt = sg.timing.then(std::time::Instant::now);
        sg.begin(l)?;
        let (mut it_max, mut ev0) = (0usize, None);
        if sg.timing {
            let e = fe_cuda::Event::new()?;
            s.record(&e)?;
            ev0 = Some(e);
        }
        for g in 0..cut {
            let [guc, gus, dnc, dns, gsgu, ingu, gsdn, indn] = sg.group(s, l, g)?;
            let (a0, a1) = (cnt[g * gp], cnt[((g + 1) * gp).min(ly.n)]);
            let mut o = a0;
            while o < a1 {
                let m = (a1 - o).min(crate::stage::CAP);
                it_max = it_max.max(m);
                let (idp, rp, dp) = (sg.ids.ptr().add::<i32>(o), sg.rowof.ptr().add::<u32>(o), sg.dst.ptr().add::<u32>(o));
                s.launch(&q.stage_qx, ((m * 128) as u32).div_ceil(256), 256, 0, (sg.pxq.ptr(), sg.pxs.ptr(), x, k as u32, idp, rp,
                    ingu, m as u32))?;
                s.launch(&q.gu_g, ((c.ff as u32) / (8 * fe_q4f::GU_CPW), m as u32), 256, 0, (sg.a.ptr(), x, 0u32, idp,
                    sg.iota.ptr(), guc, gus, gsgu, ingu, sg.pxq.ptr(), sg.pxs.ptr()))?;
                s.launch(&q.dn_g, ((k as u32) / (8 * fe_q4f::DN_CPW), m as u32), 256, 0, (sg.y.ptr(), sg.a.ptr(), idp,
                    sg.iota.ptr(), dnc, dns, gsdn, indn))?;
                s.launch(&q.stage_y, ((m * k) as u32).div_ceil(256), 256, 0, (pb.y.ptr(), sg.y.ptr(), dp, m as u32))?;
                o += m;
            }
            sg.group_done(s)?;
        }
        sg.skip_rest(l, cut)?;
        if let Some(e0) = ev0 {
            let e1 = fe_cuda::Event::new()?;
            s.record(&e1)?;
            s.sync()?;
            let (cp, wt) = sg.times(l, cut)?;
            let ms = e1.elapsed_since(&e0)?;
            eprintln!("stage l{l}: {n} items in {cut} of {} groups (launch max {it_max}), card {ms:.2} ms of which waiting for copies \
                {wt:.2} ms; copies {cp:.2} ms; host {:.2} ms", ly.groups, tt.unwrap().elapsed().as_secs_f64() * 1e3);
        }
        let _ = rows;
        Ok(())
    }

    /// BF16 routed experts (the MTP layer) of prompt rows, grouped by expert: bf16 gather, per expert the bf16
    /// tensor-core GEMMs gate|up and down (f32 out), SwiGLU -> bf16 between, slot-order combine into w.moe.
    unsafe fn bmoe_pf(&mut self, l: usize, rows: usize, ids: &[i32], wts: &[f32]) -> Result<()> {
        let c = self.c.clone();
        let (k, f, ne, tk) = (c.d, c.ff, c.n_expert, c.topk);
        let Ex::Bf16 { gu, dn } = &self.layers[l].ffn.ex else { unreachable!() };
        let mut cnt = vec![0usize; ne];
        for &e in ids {
            if e >= 0 {
                cnt[e as usize] += 1;
            }
        }
        let mut off = vec![0usize; ne + 1];
        for e in 0..ne {
            off[e + 1] = off[e] + cnt[e];
        }
        let nd = off[ne];
        let pb = self.pfb.as_ref().unwrap();
        let mut src = vec![0u32; nd];
        let mut dest = vec![-1i32; rows * tk];
        let mut fill = off.clone();
        for r in 0..rows {
            for sl in 0..tk {
                let e = ids[r * tk + sl];
                if e < 0 {
                    continue;
                }
                let d = fill[e as usize];
                fill[e as usize] += 1;
                src[d] = r as u32;
                dest[r * tk + sl] = d as i32;
            }
        }
        let (kn, s, w) = (&self.kn, &self.s, &self.w);
        s.sync()?;
        fe_cuda::memcpy_htod(pb.src.ptr(), &src)?;
        fe_cuda::memcpy_htod(pb.dest.ptr(), &dest)?;
        fe_cuda::memcpy_htod(w.ewts.ptr(), wts)?;
        if nd > 0 {
            s.launch(&kn.pf_gather_bf16, (g256(k), nd as u32), 256, 0, (pb.xg.ptr(), w.mixed.ptr(), pb.src.ptr(), k as u32))?;
        }
        if nd > 0 {
            // one grouped launch per GEMM over 128-row tiles of every active expert (same bits as per-expert GEMMs)
            let mut tiles: Vec<u32> = vec![];
            for e in (0..ne).filter(|&e| cnt[e] > 0) {
                for t in (0..cnt[e]).step_by(128) {
                    tiles.extend_from_slice(&[e as u32, (off[e] + t) as u32, (cnt[e] - t).min(128) as u32]);
                }
            }
            let nt = tiles.len() / 3;
            fe_cuda::memcpy_htod(pb.tiles.ptr(), &tiles)?;
            s.launch(&kn.gemm_grp, (nt as u32, (2 * f).div_ceil(128) as u32), 256, 48 * 1024, (pb.hf.ptr(), pb.xg.ptr(),
                gu.ptr(), pb.tiles.ptr(), (2 * f) as u32, k as u32, k as u32, (2 * f) as u32, (2 * f * k) as u64, 1.0f32))?;
            s.launch(&kn.pf_swiglu_bf16, (g256(f), nd as u32), 256, 0, (pb.ag.ptr(), pb.hf.ptr(), f as u32))?;
            s.launch(&kn.gemm_grp, (nt as u32, k.div_ceil(128) as u32), 256, 48 * 1024, (pb.yf.ptr(), pb.ag.ptr(),
                dn.ptr(), pb.tiles.ptr(), k as u32, f as u32, f as u32, k as u32, (k * f) as u64, 1.0f32))?;
        }
        s.launch(&kn.pf_comb_f32, (g256(k), rows as u32), 256, 0, (w.moe.ptr(), pb.yf.ptr(), pb.dest.ptr(), w.ewts.ptr(),
            k as u32, tk as u32))?;
        Ok(())
    }

    /// Router + shared expert + NVFP4 routed experts (slow exact kernels); result in w.out.
    unsafe fn ffn(&mut self, l: usize, rows: usize) -> Result<()> {
        self.ffn_pre(l, rows)?;
        self.ffn_post(l, rows)
    }

    /// The device part of a layer's FFN, queued without waiting: router logits (prompt rows: the routing on the
    /// device too) and the shared expert. [`ffn_post`] then waits for the routing on the host.
    unsafe fn ffn_pre(&mut self, l: usize, rows: usize) -> Result<()> {
        let c = self.c.clone();
        {
            let (kn, s, w) = (&self.kn, &self.s, &self.w);
            let f = &self.layers[l].ffn;
            kn.lin(s, &f.router, w.mixed.ptr(), w.rl.ptr(), rows, 1.0, false)?;
            if kn.pf.get() && c.n_expert == 256 && c.topk == 8 && env_flag("Q4_ROUTE_DEV", true) {
                // prompt rows: route on the device (no host top-k on the critical path)
                let bf = !env_flag("Q4_ROUTE_F32", false) as u32;
                s.launch(&kn.route_pf, rows.div_ceil(8) as u32, 256, 0, (w.eids.ptr(), w.ewts.ptr(), w.rl.ptr(), rows as u32, bf))?;
            }
            kn.lin_same_x(s, &f.sh_gu, w.mixed.ptr(), w.sgu.ptr(), rows, 1.0, false)?;
            kn.lin_same_x(s, &f.sh_gate, w.mixed.ptr(), w.glog.ptr(), rows, 1.0, false)?;
            s.launch(&kn.swiglu_ld, (g256(c.ff_sh), rows as u32), 256, 0, (w.sact.ptr(), w.sgu.ptr(), c.ff_sh as u32, kn.hcbf))?;
            kn.lin(s, &f.sh_down, w.sact.ptr(), w.sh.ptr(), rows, 1.0, false)?;
        }
        Ok(())
    }

    /// The rest of a layer's FFN after [`ffn_pre`]: the host waits for the routing (stream sync), groups the rows by
    /// expert, runs the routed experts (Q4_TP: and their exchange), adds the shared expert.
    unsafe fn ffn_post(&mut self, l: usize, rows: usize) -> Result<()> {
        let c = self.c.clone();
        let il = l as i32;
        let ht = env_flag("Q4_HOST_T", false);
        // Recipe B prompt rows: the CPU pool's x (the MoE input) downloads on its own stream while the host routes
        self.x_queued = false;
        let cpu_x = self.kn.pf.get() && self.tp.is_none() && matches!(&self.layers[l].ffn.ex, Ex::Fp4(ex) if !ex.h_emap.is_empty())
            && !self.stage.as_ref().is_some_and(|sg| rows >= sg.min_rows && !sg.split_on());
        if cpu_x && env_flag("Q4_ASYNC_X", true) {
            if self.xpin.as_ref().is_none_or(|x| x.0.len() < rows * c.d) {
                self.xpin = Some((fe_cuda::HostBuffer::alloc(self.rows_max.max(rows) * c.d)?, Stream::new()?,
                    fe_cuda::Event::new_no_timing()?));
            }
            let (xb, xs, xe) = self.xpin.as_mut().unwrap();
            self.s.record(xe)?;
            xs.wait(xe)?;
            unsafe { xs.memcpy_dtoh(&mut xb.as_mut_slice()[..rows * c.d], self.w.mixed.ptr())? };
            xs.record(xe)?;
            self.x_queued = true;
        }
        let lt_on = self.kn.pf.get() && env_flag("Q4_LAYER_T", false);
        if lt_on && self.lt.is_none() {
            let e = || fe_cuda::Event::new();
            let now = std::time::Instant::now();
            self.lt = Some(LayerT { ev: [e()?, e()?, e()?, e()?], host: [now; 3], l: 0, armed: false });
        }
        let ev0n = if lt_on { Some(fe_cuda::Event::new()?) } else { None };
        if let Some(e) = &ev0n {
            self.s.record(e)?;
        }
        let t0 = std::time::Instant::now();
        // the engine stream only (a context sync would also wait for the staging copy stream's prefetch)
        self.s.sync()?;
        let t1 = std::time::Instant::now();
        if let (Some((pm, items, cut)), Some((ea, eb)), Some(sg)) = (self.adapt_pend.take(), self.adapt_ev.as_ref(), self.stage.as_ref()) {
            sg.observe(pm, items, eb.elapsed_since(ea)? as f64, cut);
        }
        if let (Some(lt), Some(e0n)) = (self.lt.as_mut(), ev0n) {
            if lt.armed {
                // the previous layer: host prep, host_run, host_run end -> this sync; card resident, staged, y + comb,
                // comb -> this layer's router point
                let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
                eprintln!("layer_t l{}: host prep {:.2} run {:.2} after {:.2} | card resident {:.2} staged {:.2} y+comb {:.2} next {:.2} ms",
                    lt.l, ms(lt.host[0], lt.host[1]), ms(lt.host[1], lt.host[2]), ms(lt.host[2], t1),
                    lt.ev[1].elapsed_since(&lt.ev[0])?, lt.ev[2].elapsed_since(&lt.ev[1])?, lt.ev[3].elapsed_since(&lt.ev[2])?,
                    e0n.elapsed_since(&lt.ev[3])?);
            }
            lt.ev[0] = e0n;
            lt.host = [t1; 3];
            lt.l = l;
            lt.armed = false;
        }
        let dev = self.kn.pf.get() && c.n_expert == 256 && c.topk == 8 && env_flag("Q4_ROUTE_DEV", true);
        let mut logits = vec![0f32; if dev && !self.taps.on { 0 } else { rows * c.n_expert }];
        if !logits.is_empty() {
            unsafe { self.s.memcpy_dtoh(&mut logits, self.w.rl.ptr())? };
        }
        let t2 = std::time::Instant::now();
        let (ids, wts) = if dev {
            let (mut ids, mut wts) = (vec![0i32; rows * c.topk], vec![0f32; rows * c.topk]);
            // device -> pageable host: returns once the copy is done, ordered on the engine stream only
            unsafe {
                self.s.memcpy_dtoh(&mut ids, self.w.eids.ptr())?;
                self.s.memcpy_dtoh(&mut wts, self.w.ewts.ptr())?;
            }
            (ids, wts)
        } else {
            route(&c, &logits, rows)
        };
        if HEAT_ON.load(std::sync::atomic::Ordering::Relaxed) {
            heat_add(l, &ids);
        }
        if ht {
            eprintln!("host_t ffn l{l} rows {rows}: sync {:.0} us, dtoh {:.0} us, route {:.0} us", (t1 - t0).as_secs_f64() * 1e6,
                (t2 - t1).as_secs_f64() * 1e6, t2.elapsed().as_secs_f64() * 1e6);
        }
        if self.taps.on {
            let rl = self.w.rl.ptr();
            self.tap("mlp.router", il, rl, rows, c.n_expert)?;
            let idf: Vec<f32> = ids.iter().map(|&v| v as f32).collect();
            self.tap_host("mlp.topk_ids", il, idf, c.topk);
            self.tap_host("mlp.topk_w", il, wts.clone(), c.topk);
        }
        let grouped = self.kn.pf.get() && self.pfk.is_some()
            && match &self.layers[l].ffn.ex { Ex::Fp4(ex) => ex.pf.is_some(), Ex::Bf16 { .. } => true };
        ensure!(grouped || self.tp.is_none(), "Q4_TP: prompt rows need the grouped MoE (Q4_PF_MOE)");
        if !grouped {
            self.item_bufs(rows)?;
        }
        if grouped {
            if matches!(&self.layers[l].ffn.ex, Ex::Fp4(_)) {
                self.moe_pf(l, rows, &ids, &wts)?;
            } else {
                self.bmoe_pf(l, rows, &ids, &wts)?;
            }
            if self.tp.is_some() {
                // Q4_TP: this rank's routed experts summed with every rank's (in place), then shared expert + gate
                let m = self.w.moe.ptr();
                self.tp_ar(m, m, rows, 2 * l + 1)?;
            }
            let (kn, s, w) = (&self.kn, &self.s, &self.w);
            let n = rows * c.d;
            s.launch(&kn.moe_out, g256(n), 256, 0, (w.out.ptr(), w.moe.ptr(), w.sh.ptr(), w.glog.ptr(), c.d as u32, n as u32, kn.hcbf))?;
        } else {
            let (kn, s, w) = (&self.kn, &self.s, &self.w);
            let it = rows * c.topk;
            fe_cuda::memcpy_htod(w.eids.ptr(), &ids)?;
            fe_cuda::memcpy_htod(w.ewts.ptr(), &wts)?;
            match &self.layers[l].ffn.ex {
                Ex::Fp4(ex) => {
                    ensure!(ex.h_emap.is_empty(), "Q4_RESIDENT: the per-item MoE kernels (Q4_PF_MOE=0, MoE taps of decode \
                        rows) do not take CPU experts");
                    s.launch(&kn.moe_qx, it as u32, (c.d / 16) as u32, 0, (w.qc.ptr(), w.qs.ptr(), w.mixed.ptr(), w.eids.ptr(),
                        ex.in_gu.ptr(), c.d as u32, c.topk as u32))?;
                    s.launch(&kn.moe_gu, ((2 * c.ff / 8) as u32, it as u32), 256, 0, (w.eh.ptr(), w.qc.ptr(), w.qs.ptr(),
                        w.eids.ptr(), ex.gu_c.ptr(), ex.gu_s.ptr(), ex.gs_gu.ptr(), ex.in_gu.ptr(), c.d as u32, c.ff as u32))?;
                    s.launch(&kn.moe_act, it as u32, (c.ff / 16) as u32, 0, (w.ac.ptr(), w.as_.ptr(), w.eh.ptr(), w.eids.ptr(),
                        ex.in_dn.ptr(), c.ff as u32))?;
                    s.launch(&kn.moe_dn, ((c.d / 8) as u32, it as u32), 256, 0, (w.ey.ptr(), w.ac.ptr(), w.as_.ptr(), w.eids.ptr(),
                        ex.dn_c.ptr(), ex.dn_s.ptr(), ex.gs_dn.ptr(), ex.in_dn.ptr(), c.ff as u32, c.d as u32))?;
                }
                Ex::Bf16 { gu, dn } => {
                    s.launch(&kn.bmoe_gu, ((2 * c.ff / 8) as u32, it as u32), 256, 0, (w.eh.ptr(), w.mixed.ptr(), w.eids.ptr(),
                        gu.ptr(), c.d as u32, c.ff as u32, c.topk as u32))?;
                    s.launch(&kn.bmoe_dn, ((c.d / 8) as u32, it as u32), 256, 0, (w.ey.ptr(), w.eh.ptr(), w.eids.ptr(),
                        dn.ptr(), c.ff as u32, c.d as u32))?;
                }
            }
            s.launch(&kn.moe_comb, (g256(c.d), rows as u32), 256, 0, (w.moe.ptr(), w.ey.ptr(), w.eids.ptr(), w.ewts.ptr(),
                c.d as u32, c.topk as u32))?;
            let n = rows * c.d;
            s.launch(&kn.moe_out, g256(n), 256, 0, (w.out.ptr(), w.moe.ptr(), w.sh.ptr(), w.glog.ptr(), c.d as u32, n as u32, kn.hcbf))?;
        }
        if self.taps.on {
            self.taps.list.push(("mlp.router_logits".into(), il, c.n_expert, logits));
            self.taps.list.push(("mlp.topk_ids".into(), il, c.topk, ids.iter().map(|&v| v as f32).collect()));
            self.taps.list.push(("mlp.topk_weights".into(), il, c.topk, wts.clone()));
            let (mo, sh, out) = (self.w.moe.ptr(), self.w.sh.ptr(), self.w.out.ptr());
            self.tap("mlp.experts_out", il, mo, rows, c.d)?;
            self.tap("mlp.shared_out", il, sh, rows, c.d)?;
            self.tap("mlp.out", il, out, rows, c.d)?;
        }
        Ok(())
    }

    /// Run items (slot, tokens: the slot's next positions) through the model. Returns the logits of the rows in
    /// `logit_rows` (indices into the concatenated rows of the items), row-major [len][vocab].
    pub fn forward(&mut self, items: &[(usize, &[u32])], logit_rows: &[usize]) -> Result<Vec<f32>> {
        let v: Vec<(usize, &[u32], bool)> = items.iter().map(|&(s, t)| (s, t, false)).collect();
        self.forward_v(&v, logit_rows)
    }

    /// Prompt rows: as [`forward`] but every weight product runs the bf16 tensor-core GEMM (prompt kind). A
    /// request's prompt must always go through here and its generated tokens through [`forward`] / [`forward_v`]:
    /// the kind, not the row count, picks the kernels, so any chunking and any batch gives the same bits.
    /// Q4_PF_GEMM=0: prompt rows use the decode kernels too.
    pub fn forward_pf(&mut self, items: &[(usize, &[u32])], logit_rows: &[usize]) -> Result<Vec<f32>> {
        let v: Vec<(usize, &[u32], bool)> = items.iter().map(|&(s, t)| (s, t, false)).collect();
        // Q4_TP: the prompt kind too (sliced GEMMs, chunked GDN over the rank's heads, the grouped MoE over its experts,
        // the same exchanges as decode)
        self.kn.pf.set(env_flag("Q4_PF_GEMM", true));
        for &(slot, t) in items {
            let p0 = self.tokens[slot].len();
            if t.len() > 1 && p0 % 32 != 0 {
                eprintln!("q4: forward_pf piece of {} rows starts off the 32-grid at {p0} (slot {slot}): chunked GDN bits differ from a run cut on the grid", t.len());
            }
        }
        let r = self.forward_v(&v, logit_rows);
        self.kn.pf.set(false);
        r
    }

    /// As [`forward`], items (slot, tokens, verify). A verify item (1 ..= VMAX rows) leaves the slot's recurrent /
    /// conv / PLE states and its token list as they were; [`commit`] keeps its first n rows.
    pub fn forward_v(&mut self, items: &[(usize, &[u32], bool)], logit_rows: &[usize]) -> Result<Vec<f32>> {
        self.join_replay()?;
        memt_first(0, 6, &format!("before forward ({} rows)", items.iter().map(|x| x.1.len()).sum::<usize>()));
        if let Some(kv) = self.kv.as_mut() {
            // pages for the new positions first (a full pool fails here, before any state changes)
            for &(slot, t, _) in items {
                ensure!(slot < self.slots, "forward: slot {slot}");
                kv.grow(slot, self.tokens[slot].len() + t.len())?;
            }
            self.kv_sync()?;
        }
        let mut segs = vec![];
        let mut toks = vec![];
        for &(slot, t, ro) in items {
            ensure!(slot < self.slots && !t.is_empty(), "forward: bad item (slot {slot}, {} rows)", t.len());
            ensure!(!segs.iter().any(|s: &Seg| s.slot == slot), "forward: slot {slot} twice in one step");
            ensure!(!ro || t.len() <= VMAX, "forward: verify item of {} rows (max {VMAX})", t.len());
            ensure!(!(self.pre[slot] && !self.pending[slot].is_empty()), "forward: slot {slot} has an uncommitted 1-row item");
            segs.push(Seg { slot, r0: toks.len(), n: t.len(), pos0: self.tokens[slot].len(), ro });
            if ro {
                self.pending[slot] = t.to_vec();
            }
            self.pre[slot] = false;
            toks.extend_from_slice(t);
        }
        let rows = toks.len();
        if rows == 0 || rows > self.rows_max || logit_rows.len() > self.logit_rows_max || logit_rows.iter().any(|&r| r >= rows) {
            bail!("forward: {rows} rows ({} logits) outside the workspace", logit_rows.len());
        }
        for sg in &segs {
            if sg.pos0 + sg.n > self.ctx {
                bail!("context full ({} cells)", self.ctx);
            }
        }
        // Q4_GDN_PRE: 1-row verify items run the trunk as plain rows (states written; the commit keeps exactly that row)
        let tsegs: Vec<Seg> = segs.iter().map(|g| Seg { ro: g.ro && !(self.gdn_pre && g.n == 1), ..*g }).collect();
        for (g, t) in segs.iter().zip(&tsegs) {
            if g.ro && !t.ro {
                self.pre[g.slot] = true;
            }
        }
        self.lms_now = self.lms.is_some() && self.ids_only && self.copy_rows.is_empty() && !logit_rows.is_empty()
            && logit_rows.len() <= fe_q4f::LMS_ROWS && !self.kn.pf.get();
        let gk = self.graph_key(&tsegs, logit_rows);
        // Q4_TP_SKEW: a prompt piece of one slot, no taps / dumps / graphs (rank 0 decides; the workers do as told)
        self.skew_now = match self.skew_req.take() {
            Some(s) => s,
            None => self.skew.is_some() && self.kn.pf.get() && tsegs.len() == 1 && !tsegs[0].ro && rows >= 512
                && rows - (rows / 2) / 32 * 32 <= self.skew.as_ref().unwrap().rows && !self.taps.on && self.idx_cap.is_none()
                && gk.is_none() && self.mtp.is_none() && self.ldev.iter().all(|&d| d == self.ldev[0]),
        };
        ensure!(!self.skew_now || self.skew.is_some(), "Q4_TP_SKEW: rank 0 runs a skewed step, this rank has no second side");
        let lead = self.tp_lead();
        if lead {
            // Q4_TP: the worker ranks run the same step (they check the items as above themselves)
            let it: Vec<(usize, Vec<u32>, bool)> = items.iter().map(|&(s, t, ro)| (s, t.to_vec(), ro)).collect();
            let (lr, ids_only, copy) = (logit_rows.to_vec(), self.ids_only, self.copy_rows.clone());
            let (pf, skew) = (self.kn.pf.get(), self.skew_now);
            self.tp.as_ref().unwrap().send(|| crate::tp::Cmd::Forward { items: it.clone(), logit_rows: lr.clone(), ids_only,
                copy: copy.clone(), pf, skew })?;
        }
        let t_own = std::time::Instant::now();
        let r = unsafe { if self.skew_now { self.forward_trunk_skew(&tsegs, &toks, rows, logit_rows) } else {
            self.forward_trunk(&tsegs, &toks, rows, logit_rows, gk) } };
        self.skew_now = false;
        let own_ms = t_own.elapsed().as_secs_f64() * 1e3;
        self.lms_now = false;
        if r.is_err() && self.graphs.capturing {
            // a failed span capture: end it (the partial graph is dropped) so the stream works again
            self.graphs.capturing = false;
            let _ = self.s.end_capture();
        }
        let r = if lead {
            // every worker answers (also when this rank failed: their exchange kernels give up after a while)
            let t_w = std::time::Instant::now();
            let o = self.tp.as_ref().unwrap().collect();
            if let (Ok(o), true) = (&o, self.tp.as_ref().unwrap().prof > 0) {
                let wait_ms = t_w.elapsed().as_secs_f64() * 1e3;
                let tp = self.tp.as_ref().unwrap();
                let f = |p: &[(&'static str, f64)]| {
                    let mut acc: Vec<(&'static str, f64)> = vec![];
                    for &(k, v) in p {
                        match acc.iter_mut().find(|x| x.0 == k) { Some(x) => x.1 += v, None => acc.push((k, v)) }
                    }
                    acc.iter().map(|(k, v)| format!("{k} {v:.2}")).collect::<Vec<_>>().join(" ")
                };
                let mut s = format!("q4 tp prof: {} {rows} rows: own {own_ms:.2} + wait {wait_ms:.2} ms | r0 [{}]",
                    if self.kn.pf.get() { "prompt" } else { "decode" }, f(&tp.parts));
                for (i, x) in o.iter().enumerate() {
                    s += &format!(" | r{} {:.2} ms [{}]", i + 1, x.ms, f(&x.parts));
                }
                eprintln!("{s}");
            }
            match (r, o) {
                (Ok(_), Ok(o)) => self.tp_merge(o, logit_rows.len()),
                (Err(e), _) | (_, Err(e)) => Err(e),
            }
        } else {
            r
        };
        let lg = r?;
        let t = std::time::Instant::now();
        unsafe {
            if self.mtp.is_some() && self.mtp_on {
                self.mtp_after_forward(&segs, &toks)?;
            }
        }
        if self.prof.is_some() {
            self.s.sync()?;
            let e = t.elapsed().as_secs_f64();
            let p = self.prof.as_mut().unwrap().entry("mtp").or_insert((0.0, 0));
            p.0 += e;
            p.1 += 1;
        }
        unsafe {
            if self.dfl.is_some() {
                self.dfl_after_forward(&segs)?;
            }
        }
        for sg in segs.iter().filter(|s| !s.ro) {
            self.tokens[sg.slot].extend_from_slice(&toks[sg.r0..sg.r0 + sg.n]);
        }
        Ok(lg)
    }

    /// Graph key of a step (None: run eager): graphs on, decode kind with the fast kernels and NVFP4 experts, no taps,
    /// no profile laps, no host QSA capture, no CPU experts (Recipe B: the mailbox's seq is a host value per step)
    /// and no Q4_MEM_T=2 trace. The key hashes the layout (per lane: slot, first row, rows, verify), the
    /// logit rows and the output mode.
    fn graph_key(&self, segs: &[Seg], logit_rows: &[usize]) -> Option<u64> {
        if !self.graphs.on || self.kn.pf.get() || self.kn.fast.is_none() || self.taps.on || self.prof.is_some()
            || self.tp.as_ref().is_some_and(|t| t.prof == 2)
            || self.idx_cap.is_some() || !env_flag("Q4_QSA_DEV", true) || self.cpu.is_some() || mem_trace()
            || !self.layers[..self.n_trunk].iter().all(|l| matches!(l.ffn.ex, Ex::Fp4(_))) {
            return None;
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for sg in segs {
            (sg.slot, sg.r0, sg.n, sg.ro).hash(&mut h);
        }
        logit_rows.hash(&mut h);
        (self.ids_only, self.dfl.is_some(), self.lms_now).hash(&mut h);
        Some(h.finish())
    }

    /// Open span `span` of a step with key `gk`: replay its graph (launched now), capture it (second sighting), or run
    /// it eager (no key, or first sighting).
    unsafe fn span_open(&mut self, gk: Option<u64>, span: usize) -> Result<Span> {
        let m = self.span_open_inner(gk, span);
        if crate::tp::debug() {
            if let (Some(tp), Ok(m)) = (self.tp.as_ref(), m.as_ref()) {
                eprintln!("q4 tp: rank {} epoch {} span {span} {m:?}", tp.sl.rank, tp.epoch);
            }
        }
        m
    }

    unsafe fn span_open_inner(&mut self, gk: Option<u64>, span: usize) -> Result<Span> {
        let Some(g) = gk else { return Ok(Span::Eager) };
        let key = g ^ (span as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.graphs.tick += 1;
        if self.graphs.tick % 50_000 == 0 {
            eprintln!("{}", self.graphs.stats());
        }
        let tick = self.graphs.tick;
        if let Some((gr, t)) = self.graphs.map.get_mut(&key) {
            *t = tick;
            gr.launch(&self.s)?;
            self.graphs.replays += 1;
            return Ok(Span::Replay);
        }
        if self.graphs.seen.len() > 1 << 20 {
            self.graphs.seen.clear();
        }
        if self.graphs.seen.insert(key) {
            self.graphs.eager += 1;
            return Ok(Span::Eager);
        }
        self.s.begin_capture()?;
        self.graphs.capturing = true;
        Ok(Span::Capture)
    }

    /// Close a span: a capture is instantiated, launched and cached (the least recently used graph goes past the cap).
    unsafe fn span_close(&mut self, gk: Option<u64>, span: usize, m: Span) -> Result<()> {
        if m != Span::Capture {
            return Ok(());
        }
        let key = gk.unwrap() ^ (span as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.graphs.capturing = false;
        let g = match self.s.end_capture() {
            Ok(g) => g,
            Err(e) => {
                // the span's launches were recorded, not run: the step cannot complete; drop the graphs, go eager
                self.graphs.map.clear();
                self.graphs.on = false;
                bail!("q4: CUDA graph capture of span {span} failed ({e:#}); graphs switched off");
            }
        };
        g.launch(&self.s)?;
        if self.graphs.map.len() >= self.graphs.max {
            if let Some(k) = self.graphs.map.iter().min_by_key(|(_, v)| v.1).map(|(k, _)| *k) {
                self.graphs.map.remove(&k);
            }
        }
        let tick = self.graphs.tick;
        self.graphs.map.insert(key, (g, tick));
        self.graphs.captures += 1;
        memt_first(2, 8, &format!("after graph capture {} (span {span})", self.graphs.captures));
        Ok(())
    }

    /// Q4_TP_SKEW: swap the second half's side with the active one (stream, workspace, kernels, pending combine, upload
    /// arena, exchange regions). The kind and the GEMV form stay with the step.
    fn skew_swap(&mut self) {
        let mut o = self.skew.take().expect("skew side");
        let pf = self.kn.pf.get();
        let tcm = self.kn.fast.as_ref().map(|q| q.tc_min_n);
        let d = &mut o.side;
        std::mem::swap(&mut self.kn, &mut d.kn);
        std::mem::swap(&mut self.s, &mut d.s);
        std::mem::swap(&mut self.w, &mut d.w);
        std::mem::swap(&mut self.wss, &mut d.wss);
        std::mem::swap(&mut self.pfk, &mut d.pfk);
        std::mem::swap(&mut self.pfb, &mut d.pfb);
        std::mem::swap(&mut self.aux, &mut d.aux);
        std::mem::swap(&mut self.ev_fork, &mut d.ev_fork);
        std::mem::swap(&mut self.wsp, &mut d.wsp);
        std::mem::swap(&mut self.rs, &mut d.rs);
        std::mem::swap(&mut self.rev, &mut d.rev);
        std::mem::swap(&mut self.rconv, &mut d.rconv);
        self.kn.pf.set(pf);
        if let (Some(a), Some(t)) = (self.kn.fast.as_mut(), tcm) {
            a.tc_min_n = t;
        }
        let cb = self.comb_pending.get();
        self.comb_pending.set(o.comb);
        o.comb = cb;
        std::mem::swap(&mut self.pin, &mut o.pin);
        if let Some(tp) = self.tp.as_mut() {
            std::mem::swap(&mut tp.bases, &mut o.bases);
        }
        self.skew = Some(o);
    }

    /// Q4_TP_SKEW: one layer of a prompt half (eager, no taps): the forward_trunk layer body from the first mix on.
    /// rec: record the skew event after the mixer (its states, K / V and conv rows are then written for the other half).
    unsafe fn layer_pf(&mut self, l: usize, segs: &[Seg], rows: usize, row_off: usize, rec: bool) -> Result<()> {
        if self.layer_pf_pre(l, segs, rows, row_off, rec)? {
            self.layer_pf_post(l, rows)?;
        }
        Ok(())
    }

    /// Q4_TP_SKEW: a layer up to the FFN's device part (mixer, its exchange, router, shared expert), nothing waited for
    /// on the host; true: [`layer_pf_post`] is still to run.
    unsafe fn layer_pf_pre(&mut self, l: usize, segs: &[Seg], rows: usize, row_off: usize, rec: bool) -> Result<bool> {
        let c = self.c.clone();
        let il = l as i32;
        self.hc_mix(Some(l), false, rows, il)?;
        if let Some(k) = self.dfl.as_ref().and_then(|d| d.tap_slot(l)) {
            ensure!(self.cur == self.last_dev(), "Q4_TP_SKEW: the drafter taps on another card");
            let d = self.dfl.as_ref().unwrap();
            self.kn.copy2d(&self.s, d.cap.ptr().add::<f32>(row_off * d.cap_ld() + k * c.d), d.cap_ld(), self.w.mixed.ptr(), c.d,
                rows, c.d)?;
        }
        let fused = if matches!(self.layers[l].mix, Mixer::None) {
            false
        } else if c.is_attn(l) {
            self.attn_part(l, segs, rows, 1)?;
            self.attn_part(l, segs, rows, 2)?;
            self.attn_part(l, segs, rows, 4)?
        } else {
            self.gdn(l, segs, rows)?
        };
        if rec {
            self.s.record(&self.skew.as_ref().unwrap().ev)?;
        }
        if self.tp.is_some() {
            let x = if matches!(self.layers[l].mix, Mixer::None) { self.tp.as_ref().unwrap().zero.ptr() } else { self.w.out.ptr() };
            let y = self.w.out.ptr();
            self.tp_ar(y, x, rows, 2 * l)?;
        }
        if fused {
        } else if self.kn.pf.get() && !self.taps.on && env_flag("Q4_HC_FUSE", true) {
            self.comb_pending.set(true);
        } else {
            self.hc_combine(rows, "after_attn", il)?;
        }
        self.hc_mix(Some(l), true, rows, il)?;
        if self.ffn_fast(l, rows)? {
            return Ok(false);
        }
        self.ffn_pre(l, rows)?;
        Ok(true)
    }

    /// Q4_TP_SKEW: the rest of a layer after [`layer_pf_pre`] (on the same side): the MoE half and the combine.
    unsafe fn layer_pf_post(&mut self, l: usize, rows: usize) -> Result<()> {
        let il = l as i32;
        self.ffn_post(l, rows)?;
        let next_ple = l + 1 < self.n_trunk && (self.layers[l + 1].ple.is_some() || self.ldev[l + 1] != self.ldev[l]);
        if self.kn.pf.get() && !self.taps.on && !next_ple && env_flag("Q4_HC_FUSE", true) {
            self.comb_pending.set(true);
        } else {
            self.hc_combine(rows, "after_mlp", il)?;
        }
        Ok(())
    }

    /// Q4_TP_SKEW: the trunk of a prompt piece of one slot as two halves cut on the 32-row grid (rows 0 .. na on the
    /// active side, na .. on the second side), the second one layer behind: layer l of the second half waits for the
    /// first half's layer l mixer (its states), then runs on its own stream while the first half goes on to layer l + 1.
    unsafe fn forward_trunk_skew(&mut self, segs: &[Seg], toks: &[u32], rows: usize, logit_rows: &[usize]) -> Result<Vec<f32>> {
        let c = self.c.clone();
        let g = segs[0];
        let na = (rows / 2) / 32 * 32;
        let nb = rows - na;
        ensure!(segs.len() == 1 && na >= 32 && nb >= 1 && nb <= self.skew.as_ref().unwrap().rows, "Q4_TP_SKEW: {rows} rows");
        let sa = [Seg { r0: 0, n: na, ..g }];
        let sb = [Seg { r0: 0, n: nb, pos0: g.pos0 + na, ..g }];
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| eprintln!("q4: Q4_TP_SKEW: first skewed piece ({na} + {nb} rows)"));
        self.to_dev(self.ldev[0])?;
        self.s.sync()?;
        if let Some(tp) = self.tp.as_mut() {
            tp.next_step()?;
            tp.marks.borrow_mut().clear();
            tp.parts.clear();
        }
        // the whole piece's token rows and streams on the first side, the second half's streams copied to its side
        let (et, ei) = self.embed.src(toks, self.w.ids_tok.ptr())?;
        self.s.launch(&self.kn.embed, rows as u32, 256, 0, (self.w.emb.ptr(), et, ei, c.d as u32))?;
        let n = rows * c.d;
        self.s.launch(&self.kn.hc_init, g256(n), 256, 0, (self.w.res.ptr(), self.w.emb.ptr(), c.d as u32, c.hc as u32, n as u32,
            self.kn.rb))?;
        let rb = c.hc_dim() * self.kn.res_es();
        {
            let sk = self.skew.as_ref().unwrap();
            self.s.memcpy_dtod(sk.side.w.res.ptr(), self.w.res.ptr().byte_add(na * rb), nb * rb)?;
            self.s.record(&sk.ev)?;
        }
        self.skew_swap();
        self.s.wait(&self.skew.as_ref().unwrap().ev)?;
        self.skew_swap();
        let nh = c.ple_heads();
        // Q4_TP_SKEW_ISSUE: pre (default) queues both halves' layer l up to the routing before the host waits for either
        // (the first half's mixer exchange then runs beside the second half's mixer, the second's beside the first
        // half's MoE); layer: each half's whole layer in turn (the host waits for the first half's routing before it
        // queues anything of the second's layer l). Same bits.
        let pre = std::env::var("Q4_TP_SKEW_ISSUE").map_or(true, |v| v != "layer");
        for l in 0..self.n_trunk {
            let ple = self.layers[l].ple.is_some();
            if ple {
                // the PLE rows of the whole piece (one gather / upload), the first half's rows first
                self.ple_upload(l, segs, toks, rows)?;
                self.ple_dev(l, &sa, na)?;
            }
            if pre {
                let pa = self.layer_pf_pre(l, &sa, na, 0, true)?;
                self.skew_swap();
                self.s.wait(&self.skew.as_ref().unwrap().ev)?;
                let rb = (|| -> Result<bool> {
                    if ple {
                        let src = self.ple_src;
                        self.ple_src = (src.0, src.1.add::<u32>(na * nh));
                        let r = self.ple_dev(l, &sb, nb);
                        self.ple_src = src;
                        r?;
                    }
                    self.layer_pf_pre(l, &sb, nb, na, false)
                })();
                self.skew_swap();
                let pb = rb?;
                if pa {
                    self.layer_pf_post(l, na)?;
                }
                if pb {
                    self.skew_swap();
                    let r = self.layer_pf_post(l, nb);
                    self.skew_swap();
                    r?;
                }
                continue;
            }
            self.layer_pf(l, &sa, na, 0, true)?;
            self.skew_swap();
            self.s.wait(&self.skew.as_ref().unwrap().ev)?;
            if ple {
                let src = self.ple_src;
                self.ple_src = (src.0, src.1.add::<u32>(na * nh));
                let r = self.ple_dev(l, &sb, nb);
                self.ple_src = src;
                if let Err(e) = r {
                    self.skew_swap();
                    return Err(e);
                }
            }
            let r = self.layer_pf(l, &sb, nb, na, false);
            self.skew_swap();
            r?;
        }
        // the final mix of each half, the logit rows from either side
        self.skew_swap();
        let r = self.hc_mix(None, false, nb, -1).and_then(|_| Ok(self.s.record(&self.skew.as_ref().unwrap().ev)?));
        self.skew_swap();
        r?;
        self.s.wait(&self.skew.as_ref().unwrap().ev)?;
        self.hc_mix(None, false, na, -1)?;
        let bm = self.skew.as_ref().unwrap().side.w.mixed.ptr();
        for (i, &r) in logit_rows.iter().enumerate() {
            let src = if r < na { self.w.mixed.ptr().add::<f32>(r * c.d) } else { bm.add::<f32>((r - na) * c.d) };
            self.s.memcpy_dtod(self.w.lrows.ptr().add::<f32>(i * c.d), src, c.d * 4)?;
        }
        let nl = logit_rows.len();
        if nl > 0 {
            let pf = self.kn.pf.replace(false);
            if let Some(tp) = self.tp.as_ref() {
                let q = self.kn.fast.as_ref().unwrap();
                let nv = tp.sl.v1 - tp.sl.v0;
                q.gemv(&self.s, self.w.logits.ptr(), nv, self.w.lrows.ptr(), c.d, nl, c.d, &[(self.lm_head.w.ptr(), nv)],
                    fe_q4f::ks_for(nv, c.d), 1.0, fe_q4f::Epi::Set)?;
            } else {
                self.kn.lin(&self.s, &self.lm_head, self.w.lrows.ptr(), self.w.logits.ptr(), nl, 1.0, false)?;
            }
            self.kn.pf.set(pf);
        }
        let mut lg = if self.ids_only || self.tp.is_some() { vec![] } else { vec![0f32; nl * c.vocab] };
        if self.tp.is_some() {
            self.tp_head_out(nl)?;
        } else if nl > 0 {
            let v = c.vocab;
            self.logits_out(&mut lg, nl, v)?;
        }
        self.s.sync()?;
        self.tp_prof_sum()?;
        Ok(lg)
    }

    /// The trunk of a step: embed, 40 layers, final mix, lm_head of the logit rows. Graph mode (gk Some) runs it as
    /// spans cut at the position-dependent attention part (see StepGraphs); gk None is the plain eager sequence.
    unsafe fn forward_trunk(&mut self, segs: &[Seg], toks: &[u32], rows: usize, logit_rows: &[usize], gk: Option<u64>)
        -> Result<Vec<f32>> {
        let c = self.c.clone();
        let dbg = crate::tp::debug() && self.tp.is_some();
        if dbg {
            eprintln!("q4 tp: rank {} trunk start", self.tp.as_ref().unwrap().sl.rank);
        }
        self.to_dev(self.ldev[0])?;
        self.s.sync()?;
        if dbg {
            eprintln!("q4 tp: rank {} synced", self.tp.as_ref().unwrap().sl.rank);
        }
        if let Some(tp) = self.tp.as_mut() {
            tp.next_step()?;
            tp.marks.borrow_mut().clear();
            tp.parts.clear();
        }
        self.tp_mark("start")?;
        if dbg {
            eprintln!("q4 tp: rank {} tag up", self.tp.as_ref().unwrap().sl.rank);
        }
        if gk.is_some() {
            // graph mode: the PLE rows (host hashes of the token history) go up before the first span, on the PLE card
            if let Some(l) = (0..self.n_trunk).find(|&l| self.layers[l].ple.is_some()) {
                self.to_dev(self.ldev[l])?;
                self.ple_upload(l, segs, toks, rows)?;
                self.to_dev(self.ldev[0])?;
            }
        }
        // the token rows (card table: ids uploaded; host table: rows gathered into the fixed staging buffer)
        let (et, ei) = self.embed.src(toks, self.w.ids_tok.ptr())?;
        let prof = self.prof.is_some();
        let mut t = std::time::Instant::now();
        // Q4_MEM_T=2: the lowest free card memory at each phase end of the step (stream synced), and where
        let memp = mem_trace();
        let mut mlow = (usize::MAX, "", 0usize);
        let mut ml = 0usize;
        macro_rules! lap {
            ($k:expr) => {
                if memp {
                    self.s.sync()?;
                    let (f, _) = fe_cuda::mem_info()?;
                    if f < mlow.0 {
                        mlow = (f, $k, ml);
                    }
                    if $k == "moe" {
                        ml += 1;
                    }
                }
                if prof {
                    self.s.sync()?;
                    let e = t.elapsed().as_secs_f64();
                    let p = self.prof.as_mut().unwrap().entry($k).or_insert((0.0, 0));
                    p.0 += e;
                    p.1 += 1;
                    t = std::time::Instant::now();
                }
            };
        }
        let (mut span, mut open, mut mode) = (0usize, false, Span::Eager);
        macro_rules! open_span {
            () => {
                if !open {
                    open = true;
                    mode = self.span_open(gk, span)?;
                }
            };
        }
        macro_rules! close_span {
            () => {
                if open {
                    open = false;
                    self.span_close(gk, span, mode)?;
                    span += 1;
                    mode = Span::Eager;
                }
            };
        }
        open_span!();
        if mode != Span::Replay {
            self.s.launch(&self.kn.embed, rows as u32, 256, 0, (self.w.emb.ptr(), et, ei, c.d as u32))?;
            let pe = self.w.emb.ptr();
            self.tap("embed", -1, pe, rows, c.d)?;
            let n = rows * c.d;
            self.s.launch(&self.kn.hc_init, g256(n), 256, 0, (self.w.res.ptr(), self.w.emb.ptr(), c.d as u32, c.hc as u32, n as u32,
                self.kn.rb))?;
        }
        lap!("embed");
        for l in 0..self.n_trunk {
            let il = l as i32;
            if self.ldev[l] != self.cur {
                // the layer cut: spans end at a card change (to_dev syncs the card left); the 4 streams of every row
                // move to the next card eagerly (peer copy, or through the host)
                close_span!();
                let (src, from) = (self.w.res.ptr(), self.cur);
                self.to_dev(self.ldev[l])?;
                let es = self.kn.res_es();
                self.cus[self.cur].copy_peer(self.w.res.ptr(), &self.cus[from], src, rows * c.hc_dim() * es, &self.s)?;
                lap!("cut");
            }
            open_span!();
            if self.layers[l].ple.is_some() {
                if gk.is_none() {
                    self.ple_upload(l, segs, toks, rows)?;
                }
                if mode != Span::Replay {
                    self.ple_dev(l, segs, rows)?;
                }
                lap!("ple");
            }
            if mode != Span::Replay {
                self.hc_mix(Some(l), false, rows, il)?;
            }
            lap!("hc_mix");
            if let Some(k) = self.dfl.as_ref().and_then(|d| d.tap_slot(l)) {
                let dd = self.last_dev();
                if self.cur == dd {
                    if mode != Span::Replay {
                        let d = self.dfl.as_ref().unwrap();
                        self.kn.copy2d(&self.s, d.cap.ptr().add::<f32>(k * c.d), d.cap_ld(), self.w.mixed.ptr(), c.d, rows, c.d)?;
                    }
                } else {
                    // a tap on another card: rows to the drafter's card now (eager, between spans: a peer copy is
                    // not captured), into place there after the forward
                    close_span!();
                    let d = self.dfl.as_ref().unwrap();
                    let dst = d.capx.as_ref().unwrap().ptr().add::<f32>(k * self.rows_max * c.d);
                    self.cus[dd].copy_peer(dst, &self.cus[self.cur], self.w.mixed.ptr(), rows * c.d * 4, &self.s)?;
                    self.dfl.as_mut().unwrap().capx_pend.push((k, rows));
                    open_span!();
                }
            }
            let fused;
            if matches!(self.layers[l].mix, Mixer::None) {
                // Q4_TP: no heads of this layer here, a zero partial (below)
                fused = false;
            } else if c.is_attn(l) {
                if mode != Span::Replay {
                    self.attn_part(l, segs, rows, 1)?;
                }
                close_span!();
                self.attn_part(l, segs, rows, 2)?;
                open_span!();
                fused = if mode != Span::Replay { self.attn_part(l, segs, rows, 4)? } else { self.fuse_out() };
                lap!("attn");
            } else {
                fused = if mode != Span::Replay {
                    let f = self.gdn(l, segs, rows)?;
                    if self.taps.on {
                        // GDN internals for the oracle compare: in_proj out [qkv | z | a | b], conv out, core out,
                        // gated-norm out (out_proj input)
                        let (gp, cv, o, y) = (self.w.gp.ptr(), self.w.conv.ptr(), self.w.o.ptr(), self.w.y.ptr());
                        let (ldp, cd, vd) = (c.gdn_proj(), c.conv_dim(), c.value_dim());
                        self.tap("gdn.proj", il, gp, rows, ldp)?;
                        self.tap("gdn.conv", il, cv, rows, cd)?;
                        self.tap("gdn.core", il, o, rows, vd)?;
                        self.tap("gdn.gnorm", il, y, rows, vd)?;
                    }
                    f
                } else {
                    self.fuse_out()
                };
                lap!("gdn");
            }
            if mode != Span::Replay {
                if self.tp.is_some() {
                    // Q4_TP: the out projection partials of every rank, summed in rank order, into w.out (fuse_out is
                    // off under TP)
                    let x = if matches!(self.layers[l].mix, Mixer::None) { self.tp.as_ref().unwrap().zero.ptr() } else { self.w.out.ptr() };
                    let y = self.w.out.ptr();
                    self.tp_ar(y, x, rows, 2 * l)?;
                }
                if fused {
                    let p = self.w.res.ptr();
                    self.tap("after_attn", il, p, rows, c.hc_dim())?;
                } else if self.kn.pf.get() && !self.taps.on && env_flag("Q4_HC_FUSE", true) {
                    self.comb_pending.set(true);
                } else {
                    self.hc_combine(rows, "after_attn", il)?;
                }
                self.hc_mix(Some(l), true, rows, il)?;
            }
            lap!("hc_mix");
            if mode != Span::Replay {
                if !self.ffn_fast(l, rows)? {
                    ensure!(self.tp.is_none() || self.kn.pf.get(), "Q4_TP: decode rows need the q4f MoE path (no MoE taps)");
                    self.ffn(l, rows)?;
                    // prompt kind: defer into the next mix norm unless a PLE layer reads the streams first
                    // (or the next layer is on another card: the streams move there complete)
                    let next_ple = l + 1 < self.n_trunk && (self.layers[l + 1].ple.is_some() || self.ldev[l + 1] != self.ldev[l]);
                    if self.kn.pf.get() && !self.taps.on && !next_ple && env_flag("Q4_HC_FUSE", true) {
                        self.comb_pending.set(true);
                    } else {
                        self.hc_combine(rows, "after_mlp", il)?;
                    }
                }
            }
            lap!("moe");
        }
        let nl = logit_rows.len();
        if mode != Span::Replay {
            self.hc_mix(None, false, rows, -1)?;
            for (i, &r) in logit_rows.iter().enumerate() {
                self.s.memcpy_dtod(self.w.lrows.ptr().add::<f32>(i * c.d), self.w.mixed.ptr().add::<f32>(r * c.d), c.d * 4)?;
            }
            if nl > 0 {
                // the lm_head of the few logit rows always runs the GEMV (a 128-row GEMM tile for 1 row costs more)
                let pf = self.kn.pf.replace(false);
                if let Some(tp) = self.tp.as_ref() {
                    // Q4_TP: this rank vocabulary rows (rank 0: the first rows of its whole lm_head)
                    let q = self.kn.fast.as_ref().unwrap();
                    let nv = tp.sl.v1 - tp.sl.v0;
                    q.gemv(&self.s, self.w.logits.ptr(), nv, self.w.lrows.ptr(), c.d, nl, c.d, &[(self.lm_head.w.ptr(), nv)],
                        fe_q4f::ks_for(nv, c.d), 1.0, fe_q4f::Epi::Set)?;
                } else if self.lms_now {
                    // the certified screen: ids only (w.logits holds the screen values); logits_out checks them
                    let (q, l) = (self.kn.fast.as_ref().unwrap(), self.lms.as_ref().unwrap());
                    l.run(q, &self.s, self.w.lrows.ptr(), c.d, nl, self.lm_head.w.ptr(), self.w.logits.ptr())?;
                } else {
                    self.kn.lin(&self.s, &self.lm_head, self.w.lrows.ptr(), self.w.logits.ptr(), nl, 1.0, false)?;
                }
                self.kn.pf.set(pf);
            }
        }
        close_span!();
        let mut lg = if self.ids_only || self.tp.is_some() { vec![] } else { vec![0f32; nl * c.vocab] };
        if self.tp.is_some() {
            self.tp_head_out(nl)?;
        } else if nl > 0 {
            let v = c.vocab;
            self.logits_out(&mut lg, nl, v)?;
        }
        self.tp_mark("head")?;
        self.s.sync()?;
        self.tp_prof_sum()?;
        lap!("head");
        if memp {
            let (f, _) = fe_cuda::mem_info()?;
            eprintln!("q4 mem: step of {rows} rows: lowest {} MiB free (after {} of layer {}), {} MiB at the end, stack {} B",
                mlow.0 >> 20, mlow.1, mlow.2, f >> 20, fe_cuda::stack_limit().unwrap_or(0));
        }
        Ok(lg)
    }
}


/// One card's kernels, stream and workspaces (the active context must be the card's).
/// One card's kernels, stream and workspace. Sized by what the card runs: `ple` = it holds the PLE layer (the PLE
/// scratch), `bmoe` = it holds BF16 experts (the MTP layer: the grouped BF16-MoE prompt buffers). The per-item MoE
/// buffers (Q4_PF_MOE=0, MoE taps of decode rows) and decode blocks beyond logit_rows_max rows are allocated on first
/// use ([`Model::item_bufs`], [`Model::grow_wss`]).
/// Rows a piece of indexer scores (Q4_SCORE_ROWS, default 256): w.score holds this many rows of ctx / kp + 1.
fn score_rows() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("Q4_SCORE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(256).max(32))
}

fn dev_side(c: &Config, rows_max: usize, logit_rows_max: usize, ctx: usize, rcs: &[f32], rsn: &[f32], ple: bool, bmoe: bool,
    pad_e: usize, rconv_n: usize) -> Result<DevSide> {
    let mut kn = Kern::load()?;
    // bf16 stream storage needs the fast kernels and the decode kind at the reference points (the streams hold bf16
    // values only there); otherwise the streams stay f32
    if kn.fast.as_ref().map_or(true, |q| !q.hc_bf16.get()) {
        kn.rb = 0;
    }
    if let Some(q) = &kn.fast {
        q.res_bf16.set(kn.rb != 0);
        q.gdn_bf16.set(kn.gconv);
        q.attn_bf16.set(kn.atbf != 0);
    }
    // Q4_HIPRI (default on with Q4_GDN_OVL): the engine stream at the context's highest priority, so the drafter's blocks
    // are scheduled ahead of the overlapped commit replay's (the replay stream keeps the default, lowest priority)
    let s = if env_flag("Q4_HIPRI", true) && env_flag("Q4_GDN_OVL", true) { Stream::new_high()? } else { Stream::new()? };
        let r = rows_max;
        let a = |n: usize| DeviceBuffer::<f32>::zeroed(n);
        let hd = c.hc_dim();
        let qd = c.n_head * c.head_dim;
        let it = r * c.topk;
        // per-item MoE items allocated at load: the MTP layer's decode rows on its card (more grow on use)
        let ib = if bmoe { logit_rows_max * c.topk } else { 0 };
        let xb = DeviceBuffer::<u16>::zeroed(r * hd.max(c.value_dim()).max(c.d))?;
        // the scratch sets of a layer's phases, carved at 256-byte offsets: GDN mixer, attention mixer, PLE block (all
        // before the MoE and never live together) and the grouped prompt-MoE buffers (the MoE phase, joined back to the
        // main stream before the next layer); Q4_WS_UNION=1 (default) overlays them, =0 lays them side by side
        let setb = |ns: &[usize]| -> (Vec<usize>, usize) {
            let mut off = vec![];
            let mut b = 0usize;
            for &n in ns {
                off.push(b);
                b += n.max(1).next_multiple_of(256);
            }
            (off, b)
        };
        let set = |ns: &[usize]| setb(&ns.iter().map(|n| n * 4).collect::<Vec<_>>());
        let pr = if ple { r } else { 0 };
        let (og, bg) = set(&[r * c.gdn_proj(), r * c.conv_dim(), r * c.value_dim()]);
        let (oa, ba) = set(&[r * (2 * qd + 2 * c.n_kv * c.head_dim), r * qd, r * qd, r * (c.idx_heads + 1) * c.idx_dim,
            r * c.idx_heads * c.idx_dim, r.min(score_rows()) * (ctx / c.kpool + 1), r * (c.idx_budget + c.kpool - 1)]);
        let (op, bp) = set(&[pr * hd, pr * c.d, pr * hd, pr * hd, pr * hd, pr * hd]);
        let pf_on = std::env::var("Q4_PF_MOE").map_or(true, |v| v != "0");
        let nd = (r * c.topk + pad_e.min(r * c.topk) * 127).next_multiple_of(128).max(128);
        let (ndm, bm) = (if pf_on { nd } else { 0 }, if pf_on && bmoe { r * c.topk } else { 0 });
        let (om, bmo) = setb(&[ndm * c.d / 2, ndm * c.d / 16, ndm * 2 * c.ff * 2, ndm * c.ff / 2, ndm * c.ff / 16, ndm * c.d * 2,
            bm * c.d * 2, bm * 2 * c.ff * 4, bm * c.ff * 2, bm * c.d * 4]);
        let union = env_flag("Q4_WS_UNION", true);
        let (ba0, bp0, bm0, ab) =
            if union { (0, 0, 0, bg.max(ba).max(bp).max(bmo)) } else { (bg, bg + ba, bg + ba + bp, bg + ba + bp + bmo) };
        let arena = DeviceBuffer::<u8>::zeroed(ab)?;
        let base = arena.ptr();
        let v = |o: usize| view::<f32>(base, o);
        let vu = |o: usize| view::<u32>(base, o);
        memt(&format!("workspace arena {} MiB (GDN {} / attention {} / PLE {} / prompt MoE {} MiB, union {union})", ab >> 20,
            bg >> 20, ba >> 20, bp >> 20, bmo >> 20));
        let (pfk, pfb) = if pf_on {
            let b = PfBufs {
                nd_max: nd,
                src: DeviceBuffer::zeroed(nd)?,
                g1: DeviceBuffer::zeroed(nd)?,
                g2: DeviceBuffer::zeroed(nd)?,
                dest: DeviceBuffer::zeroed(r * c.topk)?,
                c1: view(base, bm0 + om[0]),
                s1: view(base, bm0 + om[1]),
                h: view(base, bm0 + om[2]),
                c2: view(base, bm0 + om[3]),
                s2: view(base, bm0 + om[4]),
                y: view(base, bm0 + om[5]),
                xg: view(base, bm0 + om[6]),
                hf: view(base, bm0 + om[7]),
                ag: view(base, bm0 + om[8]),
                yf: view(base, bm0 + om[9]),
                tiles: DeviceBuffer::zeroed(3 * (c.n_expert + (r * c.topk).div_ceil(128) + 1))?,
            };
            (Some(fe_fp4::Kernels::load()?), Some(b))
        } else {
            (None, None)
        };
        kn.xb.set(xb.ptr());
        let w = Work {
            arena,
            xb,
            res: a(r * hd)?,
            xn: a(r * hd)?,
            lo: a(r * c.hc_lr)?,
            gate: a(r * hd)?,
            inj: a(r * c.hc)?,
            mixed: a(r * c.d)?,
            out: a(r * c.d)?,
            gp: v(og[0]),
            conv: v(og[1]),
            o: v(og[2]),
            y: a(r * c.value_dim().max(qd))?,
            aq: v(ba0 + oa[0]),
            q: v(ba0 + oa[1]),
            att: v(ba0 + oa[2]),
            rl: a(r * c.n_expert)?,
            sgu: a(r * 2 * c.ff_sh)?,
            sact: a(r * c.ff_sh)?,
            sh: a(r * c.d)?,
            glog: a(r)?,
            moe: a(r * c.d)?,
            emb: a(r * c.d)?,
            ids_tok: DeviceBuffer::zeroed(r)?,
            pidx: DeviceBuffer::zeroed(if ple { r * c.ple_heads() } else { 1 })?,
            pemb: a(if ple { r * c.ple_dim } else { 1 })?,
            pkey: v(bp0 + op[0]),
            pval: v(bp0 + op[1]),
            pkn: v(bp0 + op[2]),
            pqn: v(bp0 + op[3]),
            pgated: v(bp0 + op[4]),
            pcn: v(bp0 + op[5]),
            iqk: v(ba0 + oa[3]),
            iqv: v(ba0 + oa[4]),
            score: v(ba0 + oa[5]),
            sel: vu(ba0 + oa[6]),
            seln: DeviceBuffer::zeroed(r)?,
            qsel: DeviceBuffer::zeroed(r * (c.idx_budget / c.kpool))?,
            qnsel: DeviceBuffer::zeroed(r)?,
            hinv: DeviceBuffer::zeroed(r * c.hc)?,
            lob: DeviceBuffer::zeroed(r * c.hc_lr)?,
            amax: DeviceBuffer::zeroed(logit_rows_max.max(r))?,
            amax2: env_flag("Q4_ARGMAX2", true),
            apv: DeviceBuffer::zeroed(logit_rows_max.max(r) + 256)?,
            api: DeviceBuffer::zeroed(logit_rows_max.max(r) + 256)?,
            qpart: DeviceBuffer::zeroed(fe_q4f::Q4f::attn_part_len(QATTN_ROWS.min(r), c.n_kv,
                c.idx_budget + c.kpool - 1, 128))?,
            eids: DeviceBuffer::zeroed(it)?,
            ewts: a(it)?,
            qc: DeviceBuffer::zeroed((ib * c.d / 2).max(1))?,
            qs: DeviceBuffer::zeroed((ib * c.d / 16).max(1))?,
            eh: a((ib * 2 * c.ff).max(1))?,
            ac: DeviceBuffer::zeroed((ib * c.ff / 2).max(1))?,
            as_: DeviceBuffer::zeroed((ib * c.ff / 16).max(1))?,
            ey: a((ib * c.d).max(1))?,
            lrows: a(logit_rows_max * c.d)?,
            logits: a(logit_rows_max * c.vocab)?,
        };
    Ok(DevSide {
        kn, s, w, pfk, pfb,
        wss: (0..logit_rows_max.max(1).div_ceil(fe_q4f::MAXROWS)).map(|_| fe_q4f::Ws::new()).collect::<Result<Vec<_>>>()?,
        wsp: if std::env::var("Q4_PF_MOE").map(|v| v == "q4f").unwrap_or(false) {
            Some(fe_q4f::WsP::new(rows_max.min(2048))?)
        } else {
            None
        },
        aux: (0..std::env::var("Q4_PF_STREAMS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize))
            .map(|_| Ok((Stream::new()?, fe_cuda::Event::new_no_timing()?))).collect::<Result<Vec<_>>>()?,
        ev_fork: fe_cuda::Event::new_no_timing()?,
        rope_cs: DeviceBuffer::from_slice(rcs)?,
        rope_sn: DeviceBuffer::from_slice(rsn)?,
        rs: Stream::new()?,
        rev: fe_cuda::Event::new_no_timing()?,
        rconv: DeviceBuffer::zeroed(rconv_n.max(1))?,
    })
}

/// cos / sin of the rotary pairs at each position (see [`Model::rope_tables`]).
pub fn rope_tables_c(c: &Config, pos: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let half = c.n_rot / 2;
    let bfr = !env_flag("Q4_ROPE_F32", false);
    let inv: Vec<f32> = (0..half).map(|i| 1.0 / c.rope_base.powf((2 * i) as f32 / c.n_rot as f32)).collect();
    let r16 = |x: f32| if bfr { crate::weights::bf16_to_f32(fe_fp4::format::f32_to_bf16(x)) } else { x };
    let (mut cs, mut sn) = (vec![0f32; pos.len() * half], vec![0f32; pos.len() * half]);
    for (r, &p) in pos.iter().enumerate() {
        for k in 0..half {
            let th = p as f32 * inv[k];
            cs[r * half + k] = r16(th.cos());
            sn[r * half + k] = r16(th.sin());
        }
    }
    (cs, sn)
}

/// Softmax router, top-k by probability, weights renormalised (norm_topk_prob): (ids [rows][k], weights [rows][k]).
/// Decode-kind rows a fe-q4f attention launch (sizes the merge workspace).
const QATTN_ROWS: usize = 64;

fn bf16r(v: f32) -> f32 {
    static F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Q4_ROUTE_F32=1: route on the f32 logits / keep f32 weights (pre-reference behaviour, for A/B only)
    if *F32.get_or_init(|| env_flag("Q4_ROUTE_F32", false)) { v } else { crate::weights::bf16_to_f32(fe_fp4::format::f32_to_bf16(v)) }
}

static HEAT: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
static HEAT_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Count routed experts of prompt rows per (layer, expert) from now on (q4-run --heat-list: expert placement).
pub fn heat_enable() {
    HEAT_ON.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The counts since the last take: [layer * 256 + expert] (empty when nothing was routed).
pub fn heat_take() -> Vec<u64> {
    std::mem::take(&mut *HEAT.lock().unwrap())
}

fn heat_add(l: usize, ids: &[i32]) {
    let mut h = HEAT.lock().unwrap();
    if h.len() < (l + 1) * 256 {
        h.resize((l + 1) * 256, 0);
    }
    for &e in ids {
        if (0..256).contains(&e) {
            h[l * 256 + e as usize] += 1;
        }
    }
}

pub fn route(c: &Config, logits: &[f32], rows: usize) -> (Vec<i32>, Vec<f32>) {
    use rayon::prelude::*;
    let (ne, k) = (c.n_expert, c.topk);
    let mut ids = vec![0i32; rows * k];
    let mut wts = vec![0f32; rows * k];
    ids.par_chunks_mut(k).zip(wts.par_chunks_mut(k)).enumerate().for_each(|(r, (ir, wr))| {
        // the reference router output is bf16: equal logits tie, and ties go to the lower expert id
        let lr: Vec<f32> = logits[r * ne..(r + 1) * ne].iter().map(|&v| bf16r(v)).collect();
        let m = lr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut pr: Vec<f32> = lr.iter().map(|&v| (v - m).exp()).collect();
        let sum: f32 = pr.iter().sum();
        for p in pr.iter_mut() {
            *p /= sum;
        }
        let cmp = |a: &usize, b: &usize| pr[*b].partial_cmp(&pr[*a]).unwrap().then(a.cmp(b));
        let mut order: Vec<usize> = (0..ne).collect();
        order.select_nth_unstable_by(k - 1, cmp);
        order.truncate(k);
        order.sort_by(cmp);
        let ws: f32 = order.iter().map(|&e| pr[e]).sum();
        for j in 0..k {
            ir[j] = order[j] as i32;
            wr[j] = bf16r(pr[order[j]] / ws);
        }
    });
    (ids, wts)
}

/// PLE table rows for the tokens at positions pos0.. after the history `hist` (Qwen4MoeTextNGramEmbedding: n-gram
/// contexts cut at an EOS and at the sequence start, filled with EOS; mixed = XOR of token * multiplier; row =
/// mixed % head vocab + head offset). Returns [toks][heads].
pub fn ple_rows(c: &Config, mult: &[u64], off: &[u64], vocab: &[u64], hist: &[u32], pos0: usize, toks: &[u32]) -> Vec<u32> {
    let nh = c.ple_heads();
    let mut idx = vec![0u32; toks.len() * nh];
    let all = |p: usize| -> u32 { if p < pos0 { hist[p] } else { toks[p - pos0] } };
    for i in 0..toks.len() {
        let p = pos0 + i;
        let mut ctxt = vec![0u64; c.ngram];
        ctxt[0] = all(p) as u64;
        let mut cut = false;
        for s in 1..c.ngram {
            let t: i64 = if cut || p < s { -1 } else { all(p - s) as i64 };
            cut = cut || t < 0 || t == c.eos as i64;
            ctxt[s] = if cut { c.eos as u64 } else { t as u64 };
        }
        for n in 2..=c.ngram {
            let mut mixed = ctxt[0].wrapping_mul(mult[0]);
            for j in 1..n {
                mixed ^= ctxt[j].wrapping_mul(mult[j]);
            }
            let base = (n - 2) * c.heads_per_ngram;
            for gg in 0..c.heads_per_ngram {
                let h = base + gg;
                idx[i * nh + h] = (mixed % vocab[h] + off[h]) as u32;
            }
        }
    }
    idx
}

/// Unused-name guard for HashMap import in later modules.
#[allow(dead_code)]
type _M = HashMap<u8, u8>;
