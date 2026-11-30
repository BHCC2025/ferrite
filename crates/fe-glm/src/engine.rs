//! The decode-row forward: 1-8 rows a step (consecutive positions of one sequence, teacher-forced or generated),
//! layer after layer down the chain of cards.
//!
//! One MoE layer on its card's stream, no host sync inside:
//! attention (latent K/V row written first, DSA top-k on a full-indexer layer past 2,048 keys), router, `glm_actq`;
//! picks + int8 x copied to the pinned mailbox, `ready[l]` written; shared expert and this card's picks; the stream
//! waits on `done[l]`; `glm_moe_fin` sums card and CPU rows (the CPU's straight from mapped pinned memory).
//! The host thread is the CPU lane: it spins on `ready[l]`, runs the RAM picks in fe-tq's pool and sets `done[l]`.
use crate::cfg::Cfg;
use crate::load::{self, Fp8, LayerW, Mlp};
use crate::plan::{self, Force};
use crate::st::StFile;
use crate::RMAX;
use anyhow::{bail, Context as _, Result};
use fe_cuda::{Context, DevPtr, DeviceBuffer, Event, Function, Graph, HostBuffer, Module, Stream};
use fe_glmt::{Glmt, Ws};
use fe_tq::exec::{out_rows, ChainCall, ChainPoll, Exec, Pick};
use fe_tq::model::Entry;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Dynamic shared memory of the k-glm kernels (their `*_SMEM` constants).
const GEMM8_SMEM: u32 = 4 * (32 * 80 + 16 * 144) + 2 * 32 * 144;
const GEMM8M_SMEM: u32 = 4 * (32 * 80 + 64 * 144) + 2 * 32 * 144;
/// k-glm `GEMM8W_SMEM`: 3 stages of (64 weight rows x 80 + 128 rows x 144) + 2 x 64 x 144.
const GEMM8W_SMEM: u32 = 3 * (64 * 80 + 128 * 144) + 2 * 64 * 144;
/// k-glm `gemm8v_wide_smem`.
const fn gw_smem(bm: u32, bn: u32, st: u32) -> u32 {
    st * (bn * 80 + bm * 144) + 2 * bn * 144
}
/// k-glm gv.rs: `glm_gemv8` (decode rows, the bits of glm_gemm8): 4 warps of 8 output columns a block, 8 stages a warp.
const GEMV8_COLS: u32 = 32;
/// k-glm `glm_gemm8d`: glm_gemm8 with 8 stages.
const GEMM8D_SMEM: u32 = 8 * (32 * 80 + 16 * 144) + 2 * 32 * 144;
/// k2.rs `gemm8v_smem`.
const fn gemm8v_smem(s: u32, nw: u32) -> u32 {
    s * (8 * nw * 80 + 16 * 144) + 2 * 8 * nw * 144
}
const fn gemv8_smem(m: u32) -> u32 {
    4 * (8 * (8 * 64 + m * 128) + 2 * 8 * 144)
}
pub(crate) const BGEMM_SMEM1: u32 = 3 * (32 * 144 + 16 * 144);
pub(crate) const BGEMM_SMEM4: u32 = 3 * (32 * 144 + 64 * 144);
const ATTN_OUT_SMEM: u32 = 3 * (64 * 80 + 64 * 144);
/// k2.rs glm_attn_out2.
const AO2_SMEM: u32 = 3 * (64 * 144 + 64 * 144);
/// k2.rs glm_idx_score2k.
const IX2_SMEM: u32 = 64 * 272 + 2 * 32 * 272 + 2 * 32 * 32 * 4;
const IDX_SMEM1: u32 = 64 * 272;
const IDX_SMEM4: u32 = 160 * 272;
pub(crate) const LATW: usize = 576;
/// eps of `q_a_layernorm` and `kv_a_layernorm` (the reference builds them with the norm's default, not `rms_norm_eps`).
const LAT_EPS: f32 = 1e-6;
pub(crate) const TOPK: usize = 2048;
/// Row groups of a pipelined step (crate::pipe): the CPU experts of one group run beside the card work of the other.
pub const GMAX: usize = 2;

/// Which work set of a card a call uses: the prompt path's, or the decode step's of row group g.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Wsel {
    Pf,
    G(usize),
    /// The MTP layer's own work set (crate::mtp).
    M,
}

/// `li` of the MTP layer in the layer calls ([`lay`]): the last card holds it beside its own layers.
pub(crate) const MTP_LI: usize = usize::MAX;

/// Layer `li` of a card, or the MTP layer ([`MTP_LI`]).
pub(crate) fn lay(c: &Card, li: usize) -> &LayerW {
    if li == MTP_LI { &c.mtp.as_ref().expect("the card holds no MTP layer").lw } else { &c.layers[li] }
}

/// A row group of a step: its index (its hand-shake flags) and its first row in the step (its rows of the host buffers:
/// mailbox, pinned staging, logits, dumps).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Gp {
    pub g: usize,
    pub a: usize,
}

/// Rows of one lane inside a row group: rows r0 .. r0 + n of the group's work set, at the positions pos0 .., K/V cells
/// from `kv` (the lane's first cell). `bound` / `bound_s`: see [`RowSet::bound`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Run {
    pub r0: usize,
    pub n: usize,
    pub pos0: usize,
    pub kv: usize,
    pub bound: usize,
    pub bound_s: usize,
}

pub(crate) struct Kern {
    _m: Module,
    /// GLM_ROUTE3: post norm + router logits + pick in one launch (k-glm kr.rs)
    route3: Function,
    pub(crate) cp16: Function,
    cp2d: Function,
    put32: Function,
    spin32: Function,
    gemm8: Function,
    gemm8m: Function,
    /// k-glm glm_gemm8w: glm_gemm8m's bits with 128 x 64 block tiles, for GEMMs of at least `gw_min` rows when `gw` (GLM_GW=1, GLM_GW_MIN, default 128).
    pub(crate) gemm8w: Function,
    /// Wide-tile variants (name, kernel, block rows, block columns, threads, dynamic smem): "a" = glm_gemm8w (128 x 64, 3 stages),
    /// "b" 128 x 128 / 2 stages, "c" 64 x 128 / 3, "d" 128 x 64 / 2; GLM_GW_VAR picks the one GLM_GW uses (default a).
    pub(crate) gwv: Vec<(&'static str, Function, u32, u32, u32, u32)>,
    pub(crate) gw_var: usize,
    pub(crate) gw: bool,
    pub(crate) gw_min: u32,
    gemv8: Function,
    gemm8d: Function,
    /// k2.rs glm_gemm8 variants (name, kernel, dynamic smem, warps a block): the same products, other block shapes and
    /// stage counts; `gdv` = the one GLM_GDV names (s8w2, s12w2, s16w2, s8w1, s16w1, s12w4) for long-k GEMMs when `gd`
    /// (GLM_GDV_ALL=1: for every FP8 GEMM of up to 16 rows).
    pub(crate) gvar: Vec<(&'static str, Function, u32, u32)>,
    pub(crate) gdv: Option<usize>,
    pub(crate) gdv_all: bool,
    cpw: Function,
    /// FP8 GEMMs of up to 16 rows and k >= 8,192 by glm_gemm8d (GLM_GD=1; default off in the integration branch until the window's bit checks; same bits; glm_gemv8 first when `gv`).
    pub(crate) gd: bool,
    /// FP8 GEMMs of up to 16 rows and k >= 8,192 (o_proj, dense down) by `glm_gemv8` (GLM_GV=1) instead of `glm_gemm8`: the same bits.
    pub(crate) gv: bool,
    /// The k2.rs versions of rms / gemv / router_pick / moe_fin (GLM_K2=1; default off in the integration branch until the window's bit checks; same bits), and both versions of each.
    pub(crate) k2: bool,
    kv: [[Function; 2]; 4],
    pub(crate) gemv: Function,
    pub(crate) rms: Function,
    add: Function,
    add_sl: Function,
    silu_mul: Function,
    silu_mul2: Function,
    attn_sc2: Function,
    attn_out2: Function,
    idx_score2k: Function,
    topk2: Function,
    b2f: Function,
    kv_store: Function,
    pub(crate) bgemm_b1: Function,
    pub(crate) bgemm_b4: Function,
    bgemm_f4: Function,
    qrope: Function,
    attn_sm: Function,
    attn_out: Function,
    idx_store: Function,
    idx_qprep: Function,
    idx_score1: Function,
    idx_score4: Function,
    topk: Function,
    router_pick: Function,
    moe_fin: Function,
    pub(crate) moe_fin_p: Function,
}
impl Kern {
    fn new() -> Result<Kern> {
        let m = Module::load(crate::K_GLM_CUBIN)?;
        let f = |n: &str| m.function(n);
        let gwv = vec![("a", f("glm_gemm8w")?, 128u32, 64u32, 256u32, GEMM8W_SMEM), ("b", f("glm_gemm8w_b")?, 128, 128, 512, gw_smem(128, 128, 2)),
            ("c", f("glm_gemm8w_c")?, 64, 128, 256, gw_smem(64, 128, 3)), ("d", f("glm_gemm8w_d")?, 128, 64, 256, gw_smem(128, 64, 2))];
        let gw_var = std::env::var("GLM_GW_VAR").ok().and_then(|v| gwv.iter().position(|x| x.0 == v)).unwrap_or(0);
        let k = Kern { route3: f("glm_route3")?, gemm8: f("glm_gemm8")?, gemm8m: f("glm_gemm8m")?, gemm8w: f("glm_gemm8w")?, gwv, gw_var, gw: std::env::var("GLM_GW").is_ok_and(|v| v == "1"),
            gw_min: std::env::var("GLM_GW_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(128), gemv8: f("glm_gemv8")?, gemm8d: f("glm_gemm8d")?, cpw: f("glm_cpw")?,
            gvar: [("s8w2", 8u32, 2u32), ("s12w2", 12, 2), ("s16w2", 16, 2), ("s8w1", 8, 1), ("s16w1", 16, 1), ("s12w4", 12, 4)].iter()
                .map(|&(nm, st, nw)| Ok((nm, f(&format!("glm_gemm8_{nm}"))?, gemm8v_smem(st, nw), nw))).collect::<Result<Vec<_>>>()?,
            gdv: None, gdv_all: std::env::var("GLM_GDV_ALL").is_ok_and(|v| v == "1"), gd: std::env::var("GLM_GD").is_ok_and(|v| v == "1"), gv: std::env::var("GLM_GV").map_or(false, |v| v == "1"), k2: true,
            kv: [[f("glm_rms")?, f("glm_rms2")?], [f("glm_gemv")?, f("glm_gemv2")?], [f("glm_router_pick")?, f("glm_router_pick2")?], [f("glm_moe_fin")?, f("glm_moe_fin2")?]], gemv: f("glm_gemv")?, rms: f("glm_rms")?, add: f("glm_add")?, add_sl: f("glm_add_sl")?, cp16: f("glm_cp16")?, cp2d: f("glm_cp2d")?, put32: f("glm_put32")?, spin32: f("glm_spin32")?,
            silu_mul: f("glm_silu_mul")?, silu_mul2: f("glm_silu_mul2")?, attn_sc2: f("glm_attn_sc2")?, attn_out2: f("glm_attn_out2")?, idx_score2k: f("glm_idx_score2k")?, topk2: f("glm_topk2")?, b2f: f("glm_b2f")?, kv_store: f("glm_kv_store")?, bgemm_b1: f("glm_bgemm_b1")?,
            bgemm_b4: f("glm_bgemm_b4")?, bgemm_f4: f("glm_bgemm_f4")?, qrope: f("glm_qrope")?, attn_sm: f("glm_attn_sm")?,
            attn_out: f("glm_attn_out")?, idx_store: f("glm_idx_store")?, idx_qprep: f("glm_idx_qprep")?,
            idx_score1: f("glm_idx_score1")?, idx_score4: f("glm_idx_score4")?, topk: f("glm_topk")?,
            router_pick: f("glm_router_pick")?, moe_fin: f("glm_moe_fin")?, moe_fin_p: f("glm_moe_fin_p")?, _m: m };
        k.gemm8m.set_max_dynamic_smem(GEMM8M_SMEM)?;
        k.gemm8w.set_max_dynamic_smem(GEMM8W_SMEM)?;
        for v in &k.gwv {
            v.1.set_max_dynamic_smem(v.5)?;
        }
        k.gemv8.set_max_dynamic_smem(gemv8_smem(16))?;
        k.gemm8d.set_max_dynamic_smem(GEMM8D_SMEM)?;
        k.attn_out2.set_max_dynamic_smem(AO2_SMEM)?;
        for v in &k.gvar {
            v.1.set_max_dynamic_smem(v.2)?;
        }
        let mut k = k;
        k.gdv = std::env::var("GLM_GDV").ok().and_then(|n| k.gvar.iter().position(|v| v.0 == n));
        let mut k = k;
        k.set_k2(std::env::var("GLM_K2").is_ok_and(|v| v == "1"));
        Ok(k)
    }
    fn set_k2(&mut self, on: bool) {
        self.k2 = on;
        let i = on as usize;
        self.rms = self.kv[0][i].clone();
        self.gemv = self.kv[1][i].clone();
        self.router_pick = self.kv[2][i].clone();
        self.moe_fin = self.kv[3][i].clone();
    }
}

/// Work buffers of one card for `rows` rows a call; the attention and indexer buffers hold `tile` rows.
pub(crate) struct Work {
    pub(crate) rows: usize,
    pub(crate) tile: usize,
    pub(crate) ctx: usize,
    pub(crate) x: DeviceBuffer<u16>,
    pub(crate) x1: DeviceBuffer<u16>,
    h: DeviceBuffer<u16>,
    pub(crate) h2: DeviceBuffer<u16>,
    ao: DeviceBuffer<u16>,
    pub(crate) ys: DeviceBuffer<u16>,
    /// Output of the joined q_a | wk | kv_a GEMM, [rows][LayerW::qkv.n] (2,752 or 2,624 columns).
    qkv: DeviceBuffer<u16>,
    qr: DeviceBuffer<u16>,
    qs: DeviceBuffer<u16>,
    att: DeviceBuffer<u16>,
    qp: DeviceBuffer<u16>,
    sc: DeviceBuffer<f32>,
    pr: DeviceBuffer<u16>,
    o: DeviceBuffer<u16>,
    qi: DeviceBuffer<u16>,
    iq: DeviceBuffer<u16>,
    hw: DeviceBuffer<f32>,
    pub(crate) isc: DeviceBuffer<f32>,
    pub(crate) list: DeviceBuffer<i32>,
    rl: DeviceBuffer<f32>,
    /// glm_route3's block counter (zero between launches)
    rcnt: DeviceBuffer<u32>,
    pub(crate) ids: DeviceBuffer<i32>,
    pub(crate) wts: DeviceBuffer<f32>,
    pub(crate) mrg: DeviceBuffer<f32>,
    xf: DeviceBuffer<f32>,
    g: DeviceBuffer<u16>,
    u: DeviceBuffer<u16>,
    mid: DeviceBuffer<u16>,
    /// The joined shared-expert gate | up rows of a decode step [rows][2 moe_inter] (step work sets only).
    gu: DeviceBuffer<u16>,
    pub(crate) pos: DeviceBuffer<i32>,
    pub(crate) cs: DeviceBuffer<f32>,
    pub(crate) hn: DeviceBuffer<f32>,
    pub(crate) logits: DeviceBuffer<f32>,
}
impl Work {
    /// `ff`: widest FFN inner size of the card's layers. `step`: a decode work set (own x, positions, top-k lists; the
    /// prompt path keeps those per prompt row). `last`: the card with the output head.
    pub(crate) fn new(c: &Cfg, rows: usize, tile: usize, ctx: usize, ff: usize, step: bool, last: bool) -> Result<Work> {
        let r = rows;
        let t = tile.min(rows);
        let z16 = |n: usize| DeviceBuffer::<u16>::zeroed(n.max(1));
        let zf = |n: usize| DeviceBuffer::<f32>::zeroed(n.max(1));
        let s = if step { r } else { 0 };
        Ok(Work { rows: r, tile: t, ctx, x: z16(s * c.hid)?, x1: z16(r * c.hid)?, h: z16(r * c.hid)?, h2: z16(r * c.hid)?,
            ao: z16(r * c.hid)?, ys: z16(r * c.hid)?, qkv: z16(r * (c.q_lora + c.idx_dim + LATW))?, qr: z16(r * c.q_lora)?, qs: z16(r * c.heads * 256)?,
            att: z16(r * c.heads * c.vdim)?, qp: z16(t * c.heads * LATW)?, sc: zf(t * c.heads * TOPK)?,
            pr: z16(t * c.heads * TOPK)?, o: z16(t * c.heads * c.kv_lora)?, qi: z16(t * c.idx_heads * c.idx_dim)?,
            iq: z16(t * c.idx_heads * c.idx_dim)?, hw: zf(t * c.idx_heads)?,
            isc: zf(if ctx > TOPK { t * ctx } else { 0 })?, list: DeviceBuffer::zeroed((s * TOPK).max(1))?, rl: zf(r * c.n_exp)?, rcnt: DeviceBuffer::zeroed(4)?,
            ids: DeviceBuffer::zeroed(r * c.topk)?, wts: zf(r * c.topk)?, mrg: zf(r)?, xf: zf(r * c.hid)?, g: z16(r * ff)?,
            u: z16(r * ff)?, mid: z16(r * ff)?, gu: z16(if step { r * 2 * c.moe_inter } else { 0 })?, pos: DeviceBuffer::zeroed(s.max(1))?, cs: zf(s * 64)?,
            hn: zf(RMAX * c.hid)?, logits: zf(if last || step { RMAX * c.vocab } else { 1 })? })
    }
}

pub(crate) struct Card {
    pub(crate) ctx: Arc<Context>,
    pub(crate) s: Stream,
    pub(crate) k: Kern,
    pub(crate) glmt: Glmt,
    gws: Ws,
    pub(crate) w: Work,
    pub(crate) range: Range<usize>,
    pub(crate) layers: Vec<LayerW>,
    /// Final norm weight (the last card).
    pub(crate) head: Option<DeviceBuffer<u16>>,
    /// This card's vocabulary rows of lm_head ([`Tp::hsplit`]).
    pub(crate) hsl: Option<DeviceBuffer<u16>>,
    /// `osl[l]`: this card's output rows of layer l's o_proj, for the layers of other cards ([`Tp::osplit`]).
    pub(crate) osl: Vec<Option<Fp8>>,
    /// `qsl[l]`: this card's heads of layer l's q_b (their rows) and W_k^T, for the layers of other cards ([`Tp::qsplit`]).
    pub(crate) qsl: Vec<Option<(Fp8, DeviceBuffer<u16>)>>,
    /// `hg[c]`: this card's part of card c's one-row decode step as a graph (its o_proj rows, its head rows), and
    /// whether the helper graphs of this card's own step were captured.
    pub(crate) hg: Vec<Option<Graph>>,
    pub(crate) hg_key: Option<u32>,
    /// The prompt path's buffers (crate::pf), when the engine was opened with prompt rows.
    pub(crate) pf: Option<crate::pf::PfCard>,
    /// The one-row decode graph of this card and its key (crate::dec).
    pub(crate) dg: Option<(u64, Graph)>,
    /// Event marks of a profiled step (crate::dec).
    pub(crate) evs: Vec<Event>,
    /// Work sets and card-expert buffers of row groups 1 .. GMAX of a pipelined step (group 0 uses `w` and `gws`).
    pub(crate) wg: Vec<Work>,
    pub(crate) gwsg: Vec<Ws>,
    /// This card's stream of a pipelined step as one graph a step shape (crate::pipe; keys in `Engine::pkey`, same order).
    pub(crate) pg: Vec<Graph>,
    /// Side stream of a pipelined step: a group's shared expert and card experts beside the other group's attention; the fork
    /// and join events of every row group.
    pub(crate) s2: Stream,
    pub(crate) evf: Vec<Event>,
    pub(crate) evj: Vec<Event>,
    /// GLM_SIDE2: the card experts' own side stream (beside the shared expert on `s2`) and its join events.
    pub(crate) s3: Stream,
    pub(crate) evk: Vec<Event>,
    /// The MTP layer and its buffers (the last card, when the engine was opened with `Opts::mtp`).
    pub(crate) mtp: Option<crate::mtp::MtpCard>,
    /// GLM_DFLAGS (set at load, any value): this card's copies of the flag buffers in its own memory and its signal stream.
    pub(crate) df: Option<DFl>,
}

/// glm53-tail, GLM_DFLAGS: device-memory hand-shake flags. A card's waits read its own memory instead of polling pinned
/// host memory over PCIe (every card hangs off socket 0, where the CPU lane runs ~10% slower in drafted passes). `f` has
/// the layout of `Engine::flags` (the host raises a done flag with cuStreamWriteValue32 on the owner card's `ss`), `t` the
/// layout of `Tp::flags` (mode 2: the card before writes the next card's start flag over the peer link). Zeroed with the
/// host flags; same bits (placement of the flags only).
pub(crate) struct DFl {
    pub(crate) f: DeviceBuffer<u32>,
    pub(crate) t: DeviceBuffer<u32>,
    pub(crate) ss: Stream,
}

/// The start flag of card `c` for row group `g` (raised by card c - 1, waited for by card c): in card c's memory in
/// GLM_DFLAGS mode 2 when the two cards have peer access both ways, else the pinned host word.
pub(crate) fn start_flag(cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], g: usize, c: usize) -> DevPtr {
    let h = tp.start(g, c);
    if tp.df >= 2 && c > 0 && c < cards.len() && p2p[c - 1][c] && p2p[c][c - 1] {
        if let Some(d) = &cards[c].df {
            return DevPtr(d.t.ptr().0 + (h.0 - tp.flags.dev().0));
        }
    }
    h
}

/// The card-expert buffers of row group g.
/// Sets the card experts' launch geometry from GLM_GLMT_LPR / GLM_GLMT_LPR_DOWN / GLM_GLMT_WARPS (checked: powers of two that divide
/// the superblocks of k, at most 16 lanes, 1-8 warps).
pub(crate) fn glmt_geometry(g: &mut Glmt, hid: usize, nff: usize) -> Result<()> {
    let list = |k: &str| -> Option<Vec<u32>> { std::env::var(k).ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()) };
    let ok = |l: &[u32], nsb: usize| l.len() == 4 && l.iter().all(|&v| v.is_power_of_two() && v <= 16 && nsb % v as usize == 0);
    if let Some(l) = list("GLM_GLMT_LPR") {
        if !ok(&l, hid / 256) {
            bail!("GLM_GLMT_LPR={l:?}: 4 powers of two <= 16 dividing {}", hid / 256);
        }
        g.lpr_gu = [l[0], l[1], l[2], l[3]];
    }
    if let Some(l) = list("GLM_GLMT_LPR_DOWN") {
        if !ok(&l, nff / 256) {
            bail!("GLM_GLMT_LPR_DOWN={l:?}: 4 powers of two <= 16 dividing {}", nff / 256);
        }
        g.lpr_down = [l[0], l[1], l[2], l[3]];
    }
    if let Some(w) = list("GLM_GLMT_WARPS") {
        if w.len() != 2 || w.iter().any(|&x| !(1..=8).contains(&x)) {
            bail!("GLM_GLMT_WARPS={w:?}: gu,down warps a block (1-8)");
        }
        g.warps_gu = w[0];
        g.warps_down = w[1];
    }
    Ok(())
}

pub(crate) fn gw(c: &Card, g: usize) -> &Ws {
    if g == 0 { &c.gws } else { &c.gwsg[g - 1] }
}

/// The row split of the large projections over the cards. Every output row is one dot product, so a row has the
/// same bits whichever card computes it. o_proj of a layer: the layer's card and the cards it has peer copies with
/// (a card without any peer link: every card, through pinned host memory) each hold a range of output rows; the
/// attention output goes to them, their rows come back. The head: every card holds a range of vocabulary rows, gets
/// the final hidden row through pinned memory and copies its logits to the host itself.
/// The hand-shake runs on flags in pinned memory, cleared by the host before every step: `go[l]` raised by the
/// layer's card when its attention output is ready, `done[l][card]` by a helper when its rows have arrived.
pub(crate) struct Tp {
    /// Per layer: (card, first output row, end), rising rows, at most four, the layer's own card among them.
    pub(crate) osplit: Vec<Vec<(usize, usize, usize)>>,
    /// Per layer: (card, first head, end) of the head split of q_b and W_k^T over the layer's card and its peers (empty:
    /// no split). Every head's q' is the same chain of products on whichever card; the layer's card takes the others'
    /// q' rows of a decode step by a peer read before its scores. `qon`: decode steps use it (GLM_QS, m3 qs0 / qs1).
    pub(crate) qsplit: Vec<Vec<(usize, usize, usize)>>,
    /// Per layer: its heads live on one card each (the layer's card freed the helpers' rows), so decode steps split it
    /// whatever `qon` says.
    pub(crate) qkeep: Vec<bool>,
    pub(crate) qon: bool,
    /// Pinned staging of the q split for a layer's card without peer links (card 0): q_a's normed rows [RMAX][q_lora]
    /// and the helpers' q' rows [RMAX][heads][576].
    pub(crate) qr_h: HostBuffer<u16>,
    pub(crate) qp_h: HostBuffer<u16>,
    /// The engine's pinned cos / sin rows of the step (`Engine::cs_h`), read by a staged helper's RoPE.
    pub(crate) cs_h: DevPtr,
    /// Per card: its vocabulary rows (first, end).
    pub(crate) hsplit: Vec<(usize, usize)>,
    pub(crate) flags: HostBuffer<u32>,
    /// Pinned staging for the links without peer copies: attention output [rows][heads * vdim], o_proj rows in
    /// the slice layout of `glm_add_sl`, final hidden rows.
    pub(crate) att: HostBuffer<u16>,
    pub(crate) ao: HostBuffer<u16>,
    pub(crate) hn: HostBuffer<f32>,
    /// How the cards raise and wait for flags ([`flag_set`], [`flag_wait`]): 0 the stream's write / wait operations,
    /// 1 one-thread kernels that write / poll the word with the stream's wait kept behind the poll, 2 the kernels alone.
    pub(crate) kflag: u32,
    /// GLM_DFLAGS mode in force (glm53-tail; see [`DFl`]): 0 the cards poll the flags in pinned host memory, 1 the CPU
    /// lane's done flags in each card's own memory, 2 also the chain start flags between peer cards. Graph keys hold it.
    pub(crate) df: u8,
    nl: usize,
    nc: usize,
    /// Flags of one row group (every group has its own set).
    pub(crate) fs: usize,
}

/// Polls of `glm_spin32` before it gives up (a poll is a read of host memory by the card).
const SPIN_CAP: u32 = 200_000_000;

/// Raises a hand-shake flag (a 32-bit word in mapped pinned host memory) in stream order.
pub(crate) unsafe fn flag_set(k: &Kern, s: &Stream, kf: u32, addr: DevPtr, v: u32) -> Result<()> {
    unsafe {
        if kf > 0 {
            s.launch(&k.put32, 1u32, 1u32, 0, (addr, v))?;
        } else {
            s.write_value32(addr, v)?;
        }
    }
    Ok(())
}

/// Holds the stream until a hand-shake flag has the value `v`.
pub(crate) unsafe fn flag_wait(k: &Kern, s: &Stream, kf: u32, addr: DevPtr, v: u32) -> Result<()> {
    unsafe {
        if kf > 0 {
            s.launch(&k.spin32, 1u32, 1u32, 0, (addr, v, SPIN_CAP))?;
        }
        if kf < 2 {
            s.wait_value32(addr, v, true)?;
        }
    }
    Ok(())
}
impl Tp {
    pub(crate) fn go(&self, g: usize, l: usize) -> DevPtr {
        self.flags.dev().add::<u32>(fi(g * self.fs + l))
    }
    pub(crate) fn done(&self, g: usize, l: usize, c: usize) -> DevPtr {
        self.flags.dev().add::<u32>(fi(g * self.fs + self.nl + l * self.nc + c))
    }
    /// Index in `flags` (host words) of [`Tp::hgo`] / [`Tp::start`].
    pub(crate) fn hgo_ix(&self, g: usize) -> usize {
        fi(g * self.fs + self.nl * (1 + self.nc))
    }
    pub(crate) fn start_ix(&self, g: usize, c: usize) -> usize {
        fi(g * self.fs + self.nl * (1 + self.nc) + 1 + c)
    }
    pub(crate) fn hgo(&self, g: usize) -> DevPtr {
        self.flags.dev().add::<u32>(fi(g * self.fs + self.nl * (1 + self.nc)))
    }
    /// Raised by card c - 1 at the end of its part of a chained step (one row, or row group g of a pipelined step):
    /// card c's row state is ready.
    pub(crate) fn start(&self, g: usize, c: usize) -> DevPtr {
        self.flags.dev().add::<u32>(fi(g * self.fs + self.nl * (1 + self.nc) + 1 + c))
    }
    /// Raised by the layer's card when q_a's normed rows are ready (the q split's helpers start).
    pub(crate) fn qgo(&self, g: usize, l: usize) -> DevPtr {
        self.flags.dev().add::<u32>(fi(g * self.fs + self.nl * (1 + self.nc) + 1 + self.nc + l))
    }
    /// Raised by helper c when its heads' q' rows are ready.
    pub(crate) fn qdone(&self, g: usize, l: usize, c: usize) -> DevPtr {
        self.flags.dev().add::<u32>(fi(g * self.fs + self.nl * (1 + self.nc) + 1 + self.nc + self.nl + l * self.nc + c))
    }
    /// The q split of layer l for a work set (decode steps only), when on.
    pub(crate) fn qs(&self, l: usize, ws: Wsel) -> Option<&[(usize, usize, usize)]> {
        // the MTP layer's work set (Wsel::M) never takes the split: its o_proj is on the last card alone
        // a layer whose heads live on one card each (GLM_QS_DEDUP) always takes the split in decode steps: without it
        // the layer's card would read the helpers' heads over the peer links
        let on = self.qon || self.qkeep.get(l).copied().unwrap_or(false);
        if on && !matches!(ws, Wsel::Pf | Wsel::M) && self.qsplit.get(l).is_some_and(|q| !q.is_empty()) { Some(&self.qsplit[l]) } else { None }
    }
    /// Clears the flags (every stream is idle).
    pub(crate) fn reset(&mut self) {
        let p = self.flags.as_mut_ptr();
        for i in 0..self.flags.len() {
            unsafe { std::ptr::write_volatile(p.add(i), 0) };
        }
        fence(Ordering::SeqCst);
        flush_flags(p as *const u8, self.flags.len() * size_of_val(unsafe { &*p }));
    }
    /// Room in the pinned staging for `rows` rows a call.
    pub(crate) fn size_for(&mut self, rows: usize, ka: usize, hid: usize) -> Result<()> {
        if self.att.len() < rows * ka {
            self.att = HostBuffer::alloc(rows * ka)?;
            self.ao = HostBuffer::alloc(rows * hid)?;
        }
        Ok(())
    }
    /// Whether card `j` computes rows for a layer of `range` (another card's layers).
    pub(crate) fn helps(&self, range: &Range<usize>, j: usize) -> bool {
        range.clone().any(|l| self.osplit[l].iter().any(|x| x.0 == j))
    }
    pub(crate) fn head_rows(&self, j: usize) -> usize {
        self.hsplit[j].1 - self.hsplit[j].0
    }
}

/// The split for the card ranges `ranges` (see [`Tp`]). GLM_TP=0: no split. GLM_TP_W=a,b,..: weight of each card's
/// share of o_proj rows; GLM_TP_LEAD / GLM_TP_LEAD_ST: the weight of the layer's own card times this (peer group,
/// default 1.5: its rows need no hand-shake / host-staged group, default 1); GLM_TP_HEAD=a,b,..: each card's share of the
/// vocabulary rows.
fn tp_split(cfg: &Cfg, ranges: &[Range<usize>], p2p: &[Vec<bool>], on: bool) -> Result<(Vec<Vec<(usize, usize, usize)>>, Vec<(usize, usize)>)> {
    let nc = ranges.len();
    let nl = ranges.last().map_or(0, |r| r.end);
    let on = on && nc > 1 && cfg.hid % 128 == 0;
    let envf = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
    let envl = |k: &str| -> Vec<f64> {
        std::env::var(k).ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default()
    };
    let deal = |w: &[f64], units: usize| -> Vec<usize> {
        let tot: f64 = w.iter().sum::<f64>().max(1e-9);
        let q: Vec<f64> = w.iter().map(|x| x.max(0.0) / tot * units as f64).collect();
        let mut u: Vec<usize> = q.iter().map(|x| x.floor() as usize).collect();
        let mut ord: Vec<usize> = (0..w.len()).collect();
        ord.sort_by(|&a, &b| (q[b] - u[b] as f64).partial_cmp(&(q[a] - u[a] as f64)).unwrap().then(a.cmp(&b)));
        let mut rest = units.saturating_sub(u.iter().sum::<usize>());
        for &i in ord.iter().cycle() {
            if rest == 0 {
                break;
            }
            u[i] += 1;
            rest -= 1;
        }
        u
    };
    let cw = envl("GLM_TP_W");
    let (lead_p, lead_s) = (envf("GLM_TP_LEAD", 1.5), envf("GLM_TP_LEAD_ST", 1.0));
    let mut osplit = Vec::with_capacity(nl);
    for l in 0..nl {
        let ci = ranges.iter().position(|r| r.contains(&l)).unwrap();
        let mut parts = vec![ci];
        let mut lw = 1.0;
        if on {
            let peers: Vec<usize> = (0..nc).filter(|&j| j != ci && p2p[ci][j] && p2p[j][ci]).take(3).collect();
            if peers.is_empty() {
                parts.extend((0..nc).filter(|&j| j != ci).take(3));
                lw = lead_s;
            } else {
                parts.extend(peers);
                lw = lead_p;
            }
            parts.sort_unstable();
        }
        let w: Vec<f64> = parts.iter().map(|&j| cw.get(j).copied().unwrap_or(1.0) * if j == ci { lw } else { 1.0 }).collect();
        let u = deal(&w, cfg.hid / 128);
        let mut sp = Vec::new();
        let mut a = 0;
        for (i, &j) in parts.iter().enumerate() {
            if u[i] > 0 {
                sp.push((j, a, a + u[i] * 128));
                a += u[i] * 128;
            } else if j == ci {
                bail!("layer {l}: the row split leaves the layer's own card without rows (GLM_TP_W / GLM_TP_LEAD)");
            }
        }
        if !on {
            sp = vec![(ci, 0, cfg.hid)];
        }
        osplit.push(sp);
    }
    let mut hsplit = vec![(0usize, 0usize); nc];
    if on {
        let mut w = envl("GLM_TP_HEAD");
        if w.len() != nc || w.iter().sum::<f64>() <= 0.0 {
            w = vec![1.0; nc];
        }
        let u = deal(&w, cfg.vocab.div_ceil(8));
        let mut a = 0;
        for j in 0..nc {
            let b = (a + u[j] * 8).min(cfg.vocab);
            hsplit[j] = (a, b);
            a = b;
        }
    } else {
        hsplit[nc - 1] = (0, cfg.vocab);
    }
    Ok((osplit, hsplit))
}

pub struct Opts {
    /// Context cells (positions) of the K/V buffers.
    pub ctx: usize,
    /// Layers to run (the first `nl` of the model; the head follows the last one).
    pub nl: usize,
    pub force: Force,
    /// Bytes to leave free on every card.
    pub reserve: u64,
    /// Least free memory a NUMA node must keep (MiB).
    pub min_free_mib: u64,
    /// Full-indexer layers whose top-k lists are copied to the host every step.
    pub topk_layers: Vec<usize>,
    /// The first layer of every card but the first (full-indexer layers); None = chosen by the plan.
    pub cuts: Option<Vec<usize>>,
    /// Most rows of a prompt pass ([`Engine::prefill`]); 0 = no prompt path.
    pub pf_rows: usize,
    /// Peer copies between cards that support them (false: pinned host staging everywhere).
    pub p2p: bool,
    /// Sequence slots (lanes): the `ctx` K/V cells are split into this many equal slots, one sequence each
    /// ([`Engine::select_lane`], crate::pipe). 1 = one sequence with the whole context.
    pub lanes: usize,
    /// Load the MTP (nextn) layer for drafting (crate::mtp): its non-expert weights on the last card, its routed experts in RAM.
    pub mtp: bool,
}

/// GLM_TQ_MERGE counters (glm-tf tqmergestat): same-layer group pairs seen in chains, and pairs merged (both groups' picks in).
pub static MERGE_PAIRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MERGE_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// GLM_TQ_CHAIN: the engine's side of an fe-tq chain (the calls of one pass's CPU lane).
struct LaneSrc<'a> {
    e: &'a mut Engine,
    calls: &'a [(Gp, usize, usize)],
    next: usize,
    /// Per call in the pool, oldest first: the (row group, layer) done flags its completion raises.
    out: std::collections::VecDeque<Vec<(Gp, usize)>>,
    /// GLM_TQ_MERGE: the second call of a merged layer pair (its B-only picks), handed over on the next poll.
    pend: Option<(ChainCall, Vec<(Gp, usize)>)>,
    err: Option<anyhow::Error>,
    /// When the wait for the current call's picks began (watchdog, GLM_WAIT_S).
    since: Option<Instant>,
}

impl fe_tq::exec::ChainSrc for LaneSrc<'_> {
    fn poll(&mut self) -> ChainPoll {
        if self.err.is_some() {
            return ChainPoll::End;
        }
        if let Some((c, f)) = self.pend.take() {
            self.out.push_back(f);
            return ChainPoll::Ready(c);
        }
        loop {
            if self.next >= self.calls.len() {
                return ChainPoll::End;
            }
            let (gp, l, rows) = self.calls[self.next];
            // GLM_TQ_MERGE: this call and the next are the same layer for the next row group (its rows right after these
            // in the mailbox) and both groups' picks are in: one read of every expert the two groups share
            if self.e.tq_merge && self.next + 1 < self.calls.len() {
                let (gq, l2, r2) = self.calls[self.next + 1];
                if l2 == l && gq.a == gp.a + rows && rows + r2 <= RMAX && gq.g != gp.g {
                    MERGE_PAIRS.fetch_add(1, Ordering::Relaxed);
                    if self.e.ready_up(gp, l) && self.e.ready_up(gq, l) {
                        match self.e.lane_take_pair(gp, gq, l, rows, r2) {
                            Err(x) => {
                                self.err = Some(x);
                                return ChainPoll::End;
                            }
                            Ok((c1, c2)) => {
                                MERGE_DONE.fetch_add(1, Ordering::Relaxed);
                                self.since = None;
                                self.next += 2;
                                match (c1, c2) {
                                    (Some(a), Some(b)) => {
                                        self.out.push_back(vec![(gp, l)]);
                                        self.pend = Some((b, vec![(gq, l)]));
                                        return ChainPoll::Ready(a);
                                    }
                                    (Some(a), None) => {
                                        self.out.push_back(vec![(gp, l), (gq, l)]);
                                        return ChainPoll::Ready(a);
                                    }
                                    (None, Some(b)) => {
                                        if let Err(x) = self.e.lane_done(gp, l) {
                                            self.err = Some(x);
                                            return ChainPoll::End;
                                        }
                                        self.out.push_back(vec![(gq, l)]);
                                        return ChainPoll::Ready(b);
                                    }
                                    (None, None) => {
                                        for (g, ll) in [(gp, l), (gq, l)] {
                                            if let Err(x) = self.e.lane_done(g, ll) {
                                                self.err = Some(x);
                                                return ChainPoll::End;
                                            }
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            match self.e.lane_take(gp, l, rows) {
                Err(x) => {
                    self.err = Some(x);
                    return ChainPoll::End;
                }
                Ok(None) => {
                    let t = *self.since.get_or_insert_with(Instant::now);
                    if t.elapsed().as_secs_f64() > Engine::wait_s() {
                        self.err = Some(anyhow::anyhow!("layer {l} (flag set {}, mailbox row {}): the card did not hand over its picks within {:.0} s (chain): {}",
                            gp.g, gp.a, Engine::wait_s(), self.e.flag_state()));
                        return ChainPoll::End;
                    }
                    return ChainPoll::NotYet;
                }
                Ok(Some(c)) => {
                    self.since = None;
                    self.next += 1;
                    match c {
                        Some(call) => {
                            self.out.push_back(vec![(gp, l)]);
                            return ChainPoll::Ready(call);
                        }
                        None => {
                            if let Err(x) = self.e.lane_done(gp, l) {
                                self.err = Some(x);
                                return ChainPoll::End;
                            }
                        }
                    }
                }
            }
        }
    }

    fn done(&mut self, _i: usize, bytes: u64, experts: usize) {
        self.e.stats.ram_bytes += bytes;
        self.e.stats.ram_experts += experts as u64;
        if let Some(fl) = self.out.pop_front() {
            for (gp, l) in fl {
                if let Err(x) = self.e.lane_done(gp, l) {
                    if self.err.is_none() {
                        self.err = Some(x);
                    }
                }
            }
        }
    }
}

/// Host addresses the stream writes to and reads from.
#[derive(Clone, Copy)]
pub(crate) struct Hp {
    pub(crate) flags: DevPtr,
    /// Start of `Engine::flags` (the device copy of a flag is at the same offset in [`DFl::f`]).
    pub(crate) fbase: DevPtr,
    mb_ids: *mut i32,
    mb_w: *mut f32,
    mb_m: *mut f32,
    mb_xa: *mut u8,
    mb_y: DevPtr,
    pub(crate) px: *mut u16,
    pub(crate) logits: *mut f32,
    hid_all: *mut u16,
    lists: *mut i32,
    pub(crate) nlmax: usize,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub steps: u64,
    pub rows: u64,
    /// Seconds in steps, in the CPU experts, and waiting for a layer's ready flag.
    pub t_step: f64,
    pub t_cpu: f64,
    pub t_wait: f64,
    pub ram_picks: u64,
    pub card_picks: u64,
    pub ram_experts: u64,
    /// GLM_CHECK_TOPK: top-k lists compared with a host sort of the card's scores, and how many differed.
    pub topk_checked: u64,
    pub topk_bad: u64,
    /// Seconds inside the CPU lane: building the pick list and the int8 x, then fe-tq's own marks of the job (x codes set; the last
    /// thread's start, its gate / up done, h quantised on every node, down done; the whole call), then the copy of the result rows to
    /// the mailbox. And the bytes of the picked RAM experts.
    pub tq: [f64; 8],
    pub ram_bytes: u64,
}

pub struct Engine {
    pub cfg: Cfg,
    pub nl: usize,
    /// K/V cells (positions) of one lane: the context of a sequence.
    pub ctx: usize,
    /// Lanes (sequence slots) and the one the single-sequence calls (step, decode, feed, prefill) work on.
    pub lanes: usize,
    pub lane: usize,
    /// K/V cells of every layer (all lanes).
    pub cells: usize,
    /// Key of the pipelined step graphs on the cards (crate::pipe).
    /// Up to GLM_PIPE_GRAPHS (default 16) shapes, oldest first (drafted passes change the row count from pass to pass).
    pub(crate) pkey: Vec<Vec<u64>>,
    pub(crate) cards: Vec<Card>,
    pub(crate) exec: Option<Exec>,
    /// CPU lane through Exec::run_rec (mailbox records in, rows straight into the mailbox). Off in the integration branch until
    /// the window's gates: GLM_TQ_REC=1 / ctl tqrec=1 / glm-tf tqrec1 turn it on; off = the conversion and copy on the engine thread.
    pub tq_rec: bool,
    tq_dest: Vec<u32>,
    /// GLM_TQ_CHAIN=1 (glm53-tail; glm-tf tqchain0|1, ctl tqchain=): with tq_rec, the CPU lane of a pipelined pass as one
    /// fe-tq chain ([`Engine::cpu_lane_chain`]). Same bits.
    pub tq_chain: bool,
    /// GLM_TQ_MERGE=1 (glm53-tail; glm-tf tqmerge0|1, ctl tqmerge=): in the chain, the same layer of two row groups whose picks
    /// are both in goes as call 1 (group A's experts, the shared ones with both groups' rows) + call 2 (group B only): each
    /// shared expert read once a pass instead of once a group. Same bits.
    pub tq_merge: bool,
    /// `ram_ix[layer][expert]` = index in the RAM store, -1 = on a card.
    pub(crate) ram_ix: Vec<Vec<i32>>,
    pub(crate) flags: HostBuffer<u32>,
    pub(crate) mb_ids: HostBuffer<i32>,
    pub(crate) mb_w: HostBuffer<f32>,
    pub(crate) mb_m: HostBuffer<f32>,
    pub(crate) mb_xa: HostBuffer<u8>,
    pub(crate) mb_y: HostBuffer<f32>,
    pub(crate) tp: Tp,
    /// One-row steps: the CPU pool writes its result rows straight into the mailbox, packed in pick order (GLM_MB_DIRECT=0: via a copy).
    pub mb_direct: bool,
    /// The card clears a layer's done flag itself after its sum (GLM_DONE_RESET=1); else the host clears all flags before a step.
    pub(crate) done_reset: bool,
    /// One-row graph steps: every card's graph is launched at the start of the step and waits for the card before it
    /// (GLM_CHAIN=0: a card's graph is launched when the card before it has finished).
    pub chain: bool,
    /// Picks and activation record reach the mailbox by a copy kernel writing mapped host memory instead of two stream copies (GLM_MB_KCP=1).
    pub mb_kcp: bool,
    /// Pipelined steps with two groups: a group's shared expert and card experts on a side stream (GLM_PIPE_SIDE=0: on the main stream).
    pub pipe_side: bool,
    pub(crate) px: HostBuffer<u16>,
    pub(crate) pos_h: HostBuffer<i32>,
    pub(crate) cs_h: HostBuffer<f32>,
    /// Hidden state after every layer of the last step: [layer][RMAX][hid] bf16.
    pub hid_all: HostBuffer<u16>,
    /// Router picks (ascending expert number) and weights of the last step: [layer][RMAX][8].
    pub route_ids: Vec<i32>,
    pub route_w: Vec<f32>,
    /// 8th minus 9th router choice of the last step: [layer][RMAX].
    pub route_m: Vec<f32>,
    /// Layers of `lists`, and the top-k lists of the last step: [slot][RMAX][2048] (rows past position 2,047 only).
    pub topk_layers: Vec<usize>,
    pub lists: HostBuffer<i32>,
    /// Logits of the last step: [RMAX][vocab] f32.
    pub logits: HostBuffer<f32>,
    pub(crate) inv_freq: Vec<f32>,
    pub(crate) globals: StFile,
    pub(crate) emb: HashMap<u32, Box<[u16]>>,
    /// The whole embedding table in RAM (GLM_EMB_RAM=1): no file read for a token met for the first time.
    pub(crate) emb_tab: Option<Vec<u16>>,
    pub(crate) xq: Vec<i8>,
    pub(crate) dx: Vec<f32>,
    pub(crate) yout: Vec<f32>,
    pub stats: Stats,
    pub model: PathBuf,
    pub(crate) check_topk: bool,
    /// `p2p[a][b]`: copies from card a to card b go card to card (peer access on, pattern test passed).
    pub p2p: Vec<Vec<bool>>,
    /// Pinned staging for the links without peer copies, the prompt's embeddings and the prompt path's dumps.
    pub(crate) stage: HostBuffer<u8>,
    /// Host side of the prompt path.
    pub(crate) pf: Option<crate::pf::Pf>,
    /// Per lane: one past the highest latent row below 2,048 that may hold something: the rows from here to 2,047 are
    /// zero on every layer (a decode graph reads a tile of keys past the row's own position, crate::dec).
    pub(crate) dirty: Vec<usize>,
    /// The row of `logits` with the last fed or decoded token's logits.
    pub(crate) logit_row: usize,
    /// One-row decode steps run as one CUDA graph a card (GLM_GRAPH=0: eager launches).
    pub graphs: bool,
    /// A prompt addition of fewer rows than this goes through decode steps, a longer one through the prompt path (when
    /// `pf_cpu_rows` is 0; otherwise `pf_cpu_min` takes its place).
    pub hybrid_rows: usize,
    /// Router picks of the served traffic (GLM_PICKS=FILE, crate::picks), saved every GLM_PICKS_EVERY seconds (300).
    pub picks: Option<crate::picks::Picks>,
    /// The first MoE layer (rows are counted there once a step).
    pub(crate) first_moe: usize,
    /// A (crate::cpupf): prompt passes of at most this many rows upload no experts, the RAM experts run on the CPU (0: off).
    pub pf_cpu_rows: usize,
    /// With A on: additions of fewer rows go through decode steps, longer ones through the prompt path.
    pub pf_cpu_min: usize,
    /// B: in upload passes, a RAM expert expecting fewer rows than this stays on the CPU (0: off).
    pub pf_cpu_m: usize,
    /// Most rows of one prompt pass inside an addition (0: the prompt path's maximum).
    pub pf_pass: usize,
    pub dstats: crate::dec::DecStats,
    /// Sums over the pipelined steps (crate::pipe) since the last reset.
    pub pstats: crate::pipe::PipeStats,
    /// Set for the time of a request: a prompt pass stops between layers, a run of decode steps between steps, when it turns true.
    pub cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Host side of the MTP layer (crate::mtp).
    pub mtp: Option<crate::mtp::Mtp>,
    /// What the engine is doing for its caller (a glm-tf item, a request id): named in the watchdog errors.
    pub note: String,
    /// MTP draft-chain rows run on the cards' second streams with their own flag set and mailbox rows (beside a pass whose first
    /// group started early, crate::pipe `step_rows_prefix`).
    pub mtp_alt: bool,
    /// The started part of a pass (group A through card 0's first layers), waiting for the rest of its rows.
    pub(crate) pfx: Option<crate::pipe::Pfx>,
    /// GLM_PRELAUNCH: a pass whose graphs went up before its tokens were known ([`Engine::step_rows_prelaunch`]).
    pub(crate) pre: Option<crate::pipe::Pre>,
    /// GLM_FILL_DEPTH: group A's layers of the rest of a started pass that the CPU lane served during the drafting.
    pub(crate) pfx_served: Vec<usize>,
    /// GLM_FILL_B2: the second-stream graphs of the rest of a started pass, by pass key (one a card; cards without such items
    /// hold None), least recently used first.
    pub(crate) pg2: Vec<(Vec<u64>, Vec<Option<Graph>>)>,
}

/// Pins the calling thread to one CPU.
pub fn pin_thread(cpu: usize) {
    fe_tq::pool::pin(cpu);
}

/// GLM_FLAG_PAD=1: every hand-shake flag on its own 64-byte line (16 words apart), so no two flags, and no card's and
/// host's flag, share a line. Read once when an engine is made (the buffers are sized by it). Placement only: same bits.
pub static FPAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// Word index of flag i with the padding in force.
#[inline]
pub(crate) fn fi(i: usize) -> usize {
    i * FPAD.load(Ordering::Relaxed)
}

/// GLM_FLAG_FLUSH=1 (glm-tf flagflush0|1, ctl flagflush=): the host's writes of hand-shake flags that the cards poll
/// are flushed from the CPU caches right away (clflushopt), so a card's poll reads the line from memory instead of
/// probing the writer's core cache on every poll. Placement of a value only: same bits.
pub static FLAG_FLUSH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Flushes the cache lines of `n` bytes at `p` when [`FLAG_FLUSH`] is on.
#[inline]
pub(crate) fn flush_flags(p: *const u8, n: usize) {
    if !FLAG_FLUSH.load(Ordering::Relaxed) {
        return;
    }
    let mut o = (p as usize) & !63;
    let end = p as usize + n;
    while o < end {
        unsafe { std::arch::asm!("clflushopt [{p}]", p = in(reg) o, options(nostack, preserves_flags)) };
        o += 64;
    }
    unsafe { std::arch::asm!("sfence", options(nostack, preserves_flags)) };
}

/// Restricts the calling thread to a set of CPUs (threads it starts afterwards inherit the set).
pub fn pin_thread_set(cpus: &[usize]) {
    unsafe {
        let mut cs: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut cs);
        }
        libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &cs);
    }
}

/// The engine thread's start-up placement. Before: the thread was pinned to GLM_ENGINE_CPU before the model loaded, so
/// every thread it started (the CUDA driver's event handlers and internal threads) inherited that single CPU and ran
/// on the engine thread's hardware thread. Now (GLM_HOST_CPUS=1: the SMT siblings of the pool's cores except
/// the engine CPU, i.e. CPUs N/2..N-1 without GLM_ENGINE_CPU; `0` = the old placement) the load runs with that set,
/// and [`engine_cpu_after_load`] pins the engine thread itself afterwards. Placement only: same bits.
pub fn engine_cpu_before_load() -> Option<usize> {
    let cpu = std::env::var("GLM_ENGINE_CPU").ok().and_then(|v| v.parse::<usize>().ok())?;
    // integration branch: off unless GLM_HOST_CPUS is set (1 = the default set below, or a CPU list), until the window's A / B
    match std::env::var("GLM_HOST_CPUS").as_deref() {
        Err(_) | Ok("0") => pin_thread(cpu),
        Ok("1") => {
            let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(64);
            let v: Vec<usize> = (n / 2..n).filter(|&c| c != cpu).collect();
            if v.is_empty() { pin_thread(cpu) } else { pin_thread_set(&v) }
        }
        Ok(list) => {
            let v: Vec<usize> = list.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&c| c != cpu).collect();
            if v.is_empty() { pin_thread(cpu) } else { pin_thread_set(&v) }
        }
    }
    Some(cpu)
}

/// Re-places the CUDA driver's threads of this process (comm `cuda*`) at run time: `spread` = the GLM_HOST_CPUS set
/// (see [`engine_cpu_before_load`]), else the engine CPU alone (the placement before). For A / B in one load (glm-tf
/// hostcpus0|1, ctl hostcpus=). Returns how many threads were moved.
pub fn place_cuda_threads(spread: bool) -> usize {
    let Some(cpu) = std::env::var("GLM_ENGINE_CPU").ok().and_then(|v| v.parse::<usize>().ok()) else { return 0 };
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(64);
    let set: Vec<usize> = if spread {
        match std::env::var("GLM_HOST_CPUS").as_deref() {
            Ok(list) if list != "0" && list != "1" => list.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&c| c != cpu).collect(),
            _ => (n / 2..n).filter(|&c| c != cpu).collect(),
        }
    } else {
        vec![cpu]
    };
    let mut moved = 0;
    if let Ok(rd) = std::fs::read_dir("/proc/self/task") {
        for t in rd.flatten() {
            let comm = std::fs::read_to_string(t.path().join("comm")).unwrap_or_default();
            if !comm.starts_with("cuda") {
                continue;
            }
            let Ok(tid) = t.file_name().to_string_lossy().parse::<i32>() else { continue };
            unsafe {
                let mut cs: libc::cpu_set_t = std::mem::zeroed();
                for &c in &set {
                    libc::CPU_SET(c, &mut cs);
                }
                if libc::sched_setaffinity(tid, size_of::<libc::cpu_set_t>(), &cs) == 0 {
                    moved += 1;
                }
            }
        }
    }
    moved
}

/// See [`engine_cpu_before_load`].
pub fn engine_cpu_after_load(cpu: Option<usize>) {
    if let Some(c) = cpu {
        pin_thread(c);
    }
}

/// CUDA devices visible to the process.
pub fn device_count() -> Result<i32> {
    let mut n = 0;
    let r = unsafe {
        fe_cuda::ffi::cuInit(0);
        fe_cuda::ffi::cuDeviceGetCount(&mut n)
    };
    if r != 0 {
        bail!("cuDeviceGetCount failed ({r:?})");
    }
    Ok(n)
}

pub(crate) fn bf16_round(f: f32) -> f32 {
    let b = f.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}
fn bf16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn g256(n: usize) -> u32 {
    n.div_ceil(256) as u32
}
fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

impl Engine {
    /// `cards`: CUDA ordinals (under CUDA_VISIBLE_DEVICES) in chain order.
    pub fn new(model: &Path, cards: &[i32], o: &Opts) -> Result<Engine> {
        FLAG_FLUSH.store(std::env::var("GLM_FLAG_FLUSH").as_deref() == Ok("1"), Ordering::Relaxed);
        FPAD.store(if std::env::var("GLM_FLAG_PAD").as_deref() == Ok("1") { 16 } else { 1 }, Ordering::Relaxed);
        let cfg = Cfg::load(model)?;
        let nl = o.nl.min(cfg.nl).max(1);
        let man: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("manifest.json"))?)?;
        if man["format"].as_str() != Some("glm53-t-v1") {
            bail!("{model:?}: manifest.json is not format glm53-t-v1");
        }
        let base: Vec<u64> = (0..nl).map(|l| man["layers"][l]["base_bytes"].as_u64().unwrap_or(0)).collect();
        let mut entries: Vec<Vec<Entry>> = Vec::new();
        for l in 0..nl {
            entries.push(if cfg.dense[l] { Vec::new() } else {
                let e = fe_tq::model::read_layer(&model.join(format!("experts/L{l:02}.json")))?;
                if e.len() != cfg.n_exp {
                    bail!("experts/L{l:02}.json: {} experts", e.len());
                }
                e
            });
        }
        // GLM_PLACE_HEAT=FILE: the cards' experts chosen by the picks of real traffic (crate::picks): every expert of a layer
        // with enough rows is a candidate and the coldest leave first (plan.rs) until a card's budget holds; GLM_PLACE_BLEND=w
        // mixes w of it with 1 - w of the model index's heat (default 1), GLM_PLACE_MIN rows a layer at least (default 500,000: 25K-row samples placed worse than the index heat, place/picks_eval.py).
        if let Ok(hp) = std::env::var("GLM_PLACE_HEAT") {
            let f = crate::picks::read(Path::new(&hp))?;
            if f.n_exp != cfg.n_exp {
                bail!("{hp}: counts of {} experts a layer, the model has {}", f.n_exp, cfg.n_exp);
            }
            let min = std::env::var("GLM_PLACE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(500_000u64);
            let w = std::env::var("GLM_PLACE_BLEND").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0).clamp(0.0, 1.0);
            let h = crate::picks::heat(&f, nl, min);
            let mut used = 0;
            for l in 0..nl {
                if let (Some(hl), false) = (&h[l], entries[l].is_empty()) {
                    for (e, x) in entries[l].iter_mut().enumerate() {
                        x.picks = w * hl[e] + (1.0 - w) * x.picks;
                        x.ram = false;
                    }
                    used += 1;
                }
            }
            eprintln!("glm: placement from {hp}: {used} layers with at least {min} rows (decode rows {}, prompt rows {}), blend {w}", f.decode_rows, f.prompt_rows);
        }
        let ctxs: Vec<Arc<Context>> = cards.iter().map(|&c| Context::new(c)).collect::<fe_cuda::Result<_>>()?;
        let mut budget = Vec::new();
        // GLM_RESERVE_MIB_CARD=a,b,c,d: the margin left free a card (MiB, in card order) instead of the one --reserve-mib / GLM_RESERVE_MIB
        // for all: e.g. room for larger prompt-path slot sets on the x16 cards (GLM_PF_DEAL=1,2,2,1 at 128K), paid with card experts
        // that go to RAM at load (placement only: same bits)
        let res_card: Vec<u64> = std::env::var("GLM_RESERVE_MIB_CARD").ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse::<u64>().ok()).map(|m| m << 20).collect()).unwrap_or_default();
        for (ci, c) in ctxs.iter().enumerate() {
            c.bind()?;
            let (free, total) = fe_cuda::mem_info()?;
            let reserve = res_card.get(ci).copied().unwrap_or(o.reserve);
            eprintln!("glm: card {} ({}): {:.2} of {:.2} GiB free, {:.2} GiB kept free", c.ordinal(), c.name(), gib(free as u64), gib(total as u64), gib(reserve));
            budget.push((free as u64).saturating_sub(reserve));
        }
        let head = (cfg.vocab * cfg.hid * 2) as u64;
        let fixed = (384u64 << 20) + (RMAX * o.ctx * 4) as u64 + (RMAX * cfg.vocab * 4) as u64;
        let p2p = p2p_setup(&ctxs, o.p2p)?;
        // the card ranges first (given cuts, or the plan's choice), then the row split of o_proj and the head over
        // them, then the plan again with every card's share of those weights
        let pre: Vec<Range<usize>> = match &o.cuts {
            Some(c) => {
                let mut v = Vec::new();
                let mut a = 0;
                for &x in c {
                    v.push(a..x.min(nl));
                    a = x.min(nl);
                }
                v.push(a..nl);
                v
            }
            None => plan::plan(&cfg, nl, &base, &entries, &budget, fixed, head, o.ctx, o.force, None, &[]).ranges,
        };
        let ka = cfg.heads * cfg.vdim;
        let o_bytes = (cfg.hid * ka + cfg.hid / 128 * (ka / 128) * 4) as u64;
        let (osplit, hsplit) = tp_split(&cfg, &pre, &p2p, std::env::var("GLM_TP").map_or(true, |v| v != "0"))?;
        let mut extra = vec![0u64; pre.len()];
        for sp in &osplit {
            for &(c, a, b) in sp {
                extra[c] += o_bytes * (b - a) as u64 / cfg.hid as u64;
            }
        }
        for (c, h) in hsplit.iter().enumerate() {
            extra[c] += ((h.1 - h.0) * cfg.hid * 2) as u64;
        }
        let mtp_on = o.mtp && cfg.mtp > 0;
        if mtp_on {
            let mb = man["layers"][cfg.nl]["base_bytes"].as_u64().unwrap_or(0);
            if let Some(x) = extra.last_mut() {
                *x += crate::mtp::card_bytes(&cfg, mb, o.ctx);
            }
        }
        let base2: Vec<u64> = base.iter().map(|b| b.saturating_sub(o_bytes)).collect();
        let cuts2: Option<Vec<usize>> = if o.cuts.is_some() || pre.len() == cards.len() { Some(pre.iter().skip(1).map(|r| r.start).collect()) } else { None };
        let pl = plan::plan(&cfg, nl, &base2, &entries, &budget, fixed, 0, o.ctx, o.force, cuts2.as_deref(), &extra);
        let mut pl = pl;
        if mtp_on {
            // the MTP experts are RAM experts
            pl.ram += fe_tq::model::read_layer(&model.join(format!("experts/L{:02}.json", cfg.nl)))?.iter().map(|e| e.bytes).sum::<u64>();
        }
        if pl.ranges != pre {
            bail!("the plan with the row split chose other card ranges ({:?}) than without it ({pre:?}): give --cuts", pl.ranges);
        }
        {
            let l0: Vec<String> = pre.iter().map(|r| format!("{:?}", osplit[r.start])).collect();
            eprintln!("glm: row split: o_proj rows (card, first, end) of each card's first layer: {}; head rows a card: {:?}", l0.join(" "), hsplit);
        }
        // the head split of q_b / W_k^T: a layer whose o_proj helpers are all peers of its card (GLM_QS=0 at load: none)
        let mut qkeep: Vec<bool> = vec![false; nl];
        let qsplit: Vec<Vec<(usize, usize, usize)>> = (0..nl).map(|l| {
            let sp = &osplit[l];
            let ci = pre.iter().position(|r| r.contains(&l)).unwrap();
            let peers = sp.iter().all(|x| x.0 == ci || (p2p[ci][x.0] && p2p[x.0][ci]));
            // off unless GLM_QS=1 at load (the slices take VRAM on the helpers; not yet run with the pipe and MTP paths)
            if !std::env::var("GLM_QS").is_ok_and(|v| v == "1") || sp.len() < 2 || (!peers && std::env::var("GLM_QS_STAGED").is_ok_and(|v| v == "0")) {
                return Vec::new();
            }
            // a layer's card without peer links (the 5060 Ti) is slower a byte and pays the host staging
            let lead = if peers { std::env::var("GLM_QS_LEAD").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.3) }
                else { std::env::var("GLM_QS_LEAD0").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.7) };
            let w: Vec<f64> = sp.iter().map(|x| if x.0 == ci { lead } else { 1.0 }).collect();
            let tot: f64 = w.iter().sum();
            let mut v = Vec::new();
            let mut a = 0usize;
            for (i, x) in sp.iter().enumerate() {
                let b = if i + 1 == sp.len() { cfg.heads } else { a + ((cfg.heads as f64) * w[i] / tot).round() as usize };
                v.push((x.0, a, b));
                a = b;
            }
            v
        }).collect();
        if let Some(l) = (0..nl).find(|&l| !qsplit[l].is_empty()) {
            eprintln!("glm: q split (card, first head, end) of layer {l}: {:?}; layers with it: {}", qsplit[l], qsplit.iter().filter(|q| !q.is_empty()).count());
        }
        for (c, r) in pl.ranges.iter().enumerate() {
            eprintln!("glm: card {} takes layers {}-{}: {:.2} GiB of {:.2} (experts {:.2} GiB)", cards[c], r.start, r.end - 1,
                gib(pl.need[c]), gib(budget[c]), gib(pl.card_experts[c]));
            if pl.need[c] > budget[c] {
                bail!("card {} cannot hold its layers' non-expert weights and K/V ({:.2} GiB of {:.2})", cards[c], gib(pl.need[c]),
                    gib(budget[c]));
            }
        }
        // RAM experts in file order
        let mut ram_list: Vec<(usize, Entry)> = Vec::new();
        let mut ram_ix: Vec<Vec<i32>> = Vec::new();
        for l in 0..nl {
            let mut ix = vec![-1i32; entries[l].len()];
            for (i, e) in entries[l].iter().enumerate() {
                if !pl.on_card[l][i] {
                    ix[i] = ram_list.len() as i32;
                    ram_list.push((l, e.clone()));
                }
            }
            ram_ix.push(ix);
        }
        // ram_ix has an entry for every layer of the model and the MTP layer (index cfg.nl); the MTP experts go last
        while ram_ix.len() < cfg.nl {
            ram_ix.push(Vec::new());
        }
        let mtp_entries: Vec<Entry> = if mtp_on {
            let e = fe_tq::model::read_layer(&model.join(format!("experts/L{:02}.json", cfg.nl)))?;
            if e.len() != cfg.n_exp {
                bail!("experts/L{:02}.json: {} experts", cfg.nl, e.len());
            }
            e
        } else {
            Vec::new()
        };
        ram_ix.push((0..mtp_entries.len()).map(|i| (ram_list.len() + i) as i32).collect());
        for e in &mtp_entries {
            ram_list.push((cfg.nl, e.clone()));
        }
        let free = load::node_free_mib();
        let per_node = (pl.ram >> 20) / free.len().max(1) as u64;
        eprintln!("glm: RAM experts {} = {:.2} GiB ({:.2} GiB moved from the card pool), {} MiB a node; free per node {:?} MiB",
            ram_list.len(), gib(pl.ram), gib(pl.demoted), per_node, free);
        if let Some(f) = free.iter().min() {
            if *f < per_node + o.min_free_mib {
                eprintln!("glm: the least free NUMA node has {f} MiB for {per_node} MiB of experts + {} MiB to keep: part of its \
                    experts will land on other nodes", o.min_free_mib);
            }
            let all: u64 = free.iter().sum();
            if all < (pl.ram >> 20) + o.min_free_mib * free.len() as u64 {
                bail!("not enough free memory for the RAM experts: {} MiB needed + {} MiB a node to keep, {all} MiB free", pl.ram >> 20,
                    o.min_free_mib);
            }
        }
        if std::env::var("GLM_PLAN_ONLY").is_ok() {
            bail!("GLM_PLAN_ONLY: stopping after the plan");
        }
        let t0 = Instant::now();
        let mut cs = Vec::new();
        let mut osl: Vec<Vec<Option<Fp8>>> = (0..pre.len()).map(|_| (0..nl).map(|_| None).collect()).collect();
        let globals = StFile::open(&model.join("base/globals.safetensors"))?;
        for (c, r) in pl.ranges.iter().enumerate() {
            ctxs[c].bind()?;
            let last = c == pl.ranges.len() - 1;
            let k = Kern::new()?;
            let mut glmt = Glmt::new(cfg.moe_inter as u32, cfg.hid as u32)?;
            // GLM_GLMT_LPR=a,b,c,d / GLM_GLMT_LPR_DOWN / GLM_GLMT_WARPS=gu,down: the card experts' launch geometry (lanes a weight row for
            // experts 1 / 2 / 3-4 / more tokens share, warps a block). The glmt kernels' bits depend on neither (integer P_s, the fma
            // chain in superblock order through shuffles); glm-tf glmttest checks and times them.
            glmt_geometry(&mut glmt, cfg.hid, cfg.moe_inter)?;
            if route3_mode() > 0 && (cfg.hid > 8192 || cfg.hid % 256 != 0 || cfg.n_exp != 256) {
                bail!("GLM_ROUTE3={}: glm_route3 needs dim <= 8,192 and a multiple of 256 and 256 experts (dim {}, {} experts)", route3_mode(), cfg.hid, cfg.n_exp);
            }
            let gws = glmt.ws(RMAX, RMAX * cfg.topk)?;
            let ff = if r.clone().any(|l| cfg.dense[l]) { cfg.inter } else { cfg.moe_inter };
            let w = Work::new(&cfg, RMAX, RMAX, o.ctx, ff, true, last)?;
            let mut layers = Vec::new();
            for l in r.clone() {
                let me = *osplit[l].iter().find(|x| x.0 == c).context("row split without the layer's card")?;
                let (lw, ow, os) = load::load_layer(&cfg, model, l, o.ctx, &entries[l], &pl.on_card[l], (me.1, me.2)).with_context(|| format!("layer {l}"))?;
                layers.push(lw);
                for &(j, a, b) in osplit[l].iter().filter(|x| x.0 != c) {
                    ctxs[j].bind()?;
                    osl[j][l] = Some(load::fp8_rows(&ow, &os, ka, a, b)?);
                }
                ctxs[c].bind()?;
            }
            let head = if last { Some(load::bf16(&globals, "model.norm.weight", cfg.hid)?) } else { None };
            let (free, _) = fe_cuda::mem_info()?;
            eprintln!("glm: card {} loaded ({:.0} s), {:.2} GiB left", cards[c], t0.elapsed().as_secs_f64(), gib(free as u64));
            let mut wg = Vec::new();
            let mut gwsg = Vec::new();
            for _ in 1..GMAX {
                wg.push(Work::new(&cfg, RMAX, RMAX, o.ctx, ff, true, last)?);
                gwsg.push(glmt.ws(RMAX, RMAX * cfg.topk)?);
            }
            let mtp = if last && mtp_on {
                let m = crate::mtp::MtpCard::load(&cfg, model, o.ctx, &mtp_entries, &glmt, o.pf_rows)?;
                let (free, _) = fe_cuda::mem_info()?;
                eprintln!("glm: card {} holds the MTP layer {} ({:.0} s), {:.2} GiB left", cards[c], cfg.nl, t0.elapsed().as_secs_f64(), gib(free as u64));
                Some(m)
            } else {
                None
            };
            cs.push(Card { ctx: ctxs[c].clone(), s: Stream::new()?, k, glmt, gws, w, range: r.clone(), layers, head, hsl: None, osl: Vec::new(), qsl: Vec::new(),
                hg: Vec::new(), hg_key: None, pf: None, dg: None, evs: Vec::new(), wg, gwsg, pg: Vec::new(), s2: Stream::new()?,
                evf: (0..GMAX).map(|_| Event::new_no_timing()).collect::<fe_cuda::Result<_>>()?,
                evj: (0..GMAX).map(|_| Event::new_no_timing()).collect::<fe_cuda::Result<_>>()?, mtp, s3: Stream::new()?,
                evk: (0..GMAX).map(|_| Event::new_no_timing()).collect::<fe_cuda::Result<_>>()?, df: None });
        }
        {
            let lm = globals.read("lm_head.weight", "BF16", cfg.vocab * cfg.hid)?;
            let ncr = cs.len();
            for (j, c) in cs.iter_mut().enumerate() {
                c.ctx.bind()?;
                c.osl = std::mem::take(&mut osl[j]);
                c.hg = (0..ncr).map(|_| None).collect();
                let (a, b) = hsplit[j];
                if b > a {
                    c.hsl = Some(load::up16(&lm[a * cfg.hid * 2..b * cfg.hid * 2])?);
                }
                let (free, _) = fe_cuda::mem_info()?;
                eprintln!("glm: card {} with its o_proj and head rows: {:.2} GiB left", cards[j], gib(free as u64));
            }
            // the q split's slices on the helpers (copied from the layer's card)
            for c in cs.iter_mut() {
                c.qsl = (0..nl).map(|_| None).collect();
            }
            qkeep = vec![false; nl];
            let (q_k, hd) = (cfg.q_lora, cfg.nope + cfg.rope);
            for l in 0..nl {
                if qsplit[l].is_empty() {
                    continue;
                }
                let ci = cs.iter().position(|c| c.range.contains(&l)).unwrap();
                let lw = &cs[ci].layers[l - cs[ci].range.start];
                cs[ci].ctx.bind()?;
                let mut qw = vec![0u8; lw.q_b.n * q_k];
                let mut qsc = vec![0f32; lw.q_b.n.div_ceil(128) * (q_k / 128)];
                let mut wkt = vec![0u16; cfg.heads * cfg.kv_lora * cfg.nope];
                fe_cuda::memcpy_dtoh(&mut qw, lw.q_b.w.ptr())?;
                fe_cuda::memcpy_dtoh(&mut qsc, lw.q_b.s.ptr())?;
                fe_cuda::memcpy_dtoh(&mut wkt, lw.wkt.ptr())?;
                for &(j, h0, h1) in qsplit[l].iter().filter(|x| x.0 != ci) {
                    cs[j].ctx.bind()?;
                    let (r0, r1) = (h0 * hd, h1 * hd);
                    let sb = q_k / 128;
                    let f = Fp8 { w: DeviceBuffer::from_slice(&qw[r0 * q_k..r1 * q_k])?, s: DeviceBuffer::from_slice(&qsc[r0 / 128 * sb..r1 / 128 * sb])?, n: r1 - r0, k: q_k };
                    let hw = cfg.kv_lora * cfg.nope;
                    let wk = DeviceBuffer::from_slice(&wkt[h0 * hw..h1 * hw])?;
                    cs[j].qsl[l] = Some((f, wk));
                }
                // every head's rows kept on one card only (GLM_QS_DEDUP, default on): the layer's card frees the helpers'
                // heads; its prompt path reads them from the helpers by peer access. Not for a layer's card without peer
                // links (its prompt path could not reach them).
                let peers = qsplit[l].iter().all(|x| x.0 == ci || (p2p[ci][x.0] && p2p[x.0][ci]));
                if peers && std::env::var("GLM_QS_DEDUP").map_or(true, |v| v != "0") {
                    let &(_, h0, h1) = qsplit[l].iter().find(|x| x.0 == ci).context("q split without the layer's card")?;
                    cs[ci].ctx.bind()?;
                    let (r0, r1) = (h0 * hd, h1 * hd);
                    let sb = q_k / 128;
                    let hw = cfg.kv_lora * cfg.nope;
                    let f = Fp8 { w: DeviceBuffer::from_slice(&qw[r0 * q_k..r1 * q_k])?, s: DeviceBuffer::from_slice(&qsc[r0 / 128 * sb..r1 / 128 * sb])?, n: r1 - r0, k: q_k };
                    let wk = DeviceBuffer::from_slice(&wkt[h0 * hw..h1 * hw])?;
                    let mut parts = Vec::new();
                    for &(j, a, b) in qsplit[l].iter() {
                        if j == ci {
                            parts.push(load::QPart { h0: a, h1: b, w: f.w.ptr(), s: f.s.ptr(), wkt: wk.ptr() });
                        } else {
                            let (hf, hk) = cs[j].qsl[l].as_ref().context("a helper without its q split slices")?;
                            parts.push(load::QPart { h0: a, h1: b, w: hf.w.ptr(), s: hf.s.ptr(), wkt: hk.ptr() });
                        }
                    }
                    let st = cs[ci].range.start;
                    let lw = &mut cs[ci].layers[l - st];
                    lw.q_b = f;
                    lw.wkt = wk;
                    lw.qparts = parts;
                    qkeep[l] = true;
                }
            }
            for (j, c) in cs.iter().enumerate() {
                c.ctx.bind()?;
                let (free, _) = fe_cuda::mem_info()?;
                eprintln!("glm: card {} with its q split slices: {:.2} GiB left", cards[j], gib(free as u64));
            }
        }
        let tot: Vec<u64> = (0..free.len()).map(|n| {
            std::fs::read_to_string(format!("/sys/devices/system/node/node{n}/meminfo")).ok().and_then(|s| {
                s.lines().find(|l| l.contains("MemTotal:")).and_then(|l| l.split_whitespace().rev().nth(1)?.parse::<u64>().ok())
            }).unwrap_or(0) / 1024
        }).collect();
        eprintln!("glm: cards loaded; process {} MiB. RAM experts need {:.2} GiB a node (striped); node sizes {:?} MiB, free now {:?} MiB",
            load::rss_mib(), per_node as f64 / 1024.0, tot, load::node_free_mib());
        // the prompt path's card buffers first: a card that cannot hold them stops the start before the long read
        let pf_plan = if o.pf_rows > 0 {
            let rb: Vec<u64> = ram_list.iter().map(|x| x.1.bytes).collect();
            // router picks per token of every store index (model index heat; the MTP layer has none: 8 of the experts a token, even)
            let heat: Vec<f64> = ram_list.iter().map(|x| if x.0 == cfg.nl || x.1.picks <= 0.0 { cfg.topk as f64 / cfg.n_exp as f64 } else { x.1.picks }).collect();
            Some(crate::pf::alloc(&cfg, nl, o.ctx, &mut cs, &ram_ix, &rb, &heat, o.pf_rows, mtp_on)?)
        } else {
            None
        };
        // GLM_EMB_FIRST=1: the embedding table before the RAM store (the store takes nearly all memory, so what comes after it presses
        // on it). Off by default: in the two full loads with it (s3, s4) the driver registration of the store afterwards stalled for
        // 10+ minutes in page migration / compaction (s1, s2 with the table after the registration: 30 s).
        let first = std::env::var("GLM_EMB_FIRST").is_ok_and(|v| v == "1");
        let emb_tab = if first && std::env::var("GLM_EMB_RAM").is_ok_and(|v| v == "1") {
            let t0 = Instant::now();
            let b = globals.read("model.embed_tokens.weight", "BF16", cfg.vocab * cfg.hid)?;
            let t: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            eprintln!("glm: embedding table in RAM ({:.2} GiB, {:.0} s)", gib(b.len() as u64), t0.elapsed().as_secs_f64());
            Some(t)
        } else {
            None
        };
        let exec = if ram_list.is_empty() { None } else { Some(load::load_ram(model, &ram_list, o.min_free_mib)?) };
        let hid = cfg.hid;
        let inv_freq: Vec<f32> = (0..32).map(|i| 1.0f32 / (cfg.theta.powf(2.0 * i as f64 / 64.0) as f32)).collect();
        // GLM_FLAGS_NODE=n (opt-in): the hand-shake flag buffers (this one and the Tp one below) on NUMA node n, the
        // thread's memory policy bound to it while the driver allocates them; default: first touch (the engine thread's node)
        let fnode = std::env::var("GLM_FLAGS_NODE").ok().and_then(|v| v.parse::<usize>().ok());
        let bind = |on: bool| {
            if let Some(n) = fnode {
                let mask: [u64; 2] = [if n < 64 { 1u64 << n } else { 0 }, 0];
                unsafe {
                    if on {
                        libc::syscall(libc::SYS_set_mempolicy, 2, mask.as_ptr(), 128usize);
                    } else {
                        libc::syscall(libc::SYS_set_mempolicy, 0, std::ptr::null::<u64>(), 0usize);
                    }
                }
            }
        };
        bind(true);
        // flag sets: the GMAX row groups of a step, and one more for MTP draft rows that run beside a started pass (crate::pipe fill)
        let flags_r = HostBuffer::<u32>::alloc(fi((GMAX + 1) * 2 * (cfg.nl + 1)));
        bind(false);
        let mut flags = flags_r?;
        flags.as_mut_slice().fill(0);
        let topk_layers: Vec<usize> = o.topk_layers.iter().copied().filter(|&l| l < nl && cfg.full[l]).collect();
        let stage = HostBuffer::<u8>::alloc(RMAX * hid * 2)?;
        let ncr = cs.len();
        // the q split's flags (go + done a layer) after the base layout; the MTP layer (index nl) never takes the split
        let fs = 2 * cfg.nl * (1 + ncr) + 1 + ncr;
        // the MTP layer and the layers past a dev subset: o_proj on the last card alone, no q split
        let mut osplit = osplit;
        while osplit.len() <= cfg.nl {
            osplit.push(vec![(ncr - 1, 0, hid)]);
        }
        let mut qsplit = qsplit;
        while qsplit.len() <= cfg.nl {
            qsplit.push(Vec::new());
        }
        let mut tp = Tp { osplit, hsplit, qsplit, qkeep, qon: std::env::var("GLM_QS").is_ok_and(|v| v == "1"),
            qr_h: HostBuffer::alloc(RMAX * cfg.q_lora)?, qp_h: HostBuffer::alloc(RMAX * cfg.heads * LATW)?, cs_h: DevPtr(0), flags: { bind(true); let b = HostBuffer::alloc(fi((GMAX + 1) * fs)); bind(false); b? }, att: HostBuffer::alloc(RMAX * ka)?,
            ao: HostBuffer::alloc(RMAX * hid)?, hn: HostBuffer::alloc(2 * RMAX * hid)?, nl: cfg.nl, nc: ncr, fs,
            kflag: std::env::var("GLM_KFLAG").ok().and_then(|v| v.parse().ok()).unwrap_or(0), df: 0 };
        tp.reset();
        let lanes = o.lanes.max(1);
        if lanes > 1 && (o.ctx / lanes) % 256 != 0 {
            bail!("{} context cells over {lanes} lanes: a lane must get a multiple of 256 cells", o.ctx);
        }
        let mut e = Engine { dirty: vec![0; lanes], lanes, lane: 0, cells: o.ctx, pkey: Vec::new(), logit_row: 0, graphs: std::env::var("GLM_GRAPH").map_or(true, |v| v != "0"),
            hybrid_rows: std::env::var("GLM_HYBRID_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::dec::HYBRID_ROWS),
            pf_cpu_rows: crate::cpupf::env_or("GLM_PF_CPU_ROWS", crate::cpupf::CPU_ROWS), pf_cpu_min: crate::cpupf::env_or("GLM_PF_CPU_MIN", crate::cpupf::CPU_MIN),
            pf_cpu_m: crate::cpupf::env_or("GLM_PF_CPU_M", crate::cpupf::CPU_M), pf_pass: crate::cpupf::env_or("GLM_PF_PASS", 0),
            dstats: Default::default(), pstats: Default::default(), cancel: None, p2p, stage, pf: None, tp, mb_direct: std::env::var("GLM_MB_DIRECT").map_or(true, |v| v != "0"),
            done_reset: std::env::var("GLM_DONE_RESET").is_ok_and(|v| v == "1"), chain: std::env::var("GLM_CHAIN").map_or(true, |v| v != "0"),
            mb_kcp: std::env::var("GLM_MB_KCP").is_ok_and(|v| v == "1"), pipe_side: std::env::var("GLM_PIPE_SIDE").map_or(true, |v| v != "0"), nl, ctx: o.ctx / lanes, cards: cs, exec, tq_rec: std::env::var("GLM_TQ_REC").is_ok_and(|v| v == "1"), tq_dest: Vec::new(), tq_chain: std::env::var("GLM_TQ_CHAIN").is_ok_and(|v| v == "1"), tq_merge: std::env::var("GLM_TQ_MERGE").is_ok_and(|v| v == "1"), ram_ix, flags, mb_ids: HostBuffer::alloc(2 * RMAX * 8)?,
            mb_w: HostBuffer::alloc(2 * RMAX * 8)?, mb_m: HostBuffer::alloc(2 * RMAX)?, route_m: vec![0.0; nl * RMAX], mb_xa: HostBuffer::alloc(2 * RMAX * fe_glmt::act_ld(hid))?,
            mb_y: HostBuffer::alloc(2 * RMAX * 8 * hid)?, px: HostBuffer::alloc(2 * RMAX * hid)?, pos_h: HostBuffer::alloc(RMAX)?,
            cs_h: HostBuffer::alloc(RMAX * 64)?, hid_all: HostBuffer::alloc(nl * RMAX * hid)?, route_ids: vec![0; nl * RMAX * 8],
            route_w: vec![0.0; nl * RMAX * 8], lists: HostBuffer::alloc(topk_layers.len().max(1) * RMAX * TOPK)?, topk_layers,
            logits: HostBuffer::alloc(2 * RMAX * cfg.vocab)?, inv_freq, globals, emb: HashMap::new(), emb_tab, xq: vec![0; RMAX * hid],
            dx: vec![0.0; RMAX * hid / 256], yout: vec![0.0; RMAX * 8 * hid], stats: Stats::default(), model: model.to_path_buf(),
            check_topk: std::env::var("GLM_CHECK_TOPK").is_ok(), mtp: None, mtp_alt: false, pfx: None, pre: None, pfx_served: Vec::new(), pg2: Vec::new(), note: String::new(),
            picks: match std::env::var("GLM_PICKS") {
                Ok(p) => Some(crate::picks::Picks::open(Path::new(&p), cfg.nl + 1, cfg.n_exp,
                    std::time::Duration::from_secs(std::env::var("GLM_PICKS_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(300)))?),
                Err(_) => None,
            },
            first_moe: (0..cfg.nl).find(|&l| !cfg.dense[l]).unwrap_or(0), cfg };
        e.tp.cs_h = e.cs_h.dev();
        // GLM_DFLAGS=0|1|2 (glm53-tail): device copies of the flag buffers on every card (any value), mode in force = the value
        if let Some(m) = std::env::var("GLM_DFLAGS").ok().and_then(|v| v.parse::<u8>().ok()) {
            let (nf, nt) = (e.flags.len(), e.tp.flags.len());
            for c in e.cards.iter_mut() {
                c.ctx.bind()?;
                let (f, t, ss) = (DeviceBuffer::<u32>::alloc(nf)?, DeviceBuffer::<u32>::alloc(nt)?, Stream::new()?);
                ss.memset_d32(f.ptr(), 0, nf)?;
                ss.memset_d32(t.ptr(), 0, nt)?;
                ss.sync()?;
                c.df = Some(DFl { f, t, ss });
            }
            e.tp.df = m.min(2);
            eprintln!("glm: GLM_DFLAGS: flag copies in every card's memory; mode {} ({})", e.tp.df,
                ["cards poll the host flags", "done flags in card memory", "done + peer start flags in card memory"][e.tp.df as usize]);
        }
        if mtp_on {
            e.mtp = Some(crate::mtp::Mtp::new(&e.cfg)?);
        }
        if let Some(p) = pf_plan {
            crate::pf::finish(&mut e, p)?;
        }
        if !first && std::env::var("GLM_EMB_RAM").is_ok_and(|v| v == "1") {
            let t0 = Instant::now();
            let b = e.globals.read("model.embed_tokens.weight", "BF16", e.cfg.vocab * hid)?;
            e.emb_tab = Some(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
            eprintln!("glm: embedding table in RAM ({:.2} GiB, {:.0} s)", gib(b.len() as u64), t0.elapsed().as_secs_f64());
        }
        Ok(e)
    }

    /// Layer ranges of the cards.
    pub fn ranges(&self) -> Vec<Range<usize>> {
        self.cards.iter().map(|c| c.range.clone()).collect()
    }

    /// Reads the embedding rows of `toks` that are not cached yet (in file order).
    pub fn preload_embeddings(&mut self, toks: &[u32]) -> Result<()> {
        if self.emb_tab.is_some() {
            return match toks.iter().find(|&&t| t as usize >= self.cfg.vocab) {
                Some(t) => bail!("token {t} is outside the vocabulary"),
                None => Ok(()),
            };
        }
        let mut need: Vec<u32> = toks.iter().copied().filter(|t| !self.emb.contains_key(t)).collect();
        need.sort_unstable();
        need.dedup();
        let hid = self.cfg.hid;
        let mut raw = vec![0u8; hid * 2];
        for t in need {
            if t as usize >= self.cfg.vocab {
                bail!("token {t} is outside the vocabulary");
            }
            self.globals.read_at("model.embed_tokens.weight", t as u64 * (hid * 2) as u64, &mut raw)?;
            self.emb.insert(t, raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
        }
        Ok(())
    }

    /// One step: `toks` (1-8 tokens) at the positions `pos0 ..`. Afterwards `hid_all`, `route_ids`, `route_w`, `lists`
    /// and `logits` hold the step's rows.
    pub fn step(&mut self, toks: &[u32], pos0: usize) -> Result<()> {
        self.step_opt(toks, pos0, true, true, None)
    }

    /// The embedding row of a token ([`Engine::preload_embeddings`] was called for it).
    pub(crate) fn emb_row(&self, t: u32) -> &[u16] {
        match &self.emb_tab {
            Some(tab) => &tab[t as usize * self.cfg.hid..(t as usize + 1) * self.cfg.hid],
            None => &self.emb[&t],
        }
    }

    /// The embeddings, positions and cos / sin of a step's rows into the pinned host buffers.
    pub(crate) fn host_rows(&mut self, toks: &[u32], pos0: usize) -> Result<()> {
        self.preload_embeddings(toks)?;
        for (r, t) in toks.iter().enumerate() {
            self.host_row(r, *t, pos0 + r);
        }
        Ok(())
    }

    /// Row `r` of the pinned host buffers: the embedding of token `t` (preloaded), position `p`, its cos / sin.
    pub(crate) fn host_row(&mut self, r: usize, t: u32, p: usize) {
        let hid = self.cfg.hid;
        let row = self.emb_row(t).as_ptr();
        unsafe { std::ptr::copy_nonoverlapping(row, self.px.as_mut_ptr().add(r * hid), hid) };
        self.pos_h.as_mut_slice()[r] = p as i32;
        for i in 0..32 {
            let a = p as f32 * self.inv_freq[i];
            self.cs_h.as_mut_slice()[r * 64 + i] = bf16_round((a as f64).cos() as f32);
            self.cs_h.as_mut_slice()[r * 64 + 32 + i] = bf16_round((a as f64).sin() as f32);
        }
    }

    pub(crate) fn hp(&mut self) -> Hp {
        Hp { flags: self.flags.dev(), fbase: self.flags.dev(), mb_ids: self.mb_ids.as_mut_ptr(), mb_w: self.mb_w.as_mut_ptr(), mb_m: self.mb_m.as_mut_ptr(),
            mb_xa: self.mb_xa.as_mut_ptr(), mb_y: self.mb_y.dev(), hid_all: self.hid_all.as_mut_ptr(),
            lists: self.lists.as_mut_ptr(), nlmax: self.cfg.nl + 1, px: self.px.as_mut_ptr(), logits: self.logits.as_mut_ptr() }
    }

    /// The host addresses of row group `gp`: its own flags, its rows of the mailbox, the stage, the logits and the dumps.
    pub(crate) fn hp_g(&mut self, gp: Gp) -> Hp {
        let mut h = self.hp();
        let (a, hid, v) = (gp.a, self.cfg.hid, self.cfg.vocab);
        h.flags = h.flags.add::<u32>(fi(gp.g * 2 * (self.cfg.nl + 1)));
        h.mb_y = h.mb_y.add::<f32>(a * 8 * hid);
        unsafe {
            h.mb_ids = h.mb_ids.add(a * 8);
            h.mb_w = h.mb_w.add(a * 8);
            h.mb_m = h.mb_m.add(a);
            h.mb_xa = h.mb_xa.add(a * fe_glmt::act_ld(hid));
            h.px = h.px.add(a * hid);
            h.logits = h.logits.add(a * v);
            h.hid_all = h.hid_all.add(a * hid);
            h.lists = h.lists.add(a * TOPK);
        }
        h
    }

    /// The first K/V cell of the current lane.
    pub fn kv0(&self) -> usize {
        self.lane * self.ctx
    }

    /// Splits the K/V cells into `n` lanes anew (every sequence on the cards is given up; lane 0 is selected).
    pub fn set_lanes(&mut self, n: usize) -> Result<()> {
        let n = n.max(1);
        if n > 1 && (self.cells / n) % 256 != 0 {
            bail!("{} context cells over {n} lanes: a lane must get a multiple of 256 cells", self.cells);
        }
        self.lanes = n;
        self.ctx = self.cells / n;
        self.lane = 0;
        // nothing is known about the rows below 2,048 of the new slots: a graph step clears them first
        self.dirty = vec![TOPK.min(self.ctx); n];
        self.pkey.clear();
        self.pg2.clear();
        for c in self.cards.iter_mut() {
            c.pg.clear();
        }
        Ok(())
    }

    /// The lane (sequence slot) the single-sequence calls work on from now on.
    pub fn select_lane(&mut self, l: usize) -> Result<()> {
        if l >= self.lanes {
            bail!("lane {l}: the engine has {} lanes", self.lanes);
        }
        self.lane = l;
        Ok(())
    }

    /// A step with eager launches. `dump`: the row states after every layer, the router records and the top-k lists
    /// are copied to the host. `head`: final norm and logits of the rows. `prof`: event marks for [`crate::dec::Prof`].
    pub(crate) fn step_opt(&mut self, toks: &[u32], pos0: usize, dump: bool, head: bool, mut prof: Option<&mut crate::dec::Prof>) -> Result<()> {
        let rows = toks.len();
        if rows == 0 || rows > RMAX || pos0 + rows > self.ctx {
            bail!("step of {rows} rows at position {pos0} (at most {RMAX} rows, context {})", self.ctx);
        }
        let t_step = Instant::now();
        self.host_rows(toks, pos0)?;
        let hid = self.cfg.hid;
        let hp = self.hp();
        let maxpos = pos0 + rows - 1;
        let nc = self.cards.len();
        let kv = self.kv0();
        let ln = self.lane;
        self.dirty[ln] = self.dirty[ln].max((pos0 + rows).min(TOPK));
        self.logit_row = rows - 1;
        if prof.is_some() {
            for c in self.cards.iter_mut() {
                c.ctx.bind()?;
                while c.evs.len() < c.layers.len() * crate::dec::EV_L + 4 {
                    c.evs.push(Event::new()?);
                }
            }
        }
        let pr = prof.is_some();
        self.reset_flags();
        // every card's positions first: a helper's part of another card's layer (the q split's RoPE) reads its own copy
        for c in self.cards.iter() {
            c.ctx.bind()?;
            let w = &c.w;
            unsafe {
                c.s.memcpy_htod(w.pos.ptr(), &self.pos_h.as_slice()[..rows])?;
                c.s.memcpy_htod(w.cs.ptr(), &self.cs_h.as_slice()[..rows * 64])?;
            }
        }
        for ci in 0..nc {
            // the other cards' rows of this card's o_proj (and of the head): on their streams, behind the flags
            let lasth = head && ci + 1 == nc;
            for j in 0..nc {
                if j != ci && (self.tp.helps(&self.cards[ci].range, j) || (lasth && self.tp.head_rows(j) > 0)) {
                    self.cards[j].ctx.bind()?;
                    unsafe { enq_help_seg(&self.cfg, &self.cards, &self.tp, &self.p2p, ci, j, rows, Wsel::G(0), lasth, hp.logits, false)? };
                }
            }
            // the row states come from the host (embeddings, or a link without peer copies) or straight from the card before
            let prev = if ci > 0 && self.p2p[ci - 1][ci] { Some((self.cards[ci - 1].ctx.clone(), self.cards[ci - 1].w.x.ptr())) } else { None };
            let stage_out = ci + 1 < nc && !self.p2p[ci][ci + 1];
            let range = {
                let card = &self.cards[ci];
                card.ctx.bind()?;
                let (s, w) = (&card.s, &card.w);
                let nl_c = card.layers.len();
                unsafe {
                    if pr {
                        s.record(&card.evs[nl_c * crate::dec::EV_L])?;
                    }
                    match &prev {
                        Some((pc, px)) => card.ctx.copy_peer(w.x.ptr(), pc, *px, rows * hid * 2, s)?,
                        None => s.memcpy_htod(w.x.ptr(), &self.px.as_slice()[..rows * hid])?,
                    }
                    s.memcpy_htod(w.pos.ptr(), &self.pos_h.as_slice()[..rows])?;
                    s.memcpy_htod(w.cs.ptr(), &self.cs_h.as_slice()[..rows * 64])?;
                    if pr {
                        s.record(&card.evs[nl_c * crate::dec::EV_L + 1])?;
                    }
                    for li in 0..card.layers.len() {
                        let l = card.layers[li].l;
                        let slot = self.topk_layers.iter().position(|&x| x == l);
                        let o = EnqOpt { dump, bound: 0, ev: if pr { Some(&card.evs[li * crate::dec::EV_L..(li + 1) * crate::dec::EV_L]) } else { None },
                            direct: self.mb_direct, reset: self.done_reset, cap: false, kcp: self.mb_kcp, kv, side: false, mtp: false, alt: false, noffn: false };
                        enqueue_layer(&self.cfg, &self.cards, &self.tp, &self.p2p, ci, li, rows, pos0, &hp, slot, &o)?;
                    }
                    if pr {
                        s.record(&card.evs[nl_c * crate::dec::EV_L + 2])?;
                    }
                    if card.head.is_some() {
                        if head {
                            enq_head_lead(&self.cfg, card, &self.tp, ci, Wsel::G(0), Gp::default(), w.x.ptr(), rows, hp.logits)?;
                        }
                    } else if stage_out {
                        s.memcpy_dtoh(&mut self.px.as_mut_slice()[..rows * hid], w.x.ptr())?;
                    }
                    if pr {
                        s.record(&card.evs[nl_c * crate::dec::EV_L + 3])?;
                    }
                }
                card.range.clone()
            };
            for l in range {
                if !self.cfg.dense[l] {
                    self.cpu_layer(l, rows, dump)?;
                }
            }
            self.sync_card(ci, false, "an eager step")?;
            if let Some(p) = prof.as_deref_mut() {
                p.add_card(&self.cfg, &self.cards[ci])?;
            }
            if self.check_topk && maxpos >= TOPK {
                self.check_topk_card(ci, rows, pos0)?;
            }
        }
        if head {
            self.sync_head()?;
        }
        if self.mtp_live() {
            self.mtp_grab(Wsel::G(0), 0, pos0, rows)?;
        }
        self.stats.steps += 1;
        self.stats.rows += rows as u64;
        self.stats.t_step += t_step.elapsed().as_secs_f64();
        Ok(())
    }

    /// The fe-tq pool's wait mode for the engine thread (0 spin, 1 mwaitx, 2 futex sleep); returns the mode in force.
    pub fn set_tq_wait(&mut self, m: u32) -> u32 {
        match self.exec.as_mut() {
            Some(x) => {
                x.pool().set_wait(m);
                x.pool().wait_mode()
            }
            None => 0,
        }
    }

    /// How the fe-tq pool threads wait between jobs (0 spin, 1 mwaitx in C0, 2 mwaitx with the C1 hint; FE_TQ_IDLE);
    /// returns the mode in force. Waiting only: same bits.
    pub fn set_tq_idle(&mut self, m: u32) -> u32 {
        match self.exec.as_mut() {
            Some(x) => {
                x.pool().set_idle(m);
                x.pool().idle_mode()
            }
            None => 0,
        }
    }

    /// The fe-tq decode path of glm53-dec (in-node dynamic executor + the faster 1-4 row kernels, on) or the one before
    /// it (off). Same bits either way; for A / B timing. Returns the setting in force.
    pub fn set_tq_dyn(&mut self, on: bool) -> bool {
        fe_tq::kern::REF_KERNEL.store(!on, std::sync::atomic::Ordering::Relaxed);
        match self.exec.as_mut() {
            Some(x) => {
                x.dyn_exec = on;
                on
            }
            None => false,
        }
    }

    /// glm53-tail W8 (glm-tf nodebw@SECS:MODE): the RAM store read in place by the CPU pool inside the running engine, node by
    /// node alone, socket 0 alone, socket 1 alone, all nodes (mode 0 plain reads, 1 the 1-row kernel; see
    /// fe_tq::exec::Exec::node_bench). One line a phase with the GB/s of every active node, the socket means and an epoch range.
    pub fn node_bench_report(&mut self, secs: f64, mode: u32) -> Result<String> {
        let Some(exec) = self.exec.as_mut() else { bail!("nodebw needs RAM experts") };
        let nodes = exec.store().topo.nodes();
        let half = nodes / 2;
        let all: u16 = ((1u32 << nodes) - 1) as u16;
        let s0: u16 = ((1u32 << half) - 1) as u16;
        let mut phases: Vec<(String, u16)> = (0..nodes).map(|n| (format!("node {n} alone"), 1u16 << n)).collect();
        phases.push(("socket 0 alone".into(), s0));
        phases.push(("socket 1 alone".into(), all & !s0));
        phases.push(("all nodes".into(), all));
        let ep = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let mut r = format!("node_bench mode {mode} ({}), {secs} s a phase, engine thread on cpu {}\n", if mode == 0 { "plain reads" } else { "1-row kernel" },
            unsafe { libc::sched_getcpu() });
        for (name, m) in phases {
            let e0 = ep();
            let v = exec.node_bench(secs, mode, m);
            let e1 = ep();
            let act: Vec<usize> = (0..nodes).filter(|&n| (m >> n) & 1 == 1).collect();
            let g = |ns: &[usize]| { let a: Vec<f64> = ns.iter().filter(|&&n| (m >> n) & 1 == 1).map(|&n| v[n] / 1e9).collect(); if a.is_empty() { f64::NAN } else { a.iter().sum::<f64>() / a.len() as f64 } };
            let (m0, m1) = (g(&(0..half).collect::<Vec<_>>()), g(&(half..nodes).collect::<Vec<_>>()));
            r += &format!("  {name}: {} | total {:.1} GB/s, socket means {:.1} / {:.1} [epoch {e0:.1}-{e1:.1}]\n",
                act.iter().map(|&n| format!("n{n} {:.1}", v[n] / 1e9)).collect::<Vec<_>>().join(" "), v.iter().sum::<f64>() / 1e9, m0, m1);
        }
        Ok(r)
    }

    /// fe-tq: the superblock-pass kernel (fe_tq::kern::gemvl_sb) for the row counts in `mask` (bit r-1, FE_TQ_KSB); same bits.
    pub fn set_tq_ksb(&mut self, mask: u8) -> u8 {
        fe_tq::kern::KSB.store(mask & 15, Ordering::Relaxed);
        mask & 15
    }

    /// fe-tq FE_TQ_SMT helpers on / off (they exist only when the store was loaded with FE_TQ_SMT=1); same bits.
    pub fn set_tq_smt(&mut self, on: bool) -> bool {
        self.exec.as_mut().map(|x| x.set_smt(on)).unwrap_or(false)
    }

    /// fe-tq: socket-0 slice tails shared with their socket-1 copies (FE_TQ_MIRROR at load, FE_TQ_MSTEAL); returns whether on.
    pub fn set_tq_msteal(&mut self, on: bool) -> bool {
        self.exec.as_mut().map(|x| x.set_msteal(on)).unwrap_or(false)
    }

    /// fe-tq: record lines prefetched before the node copy (FE_TQ_XPF, glm53-tail); returns the setting in force.
    pub fn set_tq_xpf(&mut self, on: bool) -> bool {
        self.exec.as_mut().map(|x| x.set_xpf(on)).unwrap_or(false)
    }

    /// fe-tq: units of other nodes taken at the end of a call (FE_TQ_XSTEAL); returns the setting in force.
    pub fn set_tq_xsteal(&mut self, on: bool) -> bool {
        self.exec.as_mut().map(|x| x.set_xsteal(on)).unwrap_or(false)
    }

    /// Reproduction of "a node is slower while the cards wait on host flags" (glm53-dec): the CPU lane's executor on the
    /// real store, calls of `rows` rows and about 13 RAM experts drawn at random per MoE layer, back to back for `secs`
    /// seconds, in these phases: no card polling; every card's side stream held by cuStreamWaitValue32 on a word of
    /// the engine's flag buffer (the live mechanism); the same on a pinned word allocated on node `far`; every card
    /// running the glm_spin32 poll kernel on the flag buffer; the same on node `far`. Report: GB/s and the CPU lane
    /// detail (per-node ends) of each phase, and the NUMA node of each poll target. No model state is touched.
    pub fn poll_bench(&mut self, secs: f64, rows: usize, far: usize) -> Result<String> {
        let hid = self.cfg.hid;
        let layers: Vec<Vec<u32>> = self.ram_ix.iter().map(|ix| ix.iter().filter(|&&v| v >= 0).map(|&v| v as u32).collect::<Vec<u32>>()).filter(|v| v.len() > 16).collect();
        if layers.is_empty() || self.exec.is_none() {
            bail!("poll_bench needs RAM experts");
        }
        let rows = rows.clamp(1, RMAX);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let xq: Vec<i8> = (0..rows * hid).map(|_| ((rnd() % 255) as i64 - 127) as i8).collect();
        let dx: Vec<f32> = vec![1.0 / 4096.0; rows * (hid / 256)];
        let mut out = vec![0f32; 64 * hid];
        // a pinned word on node `far`: the thread's memory policy bound to it while the driver allocates
        let mut farbuf: HostBuffer<u32> = {
            let mask: [u64; 2] = [1u64 << far, 0];
            unsafe { libc::syscall(libc::SYS_set_mempolicy, 2 /* MPOL_BIND */, mask.as_ptr(), 128usize) };
            let b = HostBuffer::<u32>::alloc(4096);
            unsafe { libc::syscall(libc::SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, std::ptr::null::<u64>(), 0usize) };
            b?
        };
        farbuf.as_mut_slice().fill(0);
        let node_of = |p: *const u8| -> i32 {
            let pages = [(p as usize & !4095) as *mut libc::c_void];
            let mut st = [-1i32];
            let rc = unsafe { libc::syscall(libc::SYS_move_pages, 0, 1usize, pages.as_ptr(), std::ptr::null::<i32>(), st.as_mut_ptr(), 0) };
            if rc != 0 { -1 } else { st[0] }
        };
        // poll targets: a word at the start of the flag buffer's last full line (unused by any step) and the far word;
        // the host writes either a word in the same line (as the engine writes its done flags) or one a line away
        let nflag = self.flags.len();
        let i0 = ((nflag - 32) & !15) as usize;
        let flag_host = unsafe { self.flags.as_mut_ptr().add(i0) };
        unsafe { std::ptr::write_volatile(flag_host, 0) };
        let flag_dev = DevPtr(self.flags.dev().0 + (i0 * 4) as u64);
        let same_line = unsafe { self.flags.as_mut_ptr().add(i0 + 1) };
        let other_line = unsafe { self.flags.as_mut_ptr().add(i0 + 16) };
        let far_host = farbuf.as_mut_ptr();
        let far_dev = farbuf.dev();
        let mut r = format!("poll_bench: {rows} rows a call, {secs} s a phase; poll targets: flag buffer on node {}, far word on node {}\n",
            node_of(flag_host as *const u8), node_of(far_host as *const u8));
        // glm53-tail: card copies beside the calls (dma phases): the calls write their rows to a pinned buffer (default
        // placement, as the mailbox) and after every call the layer's card (call i -> card i % cards) copies those rows
        // up (H2D) and one call's records down (D2H, rows * (HID + HID / 64) bytes) on its main stream, so the copies
        // run while the next call computes, as in a drafted pass
        let mut pout = HostBuffer::<f32>::alloc(13 * RMAX * hid)?;
        let mut prec = HostBuffer::<u8>::alloc(RMAX * (hid + hid / 64))?;
        let mut dbufs: Vec<DeviceBuffer<f32>> = Vec::new();
        for c in &self.cards {
            c.ctx.bind()?;
            dbufs.push(DeviceBuffer::<f32>::alloc(13 * RMAX * hid)?);
        }
        // host write after every call: 0 none, 1 a word in the polled line, 2 the same then flushed, 3 a word a line away
        let mut run = |e: &mut Engine, label: &str, hw: u32, dma: bool| -> String {
            let a0 = e.exec.as_ref().unwrap().acc;
            let t0 = Instant::now();
            let mut li = 0usize;
            let mut passes = 0u64;
            let mut moved = 0usize;
            while t0.elapsed().as_secs_f64() < secs {
                let lay = &layers[li % layers.len()];
                let mut picks: Vec<Pick> = Vec::new();
                while picks.len() < 13.min(lay.len()) {
                    let ex = lay[(rnd() % lay.len() as u64) as usize];
                    if !picks.iter().any(|p| p.expert == ex) {
                        let m = (1 + rnd() % ((1u64 << rows) - 1)) as u8;
                        picks.push(Pick { expert: ex, rows: m });
                    }
                }
                let exec = e.exec.as_mut().unwrap();
                if dma {
                    exec.run(&xq, &dx, rows, &picks, pout.as_mut_slice());
                    let ci = li % dbufs.len().max(1);
                    if let (Some(c), Some(db)) = (e.cards.get(ci), dbufs.get(ci)) {
                        let n = (out_rows(&picks) * hid).min(pout.len());
                        let nrec = (rows * (hid + hid / 64)).min(prec.len());
                        if c.ctx.bind().is_ok() {
                            unsafe {
                                let _ = c.s.memcpy_htod(db.ptr(), &pout.as_slice()[..n]);
                                let _ = c.s.memcpy_dtoh(&mut prec.as_mut_slice()[..nrec], db.ptr());
                            }
                            moved += n * 4 + nrec;
                        }
                    }
                } else {
                    exec.run(&xq, &dx, rows, &picks, &mut out);
                }
                match hw {
                    1 | 2 => unsafe {
                        std::ptr::write_volatile(same_line, li as u32);
                        if hw == 2 {
                            std::arch::asm!("clflushopt [{p}]", "sfence", p = in(reg) same_line, options(nostack, preserves_flags));
                        }
                    },
                    3 => unsafe { std::ptr::write_volatile(other_line, li as u32) },
                    _ => {}
                }
                li += 1;
                if li % layers.len() == 0 {
                    passes += 1;
                }
            }
            let el = t0.elapsed().as_secs_f64();
            if dma {
                for c in &e.cards {
                    let _ = c.ctx.bind();
                    let _ = c.s.sync();
                }
            }
            let acc = e.exec.as_ref().unwrap().acc.minus(&a0);
            let cp = if dma { format!(" (card copies {:.2} GB/s)", moved as f64 / el.max(1e-9) / 1e9) } else { String::new() };
            format!("{label}: {:.1} GB/s over {el:.1} s{cp}; per pass of {} calls: {}\n", acc.bytes as f64 / acc.total.max(1) as f64,
                layers.len(), acc.line(passes.max(1) as f64))
        };
        r += &run(self, "no card polling", 0, false);
        r += &run(self, "no card polling, host writes the line", 1, false);
        r += &run(self, "no card polling, the layer's card copies each call's rows up and records down beside the next call", 0, true);
        for (mech, tgt, host, dev, hw) in [("wait_value32", "flag buffer", flag_host, flag_dev, 0u32), ("wait_value32", "flag buffer, host writes the same line", flag_host, flag_dev, 1),
            ("wait_value32", "flag buffer, host writes the same line + clflushopt (GLM_FLAG_FLUSH)", flag_host, flag_dev, 2),
            ("wait_value32", "flag buffer, host writes another line (GLM_FLAG_PAD)", flag_host, flag_dev, 3),
            ("wait_value32", "far word", far_host, far_dev, 0), ("spin kernel", "flag buffer, host writes the same line", flag_host, flag_dev, 1),
            ("spin kernel", "far word", far_host, far_dev, 0)] {
            unsafe { std::ptr::write_volatile(host, 0) };
            fence(Ordering::SeqCst);
            for c in &self.cards {
                c.ctx.bind()?;
                unsafe {
                    if mech == "wait_value32" {
                        c.s2.wait_value32(dev, 1, true)?;
                    } else {
                        c.s2.launch(&c.k.spin32, 1u32, 1u32, 0, (dev, 1u32, SPIN_CAP))?;
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
            let line = run(self, &format!("{mech} on the {tgt}, {} cards", self.cards.len()), hw, false);
            unsafe { std::ptr::write_volatile(host, 1) };
            fence(Ordering::SeqCst);
            for c in &self.cards {
                c.ctx.bind()?;
                c.s2.sync()?;
            }
            r += &line;
        }
        // glm53-tail: polling and the copies together (a drafted pass: the cards wait on flags while the layer's card
        // moves rows); the polls on the side streams, the copies on the main streams
        unsafe { std::ptr::write_volatile(flag_host, 0) };
        fence(Ordering::SeqCst);
        for c in &self.cards {
            c.ctx.bind()?;
            c.s2.wait_value32(flag_dev, 1, true)?;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        let line = run(self, &format!("wait_value32 on the flag buffer, {} cards, host writes the same line, + the copies of the dma phase", self.cards.len()), 1, true);
        unsafe { std::ptr::write_volatile(flag_host, 1) };
        fence(Ordering::SeqCst);
        for c in &self.cards {
            c.ctx.bind()?;
            c.s2.sync()?;
        }
        r += &line;
        for (c, b) in self.cards.iter().zip(dbufs) {
            c.ctx.bind()?;
            drop(b);
        }
        drop(pout);
        drop(prec);
        Ok(r)
    }

    /// fe-tq's sums over all CPU-lane calls so far (subtract two copies for a run).
    pub fn tq_acc(&self) -> fe_tq::exec::CallAcc {
        self.exec.as_ref().map(|x| x.acc).unwrap_or_default()
    }

    /// See [`Tp::kflag`].
    pub fn set_kflag(&mut self, v: u32) {
        self.tp.kflag = v.min(2);
    }
    pub fn kflag(&self) -> u32 {
        self.tp.kflag
    }

    /// Clears the hand-shake flags before a step (every stream is idle).
    pub(crate) fn reset_flags(&mut self) {
        let p = self.flags.as_mut_ptr();
        for i in 0..self.flags.len() {
            unsafe { std::ptr::write_volatile(p.add(i), 0) };
        }
        fence(Ordering::SeqCst);
        flush_flags(p as *const u8, self.flags.len() * size_of_val(unsafe { &*p }));
        self.tp.reset();
        if self.tp.df > 0 {
            let (nf, nt) = (self.flags.len(), self.tp.flags.len());
            // a failure here would leave a stale raised flag: an error, never ignored
            self.dflags_fill(0, 0..nf, 0..nt).expect("GLM_DFLAGS: clearing the card flag copies failed");
        }
    }

    /// GLM_DFLAGS: writes `v` to words `fr` of every card's copy of `Engine::flags` and `tr` of its copy of `Tp::flags` and
    /// waits for it (all memsets enqueued first, then the syncs); the calling thread's context is kept.
    pub(crate) fn dflags_fill(&self, v: u32, fr: std::ops::Range<usize>, tr: std::ops::Range<usize>) -> Result<()> {
        let prev = fe_cuda::current_ctx_raw();
        let r = (|| -> Result<()> {
            for c in &self.cards {
                if let Some(d) = &c.df {
                    c.ctx.bind()?;
                    if !fr.is_empty() {
                        d.ss.memset_d32(d.f.ptr().add::<u32>(fr.start), v, fr.len())?;
                    }
                    if !tr.is_empty() {
                        d.ss.memset_d32(d.t.ptr().add::<u32>(tr.start), v, tr.len())?;
                    }
                }
            }
            for c in &self.cards {
                if let Some(d) = &c.df {
                    c.ctx.bind()?;
                    d.ss.sync()?;
                }
            }
            Ok(())
        })();
        fe_cuda::set_current_ctx_raw(prev);
        r
    }

    /// GLM_DFLAGS: raises word `idx` of the done-flag copy on the card that holds layer `l` (every card if none does), in
    /// stream order of its signal stream; the calling thread's context is kept.
    pub(crate) fn raise_dflag(&self, idx: usize, l: usize) -> Result<()> {
        let own = self.cards.iter().position(|c| c.layers.iter().any(|w| w.l == l) || c.mtp.as_ref().is_some_and(|m| m.lw.l == l));
        let prev = fe_cuda::current_ctx_raw();
        let r = (|| -> Result<()> {
            for (ci, c) in self.cards.iter().enumerate() {
                if own.is_some_and(|o| o != ci) {
                    continue;
                }
                if let Some(d) = &c.df {
                    c.ctx.bind()?;
                    d.ss.write_value32(d.f.ptr().add::<u32>(idx), 1)?;
                }
            }
            Ok(())
        })();
        fe_cuda::set_current_ctx_raw(prev);
        r
    }

    /// GLM_DFLAGS mode at run time (glm-tf dflags0|1|2, ctl dflags=): needs the copies (GLM_DFLAGS set at load, any
    /// value); every stream idle. The graphs are keyed by it. Returns the mode in force.
    pub fn set_dflags(&mut self, m: u8) -> u8 {
        if self.cards.iter().all(|c| c.df.is_some()) {
            self.tp.df = m.min(2);
            self.reset_flags();
        }
        self.tp.df
    }

    /// Clears the flags of one flag set (row group g, or GMAX: the MTP rows beside a started pass) only.
    pub(crate) fn reset_flags_g(&mut self, g: usize) {
        let n = 2 * (self.cfg.nl + 1);
        let p = self.flags.as_mut_ptr();
        for i in fi(g * n)..fi((g + 1) * n) {
            unsafe { std::ptr::write_volatile(p.add(i), 0) };
        }
        let fs = self.tp.fs;
        let q = self.tp.flags.as_mut_ptr();
        for i in fi(g * fs)..fi((g + 1) * fs) {
            unsafe { std::ptr::write_volatile(q.add(i), 0) };
        }
        fence(Ordering::SeqCst);
        flush_flags(unsafe { p.add(fi(g * n)) } as *const u8, fi(n) * 4);
        flush_flags(unsafe { q.add(fi(g * fs)) } as *const u8, fi(fs) * 4);
        if self.tp.df > 0 {
            self.dflags_fill(0, fi(g * n)..fi((g + 1) * n), fi(g * fs)..fi((g + 1) * fs)).expect("GLM_DFLAGS: clearing a flag set failed");
        }
    }

    /// Waits for the head rows of the cards before the last one (their logits copies).
    pub(crate) fn sync_head(&mut self) -> Result<()> {
        let nc = self.cards.len();
        for j in 0..nc - 1 {
            if self.tp.head_rows(j) > 0 {
                self.cards[j].ctx.bind()?;
                self.sync_card(j, false, "the head rows")?;
            }
        }
        Ok(())
    }

    /// Seconds any wait of the engine on a card or a flag may take before it becomes an error (GLM_WAIT_S, default 120).
    pub(crate) fn wait_s() -> f64 {
        std::env::var("GLM_WAIT_S").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v > 0.0).unwrap_or(120.0)
    }

    /// The state for a watchdog error: the caller's note, the MTP / started-pass modes, every raised step flag (flag set, layer,
    /// ready or done) and every raised hand-shake flag (flag set, index).
    pub(crate) fn flag_state(&self) -> String {
        let n = 2 * (self.cfg.nl + 1);
        // GLM_FLAG_PAD: a flag every `pad` words (labels only; the waits do not depend on this)
        let pad = FPAD.load(Ordering::Relaxed).max(1);
        let mut up = Vec::new();
        for (i, v) in self.flags.as_slice().iter().enumerate() {
            if i % pad != 0 {
                continue;
            }
            let i = i / pad;
            if *v != 0 && up.len() < 24 {
                let (g, r) = (i / n, i % n);
                up.push(if r <= self.cfg.nl { format!("g{g} ready L{r}={v}") } else { format!("g{g} done L{}={v}", r - self.cfg.nl - 1) });
            }
        }
        let fs = self.tp.fs.max(1);
        let tpu: Vec<String> = self.tp.flags.as_slice().iter().enumerate().filter(|(i, v)| i % pad == 0 && **v != 0).take(24)
            .map(|(i, v)| format!("g{} #{}={v}", (i / pad) / fs, (i / pad) % fs)).collect();
        format!("[{}] mtp_alt {}, started pass {}, step flags up: {:?}, hand-shake flags up: {:?}", self.note, self.mtp_alt,
            self.pfx.as_ref().map_or("none".to_string(), |p| format!("{} rows to L{} out {}", p.rows.len(), p.lim, p.out)), up, tpu)
    }

    /// Waits for card `ci`'s stream (`alt`: its second stream) at most [`Engine::wait_s`]; past it an error with `what` and the flags.
    pub(crate) fn sync_card(&self, ci: usize, alt: bool, what: &str) -> Result<()> {
        let c = &self.cards[ci];
        let s = if alt { &c.s2 } else { &c.s };
        if !s.sync_within(Self::wait_s())? {
            bail!("card {} ({}stream) did not finish {what} within {:.0} s: {}", c.ctx.ordinal(), if alt { "second " } else { "" }, Self::wait_s(), self.flag_state());
        }
        Ok(())
    }

    /// After a watchdog error: every flag a card stream can wait on is raised (the waits are "equal to 1"), so the queued
    /// work runs out (on stale mailbox rows: the failed call's results are dropped), every stream is waited for with the
    /// time limit, then all flags are cleared and the started pass and the MTP chain are dropped. The K/V cells of the failed
    /// call's rows hold garbage: the caller starts its sequence again. Returns false when a stream still did not finish.
    pub fn unstick(&mut self) -> Result<bool> {
        // a started pass's launch threads (GLM_PAR_LAUNCH=2) have their graphs enqueued before the flags are raised
        let _ = crate::pipe::join_pfx_launches();
        let p = self.flags.as_mut_ptr();
        for i in 0..self.flags.len() {
            unsafe { std::ptr::write_volatile(p.add(i), 1) };
        }
        let q = self.tp.flags.as_mut_ptr();
        for i in 0..self.tp.flags.len() {
            unsafe { std::ptr::write_volatile(q.add(i), 1) };
        }
        fence(Ordering::SeqCst);
        if self.tp.df > 0 {
            let (nf, nt) = (self.flags.len(), self.tp.flags.len());
            self.dflags_fill(1, 0..nf, 0..nt)?;
        }
        let mut ok = true;
        for ci in 0..self.cards.len() {
            self.cards[ci].ctx.bind()?;
            for alt in [false, true] {
                let c = &self.cards[ci];
                let s = if alt { &c.s2 } else { &c.s };
                ok &= s.sync_within(Self::wait_s())?;
            }
        }
        for i in 0..self.flags.len() {
            unsafe { std::ptr::write_volatile(p.add(i), 0) };
        }
        self.tp.reset();
        if self.tp.df > 0 {
            let (nf, nt) = (self.flags.len(), self.tp.flags.len());
            self.dflags_fill(0, 0..nf, 0..nt)?;
        }
        self.pfx = None;
        self.pre = None;
        self.mtp_alt = false;
        if let Some(m) = self.mtp.as_mut() {
            m.next = 0;
        }
        eprintln!("glm: watchdog: queued card work released and drained ({}), flags cleared [{}]", if ok { "all streams idle" } else { "a stream is STILL busy" }, self.note);
        Ok(ok)
    }

    /// GLM_CHECK_TOPK: the list of the card's last full-indexer layer against a host sort of that layer's scores
    /// (largest first, ties to the lower position, the selection in rising position order).
    fn check_topk_card(&mut self, ci: usize, rows: usize, pos0: usize) -> Result<()> {
        let card = &self.cards[ci];
        let Some(l) = card.range.clone().rev().find(|&l| self.cfg.full[l]) else { return Ok(()) };
        let Some(slot) = self.topk_layers.iter().position(|&x| x == l) else { return Ok(()) };
        let st = card.w.ctx;
        let mut isc = vec![0f32; RMAX * st];
        fe_cuda::memcpy_dtoh(&mut isc, card.w.isc.ptr())?;
        let nd = if pos0 >= TOPK { 0 } else { rows.min(TOPK - pos0) };
        for r in 0..rows {
            let p = pos0 + r;
            if p < TOPK {
                continue;
            }
            let sc = &isc[(r - nd) * st..(r - nd) * st + p + 1];
            let key = |f: f32| { let b = f.to_bits(); if b >> 31 != 0 { !b } else { b | 0x8000_0000 } };
            let mut ix: Vec<u32> = (0..=p as u32).collect();
            ix.sort_unstable_by(|a, b| key(sc[*b as usize]).cmp(&key(sc[*a as usize])).then(a.cmp(b)));
            ix.truncate(TOPK);
            ix.sort_unstable();
            let got = &self.lists.as_slice()[(slot * RMAX + r) * TOPK..(slot * RMAX + r + 1) * TOPK];
            self.stats.topk_checked += 1;
            if !ix.iter().zip(got).all(|(a, b)| *a as i32 == *b) {
                self.stats.topk_bad += 1;
            }
        }
        Ok(())
    }

    /// glm53-tail, GLM_TQ_CHAIN: the calls `(row group, layer, rows)` of a pass's CPU lane, in this order, as ONE fe-tq
    /// chain: each call goes to the pool as soon as its picks are in (two in flight), the pool threads go from one call
    /// straight on to the next, and each layer's done flag is raised the moment its call is complete. Every call is what
    /// cpu_layer_g with tq_rec runs for it: same picks, same rows, same bits. Calls without RAM picks are done at once.
    pub(crate) fn cpu_lane_chain(&mut self, calls: &[(Gp, usize, usize)]) -> Result<()> {
        let mut exec = self.exec.take().context("GLM_TQ_CHAIN: no executor")?;
        let t0 = Instant::now();
        let (tq6, tm, err) = {
            let mut src = LaneSrc { e: &mut *self, calls, next: 0, out: std::collections::VecDeque::new(), pend: None, err: None, since: None };
            let tm = exec.run_chain(&mut src);
            (tm.busy as f64 * 1e-9, tm, src.err.take())
        };
        self.exec = Some(exec);
        let wall = t0.elapsed().as_secs_f64();
        let idle = tm.idle as f64 * 1e-9;
        self.stats.tq[6] += tq6;
        self.stats.t_wait += idle;
        self.stats.t_cpu += (wall - idle).max(0.0);
        match err {
            Some(x) => Err(x),
            None => Ok(()),
        }
    }

    /// GLM_TQ_CHAIN: takes the call of row group `gp`, layer `l` once the card has handed over its picks: Ok(None) = not
    /// yet; Ok(Some(None)) = no RAM picks; else the chain call (the records and rows in the mailbox, as cpu_layer_g's run_rec).
    fn lane_take(&mut self, gp: Gp, l: usize, rows: usize) -> Result<Option<Option<ChainCall>>> {
        let fb = gp.g * 2 * (self.cfg.nl + 1);
        let a = gp.a;
        let rf = unsafe { self.flags.as_mut_ptr().add(fi(fb + l)) };
        if unsafe { std::ptr::read_volatile(rf) } == 0 {
            return Ok(None);
        }
        unsafe { std::ptr::write_volatile(rf, 0) };
        fence(Ordering::SeqCst);
        let hid = self.cfg.hid;
        let ids: Vec<i32> = self.mb_ids.as_slice()[a * 8..(a + rows) * 8].to_vec();
        if let Some(p) = self.picks.as_mut() {
            p.add(l, &ids);
            p.decode_rows += rows as u64 * (l == self.first_moe) as u64;
        }
        let ix = &self.ram_ix[l];
        let mut picks: Vec<Pick> = Vec::new();
        for r in 0..rows {
            for k in 0..8 {
                let e = ids[r * 8 + k];
                if e < 0 || e as usize >= ix.len() {
                    bail!("layer {l}: router pick {e} out of range");
                }
                let si = ix[e as usize];
                if si >= 0 {
                    match picks.iter_mut().find(|p| p.expert == si as u32) {
                        Some(p) => p.rows |= 1 << r,
                        None => picks.push(Pick { expert: si as u32, rows: 1 << r }),
                    }
                    self.stats.ram_picks += 1;
                } else {
                    self.stats.card_picks += 1;
                }
            }
        }
        if picks.is_empty() {
            return Ok(Some(None));
        }
        let direct = self.mb_direct && rows == 1;
        let mut dest = Vec::new();
        if !direct {
            for p in &picks {
                for r in 0..rows {
                    if p.rows >> r & 1 == 1 {
                        let k = (0..8).find(|&k| ix[ids[r * 8 + k] as usize] == p.expert as i32).unwrap();
                        dest.push((r * 8 + k) as u32);
                    }
                }
            }
        }
        let ld = fe_glmt::act_ld(hid);
        let rec = unsafe { self.mb_xa.as_ptr().add(a * ld) };
        let out = unsafe { self.mb_y.as_mut_ptr().add(a * 8 * hid) };
        Ok(Some(Some(ChainCall { rec, ld, r: rows, picks, out, dest: if direct { None } else { Some(dest) } })))
    }

    /// GLM_TQ_MERGE: whether the card has handed over row group `gp`'s picks of layer `l` (the flag is not taken).
    fn ready_up(&self, gp: Gp, l: usize) -> bool {
        let fb = gp.g * 2 * (self.cfg.nl + 1);
        unsafe { std::ptr::read_volatile(self.flags.as_ptr().add(fi(fb + l))) != 0 }
    }

    /// GLM_TQ_MERGE: takes the calls of row groups `ga` (rows ra) and `gb` (rows rb, right after ga's in the mailbox) of
    /// layer `l` at once, both ready. Call 1: ga's experts, those it shares with gb with the rows of both groups (one read
    /// for all of them); call 2: the experts only gb picked. Each (expert, row) is the same arithmetic as in its own group's
    /// call (a row's bits do not depend on the other rows of a pick): same bits. Rows are the records of both groups.
    fn lane_take_pair(&mut self, ga: Gp, gb: Gp, l: usize, ra: usize, rb: usize) -> Result<(Option<ChainCall>, Option<ChainCall>)> {
        for g in [ga, gb] {
            let fb = g.g * 2 * (self.cfg.nl + 1);
            let rf = unsafe { self.flags.as_mut_ptr().add(fi(fb + l)) };
            unsafe { std::ptr::write_volatile(rf, 0) };
        }
        fence(Ordering::SeqCst);
        let hid = self.cfg.hid;
        let (a, r) = (ga.a, ra + rb);
        let ids: Vec<i32> = self.mb_ids.as_slice()[a * 8..(a + r) * 8].to_vec();
        if let Some(p) = self.picks.as_mut() {
            p.add(l, &ids[..ra * 8]);
            p.add(l, &ids[ra * 8..]);
            p.decode_rows += r as u64 * (l == self.first_moe) as u64;
        }
        let ix = &self.ram_ix[l];
        let mut all: Vec<Pick> = Vec::new();
        for row in 0..r {
            for k in 0..8 {
                let e = ids[row * 8 + k];
                if e < 0 || e as usize >= ix.len() {
                    bail!("layer {l}: router pick {e} out of range");
                }
                let si = ix[e as usize];
                if si >= 0 {
                    match all.iter_mut().find(|p| p.expert == si as u32) {
                        Some(p) => p.rows |= 1 << row,
                        None => all.push(Pick { expert: si as u32, rows: 1 << row }),
                    }
                    self.stats.ram_picks += 1;
                } else {
                    self.stats.card_picks += 1;
                }
            }
        }
        let ma: u8 = ((1u16 << ra) - 1) as u8;
        // call 1: a's experts (a only first, then the shared ones with every row that picked them); call 2: b only
        let mut p1: Vec<Pick> = all.iter().filter(|p| p.rows & ma != 0 && p.rows & !ma == 0).copied().collect();
        p1.extend(all.iter().filter(|p| p.rows & ma != 0 && p.rows & !ma != 0).copied());
        let p2: Vec<Pick> = all.iter().filter(|p| p.rows & ma == 0).copied().collect();
        let ld = fe_glmt::act_ld(hid);
        let rec = unsafe { self.mb_xa.as_ptr().add(a * ld) };
        let out = unsafe { self.mb_y.as_mut_ptr().add(a * 8 * hid) };
        let mk = |picks: Vec<Pick>| -> Option<ChainCall> {
            if picks.is_empty() {
                return None;
            }
            let mut dest = Vec::new();
            for p in &picks {
                for row in 0..r {
                    if p.rows >> row & 1 == 1 {
                        let k = (0..8).find(|&k| ix[ids[row * 8 + k] as usize] == p.expert as i32).unwrap();
                        dest.push((row * 8 + k) as u32);
                    }
                }
            }
            Some(ChainCall { rec, ld, r, picks, out, dest: Some(dest) })
        };
        Ok((mk(p1), mk(p2)))
    }

    /// GLM_TQ_CHAIN: raises the done flag of row group `gp`, layer `l` (as the end of cpu_layer_g).
    fn lane_done(&mut self, gp: Gp, l: usize) -> Result<()> {
        let fb = gp.g * 2 * (self.cfg.nl + 1);
        fence(Ordering::SeqCst);
        let dp = unsafe { self.flags.as_mut_ptr().add(fi(fb + self.cfg.nl + 1 + l)) };
        unsafe { std::ptr::write_volatile(dp, 1) };
        fence(Ordering::SeqCst);
        flush_flags(dp as *const u8, 4);
        if self.tp.df > 0 {
            self.raise_dflag(fi(fb + self.cfg.nl + 1 + l), l)?;
        }
        Ok(())
    }

    /// The CPU lane of one MoE layer: wait for the card's picks, run the RAM ones, raise the layer's done flag.
    pub(crate) fn cpu_layer(&mut self, l: usize, rows: usize, rec: bool) -> Result<()> {
        self.cpu_layer_g(Gp::default(), l, rows, rec)
    }

    /// The CPU lane of one MoE layer for row group `gp` (its flags, its rows of the mailbox).
    /// Whether row group `gp`'s picks of layer `l` are in the mailbox (its ready flag is up; the dynamic CPU lane looks first).
    pub(crate) fn picks_ready(&self, gp: Gp, l: usize) -> bool {
        let fb = gp.g * 2 * (self.cfg.nl + 1);
        unsafe { std::ptr::read_volatile(self.flags.as_ptr().add(fi(fb + l))) != 0 }
    }

    pub(crate) fn cpu_layer_g(&mut self, gp: Gp, l: usize, rows: usize, rec: bool) -> Result<()> {
        let fb = gp.g * 2 * (self.cfg.nl + 1);
        let a = gp.a;
        let rf = unsafe { self.flags.as_mut_ptr().add(fi(fb + l)) };
        let t0 = Instant::now();
        let mut spins = 0u64;
        while unsafe { std::ptr::read_volatile(rf) } == 0 {
            spins += 1;
            if spins & 0xf_ffff == 0 && t0.elapsed().as_secs_f64() > Self::wait_s() {
                bail!("layer {l} (flag set {}, mailbox row {}): the card did not hand over its picks within {:.0} s: {}", gp.g, gp.a, Self::wait_s(), self.flag_state());
            }
            std::hint::spin_loop();
        }
        unsafe { std::ptr::write_volatile(rf, 0) };
        fence(Ordering::SeqCst);
        let t1 = Instant::now();
        let hid = self.cfg.hid;
        let ids = &self.mb_ids.as_slice()[a * 8..(a + rows) * 8];
        if let Some(p) = self.picks.as_mut() {
            p.add(l, ids);
            p.decode_rows += rows as u64 * (l == self.first_moe) as u64;
        }
        if rec {
            self.route_ids[(l * RMAX + a) * 8..][..rows * 8].copy_from_slice(ids);
            self.route_w[(l * RMAX + a) * 8..][..rows * 8].copy_from_slice(&self.mb_w.as_slice()[a * 8..(a + rows) * 8]);
            self.route_m[l * RMAX + a..][..rows].copy_from_slice(&self.mb_m.as_slice()[a..a + rows]);
        }
        let ix = &self.ram_ix[l];
        let mut picks: Vec<Pick> = Vec::new();
        for r in 0..rows {
            for k in 0..8 {
                let e = ids[r * 8 + k];
                if e < 0 || e as usize >= ix.len() {
                    bail!("layer {l}: router pick {e} out of range");
                }
                let si = ix[e as usize];
                if si >= 0 {
                    match picks.iter_mut().find(|p| p.expert == si as u32) {
                        Some(p) => p.rows |= 1 << r,
                        None => picks.push(Pick { expert: si as u32, rows: 1 << r }),
                    }
                    self.stats.ram_picks += 1;
                } else {
                    self.stats.card_picks += 1;
                }
            }
        }
        if !picks.is_empty() && self.tq_rec {
            // fe-tq reads the activation records in the mailbox itself and writes every (pick, row) straight into the
            // mailbox row the fin kernel reads: no conversion of x and no copy of the results on this thread
            let exec = self.exec.as_mut().context("a RAM expert was picked but no executor is loaded")?;
            let ld = fe_glmt::act_ld(hid);
            let n = out_rows(&picks);
            // one row with the direct mailbox: the rows in pick order (glm_moe_fin compact), as before
            let direct = self.mb_direct && rows == 1;
            self.tq_dest.clear();
            if !direct {
                for p in &picks {
                    for r in 0..rows {
                        if p.rows >> r & 1 == 1 {
                            let k = (0..8).find(|&k| ix[ids[r * 8 + k] as usize] == p.expert as i32).unwrap();
                            self.tq_dest.push((r * 8 + k) as u32);
                        }
                    }
                }
            }
            let tx = Instant::now();
            let rec = &self.mb_xa.as_slice()[a * ld..(a + rows) * ld];
            let y = &mut self.mb_y.as_mut_slice()[a * 8 * hid..(a + rows) * 8 * hid];
            exec.run_rec(rec, ld, rows, &picks, if direct { &mut y[..n * hid] } else { y }, if direct { None } else { Some(&self.tq_dest) });
            let tr = exec.last;
            for (i, v) in [tr.quant_x, tr.wake, tr.gate_up, tr.h_ready, tr.down, tr.total].into_iter().enumerate() {
                self.stats.tq[1 + i] += v as f64 * 1e-9;
            }
            self.stats.tq[0] += (tx - t1).as_secs_f64();
            self.stats.ram_bytes += fe_tq::exec::pick_bytes(exec.store(), &picks) as u64;
            self.stats.ram_experts += picks.len() as u64;
        } else if !picks.is_empty() {
            let exec = self.exec.as_mut().context("a RAM expert was picked but no executor is loaded")?;
            let ld = fe_glmt::act_ld(hid);
            let xa = &self.mb_xa.as_slice()[a * ld..];
            for r in 0..rows {
                let rec = &xa[r * ld..(r + 1) * ld];
                for (d, s) in self.xq[r * hid..(r + 1) * hid].iter_mut().zip(&rec[..hid]) {
                    *d = *s as i8;
                }
                for c in 0..hid / 256 {
                    let b = &rec[hid + c * 4..hid + c * 4 + 4];
                    self.dx[r * (hid / 256) + c] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
            let n = out_rows(&picks);
            let tx = Instant::now();
            // one row: the picks are in the router's order, so the pool's rows land in the mailbox as glm_moe_fin (compact) reads them
            let direct = self.mb_direct && rows == 1;
            if direct {
                exec.run(&self.xq[..rows * hid], &self.dx[..rows * hid / 256], rows, &picks, &mut self.mb_y.as_mut_slice()[a * 8 * hid..a * 8 * hid + n * hid]);
            } else {
                exec.run(&self.xq[..rows * hid], &self.dx[..rows * hid / 256], rows, &picks, &mut self.yout[..n * hid]);
            }
            let tr = exec.last;
            for (i, v) in [tr.quant_x, tr.wake, tr.gate_up, tr.h_ready, tr.down, tr.total].into_iter().enumerate() {
                self.stats.tq[1 + i] += v as f64 * 1e-9;
            }
            self.stats.tq[0] += (tx - t1).as_secs_f64();
            self.stats.ram_bytes += fe_tq::exec::pick_bytes(exec.store(), &picks) as u64;
            let tcp = Instant::now();
            let y = &mut self.mb_y.as_mut_slice()[a * 8 * hid..];
            let mut o = 0;
            for p in picks.iter().filter(|_| !direct) {
                for r in 0..rows {
                    if p.rows >> r & 1 == 1 {
                        let k = (0..8).find(|&k| ix[ids[r * 8 + k] as usize] == p.expert as i32).unwrap();
                        y[(r * 8 + k) * hid..(r * 8 + k + 1) * hid].copy_from_slice(&self.yout[o * hid..(o + 1) * hid]);
                        o += 1;
                    }
                }
            }
            self.stats.ram_experts += picks.len() as u64;
            self.stats.tq[7] += tcp.elapsed().as_secs_f64();
        }
        fence(Ordering::SeqCst);
        let dp = unsafe { self.flags.as_mut_ptr().add(fi(fb + self.cfg.nl + 1 + l)) };
        unsafe { std::ptr::write_volatile(dp, 1) };
        fence(Ordering::SeqCst);
        flush_flags(dp as *const u8, 4);
        if self.tp.df > 0 {
            self.raise_dflag(fi(fb + self.cfg.nl + 1 + l), l)?;
        }
        self.stats.t_wait += (t1 - t0).as_secs_f64();
        self.stats.t_cpu += t1.elapsed().as_secs_f64();
        Ok(())
    }
}

/// The rows a call works on: `rows` rows at the positions pos0 .., their states `x` (bf16 [rows][hid]), position and
/// cos / sin per row, and their top-k lists ([rows][2048], written by a full-indexer layer, read by the layers after it).
#[derive(Clone, Copy)]
pub(crate) struct RowSet {
    pub x: DevPtr,
    pub pos: DevPtr,
    pub cs: DevPtr,
    pub list: DevPtr,
    pub rows: usize,
    pub pos0: usize,
    /// 0: the kernels get the rows' exact key counts. Else (a one-row decode graph, crate::dec) an upper bound that
    /// stands for them: below 2,048 keys the multiple of 64 the attention tiles run to (the latent rows from the
    /// row's position to the bound are zero, which is what the kernels put there themselves), past them the number
    /// of keys the index-score grid covers (its blocks past the row's position return at once).
    pub bound: usize,
    /// When not 0: the bound of the index-score grid alone (a run with rows on both sides of 2,048 keys has two).
    pub bound_s: usize,
    /// The rows' first row in the work set (`enq_a2` reads and writes the per-row buffers from there) and their lane's
    /// first K/V cell.
    pub r0: usize,
    pub kv: usize,
}

/// c[m][n] = a[m][k] . W^T with the FP8 weight `f`: 16 rows a block for a decode step, 64 for prompt rows (same bits).
unsafe fn gemm(k: &Kern, s: &Stream, c: DevPtr, a: DevPtr, f: &Fp8, lda: u32, m: u32) -> Result<()> {
    unsafe { gemm_ld(k, s, c, a, f, lda, m, f.n as u32) }
}
/// The same with the row stride of `c` given.
unsafe fn gemm_ld(k: &Kern, s: &Stream, c: DevPtr, a: DevPtr, f: &Fp8, lda: u32, m: u32, ldc: u32) -> Result<()> {
    unsafe {
        if m <= 16 && k.gv && f.k >= 8192 {
            s.launch(&k.gemv8, ((f.n as u32).div_ceil(GEMV8_COLS), 1u32), 128u32, gemv8_smem(m),
                (c, a, f.w.ptr(), f.s.ptr(), m, f.n as u32, f.k as u32, lda, ldc))?;
        } else if let (true, Some(i)) = (m <= 16 && k.gd && (f.k >= 8192 || k.gdv_all), k.gdv) {
            let (_, func, sm, nw) = &k.gvar[i];
            s.launch(func, ((f.n as u32).div_ceil(8 * nw), 1u32), 32 * nw, *sm, (c, a, f.w.ptr(), f.s.ptr(), m, f.n as u32, f.k as u32, lda, ldc))?;
        } else if m <= 16 && k.gd && f.k >= 8192 {
            s.launch(&k.gemm8d, ((f.n as u32).div_ceil(32), 1u32), 128u32, GEMM8D_SMEM,
                (c, a, f.w.ptr(), f.s.ptr(), m, f.n as u32, f.k as u32, lda, ldc))?;
        } else if m <= 16 {
            s.launch(&k.gemm8, ((f.n as u32).div_ceil(32), 1u32), 128u32, GEMM8_SMEM,
                (c, a, f.w.ptr(), f.s.ptr(), m, f.n as u32, f.k as u32, lda, ldc))?;
        } else if k.gw && m >= k.gw_min {
            let (_, func, bm, bn, th, sm) = &k.gwv[k.gw_var];
            s.launch(func, ((f.n as u32).div_ceil(*bn), m.div_ceil(*bm)), *th, *sm, (c, a, f.w.ptr(), f.s.ptr(), m, f.n as u32, f.k as u32, lda, ldc))?;
        } else {
            s.launch(&k.gemm8m, ((f.n as u32).div_ceil(32), m.div_ceil(64)), 128u32, GEMM8M_SMEM,
                (c, a, f.w.ptr(), f.s.ptr(), m, f.n as u32, f.k as u32, lda, ldc))?;
        }
    }
    Ok(())
}
/// gemm_ld on a part of an FP8 matrix given by its codes / scales (rows n0 .. of the full matrix, n rows, k columns):
/// the same kernel choice as for an Fp8 of n rows.
unsafe fn gemm_p(k: &Kern, s: &Stream, c: DevPtr, a: DevPtr, w: DevPtr, sc: DevPtr, n: usize, kk: usize, lda: u32, m: u32, ldc: u32) -> Result<()> {
    // views: nothing is freed when f is dropped
    let f = Fp8 { w: unsafe { DeviceBuffer::view(w, n * kk) }, s: unsafe { DeviceBuffer::view(sc, n.div_ceil(128) * (kk / 128)) }, n, k: kk };
    unsafe { gemm_ld(k, s, c, a, &f, lda, m, ldc) }
}
unsafe fn rms(k: &Kern, s: &Stream, y: DevPtr, x: DevPtr, wt: DevPtr, r: u32, dim: u32, eps: f32) -> Result<()> {
    unsafe { s.launch(&k.rms, r, 256u32, 0, (y, 0u32, dim, x, dim, wt, dim, eps))? };
    Ok(())
}

thread_local! {
    /// Event marks of the attention bench (`Engine::pfattn`): (group, event) in the order recorded.
    static PMARK: std::cell::RefCell<Option<Vec<(u8, Event)>>> = const { std::cell::RefCell::new(None) };
}
/// Records a mark of group `g` on `s` when the attention bench is collecting (else nothing).
fn pmark(s: &Stream, g: u8) -> Result<()> {
    PMARK.with(|m| -> Result<()> {
        if let Some(v) = m.borrow_mut().as_mut() {
            let e = Event::new()?;
            s.record(&e)?;
            v.push((g, e));
        }
        Ok(())
    })
}

/// GLM_GLOG=1: device memory taken by every graph instantiation and the host time of graph launches (stderr).
pub(crate) fn glog() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("GLM_GLOG").is_ok_and(|v| v == "1"))
}
/// Ends a capture on `s` (its card's context current); with GLM_GLOG=1 logs the card's free memory before and after
/// the instantiation and the graph's node count.
pub(crate) fn end_capture_log(s: &Stream, what: &str) -> Result<Graph> {
    if !glog() {
        return Ok(s.end_capture()?);
    }
    let (f0, _) = fe_cuda::mem_info()?;
    let g = s.end_capture();
    let (f1, _) = fe_cuda::mem_info()?;
    match &g {
        Ok(g) => eprintln!("glm: graph {what}: {} nodes, instantiation took {:.1} MiB, {:.1} MiB free", g.nodes(), (f0 as f64 - f1 as f64) / 1048576.0, f1 as f64 / 1048576.0),
        Err(e) => eprintln!("glm: graph {what}: instantiation FAILED ({e}), {:.1} MiB free before", f0 as f64 / 1048576.0),
    }
    Ok(g?)
}

/// Copies through the mapped pinned staging (o_proj, q split, head rows, row hand-overs, logits) by copy kernels
/// (GLM_KCOPY=1, default off until the window's checks; m3 kc0 / kc1) or memcpy nodes. The same bytes either way.
static KCOPY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
pub(crate) fn qs_kcopy() -> bool {
    let v = KCOPY.load(Ordering::Relaxed);
    if v == 2 {
        // default off in the integration branch until the window's bit checks (GLM_KCOPY=1 on)
        let on = std::env::var("GLM_KCOPY").or_else(|_| std::env::var("GLM_QS_KCOPY")).is_ok_and(|v| v == "1");
        KCOPY.store(on as u8, Ordering::Relaxed);
        on
    } else {
        v == 1
    }
}
pub(crate) fn set_kcopy(on: bool) {
    KCOPY.store(on as u8, Ordering::Relaxed);
}
/// Device -> mapped pinned host copy of n values (a copy kernel when `qs_kcopy()` and the bytes are whole words).
pub(crate) unsafe fn st_dtoh<T: Copy>(k: &Kern, s: &Stream, dst: *mut T, src: DevPtr, n: usize) -> Result<()> {
    let b = n * std::mem::size_of::<T>();
    unsafe {
        if qs_kcopy() && b % 4 == 0 {
            let w = (b / 4) as u32;
            s.launch(&k.cpw, w.div_ceil(256), 256u32, 0, (DevPtr(dst as u64), src, w))?;
        } else {
            s.memcpy_dtoh(std::slice::from_raw_parts_mut(dst, n), src)?;
        }
    }
    Ok(())
}
/// Mapped pinned host -> device copy of n values (as [`st_dtoh`]).
pub(crate) unsafe fn st_htod<T: Copy>(k: &Kern, s: &Stream, dst: DevPtr, src: *const T, n: usize) -> Result<()> {
    let b = n * std::mem::size_of::<T>();
    unsafe {
        if qs_kcopy() && b % 4 == 0 {
            let w = (b / 4) as u32;
            s.launch(&k.cpw, w.div_ceil(256), 256u32, 0, (dst, DevPtr(src as u64), w))?;
        } else {
            s.memcpy_htod(dst, std::slice::from_raw_parts(src, n))?;
        }
    }
    Ok(())
}

/// The part of `lw.qparts` that holds heads h0 .. h1, and h0's head offset inside it.
fn qpart(lw: &LayerW, h0: usize, h1: usize) -> Result<(load::QPart, usize)> {
    let p = lw.qparts.iter().find(|p| p.h0 <= h0 && h1 <= p.h1).copied().context("q split: heads not held by one part")?;
    Ok((p, h0 - p.h0))
}

/// The layer's card's side of the q split of a decode step ([`Tp::qsplit`]): its heads h0 .. h1, the go flag it
/// raises, the helpers' done flags and where their q' rows are (work-set base, first head, end).
pub(crate) struct QLead {
    pub go: DevPtr,
    pub kflag: u32,
    pub h0: usize,
    pub h1: usize,
    pub waits: Vec<DevPtr>,
    /// (q' rows of the helper, first head, end, through the pinned staging)
    pub pulls: Vec<(DevPtr, usize, usize, bool)>,
    /// q_a's normed rows to the pinned staging first (a helper without a peer link)
    pub stage_qr: Option<DevPtr>,
    /// Staging copies by copy kernels on mapped pinned memory instead of memcpy nodes (GLM_QS_KCOPY, default on).
    pub kcopy: bool,
}

/// Attention, part 1 (dense): input norm, the joined q_a | wk | kv_a GEMM (`LayerW::qkv`), q norm, q_b (with a q
/// split: the go flag for the helpers, then the rows of this card's heads only).
pub(crate) unsafe fn enq_a1(cfg: &Cfg, k: &Kern, s: &Stream, w: &Work, lw: &LayerW, rs: &RowSet, q: Option<&QLead>) -> Result<()> {
    let (r, hid) = (rs.rows as u32, cfg.hid as u32);
    let nq = lw.qkv.n as u32;
    let ql = cfg.q_lora;
    unsafe {
        rms(k, s, w.h.ptr(), rs.x, lw.in_norm.ptr(), r, hid, cfg.eps)?;
        gemm(k, s, w.qkv.ptr(), w.h.ptr(), &lw.qkv, hid, r)?;
        s.launch(&k.rms, r, 256u32, 0, (w.qr.ptr(), 0u32, ql as u32, w.qkv.ptr(), nq, lw.qa_norm.ptr(), ql as u32, LAT_EPS))?;
        let hd = cfg.nope + cfg.rope;
        let ldc = (cfg.heads * hd) as u32;
        match q {
            // every head's rows where they live (a part on another card: read by peer access)
            None => {
                for p in &lw.qparts {
                    gemm_p(k, s, w.qs.ptr().add::<u16>(p.h0 * hd), w.qr.ptr(), p.w, p.s, (p.h1 - p.h0) * hd, ql, ql as u32, r, ldc)?;
                }
            }
            Some(q) => {
                if let Some(h) = q.stage_qr {
                    if q.kcopy {
                        let nw = (rs.rows * ql / 2) as u32;
                        s.launch(&k.cp16, nw.div_ceil(1024), 256u32, 0, (h, w.qr.ptr(), nw))?;
                    } else {
                        s.memcpy_dtoh(std::slice::from_raw_parts_mut(h.0 as *mut u16, rs.rows * ql), w.qr.ptr())?;
                    }
                }
                flag_set(k, s, q.kflag, q.go, 1)?;
                let (p, o) = qpart(lw, q.h0, q.h1)?;
                gemm_p(k, s, w.qs.ptr().add::<u16>(q.h0 * hd), w.qr.ptr(), p.w.add::<u8>(o * hd * ql), p.s.add::<f32>(o * hd / 128 * (ql / 128)),
                    (q.h1 - q.h0) * hd, ql, ql as u32, r, ldc)?;
            }
        }
    }
    Ok(())
}

/// Attention, part 2: the rows' latent K/V and indexer keys are stored, then (a full-indexer layer, rows past position
/// 2,047) index scores and top-k, then MLA in absorbed form in tiles of `w.tile` rows; `w.att` = the heads' values.
pub(crate) unsafe fn enq_a2(cfg: &Cfg, k: &Kern, s: &Stream, w: &Work, lw: &LayerW, rs: &RowSet, q: Option<&QLead>) -> Result<()> {
    let (rows, hid) = (rs.rows, cfg.hid as u32);
    let r = rows as u32;
    let nh = cfg.heads as u32;
    let (latw, tk) = (LATW as u32, TOPK as u32);
    let null = DevPtr(0);
    // the lane's cells, and the rows' place in the work set
    let lat = lw.lat.ptr().add::<u16>(rs.kv * LATW);
    let r0 = rs.r0;
    unsafe {
        let nq = lw.qkv.n;
        pmark(s, 0)?;
        s.launch(&k.kv_store, r, 256u32, 0, (lat, w.qkv.ptr().add::<u16>(r0 * nq + lw.kv_off), nq as u32, lw.kva_norm.ptr(), rs.cs, rs.pos, LAT_EPS))?;
        // rows below position 2,048 take every key up to their own; the rows after them the 2,048 keys of their list
        let nd = if rs.pos0 >= TOPK { 0 } else { rows.min(TOPK - rs.pos0) };
        if let Some(ix) = &lw.idx {
            let key = ix.key.ptr().add::<u16>(rs.kv * cfg.idx_dim);
            s.launch(&k.idx_store, r, 128u32, 0, (key, w.qkv.ptr().add::<u16>(r0 * nq + cfg.q_lora), nq as u32, ix.knw.ptr(), ix.knb.ptr(), rs.cs, rs.pos))?;
            let nq = (cfg.idx_heads * cfg.idx_dim) as u32;
            let ih = cfg.idx_heads as u32;
            pmark(s, 1)?;
            let mut t0 = nd;
            while t0 < rows {
                let n = (rows - t0).min(w.tile);
                let m = n as u32;
                let (cs, pos) = (rs.cs.add::<f32>(t0 * 64), rs.pos.add::<i32>(t0));
                gemm(k, s, w.qi.ptr(), w.qr.ptr().add::<u16>((r0 + t0) * cfg.q_lora), &ix.wq_b, cfg.q_lora as u32, m)?;
                s.launch(&k.idx_qprep, (ih, m), 128u32, 0, (w.iq.ptr(), w.qi.ptr(), nq, cs))?;
                s.launch(&k.gemv, (ih.div_ceil(8), m.div_ceil(8)), 256u32, 0, (w.hw.ptr(), ih, w.h.ptr().add::<u16>((r0 + t0) * hid as usize), 0u32,
                    hid, ix.wproj.ptr(), m, ih, hid))?;
                pmark(s, 2)?;
                let nk = if rs.bound_s > 0 { rs.bound_s as u32 } else if rs.bound > 0 { rs.bound as u32 } else { (rs.pos0 + t0 + n) as u32 };
                if pfa2() & 4 != 0 {
                    // the rows' queries resident, 8 key tiles a block (k2.rs glm_idx_score2k: the same products)
                    s.launch(&k.idx_score2k, (nk.div_ceil(256), m.div_ceil(2)), 128u32, IX2_SMEM, (w.isc.ptr(), w.ctx as u32, w.iq.ptr(),
                        key, w.hw.ptr(), pos, m))?;
                } else if n >= 4 {
                    s.launch(&k.idx_score4, (nk.div_ceil(32), m.div_ceil(4)), 128u32, IDX_SMEM4, (w.isc.ptr(), w.ctx as u32, w.iq.ptr(),
                        key, w.hw.ptr(), pos, m))?;
                } else {
                    s.launch(&k.idx_score1, (nk.div_ceil(32), m), 128u32, IDX_SMEM1, (w.isc.ptr(), w.ctx as u32, w.iq.ptr(), key,
                        w.hw.ptr(), pos, m))?;
                }
                pmark(s, 3)?;
                let tkf = if pfa2() & 8 != 0 { &k.topk2 } else { &k.topk };
                s.launch(tkf, m, 256u32, 0, (rs.list.add::<i32>(t0 * TOPK), w.isc.ptr(), w.ctx as u32, pos))?;
                pmark(s, 4)?;
                t0 += n;
            }
        }
        pmark(s, 1)?;
        let mut t0 = 0;
        while t0 < rows {
            let dense = t0 < nd;
            let n = (if dense { nd - t0 } else { rows - t0 }).min(w.tile);
            let m = n as u32;
            let (cs, pos) = (rs.cs.add::<f32>(t0 * 64), rs.pos.add::<i32>(t0));
            let qs = w.qs.ptr().add::<u16>((r0 + t0) * cfg.heads * 256);
            let (f, sm, mt) = if n <= 16 { (&k.bgemm_b1, BGEMM_SMEM1, 16u32) } else { (&k.bgemm_b4, BGEMM_SMEM4, 64u32) };
            // q' = W_k^T q_nope per head, and the rotated dims (a q split: this card's heads, then the helpers' q' rows)
            let (h0, h1) = q.map_or((0, cfg.heads), |q| (q.h0, q.h1));
            let nhl = (h1 - h0) as u32;
            // W_k^T of the heads h0 .. h1 where they live (one launch a part)
            for p in lw.qparts.iter().filter(|p| p.h1 > h0 && p.h0 < h1) {
                let (a, b) = (p.h0.max(h0), p.h1.min(h1));
                s.launch(f, (16u32, m.div_ceil(mt), (b - a) as u32), 128u32, sm, (w.qp.ptr().add::<u16>(a * LATW), qs.add::<u16>(a * 256),
                    p.wkt.add::<u16>((a - p.h0) * 512 * 192), null, m, 512u32, 192u32, nh * 256, 192u32, nh * latw, 256u32, 512u32 * 192, latw, 0u32))?;
            }
            s.launch(&k.qrope, (nhl, m), 32u32, 0, (w.qp.ptr().add::<u16>(h0 * LATW), qs.add::<u16>(h0 * 256), nh * 256, cs))?;
            if let Some(q) = q {
                for &f in &q.waits {
                    flag_wait(k, s, q.kflag, f, 1)?;
                }
                for &(src, a, b, staged) in &q.pulls {
                    let words = ((b - a) * LATW / 2) as u32;
                    let ld = (cfg.heads * LATW / 2) as u32;
                    if staged && !q.kcopy {
                        for i in 0..n {
                            let o = ((r0 + t0 + i) * cfg.heads + a) * LATW;
                            s.memcpy_htod(w.qp.ptr().add::<u16>((i * cfg.heads + a) * LATW), std::slice::from_raw_parts((src.0 as *const u16).add(o), (b - a) * LATW))?;
                        }
                    } else {
                        s.launch(&k.cp2d, (words.div_ceil(1024), m), 256u32, 0, (w.qp.ptr().add::<u16>(a * LATW), ld,
                            src.add::<u16>(((r0 + t0) * cfg.heads + a) * LATW), ld, words))?;
                    }
                }
            }
            pmark(s, 5)?;
            if dense {
                let nk = if rs.bound > 0 { rs.bound as u32 } else { (rs.pos0 + t0 + n) as u32 };
                let (nk32, kpad) = (nk.next_multiple_of(32), nk.next_multiple_of(64));
                s.launch(&k.bgemm_f4, (nk32 / 32, m, 1u32), 128u32, BGEMM_SMEM4, (w.sc.ptr(), w.qp.ptr(), lat, null, m * nh, nk32,
                    latw, latw, latw, tk, 0u32, 0u32, 0u32, 0u32))?;
                pmark(s, 6)?;
                s.launch(&k.attn_sm, (nh, m), 256u32, 0, (w.pr.ptr(), w.sc.ptr(), tk, pos, kpad, 0.0625f32))?;
                pmark(s, 7)?;
                s.launch(&k.attn_out, (16u32, m, 1u32), 128u32, ATTN_OUT_SMEM, (w.o.ptr(), w.pr.ptr(), lat, null, m * nh, nk, kpad, tk,
                    512u32, 0u32, 0u32, 0u32))?;
            } else {
                let list = rs.list.add::<i32>(t0 * TOPK);
                if pfa2_on() {
                    // the query in registers, 512 keys a block (k2.rs glm_attn_sc2: the same products)
                    s.launch(&k.attn_sc2, (tk / 512, 1u32, m), 128u32, 3 * 32 * 144, (w.sc.ptr(), w.qp.ptr(), lat, list, tk, nh * latw, nh * tk, tk))?;
                } else {
                    s.launch(&k.bgemm_f4, (tk / 32, 1u32, m), 128u32, BGEMM_SMEM4, (w.sc.ptr(), w.qp.ptr(), lat, list, nh, tk, latw, latw,
                        latw, tk, nh * latw, 0u32, nh * tk, tk))?;
                }
                pmark(s, 6)?;
                s.launch(&k.attn_sm, (nh, m), 256u32, 0, (w.pr.ptr(), w.sc.ptr(), tk, pos, tk, 0.0625f32))?;
                pmark(s, 7)?;
                if pfa2() & 2 != 0 {
                    s.launch(&k.attn_out2, (8u32, 1u32, m), 128u32, AO2_SMEM, (w.o.ptr(), w.pr.ptr(), lat, list, nh, tk, tk, tk, 512u32,
                        nh * 512, nh * tk, tk))?;
                } else {
                    s.launch(&k.attn_out, (16u32, 1u32, m), 128u32, ATTN_OUT_SMEM, (w.o.ptr(), w.pr.ptr(), lat, list, nh, tk, tk, tk, 512u32,
                        nh * 512, nh * tk, tk))?;
                }
            }
            pmark(s, 8)?;
            // v = W_v o per head
            s.launch(f, (8u32, m.div_ceil(mt), nh), 128u32, sm, (w.att.ptr().add::<u16>((r0 + t0) * cfg.heads * cfg.vdim), w.o.ptr(), lw.wv.ptr(), null,
                m, 256u32, 512u32, nh * 512, 512u32, nh * 256, 512u32, 256u32 * 512, 256u32, 0u32))?;
            pmark(s, 9)?;
            t0 += n;
        }
    }
    Ok(())
}

/// The work set of a card: the prompt path's, or the decode step's of a row group.
pub(crate) fn wk(c: &Card, ws: Wsel) -> &Work {
    match ws {
        Wsel::Pf => &c.pf.as_ref().unwrap().w,
        Wsel::G(0) => &c.w,
        Wsel::G(g) => &c.wg[g - 1],
        Wsel::M => &c.mtp.as_ref().expect("the card holds no MTP layer").w,
    }
}

/// Attention, part 3 on the layer's card `ci` (dense): o_proj, residual (`w.x1`) and the post-attention norm (`w.h2`).
/// o_proj is split by output rows ([`Tp`]): the attention output is offered to the helpers (pinned staging for the
/// links without peer copies, then the go flag), this card computes its own rows, waits for the helpers' done flags
/// and takes the staged rows. `w.ao` holds the slices one after the other ([rows][n_j] each), `glm_add_sl` reads them.
/// `cap` (a step captured into a graph, where peer copies cannot go): a peer helper keeps its rows and `glm_add_sl`
/// reads them from that card's memory.
pub(crate) unsafe fn enq_a3(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, li: usize, rs: &RowSet, ws: Wsel, gp: Gp, cap: bool)
    -> Result<()> {
    unsafe { enq_a3_s(cfg, cards, tp, p2p, ci, li, rs, ws, gp, cap, false) }
}
/// [`enq_a3`] on the card's second stream when `alt` (MTP rows beside a started pass; the MTP layer has no o_proj helpers).
pub(crate) unsafe fn enq_a3_s(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, li: usize, rs: &RowSet, ws: Wsel, gp: Gp, cap: bool,
    alt: bool) -> Result<()> {
    let card = &cards[ci];
    let (k, s, w, lw) = (&card.k, if alt { &card.s2 } else { &card.s }, wk(card, ws), lay(card, li));
    let (rows, hid, ka) = (rs.rows, cfg.hid, cfg.heads * cfg.vdim);
    let r = rows as u32;
    let sp = &tp.osplit[lw.l];
    let helpers = sp.len() > 1;
    unsafe {
        if helpers {
            if sp.iter().any(|x| x.0 != ci && !p2p[ci][x.0]) {
                st_dtoh(k, s, (tp.att.dev().0 as *mut u16).add(gp.a * ka), w.att.ptr(), rows * ka)?;
            }
            flag_set(k, s, tp.kflag, tp.go(gp.g, lw.l), 1)?;
        }
        let me = sp.iter().find(|x| x.0 == ci).context("row split without the layer's card")?;
        gemm_ld(k, s, w.ao.ptr().add::<u16>(rows * me.1), w.att.ptr(), &lw.o, ka as u32, r, (me.2 - me.1) as u32)?;
        if helpers {
            for x in sp.iter().filter(|x| x.0 != ci) {
                flag_wait(k, s, tp.kflag, tp.done(gp.g, lw.l, x.0), 1)?;
            }
            // the staged rows, neighbouring slices in one copy
            let staged = |x: &(usize, usize, usize)| x.0 != ci && !p2p[x.0][ci];
            let mut i = 0;
            while i < sp.len() {
                if !staged(&sp[i]) {
                    i += 1;
                    continue;
                }
                let a = sp[i].1;
                let mut b = sp[i].2;
                i += 1;
                while i < sp.len() && staged(&sp[i]) {
                    b = sp[i].2;
                    i += 1;
                }
                st_htod(k, s, w.ao.ptr().add::<u16>(rows * a), (tp.ao.dev().0 as *const u16).add(gp.a * hid + rows * a), rows * (b - a))?;
            }
        }
        let c = |i: usize| sp.get(i).map_or(hid, |x| x.1) as u32;
        let b = |i: usize| match sp.get(i) {
            Some(x) if cap && x.0 != ci && p2p[x.0][ci] => wk(&cards[x.0], ws).ao.ptr(),
            Some(x) => w.ao.ptr().add::<u16>(rows * x.1),
            None => w.ao.ptr(),
        };
        s.launch(&k.add_sl, g256(rows * hid), 256u32, 0, (w.x1.ptr(), rs.x, b(0), b(1), b(2), b(3), r, hid as u32, c(1), c(2), c(3)))?;
        // GLM_ROUTE3: the post norm runs inside glm_route3 (enq_route3)
        if alt || !route3_for(cfg, ws, rows, lw) {
            rms(k, s, w.h2.ptr(), w.x1.ptr(), lw.post_norm.ptr(), r, hid as u32, cfg.eps)?;
        }
    }
    Ok(())
}

/// Card `j`'s rows of o_proj for layer `li` of card `ci`, on card j's stream (its context is current): wait for the go
/// flag, take the attention output (peer copy or the pinned staging), GEMM into `w.ao`, send the rows to the layer's
/// card (peer copy into its slice of `ao`, or the pinned staging), raise the done flag. Uses card j's `att` and `ao`,
/// which are idle while another card's layer runs.
/// `cap` (graph capture): the attention output is read from the layer's card by a kernel, the rows stay here.
pub(crate) unsafe fn enq_o_help(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, li: usize, j: usize, rows: usize, ws: Wsel,
    gp: Gp, cap: bool) -> Result<()> {
    unsafe { enq_o_help_s(cfg, cards, tp, p2p, ci, li, j, rows, ws, gp, cap, false) }
}
/// [`enq_o_help`] on the helper card's second stream when `alt` (GLM_FILL_B2: group B's helps for card 0's layers).
pub(crate) unsafe fn enq_o_help_s(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, li: usize, j: usize, rows: usize, ws: Wsel,
    gp: Gp, cap: bool, alt: bool) -> Result<()> {
    let lead = &cards[ci];
    let l = lay(lead, li).l;
    let Some(x) = tp.osplit[l].iter().find(|x| x.0 == j) else { return Ok(()) };
    let c = &cards[j];
    let (s, w, lwk) = (if alt { &c.s2 } else { &c.s }, wk(c, ws), wk(lead, ws));
    let f = c.osl[l].as_ref().context("a card without its o_proj rows")?;
    let ka = cfg.heads * cfg.vdim;
    let n = x.2 - x.1;
    unsafe {
        // the q split: this card's heads' q' rows of the step (q_a's normed rows from the layer's card by a peer read)
        if let Some(&(_, h0, h1)) = tp.qs(l, ws).and_then(|sp| sp.iter().find(|y| y.0 == j)) {
            let (f, wkt) = c.qsl[l].as_ref().context("a card without its q split slices")?;
            let (ql, nh) = (cfg.q_lora, (h1 - h0) as u32);
            let m = rows as u32;
            flag_wait(&c.k, s, tp.kflag, tp.qgo(gp.g, l), 1)?;
            let staged = !(p2p[ci][j] && p2p[j][ci]);
            let kcopy = qs_kcopy();
            if staged && kcopy {
                let nw = (rows * ql / 2) as u32;
                s.launch(&c.k.cp16, nw.div_ceil(1024), 256u32, 0, (w.qr.ptr(), DevPtr(tp.qr_h.dev().0 + (gp.a * ql * 2) as u64), nw))?;
            } else if staged {
                s.memcpy_htod(w.qr.ptr(), std::slice::from_raw_parts((tp.qr_h.dev().0 as *const u16).add(gp.a * ql), rows * ql))?;
            } else {
                let nw = (rows * ql / 2) as u32;
                s.launch(&c.k.cp16, nw.div_ceil(1024), 256u32, 0, (w.qr.ptr(), lwk.qr.ptr(), nw))?;
            }
            gemm_ld(&c.k, s, w.qs.ptr(), w.qr.ptr(), f, ql as u32, m, nh * 256)?;
            let (bf, sm, mt) = if rows <= 16 { (&c.k.bgemm_b1, BGEMM_SMEM1, 16u32) } else { (&c.k.bgemm_b4, BGEMM_SMEM4, 64u32) };
            let (latw, nha) = (LATW as u32, cfg.heads as u32);
            s.launch(bf, (16u32, m.div_ceil(mt), nh), 128u32, sm, (w.qp.ptr().add::<u16>(h0 * LATW), w.qs.ptr(), wkt.ptr(), DevPtr(0), m, 512u32, 192u32,
                nh * 256, 192u32, nha * latw, 256u32, 512u32 * 192, latw, 0u32))?;
            // the row positions: this card's copy of the step's rows (every step puts them on every card first)
            let cs = w.cs.ptr();
            s.launch(&c.k.qrope, (nh, m), 32u32, 0, (w.qp.ptr().add::<u16>(h0 * LATW), w.qs.ptr(), nh * 256, cs))?;
            if staged && kcopy {
                let words = ((h1 - h0) * LATW / 2) as u32;
                let ld = (cfg.heads * LATW / 2) as u32;
                s.launch(&c.k.cp2d, (words.div_ceil(1024), rows as u32), 256u32, 0, (DevPtr(tp.qp_h.dev().0 + (((gp.a * cfg.heads) + h0) * LATW * 2) as u64), ld,
                    w.qp.ptr().add::<u16>(h0 * LATW), ld, words))?;
            } else if staged {
                for i in 0..rows {
                    let o = ((gp.a + i) * cfg.heads + h0) * LATW;
                    s.memcpy_dtoh(std::slice::from_raw_parts_mut((tp.qp_h.dev().0 as *mut u16).add(o), (h1 - h0) * LATW),
                        w.qp.ptr().add::<u16>((i * cfg.heads + h0) * LATW))?;
                }
            }
            flag_set(&c.k, s, tp.kflag, tp.qdone(gp.g, l, j), 1)?;
        }
        flag_wait(&c.k, s, tp.kflag, tp.go(gp.g, l), 1)?;
        if p2p[ci][j] && cap {
            let nw = (rows * ka / 2) as u32;
            s.launch(&c.k.cp16, nw.div_ceil(1024), 256u32, 0, (w.att.ptr(), lwk.att.ptr(), nw))?;
        } else if p2p[ci][j] {
            c.ctx.copy_peer(w.att.ptr(), &lead.ctx, lwk.att.ptr(), rows * ka * 2, s)?;
        } else {
            st_htod(&c.k, s, w.att.ptr(), (tp.att.dev().0 as *const u16).add(gp.a * ka), rows * ka)?;
        }
        gemm_ld(&c.k, s, w.ao.ptr(), w.att.ptr(), f, ka as u32, rows as u32, n as u32)?;
        if p2p[j][ci] && cap {
        } else if p2p[j][ci] {
            lead.ctx.copy_peer(lwk.ao.ptr().add::<u16>(rows * x.1), &c.ctx, w.ao.ptr(), rows * n * 2, s)?;
        } else {
            st_dtoh(&c.k, s, (tp.ao.dev().0 as *mut u16).add(gp.a * cfg.hid + rows * x.1), w.ao.ptr(), rows * n)?;
        }
        flag_set(&c.k, s, tp.kflag, tp.done(gp.g, l, j), 1)?;
    }
    Ok(())
}

/// This card's vocabulary rows of the head from `w.hn`, each row's logits copied to the host.
pub(crate) unsafe fn enq_head_rows(cfg: &Cfg, card: &Card, tp: &Tp, j: usize, ws: Wsel, rows: usize, logits: *mut f32) -> Result<()> {
    unsafe { enq_head_rows_s(cfg, card, &card.s, tp, j, ws, rows, logits) }
}
/// [`enq_head_rows`] on the stream `s`.
pub(crate) unsafe fn enq_head_rows_s(cfg: &Cfg, card: &Card, s: &Stream, tp: &Tp, j: usize, ws: Wsel, rows: usize, logits: *mut f32) -> Result<()> {
    let (v0, v1) = tp.hsplit[j];
    if v1 == v0 {
        return Ok(());
    }
    let w = wk(card, ws);
    let lm = card.hsl.as_ref().context("a card without its head rows")?;
    let (nv, v, hid) = ((v1 - v0) as u32, cfg.vocab, cfg.hid as u32);
    unsafe {
        s.launch(&card.k.gemv, nv.div_ceil(8), 256u32, 0, (w.logits.ptr().add::<f32>(v0), v as u32, w.hn.ptr(), 1u32, hid, lm.ptr(), rows as u32, nv, hid))?;
        for r in 0..rows {
            st_dtoh(&card.k, s, logits.add(r * v + v0), w.logits.ptr().add::<f32>(r * v + v0), v1 - v0)?;
        }
    }
    Ok(())
}

/// The head on the last card `j`: final norm of the rows at `x`, the normed rows to the pinned staging and the go flag
/// for the other cards, then this card's vocabulary rows.
pub(crate) unsafe fn enq_head_lead(cfg: &Cfg, card: &Card, tp: &Tp, j: usize, ws: Wsel, gp: Gp, x: DevPtr, rows: usize, logits: *mut f32) -> Result<()> {
    let (s, w) = (&card.s, wk(card, ws));
    let norm = card.head.as_ref().context("the last card has no final norm")?;
    let hid = cfg.hid;
    unsafe {
        s.launch(&card.k.rms, rows as u32, 256u32, 0, (w.hn.ptr(), 1u32, hid as u32, x, hid as u32, norm.ptr(), hid as u32, cfg.eps))?;
        if (0..tp.hsplit.len()).any(|i| i != j && tp.head_rows(i) > 0) {
            st_dtoh(&card.k, s, (tp.hn.dev().0 as *mut f32).add(gp.a * hid), w.hn.ptr(), rows * hid)?;
            flag_set(&card.k, s, tp.kflag, tp.hgo(gp.g), 1)?;
        }
        enq_head_rows(cfg, card, tp, j, ws, rows, logits)
    }
}

/// Card `j`'s vocabulary rows for row group `gp` of a step whose head is on another card (card j's context is current):
/// waits for the group's go flag, takes the normed rows from the pinned staging.
pub(crate) unsafe fn enq_head_help(cfg: &Cfg, c: &Card, tp: &Tp, j: usize, gp: Gp, rows: usize, logits: *mut f32) -> Result<()> {
    unsafe { enq_head_help_s(cfg, c, &c.s, tp, j, gp, Wsel::G(gp.g), rows, logits) }
}
/// [`enq_head_help`] on the stream `s` with the work set `ws` (MTP rows beside a started pass: the second stream, the card's
/// group-0 head buffers, which a pass uses only at its end).
pub(crate) unsafe fn enq_head_help_s(cfg: &Cfg, c: &Card, s: &Stream, tp: &Tp, j: usize, gp: Gp, ws: Wsel, rows: usize, logits: *mut f32) -> Result<()> {
    if tp.head_rows(j) == 0 {
        return Ok(());
    }
    unsafe {
        flag_wait(&c.k, s, tp.kflag, tp.hgo(gp.g), 1)?;
        st_htod(&c.k, s, wk(c, ws).hn.ptr(), (tp.hn.dev().0 as *const f32).add(gp.a * cfg.hid), rows * cfg.hid)?;
        enq_head_rows_s(cfg, c, s, tp, j, ws, rows, logits)
    }
}

/// Card `j`'s part of a step whose layers run on card `ci`, on card j's stream: its o_proj rows of every layer of
/// card ci, then (`head`) its vocabulary rows.
pub(crate) unsafe fn enq_help_seg(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, j: usize, rows: usize, ws: Wsel, head: bool,
    logits: *mut f32, cap: bool) -> Result<()> {
    unsafe {
        for li in 0..cards[ci].layers.len() {
            enq_o_help(cfg, cards, tp, p2p, ci, li, j, rows, ws, Gp::default(), cap)?;
        }
        if head && tp.head_rows(j) > 0 {
            enq_head_help(cfg, &cards[j], tp, j, Gp::default(), rows, logits)?;
        }
    }
    Ok(())
}

/// GLM_DENSE_JOIN: the dense FFN of `card`'s layer index `li` for both row groups of a pipelined step in one call. Group B's
/// residual rows (x1) and normed rows (h2) go after group A's in A's work set, enq_dense runs na + nb rows there, B's rows of
/// the result go back to B's x. Every kernel takes a row's values from that row alone (contract K2), so each row gets the bits
/// of its own group's call. On the card's main stream, after both groups' attention of the layer (the caller's item order).
pub(crate) unsafe fn enq_dense_join(cfg: &Cfg, card: &Card, li: usize, na: usize, nb: usize) -> Result<()> {
    let (wa, wb, lw) = (&card.w, card.wg.first().context("GLM_DENSE_JOIN: no work set of group B")?, lay(card, li));
    let (hid, s) = (cfg.hid, &card.s);
    if na + nb > wa.rows {
        bail!("GLM_DENSE_JOIN: {na} + {nb} rows over group A's work set of {}", wa.rows);
    }
    let Mlp::Dense { gate, up, down } = &lw.mlp else { bail!("GLM_DENSE_JOIN: layer {} is not dense", lw.l) };
    unsafe {
        s.memcpy_dtod(wa.x1.ptr().add::<u16>(na * hid), wb.x1.ptr(), nb * hid * 2)?;
        s.memcpy_dtod(wa.h2.ptr().add::<u16>(na * hid), wb.h2.ptr(), nb * hid * 2)?;
        enq_dense(cfg, &card.k, s, wa, gate, up, down, na + nb, wa.x.ptr())?;
        s.memcpy_dtod(wb.x.ptr(), wa.x.ptr().add::<u16>(na * hid), nb * hid * 2)?;
    }
    Ok(())
}

/// The FFN of a dense layer: `out` = x1 + down(silu(gate h2) * up h2).
pub(crate) unsafe fn enq_dense(cfg: &Cfg, k: &Kern, s: &Stream, w: &Work, gate: &Fp8, up: &Fp8, down: &Fp8, rows: usize, out: DevPtr)
    -> Result<()> {
    let (r, hid, n) = (rows as u32, cfg.hid as u32, cfg.inter as u32);
    unsafe {
        gemm(k, s, w.g.ptr(), w.h2.ptr(), gate, hid, r)?;
        gemm(k, s, w.u.ptr(), w.h2.ptr(), up, hid, r)?;
        s.launch(&k.silu_mul, g256(rows * n as usize), 256u32, 0, (w.mid.ptr(), w.g.ptr(), w.u.ptr(), r * n))?;
        gemm(k, s, w.ys.ptr(), w.mid.ptr(), down, n, r)?;
        s.launch(&k.add, g256(rows * hid as usize), 256u32, 0, (out, w.x1.ptr(), w.ys.ptr(), r * hid))?;
    }
    Ok(())
}

/// Router picks (`w.ids`, `w.wts`, `w.mrg`) and the int8 activation records of h2 at `xa`.
pub(crate) unsafe fn enq_router(cfg: &Cfg, k: &Kern, glmt: &Glmt, s: &Stream, w: &Work, rgate: DevPtr, bias: DevPtr, rows: usize, xa: DevPtr)
    -> Result<()> {
    let (r, hid, ne) = (rows as u32, cfg.hid as u32, cfg.n_exp as u32);
    unsafe {
        s.launch(&k.gemv, (ne.div_ceil(8), r.div_ceil(8)), 256u32, 0, (w.rl.ptr(), ne, w.h2.ptr(), 0u32, hid, rgate, r, ne, hid))?;
        s.launch(&k.router_pick, r, 256u32, 0, (w.ids.ptr(), w.wts.ptr(), w.rl.ptr(), ne, bias, cfg.scaling, w.mrg.ptr()))?;
        s.launch(&k.b2f, g256(rows * hid as usize), 256u32, 0, (w.xf.ptr(), w.h2.ptr(), r * hid))?;
        glmt.quantize_to(s, xa, w.xf.ptr(), hid, r)?;
    }
    Ok(())
}

/// GLM_ROUTE3=1: decode MoE layers of 1-2 rows (row-group work sets, not the MTP layer's) run the post norm, router logits,
/// pick and activation record as one glm_route3 launch; enq_a3 then leaves the post norm out. GLM_ROUTE3=2: the same kernel
/// also writes the picks and the record into the CPU lane's mailbox and sets the layer's ready flag (no copies, no flag
/// launch; not in dump steps). Default 0.
static ROUTE3: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);
pub(crate) fn route3_mode() -> u8 {
    let v = ROUTE3.load(Ordering::Relaxed);
    if v == 255 {
        let m = std::env::var("GLM_ROUTE3").ok().and_then(|v| v.parse::<u8>().ok()).filter(|&m| m <= 2).unwrap_or(0);
        ROUTE3.store(m, Ordering::Relaxed);
        m
    } else {
        v
    }
}
pub(crate) fn route3_for(cfg: &Cfg, ws: Wsel, rows: usize, lw: &LayerW) -> bool {
    route3_mode() > 0 && matches!(ws, Wsel::G(_)) && (1..=2).contains(&rows) && cfg.n_exp == 256 && cfg.hid <= 8192 && cfg.hid % 8 == 0
        && cfg.hid % 256 == 0 && matches!(lw.mlp, Mlp::Moe { .. })
}
/// enq_router with the post norm in front, as one glm_route3 launch: norm -> w.h2, logits -> w.rl, picks -> w.ids / wts / mrg,
/// the activation record -> `xa` (as enq_router's b2f + actq make it). `mb`: (mailbox record, mailbox picks, ready flag, flag
/// value) for the CPU lane, written by the kernel (GLM_ROUTE3=2).
pub(crate) unsafe fn enq_route3(cfg: &Cfg, k: &Kern, s: &Stream, w: &Work, norm: DevPtr, rgate: DevPtr, bias: DevPtr, rows: usize,
    xa: DevPtr, mb: Option<(DevPtr, DevPtr, DevPtr, u32)>) -> Result<()> {
    let (r, hid, ne) = (rows as u32, cfg.hid as u32, cfg.n_exp as u32);
    let (xah, idh, flag, fv) = mb.unwrap_or((DevPtr(0), DevPtr(0), DevPtr(0), 0));
    // glm_route3's shared row buffer holds 2 rows of <= 8,192; one block a superblock of 256; the pick is one thread an expert
    if !(1..=2).contains(&rows) || hid > 8192 || hid % 256 != 0 || ne != 256 {
        bail!("glm_route3: {rows} rows, dim {hid}, {ne} experts (needs 1-2 rows, dim <= 8,192 and a multiple of 256, 256 experts)");
    }
    unsafe {
        s.launch(&k.route3, ne / 8, 256u32, 0, (w.h2.ptr(), w.x1.ptr(), norm, hid, cfg.eps, w.rl.ptr(), rgate, ne, w.ids.ptr(),
            w.wts.ptr(), bias, cfg.scaling, w.mrg.ptr(), w.rcnt.ptr(), r, xa, xah, idh, flag, fv))?;
    }
    Ok(())
}

/// The shared expert: `w.ys`.
/// The shared expert of `rows` rows. With GLM_SGU=1 and a decode work set: gate and up as one GEMM over the joined
/// rows (`sgu`), the same products.
pub(crate) unsafe fn enq_shared(cfg: &Cfg, k: &Kern, s: &Stream, w: &Work, sgu: &Fp8, sg: &Fp8, su: &Fp8, sd: &Fp8, rows: usize) -> Result<()> {
    let (r, hid, n) = (rows as u32, cfg.hid as u32, cfg.moe_inter as u32);
    unsafe {
        if sgu_on() && sgu.n == 2 * n as usize && w.gu.len() >= rows * 2 * n as usize && rows <= 16 {
            gemm(k, s, w.gu.ptr(), w.h2.ptr(), sgu, hid, r)?;
            s.launch(&k.silu_mul2, g256(rows * n as usize), 256u32, 0, (w.mid.ptr(), w.gu.ptr(), r, n))?;
        } else {
            gemm(k, s, w.g.ptr(), w.h2.ptr(), sg, hid, r)?;
            gemm(k, s, w.u.ptr(), w.h2.ptr(), su, hid, r)?;
            s.launch(&k.silu_mul, g256(rows * n as usize), 256u32, 0, (w.mid.ptr(), w.g.ptr(), w.u.ptr(), r * n))?;
        }
        gemm(k, s, w.ys.ptr(), w.mid.ptr(), sd, n, r)?;
    }
    Ok(())
}
/// GLM_SIDE2=1: decode MoE layers run the card experts on a third stream beside the shared expert (default off).
static SIDE2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
pub(crate) fn side2_on() -> bool {
    let v = SIDE2.load(Ordering::Relaxed);
    if v == 2 {
        let on = std::env::var("GLM_SIDE2").is_ok_and(|v| v == "1");
        SIDE2.store(on as u8, Ordering::Relaxed);
        on
    } else {
        v == 1
    }
}
/// GLM_SGU=1: the shared expert's gate | up as one GEMM in decode steps (default off until the window's bit checks).
static PFA2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);
/// GLM_PFA2 (bit mask, default 0): 1 = MLA scores of rows past 2,048 keys by glm_attn_sc2 (the query in registers), 2 = the
/// MLA output of those rows by glm_attn_out2 (64 dims a block), 4 = indexer scores by glm_idx_score2k (queries resident),
/// 8 = top-k by glm_topk2 (8-bit radix passes). The same bits / lists either way.
pub(crate) fn pfa2() -> u8 {
    let v = PFA2.load(Ordering::Relaxed);
    if v == 255 {
        let m = std::env::var("GLM_PFA2").ok().and_then(|v| v.parse::<u8>().ok()).unwrap_or(0) & 15;
        PFA2.store(m, Ordering::Relaxed);
        m
    } else {
        v
    }
}
pub(crate) fn pfa2_on() -> bool {
    pfa2() & 1 != 0
}
static SGU: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
pub(crate) fn sgu_on() -> bool {
    let v = SGU.load(Ordering::Relaxed);
    if v == 2 {
        let on = std::env::var("GLM_SGU").is_ok_and(|v| v == "1");
        SGU.store(on as u8, Ordering::Relaxed);
        on
    } else {
        v == 1
    }
}

/// Enqueue one layer of a decode step (`rows` rows at pos0 .., one lane) on the card's stream.
pub(crate) unsafe fn enqueue_layer(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, li: usize, rows: usize, pos0: usize, hp: &Hp,
    topk_slot: Option<usize>, o: &EnqOpt) -> Result<()> {
    let run = [Run { r0: 0, n: rows, pos0, kv: o.kv, bound: o.bound, bound_s: 0 }];
    unsafe {
        enq_pre(cfg, cards, tp, p2p, ci, li, Gp::default(), rows, &run, hp, topk_slot, o)?;
        enq_post(cfg, &cards[ci], tp, li, Gp::default(), rows, hp, o)
    }
}

/// The first part of a layer for row group `gp` (`rows` rows, the lanes' runs `runs` in row order): attention (o_proj
/// with its helpers), then the dense FFN, or router, the picks and int8 x to the mailbox, the ready flag, shared expert
/// and this card's picks. The group's work set and card-expert buffers; `hp` = the group's host addresses.
pub(crate) unsafe fn enq_pre(cfg: &Cfg, cards: &[Card], tp: &Tp, p2p: &[Vec<bool>], ci: usize, li: usize, gp: Gp, rows: usize, runs: &[Run], hp: &Hp,
    topk_slot: Option<usize>, o: &EnqOpt) -> Result<()> {
    let card = &cards[ci];
    let ws = if o.mtp { Wsel::M } else { Wsel::G(gp.g) };
    let gws = if o.mtp { &card.mtp.as_ref().context("no MTP layer")?.gws } else { gw(card, gp.g) };
    let (k, s, w, lw) = (&card.k, if o.alt { &card.s2 } else { &card.s }, wk(card, ws), lay(card, li));
    let l = lw.l;
    let r = rows as u32;
    let hid = cfg.hid as u32;
    let rs = RowSet { x: w.x.ptr(), pos: w.pos.ptr(), cs: w.cs.ptr(), list: w.list.ptr(), rows, pos0: runs[0].pos0, bound: 0, bound_s: 0, r0: 0,
        kv: runs[0].kv };
    let mark = |i: usize| -> Result<()> {
        if let Some(e) = o.ev {
            s.record(&e[i])?;
        }
        Ok(())
    };
    let ql = tp.qs(l, ws).map(|sp| {
        let me = sp.iter().find(|x| x.0 == ci).copied().unwrap_or((ci, 0, cfg.heads));
        QLead { go: tp.qgo(gp.g, l), kflag: tp.kflag, h0: me.1, h1: me.2,
            waits: sp.iter().filter(|x| x.0 != ci).map(|x| tp.qdone(gp.g, l, x.0)).collect(),
            pulls: sp.iter().filter(|x| x.0 != ci).map(|x| {
                let st = !(p2p[ci][x.0] && p2p[x.0][ci]);
                (if st { DevPtr(tp.qp_h.dev().0 + (gp.a * cfg.heads * LATW * 2) as u64) } else { wk(&cards[x.0], ws).qp.ptr() }, x.1, x.2, st)
            }).collect(),
            kcopy: qs_kcopy(),
            stage_qr: if sp.iter().any(|x| x.0 != ci && !(p2p[ci][x.0] && p2p[x.0][ci])) { Some(DevPtr(tp.qr_h.dev().0 + (gp.a * cfg.q_lora * 2) as u64)) } else { None } }
    });
    unsafe {
        mark(0)?;
        enq_a1(cfg, k, s, w, lw, &rs, ql.as_ref())?;
        for u in runs {
            let ru = RowSet { x: w.x.ptr().add::<u16>(u.r0 * cfg.hid), pos: w.pos.ptr().add::<i32>(u.r0), cs: w.cs.ptr().add::<f32>(u.r0 * 64),
                list: w.list.ptr().add::<i32>(u.r0 * TOPK), rows: u.n, pos0: u.pos0, bound: u.bound, bound_s: u.bound_s, r0: u.r0, kv: u.kv };
            enq_a2(cfg, k, s, w, lw, &ru, ql.as_ref())?;
        }
        if let (Some(slot), true) = (topk_slot, o.dump && lw.idx.is_some() && runs.iter().any(|u| u.pos0 + u.n > TOPK)) {
            s.memcpy_dtoh(std::slice::from_raw_parts_mut(hp.lists.add(slot * RMAX * TOPK), rows * TOPK), w.list.ptr())?;
        }
        enq_a3_s(cfg, cards, tp, p2p, ci, li, &rs, ws, gp, o.cap, o.alt)?;
        mark(1)?;
        match &lw.mlp {
            Mlp::Dense { gate, up, down } => {
                if !o.noffn {
                    enq_dense(cfg, k, s, w, gate, up, down, rows, w.x.ptr())?
                }
            }
            Mlp::Moe { rgate, bias, sgu, sg, su, sd, desc, .. } => {
                let r3 = route3_for(cfg, ws, rows, lw);
                let r3mb = r3 && route3_mode() == 2 && !o.dump;
                if r3 {
                    let mb = r3mb.then(|| (DevPtr(hp.mb_xa as u64), DevPtr(hp.mb_ids as u64), hp.flags.add::<u32>(fi(l)), r));
                    enq_route3(cfg, k, s, w, lw.post_norm.ptr(), rgate.ptr(), bias.ptr(), rows, gws.xa.ptr(), mb)?;
                } else {
                    enq_router(cfg, k, &card.glmt, s, w, rgate.ptr(), bias.ptr(), rows, gws.xa.ptr())?;
                }
                // hand the picks and the int8 x to the CPU lane
                let nxa = rows * fe_glmt::act_ld(hid as usize);
                let kcp = o.kcp && nxa % 16 == 0;
                // GLM_ROUTE3=2: glm_route3 wrote the picks, the record and the flag itself
                if !r3mb {
                    if kcp {
                        s.launch(&k.cp16, 1u32, 256u32, 0, (DevPtr(hp.mb_ids as u64), w.ids.ptr(), r * 8))?;
                    } else {
                        s.memcpy_dtoh(std::slice::from_raw_parts_mut(hp.mb_ids, rows * 8), w.ids.ptr())?;
                    }
                    if o.dump {
                        s.memcpy_dtoh(std::slice::from_raw_parts_mut(hp.mb_w, rows * 8), w.wts.ptr())?;
                        s.memcpy_dtoh(std::slice::from_raw_parts_mut(hp.mb_m, rows), w.mrg.ptr())?;
                    }
                    if kcp {
                        let nw = (nxa / 4) as u32;
                        s.launch(&k.cp16, nw.div_ceil(1024), 256u32, 0, (DevPtr(hp.mb_xa as u64), gws.xa.ptr(), nw))?;
                    } else {
                        s.memcpy_dtoh(std::slice::from_raw_parts_mut(hp.mb_xa, nxa), gws.xa.ptr())?;
                    }
                    flag_set(k, s, tp.kflag, hp.flags.add::<u32>(fi(l)), r)?;
                }
                mark(2)?;
                // shared expert and this card's picks (o.side: on the side stream, joined again in enq_post)
                let ss = if o.side {
                    s.record(&card.evf[gp.g])?;
                    card.s2.wait(&card.evf[gp.g])?;
                    &card.s2
                } else {
                    s
                };
                // GLM_SIDE2=1 (with o.side): the card experts on a stream of their own, concurrent with the shared expert (separate
                // buffers: w.h2 / gu / mid / ys against gws.xa / hf / ha / y; the same kernels on the same inputs: same bits)
                let s2x = o.side && side2_on();
                let se = if s2x {
                    card.s3.wait(&card.evf[gp.g])?;
                    &card.s3
                } else {
                    ss
                };
                if s2x {
                    card.glmt.experts(se, gws, desc.ptr(), w.ids.ptr(), r * 8, 8, r)?;
                }
                enq_shared(cfg, k, ss, w, sgu, sg, su, sd, rows)?;
                if !s2x {
                    card.glmt.experts(se, gws, desc.ptr(), w.ids.ptr(), r * 8, 8, r)?;
                }
                if o.side {
                    card.s2.record(&card.evj[gp.g])?;
                }
                if s2x {
                    card.s3.record(&card.evk[gp.g])?;
                }
                mark(3)?;
            }
        }
    }
    Ok(())
}

/// The second part of a layer for row group `gp`: (MoE) wait for the CPU's done flag, the weighted sum; the dump copy.
pub(crate) unsafe fn enq_post(cfg: &Cfg, card: &Card, tp: &Tp, li: usize, gp: Gp, rows: usize, hp: &Hp, o: &EnqOpt) -> Result<()> {
    let ws = if o.mtp { Wsel::M } else { Wsel::G(gp.g) };
    let gws = if o.mtp { &card.mtp.as_ref().context("no MTP layer")?.gws } else { gw(card, gp.g) };
    let (k, s, w, lw) = (&card.k, if o.alt { &card.s2 } else { &card.s }, wk(card, ws), lay(card, li));
    let l = lw.l;
    let r = rows as u32;
    let hid = cfg.hid as u32;
    let mark = |i: usize| -> Result<()> {
        if let Some(e) = o.ev {
            s.record(&e[i])?;
        }
        Ok(())
    };
    unsafe {
        if let Mlp::Moe { desc, .. } = &lw.mlp {
            let done = hp.flags.add::<u32>(fi(hp.nlmax + l));
            // GLM_DFLAGS: the card's own copy of the flag (the host raises it on the signal stream; reset below the same way)
            let done = match (&card.df, tp.df > 0) {
                (Some(d), true) => DevPtr(d.f.ptr().0 + (done.0 - hp.fbase.0)),
                _ => done,
            };
            flag_wait(k, s, tp.kflag, done, 1)?;
            if o.side {
                s.wait(&card.evj[gp.g])?;
                if side2_on() {
                    s.wait(&card.evk[gp.g])?;
                }
            }
            mark(4)?;
            s.launch(&k.moe_fin, (g256(hid as usize), r), 256u32, 0, (w.x.ptr(), w.x1.ptr(), w.ys.ptr(), gws.y.ptr(), hp.mb_y,
                w.ids.ptr(), w.wts.ptr(), desc.ptr(), hid, (o.direct && rows == 1) as u32))?;
            if o.reset {
                s.write_value32(done, 0)?;
            }
        }
        if o.dump {
            s.memcpy_dtoh(std::slice::from_raw_parts_mut(hp.hid_all.add(l * RMAX * hid as usize), rows * hid as usize), w.x.ptr())?;
        }
        mark(5)?;
    }
    Ok(())
}

/// How a layer is enqueued: `dump` copies its row states, router weights and margins and top-k lists to the host;
/// `bound` see [`RowSet::bound`]; `ev`: the layer's six event marks of a profiled step (start, attention done, picks
/// handed to the CPU, shared expert and card experts done, CPU answer seen, layer done).
#[derive(Clone, Copy)]
pub(crate) struct EnqOpt<'a> {
    pub dump: bool,
    pub bound: usize,
    pub ev: Option<&'a [Event]>,
    /// The CPU's rows of a one-row step lie packed in the mailbox ([`Engine::mb_direct`]).
    pub direct: bool,
    /// The card clears the done flag after the sum ([`Engine::done_reset`]).
    pub reset: bool,
    /// The step is captured into a graph (no peer copies inside: `enq_a3`).
    pub cap: bool,
    /// Picks and activation record go to the mailbox by a copy kernel ([`Engine::mb_kcp`]).
    pub kcp: bool,
    /// The lane's first K/V cell (one-lane calls: [`enqueue_layer`]).
    pub kv: usize,
    /// Shared expert and card experts on the card's side stream ([`Card::s2`]; pipelined steps).
    pub side: bool,
    /// The call is the MTP layer's (`li` = [`MTP_LI`]): its work set and card-expert buffers.
    pub mtp: bool,
    /// On the card's second stream (MTP rows beside a started pass).
    pub alt: bool,
    /// A dense layer's call stops before its FFN (GLM_DENSE_JOIN: [`enq_dense_join`] runs it for both row groups).
    pub noffn: bool,
}

/// Peer access between every pair of cards, each link checked with a pattern before it is used: a copy that does not
/// arrive intact (peer access has delivered zeros on this box after a driver change) puts the link on pinned host
/// staging, loudly.
fn p2p_setup(cards: &[Arc<Context>], want: bool) -> Result<Vec<Vec<bool>>> {
    let n = cards.len();
    let mut ok = vec![vec![false; n]; n];
    if !want {
        if n > 1 {
            eprintln!("glm: peer copies are switched off: every card-to-card copy goes through pinned host memory");
        }
        return Ok(ok);
    }
    let pat: Vec<u32> = (0..65536u32).map(|i| i.wrapping_mul(2654435761).wrapping_add(12345)).collect();
    for a in 0..n {
        for b in 0..n {
            if a == b {
                continue;
            }
            let (ca, cb) = (&cards[a], &cards[b]);
            if cb.enable_peer(ca).is_err() || ca.enable_peer(cb).is_err() {
                continue;
            }
            let test = || -> Result<bool> {
                ca.bind()?;
                let src = DeviceBuffer::<u32>::zeroed(pat.len())?;
                fe_cuda::memcpy_htod(src.ptr(), &pat)?;
                cb.bind()?;
                let dst = DeviceBuffer::<u32>::zeroed(pat.len())?;
                let s = Stream::new()?;
                cb.copy_peer(dst.ptr(), ca, src.ptr(), pat.len() * 4, &s)?;
                s.sync()?;
                let mut out = vec![0u32; pat.len()];
                fe_cuda::memcpy_dtoh(&mut out, dst.ptr())?;
                drop(s);
                drop(dst);
                ca.bind()?;
                drop(src);
                Ok(out == pat)
            };
            match test() {
                Ok(true) => ok[a][b] = true,
                Ok(false) => eprintln!("glm: WARNING: the peer copy card {} -> card {} delivered wrong data. This link FALLS BACK to pinned \
                    host staging.", ca.ordinal(), cb.ordinal()),
                Err(e) => eprintln!("glm: WARNING: the peer copy test card {} -> card {} failed ({e}). This link FALLS BACK to pinned host \
                    staging.", ca.ordinal(), cb.ordinal()),
            }
        }
    }
    let links: Vec<String> = (0..n).flat_map(|a| (0..n).filter(move |&b| b != a).map(move |b| (a, b)))
        .map(|(a, b)| format!("{}->{} {}", cards[a].ordinal(), cards[b].ordinal(), if ok[a][b] { "peer" } else { "host" })).collect();
    if n > 1 {
        eprintln!("glm: card-to-card links (self-test passed where a link says peer): {}", links.join(", "));
    }
    Ok(ok)
}

impl Engine {
    /// FP8 GEMMs of up to 16 rows by glm_gemv8 (true) or glm_gemm8; the captured graphs are dropped.
    pub fn set_gv(&mut self, on: bool) {
        self.set_kern(Some(on), None);
    }
    /// Kernel choices of every card (None: unchanged): glm_gemv8 for long-k FP8 GEMMs, the k2.rs small kernels; the
    /// captured graphs are dropped.
    pub fn set_kern(&mut self, gv: Option<bool>, k2: Option<bool>) {
        self.set_kern3(gv, k2, None)
    }
    /// Decode steps with the q split (true) or all heads on the layer's card; the captured graphs are dropped.
    pub fn set_qs(&mut self, on: bool) {
        self.tp.qon = on;
        self.set_kern3(None, None, None);
    }
    /// Sparse MLA scores by glm_attn_sc2 (true) or glm_bgemm_f4; the captured graphs are dropped.
    pub fn set_pfa2(&mut self, mask: u8) {
        PFA2.store(mask & 15, Ordering::Relaxed);
        self.set_kern3(None, None, None);
    }
    /// The shared expert's gate | up as one GEMM in decode steps (true) or two; the captured graphs are dropped.
    pub fn set_sgu(&mut self, on: bool) {
        SGU.store(on as u8, Ordering::Relaxed);
        self.set_kern3(None, None, None);
    }
    /// GLM_ROUTE3 (0 / 1 / 2) at run time; the captured graphs are dropped.
    pub fn set_route3(&mut self, mode: u8) {
        ROUTE3.store(mode.min(2), Ordering::Relaxed);
        self.set_kern3(None, None, None);
    }
    /// GLM_SIDE2 at run time (the card experts on their own side stream in pipelined steps); the captured graphs are dropped.
    pub fn set_side2(&mut self, on: bool) {
        SIDE2.store(on as u8, Ordering::Relaxed);
        self.set_kern3(None, None, None);
    }
    /// The card experts' launch geometry on every card (as GLM_GLMT_LPR / _LPR_DOWN / _WARPS; checked); the captured graphs are dropped.
    pub fn set_glmt_geo(&mut self, lg: [u32; 4], ld: [u32; 4], wg: u32, wd: u32) -> Result<()> {
        let (hid, nff) = (self.cfg.hid, self.cfg.moe_inter);
        let ok = |l: &[u32; 4], nsb: usize| l.iter().all(|&v| v.is_power_of_two() && v <= 16 && nsb % v as usize == 0);
        if !ok(&lg, hid / 256) || !ok(&ld, nff / 256) || !(1..=8).contains(&wg) || !(1..=8).contains(&wd) {
            bail!("glmt geometry {lg:?} / {ld:?} / {wg},{wd}: lanes powers of two <= 16 dividing the superblocks, 1-8 warps");
        }
        for c in self.cards.iter_mut() {
            c.glmt.lpr_gu = lg;
            c.glmt.lpr_down = ld;
            c.glmt.warps_gu = wg;
            c.glmt.warps_down = wd;
        }
        self.set_kern3(None, None, None);
        Ok(())
    }
    /// Copies through the pinned staging by copy kernels (true) or memcpy nodes; the captured graphs are dropped.
    pub fn set_kcopy(&mut self, on: bool) {
        set_kcopy(on);
        self.set_kern3(None, None, None);
    }
    /// The gemm8 variant for long-k GEMMs (None: glm_gemm8d); false when no variant has that name.
    pub fn set_gdv(&mut self, name: Option<&str>) -> bool {
        let mut ok = true;
        for c in self.cards.iter_mut() {
            c.k.gdv = name.and_then(|n| c.k.gvar.iter().position(|v| v.0 == n));
            ok &= name.is_none() || c.k.gdv.is_some();
        }
        self.set_kern3(None, None, None);
        ok
    }
    pub fn set_kern3(&mut self, gv: Option<bool>, k2: Option<bool>, gd: Option<bool>) {
        for c in self.cards.iter_mut() {
            if let Some(v) = gd {
                c.k.gd = v;
            }
            if let Some(v) = gv {
                c.k.gv = v;
            }
            if let Some(v) = k2 {
                c.k.set_k2(v);
            }
            c.dg = None;
            c.pg.clear();
            for g in c.hg.iter_mut() {
                *g = None;
            }
            c.hg_key = None;
        }
        self.pkey.clear();
        self.pg2.clear();
    }

    /// glm_gemv8 against glm_gemm8 on this engine's own FP8 weights (every matrix of every layer of every card, rows
    /// 1 ..= 16 of deterministic pseudo-random bf16 activations): the u16 values that differ, and the time of one
    /// launch of each kernel for 1 / 4 rows with the layers' matrices taken in turn (weights not in L2).
    pub fn gv_test(&mut self) -> Result<String> {
        let mut out = String::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut tot, mut bad) = (0u64, 0u64);
        for ci in 0..self.cards.len() {
            let card = &self.cards[ci];
            card.ctx.bind()?;
            let (k, s) = (&card.k, &card.s);
            let mut mats: Vec<(&str, usize, &Fp8)> = Vec::new();
            for (li, lw) in card.layers.iter().enumerate() {
                mats.push(("qkv", li, &lw.qkv));
                mats.push(("q_b", li, &lw.q_b));
                mats.push(("o", li, &lw.o));
                if let Some(ix) = &lw.idx {
                    mats.push(("wq_b", li, &ix.wq_b));
                }
                match &lw.mlp {
                    Mlp::Dense { gate, up, down } => mats.extend([("gate", li, gate), ("up", li, up), ("down", li, down)]),
                    Mlp::Moe { sgu, sg, su, sd, .. } => {
                        if sgu.n > 0 {
                            mats.push(("sgu", li, sgu));
                        } else {
                            mats.extend([("sgate", li, sg), ("sup", li, su)]);
                        }
                        mats.push(("sdown", li, sd));
                    }
                }
            }
            for o in card.osl.iter().flatten() {
                mats.push(("o_help", 0, o));
            }
            let kmax = mats.iter().map(|m| m.2.k).max().unwrap_or(1);
            let nmax = mats.iter().map(|m| m.2.n).max().unwrap_or(1);
            let a: Vec<u16> = (0..16 * kmax).map(|_| {
                let r = rnd();
                let v = ((r >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 4.0 * if r & 7 == 0 { 8.0 } else { 1.0 };
                bf16_bits(v as f32)
            }).collect();
            let da = DeviceBuffer::<u16>::alloc(a.len())?;
            fe_cuda::memcpy_htod(da.ptr(), &a)?;
            let c1 = DeviceBuffer::<u16>::zeroed(16 * nmax)?;
            let c2 = DeviceBuffer::<u16>::zeroed(16 * nmax)?;
            let mut nb = 0u64;
            let mut nt = 0u64;
            for &(_, _, f) in mats.iter() {
                for m in [1u32, 2, 3, 4, 7, 8, 9, 16] {
                    let (n, kk) = (f.n as u32, f.k as u32);
                    unsafe {
                        s.launch(&k.gemm8, (n.div_ceil(32), 1u32), 128u32, GEMM8_SMEM, (c1.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                        s.launch(&k.gemv8, (n.div_ceil(GEMV8_COLS), 1u32), 128u32, gemv8_smem(m), (c2.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                    }
                    s.sync()?;
                    let len = m as usize * f.n;
                    let mut h1 = vec![0u16; len];
                    let mut h2 = vec![0u16; len];
                    fe_cuda::memcpy_dtoh(&mut h1, c1.ptr())?;
                    fe_cuda::memcpy_dtoh(&mut h2, c2.ptr())?;
                    nt += len as u64;
                    nb += h1.iter().zip(&h2).filter(|(x, y)| x != y).count() as u64;
                    unsafe {
                        s.launch(&k.gemm8d, (n.div_ceil(32), 1u32), 128u32, GEMM8D_SMEM, (c2.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                    }
                    s.sync()?;
                    fe_cuda::memcpy_dtoh(&mut h2, c2.ptr())?;
                    nt += len as u64;
                    nb += h1.iter().zip(&h2).filter(|(x, y)| x != y).count() as u64;
                    for (_, func, sm, nw) in &k.gvar {
                        unsafe {
                            s.launch(func, (n.div_ceil(8 * nw), 1u32), 32 * nw, *sm, (c2.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                        }
                        s.sync()?;
                        fe_cuda::memcpy_dtoh(&mut h2, c2.ptr())?;
                        nt += len as u64;
                        nb += h1.iter().zip(&h2).filter(|(x, y)| x != y).count() as u64;
                    }
                }
            }
            tot += nt;
            bad += nb;
            out += &format!("card {} ({} matrices): values compared {nt}, differ {nb}\n", card.ctx.ordinal(), mats.len());
            // timing: each matrix name over the card's layers in turn, 5 rounds
            let mut names: Vec<&str> = mats.iter().map(|m| m.0).collect();
            names.dedup();
            let mut seen = std::collections::HashSet::new();
            names.retain(|x| seen.insert(*x));
            for name in names {
                let sel: Vec<&Fp8> = mats.iter().filter(|m| m.0 == name).map(|m| m.2).collect();
                let f0 = sel[0];
                let mb = sel.iter().map(|f| f.n * f.k).sum::<usize>() as f64 / sel.len() as f64 / 1e6;
                let mut line = format!("  {name} n {} k {} ({mb:.1} MB, {} matrices):", f0.n, f0.k, sel.len());
                for m in [1u32, 4] {
                    let kinds: Vec<(&str, usize)> = [("gemm8", 0usize), ("gemv8", 1), ("gemm8d", 2)].into_iter()
                        .chain(k.gvar.iter().enumerate().map(|(i, v)| (v.0, 3 + i))).collect();
                    for (kn, gvk) in kinds {
                        let t = |reps: usize| -> Result<f64> {
                            s.sync()?;
                            let t0 = Instant::now();
                            for _ in 0..reps {
                                for f in sel.iter() {
                                    let (n, kk) = (f.n as u32, f.k as u32);
                                    unsafe {
                                        if gvk >= 3 {
                                            let (_, func, sm, nw) = &k.gvar[gvk - 3];
                                            s.launch(func, (n.div_ceil(8 * nw), 1u32), 32 * nw, *sm, (c1.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                                        } else if gvk == 2 {
                                            s.launch(&k.gemm8d, (n.div_ceil(32), 1u32), 128u32, GEMM8D_SMEM, (c1.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                                        } else if gvk == 1 {
                                            s.launch(&k.gemv8, (n.div_ceil(GEMV8_COLS), 1u32), 128u32, gemv8_smem(m), (c2.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                                        } else {
                                            s.launch(&k.gemm8, (n.div_ceil(32), 1u32), 128u32, GEMM8_SMEM, (c1.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                                        }
                                    }
                                }
                            }
                            s.sync()?;
                            Ok(1e6 * t0.elapsed().as_secs_f64() / (reps * sel.len()) as f64)
                        };
                        t(1)?;
                        let us = t(5)?;
                        line += &format!(" {kn} m{m} {us:.1} us ({:.0} GB/s);", mb * 1e3 / us);
                    }
                }
                out += &line;
                out.push('\n');
            }
        }
        out += &format!("gemv8, gemm8d and the gemm8 variants vs gemm8: values compared {tot}, differ {bad} -> {}", if bad == 0 { "PASS" } else { "FAIL" });
        Ok(out)
    }

    /// glm_gemm8w against glm_gemm8m on the cards' real FP8 matrices (every projection of every layer the card holds, the o_proj
    /// helper slices too): bf16 activations with a spread of magnitudes for m = 17 .. 1,024 rows (edges of both tilings), every
    /// output compared bit for bit; then the time of both for `mt` rows (TFLOPS of each matrix kind). Uses the cards' free memory
    /// for A (m x the longest k) and two outputs; nothing else is touched.
    pub fn gw_test(&mut self, mt: usize) -> Result<String> {
        let mut out = String::new();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut tot, mut bad) = (0u64, 0u64);
        let sizes: Vec<u32> = vec![17, 33, 64, 100, 127, 128, 129, 200, 255, 256, 300, 513, 1024];
        for ci in 0..self.cards.len() {
            let card = &self.cards[ci];
            card.ctx.bind()?;
            let (k, s) = (&card.k, &card.s);
            let mut mats: Vec<(&str, &Fp8)> = Vec::new();
            for lw in card.layers.iter() {
                mats.push(("qkv", &lw.qkv));
                mats.push(("q_b", &lw.q_b));
                mats.push(("o", &lw.o));
                if let Some(ix) = &lw.idx {
                    mats.push(("wq_b", &ix.wq_b));
                }
                match &lw.mlp {
                    Mlp::Dense { gate, up, down } => mats.extend([("gate", gate), ("up", up), ("down", down)]),
                    Mlp::Moe { sgu, sg, su, sd, .. } => {
                        if sgu.n > 0 {
                            mats.push(("sgu", sgu));
                        } else {
                            mats.extend([("sgate", sg), ("sup", su)]);
                        }
                        mats.push(("sdown", sd));
                    }
                }
            }
            for o in card.osl.iter().flatten() {
                mats.push(("o_help", o));
            }
            mats.retain(|m| m.1.n > 0 && m.1.k > 0 && m.1.k % 128 == 0);
            let kmax = mats.iter().map(|m| m.1.k).max().unwrap_or(128);
            let nmax = mats.iter().map(|m| m.1.n).max().unwrap_or(1);
            let (free, _) = fe_cuda::mem_info()?;
            // rows the free memory takes (A + two outputs, a quarter of the free memory at most)
            let mrow = ((free as usize / 4) / (2 * kmax + 4 * nmax)).min(mt.max(1024)).max(17);
            let mcmp = 1024.min(mrow);
            let a: Vec<u16> = (0..mrow * kmax).map(|_| {
                let r = rnd();
                let v = ((r >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 4.0 * if r & 7 == 0 { 16.0 } else if r & 7 == 1 { 1.0 / 16.0 } else { 1.0 };
                bf16_bits(v as f32)
            }).collect();
            let da = DeviceBuffer::<u16>::alloc(a.len())?;
            fe_cuda::memcpy_htod(da.ptr(), &a)?;
            let c1 = DeviceBuffer::<u16>::zeroed(mrow * nmax)?;
            let c2 = DeviceBuffer::<u16>::zeroed(mrow * nmax)?;
            let (mut nt, mut nb) = (0u64, 0u64);
            for &(_, f) in mats.iter() {
                let (n, kk) = (f.n as u32, f.k as u32);
                for &m in sizes.iter().filter(|&&m| m as usize <= mcmp) {
                    unsafe {
                        s.launch(&k.gemm8m, (n.div_ceil(32), m.div_ceil(64)), 128u32, GEMM8M_SMEM, (c1.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                    }
                    s.sync()?;
                    let len = m as usize * f.n;
                    let mut h1 = vec![0u16; len];
                    let mut h2 = vec![0u16; len];
                    fe_cuda::memcpy_dtoh(&mut h1, c1.ptr())?;
                    for (_, func, bm, bn, th, sm) in &k.gwv {
                        unsafe {
                            s.launch(func, (n.div_ceil(*bn), m.div_ceil(*bm)), *th, *sm, (c2.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                        }
                        s.sync()?;
                        fe_cuda::memcpy_dtoh(&mut h2, c2.ptr())?;
                        nt += len as u64;
                        nb += h1.iter().zip(&h2).filter(|(x, y)| x != y).count() as u64;
                    }
                }
            }
            tot += nt;
            bad += nb;
            out += &format!("card {} ({} matrices, m up to {mcmp}): values compared {nt}, differ {nb}\n", card.ctx.ordinal(), mats.len());
            // time of each kind for m rows
            let m = mrow.min(mt.max(17)) as u32;
            let mut names: Vec<&str> = mats.iter().map(|x| x.0).collect();
            let mut seen = std::collections::HashSet::new();
            names.retain(|x| seen.insert(*x));
            for name in names {
                let sel: Vec<&Fp8> = mats.iter().filter(|x| x.0 == name).map(|x| x.1).collect();
                let flop = sel.iter().map(|f| 2.0 * f.n as f64 * f.k as f64 * m as f64).sum::<f64>() / sel.len() as f64;
                let mut line = format!("  {name} n {} k {} m {m} ({} matrices):", sel[0].n, sel[0].k, sel.len());
                let kinds: Vec<(String, Option<usize>)> = std::iter::once(("gemm8m".to_string(), None)).chain(k.gwv.iter().enumerate().map(|(i, v)| (format!("gemm8w_{}", v.0), Some(i)))).collect();
                for (kn, wide) in kinds {
                    let t = |reps: usize| -> Result<f64> {
                        s.sync()?;
                        let t0 = Instant::now();
                        for _ in 0..reps {
                            for f in sel.iter() {
                                let (n, kk) = (f.n as u32, f.k as u32);
                                unsafe {
                                    if let Some(vi) = wide {
                                        let (_, func, bm, bn, th, sm) = &k.gwv[vi];
                                        s.launch(func, (n.div_ceil(*bn), m.div_ceil(*bm)), *th, *sm, (c2.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                                    } else {
                                        s.launch(&k.gemm8m, (n.div_ceil(32), m.div_ceil(64)), 128u32, GEMM8M_SMEM, (c1.ptr(), da.ptr(), f.w.ptr(), f.s.ptr(), m, n, kk, kk, n))?;
                                    }
                                }
                            }
                        }
                        s.sync()?;
                        Ok(t0.elapsed().as_secs_f64() / (reps * sel.len()) as f64)
                    };
                    t(1)?;
                    let sec = t(3)?;
                    line += &format!(" {kn} {:.1} us ({:.1} TFLOPS);", sec * 1e6, flop / sec / 1e12);
                }
                out += &line;
                out.push('\n');
            }
        }
        out += &format!("gemm8w variants a / b / c / d vs gemm8m: values compared {tot}, differ {bad} -> {}", if bad == 0 { "PASS" } else { "FAIL" });
        if bad > 0 {
            bail!("{out}");
        }
        Ok(out)
    }

    /// The card experts (Glmt::experts, decode) under other launch geometries against the loaded one, on every card's first MoE layer
    /// that holds card experts: 1-3 activation rows (random, spread magnitudes) picking 1-4 of the card's experts each, every pair's
    /// result row compared bit for bit, then each geometry's time (mean of 50 launches). Geometries: (lpr_gu, lpr_down, warps).
    pub fn glmt_test(&mut self) -> Result<String> {
        let mut out = String::new();
        let (hid, nff) = (self.cfg.hid, self.cfg.moe_inter);
        let geos: Vec<([u32; 4], [u32; 4], (u32, u32))> = vec![
            ([2, 2, 2, 1], [2, 2, 2, 1], (4, 4)),
            ([4, 2, 2, 1], [4, 2, 2, 1], (4, 4)),
            ([8, 4, 2, 1], [8, 4, 2, 1], (4, 4)),
            ([4, 4, 2, 1], [4, 4, 2, 1], (8, 8)),
            ([8, 8, 4, 2], [8, 8, 4, 2], (8, 8)),
            ([2, 2, 2, 1], [2, 2, 2, 1], (2, 2)),
            ([4, 2, 2, 1], [4, 2, 2, 1], (2, 2)),
            ([8, 4, 2, 1], [8, 4, 2, 1], (2, 2)),
        ];
        let mut seed = 0x51f1_5eed_1234_5678u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut tot, mut bad) = (0u64, 0u64);
        for ci in 0..self.cards.len() {
            let card = &mut self.cards[ci];
            card.ctx.bind()?;
            let Some((li, desc_h)) = card.layers.iter().enumerate().find_map(|(i, lw)| match &lw.mlp {
                Mlp::Moe { desc_h, .. } if desc_h.iter().filter(|d| d.base != 0).count() >= 4 => Some((i, desc_h.clone())),
                _ => None,
            }) else { continue };
            // a test table: the first 16 of the card's experts stay, every other expert reads as elsewhere (base 0), so the other picks of
            // a row do not run here even on a dev load that holds the whole layer
            let on: Vec<i32> = desc_h.iter().enumerate().filter(|(_, d)| d.base != 0).map(|(e, _)| e as i32).take(16).collect();
            let mut desc_t = desc_h.clone();
            for (e, d) in desc_t.iter_mut().enumerate() {
                if !on.contains(&(e as i32)) {
                    d.base = 0;
                }
            }
            let desc_h = desc_t;
            let off: Vec<i32> = (0..desc_h.len() as i32).filter(|e| !on.contains(e)).collect();
            let desc_d = DeviceBuffer::from_slice(&desc_h)?;
            let desc = desc_d.ptr();
            let keep = (card.glmt.lpr_gu, card.glmt.lpr_down, card.glmt.warps_gu, card.glmt.warps_down);
            let x: Vec<f32> = (0..RMAX * hid).map(|_| { let r = rnd(); ((r >> 40) as f64 / (1u64 << 24) as f64 - 0.5) as f32 * if r & 7 == 0 { 8.0 } else { 1.0 } }).collect();
            let dx = DeviceBuffer::<f32>::alloc(x.len())?;
            fe_cuda::memcpy_htod(dx.ptr(), &x)?;
            let ids_d = DeviceBuffer::<i32>::alloc(RMAX * 8)?;
            let mut line = format!("card {} layer {} ({} of its experts used):", card.ctx.ordinal(), card.range.start + li, on.len());
            for rows in 1u32..=3 {
                for picks in 1usize..=4 {
                    // each row: `picks` card experts (shared between the rows) and 8 - picks experts of other cards / the CPU
                    let mut ids = vec![0i32; rows as usize * 8];
                    for r in 0..rows as usize {
                        for k in 0..8 {
                            ids[r * 8 + k] = if k < picks { on[(k + r) % on.len()] } else { off[(rnd() as usize) % off.len()] };
                        }
                        ids[r * 8..r * 8 + 8].sort();
                    }
                    fe_cuda::memcpy_htod(ids_d.ptr(), &ids)?;
                    unsafe { card.glmt.quantize_to(&card.s, card.gws.xa.ptr(), dx.ptr(), hid as u32, rows)? };
                    let np = rows * 8;
                    let mut first: Option<Vec<f32>> = None;
                    for (gi, (lg, ld, (wg, wd))) in geos.iter().enumerate() {
                        card.glmt.lpr_gu = *lg;
                        card.glmt.lpr_down = *ld;
                        card.glmt.warps_gu = *wg;
                        card.glmt.warps_down = *wd;
                        unsafe { card.glmt.experts(&card.s, &card.gws, desc, ids_d.ptr(), np, 8, rows)? };
                        card.s.sync()?;
                        let mut y = vec![0f32; np as usize * hid];
                        fe_cuda::memcpy_dtoh(&mut y, card.gws.y.ptr())?;
                        // only the pairs whose expert is on this card ran
                        let mut v = Vec::new();
                        for (p, &e) in ids.iter().enumerate() {
                            if desc_h[e as usize].base != 0 {
                                v.extend_from_slice(&y[p * hid..(p + 1) * hid]);
                            }
                        }
                        match &first {
                            None => first = Some(v),
                            Some(f) => {
                                tot += v.len() as u64;
                                bad += f.iter().zip(&v).filter(|(a, b)| a.to_bits() != b.to_bits()).count() as u64;
                            }
                        }
                        let t0 = Instant::now();
                        for _ in 0..50 {
                            unsafe { card.glmt.experts(&card.s, &card.gws, desc, ids_d.ptr(), np, 8, rows)? };
                        }
                        card.s.sync()?;
                        let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
                        if gi == 0 {
                            line += &format!("\n  rows {rows} picks {picks}:");
                        }
                        line += &format!(" g{gi} {us:.1} us");
                    }
                }
            }
            (card.glmt.lpr_gu, card.glmt.lpr_down, card.glmt.warps_gu, card.glmt.warps_down) = keep;
            out += &line;
            out.push('\n');
        }
        out += "geometries (lpr_gu / lpr_down / warps gu,down): ";
        for (gi, g) in geos.iter().enumerate() {
            out += &format!("g{gi} {:?}/{:?}/{:?} ", g.0, g.1, g.2);
        }
        out += &format!("\nglmt geometries vs g0: values compared {tot}, differ {bad} -> {}", if bad == 0 { "PASS" } else { "FAIL" });
        let _ = nff;
        if bad > 0 {
            bail!("{out}");
        }
        Ok(out)
    }

    /// GLM_GW at run time (wide-tile FP8 GEMMs for >= gw_min rows); returns the setting.
    pub fn set_gw(&mut self, on: bool) -> bool {
        for c in self.cards.iter_mut() {
            c.k.gw = on;
        }
        on
    }

    /// Kernel times of one layer for `rows` decode rows at position `pos` (M3 accounting): every group of launches
    /// enqueued `it` times back to back and synchronised once, so a figure is the card's time for the group without
    /// the host's launch latency. The buffers hold whatever the last step left (the times do not depend on values).
    /// Prompt-path attention of one window (`rows` rows at positions `pos` ..) on layer `l`'s card, with event marks
    /// between the kernel groups, `reps` times after one warm-up. The latent K/V rows, index keys, the rows' inputs
    /// (joined q_a | wk | kv_a rows, normed q_a, normed input, q_b output) and, on a layer without an indexer, the top-k
    /// lists are pseudo-random (GLM_PFA_LIST=recent: the 2,048 latest keys instead); timings only, the bits are not
    /// checked here. Needs the prompt path (--pf-rows >= rows) and a context above pos + rows.
    pub fn pfattn(&mut self, l: usize, pos: usize, rows: usize, reps: usize) -> Result<String> {
        let ci = self.cards.iter().position(|c| c.range.contains(&l)).context("no such layer")?;
        let cfg = self.cfg.clone();
        let card = &self.cards[ci];
        card.ctx.bind()?;
        let pc = card.pf.as_ref().context("pfattn needs the prompt path (--pf-rows)")?;
        let (s, k, w, lw) = (&card.s, &card.k, &pc.w, &card.layers[l - card.range.start]);
        if pos + rows > w.ctx || rows > w.rows || rows > pc.pos.len() {
            bail!("pfattn: {rows} rows at {pos} do not fit (context {}, window rows {}, pass rows {})", w.ctx, w.rows, pc.pos.len());
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64 ^ (l as u64 * 7919 + pos as u64);
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut r16 = |n: usize, scale: f32| -> Vec<u16> {
            (0..n).map(|_| bf16_bits(((rnd() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale)).collect()
        };
        let keys = pos + rows;
        fe_cuda::memcpy_htod(lw.lat.ptr(), &r16(keys * LATW, 1.0))?;
        if let Some(ix) = &lw.idx {
            fe_cuda::memcpy_htod(ix.key.ptr(), &r16(keys * cfg.idx_dim, 1.0))?;
        }
        fe_cuda::memcpy_htod(w.qkv.ptr(), &r16(rows * lw.qkv.n, 1.0))?;
        fe_cuda::memcpy_htod(w.qr.ptr(), &r16(rows * cfg.q_lora, 1.0))?;
        fe_cuda::memcpy_htod(w.h.ptr(), &r16(rows * cfg.hid, 1.0))?;
        fe_cuda::memcpy_htod(w.qs.ptr(), &r16(rows * cfg.heads * 256, 1.0))?;
        fe_cuda::memcpy_htod(pc.pos.ptr(), &(0..rows as i32).map(|i| pos as i32 + i).collect::<Vec<_>>())?;
        fe_cuda::memcpy_htod(pc.cs.ptr(), &(0..rows * 64).map(|i| if i % 64 < 32 { 0.6f32 } else { 0.8 }).collect::<Vec<_>>())?;
        let recent = std::env::var("GLM_PFA_LIST").is_ok_and(|v| v == "recent");
        let mut lists = vec![0i32; rows * TOPK];
        for r in 0..rows {
            let p = pos + r;
            let row = &mut lists[r * TOPK..(r + 1) * TOPK];
            if recent || p < TOPK {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = (p + 1).saturating_sub(TOPK) as i32 + j as i32;
                }
            } else {
                // 2,048 distinct keys of 0 ..= p, ascending (a random stride walk)
                let mut v: Vec<i32> = Vec::with_capacity(TOPK);
                let mut used = std::collections::HashSet::new();
                while v.len() < TOPK {
                    let x = (rnd() % (p as u64 + 1)) as i32;
                    if used.insert(x) {
                        v.push(x);
                    }
                }
                v.sort_unstable();
                row.copy_from_slice(&v);
            }
        }
        fe_cuda::memcpy_htod(pc.list.ptr(), &lists)?;
        let rs = RowSet { x: pc.x.ptr(), pos: pc.pos.ptr(), cs: pc.cs.ptr(), list: pc.list.ptr(), rows, pos0: pos, bound: 0, bound_s: 0, r0: 0, kv: 0 };
        // the latent rows below 2,048 now hold pseudo-random values: graph steps must clear them first (as after a longer
        // sequence)
        for d in self.dirty.iter_mut() {
            *d = (*d).max(TOPK.min(self.ctx));
        }
        let card = &self.cards[ci];
        let (s, k, w, lw) = (&card.s, &card.k, &pc.w, &card.layers[l - card.range.start]);
        unsafe { enq_a2(&cfg, k, s, w, lw, &rs, None)? };
        s.sync()?;
        let names = ["", "K/V + index key stores", "indexer q (wq_b, prep, head weights)", "indexer scores", "top-k", "q' (W_k^T, rope)",
            "MLA scores", "softmax", "MLA output", "W_v"];
        let mut tot = [0.0f64; 10];
        let mut wall = 0.0f64;
        for _ in 0..reps {
            PMARK.with(|m| *m.borrow_mut() = Some(Vec::new()));
            let t0 = Instant::now();
            let r = unsafe { enq_a2(&cfg, k, s, w, lw, &rs, None) };
            s.sync()?;
            wall += t0.elapsed().as_secs_f64();
            let v = PMARK.with(|m| m.borrow_mut().take()).unwrap_or_default();
            r?;
            for i in 1..v.len() {
                tot[v[i].0 as usize] += v[i].1.elapsed_since(&v[i - 1].1)? as f64;
            }
        }
        // bits: the last tile's MLA scores and the window's W_v output with glm_attn_sc2 against glm_bgemm_f4
        let mut cmp = String::new();
        if pos >= TOPK {
            let keep = pfa2();
            let mut got: Vec<(Vec<f32>, Vec<u16>)> = Vec::new();
            for mk in [0u8, 15] {
                PFA2.store(mk, Ordering::Relaxed);
                unsafe { enq_a2(&cfg, k, s, w, lw, &rs, None)? };
                s.sync()?;
                let mut sc = vec![0f32; w.tile.min(rows) * cfg.heads * TOPK];
                let mut att = vec![0u16; rows * cfg.heads * cfg.vdim];
                fe_cuda::memcpy_dtoh(&mut sc, w.sc.ptr())?;
                fe_cuda::memcpy_dtoh(&mut att, w.att.ptr())?;
                got.push((sc, att));
            }
            PFA2.store(keep, Ordering::Relaxed);
            let ds = got[0].0.iter().zip(&got[1].0).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let da = got[0].1.iter().zip(&got[1].1).filter(|(a, b)| a != b).count();
            // with an indexer the lists come from its scores: equal lists show in equal scores
            cmp = format!(" | GLM_PFA2 15 vs 0: MLA scores {ds} of {} differ, W_v output {da} of {} differ", got[0].0.len(), got[0].1.len());
        }
        let n = reps.max(1) as f64;
        let mut out = format!("layer {l} (card {}, {}), {rows} rows at {pos}..{} ({} keys at the last row), lists {}: {:.2} ms a window ({:.1} us a row):",
            card.ctx.ordinal(), if lw.idx.is_some() { "indexer" } else { "lists of the last indexer layer" }, pos + rows - 1, pos + rows,
            if lw.idx.is_some() { "top-k of random keys" } else if recent { "the latest 2,048 keys" } else { "random 2,048 keys" }, 1e3 * wall / n, 1e6 * wall / n / rows as f64);
        for g in 1..10 {
            if tot[g] > 0.0 {
                out += &format!(" {} {:.2} ms;", names[g], tot[g] / n);
            }
        }
        out += &format!(" (GLM_PFA2 {}){cmp}", pfa2());
        Ok(out)
    }

    /// The decode MoE layer's small kernels one by one (us a launch, `it` back-to-back launches on the card's stream): an empty
    /// launch, the post norm, the router logits, the pick, b2f, actq, the router chain as enqueued, and the shared expert + card
    /// experts on one stream against two streams (GLM_SIDE2's overlap) on layer `l`'s card, `rows` rows.
    pub fn rprof(&mut self, l: usize, rows: usize, it: usize) -> Result<String> {
        let ci = self.cards.iter().position(|c| c.range.contains(&l)).context("no such layer")?;
        let cfg = &self.cfg;
        let card = &self.cards[ci];
        card.ctx.bind()?;
        let (k, s, w, lw) = (&card.k, &card.s, &card.w, &card.layers[l - card.range.start]);
        let Mlp::Moe { rgate, bias, sgu, sg, su, sd, desc, .. } = &lw.mlp else { bail!("layer {l} is dense") };
        let (r, hid, ne) = (rows as u32, cfg.hid as u32, cfg.n_exp as u32);
        let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            f()?;
            s.sync()?;
            let t0 = Instant::now();
            for _ in 0..it {
                f()?;
            }
            s.sync()?;
            Ok(1e6 * t0.elapsed().as_secs_f64() / it as f64)
        };
        let half_bf16 = |f: f32| -> u16 { let b = f.to_bits(); ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 };
        // a test mailbox (mapped pinned) for glm_route3's GLM_ROUTE3=2 writes
        let mut tmb_xa = HostBuffer::<u8>::alloc(RMAX * fe_glmt::act_ld(cfg.hid))?;
        let mut tmb_ids = HostBuffer::<i32>::alloc(RMAX * 8)?;
        let mut tmb_f = HostBuffer::<u32>::alloc(4)?;
        let tmb = (DevPtr(tmb_xa.as_mut_slice().as_mut_ptr() as u64), DevPtr(tmb_ids.as_mut_slice().as_mut_ptr() as u64),
            DevPtr(tmb_f.as_mut_slice().as_mut_ptr() as u64), rows as u32);
        let mut out = format!("layer {l} (card {}), {rows} row(s), us a launch ({it} back to back; host-bound below the empty launch):", card.ctx.ordinal());
        let mut add = |name: &str, us: f64| out += &format!(" {name} {us:.1};");
        unsafe {
            add("empty launch", time(&|| Ok(s.launch(&k.cp16, 1u32, 256u32, 0, (w.rl.ptr(), w.rl.ptr(), 0u32))?))?);
            add("post norm", time(&|| rms(k, s, w.h2.ptr(), w.x1.ptr(), lw.post_norm.ptr(), r, hid, cfg.eps))?);
            add("router logits", time(&|| Ok(s.launch(&k.gemv, (ne.div_ceil(8), r.div_ceil(8)), 256u32, 0, (w.rl.ptr(), ne, w.h2.ptr(), 0u32, hid, rgate.ptr(), r, ne, hid))?))?);
            add("pick", time(&|| Ok(s.launch(&k.router_pick, r, 256u32, 0, (w.ids.ptr(), w.wts.ptr(), w.rl.ptr(), ne, bias.ptr(), cfg.scaling, w.mrg.ptr()))?))?);
            add("b2f", time(&|| Ok(s.launch(&k.b2f, g256(rows * hid as usize), 256u32, 0, (w.xf.ptr(), w.h2.ptr(), r * hid))?))?);
            add("actq", time(&|| Ok(card.glmt.quantize_to(s, card.gws.xa.ptr(), w.xf.ptr(), hid, r)?))?);
            add("post norm + router chain", time(&|| {
                rms(k, s, w.h2.ptr(), w.x1.ptr(), lw.post_norm.ptr(), r, hid, cfg.eps)?;
                enq_router(cfg, k, &card.glmt, s, w, rgate.ptr(), bias.ptr(), rows, card.gws.xa.ptr())
            })?);
            if rows <= 2 {
                add("the same as glm_route3 (GLM_ROUTE3=1)", time(&|| enq_route3(cfg, k, s, w, lw.post_norm.ptr(), rgate.ptr(), bias.ptr(), rows,
                    card.gws.xa.ptr(), None))?);
                add("chain + mailbox copies + flag", time(&|| {
                    rms(k, s, w.h2.ptr(), w.x1.ptr(), lw.post_norm.ptr(), r, hid, cfg.eps)?;
                    enq_router(cfg, k, &card.glmt, s, w, rgate.ptr(), bias.ptr(), rows, card.gws.xa.ptr())?;
                    s.memcpy_dtoh(std::slice::from_raw_parts_mut(tmb.1 .0 as *mut i32, rows * 8), w.ids.ptr())?;
                    s.memcpy_dtoh(std::slice::from_raw_parts_mut(tmb.0 .0 as *mut u8, rows * fe_glmt::act_ld(cfg.hid)), card.gws.xa.ptr())?;
                    Ok(s.launch(&k.put32, 1u32, 1u32, 0, (tmb.2, rows as u32))?)
                })?);
                add("glm_route3 with mailbox + flag (GLM_ROUTE3=2)", time(&|| enq_route3(cfg, k, s, w, lw.post_norm.ptr(), rgate.ptr(), bias.ptr(), rows,
                    card.gws.xa.ptr(), Some(tmb)))?);
            }
            add("shared expert", time(&|| enq_shared(cfg, k, s, w, sgu, sg, su, sd, rows))?);
            add("card experts", time(&|| Ok(card.glmt.experts(s, &card.gws, desc.ptr(), w.ids.ptr(), r * 8, 8, r)?))?);
            add("shared + card experts, one stream", time(&|| {
                enq_shared(cfg, k, s, w, sgu, sg, su, sd, rows)?;
                Ok(card.glmt.experts(s, &card.gws, desc.ptr(), w.ids.ptr(), r * 8, 8, r)?)
            })?);
            add("shared + card experts, two streams", time(&|| {
                s.record(&card.evf[0])?;
                card.s3.wait(&card.evf[0])?;
                card.glmt.experts(&card.s3, &card.gws, desc.ptr(), w.ids.ptr(), r * 8, 8, r)?;
                enq_shared(cfg, k, s, w, sgu, sg, su, sd, rows)?;
                card.s3.record(&card.evk[0])?;
                Ok(s.wait(&card.evk[0])?)
            })?);
        }
        // bits: glm_route3 against the separate kernels on random rows x1 (h2, logits, ids, weights, margin, activation record)
        if rows <= 2 {
            let mut seed = 0x2b7e_1516_28ae_d2a6u64 ^ (l as u64) << 8 ^ rows as u64;
            let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
            let (mut tot, mut bad) = (0usize, 0usize);
            for _ in 0..8 {
                let x1: Vec<u16> = (0..rows * cfg.hid).map(|_| { let v = rnd(); let f = ((v >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * if v & 15 == 0 { 40.0 } else { 3.0 }; half_bf16(f) }).collect();
                fe_cuda::memcpy_htod(w.x1.ptr(), &x1)?;
                let mut got: Vec<(Vec<u16>, Vec<u32>, Vec<i32>, Vec<u32>, Vec<u32>, Vec<u8>)> = Vec::new();
                for fused in [false, true] {
                    unsafe {
                        if fused {
                            tmb_f.as_mut_slice()[0] = 0;
                            enq_route3(cfg, k, s, w, lw.post_norm.ptr(), rgate.ptr(), bias.ptr(), rows, card.gws.xa.ptr(), Some(tmb))?;
                        } else {
                            rms(k, s, w.h2.ptr(), w.x1.ptr(), lw.post_norm.ptr(), r, hid, cfg.eps)?;
                            enq_router(cfg, k, &card.glmt, s, w, rgate.ptr(), bias.ptr(), rows, card.gws.xa.ptr())?;
                        }
                    }
                    s.sync()?;
                    let mut h = vec![0u16; rows * cfg.hid];
                    let mut lg = vec![0f32; rows * cfg.n_exp];
                    let mut id = vec![0i32; rows * 8];
                    let mut wt = vec![0f32; rows * 8];
                    let mut mg = vec![0f32; rows];
                    let mut xa = vec![0u8; rows * fe_glmt::act_ld(cfg.hid)];
                    fe_cuda::memcpy_dtoh(&mut h, w.h2.ptr())?;
                    fe_cuda::memcpy_dtoh(&mut lg, w.rl.ptr())?;
                    fe_cuda::memcpy_dtoh(&mut id, w.ids.ptr())?;
                    fe_cuda::memcpy_dtoh(&mut wt, w.wts.ptr())?;
                    fe_cuda::memcpy_dtoh(&mut mg, w.mrg.ptr())?;
                    fe_cuda::memcpy_dtoh(&mut xa, card.gws.xa.ptr())?;
                    got.push((h, lg.iter().map(|v| v.to_bits()).collect(), id, wt.iter().map(|v| v.to_bits()).collect(), mg.iter().map(|v| v.to_bits()).collect(), xa));
                }
                // the mailbox copies of GLM_ROUTE3=2 against the card's
                let nxa = rows * fe_glmt::act_ld(cfg.hid);
                tot += nxa + rows * 8 + 1;
                bad += got[1].5.iter().zip(&tmb_xa.as_slice()[..nxa]).filter(|(p, q)| p != q).count()
                    + got[1].2.iter().zip(&tmb_ids.as_slice()[..rows * 8]).filter(|(p, q)| p != q).count() + (tmb_f.as_slice()[0] != rows as u32) as usize;
                let (a, b) = (&got[0], &got[1]);
                tot += a.0.len() + a.1.len() + a.2.len() + a.3.len() + a.4.len() + a.5.len();
                bad += a.0.iter().zip(&b.0).filter(|(p, q)| p != q).count() + a.1.iter().zip(&b.1).filter(|(p, q)| p != q).count()
                    + a.2.iter().zip(&b.2).filter(|(p, q)| p != q).count() + a.3.iter().zip(&b.3).filter(|(p, q)| p != q).count()
                    + a.4.iter().zip(&b.4).filter(|(p, q)| p != q).count() + a.5.iter().zip(&b.5).filter(|(p, q)| p != q).count();
            }
            out += &format!(" | glm_route3 (mode 2) vs norm + router + mailbox copies: values compared {tot}, differ {bad} -> {}", if bad == 0 { "PASS" } else { "FAIL" });
        }
        let ids = { let mut v = vec![0i32; rows * 8]; fe_cuda::memcpy_dtoh(&mut v, w.ids.ptr())?; v };
        let here = match &lw.mlp { Mlp::Moe { desc_h, .. } => ids.iter().filter(|&&e| desc_h[e as usize].base != 0).count(), _ => 0 };
        out += &format!(" (card picks of these rows: {here}; GLM_K2 kernels: {})", if k.k2 { "on" } else { "off" });
        Ok(out)
    }

    pub fn kprof(&mut self, l: usize, rows: usize, pos: usize, it: usize) -> Result<String> {
        let ci = self.cards.iter().position(|c| c.range.contains(&l)).context("no such layer")?;
        let cfg = &self.cfg;
        let card = &self.cards[ci];
        card.ctx.bind()?;
        let (k, s, w, lw) = (&card.k, &card.s, &card.w, &card.layers[l - card.range.start]);
        let (r, hid) = (rows as u32, cfg.hid as u32);
        let rs = RowSet { x: w.x.ptr(), pos: w.pos.ptr(), cs: w.cs.ptr(), list: w.list.ptr(), rows, pos0: pos, bound: 0, bound_s: 0, r0: 0, kv: 0 };
        fe_cuda::memcpy_htod(w.pos.ptr(), &(0..rows as i32).map(|i| pos as i32 + i).collect::<Vec<_>>())?;
        let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            f()?;
            s.sync()?;
            let t0 = Instant::now();
            for _ in 0..it {
                f()?;
            }
            s.sync()?;
            Ok(1e6 * t0.elapsed().as_secs_f64() / it as f64)
        };
        let mut out = format!("layer {l} (card {}), {rows} row(s) at position {pos}, microseconds a group:", card.ctx.ordinal());
        let mut add = |name: &str, us: f64| out += &format!(" {name} {us:.0};");
        unsafe {
            add("input norm", time(&|| rms(k, s, w.h.ptr(), rs.x, lw.in_norm.ptr(), r, hid, cfg.eps))?);
            add(&format!("q_a | wk | kv_a GEMM ({} rows)", lw.qkv.n), time(&|| gemm(k, s, w.qkv.ptr(), w.h.ptr(), &lw.qkv, hid, r))?);
            add("q_b GEMM", time(&|| gemm(k, s, w.qs.ptr(), w.qr.ptr(), &lw.q_b, cfg.q_lora as u32, r))?);
            add("attention part 1 (all of the above + q norm)", time(&|| enq_a1(cfg, k, s, w, lw, &rs, None))?);
            add("attention part 2 (K/V store, indexer scores + top-k, q', scores, softmax, output, v)", time(&|| enq_a2(cfg, k, s, w, lw, &rs, None))?);
            add(&format!("o_proj GEMM (this card's {} rows)", lw.o.n), time(&|| gemm(k, s, w.ao.ptr(), w.att.ptr(), &lw.o, (cfg.heads * cfg.vdim) as u32, r))?);
            add("q norm", time(&|| Ok(s.launch(&k.rms, r, 256u32, 0, (w.qr.ptr(), 0u32, cfg.q_lora as u32, w.qkv.ptr(), lw.qkv.n as u32, lw.qa_norm.ptr(), cfg.q_lora as u32, LAT_EPS))?))?);
            add("residual + post norm", time(&|| {
                s.launch(&k.add_sl, g256(rows * cfg.hid), 256u32, 0, (w.x1.ptr(), rs.x, w.ao.ptr(), w.ao.ptr(), w.ao.ptr(), w.ao.ptr(), r, hid, hid, hid, hid))?;
                rms(k, s, w.h2.ptr(), w.x1.ptr(), lw.post_norm.ptr(), r, hid, cfg.eps)
            })?);
            match &lw.mlp {
                Mlp::Dense { gate, up, down } => add("dense FFN", time(&|| enq_dense(cfg, k, s, w, gate, up, down, rows, w.ys.ptr()))?),
                Mlp::Moe { rgate, bias, sgu, sg, su, sd, desc, .. } => {
                    add("router + activation record", time(&|| enq_router(cfg, k, &card.glmt, s, w, rgate.ptr(), bias.ptr(), rows, card.gws.xa.ptr()))?);
                    add("shared expert", time(&|| enq_shared(cfg, k, s, w, sgu, sg, su, sd, rows))?);
                    add("card experts (the last step's picks)", time(&|| Ok(card.glmt.experts(s, &card.gws, desc.ptr(), w.ids.ptr(), r * 8, 8, r)?))?);
                }
            }
            if let (Some(norm), Some(lm)) = (&card.head, &card.hsl) {
                let v = cfg.vocab as u32;
                let nv = self.tp.head_rows(ci) as u32;
                add(&format!("final norm + logits (this card's {nv} rows)"), time(&|| {
                    s.launch(&k.rms, r, 256u32, 0, (w.hn.ptr(), 1u32, hid, w.x.ptr(), hid, norm.ptr(), hid, cfg.eps))?;
                    s.launch(&k.gemv, nv.div_ceil(8), 256u32, 0, (w.logits.ptr(), v, w.hn.ptr(), 1u32, hid, lm.ptr(), r, nv, hid))?;
                    Ok(())
                })?);
            }
        }
        Ok(out)
    }
}
