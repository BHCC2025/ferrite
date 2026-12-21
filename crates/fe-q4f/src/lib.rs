//! Fast decode kernels for Qwen4-35B-A3B (kernels/k-q4f) and their host side: typed launches over fe-q4's f32
//! activations and weight layouts, the per-layer hc-mix and MoE sequences, CPU references (`refs`), and
//! `q4f-check` (every kernel against `refs` at 1, 3, 8, 16 and 32 rows, the row-independence check, microbench).
pub mod refs;

use anyhow::{ensure, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};

pub static K_Q4F_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_q4f.cubin"));
/// Kernels Q4f::go may launch with programmatic dependent launch (each waits in kcommon::pdl_wait first).
pub const PDL_KERNELS: &[&str] = &["q4f_gemv", "q4f_gemv_c2", "q4f_gemv_c4", "q4f_gemv_tc", "q4f_gemv_tc_g1", "q4f_gemv_tc_g2",
    "q4f_gemv_tc_g4", "q4f_gemv_tc_g8", "q4f_gemv_tc32", "q4f_gemv_f8", "q4f_gemv_f4", "q4f_gemv_f8_x1", "q4f_gemv_f4_x1", "q4f_gdn_rec", "q4f_gdn_conv_seg",
    "q4f_gdn_rec_seg", "q4f_gdn_conv_lay", "q4f_gdn_rec_lay", "q4f_gdn_fused_seg", "q4f_rmsnorm", "q4f_upmix", "q4f_hc_front", "q4f_upmix16", "q4f_hc_front_e", "q4f_upmix16_e", "q4f_hc_front_d", "q4f_hc_front_de", "q4f_hc_upmix", "q4f_hc_down",
    "q4f_moe_route", "q4f_lg_route", "q4f_moe_gur_r80", "q4f_moe_gur_r64", "q4f_moe_dnr_r48", "q4f_moe_gu", "q4f_moe_dn", "q4f_moe_comb", "q4f_moe_tail", "q4f_moe_gu_g", "q4f_moe_dn_g",
    "q4f_moe_gur", "q4f_moe_dnr", "q4f_moe_gup", "q4f_moe_dnp",
    "q4f_ple_post", "q4f_qsa_topk", "q4f_attn", "q4f_attn_merge", "q4f_idx_score", "q4f_attn_ptc", "q4f_idx_score_rows",
    "q4f_attn_sel", "q4f_attn_sel1", "q4f_rcp", "q4f_top16_part", "q4f_top16_merge"];

/// Rows a decode / verify step may carry (items x rows).
pub const MAXROWS: usize = 32;
/// Dynamic shared memory of q4f_gdn_chunk (kernels/k-q4f/src/gdn.rs GDN_TC_SMEM).
pub const GDN_TC_SMEM: u32 = 21508 * 4;
/// Dynamic shared memory of q4f_moe_ggu / q4f_moe_gdn (moep.rs G_SMEM).
pub const G_SMEM: u32 = 4 * (2 * 128 * 64 + 2 * 128 * 8);
/// Dynamic shared memory of q4f_gemm_tcs (tc.rs TS_SMEM).
pub const TS_SMEM: u32 = 2 * 128 * 144 + 2 * 3 * 64 * 144;
/// Dynamic shared memory of q4f_attn_ptc (qsa.rs PT_SMEM).
pub const PT_SMEM: u32 = 4 * 32 * 512 + 8 * 32 * 9 * 4 + 1024 * 4;
/// Dynamic shared memory of q4f_hc_upmix (hcup.rs HU_SMEM).
pub const HU_SMEM: u32 = 128 * 4 * 32 * 4;
/// Dynamic shared memory of q4f_hc_down (hcup.rs HD_SMEM).
pub const HD_SMEM: u32 = 3 * (64 * 32 * 2 + 128 * 32 * 2);
/// Dynamic shared memory of q4f_attn_sel (qsa.rs AS_SMEM).
pub const AS_SMEM: u32 = 4 * 32 * 512 + 4 * 32 * 9 * 4 + 32 * 9 * 4 + 16 * 4;
/// Dynamic shared memory of q4f_attn_sel1 (qsa.rs AS1_SMEM).
pub const AS1_SMEM: u32 = 2 * 32 * 512 + 4 * 32 * 9 * 4 + 32 * 9 * 4 + 16 * 4;
pub const D: usize = 2048;
pub const HC: usize = 4;
pub const HCD: usize = D * HC;
pub const LOWRANK: usize = 256;
pub const F: usize = 512;
pub const E: usize = 256;
pub const TOPK: usize = 8;
/// MoE router launch output: [router 256 | shared gate 1 | shared gate_up 1024], f32, row stride LG_LD.
pub const LG_COLS: usize = 1281;
pub const LG_LD: usize = 1284;
/// hc down|inject launch output: [silu(lowrank / 4) 256 | inject / 4 4], f32, row stride LO_LD.
pub const LO_LD: usize = 264;
pub const GU_CPW: u32 = 2;
pub const DN_CPW: u32 = 4;
pub const DNR_CPW: u32 = 8;
/// Dynamic smem of q4f_moe_gup / dnp (moe.rs PU_STAGES x PU_BYTES).
pub const PU_SMEM: u32 = 4 * 18432;

/// GEMV epilogue (kernels/k-q4f/src/gemv.rs), v = scale * x . w.
#[derive(Clone, Copy, Debug)]
pub enum Epi {
    /// y = v
    Set,
    /// y = y + v
    Acc,
    /// segment 0: y = silu(v); other segments y = v
    SiluSeg0,
    /// y = the hc streams [r][4][n0]: y[r][s][col] += v * 2 sigmoid(inj[r ldi + s])
    HcCombine { inj: DevPtr, ldi: usize },
}

/// Warps per column for a GEMV of N columns and K inputs: the smallest of 1, 2, 4, 8 that gives >= 192 blocks
/// (4 a SM). Depends on the shape only, so a row's bits never depend on the row count.
pub fn ks_for(n: usize, k: usize) -> u32 {
    let mut ks = 1u32;
    while ks < 8 && n * (ks as usize) / 8 < 192 && k % (16 * ks as usize) == 0 {
        ks *= 2;
    }
    ks
}

/// Split-K for the tensor-core GEMV (16 columns a warp): >= 384 warps (8 a SM) when K allows.
pub fn ks_tc(n: usize, k: usize) -> u32 {
    let mut ks = 1u32;
    while ks < 8 && n.div_ceil(16) * (ks as usize) < std::env::var("Q4F_TC_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(384) && k % (128 * ks as usize) == 0 {
        ks *= 2;
    }
    ks
}

/// One CPU-experts MoE call ([`Q4f::moe_off`]) through the mailbox of fe-q4cpu (pool.rs; pinned, mapped host
/// memory): mapped addresses of its seq / done words, header [layer, n_rows, n_items], items, x [rows][2048] f32 and
/// y [items][2048] bf16.
pub struct Offload {
    pub seq_p: DevPtr,
    pub done_p: DevPtr,
    pub hdr: DevPtr,
    pub items: DevPtr,
    pub x: DevPtr,
    pub y: DevPtr,
    pub layer: u32,
    pub seq: u32,
}

/// One MoE layer as fe-q4 holds it (see kernels/k-q4f/src/moe.rs for the layouts).
#[derive(Clone, Copy, Debug)]
pub struct MoeW {
    /// bf16 [256][2048]
    pub router: DevPtr,
    /// bf16 [1][2048]
    pub sh_gate: DevPtr,
    /// bf16 [1024][2048] (gate rows then up rows)
    pub sh_gu: DevPtr,
    /// bf16 [2048][512]
    pub sh_down: DevPtr,
    pub gu_c: DevPtr,
    pub gu_s: DevPtr,
    pub gs_gu: DevPtr,
    pub in_gu: DevPtr,
    pub dn_c: DevPtr,
    pub dn_s: DevPtr,
    pub gs_dn: DevPtr,
    pub in_dn: DevPtr,
    /// the route kernel's per-expert input scales ([256], by expert id; = in_gu without a resident subset)
    pub in_gu_full: DevPtr,
    /// resident subset: [256] i32 expert -> slot on the card, or 1024 + expert (CPU); NULL = every expert on the card
    pub emap: DevPtr,
}

/// One Qwen4MoeTextGatedResidual: norm f32 [8192] (1 + w folded), bf16 down [256][8192], up [8192][256],
/// inject [4][8192] (null for the final mixer).
#[derive(Clone, Copy, Debug)]
pub struct HcW {
    pub norm: DevPtr,
    pub down: DevPtr,
    pub up: DevPtr,
    pub inject: DevPtr,
}

/// Scratch for MAXROWS rows, reusable across layers.
pub struct Ws {
    pub lg: DeviceBuffer<f32>,
    pub ids: DeviceBuffer<i32>,
    pub wts: DeviceBuffer<f32>,
    pub order: DeviceBuffer<u32>,
    pub sact: DeviceBuffer<f32>,
    pub a: DeviceBuffer<f32>,
    pub y: DeviceBuffer<f32>,
    pub sh: DeviceBuffer<f32>,
    /// hc: normed streams [rows][4][2048], [lowrank | inject] [rows][LO_LD]
    pub xn: DeviceBuffer<f32>,
    pub lo: DeviceBuffer<f32>,
    /// items' NVFP4 x as exact f16x2 [items][128 blocks][8] and block scales [items][128]
    pub xq: DeviceBuffer<u32>,
    pub xs: DeviceBuffer<f32>,
    /// q4f_hc_front: warp partials [MAXROWS / 16][LO_LD][8][16] and the column-group counters (zero between launches)
    pub hpart: DeviceBuffer<f32>,
    pub hcnt: DeviceBuffer<u32>,
    /// q4f_moe_tail's (row, column block) counters (zero between launches)
    pub mcnt: DeviceBuffer<u32>,
    /// the route's run words per order position (q4f_moe_gur / dnr)
    pub runs: DeviceBuffer<u32>,
    /// the down GEMV's NVFP4 act codes from q4f_moe_gur (Q4F_MOE_XQD): [items][32 blocks][8] + scales [items][32]
    pub xqd: DeviceBuffer<u32>,
    pub xsd: DeviceBuffer<f32>,
    /// q4f_lg_route's counters ([16-row group][128], zero between launches)
    pub rcnt: DeviceBuffer<u32>,
}

impl Ws {
    pub fn new() -> Result<Ws> {
        let r = MAXROWS;
        Ok(Ws {
            lg: DeviceBuffer::zeroed(r * LG_LD)?,
            ids: DeviceBuffer::zeroed(r * TOPK)?,
            wts: DeviceBuffer::zeroed(r * TOPK)?,
            order: DeviceBuffer::zeroed(r * TOPK)?,
            sact: DeviceBuffer::zeroed(r * F)?,
            a: DeviceBuffer::zeroed(r * TOPK * F)?,
            y: DeviceBuffer::zeroed(r * TOPK * D)?,
            sh: DeviceBuffer::zeroed(r * D)?,
            xn: DeviceBuffer::zeroed(r * HCD)?,
            lo: DeviceBuffer::zeroed(r * LO_LD)?,
            xq: DeviceBuffer::zeroed(r * TOPK * 1024)?,
            xs: DeviceBuffer::zeroed(r * TOPK * 128)?,
            hpart: DeviceBuffer::zeroed(r.div_ceil(4) * LO_LD * 8 * 16)?,
            hcnt: DeviceBuffer::zeroed(r.div_ceil(4) * 64)?,
            mcnt: DeviceBuffer::zeroed(r * 64)?,
            runs: DeviceBuffer::zeroed(r * TOPK)?,
            xqd: DeviceBuffer::zeroed(r * TOPK * 32 * 8)?,
            xsd: DeviceBuffer::zeroed(r * TOPK * 32)?,
            rcnt: DeviceBuffer::zeroed(MAXROWS.div_ceil(16) * 128)?,
        })
    }
}

pub struct Q4f {
    pub module: Module,
    pub gemv: Function,
    pub gemv_c2: Function,
    pub gemv_c4: Function,
    pub gemv_tc: Function,
    /// the 0.12.0 forms of q4f_gemv / _c2 / _c4 / q4f_gemv_tc, used when Q4_PDL is off (faster there on an RTX 5060 Ti)
    pub gemv_np: Function,
    pub gemv_c2_np: Function,
    pub gemv_c4_np: Function,
    pub gemv_tc_np: Function,
    /// q4f_gemv_tc_g{1,2,4,8}: the same GEMV with one 16-column group a block (same bits); used when n / 16 groups
    /// >= tc_geom (env Q4F_TC_GEOM, default 0 = never)
    pub gemv_tc_g: [Function; 4],
    pub tc_geom: std::cell::Cell<usize>,
    /// programmatic dependent launch for the decode kernels (env Q4_PDL, default 1 since r6b; 0 = off): each waits in
    /// kcommon::pdl_wait before it touches what earlier kernels wrote (weights may be read before), so the bits are
    /// unchanged; the launch overlaps the previous kernel's tail. Kernels launched this way: PDL_KERNELS.
    pub pdl: std::cell::Cell<bool>,
    /// with PDL, 64-k weight steps a tensor-core GEMV warp prefetches into L2 before its wait (env Q4_PDL_PF, 0..255,
    /// default 4)
    pub pdl_pf: std::cell::Cell<u32>,
    pub gemm_tc: Function,
    pub sort: Function,
    pub pq: Function,
    pub pgu: Function,
    pub pdn: Function,
    pub ggu: Function,
    pub gdn: Function,
    pub ggu64: Function,
    pub pqr: Function,
    /// prompt MoE x quant one block a row (Q4F_PQ_ROWS, default on; same codes)
    pub pq_rows: std::cell::Cell<bool>,
    pub gdn64: Function,
    /// prompt MoE through the smem-staged 128-item kernels (env Q4F_PMOE_SMEM=0: the 64-item register kernels)
    pub pmoe_smem: std::cell::Cell<bool>,
    pub pmix: Function,
    pub topk: Function,
    /// decode MoE: quantize each item's x once in the route kernel (env Q4F_XQ_ONCE=0 turns it off)
    pub xq_once: bool,
    pub gdn_chunk: Function,
    /// q4f_gdn_chunk of a Q4_TP slice: 8 / 6 / 5 key heads
    pub gdn_chunk_k: [(usize, Function); 3],
    /// the card's SMs (the GDN prompt scan's value-column parts)
    pub sms: usize,
    pub ple_post: Function,
    pub gdn_rec: Function,
    pub idx_score: Function,
    pub attn_ptc: Function,
    pub gemm_tcs: Function,
    pub rcp: Function,
    pub idx_rows: Function,
    pub attn_sel: Function,
    pub attn_sel1: Function,
    /// prompt attn_sel with one K / V buffer (q4f_attn_sel1, same bits, 2 blocks an SM; Q4F_ATTN_SEL1, default on)
    pub attn_sel1_on: std::cell::Cell<bool>,
    pub hc_upmix: Function,
    pub hc_down: Function,
    pub gu_g: Function,
    pub gdn_conv_seg: Function,
    pub gdn_rec_seg: Function,
    /// q4f_gdn_conv_lay / q4f_gdn_rec_lay: the commit replay of every GDN layer in one launch each (layer table)
    pub gdn_conv_lay: Function,
    pub gdn_rec_lay: Function,
    pub dn_g: Function,
    /// Recipe B staged CPU experts: compact-item x quant (pxq / pxs) and the bf16 store of their down outputs
    pub stage_qx: Function,
    pub stage_y: Function,
    /// Decode MoE expert-major (q4f_moe_gu_g / dn_g: each expert's rows read once for all its items; same bits).
    /// Env Q4F_MOE_GROUP=1 (default off: no gain measured at 16-32 rows).
    pub moe_group: std::cell::Cell<bool>,
    /// Decode MoE by expert runs: q4f_moe_gur (Q4F_MOE_GUR=1) / q4f_moe_dnr (Q4F_MOE_DNR=1), chunks of at most
    /// moe_rg positions of a run a block (Q4F_MOE_RG, default 4); same bits
    pub moe_gur: std::cell::Cell<bool>,
    pub moe_dnr: std::cell::Cell<bool>,
    pub moe_rg: std::cell::Cell<u32>,
    /// with q4f_moe_gur: the shared down GEMV in gur's grid (Q4F_MOE_GUSH=1), no tail; same bits
    pub moe_gush: std::cell::Cell<bool>,
    /// planted fault for the checks only (q4f-check moek arm "plant"): q4f_moe_gur sums in another order
    pub moe_plant: std::cell::Cell<bool>,
    /// planted fault for the gate (Q4F_MOE_PLANT=2): q4f_moe_dnr's lane 31 drops its K block
    pub moe_plant_drop: std::cell::Cell<bool>,
    /// with gush + dnr: q4f_moe_comb folded into q4f_moe_dnr (last item of a row combines; Q4F_MOE_DNRC=1); same bits
    pub moe_dnrc: std::cell::Cell<bool>,
    /// pipelined persistent forms (Q4F_MOE_GUP=1 / Q4F_MOE_DNP=1, blocks Q4F_MOE_PNB, default 48): same bits
    pub moe_gup: std::cell::Cell<bool>,
    pub moe_dnp: std::cell::Cell<bool>,
    pub moe_pnb: std::cell::Cell<u32>,
    /// route L2 prefetch of the gate/up weights of the first k experts (Q4F_MOE_RPF, 0 off; expert-run path)
    pub moe_rpf: std::cell::Cell<u32>,
    /// q4f_moe_gur: the last k order positions prefetch their down weights (Q4F_MOE_DPF, 0 off)
    pub moe_dpf: std::cell::Cell<u32>,
    /// q4f_moe_dnr runs the order backwards (Q4F_MOE_DREV)
    pub moe_drev: std::cell::Cell<bool>,
    /// timing ablation only (q4f-check moek "skipN"; wrong output): skip launches, bits 1 router GEMV, 2 route,
    /// 4 gate/up stage, 8 down stage, 16 comb, 32 shared down GEMV
    pub moe_skip: std::cell::Cell<u32>,
    /// q4f_moe_gur quantises the act for q4f_moe_dnr (Q4F_MOE_XQD)
    pub moe_xqd: std::cell::Cell<bool>,
    /// q4f_moe_gur / dnr: packed scale loads (Q4F_MOE_SPK)
    pub moe_spk: std::cell::Cell<bool>,
    /// the shared down GEMV in q4f_moe_dnr's grid (Q4F_MOE_DNSH; instead of gush)
    pub moe_dnsh: std::cell::Cell<bool>,
    /// the shared gate/up GEMV in q4f_moe_gur's grid and the shared down (act computed on load from lg) in
    /// q4f_moe_dnr's; the router launch keeps router | shared gate (Q4F_MOE_SGU)
    pub moe_sgu: std::cell::Cell<bool>,
    /// at <= this many rows the 1-row form runs instead of sgu: shared down in gur's grid (gush) and the comb folded
    /// into dnr (dnrc) (Q4F_MOE_DNRC_ROWS, default 1; needs moe_dnrc)
    pub moe_dnrc_rows: std::cell::Cell<u32>,
    pub gup: Function,
    pub dnp: Function,
    pub gur: Function,
    pub dnr: Function,
    pub gur80: Function,
    pub gur64: Function,
    pub dnr48: Function,
    /// register caps of q4f_moe_gur (Q4F_MOE_GREG = 80 / 64, else none) and q4f_moe_dnr (Q4F_MOE_DREG = 48)
    pub moe_greg: std::cell::Cell<u32>,
    pub moe_dreg: std::cell::Cell<u32>,
    /// q4f_moe_tail: dn + shared down + comb in one launch (env Q4F_MOE_TAIL, default on; 0 = the old 3 launches; same bits)
    pub moe_tail_on: std::cell::Cell<bool>,
    /// q4f_lg_route: router-logit GEMV + q4f_moe_route in one launch (env Q4F_LG_ROUTE=1; same bits)
    pub lg_route_on: std::cell::Cell<bool>,
    pub lg_route: Function,
    /// the tail only up to this many rows (env Q4F_MOE_TAIL_ROWS, default 4: it wins at 1-4 rows, not at 16); the old 3 launches above it (same bits)
    pub moe_tail_rows: std::cell::Cell<usize>,
    pub moe_tail: Function,
    /// q4f_gdn_fused_seg: decode GDN conv + rec + gnorm + verify copy in one launch (env Q4F_GDN_FUSED=1; same bits)
    pub gdn_fused_on: std::cell::Cell<bool>,
    pub gdn_fused: Function,
    /// test only: q4f_gdn_fused_seg's reversed block mapping (the bits must not change)
    pub gdn_rev: std::cell::Cell<u32>,
    /// its counters: [row][nvh] gnorm, then from 65536 [slot][nkh] conv state (zero between launches)
    pub gcnt: DeviceBuffer<u32>,
    /// The hc path (mix, combines, PLE add, MoE output) at the reference's bf16 rounding points (env Q4F_HC_BF16,
    /// default on; 0 = the f32 bits).
    pub hc_bf16: std::cell::Cell<bool>,
    /// the hc streams (`res` of hc_mix / moe / moe_prompt / HcCombine / hc_upmix) are stored as bf16 [rows][4][2048] u16
    pub res_bf16: std::cell::Cell<bool>,
    /// decode / verify shared act at the reference points (Q4F_SACT_DEC, default on; the prompt MoE follows hc_bf16)
    pub sact_dec: std::cell::Cell<bool>,
    /// blocks per 16-row group in the decode / verify route (Q4F_ROUTE_NY, default 8; 1 = one block, same bits)
    pub route_ny: std::cell::Cell<u32>,
    /// GDN reference bf16 points, flags of k-q4f gdn.rs: 1 conv out r(silu(acc)), 2 conv out r(silu(r(acc))),
    /// 4 beta r(sigmoid(b)) (Q4F_GDN_BF16, default 0; the engine sets it)
    pub gdn_bf16: std::cell::Cell<u32>,
    /// attention output gating at the reference bf16 points (q4f_attn / merge / ptc / sel fl & 1): o_b = r(o),
    /// g = r(sigmoid(gate)), out = r(o_b g) (Q4F_ATTN_BF16, default off; the engine sets it)
    pub attn_bf16: std::cell::Cell<bool>,
    /// prompt MoE smem GEMMs over 64-item tiles (Q4F_PMOE_T64, default off: no faster at 2048 rows; same bits as 128)
    pub pmoe_t64: std::cell::Cell<bool>,
    /// q4f_gemm_tcs skips the lo / mid products of bf16-valued x k-tiles (same bits, no speed gain measured: L2-bound; Q4F_GEMM_SKIP, default off)
    pub gemm_skip: std::cell::Cell<bool>,
    /// Prompt attention: q4f_attn_sel (one block a row) instead of q4f_attn_ptc (env Q4F_ATTN_SEL, default on).
    pub attn_sel_on: std::cell::Cell<bool>,
    /// prompt GEMMs through the smem-staged kernel (bit-identical; env Q4F_GEMM_SMEM=0: q4f_gemm_tc)
    pub gemm_smem: std::cell::Cell<bool>,
    pub attn: Function,
    pub attn_merge: Function,
    /// GEMV path by shape: tensor-core form when `n >= tc_min_n` (env Q4F_TC_MIN_N, default 1024; 0 = always,
    /// huge = never). The choice depends on the shape only, so every row count takes the same path.
    pub tc_min_n: usize,
    /// columns a warp group by rows (env Q4F_CPW = 1, 2 or 4 pins it; results are identical for every choice)
    pub cpw: Option<u32>,
    pub rmsnorm: Function,
    pub upmix: Function,
    /// decode hc mix: q4f_hc_front (norm + down/inject GEMV + inject copy in one launch) and q4f_upmix16 (weights
    /// read once for 16 rows); the same bits as q4f_rmsnorm + q4f_gemv ks 8 + copy and q4f_upmix
    /// (env Q4F_HC_FRONT, default on; 0 = the three-launch path)
    pub hc_front: Function,
    pub upmix16: Function,
    /// with PDL, the hc front and upmix16 read their first weights before the wait (q4f_hc_front_e / q4f_upmix16_e;
    /// env Q4_PDL_HC=1, default 0: served A B C D D C B A put pf 4 without them first)
    pub hc_front_e: Function,
    pub upmix16_e: Function,
    /// the hc front with all of a warp's weight columns read at the top (q4f_hc_front_d / _de; env Q4F_HC_DEEP=1,
    /// default off; only when cb <= 24)
    pub hc_front_d: Function,
    pub hc_front_de: Function,
    pub hc_deep: std::cell::Cell<bool>,
    pub pdl_hc: std::cell::Cell<bool>,
    pub hc_front_on: std::cell::Cell<bool>,
    /// drafter head (tcx.rs): bf16 tensor-core GEMV for <= 32 rows a block, its e4m3 form, the e4m3 copy, two-pass top-16
    pub gemv_tc32: Function,
    pub gemv_f8: Function,
    pub f8_quant: Function,
    pub gemv_f4: Function,
    /// drafter heads with x rounded once to bf16 (env Q4_DFLASH_X1=1; default off: the three-way split)
    pub gemv_f8_x1: Function,
    pub gemv_f4_x1: Function,
    pub head_x1: std::cell::Cell<bool>,
    pub f4_quant: Function,
    pub top16_part: Function,
    pub top16_merge: Function,
    /// two-pass row argmax (largest value, lowest index on equal maxima)
    pub argmax_part: Function,
    pub argmax_fin: Function,
    /// certified lm_head screen (lms.rs, [`LmScreen`])
    pub lms_rows: Function,
    pub lms_hn: Function,
    pub lms_part: Function,
    pub lms_cand: Function,
    pub lms_gather: Function,
    pub lms_argmax: Function,
    /// columns a q4f_hc_front block (env Q4F_HC_CB, default 22)
    pub hc_cb: std::cell::Cell<u32>,
    /// rows a q4f_hc_front block above 8 rows (env Q4F_HC_RPB, 4..16, default 16; 8 measured slower at 16 rows)
    pub hc_rpb: std::cell::Cell<u32>,
    pub route: Function,
    pub gu: Function,
    pub dn: Function,
    pub comb: Function,
    pub off_items: Function,
    /// tensor parallel (fe-q4 Q4_TP, tp.rs of k-q4f): the LL all-reduce, the MoE finish after it, the argmax value
    /// gather; tp_partial: the MoE comb writes only this rank routed sum to moe_out (q4f_moe_comb fl & 8)
    pub tp_ar: Function,
    pub tp_fin: Function,
    pub tp_take: Function,
    pub tp_bulk: Function,
    pub tp_rs: Function,
    pub tp_partial: std::cell::Cell<bool>,
}

const NULL: DevPtr = DevPtr(0);

impl Q4f {
    pub fn load() -> Result<Q4f> {
        let module = Module::load(K_Q4F_CUBIN)?;
        let f = |n: &str| module.function(n);
        Ok(Q4f {
            gemv: f("q4f_gemv")?,
            gemv_c2: f("q4f_gemv_c2")?,
            gemv_c4: f("q4f_gemv_c4")?,
            gemv_tc: f("q4f_gemv_tc")?,
            gemv_np: f("q4f_gemv_np")?,
            gemv_c2_np: f("q4f_gemv_c2_np")?,
            gemv_c4_np: f("q4f_gemv_c4_np")?,
            gemv_tc_np: f("q4f_gemv_tc_np")?,
            gemv_tc_g: [f("q4f_gemv_tc_g1")?, f("q4f_gemv_tc_g2")?, f("q4f_gemv_tc_g4")?, f("q4f_gemv_tc_g8")?],
            tc_geom: std::cell::Cell::new(std::env::var("Q4F_TC_GEOM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)),
            pdl: std::cell::Cell::new(std::env::var("Q4_PDL").map(|v| v != "0").unwrap_or(true)),
            pdl_pf: std::cell::Cell::new(std::env::var("Q4_PDL_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(4u32).min(255)),
            gemm_tc: f("q4f_gemm_tc")?,
            sort: f("q4f_moe_sort")?,
            pq: f("q4f_moe_pq")?,
            pqr: f("q4f_moe_pqr")?,
            pq_rows: std::cell::Cell::new(std::env::var("Q4F_PQ_ROWS").map(|v| v != "0").unwrap_or(true)),
            pgu: f("q4f_moe_pgu")?,
            pdn: f("q4f_moe_pdn")?,
            ggu: {
                let k = f("q4f_moe_ggu")?;
                k.set_max_dynamic_smem(G_SMEM)?;
                k
            },
            gdn: {
                let k = f("q4f_moe_gdn")?;
                k.set_max_dynamic_smem(G_SMEM)?;
                k
            },
            ggu64: {
                let k = f("q4f_moe_ggu64")?;
                k.set_max_dynamic_smem(G_SMEM)?;
                k
            },
            gdn64: {
                let k = f("q4f_moe_gdn64")?;
                k.set_max_dynamic_smem(G_SMEM)?;
                k
            },
            pmoe_smem: std::cell::Cell::new(std::env::var("Q4F_PMOE_SMEM").map(|v| v != "0").unwrap_or(true)),
            pmix: f("q4f_hc_pmix")?,
            topk: f("q4f_qsa_topk")?,
            ple_post: f("q4f_ple_post")?,
            gdn_rec: f("q4f_gdn_rec")?,
            idx_score: f("q4f_idx_score")?,
            rcp: f("q4f_rcp")?,
            idx_rows: f("q4f_idx_score_rows")?,
            hc_down: f("q4f_hc_down")?,
            gu_g: f("q4f_moe_gu_g")?,
            gdn_conv_seg: f("q4f_gdn_conv_seg")?,
            gdn_rec_seg: f("q4f_gdn_rec_seg")?,
            gdn_conv_lay: f("q4f_gdn_conv_lay")?,
            gdn_rec_lay: f("q4f_gdn_rec_lay")?,
            dn_g: f("q4f_moe_dn_g")?,
            stage_qx: f("q4f_stage_qx")?,
            stage_y: f("q4f_stage_y")?,
            moe_tail_on: std::cell::Cell::new(std::env::var("Q4F_MOE_TAIL").map(|v| v != "0").unwrap_or(true)),
            moe_tail_rows: std::cell::Cell::new(std::env::var("Q4F_MOE_TAIL_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4)),
            moe_tail: f("q4f_moe_tail")?,
            lg_route_on: std::cell::Cell::new(std::env::var("Q4F_LG_ROUTE").map(|v| v == "1").unwrap_or(false)),
            lg_route: f("q4f_lg_route")?,
            gdn_fused_on: std::cell::Cell::new(std::env::var("Q4F_GDN_FUSED").map(|v| v == "1").unwrap_or(false)),
            gdn_fused: f("q4f_gdn_fused_seg")?,
            gdn_rev: std::cell::Cell::new(0),
            gcnt: DeviceBuffer::zeroed(65536 + 256 * 64)?,
            moe_group: std::cell::Cell::new(std::env::var("Q4F_MOE_GROUP").map(|v| v == "1").unwrap_or(false)),
            moe_gur: std::cell::Cell::new(std::env::var("Q4F_MOE_GUR").map(|v| v != "0").unwrap_or(true)),
            moe_dnr: std::cell::Cell::new(std::env::var("Q4F_MOE_DNR").map(|v| v != "0").unwrap_or(true)),
            moe_rg: std::cell::Cell::new(std::env::var("Q4F_MOE_RG").ok().and_then(|v| v.parse().ok()).unwrap_or(4u32).clamp(1, 256)),
            moe_plant: std::cell::Cell::new(std::env::var("Q4F_MOE_PLANT").map(|v| v == "1").unwrap_or(false)),
            moe_plant_drop: std::cell::Cell::new(std::env::var("Q4F_MOE_PLANT").map(|v| v == "2").unwrap_or(false)),
            moe_gup: std::cell::Cell::new(std::env::var("Q4F_MOE_GUP").map(|v| v == "1").unwrap_or(false)),
            moe_dnp: std::cell::Cell::new(std::env::var("Q4F_MOE_DNP").map(|v| v == "1").unwrap_or(false)),
            moe_rpf: std::cell::Cell::new(std::env::var("Q4F_MOE_RPF").ok().and_then(|v| v.parse().ok()).unwrap_or(0u32).min(16)),
            moe_dpf: std::cell::Cell::new(std::env::var("Q4F_MOE_DPF").ok().and_then(|v| v.parse().ok()).unwrap_or(0u32).min(255)),
            moe_skip: std::cell::Cell::new(0),
            moe_dnrc_rows: std::cell::Cell::new(std::env::var("Q4F_MOE_DNRC_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1u32)),
            moe_sgu: std::cell::Cell::new(std::env::var("Q4F_MOE_SGU").map(|v| v != "0").unwrap_or(true)),
            moe_dnsh: std::cell::Cell::new(std::env::var("Q4F_MOE_DNSH").map(|v| v == "1").unwrap_or(false)),
            moe_spk: std::cell::Cell::new(std::env::var("Q4F_MOE_SPK").map(|v| v != "0").unwrap_or(true)),
            moe_xqd: std::cell::Cell::new(std::env::var("Q4F_MOE_XQD").map(|v| v != "0").unwrap_or(true)),
            moe_drev: std::cell::Cell::new(std::env::var("Q4F_MOE_DREV").map(|v| v == "1").unwrap_or(false)),
            moe_pnb: std::cell::Cell::new(std::env::var("Q4F_MOE_PNB").ok().and_then(|v| v.parse().ok()).unwrap_or(48u32).clamp(1, 1024)),
            gup: {
                let k = f("q4f_moe_gup")?;
                k.set_max_dynamic_smem(PU_SMEM)?;
                k
            },
            dnp: {
                let k = f("q4f_moe_dnp")?;
                k.set_max_dynamic_smem(PU_SMEM)?;
                k
            },
            moe_dnrc: std::cell::Cell::new(std::env::var("Q4F_MOE_DNRC").map(|v| v != "0").unwrap_or(true)),
            moe_gush: std::cell::Cell::new(std::env::var("Q4F_MOE_GUSH").map(|v| v == "1").unwrap_or(false)),
            gur: f("q4f_moe_gur")?,
            dnr: f("q4f_moe_dnr")?,
            gur80: f("q4f_moe_gur_r80")?,
            gur64: f("q4f_moe_gur_r64")?,
            dnr48: f("q4f_moe_dnr_r48")?,
            moe_greg: std::cell::Cell::new(std::env::var("Q4F_MOE_GREG").ok().and_then(|v| v.parse().ok()).unwrap_or(0u32)),
            moe_dreg: std::cell::Cell::new(std::env::var("Q4F_MOE_DREG").ok().and_then(|v| v.parse().ok()).unwrap_or(0u32)),
            hc_bf16: std::cell::Cell::new(std::env::var("Q4F_HC_BF16").map(|v| v != "0").unwrap_or(true)),
            res_bf16: std::cell::Cell::new(false),
            sact_dec: std::cell::Cell::new(std::env::var("Q4F_SACT_DEC").map(|v| v != "0").unwrap_or(true)),
            attn_bf16: std::cell::Cell::new(std::env::var("Q4F_ATTN_BF16").map(|v| v != "0").unwrap_or(false)),
            gdn_bf16: std::cell::Cell::new(std::env::var("Q4F_GDN_BF16").ok().and_then(|v| v.parse().ok()).unwrap_or(0u32) & 7),
            route_ny: std::cell::Cell::new(std::env::var("Q4F_ROUTE_NY").ok().and_then(|v| v.parse().ok()).unwrap_or(8u32).clamp(1, 8)),
            pmoe_t64: std::cell::Cell::new(std::env::var("Q4F_PMOE_T64").map(|v| v != "0").unwrap_or(false)),
            gemm_skip: std::cell::Cell::new(std::env::var("Q4F_GEMM_SKIP").map(|v| v != "0").unwrap_or(false)),
            hc_upmix: {
                let k = f("q4f_hc_upmix")?;
                k.set_max_dynamic_smem(HU_SMEM)?;
                k
            },
            attn_sel: {
                let k = f("q4f_attn_sel")?;
                k.set_max_dynamic_smem(AS_SMEM)?;
                k
            },
            attn_sel1: f("q4f_attn_sel1")?,
            attn_sel1_on: std::cell::Cell::new(std::env::var("Q4F_ATTN_SEL1").map(|v| v != "0").unwrap_or(true)),
            attn_sel_on: std::cell::Cell::new(std::env::var("Q4F_ATTN_SEL").map(|v| v != "0").unwrap_or(true)),
            gemm_tcs: {
                let k = f("q4f_gemm_tcs")?;
                k.set_max_dynamic_smem(TS_SMEM)?;
                k
            },
            gemm_smem: std::cell::Cell::new(std::env::var("Q4F_GEMM_SMEM").map(|v| v != "0").unwrap_or(true)),
            attn_ptc: {
                let k = f("q4f_attn_ptc")?;
                k.set_max_dynamic_smem(PT_SMEM)?;
                k
            },
            xq_once: std::env::var("Q4F_XQ_ONCE").map(|v| v != "0").unwrap_or(true),
            gdn_chunk: {
                let k = f("q4f_gdn_chunk")?;
                k.set_max_dynamic_smem(GDN_TC_SMEM)?;
                k
            },
            sms: fe_cuda::current_sm_count().max(1) as usize,
            gdn_chunk_k: {
                let g = |n: usize| -> Result<(usize, Function)> {
                    let k = f(&format!("q4f_gdn_chunk_k{n}"))?;
                    k.set_max_dynamic_smem(GDN_TC_SMEM)?;
                    Ok((n, k))
                };
                [g(8)?, g(6)?, g(5)?]
            },
            attn: f("q4f_attn")?,
            attn_merge: f("q4f_attn_merge")?,
            tc_min_n: std::env::var("Q4F_TC_MIN_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1024),
            cpw: std::env::var("Q4F_CPW").ok().and_then(|v| v.parse().ok()).filter(|c| matches!(c, 1 | 2 | 4)),
            rmsnorm: f("q4f_rmsnorm")?,
            upmix: f("q4f_upmix")?,
            hc_front: {
                let k = f("q4f_hc_front")?;
                k.set_max_dynamic_smem(16 * 4096)?;
                k
            },
            upmix16: f("q4f_upmix16")?,
            hc_front_e: {
                let k = f("q4f_hc_front_e")?;
                k.set_max_dynamic_smem(16 * 4096)?;
                k
            },
            upmix16_e: f("q4f_upmix16_e")?,
            hc_front_d: {
                let k = f("q4f_hc_front_d")?;
                k.set_max_dynamic_smem(16 * 4096)?;
                k
            },
            hc_front_de: {
                let k = f("q4f_hc_front_de")?;
                k.set_max_dynamic_smem(16 * 4096)?;
                k
            },
            hc_deep: std::cell::Cell::new(std::env::var("Q4F_HC_DEEP").is_ok_and(|v| v == "1")),
            pdl_hc: std::cell::Cell::new(std::env::var("Q4_PDL_HC").is_ok_and(|v| v == "1")),
            gemv_tc32: f("q4f_gemv_tc32")?,
            gemv_f8: f("q4f_gemv_f8")?,
            f8_quant: f("q4f_f8_quant")?,
            gemv_f4: f("q4f_gemv_f4")?,
            gemv_f8_x1: f("q4f_gemv_f8_x1")?,
            gemv_f4_x1: f("q4f_gemv_f4_x1")?,
            head_x1: std::cell::Cell::new(std::env::var("Q4_DFLASH_X1").is_ok_and(|v| v == "1")),
            f4_quant: f("q4f_f4_quant")?,
            top16_part: f("q4f_top16_part")?,
            top16_merge: f("q4f_top16_merge")?,
            argmax_part: f("q4f_argmax_part")?,
            argmax_fin: f("q4f_argmax_fin")?,
            lms_rows: f("q4f_lms_rows")?,
            lms_hn: f("q4f_lms_hn")?,
            lms_part: f("q4f_lms_part")?,
            lms_cand: f("q4f_lms_cand")?,
            lms_gather: f("q4f_lms_gather")?,
            lms_argmax: f("q4f_lms_argmax")?,
            hc_front_on: std::cell::Cell::new(std::env::var("Q4F_HC_FRONT").map(|v| v != "0").unwrap_or(true)),
            hc_rpb: std::cell::Cell::new(std::env::var("Q4F_HC_RPB").ok().and_then(|v| v.parse().ok()).unwrap_or(16u32).clamp(4, 16)),
            hc_cb: std::cell::Cell::new(std::env::var("Q4F_HC_CB").ok().and_then(|v| v.parse().ok()).unwrap_or(22u32).clamp(8, 264)),
            route: f("q4f_moe_route")?,
            gu: f("q4f_moe_gu")?,
            dn: f("q4f_moe_dn")?,
            comb: f("q4f_moe_comb")?,
            off_items: f("q4f_off_items")?,
            tp_ar: f("q4t_ar_ll")?,
            tp_fin: f("q4t_moe_fin")?,
            tp_take: f("q4t_take")?,
            tp_bulk: f("q4t_ar_bulk")?,
            tp_rs: f("q4t_ar_rs")?,
            tp_partial: std::cell::Cell::new(false),
            module,
        })
    }

    /// y[r][col] = epi(scale * x[r] . W[col]) for any number of rows (16 a block row); columns from up to 4
    /// segments (weight, columns) with K inputs. `ks`: warps per column (`ks_for(total, k)`; 1 = the slow GEMV's
    /// exact order).
    #[allow(clippy::too_many_arguments)]
    /// Prompt rows (any count): y[r][col] = epi(scale * x[r] . W[col]), the same segments / epilogues as `gemv`.
    /// Arithmetic = the tensor-core GEMV at ks = 1 (3-way bf16 split of x, per-16-k fresh tensor-core sum, then
    /// a rounded f32 add): a row's bits depend on its own x only (chunk-invariant). K % 64 == 0.
    pub unsafe fn gemm(&self, s: &Stream, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, k: usize,
        segs: &[(DevPtr, usize)], scale: f32, epi: Epi) -> Result<()> {
        ensure!(rows >= 1 && !segs.is_empty() && segs.len() <= 4, "gemm: rows {rows}, {} segments", segs.len());
        ensure!(k % 64 == 0 && ldx % 4 == 0, "gemm: k {k} ldx {ldx}");
        let mut w = [(NULL, 0usize); 4];
        w[..segs.len()].copy_from_slice(segs);
        let n: usize = w.iter().map(|p| p.1).sum();
        let (mode, aux, ldi) = match epi {
            Epi::Set => (0u32, NULL, 0usize),
            Epi::Acc => (1, NULL, 0),
            Epi::SiluSeg0 => (if self.hc_bf16.get() { 4 } else { 2 }, NULL, 0),
            Epi::HcCombine { inj, ldi } => {
                ensure!(segs.len() == 1 && ldy >= HC * segs[0].1, "hc combine: one segment, ldy >= 4 n");
                (if self.res_bf16.get() { 6 } else if self.hc_bf16.get() { 5 } else { 3 }, inj, ldi)
            }
        };
        unsafe {
            let (f, sm) = if self.gemm_smem.get() { (&self.gemm_tcs, TS_SMEM) } else { (&self.gemm_tc, 0) };
            let mode = if self.gemm_smem.get() && self.gemm_skip.get() { mode | 0x100 } else { mode };
            s.launch(f, (rows.div_ceil(64) as u32, n.div_ceil(128) as u32), 256, sm, (y, ldy as u32, x,
                ldx as u32, rows as u32, k as u32, w[0].0, w[0].1 as u32, w[1].0, w[1].1 as u32, w[2].0, w[2].1 as u32,
                w[3].0, w[3].1 as u32, mode, scale, aux, ldi as u32))?;
        }
        Ok(())
    }

    pub unsafe fn gemv(&self, s: &Stream, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, k: usize,
        segs: &[(DevPtr, usize)], ks: u32, scale: f32, epi: Epi) -> Result<()> {
        ensure!(rows >= 1 && !segs.is_empty() && segs.len() <= 4, "gemv: rows {rows}, {} segments", segs.len());
        ensure!(matches!(ks, 1 | 2 | 4 | 8) && k % (8 * ks as usize) == 0 && ldx % 4 == 0, "gemv: k {k} ks {ks} ldx {ldx}");
        let mut w = [(NULL, 0usize); 4];
        w[..segs.len()].copy_from_slice(segs);
        let n: usize = w.iter().map(|p| p.1).sum();
        let (mode, aux, ldi) = match epi {
            Epi::Set => (0u32, NULL, 0usize),
            Epi::Acc => (1, NULL, 0),
            Epi::SiluSeg0 => (if self.hc_bf16.get() { 4 } else { 2 }, NULL, 0),
            Epi::HcCombine { inj, ldi } => {
                ensure!(segs.len() == 1 && ldy >= HC * segs[0].1, "hc combine: one segment, ldy >= 4 n");
                (if self.res_bf16.get() { 6 } else if self.hc_bf16.get() { 5 } else { 3 }, inj, ldi)
            }
        };
        if n >= self.tc_min_n {
            let ks = ks_tc(n, k);
            ensure!(k % (64 * ks as usize) == 0, "gemv tc: k {k}");
            let mode = if self.pdl.get() { mode | (self.pdl_pf.get() << 8) } else { mode };
            let geo = self.tc_geom.get();
            if geo != 0 && n.div_ceil(16) >= geo {
                let f = &self.gemv_tc_g[ks.trailing_zeros() as usize];
                unsafe {
                    self.go(s, f, (n.div_ceil(16) as u32, rows.div_ceil(16) as u32), 32 * ks, 0, (y, ldy as u32, x, ldx as u32,
                        rows as u32, k as u32, w[0].0, w[0].1 as u32, w[1].0, w[1].1 as u32, w[2].0, w[2].1 as u32, w[3].0,
                        w[3].1 as u32, mode, scale, aux, ldi as u32))?;
                }
                return Ok(());
            }
            unsafe {
                let f = if self.pdl.get() { &self.gemv_tc } else { &self.gemv_tc_np };
                self.go(s, f, (n.div_ceil(16 * 8 / ks as usize) as u32, rows.div_ceil(16) as u32), 256, 0, (y,
                    ldy as u32, x, ldx as u32, rows as u32, k as u32, w[0].0, w[0].1 as u32, w[1].0, w[1].1 as u32, w[2].0,
                    w[2].1 as u32, w[3].0, w[3].1 as u32, ks, mode, scale, aux, ldi as u32))?;
            }
            return Ok(());
        }
        let c = self.cpw.unwrap_or(1);
        let pdl = self.pdl.get();
        let f = match (c, pdl) {
            (4, true) => &self.gemv_c4,
            (2, true) => &self.gemv_c2,
            (_, true) => &self.gemv,
            (4, false) => &self.gemv_c4_np,
            (2, false) => &self.gemv_c2_np,
            (_, false) => &self.gemv_np,
        };
        let cpb = 8 / ks as usize * c as usize;
        unsafe {
            self.go(s, f, (n.div_ceil(cpb) as u32, rows.div_ceil(16) as u32), 256, 0, (y, ldy as u32, x, ldx as u32,
                rows as u32, k as u32, w[0].0, w[0].1 as u32, w[1].0, w[1].1 as u32, w[2].0, w[2].1 as u32, w[3].0,
                w[3].1 as u32, ks, mode, scale, aux, ldi as u32))?;
        }
        Ok(())
    }

    /// y[r][col] = scale * W[col] . x[r] for `rows` rows (32 a block, weights read once a 32-row group): bf16 `w`
    /// [n][k] (q4f_gemv_tc's per-row bits), or with `f8 = Some(scales)` an e4m3 `w` and y scaled by scales[col].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_gemv(&self, s: &Stream, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, k: usize, w: DevPtr,
        n: usize, scale: f32, f8: Option<DevPtr>) -> Result<()> {
        ensure!(rows >= 1 && k % 64 == 0 && ldx % 4 == 0, "head_gemv: rows {rows} k {k} ldx {ldx}");
        let g = (n.div_ceil(128) as u32, rows.div_ceil(32) as u32);
        // e4m3: split k over 2-8 warps a tile until the grid has ~2 blocks a SM (the drafter layers are 4-96 tiles wide)
        let mut ks = 1usize;
        while ks < 8 && n.div_ceil(128 / ks) < 96 && k % (128 * ks) == 0 {
            ks *= 2;
        }
        unsafe {
            match f8 {
                Some(ws) => self.go(s, if self.head_x1.get() { &self.gemv_f8_x1 } else { &self.gemv_f8 }, (n.div_ceil(128 / ks) as u32, g.1), 256, 0, (y, ldy as u32, x, ldx as u32,
                    rows as u32, k as u32, w, ws, n as u32, scale, ks as u32))?,
                None => self.go(s, &self.gemv_tc32, g, 256, 0, (y, ldy as u32, x, ldx as u32, rows as u32, k as u32, w, n as u32,
                    scale))?,
            }
        }
        Ok(())
    }

    /// e4m3 copy `q` [n][k] and per-row scales `qs` [n] of bf16 rows `w` (amax / 448). k % 256 == 0.
    /// NVFP4 copy of bf16 rows w [n][k] (q4f_f4_quant): codes q [n][k / 2], block scales bs [n][k / 16], row scales qs [n].
    pub unsafe fn f4_copy(&self, s: &Stream, q: DevPtr, bs: DevPtr, qs: DevPtr, w: DevPtr, n: usize, k: usize) -> Result<()> {
        ensure!(k % 64 == 0 && k / 16 <= 2048, "f4_copy: k {k}");
        unsafe { s.launch(&self.f4_quant, n as u32, 256, 0, (q, bs, qs, w, k as u32))? };
        Ok(())
    }

    /// head_gemv over an NVFP4 copy (q4f_gemv_f4): y[r][col] = qs[col] * scale * W4[col] . x[r]; same ks rule as e4m3.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_gemv_f4(&self, s: &Stream, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, k: usize, q: DevPtr,
        bs: DevPtr, qs: DevPtr, n: usize, scale: f32) -> Result<()> {
        ensure!(rows >= 1 && k % 64 == 0 && ldx % 4 == 0, "head_gemv_f4: rows {rows} k {k} ldx {ldx}");
        let mut ks = 1usize;
        while ks < 8 && n.div_ceil(128 / ks) < 96 && k % (128 * ks) == 0 {
            ks *= 2;
        }
        unsafe {
            self.go(s, if self.head_x1.get() { &self.gemv_f4_x1 } else { &self.gemv_f4 }, (n.div_ceil(128 / ks) as u32, rows.div_ceil(32) as u32), 256, 0, (y, ldy as u32, x, ldx as u32,
                rows as u32, k as u32, q, bs, qs, n as u32, scale, ks as u32))?;
        }
        Ok(())
    }

    pub unsafe fn f8_copy(&self, s: &Stream, q: DevPtr, qs: DevPtr, w: DevPtr, n: usize, k: usize) -> Result<()> {
        ensure!(k % 256 == 0, "f8_copy: k {k}");
        unsafe { s.launch(&self.f8_quant, n as u32, 256, 0, (q, qs, w, k as u32))? };
        Ok(())
    }

    /// Top-16 of each logits row (largest first, lowest index on ties) in two passes over `parts` slices a row
    /// (<= 64): scratch cv / ci of rows * parts * 16. vals / idx [rows][16].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn top16(&self, s: &Stream, vals: DevPtr, idx: DevPtr, logits: DevPtr, ldl: usize, vocab: usize, rows: usize,
        parts: usize, cv: DevPtr, ci: DevPtr) -> Result<()> {
        ensure!(parts >= 1 && parts <= 64 && rows >= 1, "top16: parts {parts} rows {rows}");
        unsafe {
            self.go(s, &self.top16_part, (parts as u32, rows as u32), 256, 0, (cv, ci, logits, ldl as u32, vocab as u32))?;
            self.go(s, &self.top16_merge, rows as u32, 64, 0, (vals, idx, cv, ci, parts as u32))?;
        }
        Ok(())
    }

    /// Slices a row for `argmax` (rows logit rows of n): about 256 blocks in all, at most 128 a row, each slice >= 1024
    /// values. rows * parts <= rows + 255.
    pub fn argmax_parts(rows: usize, n: usize) -> usize {
        256usize.div_ceil(rows.max(1)).min(128).min((n / 1024).max(1))
    }

    /// Row argmax in two passes over `parts` slices a row (<= 128): ids[r] = the first index among the largest values
    /// of row r (NaN never wins); the same id for every `parts`. Scratch pv / pi of rows * parts.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn argmax(&self, s: &Stream, ids: DevPtr, x: DevPtr, ldx: usize, n: usize, rows: usize, parts: usize,
        pv: DevPtr, pi: DevPtr) -> Result<()> {
        ensure!(parts >= 1 && parts <= 128 && rows >= 1 && n >= 1, "argmax: parts {parts} rows {rows} n {n}");
        unsafe {
            s.launch(&self.argmax_part, (parts as u32, rows as u32), 256, 0, (pv, pi, x, ldx as u32, n as u32))?;
            s.launch(&self.argmax_fin, rows as u32, 32, 0, (ids, pv, pi, parts as u32))?;
        }
        Ok(())
    }

    /// Launch `f` on `s`, with programmatic dependent launch when `pdl` is on. Only for kernels in PDL_KERNELS (each
    /// calls kcommon::pdl_wait before it reads anything earlier kernels wrote or writes anything; q4f-check pdl
    /// checks that rule in the PTX).
    pub unsafe fn go<A: fe_cuda::KernelArgs>(&self, s: &Stream, f: &Function, g: impl Into<fe_cuda::Dim3>,
        b: impl Into<fe_cuda::Dim3>, smem: u32, args: A) -> Result<()> {
        unsafe { if self.pdl.get() { s.launch_pdl(f, g, b, smem, args)? } else { s.launch(f, g, b, smem, args)? } }
        Ok(())
    }

    /// fe-q4's grouped RMSNorm (bit-identical): `groups` groups of d, weight index (g % ngw) * d.
    pub unsafe fn rmsnorm(&self, s: &Stream, y: DevPtr, x: DevPtr, w: DevPtr, d: usize, ngw: usize, groups: usize, eps: f32)
        -> Result<()> {
        unsafe { self.go(s, &self.rmsnorm, groups as u32, 256, 0, (y, x, w, d as u32, ngw as u32, eps, 0u32))? };
        Ok(())
    }

    /// Qwen4MoeTextGatedResidual mix for `rows` rows of streams `res` [rows][4][2048] f32: writes `mixed`
    /// [rows][2048] (stride ldm), ws.xn, and ws.lo = [silu(down / 4) | inject / 4] (the raw injection logits
    /// at ws.lo[r][256..260], stride LO_LD, for the combine). 3 launches.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix(&self, s: &Stream, ws: &Ws, hc: &HcW, res: DevPtr, mixed: DevPtr, ldm: usize, rows: usize, eps: f32)
        -> Result<()> {
        unsafe { self.hc_mix_inj(s, ws, hc, res, mixed, ldm, rows, eps, NULL, 0).map(|_| ()) }
    }

    /// `hc_mix`, and with the fused front (Q4F_HC_FRONT) also the inject logits to `inj` [rows][ldinj] when `inj` is
    /// not null (returns true; false = the caller copies them from ws.lo[r][256..260] itself). 2 launches fused, 3 not.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix_inj(&self, s: &Stream, ws: &Ws, hc: &HcW, res: DevPtr, mixed: DevPtr, ldm: usize, rows: usize,
        eps: f32, inj: DevPtr, ldinj: usize) -> Result<bool> {
        ensure!(rows >= 1 && rows <= MAXROWS);
        if self.hc_front_on.get() {
            let ninj = if hc.inject.is_null() { 0 } else { HC };
            let n = LOWRANK + ninj;
            let cb = self.hc_cb.get() as usize;
            let ngrp = n.div_ceil(cb);
            ensure!(ngrp <= 64, "hc front: {ngrp} column groups");
            let mode = if self.hc_bf16.get() { 4u32 } else { 2 };
            let rpb = if rows <= 8 { 8 } else { self.hc_rpb.get() as usize };
            unsafe {
                let early = self.pdl.get() && self.pdl_hc.get();
                let deep = self.hc_deep.get() && cb <= 24;
                let front = match (deep, early) {
                    (true, true) => &self.hc_front_de,
                    (true, false) => &self.hc_front_d,
                    (false, true) => &self.hc_front_e,
                    (false, false) => &self.hc_front,
                };
                self.go(s, front, ((8 * ngrp) as u32, rows.div_ceil(rpb) as u32), 256, (rows.min(rpb) * if self.res_fl() & 1 != 0 { 2048 } else { 4096 }) as u32,
                    (ws.lo.ptr(), LO_LD as u32, inj, ldinj as u32, ws.xn.ptr(), res, hc.norm, hc.down, hc.inject, ninj as u32,
                    rows as u32, eps, self.res_fl(), mode, 1.0 / HC as f32, cb as u32, ws.hpart.ptr(), ws.hcnt.ptr(), rpb as u32))?;
                self.go(s, if early { &self.upmix16_e } else { &self.upmix16 }, ((D / 8) as u32, rows.div_ceil(16) as u32), 256, 0, (mixed, ldm as u32, ws.lo.ptr(),
                    LO_LD as u32, hc.up, ws.xn.ptr(), D as u32, rows as u32, self.hc_bf16.get() as u32))?;
            }
            return Ok(!inj.is_null());
        }
        unsafe {
            self.go(s, &self.rmsnorm, (rows * HC) as u32, 256, 0, (ws.xn.ptr(), res, hc.norm, D as u32, HC as u32, eps,
                self.res_fl()))?;
            let mut segs = vec![(hc.down, LOWRANK)];
            if !hc.inject.is_null() {
                segs.push((hc.inject, HC));
            }
            self.gemv(s, ws.lo.ptr(), LO_LD, ws.xn.ptr(), HCD, rows, HCD, &segs, 8, 1.0 / HC as f32, Epi::SiluSeg0)?;
            self.go(s, &self.upmix, ((D / 8) as u32, rows.div_ceil(8) as u32), 256, 0, (mixed, ldm as u32, ws.lo.ptr(),
                LO_LD as u32, hc.up, ws.xn.ptr(), D as u32, rows as u32, self.hc_bf16.get() as u32))?;
        }
        Ok(false)
    }

    /// The MoE block for `rows` rows of the mixed input `xm` [rows][2048] (stride ldx), then the hc combine into
    /// `res` [rows][4][2048] with the injection logits in ws.lo (from `hc_mix`). 6 launches, no host sync.
    /// `moe_out` / `out_out` (optional, [rows][2048]) receive the routed sum and the block output (taps).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe(&self, s: &Stream, ws: &Ws, w: &MoeW, xm: DevPtr, ldx: usize, res: DevPtr, rows: usize,
        moe_out: Option<DevPtr>, out_out: Option<DevPtr>) -> Result<()> {
        unsafe { self.moe_off(s, ws, w, xm, ldx, res, rows, moe_out, out_out, None) }
    }

    /// As [`moe`], with CPU experts (`off`, Recipe B): after the route the card writes x rows, the CPU items and the
    /// header to the mailbox and stores seq; the resident items and the shared expert run meanwhile; before the
    /// combine the stream waits for done == seq; the combine reads the CPU items' bf16 outputs from the mailbox.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_off(&self, s: &Stream, ws: &Ws, w: &MoeW, xm: DevPtr, ldx: usize, res: DevPtr, rows: usize,
        moe_out: Option<DevPtr>, out_out: Option<DevPtr>, off: Option<&Offload>) -> Result<()> {
        ensure!(rows >= 1 && rows <= MAXROWS);
        // the CPU's y is bf16: equal to the card's only where the combine rounds y (bf16 reference points)
        ensure!(off.is_none() || self.res_fl() & 1 != 0, "CPU experts need the bf16 combine (Q4F_HC_BF16 / Q4F_RES_BF16)");
        let segs = [(w.router, E), (w.sh_gate, 1), (w.sh_gu, 2 * F)];
        let items = (rows * TOPK) as u32;
        // tensor-parallel partials: the plain gu / dn / comb path only (a rank always has an expert map, which turns
        // the expert-run, tail and fused-route forms off) and an acc buffer
        ensure!(!self.tp_partial.get() || (!w.emap.is_null() && off.is_none() && moe_out.is_some() && self.moe_skip.get() == 0
            && !self.moe_group.get()), "moe: tensor-parallel partial needs the plain path and moe_out");
        // expert-run kernels: card experts only (no CPU experts / resident subset), x codes from the route
        let runs_on = (self.moe_gur.get() || self.moe_dnr.get() || self.moe_gup.get() || self.moe_dnp.get()) && off.is_none() && w.emap.is_null() && self.xq_once
            && !self.moe_group.get() && !self.lg_route_on.get();
        unsafe {
            let (pxq, pxs) = if self.xq_once { (ws.xq.ptr(), ws.xs.ptr()) } else { (NULL, NULL) };
            let ksl = ks_tc(LG_COLS, D);
            let ks_sh0 = ks_tc(D, F);
            // few rows: gush + dnrc (comb folded into dnr) beat sgu at 1 row; more rows: sgu
            let small = self.moe_dnrc.get() && rows <= self.moe_dnrc_rows.get() as usize;
            let sgu = !small && runs_on && self.moe_gur.get() && self.moe_dnr.get() && !self.moe_gup.get() && !self.moe_dnp.get()
                && self.moe_sgu.get() && self.pdl.get() && self.tc_geom.get() == 0 && LG_COLS >= self.tc_min_n && D >= self.tc_min_n
                && ksl == 8 && ks_sh0 == 4 && (F as u32) / (8 * GU_CPW) == 32 && (D as u32) / (8 * DNR_CPW) == 32
                && 2 * F / 16 == 64 && !self.lg_route_on.get();
            // the fused route writes card ids only: not with a resident subset / CPU experts (emap, Recipe B)
            if self.lg_route_on.get() && off.is_none() && w.emap.is_null() && LG_COLS >= self.tc_min_n && D % (64 * ksl as usize) == 0 && (E as usize) % (128 / ksl as usize) == 0
                && LG_COLS.div_ceil(128 / ksl as usize) < 128 {
                self.go(s, &self.lg_route, (LG_COLS.div_ceil(128 / ksl as usize) as u32, rows.div_ceil(16) as u32), 256, 0, (ws.lg.ptr(),
                    LG_LD as u32, xm, ldx as u32, rows as u32, D as u32, w.router, E as u32, w.sh_gate, 1u32, w.sh_gu, (2 * F) as u32,
                    ksl, ws.ids.ptr(), ws.wts.ptr(), ws.order.ptr(), ws.sact.ptr(), w.in_gu, pxq, pxs, self.sact_dec.get() as u32,
                    ws.rcnt.ptr()))?;
            } else {
            let sk = self.moe_skip.get();
            if sk & 1 == 0 && sgu {
                // router | shared gate only, with the tensor-core GEMV and ks of the full launch (same bits a column)
                let n1 = E + 1;
                self.go(s, &self.gemv_tc, (n1.div_ceil(128 / ksl as usize) as u32, rows.div_ceil(16) as u32), 256, 0, (ws.lg.ptr(),
                    LG_LD as u32, xm, ldx as u32, rows as u32, D as u32, w.router, E as u32, w.sh_gate, 1u32, NULL, 0u32, NULL, 0u32,
                    ksl, self.pdl_pf.get() << 8, 1.0f32, NULL, 0u32))?;
            } else if sk & 1 == 0 {
            self.gemv(s, ws.lg.ptr(), LG_LD, xm, ldx, rows, D, &segs, ks_for(LG_COLS, D), 1.0, Epi::Set)?;
            }
            if sk & 2 == 0 {
            self.go(s, &self.route, (rows.div_ceil(16) as u32, self.route_ny.get()), 512, 0, (ws.ids.ptr(), ws.wts.ptr(), ws.order.ptr(),
                if sgu { NULL } else { ws.sact.ptr() },
                ws.lg.ptr(), LG_LD as u32, rows as u32, xm, ldx as u32, w.in_gu_full, pxq, pxs, self.sact_dec.get() as u32, w.emap,
                if runs_on { ws.runs.ptr() } else { NULL }, w.gu_c, w.gu_s,
                if runs_on && self.moe_gur.get() && !self.moe_gup.get() { self.moe_rpf.get() } else { 0 }))?;
            }
            }
            if let Some(o) = off {
                if ldx == D {
                    s.memcpy_any(o.x, xm, rows * D * 4)?;
                } else {
                    for r in 0..rows {
                        s.memcpy_any(o.x.add::<f32>(r * D), xm.add::<f32>(r * ldx), D * 4)?;
                    }
                }
                s.launch(&self.off_items, 1, 32, 0, (o.items, o.hdr, ws.ids.ptr(), rows as u32, o.layer))?;
                s.write_value32(o.seq_p, o.seq)?;
            }
            let (fgu, fdn) = if self.moe_group.get() { (&self.gu_g, &self.dn_g) } else { (&self.gu, &self.dn) };
            let ks_sh = ks_tc(D, F);
            let gush = runs_on && self.moe_gur.get() && !self.moe_gup.get() && (self.moe_gush.get() || small) && ks_sh == 4 && D >= self.tc_min_n
                && (F as u32) / (8 * GU_CPW) == 32;
            let gush = gush && !sgu;
            let dnsh = sgu || (runs_on && !gush && self.moe_dnr.get() && !self.moe_dnp.get() && self.moe_dnsh.get() && ks_sh == 4
                && D >= self.tc_min_n && (D as u32) / (8 * DNR_CPW) == 32);
            let ngd = if dnsh { rows.div_ceil(16) as u32 } else { 0 };
            let xqd = runs_on && self.moe_gur.get() && self.moe_dnr.get() && !self.moe_gup.get() && !self.moe_dnp.get()
                && self.moe_xqd.get() && (F as u32) / (8 * GU_CPW) == 32;
            let (pxqd, pxsd) = if xqd { (ws.xqd.ptr(), ws.xsd.ptr()) } else { (NULL, NULL) };
            if self.moe_skip.get() & 4 != 0 {
            } else if runs_on && self.moe_gup.get() {
                self.go(s, &self.gup, self.moe_pnb.get(), 256, PU_SMEM, (ws.a.ptr(), ws.order.ptr(), ws.runs.ptr(),
                    w.gu_c, w.gu_s, w.gs_gu, w.in_gu, pxq, pxs, items, self.moe_rg.get()))?;
            } else if runs_on && self.moe_gur.get() {
                let ng = if gush || sgu { rows.div_ceil(16) as u32 } else { 0 };
                // the GEMV in gur's grid: gush = shared down (sh from sact), sgu = shared gate/up (lg columns 257 .. from x)
                let (gy, gx, gw, gks, gn, gk, gldy, gldx) = if sgu {
                    (ws.lg.ptr().add::<f32>(E + 1), xm, w.sh_gu, ksl, (2 * F) as u32, D as u32, LG_LD as u32, ldx as u32)
                } else {
                    (ws.sh.ptr(), ws.sact.ptr(), w.sh_down, ks_sh, D as u32, F as u32, D as u32, F as u32)
                };
                let fg = match self.moe_greg.get() { 80 => &self.gur80, 64 => &self.gur64, _ => &self.gur };
                self.go(s, fg, ((F as u32) / (8 * GU_CPW), items + 2 * ng), 256, 0, (ws.a.ptr(), ws.order.ptr(), ws.runs.ptr(),
                    w.gu_c, w.gu_s, w.gs_gu, w.in_gu, pxq, pxs, self.moe_rg.get() | if self.moe_plant.get() { 0x8000 } else { 0 }
                    | if self.moe_spk.get() { 0x2000 } else { 0 }
                    | if self.moe_dnr.get() && !self.moe_dnp.get() { self.moe_dpf.get() << 16 } else { 0 }, ng, gy, gx, rows as u32,
                    gw, gks, if self.pdl.get() { self.pdl_pf.get().max(1) } else { 0 }, w.dn_c, w.dn_s, w.in_dn, pxqd, pxsd, gn, gk, gldy, gldx))?;
            } else {
            self.go(s, fgu, ((F as u32) / (8 * GU_CPW), items), 256, 0, (ws.a.ptr(), xm, ldx as u32, ws.ids.ptr(),
                ws.order.ptr(), w.gu_c, w.gu_s, w.gs_gu, w.in_gu, pxq, pxs))?;
            }
            // the tail combine has no CPU items (yc): not with CPU experts / a resident subset (Recipe B)
            if self.moe_tail_on.get() && !(runs_on && (self.moe_dnr.get() || self.moe_dnp.get())) && !gush && off.is_none() && w.emap.is_null() && rows <= self.moe_tail_rows.get() && !self.moe_group.get() && D >= self.tc_min_n && ks_sh == 4 && D / (8 * DN_CPW) as usize == 64
                && self.res_fl() & 4 == 0 {
                self.go(s, &self.moe_tail, (64u32, items + rows.div_ceil(16) as u32), 256, 0, (ws.y.ptr(), ws.a.ptr(), ws.ids.ptr(),
                    ws.order.ptr(), w.dn_c, w.dn_s, w.gs_dn, w.in_dn, items, ws.sh.ptr(), ws.sact.ptr(), rows as u32, w.sh_down,
                    ks_sh, res, ws.wts.ptr(), ws.lg.ptr(), LG_LD as u32, ws.lo.ptr().add::<f32>(LOWRANK), LO_LD as u32,
                    moe_out.unwrap_or(NULL), out_out.unwrap_or(NULL), self.res_fl(), ws.mcnt.ptr()))?;
                return Ok(());
            }
            // the comb folded into dnr: the shared down done in gur's grid, f32 y, no CPU items
            let dnrc = runs_on && self.moe_dnr.get() && !self.moe_dnp.get() && gush && self.moe_dnrc.get()
                && (small || self.moe_dnrc_rows.get() == 0) && self.res_fl() & 4 == 0
                && (D as u32) / (8 * DNR_CPW) <= 64;
            if self.moe_skip.get() & 8 != 0 {
            } else if runs_on && self.moe_dnp.get() {
                self.go(s, &self.dnp, self.moe_pnb.get(), 256, PU_SMEM, (ws.y.ptr(), ws.a.ptr(), ws.order.ptr(),
                    ws.runs.ptr(), w.dn_c, w.dn_s, w.gs_dn, w.in_dn, items, self.moe_rg.get()))?;
            } else if runs_on && self.moe_dnr.get() {
                let fd = if self.moe_dreg.get() == 48 { &self.dnr48 } else { &self.dnr };
                self.go(s, fd, ((D as u32) / (8 * DNR_CPW), items + 2 * ngd), 256, 0, (ws.y.ptr(), ws.a.ptr(), ws.order.ptr(),
                    ws.runs.ptr(), w.dn_c, w.dn_s, w.gs_dn, w.in_dn, self.moe_rg.get() | if self.moe_plant.get() { 0x8000 } else { 0 }
                    | if self.moe_drev.get() { 0x4000 } else { 0 } | if self.moe_spk.get() { 0x2000 } else { 0 }
                    | if self.moe_plant_drop.get() { 0x1000 } else { 0 }, res, ws.ids.ptr(), ws.wts.ptr(),
                    ws.sh.ptr(), ws.lg.ptr(), LG_LD as u32, ws.lo.ptr().add::<f32>(LOWRANK), LO_LD as u32,
                    moe_out.unwrap_or(NULL), out_out.unwrap_or(NULL), self.res_fl(), if dnrc { ws.mcnt.ptr() } else { NULL }, pxqd, pxsd,
                    ngd, if sgu { ws.lg.ptr() } else { ws.sact.ptr() }, rows as u32, w.sh_down, ks_sh,
                    if self.pdl.get() { self.pdl_pf.get().max(1) } else { 0 }, if sgu { 1u32 | (self.sact_dec.get() as u32) << 1 } else { 0 }))?;
                if dnrc {
                    return Ok(());
                }
            } else {
            self.go(s, fdn, ((D as u32) / (8 * DN_CPW), items), 256, 0, (ws.y.ptr(), ws.a.ptr(), ws.ids.ptr(),
                ws.order.ptr(), w.dn_c, w.dn_s, w.gs_dn, w.in_dn))?;
            }
            if !gush && !dnsh && self.moe_skip.get() & 32 == 0 {
                self.gemv(s, ws.sh.ptr(), D, ws.sact.ptr(), F, rows, F, &[(w.sh_down, D)], ks_for(D, F), 1.0, Epi::Set)?;
            }
            let yc = if let Some(o) = off {
                s.wait_value32(o.done_p, o.seq, true)?;
                o.y
            } else {
                NULL
            };
            if self.moe_skip.get() & 16 == 0 {
            let tpf = if self.tp_partial.get() { 8 } else { 0 };
            self.go(s, &self.comb, ((D / 256) as u32, rows as u32), 256, 0, (res, ws.y.ptr(), ws.ids.ptr(), ws.wts.ptr(),
                ws.sh.ptr(), ws.lg.ptr(), LG_LD as u32, ws.lo.ptr().add::<f32>(LOWRANK), LO_LD as u32,
                moe_out.unwrap_or(NULL), out_out.unwrap_or(NULL), NULL, self.res_fl() | tpf, yc))?;
            }
        }
        Ok(())
    }

    /// GDN prompt rows of one slot (chunked delta rule on tensor cores, 3xTF32): conv [rows][8192] (q | k | v after
    /// conv + silu), ab rows of stride ldab (alpha 32 | beta 32), ssm_a = -exp(A_log) and dt_bias f32 [32], state
    /// [32][128][128] f32 (updated), o [rows][32 * 128]. Chunks of 32 rows from the first row (start launches at
    /// multiples of 32 positions for chunk-invariant bits).
    pub unsafe fn gdn_prompt(&self, s: &Stream, o: DevPtr, conv: DevPtr, ab: DevPtr, ldab: usize, ssm_a: DevPtr,
        dt_bias: DevPtr, state: DevPtr, rows: usize) -> Result<()> {
        unsafe { self.gdn_prompt_k(s, 16, o, conv, ab, ldab, ssm_a, dt_bias, state, rows) }
    }

    /// gdn_prompt over nkh key heads (16: the whole model; 8 / 6 / 5: a Q4_TP rank slice, 2 nkh value heads).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_prompt_k(&self, s: &Stream, nkh: usize, o: DevPtr, conv: DevPtr, ab: DevPtr, ldab: usize, ssm_a: DevPtr,
        dt_bias: DevPtr, state: DevPtr, rows: usize) -> Result<()> {
        let k = if nkh == 16 {
            &self.gdn_chunk
        } else {
            &self.gdn_chunk_k.iter().find(|x| x.0 == nkh).ok_or_else(|| anyhow::anyhow!("gdn_prompt: {nkh} key heads"))?.1
        };
        // Q4_GDN_PARTS: value-column parts a head (1 / 2 / 4 / 8, the same bits at any count); default the most whose
        // blocks (one an SM: the scan's shared memory) all run at once: 2 x heads x parts <= SMs
        let parts = std::env::var("Q4_GDN_PARTS").ok().and_then(|v| v.parse::<u32>().ok()).filter(|p| [1, 2, 4, 8].contains(p))
            .unwrap_or_else(|| [8u32, 4, 2, 1].into_iter().find(|&p| 2 * nkh * p as usize <= self.sms).unwrap_or(1));
        unsafe {
            s.launch(k, ((2 * nkh) as u32, parts), 256, GDN_TC_SMEM, (o, conv, ab, ldab as u32, ssm_a, dt_bias, state, rows as u32,
                self.gdn_bf16.get() & 4))?;
        }
        Ok(())
    }

    /// Pack decode segments (r0, n, slot, ro) for the *_seg kernels (<= 8, r0 / n < 1024, slot < 256).
    /// Flags of the kernels that read / write the streams: 1 = reference bf16 points, 2 = streams stored as bf16
    /// (bf16 storage implies the reference points).
    pub fn res_fl(&self) -> u32 {
        if self.res_bf16.get() { 3 } else { self.hc_bf16.get() as u32 }
    }

    pub fn pack_segs(segs: &[(usize, usize, usize, bool)]) -> Result<[u32; 8]> {
        ensure!(!segs.is_empty() && segs.len() <= 8, "segs: {} (1..=8)", segs.len());
        let mut p = [0u32; 8];
        for (i, &(r0, n, slot, ro)) in segs.iter().enumerate() {
            ensure!(r0 < 1024 && n < 1024 && slot < 256, "seg {i}: r0 {r0} n {n} slot {slot}");
            p[i] = r0 as u32 | (n as u32) << 10 | (slot as u32) << 20 | (ro as u32) << 31;
        }
        Ok(p)
    }

    /// fe-q4's q4_gdn_conv over every segment in one launch (same bits): out [rows][ch], x = gp (stride ldx),
    /// conv_state + slot * sn.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv_segs(&self, s: &Stream, out: DevPtr, x: DevPtr, ldx: usize, w: DevPtr, state: DevPtr, sn: usize,
        ch: usize, segs: &[(usize, usize, usize, bool)]) -> Result<()> {
        let p = Self::pack_segs(segs)?;
        unsafe {
            self.go(s, &self.gdn_conv_seg, (ch.div_ceil(256) as u32, segs.len() as u32), 256, 0, (out, x, ldx as u32, w, state,
                sn as u32, ch as u32, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], self.gdn_bf16.get() & 3))?;
        }
        Ok(())
    }

    /// fe-q4's q4_gdn_rec over every segment in one launch (same bits; the slots run side by side): o [rows][nvh][128],
    /// conv [rows][ch], ab (stride ldab), state + slot * sn.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rec_segs(&self, s: &Stream, o: DevPtr, conv: DevPtr, ab: DevPtr, ldab: usize, dt_bias: DevPtr, ssm_a: DevPtr,
        state: DevPtr, sn: usize, nkh: usize, nvh: usize, eps: f32, segs: &[(usize, usize, usize, bool)]) -> Result<()> {
        let p = Self::pack_segs(segs)?;
        unsafe {
            self.go(s, &self.gdn_rec_seg, (nvh as u32, 4u32, segs.len() as u32), 128, 0, (o, conv, ab, ldab as u32, dt_bias, ssm_a,
                state, sn as u32, nkh as u32, nvh as u32, eps, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], self.gdn_bf16.get() & 4))?;
        }
        Ok(())
    }

    /// The commit replay of `nl` GDN layers in two launches: q4f_gdn_conv_lay then q4f_gdn_rec_lay (each the seg
    /// kernel's arithmetic, same bits). tab: nl x 8 u64 (x, conv w, conv state, conv out, ab, dt bias, ssm a, ssm
    /// state); ldx = the projection row stride (also ab's), csn / sn the per-slot conv / ssm state strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_replay_lays(&self, s: &Stream, tab: DevPtr, nl: usize, ldx: usize, csn: usize, sn: usize, ch: usize,
        nkh: usize, nvh: usize, eps: f32, segs: &[(usize, usize, usize, bool)]) -> Result<()> {
        let p = Self::pack_segs(segs)?;
        let ns = segs.len() as u32;
        unsafe {
            self.go(s, &self.gdn_conv_lay, (ch.div_ceil(256) as u32, nl as u32 * ns), 256, 0, (tab, ldx as u32, csn as u32,
                ch as u32, ns, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], self.gdn_bf16.get() & 3))?;
            self.go(s, &self.gdn_rec_lay, (nvh as u32, 4u32, nl as u32 * ns), 128, 0, (tab, ldx as u32, sn as u32, nkh as u32,
                nvh as u32, eps, ns, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], self.gdn_bf16.get() & 4))?;
        }
        Ok(())
    }

    /// q4f_gdn_fused_seg: q4f_gdn_conv_seg + q4f_gdn_rec_seg + q4_gdn_gnorm (+ the verify rows' gp copy to vgp + slot
    /// vst) for every segment in one launch, same bits. x = gp rows (stride ldx: conv | z | alpha | beta), y gnorm out,
    /// o rec out [rows][nvh 128], conv weights / state (+ slot csn), ssm state (+ slot sn), gnorm weight gw, gnbf.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_fused_segs(&self, s: &Stream, y: DevPtr, o: DevPtr, x: DevPtr, ldx: usize, cw: DevPtr, cst: DevPtr,
        csn: usize, dt_bias: DevPtr, ssm_a: DevPtr, state: DevPtr, sn: usize, nkh: usize, nvh: usize, eps: f32, gw: DevPtr,
        gnbf: u32, vgp: DevPtr, vst: usize, segs: &[(usize, usize, usize, bool)]) -> Result<()> {
        let p = Self::pack_segs(segs)?;
        ensure!(nvh % nkh == 0 && nvh <= 64 && nkh <= 64, "gdn fused: nkh {nkh} nvh {nvh}");
        ensure!(segs.iter().all(|g| (g.0 + g.1) * nvh <= 65536), "gdn fused: rows");
        unsafe {
            self.go(s, &self.gdn_fused, (nvh as u32, 4u32, segs.len() as u32), 128, 0, (y, o, x, ldx as u32, cw, cst, csn as u32,
                dt_bias, ssm_a, state, sn as u32, nkh as u32, nvh as u32, eps, gw, gnbf, vgp, vst as u32, self.gcnt.ptr(), p[0], p[1],
                p[2], p[3], p[4], p[5], p[6], p[7], self.gdn_bf16.get(), self.gdn_rev.get()))?;
        }
        Ok(())
    }

    /// Prompt-row hc down + inject GEMMs in one launch (fe-q4's two q4_gemm_bf16f launches, same bits): lo [rows][ldlo]
    /// = scale xb W_down^T (256 columns), inj [rows][ldi] = scale xb W_inj^T (ninj columns; winj NULL: none).
    /// flags: 1 = outputs rounded to bf16 (reference), 2 = silu on the down columns (rounded again with 1); lob
    /// (non-NULL): the down columns also written as bf16 [rows][ldlob] for the up GEMM.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down(&self, s: &Stream, lo: DevPtr, ldlo: usize, inj: DevPtr, ldi: usize, ninj: usize, xb: DevPtr,
        wdown: DevPtr, winj: DevPtr, rows: usize, k: usize, scale: f32, flags: u32, lob: DevPtr, ldlob: usize) -> Result<()> {
        ensure!(k % 32 == 0 && ninj <= 128, "hc_down: k {k} ninj {ninj}");
        unsafe {
            self.go(s, &self.hc_down, (3u32, rows.div_ceil(64) as u32), 256, HD_SMEM, (lo, ldlo as u32, inj, ldi as u32,
                ninj as u32, xb, wdown, winj, rows as u32, k as u32, scale, flags, lob, ldlob as u32))?;
        }
        Ok(())
    }

    /// Prompt-row hc up GEMM + mix (fe-q4's q4_gemm_bf16f + q4_hc_mix_r, same bits at flags 0): mixed [rows][ldm] from
    /// lo_b bf16 [rows][k] (silu applied), wup bf16 [4 d][k], res [rows][4][d], inv [rows * 4], w [4 d]. flags: bf16
    /// rounding of 1 gate, 2 xn, 4 sigmoid, 8 xn * sigmoid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_upmix(&self, s: &Stream, mixed: DevPtr, ldm: usize, lo_b: DevPtr, wup: DevPtr, rows: usize, k: usize,
        d: usize, res: DevPtr, inv: DevPtr, w: DevPtr, flags: u32) -> Result<()> {
        ensure!(k % 32 == 0 && d % 32 == 0, "hc_upmix: k {k} d {d}");
        unsafe {
            self.go(s, &self.hc_upmix, (rows.div_ceil(128) as u32, (d / 32) as u32), 256, HU_SMEM, (mixed, ldm as u32, lo_b, wup,
                rows as u32, k as u32, d as u32, res, inv, w, flags | if self.res_bf16.get() { 32 } else { 0 }))?;
        }
        Ok(())
    }

    /// QSA indexer scores for prompt rows (fe-q4 q4_idx_score contract and bits, bf16 keys): score [rows][ld].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn idx_score_rows(&self, s: &Stream, score: DevPtr, q: DevPtr, keys_bf16: DevPtr, nh: usize, pos0: usize,
        rows: usize, kp: usize, ld: usize, scale: f32) -> Result<()> {
        ensure!(nh <= 4, "idx_score_rows: nh {nh} > 4");
        unsafe {
            self.go(s, &self.idx_rows, (ld.div_ceil(128) as u32, rows.div_ceil(16) as u32), 128, 0, (score, q, keys_bf16,
                nh as u32, pos0 as u32, kp as u32, ld as u32, rows as u32, scale))?;
        }
        Ok(())
    }

    /// rcp.approx.ftz of each value on the device (references of the activation quantiser). Synchronous.
    pub fn rcp_values(&self, s: &Stream, xs: &[f32]) -> Result<Vec<f32>> {
        let dx = DeviceBuffer::from_slice(xs)?;
        let dy = DeviceBuffer::<f32>::zeroed(xs.len().max(1))?;
        unsafe { self.go(s, &self.rcp, xs.len().div_ceil(256) as u32, 256, 0, (dy.ptr(), dx.ptr(), xs.len() as u32))? };
        s.sync()?;
        Ok(dy.to_vec()?)
    }

    /// Prompt-row gated attention on tensor cores (8 rows x one kv head a block, 32-cell windows shared by the
    /// rows): same arguments and result contract as `attn` (dense or the `qsa_topk` selection), any number of rows
    /// at pos0 .., no workspace. A row's bits depend only on its own visible cells. Cells visible to the last row
    /// must be in the cache (cells > pos0 + rows - 1 are never read).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_prompt(&self, s: &Stream, out: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr, gate: DevPtr, ldg: usize,
        gstride: usize, nq: usize, nkv: usize, pos0: usize, rows: usize, scale: f32, qsa: Option<(DevPtr, DevPtr, usize, usize)>)
        -> Result<()> {
        unsafe { self.attn_prompt_pg(s, out, q, kc, vc, gate, ldg, gstride, nq, nkv, pos0, rows, scale, qsa, (NULL, 0)) }
    }

    /// `attn_prompt` over paged caches: `pg` = (the slot's page table [pages] u32, log2 cells a page); kc / vc point
    /// at the pool (cell = page * cells a page + offset). pg.0 null: kc / vc are the slot's own cells.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_prompt_pg(&self, s: &Stream, out: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr, gate: DevPtr, ldg: usize,
        gstride: usize, nq: usize, nkv: usize, pos0: usize, rows: usize, scale: f32, qsa: Option<(DevPtr, DevPtr, usize, usize)>,
        pg: (DevPtr, u32)) -> Result<()> {
        let (pt, psh) = pg;
        ensure!(nq == 8 * nkv && (pos0 + rows).div_ceil(32) <= 1024 * 32, "attn_prompt: nq {nq} nkv {nkv} cells {}", pos0 + rows);
        let (sel, nsel, top, kp) = qsa.unwrap_or((NULL, NULL, 0, 4));
        if self.attn_sel_on.get() && !sel.is_null() {
            // rows that see more than top groups ((p + 1) / kp > top): q4f_attn_sel (only their own cells); the
            // dense rows before them: q4f_attn_ptc. The kernel of a row depends on its position only, and both
            // kernels give a row the same bits alone or in any block, so any chunking agrees.
            ensure!(kp == 4, "attn_sel: kp {kp} != 4");
            let p_sel = (top + 1) * kp - 1; // first position with (p + 1) / kp > top
            let nd = p_sel.saturating_sub(pos0).min(rows);
            if nd > 0 {
                unsafe {
                    self.go(s, &self.attn_ptc, (nd.div_ceil(8) as u32, nkv as u32), 256, PT_SMEM, (out, q, kc, vc, gate, ldg as u32,
                        gstride as u32, nq as u32, nkv as u32, pos0 as u32, nd as u32, scale, sel, nsel, top as u32, kp as u32, pt, psh,
                        self.attn_bf16.get() as u32))?;
                }
            }
            if nd < rows {
                let (qd, n) = (nq * 256, rows - nd);
                unsafe {
                    let (fsel, smem) = if self.attn_sel1_on.get() { (&self.attn_sel1, AS1_SMEM) } else { (&self.attn_sel, AS_SMEM) };
                    self.go(s, fsel, (n as u32, nkv as u32), 256, smem, (out.add::<f32>(nd * qd), q.add::<f32>(nd * qd),
                        kc, vc, gate.add::<f32>(nd * ldg), ldg as u32, gstride as u32, nq as u32, nkv as u32, (pos0 + nd) as u32,
                        n as u32, scale, sel.add::<u32>(nd * top), nsel.add::<i32>(nd), top as u32, kp as u32, pt, psh,
                        self.attn_bf16.get() as u32))?;
                }
            }
            return Ok(());
        }
        unsafe {
            self.go(s, &self.attn_ptc, (rows.div_ceil(8) as u32, nkv as u32), 256, PT_SMEM, (out, q, kc, vc, gate, ldg as u32,
                gstride as u32, nq as u32, nkv as u32, pos0 as u32, rows as u32, scale, sel, nsel, top as u32, kp as u32, pt, psh,
                self.attn_bf16.get() as u32))?;
        }
        Ok(())
    }

    /// QSA indexer scores (fe-q4 q4_idx_score contract and bits): score [rows][ld], q [rows][nh][128] f32 (nh <= 4),
    /// keys [groups][128] f32 or bf16 (`keys_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn idx_score(&self, s: &Stream, score: DevPtr, q: DevPtr, keys: DevPtr, keys_bf16: bool, nh: usize, pos0: usize,
        rows: usize, kp: usize, ld: usize, scale: f32) -> Result<()> {
        ensure!(nh <= 4, "idx_score: nh {nh} > 4");
        unsafe {
            self.go(s, &self.idx_score, (rows as u32, ld.div_ceil(8 * 4) as u32), 256, 0, (score, q, keys, keys_bf16 as u32,
                nh as u32, pos0 as u32, kp as u32, ld as u32, scale))?;
        }
        Ok(())
    }

    /// GDN recurrence for rows of one slot in order: fe-q4's q4_gdn_rec contract and bits (grid (nvh, 4), block 128
    /// instead of (nvh), 512). o may be NULL; ro = true leaves the state unwritten.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rec(&self, s: &Stream, o: DevPtr, conv: DevPtr, ab: DevPtr, ldab: usize, dt_bias: DevPtr, ssm_a: DevPtr,
        state: DevPtr, rows: usize, nkh: usize, nvh: usize, eps: f32, ro: bool) -> Result<()> {
        unsafe {
            self.go(s, &self.gdn_rec, (nvh as u32, 4u32), 128, 0, (o, conv, ab, ldab as u32, dt_bias, ssm_a, state, rows as u32,
                nkh as u32, nvh as u32, eps, ro as u32, self.gdn_bf16.get() & 4))?;
        }
        Ok(())
    }

    /// PLE after its key / value projections, rows of one slot in order (fused q4_rmsnorm x3 + q4_ple_gate +
    /// q4_ple_conv, the same sums): res [rows][4][2048] += gated + silu(conv); hist [9][8192] advanced unless `ro`;
    /// cn [rows][8192] receives the conv inputs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_post(&self, s: &Stream, res: DevPtr, key: DevPtr, value: DevPtr, nk: DevPtr, nq: DevPtr, nc: DevPtr,
        conv_w: DevPtr, hist: DevPtr, cn: DevPtr, rows: usize, ro: bool, eps: f32) -> Result<()> {
        unsafe {
            self.go(s, &self.ple_post, 1, 1024, 0, (res, key, value, nk, nq, nc, conv_w, hist, cn, rows as u32, ro as u32, eps,
                self.hc_bf16.get() as u32))?;
        }
        Ok(())
    }

    /// QSA selection for rows at positions pos0 .. pos0 + rows from the indexer scores [rows][ld] (fe-q4's
    /// q4_idx_score): sel [rows][top] group ids ascending, nsel [rows] (-1 = dense: the row sees <= top groups).
    pub unsafe fn qsa_topk(&self, s: &Stream, sel: DevPtr, nsel: DevPtr, score: DevPtr, ld: usize, pos0: usize, rows: usize,
        kp: usize, top: usize) -> Result<()> {
        unsafe {
            self.go(s, &self.topk, rows as u32, 1024, 0, (sel, nsel, score, ld as u32, pos0 as u32, kp as u32, top as u32))?;
        }
        Ok(())
    }

    /// Largest cell count of rows at pos0 .. pos0 + rows (with QSA at `top` groups of kp when `qsa`).
    pub fn attn_cells(pos0: usize, rows: usize, qsa: Option<(usize, usize)>) -> usize {
        match qsa {
            Some((kp, top)) => (pos0 + rows).min(top * kp + kp - 1),
            None => pos0 + rows,
        }
    }
    /// f32 elements of the split-attention workspace.
    pub fn attn_part_len(rows: usize, nkv: usize, max_cells: usize, chunk: usize) -> usize {
        rows * nkv * max_cells.div_ceil(chunk) * 8 * 258
    }

    /// Gated attention for rows at pos0 .. (8 q heads a kv head, head dim 256) over the slot's bf16 caches:
    /// dense, or the QSA selection `qsa = Some((sel, nsel, top, kp))` from `qsa_topk`. `chunk` cells a block
    /// (decode / verify 256, prompt e.g. 4096: one block a row); `part` holds attn_part_len(..) f32 when a row
    /// can need more than one block. out [rows][nq][256].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn(&self, s: &Stream, out: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr, gate: DevPtr, ldg: usize,
        gstride: usize, nq: usize, nkv: usize, pos0: usize, rows: usize, scale: f32, qsa: Option<(DevPtr, DevPtr, usize, usize)>,
        chunk: usize, part: DevPtr) -> Result<()> {
        unsafe { self.attn_pg(s, out, q, kc, vc, gate, ldg, gstride, nq, nkv, pos0, rows, scale, qsa, chunk, part, (NULL, 0)) }
    }

    /// `attn` over paged caches (`pg` as in `attn_prompt_pg`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_pg(&self, s: &Stream, out: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr, gate: DevPtr, ldg: usize,
        gstride: usize, nq: usize, nkv: usize, pos0: usize, rows: usize, scale: f32, qsa: Option<(DevPtr, DevPtr, usize, usize)>,
        chunk: usize, part: DevPtr, pg: (DevPtr, u32)) -> Result<()> {
        let (pt, psh) = pg;
        ensure!(nq == 8 * nkv && chunk % 32 == 0 && chunk > 0, "attn: nq {nq} nkv {nkv} chunk {chunk}");
        let (sel, nsel, top, kp) = qsa.unwrap_or((NULL, NULL, 0, 4));
        let maxc = Self::attn_cells(pos0, rows, qsa.map(|q| (q.3, q.2)));
        let zmax = maxc.div_ceil(chunk);
        ensure!(zmax == 1 || !part.is_null(), "attn: {zmax} blocks a row need the part workspace");
        unsafe {
            self.go(s, &self.attn, (rows as u32, nkv as u32, zmax as u32), 256, 0, (out, q, kc, vc, gate, ldg as u32,
                gstride as u32, nq as u32, nkv as u32, pos0 as u32, scale, sel, nsel, top as u32, kp as u32, chunk as u32,
                part, pt, psh, self.attn_bf16.get() as u32))?;
            if zmax > 1 {
                self.go(s, &self.attn_merge, (rows as u32, nq as u32), 256, 0, (out, gate, ldg as u32, gstride as u32,
                    nq as u32, nkv as u32, pos0 as u32, nsel, kp as u32, chunk as u32, zmax as u32, part,
                    self.attn_bf16.get() as u32))?;
            }
        }
        Ok(())
    }

    /// Prompt rows (any count up to `wp.rows`): hc mix with the prompt GEMM (chunk-invariant: a row's bits
    /// depend on its own streams only). Outputs as `hc_mix`, in `wp` (xn, lo).
    pub unsafe fn hc_mix_prompt(&self, s: &Stream, wp: &WsP, hc: &HcW, res: DevPtr, mixed: DevPtr, ldm: usize,
        rows: usize, eps: f32) -> Result<()> {
        ensure!(rows >= 1 && rows <= wp.rows, "hc_mix_prompt: rows {rows} > workspace {}", wp.rows);
        unsafe {
            self.go(s, &self.rmsnorm, (rows * HC) as u32, 256, 0, (wp.xn.ptr(), res, hc.norm, D as u32, HC as u32, eps,
                self.res_fl()))?;
            let mut segs = vec![(hc.down, LOWRANK)];
            if !hc.inject.is_null() {
                segs.push((hc.inject, HC));
            }
            self.gemm(s, wp.lo.ptr(), LO_LD, wp.xn.ptr(), HCD, rows, HCD, &segs, 1.0 / HC as f32, Epi::SiluSeg0)?;
            self.gemm(s, wp.up.ptr(), HCD, wp.lo.ptr(), LO_LD, rows, LOWRANK, &[(hc.up, HCD)], 1.0, Epi::Set)?;
            s.launch(&self.pmix, ((D / 256) as u32, rows as u32), 256, 0, (mixed, ldm as u32, wp.up.ptr(), wp.xn.ptr(),
                D as u32, self.hc_bf16.get() as u32))?;
        }
        Ok(())
    }

    /// The MoE block for prompt rows (any count up to `wp.rows`), then the hc combine into `res` with the
    /// injection logits in wp.lo (from `hc_mix_prompt`): router | shared GEMM, device routing, items sorted by
    /// expert, NVFP4 block-scaled tensor-core GEMMs for gate | up (+ act) and down, shared down GEMM, combine.
    /// Codes / scales / ids are the decode path's; sums differ from it by f32 order only (<= 1e-5 rms).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prompt(&self, s: &Stream, wp: &WsP, w: &MoeW, xm: DevPtr, ldx: usize, res: DevPtr, rows: usize,
        moe_out: Option<DevPtr>, out_out: Option<DevPtr>) -> Result<()> {
        unsafe { self.moe_prompt_marked(s, wp, w, xm, ldx, res, rows, moe_out, out_out, &mut |_| Ok(())) }
    }

    /// `moe_prompt` with `mark(stage)` called after each stage's launches (for per-stage timing).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prompt_marked(&self, s: &Stream, wp: &WsP, w: &MoeW, xm: DevPtr, ldx: usize, res: DevPtr, rows: usize,
        moe_out: Option<DevPtr>, out_out: Option<DevPtr>, mark: &mut dyn FnMut(&str) -> Result<()>) -> Result<()> {
        ensure!(rows >= 1 && rows <= wp.rows, "moe_prompt: rows {rows} > workspace {}", wp.rows);
        let segs = [(w.router, E), (w.sh_gate, 1), (w.sh_gu, 2 * F)];
        let items = rows * TOPK;
        unsafe {
            self.gemm(s, wp.lg.ptr(), LG_LD, xm, ldx, rows, D, &segs, 1.0, Epi::Set)?;
            mark("router|shared gu gemm")?;
            self.go(s, &self.route, rows.div_ceil(16) as u32, 512, 0, (wp.ids.ptr(), wp.wts.ptr(), wp.order.ptr(),
                wp.sact.ptr(), wp.lg.ptr(), LG_LD as u32, rows as u32, NULL, 0u32, NULL, NULL, NULL, (self.hc_bf16.get() || self.res_bf16.get()) as u32, NULL, NULL, NULL, NULL, 0u32))?;
            mark("route")?;
            let t64 = self.pmoe_smem.get() && self.pmoe_t64.get();
            let tile = if self.pmoe_smem.get() && !t64 { 128u32 } else { 64 };
            let max_tiles = (items / tile as usize + E) as u32;
            s.launch(&self.sort, 1, 1024, 0, (wp.ids.ptr(), items as u32, wp.perm.ptr(), wp.pos.ptr(), wp.esort.ptr(),
                wp.tiles.ptr(), wp.ntiles.ptr(), tile))?;
            mark("sort")?;
            if self.pq_rows.get() {
                // x read once a row, quantized for its TOPK items (same codes)
                s.launch(&self.pqr, rows as u32, (D / 16) as u32, 0, (wp.qc.ptr(), wp.qs.ptr(), xm, ldx as u32, wp.pos.ptr(),
                    wp.esort.ptr(), w.in_gu, D as u32))?;
            } else {
                s.launch(&self.pq, items as u32, (D / 16) as u32, 0, (wp.qc.ptr(), wp.qs.ptr(), xm, ldx as u32, wp.perm.ptr(),
                    1u32, wp.esort.ptr(), w.in_gu, D as u32))?;
            }
            mark("quant x")?;
            // y as bf16 when the combine rounds it there anyway (reference points): half the y traffic, same bits
            let ybf = self.pmoe_smem.get() && (self.hc_bf16.get() || self.res_bf16.get());
            if self.pmoe_smem.get() {
                s.launch(if t64 { &self.ggu64 } else { &self.ggu }, ((F / 64) as u32, max_tiles), 256, G_SMEM, (wp.a.ptr(), wp.qc.ptr(), wp.qs.ptr(),
                    wp.tiles.ptr(), wp.ntiles.ptr(), w.gu_c, w.gu_s, w.gs_gu, w.in_gu))?;
            } else {
                s.launch(&self.pgu, (max_tiles, (F / 64) as u32), 128, 0, (wp.a.ptr(), wp.qc.ptr(), wp.qs.ptr(),
                    wp.tiles.ptr(), wp.ntiles.ptr(), w.gu_c, w.gu_s, w.gs_gu, w.in_gu))?;
            }
            mark("gate|up gemm")?;
            s.launch(&self.pq, items as u32, (F / 16) as u32, 0, (wp.qc.ptr(), wp.qs.ptr(), wp.a.ptr(), F as u32,
                wp.perm.ptr(), 0u32, wp.esort.ptr(), w.in_dn, F as u32))?;
            mark("quant act")?;
            if self.pmoe_smem.get() {
                s.launch(if t64 { &self.gdn64 } else { &self.gdn }, ((D / 128) as u32, max_tiles), 256, G_SMEM, (wp.y.ptr(), wp.qc.ptr(), wp.qs.ptr(),
                    wp.tiles.ptr(), wp.ntiles.ptr(), w.dn_c, w.dn_s, w.gs_dn, w.in_dn, ybf as u32))?;
            } else {
                s.launch(&self.pdn, (max_tiles, (D / 128) as u32), 128, 0, (wp.y.ptr(), wp.qc.ptr(), wp.qs.ptr(),
                    wp.tiles.ptr(), wp.ntiles.ptr(), w.dn_c, w.dn_s, w.gs_dn, w.in_dn))?;
            }
            mark("down gemm")?;
            self.gemm(s, wp.sh.ptr(), D, wp.sact.ptr(), F, rows, F, &[(w.sh_down, D)], 1.0, Epi::Set)?;
            mark("shared down gemm")?;
            self.go(s, &self.comb, ((D / 256) as u32, rows as u32), 256, 0, (res, wp.y.ptr(), wp.ids.ptr(), wp.wts.ptr(),
                wp.sh.ptr(), wp.lg.ptr(), LG_LD as u32, wp.lo.ptr().add::<f32>(LOWRANK), LO_LD as u32,
                moe_out.unwrap_or(NULL), out_out.unwrap_or(NULL), wp.pos.ptr(), self.res_fl() | if ybf { 4 } else { 0 }, NULL))?;
        }
            mark("combine")?;
        Ok(())
    }
}

/// Prompt workspace for up to `rows` rows (2048 rows: ~330 MB).
pub struct WsP {
    pub rows: usize,
    pub lg: DeviceBuffer<f32>,
    pub ids: DeviceBuffer<i32>,
    pub wts: DeviceBuffer<f32>,
    pub order: DeviceBuffer<u32>,
    pub sact: DeviceBuffer<f32>,
    pub perm: DeviceBuffer<u32>,
    pub pos: DeviceBuffer<u32>,
    pub esort: DeviceBuffer<u32>,
    pub tiles: DeviceBuffer<u32>,
    pub ntiles: DeviceBuffer<u32>,
    /// NVFP4 codes / scales of the items (x for gate | up, then reused for the act)
    pub qc: DeviceBuffer<u8>,
    pub qs: DeviceBuffer<u8>,
    pub a: DeviceBuffer<f32>,
    pub y: DeviceBuffer<f32>,
    pub sh: DeviceBuffer<f32>,
    pub xn: DeviceBuffer<f32>,
    pub lo: DeviceBuffer<f32>,
    pub up: DeviceBuffer<f32>,
}

impl WsP {
    pub fn new(rows: usize) -> Result<WsP> {
        let it = rows * TOPK;
        Ok(WsP {
            rows,
            lg: DeviceBuffer::zeroed(rows * LG_LD)?,
            ids: DeviceBuffer::zeroed(it)?,
            wts: DeviceBuffer::zeroed(it)?,
            order: DeviceBuffer::zeroed(it)?,
            sact: DeviceBuffer::zeroed(rows * F)?,
            perm: DeviceBuffer::zeroed(it)?,
            pos: DeviceBuffer::zeroed(it)?,
            esort: DeviceBuffer::zeroed(it)?,
            tiles: DeviceBuffer::zeroed(3 * (it / 64 + E))?,
            ntiles: DeviceBuffer::zeroed(1)?,
            qc: DeviceBuffer::zeroed(it * D / 2)?,
            qs: DeviceBuffer::zeroed(it * D / 16)?,
            a: DeviceBuffer::zeroed(it * F)?,
            y: DeviceBuffer::zeroed(it * D)?,
            sh: DeviceBuffer::zeroed(rows * D)?,
            xn: DeviceBuffer::zeroed(rows * HCD)?,
            lo: DeviceBuffer::zeroed(rows * LO_LD)?,
            up: DeviceBuffer::zeroed(rows * HCD)?,
        })
    }
}

/// Logit rows a [`LmScreen`] step takes (more: the full head).
pub const LMS_ROWS: usize = 32;
/// c of the screen bound (kernels/k-q4f/src/lms.rs): the f32 / tensor-core accumulation allowance of both GEMVs.
pub const LMS_C: f32 = 1.0 / 2048.0;

/// Certified lm_head screen (kernels/k-q4f/src/lms.rs): an e4m3 copy of the bf16 lm_head (q4f_f8_quant, the format
/// of the DFlash2 drafter's copy), the per-row bound factors, and the scratch of one step of up to LMS_ROWS rows.
/// `run` leaves in `ids` the argmax of every row (u32::MAX: not certified, run the full head), then the candidate
/// count and the error word.
pub struct LmScreen {
    pub q8: DeviceBuffer<u8>,
    pub qs: DeviceBuffer<f32>,
    pub rr: DeviceBuffer<f32>,
    hn: DeviceBuffer<f32>,
    pv: DeviceBuffer<f32>,
    cand: DeviceBuffer<u32>,
    cnt: DeviceBuffer<u32>,
    ex: DeviceBuffer<f32>,
    pub ids: DeviceBuffer<u32>,
    pub n: usize,
    pub k: usize,
    /// most candidate columns a step recomputes (a multiple of 16)
    pub cap: usize,
    /// ks of the full head's q4f_gemv_tc (ks_tc(n, k)): the gather sums the same K parts
    pub ks: u32,
    /// warps a 16-column tile of the e4m3 GEMV (head_gemv's rule)
    pub ks8: u32,
    /// the bound's factor (1; 0.01 = the planted fault)
    pub fault: f32,
}

impl LmScreen {
    /// The copy and bound factors of the bf16 rows `w` [n][k]; synchronous.
    pub fn new(q: &Q4f, s: &Stream, w: DevPtr, n: usize, k: usize, cap: usize, fault: f32) -> Result<LmScreen> {
        ensure!(k % 256 == 0 && cap >= 16 && cap % 16 == 0 && n >= 1, "lm screen: n {n} k {k} cap {cap}");
        let q8 = DeviceBuffer::<u8>::zeroed(n * k)?;
        let qs = DeviceBuffer::<f32>::zeroed(n)?;
        let rr = DeviceBuffer::<f32>::zeroed(n)?;
        unsafe {
            q.f8_copy(s, q8.ptr(), qs.ptr(), w, n, k)?;
            s.launch(&q.lms_rows, n as u32, 256, 0, (rr.ptr(), w, q8.ptr(), qs.ptr(), k as u32, LMS_C))?;
        }
        s.sync()?;
        let mut ks8 = 1usize;
        while ks8 < 8 && n.div_ceil(128 / ks8) < 96 && k % (128 * ks8) == 0 {
            ks8 *= 2;
        }
        Ok(LmScreen {
            q8,
            qs,
            rr,
            hn: DeviceBuffer::zeroed(LMS_ROWS)?,
            pv: DeviceBuffer::zeroed(LMS_ROWS + 256)?,
            cand: DeviceBuffer::zeroed(cap)?,
            cnt: DeviceBuffer::zeroed(2)?,
            ex: DeviceBuffer::zeroed(LMS_ROWS * cap)?,
            ids: DeviceBuffer::zeroed(LMS_ROWS + 2)?,
            n,
            k,
            cap,
            ks: ks_tc(n, k),
            ks8: ks8 as u32,
            fault,
        })
    }

    /// One step over the logit rows x [rows][ldx] (rows <= LMS_ROWS) and the bf16 rows `w` the copy was made from;
    /// `sbuf`: f32 scratch [rows][n] (the screen values). Graph-capturable (no host sync, fixed launch shapes).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(&self, q: &Q4f, s: &Stream, x: DevPtr, ldx: usize, rows: usize, w: DevPtr, sbuf: DevPtr) -> Result<()> {
        ensure!(rows >= 1 && rows <= LMS_ROWS && ldx % 4 == 0, "lm screen: rows {rows} ldx {ldx}");
        let (n, k, cap) = (self.n, self.k, self.cap);
        let parts = Q4f::argmax_parts(rows, n);
        unsafe {
            s.launch(&q.lms_hn, rows as u32, 256, 0, (self.hn.ptr(), self.cnt.ptr(), x, ldx as u32, k as u32, self.fault))?;
            s.launch(&q.gemv_f8, (n.div_ceil(128 / self.ks8 as usize) as u32, rows.div_ceil(32) as u32), 256, 0, (sbuf, n as u32,
                x, ldx as u32, rows as u32, k as u32, self.q8.ptr(), self.qs.ptr(), n as u32, 1.0f32, self.ks8))?;
            s.launch(&q.lms_part, (parts as u32, rows as u32), 256, 0, (self.pv.ptr(), sbuf, n as u32, n as u32, self.rr.ptr(),
                self.hn.ptr()))?;
            s.launch(&q.lms_cand, n.div_ceil(256) as u32, 256, 0, (self.cand.ptr(), self.cnt.ptr(), sbuf, n as u32, n as u32,
                self.rr.ptr(), self.hn.ptr(), self.pv.ptr(), parts as u32, rows as u32, cap as u32))?;
            self.gather(q, s, x, ldx, rows, w)?;
            s.launch(&q.lms_argmax, rows as u32, 256, 0, (self.ids.ptr(), self.ex.ptr(), cap as u32, self.cand.ptr(),
                self.cnt.ptr(), cap as u32, rows as u32))?;
        }
        Ok(())
    }

    /// The exact-recompute pass alone: ex[r][j] = q4f_gemv_tc's value of column cand[j] (j < min(cnt[0], cap)).
    pub unsafe fn gather(&self, q: &Q4f, s: &Stream, x: DevPtr, ldx: usize, rows: usize, w: DevPtr) -> Result<()> {
        let (k, cap) = (self.k, self.cap);
        unsafe {
            s.launch(&q.lms_gather, ((cap / 16) as u32, rows.div_ceil(16) as u32), 32 * self.ks, 0, (self.ex.ptr(), cap as u32, x,
                ldx as u32, rows as u32, k as u32, w, self.cand.ptr(), self.cnt.ptr(), cap as u32, self.ks))?;
        }
        Ok(())
    }

    /// Device scratch for checks: the candidate list, its count words and the exact values [LMS_ROWS][cap].
    pub fn scratch(&self) -> (DevPtr, DevPtr, DevPtr) {
        (self.cand.ptr(), self.cnt.ptr(), self.ex.ptr())
    }
}
