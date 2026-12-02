//! Decode rows: one row per lane, N lanes a step, with the reference engine's decode-family arithmetic (each row has
//! the bits of that lane's decode row through `Engine::layer_segs` + `Model::forward_segs`, alone or batched) in fewer
//! launches (k-inkm `inksdec.rs`). Each row's lane and position are read from the device and each lane's caches and
//! convolution states from a device lane table, so one CUDA graph per row count serves any set of lanes; the graph
//! is captured on first use and replayed.
//!
//! Per layer: inksd_bar (the previous layer's MLP tail + attention residual + input norms), the EXL3 q/g/k/v
//! projections, inksd_gemv (wr_du, sink and the dynamic-conv taps, each output's sum in inks_gemm's order),
//! inksd_qkv (clips, K / V convolutions, head norms, cache stores), inksd_scores + inksd_attn (attention and the
//! output gate), the EXL3 wo, reduce 1, inksd_bar (attention tail + MLP residual + norm), inksd_gemv (router),
//! inksd_pick, fe-moe, reduce 2. After the last layer: inksd_bar (MLP tail + output residual + final norm), the
//! head, the logits gather. Only decode rows come here: prefill rows stay on the prompt family (`Model::forward_segs`).
use crate::engine::{lin_family, Engine};
use crate::moe::Moe;
use crate::weights::{AttnLin, KvConv, LayerW};
use anyhow::{ensure, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};
use fe_exl3::gpu::pdl;
use fe_exl3::linear::{Dtype, Linear, Workspace};

type B<T> = DeviceBuffer<T>;

/// Lanes the lane table holds.
pub const LANES_MAX: usize = 32;
/// Rows (lanes) a step takes at most.
pub const ROWS_MAX: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
struct LaneLayer {
    k: u64,
    v: u64,
    st_k: u64,
    st_v: u64,
    st_a: u64,
    st_m: u64,
    ring: u32,
    kv6: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rows {
    rowpos: u64,
    rowlane: u64,
    rowt: u64,
    lt: u64,
    nlay: u32,
    nmax: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BarDesc {
    pre: u32,
    boundary: u32,
    nb: u32,
    nq: u32,
    dim: u32,
    hs_f32: u32,
    st_layer: u32,
    pf: u32,
    rows: Rows,
    part: u64,
    conv: u64,
    h: u64,
    r: u64,
    hout: u64,
    hs: u64,
    blocks: u64,
    query: u64,
    w: [u64; 3],
    y: [u64; 3],
    dbg: u64,
    pre_ws: u64,
    npre: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BarPreDesc {
    npre: u32,
    nq: u32,
    dim: u32,
    _pad: u32,
    rows: Rows,
    blocks: u64,
    query: u64,
    out: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PickDesc {
    ids: u64,
    wts: u64,
    bias: u64,
    counter: u64,
    experts: u32,
    topk: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemvSeg {
    w: u64,
    x: u64,
    y: u64,
    n: u32,
    y_f32: u32,
    blk0: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QkvDesc {
    hl: u32,
    kl: u32,
    ldqg: u32,
    ldkv: u32,
    dynconv: u32,
    logs: u32,
    layer: u32,
    _pad: u32,
    thr_qk: f32,
    thr_rel: f32,
    n_floor: f32,
    alpha: f32,
    rows: Rows,
    qp: u64,
    qscale: u64,
    qb: u64,
    rl: u64,
    rscale: u64,
    rs: u64,
    kp: u64,
    vp: u64,
    kw: u64,
    vw: u64,
    dwk: u64,
    dwv: u64,
    qr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnDesc {
    hl: u32,
    kl: u32,
    rel: u32,
    window: u32,
    smax: u32,
    layer: u32,
    ldg: u32,
    _pad: u32,
    rows: Rows,
    q: u64,
    qr: u64,
    rs: u64,
    proj: u64,
    sink: u64,
    gate: u64,
    s: u64,
    out: u64,
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn upload<T: Copy>(v: &[T]) -> Result<B<u8>> {
    Ok(B::from_slice(bytes(v))?)
}

/// Where each launch of a layer finds its descriptor.
#[derive(Clone, Copy)]
struct LPlan {
    bar_in: usize,
    bar_mlp: usize,
    /// (first segment, segments, blocks)
    gemv_attn: (usize, u32, u32),
    gemv_router: (usize, u32, u32),
    pick: usize,
    qkv: usize,
    attn: usize,
}

/// The tc attention plan (see `Dec::tc`).
struct TcDec {
    gkeys: usize,
    projt: Vec<B<u16>>,
    /// attn_tcs scratch for up to nmax rows: arrival counters [kvh], st [rows][heads][ngx][2], part [rows][heads][ngx][128]
    cnt: B<u32>,
    st: B<f32>,
    part: B<f32>,
    /// attn_tcp's pass-1 scores u16 [2][heads][ring] (global-layer segments of 1-2 rows)
    sc: B<u16>,
}

/// What ends the step: the final residual + norm feeding the head (the model), or (a layer slice) the last layer's
/// output written to `hb[layers % 2]` and nothing after it.
pub enum Tail {
    Head { out_q: DevPtr, norm: DevPtr },
    Slice,
}

pub struct Dec {
    _m: Module,
    f_bar: Function,
    f_gemv: Function,
    f_qkv: Function,
    f_scores: Function,
    f_attn: Function,
    f_attn_sl: Function,
    /// sliding layers' attention in one launch (inksd_attn_sl: the same bits as inksd_scores + inksd_attn;
    /// INKS_DEC_ATTN1=1)
    pub attn1: bool,
    f_rms: Function,
    f_pick: Function,
    /// draft taps (`Model::enable_taps` layout): rows of the inputs of the tapped layers and of the final norm copied into
    /// the TapCap buffer [cap][nt][hidden] with the draft kernels' drs_copy_rows, as `Model::forward_segs` does
    taps: Option<(DevPtr, usize, Vec<Option<usize>>)>,
    _dm: Module,
    f_copy: Function,
    /// rows the buffers hold
    pub nmax: usize,
    nlay: usize,
    rowpos: B<u32>,
    rowlane: B<u32>,
    rowt: B<u32>,
    lt: B<u8>,
    lt_host: Vec<LaneLayer>,
    pub x: B<u16>,
    /// layer l's inputs are hb[l % 2] ([rows][hidden])
    pub hb: [B<u16>; 2],
    _r: B<f32>,
    xq: B<u16>,
    xk: B<u16>,
    xv: B<u16>,
    qkv: B<u16>,
    klb: B<u16>,
    vlb: B<u16>,
    _bufs: Vec<B<u16>>,
    _sc: B<f32>,
    o2: B<u16>,
    af: B<f32>,
    xm: B<u16>,
    logits: B<f32>,
    ids: B<i32>,
    wts: B<f32>,
    moe: B<f32>,
    _blocks: B<u16>,
    pub hn: B<u16>,
    pub lg: B<u16>,
    picks: B<u8>,
    _counter: B<u32>,
    /// the router pick runs inside fe-moe route launch (moe_route_pick; the same bits; A B B A 31.29 vs 31.92 ms; INKS_DEC_ROUTEPICK=0: off)
    pub route_pick: bool,
    /// the router pick runs in the router GEMV last block (INKS_DEC_FUSEPICK=1; the same bits; measured 0.5 ms slower, off)
    pub fuse_pick: bool,
    bar_dbg: Option<B<u64>>,
    /// inksd_bar_mb (8 blocks a row, row barriers; the same sum trees) instead of inksd_bar (INKS_DEC_BARMB=1)
    pub bar_mb: bool,
    f_bar_mb: Function,
    mb_scratch: B<f32>,
    mb_bars: B<u32>,
    bars: B<u8>,
    bars_host: Vec<BarDesc>,
    /// block-state warp sums precomputed on the second stream after each block boundary (inksd_barpre; the same bits;
    /// INKS_DEC_BARPRE=1, `set_barpre`): per (layer, residual kind) f32 [nmax][16 * 4 * 8], and for each boundary
    /// layer the precompute descriptors of the next block's layers
    pub barpre: bool,
    f_barpre: Function,
    f_rollback: Function,
    f_argmax: Function,
    /// rollback tables per lane: (buffer pointers + channels, buffers, max channels)
    rb_tabs: std::collections::HashMap<usize, (Vec<u64>, B<u64>, u32)>,
    am_out: B<u32>,
    /// the uploaded softcap table (host table address and one value as the key)
    am_tab: Option<((usize, u32), B<f32>)>,
    pre_ws: B<f32>,
    pre_descs: B<u8>,
    /// per boundary layer b: (first descriptor, count) of the layers b + 1 .. b + block_layers; per bar index its pre slot
    pre_groups: Vec<Option<(usize, usize)>>,
    bar_pre: Vec<Option<(u64, u32)>>,
    ev_pre: fe_cuda::Event,
    /// inksd_bar prefetches the next block state (INKS_DEC_PF=0: not); change with `set_prefetch`
    pub prefetch: bool,
    segs: B<u8>,
    segs_host: Vec<GemvSeg>,
    /// outputs a block of inksd_gemv (the same bits for any value)
    pub gemv_gr: u32,
    /// inksd_gemv inner loop with eight word pairs loaded ahead (the same bits; INKS_DEC_GEMVU=1, off until timed)
    pub gemv_unroll: bool,
    qkvs: B<u8>,
    attns: B<u8>,
    plans: Vec<LPlan>,
    bar_fin: usize,
    pub ws: Workspace,
    /// captured steps by row count
    pub graphs: std::collections::HashMap<(usize, bool, Vec<usize>), fe_cuda::Graph>,
    /// With INKS_ATTN_DECODE=tc (Engine::attn_tc_decode): attention through k-inkm's split decode form `attn_tcd` (bitwise the
    /// tc row that layer_segs computes for decode segments then) instead of inksd_scores / inksd_attn; per layer its
    /// transposed rel projection
    tc: Option<TcDec>,
    /// global-layer tc decode segments of 1-2 rows through attn_tcp (WP10's packed form, the same bits; INKS_DEC_TCP=0: attn_tcs)
    pub tc_packed: bool,
    /// lanes of the rows of the last step (tc graphs bake the lanes' cache pointers in)
    last_lanes: Vec<usize>,
    /// wo and the experts write their partials into the RoCE send slot (fe-fabric presend) when the fabric has RoCE
    /// up (INKS_DEC_PRESEND=1; the same bits)
    pub presend: bool,
    /// blocks of inksd_scores a row
    pub score_blocks: u32,
    /// when Some (no graph): each layer's output rows, read back after the launch that writes them
    pub dump: Option<Vec<Vec<u16>>>,
    /// when Some (no graph): per-stage GPU times (ms, events between the stages) summed over steps
    pub stages: Option<Vec<(&'static str, f64)>>,
    ev: Vec<(&'static str, fe_cuda::Event)>,
    /// the wr / sink / dynamic-tap GEMV runs on s2 beside the q/g/k/v projections (fork / join events; INKS_DEC_FORK=0:
    /// in line)
    pub fork: bool,
    s2: Stream,
    ev_fork: fe_cuda::Event,
    ev_join: fe_cuda::Event,
}

fn p<T: Copy>(b: &B<T>) -> u64 {
    b.ptr().0
}

impl Dec {
    /// The decode plan for `layers` (layers 0.. of the model, in order) on the engine's rank, up to `nmax` rows (lanes)
    /// a step; `linears`: every EXL3 linear the step runs (for the workspace), `head_n`: head rows of this rank (0 without
    /// a head).
    #[allow(clippy::too_many_arguments)]
    pub fn new(eng: &Engine, nmax: usize, layers: &[LayerW], tail: Tail, linears: &[&Linear], head_n: usize) -> Result<Dec> {
        let t = &eng.c.text;
        let world = eng.world;
        let (d, hl, kl) = (t.hidden, t.q_heads / world, t.kv_heads / world);
        let (qw, kw, rw) = (hl * t.head_dim, kl * t.head_dim, hl * t.d_rel);
        ensure!(t.head_dim == 128 && t.d_rel == 16 && t.sconv_taps == 4, "decode kernels: head dim 128, d_rel 16, 4 taps");
        ensure!(t.window <= 1024, "decode attention: a window of at most 1024 keys (inksd_attn_sl)");
        ensure!(8 % kl == 0 && hl / kl <= 8, "decode attention: {kl} kv heads a rank (a divisor of 8), {} query heads each", hl / kl);
        ensure!(d % 512 == 0 && d <= 4608 && hl % kl == 0 && t.topk <= 32 && t.experts <= 512, "decode kernels: hidden {d}, heads {hl} / {kl}");
        ensure!((1..=ROWS_MAX).contains(&nmax) && nmax <= eng.cap, "decode rows {nmax} (at most {ROWS_MAX} and the engine's {})", eng.cap);
        ensure!(!layers.is_empty() && layers.iter().enumerate().all(|(i, lw)| lw.l == i), "decode layers 0..n in order");
        ensure!(layers[0].attn_q.is_none() && !layers[0].global, "layer 0: no attention queries, sliding");
        let m = Module::load(crate::kern::K_INKM_CUBIN)?;
        let f = |n: &str| m.function(n);
        let z16 = |n: usize| B::<u16>::zeroed(n.max(1));
        let z32 = |n: usize| B::<f32>::zeroed(n.max(1));
        let nm = nmax;
        let smax = eng.ctx.max(1);
        let nlay = layers.len();
        let rowpos = B::<u32>::zeroed(ROWS_MAX)?;
        let rowlane = B::<u32>::zeroed(ROWS_MAX)?;
        let rowt = B::<u32>::zeroed(ROWS_MAX)?;
        let lt = B::<u8>::zeroed(LANES_MAX * nlay * std::mem::size_of::<LaneLayer>())?;
        let rows = Rows { rowpos: p(&rowpos), rowlane: p(&rowlane), rowt: p(&rowt), lt: lt.ptr().0, nlay: nlay as u32, nmax: nm as u32 };
        let x = z16(nm * d)?;
        let hb = [z16(nm * d)?, z16(nm * d)?];
        let r = z32(nm * d)?;
        let (xq, xk, xv) = (z16(nm * d)?, z16(nm * d)?, z16(nm * d)?);
        let qkv = z16(nm * (2 * qw + 2 * kw))?;
        let (klb, vlb) = (z16(nm * kw)?, z16(nm * kw)?);
        let (qr, qb, rl, rs, sinkb, dwk, dwv) = (z16(nm * qw)?, z16(nm * qw)?, z16(nm * rw)?, z16(nm * rw)?, z16(nm * hl)?, z16(nm * kl * 4)?, z16(nm * kl * 4)?);
        let sc = z32(nm * hl * smax)?;
        let o2 = z16(nm * qw)?;
        let af = z32(nm * d)?;
        let xm = z16(nm * d)?;
        let logits = z32(nm * t.experts)?;
        let ids = B::<i32>::zeroed(nm * t.topk)?;
        let wts = z32(nm * t.topk)?;
        let moe = z32(nm * d)?;
        let blocks = z16(16 * nm * d)?;
        let hn = z16(nm * d)?;
        let lg = z16(nm * head_n)?;
        let mut bars: Vec<BarDesc> = Vec::new();
        let mut segs: Vec<GemvSeg> = Vec::new();
        let mut qkvs: Vec<QkvDesc> = Vec::new();
        let mut attns: Vec<AttnDesc> = Vec::new();
        let mut plans = Vec::new();
        let mut picks: Vec<PickDesc> = Vec::new();
        let counter = B::<u32>::zeroed(1)?;
        let mut nb = 0u32;
        // outputs a block of inksd_gemv (INKS_DEC_GEMVGR, 4 or 8; `set_gemv_gr` changes it)
        let gr = std::env::var("INKS_DEC_GEMVGR").ok().and_then(|v| v.parse::<u32>().ok()).filter(|g| (1..=8).contains(g)).unwrap_or(8);
        let seg_group = |segs: &mut Vec<GemvSeg>, list: &[(u64, u64, u64, usize, bool)]| -> (usize, u32, u32) {
            let first = segs.len();
            let mut blk = 0u32;
            for &(w, xx, y, n, f32o) in list {
                segs.push(GemvSeg { w, x: xx, y, n: n as u32, y_f32: f32o as u32, blk0: blk, _pad: 0 });
                blk += n.div_ceil(gr as usize) as u32;
            }
            (first, list.len() as u32, blk)
        };
        for (l, lw) in layers.iter().enumerate() {
            let g = lw.global;
            let boundary = l % t.block_layers == 0;
            let attn_nb = nb;
            let bar_in = bars.len();
            let mut b = BarDesc { dim: d as u32, rows, blocks: p(&blocks), ..Default::default() };
            b.y = [p(&xq), p(&xk), p(&xv)];
            for (i, w) in lw.norms.iter().enumerate() {
                b.w[i] = w.ptr().0;
            }
            if l == 0 {
                b.pre = 0;
                b.hs = p(&hb[0]);
                b.nq = 0;
            } else {
                let pl = &layers[l - 1];
                b.pre = 2;
                b.part = p(&moe);
                b.conv = pl.mconv.ptr().0;
                b.st_layer = (l - 1) as u32;
                b.r = p(&r);
                b.hout = p(&hb[l % 2]);
                b.nb = attn_nb;
                b.nq = if g { 3 } else { 1 };
                b.query = lw.attn_q.as_ref().map(|q| q.ptr().0).unwrap_or(0);
                ensure!(b.query != 0, "layer {l}: attention queries");
            }
            bars.push(b);
            let (qp, gp, ldqg, kp, vp, ldkv) = match &lw.attn {
                AttnLin::Fused(_) => {
                    let ld = 2 * qw + 2 * kw;
                    let q = qkv.ptr();
                    (q, q.add::<u16>(qw), ld, q.add::<u16>(2 * qw), q.add::<u16>(2 * qw + kw), ld)
                }
                AttnLin::Split { .. } => {
                    let q = qkv.ptr();
                    (q, q.add::<u16>(qw), 2 * qw, klb.ptr(), vlb.ptr(), kw)
                }
            };
            let mut list = vec![(lw.wr.ptr().0, p(&xq), p(&rl), rw, false), (lw.sink.ptr().0, p(&xq), p(&sinkb), hl, false)];
            let (kwt, vwt) = match &lw.kv {
                KvConv::Static { k, v } => (k.ptr().0, v.ptr().0),
                KvConv::Dyn { kstat, vstat, kwp, vwp } => {
                    list.push((kwp.ptr().0, p(&xk), p(&dwk), kl * 4, false));
                    list.push((vwp.ptr().0, p(&xv), p(&dwv), kl * 4, false));
                    (kstat.ptr().0, vstat.ptr().0)
                }
            };
            ensure!(g == matches!(lw.kv, KvConv::Dyn { .. }), "layer {l}: conv form");
            let gemv_attn = seg_group(&mut segs, &list);
            let qkvi = qkvs.len();
            qkvs.push(QkvDesc {
                hl: hl as u32,
                kl: kl as u32,
                ldqg: ldqg as u32,
                ldkv: ldkv as u32,
                dynconv: g as u32,
                logs: g as u32,
                layer: l as u32,
                _pad: 0,
                thr_qk: t.qk_clip as f32,
                thr_rel: t.rel_clip as f32,
                n_floor: t.log_scaling_n_floor as f32,
                alpha: t.log_scaling_alpha as f32,
                rows,
                qp: qp.0,
                qscale: lw.qscale.ptr().0,
                qb: p(&qb),
                rl: p(&rl),
                rscale: lw.rscale.ptr().0,
                rs: p(&rs),
                kp: kp.0,
                vp: vp.0,
                kw: kwt,
                vw: vwt,
                dwk: p(&dwk),
                dwv: p(&dwv),
                qr: p(&qr),
            });
            let attni = attns.len();
            attns.push(AttnDesc {
                hl: hl as u32,
                kl: kl as u32,
                rel: t.rel_extent as u32,
                window: if g { 0 } else { t.window as u32 },
                smax: smax as u32,
                layer: l as u32,
                ldg: ldqg as u32,
                _pad: 0,
                rows,
                q: p(&qb),
                qr: p(&qr),
                rs: p(&rs),
                proj: lw.proj.ptr().0,
                sink: p(&sinkb),
                gate: gp.0,
                s: p(&sc),
                out: p(&o2),
            });
            if boundary {
                nb += 1;
            }
            let bar_mlp = bars.len();
            bars.push(BarDesc {
                pre: 1,
                boundary: boundary as u32,
                nb: attn_nb,
                nq: 1,
                dim: d as u32,
                hs_f32: 0,
                st_layer: l as u32,
                pf: 0,
                rows,
                part: p(&af),
                conv: lw.aconv.ptr().0,
                h: p(&hb[l % 2]),
                r: p(&r),
                hout: 0,
                hs: 0,
                blocks: p(&blocks),
                query: lw.mlp_q.ptr().0,
                w: [lw.mlp_norm.ptr().0, 0, 0],
                y: [p(&xm), 0, 0],
                dbg: 0,
                pre_ws: 0,
                npre: 0,
                _pad2: 0,
            });
            let gemv_router = seg_group(&mut segs, &[(lw.router.ptr().0, p(&xm), p(&logits), t.experts, true)]);
            let pick = picks.len();
            picks.push(PickDesc { ids: p(&ids), wts: p(&wts), bias: lw.rbias.ptr().0, counter: p(&counter), experts: t.experts as u32,
                topk: t.topk as u32, scale: t.route_scale as f32, _pad: 0 });
            plans.push(LPlan { bar_in, bar_mlp, gemv_attn, gemv_router, pick, qkv: qkvi, attn: attni });
        }
        let last = &layers[nlay - 1];
        let bar_fin = bars.len();
        let mut b = BarDesc {
            pre: 2,
            dim: d as u32,
            st_layer: (nlay - 1) as u32,
            rows,
            part: p(&moe),
            conv: last.mconv.ptr().0,
            r: p(&r),
            hout: p(&hb[nlay % 2]),
            nb,
            blocks: p(&blocks),
            y: [p(&hn), 0, 0],
            ..Default::default()
        };
        match tail {
            Tail::Head { out_q, norm } => {
                b.nq = 1;
                b.query = out_q.0;
                b.w = [norm.0, 0, 0];
            }
            Tail::Slice => b.nq = 0,
        }
        bars.push(b);
        // block-state sums ahead of time: for each boundary layer b, the residual kernels of layers b + 1 ..= b + block_layers
        // (attention and MLP) over their block states 0..attn_nb (all written by b's MLP residual kernel)
        let pre_ws = z32((2 * nlay).max(1) * nm * 16 * 4 * 8)?;
        let mut pre_descs: Vec<BarPreDesc> = Vec::new();
        let mut pre_groups: Vec<Option<(usize, usize)>> = vec![None; nlay];
        let mut bar_pre: Vec<Option<(u64, u32)>> = vec![None; bars.len()];
        {
            let mut nbs = 0u32;
            let mut attn_nb = vec![0u32; nlay];
            for (l, an) in attn_nb.iter_mut().enumerate() {
                *an = nbs;
                if l % t.block_layers == 0 {
                    nbs += 1;
                }
            }
            for b in (0..nlay).step_by(t.block_layers) {
                let first = pre_descs.len();
                for l in b + 1..(b + t.block_layers + 1).min(nlay) {
                    let npre = attn_nb[l];
                    if npre == 0 {
                        continue;
                    }
                    let lw = &layers[l];
                    for (kind, bi) in [(0usize, plans[l].bar_in), (1, plans[l].bar_mlp)] {
                        let (query, nq) = if kind == 0 {
                            (lw.attn_q.as_ref().map(|q| q.ptr().0).unwrap_or(0), if lw.global { 3 } else { 1 })
                        } else {
                            (lw.mlp_q.ptr().0, 1)
                        };
                        if query == 0 {
                            continue;
                        }
                        let out = pre_ws.ptr().add::<f32>((l * 2 + kind) * nm * 16 * 4 * 8).0;
                        pre_descs.push(BarPreDesc { npre, nq, dim: d as u32, _pad: 0, rows, blocks: p(&blocks), query, out });
                        bar_pre[bi] = Some((out, npre));
                    }
                }
                if pre_descs.len() > first {
                    pre_groups[b] = Some((first, pre_descs.len() - first));
                }
            }
        }
        let barpre = std::env::var("INKS_DEC_BARPRE").map(|v| v == "1").unwrap_or(false);
        if barpre {
            for (i, b) in bars.iter_mut().enumerate() {
                if let Some((pw, n)) = bar_pre[i] {
                    b.pre_ws = pw;
                    b.npre = n;
                }
            }
        }
        let pf = std::env::var("INKS_DEC_PF").map(|v| v != "0").unwrap_or(true);
        for b in bars.iter_mut() {
            b.pf = pf as u32;
        }
        // decode rows follow the engine's decode attention family: the reference decode attention (default, and under
        // INKS_ATTN=tc, which is prefill only), or with INKS_ATTN_DECODE=tc (Engine::attn_tc_decode, a check option) the tc
        // form, through its split decode kernels (bitwise the tc row)
        // the plan exists when any layer type decodes through tc; each layer then picks by Engine::tc_decode_layer (tc: every
        // layer; tcg: the full-attention layers), the predicate layer_segs uses
        let tc = match eng.attn_tc.filter(|_| eng.attn_tc_decode) {
            Some(gk) => {
                let mut projt = Vec::new();
                for lw in layers.iter() {
                    let b = z16(t.rel_extent * 16)?;
                    eng.k.proj_t(&eng.s, b.ptr(), lw.proj.ptr(), t.rel_extent)?;
                    projt.push(b);
                }
                eng.s.sync()?;
                let gmax = (1..=nm).flat_map(|r| [0, t.window].map(|w| crate::kern::Kern::tcs_groups(eng.ctx, w, gk, r))).max().unwrap();
                let ringmax = eng.ctx.next_multiple_of(64);
                Some(TcDec { gkeys: gk, projt, cnt: B::<u32>::zeroed(kl.max(1))?, st: z32(nm * hl * gmax * 2)?, part: z32(nm * hl * gmax * 128)?,
                    sc: z16(2 * hl * ringmax)? })
            }
            None => None,
        };
        let dm = Module::load(crate::draft::K_DRAFT_CUBIN)?;
        let f_copy = dm.function("drs_copy_rows")?;
        let f_gemv = f("inksd_gemv")?;
        let f_bar_mb = f("inksd_bar_mb")?;
        f_gemv.set_max_dynamic_smem((3 * (8 + ROWS_MAX) * 520 * 2) as u32)?;
        Ok(Dec {
            f_bar: f("inksd_bar")?,
            f_gemv,
            f_qkv: f("inksd_qkv")?,
            f_scores: f("inksd_scores")?,
            f_attn: f("inksd_attn")?,
            f_attn_sl: f("inksd_attn_sl")?,
            attn1: std::env::var("INKS_DEC_ATTN1").map(|v| v == "1").unwrap_or(false),
            f_rms: f("ink_rms")?,
            f_pick: f("inksd_pick")?,
            nmax: nm,
            nlay,
            rowpos,
            rowlane,
            rowt,
            lt,
            lt_host: Vec::new(),
            picks: upload(&picks)?,
            _counter: counter,
            fuse_pick: std::env::var("INKS_DEC_FUSEPICK").map(|v| v == "1").unwrap_or(false),
            route_pick: std::env::var("INKS_DEC_ROUTEPICK").map(|v| v != "0").unwrap_or(true),
            bar_dbg: None,
            bar_mb: std::env::var("INKS_DEC_BARMB").map(|v| v == "1").unwrap_or(false),
            f_bar_mb,
            mb_scratch: B::<f32>::zeroed(ROWS_MAX * (16 * 4 + 4) * 8)?,
            mb_bars: B::<u32>::zeroed(ROWS_MAX)?,
            bars: upload(&bars)?,
            bars_host: bars,
            barpre,
            f_barpre: f("inksd_barpre")?,
            f_rollback: f("inksd_rollback")?,
            f_argmax: f("inksd_argmax")?,
            _m: m,
            rb_tabs: std::collections::HashMap::new(),
            am_out: B::<u32>::zeroed(ROWS_MAX)?,
            am_tab: None,
            pre_ws,
            pre_descs: upload(&pre_descs)?,
            pre_groups,
            bar_pre,
            ev_pre: fe_cuda::Event::new_no_timing()?,
            prefetch: pf,
            segs: upload(&segs)?,
            segs_host: segs,
            gemv_gr: gr,
            gemv_unroll: std::env::var("INKS_DEC_GEMVU").map(|v| v == "1").unwrap_or(false),
            qkvs: upload(&qkvs)?,
            attns: upload(&attns)?,
            plans,
            bar_fin,
            ws: Workspace::new(linears, nm as u32)?,
            graphs: std::collections::HashMap::new(),
            tc,
            last_lanes: Vec::new(),
            tc_packed: std::env::var("INKS_DEC_TCP").map(|v| v != "0").unwrap_or(true),
            taps: None,
            _dm: dm,
            f_copy,
            presend: std::env::var("INKS_DEC_PRESEND").map(|v| v == "1").unwrap_or(false),
            score_blocks: 288,
            dump: None,
            stages: None,
            ev: Vec::new(),
            fork: std::env::var("INKS_DEC_FORK").map(|v| v != "0").unwrap_or(true),
            s2: Stream::new()?,
            ev_fork: fe_cuda::Event::new_no_timing()?,
            ev_join: fe_cuda::Event::new_no_timing()?,
            x,
            hb,
            _r: r,
            xq,
            xk,
            xv,
            qkv,
            klb,
            vlb,
            _bufs: vec![qr, qb, rl, rs, sinkb, dwk, dwv],
            _sc: sc,
            o2,
            af,
            xm,
            logits,
            ids,
            wts,
            moe,
            _blocks: blocks,
            hn,
            lg,
        })
    }

    /// Copy draft taps from now on into `buf` (TapCap's [cap][nt][hidden]), `taps` = mtp.taps (a layer index per slot, the
    /// last one at or past the layer count = the final-norm rows); None: no taps.
    pub fn set_taps(&mut self, t: Option<(DevPtr, &[usize])>) -> Result<()> {
        self.taps = match t {
            Some((buf, list)) => {
                let nt = list.len();
                let mut slot = vec![None; self.nlay];
                for (i, &l) in list.iter().enumerate() {
                    if l < self.nlay {
                        slot[l] = Some(i);
                    } else {
                        ensure!(i == nt - 1, "the final-norm tap must be the last");
                    }
                }
                Some((buf, nt, slot))
            }
            None => None,
        };
        Ok(())
    }

    fn tap(&self, s: &Stream, slot: usize, x: DevPtr, n: usize, d: usize) -> Result<()> {
        if let Some((buf, nt, _)) = &self.taps {
            unsafe { s.launch(&self.f_copy, n as u32, 256u32, 0, (buf.add::<u16>(slot * d), (nt * d) as u32, x, d as u32, d as u32))? };
        }
        Ok(())
    }

    /// inksd_gemv outputs a block (1..=8): the segments' block offsets and the plans' block counts follow (descriptors
    /// rewritten; capture graphs after this).
    pub fn set_gemv_gr(&mut self, gr: u32) -> Result<()> {
        ensure!((1..=8).contains(&gr) && self.graphs.is_empty(), "gemv outputs a block {gr} (1..=8, before any graph)");
        let regroup = |segs: &mut Vec<GemvSeg>, (first, n, _): (usize, u32, u32)| -> (usize, u32, u32) {
            let mut blk = 0u32;
            for sg in &mut segs[first..first + n as usize] {
                sg.blk0 = blk;
                blk += sg.n.div_ceil(gr);
            }
            (first, n, blk)
        };
        for i in 0..self.plans.len() {
            let mut pl = self.plans[i];
            pl.gemv_attn = regroup(&mut self.segs_host, pl.gemv_attn);
            pl.gemv_router = regroup(&mut self.segs_host, pl.gemv_router);
            self.plans[i] = pl;
        }
        fe_cuda::memcpy_htod(self.segs.ptr(), bytes(&self.segs_host))?;
        self.gemv_gr = gr;
        Ok(())
    }

    /// `Engine::rollback(lane, keep)` in one launch (k-inkm inksd_rollback: the same copies), on the engine stream.
    pub fn rollback(&mut self, eng: &Engine, lane: usize, keep: usize) -> Result<()> {
        ensure!((1..=crate::engine::SPEC_ROWS).contains(&keep), "rollback keeping {keep} rows");
        let mut tab: Vec<u64> = Vec::new();
        let mut cmax = 0u32;
        for st in &eng.lanes[lane] {
            for b in [&st.st_k, &st.st_v, &st.st_a, &st.st_m] {
                let c = b.len() / (3 + crate::engine::SPEC_ROWS);
                tab.push(b.ptr().0);
                tab.push(c as u64);
                cmax = cmax.max(c as u32);
            }
        }
        let nb = (tab.len() / 2) as u32;
        let fresh = match self.rb_tabs.get(&lane) {
            Some((h, _, _)) => *h != tab,
            None => true,
        };
        if fresh {
            let dev = B::<u64>::from_slice(&tab)?;
            self.rb_tabs.insert(lane, (tab, dev, cmax));
        }
        let (_, dev, cmax) = &self.rb_tabs[&lane];
        unsafe { pdl::launch(&eng.s, &self.f_rollback, (cmax.div_ceil(256), nb), 256, 0, (dev.ptr(), keep as u32))? };
        Ok(())
    }

    /// Serving's greedy picks of the first `rows` rows of the last forward (logits gathered in `lgall`), bit for bit
    /// `Model::pick_greedy(r)` for each: one launch over the rows with the same host-computed softcap table `tab` (65,536
    /// f32, uploaded once; no device tanh), lowest index of the largest table value, then one small copy.
    pub fn argmax_rows(&mut self, m: &crate::model::Model, rows: usize, tab: &[f32]) -> Result<Vec<u32>> {
        let t = &m.ld.c.text;
        let (nv, world) = (m.head.n as usize, m.ld.world);
        ensure!((1..=ROWS_MAX).contains(&rows) && rows <= m.rows, "{rows} rows of {}", m.rows);
        ensure!(tab.len() == 65536, "softcap table of {} entries", tab.len());
        let key = (tab.as_ptr() as usize, tab[0x3f80].to_bits());
        if self.am_tab.as_ref().is_none_or(|(k, _)| *k != key) {
            self.am_tab = Some((key, B::<f32>::from_slice(tab)?));
        }
        let s = &m.eng.s;
        let tb = self.am_tab.as_ref().unwrap().1.ptr();
        unsafe {
            pdl::launch(s, &self.f_argmax, (rows as u32, 1), 1024, 0,
                (m.lgall.ptr(), tb, nv as u32, m.rows as u32, world as u32, t.vocab_used as u32, self.am_out.ptr()))?;
        }
        s.sync()?;
        let mut o = vec![0u32; rows];
        fe_cuda::memcpy_dtoh(&mut o, self.am_out.ptr())?;
        Ok(o)
    }

    /// Switch the precomputed block-state sums (descriptors rewritten; capture graphs after this).
    pub fn set_barpre(&mut self, on: bool) -> Result<()> {
        ensure!(self.graphs.is_empty(), "set_barpre before any graph");
        for (i, b) in self.bars_host.iter_mut().enumerate() {
            match (on, self.bar_pre[i]) {
                (true, Some((p, n))) => {
                    b.pre_ws = p;
                    b.npre = n;
                }
                _ => {
                    b.pre_ws = 0;
                    b.npre = 0;
                }
            }
        }
        fe_cuda::memcpy_htod(self.bars.ptr(), bytes(&self.bars_host))?;
        self.barpre = on;
        Ok(())
    }

    /// Switch inksd_bar's prefetch (rewrites the descriptors; captured graphs read them at run time).
    pub fn set_prefetch(&mut self, on: bool) -> Result<()> {
        for b in self.bars_host.iter_mut() {
            b.pf = on as u32;
        }
        fe_cuda::memcpy_htod(self.bars.ptr(), bytes(&self.bars_host))?;
        self.prefetch = on;
        Ok(())
    }

    /// inksd_bar phase timers on (row 0): `bar_times` reads the ns summed per phase (prologue, block sums, softmax,
    /// mix, norms) since this call.
    pub fn enable_bar_timing(&mut self) -> Result<()> {
        let b = B::<u64>::zeroed(8)?;
        for d in self.bars_host.iter_mut() {
            d.dbg = b.ptr().0;
        }
        fe_cuda::memcpy_htod(self.bars.ptr(), bytes(&self.bars_host))?;
        self.bar_dbg = Some(b);
        Ok(())
    }

    pub fn bar_times(&self) -> Result<Vec<u64>> {
        match &self.bar_dbg {
            Some(b) => Ok(b.to_vec()?),
            None => Ok(Vec::new()),
        }
    }

    /// The lane table from the engine's current lanes (uploaded when it changed: new lanes, swapped states).
    fn sync_lanes(&mut self, eng: &Engine) -> Result<()> {
        ensure!(eng.lanes.len() <= LANES_MAX, "{} lanes (the decode table holds {LANES_MAX})", eng.lanes.len());
        let mut v = Vec::with_capacity(eng.lanes.len() * self.nlay);
        for lane in &eng.lanes {
            for st in &lane[..self.nlay] {
                v.push(LaneLayer {
                    k: st.k.ptr().0,
                    v: st.v.ptr().0,
                    st_k: st.st_k.ptr().0,
                    st_v: st.st_v.ptr().0,
                    st_a: st.st_a.ptr().0,
                    st_m: st.st_m.ptr().0,
                    ring: st.ring as u32,
                    kv6: st.kv6 as u32,
                });
            }
        }
        if v != self.lt_host {
            fe_cuda::memcpy_htod(self.lt.ptr(), bytes(&v))?;
            self.lt_host = v;
        }
        Ok(())
    }

    fn bar(&self, s: &Stream, i: usize, rows: u32) -> Result<()> {
        let dp = self.bars.ptr().add::<BarDesc>(i);
        if self.bar_mb {
            unsafe { pdl::launch(s, &self.f_bar_mb, (8, rows), 32, 0, (dp, self.mb_scratch.ptr(), self.mb_bars.ptr()))? };
            return Ok(());
        }
        unsafe { pdl::launch(s, &self.f_bar, (rows, 1), 256, 0, (dp,))? };
        Ok(())
    }

    fn gemv(&self, s: &Stream, (first, n, blocks): (usize, u32, u32), k: usize, rows: u32, pick: Option<usize>) -> Result<()> {
        let dp = self.segs.ptr().add::<GemvSeg>(first);
        let pk = pick.map(|i| self.picks.ptr().add::<PickDesc>(i)).unwrap_or(DevPtr(0));
        let smem = 3 * (self.gemv_gr + rows) * 520 * 2;
        unsafe { pdl::launch(s, &self.f_gemv, (blocks, 1), 256, smem, (dp, n, k as u32, rows, pk, self.gemv_gr, self.gemv_unroll as u32))? };
        Ok(())
    }

    fn mark(&mut self, s: &Stream, name: &'static str) -> Result<()> {
        if self.stages.is_some() {
            let e = fe_cuda::Event::new()?;
            s.record(&e)?;
            self.ev.push((name, e));
        }
        Ok(())
    }

    /// Fold the recorded events of the last step into `stages` (synchronises).
    pub fn fold(&mut self) -> Result<()> {
        let Some(st) = self.stages.as_mut() else { return Ok(()) };
        if let Some(last) = self.ev.last() {
            last.1.sync()?;
        }
        for w in self.ev.windows(2) {
            let ms = w[1].1.elapsed_since(&w[0].1)? as f64;
            match st.iter_mut().find(|x| x.0 == w[1].0) {
                Some(x) => x.1 += ms,
                None => st.push((w[1].0, ms)),
            }
        }
        self.ev.clear();
        Ok(())
    }

    fn read_back(&mut self, s: &Stream, b: DevPtr, n: usize) -> Result<()> {
        if let Some(v) = self.dump.as_mut() {
            s.sync()?;
            let mut h = vec![0u16; n];
            fe_cuda::memcpy_dtoh(&mut h, b)?;
            v.push(h);
        }
        Ok(())
    }

    /// The step's launches for `n` rows (no host work but the dump).
    #[allow(clippy::too_many_arguments)]
    fn body(&mut self, eng: &Engine, layers: &[LayerW], moe: &Moe, fab: Option<&fe_fabric::Fabric>, embed_norm: DevPtr,
        head: Option<(&Linear, DevPtr)>, n: usize) -> Result<()> {
        let t = &eng.c.text;
        let d = t.hidden;
        let s = &eng.s;
        let nr = n as u32;
        let reduce = |p: DevPtr| -> Result<()> {
            if let Some(f) = fab {
                f.all_reduce_sum(s, p, p, n * d, fe_fabric::DataType::F32)?;
            }
            Ok(())
        };
        self.mark(s, "start")?;
        unsafe {
            pdl::launch(s, &self.f_rms, (nr, 1), 256, 0, (self.hb[0].ptr(), self.x.ptr(), 0u32, d as u32, embed_norm, d as u32, 1e-6f32, d as u32))?
        };
        self.mark(s, "embed norm")?;
        let (hl, kl) = (t.q_heads / eng.world, t.kv_heads / eng.world);
        let mut pre_pending = false;
        for (l, lw) in layers.iter().enumerate() {
            let pl = self.plans[l];
            if pre_pending {
                s.wait(&self.ev_pre)?;
                pre_pending = false;
            }
            if l == 0 {
                if let Some(sl) = self.taps.as_ref().and_then(|x| x.2[0]) {
                    self.tap(s, sl, self.hb[0].ptr(), n, d)?;
                }
            }
            self.bar(s, pl.bar_in, nr)?;
            // the layer's input rows (written by this launch) for a tapped layer
            if l > 0 {
                if let Some(sl) = self.taps.as_ref().and_then(|x| x.2[l]) {
                    self.tap(s, sl, self.hb[l % 2].ptr(), n, d)?;
                }
            }
            self.mark(s, if lw.global { "MLP tail + attn BAR + norms [global]" } else { "MLP tail + attn BAR + norms [sliding]" })?;
            if l > 0 {
                let hp = self.hb[l % 2].ptr();
                self.read_back(s, hp, n * d)?;
            }
            let fork = self.fork && self.stages.is_none();
            if fork {
                // the small GEMVs read only the norm outputs: on s2 beside the projections, joined before inksd_qkv
                s.record(&self.ev_fork)?;
                self.s2.wait(&self.ev_fork)?;
                self.gemv(&self.s2, pl.gemv_attn, d, nr, None)?;
                self.s2.record(&self.ev_join)?;
            }
            let ws = &self.ws;
            match &lw.attn {
                AttnLin::Fused(f) => lin_family(f, &eng.xk, s, self.xq.ptr(), Dtype::Bf16, self.qkv.ptr(), Dtype::Bf16, n, ws, false)?,
                AttnLin::Split { qg, k, v } => {
                    lin_family(qg, &eng.xk, s, self.xq.ptr(), Dtype::Bf16, self.qkv.ptr(), Dtype::Bf16, n, ws, false)?;
                    lin_family(k, &eng.xk, s, self.xk.ptr(), Dtype::Bf16, self.klb.ptr(), Dtype::Bf16, n, ws, false)?;
                    lin_family(v, &eng.xk, s, self.xv.ptr(), Dtype::Bf16, self.vlb.ptr(), Dtype::Bf16, n, ws, false)?;
                }
            }
            self.mark(s, if lw.global { "q/g/k/v EXL3 [global]" } else { "q/g/k/v EXL3 [sliding]" })?;
            if fork {
                s.wait(&self.ev_join)?;
            } else {
                self.gemv(s, pl.gemv_attn, d, nr, None)?;
            }
            self.mark(s, if lw.global { "wr/sink/dyn-tap GEMV [global]" } else { "wr/sink/dyn-tap GEMV [sliding]" })?;
            unsafe {
                pdl::launch(s, &self.f_qkv, ((2 * hl + 2 * kl).div_ceil(8) as u32, nr), 256, 0, (self.qkvs.ptr().add::<QkvDesc>(pl.qkv),))?;
            }
            self.mark(s, if lw.global { "clips, K/V convs + norms, store [global]" } else { "clips, K/V convs + norms, store [sliding]" })?;
            if let Some(tc) = self.tc.as_ref().filter(|_| eng.tc_decode_layer(lw.global)) {
                // the tc split form (k-inkm attn_tcs), one call a lane segment (a decode row, or the rows of a verify
                // segment at consecutive positions: K / V read once for all of them); the lanes' caches are baked in
                let (qw, kw) = (hl * 128, kl * 128);
                let (gp, ldqg) = match &lw.attn {
                    AttnLin::Fused(_) => (self.qkv.ptr().add::<u16>(qw), 2 * qw + 2 * kw),
                    AttnLin::Split { .. } => (self.qkv.ptr().add::<u16>(qw), 2 * qw),
                };
                let window = if lw.global { 0 } else { t.window };
                let mut r0 = 0usize;
                while r0 < n {
                    let lane = self.last_lanes[r0];
                    let mut m = 1;
                    while r0 + m < n && self.last_lanes[r0 + m] == lane {
                        m += 1;
                    }
                    let st = &eng.lanes[lane][l];
                    let ngx = crate::kern::Kern::tcs_groups(eng.ctx, window, tc.gkeys, m);
                    // WP10's rule: a global-layer segment of 1-2 rows takes the packed form (the same bits)
                    if lw.global && m <= 2 && self.tc_packed {
                        eng.k.attn_tcp(s, self.o2.ptr().add::<u16>(r0 * qw), gp.add::<u16>(r0 * ldqg), ldqg, tc.sc.ptr(), tc.st.ptr(), tc.part.ptr(),
                            self._bufs[1].ptr().add::<u16>(r0 * qw), st.k.ptr(), st.v.ptr(), self._bufs[3].ptr().add::<u16>(r0 * hl * 16),
                            tc.projt[l].ptr(), self._bufs[4].ptr().add::<u16>(r0 * hl), self.rowpos.ptr().add::<u32>(r0), m, hl, kl, t.rel_extent,
                            window, st.ring, tc.gkeys, ngx, st.kv6)?;
                        r0 += m;
                        continue;
                    }
                    eng.k.attn_tcs(s, self.o2.ptr().add::<u16>(r0 * qw), gp.add::<u16>(r0 * ldqg), ldqg, tc.cnt.ptr(), tc.st.ptr(), tc.part.ptr(),
                        self._bufs[1].ptr().add::<u16>(r0 * qw), st.k.ptr(), st.v.ptr(), self._bufs[3].ptr().add::<u16>(r0 * hl * 16),
                        tc.projt[l].ptr(), self._bufs[4].ptr().add::<u16>(r0 * hl), self.rowpos.ptr().add::<u32>(r0), m, hl, kl, t.rel_extent,
                        window, st.ring, tc.gkeys, ngx, st.kv6)?;
                    r0 += m;
                }
            } else if self.attn1 && !lw.global {
                unsafe {
                    let ad = self.attns.ptr().add::<AttnDesc>(pl.attn);
                    pdl::launch(s, &self.f_attn_sl, (hl as u32, nr), 512, 0, (ad,))?;
                }
            } else {
                unsafe {
                    let ad = self.attns.ptr().add::<AttnDesc>(pl.attn);
                    pdl::launch(s, &self.f_scores, (self.score_blocks, nr), 256, 0, (ad,))?;
                }
                self.mark(s, if lw.global { "attention scores [global]" } else { "attention scores [sliding]" })?;
                unsafe {
                    let ad = self.attns.ptr().add::<AttnDesc>(pl.attn);
                    pdl::launch(s, &self.f_attn, (hl as u32, nr), 512, 0, (ad,))?;
                }
            }
            self.mark(s, if lw.global { "attention + gate [global]" } else { "attention + gate [sliding]" })?;
            let ws = &self.ws;
            let use_ps = self.presend;
            let ps = |bytes: usize| if use_ps { fab.and_then(|f| f.presend(bytes)) } else { None };
            match ps(n * d * 4) {
                Some(pp) if lw.wo.presend_ok(nr) => {
                    lw.wo.forward_presend(&eng.xk, s, self.o2.ptr(), Dtype::Bf16, nr, ws, &pp)?;
                    self.mark(s, if lw.global { "wo EXL3 [global]" } else { "wo EXL3 [sliding]" })?;
                    fab.unwrap().presend_sum_f32(s, self.af.ptr(), None, n * d)?;
                }
                _ => {
                    lin_family(&lw.wo, &eng.xk, s, self.o2.ptr(), Dtype::Bf16, self.af.ptr(), Dtype::F32, n, ws, false)?;
                    self.mark(s, if lw.global { "wo EXL3 [global]" } else { "wo EXL3 [sliding]" })?;
                    reduce(self.af.ptr())?;
                }
            }
            self.mark(s, if lw.global { "all-reduce 1 [global]" } else { "all-reduce 1 [sliding]" })?;
            self.bar(s, pl.bar_mlp, nr)?;
            if let (true, Some((first, cnt))) = (self.barpre, self.pre_groups[l]) {
                // the next block's block-state sums on the second stream (joined before layer l + 1's residual-in)
                let side = self.fork && self.stages.is_none();
                let ss: &Stream = if side { &self.s2 } else { s };
                if side {
                    s.record(&self.ev_fork)?;
                    self.s2.wait(&self.ev_fork)?;
                }
                for k in 0..cnt {
                    unsafe { pdl::launch(ss, &self.f_barpre, (nr, 1), 256, 0, (self.pre_descs.ptr().add::<BarPreDesc>(first + k),))? };
                }
                if side {
                    self.s2.record(&self.ev_pre)?;
                    pre_pending = true;
                }
            }
            self.mark(s, if lw.global { "attn tail + MLP BAR + norm [global]" } else { "attn tail + MLP BAR + norm [sliding]" })?;
            if self.route_pick {
                self.gemv(s, pl.gemv_router, d, nr, None)?;
                self.mark(s, if lw.global { "router GEMV [global]" } else { "router GEMV [sliding]" })?;
            } else if self.fuse_pick {
                self.gemv(s, pl.gemv_router, d, nr, Some(pl.pick))?;
                self.mark(s, if lw.global { "router GEMV + pick [global]" } else { "router GEMV + pick [sliding]" })?;
            } else {
                self.gemv(s, pl.gemv_router, d, nr, None)?;
                self.mark(s, if lw.global { "router GEMV [global]" } else { "router GEMV [sliding]" })?;
                unsafe {
                    pdl::launch(s, &self.f_pick, (nr, 1), 32, 0,
                        (self.ids.ptr(), self.wts.ptr(), self.logits.ptr(), lw.rbias.ptr(), t.experts as u32, t.topk as u32, t.route_scale as f32))?
                };
                self.mark(s, if lw.global { "router pick [global]" } else { "router pick [sliding]" })?;
            }
            let rp = self.route_pick;
            let lg = self.logits.ptr();
            match ps(n * d * 4) {
                Some(pp) if rp => {
                    moe.forward_from_logits(s, l, self.xm.ptr(), d, lg, lw.rbias.ptr(), t.route_scale as f32, self.ids.ptr(), self.wts.ptr(),
                        DevPtr(0), n, Some(&pp))?;
                    self.mark(s, if lw.global { "MoE (fe-moe) [global]" } else { "MoE (fe-moe) [sliding]" })?;
                    fab.unwrap().presend_sum_f32(s, self.moe.ptr(), None, n * d)?;
                }
                None if rp => {
                    moe.forward_from_logits(s, l, self.xm.ptr(), d, lg, lw.rbias.ptr(), t.route_scale as f32, self.ids.ptr(), self.wts.ptr(),
                        self.moe.ptr(), n, None)?;
                    self.mark(s, if lw.global { "MoE (fe-moe) [global]" } else { "MoE (fe-moe) [sliding]" })?;
                    reduce(self.moe.ptr())?;
                }
                Some(pp) => {
                    moe.forward_presend(s, l, self.xm.ptr(), d, self.ids.ptr(), self.wts.ptr(), n, &pp)?;
                    self.mark(s, if lw.global { "MoE (fe-moe) [global]" } else { "MoE (fe-moe) [sliding]" })?;
                    fab.unwrap().presend_sum_f32(s, self.moe.ptr(), None, n * d)?;
                }
                None => {
                    moe.forward_family(s, l, self.xm.ptr(), d, self.ids.ptr(), self.wts.ptr(), self.moe.ptr(), n, false)?;
                    self.mark(s, if lw.global { "MoE (fe-moe) [global]" } else { "MoE (fe-moe) [sliding]" })?;
                    reduce(self.moe.ptr())?;
                }
            }
            self.mark(s, if lw.global { "all-reduce 2 [global]" } else { "all-reduce 2 [sliding]" })?;
        }
        self.bar(s, self.bar_fin, nr)?;
        if let Some((_, nt, _)) = &self.taps {
            let nt = *nt;
            self.tap(s, nt - 1, self.hn.ptr(), n, d)?;
        }
        self.mark(s, "final tail + BAR + norm")?;
        let nl = layers.len();
        let hp = self.hb[nl % 2].ptr();
        self.read_back(s, hp, n * d)?;
        if let Some((h, lgall)) = head {
            lin_family(h, &eng.xk, s, self.hn.ptr(), Dtype::Bf16, self.lg.ptr(), Dtype::Bf16, n, &self.ws, false)?;
            self.mark(s, "head EXL3")?;
            let nv = h.n as usize;
            match fab {
                Some(f) => f.all_gather(s, self.lg.ptr(), lgall, n * nv, fe_fabric::DataType::Bf16)?,
                None => s.memcpy_dtod(lgall, self.lg.ptr(), n * nv * 2)?,
            }
            self.mark(s, "logits gather")?;
        }
        Ok(())
    }

    /// One decode row per entry of `rows` ((lane, position)), embedding rows `emb` (bf16 [rows][hidden]): those lanes'
    /// caches and convolution states advance; with `head`, the gathered logits ([rank][rows][head rows]) land in its
    /// buffer. `graph`: capture the step for this row count on first use and replay it (not with dump / stages).
    /// Enqueued on the engine's stream (not synchronised).
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, eng: &Engine, layers: &[LayerW], moe: &Moe, fab: Option<&fe_fabric::Fabric>, embed_norm: DevPtr,
        head: Option<(&Linear, DevPtr)>, rows: &[(usize, usize)], emb: &[u16], graph: bool) -> Result<()> {
        let r: Vec<(usize, usize, usize, bool)> = rows.iter().map(|&(lane, pos)| (lane, pos, 0, false)).collect();
        self.step_rows(eng, layers, moe, fab, embed_norm, head, &r, emb, graph)
    }

    /// `step` with rows (lane, position, t, spec): a lane's rows form one segment, consecutive in the step with t =
    /// 0, 1, .. at consecutive positions; a segment of more than one row must be speculative (verify: every row's
    /// convolution inputs staged at state row 3 + t, state rows 0..2 kept, as the engine's spec form; Engine::rollback
    /// commits the accepted prefix), at most 8 rows.
    #[allow(clippy::too_many_arguments)]
    pub fn step_rows(&mut self, eng: &Engine, layers: &[LayerW], moe: &Moe, fab: Option<&fe_fabric::Fabric>, embed_norm: DevPtr,
        head: Option<(&Linear, DevPtr)>, rows: &[(usize, usize, usize, bool)], emb: &[u16], graph: bool) -> Result<()> {
        let n = rows.len();
        let d = eng.c.text.hidden;
        ensure!((1..=self.nmax).contains(&n) && emb.len() == n * d, "{n} decode rows (plan for {})", self.nmax);
        for (i, &(lane, pos, t, spec)) in rows.iter().enumerate() {
            ensure!(lane < eng.lanes.len() && pos < eng.ctx && t < 8, "row {i}: lane {lane} position {pos} t {t}");
            if t == 0 {
                ensure!(!rows[..i].iter().any(|x| x.0 == lane), "lane {lane} in two segments of one step");
            } else {
                let p = rows[i - 1];
                ensure!(p.0 == lane && p.2 == t - 1 && p.1 + 1 == pos && p.3 == spec, "row {i}: segment rows out of order");
            }
            let seg_rows = rows.iter().filter(|x| x.0 == lane).count();
            ensure!(seg_rows == 1 || spec, "lane {lane}: a {seg_rows}-row segment must be speculative");
        }
        self.sync_lanes(eng)?;
        self.last_lanes = rows.iter().map(|x| x.0).collect();
        let s = &eng.s;
        let pos: Vec<u32> = rows.iter().map(|x| x.1 as u32).collect();
        let lanes: Vec<u32> = rows.iter().map(|x| x.0 as u32).collect();
        let ts: Vec<u32> = rows.iter().map(|x| x.2 as u32 | ((x.3 as u32) << 16)).collect();
        unsafe {
            s.memcpy_htod(self.x.ptr(), emb)?;
            s.memcpy_htod(self.rowpos.ptr(), &pos)?;
            s.memcpy_htod(self.rowlane.ptr(), &lanes)?;
            s.memcpy_htod(self.rowt.ptr(), &ts)?;
        }
        if graph && self.dump.is_none() && self.stages.is_none() {
            let key = (n, self.taps.is_some(), if self.tc.is_some() { lanes.iter().map(|&x| x as usize).collect() } else { Vec::new() });
            if !self.graphs.contains_key(&key) {
                s.sync()?;
                s.begin_capture()?;
                let r = self.body(eng, layers, moe, fab, embed_norm, head, n);
                if r.is_err() {
                    let _ = s.end_capture();
                    return r;
                }
                let g = s.end_capture()?;
                self.graphs.insert(key.clone(), g);
            }
            self.graphs[&key].launch(s)?;
            Ok(())
        } else {
            self.body(eng, layers, moe, fab, embed_norm, head, n)
        }
    }
}

/// `Model` decode: one row a lane, `rows` = (lane, token), each at its lane's next position; the gathered logits land
/// in `m.lgall` in row order as after `Model::forward_segs` of the same decode segments.
pub fn forward_lanes(m: &mut crate::model::Model, dec: &mut Dec, rows: &[(usize, u32)], graph: bool) -> Result<()> {
    let ids: Vec<u32> = rows.iter().map(|x| x.1).collect();
    let emb = crate::weights::embed_rows(m.ld, &ids)?;
    let rp: Vec<(usize, usize)> = rows.iter().map(|&(lane, _)| (lane, m.lane_pos[lane])).collect();
    dec.set_taps(m.taps.as_ref().map(|t| (t.buf.ptr(), &m.ld.c.mtp.taps[..])))?;
    let head = Some((&m.head, m.lgall.ptr()));
    dec.step(&m.eng, &m.layers, &m.moe, m.fab.as_ref(), m.g.embed_norm.ptr(), head, &rp, &emb, graph)?;
    m.eng.s.sync()?;
    if let Some(f) = m.fab.as_ref() {
        f.check()?;
    }
    for &(lane, _) in rows {
        m.lane_pos[lane] += 1;
    }
    m.rows = rows.len();
    Ok(())
}

/// `Model::forward_spec` through the decode path: the rows `ids` of `lane` (verify, 1 + d <= 8 rows) at its next positions,
/// speculative (convolution inputs staged; `Model::rollback` commits the accepted prefix); the same bits as the
/// reference verify pass.
pub fn forward_spec_dec(m: &mut crate::model::Model, dec: &mut Dec, lane: usize, ids: &[u32], graph: bool) -> Result<()> {
    let emb = crate::weights::embed_rows(m.ld, ids)?;
    let p0 = m.lane_pos[lane];
    let rows: Vec<(usize, usize, usize, bool)> = (0..ids.len()).map(|t| (lane, p0 + t, t, true)).collect();
    dec.set_taps(m.taps.as_ref().map(|t| (t.buf.ptr(), &m.ld.c.mtp.taps[..])))?;
    let head = Some((&m.head, m.lgall.ptr()));
    dec.step_rows(&m.eng, &m.layers, &m.moe, m.fab.as_ref(), m.g.embed_norm.ptr(), head, &rows, &emb, graph)?;
    m.eng.s.sync()?;
    if let Some(f) = m.fab.as_ref() {
        f.check()?;
    }
    m.lane_pos[lane] += ids.len();
    m.rows = ids.len();
    Ok(())
}

/// `forward_lanes` for one lane.
pub fn forward_model(m: &mut crate::model::Model, dec: &mut Dec, lane: usize, id: u32, graph: bool) -> Result<()> {
    forward_lanes(m, dec, &[(lane, id)], graph)
}

/// The decode plan for a whole `Model`, up to `nmax` lanes a step.
pub fn for_model(m: &crate::model::Model, nmax: usize) -> Result<Dec> {
    let mut lin: Vec<&Linear> = m.layers.iter().flat_map(|lw| lw.linears()).collect();
    lin.push(&m.head);
    Dec::new(&m.eng, nmax, &m.layers, Tail::Head { out_q: m.g.out_q.ptr(), norm: m.g.norm.ptr() }, &lin, m.head.n as usize)
}
