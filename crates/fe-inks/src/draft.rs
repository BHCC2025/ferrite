//! The model's own draft head (mtp.safetensors, bf16) on one rank of `world`: `mtp_config.num_hidden_layers` dense decoder layers
//! over an 8-position block (the anchor + 7 mask positions) that attend to the draft K / V cache built from the target's taps,
//! then the Markov head that drafts 7 tokens one after the other (Mini's head, crates/fe-ink draft.rs, sized by the config:
//! Inkling-2-Small has 5 layers of 48 q / 8 kv heads and an 18,432-wide MLP, 8 taps, sliding window 1024 on layers 0, 1, 3, 4).
//! Rounding points follow the reference (SGLang `inkling2_mtp`).
//!
//! Two ranks: each holds its q heads (24), kv heads (4) and MLP columns (9,216); the o_proj and down partials are summed over
//! the fabric (f32) and rounded once to bf16 as the reference rounds the full projection, so both ranks carry the same residual
//! stream. The draft K / V cache of a rank holds its 4 kv heads. Base logits come from the target's head (the rank's vocabulary
//! rows); the Markov fold rows of the rank's vocabulary give each step a per-rank winner, and one 8-byte all-gather a step picks
//! the token on both ranks (largest value, lowest index), so the ranks draft identical tokens.
use crate::kern::Kern;
use crate::weights::{embed_rows, Buf, Loader};
use anyhow::{ensure, Context, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};
use fe_exl3::linear::{Dtype, Workspace};

pub static K_DRAFT_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_draft.cubin"));

/// What the draft head uses of the target on this rank (`Model::target`, or built by a check tool without the layers).
pub struct Target<'a> {
    pub ld: &'a Loader<'a>,
    pub s: &'a Stream,
    pub k: &'a Kern,
    pub xk: &'a fe_exl3::gpu::Kernels,
    /// the target head (this rank's vocabulary rows): base logits, and the Markov fold when no fold file is given
    pub head: &'a fe_exl3::linear::Linear,
    pub embed_norm: DevPtr,
    pub fab: Option<&'a fe_fabric::Fabric>,
}

/// Split-K attention of the full draft layer: context keys a split (at least), splits at most, and the context length from
/// which it runs (INKS_DRAFT_SPLIT_MIN). OFF by default: drs_attn_split faulted (CUDA error 700) in the 2026-12-01 TP2 check
/// with the split forced; the single-pass kernel below is used at every length until that is fixed.
const SPLIT_CHUNK: usize = 1024;
const MAX_SPLITS: usize = 128;
fn split_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKS_DRAFT_SPLIT_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX))
}

/// Rows of tap context projected at a time.
const CCH: usize = 256;

struct Fns {
    _m: Module,
    mix: Function,
    hnr: Function,
    attn: Function,
    add32: Function,
    silu: Function,
    rin: Function,
    gemv: Function,
    gates: Function,
    bias: Function,
    win: Function,
    pick: Function,
    asplit: Function,
    acomb: Function,
    fp8q: Function,
    from_bf: Function,
}

impl Fns {
    fn load() -> Result<Fns> {
        let m = Module::load(K_DRAFT_CUBIN)?;
        let f = |n: &str| m.function(n);
        Ok(Fns {
            mix: f("drs_mix")?,
            hnr: f("dr_hnr")?,
            attn: f("drs_attn")?,
            add32: f("drs_add_f32")?,
            silu: f("dr_silu_mul")?,
            rin: f("drs_rnn_in")?,
            gemv: f("dr_gemv_bias")?,
            gates: f("dr_rnn_gates")?,
            bias: f("dr_bias_step")?,
            win: f("drs_win")?,
            pick: f("drs_pick")?,
            asplit: f("drs_attn_split")?,
            acomb: f("drs_attn_comb")?,
            fp8q: f("drs_fp8_quant_rows")?,
            from_bf: f("drs_from_bf16")?,
            _m: m,
        })
    }
}

/// A dense draft weight [n][k] on this rank: bf16 (the default, as Mini's draft on cards of 20 GB and more), or with
/// INKS_DRAFT_FP8=1 FP8 E4M3 with one f32 scale a row (Mini's 16 GB-layout format: half the bytes a draft streams; opt-in only,
/// lower-precision weights are the user's call).
struct W {
    n: usize,
    k: usize,
    bf: Option<Buf>,
    f8: Option<(DeviceBuffer<u8>, DeviceBuffer<f32>)>,
}

/// INKS_DRAFT_SW2=1: the bf16 draft matmuls through Kern::gemm_small2 (same bits as gemm_small, faster streaming; off by
/// default until timed).
fn draft_sw2() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKS_DRAFT_SW2").is_ok_and(|v| v == "1"))
}

fn draft_fp8() -> bool {
    std::env::var("INKS_DRAFT_FP8").is_ok_and(|v| v == "1")
}

/// One dense draft layer on this rank: weights [n][k] (this rank's rows / columns), norms, and its draft K / V cache.
struct DLayer {
    in_norm: Buf,
    post_norm: Buf,
    dnorm: Buf,
    qn: Buf,
    kn: Buf,
    kcn: Buf,
    q: W,
    k: W,
    v: W,
    o: W,
    kctx: W,
    vctx: W,
    gate: W,
    up: W,
    down: W,
    kc: DeviceBuffer<u16>,
    vc: DeviceBuffer<u16>,
    /// sliding window (0: full attention)
    window: u32,
    /// rows of the K / V ring (sliding layers) or 0: position-indexed
    ring: usize,
}

pub struct Draft {
    f: Fns,
    pub d: usize,
    pub nl: usize,
    pub nt: usize,
    /// this rank's q heads, kv heads and MLP width
    pub nq: usize,
    pub nkv: usize,
    pub inter: usize,
    pub rank_r: usize,
    pub block: usize,
    layers: Vec<DLayer>,
    /// f32 [nl + 1][nt]: bf16(softmax(fuse_weight row))
    alpha: DeviceBuffer<f32>,
    mask_embed: Buf,
    norm_w: Buf,
    mnorm: Buf,
    w1: Buf,
    rnn_w: Buf,
    rnn_b: Buf,
    /// fold rows of this rank's vocabulary [vcount][rank_r] and bias [vcount] (bf16)
    fw: Buf,
    fb: Buf,
    pub vstart: usize,
    pub vcount: usize,
    cos: DeviceBuffer<f32>,
    sin: DeviceBuffer<f32>,
    hws: Workspace,
    // scratch
    x0: DeviceBuffer<u16>,
    res: DeviceBuffer<u16>,
    hn: DeviceBuffer<u16>,
    qlin: DeviceBuffer<u16>,
    qh: DeviceBuffer<u16>,
    klin: DeviceBuffer<u16>,
    kb: DeviceBuffer<u16>,
    vb: DeviceBuffer<u16>,
    ao: DeviceBuffer<u16>,
    part: DeviceBuffer<f32>,
    /// split-K attention partials [split][kv head][rows][132]
    apart: DeviceBuffer<f32>,
    /// bf16 projection partial before its f32 widening
    pb: DeviceBuffer<u16>,
    g: DeviceBuffer<u16>,
    u: DeviceBuffer<u16>,
    act: DeviceBuffer<u16>,
    y: DeviceBuffer<u16>,
    base: DeviceBuffer<u16>,
    inp: DeviceBuffer<u16>,
    proj: DeviceBuffer<f32>,
    state: DeviceBuffer<u16>,
    latent: DeviceBuffer<u16>,
    fr: DeviceBuffer<u16>,
    tokbuf: DeviceBuffer<u32>,
    pv: DeviceBuffer<f32>,
    pi: DeviceBuffer<u32>,
    xch: DeviceBuffer<u32>,
    xall: DeviceBuffer<u32>,
    cmix: DeviceBuffer<u16>,
    ctmp: DeviceBuffer<u16>,
    /// positions the draft K / V cache can hold
    pub cap: usize,
    /// context positions in the draft K / V cache (0..ctx_len)
    pub ctx_len: usize,
}

fn gemm_ref() -> bool {
    static REF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REF.get_or_init(|| std::env::var("INKS_DRAFT_GEMM").is_ok_and(|v| v == "ref"))
}

fn bf16_round(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

fn le_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// Rows vstart..vstart+vcount of a fold.safetensors (`fold_weight` bf16 [v][r], `fold_bias` bf16 [v]) as bytes.
fn read_fold(p: &std::path::Path, v: usize, r: usize, vstart: usize, vcount: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    use std::os::unix::fs::FileExt;
    let f = std::fs::File::open(p).with_context(|| format!("open {p:?}"))?;
    let mut n8 = [0u8; 8];
    f.read_exact_at(&mut n8, 0)?;
    let hl = u64::from_le_bytes(n8);
    ensure!(hl < 1 << 20, "{p:?}: header of {hl} bytes");
    let mut hb = vec![0u8; hl as usize];
    f.read_exact_at(&mut hb, 8)?;
    let h: serde_json::Value = serde_json::from_slice(&hb)?;
    let mut out = Vec::new();
    for (name, w) in [("fold_weight", r), ("fold_bias", 1)] {
        let e = &h[name];
        let shape: Vec<usize> = e["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        ensure!(e["dtype"] == "BF16" && shape.iter().product::<usize>() == v * w, "{p:?} {name}: {:?} {shape:?}, expected bf16 {v} x {w}", e["dtype"]);
        let o0 = e["data_offsets"][0].as_u64().context("offsets")?;
        let mut b = vec![0u8; vcount * w * 2];
        f.read_exact_at(&mut b, 8 + hl + o0 + (vstart * w * 2) as u64)?;
        out.push(b);
    }
    let fb = out.pop().unwrap();
    Ok((out.pop().unwrap(), fb))
}

impl Draft {
    /// Load this rank's part of the draft head. `m`: the target (its head gives the base logits and, without `fold`, the Markov
    /// fold); `cap`: positions a sequence; `fold`: a fold.safetensors ([V][rank] `fold_weight`, [V] `fold_bias`, bf16, V = the used
    /// vocabulary) instead of folding the target head at load.
    pub fn load(m: &Target, cap: usize, fold: Option<&std::path::Path>) -> Result<Draft> {
        let ld: &Loader = m.ld;
        let c = &ld.c.mtp;
        let t = &ld.c.text;
        let (w, d) = (ld.world, c.hidden);
        ensure!(c.q_heads % w == 0 && c.kv_heads % w == 0 && c.inter % w == 0, "draft head does not split over {w} ranks");
        let (nq, nkv, inter) = (c.q_heads / w, c.kv_heads / w, c.inter / w);
        let s = &m.s;
        let dev = |n: &str| ld.dev(n).with_context(|| n.to_string());
        let fns = Fns::load()?;
        let fp8 = draft_fp8();
        let wt = |name: &str, n: usize, k: usize| -> Result<W> {
            let b = dev(name)?;
            ensure!(b.len() == n * k * 2, "{name}: {} bytes for [{n}][{k}] bf16", b.len());
            if !fp8 {
                return Ok(W { n, k, bf: Some(b), f8: None });
            }
            let w8 = DeviceBuffer::<u8>::alloc(n * k)?;
            let sc = DeviceBuffer::<f32>::alloc(n)?;
            unsafe { s.launch(&fns.fp8q, n as u32, 256u32, 0, (w8.ptr(), sc.ptr(), b.ptr(), n as u32, k as u32))? };
            s.sync()?;
            Ok(W { n, k, bf: None, f8: Some((w8, sc)) })
        };
        let (qw, kvw) = (nq * 128, nkv * 128);
        let mut layers = Vec::new();
        for i in 0..c.layers {
            let p = format!("layers.{i}.");
            let a = format!("{p}self_attn.");
            let window = if c.local_layers.contains(&i) { c.window } else { 0 };
            let rows = if window > 0 { window } else { cap + c.block_size };
            layers.push(DLayer {
                in_norm: dev(&format!("{p}input_layernorm.weight"))?,
                post_norm: dev(&format!("{p}post_attention_layernorm.weight"))?,
                dnorm: dev(&format!("{p}dflare_norm.weight"))?,
                qn: dev(&format!("{a}q_norm.weight"))?,
                kn: dev(&format!("{a}k_norm.weight"))?,
                kcn: dev(&format!("{a}k_norm_ctx.weight"))?,
                q: wt(&format!("{a}q_proj.weight"), qw, d)?,
                k: wt(&format!("{a}k_proj.weight"), kvw, d)?,
                v: wt(&format!("{a}v_proj.weight"), kvw, d)?,
                o: wt(&format!("{a}o_proj.weight"), d, qw)?,
                kctx: wt(&format!("{a}k_proj_ctx.weight"), kvw, d)?,
                vctx: wt(&format!("{a}v_proj_ctx.weight"), kvw, d)?,
                gate: wt(&format!("{p}mlp.gate_proj.weight"), inter, d)?,
                up: wt(&format!("{p}mlp.up_proj.weight"), inter, d)?,
                down: wt(&format!("{p}mlp.down_proj.weight"), d, inter)?,
                kc: DeviceBuffer::alloc(rows * nkv * 128)?,
                vc: DeviceBuffer::alloc(rows * nkv * 128)?,
                window: window as u32,
                ring: window,
            });
        }
        let nt = c.taps.len();
        // alpha = bf16(softmax_f32(fuse_weight row))
        let fwt: Vec<f32> = le_u16(&ld.bytes("fuse_weight")?).iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        ensure!(fwt.len() == (c.layers + 1) * nt, "fuse_weight: {} values for {} rows of {nt}", fwt.len(), c.layers + 1);
        let mut alpha = vec![0f32; fwt.len()];
        for r in 0..=c.layers {
            let row = &fwt[r * nt..(r + 1) * nt];
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = row.iter().map(|x| (x - mx).exp()).collect();
            let sm: f32 = e.iter().sum();
            for i in 0..nt {
                alpha[r * nt + i] = bf16_round(e[i] / sm);
            }
        }
        // NeoX RoPE tables [pos][64] (f32 angle as the reference: f32(p) * inv)
        let tab = cap + c.block_size;
        let inv: Vec<f32> = (0..64).map(|i| (1.0f64 / c.rope_theta.powf(2.0 * i as f64 / 128.0)) as f32).collect();
        let (mut cv, mut sv) = (vec![0f32; tab * 64], vec![0f32; tab * 64]);
        for p in 0..tab {
            for i in 0..64 {
                let a = (p as f32) * inv[i];
                cv[p * 64 + i] = a.cos();
                sv[p * 64 + i] = a.sin();
            }
        }
        // the rank's vocabulary: the rows of its head slice within the used vocabulary
        let hn = m.head.n as usize;
        let vstart = ld.rank * hn;
        ensure!(vstart < t.vocab_used, "rank {} head rows start past the vocabulary", ld.rank);
        let vcount = hn.min(t.vocab_used - vstart);
        let r = c.markov_rank;
        let (fw, fb) = match fold {
            Some(p) => {
                let (fw, fb) = read_fold(p, t.vocab_used, r, vstart, vcount)?;
                (Buf::from_slice(&fw)?, Buf::from_slice(&fb)?)
            }
            None => Self::fold_head(m, vstart, vcount, r)?,
        };
        let hws = Workspace::new(&[&m.head], c.block_size as u32)?;
        let bs = c.block_size;
        let dr = Draft {
            f: fns,
            d,
            nl: c.layers,
            nt,
            nq,
            nkv,
            inter,
            rank_r: r,
            block: bs,
            layers,
            alpha: DeviceBuffer::from_slice(&alpha)?,
            mask_embed: dev("mask_embed")?,
            norm_w: dev("norm.weight")?,
            mnorm: dev("markov_head.dflare_norm.weight")?,
            w1: dev("markov_head.markov_w1.weight")?,
            rnn_w: dev("markov_head.rnn_proj.weight")?,
            rnn_b: dev("markov_head.rnn_proj.bias")?,
            fw,
            fb,
            vstart,
            vcount,
            cos: DeviceBuffer::from_slice(&cv)?,
            sin: DeviceBuffer::from_slice(&sv)?,
            hws,
            x0: DeviceBuffer::alloc(bs * d)?,
            res: DeviceBuffer::alloc(bs * d)?,
            hn: DeviceBuffer::alloc(bs * d)?,
            qlin: DeviceBuffer::alloc(bs * nq * 128)?,
            qh: DeviceBuffer::alloc(bs * nq * 128)?,
            klin: DeviceBuffer::alloc(bs * nkv * 128)?,
            kb: DeviceBuffer::alloc(bs * nkv * 128)?,
            vb: DeviceBuffer::alloc(bs * nkv * 128)?,
            ao: DeviceBuffer::alloc(bs * nq * 128)?,
            part: DeviceBuffer::alloc(bs * d)?,
            apart: DeviceBuffer::alloc(MAX_SPLITS * nkv * bs * (nq / nkv) * 132)?,
            pb: DeviceBuffer::alloc(bs * d)?,
            g: DeviceBuffer::alloc(bs * inter)?,
            u: DeviceBuffer::alloc(bs * inter)?,
            act: DeviceBuffer::alloc(bs * inter)?,
            y: DeviceBuffer::alloc(bs * d)?,
            base: DeviceBuffer::alloc((bs - 1) * hn)?,
            inp: DeviceBuffer::alloc(2 * r + 2 * d)?,
            proj: DeviceBuffer::alloc(3 * r)?,
            state: DeviceBuffer::alloc(r)?,
            latent: DeviceBuffer::alloc(r)?,
            fr: DeviceBuffer::alloc(d)?,
            tokbuf: DeviceBuffer::alloc(bs)?,
            pv: DeviceBuffer::alloc(vcount.div_ceil(8))?,
            pi: DeviceBuffer::alloc(vcount.div_ceil(8))?,
            xch: DeviceBuffer::alloc(2)?,
            xall: DeviceBuffer::alloc(2 * w)?,
            cmix: DeviceBuffer::alloc(CCH * d)?,
            ctmp: DeviceBuffer::alloc(CCH * nkv * 128)?,
            cap,
            ctx_len: 0,
        };
        // block rows 1.. = mask_embed (constant)
        for row in 1..bs {
            s.memcpy_dtod(dr.x0.ptr().add::<u16>(row * d), dr.mask_embed.ptr(), d * 2)?;
        }
        s.sync()?;
        Ok(dr)
    }

    /// The Markov fold of this rank's vocabulary rows from the target head: F = W_head @ hidden_out [vcount][r], b = W_head @ bias
    /// (the head decoded to bf16 in column slices, f32 sums, bf16).
    fn fold_head(m: &Target, vstart: usize, vcount: usize, r: usize) -> Result<(Buf, Buf)> {
        let ld = m.ld;
        let d = ld.c.text.hidden;
        let s = &m.s;
        let (head, _) = ld.exl3_tensor("model.llm.unembed_q")?;
        // hidden_out [d][r] -> its transpose [r][d] and the bias row [1][d]
        let ho = le_u16(&ld.bytes("markov_head.hidden_out.weight")?);
        ensure!(ho.len() == d * r, "hidden_out {} values", ho.len());
        let mut hot = vec![0u16; r * d];
        for i in 0..d {
            for j in 0..r {
                hot[j * d + i] = ho[i * r + j];
            }
        }
        let hot = DeviceBuffer::from_slice(&hot)?;
        let hb = ld.dev("markov_head.hidden_out.bias")?;
        let fw = Buf::alloc(vcount * r * 2)?;
        let fb = Buf::alloc(vcount * 2)?;
        const CH: usize = 8192;
        let scratch = DeviceBuffer::<f32>::alloc(d * 128)?;
        let wb = DeviceBuffer::<u16>::alloc(CH * d)?;
        let mut v0 = 0;
        while v0 < vcount {
            let n1 = (v0 + CH).min(head.n);
            let part = head.slice_cols(&[(v0, n1)])?;
            let dv = fe_exl3::gpu::DeviceExl3::upload(&part)?;
            m.xk.reconstruct_bf16(s, &dv.view, wb.ptr(), fe_exl3::cpu::Layout::NK, scratch.ptr(), scratch.len() * 4)?;
            let rows = (n1 - v0).min(vcount - v0);
            m.k.gemm(s, fw.ptr().add::<u16>(v0 * r), r, false, wb.ptr(), d, hot.ptr(), rows, r, d)?;
            m.k.gemm(s, fb.ptr().add::<u16>(v0), 1, false, wb.ptr(), d, hb.ptr(), rows, 1, d)?;
            s.sync()?;
            v0 = n1;
        }
        let _ = vstart;
        Ok((fw, fb))
    }

    /// Back to an empty context.
    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    /// Bytes of a snapshot of the draft context (`snapshot`): the K / V rings of the sliding layers (this rank's kv heads). The
    /// full-attention layers' caches are position-indexed and only appended to, so a resume at an earlier position reuses them
    /// in place (like the target's global K / V).
    pub fn snap_bytes(&self) -> usize {
        self.layers.iter().filter(|l| l.ring > 0).map(|l| 2 * l.kc.len() * 2).sum()
    }

    /// Copy the rings into `dst` (device memory of `snap_bytes`, stream-ordered on `s`); returns ctx_len (the mark). A
    /// resume at the mark also needs the taps of position mark - 1 (f_rnn of the next draft): keep that row with it.
    pub fn snapshot(&self, s: &Stream, dst: DevPtr) -> Result<usize> {
        let mut off = 0;
        for l in self.layers.iter().filter(|l| l.ring > 0) {
            for b in [&l.kc, &l.vc] {
                s.memcpy_dtod(dst.byte_add(off), b.ptr(), b.len() * 2)?;
                off += b.len() * 2;
            }
        }
        Ok(self.ctx_len)
    }

    /// Put back a snapshot taken at `mark` context positions; the draft continues from there (`extend` at `mark`). The full
    /// layers' caches must still hold positions 0..mark (no other sequence written over them since).
    pub fn restore(&mut self, s: &Stream, src: DevPtr, mark: usize) -> Result<()> {
        ensure!(mark <= self.cap, "draft restore at {mark}, cap {}", self.cap);
        let mut off = 0;
        for l in self.layers.iter().filter(|l| l.ring > 0) {
            for b in [&l.kc, &l.vc] {
                s.memcpy_dtod(b.ptr(), src.byte_add(off), b.len() * 2)?;
                off += b.len() * 2;
            }
        }
        self.ctx_len = mark;
        Ok(())
    }

    /// A bf16-output draft matmul c[rows][w.n] = a . w^T: Mini's small-M tensor-core kernels in 16-row pieces (FP8:
    /// ink_gemm_s8w; bf16: ink_gemm_sw, or with INKS_DRAFT_GEMM=ref the reference-grade inks_gemm).
    fn lin(m: &Target, c: DevPtr, ldc: usize, a: DevPtr, lda: usize, w: &W, rows: usize) -> Result<()> {
        if let Some((w8, sc)) = &w.f8 {
            let mut r0 = 0;
            while r0 < rows {
                let r = (rows - r0).min(16);
                m.k.gemm_small8(m.s, c.add::<u16>(r0 * ldc), ldc, a.add::<u16>(r0 * lda), lda, w8.ptr(), sc.ptr(), r, w.n, w.k)?;
                r0 += r;
            }
            return Ok(());
        }
        let b = w.bf.as_ref().unwrap().ptr();
        if !gemm_ref() && w.k % 256 == 0 {
            let mut r0 = 0;
            while r0 < rows {
                let r = (rows - r0).min(16);
                if draft_sw2() {
                    m.k.gemm_small2(m.s, c.add::<u16>(r0 * ldc), ldc, a.add::<u16>(r0 * lda), lda, b, r, w.n, w.k)?;
                } else {
                    m.k.gemm_small(m.s, c.add::<u16>(r0 * ldc), ldc, a.add::<u16>(r0 * lda), lda, b, r, w.n, w.k)?;
                }
                r0 += r;
            }
            Ok(())
        } else {
            m.k.gemm(m.s, c, ldc, false, a, lda, b, rows, w.n, w.k)
        }
    }

    /// The f32 projection partial part[bs][d] = a . w^T of this rank (summed over the ranks by `reduce`): the reference-grade
    /// f32 GEMM with INKS_DRAFT_GEMM=ref and bf16 weights, else the small-M kernel into bf16, widened.
    fn partial(&self, m: &Target, a: DevPtr, lda: usize, w: &W) -> Result<()> {
        let (bs, d) = (self.block, self.d);
        if gemm_ref() && w.bf.is_some() {
            return m.k.gemm(m.s, self.part.ptr(), d, true, a, lda, w.bf.as_ref().unwrap().ptr(), bs, w.n, w.k);
        }
        Self::lin(m, self.pb.ptr(), d, a, lda, w, bs)?;
        unsafe { m.s.launch(&self.f.from_bf, 72u32, 256u32, 0, (self.part.ptr(), self.pb.ptr(), (bs * d) as u32))? };
        Ok(())
    }

    fn reduce(&self, m: &Target, n: usize) -> Result<()> {
        if let Some(f) = m.fab {
            f.all_reduce_sum(&m.s, self.part.ptr(), self.part.ptr(), n, fe_fabric::DataType::F32)?;
        }
        Ok(())
    }

    /// Append the draft context K / V of `c` new positions pos0..pos0+c from their taps: device bf16 [c][nt][d].
    pub fn extend(&mut self, m: &Target, taps: DevPtr, c: usize, pos0: usize) -> Result<()> {
        ensure!(pos0 == self.ctx_len, "draft context must be extended in order ({pos0} != {})", self.ctx_len);
        ensure!(pos0 + c <= self.cap, "draft context: position {} exceeds cap {}", pos0 + c, self.cap);
        let s: &Stream = m.s;
        let (d, nt, kvw) = (self.d, self.nt, self.nkv * 128);
        let mut off = 0;
        while off < c {
            let p0 = pos0 + off;
            // a chunk does not cross the ring boundary of the sliding layers (their V rows are written by one GEMM)
            let mut r = (c - off).min(CCH);
            for l in &self.layers {
                if l.ring > 0 {
                    r = r.min(l.ring - p0 % l.ring);
                }
            }
            for (i, l) in self.layers.iter().enumerate() {
                unsafe {
                    s.launch(&self.f.mix, r as u32, 256u32, 0, (self.cmix.ptr(), taps.add::<u16>(off * nt * d), l.dnorm.ptr(),
                        self.alpha.ptr().add::<f32>(i * nt), nt as u32, d as u32, (nt * d) as u32))?;
                }
                Self::lin(m, self.ctmp.ptr(), kvw, self.cmix.ptr(), d, &l.kctx, r)?;
                let row0 = if l.ring > 0 { p0 % l.ring } else { p0 };
                unsafe {
                    s.launch(&self.f.hnr, (r * self.nkv).div_ceil(8) as u32, 256u32, 0, (l.kc.ptr(), self.ctmp.ptr(), l.kcn.ptr(), self.cos.ptr(),
                        self.sin.ptr(), self.nkv as u32, r as u32, kvw as u32, kvw as u32, row0 as u32, p0 as u32, 0u32))?;
                }
                Self::lin(m, l.vc.ptr().add::<u16>(row0 * kvw), kvw, self.cmix.ptr(), d, &l.vctx, r)?;
            }
            off += r;
        }
        self.ctx_len = pos0 + c;
        Ok(())
    }

    /// Draft `block - 1` tokens after `anchor` (the last committed token, position ctx_len, not yet processed by the target), with
    /// ctx_len positions of context in the cache; `last_taps`: device bf16 [nt][d], the taps of position ctx_len - 1 (the last
    /// processed token) for the Markov head's f_rnn. Both ranks return the same tokens.
    pub fn draft(&mut self, m: &Target, anchor: u32, last_taps: DevPtr) -> Result<Vec<u32>> {
        self.draft_n(m, anchor, last_taps, self.block - 1)
    }

    /// `draft` with only the first `n` (1..=block - 1) Markov steps: the drafts a verify pass of n will check (the stack runs over
    /// the whole block as always; the steps after n are not needed).
    pub fn draft_n(&mut self, m: &Target, anchor: u32, last_taps: DevPtr, nd: usize) -> Result<Vec<u32>> {
        ensure!(self.ctx_len >= 1, "draft needs at least one context position");
        ensure!((1..self.block).contains(&nd), "{nd} drafts of a block of {}", self.block);
        let (s, k): (&Stream, &Kern) = (&m.s, &m.k);
        let (d, bs, nq, nkv, inter, nt, r) = (self.d, self.block, self.nq, self.nkv, self.inter, self.nt, self.rank_r);
        let (qw, kvw) = (nq * 128, nkv * 128);
        ensure!(self.ctx_len <= self.cap, "draft context full");
        let qpos0 = self.ctx_len as u32;
        // block input: row 0 = embed_norm(embed[anchor]), rows 1.. = mask_embed (preloaded)
        let row = embed_rows(m.ld, &[anchor])?;
        unsafe { s.memcpy_htod(self.y.ptr(), &row)? };
        k.rms(s, self.x0.ptr(), d, self.y.ptr(), false, d, m.embed_norm, d, 1)?;
        s.memcpy_dtod(self.res.ptr(), self.x0.ptr(), bs * d * 2)?;
        let n = (bs * d) as u32;
        for (i, l) in self.layers.iter().enumerate() {
            if i > 0 {
                // residual += bf16(the previous layer's reduced down projection)
                unsafe { s.launch(&self.f.add32, 72u32, 256u32, 0, (self.res.ptr(), self.part.ptr(), n))? };
            }
            k.rms(s, self.hn.ptr(), d, self.res.ptr(), false, d, l.in_norm.ptr(), d, bs)?;
            Self::lin(m, self.qlin.ptr(), qw, self.hn.ptr(), d, &l.q, bs)?;
            Self::lin(m, self.klin.ptr(), kvw, self.hn.ptr(), d, &l.k, bs)?;
            Self::lin(m, self.vb.ptr(), kvw, self.hn.ptr(), d, &l.v, bs)?;
            unsafe {
                s.launch(&self.f.hnr, (bs * nq).div_ceil(8) as u32, 256u32, 0, (self.qh.ptr(), self.qlin.ptr(), l.qn.ptr(), self.cos.ptr(),
                    self.sin.ptr(), nq as u32, bs as u32, qw as u32, qw as u32, 0u32, qpos0, 0u32))?;
                s.launch(&self.f.hnr, (bs * nkv).div_ceil(8) as u32, 256u32, 0, (self.kb.ptr(), self.klin.ptr(), l.kn.ptr(), self.cos.ptr(),
                    self.sin.ptr(), nkv as u32, bs as u32, kvw as u32, kvw as u32, 0u32, qpos0, 0u32))?;
                let split = l.window == 0 && self.ctx_len >= split_min();
                if split {
                    // the full layer at long context: split-K over the context, a kv head's K / V read once for its rows
                    let nsplit = self.ctx_len.div_ceil(SPLIT_CHUNK).min(MAX_SPLITS);
                    let chunk = self.ctx_len.div_ceil(nsplit).next_multiple_of(32);
                    let nsplit = self.ctx_len.div_ceil(chunk);
                    s.launch(&self.f.asplit, (nsplit as u32, nkv as u32), 256u32, 0, (self.apart.ptr(), self.qh.ptr(), l.kc.ptr(), l.vc.ptr(),
                        self.kb.ptr(), self.vb.ptr(), self.ctx_len as u32, nq as u32, nkv as u32, chunk as u32))?;
                    s.launch(&self.f.acomb, ((bs * nq / nkv) as u32, nkv as u32), 128u32, 0, (self.ao.ptr(), self.apart.ptr(), nsplit as u32,
                        nq as u32, nkv as u32))?;
                } else {
                    s.launch(&self.f.attn, (nq as u32, bs as u32), 256u32, 0, (self.ao.ptr(), self.qh.ptr(), l.kc.ptr(), l.vc.ptr(), self.kb.ptr(),
                        self.vb.ptr(), self.ctx_len as u32, qpos0, l.window, l.ring as u32, nq as u32, nkv as u32))?;
                }
            }
            // o_proj: this rank's q-head columns -> f32 partial, summed over the ranks
            self.partial(m, self.ao.ptr(), qw, &l.o)?;
            self.reduce(m, bs * d)?;
            unsafe { s.launch(&self.f.add32, 72u32, 256u32, 0, (self.res.ptr(), self.part.ptr(), n))? };
            k.rms(s, self.hn.ptr(), d, self.res.ptr(), false, d, l.post_norm.ptr(), d, bs)?;
            Self::lin(m, self.g.ptr(), inter, self.hn.ptr(), d, &l.gate, bs)?;
            Self::lin(m, self.u.ptr(), inter, self.hn.ptr(), d, &l.up, bs)?;
            unsafe { s.launch(&self.f.silu, 144u32, 256u32, 0, (self.act.ptr(), self.g.ptr(), self.u.ptr(), (bs * inter) as u32))? };
            self.partial(m, self.act.ptr(), inter, &l.down)?;
            self.reduce(m, bs * d)?;
        }
        unsafe { s.launch(&self.f.add32, 72u32, 256u32, 0, (self.res.ptr(), self.part.ptr(), n))? };
        k.rms(s, self.y.ptr(), d, self.res.ptr(), false, d, self.norm_w.ptr(), d, bs)?;
        // base logits of rows 1.. through the target head (this rank's vocabulary rows)
        let hn = m.head.n as usize;
        m.head.forward_rows(&m.xk, s, self.y.ptr().add::<u16>(d), Dtype::Bf16, self.base.ptr(), Dtype::Bf16, (bs - 1) as u32, &self.hws)?;
        // Markov head
        unsafe {
            s.launch(&self.f.mix, 1u32, 256u32, 0, (self.fr.ptr(), last_taps, self.mnorm.ptr(), self.alpha.ptr().add::<f32>(self.nl * nt),
                nt as u32, d as u32, (nt * d) as u32))?;
            s.memset_d8(self.state.ptr(), 0, r * 2)?;
            s.memcpy_htod(self.tokbuf.ptr(), &[anchor])?;
        }
        let nblk = self.vcount.div_ceil(8);
        let world = m.ld.world;
        for j in 0..nd {
            unsafe {
                s.launch(&self.f.rin, 1u32, 256u32, 0, (self.inp.ptr(), self.state.ptr(), self.w1.ptr(), self.tokbuf.ptr().add::<u32>(j),
                    self.y.ptr().add::<u16>((j + 1) * d), self.fr.ptr(), d as u32, r as u32))?;
                s.launch(&self.f.gemv, (3 * r) as u32, 256u32, 0, (self.proj.ptr(), self.inp.ptr(), self.rnn_w.ptr(), self.rnn_b.ptr(), (2 * r + 2 * d) as u32))?;
                s.launch(&self.f.gates, 1u32, 256u32, 0, (self.state.ptr(), self.latent.ptr(), self.proj.ptr()))?;
                s.launch(&self.f.bias, nblk as u32, 256u32, 0, (self.pv.ptr(), self.pi.ptr(), self.latent.ptr(), self.fw.ptr(), self.fb.ptr(),
                    self.base.ptr().add::<u16>(j * hn), self.vcount as u32))?;
                s.launch(&self.f.win, 1u32, 1024u32, 0, (self.xch.ptr(), self.pv.ptr(), self.pi.ptr(), nblk as u32, self.vstart as u32))?;
            }
            match m.fab {
                Some(f) => f.all_gather(s, self.xch.ptr(), self.xall.ptr(), 2, fe_fabric::DataType::I32)?,
                None => s.memcpy_dtod(self.xall.ptr(), self.xch.ptr(), 8)?,
            }
            unsafe { s.launch(&self.f.pick, 1u32, 32u32, 0, (self.tokbuf.ptr(), j as u32, self.xall.ptr(), world as u32))? };
        }
        s.sync()?;
        let out = self.tokbuf.to_vec()?;
        Ok(out[1..=nd].to_vec())
    }

    /// Device pointers of the intermediates a reference comparison reads after `draft`: (block input x0, Y [block][d], f_rnn [d]).
    pub fn probes(&self) -> (DevPtr, DevPtr, DevPtr) {
        (self.x0.ptr(), self.y.ptr(), self.fr.ptr())
    }
}
