//! The k-inkm kernels fe-inks launches: the width-generic `inks_*` forms (k-inkm src/inks.rs) and the Mini kernels
//! whose sizes are parameters already (row norm, head clip, static short convolution, residual adds).
use anyhow::{ensure, Result};
use fe_cuda::{DevPtr, Function, Module, Stream};

pub static K_INKM_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_inkm.cubin"));

pub struct Kern {
    _m: Module,
    rms: Function,
    headclip: Function,
    sconv: Function,
    sconv_par: Function,
    sconv_dyn_par: Function,
    sconv_state: Function,
    sgemm_wide: Function,
    sgemm_narrow: Function,
    sgemm2: Function,
    /// the row-parallel convolutions and the tiled GEMMs (same bits) for 16+ rows; INKS_EW=ref keeps the reference kernels
    pub ew_par: bool,
    /// key-group size every tc form must use once pinned (0: not pinned; Engine pins it when INKS_ATTN=tc)
    gkeys_pin: std::cell::Cell<usize>,
    resid: Function,
    final_add: Function,
    blockres: Function,
    gemm: Function,
    gemm_sw: Function,
    /// inksd_gemm_sw2_{2,4} (WP9): gemm_small's bits, 16 / 32 columns a block, 4 stages, weights before the PDL wait
    gemm_sw2: [Function; 2],
    gemm_s8w: Function,
    sconv_dyn: Function,
    attn_ref: Function,
    gate_mul: Function,
    router_pick: Function,
    to_bf16: Function,
    gather: Function,
    act: Function,
    scatter_add: Function,
    attn_cache: Function,
    kv_store: Function,
    kv_store6: Function,
    attn_cache6: Function,
    attn_tc: Function,
    attn_tc1: Function,
    attn_tc2: Function,
    attn_tcf: Function,
    proj_t: Function,
    tcs_s: Function,
    tcp_s: Function,
    tcp_o: Function,
    tcp_c: Function,
    tcs_o: Function,
}

/// Dynamic shared memory of ink_gemm_sw / ink_gemm_s8w (k-inkm gemm.rs: 3 stages of 256-wide k tiles).
const SGEMMW_SMEM: u32 = 3 * 48 * (256 * 2 + 16);
const SGEMM8W_SMEM: u32 = 3 * (32 * (256 + 16) + 16 * (256 * 2 + 16)) + 2 * 32 * (256 * 2 + 16);

fn blocks(n: usize, per: usize) -> u32 {
    n.div_ceil(per).max(1) as u32
}

impl Kern {
    pub fn load() -> Result<Kern> {
        let m = Module::load(K_INKM_CUBIN)?;
        let f = |n: &str| m.function(n);
        let attn_ref = f("inks_attn_ref")?;
        attn_ref.set_max_dynamic_smem(96 * 1024)?;
        Ok(Kern {
            rms: f("ink_rms")?,
            headclip: f("ink_headclip")?,
            sconv: f("ink_sconv")?,
            resid: f("ink_resid")?,
            final_add: f("ink_final_add")?,
            blockres: f("inks_blockres")?,
            gemm: f("inks_gemm")?,
            sconv_par: f("inks_sconv_par")?,
            sconv_dyn_par: f("inks_sconv_dyn_par")?,
            sconv_state: f("inks_sconv_state")?,
            sgemm_wide: f("inks_sgemm_wide")?,
            sgemm_narrow: f("inks_sgemm_narrow")?,
            sgemm2: f("inks_sgemm2")?,
            ew_par: std::env::var("INKS_EW").as_deref() != Ok("ref"),
            gkeys_pin: std::cell::Cell::new(0),
            gemm_sw: {
                let g = f("ink_gemm_sw")?;
                g.set_max_dynamic_smem(SGEMMW_SMEM)?;
                g
            },
            gemm_sw2: {
                let mut v = Vec::new();
                // 16 / 32 columns a block: the 64-column form needs 165 KB of shared memory, above GB10's 99 KB a block
                for nw in [2u32, 4] {
                    let g = f(&format!("inksd_gemm_sw2_{nw}"))?;
                    g.set_max_dynamic_smem(gemm_sw2_smem(nw))?;
                    v.push(g);
                }
                [v.remove(0), v.remove(0)]
            },
            gemm_s8w: {
                let g = f("ink_gemm_s8w")?;
                g.set_max_dynamic_smem(SGEMM8W_SMEM)?;
                g
            },
            sconv_dyn: f("inks_sconv_dyn")?,
            gate_mul: f("inks_gate_mul")?,
            router_pick: f("inks_router_pick")?,
            to_bf16: f("inks_to_bf16")?,
            gather: f("inks_gather")?,
            act: f("inks_act")?,
            scatter_add: f("inks_scatter_add")?,
            attn_cache: f("inks_attn_cache")?,
            kv_store: f("inks_kv_store")?,
            kv_store6: f("inks_kv_store6")?,
            attn_cache6: f("inks_attn_cache6")?,
            attn_tc: {
                let x = f("inks_attn_tc")?;
                x.set_max_dynamic_smem(96 * 1024)?;
                x
            },
            attn_tc1: f("inks_attn_tc1")?,
            attn_tc2: {
                let x = f("inks_attn_tc2")?;
                x.set_max_dynamic_smem(96 * 1024)?;
                x
            },
            attn_tcf: f("inks_attn_tcf")?,
            proj_t: f("inks_proj_t")?,
            tcs_s: f("inks_attn_tcs_s")?,
            tcp_s: f("inks_attn_tcp_s")?,
            tcp_o: f("inks_attn_tcp_o")?,
            tcp_c: f("inks_attn_tcp_c")?,
            tcs_o: f("inks_attn_tcs_o")?,
            attn_ref,
            _m: m,
        })
    }

    /// y[r] = bf16(w * x[r] / rms(x[r])) (w null: no weight); x bf16 or f32.
    #[allow(clippy::too_many_arguments)]
    pub fn rms(&self, s: &Stream, y: DevPtr, ldy: usize, x: DevPtr, x_f32: bool, ldx: usize, w: DevPtr, dim: usize, rows: usize) -> Result<()> {
        unsafe { s.launch(&self.rms, rows as u32, 256u32, 0, (y, x, x_f32 as u32, ldx as u32, w, dim as u32, 1e-6f32, ldy as u32))? };
        Ok(())
    }

    /// Scaled L2 clip of `heads` heads of `dh` (out contiguous [rows][heads][dh]), with log scaling from position
    /// *pos when `log`.
    #[allow(clippy::too_many_arguments)]
    pub fn headclip(&self, s: &Stream, out: DevPtr, x: DevPtr, ldx: usize, scale: DevPtr, heads: usize, dh: usize, thr: f32,
        log: bool, pos: DevPtr, rows: usize, n_floor: f32, alpha: f32) -> Result<()> {
        unsafe {
            s.launch(&self.headclip, blocks(rows * heads, 8), 256u32, 0,
                (out, x, ldx as u32, scale, heads as u32, dh as u32, thr, log as u32, pos, rows as u32, n_floor, alpha))?
        };
        Ok(())
    }

    /// Static short convolution (4 taps, / sqrt 5) with the f32 state [3][c] (updated). `spec`: speculative rows, staged
    /// into state rows 3.. ([3 + rows][c]) with the state kept (`Engine::rollback` commits a prefix).
    #[allow(clippy::too_many_arguments)]
    pub fn sconv(&self, s: &Stream, out: DevPtr, ldo: usize, x: DevPtr, ldx: usize, w: DevPtr, state: DevPtr, rows: usize, c: usize,
        spec: bool) -> Result<()> {
        if self.ew_par && rows >= 16 {
            unsafe {
                s.launch(&self.sconv_par, (blocks(c, 256), rows as u32), 256u32, 0, (out, ldo as u32, x, ldx as u32, w, state, c as u32, spec as u32))?;
                if !spec {
                    s.launch(&self.sconv_state, blocks(c, 256), 256u32, 0, (x, ldx as u32, state, rows as u32, c as u32))?;
                }
            }
            return Ok(());
        }
        self.sconv_ref(s, out, ldo, x, ldx, w, state, rows, c, spec)
    }

    /// The serial reference form of `sconv` (k-inkm ink_sconv), whatever the row count.
    #[allow(clippy::too_many_arguments)]
    pub fn sconv_ref(&self, s: &Stream, out: DevPtr, ldo: usize, x: DevPtr, ldx: usize, w: DevPtr, state: DevPtr, rows: usize, c: usize,
        spec: bool) -> Result<()> {
        unsafe { s.launch(&self.sconv, blocks(c, 256), 256u32, 0, (out, ldo as u32, x, ldx as u32, w, state, rows as u32, c as u32, spec as u32))? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sconv_dyn(&self, s: &Stream, out: DevPtr, ldo: usize, x: DevPtr, ldx: usize, stat: DevPtr, dw: DevPtr, ldw: usize, state: DevPtr,
        rows: usize, c: usize, spec: bool) -> Result<()> {
        if self.ew_par && rows >= 16 {
            ensure!(c % 128 == 0, "dynamic conv over {c} channels");
            unsafe {
                s.launch(&self.sconv_dyn_par, (blocks(c, 256), rows as u32), 256u32, 0,
                    (out, ldo as u32, x, ldx as u32, stat, dw, ldw as u32, state, c as u32, spec as u32))?;
                if !spec {
                    s.launch(&self.sconv_state, blocks(c, 256), 256u32, 0, (x, ldx as u32, state, rows as u32, c as u32))?;
                }
            }
            return Ok(());
        }
        self.sconv_dyn_ref(s, out, ldo, x, ldx, stat, dw, ldw, state, rows, c, spec)
    }

    /// The serial reference form of `sconv_dyn` (k-inkm inks_sconv_dyn).
    #[allow(clippy::too_many_arguments)]
    pub fn sconv_dyn_ref(&self, s: &Stream, out: DevPtr, ldo: usize, x: DevPtr, ldx: usize, stat: DevPtr, dw: DevPtr, ldw: usize, state: DevPtr,
        rows: usize, c: usize, spec: bool) -> Result<()> {
        ensure!(c % 128 == 0, "dynamic conv over {c} channels");
        unsafe {
            s.launch(&self.sconv_dyn, blocks(c, 256), 256u32, 0, (out, ldo as u32, x, ldx as u32, stat, dw, ldw as u32, state, rows as u32, c as u32,
                spec as u32))?
        };
        Ok(())
    }

    /// out f32 = a (add_hs false) or f32(hs) + f32(a); all bf16 [n].
    pub fn resid(&self, s: &Stream, out: DevPtr, hs: DevPtr, a: DevPtr, add_hs: bool, n: usize) -> Result<()> {
        unsafe { s.launch(&self.resid, blocks(n, 256), 256u32, 0, (out, hs, a, add_hs as u32, n as u32))? };
        Ok(())
    }

    /// out bf16 = bf16(resid f32 + f32(c)).
    pub fn final_add(&self, s: &Stream, out: DevPtr, resid: DevPtr, c: DevPtr, n: usize) -> Result<()> {
        unsafe { s.launch(&self.final_add, blocks(n, 256), 256u32, 0, (out, resid, c, n as u32))? };
        Ok(())
    }

    /// Attention residual (see k-inkm inks_blockres): out f32 [rows][nq][dim].
    #[allow(clippy::too_many_arguments)]
    pub fn blockres(&self, s: &Stream, out: DevPtr, blocks_: DevPtr, bstride: usize, nb: usize, hs: DevPtr, hs_f32: bool, ldh: usize,
        query: DevPtr, nq: usize, dim: usize, rows: usize) -> Result<()> {
        ensure!(nb < 16 && (1..=3).contains(&nq), "attention residual over {nb} blocks, {nq} queries");
        unsafe {
            s.launch(&self.blockres, rows as u32, 256u32, 0,
                (out, (nq * dim) as u32, blocks_, bstride as u32, nb as u32, hs, hs_f32 as u32, ldh as u32, query, nq as u32, dim as u32))?
        };
        Ok(())
    }

    /// c[m][n] = a[m][k] . w[n][k]^T for at most 16 rows, k % 256 == 0, bf16 out: Mini's tensor-core small-M kernel
    /// (k-inkm ink_gemm_sw, 32 columns a block, 256-wide k stages).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_small(&self, s: &Stream, c: DevPtr, ldc: usize, a: DevPtr, lda: usize, w: DevPtr, m: usize, n: usize, k: usize) -> Result<()> {
        ensure!(m <= 16 && k % 256 == 0, "gemm_small: {m} rows, k {k}");
        unsafe {
            s.launch(&self.gemm_sw, (blocks(n, 32), blocks(m, 16)), 128u32, SGEMMW_SMEM, (c, a, w, m as u32, n as u32, k as u32, lda as u32, ldc as u32))?
        };
        Ok(())
    }

    /// `gemm_small` with the same bits through inksd_gemm_sw2 (16 / 32 / 64 columns a block: the widest that still gives
    /// at least 96 blocks, else 16), launched with programmatic dependent launch so its first weight tiles stream while the
    /// previous kernel ends. m <= 16, k % 256 == 0.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_small2(&self, s: &Stream, c: DevPtr, ldc: usize, a: DevPtr, lda: usize, w: DevPtr, m: usize, n: usize, k: usize) -> Result<()> {
        ensure!(m <= 16 && k % 256 == 0, "gemm_small2: {m} rows, k {k}");
        let (i, nw) = if n.div_ceil(32) >= 96 { (1, 4u32) } else { (0, 2) };
        let bn = nw as usize * 8;
        unsafe {
            fe_exl3::gpu::pdl::launch(s, &self.gemm_sw2[i], (blocks(n, bn), blocks(m, 16)), nw * 32, gemm_sw2_smem(nw),
                (c, a, w, m as u32, n as u32, k as u32, lda as u32, ldc as u32))?
        };
        Ok(())
    }

    /// `gemm_small` with FP8 E4M3 weights [n][k] and one f32 scale a row (effective weight bf16(q * scale)): k-inkm
    /// ink_gemm_s8w, Mini's FP8 small-M kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_small8(&self, s: &Stream, c: DevPtr, ldc: usize, a: DevPtr, lda: usize, w8: DevPtr, scale: DevPtr, m: usize, n: usize,
        k: usize) -> Result<()> {
        ensure!(m <= 16 && k % 256 == 0, "gemm_small8: {m} rows, k {k}");
        unsafe {
            s.launch(&self.gemm_s8w, (blocks(n, 32), blocks(m, 16)), 128u32, SGEMM8W_SMEM,
                (c, a, w8, scale, m as u32, n as u32, k as u32, lda as u32, ldc as u32))?
        };
        Ok(())
    }

    /// c[m][n] = a[m][k] . w[n][k]^T (f32 sums), c bf16 or f32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, s: &Stream, c: DevPtr, ldc: usize, c_f32: bool, a: DevPtr, lda: usize, w: DevPtr, m: usize, n: usize, k: usize) -> Result<()> {
        // the tiled form only where it measured faster (n >= 128: router, wr); narrow outputs keep inks_gemm
        if self.ew_par && m >= 16 && n >= 128 {
            let args = (c, ldc as u32, c_f32 as u32, a, lda as u32, w, m as u32, n as u32, k as u32);
            unsafe {
                if k % 16 == 0 {
                    s.launch(&self.sgemm2, (blocks(n, 128), blocks(m, 128)), 256u32, 0, args)?;
                } else if n >= 128 {
                    s.launch(&self.sgemm_wide, (blocks(n, 128), blocks(m, 128)), 256u32, 0, args)?;
                } else {
                    s.launch(&self.sgemm_narrow, (blocks(n, 32), blocks(m, 64)), 256u32, 0, args)?;
                }
            }
            return Ok(());
        }
        self.gemm_ref(s, c, ldc, c_f32, a, lda, w, m, n, k)
    }

    /// The reference form of `gemm` (k-inkm inks_gemm, 32 x 32 tiles), whatever the row count.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ref(&self, s: &Stream, c: DevPtr, ldc: usize, c_f32: bool, a: DevPtr, lda: usize, w: DevPtr, m: usize, n: usize, k: usize) -> Result<()> {
        unsafe {
            s.launch(&self.gemm, (blocks(n, 32), blocks(m, 32)), 256u32, 0, (c, ldc as u32, c_f32 as u32, a, lda as u32, w, m as u32, n as u32, k as u32))?
        };
        Ok(())
    }

    /// Reference prompt attention from position 0 over `rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_ref(&self, s: &Stream, out: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, rs: DevPtr, proj: DevPtr, sink: DevPtr, heads: usize,
        kvh: usize, rel: usize, window: usize, rows: usize) -> Result<()> {
        let smem = 4 * (rows + rel + 128);
        ensure!(smem <= 96 * 1024, "reference attention over {rows} rows");
        unsafe {
            s.launch(&self.attn_ref, (heads as u32, rows as u32), 128u32, smem as u32,
                (out, q, k, v, rs, proj, sink, heads as u32, kvh as u32, rel as u32, window as u32))?
        };
        Ok(())
    }

    /// out[r][c] = bf16(o[r][c] * sigmoid(g[r * ldg + c])).
    pub fn gate_mul(&self, s: &Stream, out: DevPtr, o: DevPtr, g: DevPtr, ldg: usize, width: usize, rows: usize) -> Result<()> {
        let n = rows * width;
        unsafe { s.launch(&self.gate_mul, blocks(n, 256), 256u32, 0, (out, o, g, ldg as u32, width as u32, n as u32))? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_pick(&self, s: &Stream, ids: DevPtr, wts: DevPtr, logits: DevPtr, bias: DevPtr, experts: usize, topk: usize, scale: f32,
        rows: usize) -> Result<()> {
        ensure!(topk <= 32);
        unsafe { s.launch(&self.router_pick, blocks(rows, 8), 256u32, 0, (ids, wts, logits, bias, experts as u32, topk as u32, scale, rows as u32))? };
        Ok(())
    }

    /// out[i] = x[tok[i] * ldx] (bf16 rows of dim elements), count rows.
    pub fn gather(&self, s: &Stream, out: DevPtr, x: DevPtr, ldx: usize, tok: DevPtr, dim: usize, count: usize) -> Result<()> {
        unsafe { s.launch(&self.gather, count as u32, 256u32, 0, (out, x, ldx as u32, tok, dim as u32))? };
        Ok(())
    }

    /// out = bf16(gcap tanh(g / gcap) sigmoid(g) ucap tanh(u / ucap)) over n elements.
    #[allow(clippy::too_many_arguments)]
    pub fn act(&self, s: &Stream, out: DevPtr, g: DevPtr, u: DevPtr, n: usize, gcap: f32, ucap: f32) -> Result<()> {
        unsafe { s.launch(&self.act, blocks(n, 256), 256u32, 0, (out, g, u, n as u32, gcap, ucap))? };
        Ok(())
    }

    /// out[tok[i]] += f32(y[i]) * w[i] (rows of dim elements), count rows with distinct tok.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_add(&self, s: &Stream, out: DevPtr, y: DevPtr, tok: DevPtr, w: DevPtr, dim: usize, count: usize) -> Result<()> {
        unsafe { s.launch(&self.scatter_add, count as u32, 256u32, 0, (out, y, tok, w, dim as u32))? };
        Ok(())
    }

    /// Attention of `rows` rows at positions pos0.. over the K / V cache (slot j % ring), any context length.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_cache(&self, s: &Stream, out: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr, rs: DevPtr, proj: DevPtr, sink: DevPtr, heads: usize,
        kvh: usize, rel: usize, window: usize, pos0: usize, ring: usize, rows: usize) -> Result<()> {
        let smem = 4 * (rel + 128 + 4 * 128);
        unsafe {
            s.launch(&self.attn_cache, (heads as u32, rows as u32), 128u32, smem as u32,
                (out, q, kc, vc, rs, proj, sink, heads as u32, kvh as u32, rel as u32, window as u32, pos0 as u32, ring as u32))?
        };
        Ok(())
    }

    /// cache slot (pos0 + r) % ring = src row r (bf16 rows of `width`).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store(&self, s: &Stream, cache: DevPtr, src: DevPtr, width: usize, pos0: usize, ring: usize, rows: usize) -> Result<()> {
        unsafe { s.launch(&self.kv_store, rows as u32, 256u32, 0, (cache, src, width as u32, pos0 as u32, ring as u32))? };
        Ok(())
    }

    /// 6-bit records of K or V rows (bf16 [rows][kvh * 128]) at slots (pos0 + r) % ring (ring % 64 == 0).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store6(&self, s: &Stream, packed: DevPtr, src: DevPtr, kvh: usize, pos0: usize, ring: usize, rows: usize) -> Result<()> {
        ensure!(ring % 64 == 0, "6-bit ring of {ring} slots");
        unsafe { s.launch(&self.kv_store6, blocks(rows * kvh, 8), 256u32, 0, (packed, src, kvh as u32, pos0 as u32, ring as u32, rows as u32))? };
        Ok(())
    }

    /// `attn_cache` over 6-bit K / V records.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_cache6(&self, s: &Stream, out: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr, rs: DevPtr, proj: DevPtr, sink: DevPtr, heads: usize,
        kvh: usize, rel: usize, window: usize, pos0: usize, ring: usize, rows: usize) -> Result<()> {
        let smem = 4 * (rel + 128 + 4 * 128);
        unsafe {
            s.launch(&self.attn_cache6, (heads as u32, rows as u32), 128u32, smem as u32,
                (out, q, kc, vc, rs, proj, sink, heads as u32, kvh as u32, rel as u32, window as u32, pos0 as u32, ring as u32))?
        };
        Ok(())
    }

    /// proj bf16 [16][rel] -> projt bf16 [rel][16] (the layout `attn_tc` reads).
    pub fn proj_t(&self, s: &Stream, projt: DevPtr, proj: DevPtr, rel: usize) -> Result<()> {
        unsafe { s.launch(&self.proj_t, blocks(rel * 16, 256), 256u32, 0, (projt, proj, rel as u32))? };
        Ok(())
    }

    /// All tc attention forms of this engine (prompt attn_tc, split attn_tcs / attn_tcd, packed attn_tcp) must group the
    /// keys the same way for a decode or verify row to equal the prompt row bitwise: pin the size once; a call with
    /// another size is then an error.
    pub fn pin_gkeys(&self, gkeys: usize) {
        self.gkeys_pin.set(gkeys);
    }

    fn check_gkeys(&self, gkeys: usize) -> Result<()> {
        let p = self.gkeys_pin.get();
        ensure!(p == 0 || p == gkeys, "tc attention with key groups of {gkeys}, the engine pinned {p}");
        Ok(())
    }

    /// Tensor-core attention of `rows` rows at positions pos0.. over the K / V cache (slot j % ring; `kv6`: 6-bit records
    /// of k-inkm inks_kv_store6): the arithmetic of `attn_cache` / `attn_cache6` with the products on mma (k-inkm
    /// inks_tc.rs). projt from `proj_t`; obuf f32 scratch of rows * heads * 128; stat f32 scratch of rows * heads * 2 runs the
    /// two passes as two launches (pass 1 at more blocks a SM), DevPtr(0) one fused launch (same bits). Keys are grouped in `gkeys`-key groups at
    /// absolute positions (a multiple of 64); a row's bits do not depend on the chunking.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_tc(&self, s: &Stream, out: DevPtr, stat: DevPtr, obuf: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr, rs: DevPtr, projt: DevPtr, sink: DevPtr,
        heads: usize, kvh: usize, rel: usize, window: usize, pos0: usize, ring: usize, rows: usize, gkeys: usize, kv6: bool) -> Result<()> {
        self.check_gkeys(gkeys)?;
        ensure!(kvh > 0 && heads % kvh == 0 && heads / kvh <= 8, "{heads} heads over {kvh} kv heads");
        ensure!(gkeys > 0 && gkeys % 64 == 0, "key groups of {gkeys}");
        ensure!(!kv6 || ring % 64 == 0, "6-bit ring of {ring} slots");
        let need = if window > 0 { (window + rows.min(16) - 1).min(pos0 + rows) } else { pos0 + rows };
        ensure!(ring >= need, "cache of {ring} slots for keys up to {need} back");
        if rows == 0 {
            return Ok(());
        }
        let gqa = heads / kvh;
        let smem = 4 * 64 * 272 + gqa * 1024;
        let grid = (rows.div_ceil(16) as u32, kvh as u32);
        let args = (out, stat, obuf, q, kc, vc, rs, projt, sink, heads as u32, kvh as u32, rel as u32, window as u32, pos0 as u32, ring as u32,
            rows as u32, gkeys as u32, kv6 as u32);
        unsafe {
            if stat.0 == 0 {
                s.launch(&self.attn_tc, grid, (32 * gqa) as u32, smem as u32, args)?;
            } else {
                s.launch(&self.attn_tc1, grid, (32 * gqa) as u32, (2 * 64 * 272 + gqa * 1024) as u32, args)?;
                s.launch(&self.attn_tc2, grid, (32 * gqa) as u32, (4 * 32 * 272 + gqa * 1024) as u32, args)?;
            }
        };
        Ok(())
    }

    /// OPTION (off by default): the flash-style single pass (k-inkm inks_attn_tcf). Not the reference arithmetic (p rounded
    /// before normalisation); scores, masks and chunk invariance as `attn_tc`. Same arguments as `attn_tc` (no scratch).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_tcf(&self, s: &Stream, out: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr, rs: DevPtr, projt: DevPtr, sink: DevPtr, heads: usize,
        kvh: usize, rel: usize, window: usize, pos0: usize, ring: usize, rows: usize, kv6: bool) -> Result<()> {
        ensure!(kvh > 0 && heads % kvh == 0 && heads / kvh <= 8, "{heads} heads over {kvh} kv heads");
        ensure!(!kv6 || ring % 64 == 0, "6-bit ring of {ring} slots");
        let need = if window > 0 { (window + rows.min(16) - 1).min(pos0 + rows) } else { pos0 + rows };
        ensure!(ring >= need, "cache of {ring} slots for keys up to {need} back");
        if rows == 0 {
            return Ok(());
        }
        let gqa = heads / kvh;
        unsafe {
            s.launch(&self.attn_tcf, (rows.div_ceil(16) as u32, kvh as u32), (32 * gqa) as u32, (4 * 32 * 272 + gqa * 1024) as u32,
                (out, DevPtr(0), DevPtr(0), q, kc, vc, rs, projt, sink, heads as u32, kvh as u32, rel as u32, window as u32, pos0 as u32,
                    ring as u32, rows as u32, 64u32, kv6 as u32))?
        };
        Ok(())
    }

    /// Key groups the split decode form of `attn_tc` needs at most: a window spans at most ceil((window - 1) / gkeys) + 1.
    pub fn tcd_groups(ctx: usize, window: usize, gkeys: usize) -> usize {
        let all = ctx.div_ceil(gkeys);
        if window > 0 { all.min((window - 1).div_ceil(gkeys) + 1) } else { all }
    }

    /// One decode row through the split-key form of `attn_tc` (bitwise the prompt row at that position): the position
    /// from the device word `pos`, a fixed grid of `ngx` (>= tcd_groups) groups per kv head, two launches, no host
    /// reads. q / rs / sink are the row's [heads][128] / [heads][16] / [heads]; out [heads][128] bf16, gated as
    /// `gate_mul` when `gate` is non-null ([heads][128] bf16). Scratch: sc (at least kvh u32, the arrival counters), st f32 [heads][ngx][2],
    /// part f32 [heads][ngx][128].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_tcd(&self, s: &Stream, out: DevPtr, gate: DevPtr, sc: DevPtr, st: DevPtr, part: DevPtr, q: DevPtr, kc: DevPtr, vc: DevPtr,
        rs: DevPtr, projt: DevPtr, sink: DevPtr, pos: DevPtr, heads: usize, kvh: usize, rel: usize, window: usize, ring: usize, gkeys: usize,
        ngx: usize, kv6: bool) -> Result<()> {
        // the multi-row form with one row; sc (>= kvh u32) holds the arrival counters
        self.attn_tcs(s, out, gate, heads * 128, sc, st, part, q, kc, vc, rs, projt, sink, pos, 1, heads, kvh, rel, window, ring, gkeys, ngx, kv6)
    }

    /// One or two rows of one sequence (decode) through the packed split-key form (k-inkm inks_attn_tcp_*): the gqa heads x
    /// rows of a kv head share one warp's mma tile, one warp a (key group, kv head); bitwise the prompt rows. Three
    /// launches, fixed grid of `ngx` (>= tcs_groups) groups a kv head, no host reads. Arguments as `attn_tcs` (rows <= 2);
    /// scratch: sc u16 [rows][heads][ring] (pass-1 scores), st f32 [rows][heads][ngx][2], part f32 [rows][heads][ngx][128].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_tcp(&self, s: &Stream, out: DevPtr, gate: DevPtr, ldg: usize, sc: DevPtr, st: DevPtr, part: DevPtr, q: DevPtr, kc: DevPtr,
        vc: DevPtr, rs: DevPtr, projt: DevPtr, sink: DevPtr, pos: DevPtr, rows: usize, heads: usize, kvh: usize, rel: usize, window: usize,
        ring: usize, gkeys: usize, ngx: usize, kv6: bool) -> Result<()> {
        self.check_gkeys(gkeys)?;
        ensure!(kvh > 0 && heads % kvh == 0 && (1..=2).contains(&rows) && rows * (heads / kvh) <= 16, "{rows} rows of {heads} heads over {kvh}");
        ensure!(gkeys > 0 && gkeys % 64 == 0 && ngx > 0, "key groups of {gkeys}, grid {ngx}");
        ensure!(!kv6 || ring % 64 == 0, "6-bit ring of {ring} slots");
        let grid = (ngx as u32, kvh as u32);
        let (n, h, kv, w, r, gk, qm) = (rows as u32, heads as u32, kvh as u32, window as u32, ring as u32, gkeys as u32, kv6 as u32);
        unsafe {
            s.launch(&self.tcp_s, grid, 32u32, (if kv6 { 6656 } else { 2 * 32 * 272 } + 1024) as u32, (sc, st, q, kc, rs, projt, pos, n, h, kv, rel as u32, w, r, gk, qm))?;
            s.launch(&self.tcp_o, grid, 32u32, (if kv6 { 6656 } else { 2 * 32 * 272 }) as u32, (part, sc, st, vc, sink, pos, n, h, kv, w, r, gk, qm))?;
            s.launch(&self.tcp_c, n * h, 128u32, 0, (out, part, gate, ldg as u32, pos, h, w, gk, ngx as u32, n | (qm << 16)))?;
        }
        Ok(())
    }

    /// Key groups the rows of one `attn_tcs` call span at most (its fixed grid): all of the context for global layers,
    /// window + rows - 1 keys for sliding ones.
    pub fn tcs_groups(ctx: usize, window: usize, gkeys: usize, rows: usize) -> usize {
        let all = ctx.div_ceil(gkeys);
        if window > 0 { all.min((window + rows - 2).div_ceil(gkeys) + 1) } else { all }
    }

    /// `rows` (<= 16) rows of one sequence at positions *pos .. *pos + rows - 1 (a decode row, a verify segment) through
    /// the split-key form of `attn_tc`: bitwise the prompt rows at those positions. Two launches, fixed grid of `ngx`
    /// (>= tcs_groups) groups a kv head, no host reads. q [rows][heads][128], rs [rows][heads][16], sink [rows][heads];
    /// out [rows][heads * 128] bf16, gated as `gate_mul` when `gate` is non-null (rows ldg apart). Scratch: cnt u32 [kvh],
    /// st f32 [rows][heads][ngx][2], part f32 [rows][heads][ngx][128].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_tcs(&self, s: &Stream, out: DevPtr, gate: DevPtr, ldg: usize, cnt: DevPtr, st: DevPtr, part: DevPtr, q: DevPtr, kc: DevPtr,
        vc: DevPtr, rs: DevPtr, projt: DevPtr, sink: DevPtr, pos: DevPtr, rows: usize, heads: usize, kvh: usize, rel: usize, window: usize,
        ring: usize, gkeys: usize, ngx: usize, kv6: bool) -> Result<()> {
        self.check_gkeys(gkeys)?;
        ensure!(kvh > 0 && heads % kvh == 0 && heads / kvh <= 8, "{heads} heads over {kvh} kv heads");
        ensure!((1..=16).contains(&rows), "{rows} rows");
        ensure!(gkeys > 0 && gkeys % 64 == 0 && ngx > 0, "key groups of {gkeys}, grid {ngx}");
        ensure!(!kv6 || ring % 64 == 0, "6-bit ring of {ring} slots");
        let gqa = heads / kvh;
        let grid = (ngx as u32, kvh as u32);
        let (n, h, kv, w, r, gk, qm) = (rows as u32, heads as u32, kvh as u32, window as u32, ring as u32, gkeys as u32, kv6 as u32);
        unsafe {
            s.launch(&self.tcs_s, grid, (32 * gqa) as u32, (2 * 64 * 272 + gqa * 1024) as u32, (st, cnt, q, kc, rs, projt, pos, n, h, kv, rel as u32, w, r, gk, qm))?;
            s.launch(&self.tcs_o, grid, (32 * gqa) as u32, (4 * 32 * 272 + gqa * 1024) as u32,
                (out, gate, ldg as u32, part, st, cnt, q, kc, vc, rs, projt, sink, pos, n | (qm << 16), h, kv, rel as u32, w, r, gk))?;
        }
        Ok(())
    }

    pub fn to_bf16(&self, s: &Stream, out: DevPtr, x: DevPtr, n: usize) -> Result<()> {
        unsafe { s.launch(&self.to_bf16, blocks(n, 256), 256u32, 0, (out, x, n as u32))? };
        Ok(())
    }
}

/// Dynamic shared memory of inksd_gemm_sw2_{nw} (k-inkm inksdec.rs): 4 stages of (8 nw weight rows + 16 A rows) x 528 B.
const fn gemm_sw2_smem(nw: u32) -> u32 {
    4 * (nw * 8 + 16) * 528
}
