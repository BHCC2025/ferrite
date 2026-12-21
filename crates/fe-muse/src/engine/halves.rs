//! musev: tensor-parallel prompt pieces in two row halves (MUSE_TP_HALVES, on by default with the in-process
//! transport). The rows of a piece are A = 0..h and B = h..n: A runs on the model's stream, B on its own, layer by
//! layer A then B, so A's two collectives of a layer run on the copy engines while B computes the same layer, and
//! B's while A computes the next one. B's attention waits for A's K / V of that layer (an event after A's store).
//!
//! Every row's arithmetic is that of the whole piece: Muse prompt rows are the same bits however a prompt is cut
//! (the W4A16 / W4A4 GEMMs, norms and the activation quantization are per row, and the attention kernels walk each
//! row's own key tiles), so this is a different schedule of the same results. Row-indexed buffers are shared (B at
//! row offset h); B has its own fp4 workspaces and its rows of the bf16 x scratch start at row h too. Both ranks
//! issue the collectives in the same order (A attn, A mlp, B attn, B mlp each layer) on the one transport.
use super::*;
use fe_cuda::Event;

/// pieces from this many rows split into halves
const HALF_MIN: usize = 256;

pub(super) struct Halves {
    s: Stream,
    ws: Workspace,
    act: Workspace,
    /// the model stream's work before the layers (embed, uploads), A's K / V of the current layer, B's last layer
    start: Event,
    kv: Event,
    end: Event,
}

impl Halves {
    /// MUSE_TP_HALVES=0: off (each piece whole, with the o_proj / down early pushes); needs a transport that overlaps
    pub(super) fn from_env(tp: Option<&tp::Tp>) -> Result<Option<Halves>> {
        let Some(t) = tp else { return Ok(None) };
        if !t.comm.overlaps() || std::env::var("MUSE_TP_HALVES").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        Ok(Some(Halves { s: Stream::new()?, ws: Workspace::new(PF_MAX, FF)?, act: Workspace::new(PF_MAX, FF)?,
            start: Event::new_no_timing()?, kv: Event::new_no_timing()?, end: Event::new_no_timing()? }))
    }

    /// the split row of an n-row prompt piece (a multiple of 64), 0: not split
    pub(super) fn split(&self, n: usize) -> usize {
        if n < HALF_MIN { 0 } else { (n / 2).div_ceil(64) * 64 }
    }
}

/// one half's rows and where its work goes
struct Half<'a> {
    r0: usize,
    n: usize,
    s: &'a Stream,
    ws: &'a Workspace,
    act: &'a Workspace,
}

impl Model {
    /// run_layers of a prompt piece in two halves (module doc); embed of all rows first.
    pub(super) unsafe fn run_halves(&self, lp: &Pass, hv: &Halves, h: usize) -> Result<()> {
        let Pass { n, img, .. } = *lp;
        let b = &self.b;
        let s = &self.s;
        unsafe {
            s.launch(&self.f.embed, n as u32, 256, 0, (b.x.ptr(), b.ids.ptr(), self.emb_codes.ptr(), self.emb_sf.ptr(),
                self.emb_s2, 1e-5f32, self.img_buf.ptr(), if img { b.img_map.ptr() } else { DevPtr(0) }))?;
            s.record(&hv.start)?;
            hv.s.wait(&hv.start)?;
            let fuse = std::env::var("MUSE_FUSE").map_or(true, |v| v != "0");
            let ha = Half { r0: 0, n: h, s, ws: &b.ws, act: &b.act };
            let hb = Half { r0: h, n: n - h, s: &hv.s, ws: &hv.ws, act: &hv.act };
            let mut normed = [false; 2];
            for li in 0..self.layers.len() {
                self.half_layer(lp, li, &ha, &mut normed[0], fuse, &hv.kv, true)?;
                self.half_layer(lp, li, &hb, &mut normed[1], fuse, &hv.kv, false)?;
            }
            hv.s.record(&hv.end)?;
            s.wait(&hv.end)?;
        }
        Ok(())
    }

    /// One layer of one half (run_layers' prompt path at a row offset): `first`: half A (records `kv` after its
    /// K / V store), else half B (its attention waits for `kv`).
    unsafe fn half_layer(&self, lp: &Pass, li: usize, h: &Half, normed: &mut bool, fuse: bool, kv: &Event, first: bool)
        -> Result<()> {
        let b = &self.b;
        let (s, r0, n) = (h.s, h.r0, h.n);
        let l = &self.layers[li];
        let nl = self.layers.len();
        let t = self.tp.as_ref().context("halves without tensor parallelism")?;
        let (x, hf, hb, y, yb) = (b.x.at(r0 * D), b.hf.at(r0 * D), b.hb.at(r0 * D), b.y.at(r0 * D), b.yb.at(r0 * D));
        let (qkvg, q, ao) = (b.qkvg.at(r0 * LDQKVG), b.q.at(r0 * NQ * HD), b.ao.at(r0 * NQ * HD));
        let (pos, slot, cs) = (b.pos.at(r0), b.slot.at(r0), b.cs.at(r0 * HD));
        let pos0 = lp.pos0 + r0 as u32;
        let (slot0, sl2) = (lp.slot0, lp.sl2);
        // this half's rows of the bf16 x scratch (fused norms write it; the W4A16 GEMMs read or fill it)
        let xbs = self.pfg.as_ref().map_or(DevPtr(0), |p| p.xb.at(r0 * pfg::PF_K));
        let xbo = if fuse { xbs } else { DevPtr(0) };
        let sliding = is_sliding(li);
        let (ptp, ring, win) = if sliding { (DevPtr(0), RING as u32, WIN) } else { (self.pt.ptr(), 0u32, 0u32) };
        let (nkv, _nq) = t.heads(li);
        unsafe {
            if !*normed {
                s.launch(&self.f.rms, n as u32, 256, 0, (hf, xbo, x, l.w_in.ptr(), 1e-5f32, DevPtr(0)))?;
            }
            *normed = false;
            if nkv > 0 {
                t.qkvg_on(self, s, l, n, hf, qkvg, xbs, xbo != DevPtr(0))?;
                if let (false, Some(g)) = (sliding, &self.kvf4) {
                    let ((kc, ks), (vc, vs)) = (g.split(&l.k), g.split(&l.v));
                    s.launch(&g.qkv, (n as u32, (NQ + 2 * NKV) as u32), 32, 0, (qkvg, q, cs, 0u32, 3.87f32, 1e-5f32, kc, ks,
                        vc, vs, pos, slot, ptp, self.maxp as u32, ring))?;
                    if first { s.record(kv)?; } else { s.wait(kv)?; }
                    match &g.attn_pfs {
                        Some(f) => s.launch(f, (n.div_ceil(PFS_ROWS) as u32, nkv), 32 * PFS_ROWS as u32, PFS_SMEM, (ao, q,
                            qkvg, kc, ks, vc, vs, n as u32, pos0, slot0, win, ptp, self.maxp as u32, ring, sl2))?,
                        None => s.launch(&g.attn_pf, (n.div_ceil(8) as u32, nkv), 256, 2 * TILE_B, (ao, q, qkvg, kc, ks, vc,
                            vs, n as u32, pos0, slot0, win, ptp, self.maxp as u32, ring, sl2))?,
                    }
                } else {
                    s.launch(&self.f.qkv, (n as u32, (NQ + 2 * NKV) as u32), 32, 0, (qkvg, q, cs, sliding as u32, 3.87f32,
                        1e-5f32, l.k.ptr(), l.v.ptr(), pos, slot, ptp, self.maxp as u32, ring))?;
                    if first { s.record(kv)?; } else { s.wait(kv)?; }
                    match &self.f.attn_pfs {
                        Some(f) => s.launch(f, (n.div_ceil(PFS_ROWS) as u32, nkv), 32 * PFS_ROWS as u32, PFS_SMEM, (ao, q,
                            qkvg, l.k.ptr(), l.v.ptr(), n as u32, pos0, slot0, win, ptp, self.maxp as u32, ring, sl2))?,
                        None => s.launch(&self.f.attn_pf, (n.div_ceil(8) as u32, nkv), 256, 4 * TILE_B, (ao, q, qkvg,
                            l.k.ptr(), l.v.ptr(), n as u32, pos0, slot0, win, ptp, self.maxp as u32, ring, sl2))?,
                    }
                }
                self.gemv_f4_on(s, y, D, ao, NQ * HD, n, l.o.codes.ptr(), l.o.sf.ptr(), l.o.ws.ptr(), l.o.n, l.o.k, xbs, false)?;
            }
            t.sum_attn_on(s, y, n, li)?;
            if fuse {
                s.launch(&self.f.par, n as u32, 256, 0, (x, y, DevPtr(0), l.w_pa.ptr(), 1e-8f32, DevPtr(0), hb, l.w_pf.ptr(),
                    1e-5f32))?;
            } else {
                s.launch(&self.f.post_add, n as u32, 256, 0, (x, y, DevPtr(0), l.w_pa.ptr(), 1e-8f32))?;
                s.launch(&self.f.rms, n as u32, 256, 0, (DevPtr(0), hb, x, l.w_pf.ptr(), 1e-5f32, DevPtr(0)))?;
            }
            l.gu.forward_swiglu(&self.fp4, s, h.ws, h.act, hb, D, n, l.down.g)?;
            l.down.gemm(&self.fp4, s, h.act, yb, D, n, None)?;
            t.sum_mlp_on(s, yb, y, n)?;
            if fuse && li + 1 < nl {
                // the next qkvg reads the bf16 x only when muse_pf416 takes it (MUSE_PF_HF=1: hf as well)
                let hfo = if !xbo.is_null() && self.pf_takes_xb(n) { DevPtr(0) } else { hf };
                s.launch(&self.f.par, n as u32, 256, 0, (x, y, DevPtr(0), l.w_ff.ptr(), 1e-8f32, hfo, xbo,
                    self.layers[li + 1].w_in.ptr(), 1e-5f32))?;
                *normed = true;
            } else {
                s.launch(&self.f.post_add, n as u32, 256, 0, (x, y, DevPtr(0), l.w_ff.ptr(), 1e-8f32))?;
            }
            if let Some(d) = self.dfl.as_ref() {
                if let Some(ti) = d.taps.iter().position(|&tt| tt == li) {
                    s.launch(&d.f.cap, (n as u32, (D / 256) as u32), 256, 0, (d.cap.at(ti * D + r0 * 5 * D), (5 * D) as u32, x,
                        D as u32, D as u32))?;
                }
            }
        }
        Ok(())
    }

    /// gemv_f4_raw on stream `s` with an explicit bf16 x scratch `xb` (rows of max k PF_K_MAX): `pre`: xb already
    /// holds x as bf16 (a fused norm wrote it). The same kernels and K split as gemv_f4_raw / gemv_pfg.
    pub(super) unsafe fn gemv_f4_on(&self, s: &Stream, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize,
        codes: DevPtr, sf: DevPtr, ws: DevPtr, n: usize, k: usize, xb: DevPtr, pre: bool) -> Result<()> {
        let mut ks = 1usize;
        let want = gemv_ctas();
        while ks < 8 && n.div_ceil(128 / ks) < want && k % (128 * ks * 2) == 0 {
            ks *= 2;
        }
        unsafe {
            if let Some((xbf, f)) = self.pfg.as_ref().and_then(|p| p.takes(rows, n, k, ks)) {
                if !pre {
                    s.launch(xbf, ((rows * k / 2) as u32).div_ceil(256), 256, 0, (xb, x, ldx as u32, rows as u32, k as u32))?;
                }
                s.launch(f, (rows.div_ceil(64) as u32, (n / 128) as u32), 256, pfg::PF416_SMEM,
                    (y, ldy as u32, xb, rows as u32, k as u32, codes, sf, ws, 1.0f32, (k / ks) as u32))?;
                return Ok(());
            }
            s.launch(&self.f.gemv_f4, (n.div_ceil(128 / ks) as u32, rows.div_ceil(32) as u32), 256, 0,
                (y, ldy as u32, x, ldx as u32, rows as u32, k as u32, codes, sf, ws, n as u32, 1.0f32, ks as u32))?;
        }
        Ok(())
    }
}
