//! a prompt forward in two row halves, so that on tensor parallel one half's exchange (the o_proj and MLP
//! sums over fe-fabric, on a second, high-priority stream) runs under the other half's compute. The halves are the
//! same per-row work as the one-pass loop in `forward` (every prompt kernel's result for a row does not depend on the
//! other rows: per-row activation scales, the same K split, attention blocks of 8 rows from a half boundary that is a
//! multiple of 128), so the bits are the same. The exchanges keep one order (attention A, B, then MLP A, B, layer by
//! layer) on one stream on both ranks. On by default with tensor parallel over a transport without overlap (fe-fabric;
//! the in-process transport has engine/halves.rs instead). Both ranks must agree: MUSE_PF_SPLIT=0 on both turns it
//! off; MUSE_PF_SPLIT=1 on one card runs the halves one after the other (a bit check, no gain).
use super::*;
use fe_cuda::Event;

/// the fewest prompt rows split (each half then has at least 128)
const SPLIT_MIN: usize = 256;

pub struct Split {
    c: Stream,
    /// 0: compute -> exchange hand-off; 1, 2: half A / B's attention sum done; 3, 4: their MLP sum done
    ev: Vec<Event>,
}

impl Split {
    /// MUSE_PF_SPLIT on this rank; tensor parallel: rank 0's choice, sent to the others at load (their exchanges must
    /// be the same, so a follower started without the variable still matches)
    pub(super) fn agree(tp: Option<&mut tp::Tp>) -> Result<Option<Split>> {
        let mine = std::env::var("MUSE_PF_SPLIT").map_or(tp.as_ref().is_some_and(|t| !t.comm.overlaps()), |v| v != "0");
        let on = match tp {
            None => mine,
            Some(t) if t.rank == 0 => {
                t.comm.send(&[mine as u8])?;
                mine
            }
            Some(t) => {
                let b = t.comm.recv()?;
                ensure!(b.len() == 1 && b[0] <= 1, "muse tp: rank 0's prompt split flag ({} bytes)", b.len());
                b[0] == 1
            }
        };
        if !on {
            return Ok(None);
        }
        let mut ev = Vec::with_capacity(5);
        for _ in 0..5 {
            ev.push(Event::new_no_timing()?);
        }
        Ok(Some(Split { c: Stream::new_high()?, ev }))
    }
}

impl Model {
    /// whether a prompt forward of n rows runs in halves
    pub(super) fn split_takes(&self, n: usize) -> bool {
        self.split.is_some() && n >= SPLIT_MIN
    }

    /// The layers of a prompt forward of n rows (one slot, positions pos0.., the fused kernels on; `forward` has
    /// embedded them into x) in two halves; ends with x after the last layer, like the one-pass loop.
    pub(super) unsafe fn layers_split(&self, n: usize, pos0: u32, slot0: u32, xbo: DevPtr, sl2: f32) -> Result<()> {
        let sp = self.split.as_ref().context("layers_split without Split")?;
        let (b, s) = (&self.b, &self.s);
        let h = n / 2 / 128 * 128;
        let halves = [(0usize, h), (h, n - h)];
        let tp = self.tp.as_ref();
        let xb = |r0: usize| if xbo.is_null() { DevPtr(0) } else { xbo.byte_add(r0 * D * 2) };
        // the MLP output: bf16 yb, or (tensor parallel) the f32 sum of every rank's yb in y, or (MUSE_SUM16)
        // that sum as bf16 in place in yb; the attention output: f32 y, or (tensor parallel, MUSE_SUM16) its sum as
        // bf16 in yb. Per half, as the last exchange of that kind took it (m16 / a16).
        let mut m16 = [false; 2];
        let mut a16 = [false; 2];
        let ym = |r0: usize, h16: bool| if tp.is_some() && !h16 { (b.y.at(r0 * D), DevPtr(0)) } else { (DevPtr(0), b.yb.at(r0 * D)) };
        let nl = self.layers.len();
        // the end of layer li for rows r0..: the drafter's capture of x when li is one of its taps
        let cap = |li: usize, r0: usize, nr: usize| -> Result<()> {
            if let Some(d) = self.dfl.as_ref() {
                if let Some(t) = d.taps.iter().position(|&t| t == li) {
                    unsafe {
                        s.launch(&d.f.cap, (nr as u32, (D / 256) as u32), 256, 0, (d.cap.at(r0 * 5 * D + t * D), (5 * D) as u32,
                            b.x.at(r0 * D), D as u32, D as u32))?;
                    }
                }
            }
            Ok(())
        };
        let hand = |k: usize| -> Result<()> {
            s.record(&sp.ev[0])?;
            sp.c.wait(&sp.ev[0])?;
            let _ = k;
            Ok(())
        };
        unsafe {
            for (li, l) in self.layers.iter().enumerate() {
                let sliding = is_sliding(li);
                let (ptp, ring, win) = if sliding { (DevPtr(0), RING as u32, WIN) } else { (self.pt.ptr(), 0u32, 0u32) };
                let (nkv, _nq) = tp.map_or((NKV as u32, NQ as u32), |t| t.heads(li));
                for (hi, &(r0, nr)) in halves.iter().enumerate() {
                    if li == 0 {
                        s.launch(&self.f.rms, nr as u32, 256, 0, (b.hf.at(r0 * D), xb(r0), b.x.at(r0 * D), l.w_in.ptr(),
                            1e-5f32, DevPtr(0)))?;
                    } else {
                        // layer li - 1's end for these rows: its MLP sum, post_add and this layer's input norm
                        if tp.is_some() {
                            s.wait(&sp.ev[3 + hi])?;
                        }
                        let lp = &self.layers[li - 1];
                        let hfo = if !xbo.is_null() && self.pf_takes_xb(nr) { DevPtr(0) } else { b.hf.at(r0 * D) };
                        let (yf, ybm) = ym(r0, m16[hi]);
                        s.launch(&self.f.par, nr as u32, 256, 0, (b.x.at(r0 * D), yf, ybm, lp.w_ff.ptr(), 1e-8f32,
                            hfo, xb(r0), l.w_in.ptr(), 1e-5f32))?;
                        cap(li - 1, r0, nr)?;
                    }
                    if nkv > 0 {
                        let qg = b.qkvg.at(r0 * LDQKVG);
                        self.hf_xb.set(xb(r0));
                        self.hf_src.set(b.hf.at(r0 * D));
                        if let Some(t) = tp {
                            t.qkvg_rows(self, l, r0, nr, true)?;
                        } else {
                            self.gemv_f4(qg, LDQKVG, b.hf.at(r0 * D), D, nr, &l.qkvg)?;
                        }
                        self.hf_xb.set(DevPtr(0));
                        self.hf_src.set(DevPtr(0));
                        let (q, cs, ao) = (b.q.at(r0 * NQ * HD), b.cs.at(r0 * HD), b.ao.at(r0 * NQ * HD));
                        let (pp, sl) = (b.pos.at(r0), b.slot.at(r0));
                        let p0 = pos0 + r0 as u32;
                        if let (false, Some(g)) = (sliding, &self.kvf4) {
                            let ((kc, ks), (vc, vs)) = (g.split(&l.k), g.split(&l.v));
                            s.launch(&g.qkv, (nr as u32, (NQ + 2 * NKV) as u32), 32, 0, (qg, q, cs, 0u32, 3.87f32, 1e-5f32,
                                kc, ks, vc, vs, pp, sl, ptp, self.maxp as u32, ring))?;
                            s.launch(&g.attn_pf, (nr.div_ceil(8) as u32, nkv), 256, 2 * TILE_B, (ao, q, qg, kc, ks, vc, vs,
                                nr as u32, p0, slot0, win, ptp, self.maxp as u32, ring, sl2))?;
                        } else {
                            s.launch(&self.f.qkv, (nr as u32, (NQ + 2 * NKV) as u32), 32, 0, (qg, q, cs, sliding as u32,
                                3.87f32, 1e-5f32, l.k.ptr(), l.v.ptr(), pp, sl, ptp, self.maxp as u32, ring))?;
                            if let Some(f) = &self.f.attn_pfs {
                                s.launch(f, (nr.div_ceil(PFS_ROWS) as u32, nkv), 32 * PFS_ROWS as u32, PFS_SMEM, (ao, q, qg,
                                    l.k.ptr(), l.v.ptr(), nr as u32, p0, slot0, win, ptp, self.maxp as u32, ring, sl2))?;
                            } else {
                                s.launch(&self.f.attn_pf, (nr.div_ceil(8) as u32, nkv), 256, 4 * TILE_B, (ao, q, qg, l.k.ptr(),
                                    l.v.ptr(), nr as u32, p0, slot0, win, ptp, self.maxp as u32, ring, sl2))?;
                            }
                        }
                        self.gemv_f4(b.y.at(r0 * D), D, ao, NQ * HD, nr, &l.o)?;
                    }
                    if let Some(t) = tp {
                        hand(0)?;
                        a16[hi] = t.sum_attn_rows16(self, &sp.c, r0, nr, li)?;
                        if !a16[hi] {
                            t.sum_attn_rows(self, &sp.c, r0, nr, li)?;
                        }
                        sp.c.record(&sp.ev[1 + hi])?;
                    }
                }
                for (hi, &(r0, nr)) in halves.iter().enumerate() {
                    if tp.is_some() {
                        s.wait(&sp.ev[1 + hi])?;
                    }
                    let (yfa, yba) = if a16[hi] { (DevPtr(0), b.yb.at(r0 * D)) } else { (b.y.at(r0 * D), DevPtr(0)) };
                    s.launch(&self.f.par, nr as u32, 256, 0, (b.x.at(r0 * D), yfa, yba, l.w_pa.ptr(), 1e-8f32,
                        DevPtr(0), b.hb.at(r0 * D), l.w_pf.ptr(), 1e-5f32))?;
                    l.gu.forward_swiglu(&self.fp4, s, &b.ws, &b.act, b.hb.at(r0 * D), D, nr, l.down.g)?;
                    l.down.gemm(&self.fp4, s, &b.act, b.yb.at(r0 * D), D, nr, None)?;
                    if let Some(t) = tp {
                        hand(1)?;
                        m16[hi] = t.sum_mlp_rows16(self, &sp.c, r0, nr)?;
                        if !m16[hi] {
                            t.sum_mlp_rows(self, &sp.c, r0, nr)?;
                        }
                        sp.c.record(&sp.ev[3 + hi])?;
                    }
                }
            }
            let ll = &self.layers[nl - 1];
            for (hi, &(r0, nr)) in halves.iter().enumerate() {
                if tp.is_some() {
                    s.wait(&sp.ev[3 + hi])?;
                }
                let (yf, ybm) = ym(r0, m16[hi]);
                s.launch(&self.f.post_add, nr as u32, 256, 0, (b.x.at(r0 * D), yf, ybm, ll.w_ff.ptr(), 1e-8f32))?;
                cap(nl - 1, r0, nr)?;
            }
        }
        Ok(())
    }
}
