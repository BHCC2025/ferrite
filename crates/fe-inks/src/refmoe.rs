//! Reference MoE (checks, not speed): each routed expert's three EXL3 tensors (this rank's slices) are decoded to
//! bf16 on the GPU and run as plain GEMMs over the rows routed to it, in the HF reference's order (experts
//! ascending, gate / up rounded to bf16, the Inkling SwiGLU rounded to bf16, down rounded to bf16, then weighted and
//! summed in f32). Every width fe-exl3 decodes (1-8 bits and 1.5 / 2.5 / 3.5).
use crate::kern::Kern;
use crate::weights::Loader;
use anyhow::{ensure, Result};
use fe_cuda::{memcpy_dtoh, memcpy_htod, DevPtr, DeviceBuffer, Stream};
use fe_exl3::cpu::Layout;

pub struct RefMoe {
    k: Kern,
    xk: fe_exl3::gpu::Kernels,
    scratch: DeviceBuffer<f32>,
    xg: DeviceBuffer<u16>,
    g: DeviceBuffer<u16>,
    u: DeviceBuffer<u16>,
    a: DeviceBuffer<u16>,
    y: DeviceBuffer<u16>,
    tok: DeviceBuffer<i32>,
    w: DeviceBuffer<f32>,
    cap: usize,
}

impl RefMoe {
    pub fn new(hidden: usize, inter_rank: usize, cap: usize) -> Result<RefMoe> {
        Ok(RefMoe {
            k: Kern::load()?,
            xk: fe_exl3::gpu::Kernels::load()?,
            scratch: DeviceBuffer::alloc(hidden * inter_rank)?,
            xg: DeviceBuffer::alloc(cap * hidden)?,
            g: DeviceBuffer::alloc(cap * inter_rank)?,
            u: DeviceBuffer::alloc(cap * inter_rank)?,
            a: DeviceBuffer::alloc(cap * inter_rank)?,
            y: DeviceBuffer::alloc(cap * hidden)?,
            tok: DeviceBuffer::alloc(cap)?,
            w: DeviceBuffer::alloc(cap)?,
            cap,
        })
    }

    /// out f32 [rows][hidden] = this rank's partial of the routed experts of layer `l`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, ld: &Loader, s: &Stream, l: usize, xm: DevPtr, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize) -> Result<()> {
        let t = &ld.c.text;
        ensure!(rows <= self.cap, "{rows} rows");
        let (d, f, topk) = (t.hidden, t.inter / ld.world, t.topk);
        s.sync()?;
        let mut hid = vec![0i32; rows * topk];
        let mut hw = vec![0f32; rows * topk];
        memcpy_dtoh(&mut hid, ids)?;
        memcpy_dtoh(&mut hw, wts)?;
        memcpy_htod(out, &vec![0f32; rows * d])?;
        let mut by: Vec<Vec<(i32, f32)>> = vec![Vec::new(); t.experts];
        for r in 0..rows {
            for j in 0..topk {
                let e = hid[r * topk + j];
                ensure!((0..t.experts as i32).contains(&e), "row {r}: expert {e}");
                by[e as usize].push((r as i32, hw[r * topk + j]));
            }
        }
        for (e, list) in by.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let n = list.len();
            let p = format!("model.llm.layers.{l}.mlp.experts.{e}.");
            let bf = |name: &str| -> Result<DeviceBuffer<u16>> {
                let (tt, _) = ld.exl3_tensor(&format!("{p}{name}"))?;
                self.xk.tensor_bf16(s, &tt, Layout::NK, &self.scratch)
            };
            let (wg, wu, wd) = (bf("gate_proj")?, bf("up_proj")?, bf("down_proj")?);
            memcpy_htod(self.tok.ptr(), &list.iter().map(|x| x.0).collect::<Vec<_>>())?;
            memcpy_htod(self.w.ptr(), &list.iter().map(|x| x.1).collect::<Vec<_>>())?;
            let k = &self.k;
            k.gather(s, self.xg.ptr(), xm, d, self.tok.ptr(), d, n)?;
            k.gemm(s, self.g.ptr(), f, false, self.xg.ptr(), d, wg.ptr(), n, f, d)?;
            k.gemm(s, self.u.ptr(), f, false, self.xg.ptr(), d, wu.ptr(), n, f, d)?;
            k.act(s, self.a.ptr(), self.g.ptr(), self.u.ptr(), n * f, t.gate_softcap as f32, t.up_softcap as f32)?;
            k.gemm(s, self.y.ptr(), d, false, self.a.ptr(), f, wd.ptr(), n, d, f)?;
            k.scatter_add(s, out, self.y.ptr(), self.tok.ptr(), self.w.ptr(), d, n)?;
            s.sync()?;
        }
        Ok(())
    }
}
