//! The routed experts on this rank through fe-moe's mixed-width layers (one EXL3 width per expert and projection,
//! the Inkling softcapped SwiGLU): gate / up are the rank's output columns, down its input rows, out the rank's f32
//! partial (summed over the ranks by the caller). Weights are loaded once and stay on the device.
use crate::weights::Loader;
use anyhow::{ensure, Context, Result};
use fe_cuda::{DevPtr, Stream};
use fe_exl3::linear::Dtype;
use fe_moe::{Act, ExpertWidth, MoeLayer, MoePromptWorkspace, MoeShape, MoeWorkspace};

/// The experts' activation rounding: the HF reference's (bf16 gate, up and activation; default) or all f32
/// (INKS_MOE_ACT=f32). The KL against the oracle decides between them.
pub fn act_bf16() -> bool {
    std::env::var("INKS_MOE_ACT").map(|v| v != "f32").unwrap_or(true)
}

pub struct Moe {
    pub k: fe_moe::Kernels,
    /// per layer (None: not loaded)
    pub layers: Vec<Option<MoeLayer>>,
    ws: Option<MoeWorkspace>,
    pws: Option<MoePromptWorkspace>,
    max_rows: u32,
}

impl Moe {
    pub fn new(layers: usize, max_rows: usize) -> Result<Moe> {
        Ok(Moe { k: fe_moe::Kernels::load()?, layers: (0..layers).map(|_| None).collect(), ws: None, pws: None, max_rows: max_rows as u32 })
    }

    /// Load layer `l`'s 384 experts (this rank's slices).
    pub fn load(&mut self, ld: &Loader, l: usize) -> Result<()> {
        let t = &ld.c.text;
        let shape = MoeShape { experts: t.experts as u32, topk: t.topk as u32, dims: t.hidden as u32, width: (t.inter / ld.world) as u32, bits: 0,
            act: Act::Softcap { gate: t.gate_softcap as f32, up: t.up_softcap as f32, bf16: act_bf16() } };
        let code = |e: usize, p: &str| -> Result<u32> {
            let w = ld.st.info(&format!("model.llm.layers.{l}.mlp.experts.{e}.{p}.trellis"))?.shape[2];
            let c = fe_exl3::format::code_from_tile_i16(w).with_context(|| format!("layer {l} expert {e} {p}: {w} int16 a tile"))?;
            Ok(fe_exl3::format::k2(c))
        };
        let widths: Vec<ExpertWidth> = (0..t.experts)
            .map(|e| -> Result<ExpertWidth> {
                let (g, u) = (code(e, "gate_proj")?, code(e, "up_proj")?);
                ensure!(g == u, "layer {l} expert {e}: gate and up at different widths");
                Ok(ExpertWidth { gu: g, down: code(e, "down_proj")? })
            })
            .collect::<Result<_>>()?;
        let mut layer = MoeLayer::new_mixed(shape, &widths)?;
        for e in 0..t.experts {
            let p = format!("model.llm.layers.{l}.mlp.experts.{e}.");
            let (g, _) = ld.exl3_tensor(&format!("{p}gate_proj"))?;
            let (u, _) = ld.exl3_tensor(&format!("{p}up_proj"))?;
            let (d, _) = ld.exl3_tensor(&format!("{p}down_proj"))?;
            layer.set_expert(e as u32, &g, &u, &d)?;
        }
        ensure!(layer.missing() == 0, "layer {l}: {} experts missing", layer.missing());
        if self.ws.is_none() {
            self.ws = Some(MoeWorkspace::new(&layer, self.max_rows.min(fe_moe::ROUTE_MAX / t.topk as u32))?);
            // the prompt workspace always (a prefill of a few rows takes the prompt path too)
            self.pws = Some(MoePromptWorkspace::new(&layer, self.max_rows.max(1))?);
        }
        self.layers[l] = Some(layer);
        Ok(())
    }

    /// `forward` with the f32 partial written into the TP2 exchange's send slot (fe-fabric `Fabric::presend`); the
    /// caller finishes it with `presend_sum_f32` (the same bits as `forward` + the reduce).
    #[allow(clippy::too_many_arguments)]
    /// The router pick (k-moe moe_route_pick: inks_router_pick's arithmetic, ids / wts written) and the grouped experts in
    /// one route launch: out f32 [rows][hidden] partial (or into the RoCE send slot with `presend`). logits f32
    /// [rows][experts], bias f32 [experts].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_logits(&self, s: &Stream, l: usize, xm: DevPtr, hidden: usize, logits: DevPtr, bias: DevPtr, route_scale: f32,
        ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize, presend: Option<&fe_exl3::linear::Presend>) -> Result<()> {
        let layer = self.layers[l].as_ref().with_context(|| format!("MoE layer {l} not loaded"))?;
        layer.forward_from_logits(&self.k, s, xm, Dtype::Bf16, hidden as u32, logits, bias, route_scale, ids, wts, out, rows as u32,
            self.ws.as_ref().context("MoE workspace")?, presend)?;
        Ok(())
    }

    pub fn forward_presend(&self, s: &Stream, l: usize, xm: DevPtr, hidden: usize, ids: DevPtr, wts: DevPtr, rows: usize,
        p: &fe_exl3::linear::Presend) -> Result<()> {
        let layer = self.layers[l].as_ref().with_context(|| format!("MoE layer {l} not loaded"))?;
        layer.forward_presend(&self.k, s, xm, Dtype::Bf16, hidden as u32, ids, wts, rows as u32, self.ws.as_ref().context("MoE workspace")?, p)?;
        Ok(())
    }

    pub fn drop_layer(&mut self, l: usize) {
        self.layers[l] = None;
    }

    /// `forward` on one path whatever the row count: the prompt path (prefill) or the grouped decode path, chunked to the
    /// workspaces; rows keep their bits however they are batched within the family.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_family(&self, s: &Stream, l: usize, xm: DevPtr, hidden: usize, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize,
        prefill: bool) -> Result<()> {
        let layer = self.layers[l].as_ref().with_context(|| format!("MoE layer {l} not loaded"))?;
        let topk = layer.shape.topk as usize;
        let (step, pws) = if prefill {
            let p = self.pws.as_ref().context("MoE prompt workspace (cap above FE_PROMPT_ROWS)")?;
            (p.max_rows as usize, Some(p))
        } else {
            ((fe_moe::ROUTE_MAX as usize / topk).min(self.ws.as_ref().context("MoE workspace")?.max_rows as usize), None)
        };
        let mut r0 = 0;
        while r0 < rows {
            let n = step.min(rows - r0);
            let (x, i, w, o) = (xm.add::<u16>(r0 * hidden), ids.add::<i32>(r0 * topk), wts.add::<f32>(r0 * topk), out.add::<f32>(r0 * hidden));
            match pws {
                Some(p) => layer.forward_prompt(&self.k, s, x, Dtype::Bf16, hidden as u32, i, w, o, n as u32, p)?,
                None => layer.forward(&self.k, s, x, Dtype::Bf16, hidden as u32, i, w, o, n as u32, self.ws.as_ref().unwrap())?,
            }
            r0 += n;
        }
        Ok(())
    }

    /// out f32 [rows][hidden] = this rank's partial; ids i32 / wts f32 [rows][topk] (weights include route_scale).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, s: &Stream, l: usize, xm: DevPtr, hidden: usize, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize) -> Result<()> {
        let layer = self.layers[l].as_ref().with_context(|| format!("MoE layer {l} not loaded"))?;
        layer.forward_rows(&self.k, s, xm, Dtype::Bf16, hidden as u32, ids, wts, out, rows as u32, self.ws.as_ref().context("MoE workspace")?,
            self.pws.as_ref())?;
        Ok(())
    }
}
