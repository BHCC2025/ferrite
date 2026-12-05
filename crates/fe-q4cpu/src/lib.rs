//! Qwen4-35B-A3B NVFP4 routed experts on the CPU (Recipe B: one 16 GB card + system RAM).
//!
//! W4A4 with the GPU kernels' semantics (k-q4f moe.rs): x -> bf16 -> NVFP4 with the expert's static input scale
//! (max of gate / up), exact block dots, lane sums in GPU order, h = t * in * weight_scale_2, bf16 gate / up, act,
//! act -> bf16 -> NVFP4 with the down input scale, down. Each expert is stored once, node-local, in the layout of
//! [`pack`]; one core computes a whole expert for all its rows ([`kern::expert_rows`]).
pub mod kern;
pub mod numa;
pub mod pack;
pub mod pool;
pub mod quant;
pub mod st;

use anyhow::Result;

/// Checkpoint tensors of one expert: (gate codes, gate scales, up codes, up scales, down codes, down scales,
/// gs [gate, up, down], input scales [gate, up, down]).
pub struct ExpertSrc<'a> {
    pub g_c: &'a [u8],
    pub g_s: &'a [u8],
    pub u_c: &'a [u8],
    pub u_s: &'a [u8],
    pub d_c: &'a [u8],
    pub d_s: &'a [u8],
    pub gs: [f32; 3],
    pub ins: [f32; 3],
}

pub fn expert_src<'a>(ck: &'a st::Checkpoint, layer: usize, e: usize) -> Result<ExpertSrc<'a>> {
    let p = |proj: &str, t: &str| format!("model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.{t}");
    Ok(ExpertSrc {
        g_c: ck.bytes(&p("gate_proj", "weight"))?,
        g_s: ck.bytes(&p("gate_proj", "weight_scale"))?,
        u_c: ck.bytes(&p("up_proj", "weight"))?,
        u_s: ck.bytes(&p("up_proj", "weight_scale"))?,
        d_c: ck.bytes(&p("down_proj", "weight"))?,
        d_s: ck.bytes(&p("down_proj", "weight_scale"))?,
        gs: [ck.scalar(&p("gate_proj", "weight_scale_2"))?, ck.scalar(&p("up_proj", "weight_scale_2"))?,
            ck.scalar(&p("down_proj", "weight_scale_2"))?],
        ins: [ck.scalar(&p("gate_proj", "input_scale"))?, ck.scalar(&p("up_proj", "input_scale"))?,
            ck.scalar(&p("down_proj", "input_scale"))?],
    })
}

/// Pack one expert into `dst` (EXPERT_BYTES, node-local memory) with the device rcp function.
pub fn make_expert(src: &ExpertSrc, dst: &mut [u8], rcp: &mut dyn FnMut(f32) -> f32) -> kern::ExpertCpu {
    pack::pack_expert(src.g_c, src.g_s, src.u_c, src.u_s, src.d_c, src.d_s, dst);
    let in_gu = src.ins[0].max(src.ins[1]);
    let in_dn = src.ins[2];
    kern::ExpertCpu {
        w: dst.as_ptr(),
        al_g: in_gu * src.gs[0],
        al_u: in_gu * src.gs[1],
        al_d: in_dn * src.gs[2],
        rc_gu: quant::Rcp::new(in_gu, rcp),
        rc_dn: quant::Rcp::new(in_dn, rcp),
    }
}
