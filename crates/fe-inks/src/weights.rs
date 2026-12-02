//! One rank's weights of a layer (and of the embedding / final norm / head), read from the E255 pack through the
//! tensor map and the split: bf16 tensors as the rank's slice, EXL3 linears as fe-exl3 `Linear`s.
use crate::config::InksConfig;
use crate::map::{self, Entry};
use crate::plan::{self, How};
use crate::split::{self, Split};
use crate::st::{MultiSt, TensorInfo};
use anyhow::{bail, ensure, Context, Result};
use fe_cuda::{DevPtr, DeviceBuffer};
use fe_exl3::linear::Linear;
use fe_exl3::Exl3Tensor;

pub type Buf = DeviceBuffer<u8>;

/// Reads this rank's part of any tensor of the pack.
pub struct Loader<'a> {
    pub c: &'a InksConfig,
    pub st: &'a MultiSt,
    pub rank: usize,
    pub world: usize,
    head_rows: usize,
}

fn le_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn le_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

impl<'a> Loader<'a> {
    pub fn new(c: &'a InksConfig, st: &'a MultiSt, rank: usize, world: usize) -> Result<Self> {
        c.require_exl3()?;
        ensure!(rank < world && world <= 2, "rank {rank} of {world}");
        let head_rows = st.info("model.llm.unembed_q.svh")?.shape[0];
        Ok(Loader { c, st, rank, world, head_rows })
    }

    fn entry(&self, name: &str) -> Result<(Entry, &'a TensorInfo)> {
        let info = self.st.info(name)?;
        let en = map::classify(self.c, name, info).with_context(|| name.to_string())?;
        ensure!(en.dtype == info.dtype && en.shape == info.shape, "{name}: stored {:?} {:?}, expected {:?} {:?}", info.dtype, info.shape,
            en.dtype, en.shape);
        Ok((en, info))
    }

    /// The rank's bytes of `name` (its slice, or the whole tensor), as stored.
    pub fn bytes(&self, name: &str) -> Result<Vec<u8>> {
        let (en, info) = self.entry(name)?;
        let p = plan::piece(self.c, name, info, &en, self.head_rows, self.rank, self.world)?;
        if p.how == How::Skip {
            bail!("{name}: not held by rank {}", self.rank);
        }
        self.st.read_spans(name, &p.spans)
    }

    pub fn dev(&self, name: &str) -> Result<Buf> {
        Ok(Buf::from_slice(&self.bytes(name)?)?)
    }

    pub fn has(&self, name: &str) -> bool {
        self.st.has(name)
    }

    /// The rank's slice of the EXL3 linear `base` (read whole, sliced by fe-exl3, which checks the 128 cuts).
    pub fn exl3_tensor(&self, base: &str) -> Result<(Exl3Tensor, Split)> {
        let tr = self.st.info(&format!("{base}.trellis"))?;
        ensure!(tr.shape.len() == 3, "{base}: trellis {:?}", tr.shape);
        let w = tr.shape[2];
        // fe-exl3 width code: K for 1..8 bits, 10 K + 5 for K + 0.5 (1.5 / 2.5 / 3.5)
        let Some(code) = fe_exl3::format::code_from_tile_i16(w) else { bail!("{base}: {w} int16 a tile is not an EXL3 width fe-exl3 decodes") };
        let (k, n) = (tr.shape[0] * 16, tr.shape[1] * 16);
        let mul = le_u32(&self.st.read(&format!("{base}.mul1"))?);
        ensure!(mul == [fe_exl3::format::MUL1], "{base}: codebook is not mul1 ({mul:?})");
        let t = Exl3Tensor {
            name: base.to_string(),
            k,
            n,
            bits: code,
            trellis: le_u32(&self.st.read(&format!("{base}.trellis"))?),
            suh: le_u16(&self.st.read(&format!("{base}.suh"))?),
            svh: le_u16(&self.st.read(&format!("{base}.svh"))?),
        };
        ensure!(t.suh.len() == k && t.svh.len() == n && t.trellis.len() == k / 16 * n / 16 * t.tile_words(), "{base}: suh {} svh {} trellis {} for {k}x{n} code {code}",
            t.suh.len(), t.svh.len(), t.trellis.len());
        let sp = split::inkling_small_split(&self.c.text, base, k, n, self.rank, self.world)?;
        Ok((t.split(&sp)?, sp))
    }

    pub fn linear(&self, kern: &fe_exl3::gpu::Kernels, base: &str, blocks: u32) -> Result<Linear> {
        let (t, _) = self.exl3_tensor(base)?;
        Linear::new(kern, fe_exl3::gpu::DeviceExl3::upload_strips(&t)?, blocks)
    }
}

/// The attention projections of a layer on this rank.
pub enum AttnLin {
    /// sliding: one GEMV, y = [q (hl x 128) | gate (hl x 128) | k (kl x 128) | v (kl x 128)]
    Fused(Linear),
    /// full attention: [q | gate] on the q input, k and v on their own inputs
    Split { qg: Linear, k: Linear, v: Linear },
}

/// K / V short convolution weights of a layer (this rank's channels).
pub enum KvConv {
    /// sliding: [c][4] each
    Static { k: Buf, v: Buf },
    /// full attention: static [4][c] and the dynamic-tap projections [kl x 4][hidden]
    Dyn { kstat: Buf, vstat: Buf, kwp: Buf, vwp: Buf },
}

pub struct LayerW {
    pub l: usize,
    pub global: bool,
    pub attn: AttnLin,
    pub wo: Linear,
    /// [hl x 16][hidden]
    pub wr: Buf,
    /// [hl][hidden]
    pub sink: Buf,
    /// [hl][128], [hl][16]
    pub qscale: Buf,
    pub rscale: Buf,
    /// [16][rel_extent]
    pub proj: Buf,
    pub kv: KvConv,
    /// sliding: [attn_norm]; full: [q, k, v input norms]
    pub norms: Vec<Buf>,
    /// [hidden][4] each
    pub aconv: Buf,
    pub mconv: Buf,
    pub mlp_norm: Buf,
    /// bf16 [experts][hidden], f32 [experts]
    pub router: Buf,
    pub rbias: Buf,
    /// f32 [nq][hidden] (None on layer 0)
    pub attn_q: Option<Buf>,
    /// f32 [hidden]
    pub mlp_q: Buf,
}

impl LayerW {
    pub fn load(ld: &Loader, kern: &fe_exl3::gpu::Kernels, blocks: u32, l: usize) -> Result<LayerW> {
        let t = &ld.c.text;
        ensure!(l < t.layers, "layer {l}");
        let global = t.is_global(l);
        let p = format!("model.llm.layers.{l}.");
        let g = |n: &str| ld.dev(&format!("{p}{n}"));
        let attn = if global {
            AttnLin::Split { qg: ld.linear(kern, &format!("{p}attn.wqg"), blocks)?, k: ld.linear(kern, &format!("{p}attn.wk"), blocks)?,
                v: ld.linear(kern, &format!("{p}attn.wv"), blocks)? }
        } else {
            AttnLin::Fused(ld.linear(kern, &format!("{p}attn.wqgkv"), blocks)?)
        };
        let kv = if global {
            KvConv::Dyn { kstat: g("attn.k_sconv.static_w")?, vstat: g("attn.v_sconv.static_w")?, kwp: g("attn.k_sconv.weight_proj")?,
                vwp: g("attn.v_sconv.weight_proj")? }
        } else {
            KvConv::Static { k: g("attn.k_sconv.weight")?, v: g("attn.v_sconv.weight")? }
        };
        let norms = if global {
            vec![g("q_input_norm.weight")?, g("k_input_norm.weight")?, g("v_input_norm.weight")?]
        } else {
            vec![g("attn_norm.weight")?]
        };
        let attn_q = if l > 0 { Some(ld.dev(&format!("model.llm.attn_res.attn_queries.{}", l - 1))?) } else { None };
        Ok(LayerW {
            l,
            global,
            attn,
            wo: ld.linear(kern, &format!("{p}attn.wo"), blocks)?,
            wr: g("attn.wr_du.weight")?,
            sink: g("attn.attn_sink_proj.weight")?,
            qscale: g("attn.q_l2_clip.scale")?,
            rscale: g("attn.rel_l2_clip.scale")?,
            proj: g("attn.rel_logits_proj.proj")?,
            kv,
            norms,
            aconv: g("attn_sconv.weight")?,
            mconv: g("mlp_sconv.weight")?,
            mlp_norm: g("mlp_norm.weight")?,
            router: g("mlp.gate.weight")?,
            rbias: g("mlp.gate.bias")?,
            attn_q,
            mlp_q: ld.dev(&format!("model.llm.attn_res.mlp_queries.{l}"))?,
        })
    }

    /// Every EXL3 linear of the layer (for the workspace size).
    pub fn linears(&self) -> Vec<&Linear> {
        let mut v = vec![&self.wo];
        match &self.attn {
            AttnLin::Fused(f) => v.push(f),
            AttnLin::Split { qg, k, v: vv } => v.extend([qg, k, vv]),
        }
        v
    }
}

/// Embedding (read row by row on the host), its norm, the final norm and the output query.
pub struct Globals {
    pub embed_norm: Buf,
    pub norm: Buf,
    /// f32 [hidden]
    pub out_q: Buf,
}

impl Globals {
    pub fn load(ld: &Loader) -> Result<Globals> {
        Ok(Globals {
            embed_norm: ld.dev("model.llm.embed_norm.weight")?,
            norm: ld.dev("model.llm.norm.weight")?,
            out_q: ld.dev("model.llm.attn_res.output_query")?,
        })
    }
}

/// Embedding rows of `ids` (bf16 bits [ids][hidden]) read from the pack.
pub fn embed_rows(ld: &Loader, ids: &[u32]) -> Result<Vec<u16>> {
    let info = ld.st.info("model.llm.embed.weight")?;
    let (v, h) = (info.shape[0], info.shape[1]);
    let mut out = Vec::with_capacity(ids.len() * h);
    for &id in ids {
        ensure!((id as usize) < v, "token {id} of {v}");
        let row = ld.st.read_spans("model.llm.embed.weight", &[crate::st::Span::range(id as u64 * h as u64 * 2, h as u64 * 2)])?;
        out.extend(le_u16(&row));
    }
    Ok(out)
}

pub fn ptr(b: &Buf) -> DevPtr {
    b.ptr()
}
