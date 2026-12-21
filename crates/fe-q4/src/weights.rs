//! Loading the ModelOpt checkpoint onto the card: bf16 linears (stacked where the input is shared), small vectors as
//! f32 (RMSNorm weights with the +1 of Qwen4MoeTextRMSNorm folded in), NVFP4 experts packed per layer, the FP8 PLE table.
use anyhow::{bail, ensure, Context, Result};
use fe_cuda::{DevPtr, DeviceBuffer, HostBuffer};
use fe_fp4::st::Checkpoint;
use rayon::prelude::*;

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Raw bf16 values of a tensor.
pub fn read_bf16(ck: &Checkpoint, name: &str) -> Result<Vec<u16>> {
    let t = ck.get(name)?;
    ensure!(t.dtype == "BF16", "{name}: expected BF16, got {}", t.dtype);
    let b = ck.read(name)?;
    Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

/// A tensor as f32 (BF16 / F32 / F16).
pub fn read_f32(ck: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    let t = ck.get(name)?;
    let b = ck.read(name)?;
    Ok(match t.dtype.as_str() {
        "BF16" => b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        d => bail!("{name}: dtype {d} not readable as f32"),
    })
}

pub fn read_i64(ck: &Checkpoint, name: &str) -> Result<Vec<i64>> {
    let t = ck.get(name)?;
    ensure!(t.dtype == "I64", "{name}: expected I64, got {}", t.dtype);
    Ok(ck.read(name)?.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

/// f32 vector on the card; `plus1` folds Qwen4MoeTextRMSNorm's (1 + w).
pub fn vecf(ck: &Checkpoint, name: &str, plus1: bool) -> Result<DeviceBuffer<f32>> {
    let mut v = read_f32(ck, name)?;
    if plus1 {
        for x in v.iter_mut() {
            *x += 1.0;
        }
    }
    Ok(DeviceBuffer::from_slice(&v)?)
}

/// A bf16 linear y = W x, W [n][k] row-major on the card (rows padded to 64 with zeros).
pub struct Lin {
    pub w: DeviceBuffer<u16>,
    pub k: usize,
    pub n: usize,
}

impl Lin {
    /// Stack the rows of several bf16 tensors with the same k (or the given row ranges of them).
    pub fn stacked(ck: &Checkpoint, parts: &[(&str, Option<(usize, usize)>)]) -> Result<Lin> {
        let mut k = 0;
        let mut rows: Vec<u16> = vec![];
        let mut n = 0;
        for (i, (name, range)) in parts.iter().enumerate() {
            let t = ck.get(name)?;
            ensure!(t.shape.len() == 2, "{name}: not a matrix {:?}", t.shape);
            if i == 0 {
                k = t.shape[1];
            }
            ensure!(t.shape[1] == k, "{name}: k {} != {k}", t.shape[1]);
            let v = read_bf16(ck, name)?;
            let (a, b) = range.unwrap_or((0, t.shape[0]));
            rows.extend_from_slice(&v[a * k..b * k]);
            n += b - a;
        }
        rows.resize(n.next_multiple_of(64) * k, 0);
        Ok(Lin { w: DeviceBuffer::from_slice(&rows)?, k, n })
    }
    pub fn one(ck: &Checkpoint, name: &str) -> Result<Lin> {
        Self::stacked(ck, &[(name, None)])
    }
    /// Columns a .. b of a matrix (tensor parallel: the input slice of an out projection); k = b - a.
    pub fn cols(ck: &Checkpoint, name: &str, a: usize, b: usize) -> Result<Lin> {
        let t = ck.get(name)?;
        ensure!(t.shape.len() == 2 && a < b && b <= t.shape[1], "{name}: columns {a}..{b} of {:?}", t.shape);
        let (n, k0) = (t.shape[0], t.shape[1]);
        let v = read_bf16(ck, name)?;
        let k = b - a;
        let mut rows: Vec<u16> = Vec::with_capacity(n.next_multiple_of(64) * k);
        for r in 0..n {
            rows.extend_from_slice(&v[r * k0 + a..r * k0 + b]);
        }
        rows.resize(n.next_multiple_of(64) * k, 0);
        Ok(Lin { w: DeviceBuffer::from_slice(&rows)?, k, n })
    }
    pub fn bytes(&self) -> usize {
        self.w.bytes()
    }
}

/// NVFP4 routed experts of one layer, packed.
pub struct Experts {
    pub gu_c: DeviceBuffer<u8>,
    pub gu_s: DeviceBuffer<u8>,
    pub dn_c: DeviceBuffer<u8>,
    pub dn_s: DeviceBuffer<u8>,
    pub gs_gu: DeviceBuffer<f32>,
    pub gs_dn: DeviceBuffer<f32>,
    pub in_gu: DeviceBuffer<f32>,
    pub in_dn: DeviceBuffer<f32>,
    /// host copies of the scalars (for checks / the fast path)
    pub h_gs_gu: Vec<f32>,
    pub h_gs_dn: Vec<f32>,
    pub h_in_gu: Vec<f32>,
    pub h_in_dn: Vec<f32>,
    /// prompt kind (grouped tensor-core GEMMs): the weight scales in fe-fp4's tiled layout per expert and the
    /// per-column alphas (in * weight_scale_2); None when Q4_PF_MOE=0
    pub pf: Option<ExpertsPf>,
    /// Q4_RESIDENT (Recipe B): only a subset of the experts is on the card, in slots 0..n (every array above is
    /// slot-indexed). h_emap [256]: expert -> slot, or 1024 + expert for one computed on the CPU; empty = all on the
    /// card. emap is its device copy and in_gu_full the gate|up input scales by expert id (the route kernel's quant).
    pub h_emap: Vec<i32>,
    pub emap: Option<DeviceBuffer<i32>>,
    pub in_gu_full: Option<DeviceBuffer<f32>>,
}

pub struct ExpertsPf {
    pub gu_st: DeviceBuffer<u8>,
    pub dn_st: DeviceBuffer<u8>,
    pub alpha_gu: DeviceBuffer<f32>,
    pub alpha_dn: DeviceBuffer<f32>,
}

/// Row-major e4m3 scales [rows][kb] -> fe-fp4's tiled layout (rows % 128 == 0, kb % 8 == 0).
pub fn tile_scales(src: &[u8], rows: usize, kb: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * kb];
    for r in 0..rows {
        for b in 0..kb {
            out[((r >> 7) * (kb >> 3) + (b >> 3)) * 1024 + (r & 127) * 8 + (b & 7)] = src[r * kb + b];
        }
    }
    out
}

impl Experts {
    /// `res`: the experts to put on the card (Q4_RESIDENT), in slot order; None = all `ne`.
    pub fn load(ck: &Checkpoint, pre: &str, ne: usize, d: usize, f: usize, res: Option<&[usize]>) -> Result<Experts> {
        // per expert: gate codes [f][d/2], up codes, gate scales [f][d/16], up scales, down codes [d][f/2], down scales [d][f/16]
        struct One {
            gu_c: Vec<u8>,
            gu_s: Vec<u8>,
            dn_c: Vec<u8>,
            dn_s: Vec<u8>,
            gs: [f32; 3],
            ins: [f32; 3],
            pf: Option<(Vec<u8>, Vec<u8>)>,
        }
        let list: Vec<usize> = res.map_or_else(|| (0..ne).collect(), |r| r.to_vec());
        ensure!(!list.is_empty() && list.iter().all(|&e| e < ne), "{pre}: resident experts {list:?}");
        let nr = list.len();
        let ones: Vec<One> = list.par_iter().map(|&e| -> Result<One> {
            let p = |m: &str, s: &str| format!("{pre}.{e}.{m}.{s}");
            let mut gu_c = ck.read(&p("gate_proj", "weight"))?;
            gu_c.extend_from_slice(&ck.read(&p("up_proj", "weight"))?);
            let mut gu_s = ck.read(&p("gate_proj", "weight_scale"))?;
            gu_s.extend_from_slice(&ck.read(&p("up_proj", "weight_scale"))?);
            let dn_c = ck.read(&p("down_proj", "weight"))?;
            let dn_s = ck.read(&p("down_proj", "weight_scale"))?;
            ensure!(gu_c.len() == 2 * f * d / 2 && gu_s.len() == 2 * f * d / 16 && dn_c.len() == d * f / 2
                && dn_s.len() == d * f / 16, "{pre}.{e}: unexpected NVFP4 sizes");
            let gs = [ck.scalar(&p("gate_proj", "weight_scale_2"))?, ck.scalar(&p("up_proj", "weight_scale_2"))?,
                ck.scalar(&p("down_proj", "weight_scale_2"))?];
            let ins = [ck.scalar(&p("gate_proj", "input_scale"))?, ck.scalar(&p("up_proj", "input_scale"))?,
                ck.scalar(&p("down_proj", "input_scale"))?];
            let pf = if std::env::var("Q4_PF_MOE").map_or(true, |v| v != "0") {
                Some((tile_scales(&gu_s, 2 * f, d / 16), tile_scales(&dn_s, d, f / 16)))
            } else {
                None
            };
            Ok(One { gu_c, gu_s, dn_c, dn_s, gs, ins, pf })
        }).collect::<Result<Vec<_>>>().with_context(|| format!("experts of {pre}"))?;
        let cat = |g: &dyn Fn(&One) -> &Vec<u8>| -> Result<DeviceBuffer<u8>> {
            let n: usize = ones.iter().map(|o| g(o).len()).sum();
            let buf = DeviceBuffer::<u8>::alloc(n)?;
            let mut off = 0;
            for o in &ones {
                let v = g(o);
                fe_cuda::memcpy_htod(buf.ptr().byte_add(off), v)?;
                off += v.len();
            }
            Ok(buf)
        };
        let gu_c = cat(&|o| &o.gu_c)?;
        let gu_s = cat(&|o| &o.gu_s)?;
        let dn_c = cat(&|o| &o.dn_c)?;
        let dn_s = cat(&|o| &o.dn_s)?;
        let h_gs_gu: Vec<f32> = ones.iter().flat_map(|o| [o.gs[0], o.gs[1]]).collect();
        let h_gs_dn: Vec<f32> = ones.iter().map(|o| o.gs[2]).collect();
        // gate and up share one activation quant: the larger input_scale (fe-fp4 / vLLM / SGLang w13 convention);
        // Q4_EXPERT_INSCALE=gate|up|max picks (for reference comparisons)
        let mode = std::env::var("Q4_EXPERT_INSCALE").unwrap_or_else(|_| "max".into());
        let h_in_gu: Vec<f32> = ones.iter().map(|o| match mode.as_str() {
            "gate" => o.ins[0],
            "up" => o.ins[1],
            _ => o.ins[0].max(o.ins[1]),
        }).collect();
        let h_in_dn: Vec<f32> = ones.iter().map(|o| o.ins[2]).collect();
        let (h_emap, emap, in_gu_full) = if res.is_some() {
            let mut hm: Vec<i32> = (0..ne).map(|e| 1024 + e as i32).collect();
            for (s, &e) in list.iter().enumerate() {
                hm[e] = s as i32;
            }
            let full: Vec<f32> = (0..ne).map(|e| -> Result<f32> {
                let (g, u) = (ck.scalar(&format!("{pre}.{e}.gate_proj.input_scale"))?, ck.scalar(&format!("{pre}.{e}.up_proj.input_scale"))?);
                Ok(match mode.as_str() { "gate" => g, "up" => u, _ => g.max(u) })
            }).collect::<Result<_>>()?;
            (hm.clone(), Some(DeviceBuffer::from_slice(&hm)?), Some(DeviceBuffer::from_slice(&full)?))
        } else {
            (vec![], None, None)
        };
        let pf = if ones[0].pf.is_some() {
            let mut agu = vec![0f32; nr * 2 * f];
            let mut adn = vec![0f32; nr * d];
            for e in 0..nr {
                for j in 0..2 * f {
                    agu[e * 2 * f + j] = h_in_gu[e] * h_gs_gu[e * 2 + (j >= f) as usize];
                }
                for j in 0..d {
                    adn[e * d + j] = h_in_dn[e] * h_gs_dn[e];
                }
            }
            Some(ExpertsPf {
                gu_st: cat(&|o| &o.pf.as_ref().unwrap().0)?,
                dn_st: cat(&|o| &o.pf.as_ref().unwrap().1)?,
                alpha_gu: DeviceBuffer::from_slice(&agu)?,
                alpha_dn: DeviceBuffer::from_slice(&adn)?,
            })
        } else {
            None
        };
        Ok(Experts {
            pf, h_emap, emap, in_gu_full,
            gu_c, gu_s, dn_c, dn_s,
            gs_gu: DeviceBuffer::from_slice(&h_gs_gu)?,
            gs_dn: DeviceBuffer::from_slice(&h_gs_dn)?,
            in_gu: DeviceBuffer::from_slice(&h_in_gu)?,
            in_dn: DeviceBuffer::from_slice(&h_in_dn)?,
            h_gs_gu, h_gs_dn, h_in_gu, h_in_dn,
        })
    }
    pub fn bytes(&self) -> usize {
        self.gu_c.bytes() + self.gu_s.bytes() + self.dn_c.bytes() + self.dn_s.bytes()
            + self.pf.as_ref().map_or(0, |p| p.gu_st.bytes() + p.dn_st.bytes() + p.alpha_gu.bytes() + p.alpha_dn.bytes())
    }
}

/// A row table kept in host RAM (Q4_PLE_HOST / Q4_EMBED_HOST): the CPU gathers the rows a step needs into a
/// pinned, mapped staging buffer and the unchanged device kernel reads them from there with ids 0, 1, 2, .. (iota,
/// pinned too), so the rows reach the card over PCIe and the result has the same bits as a table on the card. Both
/// pinned buffers are portable: any card of the process can read them.
pub struct HostRows {
    /// shared between the Models of one process that read the same table (Q4_TP ranks: one PLE copy, not one a rank)
    pub tab: std::sync::Arc<Vec<u8>>,
    /// bytes a row
    pub rb: usize,
    stage: HostBuffer<u8>,
    iota: HostBuffer<u32>,
}

impl HostRows {
    pub fn new(tab: impl Into<std::sync::Arc<Vec<u8>>>, rb: usize, max_rows: usize) -> Result<HostRows> {
        let tab = tab.into();
        let mut iota = HostBuffer::<u32>::alloc(max_rows)?;
        for (i, v) in iota.as_mut_slice().iter_mut().enumerate() {
            *v = i as u32;
        }
        Ok(HostRows { tab, rb, stage: HostBuffer::alloc(max_rows * rb)?, iota })
    }
    pub fn max_rows(&self) -> usize {
        self.iota.len()
    }
    /// Gather rows `idx` into the staging buffer; returns (table, ids) for the device gather kernel.
    /// Safety: no kernel may still read the staging buffer (the callers sync their stream first).
    pub unsafe fn gather(&self, idx: &[u32]) -> Result<(DevPtr, DevPtr)> {
        ensure!(idx.len() <= self.iota.len(), "host rows: {} rows > staging {}", idx.len(), self.iota.len());
        let rb = self.rb;
        let dst = self.stage.as_ptr() as usize;
        let tab = &self.tab;
        let one = |(i, &r): (usize, &u32)| {
            let src = &tab[r as usize * rb..(r as usize + 1) * rb];
            std::ptr::copy_nonoverlapping(src.as_ptr(), (dst as *mut u8).add(i * rb), rb);
        };
        if idx.len() * rb >= 1 << 20 {
            idx.par_iter().enumerate().for_each(one);
        } else {
            idx.iter().enumerate().for_each(one);
        }
        Ok((self.stage.dev(), self.iota.dev()))
    }
}

/// The token embedding [vocab][d] bf16: on the card, or in host RAM (Q4_EMBED_HOST=1, 1 GB less on the card).
pub enum TokEmbed {
    Dev(DeviceBuffer<u16>),
    Host(HostRows),
}

impl TokEmbed {
    pub fn load(v: Vec<u16>, d: usize, max_rows: usize, host: bool) -> Result<TokEmbed> {
        if host || std::env::var("Q4_EMBED_HOST").map_or(false, |v| v != "0") {
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            eprintln!("q4: token embedding in host RAM ({:.2} GB)", b.len() as f64 / 1e9);
            Ok(TokEmbed::Host(HostRows::new(b, d * 2, max_rows)?))
        } else {
            Ok(TokEmbed::Dev(DeviceBuffer::from_slice(&v)?))
        }
    }
    /// card bytes
    pub fn bytes(&self) -> usize {
        match self {
            TokEmbed::Dev(b) => b.bytes(),
            TokEmbed::Host(_) => 0,
        }
    }
    /// (table, ids) for q4_embed over `toks`; `dev_ids` is a device buffer the ids may be uploaded to (card table).
    /// Safety: the stream that will read them is idle (callers sync first).
    pub unsafe fn src(&self, toks: &[u32], dev_ids: DevPtr) -> Result<(DevPtr, DevPtr)> {
        match self {
            TokEmbed::Dev(b) => {
                fe_cuda::memcpy_htod(dev_ids, toks)?;
                Ok((b.ptr(), dev_ids))
            }
            TokEmbed::Host(h) => h.gather(toks),
        }
    }
}

/// The PLE n-gram table: the 128 FP8 shards concatenated ([rows][dd] e4m3) + its scale. On the card, or in host RAM
/// with a CPU row gather (Q4_PLE_HOST=1: ~20 GB less on the card, 16 x 128 B over PCIe a token).
pub struct PleTable {
    pub buf: DeviceBuffer<u8>,
    pub host: Option<HostRows>,
    pub rows: usize,
    pub dd: usize,
    pub scale: f32,
}

impl PleTable {
    /// `max_idx`: most rows one gather may ask for (host mode staging: rows_max x heads).
    pub fn load(ck: &Checkpoint, pre: &str, max_idx: usize) -> Result<PleTable> {
        let mut shards = vec![];
        let mut i = 0;
        while ck.has(&format!("{pre}.shard_{i}.weight")) {
            shards.push(format!("{pre}.shard_{i}.weight"));
            i += 1;
        }
        ensure!(!shards.is_empty(), "{pre}: no shards");
        let t0 = ck.get(&shards[0])?;
        ensure!(t0.dtype == "F8_E4M3" && t0.shape.len() == 2, "{}: {} {:?}", shards[0], t0.dtype, t0.shape);
        let dd = t0.shape[1];
        let rows: usize = shards.iter().map(|s| ck.get(s).map(|t| t.shape[0]).unwrap_or(0)).sum();
        let on_host = std::env::var("Q4_PLE_HOST").map_or(false, |v| v != "0");
        let (buf, host) = if on_host {
            // one host copy a process (Q4_TP ranks load the same table at once: the first reads it, the others wait and
            // share it); kept while a Model holds it
            static SHARED: std::sync::Mutex<Option<(String, std::sync::Weak<Vec<u8>>)>> = std::sync::Mutex::new(None);
            let key = format!("{}|{pre}|{rows}x{dd}", ck.dir.display());
            let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
            let tab = match g.as_ref().filter(|(k, _)| *k == key).and_then(|(_, w)| w.upgrade()) {
                Some(t) => t,
                None => {
                    let mut tab = Vec::with_capacity(rows * dd);
                    for s in &shards {
                        tab.extend_from_slice(&ck.read(s)?);
                    }
                    ensure!(tab.len() == rows * dd, "PLE table size");
                    let t = std::sync::Arc::new(tab);
                    *g = Some((key, std::sync::Arc::downgrade(&t)));
                    t
                }
            };
            drop(g);
            (DeviceBuffer::<u8>::alloc(1)?, Some(HostRows::new(tab, dd, max_idx)?))
        } else {
            let buf = DeviceBuffer::<u8>::alloc(rows * dd)?;
            let mut off = 0usize;
            for s in &shards {
                let v = ck.read(s)?;
                fe_cuda::memcpy_htod(buf.ptr().byte_add(off), &v)?;
                off += v.len();
            }
            ensure!(off == rows * dd, "PLE table size");
            (buf, None)
        };
        // the reference implementation keeps it as a bf16 buffer: round the fp32 checkpoint value
        let scale = bf16_to_f32(fe_fp4::format::f32_to_bf16(ck.scalar(&format!("{pre}.weight_scale"))?));
        Ok(PleTable { buf, host, rows, dd, scale })
    }
    pub fn ptr(&self) -> DevPtr {
        self.buf.ptr()
    }
}
