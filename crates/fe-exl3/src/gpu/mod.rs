//! GPU side: the k-exl3 module, device tensors, launch wrappers (over fe-cuda).

pub mod pdl;

use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};

use crate::cpu::Layout;
use crate::format::Exl3Tensor;
use crate::st::Checkpoint;
use crate::{Error, Result};

/// The k-exl3 cubin for sm_121a.
pub static K_EXL3_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_exl3.cubin"));

/// Device pointers of one EXL3 tensor: trellis u32 words, suh fp16 [k], svh fp16 [n].
#[derive(Clone, Copy, Debug)]
pub struct Exl3View {
    pub k: u32,
    pub n: u32,
    /// the width code (crate::format: K, or 10 K for 1.5 / 2.5 / 3.5)
    pub bits: u32,
    pub trellis: DevPtr,
    pub suh: DevPtr,
    pub svh: DevPtr,
    /// trellis in the strips layout [n/128][k/16][8][tw] (decode GEMV only) instead of the stored one
    pub strips: bool,
}

impl Exl3View {
    /// (words between k steps, words between 128-column blocks) of the trellis layout.
    pub fn strides(&self) -> (u32, u32) {
        let tw = crate::format::tile_words_of(self.bits) as u32;
        if self.strips { (8 * tw, self.k / 16 * 8 * tw) } else { (self.n / 16 * tw, 8 * tw) }
    }
}

/// An EXL3 tensor uploaded to device memory (owns its buffers).
pub struct DeviceExl3 {
    pub name: String,
    pub trellis: DeviceBuffer<u32>,
    pub suh: DeviceBuffer<u16>,
    pub svh: DeviceBuffer<u16>,
    pub view: Exl3View,
}

impl DeviceExl3 {
    /// Upload in the stored layout (what reconstruct reads).
    pub fn upload(t: &Exl3Tensor) -> Result<Self> {
        Self::upload_as(t, false)
    }

    /// Upload for the decode GEMV: strips layout.
    pub fn upload_strips(t: &Exl3Tensor) -> Result<Self> {
        Self::upload_as(t, true)
    }

    pub fn upload_as(t: &Exl3Tensor, strips: bool) -> Result<Self> {
        let trellis = if strips { DeviceBuffer::from_slice(&t.strips())? } else { DeviceBuffer::from_slice(&t.trellis)? };
        let suh = DeviceBuffer::from_slice(&t.suh)?;
        let svh = DeviceBuffer::from_slice(&t.svh)?;
        let view = Exl3View {
            k: t.k as u32,
            n: t.n as u32,
            bits: t.bits,
            trellis: trellis.ptr(),
            suh: suh.ptr(),
            svh: svh.ptr(),
            strips,
        };
        Ok(Self { name: t.name.clone(), trellis, suh, svh, view })
    }

    pub fn load(ck: &Checkpoint, base: &str) -> Result<Self> {
        Self::upload(&Exl3Tensor::load(ck, base)?)
    }
}

/// The k-exl3 module loaded into the current context.
pub struct Kernels {
    pub module: Module,
    pub recon_hat_f32: Function,
    pub recon_hat_f16: Function,
    pub had_rows: Function,
    pub had_cols_bf16: Function,
    pub rot_in: Function,
    /// exl3_pgemm_b{bits} (prompt GEMM), indexed by the width code (crate::format)
    pub pgemm: Vec<Option<Function>>,
    /// the prompt GEMM forms' dynamic smem (PGEMM_SMEM, or PGEMM_SMEM_R for the weight-ring forms, FE_PGEMM_RING=1)
    pub pgemm_smem: u32,
}

/// The prompt GEMM's dynamic shared memory (k-exl3 prompt.rs PGEMM_SMEM).
pub const PGEMM_SMEM: u32 = 64 * 136 * 4;
/// The weight-ring prompt tiles' dynamic shared memory (k-exl3 ptile.rs PGEMM_SMEM_R): A ring + 4 ring stages + barriers.
pub const PGEMM_SMEM_R: u32 = 3 * 128 * 32 * 2 + 4 * (2 * 8 * 8 * 6 * 4) + 64;
/// The cp.async weight-ring tiles' dynamic shared memory (k-exl3 ptile.rs PGEMM_SMEM_C): 4 activation + 4 weight stages.
pub const PGEMM_SMEM_C: u32 = 4 * 128 * 32 * 2 + 4 * (2 * 8 * 8 * 6 * 4);

impl Kernels {
    /// Load the embedded cubin (or the file named by FE_EXL3_CUBIN, for kernel experiments).
    pub fn load() -> Result<Self> {
        let module = match std::env::var("FE_EXL3_CUBIN") {
            Ok(path) => Module::load(&std::fs::read(&path)?)?,
            Err(_) => Module::load(K_EXL3_CUBIN)?,
        };
        Ok(Self {
            recon_hat_f32: module.function("exl3_recon_hat_f32")?,
            recon_hat_f16: module.function("exl3_recon_hat_f16")?,
            had_rows: module.function("exl3_had_rows")?,
            had_cols_bf16: module.function("exl3_had_cols_bf16")?,
            rot_in: module.function("exl3_rot_in")?,
            pgemm: {
                let mut v = Vec::new();
                for bits in 0..=35u32 {
                    // exl3_pgemm_b{2,3,4,5,6,8} (k-exl3 prompt.rs), and for 1 bit and the half widths (codes 1, 15, 25,
                    // 35) the flushed, one-chain and cp.async-ring forms only (the TMA ring settings take exl3_pgemmc)
                    let new = matches!(bits, 1 | 15 | 25 | 35);
                    // the one-chain forms by default (exl3_pgemmc_*: 128 registers, two blocks a SM, 1.5-2x faster; fp32
                    // error 2-5e-5 of rms); FE_PGEMM_FLUSH=1: the flushed forms (2-8e-6, the GEMV's level)
                    // FE_PGEMM_RING=1: the one-chain forms with the TMA weight ring, 2: with the cp.async weight ring (up to
                    // 6 bits; 8 keeps exl3_pgemmc)
                    // default 2 (w11b2: the attention prompt GEMMs 2-22 % faster, bitwise)
                    let ring = std::env::var("FE_PGEMM_RING").unwrap_or_else(|_| "2".into());
                    let pre = if std::env::var("FE_PGEMM_FLUSH").is_ok_and(|v| v == "1") {
                        "exl3_pgemm"
                    } else if ring == "1" && bits <= 6 && !new {
                        "exl3_pgemmcr"
                    } else if ring == "3" && bits == 5 {
                        "exl3_pgemmcrw"
                    } else if ring == "2" && (bits <= 6 || new) {
                        "exl3_pgemmcc"
                    } else {
                        "exl3_pgemmc"
                    };
                    let f = if matches!(bits, 2..=6 | 8) || new { Some(module.function(&format!("{pre}_b{bits}"))?) } else { None };
                    if let Some(f) = &f {
                        f.set_max_dynamic_smem(PGEMM_SMEM.max(PGEMM_SMEM_R).max(PGEMM_SMEM_C))?;
                    }
                    v.push(f);
                }
                v
            },
            pgemm_smem: match std::env::var("FE_PGEMM_RING").as_deref() {
                Ok("1") | Ok("3") => PGEMM_SMEM_R,
                Ok("0") => PGEMM_SMEM,
                _ => PGEMM_SMEM_C,
            },
            module,
        })
    }

    /// f32 scratch bytes for a single full-width reconstruct pass; any smaller scratch of at least
    /// `k * 128 * 4` bytes works too (columns are done in slices).
    pub fn recon_scratch_bytes(w: &Exl3View) -> usize {
        w.k as usize * w.n as usize * 4
    }

    /// Original-basis W as bf16 into `out` (k * n elements; [k][n] for Layout::KN, [n][k] HF layout for NK).
    /// `scratch`: f32 workspace of `scratch_bytes` (>= k * 128 * 4). Asynchronous on `s`.
    pub fn reconstruct_bf16(
        &self,
        s: &Stream,
        w: &Exl3View,
        out: DevPtr,
        layout: Layout,
        scratch: DevPtr,
        scratch_bytes: usize,
    ) -> Result<()> {
        let (k, n) = (w.k as usize, w.n as usize);
        if k % 128 != 0 || n % 128 != 0 || w.strips {
            return Err(Error::msg(format!("reconstruct_bf16: {k}x{n} not 128-aligned or strips layout")));
        }
        let max_ns = (scratch_bytes / (k * 4)) / 128 * 128;
        if max_ns == 0 {
            return Err(Error::msg(format!("reconstruct_bf16: scratch {scratch_bytes} < {}", k * 128 * 4)));
        }
        let (ld, nk) = match layout {
            Layout::KN => (n as u32, 0u32),
            Layout::NK => (k as u32, 1u32),
        };
        let mut n0 = 0;
        while n0 < n {
            let ns = max_ns.min(n - n0);
            let (ns32, n032, k32) = (ns as u32, n0 as u32, k as u32);
            unsafe {
                s.launch(
                    &self.recon_hat_f32,
                    (ns32 / 128, k32 / 16),
                    256,
                    0,
                    (scratch, w.trellis, w.n / 16, n032 / 16, ns32, w.bits),
                )?;
                s.launch(&self.had_rows, (ns32 / 128, k32), 32, 0, (scratch, ns32, w.svh, n032))?;
                s.launch(
                    &self.had_cols_bf16,
                    (ns32 / 32, k32 / 128),
                    128,
                    0,
                    (scratch, out, ns32, w.suh, n032, ld, nk),
                )?;
            }
            n0 += ns;
        }
        Ok(())
    }

    /// Rotated-basis W_hat as fp16 [k][n] (exllamav3's `reconstruct`). Asynchronous on `s`.
    pub fn reconstruct_hat_f16(&self, s: &Stream, w: &Exl3View, out: DevPtr) -> Result<()> {
        unsafe {
            s.launch(&self.recon_hat_f16, (w.n / 128, w.k / 16), 256, 0, (out, w.trellis, w.n / 16, 0u32, w.n, w.bits))?;
        }
        Ok(())
    }

    /// bf16 weights of an in-memory tensor (e.g. a tensor-parallel slice): uploads it in the stored layout,
    /// reconstructs into a new buffer (k * n elements in `layout`), frees the trellis. Synchronizes `s`.
    pub fn tensor_bf16(&self, s: &Stream, t: &Exl3Tensor, layout: Layout, scratch: &DeviceBuffer<f32>) -> Result<DeviceBuffer<u16>> {
        let d = DeviceExl3::upload(t)?;
        let out = DeviceBuffer::<u16>::alloc(t.k * t.n)?;
        self.reconstruct_bf16(s, &d.view, out.ptr(), layout, scratch.ptr(), scratch.bytes())?;
        s.sync()?;
        Ok(out)
    }

    /// Model-load convenience: read `base` from the checkpoint, reconstruct it into a new bf16 device buffer
    /// (k * n elements in `layout`), drop the trellis. Synchronizes `s`. Returns (weight, k, n).
    pub fn load_bf16(
        &self,
        s: &Stream,
        ck: &Checkpoint,
        base: &str,
        layout: Layout,
        scratch: &DeviceBuffer<f32>,
    ) -> Result<(DeviceBuffer<u16>, usize, usize)> {
        let d = DeviceExl3::load(ck, base)?;
        let (k, n) = (d.view.k as usize, d.view.n as usize);
        let out = DeviceBuffer::<u16>::alloc(k * n)?;
        self.reconstruct_bf16(s, &d.view, out.ptr(), layout, scratch.ptr(), scratch.bytes())?;
        s.sync()?;
        Ok((out, k, n))
    }
}
