//! `LinearGroup`: several `Linear`s of one bit width and warp count (v8 plans) in two launches: one rotation of
//! every member's input (`exl3_rot_many`) and one GEMV grid holding every member's programs (`exl3_ggemv8_*`), or,
//! for up to `fuse_rows` rows, one launch of the fused-rotation GEMV (`exl3_ggemv8r_*`: each program rotates its
//! K split's slice of its member's rows into shared memory first). Either way each member's bits equal its own
//! `Linear::forward` (the same program, plan and block index; the fused GEMV's mma inputs are the fp16 values the
//! rotation kernel would have written).
//!
//! The members' inputs and outputs are fixed at construction (descriptors in device memory; graph-friendly). Inputs
//! may be strided (`x_stride`, e.g. a wo_a group's 4096 columns of a [rows][4 x 4096] attention output) or move
//! with the call's row count (`x_mstride`: member input at x + rows * x_mstride, e.g. a [groups][rows][4096] output);
//! outputs may be strided (`y_ld`, e.g. the wo_a groups' 1024 columns each of one [rows][4 x 1024] buffer):
//! ```ignore
//! let g = LinearGroup::new(&kern, &[
//!     Member::new(&wq_a, x, Dtype::Bf16, q_lat, Dtype::Bf16),
//!     Member::new(&wkv, x, Dtype::Bf16, kv, Dtype::Bf16),
//! ], 64)?;
//! g.forward(&kern, &stream, rows)?;
//! ```
//! In the fused launch, programs of one member may still be reading the inputs while another member's programs
//! write: no output may overlap any member's input.
//!
//! Each member runs fe-exl3's `Linear` GEMV (the port of TensorFold's EXL3 linear, itself after exllamav3, MIT); see
//! NOTICE.

use fe_cuda::{DevPtr, DeviceBuffer, Function, Stream};

use crate::gpu::Kernels;
use crate::linear::{Dtype, Linear, Plan};
use crate::{Error, Result};

pub struct Member<'a> {
    pub lin: &'a Linear,
    pub x: DevPtr,
    pub x_dtype: Dtype,
    /// elements between input rows (0: the linear's k, a contiguous input)
    pub x_stride: u32,
    /// elements the input moves per row of the call (input = x + rows * x_mstride; 0: fixed)
    pub x_mstride: u32,
    pub y: DevPtr,
    pub y_dtype: Dtype,
    /// elements between output rows (0: the linear's n, a contiguous output)
    pub y_ld: u32,
}

impl<'a> Member<'a> {
    /// A contiguous input [rows][k] and output [rows][n].
    pub fn new(lin: &'a Linear, x: DevPtr, x_dtype: Dtype, y: DevPtr, y_dtype: Dtype) -> Self {
        Self { lin, x, x_dtype, x_stride: 0, x_mstride: 0, y, y_dtype, y_ld: 0 }
    }

    pub fn x_stride(mut self, s: u32) -> Self {
        self.x_stride = s;
        self
    }

    pub fn x_mstride(mut self, s: u32) -> Self {
        self.x_mstride = s;
        self
    }

    pub fn y_ld(mut self, l: u32) -> Self {
        self.y_ld = l;
        self
    }
}

/// k-exl3 group.rs `Desc` (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Desc {
    x: u64,
    suh: u64,
    xh: u64,
    trellis: u64,
    svh: u64,
    y: u64,
    z: u64,
    counters: u64,
    n: u32,
    k: u32,
    sk: u32,
    y_mode: u32,
    x_f32: u32,
    prog0: u32,
    stride_k: u32,
    stride_nb: u32,
    x_stride: u32,
    y_ld: u32,
    x_mstride: u32,
    _pad: u32,
}

pub struct LinearGroup {
    pub names: Vec<String>,
    pub bits: u32,
    pub wk: u32,
    pub max_rows: u32,
    /// calls of up to this many rows take the fused-rotation launch (FE_GROUP_FUSE_ROWS; 0 when a member has no
    /// fused form)
    pub fuse_rows: u32,
    nlin: u32,
    kmax: u32,
    programs: u32,
    desc: DeviceBuffer<u8>,
    rot: Function,
    /// the forms for 1..8, 9..16, 17..24, 25..32 (and 49+), 33..40, 41..48 rows
    gemv: [Function; 6],
    /// the fused-rotation GEMV and the widest member's rotated-row words (k / sk / 2 + 4)
    gemv_r: Option<(Function, u32)>,
    // the members' workspace: rotated inputs, split partials, counters (zero at rest)
    _xh: DeviceBuffer<u16>,
    _z: DeviceBuffer<f32>,
    _counters: DeviceBuffer<u32>,
}

/// The default `fuse_rows`: FE_GROUP_FUSE_ROWS (0 = never fuse), else 6. exl3-groupcheck, a TP2 rank's DS-V4.1
/// groups, us a call L2-cold, rotation + GEMV -> fused: wq_a + wkv + compressor wkv / wgate 50.4 -> 47.1 (1 row), 49.7
/// -> 48.2 (4), 54.4 -> 49.9 (6), 52.2 -> 55.8 (8); the four wo_a groups 55.6 -> 57.2 (1), 57.0 -> 56.6 (4), 57.0 ->
/// 59.0 (6), 58.0 -> 61.1 (8); wq_a + wkv (layers 0 / 1) 2-6 rows 1.5-3.7 faster, 8 rows 3.2-4.6 slower.
pub fn default_fuse_rows() -> u32 {
    std::env::var("FE_GROUP_FUSE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(6).min(8)
}

impl LinearGroup {
    pub fn new(kern: &Kernels, members: &[Member], max_rows: u32) -> Result<Self> {
        let first = members.first().ok_or_else(|| Error::msg("LinearGroup: no members"))?.lin;
        let (bits, wk) = (first.bits, first.plan.wk);
        for m in members {
            let l = m.lin;
            if l.bits != bits || l.plan.wk != wk || !matches!(l.plan.ver, 8 | 9) || !l.view.strips {
                return Err(Error::msg(format!(
                    "LinearGroup: {} ({} bits, plan {:?}) does not group with {} ({bits} bits, {wk} warps, v8, strips)",
                    l.name, l.bits, l.plan, first.name
                )));
            }
            if matches!(m.y_dtype, Dtype::Bf16Add | Dtype::F32Add) && m.y == m.x {
                return Err(Error::msg(format!("LinearGroup: {} adds into its own input", l.name)));
            }
            if m.y_ld != 0 && m.y_ld < l.n {
                return Err(Error::msg(format!("LinearGroup: {} y_ld {} < n {}", l.name, m.y_ld, l.n)));
            }
        }
        let flag = |d: Dtype| match d {
            Dtype::Bf16 => 0u32,
            Dtype::F32 => 1,
            Dtype::Bf16Add => 2,
            Dtype::F32Add => 3,
        };
        let kmax = members.iter().map(|m| m.lin.k).max().unwrap();
        let passes = max_rows.div_ceil(8);
        let mut xh_len = 0usize;
        let mut z_len = 0usize;
        let mut cnt_len = 0usize;
        for m in members {
            xh_len += (max_rows * m.lin.k) as usize;
            if m.lin.plan.sk > 1 {
                z_len += (m.lin.plan.sk * max_rows * m.lin.n) as usize;
            }
            cnt_len += (passes * (m.lin.n / 128)) as usize;
        }
        let xh = DeviceBuffer::<u16>::alloc(xh_len.max(1))?;
        let z = DeviceBuffer::<f32>::alloc(z_len.max(4))?;
        let counters = DeviceBuffer::<u32>::zeroed(cnt_len.max(1))?;
        let (mut xo, mut zo, mut co, mut prog) = (0usize, 0usize, 0usize, 0u32);
        let mut descs = Vec::new();
        for m in members {
            let l = m.lin;
            let (stride_k, stride_nb) = l.view.strides();
            descs.push(Desc {
                x: m.x.0,
                suh: l.view.suh.0,
                xh: xh.ptr().add::<u16>(xo).0,
                trellis: l.view.trellis.0,
                svh: l.view.svh.0,
                y: m.y.0,
                z: z.ptr().add::<f32>(zo).0,
                counters: counters.ptr().add::<u32>(co).0,
                n: l.n,
                k: l.k,
                sk: l.plan.sk,
                y_mode: flag(m.y_dtype),
                x_f32: flag(m.x_dtype) & 1,
                prog0: prog,
                stride_k,
                stride_nb,
                x_stride: if m.x_stride == 0 { l.k } else { m.x_stride },
                y_ld: if m.y_ld == 0 { l.n } else { m.y_ld },
                x_mstride: m.x_mstride,
                _pad: 0,
            });
            xo += (max_rows * l.k) as usize;
            if l.plan.sk > 1 {
                zo += (l.plan.sk * max_rows * l.n) as usize;
            }
            co += (passes * (l.n / 128)) as usize;
            prog += l.n / 128 * l.plan.sk;
        }
        let bytes: Vec<u8> = descs
            .iter()
            .flat_map(|d| unsafe { std::slice::from_raw_parts(d as *const Desc as *const u8, std::mem::size_of::<Desc>()) }.to_vec())
            .collect();
        let desc = DeviceBuffer::from_slice(&bytes)?;
        let mut gemv = Vec::new();
        for g in 1..=6 {
            let f = kern.module.function(&format!("exl3_ggemv8_b{bits}_w{wk}_g{g}"))?;
            if g >= 5 {
                f.set_max_dynamic_smem(Plan { sk: 1, wk, ver: 8, occ: 0 }.smem(bits, 8 * g))?;
            }
            gemv.push(f);
        }
        // the fused form: every member's K split a whole number of 128-blocks, the instantiated widths
        let mut gemv_r = None;
        let fusable = members.iter().all(|m| (m.lin.k / m.lin.plan.sk) % 128 == 0) && matches!(bits, 4..=6) && matches!(wk, 4 | 8);
        if fusable {
            let words = members.iter().map(|m| m.lin.k / m.lin.plan.sk / 2 + 4).max().unwrap();
            let need = wk * 8 * 128 * 4 + 8 * words * 4;
            if need <= 101_376 {
                let f = kern.module.function(&format!("exl3_ggemv8r_b{bits}_w{wk}"))?;
                f.set_max_dynamic_smem(need)?;
                gemv_r = Some((f, words));
            }
        }
        Ok(Self {
            names: members.iter().map(|m| m.lin.name.clone()).collect(),
            bits,
            wk,
            max_rows,
            fuse_rows: if gemv_r.is_some() { default_fuse_rows() } else { 0 },
            nlin: members.len() as u32,
            kmax,
            programs: prog,
            desc,
            rot: kern.module.function("exl3_rot_many")?,
            gemv: gemv.try_into().map_err(|_| Error::msg("forms"))?,
            gemv_r,
            _xh: xh,
            _z: z,
            _counters: counters,
        })
    }

    /// Every member's y = x @ W for `rows` rows (1..=max_rows): the fused launch up to `fuse_rows` rows, else rotation +
    /// GEMV. Asynchronous on `s`, no host sync.
    pub fn forward(&self, _kern: &Kernels, s: &Stream, rows: u32) -> Result<()> {
        self.forward_path(s, rows, rows <= self.fuse_rows)
    }

    /// `forward` with the path chosen by the caller (`fused` needs a fused form and rows <= 8).
    pub fn forward_path(&self, s: &Stream, rows: u32, fused: bool) -> Result<()> {
        if rows == 0 || rows > self.max_rows {
            return Err(Error::msg(format!("LinearGroup: {rows} rows (max {})", self.max_rows)));
        }
        if fused {
            let (f, words) = self.gemv_r.as_ref().ok_or_else(|| Error::msg(format!("LinearGroup {:?}: no fused form", self.names)))?;
            if rows > 8 {
                return Err(Error::msg(format!("LinearGroup: {rows} rows for the fused form (max 8)")));
            }
            let smem = self.wk * 8 * 128 * 4 + rows * words * 4;
            unsafe {
                crate::gpu::pdl::launch(s, f, (self.programs, 1), self.wk * 32, smem, (self.desc.ptr(), self.nlin, rows))?;
            }
            return Ok(());
        }
        // Linear::gemv_rotated's form choice: one pass up to 48 rows, 32-row passes above
        let form = if rows > 48 { 3 } else { (Plan::groups(rows) as usize - 1).min(5) };
        let p = Plan { sk: 1, wk: self.wk, ver: 8, occ: 0 };
        let smem = if form >= 4 { p.smem(self.bits, 8 * (form as u32 + 1)) } else { p.smem(self.bits, rows.min(32)) };
        unsafe {
            crate::gpu::pdl::launch(s, &self.rot, (self.kmax.div_ceil(512), rows * self.nlin), 128, 0, (self.desc.ptr(), rows))?;
            crate::gpu::pdl::launch(s, &self.gemv[form], (self.programs, 1), self.wk * 32, smem, (self.desc.ptr(), self.nlin, rows))?;
        }
        Ok(())
    }

    /// Whether the fused-rotation launch exists for this group.
    pub fn has_fused(&self) -> bool {
        self.gemv_r.is_some()
    }
}
