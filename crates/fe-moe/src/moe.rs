//! The per-(row, slot) MoE (D0): seven launches a layer, every expert of every row a 1-row EXL3 GEMV with the plan
//! fe-exl3 uses for that shape (crates/fe-exl3/src/plans.rs DS_TUNED), so each expert output has the bits of a
//! `Linear::forward` of that expert.
//!
//! 1. moe_rot_in: gate and up inputs of each (row, slot) rotated with that expert's suh
//! 2. moe_gemv (gate + up, routed slots), 3. moe_gemv (gate + up, the shared slot: its own bit width)
//! 4. moe_act: SwiGLU with DeepSeek's clamps, rotated with down's suh
//! 5. moe_gemv (down, routed), 6. moe_gemv (down, shared)
//! 7. moe_combine: out[r] = sum over the routed slots in order of wts * y, plus the shared expert's y

use fe_cuda::{memcpy_htod, DevPtr, DeviceBuffer, Function, Module, Stream};
use fe_exl3::gpu::pdl;
use fe_exl3::gpu::DeviceExl3;
use fe_exl3::linear::Dtype;
use fe_exl3::Exl3Tensor;

use crate::{Error, Result};

/// The k-moe module.
pub struct Kernels {
    pub module: Module,
    pub rot_in: Function,
    pub act: Function,
    pub combine: Function,
    /// moe_gemv_b{bits}_w{wk}: [bits 0..=8][wk 4 / 8]
    gemv: Vec<Option<Function>>,
    pub route: Function,
    pub rot: Function,
    /// moe_gu_r{routed}s{shared}_w4 / moe_dn_..: [routed 0..=8][shared 0..=8]
    gu: Vec<Option<Function>>,
    dn: Vec<Option<Function>>,
    /// the 16-row-pass forms (moe_gu / moe_dn ..._w4_g2) for windows above 8 rows: [routed][shared]
    gu2: Vec<Option<Function>>,
    dn2: Vec<Option<Function>>,
    // prompt path (k-moe prompt.rs)
    pub proute_count: Function,
    pub proute_scan: Function,
    pub proute_place: Function,
    pub pcombine: Function,
    pgu: Vec<Option<Function>>,
    pdn: Vec<Option<Function>>,
    /// the split prompt path: moe_pmm_r{R}s{S}_w8_o2 [routed][shared], moe_pact; moe_pmmgu_r{R}s{S}_w8_o2 (gate / up
    /// with moe_pact in the epilogue), moe_prot (the input rotation a block a position)
    /// [moe_pmm, moe_pmmgu, moe_pmmpf, moe_pmmgupf, moe_pmmw, moe_pmmguw, moe_pmmwpf, moe_pmmguwpf] (pf: the weight
    /// strip bulk-prefetched into L2 16 k32 steps ahead; w: items of up to 64 rows on the 64 x 256 tile; the same bits)
    pmmv: [Vec<Option<Function>>; 8],
    /// the lean path's up GEMM with the SwiGLU tile output: [moe_pmmup, moe_pmmupw] [routed][shared]; moe_rot1
    pmmup: [Vec<Option<Function>>; 2],
    /// the weight-ring forms of the small-row tile: TMA [moe_pmmwr, moe_pmmguwr, moe_pmmupwr] (PGEMM_SMEM_R), then
    /// cp.async [moe_pmmwc, moe_pmmguwc, moe_pmmupwc] (PGEMM_SMEM_C)
    ring: [Vec<Option<Function>>; 9],
    /// the lean path with the rotation inside the gate / up GEMMs: [moe_pmmwx, moe_pmmupwx] [routed][shared] (shared bits
    /// up to 5) and their dynamic smem
    pmmx: [Vec<Option<(Function, u32)>>; 2],
    pub rot1: Function,
    pub pact: Function,
    pub prot: Function,
    /// mixed-width layers without a shared expert (Inkling): moe_route_ns, moe_{gu,dn}_mix_w{4,8},
    /// moe_gemv_mix_k{b2}_w{4,8} (per item, one width a launch: [b2 of MIX_B2][wk 4 / 8]), moe_act_x
    pub route_ns: Function,
    /// the router pick + moe_route_ns in one block (`forward_from_logits`)
    pub route_pick: Function,
    gu_mix: [Function; 2],
    dn_mix: [Function; 2],
    gemv_mix: Vec<[Function; 2]>,
    pub act_x: Function,
    /// the mixed-width prompt path: moe_proute_scan_ns, moe_proute_place_ns, moe_pcombine_ns, moe_pmm_mix_k{b2}_w8_o2
    /// (one width a launch, [b2 of MIX_B2]), moe_pact_x
    pub proute_scan_ns: Function,
    pub proute_place_ns: Function,
    pub pcombine_ns: Function,
    pmm_mix: Vec<Function>,
    /// the one-launch forms: every width, the small-row tile for items of up to 64 rows: [plain (moe_pmmx_mix), the
    /// cp.async weight ring (moe_pmmxc_mix), the ring on 64-row items (moe_pmmxc64_mix)]
    pmmx_mix: [(Function, u32); 3],
    pub pact_x: Function,
}

impl Kernels {
    pub fn load() -> Result<Self> {
        let module = match std::env::var("FE_MOE_CUBIN") {
            Ok(p) => Module::load(&std::fs::read(&p)?)?,
            Err(_) => Module::load(crate::K_MOE_CUBIN)?,
        };
        // only the instantiated forms (k-moe moe.rs / grouped.rs): a missing name would print a lookup error
        let mut gemv = Vec::new();
        for bits in 0..=8u32 {
            for wk in [4u32, 8] {
                gemv.push(if (2..=6).contains(&bits) { Some(module.function(&format!("moe_gemv_b{bits}_w{wk}"))?) } else { None });
            }
        }
        let (mut gu, mut dn) = (Vec::new(), Vec::new());
        for wk in [4u32, 8] {
            for r in 0..=8u32 {
                for sb in 0..=8u32 {
                    let have = (2..=4).contains(&r) && (4..=6).contains(&sb);
                    let g = if have { Some(module.function(&format!("moe_gu_r{r}s{sb}_w{wk}"))?) } else { None };
                    let d = if have { Some(module.function(&format!("moe_dn_r{r}s{sb}_w{wk}"))?) } else { None };
                    for f in g.iter().chain(d.iter()) {
                        f.set_max_dynamic_smem(grouped_smem(wk))?;
                    }
                    gu.push(g);
                    dn.push(d);
                }
            }
        }
        let (mut gu2, mut dn2) = (Vec::new(), Vec::new());
        for r in 0..=8u32 {
            for sb in 0..=8u32 {
                let have = (2..=4).contains(&r) && (4..=6).contains(&sb);
                let g = if have { Some(module.function(&format!("moe_gu_r{r}s{sb}_w4_g2"))?) } else { None };
                let d = if have { Some(module.function(&format!("moe_dn_r{r}s{sb}_w4_g2"))?) } else { None };
                for f in g.iter().chain(d.iter()) {
                    f.set_max_dynamic_smem(grouped_smem(4))?;
                }
                gu2.push(g);
                dn2.push(d);
            }
        }
        let (mut pgu, mut pdn) = (Vec::new(), Vec::new());
        for r in 0..=8u32 {
            for sb in 0..=8u32 {
                let have = (2..=4).contains(&r) && (4..=6).contains(&sb);
                // the launch-bounded forms (two blocks a SM) unless FE_MOE_PROMPT_LB=0
                let lb = if std::env::var("FE_MOE_PROMPT_LB").is_ok_and(|v| v == "0") { "" } else { "_w8_o2" };
                let g = if have { Some(module.function(&format!("moe_pgu_r{r}s{sb}{lb}"))?) } else { None };
                let d = if have { Some(module.function(&format!("moe_pdn_r{r}s{sb}{lb}"))?) } else { None };
                if let Some(f) = &g {
                    f.set_max_dynamic_smem(PGU_SMEM)?;
                }
                if let Some(f) = &d {
                    f.set_max_dynamic_smem(PDN_SMEM)?;
                }
                pgu.push(g);
                pdn.push(d);
            }
        }
        let mut pmmv: [Vec<Option<Function>>; 8] = Default::default();
        let mut pmmup: [Vec<Option<Function>>; 2] = Default::default();
        let mut ring: [Vec<Option<Function>>; 9] = Default::default();
        let mut pmmx: [Vec<Option<(Function, u32)>>; 2] = Default::default();
        for r in 0..=8u32 {
            for sb in 0..=8u32 {
                let have = (2..=4).contains(&r) && (4..=5).contains(&sb);
                for (v, name) in pmmx.iter_mut().zip(["pmmwx", "pmmupwx"]) {
                    let f = if have {
                        let f = module.function(&format!("moe_{name}_r{r}s{sb}_w8_o2"))?;
                        // k-exl3 ptile pgemm_smem_x(max bits): two 16 KB activation blocks + a 3-stage weight ring
                        let smem = (2 * 4 * 64 * 32 * 2 + 3 * 2 * 512 * r.max(sb)).max(fe_exl3::gpu::PGEMM_SMEM);
                        f.set_max_dynamic_smem(smem)?;
                        Some((f, smem))
                    } else {
                        None
                    };
                    v.push(f);
                }
            }
        }
        for r in 0..=8u32 {
            for sb in 0..=8u32 {
                let have = (2..=4).contains(&r) && (4..=6).contains(&sb);
                for (v, name) in pmmv.iter_mut().chain(pmmup.iter_mut()).zip(["pmm", "pmmgu", "pmmpf", "pmmgupf", "pmmw", "pmmguw", "pmmwpf",
                    "pmmguwpf", "pmmup", "pmmupw"]) {
                    let f = if have { Some(module.function(&format!("moe_{name}_r{r}s{sb}_w8_o2"))?) } else { None };
                    if let Some(f) = &f {
                        f.set_max_dynamic_smem(fe_exl3::gpu::PGEMM_SMEM)?;
                    }
                    v.push(f);
                }
            }
        }
        for r in 0..=8u32 {
            for sb in 0..=8u32 {
                let have = (2..=4).contains(&r) && (4..=6).contains(&sb);
                for (i, (v, name)) in ring
                    .iter_mut()
                    .zip(["pmmwr", "pmmguwr", "pmmupwr", "pmmwc", "pmmguwc", "pmmupwc", "pmmw64c", "pmmguw64c", "pmmupw64c"])
                    .enumerate()
                {
                    let f = if have { Some(module.function(&format!("moe_{name}_r{r}s{sb}_w8_o2"))?) } else { None };
                    if let Some(f) = &f {
                        f.set_max_dynamic_smem(if i < 3 { fe_exl3::gpu::PGEMM_SMEM_R } else { fe_exl3::gpu::PGEMM_SMEM_C })?;
                    }
                    v.push(f);
                }
            }
        }
        let mix = |name: &str| -> Result<[Function; 2]> {
            let f = |wk: u32| -> Result<Function> {
                let f = module.function(&format!("moe_{name}_w{wk}"))?;
                f.set_max_dynamic_smem(grouped_smem(wk))?;
                Ok(f)
            };
            Ok([f(4)?, f(8)?])
        };
        let gemv_mix = MIX_B2
            .iter()
            .map(|b2| Ok([module.function(&format!("moe_gemv_mix_k{b2}_w4"))?, module.function(&format!("moe_gemv_mix_k{b2}_w8"))?]))
            .collect::<Result<Vec<_>>>()?;
        // the route launches run one block of 1024 threads: refuse at load (not at the first forward) a cubin whose route
        // kernels cannot take that many (registers; moe_route_pick needs its launch bounds, CUDA error 701 without them)
        for name in ["moe_route", "moe_route_ns", "moe_route_pick_w32_o1"] {
            let t = module.function(name)?.attribute(0)?; // CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
            if t < 1024 {
                return Err(Error::msg(format!("k-moe {name}: at most {t} threads a block, the route launch needs 1024")));
            }
        }
        Ok(Self {
            route_ns: module.function("moe_route_ns")?,
            route_pick: module.function("moe_route_pick_w32_o1")?,
            gu_mix: mix("gu_mix")?,
            dn_mix: mix("dn_mix")?,
            gemv_mix,
            act_x: module.function("moe_act_x")?,
            proute_scan_ns: module.function("moe_proute_scan_ns")?,
            proute_place_ns: module.function("moe_proute_place_ns")?,
            pcombine_ns: module.function("moe_pcombine_ns")?,
            pmm_mix: MIX_B2
                .iter()
                .map(|b2| {
                    let f = module.function(&format!("moe_pmm_mix_k{b2}_w8_o2"))?;
                    f.set_max_dynamic_smem(fe_exl3::gpu::PGEMM_SMEM)?;
                    Ok(f)
                })
                .collect::<Result<Vec<_>>>()?,
            pact_x: module.function("moe_pact_x")?,
            pmmx_mix: {
                let f = |name: &str, smem: u32| -> Result<(Function, u32)> {
                    let f = module.function(name)?;
                    f.set_max_dynamic_smem(smem)?;
                    Ok((f, smem))
                };
                [
                    f("moe_pmmx_mix_w8_o2", fe_exl3::gpu::PGEMM_SMEM)?,
                    f("moe_pmmxc_mix_w8_o2", fe_exl3::gpu::PGEMM_SMEM_C)?,
                    f("moe_pmmxc64_mix_w8_o2", fe_exl3::gpu::PGEMM_SMEM_C)?,
                ]
            },
            gu2,
            dn2,
            pmmv,
            pmmup,
            ring,
            pmmx,
            rot1: module.function("moe_rot1")?,
            pact: module.function("moe_pact")?,
            prot: module.function("moe_prot")?,
            proute_count: module.function("moe_proute_count")?,
            proute_scan: module.function("moe_proute_scan")?,
            proute_place: module.function("moe_proute_place")?,
            pcombine: module.function("moe_pcombine")?,
            pgu,
            pdn,
            route: module.function("moe_route")?,
            rot: module.function("moe_rot")?,
            gu,
            dn,
            rot_in: module.function("moe_rot_in")?,
            act: module.function("moe_act")?,
            combine: module.function("moe_combine")?,
            gemv,
            module,
        })
    }

    /// The grouped form for `rows`-row windows: with FE_MOE_G2=1, 16-row passes above 8 rows (4 warps; the same bits a
    /// row). Off by default: measured on 384 experts the 8-row forms' second pass over the shared expert hits L2
    /// (8 -> 9 rows +0.19 ms a layer, one row's new experts), while the 16-row form's registers cost 9 rows 1.76 vs 1.59 ms.
    fn grouped_rows(&self, down: bool, routed: u32, shared: u32, wk: u32, rows: u32) -> Result<&Function> {
        if rows > 8 && wk == 4 && std::env::var("FE_MOE_G2").is_ok_and(|v| v == "1") {
            let v = if down { &self.dn2 } else { &self.gu2 };
            return v
                .get((routed * 9 + shared) as usize)
                .and_then(|f| f.as_ref())
                .ok_or_else(|| Error::msg(format!("k-moe has no moe_{}_r{routed}s{shared}_w4_g2", if down { "dn" } else { "gu" })));
        }
        let v = if down { &self.dn } else { &self.gu };
        let w = if wk == 8 { 81 } else { 0 };
        v.get((w + routed * 9 + shared) as usize)
            .and_then(|f| f.as_ref())
            .ok_or_else(|| Error::msg(format!("k-moe has no moe_{}_r{routed}s{shared}_w{wk}", if down { "dn" } else { "gu" })))
    }

    /// A weight-ring form: 0 moe_pmmwr, 1 moe_pmmguwr, 2 moe_pmmupwr (TMA), 3..5 the cp.async ones, 6..8 the cp.async ones
    /// on 64-row work items.
    fn ring(&self, v: usize, routed: u32, shared: u32) -> Result<&Function> {
        self.ring[v]
            .get((routed * 9 + shared) as usize)
            .and_then(|f| f.as_ref())
            .ok_or_else(|| Error::msg(format!("k-moe has no weight-ring form {v} for r{routed}s{shared}")))
    }

    /// The lean path's rotating gate (0) / up (1) GEMM and its dynamic smem, if instantiated for these bits.
    fn pmmx(&self, v: usize, routed: u32, shared: u32) -> Option<(&Function, u32)> {
        self.pmmx[v].get((routed * 9 + shared) as usize).and_then(|f| f.as_ref()).map(|(f, s)| (f, *s))
    }

    /// The lean path's up GEMM (`wide`: the small-row tile for items of up to 64 rows).
    fn pmmup(&self, routed: u32, shared: u32, wide: bool) -> Result<&Function> {
        self.pmmup[wide as usize]
            .get((routed * 9 + shared) as usize)
            .and_then(|f| f.as_ref())
            .ok_or_else(|| Error::msg(format!("k-moe has no moe_pmmup form {wide} for r{routed}s{shared}")))
    }

    /// The split path's expert GEMM: `gu` with moe_pact in the epilogue, `pf` with the L2 weight prefetch, `wide` with
    /// the small-row tile (and the prefetch).
    fn pmm(&self, routed: u32, shared: u32, gu: bool, pf: bool, wide: bool) -> Result<&Function> {
        let v = 4 * wide as usize + 2 * pf as usize + gu as usize;
        self.pmmv[v]
            .get((routed * 9 + shared) as usize)
            .and_then(|f| f.as_ref())
            .ok_or_else(|| Error::msg(format!("k-moe has no moe_pmm form {v} for r{routed}s{shared}")))
    }

    fn prompt(&self, down: bool, routed: u32, shared: u32) -> Result<&Function> {
        let v = if down { &self.pdn } else { &self.pgu };
        v.get((routed * 9 + shared) as usize)
            .and_then(|f| f.as_ref())
            .ok_or_else(|| Error::msg(format!("k-moe has no moe_p{}_r{routed}s{shared}", if down { "dn" } else { "gu" })))
    }

    /// A mixed-width form for `wk` warps (4 or 8).
    fn mix<'a>(&self, v: &'a [Function; 2], wk: u32) -> Result<&'a Function> {
        match wk {
            4 => Ok(&v[0]),
            8 => Ok(&v[1]),
            _ => Err(Error::msg(format!("k-moe has no mixed-width form for {wk} warps"))),
        }
    }

    fn gemv(&self, bits: u32, wk: u32) -> Result<&Function> {
        let i = bits as usize * 2 + if wk == 8 { 1 } else { 0 };
        self.gemv
            .get(i)
            .and_then(|f| f.as_ref())
            .ok_or_else(|| Error::msg(format!("k-moe has no moe_gemv_b{bits}_w{wk}")))
    }
}

/// The grouped kernels' dynamic smem: the warps' partial sums of 8 rows x 128 f32.
fn grouped_smem(wk: u32) -> u32 {
    wk * 8 * 128 * 4
}
/// The prompt kernels' dynamic smem (k-moe prompt.rs PGU_SMEM / PDN_SMEM) and rows a tile.
const PGU_SMEM: u32 = 64 * 136 * 4;
const PDN_SMEM: u32 = 64 * 136 * 4;
const PROMPT_BM: u32 = 64;
/// The route kernel's item limit (rows x topk), k-moe's ROUTE_MAX.
pub const ROUTE_MAX: u32 = 1024;

/// Which launches `MoeLayer::forward` runs: `Grouped` (4 launches, each expert read once a window) or `PerItem` (the
/// D0 path: 7 launches, every (row, slot) its own GEMVs). Both give the same bits. FE_MOE_PATH=item|grouped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Grouped,
    PerItem,
}

impl Path {
    pub fn from_env() -> Path {
        match std::env::var("FE_MOE_PATH").as_deref() {
            Ok("item") => Path::PerItem,
            _ => Path::Grouped,
        }
    }
}

/// The experts' activation between gate / up and down, per model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// DeepSeek-V4.1: silu(min(g, limit)) * clamp(u, -limit, limit) (f32::INFINITY: the plain SwiGLU)
    Clamp(f32),
    /// Inkling-2 (HF `Inkling2SoftcappedSwiGLU`): (cap_gate(g) * sigmoid(g)) * cap_up(u), cap_c(x) = tanh(x / c) * c,
    /// the sigmoid on the raw gate; gate 4, up 25 (`Act::INKLING`). `bf16`: with the HF reference's roundings (gate and
    /// up rounded to bf16 first, the result rounded to bf16; `Act::INKLING_BF16`), else all f32. Inkling's route_scale
    /// (8) is in the routing weights the router hands `forward` (HF `Inkling2TopKRouter` scales the weights), as every
    /// model's is.
    Softcap { gate: f32, up: f32, bf16: bool },
}

impl Act {
    /// Inkling-2-Mini / Small: `mlp_gate_softcap` 4, `mlp_up_softcap` 25.
    pub const INKLING: Act = Act::Softcap { gate: 4.0, up: 25.0, bf16: false };
    /// The same with HF's bf16 roundings of gate, up and the activation.
    pub const INKLING_BF16: Act = Act::Softcap { gate: 4.0, up: 25.0, bf16: true };

    /// k-moe `act_fn`'s (mode, p0, p1).
    pub fn kernel_args(self) -> (u32, f32, f32) {
        match self {
            Act::Clamp(limit) => (0, limit, 0.0),
            Act::Softcap { gate, up, bf16 } => (1 + bf16 as u32, gate, up),
        }
    }

    /// The uniform-width (DeepSeek) launches' clamp: they have no other activation.
    fn limit(self) -> Result<f32> {
        match self {
            Act::Clamp(limit) => Ok(limit),
            Act::Softcap { .. } => Err(Error::msg("MoE: the softcapped SwiGLU runs on the mixed-width launches (MoeLayer::new_mixed)")),
        }
    }

    /// The activation in f64 (the reference formula, for checks).
    pub fn reference(self, g: f64, u: f64) -> f64 {
        match self {
            Act::Clamp(l) => {
                let l = l as f64;
                let gc = g.min(l);
                gc / (1.0 + (-gc).exp()) * u.clamp(-l, l)
            }
            Act::Softcap { gate, up, bf16 } => {
                let r = |x: f64| if bf16 { fe_exl3::half::bf16_to_f32(fe_exl3::half::f32_to_bf16(x as f32)) as f64 } else { x };
                let (gc, uc, g, u) = (gate as f64, up as f64, r(g), r(u));
                r((g / gc).tanh() * gc * (1.0 / (1.0 + (-g).exp())) * ((u / uc).tanh() * uc))
            }
        }
    }
}

/// Width codes (b2 = 2 K, K the trellis bits) the mixed-width launches handle (k-moe width.rs MIX_B2).
pub const MIX_B2: [u32; 6] = [3, 4, 5, 6, 7, 8];

/// One expert's trellis widths in a mixed-width layer: gate and up share one, down has its own (b2 = 2 K).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertWidth {
    pub gu: u32,
    pub down: u32,
}

/// The width code of an EXL3 tensor: 2 K, from its tile size (4 b2 words a 16x16 tile).
pub fn b2_of(t: &Exl3Tensor) -> u32 {
    (t.tile_words() / 4) as u32
}

/// Word offsets of experts packed back to back (`tiles` 16x16 tiles each, width codes `b2`), and the total words.
pub fn pack_offsets(tiles: usize, b2: &[u32]) -> (Vec<usize>, usize) {
    let mut off = Vec::with_capacity(b2.len());
    let mut at = 0usize;
    for &b in b2 {
        off.push(at);
        at += tiles * 4 * b as usize;
    }
    (off, at)
}

/// The mixed launches' expert table, [experts][4] u32: gate / up word offset, gate / up b2, down word offset, down b2.
pub fn mix_table(gu_off: &[usize], gu_b2: &[u32], d_off: &[usize], d_b2: &[u32]) -> Result<Vec<u32>> {
    let e = gu_off.len();
    if gu_b2.len() != e || d_off.len() != e || d_b2.len() != e {
        return Err(Error::msg("mix_table: lengths differ"));
    }
    let mut t = Vec::with_capacity(4 * e);
    for i in 0..e {
        for (o, b) in [(gu_off[i], gu_b2[i]), (d_off[i], d_b2[i])] {
            let o = u32::try_from(o).map_err(|_| Error::msg(format!("expert {i}: word offset {o} beyond u32")))?;
            t.extend([o, b]);
        }
    }
    Ok(t)
}

/// A layer's MoE on this rank.
#[derive(Clone, Copy, Debug)]
pub struct MoeShape {
    /// routed experts (384; DSpark 128)
    pub experts: u32,
    /// routed slots a row (6; DSpark 3)
    pub topk: u32,
    /// model width (5120)
    pub dims: u32,
    /// expert width on this rank (TP2 1152, TP1 2304)
    pub width: u32,
    /// routed experts' bit width (one per layer: 3, or 2 at layers 18-22); ignored by `MoeLayer::new_mixed` (one width
    /// per expert)
    pub bits: u32,
    /// the activation (DeepSeek-V4.1: `Act::Clamp(10.0)`; Inkling: `Act::INKLING`, mixed-width layers only)
    pub act: Act,
}

/// One projection of every routed expert, packed: expert e's strips trellis at word `off[e]` (uniform widths:
/// `e * words`, what the uniform kernels compute), suh at `e * k`, svh at `e * n`.
struct Packed {
    k: u32,
    n: u32,
    /// each expert's width code (b2 = 2 K) and trellis word offset
    b2: Vec<u32>,
    off: Vec<usize>,
    trellis: DeviceBuffer<u32>,
    suh: DeviceBuffer<u16>,
    svh: DeviceBuffer<u16>,
}

impl Packed {
    fn new(e: u32, k: u32, n: u32, bits: u32) -> Result<Self> {
        Self::with_widths(k, n, &vec![2 * bits; e as usize])
    }

    fn with_widths(k: u32, n: u32, b2: &[u32]) -> Result<Self> {
        let e = b2.len();
        let (off, words) = pack_offsets((k as usize / 16) * (n as usize / 16), b2);
        Ok(Self {
            k,
            n,
            b2: b2.to_vec(),
            off,
            trellis: DeviceBuffer::alloc(words.max(1))?,
            suh: DeviceBuffer::alloc((k as usize * e).max(1))?,
            svh: DeviceBuffer::alloc((n as usize * e).max(1))?,
        })
    }

    /// Trellis words of expert `e`.
    fn words(&self, e: usize) -> usize {
        (self.k as usize / 16) * (self.n as usize / 16) * 4 * self.b2[e] as usize
    }

    fn set(&mut self, e: u32, t: &Exl3Tensor) -> Result<()> {
        let e = e as usize;
        if (t.k as u32, t.n as u32, b2_of(t)) != (self.k, self.n, self.b2[e]) {
            return Err(Error::msg(format!(
                "{}: {}x{} width code {}, the layer packs {}x{} width code {} for expert {e}",
                t.name, t.k, t.n, b2_of(t), self.k, self.n, self.b2[e]
            )));
        }
        memcpy_htod(self.trellis.ptr().add::<u32>(self.off[e]), &t.strips())?;
        memcpy_htod(self.suh.ptr().add::<u16>(e * self.k as usize), &t.suh)?;
        memcpy_htod(self.svh.ptr().add::<u16>(e * self.n as usize), &t.svh)?;
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.trellis.bytes() + self.suh.bytes() + self.svh.bytes()
    }
}

/// (K splits, warps) of the expert GEMVs: TensorFold's grouped expert settings (gate / up 4 x 4, down 1 x 4),
/// shared by fe-exl3's DS_TUNED entries for the expert shapes. FE_MOE_GU / FE_MOE_D = "sk,wk" override.
fn plan(env: &str, k: u32, default: (u32, u32)) -> Result<(u32, u32)> {
    let p = match std::env::var(env) {
        Ok(v) => {
            let p: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if p.len() != 2 {
                return Err(Error::msg(format!("{env}={v}: want sk,wk")));
            }
            (p[0], p[1])
        }
        Err(_) => default,
    };
    if (k / 16) % (p.0 * p.1) != 0 || !matches!(p.1, 4 | 8) {
        return Err(Error::msg(format!("{env}: plan {p:?} does not divide k {k}")));
    }
    Ok(p)
}

pub struct MoeLayer {
    pub shape: MoeShape,
    w1: Packed,
    w3: Packed,
    w2: Packed,
    /// the shared expert's w1, w3, w2 (strips layout); w1 and w3 share a bit width, w2 may differ (layer 29)
    shared: Option<[DeviceExl3; 3]>,
    /// (sk, wk) of gate / up and of down
    pub plan_gu: (u32, u32),
    pub plan_d: (u32, u32),
    loaded: Vec<bool>,
    /// mixed-width layers (`new_mixed`): the experts' table (k-moe `tab`, [experts][4]); no shared expert
    mixed: Option<DeviceBuffer<u32>>,
    /// FE_MOE_PLANT at `new_mixed` (planted faults for the checks, mixed layers only): `width` (gate / up decoded one
    /// half-bit off), `offset` (gate / up read at the next expert's offset), `swap` (gate and up swapped), `act`
    /// (DeepSeek's clamp instead of the model's activation), `gtab` (`width` in the grouped launches only)
    plant: Option<String>,
    /// the grouped launches' table when it differs (plant `gtab`)
    gtab: Option<DeviceBuffer<u32>>,
}

impl MoeLayer {
    /// Allocate the packed buffers for `shape.experts` experts (filled by `set_expert` / `set_shared`).
    pub fn new(shape: MoeShape) -> Result<Self> {
        let (d, w) = (shape.dims, shape.width);
        if d % 512 != 0 || w % 128 != 0 || shape.topk == 0 {
            return Err(Error::msg(format!("MoE shape {shape:?}: dims % 512, width % 128")));
        }
        Ok(Self {
            w1: Packed::new(shape.experts, d, w, shape.bits)?,
            w3: Packed::new(shape.experts, d, w, shape.bits)?,
            w2: Packed::new(shape.experts, w, d, shape.bits)?,
            shared: None,
            plan_gu: plan("FE_MOE_GU", d, (4, 4))?,
            plan_d: plan("FE_MOE_D", w, (1, 4))?,
            loaded: vec![false; shape.experts as usize],
            mixed: None,
            plant: None,
            gtab: None,
            shape,
        })
    }

    /// A layer with one trellis width per expert and projection (`widths[e]`: gate / up share one; codes in
    /// `MIX_B2`) and no shared expert (Inkling-2-Small's E255 pack: K 1.5 to 4.0). `shape.bits` is ignored. Its
    /// grouped and per-item launches are k-moe's mixed forms: each place runs the body of its own width, so every
    /// expert output has the bits of that expert's `Linear::forward` with the same plan.
    pub fn new_mixed(shape: MoeShape, widths: &[ExpertWidth]) -> Result<Self> {
        let (d, w) = (shape.dims, shape.width);
        if d % 512 != 0 || w % 128 != 0 || shape.topk == 0 {
            return Err(Error::msg(format!("MoE shape {shape:?}: dims % 512, width % 128")));
        }
        if widths.len() != shape.experts as usize {
            return Err(Error::msg(format!("MoE: {} expert widths for {} experts", widths.len(), shape.experts)));
        }
        if let Some((e, x)) = widths.iter().enumerate().find(|(_, x)| !MIX_B2.contains(&x.gu) || !MIX_B2.contains(&x.down)) {
            return Err(Error::msg(format!("MoE expert {e}: width codes {x:?} (the mixed launches handle {MIX_B2:?})")));
        }
        let gu: Vec<u32> = widths.iter().map(|x| x.gu).collect();
        let dn: Vec<u32> = widths.iter().map(|x| x.down).collect();
        let (w1, w3, w2) = (Packed::with_widths(d, w, &gu)?, Packed::with_widths(d, w, &gu)?, Packed::with_widths(w, d, &dn)?);
        let mut tab = mix_table(&w1.off, &w1.b2, &w2.off, &w2.b2)?;
        let plant = std::env::var("FE_MOE_PLANT").ok().filter(|v| !v.is_empty() && v != "0");
        // planted table faults hit every expert but the last (so a wider read stays inside the packed buffer)
        let off_width = |t: &mut Vec<u32>| {
            for e in 0..widths.len().saturating_sub(1) {
                let b = t[4 * e + 1];
                t[4 * e + 1] = if b < 8 { b + 1 } else { b - 1 };
            }
        };
        let mut gtab = None;
        match plant.as_deref() {
            None | Some("swap") | Some("act") => {}
            Some("width") => off_width(&mut tab),
            Some("offset") => {
                for e in 0..widths.len().saturating_sub(1) {
                    tab[4 * e] = tab[4 * (e + 1)];
                }
            }
            Some("gtab") => {
                let mut g = tab.clone();
                off_width(&mut g);
                gtab = Some(DeviceBuffer::from_slice(&g)?);
            }
            Some(p) => return Err(Error::msg(format!("FE_MOE_PLANT={p}: width, offset, swap, act or gtab"))),
        }
        if let Some(p) = &plant {
            eprintln!("fe-moe: PLANTED FAULT {p} (FE_MOE_PLANT)");
        }
        Ok(Self {
            w1,
            w3,
            w2,
            shared: None,
            plan_gu: plan("FE_MOE_GU", d, (4, 4))?,
            plan_d: plan("FE_MOE_D", w, (1, 4))?,
            loaded: vec![false; shape.experts as usize],
            mixed: Some(DeviceBuffer::from_slice(&tab)?),
            plant,
            gtab,
            shape: MoeShape { bits: 0, ..shape },
        })
    }

    /// k-moe act_fn's arguments (plant `act`: DeepSeek's clamp at 10).
    fn act_args(&self) -> (u32, f32, f32) {
        if self.plant.as_deref() == Some("act") { Act::Clamp(10.0).kernel_args() } else { self.shape.act.kernel_args() }
    }

    /// One width per expert (`new_mixed`)?
    pub fn is_mixed(&self) -> bool {
        self.mixed.is_some()
    }

    /// Trellis bytes of routed expert `e` (its three projections on this rank).
    pub fn expert_bytes(&self, e: u32) -> usize {
        let e = e as usize;
        4 * (self.w1.words(e) + self.w3.words(e) + self.w2.words(e))
    }

    /// Routed expert `e`'s three projections (already this rank's slices: w1 / w3 [dims][width], w2 [width][dims]).
    pub fn set_expert(&mut self, e: u32, w1: &Exl3Tensor, w3: &Exl3Tensor, w2: &Exl3Tensor) -> Result<()> {
        if e >= self.shape.experts {
            return Err(Error::msg(format!("expert {e} of {}", self.shape.experts)));
        }
        // plant `swap`: gate and up exchanged (they share shapes and widths)
        let (w1, w3) = if self.plant.as_deref() == Some("swap") { (w3, w1) } else { (w1, w3) };
        self.w1.set(e, w1)?;
        self.w3.set(e, w3)?;
        self.w2.set(e, w2)?;
        self.loaded[e as usize] = true;
        Ok(())
    }

    /// The shared expert (this rank's slices).
    pub fn set_shared(&mut self, w1: &Exl3Tensor, w3: &Exl3Tensor, w2: &Exl3Tensor) -> Result<()> {
        if self.mixed.is_some() {
            return Err(Error::msg("MoE: the mixed-width launches have no shared expert"));
        }
        let (d, w) = (self.shape.dims as usize, self.shape.width as usize);
        if (w1.k, w1.n, w3.k, w3.n, w2.k, w2.n) != (d, w, d, w, w, d) || w1.bits != w3.bits {
            return Err(Error::msg(format!(
                "shared expert {} {}x{}/{}x{}/{}x{} bits {}/{}/{}",
                w1.name, w1.k, w1.n, w3.k, w3.n, w2.k, w2.n, w1.bits, w3.bits, w2.bits
            )));
        }
        self.shared = Some([DeviceExl3::upload_strips(w1)?, DeviceExl3::upload_strips(w3)?, DeviceExl3::upload_strips(w2)?]);
        Ok(())
    }

    /// Experts not set yet.
    pub fn missing(&self) -> usize {
        self.loaded.iter().filter(|l| !**l).count() + usize::from(self.mixed.is_none() && self.shared.is_none())
    }

    /// Device bytes of the packed weights.
    pub fn bytes(&self) -> usize {
        let sh: usize = self.shared.iter().flatten().map(|d| d.trellis.bytes() + d.suh.bytes() + d.svh.bytes()).sum();
        self.w1.bytes() + self.w3.bytes() + self.w2.bytes() + sh
    }

    /// The shared expert's trellis bytes.
    pub fn shared_bytes(&self) -> usize {
        self.shared.iter().flatten().map(|d| d.trellis.bytes()).sum()
    }

    /// Trellis bytes one row reads (topk routed experts + the shared one): the decode-roof denominator. Mixed widths:
    /// topk times the mean expert.
    pub fn row_bytes(&self) -> usize {
        let e = self.shape.experts as usize;
        let all: usize = (0..e).map(|i| self.expert_bytes(i as u32)).sum();
        let routed = all * self.shape.topk as usize / e.max(1);
        let sh: usize = self.shared.iter().flatten().map(|d| d.trellis.bytes()).sum();
        routed + sh
    }

    /// Any number of rows: the grouped decode path for up to `fe_exl3::linear::Linear::prompt_rows()` rows (and for
    /// any rows without a prompt workspace, in ROUTE_MAX / topk-row calls), the prompt path above (in calls of up to
    /// `pws.max_rows` rows). Verify windows stay on the grouped path (rows bit-identical to their 1-row calls); prompt
    /// passes take the tensor-core path (fp32-tolerance equal). x / out rows `x_stride` / dims apart.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
        pws: Option<&MoePromptWorkspace>,
    ) -> Result<()> {
        let esz = match x_dtype {
            Dtype::F32 => 4,
            _ => 2,
        };
        let (topk, dims) = (self.shape.topk as usize, self.shape.dims as usize);
        let (big, step) = match pws {
            Some(p) if rows > fe_exl3::linear::Linear::prompt_rows() => (true, p.max_rows),
            _ => (false, (ROUTE_MAX / self.shape.topk).min(ws.max_rows)),
        };
        let mut r0 = 0;
        while r0 < rows {
            let n = step.min(rows - r0);
            let (xr, ir, wr, or) = (
                x.byte_add(r0 as usize * x_stride as usize * esz),
                ids.add::<i32>(r0 as usize * topk),
                wts.add::<f32>(r0 as usize * topk),
                out.add::<f32>(r0 as usize * dims),
            );
            if big {
                self.forward_prompt(kern, s, xr, x_dtype, x_stride, ir, wr, or, n, pws.unwrap())?;
            } else {
                self.forward(kern, s, xr, x_dtype, x_stride, ir, wr, or, n, ws)?;
            }
            r0 += n;
        }
        Ok(())
    }

    /// `forward_path` with FE_MOE_PATH's path (default grouped).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
    ) -> Result<()> {
        self.forward_path(Path::from_env(), kern, s, x, x_dtype, x_stride, ids, wts, out, rows, ws)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_path(
        &self,
        path: Path,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
    ) -> Result<()> {
        match path {
            Path::Grouped => self.forward_grouped(kern, s, x, x_dtype, x_stride, ids, wts, out, rows, ws, None),
            Path::PerItem => self.forward_items(kern, s, x, x_dtype, x_stride, ids, wts, out, rows, ws),
        }
    }

    /// The grouped path with the f32 output [rows][dims] written into the TP2 exchange's send slot (`p`, fe-fabric
    /// `Fabric::presend`); fe-fabric's `presend_sum_f32` then finishes the exchange. The same bits as `forward`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_presend(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
        p: &fe_exl3::linear::Presend,
    ) -> Result<()> {
        if (p.slot_bytes as u64) < rows as u64 * self.shape.dims as u64 * 4 {
            return Err(Error::msg(format!("MoE presend: {rows} rows do not fit the send slot ({} bytes)", p.slot_bytes)));
        }
        self.forward_grouped(kern, s, x, x_dtype, x_stride, ids, wts, DevPtr(0), rows, ws, Some(p))
    }

    /// The grouped path: route, rotate, gate / up with the SwiGLU epilogue, down with the combine (into `out`, or into
    /// the exchange's send slot with `presend`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_grouped(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
        presend: Option<&fe_exl3::linear::Presend>,
    ) -> Result<()> {
        if let Some(tab) = &self.mixed {
            return self.forward_grouped_mix(kern, s, x, x_dtype, x_stride, ids, wts, out, rows, ws, presend, tab);
        }
        let sh = self.shared.as_ref().ok_or_else(|| Error::msg("MoE layer without its shared expert"))?;
        let MoeShape { experts, topk, dims, width, bits, act } = self.shape;
        let limit = act.limit()?;
        if rows == 0 || rows > ws.max_rows || topk != ws.topk || dims != ws.dims || width != ws.width || rows * topk > ROUTE_MAX {
            return Err(Error::msg(format!("MoE: {rows} rows / shape {:?} vs workspace (max {} rows)", self.shape, ws.max_rows)));
        }
        let (sk, wk) = self.plan_gu;
        let wkd = self.plan_d.1;
        if self.plan_d.0 != 1 {
            return Err(Error::msg(format!("grouped MoE: down plan {:?} (needs one split)", self.plan_d)));
        }
        let x_f32 = match x_dtype {
            Dtype::Bf16 => 0u32,
            Dtype::F32 => 1,
            _ => return Err(Error::msg("MoE input: bf16 or f32")),
        };
        let items = rows * (topk + 1);
        let cap = (rows * topk).min(experts) + 1;
        let route = ws.route.ptr();
        unsafe {
            pdl::launch(s, &kern.route, (1, 1), 1024, 0, (ids, rows, topk, experts, route, cap, ws.epoch.ptr()))?;
            pdl::launch(
                s,
                &kern.rot,
                (dims.div_ceil(512), items),
                128,
                0,
                (
                    x, x_f32, x_stride, route, self.w1.suh.ptr(), self.w3.suh.ptr(), sh[0].view.suh,
                    sh[1].view.suh, ws.xg.ptr(), ws.xu.ptr(), dims,
                ),
            )?;
            pdl::launch(
                s,
                kern.grouped_rows(false, bits, sh[0].view.bits, wk, rows)?,
                (2 * sk * (width / 128), cap),
                wk * 32,
                grouped_smem(wk),
                (
                    ws.xg.ptr(), ws.xu.ptr(), route, self.w1.trellis.ptr(), self.w3.trellis.ptr(),
                    self.w1.svh.ptr(), self.w3.svh.ptr(), sh[0].view.trellis, sh[1].view.trellis, sh[0].view.svh,
                    sh[1].view.svh, self.w2.suh.ptr(), sh[2].view.suh, ws.zg.ptr(), ws.cnt_gu.ptr(), ws.xd.ptr(),
                    (dims << 16) | width, ws.ready.ptr(), sk, limit,
                ),
            )?;
            pdl::launch(
                s,
                kern.grouped_rows(true, bits, sh[2].view.bits, wkd, rows)?,
                (dims / 128, cap),
                wkd * 32,
                grouped_smem(wkd),
                (
                    ws.xd.ptr(), route, self.w2.trellis.ptr(), self.w2.svh.ptr(), sh[2].view.trellis,
                    sh[2].view.svh, wts, ws.yd.ptr(), ws.cnt_d.ptr(), out, dims, width,
                    if ws.use_ready { ws.ready.ptr() } else { DevPtr(0) },
                    presend.map_or(DevPtr(0), |p| p.region), presend.map_or(0, |p| p.slot_bytes), presend.map_or(DevPtr(0), |p| p.epoch),
                ),
            )?;
        }
        Ok(())
    }

    /// The grouped path of a mixed-width layer from the router's output: the pick (sigmoid + bias, top-k, ties to the lower
    /// expert, weights s / sum * route_scale, ids ascending: k-inkm's inks_router_pick) fused into the route launch,
    /// then the same launches as `forward`. logits f32 [rows][experts] (contiguous rows, the router GEMV's output),
    /// bias f32 [experts]; the picks land in ids_out i32 / wts_out f32 [rows][topk] (the caller's buffers; the combine
    /// reads wts_out). Bits: those of the separate pick kernel + `forward`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_logits(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        logits: DevPtr,
        bias: DevPtr,
        route_scale: f32,
        ids_out: DevPtr,
        wts_out: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
        presend: Option<&fe_exl3::linear::Presend>,
    ) -> Result<()> {
        let tab = self.mixed.as_ref().ok_or_else(|| Error::msg("forward_from_logits: mixed-width layers only"))?;
        let MoeShape { experts, topk, .. } = self.shape;
        if topk > 32 || experts > 512 || rows == 0 || rows * topk > ROUTE_MAX {
            return Err(Error::msg(format!("forward_from_logits: {rows} rows, top {topk} of {experts} (top <= 32, experts <= 512)")));
        }
        self.forward_grouped_mix_with(kern, s, x, x_dtype, x_stride, ids_out, wts_out, out, rows, ws, presend, tab, Some((logits, bias, route_scale)))
    }

    /// The grouped path of a mixed-width layer (no shared expert): moe_route_ns, moe_rot (routed positions only),
    /// moe_gu_mix (each place at its own width, the model's activation in the epilogue), moe_dn_mix (+ the combine).
    #[allow(clippy::too_many_arguments)]
    fn forward_grouped_mix(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
        presend: Option<&fe_exl3::linear::Presend>,
        tab: &DeviceBuffer<u32>,
    ) -> Result<()> {
        self.forward_grouped_mix_with(kern, s, x, x_dtype, x_stride, ids, wts, out, rows, ws, presend, tab, None)
    }

    /// `forward_grouped_mix`; `pick` = (logits, bias, route_scale): the route launch also picks (moe_route_pick) and
    /// writes ids / wts.
    #[allow(clippy::too_many_arguments)]
    fn forward_grouped_mix_with(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
        presend: Option<&fe_exl3::linear::Presend>,
        tab: &DeviceBuffer<u32>,
        pick: Option<(DevPtr, DevPtr, f32)>,
    ) -> Result<()> {
        let MoeShape { experts, topk, dims, width, .. } = self.shape;
        if rows == 0 || rows > ws.max_rows || topk != ws.topk || dims != ws.dims || width != ws.width || rows * topk > ROUTE_MAX {
            return Err(Error::msg(format!("MoE: {rows} rows / shape {:?} vs workspace (max {} rows)", self.shape, ws.max_rows)));
        }
        let (sk, wk) = self.plan_gu;
        let wkd = self.plan_d.1;
        if self.plan_d.0 != 1 {
            return Err(Error::msg(format!("grouped MoE: down plan {:?} (needs one split)", self.plan_d)));
        }
        let x_f32 = match x_dtype {
            Dtype::Bf16 => 0u32,
            Dtype::F32 => 1,
            _ => return Err(Error::msg("MoE input: bf16 or f32")),
        };
        let (mode, p0, p1) = self.act_args();
        let tab = self.gtab.as_ref().unwrap_or(tab);
        let items = rows * (topk + 1);
        let cap = (rows * topk).min(experts) + 1;
        let route = ws.route.ptr();
        let null = DevPtr(0);
        unsafe {
            match pick {
                Some((logits, bias, scale)) => pdl::launch(s, &kern.route_pick, (1, 1), 1024, 0,
                    (logits, bias, scale, ids, wts, rows, topk, experts, route, cap, ws.epoch.ptr()))?,
                None => pdl::launch(s, &kern.route_ns, (1, 1), 1024, 0, (ids, rows, topk, experts, route, cap, ws.epoch.ptr()))?,
            }
            pdl::launch(
                s,
                &kern.rot,
                (dims.div_ceil(512), items),
                128,
                0,
                (x, x_f32, x_stride, route, self.w1.suh.ptr(), self.w3.suh.ptr(), null, null, ws.xg.ptr(), ws.xu.ptr(), dims),
            )?;
            pdl::launch(
                s,
                kern.mix(&kern.gu_mix, wk)?,
                (2 * sk * (width / 128), cap),
                wk * 32,
                grouped_smem(wk),
                (
                    ws.xg.ptr(), ws.xu.ptr(), route, self.w1.trellis.ptr(), self.w3.trellis.ptr(), self.w1.svh.ptr(),
                    self.w3.svh.ptr(), tab.ptr(), self.w2.suh.ptr(), ws.zg.ptr(), ws.cnt_gu.ptr(), ws.xd.ptr(),
                    (dims << 16) | width, ws.ready.ptr(), sk, mode, p0, p1,
                ),
            )?;
            pdl::launch(
                s,
                kern.mix(&kern.dn_mix, wkd)?,
                (dims / 128, cap),
                wkd * 32,
                grouped_smem(wkd),
                (
                    ws.xd.ptr(), route, self.w2.trellis.ptr(), self.w2.svh.ptr(), tab.ptr(), wts, ws.yd.ptr(), ws.cnt_d.ptr(),
                    out, dims, width, if ws.use_ready { ws.ready.ptr() } else { null },
                    presend.map_or(null, |p| p.region), presend.map_or(0, |p| p.slot_bytes), presend.map_or(null, |p| p.epoch),
                ),
            )?;
        }
        Ok(())
    }

    /// The per-(row, slot) path of a mixed-width layer (D0): moe_rot_in, moe_gemv_mix (gate / up), moe_act_x,
    /// moe_gemv_mix (down), moe_combine without a shared slot. The shared slot's inputs are rotated with expert 0's
    /// suh and never used.
    #[allow(clippy::too_many_arguments)]
    fn forward_items_mix(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
        tab: &DeviceBuffer<u32>,
    ) -> Result<()> {
        let MoeShape { experts, topk, dims, width, .. } = self.shape;
        if rows == 0 || rows > ws.max_rows || topk != ws.topk || dims != ws.dims || width != ws.width {
            return Err(Error::msg(format!("MoE: {rows} rows / shape {:?} vs workspace (max {} rows)", self.shape, ws.max_rows)));
        }
        let x_f32 = match x_dtype {
            Dtype::Bf16 => 0u32,
            Dtype::F32 => 1,
            _ => return Err(Error::msg("MoE input: bf16 or f32")),
        };
        let (mode, p0, p1) = self.act_args();
        let items = rows * (topk + 1);
        let null = DevPtr(0);
        unsafe {
            pdl::launch(
                s,
                &kern.rot_in,
                (dims.div_ceil(512), items),
                128,
                0,
                (
                    x, x_f32, x_stride, ids, topk, experts, self.w1.suh.ptr(), self.w3.suh.ptr(), self.w1.suh.ptr(),
                    self.w3.suh.ptr(), ws.xg.ptr(), ws.xu.ptr(), dims,
                ),
            )?;
            // one launch per width code the layer has (an item of another width returns at once)
            let gemv = |a: [DevPtr; 4], b: [DevPtr; 4], which: u32, n: u32, k: u32, (sk, wk): (u32, u32), have: &[u32]| -> Result<()> {
                let mats = if b[0].is_null() { 1 } else { 2 };
                for (i, b2) in MIX_B2.iter().enumerate() {
                    if !have.contains(b2) {
                        continue;
                    }
                    pdl::launch(
                        s,
                        kern.mix(&kern.gemv_mix[i], wk)?,
                        (n / 128 * sk, rows * topk * mats),
                        wk * 32,
                        wk * 128 * 4,
                        (a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3], ids, topk, experts, tab.ptr(), which, ws.z.ptr(),
                         ws.counters.ptr(), n, k, sk, 1u32),
                    )?;
                }
                Ok(())
            };
            gemv(
                [ws.xg.ptr(), self.w1.trellis.ptr(), self.w1.svh.ptr(), ws.yg.ptr()],
                [ws.xu.ptr(), self.w3.trellis.ptr(), self.w3.svh.ptr(), ws.yu.ptr()],
                0,
                width,
                dims,
                self.plan_gu,
                &self.w1.b2,
            )?;
            pdl::launch(
                s,
                &kern.act_x,
                (width.div_ceil(512), items),
                128,
                0,
                (ws.yg.ptr(), ws.yu.ptr(), ids, topk, experts, self.w2.suh.ptr(), null, ws.xd.ptr(), width, mode, p0, p1),
            )?;
            gemv([ws.xd.ptr(), self.w2.trellis.ptr(), self.w2.svh.ptr(), ws.yd.ptr()], [null; 4], 2, dims, width, self.plan_d, &self.w2.b2)?;
            pdl::launch(s, &kern.combine, (dims.div_ceil(512), rows), 128, 0, (ws.yd.ptr(), ids, wts, topk, experts, 0u32, null, out, dims))?;
        }
        Ok(())
    }

    /// This rank's MoE partial: out[r][dims] (f32) = sum over slots s < topk in order of wts[r][s] * expert_{ids[r][s]}(x[r])
    /// + shared(x[r]), for rows 0..rows. x: bf16 or f32 rows `x_stride` elements apart; ids: i32 [rows][topk]
    /// (ids outside 0..experts are skipped); wts: f32 [rows][topk]; out may not alias x. Asynchronous on `s`.
    /// The prompt path for many rows (k-moe prompt.rs): route by counting, then tensor-core GEMMs with each expert's
    /// trellis decoded once per 64 of its rows. Same contract as `forward` (no host sync), fp32-tolerance equal to it
    /// (not its bits). `ws` from `MoePromptWorkspace::new`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prompt(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoePromptWorkspace,
    ) -> Result<()> {
        if let Some(tab) = &self.mixed {
            return self.forward_prompt_mix(kern, s, x, x_dtype, x_stride, ids, wts, out, rows, ws, tab);
        }
        let sh = self.shared.as_ref().ok_or_else(|| Error::msg("MoE layer without its shared expert"))?;
        let MoeShape { experts, topk, dims, width, bits, act } = self.shape;
        let limit = act.limit()?;
        if rows == 0 || rows > ws.max_rows || topk != ws.topk || dims != ws.dims || width != ws.width || experts != ws.experts {
            return Err(Error::msg(format!("MoE prompt: {rows} rows / shape {:?} vs workspace (max {} rows)", self.shape, ws.max_rows)));
        }
        let x_f32 = match x_dtype {
            Dtype::Bf16 => 0u32,
            Dtype::F32 => 1,
            _ => return Err(Error::msg("MoE input: bf16 or f32")),
        };
        let items = rows * (topk + 1);
        let cap = experts + 1;
        let extra = 6 + 3 * cap + 3 * items + rows;
        // the split path (default): 128-row tiles, one matrix a block (k-exl3's prompt tile), SwiGLU in its own launch;
        // FE_MOE_PROMPT=fused: 64-row tiles with gate and up in one block and the SwiGLU in its epilogue
        let split = ws.split;
        // the rotation inside the gate / up GEMMs: lean, cp.async ring, small-row tile, bf16 activations, a form for the
        // bits (shared up to 5); 64-row work items
        let xr = split
            && ws.xrot
            && ws.lean
            && ws.ring == 2
            && ws.wide
            && x_f32 == 0
            && kern.pmmx(0, bits, sh[0].view.bits).is_some()
            && kern.pmmx(1, bits, sh[1].view.bits).is_some();
        let b64 = split && ((ws.bm64 && ws.ring == 2 && ws.wide) || xr);
        if split && !xr && (ws.xg.len() as u64) < items as u64 * dims as u64 {
            return Err(Error::msg("MoE prompt: FE_MOE_XROT=2 workspace (no rotated buffer) but the rotating forms do not apply \
                                   (f32 activations, 6-bit shared experts, or ring / small-row tile off)"));
        }
        let bm = if b64 { 64 } else if split { 128 } else { PROMPT_BM };
        let wmax = prompt_work_max_bm(rows, topk, experts, bm);
        let route = ws.route.ptr();
        s.memset_d32(route.add::<u32>(extra as usize), 0, (1 + 3 * experts) as usize)?;
        unsafe {
            pdl::launch(s, &kern.proute_count, ((rows * topk).div_ceil(256), 1), 256, 0, (ids, rows, topk, experts, route, cap))?;
            pdl::launch(s, &kern.proute_scan, (1, 1), 1024, 0, (ids, route, experts, bm))?;
            pdl::launch(s, &kern.proute_place, (items.div_ceil(256), 1), 256, 0, (ids, route, experts))?;
            let rot_args = (x, x_f32, x_stride, route, self.w1.suh.ptr(), self.w3.suh.ptr(), sh[0].view.suh, sh[1].view.suh,
                ws.xg.ptr(), ws.xu.ptr(), dims);
            if split && ws.lean {
                // the lean path rotates each matrix's inputs right before its GEMM, into the one buffer, or inside the
                // GEMMs (below)
            } else if ws.prot {
                pdl::launch(s, &kern.prot, (items, 1), 128, 0, rot_args)?;
            } else {
                pdl::launch(s, &kern.rot, (dims.div_ceil(512), items), 128, 0, rot_args)?;
            }
            if split {
                let null = DevPtr(0);
                let rg = ws.ring > 0 && ws.wide;
                let ro = if b64 { 6 } else if ws.ring == 2 { 3 } else { 0 };
                let psmem = match (rg, ws.ring) {
                    (true, 2) => fe_exl3::gpu::PGEMM_SMEM_C,
                    (true, _) => fe_exl3::gpu::PGEMM_SMEM_R,
                    _ => fe_exl3::gpu::PGEMM_SMEM,
                };
                let dsm = if ws.diag.ends_with('r') {
                    fe_exl3::gpu::PGEMM_SMEM_R
                } else if ws.diag.ends_with('c') {
                    fe_exl3::gpu::PGEMM_SMEM_C
                } else {
                    fe_exl3::gpu::PGEMM_SMEM
                };
                let diag = if !ws.diag.is_empty() {
                    let name = if ws.diag == "r" || ws.diag == "c" {
                        format!("moe_pmm{}_r{bits}s{}_w8_o2", ws.diag, sh[0].view.bits)
                    } else {
                        format!("moe_pmmd{}_r{bits}s{}_w8_o2", ws.diag, sh[0].view.bits)
                    };
                    let f = kern.module.function(&name)?;
                    f.set_max_dynamic_smem(dsm)?;
                    Some(f)
                } else {
                    None
                };
                if let Some(f) = &diag {
                    pdl::launch(s, f, (width / 128, 2 * wmax), 256, dsm, (
                        ws.xg.ptr(), ws.xu.ptr(), route, experts, self.w1.trellis.ptr(), self.w3.trellis.ptr(), self.w1.svh.ptr(),
                        self.w3.svh.ptr(), sh[0].view.trellis, sh[1].view.trellis, sh[0].view.svh, sh[1].view.svh, ws.yg.ptr(),
                        ws.yu.ptr(), width, dims, 1u32,
                    ))?;
                    pdl::launch(s, &kern.pact, (width.div_ceil(512), items), 128, 0,
                        (ws.yg.ptr(), ws.yu.ptr(), route, self.w2.suh.ptr(), sh[2].view.suh, ws.xd.ptr(), width, limit))?;
                    pdl::launch(s, f, (dims / 128, wmax), 256, dsm, (
                        ws.xd.ptr(), null, route, experts, self.w2.trellis.ptr(), null, self.w2.svh.ptr(), null, sh[2].view.trellis,
                        null, sh[2].view.svh, null, ws.yd.ptr(), null, dims, width, 1u32,
                    ))?;
                    pdl::launch(s, &kern.pcombine, (dims.div_ceil(512), rows), 128, 0, (ws.yd.ptr(), route, wts, out, dims, 0u32))?;
                    return Ok(());
                }
                if xr {
                    // gate and up with the rotation inside (no rotated activations in memory): the same bits
                    let (fg, sg) = kern.pmmx(0, bits, sh[0].view.bits).unwrap();
                    let (fu, su) = kern.pmmx(1, bits, sh[1].view.bits).unwrap();
                    pdl::launch(s, fg, (width / 128, wmax), 256, sg, (
                        x, x_stride, route, experts, self.w1.trellis.ptr(), self.w1.svh.ptr(), self.w1.suh.ptr(), sh[0].view.trellis,
                        sh[0].view.svh, sh[0].view.suh, ws.yg.ptr(), width | dims << 16,
                    ))?;
                    pdl::launch(s, fu, (width / 128, wmax), 256, su, (
                        x, x_stride, route, experts, self.w3.trellis.ptr(), self.w3.svh.ptr(), self.w3.suh.ptr(), sh[1].view.trellis,
                        sh[1].view.svh, sh[1].view.suh, ws.yg.ptr(), self.w2.suh.ptr(), sh[2].view.suh, ws.xd.ptr(),
                        width | dims << 16, limit,
                    ))?;
                } else if ws.lean {
                    // gate (f32 [positions][width]), then up over the same rotated buffer with the SwiGLU + down's
                    // rotation in its tile output (no up outputs stored); the same bits as gate / up + moe_pact
                    let rot1 = |suh: DevPtr, sh_suh: DevPtr| {
                        pdl::launch(s, &kern.rot1, (dims.div_ceil(512), items), 128, 0, (x, x_f32, x_stride, route, suh, sh_suh,
                            ws.xg.ptr(), dims))
                    };
                    rot1(self.w1.suh.ptr(), sh[0].view.suh)?;
                    pdl::launch(
                        s,
                        if rg { kern.ring(ro, bits, sh[0].view.bits)? } else { kern.pmm(bits, sh[0].view.bits, false, ws.pf, ws.wide)? },
                        (width / 128, wmax),
                        256,
                        psmem,
                        (
                            ws.xg.ptr(), null, route, experts, self.w1.trellis.ptr(), null, self.w1.svh.ptr(), null,
                            sh[0].view.trellis, null, sh[0].view.svh, null, ws.yg.ptr(), null, width, dims, 1u32,
                        ),
                    )?;
                    rot1(self.w3.suh.ptr(), sh[1].view.suh)?;
                    pdl::launch(
                        s,
                        if rg { kern.ring(ro + 2, bits, sh[1].view.bits)? } else { kern.pmmup(bits, sh[1].view.bits, ws.wide)? },
                        (width / 128, wmax),
                        256,
                        psmem,
                        (
                            ws.xg.ptr(), route, experts, self.w3.trellis.ptr(), self.w3.svh.ptr(), sh[1].view.trellis,
                            sh[1].view.svh, ws.yg.ptr(), self.w2.suh.ptr(), sh[2].view.suh, ws.xd.ptr(), width | dims << 16, limit,
                        ),
                    )?;
                } else if ws.fuse_act {
                    // gate and up (f32 [positions][width] each) with the SwiGLU + down's rotation in the epilogue
                    pdl::launch(
                        s,
                        if rg { kern.ring(ro + 1, bits, sh[0].view.bits)? } else { kern.pmm(bits, sh[0].view.bits, true, ws.pf, ws.wide)? },
                        (width / 128, 2 * wmax),
                        256,
                        psmem,
                        (
                            ws.xg.ptr(), ws.xu.ptr(), route, experts, self.w1.trellis.ptr(), self.w3.trellis.ptr(),
                            self.w1.svh.ptr(), self.w3.svh.ptr(), sh[0].view.trellis, sh[1].view.trellis, sh[0].view.svh,
                            sh[1].view.svh, ws.yg.ptr(), ws.yu.ptr(), width | dims << 16, ws.pcnt.ptr(), self.w2.suh.ptr(),
                            sh[2].view.suh, ws.xd.ptr(), limit,
                        ),
                    )?;
                } else {
                // gate and up: y f32 [positions][width] each
                pdl::launch(
                    s,
                    kern.pmm(bits, sh[0].view.bits, false, ws.pf, ws.wide)?,
                    (width / 128, 2 * wmax),
                    256,
                    fe_exl3::gpu::PGEMM_SMEM,
                    (
                        ws.xg.ptr(), ws.xu.ptr(), route, experts, self.w1.trellis.ptr(), self.w3.trellis.ptr(), self.w1.svh.ptr(),
                        self.w3.svh.ptr(), sh[0].view.trellis, sh[1].view.trellis, sh[0].view.svh, sh[1].view.svh, ws.yg.ptr(),
                        ws.yu.ptr(), width, dims, 1u32,
                    ),
                )?;
                pdl::launch(
                    s,
                    &kern.pact,
                    (width.div_ceil(512), items),
                    128,
                    0,
                    (ws.yg.ptr(), ws.yu.ptr(), route, self.w2.suh.ptr(), sh[2].view.suh, ws.xd.ptr(), width, limit),
                )?;
                }
                if sh[2].view.bits != sh[0].view.bits && kern.pmm(bits, sh[2].view.bits, false, ws.pf, ws.wide).is_err() {
                    return Err(Error::msg("no pmm form for the shared down width"));
                }
                pdl::launch(
                    s,
                    if rg { kern.ring(ro, bits, sh[2].view.bits)? } else { kern.pmm(bits, sh[2].view.bits, false, ws.pf, ws.wide)? },
                    (dims / 128, wmax),
                    256,
                    psmem,
                    (
                        ws.xd.ptr(), null, route, experts, self.w2.trellis.ptr(), null, self.w2.svh.ptr(), null, sh[2].view.trellis,
                        null, sh[2].view.svh, null, ws.yd.ptr(), null, dims, width, if ws.ybf16 { 0u32 } else { 1 },
                    ),
                )?;
                pdl::launch(s, &kern.pcombine, (dims.div_ceil(512), rows), 128, 0, (ws.yd.ptr(), route, wts, out, dims, ws.ybf16 as u32))?;
                return Ok(());
            }
            pdl::launch(
                s,
                kern.prompt(false, bits, sh[0].view.bits)?,
                (width / 128, wmax),
                256,
                PGU_SMEM,
                (
                    ws.xg.ptr(), ws.xu.ptr(), route, experts, self.w1.trellis.ptr(), self.w3.trellis.ptr(), self.w1.svh.ptr(),
                    self.w3.svh.ptr(), sh[0].view.trellis, sh[1].view.trellis, sh[0].view.svh, sh[1].view.svh,
                    self.w2.suh.ptr(), sh[2].view.suh, ws.xd.ptr(), dims, width, limit,
                ),
            )?;
            pdl::launch(
                s,
                kern.prompt(true, bits, sh[2].view.bits)?,
                (dims / 128, wmax),
                256,
                PDN_SMEM,
                (ws.xd.ptr(), route, experts, self.w2.trellis.ptr(), self.w2.svh.ptr(), sh[2].view.trellis, sh[2].view.svh,
                 ws.yd.ptr(), dims, width, ws.ybf16 as u32),
            )?;
            pdl::launch(s, &kern.pcombine, (dims.div_ceil(512), rows), 128, 0, (ws.yd.ptr(), route, wts, out, dims, ws.ybf16 as u32))?;
        }
        Ok(())
    }

    /// The prompt path of a mixed-width layer (no shared expert): route by counting (no shared place), moe_rot, the
    /// split path's expert GEMMs at each work item's width (moe_pmm_mix: k-exl3's prompt tile, 128-row items), the
    /// activation (moe_pact_x), down, the combine over the routed slots. fp32-tolerance equal to the grouped path.
    #[allow(clippy::too_many_arguments)]
    fn forward_prompt_mix(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoePromptWorkspace,
        tab: &DeviceBuffer<u32>,
    ) -> Result<()> {
        let MoeShape { experts, topk, dims, width, .. } = self.shape;
        if rows == 0 || rows > ws.max_rows || topk != ws.topk || dims != ws.dims || width != ws.width || experts != ws.experts {
            return Err(Error::msg(format!("MoE prompt: {rows} rows / shape {:?} vs workspace (max {} rows)", self.shape, ws.max_rows)));
        }
        if !ws.split || ws.lean || (ws.xu.len() as u64) < rows as u64 * (topk + 1) as u64 * dims as u64 {
            return Err(Error::msg("MoE prompt: a mixed-width layer needs the split, not lean, workspace (MoePromptWorkspace::new on the layer)"));
        }
        let x_f32 = match x_dtype {
            Dtype::Bf16 => 0u32,
            Dtype::F32 => 1,
            _ => return Err(Error::msg("MoE input: bf16 or f32")),
        };
        let (mode, p0, p1) = self.act_args();
        let items = rows * (topk + 1);
        let cap = experts + 1;
        let extra = 6 + 3 * cap + 3 * items + rows;
        // the one-launch form (`wide`): plain, or with the cp.async weight ring (FE_MOE_RING=2, the default), on 64-row
        // items with FE_MOE_BM64=1; 128-row items otherwise
        let fx = if !ws.wide { None } else if ws.ring == 2 && ws.bm64 { Some(2) } else if ws.ring == 2 { Some(1) } else { Some(0) };
        let bm = if fx == Some(2) { 64 } else { 128 };
        let wmax = prompt_work_max_bm(rows, topk, experts, bm);
        let route = ws.route.ptr();
        let null = DevPtr(0);
        s.memset_d32(route.add::<u32>(extra as usize), 0, (1 + 3 * experts) as usize)?;
        unsafe {
            pdl::launch(s, &kern.proute_count, ((rows * topk).div_ceil(256), 1), 256, 0, (ids, rows, topk, experts, route, cap))?;
            pdl::launch(s, &kern.proute_scan_ns, (1, 1), 1024, 0, (ids, route, experts, bm))?;
            pdl::launch(s, &kern.proute_place_ns, (items.div_ceil(256), 1), 256, 0, (ids, route, experts))?;
            pdl::launch(s, &kern.rot, (dims.div_ceil(512), items), 128, 0,
                (x, x_f32, x_stride, route, self.w1.suh.ptr(), self.w3.suh.ptr(), null, null, ws.xg.ptr(), ws.xu.ptr(), dims))?;
            // `wide` (default): one launch for every width, the small-row tile for items of up to 64 rows; else one
            // launch per width code the layer has (a work item of another width returns at once). The same bits.
            let one = fx.is_some();
            if let Some(i) = fx {
                let (f, smem) = &kern.pmmx_mix[i];
                pdl::launch(s, f, (width / 128, 2 * wmax), 256, *smem, (
                    ws.xg.ptr(), ws.xu.ptr(), route, experts, self.w1.trellis.ptr(), self.w3.trellis.ptr(), self.w1.svh.ptr(),
                    self.w3.svh.ptr(), tab.ptr(), 0u32, ws.yg.ptr(), ws.yu.ptr(), width, dims, 1u32,
                ))?;
            }
            for (i, b2) in MIX_B2.iter().enumerate() {
                if !one && self.w1.b2.contains(b2) {
                    pdl::launch(s, &kern.pmm_mix[i], (width / 128, 2 * wmax), 256, fe_exl3::gpu::PGEMM_SMEM, (
                        ws.xg.ptr(), ws.xu.ptr(), route, experts, self.w1.trellis.ptr(), self.w3.trellis.ptr(), self.w1.svh.ptr(),
                        self.w3.svh.ptr(), tab.ptr(), 0u32, ws.yg.ptr(), ws.yu.ptr(), width, dims, 1u32,
                    ))?;
                }
            }
            pdl::launch(s, &kern.pact_x, (width.div_ceil(512), items), 128, 0,
                (ws.yg.ptr(), ws.yu.ptr(), route, self.w2.suh.ptr(), ws.xd.ptr(), width, mode, p0, p1))?;
            if let Some(i) = fx {
                let (f, smem) = &kern.pmmx_mix[i];
                pdl::launch(s, f, (dims / 128, wmax), 256, *smem, (
                    ws.xd.ptr(), null, route, experts, self.w2.trellis.ptr(), null, self.w2.svh.ptr(), null, tab.ptr(), 2u32,
                    ws.yd.ptr(), null, dims, width, if ws.ybf16 { 0u32 } else { 1 },
                ))?;
            }
            for (i, b2) in MIX_B2.iter().enumerate() {
                if !one && self.w2.b2.contains(b2) {
                    pdl::launch(s, &kern.pmm_mix[i], (dims / 128, wmax), 256, fe_exl3::gpu::PGEMM_SMEM, (
                        ws.xd.ptr(), null, route, experts, self.w2.trellis.ptr(), null, self.w2.svh.ptr(), null, tab.ptr(), 2u32,
                        ws.yd.ptr(), null, dims, width, if ws.ybf16 { 0u32 } else { 1 },
                    ))?;
                }
            }
            pdl::launch(s, &kern.pcombine_ns, (dims.div_ceil(512), rows), 128, 0, (ws.yd.ptr(), route, wts, out, dims, ws.ybf16 as u32))?;
        }
        Ok(())
    }

    /// The per-(row, slot) path (D0).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_items(
        &self,
        kern: &Kernels,
        s: &Stream,
        x: DevPtr,
        x_dtype: Dtype,
        x_stride: u32,
        ids: DevPtr,
        wts: DevPtr,
        out: DevPtr,
        rows: u32,
        ws: &MoeWorkspace,
    ) -> Result<()> {
        if let Some(tab) = &self.mixed {
            return self.forward_items_mix(kern, s, x, x_dtype, x_stride, ids, wts, out, rows, ws, tab);
        }
        let sh = self.shared.as_ref().ok_or_else(|| Error::msg("MoE layer without its shared expert"))?;
        let MoeShape { experts, topk, dims, width, bits, act } = self.shape;
        let limit = act.limit()?;
        if rows == 0 || rows > ws.max_rows || topk != ws.topk || dims != ws.dims || width != ws.width {
            return Err(Error::msg(format!("MoE: {rows} rows / shape {:?} vs workspace (max {} rows)", self.shape, ws.max_rows)));
        }
        let x_f32 = match x_dtype {
            Dtype::Bf16 => 0u32,
            Dtype::F32 => 1,
            _ => return Err(Error::msg("MoE input: bf16 or f32")),
        };
        let slots = topk + 1;
        let items = rows * slots;
        let null = DevPtr(0);
        unsafe {
            // 1. gate / up inputs
            pdl::launch(
                s,
                &kern.rot_in,
                (dims.div_ceil(512), items),
                128,
                0,
                (
                    x, x_f32, x_stride, ids, topk, experts, self.w1.suh.ptr(), self.w3.suh.ptr(), sh[0].view.suh,
                    sh[1].view.suh, ws.xg.ptr(), ws.xu.ptr(), dims,
                ),
            )?;
            // 2. / 3. gate and up: routed slots, then the shared slot (its own width)
            let (sk, wk) = self.plan_gu;
            let gemv = |f: &Function, a: [DevPtr; 4], b: [DevPtr; 4], slot0: u32, nslots: u32, n: u32, k: u32, sk: u32, wk: u32| {
                let mats = if b[0].is_null() { 1 } else { 2 };
                pdl::launch(
                    s,
                    f,
                    (n / 128 * sk, rows * nslots * mats),
                    wk * 32,
                    wk * 128 * 4,
                    (a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3], ids, topk, experts, slot0, nslots, ws.z.ptr(),
                     ws.counters.ptr(), n, k, sk, 1u32),
                )
            };
            gemv(
                kern.gemv(bits, wk)?,
                [ws.xg.ptr(), self.w1.trellis.ptr(), self.w1.svh.ptr(), ws.yg.ptr()],
                [ws.xu.ptr(), self.w3.trellis.ptr(), self.w3.svh.ptr(), ws.yu.ptr()],
                0,
                topk,
                width,
                dims,
                sk,
                wk,
            )?;
            gemv(
                kern.gemv(sh[0].view.bits, wk)?,
                [ws.xg.ptr(), sh[0].view.trellis, sh[0].view.svh, ws.yg.ptr()],
                [ws.xu.ptr(), sh[1].view.trellis, sh[1].view.svh, ws.yu.ptr()],
                topk,
                1,
                width,
                dims,
                sk,
                wk,
            )?;
            // 4. SwiGLU, rotated for down
            pdl::launch(
                s,
                &kern.act,
                (width.div_ceil(512), items),
                128,
                0,
                (ws.yg.ptr(), ws.yu.ptr(), ids, topk, experts, self.w2.suh.ptr(), sh[2].view.suh, ws.xd.ptr(), width, limit),
            )?;
            // 5. / 6. down
            let (sk, wk) = self.plan_d;
            gemv(
                kern.gemv(bits, wk)?,
                [ws.xd.ptr(), self.w2.trellis.ptr(), self.w2.svh.ptr(), ws.yd.ptr()],
                [null; 4],
                0,
                topk,
                dims,
                width,
                sk,
                wk,
            )?;
            gemv(
                kern.gemv(sh[2].view.bits, wk)?,
                [ws.xd.ptr(), sh[2].view.trellis, sh[2].view.svh, ws.yd.ptr()],
                [null; 4],
                topk,
                1,
                dims,
                width,
                sk,
                wk,
            )?;
            // 7. combine
            pdl::launch(
                s,
                &kern.combine,
                (dims.div_ceil(512), rows),
                128,
                0,
                (ws.yd.ptr(), ids, wts, topk, experts, 1u32, null, out, dims),
            )?;
        }
        Ok(())
    }
}

/// Scratch of `MoeLayer::forward` (one per stream; layers of the same shape share it).
pub struct MoeWorkspace {
    pub max_rows: u32,
    pub topk: u32,
    pub dims: u32,
    pub width: u32,
    /// gate / up rotated inputs, fp16 [rows * (topk + 1)][dims]
    pub xg: DeviceBuffer<u16>,
    pub xu: DeviceBuffer<u16>,
    /// gate / up outputs, f32 [rows * (topk + 1)][width]
    pub yg: DeviceBuffer<f32>,
    pub yu: DeviceBuffer<f32>,
    /// down's rotated inputs, fp16 [rows * (topk + 1)][width]
    pub xd: DeviceBuffer<u16>,
    /// down outputs a slot, f32 [rows * (topk + 1)][dims]
    pub yd: DeviceBuffer<f32>,
    /// split partials [launch item][matrix][sk][n] and arrival counters [launch item][matrix][n / 128] (zero at rest)
    pub z: DeviceBuffer<f32>,
    pub counters: DeviceBuffer<u32>,
    /// grouped path: the route (k-moe grouped.rs `Route`), gate / up partials f32 [positions][2][sk][width], the
    /// (place, 128 columns) and (row, 128 columns) arrival counters (zero at rest)
    pub route: DeviceBuffer<u32>,
    pub zg: DeviceBuffer<f32>,
    pub cnt_gu: DeviceBuffer<u32>,
    pub cnt_d: DeviceBuffer<u32>,
    /// ready flags (place p: [2 p] = the epoch its down input was completed in, [2 p + 1] = epilogues so far, zero at
    /// rest) and the persistent epoch counter the route advances; down waits for its place's flag instead of the whole
    /// gate / up grid unless FE_MOE_READY=0
    pub ready: DeviceBuffer<u32>,
    pub epoch: DeviceBuffer<u32>,
    pub use_ready: bool,
}

impl MoeWorkspace {
    pub fn new(layer: &MoeLayer, max_rows: u32) -> Result<Self> {
        let MoeShape { topk, dims, width, .. } = layer.shape;
        let items = (max_rows * (topk + 1)) as usize;
        let launch_items = (max_rows * topk) as usize * 2; // the routed gate / up launch is the biggest
        let z = launch_items * (layer.plan_gu.0 * width).max(layer.plan_d.0 * dims) as usize;
        let cnt = launch_items * (width.max(dims) / 128) as usize;
        let cap = ((max_rows * topk).min(layer.shape.experts) + 1) as usize;
        let route_words = 6 + 3 * cap + 4 * items + max_rows as usize;
        Ok(Self {
            route: DeviceBuffer::zeroed(route_words)?,
            zg: DeviceBuffer::alloc((items * 2 * (layer.plan_gu.0 * width) as usize).max(4))?,
            cnt_gu: DeviceBuffer::zeroed(cap * (width / 128) as usize)?,
            cnt_d: DeviceBuffer::zeroed(max_rows as usize * (dims / 128) as usize)?,
            ready: DeviceBuffer::zeroed(2 * cap)?,
            epoch: DeviceBuffer::zeroed(1)?,
            use_ready: !std::env::var("FE_MOE_READY").is_ok_and(|v| v == "0"),
            max_rows,
            topk,
            dims,
            width,
            xg: DeviceBuffer::alloc(items * dims as usize)?,
            xu: DeviceBuffer::alloc(items * dims as usize)?,
            yg: DeviceBuffer::alloc(items * width as usize)?,
            yu: DeviceBuffer::alloc(items * width as usize)?,
            xd: DeviceBuffer::alloc(items * width as usize)?,
            yd: DeviceBuffer::alloc(items * dims as usize)?,
            z: DeviceBuffer::alloc(z.max(4))?,
            counters: DeviceBuffer::zeroed(cnt.max(1))?,
        })
    }
}

/// Upper bound of the prompt path's work items (place, 64-row tile) for `rows` rows.
pub fn prompt_work_max(rows: u32, topk: u32, experts: u32) -> u32 {
    prompt_work_max_bm(rows, topk, experts, PROMPT_BM)
}

/// The same for `bm`-row tiles.
pub fn prompt_work_max_bm(rows: u32, topk: u32, experts: u32, bm: u32) -> u32 {
    (rows * topk).div_ceil(bm) + experts + rows.div_ceil(bm) + 1
}

/// Scratch of `MoeLayer::forward_prompt` for up to `max_rows` rows (positions = rows x (topk + 1)): at 4096 rows of
/// a TP2 rank ~1.24 GB (gate / up inputs fp16, down outputs f32 per position).
pub struct MoePromptWorkspace {
    pub max_rows: u32,
    pub topk: u32,
    pub dims: u32,
    pub width: u32,
    pub experts: u32,
    pub route: DeviceBuffer<u32>,
    pub xg: DeviceBuffer<u16>,
    pub xu: DeviceBuffer<u16>,
    pub xd: DeviceBuffer<u16>,
    /// down outputs a position, f32 [positions][dims] (bf16 in the first half with `ybf16`)
    pub yd: DeviceBuffer<f32>,
    /// bf16 slot outputs (FE_MOE_PROMPT_BF16=1 at construction): half the buffer's traffic, bf16 noise in the sum
    pub ybf16: bool,
    /// the split path (default; FE_MOE_PROMPT=fused at construction: the fused one): gate / up outputs f32
    /// [positions][width] each
    pub split: bool,
    pub yg: DeviceBuffer<f32>,
    pub yu: DeviceBuffer<f32>,
    /// split path: SwiGLU + down's rotation in the gate / up GEMM's epilogue (moe_pmmgu; FE_MOE_PACT=1 at construction:
    /// its own launch, moe_pact; the same bits)
    pub fuse_act: bool,
    /// the input rotation a block a position (moe_prot, FE_MOE_PROT=1 at construction; default moe_rot: measured equal,
    /// 4.09 vs 3.9 ms at 4096 rows; the same bits)
    pub prot: bool,
    /// moe_pmmgu's arrival counters [work items max][16] (zero at rest)
    pub pcnt: DeviceBuffer<u32>,
    /// split path: the expert GEMMs' L2 weight prefetch (FE_MOE_PF=1 at construction; default off: it measured no faster,
    /// 18.9 vs 17.0 ms for gate / up at 4096 rows; the same bits)
    pub pf: bool,
    /// FE_MOE_DIAG=<form> at construction: the expert GEMMs' diagnostic forms (moe_pmmd{form}_r3s5: a mask, 7p / 7r the
    /// bare stream with the prefetch / the ring; timing only: wrong results; gate / up then down, pact separate);
    /// "r": moe_pmmr_r3s5 (the 128-row tile with the ring, real results)
    pub diag: String,
    /// split path: items of up to 64 rows (an expert's ~64 at 4096 rows) on the 64 x 256 tile (FE_MOE_WIDE=0 at
    /// construction: off; the same bits)
    pub wide: bool,
    /// split path with the small-row tile: the weight-ring forms (FE_MOE_RING at construction: 2 cp.async, the default; 1
    /// TMA; 0 none; the same bits)
    pub ring: u32,
    /// with the cp.async ring: 64-row work items, every item on the small-row tile (FE_MOE_BM64=1 at construction;
    /// the same bits: a row's sums do not depend on the tile)
    pub bm64: bool,
    /// split path (default; FE_MOE_LEAN=0 at construction: off): gate then up over one rotated buffer (xg), the SwiGLU + down's
    /// rotation in up's tile output: no xu / yu (263 instead of 367 KB a row at topk 6, dims 5120, width 1152); the same
    /// bits. Set at construction only (the buffers are sized by it).
    pub lean: bool,
    /// lean path: the rotation inside the gate / up GEMMs (FE_MOE_XROT=1 at construction; 64-row work items, no
    /// moe_rot1; the same bits); falls back to moe_rot1 for f32 activations or 6-bit shared experts
    pub xrot: bool,
}

impl MoePromptWorkspace {
    pub fn new(layer: &MoeLayer, max_rows: u32) -> Result<Self> {
        let MoeShape { experts, topk, dims, width, .. } = layer.shape;
        let items = (max_rows * (topk + 1)) as usize;
        let cap = experts as usize + 1;
        // mixed-width layers: the split path, not lean (moe_pmm_mix over the gate / up / down buffers)
        let split = layer.is_mixed() || !std::env::var("FE_MOE_PROMPT").is_ok_and(|v| v == "fused");
        let lean = split && !layer.is_mixed() && !std::env::var("FE_MOE_LEAN").is_ok_and(|v| v == "0");
        let xrot_env = std::env::var("FE_MOE_XROT").unwrap_or_default();
        // FE_MOE_XROT=2: no rotated-activation buffer at all (forward_prompt then needs the rotating forms: bf16
        // activations, shared experts of up to 5 bits)
        let xstrict = lean && xrot_env == "2";
        let words = 6 + 3 * cap + 3 * items + max_rows as usize + 1 + 3 * experts as usize
            + 2 * prompt_work_max_bm(max_rows, topk, experts, 64) as usize;
        Ok(Self {
            max_rows,
            topk,
            dims,
            width,
            experts,
            route: DeviceBuffer::zeroed(words)?,
            xg: DeviceBuffer::alloc(if xstrict { 1 } else { items * dims as usize })?,
            xu: DeviceBuffer::alloc(if split && lean { 1 } else { items * dims as usize })?,
            xd: DeviceBuffer::alloc(items * width as usize)?,
            yd: DeviceBuffer::alloc(items * dims as usize)?,
            ybf16: std::env::var("FE_MOE_PROMPT_BF16").is_ok_and(|v| v == "1"),
            split,
            yg: DeviceBuffer::alloc(if split { items * width as usize } else { 1 })?,
            yu: DeviceBuffer::alloc(if split && !lean { items * width as usize } else { 1 })?,
            fuse_act: !std::env::var("FE_MOE_PACT").is_ok_and(|v| v == "1"),
            prot: std::env::var("FE_MOE_PROT").is_ok_and(|v| v == "1"),
            pcnt: DeviceBuffer::zeroed(16 * prompt_work_max_bm(max_rows, topk, experts, 64) as usize)?,
            pf: std::env::var("FE_MOE_PF").is_ok_and(|v| v == "1"),
            diag: std::env::var("FE_MOE_DIAG").ok().filter(|v| v != "0").unwrap_or_default(),
            wide: !std::env::var("FE_MOE_WIDE").is_ok_and(|v| v == "0"),
            // w11b2 (4096 rows, bitwise, racecheck / synccheck clean): wide + cp.async ring 30.89 ms, + lean 29.01 (old path
            // 34.5, wide alone 31.1)
            ring: std::env::var("FE_MOE_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
            bm64: std::env::var("FE_MOE_BM64").is_ok_and(|v| v == "1"),
            lean,
            xrot: xrot_env == "1" || xrot_env == "2",
        })
    }

    pub fn bytes(&self) -> usize {
        self.route.bytes() + self.xg.bytes() + self.xu.bytes() + self.xd.bytes() + self.yd.bytes() + self.yg.bytes() + self.yu.bytes() + self.pcnt.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_offsets_and_table() {
        // 4608 x 1152 gate / up: 288 x 72 tiles; widths 1.5 .. 4.0 bits
        let tiles = 288 * 72;
        let b2 = [3u32, 8, 4, 6, 5, 7];
        let (off, total) = pack_offsets(tiles, &b2);
        assert_eq!(off[0], 0);
        assert_eq!(off[1], tiles * 12);
        assert_eq!(off[2], tiles * (12 + 32));
        assert_eq!(total, tiles * 4 * b2.iter().sum::<u32>() as usize);
        // a uniform layer's offsets are the uniform kernels' e * words
        let (u, _) = pack_offsets(tiles, &[6; 5]);
        assert!(u.iter().enumerate().all(|(e, &o)| o == e * tiles * 8 * 3));
        let (doff, _) = pack_offsets(72 * 288, &[8; 6]);
        let t = mix_table(&off, &b2, &doff, &[8; 6]).unwrap();
        assert_eq!(t.len(), 24);
        assert_eq!(&t[4..8], &[(tiles * 12) as u32, 8, (72 * 288 * 32) as u32, 8]);
        assert!(mix_table(&[1usize << 33], &[4], &[0], &[4]).is_err());
        assert!(mix_table(&off, &b2[..5], &doff, &[8; 6]).is_err());
        // a full E255 rank layer fits u32 word offsets: 384 experts at 4 bits, TP1 widths
        let (_, big) = pack_offsets(288 * 144, &[8; 384]);
        assert!(big < u32::MAX as usize);
    }

    #[test]
    fn act_reference_is_the_hf_formula() {
        // HF Inkling2SoftcappedSwiGLU: tanh(g / 4) * 4 * sigmoid(g) * tanh(u / 25) * 25
        let hf = |g: f64, u: f64| (g / 4.0).tanh() * 4.0 * (1.0 / (1.0 + (-g).exp())) * ((u / 25.0).tanh() * 25.0);
        for &(g, u) in &[(0.0, 1.0), (0.3, -2.0), (-7.5, 40.0), (12.0, -60.0), (1e-3, 3.0), (5.0, 0.05)] {
            let a = Act::INKLING.reference(g, u);
            assert!((a - hf(g, u)).abs() <= 1e-15 * hf(g, u).abs().max(1.0), "{g} {u}");
        }
        // bounded by the caps: |out| < 4 * 25
        assert!(Act::INKLING.reference(1e4, 1e4).abs() <= 100.0);
        // DeepSeek's clamp: silu(min(g, 10)) * clamp(u, -10, 10)
        let c = Act::Clamp(10.0).reference(12.0, -11.0);
        assert!((c - 10.0 / (1.0 + (-10f64).exp()) * -10.0).abs() < 1e-12);
        assert_eq!(Act::INKLING.kernel_args(), (1, 4.0, 25.0));
        assert_eq!(Act::INKLING_BF16.kernel_args(), (2, 4.0, 25.0));
        // the bf16 form is the f32 one on bf16 inputs, rounded to bf16
        let b = Act::INKLING_BF16.reference(0.3, -2.0);
        assert_eq!(fe_exl3::half::bf16_to_f32(fe_exl3::half::f32_to_bf16(b as f32)) as f64, b);
        assert!((b - hf(0.30078125, -2.0)).abs() < 1e-2 * hf(0.3, -2.0).abs());
        assert_eq!(Act::Clamp(10.0).kernel_args(), (0, 10.0, 0.0));
        assert!(Act::INKLING.limit().is_err());
    }
}
