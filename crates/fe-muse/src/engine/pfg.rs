//! musev: prompt-row W4A16 linears (qkvg / o in prefill) on k-muse pfg.rs muse_pf416, a tiled tensor-core GEMM with
//! q4f_gemv_f4_x1's bits for every row (same dequant, same k16 products, same K split and part order). On by default
//! from PF_MIN rows; MUSE_PFG=0: off (q4f_gemv_f4_x1 as before), MUSE_PFG=N: from N rows.
use super::*;

pub struct Pfg {
    xbf: Function,
    f: Function,
    /// muse_pf416b (bf16 y)
    fb: Function,
    /// x as bf16 [PF_MAX][max k]
    pub(super) xb: DeviceBuffer<u16>,
    pub min_rows: usize,
    /// widest k taken: PF_K (MUSE_PFG_WIDE=0: D, the target's own linears only, as before)
    pub max_k: usize,
    /// off: gemv_f4 as before (musev-gbench --pf compares the two)
    pub on: std::cell::Cell<bool>,
}

const PF_MIN: usize = 64;
/// the widest k it takes: the DFlash2 drafter's fc (5 taps x D; q4f_gemv_f4_x1 before, n / 16 reads of x from L2)
pub(super) const PF_K: usize = 5 * D;
/// k-muse PF416_SMEM
pub(super) const PF416_SMEM: u32 = 3 * (64 * 128 + 128 * 32 + 128 * 4);

impl Pfg {
    pub(super) fn from_env(mm: &Module) -> Result<Option<Pfg>> {
        let min_rows: usize = match std::env::var("MUSE_PFG") {
            Err(_) => PF_MIN,
            Ok(v) => v.parse().map_err(|_| anyhow::anyhow!("MUSE_PFG={v}: 0 (off) or the smallest row count it takes"))?,
        };
        if min_rows == 0 {
            return Ok(None);
        }
        Ok(Some(Pfg { xbf: mm.function("muse_x_bf16")?, f: { let f = mm.function("muse_pf416")?; f.set_smem_carveout(100)?; f },
            fb: { let f = mm.function("muse_pf416b")?; f.set_smem_carveout(100)?; f },
            xb: DeviceBuffer::zeroed(PF_MAX.max(DEC_MAX) * PF_K)?, min_rows, on: std::cell::Cell::new(true),
            max_k: if std::env::var("MUSE_PFG_WIDE").is_ok_and(|v| v == "0") { D } else { PF_K } }))
    }
}

impl Pfg {
    /// (muse_x_bf16, muse_pf416) when this GEMM goes through muse_pf416 (gemv_pfg's test)
    pub(super) fn takes(&self, rows: usize, n: usize, k: usize, ks: usize) -> Option<(&Function, &Function)> {
        if !self.on.get() || rows < self.min_rows || rows > PF_MAX.max(DEC_MAX) || k > self.max_k || n % 128 != 0 || k % (64 * ks) != 0 {
            return None;
        }
        Some((&self.xbf, &self.f))
    }
}

impl Model {
    /// A prompt forward of `rows` whose layers' qkvg all go through muse_pf416 from the bf16 x that the fused norm
    /// writes (MUSE_FUSE): the f32 hf is then never read, and the norm need not write it.
    pub(super) fn pf_takes_xb(&self, rows: usize) -> bool {
        self.pfg.as_ref().is_some_and(|p| p.on.get() && rows >= p.min_rows && rows <= PF_MAX && D <= p.max_k)
            && std::env::var("MUSE_PF_HF").map_or(true, |v| v != "1")
    }

    /// gemv_f4_raw through muse_pf416 when MUSE_PFG takes `rows`; false: not taken. `ks` = gemv_f4_raw's split.
    pub(super) unsafe fn gemv_pfg(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, codes: DevPtr,
        sf: DevPtr, ws: DevPtr, n: usize, k: usize, ks: usize) -> Result<bool> {
        unsafe { self.gemv_pfg_o(y, ldy, x, ldx, rows, codes, sf, ws, n, k, ks, false) }
    }

    /// `gemv_pfg`; o16: y is bf16 (muse_pf416b)
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_pfg_o(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, codes: DevPtr,
        sf: DevPtr, ws: DevPtr, n: usize, k: usize, ks: usize, o16: bool) -> Result<bool> {
        let Some(p) = &self.pfg else { return Ok(false) };
        if !p.on.get() || rows < p.min_rows || rows > PF_MAX.max(DEC_MAX) || k > p.max_k || n % 128 != 0 || k % (64 * ks) != 0 {
            return Ok(false);
        }
        let s = &self.s;
        // the layer's input RMSNorm already wrote this x as bf16 into xb (forward, MUSE_FUSE)
        // (Split: or the bf16 copy of the hf rows at hf_src, at hf_xb)
        let (xbp, src) = (self.hf_xb.get(), self.hf_src.get());
        let pre = (x == self.b.hf.ptr() && xbp == p.xb.ptr()) || (!src.is_null() && x == src && !xbp.is_null());
        let xb = if pre { xbp } else { p.xb.ptr() };
        unsafe {
            if !pre { s.launch(&p.xbf, ((rows * k / 2) as u32).div_ceil(256), 256, 0, (p.xb.ptr(), x, ldx as u32, rows as u32, k as u32))?; }
            s.launch(if o16 { &p.fb } else { &p.f }, (rows.div_ceil(64) as u32, (n / 128) as u32), 256, PF416_SMEM,
                (y, ldy as u32, xb, rows as u32, k as u32, codes, sf, ws, 1.0f32, (k / ks) as u32))?;
        }
        Ok(true)
    }

    /// musev-gbench --pf: layer `li`'s qkvg and o at m prompt rows (random bf16-valued x), q4f_gemv_f4_x1 then
    /// muse_pf416: (name, ms before, ms after, differing f32 words).
    pub fn bench_pf(&self, li: usize, m: usize, reps: usize) -> Result<Vec<(&'static str, f64, f64, usize)>> {
        let mut seed = 0x51ed_270b_a3c9_44f1u64 ^ m as u64;
        let mut rnd = |len: usize| -> Vec<f32> {
            (0..len).map(|_| {
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                let u = (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
                u * 3.0
            }).collect()
        };
        let (hf, ao) = (rnd(m * D), rnd(m * NQ * HD));
        unsafe {
            self.s.memcpy_htod(self.b.hf.ptr(), &hf)?;
            self.s.memcpy_htod(self.b.ao.ptr(), &ao)?;
        }
        let mut out = vec![];
        for (name, which) in [("qkvg", 0), ("o", 1)] {
            let mut ms = [0.0f64; 2];
            let mut outs: Vec<Vec<f32>> = vec![];
            for pass in 0..2 {
                if let Some(p) = &self.pfg {
                    p.on.set(pass == 1);
                }
                let l = &self.layers[li];
                let b = &self.b;
                let (y, ny) = if which == 0 { (b.qkvg.ptr(), m * LDQKVG) } else { (b.y.ptr(), m * D) };
                let call = || unsafe {
                    if which == 0 { self.gemv_f4(b.qkvg.ptr(), LDQKVG, b.hf.ptr(), D, m, &l.qkvg) } else { self.gemv_f4(b.y.ptr(), D, b.ao.ptr(), NQ * HD, m, &l.o) }
                };
                self.s.memset_d8(y, 0, ny * 4)?;
                call()?;
                self.s.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    call()?;
                }
                self.s.sync()?;
                ms[pass] = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
                let mut v = vec![0f32; ny];
                unsafe { self.s.memcpy_dtoh(&mut v, y)? };
                outs.push(v);
            }
            if let Some(p) = &self.pfg {
                p.on.set(true);
            }
            let diff = outs[0].iter().zip(&outs[1]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            out.push((name, ms[0], ms[1], diff));
        }
        Ok(out)
    }
}
