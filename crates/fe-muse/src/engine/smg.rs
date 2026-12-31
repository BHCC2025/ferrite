//! musev: one-pass small-M W4A16 GEMV for decode / verify rows (k-muse smg.rs muse_gemv4ms: x staged once a CTA in
//! shared memory, all rows in one pass), the same bits a row as muse_gemv416 / 432 (same ksplit, same reduce kernel).
//! On by default where it is faster on an RTX PRO 4000 (musev-gbench): up to 8 rows whose x fits G41X_XS through
//! muse_gemv41x (x of the split loaded once a CTA), else muse_gemv4ms for unsplit or long-K linears (lm_head, the
//! drafter's fc / down / gate_up) from 2 rows and the other split ones from 12; the MLP (muse_gemv44ms) from 17. MUSE_SMG=0: off; MUSE_SMG=N: from N rows for every linear; MUSE_SMG_NOSTAGE: muse_gemv4m.
use super::*;

pub struct Smg {
    xbf: Function,
    g4m: Function,
    g4ms: Function,
    g44m: Function,
    g41x: Function,
    g44ms: Function,
    g44msx: Function,
    redq: Function,
    /// one-pass MLP buffers (64 rows): quantized activations, their scales, partials
    dac: DeviceBuffer<u8>,
    dasf: DeviceBuffer<u8>,
    dpart: DeviceBuffer<f32>,
    /// x as bf16 pairs [DEC_MAX][max k]
    pub(super) xb: DeviceBuffer<u32>,
    /// partials [ksplit][DEC_MAX][n] (muse_gemv416's GPART holds 32 rows)
    part: DeviceBuffer<f32>,
    /// 0: the default rule (2 rows unsplit, 24 split)
    pub min_rows: usize,
    /// off: gemv_dec as before (musev-gbench compares the two)
    pub on: std::cell::Cell<bool>,
}

const XB_K: usize = 5 * D;
/// the most x bytes muse_gemv41x stages (two CTAs of it still fit an SM beside muse_gemv416's 36 KB of weights)
const G41X_XS: usize = 13 * 1024 + 512;

impl Smg {
    pub(super) fn from_env(mm: &Module) -> Result<Option<Smg>> {
        let min_rows: usize = match std::env::var("MUSE_SMG") {
            Err(_) => 0,
            Ok(v) => v.parse().map_err(|_| anyhow::anyhow!("MUSE_SMG={v}: 0 (off) or the smallest row count it takes"))?,
        };
        if std::env::var("MUSE_SMG").is_ok() && min_rows == 0 {
            return Ok(None);
        }
        Ok(Some(Smg { xbf: mm.function("muse_x_bf16")?, g4m: mm.function("muse_gemv4m")?, g4ms: { let f = mm.function("muse_gemv4ms7")?; f.set_max_dynamic_smem(2 * 64 * 128)?; f },
            g44m: mm.function("muse_gemv44m")?, redq: mm.function("muse_gemv416_redq")?, g41x: { let f = mm.function("muse_gemv41x")?; f.set_max_dynamic_smem(G41X_XS as u32)?; f }, g44ms: { let f = mm.function("muse_gemv44ms")?; f.set_max_dynamic_smem(2 * 64 * 160)?; f }, g44msx: { let f = mm.function("muse_gemv44msx")?; f.set_max_dynamic_smem(16384)?; f }, dac: DeviceBuffer::zeroed(DEC_MAX * FF / 2)?, dasf: DeviceBuffer::zeroed(DEC_MAX * FF / 16)?,
            dpart: DeviceBuffer::zeroed((DEC_MAX * 2 * FF * KSG).max(DEC_MAX * D * KSD))?,
            xb: DeviceBuffer::zeroed(DEC_MAX * XB_K / 2)?, part: DeviceBuffer::zeroed(GPART / GEMV_ROWS * DEC_MAX)?, min_rows, on: std::cell::Cell::new(true) }))
    }
}

impl Model {
    /// gemv_dec_raw through muse_gemv4m when MUSE_SMG takes `rows`; false: not taken.
    pub(super) unsafe fn gemv_smg(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, rows: usize, codes: DevPtr,
        sf: DevPtr, ws: DevPtr, n: usize, k: usize) -> Result<bool> {
        let Some(g) = &self.smg else { return Ok(false) };
        if !g.on.get() || rows > DEC_MAX || k > XB_K {
            return Ok(false);
        }
        // the ksplit gemv_dec_raw picks (bit-identical partition)
        let ctas = n.div_ceil(128);
        let kst = k / 64;
        let mut ks = gemv_ctas().div_ceil(ctas).clamp(1, 8);
        while ks > 1 && kst / ks < 8 {
            ks -= 1;
        }
        while ks > 1 && ks * rows.min(GEMV_ROWS) * n > GPART {
            ks -= 1;
        }
        // few rows: x of the split staged once a CTA (muse_gemv41x)
        let nrt = kst.div_ceil(4);
        let steps = (0..ks).map(|z| (4 * ((z + 1) * nrt / ks)).min(kst) - 4 * (z * nrt / ks)).max().unwrap_or(0);
        let xs = rows * steps * 128;
        if rows <= 8 && xs <= G41X_XS && std::env::var_os("MUSE_SMG_NO41X").is_none() {
            unsafe {
                s_launch_41x(self, &g.g41x, y, ldy, &g.part, x, ldx, rows, k, codes, sf, ws, n, ks, xs)?;
            }
            return Ok(true);
        }
        let min = if g.min_rows > 0 { g.min_rows } else if ks == 1 || k > 8192 { 2 } else { 12 };
        if rows < min {
            return Ok(false);
        }
        let (b, s, f) = (&self.b, &self.s, &self.f);
        unsafe {
            if !(x == b.hf.ptr() && self.hf_xb.get() == g.xb.ptr()) {
                s.launch(&g.xbf, ((rows * k / 2) as u32).div_ceil(256), 256, 0, (g.xb.ptr(), x, ldx as u32, rows as u32, k as u32))?;
            }
            let (kf, sm, gx) = if std::env::var_os("MUSE_SMG_NOSTAGE").is_some() { (&g.g4m, 0, ctas as u32) } else { (&g.g4ms, (2 * rows.div_ceil(8) * 8 * 128) as u32, n.div_ceil(112) as u32) };
            s.launch(kf, (gx, ks as u32), 256, sm, (y, ldy as u32, g.part.ptr(), g.xb.ptr(), rows as u32,
                k as u32, codes, sf, ws, n as u32, 1.0f32, ks as u32))?;
            if ks > 1 {
                s.launch(&f.g416_red, ((rows * n) as u32).div_ceil(256), 256, 0, (y, ldy as u32, g.part.ptr(), ks as u32,
                    rows as u32, n as u32, ws, 1.0f32))?;
            }
        }
        let _ = b;
        Ok(true)
    }
}

/// gemv_dec_raw's K split of an n x k linear at `rows` rows
fn ks_of(n: usize, k: usize, rows: usize) -> usize {
    let ctas = n.div_ceil(128);
    let mut ks = gemv_ctas().div_ceil(ctas).clamp(1, 8);
    while ks > 1 && k / 64 / ks < 8 {
        ks -= 1;
    }
    while ks > 1 && ks * rows.min(GEMV_ROWS) * n > GPART {
        ks -= 1;
    }
    ks
}

impl Model {
    /// A tensor-parallel rank's [q | k | v | gate] rows (nq + nk + nk + nq, D wide) of hf in one GEMV, written to
    /// the one-card qkvg places (muse_gemv416_redq): the kernels, K split and sums of the four separate calls, so the
    /// same bits. false: not taken, nothing enqueued (another split, 7 - 11 rows, MUSE_SMG off, MUSE_QKVG1=0).
    pub(super) unsafe fn gemv_qkvg1(&self, w: &Nv4, r0: usize, rows: usize, nq: usize, nk: usize) -> Result<bool> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let Some(g) = &self.smg else { return Ok(false) };
        if !*ON.get_or_init(|| std::env::var("MUSE_QKVG1").map_or(true, |v| v != "0")) || !g.on.get() || g.min_rows > 0
            || rows > DEC_MAX || std::env::var_os("MUSE_GEMV_CHECK").is_some() {
            return Ok(false);
        }
        let (n, k) = (w.n, w.k);
        let ks = ks_of(n, k, rows);
        if ks < 2 || n != 2 * (nq + nk) || ks != ks_of(nq, k, rows) || ks != ks_of(nk, k, rows) {
            return Ok(false);
        }
        let (b, s) = (&self.b, &self.s);
        let (y, x) = (b.qkvg.at(r0 * LDQKVG), b.hf.at(r0 * D));
        let kst = k / 64;
        let nrt = kst.div_ceil(4);
        let steps = (0..ks).map(|z| (4 * ((z + 1) * nrt / ks)).min(kst) - 4 * (z * nrt / ks)).max().unwrap_or(0);
        let xs = rows * steps * 128;
        let grid = (n.div_ceil(128) as u32, ks as u32);
        unsafe {
            if rows <= 8 && xs <= G41X_XS {
                s.launch(&g.g41x, grid, 256, xs as u32, (y, LDQKVG as u32, g.part.ptr(), x, D as u32, rows as u32, k as u32,
                    w.codes.ptr(), w.sf.ptr(), w.ws.ptr(), n as u32, 1.0f32, ks as u32))?;
            } else if rows >= 12 {
                if !(r0 == 0 && self.hf_xb.get() == g.xb.ptr()) {
                    s.launch(&g.xbf, ((rows * k / 2) as u32).div_ceil(256), 256, 0, (g.xb.ptr(), x, D as u32, rows as u32, k as u32))?;
                }
                s.launch(&g.g4ms, (n.div_ceil(112) as u32, ks as u32), 256, (2 * rows.div_ceil(8) * 8 * 128) as u32, (y, LDQKVG as u32, g.part.ptr(), g.xb.ptr(),
                    rows as u32, k as u32, w.codes.ptr(), w.sf.ptr(), w.ws.ptr(), n as u32, 1.0f32, ks as u32))?;
            } else {
                return Ok(false);
            }
            s.launch(&g.redq, ((rows * n) as u32).div_ceil(256), 256, 0, (y, LDQKVG as u32, g.part.ptr(), ks as u32, rows as u32,
                n as u32, w.ws.ptr(), 1.0f32, nq as u32, nk as u32))?;
        }
        Ok(true)
    }
}

impl Model {
    /// mlp_dec in one pass of up to 64 rows (muse_gemv44m; q4a, gu_act and gemv_out as mlp_dec runs them, with this
    /// module's 64-row buffers): the same bits a row. false: not taken (MUSE_SMG off, or n <= 16 where mlp_dec reads
    /// the weights once already, or the bench turned it off).
    pub(super) unsafe fn mlp_smg(&self, l: &Layer, n: usize) -> Result<bool> {
        let Some(g) = &self.smg else { return Ok(false) };
        let min = if g.min_rows > 0 { g.min_rows } else { 17 };
        if !g.on.get() || n < min || n > DEC_MAX || std::env::var_os("MUSE_SMG_NOMLP").is_some() {
            return Ok(false);
        }
        let (b, s, f) = (&self.b, &self.s, &self.f);
        let (gsw, dsw) = (l.gu.sw.as_ref().unwrap().ptr(), l.down.sw.as_ref().unwrap().ptr());
        // FF features (a tensor-parallel rank: its share)
        let (n2, ff) = (l.gu.n, l.down.k);
        let mu = n as u32;
        let (gk, gs, gw) = if std::env::var_os("MUSE_SMG_NOSTAGE").is_some() { (&g.g44m, 0, 256) }
            else { (&g.g44ms, (2 * n.div_ceil(8) * 8 * 160) as u32, 192) };
        let pmlp = std::env::var_os("MUSE_TP_PROF").is_some();
        let mut mt = std::time::Instant::now();
        macro_rules! mlap { ($i:expr) => { if pmlp { s.sync()?; let mut a = self.mlp_p.borrow_mut(); a[$i] += mt.elapsed().as_secs_f64() * 1000.0; mt = std::time::Instant::now(); } } }
        unsafe {
            s.launch(&f.q4a, ((n * D / 16) as u32).div_ceil(256), 256, 0, (g.dac.ptr(), g.dasf.ptr(), b.hb.ptr(),
                mu, D as u32, D as u32, l.gu.g))?;
            mlap!(0);
            s.launch(gk, (((n2 / 16) as u32).div_ceil(6), KSG as u32), gw, gs, (g.dpart.ptr(), g.dac.ptr(),
                g.dasf.ptr(), mu, D as u32, l.gu.w.ptr(), gsw, n2 as u32, KSG as u32))?;
            mlap!(1);
            s.launch(&f.gu_act, ((n * ff / 16) as u32).div_ceil(256), 256, 0, (g.dac.ptr(), g.dasf.ptr(), g.dpart.ptr(),
                KSG as u32, mu, n2 as u32, l.gu.alpha.ptr(), l.down.g))?;
            mlap!(2);
            s.launch(gk, (((D / 16) as u32).div_ceil(6), KSD as u32), gw, gs, (g.dpart.ptr(), g.dac.ptr(), g.dasf.ptr(),
                mu, ff as u32, l.down.w.ptr(), dsw, D as u32, KSD as u32))?;
            mlap!(3);
            s.launch(&f.gemv_out, ((n * D) as u32).div_ceil(256), 256, 0, (b.yb.ptr(), D as u32, g.dpart.ptr(),
                KSD as u32, mu, D as u32, l.down.alpha.ptr()))?;
            mlap!(4);
        }
        Ok(true)
    }
}

/// muse_gemv41x and, split, muse_gemv416_red (as gemv_dec_raw runs muse_gemv416)
unsafe fn s_launch_41x(m: &Model, f41: &Function, y: DevPtr, ldy: usize, part: &DeviceBuffer<f32>, x: DevPtr, ldx: usize,
    rows: usize, k: usize, codes: DevPtr, sf: DevPtr, ws: DevPtr, n: usize, ks: usize, xs: usize) -> Result<()> {
    let s = &m.s;
    unsafe {
        s.launch(f41, (n.div_ceil(128) as u32, ks as u32), 256, xs as u32, (y, ldy as u32, part.ptr(), x, ldx as u32,
            rows as u32, k as u32, codes, sf, ws, n as u32, 1.0f32, ks as u32))?;
        if ks > 1 {
            s.launch(&m.f.g416_red, ((rows * n) as u32).div_ceil(256), 256, 0, (y, ldy as u32, part.ptr(), ks as u32,
                rows as u32, n as u32, ws, 1.0f32))?;
        }
    }
    Ok(())
}
