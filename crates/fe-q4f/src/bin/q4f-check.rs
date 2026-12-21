//! `q4f-check [check|bench|all]`: every k-q4f kernel against fe_q4f::refs at 1, 3, 8, 16 and 32 rows (bit for bit,
//! or within a few ulps where the GPU uses the MUFU exp like fe-q4's slow path), the row-independence check (each
//! row of a 32-row launch equals the same row in smaller launches), then (bench / all) bandwidth of the decode
//! shapes. Prints `Q4F-CHECK PASS` or fails.
use anyhow::{ensure, Result};
use fe_cuda::{Context, DevPtr, DeviceBuffer, Event, Stream};
use fe_q4f::refs::{self, bf, to_bf};
use fe_q4f::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unif(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn bf_vec(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| to_bf(self.unif() * scale)).collect()
    }
    fn f_vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unif() * scale).collect()
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 24) as u8).collect()
    }
}

struct Report {
    fails: u32,
}
impl Report {
    /// Bit-exact comparison.
    fn exact(&mut self, name: &str, got: &[f32], want: &[f32]) {
        let bad = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let rms = (want.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / want.len().max(1) as f64).sqrt();
        if bad == 0 {
            println!("  {name}: {} values bit-exact (rms {rms:.3e})", got.len());
        } else {
            let i = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
            println!("  {name}: FAIL {bad} / {} differ (first at {i}: {:e} vs ref {:e})", got.len(), got[i], want[i]);
            self.fails += 1;
        }
    }
    /// max |got - want| <= tol * rms(want) (values that pass through the MUFU exp).
    fn close(&mut self, name: &str, got: &[f32], want: &[f32], tol: f64) {
        let rms = (want.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / want.len().max(1) as f64).sqrt();
        let mut worst = 0.0f64;
        let mut wi = 0;
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            let d = (*a as f64 - *b as f64).abs();
            if d > worst || d.is_nan() {
                worst = d;
                wi = i;
            }
        }
        let same = got.iter().zip(want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let rel = worst / rms.max(1e-30);
        let ok = rel <= tol;
        println!("  {name}: {} max |d| / rms = {rel:.2e} (tol {tol:.0e}), {:.1}% bit-equal (rms {rms:.3e}){}", got.len(),
            100.0 * same as f64 / got.len().max(1) as f64, if ok { "" } else { "  FAIL" });
        if !ok {
            println!("    worst at {wi}: {:e} vs ref {:e}", got[wi], want[wi]);
            self.fails += 1;
        }
    }
    fn flag(&mut self, ok: bool, msg: &str) {
        if !ok {
            println!("  FAIL {msg}");
            self.fails += 1;
        }
    }
}

const ROWS: [usize; 5] = [32, 16, 8, 3, 1];
const TOL: f64 = 1e-6;
/// tensor-core GEMV vs the FMA order: max |d| <= TC_TOL * rms
const TC_TOL: f64 = 1e-5; // fast vs slow <= 1e-5 rms

fn up_f(v: &[f32]) -> Result<DeviceBuffer<f32>> {
    Ok(DeviceBuffer::from_slice(v)?)
}

fn check_gemv(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("q4f_gemv");
    let cases: Vec<(Vec<usize>, usize, &str)> = vec![
        (vec![256, 1, 1024], 2048, "set"),
        (vec![2048], 512, "acc"),
        (vec![8192], 2048, "set"),
        (vec![1000], 4096, "set"),
        (vec![2048], 4096, "hccomb"),
        (vec![256, 4], 8192, "silu0"),
    ];
    for (segs, k, epi) in cases {
        let n: usize = segs.iter().sum();
        let ws: Vec<Vec<u16>> = segs.iter().map(|&c| rng.bf_vec(c * k, 0.05)).collect();
        let dws: Vec<DeviceBuffer<u16>> = ws.iter().map(|w| DeviceBuffer::from_slice(w)).collect::<fe_cuda::Result<_>>()?;
        let sp: Vec<(DevPtr, usize)> = dws.iter().zip(&segs).map(|(d, &c)| (d.ptr(), c)).collect();
        let x = rng.f_vec(MAXROWS * k, 1.0);
        let dx = up_f(&x)?;
        let ldy = if epi == "hccomb" { 4 * n } else { n + 4 };
        let y0 = rng.f_vec(MAXROWS * ldy, 1.0);
        let inj = rng.f_vec(MAXROWS * 4, 2.0);
        let dinj = up_f(&inj)?;
        let scale = 0.25f32;
        for ks in [1u32, 2, 4, 8] {
            if k % (8 * ks as usize) != 0 || (n >= q.tc_min_n && ks > 1) {
                continue;
            }
            let mut big: Vec<f32> = Vec::new();
            for &m in &ROWS {
                let out = up_f(&y0)?;
                let e = match epi {
                    "acc" => Epi::Acc,
                    "silu0" => Epi::SiluSeg0,
                    "hccomb" => Epi::HcCombine { inj: dinj.ptr(), ldi: 4 },
                    _ => Epi::Set,
                };
                unsafe { q.gemv(s, out.ptr(), ldy, dx.ptr(), k, m, k, &sp, ks, scale, e)? };
                s.sync()?;
                let got = out.to_vec()?;
                let mut want = y0.clone();
                let mut mufu = false;
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let mut col = 0;
                    for (si, w) in ws.iter().enumerate() {
                        for j in 0..segs[si] {
                            let v = scale * refs::gemv_dot(xr, &w[j * k..(j + 1) * k], k, ks as usize);
                            let o = r * ldy + col;
                            match epi {
                                "acc" => want[o] = y0[o] + v,
                                "silu0" => {
                                    want[o] = if si == 0 { mufu = true; v / (1.0 + refs::exp_mufu(-v)) } else { v };
                                }
                                "hccomb" => {
                                    mufu = true;
                                    for h in 0..4 {
                                        let w = 2.0 / (1.0 + refs::exp_mufu(-inj[r * 4 + h]));
                                        want[r * ldy + h * n + col] = y0[r * ldy + h * n + col] + v * w;
                                    }
                                }
                                _ => want[o] = v,
                            }
                            col += 1;
                        }
                    }
                }
                let name = format!("segs {segs:?} k {k} {epi} ks {ks} rows {m}");
                let tc = n >= q.tc_min_n;
                let name = if tc { format!("{name} [tc]") } else { name };
                if tc { rep.close(&name, &got[..m * ldy], &want[..m * ldy], TC_TOL) } else if mufu { rep.close(&name, &got, &want, TOL) } else { rep.exact(&name, &got, &want) }
                if m == MAXROWS {
                    big = got;
                } else {
                    let span = m * ldy;
                    let same = got[..span].iter().zip(&big[..span]).all(|(a, b)| a.to_bits() == b.to_bits());
                    rep.flag(same, &format!("ROW-DEPENDENCE: {name} differs from the 32-row launch"));
                }
            }
        }
    }
    Ok(())
}

fn check_gemm(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("q4f_gemm_tc (prompt rows)");
    let cases: Vec<(Vec<usize>, usize, usize, &str)> = vec![
        (vec![256, 1, 1024], 2048, 77, "set"),
        (vec![1000], 4096, 200, "acc"),
        (vec![2048], 4096, 70, "hccomb"),
        (vec![256, 4], 8192, 130, "silu0"),
    ];
    for (segs, k, rows, epi) in cases {
        let n: usize = segs.iter().sum();
        let ws: Vec<Vec<u16>> = segs.iter().map(|&c| rng.bf_vec(c * k, 0.05)).collect();
        let dws: Vec<DeviceBuffer<u16>> = ws.iter().map(|w| DeviceBuffer::from_slice(w)).collect::<fe_cuda::Result<_>>()?;
        let sp: Vec<(DevPtr, usize)> = dws.iter().zip(&segs).map(|(d, &c)| (d.ptr(), c)).collect();
        let x = rng.f_vec(rows * k, 1.0);
        let dx = up_f(&x)?;
        let ldy = if epi == "hccomb" { 4 * n } else { n + 4 };
        let y0 = rng.f_vec(rows * ldy, 1.0);
        let inj = rng.f_vec(rows * 4, 2.0);
        let dinj = up_f(&inj)?;
        let e = || match epi {
            "acc" => Epi::Acc,
            "silu0" => Epi::SiluSeg0,
            "hccomb" => Epi::HcCombine { inj: dinj.ptr(), ldi: 4 },
            _ => Epi::Set,
        };
        let out = up_f(&y0)?;
        unsafe { q.gemm(s, out.ptr(), ldy, dx.ptr(), k, rows, k, &sp, 0.25, e())? };
        s.sync()?;
        let got = out.to_vec()?;
        let mut want = y0.clone();
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            let mut col = 0;
            for (si, w) in ws.iter().enumerate() {
                for j in 0..segs[si] {
                    let v = 0.25 * refs::gemv_dot(xr, &w[j * k..(j + 1) * k], k, 1);
                    let o = r * ldy + col;
                    match epi {
                        "acc" => want[o] = y0[o] + v,
                        "silu0" => want[o] = if si == 0 { v / (1.0 + refs::exp_mufu(-v)) } else { v },
                        "hccomb" => {
                            for h in 0..4 {
                                let w = 2.0 / (1.0 + refs::exp_mufu(-inj[r * 4 + h]));
                                want[r * ldy + h * n + col] = y0[r * ldy + h * n + col] + v * w;
                            }
                        }
                        _ => want[o] = v,
                    }
                    col += 1;
                }
            }
        }
        rep.close(&format!("gemm segs {segs:?} k {k} rows {rows} {epi}"), &got, &want, TC_TOL);
        // chunk invariance: the rows again as two launches (split at 64 + 5 rows)
        let out2 = up_f(&y0)?;
        let cut = 69.min(rows - 1);
        unsafe {
            q.gemm(s, out2.ptr(), ldy, dx.ptr(), k, cut, k, &sp, 0.25, e())?;
            let inj2 = match e() { Epi::HcCombine { inj, ldi } => Epi::HcCombine { inj: inj.byte_add(cut * ldi * 4), ldi }, o => o };
            q.gemm(s, out2.ptr().byte_add(cut * ldy * 4), ldy, dx.ptr().byte_add(cut * k * 4), k, rows - cut, k, &sp, 0.25, inj2)?;
        }
        s.sync()?;
        let got2 = out2.to_vec()?;
        rep.flag(got2.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "gemm: split launch differs (chunk dependence)");
    }
    // bit-equality with the decode tensor-core GEMV where it runs at ks = 1 (n 12352: ks_tc = 1)
    let (n, k, rows) = (12352usize, 2048usize, 40usize);
    let w = DeviceBuffer::from_slice(&rng.bf_vec(n * k, 0.05))?;
    let dx = up_f(&rng.f_vec(rows * k, 1.0))?;
    let (a, b) = (DeviceBuffer::<f32>::zeroed(rows * n)?, DeviceBuffer::<f32>::zeroed(rows * n)?);
    unsafe {
        q.gemm(s, a.ptr(), n, dx.ptr(), k, rows, k, &[(w.ptr(), n)], 1.0, Epi::Set)?;
        q.gemv(s, b.ptr(), n, dx.ptr(), k, rows, k, &[(w.ptr(), n)], 1, 1.0, Epi::Set)?;
    }
    s.sync()?;
    if n >= q.tc_min_n && ks_tc(n, k) == 1 {
        rep.exact("gemm == decode tc gemv (12352 x 2048, 40 rows)", &a.to_vec()?, &b.to_vec()?);
    }
    Ok(())
}

fn check_hc(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("hc_mix (q4f_rmsnorm + q4f_gemv silu|inject + q4f_upmix)");
    let norm: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.3 * rng.unif()).collect();
    let down = rng.bf_vec(LOWRANK * HCD, 0.02);
    let up = rng.bf_vec(HCD * LOWRANK, 0.1);
    let inj = rng.bf_vec(HC * HCD, 0.02);
    let dn = up_f(&norm)?;
    let (dd, du, di) = (DeviceBuffer::from_slice(&down)?, DeviceBuffer::from_slice(&up)?, DeviceBuffer::from_slice(&inj)?);
    let hc = HcW { norm: dn.ptr(), down: dd.ptr(), up: du.ptr(), inject: di.ptr() };
    let res = rng.f_vec(MAXROWS * HCD, 3.0);
    let dres = up_f(&res)?;
    let ws = Ws::new()?;
    let mut big = Vec::new();
    for &m in &ROWS {
        let mixed = DeviceBuffer::<f32>::zeroed(MAXROWS * D)?;
        unsafe { q.hc_mix(s, &ws, &hc, dres.ptr(), mixed.ptr(), D, m, 1e-6)? };
        s.sync()?;
        let (gx, glo, gmix) = (ws.xn.to_vec()?, ws.lo.to_vec()?, mixed.to_vec()?);
        let (mut wx, mut wlo_s, mut wlo_i, mut wmix) = (vec![], vec![], vec![], vec![]);
        let (mut ax, mut alo_s, mut alo_i, mut amix) = (vec![], vec![], vec![], vec![]);
        for r in 0..m {
            let mut xn = Vec::new();
            for g in 0..HC {
                xn.extend(refs::rmsnorm(&res[(r * HC + g) * D..(r * HC + g + 1) * D], &norm[g * D..(g + 1) * D], 1e-6));
            }
            for j in 0..LOWRANK {
                let v = 0.25 * refs::gemv_dot(&gx[r * HCD..(r + 1) * HCD], &down[j * HCD..(j + 1) * HCD], HCD, 8);
                wlo_s.push(v / (1.0 + refs::exp_mufu(-v)));
            }
            for j in 0..HC {
                wlo_i.push(0.25 * refs::gemv_dot(&gx[r * HCD..(r + 1) * HCD], &inj[j * HCD..(j + 1) * HCD], HCD, 8));
            }
            // the mix from the GPU's own lowrank values
            let mix = refs::upmix(&glo[r * LO_LD..r * LO_LD + LOWRANK], &up, &gx[r * HCD..(r + 1) * HCD], refs::exp_mufu);
            wx.extend_from_slice(&xn);
            wmix.extend_from_slice(&mix);
            ax.extend_from_slice(&gx[r * HCD..(r + 1) * HCD]);
            alo_s.extend_from_slice(&glo[r * LO_LD..r * LO_LD + LOWRANK]);
            alo_i.extend_from_slice(&glo[r * LO_LD + LOWRANK..r * LO_LD + LOWRANK + HC]);
            amix.extend_from_slice(&gmix[r * D..(r + 1) * D]);
        }
        rep.exact(&format!("rows {m} hc_norm"), &ax, &wx);
        rep.close(&format!("rows {m} silu(lowrank/4)"), &alo_s, &wlo_s, TOL);
        rep.exact(&format!("rows {m} inject/4"), &alo_i, &wlo_i);
        rep.close(&format!("rows {m} mixed"), &amix, &wmix, TOL);
        if m == MAXROWS {
            big = gmix;
        } else {
            let same = gmix[..m * D].iter().zip(&big[..m * D]).all(|(a, b)| a.to_bits() == b.to_bits());
            rep.flag(same, &format!("ROW-DEPENDENCE: hc mixed rows {m}"));
        }
    }
    Ok(())
}

/// A random MoE layer in fe-q4's layout (host copies kept for the references).
struct Layer {
    gu_c: Vec<u8>,
    gu_s: Vec<u8>,
    gs_gu: Vec<f32>,
    in_gu: Vec<f32>,
    dn_c: Vec<u8>,
    dn_s: Vec<u8>,
    gs_dn: Vec<f32>,
    in_dn: Vec<f32>,
    sh_down: Vec<u16>,
    dev: Vec<DeviceBuffer<u8>>,
    devf: Vec<DeviceBuffer<f32>>,
    devh: Vec<DeviceBuffer<u16>>,
    w: MoeW,
}

fn make_layer(q: &Q4f, s: &Stream, rng: &mut Rng) -> Result<Layer> {
    let sf = |rng: &mut Rng, n: usize| -> Vec<u8> {
        (0..n).map(|_| refs::f32_to_e4m3(0.02 + 0.38 * (rng.unif() * 0.5 + 0.5))).collect()
    };
    let gu_c = rng.bytes(E * 1024 * 1024);
    let gu_s = sf(rng, E * 1024 * 128);
    let dn_c = rng.bytes(E * 2048 * 256);
    let dn_s = sf(rng, E * 2048 * 32);
    let gs_gu: Vec<f32> = (0..2 * E).map(|_| 0.0005 + 0.001 * (rng.unif() * 0.5 + 0.5)).collect();
    let in_gu: Vec<f32> = (0..E).map(|_| 0.002 + 0.01 * (rng.unif() * 0.5 + 0.5)).collect();
    let gs_dn: Vec<f32> = (0..E).map(|_| 0.0005 + 0.001 * (rng.unif() * 0.5 + 0.5)).collect();
    let in_dn: Vec<f32> = (0..E).map(|_| 0.001 + 0.005 * (rng.unif() * 0.5 + 0.5)).collect();
    let router = rng.bf_vec(E * D, 0.05);
    let sh_gate = rng.bf_vec(D, 0.05);
    let sh_gu = rng.bf_vec(2 * F * D, 0.03);
    let sh_down = rng.bf_vec(D * F, 0.03);
    let dev: Vec<DeviceBuffer<u8>> =
        [&gu_c, &gu_s, &dn_c, &dn_s].iter().map(|v| DeviceBuffer::from_slice(v)).collect::<fe_cuda::Result<_>>()?;
    let devf: Vec<DeviceBuffer<f32>> =
        [&gs_gu, &in_gu, &gs_dn, &in_dn].iter().map(|v| DeviceBuffer::from_slice(v)).collect::<fe_cuda::Result<_>>()?;
    let devh: Vec<DeviceBuffer<u16>> =
        [&router, &sh_gate, &sh_gu, &sh_down].iter().map(|v| DeviceBuffer::from_slice(v)).collect::<fe_cuda::Result<_>>()?;
    let w = MoeW { router: devh[0].ptr(), sh_gate: devh[1].ptr(), sh_gu: devh[2].ptr(), sh_down: devh[3].ptr(),
        gu_c: dev[0].ptr(), gu_s: dev[1].ptr(), gs_gu: devf[0].ptr(), in_gu: devf[1].ptr(), dn_c: dev[2].ptr(),
        dn_s: dev[3].ptr(), gs_dn: devf[2].ptr(), in_dn: devf[3].ptr() , in_gu_full: devf[1].ptr(), emap: DevPtr::NULL };
    // device rcp.approx.ftz for the reference quantiser: rcp(6), rcp(g) and rcp(sv * rcp(g)) for every e4m3 sv
    let gs: Vec<f32> = in_gu.iter().chain(&in_dn).map(|&v| 1.0 / v).collect();
    let mut xs = vec![6.0f32];
    xs.extend(&gs);
    let ys = q.rcp_values(s, &xs)?;
    refs::rcp_install(&xs, &ys);
    let mut xs2 = vec![];
    for i in 0..gs.len() {
        for code in 1u32..127 {
            xs2.push(refs::e4m3_to_f32(code as u8) * ys[1 + i]);
        }
    }
    let ys2 = q.rcp_values(s, &xs2)?;
    refs::rcp_install(&xs2, &ys2);
    Ok(Layer { gu_c, gu_s, gs_gu, in_gu, dn_c, dn_s, gs_dn, in_dn, sh_down, dev, devf, devh, w })
}

impl Layer {
    fn expert(&self, e: usize) -> refs::ExpertRef<'_> {
        refs::ExpertRef {
            gu_c: &self.gu_c[e * 1024 * 1024..(e + 1) * 1024 * 1024],
            gu_s: &self.gu_s[e * 1024 * 128..(e + 1) * 1024 * 128],
            gs: [self.gs_gu[2 * e], self.gs_gu[2 * e + 1]],
            in_gu: self.in_gu[e],
            dn_c: &self.dn_c[e * 2048 * 256..(e + 1) * 2048 * 256],
            dn_s: &self.dn_s[e * 2048 * 32..(e + 1) * 2048 * 32],
            gs_dn: self.gs_dn[e],
            in_dn: self.in_dn[e],
        }
    }
}

fn check_moe(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("MoE (q4f_gemv router | q4f_moe_route | q4f_moe_gu | q4f_moe_dn | q4f_gemv shared down | q4f_moe_comb)");
    let ly = make_layer(q, s, rng)?;
    let _ = (&ly.dev, &ly.devf, &ly.devh);
    let xm = rng.f_vec(MAXROWS * D, 1.5);
    let res = rng.f_vec(MAXROWS * HCD, 3.0);
    let lo = rng.f_vec(MAXROWS * LO_LD, 2.0);
    let dxm = up_f(&xm)?;
    let ws = Ws::new()?;
    let mut big = Vec::new();
    for &m in &ROWS {
        let dres = up_f(&res)?;
        unsafe { s.memcpy_htod(ws.lo.ptr(), &lo)? };
        let (mo, oo) = (DeviceBuffer::<f32>::zeroed(MAXROWS * D)?, DeviceBuffer::<f32>::zeroed(MAXROWS * D)?);
        unsafe { q.moe(s, &ws, &ly.w, dxm.ptr(), D, dres.ptr(), m, Some(mo.ptr()), Some(oo.ptr()))? };
        s.sync()?;
        let (glg, gids, gw, gsa, ga, gy, gsh) =
            (ws.lg.to_vec()?, ws.ids.to_vec()?, ws.wts.to_vec()?, ws.sact.to_vec()?, ws.a.to_vec()?, ws.y.to_vec()?, ws.sh.to_vec()?);
        let (gmo, goo, gres) = (mo.to_vec()?, oo.to_vec()?, dres.to_vec()?);
        let mut ok_ids = true;
        let (mut aw, mut ww, mut asa, mut wsa, mut aa, mut wa, mut ay, mut wy) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let (mut ash, mut wsh, mut amo, mut wmo, mut aoo, mut woo, mut ares, mut wres) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut hit = std::collections::BTreeSet::new();
        // the sgu form (default above Q4F_MOE_DNRC_ROWS rows) never stores the shared act: its shared down computes it
        // on load from lg. Then the shared down reference takes the CPU's act (close, not exact) and the act is not
        // compared; routed sum, block out and streams are compared as always (moek compares sgu bitwise to the old form)
        let sgu = q.moe_sgu.get() && q.moe_gur.get() && q.moe_dnr.get() && q.pdl.get() && q.xq_once && !q.lg_route_on.get()
            && !q.moe_group.get() && !(q.moe_dnrc.get() && m <= q.moe_dnrc_rows.get() as usize);
        for r in 0..m {
            let lgr = &glg[r * LG_LD..r * LG_LD + LG_COLS];
            let (ids, w, sact) = refs::route(lgr, refs::exp_mufu);
            ok_ids &= gids[r * TOPK..(r + 1) * TOPK] == ids;
            aw.extend_from_slice(&gw[r * TOPK..(r + 1) * TOPK]);
            ww.extend_from_slice(&w);
            asa.extend_from_slice(&gsa[r * F..(r + 1) * F]);
            wsa.extend_from_slice(&sact);
            let xr = &xm[r * D..(r + 1) * D];
            for sl in 0..TOPK {
                let e = gids[r * TOPK + sl] as usize;
                hit.insert(e);
                let i = r * TOPK + sl;
                let ex = ly.expert(e);
                let (_, _, a) = refs::moe_gu(xr, &ex, refs::exp_mufu);
                aa.extend_from_slice(&ga[i * F..(i + 1) * F]);
                wa.extend_from_slice(&a);
                // down from the GPU's own act values: the codes and sums must match exactly
                ay.extend_from_slice(&gy[i * D..(i + 1) * D]);
                wy.extend(refs::moe_dn(&ga[i * F..(i + 1) * F], &ex));
            }
            let sain: &[f32] = if sgu { &wsa[r * F..(r + 1) * F] } else { &gsa[r * F..(r + 1) * F] };
            let sh: Vec<f32> = (0..D)
                .map(|c| refs::gemv_dot(sain, &ly.sh_down[c * F..(c + 1) * F], F, ks_for(D, F) as usize))
                .collect();
            ash.extend_from_slice(&gsh[r * D..(r + 1) * D]);
            wsh.extend_from_slice(&sh);
            let (moe, out, r2) = refs::comb(&gy[r * TOPK * D..(r + 1) * TOPK * D], &gids[r * TOPK..(r + 1) * TOPK],
                &gw[r * TOPK..(r + 1) * TOPK], &gsh[r * D..(r + 1) * D], glg[r * LG_LD + 256],
                &lo[r * LO_LD + LOWRANK..r * LO_LD + LOWRANK + HC], &res[r * HCD..(r + 1) * HCD], refs::exp_mufu);
            amo.extend_from_slice(&gmo[r * D..(r + 1) * D]);
            wmo.extend(moe);
            aoo.extend_from_slice(&goo[r * D..(r + 1) * D]);
            woo.extend(out);
            ares.extend_from_slice(&gres[r * HCD..(r + 1) * HCD]);
            wres.extend(r2);
        }
        rep.flag(ok_ids, &format!("rows {m}: routed ids differ from the reference"));
        println!("  rows {m} ids: {} ({} experts hit)", if ok_ids { "exact" } else { "DIFFER" }, hit.len());
        rep.exact(&format!("rows {m} route weights"), &aw, &ww);
        if sgu {
            println!("  rows {m} shared act: not stored (sgu form; computed on load by the shared down)");
        } else {
            rep.close(&format!("rows {m} shared act"), &asa, &wsa, TOL);
        }
        rep.close(&format!("rows {m} expert act a"), &aa, &wa, 4.0 * TOL);
        rep.exact(&format!("rows {m} expert down y"), &ay, &wy);
        if D >= q.tc_min_n {
            rep.close(&format!("rows {m} shared down [tc]"), &ash, &wsh, TC_TOL);
        } else {
            rep.exact(&format!("rows {m} shared down"), &ash, &wsh);
        }
        rep.exact(&format!("rows {m} routed sum"), &amo, &wmo);
        rep.close(&format!("rows {m} block out"), &aoo, &woo, TC_TOL);
        rep.close(&format!("rows {m} streams after combine"), &ares, &wres, TC_TOL);
        if m == MAXROWS {
            big = gres;
        } else {
            let same = gres[..m * HCD].iter().zip(&big[..m * HCD]).all(|(a, b)| a.to_bits() == b.to_bits());
            rep.flag(same, &format!("ROW-DEPENDENCE: MoE streams rows {m}"));
        }
    }
    let _ = bf(0);
    Ok(())
}

fn check_prompt(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("prompt rows: hc_mix_prompt + moe_prompt (sorted NVFP4 tensor-core GEMMs)");
    let rows = 100usize;
    let ly = make_layer(q, s, rng)?;
    let norm: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.3 * rng.unif()).collect();
    let down = rng.bf_vec(LOWRANK * HCD, 0.02);
    let up = rng.bf_vec(HCD * LOWRANK, 0.1);
    let inj = rng.bf_vec(HC * HCD, 0.02);
    let dn = up_f(&norm)?;
    let (dd, du, di) = (DeviceBuffer::from_slice(&down)?, DeviceBuffer::from_slice(&up)?, DeviceBuffer::from_slice(&inj)?);
    let hc = HcW { norm: dn.ptr(), down: dd.ptr(), up: du.ptr(), inject: di.ptr() };
    let res = rng.f_vec(rows * HCD, 3.0);
    let wp = WsP::new(rows)?;
    let run = |cut: usize| -> Result<(Vec<f32>, Vec<f32>)> {
        let dres = up_f(&res)?;
        let mixed = DeviceBuffer::<f32>::zeroed(rows * D)?;
        let mut r0 = 0;
        for n in [cut, rows - cut] {
            if n == 0 {
                continue;
            }
            unsafe {
                let rp = dres.ptr().byte_add(r0 * HCD * 4);
                let mp = mixed.ptr().byte_add(r0 * D * 4);
                q.hc_mix_prompt(s, &wp, &hc, rp, mp, D, n, 1e-6)?;
                q.moe_prompt(s, &wp, &ly.w, mp, D, rp, n, None, None)?;
            }
            r0 += n;
        }
        s.sync()?;
        Ok((mixed.to_vec()?, dres.to_vec()?))
    };
    let (gmix, gres) = run(rows)?;
    // per-stage comparisons from the full launch's buffers
    let (gx, glo, glg, gids, gw, gsa, ga, gy, gsh, gpos) = (wp.xn.to_vec()?, wp.lo.to_vec()?, wp.lg.to_vec()?,
        wp.ids.to_vec()?, wp.wts.to_vec()?, wp.sact.to_vec()?, wp.a.to_vec()?, wp.y.to_vec()?, wp.sh.to_vec()?, wp.pos.to_vec()?);
    let (mut wx, mut alo, mut wlo, mut amix, mut wmix) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut ok_ids, mut aw, mut ww, mut aa, mut wa, mut ay, mut wy, mut ash, mut wsh, mut ares, mut wres) =
        (true, vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for r in 0..rows {
        for g in 0..HC {
            wx.extend(refs::rmsnorm(&res[(r * HC + g) * D..(r * HC + g + 1) * D], &norm[g * D..(g + 1) * D], 1e-6));
        }
        let xr = &gx[r * HCD..(r + 1) * HCD];
        for j in 0..LOWRANK + HC {
            let w = if j < LOWRANK { &down[j * HCD..(j + 1) * HCD] } else { &inj[(j - LOWRANK) * HCD..(j - LOWRANK + 1) * HCD] };
            let v = 0.25 * refs::gemv_dot(xr, w, HCD, 1);
            wlo.push(if j < LOWRANK { v / (1.0 + refs::exp_mufu(-v)) } else { v });
            alo.push(glo[r * LO_LD + j]);
        }
        let lo_r = &glo[r * LO_LD..r * LO_LD + LOWRANK];
        for i in 0..D {
            let mut acc = 0.0f32;
            for st in 0..HC {
                let g = refs::gemv_dot(lo_r, &up[(st * D + i) * LOWRANK..(st * D + i + 1) * LOWRANK], LOWRANK, 1);
                acc += xr[st * D + i] * (1.0 / (1.0 + refs::exp_mufu(-g)));
            }
            wmix.push(acc / 4.0);
        }
        amix.extend_from_slice(&gmix[r * D..(r + 1) * D]);
        let (ids, w, _) = refs::route(&glg[r * LG_LD..r * LG_LD + LG_COLS], refs::exp_mufu);
        ok_ids &= gids[r * TOPK..(r + 1) * TOPK] == ids;
        aw.extend_from_slice(&gw[r * TOPK..(r + 1) * TOPK]);
        ww.extend_from_slice(&w);
        let xm = &gmix[r * D..(r + 1) * D];
        let mut ys = Vec::new();
        for sl in 0..TOPK {
            let i = r * TOPK + sl;
            let p = gpos[i] as usize;
            let ex = ly.expert(gids[i] as usize);
            let (_, _, a) = refs::moe_gu(xm, &ex, refs::exp_mufu);
            aa.extend_from_slice(&ga[p * F..(p + 1) * F]);
            wa.extend(a);
            ay.extend_from_slice(&gy[p * D..(p + 1) * D]);
            wy.extend(refs::moe_dn(&ga[p * F..(p + 1) * F], &ex));
            ys.extend_from_slice(&gy[p * D..(p + 1) * D]);
        }
        for c in 0..D {
            wsh.push(refs::gemv_dot(&gsa[r * F..(r + 1) * F], &ly.sh_down[c * F..(c + 1) * F], F, 1));
        }
        ash.extend_from_slice(&gsh[r * D..(r + 1) * D]);
        let (_, _, r2) = refs::comb(&ys, &gids[r * TOPK..(r + 1) * TOPK], &gw[r * TOPK..(r + 1) * TOPK],
            &gsh[r * D..(r + 1) * D], glg[r * LG_LD + 256], &glo[r * LO_LD + LOWRANK..r * LO_LD + LOWRANK + HC],
            &res[r * HCD..(r + 1) * HCD], refs::exp_mufu);
        ares.extend_from_slice(&gres[r * HCD..(r + 1) * HCD]);
        wres.extend(r2);
    }
    rep.exact(&format!("rows {rows} hc_norm"), &gx[..rows * HCD], &wx);
    rep.close(&format!("rows {rows} [silu lowrank | inject] / 4"), &alo, &wlo, TC_TOL);
    rep.close(&format!("rows {rows} mixed"), &amix, &wmix, TC_TOL);
    rep.flag(ok_ids, "prompt: routed ids differ from the reference");
    rep.exact(&format!("rows {rows} route weights"), &aw, &ww);
    rep.close(&format!("rows {rows} expert act a (sorted)"), &aa, &wa, TC_TOL);
    rep.close(&format!("rows {rows} expert down y (from GPU a)"), &ay, &wy, TC_TOL);
    rep.close(&format!("rows {rows} shared down"), &ash, &wsh, TC_TOL);
    rep.close(&format!("rows {rows} streams after combine"), &ares, &wres, TC_TOL);
    let (gmix2, gres2) = run(rows)?;
    rep.flag(gres2.iter().zip(&gres).all(|(a, b)| a.to_bits() == b.to_bits()) && gmix2 == gmix,
        "prompt: second run differs (nondeterminism)");
    let (gmix3, gres3) = run(37)?;
    rep.flag(gres3.iter().zip(&gres).all(|(a, b)| a.to_bits() == b.to_bits()) && gmix3 == gmix,
        "prompt: 37 + 63 row launches differ from one 100-row launch (chunk dependence)");
    println!("  determinism + chunk invariance (37 + 63 rows): checked");
    Ok(())
}

/// fe-q4's host selection rule (engine.rs qsa_select): top groups by score, ties to the lower group, ascending.
fn ref_topk(row: &[f32], top: usize) -> Vec<u32> {
    let mut ord: Vec<u32> = (0..row.len() as u32).collect();
    ord.select_nth_unstable_by(top - 1, |&a, &b| row[b as usize].partial_cmp(&row[a as usize]).unwrap().then(a.cmp(&b)));
    let mut c = ord[..top].to_vec();
    c.sort();
    c
}

/// Attention gating at the reference bf16 points (Q4f::attn_bf16) in q4f_attn (one block and split + merge),
/// q4f_attn_ptc and q4f_attn_sel: o read back bitwise with gate +30 (sigmoid == 1.0 in f32, flag off), then the flag on
/// with bf16 gates away from sigmoid's bf16 midpoints must give r(r(o) r(sigmoid(g))) bit for bit.
fn check_attnbf(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("attention output gating at the reference bf16 points (attn_bf16)");
    let (nq, nkv, hd, kp, top) = (16usize, 2usize, 256usize, 4usize, 512usize);
    let ctx = 4096usize;
    let kc = DeviceBuffer::from_slice(&rng.bf_vec(ctx * nkv * hd, 1.0))?;
    let vc = DeviceBuffer::from_slice(&rng.bf_vec(ctx * nkv * hd, 1.0))?;
    for (pos0, rows) in [(0usize, 40usize), (2040, 24), (3100, 17), (3150, 1)] {
        let ld = (pos0 + rows) / kp + 1;
        let dsc = up_f(&rng.f_vec(rows * ld, 1.0).iter().map(|v| v.abs()).collect::<Vec<_>>())?;
        let (dsel, dns) = (DeviceBuffer::<u32>::zeroed(rows * top)?, DeviceBuffer::<i32>::zeroed(rows)?);
        unsafe { q.qsa_topk(s, dsel.ptr(), dns.ptr(), dsc.ptr(), ld, pos0, rows, kp, top)? };
        let dq = up_f(&rng.f_vec(rows * nq * hd, 0.1))?;
        let ldg = nq * 2 * hd;
        let g1 = up_f(&vec![30.0f32; rows * ldg])?;
        let mut gv = vec![0f32; rows * ldg];
        for v in gv.iter_mut() {
            loop {
                let g = refs::rb(4.0 * (rng.unif() * 2.0 - 1.0));
                let sg = 1.0f32 / (1.0 + (-g).exp());
                let lo = (sg.to_bits() & 0xffff) as i64;
                if (lo - 0x8000).abs() > 256 && lo > 256 && lo < 0xffff - 256 {
                    *v = g;
                    break;
                }
            }
        }
        let g2 = up_f(&gv)?;
        let qsa = Some((dsel.ptr(), dns.ptr(), top, kp));
        for path in ["attn chunk 256", "attn chunk 4096", "prompt ptc", "prompt sel"] {
            let mut outs = vec![];
            for (g, on) in [(&g1, false), (&g2, true)] {
                q.attn_bf16.set(on);
                let out = DeviceBuffer::<f32>::zeroed(rows * nq * hd)?;
                let gp = g.ptr().byte_add(hd * 4);
                unsafe {
                    match path {
                        "attn chunk 256" | "attn chunk 4096" => {
                            let chunk = if path.ends_with("256") { 256 } else { 4096 };
                            let maxc = Q4f::attn_cells(pos0, rows, Some((kp, top)));
                            let part = DeviceBuffer::<f32>::zeroed(Q4f::attn_part_len(rows, nkv, maxc, chunk).max(1))?;
                            q.attn(s, out.ptr(), dq.ptr(), kc.ptr(), vc.ptr(), gp, ldg, 2 * hd, nq, nkv, pos0, rows, 0.0625, qsa, chunk,
                                part.ptr())?;
                            s.sync()?;
                        }
                        _ => {
                            q.attn_sel_on.set(path.ends_with("sel"));
                            q.attn_prompt(s, out.ptr(), dq.ptr(), kc.ptr(), vc.ptr(), gp, ldg, 2 * hd, nq, nkv, pos0, rows, 0.0625, qsa)?;
                            s.sync()?;
                        }
                    }
                }
                outs.push(out.to_vec()?);
            }
            let mut want = vec![0f32; rows * nq * hd];
            for r in 0..rows {
                for h in 0..nq {
                    for d in 0..hd {
                        let i = (r * nq + h) * hd + d;
                        let g = gv[r * ldg + hd + h * 2 * hd + d];
                        let sg = refs::rb(1.0f32 / (1.0 + (-g).exp()));
                        want[i] = refs::rb(refs::rb(outs[0][i]) * sg);
                    }
                }
            }
            rep.exact(&format!("attn_bf16 {path} pos0 {pos0} rows {rows}: r(r(o) r(sigmoid g))"), &outs[1], &want);
        }
    }
    q.attn_bf16.set(false);
    q.attn_sel_on.set(true);
    Ok(())
}

/// q4f_attn_sel1 (one K / V buffer) vs q4f_attn_sel bitwise through attn_prompt (both gating settings), and
/// A B B A timings at prompt sizes.
fn check_sel1(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("q4f_attn_sel1 vs q4f_attn_sel");
    let (nq, nkv, hd, kp, top) = (16usize, 2usize, 256usize, 4usize, 512usize);
    let ctx = 131072usize;
    let kc = DeviceBuffer::from_slice(&rng.bf_vec(ctx * nkv * hd, 1.0))?;
    let vc = DeviceBuffer::from_slice(&rng.bf_vec(ctx * nkv * hd, 1.0))?;
    q.attn_sel_on.set(true);
    for (pos0, rows) in [(3100usize, 17usize), (2040, 24), (100000, 16), (2048 * 3, 2048), (2048 * 7, 2048), (2048 * 31, 1024)] {
        let ld = (pos0 + rows) / kp + 1;
        let dsc = up_f(&rng.f_vec(rows * ld, 1.0).iter().map(|v| v.abs()).collect::<Vec<_>>())?;
        let (dsel, dns) = (DeviceBuffer::<u32>::zeroed(rows * top)?, DeviceBuffer::<i32>::zeroed(rows)?);
        unsafe { q.qsa_topk(s, dsel.ptr(), dns.ptr(), dsc.ptr(), ld, pos0, rows, kp, top)? };
        let dq = up_f(&rng.f_vec(rows * nq * hd, 0.1))?;
        let ldg = nq * 2 * hd;
        let dg = up_f(&rng.f_vec(rows * ldg, 1.0))?;
        let out = DeviceBuffer::<f32>::zeroed(rows * nq * hd)?;
        let qsa = Some((dsel.ptr(), dns.ptr(), top, kp));
        for bf in [false, true] {
            q.attn_bf16.set(bf);
            let mut outs = vec![];
            for one in [false, true] {
                q.attn_sel1_on.set(one);
                unsafe { q.attn_prompt(s, out.ptr(), dq.ptr(), kc.ptr(), vc.ptr(), dg.ptr(), ldg, 2 * hd, nq, nkv, pos0, rows, 0.0625, qsa)? };
                s.sync()?;
                outs.push(out.to_vec()?);
            }
            rep.exact(&format!("attn_sel1 == attn_sel pos0 {pos0} rows {rows} bf {}", bf as u8), &outs[1], &outs[0]);
        }
        q.attn_bf16.set(false);
        let it = if rows > 64 { 5 } else { 50 };
        let mut line = format!("  pos0 {pos0:6} rows {rows:4}:");
        for one in [false, true, true, false] {
            q.attn_sel1_on.set(one);
            let run = |_| unsafe { q.attn_prompt(s, out.ptr(), dq.ptr(), kc.ptr(), vc.ptr(), dg.ptr(), ldg, 2 * hd, nq, nkv, pos0, rows,
                0.0625, qsa) };
            run(0)?;
            let us = timed(s, it, run)? * 1000.0 / it as f64;
            line += &format!(" {} {us:.0}us;", if one { "sel1" } else { "sel" });
        }
        println!("{line}");
    }
    q.attn_sel1_on.set(false);
    Ok(())
}

fn check_qsa(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("QSA: q4f_qsa_topk + q4f_attn (+ merge)");
    let (nq, nkv, hd, kp, top) = (16usize, 2usize, 256usize, 4usize, 512usize);
    let cells = 3200usize;
    let kc = rng.bf_vec(cells * nkv * hd, 1.0);
    let vc = rng.bf_vec(cells * nkv * hd, 1.0);
    let (dkc, dvc) = (DeviceBuffer::from_slice(&kc)?, DeviceBuffer::from_slice(&vc)?);
    for (pos0, rows) in [(0usize, 40usize), (2040, 24), (3100, 17), (5, 1), (3150, 1)] {
        let ld = (pos0 + rows) / kp + 1;
        // scores with many ties (multiples of 0.25 in 0..12, a third exact zeros)
        let sc: Vec<f32> = (0..rows * ld).map(|_| { let v = rng.next() % 48; if v < 16 { 0.0 } else { v as f32 * 0.25 } }).collect();
        let dsc = up_f(&sc)?;
        let (dsel, dns) = (DeviceBuffer::<u32>::zeroed(rows * top)?, DeviceBuffer::<i32>::zeroed(rows)?);
        unsafe { q.qsa_topk(s, dsel.ptr(), dns.ptr(), dsc.ptr(), ld, pos0, rows, kp, top)? };
        s.sync()?;
        let (gsel, gns) = (dsel.to_vec()?, dns.to_vec()?);
        let mut ok = true;
        let mut lists: Vec<Vec<usize>> = vec![];
        for r in 0..rows {
            let p = pos0 + r;
            let nv = (p + 1) / kp;
            let mut cl = vec![];
            if nv <= top {
                ok &= gns[r] == -1;
                cl.extend(0..=p);
            } else {
                let want = ref_topk(&sc[r * ld..r * ld + nv], top);
                ok &= gns[r] == top as i32 && gsel[r * top..(r + 1) * top] == want[..];
                for &b in &want {
                    cl.extend((0..kp).map(|k| b as usize * kp + k));
                }
                cl.extend((p + 1 - (p + 1) % kp)..=p);
            }
            lists.push(cl);
        }
        rep.flag(ok, &format!("qsa_topk pos0 {pos0} rows {rows}: selection differs from the host rule"));
        let qv = rng.f_vec(rows * nq * hd, 0.1);
        let ldg = nq * 2 * hd;
        let gate = rng.f_vec(rows * ldg, 2.0);
        let (dq, dg) = (up_f(&qv)?, up_f(&gate)?);
        let scale = 1.0 / 16.0;
        let qsa = Some((dsel.ptr(), dns.ptr(), top, kp));
        let mut res = vec![];
        for chunk in [256usize, 4096] {
            let maxc = Q4f::attn_cells(pos0, rows, Some((kp, top)));
            let part = DeviceBuffer::<f32>::zeroed(Q4f::attn_part_len(rows, nkv, maxc, chunk).max(1))?;
            let out = DeviceBuffer::<f32>::zeroed(rows * nq * hd)?;
            unsafe {
                q.attn(s, out.ptr(), dq.ptr(), dkc.ptr(), dvc.ptr(), dg.ptr().byte_add(hd * 4), ldg, 2 * hd, nq, nkv, pos0, rows,
                    scale, qsa, chunk, part.ptr())?
            };
            s.sync()?;
            res.push(out.to_vec()?);
        }
        // CPU: f64 softmax attention over the cell list
        let mut want = vec![0f32; rows * nq * hd];
        for r in 0..rows {
            for h in 0..nq {
                let kh = h / 8;
                let qh = &qv[(r * nq + h) * hd..(r * nq + h + 1) * hd];
                let scs: Vec<f64> = lists[r].iter().map(|&c| {
                    let k = &kc[(c * nkv + kh) * hd..(c * nkv + kh + 1) * hd];
                    qh.iter().zip(k).map(|(&a, &b)| a as f64 * bf(b) as f64).sum::<f64>() * scale as f64
                }).collect();
                let mx = scs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ws: Vec<f64> = scs.iter().map(|&v| (v - mx).exp()).collect();
                let den: f64 = ws.iter().sum();
                for d in 0..hd {
                    let num: f64 = lists[r].iter().zip(&ws).map(|(&c, &w)| w * bf(vc[(c * nkv + kh) * hd + d]) as f64).sum();
                    let g = gate[r * ldg + hd + h * 2 * hd + d] as f64;
                    want[(r * nq + h) * hd + d] = (num / den / (1.0 + (-g).exp())) as f32;
                }
            }
        }
        for selk in [false, true] {
            q.attn_sel_on.set(selk);
            let kn = if selk { "sel" } else { "ptc" };
            let optc = DeviceBuffer::<f32>::zeroed(rows * nq * hd)?;
            unsafe {
                q.attn_prompt(s, optc.ptr(), dq.ptr(), dkc.ptr(), dvc.ptr(), dg.ptr().byte_add(hd * 4), ldg, 2 * hd, nq, nkv, pos0, rows,
                    scale, qsa)?
            };
            s.sync()?;
            let gptc = optc.to_vec()?;
            rep.close(&format!("attn_prompt[{kn}] pos0 {pos0} rows {rows} vs f64"), &gptc, &want, 2e-5);
            // row independence: each row alone (rows at different block slots) must give the same bits
            if rows > 1 {
                let mut same = true;
                for r in [0, rows / 2, rows - 1] {
                    let out1 = DeviceBuffer::<f32>::zeroed(nq * hd)?;
                    unsafe {
                        q.attn_prompt(s, out1.ptr(), dq.ptr().byte_add(r * nq * hd * 4), dkc.ptr(), dvc.ptr(),
                            dg.ptr().byte_add((r * ldg + hd) * 4), ldg, 2 * hd, nq, nkv, pos0 + r, 1, scale,
                            Some((dsel.ptr().byte_add(r * top * 4), dns.ptr().byte_add(r * 4), top, kp)))?
                    };
                    s.sync()?;
                    same &= out1.to_vec()?.iter().zip(&gptc[r * nq * hd..]).all(|(a, b)| a.to_bits() == b.to_bits());
                }
                rep.flag(same, &format!("ROW-DEPENDENCE: attn_prompt[{kn}] pos0 {pos0}: a row alone differs"));
                println!("  attn_prompt[{kn}] pos0 {pos0} rows {rows}: rows alone == in the block: {same}");
            }
        }
        q.attn_sel_on.set(true);
        rep.close(&format!("attn pos0 {pos0} rows {rows} chunk 256 vs f64"), &res[0], &want, 2e-5);
        rep.close(&format!("attn pos0 {pos0} rows {rows} chunk 4096 vs f64"), &res[1], &want, 2e-5);
        // row independence: the last row alone
        if rows > 1 {
            let r = rows - 1;
            let out1 = DeviceBuffer::<f32>::zeroed(nq * hd)?;
            let part = DeviceBuffer::<f32>::zeroed(Q4f::attn_part_len(1, nkv, 4096, 256))?;
            unsafe {
                q.attn(s, out1.ptr(), dq.ptr().byte_add(r * nq * hd * 4), dkc.ptr(), dvc.ptr(),
                    dg.ptr().byte_add((r * ldg + hd) * 4), ldg, 2 * hd, nq, nkv, pos0 + r, 1, scale,
                    Some((dsel.ptr().byte_add(r * top * 4), dns.ptr().byte_add(r * 4), top, kp)), 256, part.ptr())?
            };
            s.sync()?;
            let o1 = out1.to_vec()?;
            rep.flag(o1.iter().zip(&res[0][r * nq * hd..]).all(|(a, b)| a.to_bits() == b.to_bits()),
                &format!("ROW-DEPENDENCE: attn pos0 {pos0}: last row alone differs"));
        }
    }
    Ok(())
}

fn bench_qsa(q: &Q4f, s: &Stream, rng: &mut Rng) -> Result<()> {
    println!("bench QSA (one layer)");
    let (nq, nkv, hd, kp, top) = (16usize, 2usize, 256usize, 4usize, 512usize);
    let ctx = 131072usize;
    let kc = DeviceBuffer::from_slice(&rng.bf_vec(ctx * nkv * hd, 1.0))?;
    let vc = DeviceBuffer::from_slice(&rng.bf_vec(ctx * nkv * hd, 1.0))?;
    for (pos0, rows) in [(1000usize, 1usize), (100000, 1), (100000, 4), (100000, 16), (2048 * 7, 2048), (0, 2048)] {
        let ld = (pos0 + rows) / kp + 1;
        let dsc = up_f(&rng.f_vec(rows * ld, 1.0).iter().map(|v| v.abs()).collect::<Vec<_>>())?;
        let (dsel, dns) = (DeviceBuffer::<u32>::zeroed(rows * top)?, DeviceBuffer::<i32>::zeroed(rows)?);
        let dq = up_f(&rng.f_vec(rows * nq * hd, 0.1))?;
        let ldg = nq * 2 * hd;
        let dg = up_f(&rng.f_vec(rows * ldg, 1.0))?;
        let out = DeviceBuffer::<f32>::zeroed(rows * nq * hd)?;
        let mut line = format!("  pos0 {pos0:6} rows {rows:4}:");
        let it = if rows > 64 { 3 } else { 50 };
        let us = timed(s, it, |_| unsafe { q.qsa_topk(s, dsel.ptr(), dns.ptr(), dsc.ptr(), ld, pos0, rows, kp, top) })? * 1000.0 / it as f64;
        line += &format!(" topk {us:.1}us");
        for selk in [false, true] {
            if rows <= 16 && !selk {
                continue;
            }
            q.attn_sel_on.set(selk);
            let run = |_| unsafe { q.attn_prompt(s, out.ptr(), dq.ptr(), kc.ptr(), vc.ptr(), dg.ptr(), ldg, 2 * hd, nq, nkv, pos0, rows, 0.0625,
                Some((dsel.ptr(), dns.ptr(), top, kp))) };
            run(0)?;
            let us = timed(s, it, run)? * 1000.0 / it as f64;
            let maxc = Q4f::attn_cells(pos0, rows, Some((kp, top)));
            let fl = 4.0 * (rows * nq * maxc.min(pos0 + rows / 2 + 1) * hd) as f64;
            line += &format!("  attn_prompt[{}] {us:.0}us (~{:.1} TF useful)", if selk { "sel" } else { "ptc" }, fl / (us * 1e6));
        }
        q.attn_sel_on.set(true);
        for chunk in [64usize, 128, 256, 4096] {
            let maxc = Q4f::attn_cells(pos0, rows, Some((kp, top)));
            let part = DeviceBuffer::<f32>::zeroed(Q4f::attn_part_len(rows, nkv, maxc, chunk).max(1))?;
            let run = |_| unsafe {
                q.attn(s, out.ptr(), dq.ptr(), kc.ptr(), vc.ptr(), dg.ptr(), ldg, 2 * hd, nq, nkv, pos0, rows, 0.0625,
                    Some((dsel.ptr(), dns.ptr(), top, kp)), chunk, part.ptr())
            };
            run(0)?;
            let us = timed(s, it, run)? * 1000.0 / it as f64;
            let bytes = (rows * nkv * maxc * hd * 2 * 2) as f64;
            line += &format!("  attn chunk {chunk} {us:.1}us ({:.0} GB/s of K+V)", bytes / (us * 1e3));
        }
        println!("{line}");
    }
    Ok(())
}

fn check_gdn(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("GDN prompt (q4f_gdn_chunk, 3xTF32 chunked delta rule)");
    let rows = 100usize;
    let ldab = 64usize;
    let conv: Vec<f32> = rng.f_vec(rows * 8192, 1.0).iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    let ab = rng.f_vec(rows * ldab, 2.0);
    let a: Vec<f32> = (0..32).map(|_| -(0.5 + 3.5 * (rng.unif() * 0.5 + 0.5))).collect();
    let dtb = rng.f_vec(32, 0.5);
    let st0 = rng.f_vec(32 * 16384, 0.05);
    let (dc, dab, da, ddt) = (up_f(&conv)?, up_f(&ab)?, up_f(&a)?, up_f(&dtb)?);
    let run = |cut: usize| -> Result<(Vec<f32>, Vec<f32>)> {
        let st = up_f(&st0)?;
        let o = DeviceBuffer::<f32>::zeroed(rows * 4096)?;
        let mut r0 = 0;
        for n in [cut, rows - cut] {
            if n > 0 {
                unsafe {
                    q.gdn_prompt(s, o.ptr().byte_add(r0 * 4096 * 4), dc.ptr().byte_add(r0 * 8192 * 4), dab.ptr().byte_add(r0 * ldab * 4),
                        ldab, da.ptr(), ddt.ptr(), st.ptr(), n)?
                };
            }
            r0 += n;
        }
        s.sync()?;
        Ok((o.to_vec()?, st.to_vec()?))
    };
    let (go, gs) = run(rows)?;
    let mut ws = st0.clone();
    let wo = refs::gdn(&conv, &ab, ldab, &a, &dtb, &mut ws, rows);
    let mut ws32 = st0.clone();
    let wo32 = refs::gdn_f32(&conv, &ab, ldab, &a, &dtb, &mut ws32, rows);
    let mut floor = Report { fails: 0 };
    floor.close(&format!("(floor) plain f32 recurrence o vs f64"), &wo32, &wo, 1.0);
    floor.close(&format!("(floor) plain f32 recurrence state vs f64"), &ws32, &ws, 1.0);
    rep.close(&format!("gdn rows {rows} o vs f64"), &go, &wo, 1e-4);
    rep.close(&format!("gdn rows {rows} state vs f64"), &gs, &ws, 1e-5);
    let (go2, gs2) = run(64)?;
    rep.flag(go2 == go && gs2 == gs, "gdn: 64 + 36 rows differ from one 100-row launch");
    println!("  64 + 36 rows == 100 rows: checked");
    // speed: 2048 rows of one slot
    let n = 2048usize;
    let c2 = up_f(&rng.f_vec(n * 8192, 0.5))?;
    let ab2 = up_f(&rng.f_vec(n * ldab, 1.0))?;
    let st = up_f(&st0)?;
    let o = DeviceBuffer::<f32>::zeroed(n * 4096)?;
    let run = |_| unsafe { q.gdn_prompt(s, o.ptr(), c2.ptr(), ab2.ptr(), ldab, da.ptr(), ddt.ptr(), st.ptr(), n) };
    run(0)?;
    let us = timed(s, 5, run)? * 1000.0 / 5.0;
    println!("  speed: {n} rows {us:.0} us ({:.1} us/row, 30 layers {:.1} ms)", us / n as f64, 30.0 * us / 1000.0);
    Ok(())
}

/// Prompt GEMM: q4f_gemm_tcs (smem) vs q4f_gemm_tc, bitwise over shapes / epilogues, and speed.
fn bench_gemm_smem(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("prompt GEMM: q4f_gemm_tcs (smem) vs q4f_gemm_tc");
    let xs = up_f(&rng.f_vec(2048 * 8192, 1.0))?;
    let inj = up_f(&rng.f_vec(2048 * 8, 1.0))?;
    for (name, segs_n, k, epi) in [("router|sh 2048->1281", vec![256usize, 1, 1024], 2048usize, 0u32), ("hc down|inj 8192->260", vec![256, 4], 8192, 2),
        ("hc up 256->8192", vec![8192], 256, 0), ("sh down 512->2048", vec![2048], 512, 1), ("out 4096->2048 hccomb", vec![2048], 4096, 3),
        ("gdn in 2048->12352", vec![12352], 2048, 0)] {
        let ws: Vec<DeviceBuffer<u16>> = segs_n.iter().map(|&n| Ok(DeviceBuffer::from_slice(&rng.bf_vec(n * k, 0.05))?)).collect::<Result<_>>()?;
        let segs: Vec<(DevPtr, usize)> = ws.iter().zip(&segs_n).map(|(w, &n)| (w.ptr(), n)).collect();
        let n: usize = segs_n.iter().sum();
        let ldy = if epi == 3 { 4 * n } else { n };
        let e = match epi { 0 => Epi::Set, 1 => Epi::Acc, 2 => Epi::SiluSeg0, _ => Epi::HcCombine { inj: inj.ptr(), ldi: 8 } };
        let mut line = format!("  {name:24}:");
        for m in [77usize, 2048] {
            let y0 = rng.f_vec(m * ldy, 1.0);
            let mut outs = vec![];
            for sm in [true, false] {
                q.gemm_smem.set(sm);
                let y = up_f(&y0)?;
                unsafe { q.gemm(s, y.ptr(), ldy, xs.ptr(), k, m, k, &segs, 0.5, e)? };
                s.sync()?;
                outs.push(y.to_vec()?);
            }
            rep.exact(&format!("gemm {name} m{m}: smem vs register kernel"), &outs[0], &outs[1]);
            if m == 2048 {
                let y = up_f(&y0)?;
                for sm in [true, false] {
                    q.gemm_smem.set(sm);
                    let it = 5;
                    let us = timed(s, it, |_| unsafe { q.gemm(s, y.ptr(), ldy, xs.ptr(), k, m, k, &segs, 0.5, e) })? * 1000.0 / it as f64;
                    line += &format!("  [{}] {us:.0} us {:.1} TF", if sm { "smem" } else { "reg" }, 2.0 * (m * n * k) as f64 / (us * 1e6));
                }
            }
        }
        println!("{line}");
    }
    q.gemm_smem.set(true);
    Ok(())
}

/// Prompt MoE: smem-staged 128-item kernels vs the 64-item register kernels, bitwise (residual after combine) and speed.
fn bench_pmoe(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("prompt MoE: q4f_moe_ggu / gdn (smem, 128 items) vs q4f_moe_pgu / pdn (64 items)");
    let lys: Vec<Layer> = (0..2).map(|_| make_layer(q, s, rng)).collect::<Result<_>>()?;
    let rmax = 8192;
    let wp = WsP::new(rmax)?;
    let xm = up_f(&rng.f_vec(rmax * D, 1.5))?;
    let res0 = rng.f_vec(rmax * HCD, 1.0);
    unsafe { s.memcpy_htod(wp.lo.ptr(), &rng.f_vec(rmax * LO_LD, 1.0))? };
    let res = up_f(&res0)?;
    for m in [100usize, 2048, 8192] {
        q.hc_bf16.set(false);
        let mut outs = Vec::new();
        for smem in [true, false] {
            q.pmoe_smem.set(smem);
            unsafe { s.memcpy_htod(res.ptr(), &res0)? };
            unsafe { q.moe_prompt(s, &wp, &lys[0].w, xm.ptr(), D, res.ptr(), m, None, None)? };
            s.sync()?;
            outs.push(res.to_vec()?[..m * HCD].to_vec());
        }
        rep.exact(&format!("pmoe m{m}: smem kernels vs register kernels (residual)"), &outs[0], &outs[1]);
        // reference bf16 points (production): the smem path stores y as bf16; must equal the register path (f32 y)
        q.hc_bf16.set(true);
        let res0b: Vec<f32> = res0.iter().map(|&v| refs::rb(v)).collect();
        let mut outs = Vec::new();
        for smem in [true, false] {
            q.pmoe_smem.set(smem);
            unsafe { s.memcpy_htod(res.ptr(), &res0b)? };
            unsafe { q.moe_prompt(s, &wp, &lys[0].w, xm.ptr(), D, res.ptr(), m, None, None)? };
            s.sync()?;
            outs.push(res.to_vec()?[..m * HCD].to_vec());
        }
        rep.exact(&format!("pmoe m{m} bf16 points: smem kernels (bf16 y) vs register kernels (residual)"), &outs[0], &outs[1]);
        // x quant one block a row (pq_rows) vs one block an item: same codes -> same residual
        let mut outs2 = Vec::new();
        q.pmoe_smem.set(true);
        for pr in [false, true] {
            q.pq_rows.set(pr);
            unsafe { s.memcpy_htod(res.ptr(), &res0b)? };
            let mut codes = (vec![], vec![]);
            unsafe {
                q.moe_prompt_marked(s, &wp, &lys[0].w, xm.ptr(), D, res.ptr(), m, None, None, &mut |name| {
                    if name == "quant x" {
                        s.sync()?;
                        // per item (the sort orders the items of an expert atomically): codes + scales of item i at pos[i]
                        let (qc, qs, ps) = (wp.qc.to_vec()?, wp.qs.to_vec()?, wp.pos.to_vec()?);
                        let mut c = vec![];
                        let mut sc = vec![];
                        for i in 0..m * TOPK {
                            let p = ps[i] as usize;
                            c.extend_from_slice(&qc[p * D / 2..(p + 1) * D / 2]);
                            sc.extend_from_slice(&qs[p * D / 16..(p + 1) * D / 16]);
                        }
                        codes = (c, sc);
                    }
                    Ok(())
                })?
            };
            s.sync()?;
            outs2.push((res.to_vec()?[..m * HCD].to_vec(), codes));
        }
        q.pq_rows.set(true);
        let (ca, cb) = (&outs2[0].1, &outs2[1].1);
        let dc = ca.0.iter().zip(&cb.0).position(|(a, b)| a != b);
        let ds = ca.1.iter().zip(&cb.1).position(|(a, b)| a != b);
        let nd = ca.0.iter().zip(&cb.0).filter(|(a, b)| a != b).count();
        if let Some(i) = dc {
            println!("  codes differ: {nd} bytes, first at {i} (item pos {}, byte {}): {:#x} vs {:#x}", i / (D / 2), i % (D / 2), ca.0[i], cb.0[i]);
        }
        if let Some(i) = ds {
            println!("  scales differ: first at {i}: {} vs {}", ca.1[i], cb.1[i]);
        }
        rep.flag(dc.is_none() && ds.is_none(), &format!("pmoe m{m}: x codes per row != per item"));
        rep.exact(&format!("pmoe m{m}: x quant per row vs per item (residual)"), &outs2[1].0, &outs2[0].0);
        let mut line = format!("  m{m:5}:");
        for smem in [true, false] {
            q.pmoe_smem.set(smem);
            let it = if m >= 8192 { 3 } else { 6 };
            let us = timed(s, it, |i| unsafe { q.moe_prompt(s, &wp, &lys[i % 2].w, xm.ptr(), D, res.ptr(), m, None, None) })? * 1000.0 / it as f64;
            // the two GEMMs alone (inputs as left by the last call: timing only)
            let items = m * TOPK;
            let (tile, gu, dn, blk, sm) = if smem { (128usize, &q.ggu, &q.gdn, 256u32, G_SMEM) } else { (64, &q.pgu, &q.pdn, 128, 0) };
            let mt = (items / tile + E) as u32;
            let w = &lys[0].w;
            let tgu = if smem {
                timed(s, it, |_| unsafe { Ok(s.launch(gu, ((F / 64) as u32, mt), blk, sm, (wp.a.ptr(), wp.qc.ptr(), wp.qs.ptr(),
                    wp.tiles.ptr(), wp.ntiles.ptr(), w.gu_c, w.gu_s, w.gs_gu, w.in_gu))?) })?
            } else {
                timed(s, it, |_| unsafe { Ok(s.launch(gu, (mt, (F / 64) as u32), blk, sm, (wp.a.ptr(), wp.qc.ptr(), wp.qs.ptr(),
                    wp.tiles.ptr(), wp.ntiles.ptr(), w.gu_c, w.gu_s, w.gs_gu, w.in_gu))?) })?
            } * 1000.0 / it as f64;
            let tdn = if smem {
                timed(s, it, |_| unsafe { Ok(s.launch(dn, ((D / 128) as u32, mt), blk, sm, (wp.y.ptr(), wp.qc.ptr(), wp.qs.ptr(),
                    wp.tiles.ptr(), wp.ntiles.ptr(), w.dn_c, w.dn_s, w.gs_dn, w.in_dn, 1u32))?) })?
            } else {
                timed(s, it, |_| unsafe { Ok(s.launch(dn, (mt, (D / 128) as u32), blk, sm, (wp.y.ptr(), wp.qc.ptr(), wp.qs.ptr(),
                    wp.tiles.ptr(), wp.ntiles.ptr(), w.dn_c, w.dn_s, w.gs_dn, w.in_dn))?) })?
            } * 1000.0 / it as f64;
            let fgu = 2.0 * items as f64 * (2 * F * D) as f64;
            let fdn = 2.0 * items as f64 * (D * F) as f64;
            line += &format!("  [{}] layer {us:.0} us ({:.1} us/row) gu {tgu:.0} us {:.0} TF, dn {tdn:.0} us {:.0} TF;",
                if smem { "smem" } else { "reg" }, us / m as f64, fgu / (tgu * 1e6), fdn / (tdn * 1e6));
        }
        println!("{line}");
    }
    q.pmoe_smem.set(true);
    q.hc_bf16.set(true);
    // per-stage times (smem kernels), median-free: 3 runs summed
    for m in [2048usize, 8192] {
        let mut names: Vec<String> = vec![];
        let mut tot: Vec<f64> = vec![];
        for it in 0..4 {
            let mut evs: Vec<(String, Event)> = vec![];
            let e0 = Event::new()?;
            s.record(&e0)?;
            unsafe {
                q.moe_prompt_marked(s, &wp, &lys[it % 2].w, xm.ptr(), D, res.ptr(), m, None, None, &mut |name| {
                    let e = Event::new()?;
                    s.record(&e)?;
                    evs.push((name.to_string(), e));
                    Ok(())
                })?
            };
            s.sync()?;
            if it == 0 {
                names = evs.iter().map(|(n, _)| n.clone()).collect();
                tot = vec![0.0; evs.len()];
                continue;
            }
            let mut prev = &e0;
            for (i, (_, e)) in evs.iter().enumerate() {
                tot[i] += e.elapsed_since(prev)? as f64 * 1000.0 / 3.0;
                prev = e;
            }
        }
        let sum: f64 = tot.iter().sum();
        let mut line = format!("  stages m{m} (total {sum:.0} us):");
        for (n, t) in names.iter().zip(&tot) {
            line += &format!(" {n} {t:.0};");
        }
        println!("{line}");
    }
    // hc_mix_prompt (rmsnorm + down|inject GEMM K 8192 + up GEMM + mix) for comparison with fe-q4's prompt hc mix
    let norm: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.3 * rng.unif()).collect();
    let dn = up_f(&norm)?;
    let dd = DeviceBuffer::from_slice(&rng.bf_vec(LOWRANK * HCD, 0.02))?;
    let du = DeviceBuffer::from_slice(&rng.bf_vec(HCD * LOWRANK, 0.1))?;
    let di = DeviceBuffer::from_slice(&rng.bf_vec(HC * HCD, 0.02))?;
    let hc = HcW { norm: dn.ptr(), down: dd.ptr(), up: du.ptr(), inject: di.ptr() };
    let mixed = DeviceBuffer::<f32>::zeroed(rmax * D)?;
    let mut line = String::from("  hc_mix_prompt:");
    for m in [1024usize, 2048, 8192] {
        let it = 5;
        let us = timed(s, it, |_| unsafe { q.hc_mix_prompt(s, &wp, &hc, res.ptr(), mixed.ptr(), D, m, 1e-6) })? * 1000.0 / it as f64;
        line += &format!("  m{m} {us:.0} us ({:.2} us/row)", us / m as f64);
    }
    println!("{line}");
    q.hc_bf16.set(false);
    Ok(())
}

/// QSA decode cost per token: 10 layers (own caches each), 1 row at context P: indexer score + top-k + attention.
fn bench_qsa_decode(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("QSA decode, 10 layers, 1 row");
    let (nq, nkv, hd, kp, top, nh) = (16usize, 2usize, 256usize, 4usize, 512usize, 4usize);
    let ctx = 131072usize;
    let nl = 10usize;
    let ng = ctx / kp + 1;
    let theirs = match std::env::var("Q4F_Q4S_PTX") {
        Ok(path) => {
            let mut img = std::fs::read(&path)?;
            img.push(0);
            let m = fe_cuda::Module::load(&img)?;
            let f = m.function("q4_idx_score")?;
            Some((m, f))
        }
        Err(_) => None,
    };
    let mut kcs = Vec::new();
    let mut keys32 = Vec::new();
    let mut keys16 = Vec::new();
    for _ in 0..nl {
        kcs.push((DeviceBuffer::from_slice(&rng.bf_vec(ctx * nkv * hd, 1.0))?, DeviceBuffer::from_slice(&rng.bf_vec(ctx * nkv * hd, 1.0))?));
        let k16 = rng.bf_vec(ng * 128, 1.0);
        let k32: Vec<f32> = k16.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        keys32.push(up_f(&k32)?);
        keys16.push(DeviceBuffer::from_slice(&k16)?);
    }
    let dq = up_f(&rng.f_vec(nq * hd, 0.1))?;
    let iq = up_f(&rng.f_vec(nh * 128, 0.3))?;
    let ldg = nq * 2 * hd;
    let dg = up_f(&rng.f_vec(ldg, 1.0))?;
    let out = DeviceBuffer::<f32>::zeroed(nq * hd)?;
    let sc = DeviceBuffer::<f32>::zeroed(ng)?;
    let sc2 = DeviceBuffer::<f32>::zeroed(ng)?;
    let (dsel, dns) = (DeviceBuffer::<u32>::zeroed(top * kp + kp)?, DeviceBuffer::<i32>::zeroed(1)?);
    let chunk = 128usize;
    let part = DeviceBuffer::<f32>::zeroed(Q4f::attn_part_len(1, nkv, top * kp + kp, chunk))?;
    let scale = 1.0 / (128f32).sqrt();
    let it = 20usize;
    for p in [8192usize, 32768, 131072] {
        let pos0 = p - 1;
        let ld = (pos0 + 1) / kp;
        // bit-equality of the scores (f32 keys vs fe-q4, bf16 keys vs f32 keys holding the same values)
        unsafe { q.idx_score(s, sc.ptr(), iq.ptr(), keys32[0].ptr(), false, nh, pos0, 1, kp, ld, scale)? };
        unsafe { q.idx_score(s, sc2.ptr(), iq.ptr(), keys16[0].ptr(), true, nh, pos0, 1, kp, ld, scale)? };
        s.sync()?;
        let (a, b) = (sc.to_vec()?, sc2.to_vec()?);
        rep.exact(&format!("idx_score P {p}: bf16 keys vs f32 keys"), &a[..ld], &b[..ld]);
        if let Some((_m, f)) = &theirs {
            unsafe { s.launch(f, (1u32, ld.div_ceil(8) as u32), 256, 0, (sc2.ptr(), iq.ptr(), keys16[0].ptr(), nh as u32, pos0 as u32,
                kp as u32, ld as u32, scale))? };
            s.sync()?;
            rep.exact(&format!("idx_score P {p}: vs q4_idx_score (bf16 keys)"), &a[..ld], &sc2.to_vec()?[..ld]);
        }
        let per = |ms: f64| ms * 1000.0 / it as f64; // us for 10 layers
        let t32 = per(timed(s, it, |i| { for l in 0..nl { let _ = i; unsafe { q.idx_score(s, sc.ptr(), iq.ptr(), keys32[l].ptr(), false, nh, pos0, 1, kp, ld, scale)? }; } Ok(()) })?);
        let t16 = per(timed(s, it, |_| { for l in 0..nl { unsafe { q.idx_score(s, sc.ptr(), iq.ptr(), keys16[l].ptr(), true, nh, pos0, 1, kp, ld, scale)? }; } Ok(()) })?);
        let tth = if let Some((_m, f)) = &theirs {
            per(timed(s, it, |_| { for l in 0..nl { unsafe { s.launch(f, (1u32, ld.div_ceil(8) as u32), 256, 0, (sc2.ptr(), iq.ptr(), keys16[l].ptr(),
                nh as u32, pos0 as u32, kp as u32, ld as u32, scale))? }; } Ok(()) })?)
        } else { f64::NAN };
        let ttk = per(timed(s, it, |_| { for _l in 0..nl { unsafe { q.qsa_topk(s, dsel.ptr(), dns.ptr(), sc.ptr(), ld, pos0, 1, kp, top)? }; } Ok(()) })?);
        let tat = per(timed(s, it, |_| { for l in 0..nl { unsafe { q.attn(s, out.ptr(), dq.ptr(), kcs[l].0.ptr(), kcs[l].1.ptr(), dg.ptr(), ldg, 2 * hd, nq, nkv,
            pos0, 1, 0.0625, Some((dsel.ptr(), dns.ptr(), top, kp)), chunk, part.ptr())? }; } Ok(()) })?);
        let kb = (nl * ld * 128) as f64;
        println!("  P {p:6}: score f32 keys {t32:.0} us ({:.0} GB/s), bf16 keys {t16:.0} us ({:.0} GB/s), q4_idx_score bf16 {tth:.0} us; topk {ttk:.0} us; attn {tat:.0} us => {:.2} ms/token (bf16 keys) / {:.2} (f32 keys)",
            kb * 4.0 / (t32 * 1e3), kb * 2.0 / (t16 * 1e3), (t16 + ttk + tat) / 1000.0, (t32 + ttk + tat) / 1000.0);
    }
    // prompt rows at long context: 2048 rows ending at P, one layer: q4_idx_score (bf16 keys) + qsa_topk
    if let Some((_m, f)) = &theirs {
        let rows = 2048usize;
        let iqp = up_f(&rng.f_vec(rows * nh * 128, 0.3))?;
        for p in [16384usize, 32768, 102400] {
            let pos0 = p - rows;
            let ld = p / kp;
            let scp = DeviceBuffer::<f32>::zeroed(rows * ld)?;
            let (ps, pn) = (DeviceBuffer::<u32>::zeroed(rows * top)?, DeviceBuffer::<i32>::zeroed(rows)?);
            let it = 3;
            let ts = timed(s, it, |_| unsafe { Ok(s.launch(f, (rows as u32, ld.div_ceil(8) as u32), 256, 0, (scp.ptr(), iqp.ptr(), keys16[0].ptr(),
                nh as u32, pos0 as u32, kp as u32, ld as u32, scale))?) })? * 1000.0 / it as f64;
            let tk = timed(s, it, |_| unsafe { q.qsa_topk(s, ps.ptr(), pn.ptr(), scp.ptr(), ld, pos0, rows, kp, top) })? * 1000.0 / it as f64;
            let theirs_sc = scp.to_vec()?;
            let scm = DeviceBuffer::<f32>::zeroed(rows * ld)?;
            unsafe { q.idx_score_rows(s, scm.ptr(), iqp.ptr(), keys16[0].ptr(), nh, pos0, rows, kp, ld, scale)? };
            s.sync()?;
            rep.exact(&format!("idx_score_rows 2048 rows ending at {p}: vs q4_idx_score"), &scm.to_vec()?, &theirs_sc);
            let tm = timed(s, it, |_| unsafe { q.idx_score_rows(s, scm.ptr(), iqp.ptr(), keys16[0].ptr(), nh, pos0, rows, kp, ld, scale) })? * 1000.0 / it as f64;
            println!("    q4f_idx_score_rows {tm:.0} us");
            let fl = 2.0 * (rows * nh * 128) as f64 * (ld as f64 - rows as f64 / 8.0);
            println!("  prompt 2048 rows ending at {p:6}: q4_idx_score {ts:.0} us ({:.1} TF), qsa_topk {tk:.0} us  (per layer)", fl / (ts * 1e6));
        }
    }
    Ok(())
}

/// GDN reference bf16 points (Q4f::gdn_bf16): conv out rounding (flags 1 / 2) against the unrounded launch,
/// beta rounding (flag 4) in q4f_gdn_rec, q4f_gdn_rec_seg and q4f_gdn_chunk against the f64 reference with the
/// rounded beta, segments vs one slot at a time, and chunk invariance.
fn check_gdnbf(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("GDN bf16 points (Q4F_GDN_BF16 flags 1 / 2 / 4)");
    let (nkh, nvh) = (16usize, 32usize);
    let cd = 2 * nkh * 128 + nvh * 128;
    let vd = nvh * 128;
    let ldab = 64usize;
    // conv: segments, flag 0 vs 1 vs 2
    let slots = 4usize;
    let per = 3usize;
    let rows = slots * per;
    let cn = 3 * cd;
    let w = up_f(&rng.f_vec(cd * 4, 0.5))?;
    let cs0 = rng.f_vec(slots * cn, 1.0);
    let x = up_f(&rng.f_vec(rows * cd, 1.0))?;
    let segs: Vec<(usize, usize, usize, bool)> = (0..slots).map(|i| (i * per, per, (i * 3 + 1) % slots, i == 2)).collect();
    let mut outs = vec![];
    for fl in [0u32, 1, 2] {
        q.gdn_bf16.set(fl);
        let cst = up_f(&cs0)?;
        let out = DeviceBuffer::<f32>::zeroed(rows * cd)?;
        unsafe { q.gdn_conv_segs(s, out.ptr(), x.ptr(), cd, w.ptr(), cst.ptr(), cn, cd, &segs)? };
        s.sync()?;
        outs.push((out.to_vec()?, cst.to_vec()?));
    }
    let r0: Vec<f32> = outs[0].0.iter().map(|&v| refs::rb(v)).collect();
    rep.exact("conv flag 1 == r(conv flag 0)", &outs[1].0, &r0);
    rep.flag(outs[1].1 == outs[0].1 && outs[2].1 == outs[0].1, "conv state differs between flags");
    let bfv = outs[2].0.iter().all(|&v| refs::rb(v) == v);
    rep.flag(bfv, "conv flag 2 output not bf16-valued");
    let nd = outs[2].0.iter().zip(&outs[1].0).filter(|(x, y)| x != y).count();
    let md = outs[2].0.iter().zip(&outs[1].0).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    println!("  conv flag 2 vs flag 1 (one more rounding, of acc): {nd} of {} differ, max |d| {md:.3e} (report only)", outs[1].0.len());
    println!("  conv state equal across flags, flag 2 bf16-valued: checked");
    // beta: rows of b away from bf16 midpoints of sigmoid (so host and device round alike)
    let n = 100usize;
    let conv: Vec<f32> = rng.f_vec(n * cd, 1.0).iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    let mut ab = rng.f_vec(n * ldab, 2.0);
    let mut ab_eff = ab.clone();
    for r in 0..n {
        for h in 0..nvh {
            let i = r * ldab + nvh + h;
            loop {
                let b = ab[i];
                let sg = 1.0f32 / (1.0 + (-b).exp());
                let lo = (sg.to_bits() & 0xffff) as i64;
                if (lo - 0x8000).abs() > 256 && lo > 256 && lo < 0xffff - 256 {
                    let be = refs::rb(sg) as f64;
                    ab_eff[i] = (be / (1.0 - be)).ln() as f32;
                    break;
                }
                ab[i] = 2.0 * (rng.unif() * 2.0 - 1.0);
            }
        }
    }
    let a: Vec<f32> = (0..nvh).map(|_| -(0.5 + 3.5 * (rng.unif() * 0.5 + 0.5))).collect();
    let dtb = rng.f_vec(nvh, 0.5);
    let st0 = rng.f_vec(nvh * 16384, 0.05);
    let (dc, dab, da, ddt) = (up_f(&conv)?, up_f(&ab)?, up_f(&a)?, up_f(&dtb)?);
    let mut ws = st0.clone();
    let wo = refs::gdn(&conv, &ab_eff, ldab, &a, &dtb, &mut ws, n);
    let mut ws0 = st0.clone();
    let wo0 = refs::gdn(&conv, &ab, ldab, &a, &dtb, &mut ws0, n);
    q.gdn_bf16.set(4);
    let chunk = |cut: usize| -> Result<(Vec<f32>, Vec<f32>)> {
        let st = up_f(&st0)?;
        let o = DeviceBuffer::<f32>::zeroed(n * vd)?;
        let mut r0 = 0;
        for m in [cut, n - cut] {
            if m > 0 {
                unsafe { q.gdn_prompt(s, o.ptr().byte_add(r0 * vd * 4), dc.ptr().byte_add(r0 * cd * 4), dab.ptr().byte_add(r0 * ldab * 4),
                    ldab, da.ptr(), ddt.ptr(), st.ptr(), m)? };
            }
            r0 += m;
        }
        s.sync()?;
        Ok((o.to_vec()?, st.to_vec()?))
    };
    let (go, gs) = chunk(n)?;
    rep.close("chunk beta r o vs f64 (rounded beta)", &go, &wo, 1e-4);
    rep.close("chunk beta r state vs f64 (rounded beta)", &gs, &ws, 1e-5);
    let (go2, gs2) = chunk(64)?;
    rep.flag(go2 == go && gs2 == gs, "chunk beta r: 64 + 36 rows differ from 100");
    let dd = go.iter().zip(&wo0).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max);
    println!("  chunk 64 + 36 == 100 rows: checked; max |o - f64 unrounded beta| = {dd:.2e} (the rounding is visible)");
    let m = 8usize;
    let st = up_f(&st0)?;
    let o = DeviceBuffer::<f32>::zeroed(m * vd)?;
    unsafe { q.gdn_rec(s, o.ptr(), dc.ptr(), dab.ptr(), ldab, ddt.ptr(), da.ptr(), st.ptr(), m, nkh, nvh, 1e-6, false)? };
    s.sync()?;
    let mut wsm = st0.clone();
    let wom = refs::gdn(&conv[..m * cd], &ab_eff[..m * ldab], ldab, &a, &dtb, &mut wsm, m);
    let (ro, rs) = (o.to_vec()?, st.to_vec()?);
    rep.close("rec beta r o vs f64 (rounded beta)", &ro, &wom, 1e-5);
    rep.close("rec beta r state vs f64 (rounded beta)", &rs, &wsm, 1e-5);
    // segments (one launch, 2 slots x 4 rows) == q4f_gdn_rec per slot
    let sn = nvh * 128 * 128;
    let sst = up_f(&[st0.clone(), st0.clone()].concat())?;
    let os = DeviceBuffer::<f32>::zeroed(m * vd)?;
    unsafe { q.gdn_rec_segs(s, os.ptr(), dc.ptr(), dab.ptr(), ldab, ddt.ptr(), da.ptr(), sst.ptr(), sn, nkh, nvh, 1e-6,
        &[(0, 4, 1, false), (4, 4, 0, false)])? };
    s.sync()?;
    let st1 = up_f(&st0)?;
    let o1 = DeviceBuffer::<f32>::zeroed(m * vd)?;
    unsafe { q.gdn_rec(s, o1.ptr(), dc.ptr(), dab.ptr(), ldab, ddt.ptr(), da.ptr(), st1.ptr(), 4, nkh, nvh, 1e-6, false)? };
    s.sync()?;
    let (sv, ov, s1v) = (sst.to_vec()?, os.to_vec()?, st1.to_vec()?);
    rep.flag(ov[..4 * vd] == o1.to_vec()?[..4 * vd] && sv[sn..] == s1v[..], "rec_seg beta r differs from q4f_gdn_rec");
    println!("  rec_seg (2 slots) == q4f_gdn_rec slot alone, beta r: checked");
    // flag 6 (oracle form: conv r(silu(r(acc))) + beta r) through conv_segs + rec_segs on a bf16 gp
    {
        let ldp = cd + vd + 2 * nvh + 64;
        let per = 4usize;
        let rows = 2 * per;
        let mut gpv: Vec<f32> = rng.f_vec(rows * ldp, 1.0).iter().map(|&v| refs::rb(v)).collect();
        let mut abe = vec![0f32; rows * ldab];
        for r in 0..rows {
            for h in 0..nvh {
                let i = r * ldp + cd + vd + nvh + h;
                loop {
                    let b = gpv[i];
                    let sg = 1.0f32 / (1.0 + (-b).exp());
                    let lo = (sg.to_bits() & 0xffff) as i64;
                    if (lo - 0x8000).abs() > 256 && lo > 256 && lo < 0xffff - 256 {
                        let be = refs::rb(sg) as f64;
                        abe[r * ldab + nvh + h] = (be / (1.0 - be)).ln() as f32;
                        break;
                    }
                    gpv[i] = refs::rb(2.0 * (rng.unif() * 2.0 - 1.0));
                }
                abe[r * ldab + h] = gpv[r * ldp + cd + vd + h];
            }
        }
        let gp = up_f(&gpv)?;
        let cs0: Vec<f32> = rng.f_vec(2 * cn, 1.0).iter().map(|&v| refs::rb(v)).collect();
        let segs = [(0usize, per, 1usize, false), (per, per, 0usize, false)];
        let mut res = vec![];
        for fl in [6u32, 2] {
            q.gdn_bf16.set(fl);
            let cst = up_f(&cs0)?;
            let sst = up_f(&[st0.clone(), st0.clone()].concat())?;
            let conv6 = DeviceBuffer::<f32>::zeroed(rows * cd)?;
            let o6 = DeviceBuffer::<f32>::zeroed(rows * vd)?;
            unsafe {
                q.gdn_conv_segs(s, conv6.ptr(), gp.ptr(), ldp, w.ptr(), cst.ptr(), cn, cd, &segs)?;
                q.gdn_rec_segs(s, o6.ptr(), conv6.ptr(), gp.ptr().add::<f32>(cd + vd), ldp, ddt.ptr(), da.ptr(), sst.ptr(), sn, nkh, nvh,
                    1e-6, &segs)?;
            }
            s.sync()?;
            res.push((conv6.to_vec()?, o6.to_vec()?, sst.to_vec()?));
        }
        rep.exact("flag 6 conv out == flag 2 conv out", &res[0].0, &res[1].0);
        rep.flag(res[0].0.iter().all(|&v| refs::rb(v) == v), "flag 6 conv out not bf16-valued");
        let mut wo6 = vec![];
        let mut ws6 = vec![];
        for (k, &(r0, n, slot, _)) in segs.iter().enumerate() {
            let _ = k;
            let mut st = st0.clone();
            let o = refs::gdn(&res[0].0[r0 * cd..(r0 + n) * cd], &abe[r0 * ldab..(r0 + n) * ldab], ldab, &a, &dtb, &mut st, n);
            wo6.push((r0, o));
            ws6.push((slot, st));
        }
        let mut want_o = vec![0f32; rows * vd];
        for (r0, o) in &wo6 {
            want_o[r0 * vd..r0 * vd + o.len()].copy_from_slice(o);
        }
        let mut want_s = vec![0f32; 2 * sn];
        for (slot, st) in &ws6 {
            want_s[slot * sn..(slot + 1) * sn].copy_from_slice(st);
        }
        rep.close("flag 6 segs o vs f64 (GPU conv out, rounded beta)", &res[0].1, &want_o, 1e-5);
        rep.close("flag 6 segs state vs f64 (rounded beta)", &res[0].2, &want_s, 1e-5);
        let dd = res[0].1.iter().zip(&res[1].1).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max);
        println!("  flag 6 vs flag 2 o max |d| = {dd:.2e} (beta rounding visible)");
    }
    q.gdn_bf16.set(0);
    Ok(())
}

fn check_gdn_rec(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("GDN decode recurrence (q4f_gdn_rec)");
    let (nkh, nvh, ldab) = (16usize, 32usize, 64usize);
    let ch = 2 * nkh * 128 + nvh * 128;
    let rows = 4usize;
    let conv: Vec<f32> = rng.f_vec(rows * ch, 2.0).iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    let ab = rng.f_vec(rows * ldab, 1.0);
    let a: Vec<f32> = (0..nvh).map(|_| -0.5 - 3.5 * rng.unif().abs()).collect();
    let dtb = rng.f_vec(nvh, 0.5);
    let st0 = rng.f_vec(nvh * 128 * 128, 0.05);
    let (dc, dab, da, ddt) = (up_f(&conv)?, up_f(&ab)?, up_f(&a)?, up_f(&dtb)?);
    let st = up_f(&st0)?;
    let o = DeviceBuffer::<f32>::zeroed(rows * nvh * 128)?;
    unsafe { q.gdn_rec(s, o.ptr(), dc.ptr(), dab.ptr(), ldab, ddt.ptr(), da.ptr(), st.ptr(), rows, nkh, nvh, 1e-6, false)? };
    s.sync()?;
    let (go, gs) = (o.to_vec()?, st.to_vec()?);
    let mut ws = st0.clone();
    let wo = refs::gdn(&conv, &ab, ldab, &a, &dtb, &mut ws, rows);
    rep.close("gdn_rec o vs f64", &go, &wo, 1e-5);
    rep.close("gdn_rec state vs f64", &gs, &ws, 1e-5);
    // one row at a time == 4 rows
    let st1 = up_f(&st0)?;
    let o1 = DeviceBuffer::<f32>::zeroed(rows * nvh * 128)?;
    for r in 0..rows {
        unsafe { q.gdn_rec(s, o1.ptr().byte_add(r * nvh * 128 * 4), dc.ptr().byte_add(r * ch * 4), dab.ptr().byte_add(r * ldab * 4),
            ldab, ddt.ptr(), da.ptr(), st1.ptr(), 1, nkh, nvh, 1e-6, false)? };
    }
    s.sync()?;
    rep.flag(o1.to_vec()? == go && st1.to_vec()? == gs, "gdn_rec: 4 x 1 row differs from 4 rows");
    println!("  4 x 1 row == 4 rows: checked");
    let other = if let Ok(path) = std::env::var("Q4F_Q4S_PTX") {
        let mut img = std::fs::read(&path)?;
        img.push(0);
        let m = fe_cuda::Module::load(&img)?;
        let f = m.function("q4_gdn_rec")?;
        let st2 = up_f(&st0)?;
        let o2 = DeviceBuffer::<f32>::zeroed(rows * nvh * 128)?;
        unsafe {
            s.launch(&f, nvh as u32, 512, 0, (o2.ptr(), dc.ptr(), dab.ptr(), ldab as u32, ddt.ptr(), da.ptr(), st2.ptr(), rows as u32,
                nkh as u32, nvh as u32, 1e-6f32, 0u32))?
        };
        s.sync()?;
        rep.exact("gdn_rec o vs q4_gdn_rec", &go, &o2.to_vec()?);
        rep.exact("gdn_rec state vs q4_gdn_rec", &gs, &st2.to_vec()?);
        Some((m, f))
    } else {
        None
    };
    // speed: 30 layers worth of states (60 MiB, past L2), one row each
    let sts: Vec<DeviceBuffer<f32>> = (0..30).map(|_| up_f(&st0)).collect::<Result<_>>()?;
    let mine = timed(s, 30 * 20, |i| unsafe { q.gdn_rec(s, o.ptr(), dc.ptr(), dab.ptr(), ldab, ddt.ptr(), da.ptr(), sts[i % 30].ptr(), 1, nkh, nvh, 1e-6, false) })?;
    let mut line = format!("  speed 1 row: q4f_gdn_rec {:.1} us/layer ({:.0} GB/s, 30 layers {:.2} ms)", mine * 1000.0 / 600.0,
        4.0 * 65536.0 * 32.0 / (mine * 1e6 / 600.0), mine * 30.0 / 600.0);
    if let Some((_m, f)) = &other {
        let theirs = timed(s, 30 * 20, |i| unsafe {
            s.launch(f, nvh as u32, 512, 0, (o.ptr(), dc.ptr(), dab.ptr(), ldab as u32, ddt.ptr(), da.ptr(), sts[i % 30].ptr(), 1u32,
                nkh as u32, nvh as u32, 1e-6f32, 0u32))?; Ok(())
        })?;
        line += &format!("; q4_gdn_rec {:.1} us/layer", theirs * 1000.0 / 600.0);
    }
    println!("{line}");
    Ok(())
}

fn check_ple(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("PLE post (q4f_ple_post)");
    let rows = 5usize;
    let key = rng.f_vec(rows * HCD, 1.0);
    let value = rng.f_vec(rows * D, 1.0);
    let res0 = rng.f_vec(rows * HCD, 2.0);
    let nk: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.2 * rng.unif()).collect();
    let nq: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.2 * rng.unif()).collect();
    let nc: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.2 * rng.unif()).collect();
    let cw = rng.f_vec(HCD * 4, 0.5);
    let h0 = rng.f_vec(9 * HCD, 1.0);
    let (dk, dv, dnk, dnq, dnc, dcw) = (up_f(&key)?, up_f(&value)?, up_f(&nk)?, up_f(&nq)?, up_f(&nc)?, up_f(&cw)?);
    let run = |cut: usize| -> Result<(Vec<f32>, Vec<f32>)> {
        let (dr, dh) = (up_f(&res0)?, up_f(&h0)?);
        let cn = DeviceBuffer::<f32>::zeroed(rows * HCD)?;
        let mut r0 = 0;
        for n in [cut, rows - cut] {
            if n > 0 {
                unsafe {
                    q.ple_post(s, dr.ptr().byte_add(r0 * HCD * 4), dk.ptr().byte_add(r0 * HCD * 4), dv.ptr().byte_add(r0 * D * 4),
                        dnk.ptr(), dnq.ptr(), dnc.ptr(), dcw.ptr(), dh.ptr(), cn.ptr(), n, false, 1e-6)?
                };
            }
            r0 += n;
        }
        s.sync()?;
        Ok((dr.to_vec()?, dh.to_vec()?))
    };
    let (gr, gh) = run(rows)?;
    // f64 reference
    let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
    let mut seq: Vec<Vec<f64>> = (0..9).map(|j| h0[j * HCD..(j + 1) * HCD].iter().map(|&v| v as f64).collect()).collect();
    let mut wr = vec![0f32; rows * HCD];
    for r in 0..rows {
        let mut gated = vec![0f64; HCD];
        for st in 0..4 {
            let k: Vec<f64> = key[r * HCD + st * D..r * HCD + (st + 1) * D].iter().map(|&v| v as f64).collect();
            let x: Vec<f64> = res0[r * HCD + st * D..r * HCD + (st + 1) * D].iter().map(|&v| v as f64).collect();
            let (rk, rx) = (rms(&k), rms(&x));
            let dot: f64 = (0..D).map(|i| k[i] / rk * nk[st * D + i] as f64 * x[i] / rx * nq[st * D + i] as f64).sum();
            let g = dot / (D as f64).sqrt();
            let gp = g.signum() * g.abs().max(1e-6).sqrt();
            let gate = 1.0 / (1.0 + (-gp).exp());
            for i in 0..D {
                gated[st * D + i] = value[r * D + i] as f64 * gate;
            }
        }
        let mut cnv = vec![0f64; HCD];
        for st in 0..4 {
            let rg = rms(&gated[st * D..(st + 1) * D]);
            for i in 0..D {
                cnv[st * D + i] = gated[st * D + i] / rg * nc[st * D + i] as f64;
            }
        }
        seq.push(cnv);
        let q0 = seq.len() - 1;
        for c in 0..HCD {
            let mut acc = 0.0;
            for k in 0..4 {
                acc += cw[c * 4 + k] as f64 * seq[q0 - (3 - k) * 3][c];
            }
            let sv = acc / (1.0 + (-acc).exp());
            wr[r * HCD + c] = (res0[r * HCD + c] as f64 + gated[c] + sv) as f32;
        }
    }
    let n = seq.len();
    let wh: Vec<f32> = (0..9).flat_map(|j| seq[n - 9 + j].iter().map(|&v| v as f32).collect::<Vec<_>>()).collect();
    rep.close("ple res vs f64", &gr, &wr, 1e-5);
    rep.close("ple hist vs f64", &gh, &wh, 1e-5);
    let (gr2, gh2) = run(2)?;
    rep.flag(gr2 == gr && gh2 == gh, "ple: 2 + 3 rows differ from 5 rows");
    println!("  2 + 3 rows == 5 rows: checked");
    // fe-q4's chain (q4_rmsnorm x3, q4_ple_gate, q4_ple_conv) from its built PTX, if given: must be bit-equal
    if let Ok(path) = std::env::var("Q4F_Q4S_PTX") {
        let mut img = std::fs::read(&path)?;
        img.push(0);
        let m = fe_cuda::Module::load(&img)?;
        let (frn, fg, fc) = (m.function("q4_rmsnorm")?, m.function("q4_ple_gate")?, m.function("q4_ple_conv")?);
        // bf=1: fe-q4 rounds the PLE chain at more points than q4f_ple_post (not wired in the engine), so bf=0 only
        for bfr in [false] {
        let (gr, gh) = if bfr {
            q.hc_bf16.set(true);
            let v = run(rows)?;
            q.hc_bf16.set(false);
            v
        } else {
            (gr.clone(), gh.clone())
        };
        let (dr, dh) = (up_f(&res0)?, up_f(&h0)?);
        let kn = DeviceBuffer::<f32>::zeroed(rows * HCD)?;
        let qn = DeviceBuffer::<f32>::zeroed(rows * HCD)?;
        let gt = DeviceBuffer::<f32>::zeroed(rows * HCD)?;
        let cn = DeviceBuffer::<f32>::zeroed(rows * HCD)?;
        let g4 = (rows * 4) as u32;
        unsafe {
            s.launch(&frn, g4, 256, 0, (kn.ptr(), dk.ptr(), dnk.ptr(), D as u32, 4u32, 1e-6f32))?;
            s.launch(&frn, g4, 256, 0, (qn.ptr(), dr.ptr(), dnq.ptr(), D as u32, 4u32, 1e-6f32))?;
            s.launch(&fg, g4, 256, 0, (gt.ptr(), kn.ptr(), qn.ptr(), dv.ptr(), D as u32, 4u32, bfr as u32))?;
            s.launch(&frn, g4, 256, 0, (cn.ptr(), gt.ptr(), dnc.ptr(), D as u32, 4u32, 1e-6f32))?;
            s.launch(&fc, (HCD / 256) as u32, 256, 0, (dr.ptr(), gt.ptr(), cn.ptr(), dcw.ptr(), dh.ptr(), rows as u32,
                HCD as u32, 3u32, fe_cuda::DevPtr::NULL, 0u32, bfr as u32))?;
        }
        s.sync()?;
        let (qr, qh) = (dr.to_vec()?, dh.to_vec()?);
        rep.exact(&format!("ple res vs fe-q4 chain (bf16 points {bfr})"), &gr, &qr);
        rep.exact(&format!("ple hist vs fe-q4 chain (bf16 points {bfr})"), &gh, &qh);
        }
    }
    Ok(())
}

/// Milliseconds for f(0..iters) on s.
fn timed(s: &Stream, iters: usize, mut f: impl FnMut(usize) -> Result<()>) -> Result<f64> {
    let (a, b) = (Event::new()?, Event::new()?);
    s.record(&a)?;
    for i in 0..iters {
        f(i)?;
    }
    s.record(&b)?;
    b.sync()?;
    Ok(b.elapsed_since(&a)? as f64)
}

fn bench_prompt(q: &Q4f, s: &Stream, rng: &mut Rng, pool: &DeviceBuffer<u16>, pool_bytes: usize) -> Result<()> {
    for (name, n, k) in [("gdn in 2048->12352", 12352usize, 2048usize), ("gdn out 4096->2048", 2048, 4096),
        ("attn qkv 2048->9216", 9216, 2048), ("router|sh 2048->1281", 1281, 2048), ("lm_head 2048->248320", 248320, 2048)] {
        let mut line = format!("  gemm {name:24}:");
        let xs2 = up_f(&rng.f_vec(2048 * 8192, 1.0))?;
        let o2 = DeviceBuffer::<f32>::zeroed(2048 * n.min(16384))?;
        for m in [64usize, 256, 1024, 2048] {
            if n > 16384 && m > 64 {
                continue;
            }
            let wb = n * k * 2;
            let copies = (pool_bytes / wb).clamp(1, 8);
            let run = |i: usize| -> Result<()> {
                unsafe { q.gemm(s, o2.ptr(), n, xs2.ptr(), k, m, k, &[(pool.ptr().byte_add((i % copies) * wb), n)], 1.0, Epi::Set) }
            };
            run(0)?;
            let it = if m * n > 1 << 24 { 4 } else { 16 };
            let us = timed(s, it, run)? * 1000.0 / it as f64;
            line += &format!("  m{m} {us:.0}us {:.1}TF", 2.0 * (m * n * k) as f64 / (us * 1e6));
        }
        println!("{line}");
    }
    let ly = make_layer(q, s, rng)?;
    {
        let rmax = 2048;
        let wp = WsP::new(rmax)?;
        let xm = up_f(&rng.f_vec(rmax * D, 1.5))?;
        let res = up_f(&rng.f_vec(rmax * HCD, 1.0))?;
        unsafe { s.memcpy_htod(wp.lo.ptr(), &rng.f_vec(rmax * LO_LD, 1.0))? };
        let mut line = String::from("  MoE prompt layer:");
        for m in [128usize, 512, 2048] {
            unsafe { q.moe_prompt(s, &wp, &ly.w, xm.ptr(), D, res.ptr(), m, None, None)? };
            let us = timed(s, 5, |_| unsafe { q.moe_prompt(s, &wp, &ly.w, xm.ptr(), D, res.ptr(), m, None, None) })? * 1000.0 / 5.0;
            let fl = 2.0 * (m * TOPK) as f64 * (2.0 * (F * D) as f64 + (D * F) as f64);
            line += &format!("  m{m} {us:.0}us ({:.1} TF routed, {:.0} us/row)", fl / (us * 1e6), us / m as f64);
        }
        println!("{line}");
    }
    Ok(())
}

fn bench_moe(q: &Q4f, s: &Stream, rng: &mut Rng) -> Result<()> {
    // 4 layers (1.8 GB of experts) and 8 different inputs rotate, so the experts come from DRAM as in the model
    let lys: Vec<Layer> = (0..4).map(|_| make_layer(q, s, rng)).collect::<Result<_>>()?;
    let xms: Vec<DeviceBuffer<f32>> = (0..8).map(|_| up_f(&rng.f_vec(MAXROWS * D, 1.5))).collect::<Result<_>>()?;
    let res = up_f(&rng.f_vec(MAXROWS * HCD, 1.0))?;
    let ws = Ws::new()?;
    let exp_bytes = (1024 * 2048 / 2 + 2048 * 512 / 2) as f64 * (1.0 + 1.0 / 8.0);
    let dense = ((E + 1 + 2 * F) * D * 2 + D * F * 2) as f64;
    let mut line = String::from("  MoE layer (rotating 4 layers x 8 inputs):");
    for m in [1usize, 4, 8, 16] {
        let mut nexp = 0usize;
        for i in 0..32 {
            unsafe { q.moe(s, &ws, &lys[i % 4].w, xms[i % 8].ptr(), D, res.ptr(), m, None, None)? };
            s.sync()?;
            let ids = ws.ids.to_vec()?;
            let uniq: std::collections::BTreeSet<i32> = ids[..m * TOPK].iter().copied().collect();
            nexp += uniq.len();
        }
        let us = timed(s, 32, |i| unsafe { q.moe(s, &ws, &lys[i % 4].w, xms[i % 8].ptr(), D, res.ptr(), m, None, None) })? * 1000.0 / 32.0;
        let bytes = nexp as f64 / 32.0 * exp_bytes + dense;
        line += &format!("  m{m} {us:.1}us ({:.1} exp, {:.0}GB/s)", nexp as f64 / 32.0, bytes / (us * 1e3));
    }
    println!("{line}");
    Ok(())
}

fn bench(q: &Q4f, s: &Stream, rng: &mut Rng) -> Result<()> {
    const ROOF: f64 = 273.0;
    println!("bench (weights rotate through copies beyond L2; GB/s = weight bytes / time; roof {ROOF} GB/s)");
    let pool_bytes = 1usize << 30;
    let pool = DeviceBuffer::<u16>::zeroed(pool_bytes / 2)?;
    let xs = up_f(&rng.f_vec(MAXROWS * 8192, 1.0))?;
    let out = DeviceBuffer::<f32>::zeroed(MAXROWS * 248320 + 64)?;
    // Q4F_BENCH_SHAPES=name:n:k;..: these shapes instead (e.g. the per-card slices of a tensor-parallel split)
    let custom: Vec<(String, usize, usize)> = std::env::var("Q4F_BENCH_SHAPES").unwrap_or_default().split(';')
        .filter_map(|e| {
            let f: Vec<&str> = e.split(':').collect();
            (f.len() == 3).then(|| Some((f[0].to_string(), f[1].parse().ok()?, f[2].parse().ok()?))).flatten()
        })
        .collect();
    let base: [(&str, usize, usize); 9] = [
        ("gdn in qkv|z|a|b 2048->12352", 12352, 2048),
        ("gdn out 4096->2048", 2048, 4096),
        ("attn q|k|v 2048->9216", 9216, 2048),
        ("idx qk 2048->640", 640, 2048),
        ("router|shared 2048->1281", 1281, 2048),
        ("shared down 512->2048", 2048, 512),
        ("hc down|inj 8192->260", 260, 8192),
        ("lm_head 2048->248320", 248320, 2048),
        ("hc up 256->8192 (plain)", 8192, 256),
    ];
    let all = custom.is_empty();
    let shapes: Vec<(String, usize, usize)> = if all {
        base.iter().map(|&(a, n, k)| (a.to_string(), n, k)).collect()
    } else {
        custom
    };
    for (name, n, k) in shapes {
        let wbytes = n * k * 2;
        let copies = (pool_bytes / wbytes).clamp(1, 64);
        let ks = ks_for(n, k);
        let mut line = format!("  {name:30} ks {ks}:");
        for m in [1usize, 4, 8, 16] {
            let iters = if wbytes > 256 << 20 { 6 } else { 64 };
            let run = |i: usize| -> Result<()> {
                unsafe {
                    let w = pool.ptr().byte_add((i % copies) * wbytes);
                    q.gemv(s, out.ptr(), n, xs.ptr(), k, m, k, &[(w, n)], ks, 1.0, Epi::Set)
                }
            };
            for i in 0..4 {
                run(i)?;
            }
            let ms = timed(s, iters, run)?;
            let us = ms * 1000.0 / iters as f64;
            let gbs = wbytes as f64 / (us * 1e3);
            line += &format!("  m{m} {us:.1}us {gbs:.0}GB/s ({:.0}%)", 100.0 * gbs / ROOF);
        }
        println!("{line}");
    }
    if std::env::var("Q4F_BENCH").map(|v| v == "prompt").unwrap_or(false) {
        return bench_prompt(q, s, rng, &pool, pool_bytes);
    }
    if all {
        bench_prompt(q, s, rng, &pool, pool_bytes)?;
    }
    // hc mix (norm + down|inject + up+mix) with rotating weights
    {
        let wb = (LOWRANK + HC) * HCD * 2 + HCD * LOWRANK * 2;
        let copies = 32;
        let norm = up_f(&vec![1.0f32; HCD])?;
        let ws = Ws::new()?;
        let mut line = format!("  {:30}     :", "hc_mix (3 launches)");
        for m in [1usize, 4, 8, 16] {
            let run = |i: usize| -> Result<()> {
                let b = pool.ptr().byte_add((i % copies) * wb);
                let hc = HcW { norm: norm.ptr(), down: b, inject: b.byte_add(LOWRANK * HCD * 2), up: b.byte_add((LOWRANK + HC) * HCD * 2) };
                unsafe { q.hc_mix(s, &ws, &hc, xs.ptr(), out.ptr(), D, m, 1e-6) }
            };
            for i in 0..4 {
                run(i)?;
            }
            let us = timed(s, 64, run)? * 1000.0 / 64.0;
            line += &format!("  m{m} {us:.1}us {:.0}GB/s", wb as f64 / (us * 1e3));
        }
        println!("{line}");
    }
    bench_moe(q, s, rng)
}


/// `q4f-check arbench3`: the cross-card exchange of tensor-parallel decode (fe-q4 Q4_TP) on the cards AR_CARDS (CUDA
/// ordinals, default 0,1,2; `0,0,0` = one card and three streams: checks the protocol, its timings mean nothing).
/// AR_K (64) reductions in one graph a rank, the graphs launched together; us a reduction = graph time / AR_K (median
/// of 20, [min-max]). Variants (AR_VARIANTS): local (the sum kernel, no exchange: the launch floor), p2p (LL words
/// written into each peer card memory, read locally), host (LL words through mapped pinned host memory), ping-p2p /
/// ping-host (a flag only), pull (each rank writes its words into its own memory, the others read them over P2P),
/// ring (q4t_ar_ring3: two hops, one flow in and one out a card), in0 / out0 (timing only: ranks 1, 2 push to rank 0 /
/// rank 0 pushes to ranks 1, 2). Payload: AR_ROWS rows x AR_N f32 (2048 = one f32 hidden row; 1024 = the same as bf16).
/// Every reduction result is checked: identical bits on every rank, equal to ((x0 + x1) + x2).
fn arbench3() -> Result<()> {
    use fe_cuda::{Function, Graph, HostBuffer, Module};
    let env_list = |k: &str, d: &str| -> Vec<usize> {
        std::env::var(k).unwrap_or(d.into()).split(',').filter_map(|v| v.trim().parse().ok()).collect()
    };
    let cards: Vec<i32> = env_list("AR_CARDS", "0,1,2").iter().map(|&c| c as i32).collect();
    let nr = cards.len();
    ensure!(nr == 2 || nr == 3, "AR_CARDS: two or three cards");
    let same = cards.iter().all(|&c| c == cards[0]);
    let rows_l = env_list("AR_ROWS", "1,2,4,8,16");
    let ns = env_list("AR_N", "2048,1024");
    let k: usize = env_list("AR_K", "64")[0];
    let nmax = rows_l.iter().max().unwrap() * ns.iter().max().unwrap();
    let mut ctxs = vec![];
    for &c in &cards {
        if same && !ctxs.is_empty() {
            break;
        }
        ctxs.push(Context::new(c)?);
    }
    let cx = |r: usize| if same { &ctxs[0] } else { &ctxs[r] };
    let mut p2p = true;
    if !same {
        for a in 0..nr {
            for b in (0..nr).filter(|&b| b != a) {
                cx(a).bind()?;
                if let Err(e) = cx(a).enable_peer(cx(b)) {
                    println!("arbench3: no peer access {a} -> {b}: {e}");
                    p2p = false;
                }
            }
        }
    }
    struct Rk {
        _m: Module,
        ll: Function,
        ring: Function,
        ping: Function,
        local: Function,
        s: Stream,
        x: DeviceBuffer<f32>,
        y: DeviceBuffer<f32>,
        recv: DeviceBuffer<u32>,
        recvk: DeviceBuffer<u32>,
        fl: DeviceBuffer<u32>,
        tag: DeviceBuffer<u32>,
        xh: Vec<f32>,
    }
    let hs = HostBuffer::<u32>::alloc(nr * 2 * 2 * nmax)?;
    let hf = HostBuffer::<u32>::alloc(nr * 32)?;
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut rk = vec![];
    for r in 0..nr {
        cx(r).bind()?;
        let m = Module::load(K_Q4F_CUBIN)?;
        let xh = rng.f_vec(nmax, 1.0 + r as f32);
        rk.push(Rk { ll: m.function("q4t_ar_ll")?, ring: m.function("q4t_ar_ring3")?, ping: m.function("q4t_ping")?, local: m.function("q4t_ar_local")?, _m: m,
            s: Stream::new()?, x: DeviceBuffer::from_slice(&xh)?, y: DeviceBuffer::zeroed(nmax)?,
            recv: DeviceBuffer::zeroed(nr * 2 * 2 * nmax)?, recvk: DeviceBuffer::zeroed(nr * k * 2 * nmax)?, fl: DeviceBuffer::zeroed(nr * 32)?, tag: DeviceBuffer::zeroed(1)?, xh });
    }
    // the slot of writer r, parity p (double-buffered: a rank is at most one reduction ahead of another), in a reader
    // recv buffer or in the host buffer
    let slot = |r: usize, p: usize| (r * 2 + p) * 2 * nmax;
    let variants: Vec<String> = std::env::var("AR_VARIANTS").unwrap_or("local,p2p,host,ping-p2p,ping-host".into())
        .split(',').map(String::from).collect();
    let mut epoch = 0u32;
    println!("arbench3: {nr} ranks on cards {cards:?}{}, {k} reductions a graph, peer access {p2p}",
        if same { " (one card, streams: protocol check only)" } else { "" });
    for v in variants.iter().map(String::as_str) {
        if (v.contains("p2p") || ["pull", "ring", "in0", "out0"].contains(&v)) && !p2p {
            continue;
        }
        let ping = v.starts_with("ping");
        for &nw in &ns {
            let mut line = format!("  {v:9} n {nw:5}:");
            for &rows in &rows_l {
                if ping && rows != rows_l[0] {
                    continue;
                }
                let n = rows * nw;
                let g = (n as u32).div_ceil(512);
                let mut graphs: Vec<Graph> = vec![];
                for r in 0..nr {
                    cx(r).bind()?;
                    let c = &rk[r];
                    let peers: Vec<usize> = (0..nr).filter(|&q| q != r).collect();
                    c.s.begin_capture()?;
                    for j in 0..k {
                        let par = j % 2;
                        let kofs = j as u32 + 1;
                        unsafe {
                            match v {
                                "local" => c.s.launch(&c.local, g, 256, 0, (c.y.ptr(), c.x.ptr(), n as u32))?,
                                "ring" => {
                                    ensure!(nr == 3, "ring: three ranks");
                                    let nx = (r + 1) % 3;
                                    // slot(writer, parity) reused as slot A = (0, par), slot B = (1, par)
                                    c.s.launch(&c.ring, g, 256, 0, (c.y.ptr(), c.x.ptr(), n as u32, rk[nx].recv.ptr().add::<u32>(slot(0, par)),
                                        rk[nx].recv.ptr().add::<u32>(slot(1, par)), c.recv.ptr().add::<u32>(slot(0, par)),
                                        c.recv.ptr().add::<u32>(slot(1, par)), r as u32, c.tag.ptr(), kofs))?
                                }
                                "pull" | "in0" | "out0" => {
                                    let nul = DevPtr::NULL;
                                    // one-way patterns: a writer never waits, so it may run many reductions ahead: a slot
                                    // a reduction (recvk) instead of the two parities
                                    let sk = |b: &DeviceBuffer<u32>, w: usize| b.ptr().add::<u32>((w * k + j) * 2 * nmax);
                                    let (w0, w1, rd): (DevPtr, DevPtr, [DevPtr; 3]) = match v {
                                        "pull" => (c.recv.ptr().add::<u32>(slot(r, par)), nul,
                                            core::array::from_fn(|q| if q < nr && q != r { rk[q].recv.ptr().add::<u32>(slot(q, par)) } else { nul })),
                                        "in0" if r == 0 => (nul, nul, core::array::from_fn(|q| if q < nr && q != 0 { sk(&c.recvk, q) } else { nul })),
                                        "in0" => (sk(&rk[0].recvk, r), nul, [nul; 3]),
                                        _ if r == 0 => (sk(&rk[1].recvk, 0), if nr > 2 { sk(&rk[2].recvk, 0) } else { nul }, [nul; 3]),
                                        _ => (nul, nul, [sk(&c.recvk, 0), nul, nul]),
                                    };
                                    c.s.launch(&c.ll, g, 256, 0, (c.y.ptr(), c.x.ptr(), n as u32, w0, w1, rd[0], rd[1], rd[2], r as u32,
                                        nr as u32, c.tag.ptr(), kofs))?
                                }
                                "p2p" | "host" => {
                                    let (w0, w1, rd): (DevPtr, DevPtr, Vec<DevPtr>) = if v == "p2p" {
                                        let w = |i: usize| peers.get(i).map_or(DevPtr::NULL, |&q| rk[q].recv.ptr().add::<u32>(slot(r, par)));
                                        (w(0), w(1), (0..3).map(|q| if q < nr && q != r { c.recv.ptr().add::<u32>(slot(q, par)) } else { DevPtr::NULL }).collect())
                                    } else {
                                        let hp = |q: usize| hs.dev().add::<u32>(slot(q, par));
                                        (hp(r), DevPtr::NULL, (0..3).map(|q| if q < nr && q != r { hp(q) } else { DevPtr::NULL }).collect())
                                    };
                                    c.s.launch(&c.ll, g, 256, 0, (c.y.ptr(), c.x.ptr(), n as u32, w0, w1, rd[0], rd[1], rd[2], r as u32,
                                        nr as u32, c.tag.ptr(), kofs))?
                                }
                                _ => {
                                    let (w0, w1, f) = if v == "ping-p2p" {
                                        let w = |i: usize| peers.get(i).map_or(DevPtr::NULL, |&q| rk[q].fl.ptr().add::<u32>(32 * r));
                                        (w(0), w(1), c.fl.ptr())
                                    } else {
                                        (hf.dev().add::<u32>(32 * r), DevPtr::NULL, hf.dev())
                                    };
                                    c.s.launch(&c.ping, 1, 32, 0, (w0, w1, f, r as u32, nr as u32, c.tag.ptr(), kofs))?
                                }
                            }
                        }
                    }
                    graphs.push(c.s.end_capture()?);
                }
                let mut times = vec![];
                for it in 0..23 {
                    epoch += 1;
                    let t0 = epoch.wrapping_mul(4096);
                    for r in 0..nr {
                        cx(r).bind()?;
                        fe_cuda::memcpy_htod(rk[r].tag.ptr(), &[t0])?;
                    }
                    let t = std::time::Instant::now();
                    for r in 0..nr {
                        cx(r).bind()?;
                        graphs[r].launch(&rk[r].s)?;
                    }
                    for r in 0..nr {
                        cx(r).bind()?;
                        ensure!(rk[r].s.sync_within(20.0)?, "arbench3 {v}: rank {r} did not finish in 20 s (deadlock?)");
                    }
                    if it >= 3 {
                        times.push(t.elapsed().as_secs_f64());
                    }
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let us = |t: f64| t * 1e6 / k as f64;
                let mut ok = true;
                if v == "p2p" || v == "host" || v == "pull" || v == "ring" {
                    let want: Vec<f32> = (0..n).map(|i| {
                        let s = rk[0].xh[i] + rk[1].xh[i];
                        if nr > 2 { s + rk[2].xh[i] } else { s }
                    }).collect();
                    for r in 0..nr {
                        cx(r).bind()?;
                        let y = rk[r].y.to_vec()?;
                        ok &= (0..n).all(|i| y[i].to_bits() == want[i].to_bits());
                    }
                }
                line += &format!("  r{rows} {:.1}us [{:.1}-{:.1}]{}", us(times[times.len() / 2]), us(times[0]), us(times[times.len() - 1]),
                    if ok { "" } else { " WRONG" });
            }
            println!("{line}");
            if ping {
                break;
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let what = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if what == "arbench3" {
        return arbench3();
    }
    let _ctx = Context::new(0)?;
    let mut q = Q4f::load()?;
    // the checks against the f32 references run the f32 hc path; mode hcbf checks the bf16 one
    q.hc_bf16.set(false);
    q.sact_dec.set(false);
    let s = Stream::new()?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut rep = Report { fails: 0 };
    if what == "gemm" {
        bench_gemm_smem(&q, &s, &mut rng, &mut rep)?;
    } else if what == "pmoe" {
        bench_pmoe(&q, &s, &mut rng, &mut rep)?;
    } else if what == "qsadec" {
        bench_qsa_decode(&q, &s, &mut rng, &mut rep)?;
    } else if what == "gdnseg" {
        check_gdnseg(&q, &s, &mut rng, &mut rep)?;
    } else if what == "moeg" {
        check_moeg(&q, &s, &mut rng, &mut rep)?;
    } else if what == "gskip" {
        check_gskip(&q, &s, &mut rng, &mut rep)?;
    } else if what == "argmax" {
        check_argmax(&q, &s, &mut rng, &mut rep)?;
    } else if what == "lmscreen" {
        check_lmscreen(&q, &s, &mut rng, &mut rep)?;
    } else if what == "head" {
        check_head(&q, &s, &mut rng, &mut rep)?;
    } else if what == "f8shapes" {
        check_f8shapes(&q, &s, &mut rng, &mut rep)?;
    } else if what == "moek" {
        bench_moek(&q, &s, &mut rng, &mut rep)?;
    } else if what == "moetail" {
        check_moetail(&q, &s, &mut rng, &mut rep)?;
    } else if what == "hc16" {
        // for ncu: the hc chain at HC16_ROWS rows (default 16), old path then front, 3 times each
        let m: usize = std::env::var("HC16_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let ws = Ws::new()?;
        let dn = DeviceBuffer::from_slice(&rng.f_vec(HCD, 1.0))?;
        let dd = DeviceBuffer::from_slice(&rng.bf_vec(LOWRANK * HCD, 0.02))?;
        let du = DeviceBuffer::from_slice(&rng.bf_vec(HCD * LOWRANK, 0.1))?;
        let di = DeviceBuffer::from_slice(&rng.bf_vec(HC * HCD, 0.02))?;
        let rh = up_h(&rng.f_vec(MAXROWS * HCD, 3.0))?;
        let mixed = DeviceBuffer::<f32>::zeroed(MAXROWS * D)?;
        let dinj = DeviceBuffer::<f32>::zeroed(MAXROWS * HC)?;
        let hc = HcW { norm: dn.ptr(), down: dd.ptr(), up: du.ptr(), inject: di.ptr() };
        q.hc_bf16.set(true);
        q.res_bf16.set(true);
        for on in [false, false, false, true, true, true] {
            q.hc_front_on.set(on);
            unsafe { q.hc_mix_inj(&s, &ws, &hc, rh.ptr(), mixed.ptr(), D, m, 1e-6, dinj.ptr(), HC)? };
        }
        s.sync()?;
        println!("hc16 rows {m} done");
    } else if what == "pdl" {
        check_pdl(&mut q, &s, &mut rng, &mut rep)?;
    } else if what == "f4head" {
        check_f4head(&q, &s, &mut rng, &mut rep)?;
    } else if what == "shapes" {
        check_shapes(&q, &s, &mut rng, &mut rep)?;
    } else if what == "lgroute" {
        check_lgroute(&q, &s, &mut rng, &mut rep)?;
    } else if what == "gdnfused" {
        check_gdnfused(&q, &s, &mut rng, &mut rep)?;
    } else if what == "waves" {
        check_waves(&q, &s, &mut rng)?;
    } else if what == "hcfront" {
        check_hcfront(&q, &s, &mut rng, &mut rep)?;
    } else if what == "routeny" {
        check_routeny(&q, &s, &mut rng, &mut rep)?;
    } else if what == "gdnbf" {
        check_gdnbf(&q, &s, &mut rng, &mut rep)?;
    } else if what == "attnbf" {
        check_attnbf(&q, &s, &mut rng, &mut rep)?;
    } else if what == "sel1" {
        check_sel1(&q, &s, &mut rng, &mut rep)?;
    } else if what == "sact" {
        check_sact(&q, &s, &mut rng, &mut rep)?;
    } else if what == "resbf" {
        check_resbf(&q, &s, &mut rng, &mut rep)?;
    } else if what == "hcbf" {
        check_hcbf(&q, &s, &mut rng, &mut rep)?;
    } else if what == "hcup" {
        check_hcup(&q, &s, &mut rng, &mut rep)?;
    } else if what == "gdnrec" {
        check_gdn_rec(&q, &s, &mut rng, &mut rep)?;
    } else if what == "ple" {
        check_ple(&q, &s, &mut rng, &mut rep)?;
    } else if what == "moebench" {
        bench_moe(&q, &s, &mut rng)?;
    } else if what == "gdn" {
        check_gdn(&q, &s, &mut rng, &mut rep)?;
    } else if what == "qsa" {
        check_qsa(&q, &s, &mut rng, &mut rep)?;
        bench_qsa(&q, &s, &mut rng)?;
    } else if what != "bench" {
        let tc = q.tc_min_n;
        q.tc_min_n = usize::MAX;
        println!("-- FMA path (exact) --");
        check_gemv(&q, &s, &mut rng, &mut rep)?;
        q.tc_min_n = 0;
        println!("-- tensor-core path --");
        check_gemv(&q, &s, &mut rng, &mut rep)?;
        q.tc_min_n = tc;
        println!("-- default path choice (tensor core for n >= {tc}) --");
        check_gemm(&q, &s, &mut rng, &mut rep)?;
        check_hc(&q, &s, &mut rng, &mut rep)?;
        check_moe(&q, &s, &mut rng, &mut rep)?;
        check_prompt(&q, &s, &mut rng, &mut rep)?;
        check_qsa(&q, &s, &mut rng, &mut rep)?;
        check_gdn(&q, &s, &mut rng, &mut rep)?;
        check_ple(&q, &s, &mut rng, &mut rep)?;
        check_gdn_rec(&q, &s, &mut rng, &mut rep)?;
    }
    if what == "bench" || what == "all" {
        bench(&q, &s, &mut rng)?;
    }
    if refs::rcp_misses() > 0 {
        println!("  NOTE: {} reference rcp values had no device value (1 / x used)", refs::rcp_misses());
    }
    ensure!(rep.fails == 0, "Q4F-CHECK FAIL ({} checks)", rep.fails);
    println!("Q4F-CHECK PASS");
    Ok(())
}

fn check_hcup(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("hc up GEMM + mix (q4f_hc_upmix) vs fe-q4 q4_gemm_bf16f + q4_hc_mix_r");
    let Ok(path) = std::env::var("Q4F_Q4S_PTX") else {
        println!("  skipped: Q4F_Q4S_PTX not set");
        return Ok(());
    };
    let mut img = std::fs::read(&path)?;
    img.push(0);
    let m = fe_cuda::Module::load(&img)?;
    let (fgemm, fmix) = (m.function("q4_gemm_bf16f")?, m.function("q4_hc_mix_r")?);
    let (d, k) = (2048usize, 256usize);
    let kd = 4 * d;
    let wdn = DeviceBuffer::from_slice(&rng.bf_vec(256 * kd, 0.02))?;
    let wij = DeviceBuffer::from_slice(&rng.bf_vec(4 * kd, 0.02))?;
    for rows in [100usize, 2048] {
        let xb = DeviceBuffer::from_slice(&rng.bf_vec(rows * kd, 1.0))?;
        let (lo_a, lo_b) = (DeviceBuffer::<f32>::zeroed(rows * 256)?, DeviceBuffer::<f32>::zeroed(rows * 256)?);
        let (ij_a, ij_b) = (DeviceBuffer::<f32>::zeroed(rows * 4)?, DeviceBuffer::<f32>::zeroed(rows * 4)?);
        let theirs = |_| unsafe {
            s.launch(&fgemm, (rows.div_ceil(128) as u32, 2u32), 256, 48 * 1024, (lo_a.ptr(), xb.ptr(), wdn.ptr(),
                rows as u32, 256u32, kd as u32, kd as u32, 256u32, 0.25f32, 0u32))?;
            s.launch(&fgemm, (rows.div_ceil(128) as u32, 1u32), 256, 48 * 1024, (ij_a.ptr(), xb.ptr(), wij.ptr(),
                rows as u32, 4u32, kd as u32, kd as u32, 4u32, 0.25f32, 0u32))?;
            Ok(())
        };
        let mine = |_| unsafe { q.hc_down(s, lo_b.ptr(), 256, ij_b.ptr(), 4, 4, xb.ptr(), wdn.ptr(), wij.ptr(), rows, kd, 0.25, 0, DevPtr::NULL, 0) };
        theirs(0)?;
        mine(0)?;
        s.sync()?;
        rep.exact(&format!("hc_down rows {rows}: lo vs q4_gemm_bf16f"), &lo_b.to_vec()?, &lo_a.to_vec()?);
        rep.exact(&format!("hc_down rows {rows}: inject vs q4_gemm_bf16f"), &ij_b.to_vec()?, &ij_a.to_vec()?);
        let it = 20;
        let ta = timed(s, it, theirs)? * 1000.0 / it as f64;
        let tb = timed(s, it, mine)? * 1000.0 / it as f64;
        println!("  rows {rows}: fe-q4 down + inject {ta:.0} us, q4f_hc_down {tb:.0} us");
    }
    let wup = DeviceBuffer::from_slice(&rng.bf_vec(4 * d * k, 0.06))?;
    let wn = up_f(&rng.f_vec(4 * d, 1.0))?;
    for rows in [100usize, 2048] {
        let lo = DeviceBuffer::from_slice(&rng.bf_vec(rows * k, 1.0))?;
        let res = up_f(&rng.f_vec(rows * 4 * d, 1.0))?;
        let inv = up_f(&rng.f_vec(rows * 4, 1.0).iter().map(|v| 0.5 + v.abs()).collect::<Vec<_>>())?;
        let gate = DeviceBuffer::<f32>::zeroed(rows * 4 * d)?;
        let want = DeviceBuffer::<f32>::zeroed(rows * d)?;
        let got = DeviceBuffer::<f32>::zeroed(rows * d)?;
        for bfr in [0u32, 1] {
            unsafe {
                s.launch(&fgemm, (rows.div_ceil(128) as u32, (4 * d / 128) as u32), 256, 48 * 1024, (gate.ptr(), lo.ptr(), wup.ptr(),
                    rows as u32, (4 * d) as u32, k as u32, k as u32, (4 * d) as u32, 1.0f32, 0u32))?;
                s.launch(&fmix, (rows * d).div_ceil(256) as u32, 256, 0, (want.ptr(), res.ptr(), inv.ptr(), wn.ptr(), gate.ptr(),
                    d as u32, 4u32, (rows * d) as u32, bfr))?;
                q.hc_upmix(s, got.ptr(), d, lo.ptr(), wup.ptr(), rows, k, d, res.ptr(), inv.ptr(), wn.ptr(), if bfr != 0 { 31 } else { 0 })?;
            }
            s.sync()?;
            rep.exact(&format!("hc_upmix rows {rows} flags {}: vs q4_gemm_bf16f + q4_hc_mix_r bf {bfr}", if bfr != 0 { 31 } else { 0 }),
                &got.to_vec()?, &want.to_vec()?);
        }
        let theirs = |_| unsafe {
            s.launch(&fgemm, (rows.div_ceil(128) as u32, (4 * d / 128) as u32), 256, 48 * 1024, (gate.ptr(), lo.ptr(), wup.ptr(),
                rows as u32, (4 * d) as u32, k as u32, k as u32, (4 * d) as u32, 1.0f32, 0u32))?;
            s.launch(&fmix, (rows * d).div_ceil(256) as u32, 256, 0, (want.ptr(), res.ptr(), inv.ptr(), wn.ptr(), gate.ptr(),
                d as u32, 4u32, (rows * d) as u32, 1u32))?;
            Ok(())
        };
        let mine = |_| unsafe { q.hc_upmix(s, got.ptr(), d, lo.ptr(), wup.ptr(), rows, k, d, res.ptr(), inv.ptr(), wn.ptr(), 31) };
        let it = 20;
        let ta = timed(s, it, theirs)? * 1000.0 / it as f64;
        let tb = timed(s, it, mine)? * 1000.0 / it as f64;
        println!("  rows {rows}: fe-q4 gemm + mix {ta:.0} us, q4f_hc_upmix {tb:.0} us (bf16 points on)");
    }
    Ok(())
}

/// rms of (a - b) / rms of b.
fn rel_rms(a: &[f32], b: &[f32]) -> f64 {
    let (mut dd, mut bb) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        dd += ((*x - *y) as f64).powi(2);
        bb += (*y as f64).powi(2);
    }
    (dd / bb.max(1e-30)).sqrt()
}

fn all_bf16(v: &[f32]) -> bool {
    v.iter().all(|x| x.to_bits() & 0xffff == 0)
}

/// Q4F_HC_BF16: the hc path at the reference's bf16 points. Exact where the chain has no exp (norm, inject), else
/// bf16-valued outputs, within 1e-2 rms of the f32 path, and row-independent bits.
fn up_h(v: &[f32]) -> Result<DeviceBuffer<u16>> {
    Ok(DeviceBuffer::from_slice(&v.iter().map(|&x| refs::to_bf(x)).collect::<Vec<u16>>())?)
}

fn down_h(b: &DeviceBuffer<u16>) -> Result<Vec<f32>> {
    Ok(b.to_vec()?.iter().map(|&h| refs::bf(h)).collect())
}

/// Streams stored as bf16 (res_bf16) against the f32-stored streams at the reference points (hc_bf16): every
/// kernel that reads or writes the streams must give the same bits.
/// q4f_gemm_tcs with bf16-valued x: the lo / mid skip (gemm_skip) against the full 3-part products, bitwise, and speed.
fn check_gskip(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("q4f_gemm_tcs lo / mid skip on bf16-valued x (router | shared gate-up shape, shared down shape)");
    q.gemm_smem.set(true);
    for (n, k) in [(E + 1 + 2 * F, D), (D, F)] {
        let w = DeviceBuffer::from_slice(&rng.bf_vec(n * k, 0.03))?;
        for rows in [2048usize, 100] {
            let xb: Vec<f32> = rng.f_vec(rows * k, 1.5).iter().map(|&v| refs::rb(v)).collect();
            let mut xm = xb.clone();
            xm[(rows / 2) * k + 7] += 1e-3; // one row not bf16-valued: its tile takes the full products
            for (name, xv) in [("bf16 x", &xb), ("one f32 row", &xm)] {
                let x = up_f(xv)?;
                let mut outs = vec![];
                for skip in [false, true] {
                    q.gemm_skip.set(skip);
                    let y = DeviceBuffer::<f32>::zeroed(rows * n)?;
                    unsafe { q.gemm(s, y.ptr(), n, x.ptr(), k, rows, k, &[(w.ptr(), n)], 1.0, Epi::Set)? };
                    s.sync()?;
                    outs.push(y.to_vec()?);
                }
                rep.exact(&format!("gemm skip n {n} k {k} rows {rows} ({name})"), &outs[1], &outs[0]);
            }
            let x = up_f(&xb)?;
            let y = DeviceBuffer::<f32>::zeroed(rows * n)?;
            let mut line = format!("  n {n} k {k} rows {rows}:");
            for skip in [false, true, true, false] {
                q.gemm_skip.set(skip);
                let it = 10;
                let us = timed(s, it, |_| unsafe { q.gemm(s, y.ptr(), n, x.ptr(), k, rows, k, &[(w.ptr(), n)], 1.0, Epi::Set) })? * 1000.0 / it as f64;
                line += &format!(" skip {} {us:.0} us;", skip as u8);
            }
            println!("{line}");
        }
    }
    q.gemm_skip.set(true);
    Ok(())
}

/// The decode MoE with the route split over Q4F_ROUTE_NY blocks vs one block: ids, wts, order, sact, xq, xs, res bitwise.
fn check_routeny(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("q4f_moe_route over gridDim.y 8 / 2 vs 1, through q.moe (both sact settings)");
    let mut ws = Ws::new()?;
    let ly = make_layer(q, s, rng)?;
    let _ = (&ly.dev, &ly.devf, &ly.devh);
    let x: Vec<f32> = rng.f_vec(MAXROWS * D, 1.0).iter().map(|&v| refs::rb(v)).collect();
    let res0: Vec<f32> = rng.f_vec(MAXROWS * HCD, 3.0);
    let lo: Vec<f32> = rng.f_vec(ws.lo.len(), 0.5);
    let dx = up_f(&x)?;
    for sd in [true, false] {
        q.sact_dec.set(sd);
        for m in [MAXROWS, 16, 5, 1] {
            let mut outs = vec![];
            for ny in [1u32, 8, 2] {
                q.route_ny.set(ny);
                let rf = up_f(&res0)?;
                ws.lo.copy_from(&lo)?;
                unsafe { q.moe(s, &ws, &ly.w, dx.ptr(), D, rf.ptr(), m, None, None)? };
                s.sync()?;
                outs.push((ws.ids.to_vec()?[..m * TOPK].to_vec(), ws.wts.to_vec()?[..m * TOPK].to_vec(), ws.order.to_vec()?[..m * TOPK].to_vec(),
                    ws.sact.to_vec()?[..m * F].to_vec(), ws.xq.to_vec()?[..m * TOPK * 128 * 8].to_vec(), ws.xs.to_vec()?[..m * TOPK * 128].to_vec(),
                    rf.to_vec()?[..m * HCD].to_vec()));
            }
            for (k, ny) in [(1usize, 8), (2, 2)] {
                let (a, b) = (&outs[0], &outs[k]);
                let ok = a.0 == b.0 && a.2 == b.2 && a.4 == b.4;
                if !ok { rep.fails += 1; println!("  FAIL ids/order/xq ny {ny} rows {m}"); } else { println!("  ids/order/xq ny {ny} rows {m}: equal"); }
                rep.exact(&format!("route ny {ny} rows {m} sact_dec {} wts", sd as u8), &b.1, &a.1);
                rep.exact(&format!("route ny {ny} rows {m} sact_dec {} sact", sd as u8), &b.3, &a.3);
                rep.exact(&format!("route ny {ny} rows {m} sact_dec {} xs", sd as u8), &b.5, &a.5);
                rep.exact(&format!("route ny {ny} rows {m} sact_dec {} res after combine", sd as u8), &b.6, &a.6);
            }
        }
    }
    for m in [16usize, 4, 1] {
        let rf = up_f(&res0)?;
        let mut line = format!("  moe block rows {m}:");
        for ny in [1u32, 8, 8, 1] {
            q.route_ny.set(ny);
            let it = 20;
            let us = timed(s, it, |_| unsafe { q.moe(s, &ws, &ly.w, dx.ptr(), D, rf.ptr(), m, None, None) })? * 1000.0 / it as f64;
            line += &format!(" ny {ny} {us:.0} us;");
        }
        println!("{line}");
    }
    q.route_ny.set(8);
    Ok(())
}

/// Shared-expert act of q4f_moe_route with fl = 1 vs fe-q4's q4_swiglu_ld bf = 1 (Q4F_Q4S_PTX), bitwise.
fn check_sact(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("q4f_moe_route shared act at the reference points vs q4_swiglu_ld bf 1");
    let rows = 48usize;
    let lg: Vec<f32> = rng.f_vec(rows * LG_LD, 3.0);
    let dlg = up_f(&lg)?;
    let ws = Ws::new()?;
    let ids = DeviceBuffer::<i32>::zeroed(rows * TOPK)?;
    let wts = DeviceBuffer::<f32>::zeroed(rows * TOPK)?;
    let ord = DeviceBuffer::<u32>::zeroed(rows * TOPK)?;
    let sact = DeviceBuffer::<f32>::zeroed(rows * F)?;
    let _ = &ws;
    unsafe {
        s.launch(&q.route, rows.div_ceil(16) as u32, 512, 0, (ids.ptr(), wts.ptr(), ord.ptr(), sact.ptr(), dlg.ptr(), LG_LD as u32,
            rows as u32, DevPtr::NULL, 0u32, DevPtr::NULL, DevPtr::NULL, DevPtr::NULL, 1u32, DevPtr::NULL))?;
    }
    s.sync()?;
    let got = sact.to_vec()?;
    let path = std::env::var("Q4F_Q4S_PTX")?;
    let mut img = std::fs::read(&path)?;
    img.push(0);
    let m = fe_cuda::Module::load(&img)?;
    let f = m.function("q4_swiglu_ld")?;
    let x: Vec<f32> = (0..rows).flat_map(|r| lg[r * LG_LD + 257..r * LG_LD + 257 + 2 * F].to_vec()).collect();
    let dx = up_f(&x)?;
    let out = DeviceBuffer::<f32>::zeroed(rows * F)?;
    unsafe { s.launch(&f, ((F / 256) as u32, rows as u32), 256, 0, (out.ptr(), dx.ptr(), F as u32, 1u32))? };
    s.sync()?;
    rep.exact("route sact fl 1 vs q4_swiglu_ld bf 1", &got, &out.to_vec()?);
    Ok(())
}

fn check_resbf(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("bf16 stream storage (res_bf16) vs f32 storage, hc_bf16 on: hc_mix, hc combine (gemv / gemm), MoE, prompt hc_mix + MoE, hc_upmix");
    q.hc_bf16.set(true);
    let norm: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.3 * rng.unif()).collect();
    let down = rng.bf_vec(LOWRANK * HCD, 0.02);
    let up = rng.bf_vec(HCD * LOWRANK, 0.1);
    let inj = rng.bf_vec(HC * HCD, 0.02);
    let dn = up_f(&norm)?;
    let (dd, du, di) = (DeviceBuffer::from_slice(&down)?, DeviceBuffer::from_slice(&up)?, DeviceBuffer::from_slice(&inj)?);
    let hc = HcW { norm: dn.ptr(), down: dd.ptr(), up: du.ptr(), inject: di.ptr() };
    let res: Vec<f32> = rng.f_vec(MAXROWS * HCD, 3.0).iter().map(|&v| refs::rb(v)).collect();
    let ws = Ws::new()?;
    let ly = make_layer(q, s, rng)?;
    let _ = (&ly.dev, &ly.devf, &ly.devh);
    // decode hc_mix + MoE combine
    for m in [MAXROWS, 3] {
        let mut outs = vec![];
        for rb in [false, true] {
            q.res_bf16.set(rb);
            let mixed = DeviceBuffer::<f32>::zeroed(MAXROWS * D)?;
            let rf = up_f(&res)?;
            let rh = up_h(&res)?;
            let rp = if rb { rh.ptr() } else { rf.ptr() };
            unsafe { q.hc_mix(s, &ws, &hc, rp, mixed.ptr(), D, m, 1e-6)? };
            s.sync()?;
            let (xn, lo, mx) = (ws.xn.to_vec()?, ws.lo.to_vec()?, mixed.to_vec()?);
            unsafe { q.moe(s, &ws, &ly.w, mixed.ptr(), D, rp, m, None, None)? };
            s.sync()?;
            let r = if rb { down_h(&rh)? } else { rf.to_vec()? };
            outs.push((xn, lo, mx, r));
        }
        let (a, b) = (&outs[0], &outs[1]);
        rep.exact(&format!("res_bf16 hc_mix xn rows {m}"), &b.0[..m * HCD], &a.0[..m * HCD]);
        let lo = |v: &Vec<f32>| (0..m).flat_map(|r| v[r * LO_LD..r * LO_LD + LOWRANK + HC].to_vec()).collect::<Vec<f32>>();
        rep.exact(&format!("res_bf16 hc_mix lowrank + inject rows {m}"), &lo(&b.1), &lo(&a.1));
        rep.exact(&format!("res_bf16 hc_mix mixed rows {m}"), &b.2[..m * D], &a.2[..m * D]);
        rep.exact(&format!("res_bf16 MoE combine streams rows {m}"), &b.3[..m * HCD], &a.3[..m * HCD]);
        println!("  decode hc_mix + MoE rows {m}: compared");
    }
    // hc combine epilogue, GEMV (+ tensor-core GEMV for wide n) and GEMM paths
    let k = 512usize;
    let wo = rng.bf_vec(D * k, 0.05);
    let dwo = DeviceBuffer::from_slice(&wo)?;
    let xa = up_f(&rng.f_vec(MAXROWS * k, 1.0))?;
    let inj_p = ws.lo.ptr().add::<f32>(LOWRANK);
    for path in ["gemv", "gemm"] {
        for m in [MAXROWS, 3] {
            let mut outs = vec![];
            for rb in [false, true] {
                q.res_bf16.set(rb);
                let rf = up_f(&res)?;
                let rh = up_h(&res)?;
                let rp = if rb { rh.ptr() } else { rf.ptr() };
                let epi = Epi::HcCombine { inj: inj_p, ldi: LO_LD };
                unsafe {
                    if path == "gemv" {
                        q.gemv(s, rp, HCD, xa.ptr(), k, m, k, &[(dwo.ptr(), D)], 1, 1.0, epi)?;
                    } else {
                        q.gemm(s, rp, HCD, xa.ptr(), k, m, k, &[(dwo.ptr(), D)], 1.0, epi)?;
                    }
                }
                s.sync()?;
                outs.push(if rb { down_h(&rh)? } else { rf.to_vec()? });
            }
            rep.exact(&format!("res_bf16 hc combine ({path}) rows {m}"), &outs[1], &outs[0]);
        }
        println!("  hc combine ({path}): compared");
    }
    // prompt rows: hc_mix_prompt + moe_prompt
    let rows = 100usize;
    let wp = WsP::new(rows)?;
    let pres: Vec<f32> = rng.f_vec(rows * HCD, 3.0).iter().map(|&v| refs::rb(v)).collect();
    let mut outs = vec![];
    for rb in [false, true] {
        q.res_bf16.set(rb);
        let rf = up_f(&pres)?;
        let rh = up_h(&pres)?;
        let rp = if rb { rh.ptr() } else { rf.ptr() };
        let mixed = DeviceBuffer::<f32>::zeroed(rows * D)?;
        unsafe {
            q.hc_mix_prompt(s, &wp, &hc, rp, mixed.ptr(), D, rows, 1e-6)?;
            q.moe_prompt(s, &wp, &ly.w, mixed.ptr(), D, rp, rows, None, None)?;
        }
        s.sync()?;
        outs.push((mixed.to_vec()?, if rb { down_h(&rh)? } else { rf.to_vec()? }));
    }
    rep.exact("res_bf16 prompt hc_mix mixed", &outs[1].0, &outs[0].0);
    rep.exact("res_bf16 prompt MoE combine streams", &outs[1].1, &outs[0].1);
    println!("  prompt hc_mix + MoE rows {rows}: compared");
    // hc_upmix (prompt fused up + mix), flags 31
    let (d, kk) = (D, LOWRANK);
    let wup = DeviceBuffer::from_slice(&rng.bf_vec(4 * d * kk, 0.06))?;
    let wn = up_f(&rng.f_vec(4 * d, 1.0))?;
    let lo = DeviceBuffer::from_slice(&rng.bf_vec(rows * kk, 1.0))?;
    let inv = up_f(&rng.f_vec(rows * 4, 1.0).iter().map(|v| 0.5 + v.abs()).collect::<Vec<_>>())?;
    let mut outs = vec![];
    for rb in [false, true] {
        q.res_bf16.set(rb);
        let rf = up_f(&pres)?;
        let rh = up_h(&pres)?;
        let rp = if rb { rh.ptr() } else { rf.ptr() };
        let got = DeviceBuffer::<f32>::zeroed(rows * d)?;
        unsafe { q.hc_upmix(s, got.ptr(), d, lo.ptr(), wup.ptr(), rows, kk, d, rp, inv.ptr(), wn.ptr(), 31)? };
        s.sync()?;
        outs.push(got.to_vec()?);
    }
    rep.exact("res_bf16 hc_upmix mixed", &outs[1], &outs[0]);
    println!("  hc_upmix rows {rows}: compared");
    q.res_bf16.set(false);
    q.hc_bf16.set(false);
    Ok(())
}

fn check_hcbf(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("hc bf16 rounding points (Q4F_HC_BF16=1): hc_mix, gemv / gemm hc combine, MoE output + combine");
    let norm: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.3 * rng.unif()).collect();
    let down = rng.bf_vec(LOWRANK * HCD, 0.02);
    let up = rng.bf_vec(HCD * LOWRANK, 0.1);
    let inj = rng.bf_vec(HC * HCD, 0.02);
    let dn = up_f(&norm)?;
    let (dd, du, di) = (DeviceBuffer::from_slice(&down)?, DeviceBuffer::from_slice(&up)?, DeviceBuffer::from_slice(&inj)?);
    let hc = HcW { norm: dn.ptr(), down: dd.ptr(), up: du.ptr(), inject: di.ptr() };
    let res: Vec<f32> = rng.f_vec(MAXROWS * HCD, 3.0).iter().map(|&v| refs::rb(v)).collect();
    let dres = up_f(&res)?;
    let ws = Ws::new()?;
    // f32 path for the comparison
    q.hc_bf16.set(false);
    let mixed0 = DeviceBuffer::<f32>::zeroed(MAXROWS * D)?;
    unsafe { q.hc_mix(s, &ws, &hc, dres.ptr(), mixed0.ptr(), D, MAXROWS, 1e-6)? };
    s.sync()?;
    let (lo0, mix0) = (ws.lo.to_vec()?, mixed0.to_vec()?);
    q.hc_bf16.set(true);
    let mut big = Vec::new();
    let mut big_lo = Vec::new();
    for &m in &ROWS {
        let mixed = DeviceBuffer::<f32>::zeroed(MAXROWS * D)?;
        unsafe { q.hc_mix(s, &ws, &hc, dres.ptr(), mixed.ptr(), D, m, 1e-6)? };
        s.sync()?;
        let (gx, glo, gmix) = (ws.xn.to_vec()?, ws.lo.to_vec()?, mixed.to_vec()?);
        if m == MAXROWS {
            let mut wx = vec![];
            let mut wi = vec![];
            let mut ai = vec![];
            let mut als = vec![];
            for r in 0..m {
                for g in 0..HC {
                    let v = refs::rmsnorm(&res[(r * HC + g) * D..(r * HC + g + 1) * D], &norm[g * D..(g + 1) * D], 1e-6);
                    wx.extend(v.iter().map(|&x| refs::rb(x)));
                }
                for j in 0..HC {
                    wi.push(refs::rb(0.25 * refs::gemv_dot(&gx[r * HCD..(r + 1) * HCD], &inj[j * HCD..(j + 1) * HCD], HCD, 8)));
                    ai.push(glo[r * LO_LD + LOWRANK + j]);
                }
                als.extend_from_slice(&glo[r * LO_LD..r * LO_LD + LOWRANK]);
            }
            rep.exact("hc_bf16 xn = r(x inv w)", &gx[..m * HCD], &wx);
            rep.exact("hc_bf16 inject = r(acc / 4)", &ai, &wi);
            let lo0s: Vec<f32> = (0..m).flat_map(|r| lo0[r * LO_LD..r * LO_LD + LOWRANK].to_vec()).collect();
            let ok = all_bf16(&als) && all_bf16(&gmix[..m * D]);
            rep.flag(ok, "hc_bf16: lowrank or mixed not bf16-valued");
            let (e1, e2) = (rel_rms(&als, &lo0s), rel_rms(&gmix[..m * D], &mix0[..m * D]));
            rep.flag(e1 < 1e-2 && e2 < 1e-2, &format!("hc_bf16: lowrank {e1:.2e} / mixed {e2:.2e} vs the f32 path"));
            println!("  hc_mix rows {m}: xn, inject exact; lowrank, mixed bf16-valued, rel rms vs f32 {e1:.2e} / {e2:.2e}");
            big = gmix;
            big_lo = glo;
        } else {
            let same = gmix[..m * D].iter().zip(&big).all(|(a, b)| a.to_bits() == b.to_bits())
                && (0..m).all(|r| glo[r * LO_LD..r * LO_LD + LOWRANK + HC].iter().zip(&big_lo[r * LO_LD..]).all(|(a, b)| a.to_bits() == b.to_bits()));
            rep.flag(same, &format!("ROW-DEPENDENCE: hc_bf16 mix rows {m}"));
        }
    }
    // hc combine epilogue (o_proj), GEMV and GEMM paths; inject logits from ws.lo (bf16 now)
    let k = 512usize;
    let wo = rng.bf_vec(D * k, 0.05);
    let dwo = DeviceBuffer::from_slice(&wo)?;
    let xa = up_f(&rng.f_vec(MAXROWS * k, 1.0))?;
    let inj_p = ws.lo.ptr().add::<f32>(LOWRANK);
    for path in ["gemv", "gemm"] {
        let mut outs = vec![];
        for on in [false, true] {
            q.hc_bf16.set(on);
            let r2 = up_f(&res)?;
            let epi = Epi::HcCombine { inj: inj_p, ldi: LO_LD };
            unsafe {
                if path == "gemv" {
                    q.gemv(s, r2.ptr(), HCD, xa.ptr(), k, MAXROWS, k, &[(dwo.ptr(), D)], 1, 1.0, epi)?;
                } else {
                    q.gemm(s, r2.ptr(), HCD, xa.ptr(), k, MAXROWS, k, &[(dwo.ptr(), D)], 1.0, epi)?;
                }
            }
            s.sync()?;
            outs.push(r2.to_vec()?);
        }
        let ok = all_bf16(&outs[1]);
        let e = rel_rms(&outs[1], &outs[0]);
        rep.flag(ok && e < 1e-2, &format!("hc_bf16 combine ({path}): bf16 {ok}, rel rms {e:.2e}"));
        // rows alone
        let r1 = up_f(&res)?;
        unsafe {
            let epi = Epi::HcCombine { inj: inj_p, ldi: LO_LD };
            if path == "gemv" {
                q.gemv(s, r1.ptr(), HCD, xa.ptr(), k, 3, k, &[(dwo.ptr(), D)], 1, 1.0, epi)?;
            } else {
                q.gemm(s, r1.ptr(), HCD, xa.ptr(), k, 3, k, &[(dwo.ptr(), D)], 1.0, epi)?;
            }
        }
        s.sync()?;
        let g1 = r1.to_vec()?;
        rep.flag(g1[..3 * HCD].iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits()),
            &format!("ROW-DEPENDENCE: hc_bf16 combine ({path}) 3 rows"));
        println!("  hc combine ({path}): bf16-valued {ok}, rel rms vs f32 {e:.2e}");
    }
    // MoE output + combine
    let ly = make_layer(q, s, rng)?;
    let _ = (&ly.dev, &ly.devf, &ly.devh);
    let dxm = up_f(&rng.f_vec(MAXROWS * D, 1.5))?;
    let ws2 = Ws::new()?;
    let lo_h = ws.lo.to_vec()?;
    let mut outs = vec![];
    for (on, m) in [(false, MAXROWS), (true, MAXROWS), (true, 3)] {
        q.hc_bf16.set(on);
        unsafe { s.memcpy_htod(ws2.lo.ptr(), &lo_h)? };
        let r2 = up_f(&res)?;
        unsafe { q.moe(s, &ws2, &ly.w, dxm.ptr(), D, r2.ptr(), m, None, None)? };
        s.sync()?;
        outs.push(r2.to_vec()?);
    }
    let ok = all_bf16(&outs[1]);
    let e = rel_rms(&outs[1], &outs[0]);
    rep.flag(ok && e < 1e-2, &format!("hc_bf16 MoE combine: bf16 {ok}, rel rms {e:.2e}"));
    rep.flag(outs[2][..3 * HCD].iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits()),
        "ROW-DEPENDENCE: hc_bf16 MoE 3 rows");
    println!("  MoE combine: bf16-valued {ok}, rel rms vs f32 {e:.2e}");
    q.hc_bf16.set(false);
    Ok(())
}

/// Decode MoE expert-major vs per item: bitwise equal outputs, and the step time of one MoE layer at 1..32 rows.
fn check_moeg(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("decode MoE expert-major (q4f_moe_gu_g / dn_g) vs per item (q4f_moe_gu / dn)");
    let layers: Vec<Layer> = (0..4).map(|_| make_layer(q, s, rng)).collect::<Result<_>>()?;
    let xm = up_f(&rng.f_vec(MAXROWS * D, 1.5))?;
    let res = rng.f_vec(MAXROWS * HCD, 3.0);
    let lo = rng.f_vec(MAXROWS * LO_LD, 2.0);
    let ws = Ws::new()?;
    for &m in &[1usize, 4, 8, 16, 32] {
        let mut outs = vec![];
        for g in [false, true] {
            q.moe_group.set(g);
            unsafe { s.memcpy_htod(ws.lo.ptr(), &lo)? };
            let r2 = up_f(&res)?;
            unsafe { q.moe(s, &ws, &layers[0].w, xm.ptr(), D, r2.ptr(), m, None, None)? };
            s.sync()?;
            outs.push((r2.to_vec()?, ws.y.to_vec()?));
        }
        let same = outs[0].0 == outs[1].0;
        rep.flag(same, &format!("moe_group rows {m}: streams differ from per-item"));
        let mut t = [0.0f64; 2];
        for (gi, g) in [false, true, true, false].iter().enumerate() {
            q.moe_group.set(*g);
            let r2 = up_f(&res)?;
            let it = 40;
            let us = timed(s, it, |i| unsafe { q.moe(s, &ws, &layers[i % 4].w, xm.ptr(), D, r2.ptr(), m, None, None) })? * 1000.0 / it as f64;
            t[*g as usize] += us / 2.0;
            let _ = gi;
        }
        println!("  rows {m:2}: bitwise equal {same}; MoE layer per item {:.0} us, expert-major {:.0} us (ABBA, 4 layers rotating)", t[0], t[1]);
    }
    q.moe_group.set(true);
    Ok(())
}

/// Decode GDN over 4 slots in one launch each (q4f_gdn_conv_seg / q4f_gdn_rec_seg) vs fe-q4's per-slot q4_gdn_conv /
/// q4_gdn_rec launches: bitwise outputs and states, and the time of one layer.
fn check_gdnseg(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("GDN decode segments (q4f_gdn_conv_seg + q4f_gdn_rec_seg) vs fe-q4 per-slot q4_gdn_conv + q4_gdn_rec");
    let Ok(path) = std::env::var("Q4F_Q4S_PTX") else {
        println!("  skipped: Q4F_Q4S_PTX not set");
        return Ok(());
    };
    let mut img = std::fs::read(&path)?;
    img.push(0);
    let m = fe_cuda::Module::load(&img)?;
    let (fconv, frec) = (m.function("q4_gdn_conv")?, m.function("q4_gdn_rec")?);
    let (nkh, nvh) = (16usize, 32usize);
    let cd = 2 * nkh * 128 + nvh * 128;
    let vd = nvh * 128;
    let ldp = cd + vd + 2 * nvh + 64; // conv in | z | a b | pad
    let slots = 4usize;
    let cn = 3 * cd;
    let sn = nvh * 128 * 128;
    let w = up_f(&rng.f_vec(cd * 4, 0.5))?;
    let dtb = up_f(&rng.f_vec(nvh, 0.5))?;
    let ssa = up_f(&rng.f_vec(nvh, 1.0).iter().map(|v| -0.5 - v.abs()).collect::<Vec<_>>())?;
    let cs0 = rng.f_vec(slots * cn, 1.0);
    let st0 = rng.f_vec(slots * sn, 0.05);
    // Q4F_Q4S_BF=1: fe-q4's q4_gdn_conv / q4_gdn_rec take the trailing bf (same bit layout as Q4f::gdn_bf16)
    let q4s_bf = std::env::var("Q4F_Q4S_BF").map(|v| v != "0").unwrap_or(false);
    let bfs: Vec<u32> = if q4s_bf { vec![0, 6, 1] } else { vec![0] };
    for &bf in &bfs {
    q.gdn_bf16.set(bf);
    for per in [1usize, 4, 8] {
        let segs: Vec<(usize, usize, usize, bool)> = (0..slots).map(|i| (i * per, per, (i * 3 + 1) % slots, i == 2)).collect();
        let rows = slots * per;
        let gpv = rng.f_vec(rows * ldp, 1.0);
        let gp = up_f(&if bf != 0 { gpv.iter().map(|&v| refs::rb(v)).collect::<Vec<_>>() } else { gpv })?;
        let mut outs = vec![];
        for mine in [false, true] {
            let (cst, sst) = (up_f(&cs0)?, up_f(&st0)?);
            let conv = DeviceBuffer::<f32>::zeroed(rows * cd)?;
            let o = DeviceBuffer::<f32>::zeroed(rows * vd)?;
            let ab = gp.ptr().add::<f32>(cd + vd);
            let run = |_| unsafe {
                if mine {
                    q.gdn_conv_segs(s, conv.ptr(), gp.ptr(), ldp, w.ptr(), cst.ptr(), cn, cd, &segs)?;
                    q.gdn_rec_segs(s, o.ptr(), conv.ptr(), ab, ldp, dtb.ptr(), ssa.ptr(), sst.ptr(), sn, nkh, nvh, 1e-6, &segs)?;
                } else {
                    for &(r0, n, slot, ro) in &segs {
                        if q4s_bf {
                            s.launch(&fconv, cd.div_ceil(256) as u32, 256, 0, (conv.ptr().add::<f32>(r0 * cd), gp.ptr().add::<f32>(r0 * ldp),
                                ldp as u32, w.ptr(), cst.ptr().add::<f32>(slot * cn), n as u32, cd as u32, ro as u32, bf & 3))?;
                            s.launch(&frec, nvh as u32, 512, 0, (o.ptr().add::<f32>(r0 * vd), conv.ptr().add::<f32>(r0 * cd),
                                ab.add::<f32>(r0 * ldp), ldp as u32, dtb.ptr(), ssa.ptr(), sst.ptr().add::<f32>(slot * sn), n as u32,
                                nkh as u32, nvh as u32, 1e-6f32, ro as u32, bf & 4))?;
                        } else {
                            s.launch(&fconv, cd.div_ceil(256) as u32, 256, 0, (conv.ptr().add::<f32>(r0 * cd), gp.ptr().add::<f32>(r0 * ldp),
                                ldp as u32, w.ptr(), cst.ptr().add::<f32>(slot * cn), n as u32, cd as u32, ro as u32))?;
                            s.launch(&frec, nvh as u32, 512, 0, (o.ptr().add::<f32>(r0 * vd), conv.ptr().add::<f32>(r0 * cd),
                                ab.add::<f32>(r0 * ldp), ldp as u32, dtb.ptr(), ssa.ptr(), sst.ptr().add::<f32>(slot * sn), n as u32,
                                nkh as u32, nvh as u32, 1e-6f32, ro as u32))?;
                        }
                    }
                }
                Ok(())
            };
            run(0)?;
            s.sync()?;
            outs.push((o.to_vec()?, conv.to_vec()?, cst.to_vec()?, sst.to_vec()?));
            // timing on fresh state copies is fine: the cost does not depend on the values
            let it = 20;
            let us = timed(s, it, run)? * 1000.0 / it as f64;
            println!("  {} slots x {per} rows: {} {us:.0} us per layer", slots, if mine { "seg (1 launch each)" } else { "per-slot launches" });
        }
        rep.exact(&format!("gdn seg bf {bf} {per} rows/slot: o"), &outs[1].0, &outs[0].0);
        rep.exact(&format!("gdn seg bf {bf} {per} rows/slot: conv out"), &outs[1].1, &outs[0].1);
        rep.exact(&format!("gdn seg bf {bf} {per} rows/slot: conv state"), &outs[1].2, &outs[0].2);
        rep.exact(&format!("gdn seg bf {bf} {per} rows/slot: ssm state"), &outs[1].3, &outs[0].3);
    }
    }
    q.gdn_bf16.set(0);
    Ok(())
}

/// q4f_hc_front + q4f_upmix16 (Q4F_HC_FRONT) vs q4f_rmsnorm + q4f_gemv ks 8 + q4f_upmix, bitwise: xn, lo, inject copy,
/// mixed, for f32 / bf16-point / bf16-storage streams, with and without inject, 1..32 rows, several block widths;
/// a repeat launch (the counters must be back at 0); then A B B A timings.
fn check_hcfront(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("hc front: q4f_hc_front + q4f_upmix16 vs q4f_rmsnorm + q4f_gemv + copy + q4f_upmix, bitwise");
    let norm: Vec<f32> = (0..HCD).map(|_| 1.0 + 0.3 * rng.unif()).collect();
    let down = rng.bf_vec(LOWRANK * HCD, 0.02);
    let up = rng.bf_vec(HCD * LOWRANK, 0.1);
    let inj = rng.bf_vec(HC * HCD, 0.02);
    let dn = up_f(&norm)?;
    let (dd, du, di) = (DeviceBuffer::from_slice(&down)?, DeviceBuffer::from_slice(&up)?, DeviceBuffer::from_slice(&inj)?);
    let res: Vec<f32> = rng.f_vec(MAXROWS * HCD, 3.0).iter().map(|&v| refs::rb(v)).collect();
    let rf = up_f(&res)?;
    let rh = up_h(&res)?;
    let mut ws = Ws::new()?;
    let mut dinj = DeviceBuffer::<f32>::zeroed(MAXROWS * HC)?;
    let mut mixed = DeviceBuffer::<f32>::zeroed(MAXROWS * D)?;
    let cb0 = q.hc_cb.get();
    for (hb, rbf) in [(false, false), (true, false), (true, true)] {
        q.hc_bf16.set(hb);
        q.res_bf16.set(rbf);
        let rp = if rbf { rh.ptr() } else { rf.ptr() };
        for with_inj in [true, false] {
            let hc = HcW { norm: dn.ptr(), down: dd.ptr(), up: du.ptr(), inject: if with_inj { di.ptr() } else { DevPtr(0) } };
            let nlo = LOWRANK + if with_inj { HC } else { 0 };
            for m in [1usize, 3, 4, 8, 16, 17, 32] {
                let mut outs = vec![];
                for (on, cb) in [(false, cb0), (true, cb0), (true, cb0), (true, 8), (true, 33), (true, 264), (true, 1000), (true, 1004),
                    (true, 2022), (true, 2008), (true, 2024), (true, 2116), (true, 2104)] {
                    // 20xx: Q4F_HC_DEEP with cb xx; 21xx: deep, cb default, rpb xx
                    q.hc_front_on.set(on);
                    q.hc_deep.set(cb >= 2000);
                    q.hc_cb.set(match cb { 1000 | 1004 | 2100.. => cb0, 2000.. => cb - 2000, _ => cb });
                    q.hc_rpb.set(match cb { 1000 => 4, 1004 => 16, 2100.. => cb - 2100, _ => 8 });
                    ws.xn.copy_from(&vec![f32::NAN; ws.xn.len()])?;
                    ws.lo.copy_from(&vec![f32::NAN; ws.lo.len()])?;
                    mixed.copy_from(&vec![f32::NAN; mixed.len()])?;
                    dinj.copy_from(&vec![f32::NAN; dinj.len()])?;
                    let done = unsafe { q.hc_mix_inj(s, &ws, &hc, rp, mixed.ptr(), D, m, 1e-6, if with_inj { dinj.ptr() } else { DevPtr(0) }, HC)? };
                    s.sync()?;
                    let lo = ws.lo.to_vec()?;
                    let mut ij = dinj.to_vec()?;
                    if with_inj && !done {
                        for r in 0..m {
                            for j in 0..HC {
                                ij[r * HC + j] = lo[r * LO_LD + LOWRANK + j];
                            }
                        }
                    }
                    let lo: Vec<f32> = (0..m).flat_map(|r| lo[r * LO_LD..r * LO_LD + nlo].to_vec()).collect();
                    outs.push((ws.xn.to_vec()?[..m * HCD].to_vec(), lo, mixed.to_vec()?[..m * D].to_vec(),
                        if with_inj { ij[..m * HC].to_vec() } else { vec![] }));
                }
                let tag = format!("hc_bf16 {} res_bf16 {} inject {} rows {m}", hb as u8, rbf as u8, with_inj as u8);
                q.hc_deep.set(false);
                for (k, what) in [(1usize, "cb default"), (2, "repeat"), (3, "cb 8"), (4, "cb 33"), (5, "cb 264"), (6, "rpb 4"), (7, "rpb 16"),
                    (8, "deep cb 22"), (9, "deep cb 8"), (10, "deep cb 24"), (11, "deep rpb 16"), (12, "deep rpb 4")] {
                    let (a, b) = (&outs[0], &outs[k]);
                    let same = |x: &Vec<f32>, y: &Vec<f32>| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
                    let ok = same(&a.0, &b.0) && same(&a.1, &b.1) && same(&a.2, &b.2) && same(&a.3, &b.3);
                    if !ok {
                        rep.fails += 1;
                        println!("  FAIL {tag} {what}: xn {} lo {} mixed {} inj {}", same(&a.0, &b.0), same(&a.1, &b.1), same(&a.2, &b.2), same(&a.3, &b.3));
                    }
                }
                println!("  {tag}: compared (fails so far {})", rep.fails);
            }
        }
    }
    q.hc_cb.set(cb0);
    q.hc_rpb.set(8);
    q.hc_bf16.set(true);
    q.res_bf16.set(true);
    // 6 weight sets (51 MB, past the 24 MB L2) in turn, as the 81 sites of a step are
    let mut keep = vec![];
    let mut sets = vec![];
    for _ in 0..6 {
        let (a, b, c) = (DeviceBuffer::from_slice(&rng.bf_vec(LOWRANK * HCD, 0.02))?, DeviceBuffer::from_slice(&rng.bf_vec(HCD * LOWRANK, 0.1))?,
            DeviceBuffer::from_slice(&rng.bf_vec(HC * HCD, 0.02))?);
        sets.push(HcW { norm: dn.ptr(), down: a.ptr(), up: b.ptr(), inject: c.ptr() });
        keep.push((a, b, c));
    }
    for m in [1usize, 4, 8, 16] {
        let mut line = format!("  hc mix rows {m} (bf16 streams, inject, 6 weight sets), us a call:");
        for (on, rpb) in [(false, 8), (true, 8), (true, 16), (true, 4), (false, 8), (true, 4), (true, 16), (true, 8)] {
            q.hc_front_on.set(on);
            q.hc_rpb.set(rpb);
            q.hc_deep.set(false);
            let it = 240;
            let us = timed(s, it, |i| unsafe { q.hc_mix_inj(s, &ws, &sets[i % 6], rh.ptr(), mixed.ptr(), D, m, 1e-6, dinj.ptr(), HC).map(|_| ()) })?
                * 1000.0 / it as f64;
            line += &format!(" {} {us:.1};", if on { format!("front/{rpb}") } else { "old".into() });
        }
        println!("{line}");
        // Q4F_HC_DEEP against the default front (rpb 16 above 8 rows), A B B A twice, with and without PDL
        for pdl in [false, true] {
            q.pdl.set(pdl);
            q.hc_front_on.set(true);
            q.hc_rpb.set(16);
            let mut line = format!("  hc mix rows {m} deep vs default{}, us a call:", if pdl { " (PDL, early loads)" } else { "" });
            for deep in [false, true, true, false, false, true, true, false] {
                q.hc_deep.set(deep);
                let it = 240;
                let us = timed(s, it, |i| unsafe { q.hc_mix_inj(s, &ws, &sets[i % 6], rh.ptr(), mixed.ptr(), D, m, 1e-6, dinj.ptr(), HC).map(|_| ()) })?
                    * 1000.0 / it as f64;
                line += &format!(" {} {us:.1};", if deep { "deep" } else { "default" });
            }
            println!("{line}");
        }
        q.pdl.set(false);
        q.hc_deep.set(false);
        // the two kernels alone
        let mut line = format!("  rows {m} alone:");
        for which in 0..4 {
            let it = 240;
            let us = timed(s, it, |i| unsafe {
                let hw = &sets[i % 6];
                match which {
                    0 => s.launch(&q.hc_front, ((8 * 12) as u32, m.div_ceil(16) as u32), 256, (m.min(16) * 2048) as u32,
                        (ws.lo.ptr(), LO_LD as u32, dinj.ptr(), HC as u32, ws.xn.ptr(), rh.ptr(), hw.norm, hw.down, hw.inject, HC as u32,
                        m as u32, 1e-6f32, 3u32, 4u32, 0.25f32, 22u32, ws.hpart.ptr(), ws.hcnt.ptr(), 16u32)).map_err(Into::into),
                    1 => s.launch(&q.upmix16, ((D / 8) as u32, m.div_ceil(16) as u32), 256, 0, (mixed.ptr(), D as u32, ws.lo.ptr(),
                        LO_LD as u32, hw.up, ws.xn.ptr(), D as u32, m as u32, 1u32)).map_err(Into::into),
                    2 => s.launch(&q.rmsnorm, (m * HC) as u32, 256, 0, (ws.xn.ptr(), rh.ptr(), hw.norm, D as u32, HC as u32, 1e-6f32, 3u32)).map_err(Into::into),
                    _ => q.gemv(s, ws.lo.ptr(), LO_LD, ws.xn.ptr(), HCD, m, HCD, &[(hw.down, LOWRANK), (hw.inject, HC)], 8, 0.25, Epi::SiluSeg0),
                }
            })? * 1000.0 / it as f64;
            line += &format!(" {} {us:.1};", ["front", "upmix16", "rmsnorm", "down gemv"][which]);
        }
        println!("{line}");
    }
    q.hc_front_on.set(true);
    Ok(())
}

/// Drafter head: q4f_gemv_tc32 vs q4f_gemv_tc (q.gemv, ks 1) bitwise over 1..32 rows; q4f_gemv_f8 vs the f64 dot of
/// the dequantised e4m3 rows (and its distance from bf16); two-pass top-16 vs a CPU sort (ties planted); timings.
fn check_head(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("drafter head: q4f_gemv_tc32 / q4f_gemv_f8 / q4f_f8_quant / q4f_top16_part + merge");
    let (n, k) = (20000usize, 2048usize);
    let w = rng.bf_vec(n * k, 0.05);
    let dw = DeviceBuffer::from_slice(&w)?;
    let x: Vec<f32> = rng.f_vec(32 * k, 1.0);
    let dx = up_f(&x)?;
    let y0 = DeviceBuffer::<f32>::zeroed(32 * n)?;
    let y1 = DeviceBuffer::<f32>::zeroed(32 * n)?;
    assert_eq!(ks_tc(n, k), 1);
    for m in [1usize, 7, 8, 9, 16, 17, 28, 32] {
        unsafe {
            q.gemv(s, y0.ptr(), n, dx.ptr(), k, m, k, &[(dw.ptr(), n)], 1, 1.0, Epi::Set)?;
            q.head_gemv(s, y1.ptr(), n, dx.ptr(), k, m, k, dw.ptr(), n, 1.0, None)?;
        }
        s.sync()?;
        let (a, b) = (y0.to_vec()?, y1.to_vec()?);
        rep.exact(&format!("tc32 vs gemv_tc rows {m}"), &b[..m * n], &a[..m * n]);
    }
    // e4m3 copy
    let q8 = DeviceBuffer::<u8>::zeroed(n * k)?;
    let qs = DeviceBuffer::<f32>::zeroed(n)?;
    unsafe { q.f8_copy(s, q8.ptr(), qs.ptr(), dw.ptr(), n, k)? };
    s.sync()?;
    let (h8, hs) = (q8.to_vec()?, qs.to_vec()?);
    let e4 = |b: u8| -> f64 {
        let (e, m) = ((b >> 3) & 15, b & 7);
        let v = if e == 0 { m as f64 / 512.0 } else { (1.0 + m as f64 / 8.0) * 2f64.powi(e as i32 - 7) };
        if b & 0x80 != 0 { -v } else { v }
    };
    let mut qerr = 0f64;
    for c in 0..n {
        let am = (0..k).map(|i| (bf(w[c * k + i]) as f64).abs()).fold(0.0, f64::max);
        let sc = hs[c] as f64;
        if ((am / 448.0) - sc).abs() > 1e-6 * sc.max(1e-30) {
            qerr = f64::INFINITY;
        }
        for i in (0..k).step_by(97) {
            let d = (e4(h8[c * k + i]) * sc - bf(w[c * k + i]) as f64).abs() / am.max(1e-30);
            qerr = qerr.max(d);
        }
    }
    println!("  f8 copy: max |deq - w| / amax {qerr:.4} (e4m3 half-step at the top is 1/32 = 0.031)");
    rep.flag(qerr < 0.04, "f8 copy error");
    for m in [1usize, 7, 28, 32] {
        unsafe { q.head_gemv(s, y1.ptr(), n, dx.ptr(), k, m, k, q8.ptr(), n, 1.0, Some(qs.ptr()))? };
        s.sync()?;
        let (a, b) = (y0.to_vec()?, y1.to_vec()?);
        let mut worst = 0f64;
        let mut dev = 0f64;
        for r in 0..m {
            for c in (0..n).step_by(7) {
                let mut acc = 0f64;
                for i in 0..k {
                    acc += e4(h8[c * k + i]) * x[r * k + i] as f64;
                }
                let want = acc * hs[c] as f64;
                let rms = (a[r * n..(r + 1) * n].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / n as f64).sqrt();
                worst = worst.max((b[r * n + c] as f64 - want).abs() / rms.max(1e-9));
                dev = dev.max((b[r * n + c] as f64 - a[r * n + c] as f64).abs());
            }
        }
        println!("  f8 rows {m}: max err vs f64 of the e4m3 rows {worst:.2e} (of the row rms); max |f8 - bf16| {dev:.4}");
        rep.flag(worst < 1e-5, &format!("f8 gemv rows {m}"));
    }
    // top-16
    let vocab = 248320usize;
    let rows = 28usize;
    let mut lg: Vec<f32> = rng.f_vec(rows * vocab, 4.0);
    for r in 0..rows {
        let base = r * vocab;
        let top = (0..vocab).map(|i| lg[base + i]).fold(f32::NEG_INFINITY, f32::max);
        for j in 0..6 {
            let i = (r * 7919 + j * 40009) % vocab;
            lg[base + i] = top;
        }
        lg[base + vocab - 1] = top;
        lg[base + 5] = top;
    }
    let dl = up_f(&lg)?;
    let (vals, idx) = (DeviceBuffer::<f32>::zeroed(rows * 16)?, DeviceBuffer::<u32>::zeroed(rows * 16)?);
    let (cv, ci) = (DeviceBuffer::<f32>::zeroed(rows * 64 * 16)?, DeviceBuffer::<u32>::zeroed(rows * 64 * 16)?);
    for parts in [1usize, 7, 32, 64] {
        unsafe { q.top16(s, vals.ptr(), idx.ptr(), dl.ptr(), vocab, vocab, rows, parts, cv.ptr(), ci.ptr())? };
        s.sync()?;
        let (gv, gi) = (vals.to_vec()?, idx.to_vec()?);
        let mut ok = true;
        for r in 0..rows {
            let mut o: Vec<u32> = (0..vocab as u32).collect();
            let row = &lg[r * vocab..(r + 1) * vocab];
            o.sort_by(|&a, &b| row[b as usize].partial_cmp(&row[a as usize]).unwrap().then(a.cmp(&b)));
            for j in 0..16 {
                if gi[r * 16 + j] != o[j] || gv[r * 16 + j].to_bits() != row[o[j] as usize].to_bits() {
                    ok = false;
                }
            }
        }
        rep.flag(ok, &format!("top16 parts {parts}"));
        println!("  top16 parts {parts}: {}", if ok { "equal to the CPU order" } else { "DIFFERS" });
    }
    // timings at the real head size
    let nv = 248320usize;
    let big = DeviceBuffer::<u16>::zeroed(nv * k)?;
    let big8 = DeviceBuffer::<u8>::zeroed(nv * k)?;
    let bigs = DeviceBuffer::<f32>::zeroed(nv)?;
    let yb = DeviceBuffer::<f32>::zeroed(32 * nv)?;
    unsafe { q.f8_copy(s, big8.ptr(), bigs.ptr(), big.ptr(), nv, k)? };
    for m in [7usize, 28] {
        let mut line = format!("  head 2048 -> 248320 rows {m}, us:");
        for which in [0, 1, 2, 2, 1, 0] {
            let it = 10;
            let us = timed(s, it, |_| unsafe {
                match which {
                    0 => q.gemv(s, yb.ptr(), nv, dx.ptr(), k, m, k, &[(big.ptr(), nv)], ks_tc(nv, k), 1.0, Epi::Set),
                    1 => q.head_gemv(s, yb.ptr(), nv, dx.ptr(), k, m, k, big.ptr(), nv, 1.0, None),
                    _ => q.head_gemv(s, yb.ptr(), nv, dx.ptr(), k, m, k, big8.ptr(), nv, 1.0, Some(bigs.ptr())),
                }
            })? * 1000.0 / it as f64;
            line += &format!(" {} {us:.0};", ["gemv_tc", "tc32", "f8"][which]);
        }
        println!("{line}");
        let mut line = format!("  top16 rows {m}, us:");
        for parts in [16usize, 32, 64, 32] {
            let it = 20;
            let us = timed(s, it, |_| unsafe { q.top16(s, vals.ptr(), idx.ptr(), dl.ptr(), vocab, vocab, m, parts, cv.ptr(), ci.ptr()) })?
                * 1000.0 / it as f64;
            line += &format!(" parts {parts} {us:.0};");
        }
        println!("{line}");
    }
    Ok(())
}

/// The host scan: first index among the largest values (a later equal value never replaces).
fn ref_argmax(row: &[f32]) -> u32 {
    let mut bi = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[bi] {
            bi = i;
        }
    }
    bi as u32
}

/// q4f_argmax_part + q4f_argmax_fin against the host scan, ids exactly equal, for every slicing: random rows with the
/// maximum planted at 2-5 positions (same thread stride, same unrolled group, neighbouring lanes, slice and block
/// borders, far apart, index 0, the last index), +0 / -0 ties, constant and all -inf rows. Then timings.
fn check_argmax(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("row argmax: q4f_argmax_part + q4f_argmax_fin (lower id wins exact ties)");
    let n = 248320usize;
    let rows = 40usize;
    let mut lg: Vec<f32> = rng.f_vec(rows * n, 4.0);
    let mut planted: Vec<Vec<usize>> = vec![];
    for r in 0..rows {
        let row = &mut lg[r * n..(r + 1) * n];
        let top = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) + 0.5;
        let b = (r * 7919 + 1234) % (n - 2000);
        let span128 = n.div_ceil(128);
        let span7 = n.div_ceil(7);
        let pos: Vec<usize> = match r % 10 {
            0 => vec![b, b + 256],                                   // same thread, next stride
            1 => vec![b + 768, b],                                   // same unrolled group
            2 => vec![b + 1, b],                                     // neighbouring lanes
            3 => vec![span128 * 5, span128 * 5 - 1],                 // a 128-slice border
            4 => vec![span7 * 3 + 2, span7 * 3 - 1, n - 1],          // a 7-slice border and the end
            5 => vec![n - 1, (b * 13) % n, 0],                       // index 0 wins
            6 => vec![n - 1],                                        // only the last index
            7 => vec![(b + 40009) % n, b, (b + 80021) % n, (b + 31) % n, (b + 1024) % n],
            8 => vec![b + 32, b],                                    // neighbouring warps
            _ => vec![b + 255, b + 257],                             // two threads, two strides
        };
        for &i in &pos {
            row[i] = top;
        }
        planted.push(pos);
    }
    // +0 / -0: equal values, the lower id wins whichever sign it has
    let r = rows - 4;
    for v in &mut lg[r * n..(r + 1) * n] {
        *v = -1.0 - v.abs();
    }
    lg[r * n + 9000] = 0.0;
    lg[r * n + 7000] = -0.0;
    planted[r] = vec![7000, 9000];
    // a constant row and an all -inf row: id 0
    for v in &mut lg[(rows - 3) * n..(rows - 2) * n] {
        *v = 1.25;
    }
    for v in &mut lg[(rows - 2) * n..(rows - 1) * n] {
        *v = f32::NEG_INFINITY;
    }
    planted[rows - 3] = vec![0];
    planted[rows - 2] = vec![0];
    let want: Vec<u32> = (0..rows).map(|r| ref_argmax(&lg[r * n..(r + 1) * n])).collect();
    let mut plant_ok = true;
    for r in 0..rows {
        if want[r] as usize != *planted[r].iter().min().unwrap() {
            plant_ok = false;
            println!("  row {r}: host scan {} vs planted {:?}", want[r], planted[r]);
        }
    }
    rep.flag(plant_ok, "argmax planted ties (host scan = lowest planted id)");
    let dl = up_f(&lg)?;
    let ids = DeviceBuffer::<u32>::zeroed(rows)?;
    let (pv, pi) = (DeviceBuffer::<f32>::zeroed(rows * 128)?, DeviceBuffer::<u32>::zeroed(rows * 128)?);
    let mut all = true;
    for m in [1usize, 3, 8, 16, 33, rows] {
        for parts in [1usize, 2, 7, 13, 64, 128, Q4f::argmax_parts(m, n)] {
            unsafe { q.argmax(s, ids.ptr(), dl.ptr(), n, n, m, parts, pv.ptr(), pi.ptr())? };
            s.sync()?;
            let got = ids.to_vec()?;
            let bad: Vec<usize> = (0..m).filter(|&r| got[r] != want[r]).collect();
            if !bad.is_empty() {
                all = false;
                println!("  rows {m} parts {parts}: {} rows differ, first row {} got {} want {}", bad.len(), bad[0],
                    got[bad[0]], want[bad[0]]);
            }
        }
        // the same rows from an offset start (row r of the window = row r0 + r): ties land at other block offsets
        let r0 = rows - m;
        unsafe { q.argmax(s, ids.ptr(), dl.ptr().add::<f32>(r0 * n), n, n, m, Q4f::argmax_parts(m, n), pv.ptr(), pi.ptr())? };
        s.sync()?;
        let got = ids.to_vec()?;
        if (0..m).any(|r| got[r] != want[r0 + r]) {
            all = false;
            println!("  rows {m} from row {r0}: differ");
        }
    }
    rep.flag(all, "argmax ids == host scan (every slicing)");
    println!("  argmax: {} for rows 1..{rows} and parts 1..128", if all { "ids equal to the host scan" } else { "DIFFERS" });
    // a ragged n (not a multiple of 4, 256 or the slice count)
    let nr = 100_003usize;
    let mut rg: Vec<f32> = rng.f_vec(3 * nr, 2.0);
    rg[nr - 1] = 9.0;
    rg[nr + 77_777] = 9.0;
    rg[nr + 77_778] = 9.0;
    rg[2 * nr + 3] = 9.0;
    let dr = up_f(&rg)?;
    let wr: Vec<u32> = (0..3).map(|r| ref_argmax(&rg[r * nr..(r + 1) * nr])).collect();
    let mut rok = true;
    for parts in [1usize, 3, 97, 128] {
        unsafe { q.argmax(s, ids.ptr(), dr.ptr(), nr, nr, 3, parts, pv.ptr(), pi.ptr())? };
        s.sync()?;
        rok &= ids.to_vec()?[..3] == wr[..];
    }
    rep.flag(rok, "argmax ragged n");
    println!("  ragged n {nr}: {}", if rok { "equal" } else { "DIFFERS" });
    for m in [1usize, 4, 8, 16, 32] {
        let mut line = format!("  argmax rows {m} x {n}, us:");
        for parts in [Q4f::argmax_parts(m, n), 1, Q4f::argmax_parts(m, n)] {
            let it = 50;
            let us = timed(s, it, |_| unsafe { q.argmax(s, ids.ptr(), dl.ptr(), n, n, m, parts, pv.ptr(), pi.ptr()) })?
                * 1000.0 / it as f64;
            line += &format!(" parts {parts} {us:.1};");
        }
        println!("{line}");
    }
    Ok(())
}

/// gemv_tc time against n (so the block count) at the decode shapes: weights rotate through a 192 MB pool, past L2.
fn check_waves(q: &Q4f, s: &Stream, rng: &mut Rng) -> Result<()> {
    let pool_n = 96usize << 20;
    let pool = DeviceBuffer::from_slice(&rng.bf_vec(pool_n, 0.02))?;
    let x = up_f(&rng.f_vec(16 * 4096, 1.0))?;
    let y = DeviceBuffer::<f32>::zeroed(16 * 16384)?;
    let only: Option<usize> = std::env::var("WAVES_K").ok().and_then(|v| v.parse().ok());
    for (k, n0, n1, st) in [(2048usize, 1024usize, 13312usize, 256usize), (4096, 1024, 4608, 128)] {
        if only.is_some_and(|o| o != k) {
            continue;
        }
        for m in [1usize, 4] {
            println!("  gemv_tc k {k} rows {m}: n blocks ks us GB/s");
            let mut n = n0;
            while n <= n1 {
                let bytes = n * k;
                let sets = pool_n / bytes;
                let it = 200;
                let ks = ks_tc(n, k);
                let us = timed(s, it, |i| unsafe {
                    let w = pool.ptr().byte_add((i % sets) * bytes * 2);
                    q.gemv(s, y.ptr(), n, x.ptr(), k, m, k, &[(w, n)], 1, 1.0, Epi::Set)
                })? * 1000.0 / it as f64;
                println!("    {n:6} {:5} {ks} {us:7.2} {:6.1}", n.div_ceil(128 / ks as usize), (bytes * 2) as f64 / us / 1e3);
                n += st;
            }
        }
    }
    Ok(())
}

/// q4f_gemv_f8 at the DFlash2 drafter layer shapes (n, k), rows 1..33 (two row groups), against f64 of its e4m3 rows;
/// then one drafter layer's six GEMVs timed, bf16 (the decode GEMV / tc32) against e4m3, rotating 6 layer copies.
fn check_f8shapes(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("q4f_gemv_f8 at the drafter layer shapes");
    let e4 = |b: u8| -> f64 {
        let (e, m) = ((b >> 3) & 15, b & 7);
        let v = if e == 0 { m as f64 / 512.0 } else { (1.0 + m as f64 / 8.0) * 2f64.powi(e as i32 - 7) };
        if b & 0x80 != 0 { -v } else { v }
    };
    let shapes = [(512usize, 2048usize), (2560, 2048), (2048, 2048), (12288, 2048), (2048, 6144)];
    for (n, k) in shapes {
        let w = rng.bf_vec(n * k, 0.05);
        let dw = DeviceBuffer::from_slice(&w)?;
        let x: Vec<f32> = rng.f_vec(40 * k, 1.0);
        let dx = up_f(&x)?;
        let y = DeviceBuffer::<f32>::zeroed(40 * n)?;
        let q8 = DeviceBuffer::<u8>::zeroed(n * k)?;
        let qs = DeviceBuffer::<f32>::zeroed(n)?;
        unsafe { q.f8_copy(s, q8.ptr(), qs.ptr(), dw.ptr(), n, k)? };
        s.sync()?;
        let (h8, hs) = (q8.to_vec()?, qs.to_vec()?);
        for m in [1usize, 8, 32, 33] {
            unsafe { q.head_gemv(s, y.ptr(), n, dx.ptr(), k, m, k, q8.ptr(), n, 1.0, Some(qs.ptr()))? };
            s.sync()?;
            let b = y.to_vec()?;
            let mut worst = 0f64;
            for r in 0..m {
                let want: Vec<f64> = (0..n).step_by(5).map(|c| (0..k).map(|i| e4(h8[c * k + i]) * x[r * k + i] as f64).sum::<f64>() * hs[c] as f64).collect();
                let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
                for (j, c) in (0..n).step_by(5).enumerate() {
                    worst = worst.max((b[r * n + c] as f64 - want[j]).abs() / rms.max(1e-9));
                }
            }
            println!("  n {n} k {k} rows {m}: max err {worst:.2e} of the row rms");
            rep.flag(worst < 1e-5, &format!("f8 gemv n {n} k {k} rows {m}"));
        }
    }
    // one layer: att_proj 512x2048, qkv 2560x2048, o 2048x2048, mlp_proj 512x2048, gu 12288x2048, down 2048x6144
    let lay = [(512usize, 2048usize), (2560, 2048), (2048, 2048), (512, 2048), (12288, 2048), (2048, 6144)];
    let mut sets = vec![];
    for _ in 0..6 {
        let mut v = vec![];
        for (n, k) in lay {
            let dw = DeviceBuffer::from_slice(&rng.bf_vec(n * k, 0.05))?;
            let q8 = DeviceBuffer::<u8>::zeroed(n * k)?;
            let qs = DeviceBuffer::<f32>::zeroed(n)?;
            unsafe { q.f8_copy(s, q8.ptr(), qs.ptr(), dw.ptr(), n, k)? };
            v.push((dw, q8, qs));
        }
        sets.push(v);
    }
    s.sync()?;
    let dx = up_f(&rng.f_vec(32 * 6144, 1.0))?;
    let y = DeviceBuffer::<f32>::zeroed(32 * 12288)?;
    for m in [8usize, 16, 32] {
        let mut line = format!("  drafter layer GEMVs rows {m}, us:");
        for which in [0, 1, 2, 1, 0, 2] {
            let it = 60;
            let us = timed(s, it, |i| unsafe {
                for (j, (n, k)) in lay.iter().enumerate() {
                    let (dw, q8, qs) = &sets[i % 6][j];
                    match which {
                        0 => q.gemv(s, y.ptr(), *n, dx.ptr(), *k, m, *k, &[(dw.ptr(), *n)], ks_for(*n, *k), 1.0, Epi::Set)?,
                        1 => q.head_gemv(s, y.ptr(), *n, dx.ptr(), *k, m, *k, dw.ptr(), *n, 1.0, None)?,
                        _ => q.head_gemv(s, y.ptr(), *n, dx.ptr(), *k, m, *k, q8.ptr(), *n, 1.0, Some(qs.ptr()))?,
                    }
                }
                Ok(())
            })? * 1000.0 / it as f64;
            line += &format!(" {} {us:.0};", ["gemv", "tc32", "f8"][which]);
        }
        println!("{line}");
    }
    Ok(())
}

/// q4f_moe_tail (dn + shared down + comb in one launch) vs the three launches, bitwise: streams, y, sh, taps;
/// f32 / bf16-point / bf16-storage streams, rows 1..32, a repeat launch (counters back at 0); then A B B A timings.
fn check_moetail(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("MoE tail: q4f_moe_tail vs q4f_moe_dn + shared down q4f_gemv_tc + q4f_moe_comb, bitwise");
    let layers: Vec<Layer> = (0..4).map(|_| make_layer(q, s, rng)).collect::<Result<_>>()?;
    let xm = up_f(&rng.f_vec(MAXROWS * D, 1.5))?;
    let res: Vec<f32> = rng.f_vec(MAXROWS * HCD, 3.0).iter().map(|&v| refs::rb(v)).collect();
    let lo = rng.f_vec(MAXROWS * LO_LD, 2.0);
    let ws = Ws::new()?;
    let (hb0, rb0, mt0, mr0) = (q.hc_bf16.get(), q.res_bf16.get(), q.moe_tail_on.get(), q.moe_tail_rows.get());
    // every row count below runs the tail when on (the served default caps it at 4 rows)
    q.moe_tail_rows.set(usize::MAX);
    let mut fails = 0;
    for (hb, rbf) in [(false, false), (true, false), (true, true)] {
        q.hc_bf16.set(hb);
        q.res_bf16.set(rbf);
        for &m in &[1usize, 3, 4, 8, 16, 17, 32] {
            let mut outs: Vec<(Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = vec![];
            for on in [false, true, true] {
                q.moe_tail_on.set(on);
                unsafe { s.memcpy_htod(ws.lo.ptr(), &lo)? };
                let (rf, rh) = (up_f(&res)?, up_h(&res)?);
                let rp = if rbf { rh.ptr() } else { rf.ptr() };
                let (mo, oo) = (DeviceBuffer::<f32>::zeroed(MAXROWS * D)?, DeviceBuffer::<f32>::zeroed(MAXROWS * D)?);
                unsafe { q.moe(s, &ws, &layers[m % 4].w, xm.ptr(), D, rp, m, Some(mo.ptr()), Some(oo.ptr()))? };
                s.sync()?;
                let rbytes: Vec<u8> = if rbf {
                    rh.to_vec()?.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else {
                    rf.to_vec()?.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
                };
                let (y, sh) = (ws.y.to_vec()?, ws.sh.to_vec()?);
                outs.push((rbytes, y[..m * TOPK * D].to_vec(), sh[..m * D].to_vec(), mo.to_vec()?[..m * D].to_vec(),
                    oo.to_vec()?[..m * D].to_vec()));
            }
            for (k, what) in [(1usize, "tail"), (2, "tail repeat")] {
                let eq = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                let ok = outs[k].0 == outs[0].0 && eq(&outs[k].1, &outs[0].1) && eq(&outs[k].2, &outs[0].2)
                    && eq(&outs[k].3, &outs[0].3) && eq(&outs[k].4, &outs[0].4);
                if !ok {
                    fails += 1;
                }
                rep.flag(ok, &format!("moe tail hc_bf16 {hb} res_bf16 {rbf} rows {m} {what}: differs from the three launches"));
            }
        }
    }
    println!("  compared streams, y, sh, routed sum, block out: {fails} differ");
    q.hc_bf16.set(true);
    q.res_bf16.set(true);
    let rh = up_h(&res)?;
    for m in [1usize, 4, 8, 16] {
        let mut line = format!("  MoE layer rows {m} (4 layers rotating), us:");
        for on in [false, true, true, false, false, true] {
            q.moe_tail_on.set(on);
            let it = 80;
            let us = timed(s, it, |i| unsafe { q.moe(s, &ws, &layers[i % 4].w, xm.ptr(), D, rh.ptr(), m, None, None) })? * 1000.0 / it as f64;
            line += &format!(" {} {us:.1};", if on { "tail" } else { "old" });
        }
        println!("{line}");
    }
    q.hc_bf16.set(hb0);
    q.res_bf16.set(rb0);
    q.moe_tail_on.set(mt0);
    q.moe_tail_rows.set(mr0);
    Ok(())
}

/// q4f_gdn_fused_seg vs q4f_gdn_conv_seg + q4f_gdn_rec_seg + the verify copies + fe-q4's q4_gdn_gnorm (Q4F_Q4S_PTX),
/// bitwise: gnorm out y, rec out o, conv state, ssm state, verify copies; gdn_bf16 0 / 6 / 1 x gnorm bf 0 / 1, several
/// segment layouts (verify and plain), a repeat launch (counters back at 0); then A B B A timings.
fn check_gdnfused(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("GDN fused: q4f_gdn_fused_seg vs conv_seg + rec_seg + copies + q4_gdn_gnorm, bitwise");
    let Ok(path) = std::env::var("Q4F_Q4S_PTX") else {
        rep.flag(false, "gdnfused: Q4F_Q4S_PTX not set");
        return Ok(());
    };
    let mut img = std::fs::read(&path)?;
    img.push(0);
    let m = fe_cuda::Module::load(&img)?;
    let fgn = m.function("q4_gdn_gnorm")?;
    let (nkh, nvh) = (16usize, 32usize);
    let cd = 2 * nkh * 128 + nvh * 128;
    let vd = nvh * 128;
    let ldp = cd + vd + 2 * nvh;
    let slots = 4usize;
    let vmax = 9usize;
    let cn = 3 * cd;
    let sn = nvh * 128 * 128;
    let w = up_f(&rng.f_vec(cd * 4, 0.5))?;
    let gw = up_f(&rng.f_vec(128, 1.0).iter().map(|v| 1.0 + 0.3 * v).collect::<Vec<_>>())?;
    let dtb = up_f(&rng.f_vec(nvh, 0.5))?;
    let ssa = up_f(&rng.f_vec(nvh, 1.0).iter().map(|v| -0.5 - v.abs()).collect::<Vec<_>>())?;
    let cs0 = rng.f_vec(slots * cn, 1.0);
    let st0 = rng.f_vec(slots * sn, 0.05);
    let layouts: Vec<Vec<(usize, usize, usize, bool)>> = vec![
        vec![(0, 1, 2, false)],
        vec![(0, 1, 0, false), (1, 1, 1, false), (2, 1, 2, false), (3, 1, 3, false)],
        vec![(0, 4, 3, true), (4, 4, 1, true), (8, 4, 0, true), (12, 4, 2, true)],
        vec![(0, 8, 1, true), (8, 3, 0, false), (11, 1, 2, false), (12, 8, 3, true)],
        vec![(0, 2, 0, true)],
    ];
    let mut tnote = String::new();
    for bf in [0u32, 6, 1] {
        q.gdn_bf16.set(bf);
        for gnbf in [0u32, 1] {
            for (li, segs) in layouts.iter().enumerate() {
                let rows: usize = segs.iter().map(|g| g.0 + g.1).max().unwrap();
                let gpv = rng.f_vec(rows * ldp, 1.0);
                let gp = up_f(&if bf != 0 { gpv.iter().map(|&v| refs::rb(v)).collect::<Vec<_>>() } else { gpv })?;
                let mut outs = vec![];
                for mode in [0, 1, 1, 2] {
                    q.gdn_rev.set((mode == 2) as u32);
                    let (cst, sst) = (up_f(&cs0)?, up_f(&st0)?);
                    let conv = DeviceBuffer::<f32>::zeroed(rows * cd)?;
                    let o = DeviceBuffer::<f32>::zeroed(rows * vd)?;
                    let y = DeviceBuffer::<f32>::zeroed(rows * vd)?;
                    let vgp = DeviceBuffer::<f32>::zeroed(slots * vmax * ldp)?;
                    let run = |_| -> Result<()> {
                        unsafe {
                            if mode >= 1 {
                                q.gdn_fused_segs(s, y.ptr(), o.ptr(), gp.ptr(), ldp, w.ptr(), cst.ptr(), cn, dtb.ptr(), ssa.ptr(),
                                    sst.ptr(), sn, nkh, nvh, 1e-6, gw.ptr(), gnbf, vgp.ptr(), vmax * ldp, segs)?;
                            } else {
                                q.gdn_conv_segs(s, conv.ptr(), gp.ptr(), ldp, w.ptr(), cst.ptr(), cn, cd, segs)?;
                                q.gdn_rec_segs(s, o.ptr(), conv.ptr(), gp.ptr().add::<f32>(cd + vd), ldp, dtb.ptr(), ssa.ptr(), sst.ptr(),
                                    sn, nkh, nvh, 1e-6, segs)?;
                                for &(r0, n, slot, ro) in segs {
                                    if ro {
                                        s.memcpy_dtod(vgp.ptr().add::<f32>(slot * vmax * ldp), gp.ptr().add::<f32>(r0 * ldp), n * ldp * 4)?;
                                    }
                                }
                                s.launch(&fgn, (rows as u32, nvh.div_ceil(8) as u32), 256, 0, (y.ptr(), o.ptr(), gp.ptr().add::<f32>(cd),
                                    ldp as u32, gw.ptr(), nvh as u32, 1e-6f32, gnbf))?;
                            }
                        }
                        Ok(())
                    };
                    run(0)?;
                    s.sync()?;
                    outs.push((y.to_vec()?, o.to_vec()?, cst.to_vec()?, sst.to_vec()?, vgp.to_vec()?));
                    if bf == 0 && gnbf == 1 && (li == 1 || li == 2) {
                        let it = 40;
                        let us = timed(s, it, run)? * 1000.0 / it as f64;
                        tnote += &format!(" layout {li} {} {us:.1};", ["old", "fused", "fused", "fused rev"][mode]);
                    }
                }
                q.gdn_rev.set(0);
                for k in [1usize, 2, 3] {
                    let tag = format!("gdn fused bf {bf} gnbf {gnbf} layout {li}{}", ["", "", " repeat", " reversed blocks"][k]);
                    rep.exact(&format!("{tag}: y"), &outs[k].0, &outs[0].0);
                    rep.exact(&format!("{tag}: o"), &outs[k].1, &outs[0].1);
                    rep.exact(&format!("{tag}: conv state"), &outs[k].2, &outs[0].2);
                    rep.exact(&format!("{tag}: ssm state"), &outs[k].3, &outs[0].3);
                    rep.exact(&format!("{tag}: verify copies"), &outs[k].4, &outs[0].4);
                }
            }
        }
    }
    println!("  us a layer (1 launch timing loop, state advancing):{tnote}");
    q.gdn_bf16.set(0);
    Ok(())
}

/// q4f_lg_route (router-logit GEMV + q4f_moe_route in one launch) vs the two launches, bitwise: lg, ids, wts, order,
/// sact, the NVFP4 activations and scales, and the MoE layer output streams; sact_dec off / on, rows 1..32, a repeat
/// launch (counters back at 0); then A B B A timings of the whole MoE layer.
fn check_lgroute(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("lg route: q4f_lg_route vs q4f_gemv_tc + q4f_moe_route, bitwise");
    let layers: Vec<Layer> = (0..4).map(|_| make_layer(q, s, rng)).collect::<Result<_>>()?;
    let xm = up_f(&rng.f_vec(MAXROWS * D, 1.5))?;
    let res: Vec<f32> = rng.f_vec(MAXROWS * HCD, 3.0).iter().map(|&v| refs::rb(v)).collect();
    let lo = rng.f_vec(MAXROWS * LO_LD, 2.0);
    let ws = Ws::new()?;
    let (on0, sd0, hb0, rb0) = (q.lg_route_on.get(), q.sact_dec.get(), q.hc_bf16.get(), q.res_bf16.get());
    q.hc_bf16.set(true);
    q.res_bf16.set(true);
    let fb = |v: Vec<f32>| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    let mut fails = 0;
    for sd in [false, true] {
        q.sact_dec.set(sd);
        for &m in &[1usize, 3, 4, 8, 16, 17, 32] {
            let mut outs: Vec<Vec<Vec<u32>>> = vec![];
            for on in [false, true, true] {
                q.lg_route_on.set(on);
                unsafe { s.memcpy_htod(ws.lo.ptr(), &lo)? };
                let rh = up_h(&res)?;
                unsafe { q.moe(s, &ws, &layers[m % 4].w, xm.ptr(), D, rh.ptr(), m, None, None)? };
                s.sync()?;
                let n = m * TOPK;
                outs.push(vec![
                    fb(ws.lg.to_vec()?).into_iter().enumerate().filter(|(i, _)| i / LG_LD < m && i % LG_LD < LG_COLS).map(|x| x.1).collect(),
                    ws.ids.to_vec()?[..n].iter().map(|&v| v as u32).collect(),
                    fb(ws.wts.to_vec()?[..n].to_vec()),
                    ws.order.to_vec()?[..n].to_vec(),
                    fb(ws.sact.to_vec()?[..m * F].to_vec()),
                    ws.xq.to_vec()?[..n * 128 * 8].to_vec(),
                    fb(ws.xs.to_vec()?[..n * 128].to_vec()),
                    rh.to_vec()?.iter().map(|&v| v as u32).collect(),
                ]);
            }
            let names = ["lg", "ids", "wts", "order", "sact", "xq", "xs", "streams"];
            for (k, what) in [(1usize, "fused"), (2, "fused repeat")] {
                for (i, nm) in names.iter().enumerate() {
                    let ok = outs[k][i] == outs[0][i];
                    if !ok {
                        fails += 1;
                    }
                    rep.flag(ok, &format!("lg route sact_dec {sd} rows {m} {what}: {nm} differs from the two launches"));
                }
            }
        }
    }
    println!("  compared lg, ids, wts, order, sact, xq, xs, streams: {fails} differ");
    q.sact_dec.set(sd0);
    let rh = up_h(&res)?;
    for m in [1usize, 4, 8, 16] {
        let mut line = format!("  MoE layer rows {m} (4 layers rotating), us:");
        for on in [false, true, true, false, false, true] {
            q.lg_route_on.set(on);
            let it = 80;
            let us = timed(s, it, |i| unsafe { q.moe(s, &ws, &layers[i % 4].w, xm.ptr(), D, rh.ptr(), m, None, None) })? * 1000.0 / it as f64;
            line += &format!(" {} {us:.1};", if on { "fused" } else { "old" });
        }
        println!("{line}");
    }
    q.lg_route_on.set(on0);
    q.hc_bf16.set(hb0);
    q.res_bf16.set(rb0);
    Ok(())
}

/// The live decode GEMV shapes (Qwen4-35B, 87cd04c survey) through q4f_gemv_tc (8-warp blocks) and q4f_gemv_tc_g*
/// (one 16-column group a block, Q4F_TC_GEOM), bitwise per epilogue and row count, then A B B A timings with weight
/// sets rotating past L2 (env SHAPES_ROWS, default 1,4,8,16; SHAPES_ONLY: a name substring).
fn check_shapes(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("shapes: q4f_gemv_tc vs one group a block (q4f_gemv_tc_g*), bitwise + A B B A");
    let rows_list: Vec<usize> = std::env::var("SHAPES_ROWS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or(vec![1, 4, 8, 16]);
    let only = std::env::var("SHAPES_ONLY").unwrap_or_default();
    // name, segment widths, k, epilogue kind (0 set, 1 acc, 2 silu seg0, 3 hc combine)
    let shapes: Vec<(&str, Vec<usize>, usize, u32)> = vec![
        ("gdn in_proj", vec![12352], 2048, 0),
        ("attn qkv", vec![9216], 2048, 0),
        ("gdn out_proj + hc combine", vec![2048], 4096, 3),
        ("router + shared g/u", vec![256, 1, 1024], 2048, 0),
        ("shared down", vec![2048], 512, 0),
        ("silu seg0 (gate/up)", vec![1024, 1024], 2048, 2),
        ("acc", vec![2048], 2048, 1),
        ("lm_head", vec![248320], 2048, 0),
    ];
    let g0 = q.tc_geom.get();
    let (hb0, rb0) = (q.hc_bf16.get(), q.res_bf16.get());
    for (name, segw, k, ek) in shapes {
        if !only.is_empty() && !name.contains(only.as_str()) {
            continue;
        }
        let n: usize = segw.iter().sum();
        if n < q.tc_min_n {
            println!("  {name}: n {n} below tc_min_n, skipped");
            continue;
        }
        let bytes = n * k * 2;
        let sets = (64usize << 20).div_ceil(bytes).clamp(1, 8);
        let ws: Vec<Vec<DeviceBuffer<u16>>> = (0..sets).map(|_| segw.iter().map(|&w| DeviceBuffer::from_slice(&rng.bf_vec(w * k, 0.02))).collect::<Result<Vec<_>, _>>())
            .collect::<Result<_, _>>()?;
        let x = up_f(&rng.f_vec(MAXROWS * k, 1.0))?;
        let inj = up_f(&rng.f_vec(MAXROWS * 4, 2.0))?;
        let ldy = if ek == 3 { 4 * n } else { n };
        let y0: Vec<f32> = rng.f_vec(MAXROWS * ldy, 1.0).iter().map(|&v| refs::rb(v)).collect();
        let epi = |_: usize| match ek { 1 => Epi::Acc, 2 => Epi::SiluSeg0, 3 => Epi::HcCombine { inj: inj.ptr(), ldi: 4 }, _ => Epi::Set };
        let ks = ks_tc(n, k);
        let combos: Vec<(bool, bool)> = if ek == 3 { vec![(false, false), (true, false), (true, true)] } else { vec![(false, false)] };
        for (hb, rbf) in combos {
            q.hc_bf16.set(hb);
            q.res_bf16.set(rbf);
            for &m in &[1usize, 3, 8, 16, 17, 32] {
                let mut outs = vec![];
                for geo in [0usize, 1, 1] {
                    q.tc_geom.set(geo);
                    let (yf, yh) = (up_f(&y0)?, up_h(&y0)?);
                    let yp = if ek == 3 && rbf { yh.ptr() } else { yf.ptr() };
                    let segs: Vec<(DevPtr, usize)> = ws[0].iter().zip(&segw).map(|(b, &w)| (b.ptr(), w)).collect();
                    unsafe { q.gemv(s, yp, ldy, x.ptr(), k, m, k, &segs, ks, 1.0, epi(0))? };
                    s.sync()?;
                    let v: Vec<u32> = if ek == 3 && rbf { yh.to_vec()?.iter().map(|&v| v as u32).collect() } else {
                        yf.to_vec()?.iter().map(|v| v.to_bits()).collect() };
                    outs.push(v);
                }
                for (kk, what) in [(1usize, "group blocks"), (2, "group blocks repeat")] {
                    rep.flag(outs[kk] == outs[0], &format!("shapes {name} rows {m} hc_bf16 {hb} res_bf16 {rbf} {what}: differs from q4f_gemv_tc"));
                }
            }
        }
        q.hc_bf16.set(true);
        q.res_bf16.set(true);
        let yh = up_h(&y0)?;
        let yf = up_f(&y0)?;
        for &m in &rows_list {
            let mut line = format!("  {name} n {n} k {k} ks {ks} rows {m} ({sets} sets, {:.1} MB), us (GB/s):", bytes as f64 / 1e6);
            for geo in [0usize, 1, 1, 0, 0, 1] {
                q.tc_geom.set(geo);
                let it = if bytes > (256 << 20) { 6 } else { 60 };
                let us = timed(s, it, |i| unsafe {
                    let segs: Vec<(DevPtr, usize)> = ws[i % sets].iter().zip(&segw).map(|(b, &w)| (b.ptr(), w)).collect();
                    let yp = if ek == 3 { yh.ptr() } else { yf.ptr() };
                    q.gemv(s, yp, ldy, x.ptr(), k, m, k, &segs, ks, 1.0, epi(0))
                })? * 1000.0 / it as f64;
                line += &format!(" {} {us:.1} ({:.0});", if geo == 0 { "8w" } else { "grp" }, bytes as f64 / us / 1e3);
            }
            println!("{line}");
        }
    }
    q.tc_geom.set(g0);
    q.hc_bf16.set(hb0);
    q.res_bf16.set(rb0);
    Ok(())
}

/// NVFP4 drafter head: q4f_f4_quant + q4f_gemv_f4 against an f64 reference over the dequantised copy (the kernel's
/// own arithmetic error), the copy's weight error and logit error against the bf16 rows (next to e4m3's), then
/// A B B A timings e4m3 vs NVFP4 over the full vocabulary and the 65536 / 131072 prefixes at 7..28 draft rows.
fn check_f4head(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("f4head: q4f_gemv_f4 (NVFP4 drafter head) vs reference; e4m3 vs NVFP4 timings");
    let k = 2048usize;
    let n = 16384usize;
    // lm_head-like rows: N(0, 0.02) with a few larger entries
    let wv: Vec<u16> = rng.f_vec(n * k, 0.02).iter().enumerate()
        .map(|(i, &g)| refs::to_bf(if i % 997 == 0 { g * 8.0 } else { g })).collect();
    let w = DeviceBuffer::from_slice(&wv)?;
    let (qb, bs, qs) = (DeviceBuffer::<u8>::zeroed(n * k / 2)?, DeviceBuffer::<u8>::zeroed(n * k / 16)?, DeviceBuffer::<f32>::zeroed(n)?);
    let (q8, s8) = (DeviceBuffer::<u8>::zeroed(n * k)?, DeviceBuffer::<f32>::zeroed(n)?);
    unsafe {
        q.f4_copy(s, qb.ptr(), bs.ptr(), qs.ptr(), w.ptr(), n, k)?;
        q.f8_copy(s, q8.ptr(), s8.ptr(), w.ptr(), n, k)?;
    }
    s.sync()?;
    let (cq, cb, cs) = (qb.to_vec()?, bs.to_vec()?, qs.to_vec()?);
    let e2 = [0.0f64, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let e4 = |b: u8| -> f64 {
        let (e, m) = (((b >> 3) & 15) as i32, (b & 7) as f64);
        if e == 0 { m / 512.0 } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) }
    };
    // dequantised rows without the row scale (what the kernel multiplies), and with it (the weight estimate)
    let mut wd = vec![0.0f64; n * k];
    let (mut se, mut sw) = (0.0f64, 0.0f64);
    for r in 0..n {
        for j in 0..k {
            let c = (cq[r * k / 2 + j / 2] >> (4 * (j % 2))) & 15;
            let v = e2[(c & 7) as usize] * if c & 8 != 0 { -1.0 } else { 1.0 };
            wd[r * k + j] = v * e4(cb[r * k / 16 + j / 16]);
            let wt = refs::bf(wv[r * k + j]) as f64;
            let est = wd[r * k + j] * cs[r] as f64;
            se += (est - wt) * (est - wt);
            sw += wt * wt;
        }
    }
    println!("  weights: NVFP4 relative rms error {:.4}", (se / sw).sqrt());
    for m in [7usize, 14, 28] {
        let xv = rng.f_vec(m * k, 1.0);
        let x = up_f(&xv)?;
        let (y4, y8, yb) = (DeviceBuffer::<f32>::zeroed(m * n)?, DeviceBuffer::<f32>::zeroed(m * n)?, DeviceBuffer::<f32>::zeroed(m * n)?);
        unsafe {
            q.head_gemv_f4(s, y4.ptr(), n, x.ptr(), k, m, k, qb.ptr(), bs.ptr(), qs.ptr(), n, 1.0)?;
            q.head_gemv(s, y8.ptr(), n, x.ptr(), k, m, k, q8.ptr(), n, 1.0, Some(s8.ptr()))?;
            q.head_gemv(s, yb.ptr(), n, x.ptr(), k, m, k, w.ptr(), n, 1.0, None)?;
        }
        s.sync()?;
        let (g4, g8, gb) = (y4.to_vec()?, y8.to_vec()?, yb.to_vec()?);
        let (mut emax, mut rr) = (0.0f64, 0.0f64);
        let (mut e4s, mut e8s, mut bs2) = (0.0f64, 0.0f64, 0.0f64);
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += wd[c * k + j] * xv[r * k + j] as f64;
                }
                let yr = acc * cs[c] as f64;
                emax = emax.max((g4[r * n + c] as f64 - yr).abs());
                rr += yr * yr;
                let b = gb[r * n + c] as f64;
                e4s += (g4[r * n + c] as f64 - b).powi(2);
                e8s += (g8[r * n + c] as f64 - b).powi(2);
                bs2 += b * b;
            }
        }
        let rms = (rr / (m * n) as f64).sqrt();
        let ok = emax <= 1e-4 * rms;
        rep.flag(ok, &format!("f4head rows {m}: kernel error {emax:.3e} > 1e-4 x rms {rms:.3e}"));
        println!("  rows {m}: kernel max error {emax:.2e} (rms {rms:.2e}); logits vs bf16 rows, relative rms: NVFP4 {:.4}, e4m3 {:.4}",
            (e4s / bs2).sqrt(), (e8s / bs2).sqrt());
        // x rounded once to bf16 (Q4_DFLASH_X1): the extra logit error of each head
        q.head_x1.set(true);
        unsafe {
            q.head_gemv_f4(s, y4.ptr(), n, x.ptr(), k, m, k, qb.ptr(), bs.ptr(), qs.ptr(), n, 1.0)?;
            q.head_gemv(s, y8.ptr(), n, x.ptr(), k, m, k, q8.ptr(), n, 1.0, Some(s8.ptr()))?;
        }
        s.sync()?;
        q.head_x1.set(false);
        let (h4, h8) = (y4.to_vec()?, y8.to_vec()?);
        let (mut x4, mut x8) = (0.0f64, 0.0f64);
        for i in 0..m * n {
            x4 += (h4[i] as f64 - gb[i] as f64).powi(2);
            x8 += (h8[i] as f64 - gb[i] as f64).powi(2);
        }
        println!("  rows {m}, x in bf16 (X1): logits vs bf16 rows, relative rms: NVFP4 {:.4}, e4m3 {:.4}", (x4 / bs2).sqrt(), (x8 / bs2).sqrt());
    }
    // timings over the real vocabulary size (random rows; the cost does not depend on the values)
    let nv = 248320usize;
    let wbig = DeviceBuffer::from_slice(&(0..nv * k).map(|i| refs::to_bf(((i % 251) as f32 - 125.0) * 1e-4)).collect::<Vec<u16>>())?;
    let (bq, bb, bsc) = (DeviceBuffer::<u8>::zeroed(nv * k / 2)?, DeviceBuffer::<u8>::zeroed(nv * k / 16)?, DeviceBuffer::<f32>::zeroed(nv)?);
    let (b8, b8s) = (DeviceBuffer::<u8>::zeroed(nv * k)?, DeviceBuffer::<f32>::zeroed(nv)?);
    unsafe {
        q.f4_copy(s, bq.ptr(), bb.ptr(), bsc.ptr(), wbig.ptr(), nv, k)?;
        q.f8_copy(s, b8.ptr(), b8s.ptr(), wbig.ptr(), nv, k)?;
    }
    s.sync()?;
    drop(wbig);
    let x = up_f(&rng.f_vec(32 * k, 1.0))?;
    let y = DeviceBuffer::<f32>::zeroed(32 * nv)?;
    for hv in [nv, 131072, 65536] {
        for m in [7usize, 14, 28] {
            let mut line = format!("  head n {hv} rows {m}, us:");
            for (f4, x1) in [(false, false), (true, false), (false, true), (true, true), (true, true), (false, true), (true, false), (false, false)] {
                q.head_x1.set(x1);
                let it = 12;
                let us = timed(s, it, |_| unsafe {
                    if f4 {
                        q.head_gemv_f4(s, y.ptr(), hv, x.ptr(), k, m, k, bq.ptr(), bb.ptr(), bsc.ptr(), hv, 1.0)
                    } else {
                        q.head_gemv(s, y.ptr(), hv, x.ptr(), k, m, k, b8.ptr(), hv, 1.0, Some(b8s.ptr()))
                    }
                })? * 1000.0 / it as f64;
                let bytes = if f4 { hv * (k / 2 + k / 16 + 4) } else { hv * (k + 4) };
                line += &format!(" {}{} {us:.0} ({:.0} GB/s);", if f4 { "f4" } else { "e4m3" }, if x1 { "-x1" } else { "" }, bytes as f64 / us / 1e3);
                q.head_x1.set(false);
            }
            println!("{line}");
        }
    }
    Ok(())
}

static K_Q4F_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/k_q4f.ptx"));

/// The PDL rule in one kernel's PTX, on every path from the entry: until a griddepcontrol.wait only weight loads
/// (ld.global.nc.L1::no_allocate), prefetches, param / shared / local / const traffic and arithmetic; no store, atomic,
/// call or other global or generic load (branches followed, each label once). A call into core::panicking ends the path:
/// the kernel panic handler is a trap (.noreturn), so nothing after it runs. Comments are stripped first (a label line
/// may carry one). Ok(line of the first wait) or Err(reason).
fn pdl_scan(ptx: &str, name: &str) -> std::result::Result<usize, String> {
    let key = format!(".entry {name}(");
    let st = ptx.find(&key).ok_or("not in the PTX")?;
    let rest = &ptx[st + key.len()..];
    let end = rest.find(".entry ").unwrap_or(rest.len());
    let body: Vec<&str> = rest[..end].lines().map(|l| l.split("//").next().unwrap_or("").trim()).collect();
    let w = body.iter().position(|l| l.starts_with("griddepcontrol.wait")).ok_or("no griddepcontrol.wait")?;
    let label = |l: &str| l.strip_suffix(':').filter(|x| x.starts_with('$') || x.starts_with("LBB")).map(|x| x.to_string());
    let pos: std::collections::HashMap<String, usize> = body.iter().enumerate().filter_map(|(i, l)| label(l).map(|x| (x, i))).collect();
    let op_of = |l: &str| -> (bool, String) {
        let mut tk = l.split_whitespace();
        let first = tk.next().unwrap_or("");
        if first.starts_with('@') { (true, tk.next().unwrap_or("").to_string()) } else { (false, first.to_string()) }
    };
    let bad_mem = |op: &str| -> bool {
        if op.starts_with("st.") || op.starts_with("atom.") || op.starts_with("red.") || op.starts_with("cp.") || op == "call"
            || op.starts_with("call.") || op.starts_with("mbarrier") || op.starts_with("multimem") {
            return !(op.starts_with("st.shared") || op.starts_with("st.local") || op.starts_with("st.param"));
        }
        if op.starts_with("ld.") {
            return !(op.starts_with("ld.param") || op.starts_with("ld.shared") || op.starts_with("ld.local") || op.starts_with("ld.const")
                || op.starts_with("ld.global.nc.L1::no_allocate"));
        }
        false
    };
    // the body starts after the parameter list: the first line that is "{"
    let start = body.iter().position(|l| *l == "{").ok_or("no body")?;
    let mut seen = std::collections::HashSet::new();
    let mut todo = vec![start];
    while let Some(mut i) = todo.pop() {
        while i < body.len() {
            let l = body[i];
            if l.starts_with("griddepcontrol.wait") {
                break;
            }
            if let Some(lb) = label(l) {
                if !seen.insert(lb) {
                    break;
                }
                i += 1;
                continue;
            }
            if l.is_empty() || l.starts_with("//") {
                i += 1;
                continue;
            }
            let (pred, op) = op_of(l);
            if op.starts_with("ret") || op.starts_with("exit") {
                if pred {
                    i += 1;
                    continue;
                }
                break;
            }
            if op.starts_with("call") && l.contains("core9panicking") {
                break;
            }
            if bad_mem(&op) {
                return Err(format!("line {i} reached before a wait: {l}"));
            }
            if op.starts_with("bra") {
                let t = l.split_whitespace().last().unwrap_or("").trim_end_matches(';').to_string();
                let tp = *pos.get(&t).ok_or(format!("branch to unknown label {t}"))?;
                todo.push(tp);
                if !pred {
                    break;
                }
            }
            i += 1;
        }
    }
    Ok(w)
}

/// PDL (Q4_PDL): (1) the PTX rule for every kernel in PDL_KERNELS; (2) the harness sees PDL overlap at all (a kernel
/// with no wait reads the stale input, eager and in a graph); (3) the kernels with work before the wait (the GEMVs and
/// the drafter heads) behind a delay kernel that fills their input late: bits equal to PDL off, no early write;
/// (4) A B B A timing of a decode GEMV chain, eager and graphed: PDL off, on, on with an L2 prefetch of 2 / 4 / 8 steps.
fn check_pdl(q: &mut Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("pdl: PTX rule, harness, delayed-input bits, timing");
    for name in PDL_KERNELS {
        match pdl_scan(K_Q4F_PTX, name) {
            Ok(w) => println!("  ptx {name}: wait at line {w}, rule holds"),
            Err(e) => rep.flag(false, &format!("pdl ptx {name}: {e}")),
        }
    }
    let delay = q.module.function("q4f_pdl_delay")?;
    let bad = q.module.function("q4f_pdl_bad")?;
    const NS: u32 = 300_000;
    const GARB: u32 = 0x7fc0_dead;
    const SENT: u32 = 0x5a5a_5a5a;
    // (2) harness
    let nb = 4096usize;
    let good: Vec<u32> = (0..nb as u32).map(|i| i.wrapping_mul(2654435761)).collect();
    let gsrc = DeviceBuffer::from_slice(&good)?;
    let xb = DeviceBuffer::<u32>::zeroed(nb)?;
    let yb = DeviceBuffer::<u32>::zeroed(nb)?;
    let none = DeviceBuffer::<u32>::zeroed(1)?;
    for graph in [false, true] {
        s.memset_d32(xb.ptr(), GARB, nb)?;
        s.memset_d32(yb.ptr(), SENT, nb)?;
        let enq = |s: &Stream| -> Result<()> {
            unsafe {
                s.launch(&delay, 1u32, 256u32, 0, (xb.ptr(), gsrc.ptr(), nb as u32, none.ptr(), none.ptr(), 0u32, NS))?;
                s.launch_pdl(&bad, nb.div_ceil(256) as u32, 256u32, 0, (yb.ptr(), xb.ptr(), nb as u32))?;
            }
            Ok(())
        };
        if graph {
            s.sync()?;
            s.begin_capture()?;
            enq(s)?;
            let g = s.end_capture()?;
            g.launch(s)?;
        } else {
            enq(s)?;
        }
        s.sync()?;
        let y = yb.to_vec()?;
        let stale = y.iter().filter(|&&v| v == GARB).count();
        println!("  harness ({}): the no-wait kernel read {stale} of {nb} inputs before they were written", if graph { "graph" } else { "eager" });
        rep.flag(stale > 0, &format!("pdl harness ({}): no overlap seen, the delayed-input cases would prove nothing", if graph { "graph" } else { "eager" }));
    }
    // (3) delayed input: run `f` with PDL off (reference), then on behind q4f_pdl_delay with x garbage until the delay ends
    let case = |q: &Q4f, label: &str, xg: &DeviceBuffer<f32>, x: &DeviceBuffer<f32>, y: &DeviceBuffer<f32>, f: &dyn Fn(&Q4f) -> Result<()>,
                rep: &mut Report| -> Result<()> {
        let (nx, ny) = (x.len(), y.len());
        let snap = DeviceBuffer::<u32>::zeroed(ny)?;
        q.pdl.set(false);
        fe_cuda::memcpy_dtod(x.ptr(), xg.ptr(), nx * 4)?;
        s.memset_d32(y.ptr(), SENT, ny)?;
        f(q)?;
        s.sync()?;
        let r0 = y.to_vec()?;
        for graph in [false, true] {
            q.pdl.set(true);
            s.memset_d32(x.ptr(), GARB, nx)?;
            s.memset_d32(y.ptr(), SENT, ny)?;
            s.sync()?;
            let enq = |s: &Stream| -> Result<()> {
                unsafe { s.launch(&delay, 1u32, 256u32, 0, (x.ptr(), xg.ptr(), nx as u32, snap.ptr(), y.ptr(), ny as u32, NS))? };
                f(q)
            };
            if graph {
                s.begin_capture()?;
                enq(s)?;
                let g = s.end_capture()?;
                g.launch(s)?;
            } else {
                enq(s)?;
            }
            s.sync()?;
            q.pdl.set(false);
            let r1 = y.to_vec()?;
            let sn = snap.to_vec()?;
            let diff = r0.iter().zip(&r1).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let early = sn.iter().filter(|&&v| v != SENT).count();
            println!("  {label} ({}): {diff} of {ny} outputs differ from PDL off; {early} written before the input", if graph { "graph" } else { "eager" });
            rep.flag(diff == 0 && early == 0, &format!("pdl {label}: {diff} differ, {early} early writes"));
        }
        Ok(())
    };
    let k = 2048usize;
    for (n, rows, tc, ks, pf) in [(12352usize, 1usize, true, 0u32, 0u32), (12352, 16, true, 0, 4), (2048, 1, true, 0, 2), (1281, 3, true, 0, 8),
        (2048, 8, false, 0, 0), (512, 1, false, 0, 0)] {
        let wv = DeviceBuffer::from_slice(&rng.bf_vec(n * k, 0.02))?;
        let xg = up_f(&rng.f_vec(rows * k, 1.0))?;
        let x = DeviceBuffer::<f32>::zeroed(rows * k)?;
        let y = DeviceBuffer::<f32>::zeroed(rows * n)?;
        let _ = ks;
        for geo in if tc { vec![0usize, 1] } else { vec![0] } {
            q.tc_geom.set(geo);
            q.pdl_pf.set(pf);
            let tcmin = q.tc_min_n;
            // the FMA path: every n below tc_min_n
            q.tc_min_n = if tc { 0 } else { usize::MAX };
            let f = |q: &Q4f| -> Result<()> {
                unsafe { q.gemv(s, y.ptr(), n, x.ptr(), k, rows, k, &[(wv.ptr(), n)], ks_for(n, k), 1.0, Epi::Set) }
            };
            case(q, &format!("gemv n {n} rows {rows} {} geo {geo} pf {pf}", if tc { "tc" } else { "fma" }), &xg, &x, &y, &f, rep)?;
            q.tc_min_n = tcmin;
        }
        q.tc_geom.set(0);
        q.pdl_pf.set(0);
    }
    // drafter heads over 16384 rows: bf16 tc32, e4m3, NVFP4
    let (n, rows) = (16384usize, 14usize);
    let wv = DeviceBuffer::from_slice(&rng.bf_vec(n * k, 0.02))?;
    let (q8, s8) = (DeviceBuffer::<u8>::zeroed(n * k)?, DeviceBuffer::<f32>::zeroed(n)?);
    let (q4, b4, s4) = (DeviceBuffer::<u8>::zeroed(n * k / 2)?, DeviceBuffer::<u8>::zeroed(n * k / 16)?, DeviceBuffer::<f32>::zeroed(n)?);
    unsafe {
        q.f8_copy(s, q8.ptr(), s8.ptr(), wv.ptr(), n, k)?;
        q.f4_copy(s, q4.ptr(), b4.ptr(), s4.ptr(), wv.ptr(), n, k)?;
    }
    let xg = up_f(&rng.f_vec(rows * k, 1.0))?;
    let x = DeviceBuffer::<f32>::zeroed(rows * k)?;
    let y = DeviceBuffer::<f32>::zeroed(rows * n)?;
    case(q, "head tc32", &xg, &x, &y, &|q: &Q4f| unsafe { q.head_gemv(s, y.ptr(), n, x.ptr(), k, rows, k, wv.ptr(), n, 1.0, None) }, rep)?;
    case(q, "head e4m3", &xg, &x, &y, &|q: &Q4f| unsafe { q.head_gemv(s, y.ptr(), n, x.ptr(), k, rows, k, q8.ptr(), n, 1.0, Some(s8.ptr())) }, rep)?;
    case(q, "head nvfp4", &xg, &x, &y, &|q: &Q4f| unsafe {
        q.head_gemv_f4(s, y.ptr(), n, x.ptr(), k, rows, k, q4.ptr(), b4.ptr(), s4.ptr(), n, 1.0) }, rep)?;
    drop((wv, q8, s8, q4, b4, s4));
    // (3b) the hc front + upmix16 (f32 residual) behind the delay kernel, early weights off / on, rows 1 and 16
    q.hc_bf16.set(false);
    q.res_bf16.set(false);
    q.hc_front_on.set(true);
    let wsb = Ws::new()?;
    let dn = DeviceBuffer::from_slice(&rng.f_vec(HCD, 1.0))?;
    let dd = DeviceBuffer::from_slice(&rng.bf_vec(LOWRANK * HCD, 0.02))?;
    let du = DeviceBuffer::from_slice(&rng.bf_vec(HCD * LOWRANK, 0.1))?;
    let di = DeviceBuffer::from_slice(&rng.bf_vec(HC * HCD, 0.02))?;
    let hc = HcW { norm: dn.ptr(), down: dd.ptr(), up: du.ptr(), inject: di.ptr() };
    for rows in [1usize, 16] {
        let rg = up_f(&rng.f_vec(rows * HCD, 3.0))?;
        let rx = DeviceBuffer::<f32>::zeroed(rows * HCD)?;
        let mixed = DeviceBuffer::<f32>::zeroed(rows * D)?;
        let dinj = DeviceBuffer::<f32>::zeroed(MAXROWS * HC)?;
        for (early, deep) in [(false, false), (true, false), (false, true), (true, true)] {
            q.pdl_hc.set(early);
            q.hc_deep.set(deep);
            let f = |q: &Q4f| -> Result<()> {
                unsafe { q.hc_mix_inj(s, &wsb, &hc, rx.ptr(), mixed.ptr(), D, rows, 1e-6, dinj.ptr(), HC)? };
                Ok(())
            };
            case(q, &format!("hc front + upmix16 rows {rows} early weights {early} deep {deep}"), &rg, &rx, &mixed, &f, rep)?;
        }
    }
    q.pdl_hc.set(true);
    q.hc_deep.set(false);
    // (3c) a stream join: the input written late on another stream, joined by an event wait; the GEMV after the join
    // must not take PDL (fe-cuda launches it as an ordinary launch) and its bits equal PDL off
    {
        let (n, rows) = (2048usize, 4usize);
        let wv = DeviceBuffer::from_slice(&rng.bf_vec(n * k, 0.02))?;
        let xg = up_f(&rng.f_vec(rows * k, 1.0))?;
        let x = DeviceBuffer::<f32>::zeroed(rows * k)?;
        let y = DeviceBuffer::<f32>::zeroed(rows * n)?;
        let s2 = Stream::new()?;
        let ev = fe_cuda::Event::new_no_timing()?;
        q.pdl.set(false);
        fe_cuda::memcpy_dtod(x.ptr(), xg.ptr(), rows * k * 4)?;
        unsafe { q.gemv(s, y.ptr(), n, x.ptr(), k, rows, k, &[(wv.ptr(), n)], ks_for(n, k), 1.0, Epi::Set)? };
        s.sync()?;
        let r0 = y.to_vec()?;
        q.pdl.set(true);
        s.memset_d32(x.ptr(), GARB, rows * k)?;
        s.memset_d32(y.ptr(), SENT, rows * n)?;
        s.sync()?;
        let plain0 = s.pdl_plain();
        unsafe {
            // a kernel on s first, so only the join stands between it and the GEMV
            s.launch(&delay, 1u32, 256u32, 0, (none.ptr(), none.ptr(), 0u32, none.ptr(), none.ptr(), 0u32, 1000u32))?;
            s2.launch(&delay, 1u32, 256u32, 0, (x.ptr(), xg.ptr(), (rows * k) as u32, none.ptr(), none.ptr(), 0u32, NS))?;
            s2.record(&ev)?;
            s.wait(&ev)?;
            q.gemv(s, y.ptr(), n, x.ptr(), k, rows, k, &[(wv.ptr(), n)], ks_for(n, k), 1.0, Epi::Set)?;
        }
        s.sync()?;
        s2.sync()?;
        q.pdl.set(false);
        let r1 = y.to_vec()?;
        let diff = r0.iter().zip(&r1).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let plain = s.pdl_plain() - plain0;
        println!("  stream join: {diff} of {} outputs differ from PDL off; {plain} PDL launch(es) after the join ran as ordinary launches", r1.len());
        rep.flag(diff == 0 && plain == 1, &format!("pdl stream join: {diff} differ, {plain} ordinary launches (want 1)"));
    }
    // (4) timing: a decode-layer chain (hc front + upmix16, GDN in_proj, out_proj, hc front + upmix16, router + shared
    // g/u, shared down) over 2 weight sets x 20, eager and graphed: PDL off; on (no prefetch, hc early off); prefetch 4;
    // prefetch 4 + hc early; prefetch 8 + hc early
    let shapes = [(12352usize, 2048usize), (2048, 4096), (1281, 2048), (2048, 512)];
    let mut gw = Vec::new();
    let mut hws = Vec::new();
    for _ in 0..2 {
        for &(n, kk) in &shapes {
            gw.push((DeviceBuffer::from_slice(&rng.bf_vec(n * kk, 0.02))?, n, kk));
        }
        let mut h2 = Vec::new();
        for _ in 0..2 {
            h2.push((DeviceBuffer::from_slice(&rng.bf_vec(LOWRANK * HCD, 0.02))?, DeviceBuffer::from_slice(&rng.bf_vec(HCD * LOWRANK, 0.1))?,
                DeviceBuffer::from_slice(&rng.bf_vec(HC * HCD, 0.02))?));
        }
        hws.push(h2);
    }
    let it = 20usize;
    let bytes: usize = it * (gw.iter().map(|w| w.1 * w.2 * 2).sum::<usize>() / 2 + 2 * (2 * LOWRANK * HCD + HC * HCD) * 2);
    let xa = up_f(&rng.f_vec(16 * 4096, 1.0))?;
    let ya = DeviceBuffer::<f32>::zeroed(16 * 12352)?;
    let rres = up_f(&rng.f_vec(16 * HCD, 3.0))?;
    let mixed = DeviceBuffer::<f32>::zeroed(16 * D)?;
    let dinj = DeviceBuffer::<f32>::zeroed(MAXROWS * HC)?;
    for rows in [1usize, 4] {
        let run = |q: &Q4f, s: &Stream| -> Result<()> {
            for i in 0..it {
                let set = i % 2;
                for (h, (a, b, c)) in hws[set].iter().enumerate() {
                    let hc = HcW { norm: dn.ptr(), down: a.ptr(), up: b.ptr(), inject: c.ptr() };
                    unsafe { q.hc_mix_inj(s, &wsb, &hc, rres.ptr(), mixed.ptr(), D, rows, 1e-6, dinj.ptr(), HC)? };
                    for (w, n, kk) in &gw[set * 4 + 2 * h..set * 4 + 2 * h + 2] {
                        unsafe { q.gemv(s, ya.ptr(), *n, xa.ptr(), *kk, rows, *kk, &[(w.ptr(), *n)], ks_for(*n, *kk), 1.0, Epi::Set)? };
                    }
                }
            }
            Ok(())
        };
        // (pdl, pf, early hc weights, Q4F_HC_DEEP)
        let arms: [(bool, u32, bool, bool); 7] = [(false, 0, false, false), (true, 0, false, false), (true, 4, false, false),
            (true, 4, true, false), (true, 8, true, false), (false, 0, false, true), (true, 4, true, true)];
        for graph in [false, true] {
            let mut gs = Vec::new();
            for &(on, pf, he, dp) in &arms {
                q.pdl.set(on);
                q.pdl_pf.set(pf);
                q.pdl_hc.set(he);
                q.hc_deep.set(dp);
                if graph {
                    s.sync()?;
                    s.begin_capture()?;
                    run(q, s)?;
                    gs.push(Some(s.end_capture()?));
                } else {
                    gs.push(None);
                }
            }
            let mut res = vec![Vec::new(); arms.len()];
            let order: Vec<usize> = (0..arms.len()).chain((0..arms.len()).rev()).chain(0..arms.len()).chain((0..arms.len()).rev()).collect();
            for &a in &order {
                q.pdl.set(arms[a].0);
                q.pdl_pf.set(arms[a].1);
                q.pdl_hc.set(arms[a].2);
                q.hc_deep.set(arms[a].3);
                let ms = timed(s, 1, |_| match &gs[a] {
                    Some(g) => Ok(g.launch(s)?),
                    None => run(q, s),
                })?;
                res[a].push(ms * 1000.0);
            }
            q.pdl.set(false);
            q.pdl_pf.set(0);
            q.pdl_hc.set(true);
            q.hc_deep.set(false);
            let mut line = format!("  chain rows {rows} {} ({it} layers, {:.0} MB), us [min med max]:", if graph { "graph" } else { "eager" },
                bytes as f64 / 1e6);
            let base = {
                let mut v = res[0].clone();
                v.sort_by(|x, y| x.partial_cmp(y).unwrap());
                v[v.len() / 2]
            };
            for (a, &(on, pf, he, dp)) in arms.iter().enumerate() {
                let mut v = res[a].clone();
                v.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let med = v[v.len() / 2];
                line += &format!(" {}: [{:.0} {:.0} {:.0}] {:+.1}%;", format!("{}{}", if on { format!("pdl pf{pf} hc{}", he as u8) } else { "off".into() }, if dp { " deep" } else { "" }), v[0], med,
                    v[v.len() - 1], (base / med - 1.0) * 100.0);
            }
            println!("{line}");
        }
    }
    Ok(())
}

/// Exact e4m3 byte -> f64 (host side of tcx.rs e4m3f).
fn e4m3_f64(b: u8) -> f64 {
    let e = ((b >> 3) & 15) as i32;
    let m = (b & 7) as f64;
    let v = if e == 0 { m * 2f64.powi(-9) } else { (8.0 + m) * 2f64.powi(e - 10) };
    if b & 0x80 != 0 { -v } else { v }
}

/// The bf16 lm_head [n][k] of a safetensors checkpoint (model.safetensors.index.json names its file).
fn read_lm_head(dir: &str) -> Result<(Vec<u16>, usize, usize)> {
    let idx = std::fs::read_to_string(format!("{dir}/model.safetensors.index.json"))?;
    let key = "\"lm_head.weight\"";
    let a = idx.find(key).ok_or_else(|| anyhow::anyhow!("no lm_head.weight in the index"))? + key.len();
    let f = idx[a..].split('"').nth(1).unwrap().to_string();
    use std::io::{Read, Seek, SeekFrom};
    let mut fh = std::fs::File::open(format!("{dir}/{f}"))?;
    let mut l8 = [0u8; 8];
    fh.read_exact(&mut l8)?;
    let hl = u64::from_le_bytes(l8) as usize;
    let mut hb = vec![0u8; hl];
    fh.read_exact(&mut hb)?;
    let h = String::from_utf8_lossy(&hb).to_string();
    let a = h.find(key).ok_or_else(|| anyhow::anyhow!("no lm_head.weight in {f}"))?;
    let e = &h[a..a + h[a..].find('}').unwrap()];
    ensure!(e.contains("BF16"), "lm_head is not bf16: {e}");
    let num = |k: &str| -> Vec<usize> {
        let b = e.find(k).unwrap() + k.len();
        let b = b + e[b..].find('[').unwrap() + 1;
        let c = b + e[b..].find(']').unwrap();
        e[b..c].split(',').map(|v| v.trim().parse().unwrap()).collect()
    };
    let (sh, off) = (num("\"shape\""), num("\"data_offsets\""));
    let (n, k) = (sh[0], sh[1]);
    ensure!(off[1] - off[0] == n * k * 2, "lm_head size");
    fh.seek(SeekFrom::Start((8 + hl + off[0]) as u64))?;
    let mut raw = vec![0u8; n * k * 2];
    fh.read_exact(&mut raw)?;
    Ok((raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), n, k))
}

/// Real lm_head inputs: every *-final_mixed-L-1.f32 tap (q4-run taps, [rows][k] f32) of a taps folder, in file order.
fn read_taps(dir: &str, k: usize) -> Result<Vec<f32>> {
    let mut fs: Vec<String> = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with("-final_mixed-L-1.f32")).collect();
    fs.sort();
    let mut v = vec![];
    for f in fs {
        let b = std::fs::read(format!("{dir}/{f}"))?;
        ensure!(b.len() % (4 * k) == 0, "tap {f}: {} bytes", b.len());
        v.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    Ok(v)
}

/// Screen against full head on the h rows dx[0..nr): steps of `rows` consecutive rows. Returns (rows, wrong certified
/// ids, not certified, candidate counts, candidate values not bit-equal, full argmax missing from the candidates).
#[allow(clippy::too_many_arguments)]
fn screen_vs_full(q: &Q4f, s: &Stream, ls: &LmScreen, dw: DevPtr, dx: DevPtr, nr: usize, rows: usize, max_steps: usize)
    -> Result<(usize, usize, usize, Vec<usize>, usize, usize)> {
    let (n, k, cap) = (ls.n, ls.k, ls.cap);
    let dy = DeviceBuffer::<f32>::zeroed(rows * n)?;
    let sb = DeviceBuffer::<f32>::zeroed(rows * n)?;
    let (pv, pi) = (DeviceBuffer::<f32>::zeroed(256 + rows)?, DeviceBuffer::<u32>::zeroed(256 + rows)?);
    let idf = DeviceBuffer::<u32>::zeroed(rows)?;
    let (dcand, _, dex) = ls.scratch();
    let (mut total, mut wrong, mut unc, mut gbad, mut miss) = (0, 0, 0, 0, 0);
    let mut counts = vec![];
    let steps = (nr / rows).min(max_steps);
    let stride = (nr / rows) / steps.max(1);
    for st in 0..steps {
        let r0 = st * stride * rows;
        let xr = dx.add::<f32>(r0 * k);
        unsafe {
            q.gemv(s, dy.ptr(), n, xr, k, rows, k, &[(dw, n)], ks_for(n, k), 1.0, Epi::Set)?;
            q.argmax(s, idf.ptr(), dy.ptr(), n, n, rows, Q4f::argmax_parts(rows, n), pv.ptr(), pi.ptr())?;
            ls.run(q, s, xr, k, rows, dw, sb.ptr())?;
        }
        s.sync()?;
        let want = idf.to_vec()?;
        let mut got = vec![0u32; rows + 2];
        fe_cuda::memcpy_dtoh(&mut got, ls.ids.ptr())?;
        let cnt = got[rows] as usize;
        counts.push(cnt);
        if got[rows + 1] == 0 && cnt <= cap {
            let y = dy.to_vec()?;
            let mut cand = vec![0u32; cnt];
            fe_cuda::memcpy_dtoh(&mut cand, dcand)?;
            let mut ex = vec![0f32; rows * cap];
            fe_cuda::memcpy_dtoh(&mut ex, dex)?;
            for r in 0..rows {
                for j in 0..cnt {
                    if ex[r * cap + j].to_bits() != y[r * n + cand[j] as usize].to_bits() {
                        gbad += 1;
                    }
                }
                if ls.fault == 1.0 && !cand.contains(&want[r]) {
                    miss += 1;
                }
            }
        }
        for r in 0..rows {
            total += 1;
            if got[r] == u32::MAX {
                unc += 1;
            } else if got[r] != want[r] {
                wrong += 1;
            }
        }
    }
    Ok((total, wrong, unc, counts, gbad, miss))
}

fn pct(v: &mut [usize], f: f64) -> usize {
    v.sort_unstable();
    if v.is_empty() { 0 } else { v[((v.len() - 1) as f64 * f).round() as usize] }
}

/// The certified lm_head screen (fe_q4f::LmScreen, kernels/k-q4f/src/lms.rs) against the full head (q4f_gemv_tc +
/// q4f_argmax).
/// Synthetic weights (n 248320 / 2048 / 1024: gather ks 1 / 4 / 8): the gather pass is bit-equal to q4f_gemv_tc for
/// host candidate lists (repeats, first / last id) at 1..32 rows; the bound holds on the f64 truth with room (and the
/// accumulation errors against c); at n 2048 / 1024 every id equals the full head's and planted exact ties go to the
/// lowest id. (Random rows at the full vocabulary are too flat for a screen: there only the gather and the bound.)
/// Real: the model's bf16 lm_head (Q4F_LMS_MODEL) and real lm_head inputs (q4-run final_mixed taps, Q4F_LMS_TAPS =
/// comma list of folders): ids equal at 1 / 8 / 32 rows a step, candidates' exact values bit-equal, the full argmax
/// always a candidate, candidate counts and the not-certified rate; the planted fault (bound x 0.01) must give wrong
/// ids (RED); timings.
fn check_lmscreen(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    println!("lm screen: q4f_lms_* against q4f_gemv_tc + q4f_argmax");
    let k = 2048usize;
    let cap = 4096usize;
    let mr = 32usize;
    for &n in &[248320usize, 2048, 1024] {
        let mut w = rng.bf_vec(n * k, 0.05);
        let mut x = rng.f_vec(mr * k, 1.0);
        for r in 0..mr {
            x[r * k + (r * 37) % k] *= 20.0;
        }
        // half the rows: a planted winner, every other one copied to a second id (exact ties)
        let mut ties = vec![];
        for r in (0..mr).step_by(2) {
            let win = (r * 7919 + 101) % n;
            for j in 0..k {
                w[win * k + j] = to_bf(bf(w[win * k + j]) + 0.004 * x[r * k + j]);
            }
            if r % 4 == 0 {
                let other = (win + n / 3) % n;
                let row: Vec<u16> = w[win * k..(win + 1) * k].to_vec();
                w[other * k..(other + 1) * k].copy_from_slice(&row);
                ties.push((r, win.min(other), win.max(other)));
            }
        }
        let dw = DeviceBuffer::from_slice(&w)?;
        let dx = DeviceBuffer::from_slice(&x)?;
        let dy = DeviceBuffer::<f32>::zeroed(mr * n)?;
        let sb = DeviceBuffer::<f32>::zeroed(mr * n)?;
        let ls = LmScreen::new(q, s, dw.ptr(), n, k, cap, 1.0)?;
        let (dcand, dcnt, dex) = ls.scratch();
        unsafe { q.gemv(s, dy.ptr(), n, dx.ptr(), k, mr, k, &[(dw.ptr(), n)], ks_for(n, k), 1.0, Epi::Set)? };
        s.sync()?;
        let y = dy.to_vec()?;
        let mut ok = true;
        for &rows in &[1usize, 3, 8, 16, 17, 32] {
            let mut list: Vec<u32> = (0..cap).map(|_| (rng.next() % n as u64) as u32).collect();
            list[0] = 0;
            list[1] = (n - 1) as u32;
            list[2] = list[3];
            let len = if rows == 17 { cap - 5 } else { cap };
            fe_cuda::memcpy_htod(dcand, &list)?;
            fe_cuda::memcpy_htod(dcnt, &[len as u32, 0u32])?;
            unsafe { ls.gather(q, s, dx.ptr(), k, rows, dw.ptr())? };
            s.sync()?;
            let mut ex = vec![0f32; mr * cap];
            fe_cuda::memcpy_dtoh(&mut ex, dex)?;
            let bad = (0..rows).map(|r| (0..len).filter(|&j| ex[r * cap + j].to_bits() != y[r * n + list[j] as usize].to_bits()).count())
                .sum::<usize>();
            if bad > 0 {
                ok = false;
                println!("  gather n {n} rows {rows}: {bad} values differ from q4f_gemv_tc");
            }
        }
        rep.flag(ok, "lm screen gather == q4f_gemv_tc bit for bit");
        println!("  synthetic n {n}: gather (ks {}) at rows 1..32, {cap} listed columns with repeats: {}", ls.ks,
            if ok { "bit-equal to q4f_gemv_tc" } else { "DIFFERS" });
        if n < 100_000 {
            for &rows in &[1usize, 8, 32] {
                let (t, wr, unc, mut c, gb, miss) = screen_vs_full(q, s, &ls, dw.ptr(), dx.ptr(), mr, rows, 64)?;
                rep.flag(wr == 0 && gb == 0 && miss == 0, "lm screen ids / values (synthetic)");
                println!("  synthetic n {n} rows {rows}: {t} rows, {wr} wrong, {unc} not certified, candidates median {} max {}",
                    pct(&mut c, 0.5), pct(&mut c, 1.0));
            }
            let idf = DeviceBuffer::<u32>::zeroed(mr)?;
            let (pv, pi) = (DeviceBuffer::<f32>::zeroed(256 + mr)?, DeviceBuffer::<u32>::zeroed(256 + mr)?);
            unsafe { q.argmax(s, idf.ptr(), dy.ptr(), n, n, mr, Q4f::argmax_parts(mr, n), pv.ptr(), pi.ptr())? };
            s.sync()?;
            let want = idf.to_vec()?;
            let tb = ties.iter().filter(|&&(r, _, b)| want[r] as usize == b).count();
            rep.flag(tb == 0, "planted ties: lowest id");
        }
        // the bound on the f64 truth: 8 rows, 8192 sampled columns
        let rows = 8usize;
        unsafe { ls.run(q, s, dx.ptr(), k, rows, dw.ptr(), sb.ptr())? };
        s.sync()?;
        let (et, ep, slack, viol) = bound_truth(&ls, &w, &x, &y, &sb.to_vec()?, rows, rng)?;
        println!("  synthetic n {n} bound: max |exact - W.h| / (|W| |h|) = {et:.2e}, max |s - Q.h| / (|Q| |h|) = {ep:.2e} \
            (c = {:.2e}); max |exact - s| / bound = {slack:.3}, {viol} violations", LMS_C);
        rep.flag(viol == 0, "lm screen bound violated");
        rep.flag(et.max(ep) * 8.0 <= LMS_C as f64, "lm screen accumulation error within c / 8");
    }
    // real weights and real lm_head inputs
    let model = std::env::var("Q4F_LMS_MODEL").unwrap_or_else(|_| "/var/tmp/models/Qwen4-35B-A3B-NVFP4".into());
    let taps = std::env::var("Q4F_LMS_TAPS")
        .map_err(|_| anyhow::anyhow!("lmscreen: set Q4F_LMS_TAPS to the q4-run final_mixed tap folders, comma-separated"))?;
    let (w, n, kk) = read_lm_head(&model)?;
    ensure!(kk == k, "lm_head k {kk}");
    let dw = DeviceBuffer::from_slice(&w)?;
    let mut ls = LmScreen::new(q, s, dw.ptr(), n, k, cap, 1.0)?;
    println!("  real lm_head {n} x {k} from {model}: e4m3 copy, gather ks {}", ls.ks);
    let mut caught = 0;
    for tdir in taps.split(',') {
        let h = read_taps(tdir, k)?;
        let nr = h.len() / k;
        let dx = DeviceBuffer::from_slice(&h)?;
        let name = tdir.rsplit('/').next().unwrap_or(tdir);
        for &rows in &[1usize, 8, 32] {
            ls.fault = 1.0;
            let (t, wr, unc, mut c, gb, miss) = screen_vs_full(q, s, &ls, dw.ptr(), dx.ptr(), nr, rows, 400)?;
            rep.flag(wr == 0 && gb == 0 && miss == 0, "lm screen ids / values (real)");
            println!("  real {name} ({nr} rows) {rows} a step: {t} rows, {wr} wrong, {unc} not certified ({:.2}%), candidates a step \
                median {} p90 {} p99 {} max {}, values {}{}", 100.0 * unc as f64 / t as f64, pct(&mut c, 0.5), pct(&mut c, 0.9),
                pct(&mut c, 0.99), pct(&mut c, 1.0), if gb == 0 { "bit-equal" } else { "DIFFER" },
                if miss > 0 { format!(", full argmax missing {miss}") } else { String::new() });
            ls.fault = 0.01;
            let (t, wr, unc, _, _, _) = screen_vs_full(q, s, &ls, dw.ptr(), dx.ptr(), nr, rows, 400)?;
            caught += wr;
            println!("    PLANTED FAULT bound x 0.01: {wr} wrong ids of {t} ({unc} not certified)");
            ls.fault = 1.0;
        }
        if name.ends_with('D') {
            let rows = 8usize;
            let sb = DeviceBuffer::<f32>::zeroed(rows * n)?;
            let dy = DeviceBuffer::<f32>::zeroed(rows * n)?;
            unsafe {
                q.gemv(s, dy.ptr(), n, dx.ptr(), k, rows, k, &[(dw.ptr(), n)], ks_for(n, k), 1.0, Epi::Set)?;
                ls.run(q, s, dx.ptr(), k, rows, dw.ptr(), sb.ptr())?;
            }
            s.sync()?;
            let (et, ep, slack, viol) = bound_truth(&ls, &w, &h, &dy.to_vec()?, &sb.to_vec()?, rows, rng)?;
            println!("  real {name} bound: max |exact - W.h| / (|W| |h|) = {et:.2e}, max |s - Q.h| / (|Q| |h|) = {ep:.2e}; \
                max |exact - s| / bound = {slack:.3}, {viol} violations");
            rep.flag(viol == 0, "lm screen bound violated (real)");
            for &r in &[1usize, 8, 32] {
                let it = 50;
                let y2 = DeviceBuffer::<f32>::zeroed(r * n)?;
                let s2 = DeviceBuffer::<f32>::zeroed(r * n)?;
                let idf = DeviceBuffer::<u32>::zeroed(r)?;
                let (pv, pi) = (DeviceBuffer::<f32>::zeroed(256 + r)?, DeviceBuffer::<u32>::zeroed(256 + r)?);
                let full = timed(s, it, |_| unsafe {
                    q.gemv(s, y2.ptr(), n, dx.ptr(), k, r, k, &[(dw.ptr(), n)], ks_for(n, k), 1.0, Epi::Set)?;
                    q.argmax(s, idf.ptr(), y2.ptr(), n, n, r, Q4f::argmax_parts(r, n), pv.ptr(), pi.ptr())
                })? / it as f64;
                let scr = timed(s, it, |_| unsafe { ls.run(q, s, dx.ptr(), k, r, dw.ptr(), s2.ptr()) })? / it as f64;
                println!("  timing real rows {r}: full head + argmax {full:.3} ms, screen {scr:.3} ms");
            }
        }
    }
    rep.flag(caught > 0, "lm screen planted fault (bound x 0.01) NOT-RED");
    println!("  PLANTED FAULT bound x 0.01 on real inputs: {caught} wrong ids -> {}", if caught > 0 { "RED (caught)" } else { "NOT-RED" });
    Ok(())
}

/// The bound on the f64 truth over `rows` rows of x and 8192 sampled columns: max relative accumulation errors of the
/// two GEMVs, max |exact - s| / (R hn) and the violations.
fn bound_truth(ls: &LmScreen, w: &[u16], x: &[f32], y: &[f32], sv: &[f32], rows: usize, rng: &mut Rng) -> Result<(f64, f64, f64, usize)> {
    let (n, k) = (ls.n, ls.k);
    let q8 = ls.q8.to_vec()?;
    let qs = ls.qs.to_vec()?;
    let rr = ls.rr.to_vec()?;
    let (mut et, mut ep, mut slack, mut viol) = (0f64, 0f64, 0f64, 0usize);
    let cols: Vec<usize> = (0..8192.min(n)).map(|i| if n <= 8192 { i } else { (rng.next() % n as u64) as usize }).collect();
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let hn = xr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        for &i in &cols {
            let (mut t, mut p, mut wn, mut qn) = (0f64, 0f64, 0f64, 0f64);
            for j in 0..k {
                let wv = bf(w[i * k + j]) as f64;
                let qv = e4m3_f64(q8[i * k + j]) * qs[i] as f64;
                t += wv * xr[j] as f64;
                p += qv * xr[j] as f64;
                wn += wv * wv;
                qn += qv * qv;
            }
            let (wn, qn) = (wn.sqrt(), qn.sqrt());
            let (yv, s) = (y[r * n + i] as f64, sv[r * n + i] as f64);
            et = et.max((yv - t).abs() / (wn * hn).max(1e-300));
            ep = ep.max((s - p).abs() / (qn * hn).max(1e-300));
            let b = rr[i] as f64 * hn;
            if (yv - s).abs() > b {
                viol += 1;
            }
            slack = slack.max((yv - s).abs() / b);
        }
    }
    Ok((et, ep, slack, viol))
}

/// One arm of `moek`: a name and the Q4f decode-MoE switches it sets.
fn moek_arm(q: &Q4f, name: &str) -> Result<()> {
    // served defaults first
    q.moe_tail_on.set(true);
    q.moe_tail_rows.set(4);
    q.moe_group.set(false);
    q.lg_route_on.set(false);
    q.moe_gur.set(false);
    q.moe_dnr.set(false);
    q.moe_rg.set(4);
    q.moe_gush.set(false);
    q.moe_plant.set(false);
    q.moe_plant_drop.set(false);
    q.moe_dnrc.set(false);
    q.moe_gup.set(false);
    q.moe_dnp.set(false);
    q.moe_pnb.set(48);
    q.moe_rpf.set(0);
    q.moe_dpf.set(0);
    q.moe_drev.set(false);
    q.moe_skip.set(0);
    q.moe_xqd.set(false);
    q.moe_spk.set(false);
    q.moe_dnsh.set(false);
    q.moe_sgu.set(false);
    q.moe_greg.set(0);
    q.moe_dreg.set(0);
    q.moe_dnrc_rows.set(1);
    for part in name.split('+') {
        match part {
            "base" => {}
            "tail0" => q.moe_tail_on.set(false),
            "tail8" => q.moe_tail_rows.set(8),
            "group" => q.moe_group.set(true),
            "gur" => q.moe_gur.set(true),
            "dnr" => q.moe_dnr.set(true),
            "gush" => q.moe_gush.set(true),
            "plant" => q.moe_plant.set(true),
            "plant2" => q.moe_plant_drop.set(true),
            "dnrc" => q.moe_dnrc.set(true),
            "gup" => q.moe_gup.set(true),
            "dnp" => q.moe_dnp.set(true),
            "drev" => q.moe_drev.set(true),
            "xqd" => q.moe_xqd.set(true),
            "spk" => q.moe_spk.set(true),
            "dnsh" => q.moe_dnsh.set(true),
            "sgu" => q.moe_sgu.set(true),
            // the new served defaults (Q4f::new without env)
            "dflt" => {
                for c in [&q.moe_gur, &q.moe_dnr, &q.moe_sgu, &q.moe_spk, &q.moe_xqd, &q.moe_dnrc] {
                    c.set(true);
                }
            }
            other if other.starts_with("dr") && other[2..].parse::<u32>().is_ok() => q.moe_dnrc_rows.set(other[2..].parse()?),
            other if other.starts_with("greg") => q.moe_greg.set(other[4..].parse()?),
            other if other.starts_with("dreg") => q.moe_dreg.set(other[4..].parse()?),
            other if other.starts_with("skip") => q.moe_skip.set(other[4..].parse()?),
            other if other.starts_with("rpf") => q.moe_rpf.set(other[3..].parse()?),
            other if other.starts_with("dpf") => q.moe_dpf.set(other[3..].parse()?),
            other if other.starts_with("nb") => q.moe_pnb.set(other[2..].parse()?),
            other if other.starts_with("rg") => q.moe_rg.set(other[2..].parse()?),
            other => anyhow::bail!("moek: unknown arm part {other}"),
        }
    }
    Ok(())
}

/// `q4f-check moek`: the decode MoE block (q.moe) on the real routing of the profiling run replies, in 40-layer chains.
/// Q4F_MOEK_ROUTE: folder with route-{D,C,E}.bin (u32 T, then i32 [40][T][8]: the tapped top-8 of every MoE layer and
/// reply row). Each chain layer gets its own router whose logits put the tapped experts on top for one-hot x rows
/// (x[row] = e_(set * 256 + t)), so the route kernel picks exactly the tapped experts; 4 random expert weight sets
/// rotate (1.8 GB, no L2 reuse between layers). Served switches: hc_bf16, bf16 streams, sact_dec, PDL (env Q4_PDL).
/// Configs = lanes of (set, rows): D1, D4, D8, C5, D8C8 (16 rows), D8C8E8D8 (32 rows).
/// Bits: every arm (Q4F_MOEK_ARMS, default "base,tail0") against the first: per layer routed sum and block out (taps),
/// a and y, and the final streams, all bitwise. Timing (Q4F_MOEK_REPS, default 6): graphed chains, 8 windows a config,
/// arms forward then backward each rep; per-chain us (median, min, max) and GB/s on the unique expert bytes + dense.
fn bench_moek(q: &Q4f, s: &Stream, rng: &mut Rng, rep: &mut Report) -> Result<()> {
    const NL: usize = 40;
    const NSET: usize = 4;
    const EXB: f64 = (1024 * (1024 + 128) + 2048 * (256 + 32)) as f64;
    const DENSE: f64 = ((LG_COLS * D + D * F) * 2) as f64;
    let dir = std::env::var("Q4F_MOEK_ROUTE")
        .map_err(|_| anyhow::anyhow!("moek: set Q4F_MOEK_ROUTE to the folder holding route-D.bin, route-C.bin, route-E.bin"))?;
    let mut routes: Vec<(usize, Vec<i32>)> = vec![];
    for set in ["D", "C", "E"] {
        let b = std::fs::read(format!("{dir}/route-{set}.bin"))?;
        let t = u32::from_le_bytes(b[0..4].try_into()?) as usize;
        let v: Vec<i32> = b[4..].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        ensure!(v.len() == NL * t * TOPK, "route-{set}: {} values", v.len());
        routes.push((t, v));
    }
    let arms: Vec<String> = std::env::var("Q4F_MOEK_ARMS").unwrap_or_else(|_| "base,tail0".into()).split(',').map(String::from).collect();
    let reps: usize = std::env::var("Q4F_MOEK_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    let only: Option<String> = std::env::var("Q4F_MOEK_CONFIGS").ok();
    let bitsonly = std::env::var("Q4F_MOEK_BITS_ONLY").map(|v| v == "1").unwrap_or(false);
    println!("moek: arms {arms:?}, {reps} reps, PDL {}", q.pdl.get());
    // expert weights: NSET random layers
    let lys: Vec<Layer> = (0..NSET).map(|_| make_layer(q, s, rng)).collect::<Result<_>>()?;
    // block scales over ~10 binades (make_layer: one binade): partial sums of the K blocks are then inexact in f32,
    // so a changed summation order shows in the bits (with one binade every order gave the same bits)
    for ly in &lys {
        let wide = |rng: &mut Rng, n: usize| -> Vec<u8> {
            (0..n).map(|_| refs::f32_to_e4m3((1.0 + rng.unif().abs()) * (2.0f32).powi((rng.unif() * 5.0) as i32 - 3))).collect()
        };
        let gs = wide(rng, E * 1024 * 128);
        let ds = wide(rng, E * 2048 * 32);
        unsafe {
            s.memcpy_htod(ly.dev[1].ptr(), &gs)?;
            s.memcpy_htod(ly.dev[3].ptr(), &ds)?;
        }
    }
    // per chain layer router: column set * 256 + t holds token t's logits
    let mut routers: Vec<DeviceBuffer<u16>> = vec![];
    for l in 0..NL {
        let mut w = vec![0u16; E * D];
        for e in 0..E {
            for k in 0..768 {
                w[e * D + k] = to_bf(-4.0);
            }
        }
        for (si, (t, v)) in routes.iter().enumerate() {
            for tok in 0..*t {
                for k in 0..TOPK {
                    let e = v[(l * t + tok) * TOPK + k] as usize;
                    w[e * D + si * 256 + tok] = to_bf(4.0 - 0.25 * k as f32);
                }
            }
        }
        routers.push(DeviceBuffer::from_slice(&w)?);
    }
    let ws = Ws::new()?;
    let lo = rng.f_vec(MAXROWS * LO_LD, 2.0);
    unsafe { s.memcpy_htod(ws.lo.ptr(), &lo)? };
    let res0: Vec<f32> = rng.f_vec(MAXROWS * HCD, 3.0).iter().map(|&v| refs::rb(v)).collect();
    let saved = (q.hc_bf16.get(), q.res_bf16.get(), q.sact_dec.get());
    q.hc_bf16.set(true);
    q.res_bf16.set(true);
    q.sact_dec.set(true);
    let configs: Vec<(&str, Vec<(usize, usize)>)> = vec![
        ("D1", vec![(0, 1)]), ("D4", vec![(0, 4)]), ("D8", vec![(0, 8)]), ("C5", vec![(1, 5)]),
        ("D8C8", vec![(0, 8), (1, 8)]), ("D8C8E8D8", vec![(0, 8), (1, 8), (2, 8), (0, 8)]),
    ];
    const NW: usize = 8;
    for (cname, lanes) in &configs {
        if let Some(o) = &only {
            if !o.split(',').any(|c| c == *cname) {
                continue;
            }
        }
        let rows: usize = lanes.iter().map(|l| l.1).sum();
        // window w: lane i starts at token (w * 31 + i * 101) % (T - rows_i)
        let mut xs = vec![];
        let mut uniq_bytes = 0.0f64;
        for wdw in 0..NW {
            // dense x outside the 768 routing columns (the routers are zero there), one-hot inside
            let mut x = vec![0.0f32; rows * D];
            for rr in 0..rows {
                for k in (768..D).step_by(16) {
                    // 16-blocks over ~8 binades (the act scales then spread too)
                    let m = (2.0f32).powi((rng.unif() * 4.0) as i32);
                    for kk in k..k + 16 {
                        x[rr * D + kk] = rng.unif() * 1.5 * m;
                    }
                }
            }
            let mut r = 0;
            let mut toks = vec![];
            for (i, &(si, n)) in lanes.iter().enumerate() {
                let t = routes[si].0;
                let t0 = (wdw * 31 + i * 101) % (t - n);
                for j in 0..n {
                    x[r * D + si * 256 + t0 + j] = 1.0;
                    toks.push((si, t0 + j));
                    r += 1;
                }
            }
            for l in 0..NL {
                let mut u = std::collections::BTreeSet::new();
                for &(si, tok) in &toks {
                    let (t, v) = &routes[si];
                    for k in 0..TOPK {
                        u.insert(v[(l * t + tok) * TOPK + k]);
                    }
                }
                uniq_bytes += u.len() as f64 * EXB / NW as f64;
            }
            xs.push(up_f(&x)?);
        }
        let chain_bytes = uniq_bytes + NL as f64 * DENSE;
        let resb = up_h(&res0)?;
        let layer_w = |l: usize| -> MoeW {
            let mut w = lys[l % NSET].w;
            w.router = routers[l].ptr();
            w
        };
        // bits: per layer taps, a, y; final streams
        let nt = rows * D;
        let ni = rows * TOPK;
        let (mo, oo) = (DeviceBuffer::<f32>::zeroed(NL * nt)?, DeviceBuffer::<f32>::zeroed(NL * nt)?);
        let (ab, yb) = (DeviceBuffer::<f32>::zeroed(NL * ni * F)?, DeviceBuffer::<f32>::zeroed(NL * ni * D)?);
        let mut ref_out: Vec<Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<u16>)>> = vec![None, None];
        let nobits = std::env::var("Q4F_MOEK_NOBITS").map(|v| v == "1").unwrap_or(false);
        for arm in arms.iter().filter(|_| !nobits) {
            moek_arm(q, arm)?;
            for (wi, wdw) in [0usize, 5].into_iter().enumerate() {
                unsafe { s.memcpy_htod(resb.ptr(), &res0.iter().map(|&v| to_bf(v)).collect::<Vec<u16>>())? };
                for l in 0..NL {
                    unsafe {
                        q.moe(s, &ws, &layer_w(l), xs[wdw].ptr(), D, resb.ptr(), rows, Some(mo.ptr().add::<f32>(l * nt)),
                            Some(oo.ptr().add::<f32>(l * nt)))?;
                    }
                    s.memcpy_any(ab.ptr().add::<f32>(l * ni * F), ws.a.ptr(), ni * F * 4)?;
                    s.memcpy_any(yb.ptr().add::<f32>(l * ni * D), ws.y.ptr(), ni * D * 4)?;
                }
                s.sync()?;
                let got = (mo.to_vec()?, oo.to_vec()?, ab.to_vec()?, yb.to_vec()?, resb.to_vec()?[..rows * HCD].to_vec());
                if ref_out[wi].is_none() {
                    ref_out[wi] = Some(got);
                    continue;
                }
                {
                    let r = ref_out[wi].as_ref().unwrap();
                    let tag = format!("moek {cname} w{wdw} arm {arm} vs {}", arms[0]);
                    rep.exact(&format!("{tag}: routed sum x {NL} layers"), &got.0, &r.0);
                    rep.exact(&format!("{tag}: block out x {NL} layers"), &got.1, &r.1);
                    rep.exact(&format!("{tag}: act a x {NL} layers"), &got.2, &r.2);
                    rep.exact(&format!("{tag}: down y x {NL} layers"), &got.3, &r.3);
                    rep.flag(got.4 == r.4, &format!("{tag}: final bf16 streams differ"));
                }
            }
        }
        if bitsonly {
            continue;
        }
        // timing: graphs per (arm, window)
        let mut graphs = vec![];
        for arm in &arms {
            moek_arm(q, arm)?;
            let mut gs = vec![];
            for wdw in 0..NW {
                s.sync()?;
                s.begin_capture()?;
                for l in 0..NL {
                    unsafe { q.moe(s, &ws, &layer_w(l), xs[wdw].ptr(), D, resb.ptr(), rows, None, None)? };
                }
                gs.push(s.end_capture()?);
            }
            graphs.push(gs);
        }
        for gs in &graphs {
            for g in gs {
                g.launch(s)?;
            }
        }
        s.sync()?;
        let mut tm: Vec<Vec<f64>> = vec![vec![]; arms.len()];
        for _ in 0..reps {
            let order: Vec<usize> = (0..arms.len()).chain((0..arms.len()).rev()).collect();
            for &a in &order {
                let ms = timed(s, NW, |w| Ok(graphs[a][w].launch(s)?))?;
                tm[a].push(ms * 1000.0 / NW as f64);
            }
        }
        let mut line = format!("  {cname:9} rows {rows:2} ({:.1} MB unique experts + dense a chain):", chain_bytes / 1e6);
        for (a, arm) in arms.iter().enumerate() {
            let mut v = tm[a].clone();
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let med = v[v.len() / 2];
            line += &format!("  {arm} {med:.0} us [{:.0} {:.0}] {:.0} GB/s;", v[0], v[v.len() - 1], chain_bytes / (med * 1e3));
        }
        println!("{line}");
        let med0 = { let mut v = tm[0].clone(); v.sort_by(|x, y| x.partial_cmp(y).unwrap()); v[v.len() / 2] };
        println!("    per layer: {}", arms.iter().enumerate().map(|(a, arm)| {
            let mut v = tm[a].clone();
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            format!("{arm} {:.1} us ({:+.1}%)", v[v.len() / 2] / NL as f64, 100.0 * (v[v.len() / 2] / med0 - 1.0))
        }).collect::<Vec<_>>().join(", "));
    }
    moek_arm(q, "base")?;
    q.hc_bf16.set(saved.0);
    q.res_bf16.set(saved.1);
    q.sact_dec.set(saved.2);
    Ok(())
}
