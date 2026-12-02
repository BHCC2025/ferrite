//! GPU self-test of the inks_* kernels against host implementations of the HF reference formulas (random inputs):
//! attention residual, GEMM, dynamic short convolution, reference attention, output gate, router picks.
//! Prints rel_l2 / max |diff| per kernel; exits non-zero above the bound.
use anyhow::{bail, Result};
use fe_cuda::{memcpy_dtoh, DevPtr, DeviceBuffer, Stream};
use fe_inks::kern::Kern;
use fe_inks::taps::{bf16_to_f32, f32_to_bf16, rel_l2};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16(self.f() * scale)).collect()
    }
}
fn rr(v: &[u16]) -> Vec<u16> {
    v.to_vec()
}
fn rb(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}
fn w(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16_to_f32(b)).collect()
}
fn down16(b: &DeviceBuffer<u16>, n: usize) -> Result<Vec<f32>> {
    let mut h = vec![0u16; n];
    memcpy_dtoh(&mut h, b.ptr())?;
    Ok(w(&h))
}
fn down32(b: &DeviceBuffer<f32>, n: usize) -> Result<Vec<f32>> {
    let mut h = vec![0f32; n];
    memcpy_dtoh(&mut h, b.ptr())?;
    Ok(h)
}

fn report(name: &str, got: &[f32], want: &[f32], bound: f64, bad: &mut bool) {
    let (r, m) = rel_l2(got, want);
    let ok = r <= bound;
    println!("{name:<16} rel_l2 {r:.3e}  max {m:.3e}  {}", if ok { "ok" } else { "FAIL" });
    if !ok {
        *bad = true;
    }
}

/// Decode rows through the split-key form (attn_tcd) == the prompt rows of `x1` (one-chunk attn_tc), bitwise; and the
/// gated form == gate_mul of the prompt row.
#[allow(clippy::too_many_arguments)]
fn decode_check(k: &Kern, s: &Stream, g: &mut Rng, label: &str, x1: &[f32], dq: &DeviceBuffer<u16>, kc: DevPtr, vc: DevPtr,
    dr: &DeviceBuffer<u16>, projt: &DeviceBuffer<u16>, dsk: &DeviceBuffer<u16>, n: usize, ring: usize, window: usize, kv6: bool,
    bad: &mut bool) -> Result<()> {
    let (hq, hk, rel, gk) = (24usize, 4usize, 1024usize, 2048usize);
    let qw = hq * 128;
    let ngx = Kern::tcs_groups(n, window, gk, 1);
    let sc = DeviceBuffer::<u16>::alloc(hq * ring)?;
    let st = DeviceBuffer::<f32>::alloc(hq * ngx * 2)?;
    let part = DeviceBuffer::<f32>::alloc(hq * ngx * 128)?;
    let out = DeviceBuffer::<u16>::alloc(qw)?;
    let posb = DeviceBuffer::<u32>::alloc(1)?;
    let gate = DeviceBuffer::from_slice(&g.bf(qw, 2.0))?;
    let (gout, pout) = (DeviceBuffer::<u16>::alloc(qw)?, DeviceBuffer::<u16>::alloc(qw)?);
    let xrow = DeviceBuffer::<u16>::alloc(qw)?;
    let mut ok = true;
    let mut rows = vec![0usize, 1, 63, 64, 1023, 1024, 1025, 2047, 2048, 2049, n - 1];
    rows.retain(|&i| i < n);
    for &i in &rows {
        fe_cuda::memcpy_htod(posb.ptr(), &[i as u32])?;
        k.attn_tcd(s, out.ptr(), DevPtr(0), sc.ptr(), st.ptr(), part.ptr(), dq.ptr().add::<u16>(i * qw), kc, vc, dr.ptr().add::<u16>(i * hq * 16),
            projt.ptr(), dsk.ptr().add::<u16>(i * hq), posb.ptr(), hq, hk, rel, window, ring, gk, ngx, kv6)?;
        k.attn_tcd(s, gout.ptr(), gate.ptr(), sc.ptr(), st.ptr(), part.ptr(), dq.ptr().add::<u16>(i * qw), kc, vc, dr.ptr().add::<u16>(i * hq * 16),
            projt.ptr(), dsk.ptr().add::<u16>(i * hq), posb.ptr(), hq, hk, rel, window, ring, gk, ngx, kv6)?;
        let bits: Vec<u16> = x1[i * qw..][..qw].iter().map(|v| f32_to_bf16(*v)).collect();
        fe_cuda::memcpy_htod(xrow.ptr(), &bits)?;
        k.gate_mul(s, pout.ptr(), xrow.ptr(), gate.ptr(), qw, qw, 1)?;
        s.sync()?;
        let d = down16(&out, qw)?;
        let same = d.iter().zip(&x1[i * qw..][..qw]).all(|(a, b)| a.to_bits() == b.to_bits());
        let gsame = down16(&gout, qw)?.iter().zip(&down16(&pout, qw)?).all(|(a, b)| a.to_bits() == b.to_bits());
        if !same || !gsame {
            println!("{label:<16} decode row {i}: {} {}", if same { "" } else { "DIFFERENT" }, if gsame { "" } else { "gated DIFFERENT" });
            ok = false;
        }
    }
    println!("{label:<16} decode rows {rows:?} through attn_tcd == prompt rows: {}", if ok { "bitwise (plain and gated)" } else { "DIFFERENT" });
    // verify segments: n rows at consecutive positions through attn_tcs == the prompt rows, bitwise
    let mut vok = true;
    // gated outputs (gate rows ldg = qw apart) == inks_gate_mul of the prompt rows
    let gate16 = DeviceBuffer::from_slice(&g.bf(16 * qw, 2.0))?;
    let xr16 = DeviceBuffer::<u16>::alloc(16 * qw)?;
    let pexp = DeviceBuffer::<u16>::alloc(16 * qw)?;
    let gated_same = |outg: &DeviceBuffer<u16>, i0: usize, nr: usize| -> Result<bool> {
        let bits: Vec<u16> = x1[i0 * qw..][..nr * qw].iter().map(|v| f32_to_bf16(*v)).collect();
        fe_cuda::memcpy_htod(xr16.ptr(), &bits)?;
        k.gate_mul(s, pexp.ptr(), xr16.ptr(), gate16.ptr(), qw, qw, nr)?;
        s.sync()?;
        Ok(down16(outg, nr * qw)?.iter().zip(&down16(&pexp, nr * qw)?).all(|(a, b)| a.to_bits() == b.to_bits()))
    };
    let mut gok = true;
    for (i0, nr) in [(0usize, 8usize), (1020, 8), (2045, 7), (n - 16, 16), (n - 2, 2), (500, 1)] {
        if i0 + nr > n {
            continue;
        }
        let ngv = Kern::tcs_groups(n, window, gk, nr);
        let stv = DeviceBuffer::<f32>::alloc(nr * hq * ngv * 2)?;
        let pv = DeviceBuffer::<f32>::alloc(nr * hq * ngv * 128)?;
        let cnt = DeviceBuffer::<u32>::alloc(hk)?;
        let outv = DeviceBuffer::<u16>::alloc(nr * qw)?;
        fe_cuda::memcpy_htod(posb.ptr(), &[i0 as u32])?;
        k.attn_tcs(s, outv.ptr(), DevPtr(0), qw, cnt.ptr(), stv.ptr(), pv.ptr(), dq.ptr().add::<u16>(i0 * qw), kc, vc, dr.ptr().add::<u16>(i0 * hq * 16),
            projt.ptr(), dsk.ptr().add::<u16>(i0 * hq), posb.ptr(), nr, hq, hk, rel, window, ring, gk, ngv, kv6)?;
        s.sync()?;
        let d = down16(&outv, nr * qw)?;
        if !d.iter().zip(&x1[i0 * qw..][..nr * qw]).all(|(a, b)| a.to_bits() == b.to_bits()) {
            println!("{label:<16} verify rows {i0}+{nr}: DIFFERENT");
            vok = false;
        }
        let outg = DeviceBuffer::<u16>::alloc(nr * qw)?;
        k.attn_tcs(s, outg.ptr(), gate16.ptr(), qw, cnt.ptr(), stv.ptr(), pv.ptr(), dq.ptr().add::<u16>(i0 * qw), kc, vc, dr.ptr().add::<u16>(i0 * hq * 16),
            projt.ptr(), dsk.ptr().add::<u16>(i0 * hq), posb.ptr(), nr, hq, hk, rel, window, ring, gk, ngv, kv6)?;
        if !gated_same(&outg, i0, nr)? {
            println!("{label:<16} verify rows {i0}+{nr} gated: DIFFERENT");
            gok = false;
        }
    }
    // the packed form: 1 and 2 rows through attn_tcp == the prompt rows, bitwise
    let mut pok = true;
    for (i0, nr) in [(0usize, 1usize), (1, 2), (1023, 2), (2047, 1), (2048, 2), (n - 2, 2), (n - 1, 1)] {
        if i0 + nr > n {
            continue;
        }
        let ngp = Kern::tcs_groups(n, window, gk, nr);
        let (scp, stp, pp) = (DeviceBuffer::<u16>::alloc(nr * hq * ring)?, DeviceBuffer::<f32>::alloc(nr * hq * ngp * 2)?, DeviceBuffer::<f32>::alloc(nr * hq * ngp * 128)?);
        let outp = DeviceBuffer::<u16>::alloc(nr * qw)?;
        fe_cuda::memcpy_htod(posb.ptr(), &[i0 as u32])?;
        k.attn_tcp(s, outp.ptr(), DevPtr(0), qw, scp.ptr(), stp.ptr(), pp.ptr(), dq.ptr().add::<u16>(i0 * qw), kc, vc, dr.ptr().add::<u16>(i0 * hq * 16),
            projt.ptr(), dsk.ptr().add::<u16>(i0 * hq), posb.ptr(), nr, hq, hk, rel, window, ring, gk, ngp, kv6)?;
        s.sync()?;
        let d = down16(&outp, nr * qw)?;
        if !d.iter().zip(&x1[i0 * qw..][..nr * qw]).all(|(a, b)| a.to_bits() == b.to_bits()) {
            println!("{label:<16} packed rows {i0}+{nr}: DIFFERENT");
            pok = false;
        }
        let outg = DeviceBuffer::<u16>::alloc(nr * qw)?;
        k.attn_tcp(s, outg.ptr(), gate16.ptr(), qw, scp.ptr(), stp.ptr(), pp.ptr(), dq.ptr().add::<u16>(i0 * qw), kc, vc, dr.ptr().add::<u16>(i0 * hq * 16),
            projt.ptr(), dsk.ptr().add::<u16>(i0 * hq), posb.ptr(), nr, hq, hk, rel, window, ring, gk, ngp, kv6)?;
        if !gated_same(&outg, i0, nr)? {
            println!("{label:<16} packed rows {i0}+{nr} gated: DIFFERENT");
            gok = false;
        }
    }
    println!("{label:<16} packed decode (1 / 2 rows at 0, 1, 1023, 2047, 2048, the end) through attn_tcp == prompt rows: {}", if pok { "bitwise" } else { "DIFFERENT" });
    if !pok {
        *bad = true;
    }
    println!("{label:<16} gated (gate rows ldg apart) verify segments through attn_tcs and packed rows through attn_tcp == gate_mul of the prompt rows: {}",
        if gok { "bitwise" } else { "DIFFERENT" });
    if !gok {
        *bad = true;
    }
    println!("{label:<16} verify segments (8 at 0, 8 at 1020, 7 at 2045, 16 / 2 at the end, 1 at 500) through attn_tcs == prompt rows: {}",
        if vok { "bitwise" } else { "DIFFERENT" });
    if !vok {
        *bad = true;
    }
    if !ok {
        *bad = true;
    }
    Ok(())
}

/// Tensor-core attention (inks_attn_tc) against the reference cache attention (inks_attn_cache) at the Small rank shape
/// (24 q heads over 4 kv heads, rel 1024): sliding (window 1024) and global layers, prompts from position 0 and deep
/// chunks; rel_l2 bound 1e-3; and chunked through the cache with several chunk sizes == one chunk, bitwise.
fn tc_tests(k: &Kern, s: &Stream, g: &mut Rng, bad: &mut bool) -> Result<()> {
    let (hq, hk, rel) = (24usize, 4usize, 1024usize);
    let (qw, kw) = (hq * 128, hk * 128);
    let d16 = |x: &Vec<u16>| DeviceBuffer::from_slice(x);
    for (window, n, qs) in [(1024usize, 2600usize, 1.0f32), (0, 2600, 1.0), (1024, 3000, 4.0), (0, 1500, 4.0)] {
        let q = g.bf(n * qw, qs);
        let kk = g.bf(n * kw, 1.0);
        let v = g.bf(n * kw, 1.0);
        let rs = g.bf(n * hq * 16, 0.5);
        let proj = g.bf(16 * rel, 0.5);
        let sink = g.bf(n * hq, 1.0);
        let (dq, dk, dv, dr, dp, dsk) = (d16(&q)?, d16(&kk)?, d16(&v)?, d16(&rs)?, d16(&proj)?, d16(&sink)?);
        let projt = DeviceBuffer::<u16>::alloc(rel * 16)?;
        let ob = DeviceBuffer::<f32>::alloc(n * qw)?;
        let stb = DeviceBuffer::<f32>::alloc(n * hq * 2)?;
        k.proj_t(s, projt.ptr(), dp.ptr(), rel)?;
        // reference over the whole prompt (cache = the K / V rows themselves)
        let refo = DeviceBuffer::<u16>::alloc(n * qw)?;
        k.attn_cache(s, refo.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), dp.ptr(), dsk.ptr(), hq, hk, rel, window, 0, n, n)?;
        let one = DeviceBuffer::<u16>::alloc(n * qw)?;
        k.attn_tc(s, one.ptr(), stb.ptr(), ob.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), projt.ptr(), dsk.ptr(), hq, hk, rel, window, 0, n, n, 2048, false)?;
        s.sync()?;
        let (x1, xr) = (down16(&one, n * qw)?, down16(&refo, n * qw)?);
        let same = x1.iter().zip(&xr).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        report(&format!("attn_tc w{window} q{qs}"), &x1, &xr, 1e-3, bad);
        println!("{:<16} {n} rows from 0: {:.4} of the outputs bitwise equal to the reference", "", same as f64 / (n * qw) as f64);
        decode_check(k, s, g, &format!("attn_tc w{window}"), &x1, &dq, dk.ptr(), dv.ptr(), &dr, &projt, &dsk, n, n, window, false, bad)?;
        {
            // OPTION flash-style single pass: distance from the reference (not a gate), chunk invariance (bitwise)
            let f1 = DeviceBuffer::<u16>::alloc(n * qw)?;
            k.attn_tcf(s, f1.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), projt.ptr(), dsk.ptr(), hq, hk, rel, window, 0, n, n, false)?;
            s.sync()?;
            let xf = down16(&f1, n * qw)?;
            let (r, m) = rel_l2(&xf, &xr);
            println!("{:<16} rel_l2 {r:.3e}  max {m:.3e}  (option, vs the reference; not a gate)", format!("flash w{window} q{qs}"));
            let cap = 37usize.max(700);
            let ring = if window > 0 { (window + cap).min(n) } else { n };
            let (kc, vc) = (DeviceBuffer::<u16>::alloc(ring * kw)?, DeviceBuffer::<u16>::alloc(ring * kw)?);
            let f2 = DeviceBuffer::<u16>::alloc(n * qw)?;
            let (mut p0, mut ci) = (0usize, 0usize);
            let chunks = [37usize, 700, 16, 1];
            while p0 < n {
                let m = chunks[ci % 4].min(n - p0);
                ci += 1;
                k.kv_store(s, kc.ptr(), dk.ptr().add::<u16>(p0 * kw), kw, p0, ring, m)?;
                k.kv_store(s, vc.ptr(), dv.ptr().add::<u16>(p0 * kw), kw, p0, ring, m)?;
                k.attn_tcf(s, f2.ptr().add::<u16>(p0 * qw), dq.ptr().add::<u16>(p0 * qw), kc.ptr(), vc.ptr(), dr.ptr().add::<u16>(p0 * hq * 16),
                    projt.ptr(), dsk.ptr().add::<u16>(p0 * hq), hq, hk, rel, window, p0, ring, m, false)?;
                p0 += m;
            }
            s.sync()?;
            let same = xf.iter().zip(&down16(&f2, n * qw)?).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("{:<16} chunks [37, 700, 16, 1] == one chunk: {}", format!("flash w{window}"), if same { "bitwise" } else { "DIFFERENT" });
            if !same {
                *bad = true;
            }
        }
        // chunked through a cache (sliding: ring of window + chunk slots), chunk sizes 256 / 1000 / 2048 / mixed,
        // and other key groupings, == one chunk bitwise
        for (chunks, gk) in [(vec![256usize], 2048usize), (vec![1000], 2048), (vec![2048], 2048), (vec![37, 700, 16, 1], 2048), (vec![512], 64),
            (vec![n], 64), (vec![n], 1024)] {
            let cap = *chunks.iter().max().unwrap();
            let ring = if window > 0 { (window + cap).min(n) } else { n };
            let (kc, vc) = (DeviceBuffer::<u16>::alloc(ring * kw)?, DeviceBuffer::<u16>::alloc(ring * kw)?);
            let two = DeviceBuffer::<u16>::alloc(n * qw)?;
            let mut p0 = 0usize;
            let mut ci = 0usize;
            while p0 < n {
                let m = chunks[ci % chunks.len()].min(n - p0);
                ci += 1;
                k.kv_store(s, kc.ptr(), dk.ptr().add::<u16>(p0 * kw), kw, p0, ring, m)?;
                k.kv_store(s, vc.ptr(), dv.ptr().add::<u16>(p0 * kw), kw, p0, ring, m)?;
                k.attn_tc(s, two.ptr().add::<u16>(p0 * qw), if ci % 2 == 0 { stb.ptr() } else { DevPtr(0) }, ob.ptr(), dq.ptr().add::<u16>(p0 * qw), kc.ptr(), vc.ptr(), dr.ptr().add::<u16>(p0 * hq * 16),
                    projt.ptr(), dsk.ptr().add::<u16>(p0 * hq), hq, hk, rel, window, p0, ring, m, gk, false)?;
                p0 += m;
            }
            s.sync()?;
            let x2 = down16(&two, n * qw)?;
            let same = x1.iter().zip(&x2).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("{:<16} chunks {chunks:?} groups {gk} (ring {ring}) == one chunk: {}", format!("attn_tc w{window}"),
                if same { "bitwise" } else { "DIFFERENT" });
            if !same && gk == 2048 {
                *bad = true;
            }
        }
    }
    // deep rows: 64 rows at position 20000 of a global layer and 64 rows at 30000 of a sliding ring
    for (window, ctx) in [(0usize, 20064usize), (1024, 30064)] {
        let rows = 64;
        let ring = if window > 0 { window + rows } else { ctx };
        let p0 = ctx - rows;
        let q = g.bf(rows * qw, 4.0);
        let kc = g.bf(ring * kw, 1.0);
        let vc = g.bf(ring * kw, 1.0);
        let rs = g.bf(rows * hq * 16, 0.5);
        let proj = g.bf(16 * rel, 0.5);
        let sink = g.bf(rows * hq, 1.0);
        let (dq, dk, dv, dr, dp, dsk) = (d16(&q)?, d16(&kc)?, d16(&vc)?, d16(&rs)?, d16(&proj)?, d16(&sink)?);
        let projt = DeviceBuffer::<u16>::alloc(rel * 16)?;
        let ob = DeviceBuffer::<f32>::alloc(rows * qw)?;
        let stb = DeviceBuffer::<f32>::alloc(rows * hq * 2)?;
        k.proj_t(s, projt.ptr(), dp.ptr(), rel)?;
        let (refo, one) = (DeviceBuffer::<u16>::alloc(rows * qw)?, DeviceBuffer::<u16>::alloc(rows * qw)?);
        k.attn_cache(s, refo.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), dp.ptr(), dsk.ptr(), hq, hk, rel, window, p0, ring, rows)?;
        k.attn_tc(s, one.ptr(), stb.ptr(), ob.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), projt.ptr(), dsk.ptr(), hq, hk, rel, window, p0, ring, rows, 2048, false)?;
        s.sync()?;
        report(&format!("attn_tc deep w{window}"), &down16(&one, rows * qw)?, &down16(&refo, rows * qw)?, 1e-3, bad);
    }
    // 6-bit global K / V (Mini semantics): against inks_attn_cache6, from 0 and chunked == one chunk (bitwise)
    for (n, qs) in [(2600usize, 1.0f32), (1500, 4.0)] {
        let ring = n.next_multiple_of(64);
        let q = g.bf(n * qw, qs);
        let kk = g.bf(n * kw, 1.0);
        let v = g.bf(n * kw, 1.0);
        let rs = g.bf(n * hq * 16, 0.5);
        let proj = g.bf(16 * rel, 0.5);
        let sink = g.bf(n * hq, 1.0);
        let (dq, dk, dv, dr, dp, dsk) = (d16(&q)?, d16(&kk)?, d16(&v)?, d16(&rs)?, d16(&proj)?, d16(&sink)?);
        let projt = DeviceBuffer::<u16>::alloc(rel * 16)?;
        let ob = DeviceBuffer::<f32>::alloc(n * qw)?;
        let stb = DeviceBuffer::<f32>::alloc(n * hq * 2)?;
        k.proj_t(s, projt.ptr(), dp.ptr(), rel)?;
        let rec = ring * hk * 104;
        let (k6, v6) = (DeviceBuffer::<u8>::alloc(rec)?, DeviceBuffer::<u8>::alloc(rec)?);
        k.kv_store6(s, k6.ptr(), dk.ptr(), hk, 0, ring, n)?;
        k.kv_store6(s, v6.ptr(), dv.ptr(), hk, 0, ring, n)?;
        let (refo, one) = (DeviceBuffer::<u16>::alloc(n * qw)?, DeviceBuffer::<u16>::alloc(n * qw)?);
        k.attn_cache6(s, refo.ptr(), dq.ptr(), k6.ptr(), v6.ptr(), dr.ptr(), dp.ptr(), dsk.ptr(), hq, hk, rel, 0, 0, ring, n)?;
        k.attn_tc(s, one.ptr(), stb.ptr(), ob.ptr(), dq.ptr(), k6.ptr(), v6.ptr(), dr.ptr(), projt.ptr(), dsk.ptr(), hq, hk, rel, 0, 0, ring, n, 2048, true)?;
        s.sync()?;
        let (x1, xr) = (down16(&one, n * qw)?, down16(&refo, n * qw)?);
        let same = x1.iter().zip(&xr).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        report(&format!("attn_tc kv6 q{qs}"), &x1, &xr, 1e-3, bad);
        decode_check(k, s, g, "attn_tc kv6", &x1, &dq, k6.ptr(), v6.ptr(), &dr, &projt, &dsk, n, ring, 0, true, bad)?;
        println!("{:<16} {n} rows from 0: {:.4} of the outputs bitwise equal to the reference", "", same as f64 / (n * qw) as f64);
        for chunks in [vec![256usize], vec![37, 700, 16, 1]] {
            let (k6b, v6b) = (DeviceBuffer::<u8>::alloc(rec)?, DeviceBuffer::<u8>::alloc(rec)?);
            let two = DeviceBuffer::<u16>::alloc(n * qw)?;
            let (mut p0, mut ci) = (0usize, 0usize);
            while p0 < n {
                let m = chunks[ci % chunks.len()].min(n - p0);
                ci += 1;
                k.kv_store6(s, k6b.ptr(), dk.ptr().add::<u16>(p0 * kw), hk, p0, ring, m)?;
                k.kv_store6(s, v6b.ptr(), dv.ptr().add::<u16>(p0 * kw), hk, p0, ring, m)?;
                k.attn_tc(s, two.ptr().add::<u16>(p0 * qw), if ci % 2 == 0 { stb.ptr() } else { DevPtr(0) }, ob.ptr(), dq.ptr().add::<u16>(p0 * qw), k6b.ptr(), v6b.ptr(),
                    dr.ptr().add::<u16>(p0 * hq * 16), projt.ptr(), dsk.ptr().add::<u16>(p0 * hq), hq, hk, rel, 0, p0, ring, m, 2048, true)?;
                p0 += m;
            }
            s.sync()?;
            let x2 = down16(&two, n * qw)?;
            let same = x1.iter().zip(&x2).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("{:<16} chunks {chunks:?} == one chunk: {}", "attn_tc kv6", if same { "bitwise" } else { "DIFFERENT" });
            if !same {
                *bad = true;
            }
        }
    }
    Ok(())
}

/// INKS_KTEST_BENCH=n[,chunk[,gkeys]]: time a cold prompt of n positions through one global and one sliding layer's
/// attention alone (K / V store + attention per chunk, random data, Small rank shape), reference and tensor-core forms;
/// prints ms per layer and the 8 global + 40 sliding total.
fn tc_bench(k: &Kern, s: &Stream, g: &mut Rng, spec: &str) -> Result<()> {
    let f: Vec<usize> = spec.split(',').map(|x| x.parse().unwrap_or(0)).collect();
    let n = f[0];
    let chunk = *f.get(1).filter(|c| **c > 0).unwrap_or(&2048);
    let gk = *f.get(2).filter(|c| **c > 0).unwrap_or(&512);
    let with_ref = std::env::var("INKS_KTEST_BENCH_REF").is_ok();
    let (hq, hk, rel) = (24usize, 4usize, 1024usize);
    let (qw, kw) = (hq * 128, hk * 128);
    let q = DeviceBuffer::from_slice(&g.bf(chunk * qw, 4.0))?;
    let kv = DeviceBuffer::from_slice(&g.bf(chunk * kw, 1.0))?;
    let rs = DeviceBuffer::from_slice(&g.bf(chunk * hq * 16, 0.5))?;
    let proj = DeviceBuffer::from_slice(&g.bf(16 * rel, 0.5))?;
    let sink = DeviceBuffer::from_slice(&g.bf(chunk * hq, 1.0))?;
    let projt = DeviceBuffer::<u16>::alloc(rel * 16)?;
    let out = DeviceBuffer::<u16>::alloc(chunk * qw)?;
    let ob = DeviceBuffer::<f32>::alloc(chunk * qw)?;
    let stb = DeviceBuffer::<f32>::alloc(chunk * hq * 2)?;
    let fused = std::env::var("INKS_KTEST_FUSED").is_ok();
    let flash = std::env::var("INKS_KTEST_BENCH_FLASH").is_ok();
    let deconly = std::env::var("INKS_KTEST_BENCH_DECONLY").is_ok();
    let mut tot = [0f64; 2];
    let kv6 = std::env::var("INKS_KTEST_BENCH_KV6").is_ok();
    for (li, window) in [0usize, 1024].into_iter().enumerate() {
        let six = kv6 && window == 0;
        let ring = if window > 0 { window + chunk } else { n.next_multiple_of(64) };
        let bytes = if six { ring * hk * 104 } else { ring * kw * 2 };
        let (kc, vc) = (DeviceBuffer::<u8>::zeroed(bytes)?, DeviceBuffer::<u8>::zeroed(bytes)?);
        let order = if std::env::var("INKS_KTEST_BENCH_REV").is_ok() { [false, true] } else { [true, false] };
        for tc in order {
            if !tc && !with_ref {
                continue;
            }
            // warm-up chunk
            k.proj_t(s, projt.ptr(), proj.ptr(), rel)?;
            k.attn_tc(s, out.ptr(), if fused { DevPtr(0) } else { stb.ptr() }, ob.ptr(), q.ptr(), kc.ptr(), vc.ptr(), rs.ptr(), projt.ptr(), sink.ptr(), hq, hk, rel, window, 0, ring, chunk.min(n), gk, six)?;
            s.sync()?;
            let t0 = std::time::Instant::now();
            let mut p0 = 0usize;
            while p0 < n {
                let m = chunk.min(n - p0);
                if six {
                    k.kv_store6(s, kc.ptr(), kv.ptr(), hk, p0, ring, m)?;
                    k.kv_store6(s, vc.ptr(), kv.ptr(), hk, p0, ring, m)?;
                } else {
                    k.kv_store(s, kc.ptr(), kv.ptr(), kw, p0, ring, m)?;
                    k.kv_store(s, vc.ptr(), kv.ptr(), kw, p0, ring, m)?;
                }
                if deconly {
                    // INKS_KTEST_BENCH_DECONLY: fill the cache only (decode / verify timing and profiling)
                } else if tc && flash {
                    k.proj_t(s, projt.ptr(), proj.ptr(), rel)?;
                    k.attn_tcf(s, out.ptr(), q.ptr(), kc.ptr(), vc.ptr(), rs.ptr(), projt.ptr(), sink.ptr(), hq, hk, rel, window, p0, ring, m, six)?;
                } else if tc {
                    k.proj_t(s, projt.ptr(), proj.ptr(), rel)?;
                    k.attn_tc(s, out.ptr(), if fused { DevPtr(0) } else { stb.ptr() }, ob.ptr(), q.ptr(), kc.ptr(), vc.ptr(), rs.ptr(), projt.ptr(), sink.ptr(), hq, hk, rel, window, p0, ring, m, gk, six)?;
                } else if six {
                    k.attn_cache6(s, out.ptr(), q.ptr(), kc.ptr(), vc.ptr(), rs.ptr(), proj.ptr(), sink.ptr(), hq, hk, rel, window, p0, ring, m)?;
                } else {
                    k.attn_cache(s, out.ptr(), q.ptr(), kc.ptr(), vc.ptr(), rs.ptr(), proj.ptr(), sink.ptr(), hq, hk, rel, window, p0, ring, m)?;
                }
                p0 += m;
            }
            s.sync()?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if tc {
                tot[li] = ms;
                // one decode row at position n - 1 through the split form (20 calls, after a warm-up)
                let ngx = Kern::tcs_groups(n, window, gk, 1);
                let (sc, st, part) = (DeviceBuffer::<u16>::alloc(hq * ring)?, DeviceBuffer::<f32>::alloc(hq * ngx * 2)?, DeviceBuffer::<f32>::alloc(hq * ngx * 128)?);
                let posb = DeviceBuffer::from_slice(&[(n - 1) as u32])?;
                let dec = |k: &Kern| k.attn_tcd(s, out.ptr(), DevPtr(0), sc.ptr(), st.ptr(), part.ptr(), q.ptr(), kc.ptr(), vc.ptr(), rs.ptr(), projt.ptr(),
                    sink.ptr(), posb.ptr(), hq, hk, rel, window, ring, gk, ngx, six);
                dec(k)?;
                s.sync()?;
                let t1 = std::time::Instant::now();
                for _ in 0..20 {
                    dec(k)?;
                }
                s.sync()?;
                println!("bench n {n} {} layer{}: decode row at {} through attn_tcd {:.1} us", if window > 0 { "sliding" } else { "global" },
                    if six { " (6-bit K/V)" } else { "" }, n - 1, t1.elapsed().as_secs_f64() * 1e6 / 20.0);
                {
                    let ngp = Kern::tcs_groups(n, window, gk, 1);
                    let (scp, stp, pp) = (DeviceBuffer::<u16>::alloc(hq * ring)?, DeviceBuffer::<f32>::alloc(hq * ngp * 2)?, DeviceBuffer::<f32>::alloc(hq * ngp * 128)?);
                    let pk = |k: &Kern| k.attn_tcp(s, out.ptr(), DevPtr(0), hq * 128, scp.ptr(), stp.ptr(), pp.ptr(), q.ptr(), kc.ptr(), vc.ptr(), rs.ptr(),
                        projt.ptr(), sink.ptr(), posb.ptr(), 1, hq, hk, rel, window, ring, gk, ngp, six);
                    pk(k)?;
                    s.sync()?;
                    let tp = std::time::Instant::now();
                    for _ in 0..20 {
                        pk(k)?;
                    }
                    s.sync()?;
                    println!("bench n {n} {} layer{}: decode row at {} through attn_tcp (packed) {:.1} us", if window > 0 { "sliding" } else { "global" },
                        if six { " (6-bit K/V)" } else { "" }, n - 1, tp.elapsed().as_secs_f64() * 1e6 / 20.0);
                }
                // a verify segment of 8 rows at n - 8 through attn_tcs
                let ngv = Kern::tcs_groups(n, window, gk, 8);
                let (stv, pv8, cnt) = (DeviceBuffer::<f32>::alloc(8 * hq * ngv * 2)?, DeviceBuffer::<f32>::alloc(8 * hq * ngv * 128)?, DeviceBuffer::<u32>::alloc(hk)?);
                let pos8 = DeviceBuffer::from_slice(&[(n - 8) as u32])?;
                let ver = |k: &Kern| k.attn_tcs(s, out.ptr(), DevPtr(0), hq * 128, cnt.ptr(), stv.ptr(), pv8.ptr(), q.ptr(), kc.ptr(), vc.ptr(), rs.ptr(),
                    projt.ptr(), sink.ptr(), pos8.ptr(), 8, hq, hk, rel, window, ring, gk, ngv, six);
                ver(k)?;
                s.sync()?;
                let t2 = std::time::Instant::now();
                for _ in 0..20 {
                    ver(k)?;
                }
                s.sync()?;
                println!("bench n {n} {} layer{}: verify segment of 8 rows at {} through attn_tcs {:.1} us", if window > 0 { "sliding" } else { "global" },
                    if six { " (6-bit K/V)" } else { "" }, n - 8, t2.elapsed().as_secs_f64() * 1e6 / 20.0);
            }
            println!("bench n {n} chunk {chunk} {} layer{} {}: {ms:.1} ms", if window > 0 { "sliding" } else { "global" }, if six { " (6-bit K/V)" } else { "" },
                if tc { "tc" } else { "reference" });
        }
    }
    println!("bench n {n} chunk {chunk} groups {gk}{}: tc attention per rank, 8 global + 40 sliding = {:.2} s", if flash { " FLASH OPTION" } else { "" }, (8.0 * tot[0] + 40.0 * tot[1]) / 1e3);
    Ok(())
}

/// The row-parallel convolutions and the tiled GEMMs against the reference kernels: outputs and states bitwise.
fn ew_tests(k: &Kern, s: &Stream, g: &mut Rng, bad: &mut bool) -> Result<()> {
    let d16 = |x: &Vec<u16>| DeviceBuffer::from_slice(x);
    let mut ok = true;
    for (c, nt, spec) in [(512usize, 2048usize, false), (4608, 300, false), (512, 37, true), (4608, 16, false), (512, 1, false)] {
        let x = g.bf(nt * c, 1.0);
        let w = g.bf(c * 4, 0.5);
        let st0: Vec<f32> = (0..(3 + if spec { nt } else { 0 }) * c).map(|_| g.f()).collect();
        let (dx, dw) = (d16(&x)?, d16(&w)?);
        let (sa, sb) = (DeviceBuffer::from_slice(&st0)?, DeviceBuffer::from_slice(&st0)?);
        let (oa, ob) = (DeviceBuffer::<u16>::alloc(nt * c)?, DeviceBuffer::<u16>::alloc(nt * c)?);
        k.sconv_ref(s, oa.ptr(), c, dx.ptr(), c, dw.ptr(), sa.ptr(), nt, c, spec)?;
        k.sconv(s, ob.ptr(), c, dx.ptr(), c, dw.ptr(), sb.ptr(), nt, c, spec)?;
        // dynamic taps: stat [4][c], dw [nt][c / 128 * 4]
        let stat = g.bf(4 * c, 0.5);
        let dyn_ = g.bf(nt * (c / 128) * 4, 0.5);
        let (ds, dd) = (d16(&stat)?, d16(&dyn_)?);
        let (ta, tb_) = (DeviceBuffer::from_slice(&st0)?, DeviceBuffer::from_slice(&st0)?);
        let (pa, pb) = (DeviceBuffer::<u16>::alloc(nt * c)?, DeviceBuffer::<u16>::alloc(nt * c)?);
        k.sconv_dyn_ref(s, pa.ptr(), c, dx.ptr(), c, ds.ptr(), dd.ptr(), c / 128 * 4, ta.ptr(), nt, c, spec)?;
        k.sconv_dyn(s, pb.ptr(), c, dx.ptr(), c, ds.ptr(), dd.ptr(), c / 128 * 4, tb_.ptr(), nt, c, spec)?;
        s.sync()?;
        let same16 = |a: &DeviceBuffer<u16>, b: &DeviceBuffer<u16>, n: usize| -> Result<bool> {
            let (mut x1, mut x2) = (vec![0u16; n], vec![0u16; n]);
            memcpy_dtoh(&mut x1, a.ptr())?;
            memcpy_dtoh(&mut x2, b.ptr())?;
            Ok(x1 == x2)
        };
        let same32 = |a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, n: usize| -> Result<bool> {
            let (x1, x2) = (down32(a, n)?, down32(b, n)?);
            Ok(x1.iter().zip(&x2).all(|(p, q)| p.to_bits() == q.to_bits()))
        };
        let r = [same16(&oa, &ob, nt * c)?, same32(&sa, &sb, st0.len())?, same16(&pa, &pb, nt * c)?, same32(&ta, &tb_, st0.len())?];
        println!("{:<16} c {c} rows {nt} spec {spec}: out {} state {} | dyn out {} state {}", "sconv_par", r[0], r[1], r[2], r[3]);
        ok &= r.iter().all(|&v| v);
    }
    for (m, n, kk, f32o) in [(2048usize, 384usize, 4608usize, true), (2048, 384, 4608, false), (70, 24, 4608, false), (300, 16, 4608, false),
        (16, 384, 4608, true), (2047, 130, 4608, true)] {
        let a = g.bf(m * kk, 1.0);
        let w = g.bf(n * kk, 0.05);
        let (da, dw) = (d16(&a)?, d16(&w)?);
        let bytes = if f32o { 4 } else { 2 };
        let (ca, cb) = (DeviceBuffer::<u8>::alloc(m * n * bytes)?, DeviceBuffer::<u8>::alloc(m * n * bytes)?);
        k.gemm_ref(s, ca.ptr(), n, f32o, da.ptr(), kk, dw.ptr(), m, n, kk)?;
        k.gemm(s, cb.ptr(), n, f32o, da.ptr(), kk, dw.ptr(), m, n, kk)?;
        s.sync()?;
        let (mut x1, mut x2) = (vec![0u8; m * n * bytes], vec![0u8; m * n * bytes]);
        memcpy_dtoh(&mut x1, ca.ptr())?;
        memcpy_dtoh(&mut x2, cb.ptr())?;
        println!("{:<16} m {m} n {n} k {kk} f32 {f32o}: {}", "sgemm", if x1 == x2 { "bitwise" } else { "DIFFERENT" });
        ok &= x1 == x2;
    }
    println!("{:<16} row-parallel convolutions and tiled GEMMs == reference kernels: {}", "ew", if ok { "bitwise" } else { "DIFFERENT" });
    if !ok {
        *bad = true;
    }
    Ok(())
}

/// INKS_KTEST_EWBENCH=rows: time the reference and the new convolutions / GEMMs at the Small prompt shapes (20 calls).
fn ew_bench(k: &Kern, s: &Stream, g: &mut Rng, rows: usize) -> Result<()> {
    let d = 4608usize;
    let x = DeviceBuffer::from_slice(&g.bf(rows * d, 1.0))?;
    let w = DeviceBuffer::from_slice(&g.bf(d * 4, 0.5))?;
    let wr = DeviceBuffer::from_slice(&g.bf(384 * d, 0.05))?;
    let st = DeviceBuffer::<f32>::zeroed(3 * d)?;
    let out = DeviceBuffer::<u16>::alloc(rows * d)?;
    let cf = DeviceBuffer::<f32>::alloc(rows * 384)?;
    let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
        f()?;
        s.sync()?;
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            f()?;
        }
        s.sync()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3 / 20.0)
    };
    for c in [512usize, 4608] {
        let r = time(&|| k.sconv_ref(s, out.ptr(), c, x.ptr(), c, w.ptr(), st.ptr(), rows, c, false))?;
        let p = time(&|| k.sconv(s, out.ptr(), c, x.ptr(), c, w.ptr(), st.ptr(), rows, c, false))?;
        println!("ewbench rows {rows} sconv c {c}: reference {r:.3} ms, row-parallel {p:.3} ms");
    }
    for n in [384usize, 24] {
        let r = time(&|| k.gemm_ref(s, cf.ptr(), n, true, x.ptr(), d, wr.ptr(), rows, n, d))?;
        let p = time(&|| k.gemm(s, cf.ptr(), n, true, x.ptr(), d, wr.ptr(), rows, n, d))?;
        println!("ewbench rows {rows} gemm n {n} k {d}: reference {r:.3} ms, tiled {p:.3} ms");
    }
    Ok(())
}

fn main() -> Result<()> {
    let _ctx = fe_cuda::Context::new(0)?;
    let k = Kern::load()?;
    let s = Stream::new()?;
    let mut g = Rng(0x9e3779b97f4a7c15);
    let mut bad = false;
    if let Ok(r) = std::env::var("INKS_KTEST_EWBENCH") {
        return ew_bench(&k, &s, &mut g, r.parse().unwrap_or(2048));
    }
    if std::env::var("INKS_KTEST_EW").is_ok() {
        ew_tests(&k, &s, &mut g, &mut bad)?;
        if bad {
            bail!("row-parallel kernels self-test failed");
        }
        println!("all ok");
        return Ok(());
    }
    if let Ok(spec) = std::env::var("INKS_KTEST_BENCH") {
        return tc_bench(&k, &s, &mut g, &spec);
    }
    if std::env::var("INKS_KTEST_SW2").is_ok() {
        return sw2_tests(&k, &s, &mut g);
    }
    if std::env::var("INKS_KTEST_TC").is_ok() {
        tc_tests(&k, &s, &mut g, &mut bad)?;
        if bad {
            bail!("tensor-core attention self-test failed");
        }
        println!("all ok");
        return Ok(());
    }
    // GEMM: c = a . w^T
    {
        let (m, n, kk) = (70, 96, 4608);
        let a = g.bf(m * kk, 1.0);
        let wt = g.bf(n * kk, 0.05);
        let (da, dw) = (DeviceBuffer::from_slice(&a)?, DeviceBuffer::from_slice(&wt)?);
        let c = DeviceBuffer::<f32>::alloc(m * n)?;
        k.gemm(&s, c.ptr(), n, true, da.ptr(), kk, dw.ptr(), m, n, kk)?;
        s.sync()?;
        let (af, wf) = (w(&a), w(&wt));
        let want: Vec<f32> = (0..m * n).map(|i| (0..kk).map(|j| af[i / n * kk + j] * wf[i % n * kk + j]).sum()).collect();
        report("gemm f32", &down32(&c, m * n)?, &want, 1e-5, &mut bad);
    }
    // attention residual: 3 blocks + f32 current, 3 queries, dim 4608
    {
        let (rows, dim, nb, nq) = (5, 4608, 3, 3);
        let bl = g.bf(nb * rows * dim, 2.0);
        let hs: Vec<f32> = (0..rows * dim).map(|_| g.f() * 3.0).collect();
        let q: Vec<f32> = (0..nq * dim).map(|_| g.f() * 0.2).collect();
        let (db, dh, dq) = (DeviceBuffer::from_slice(&bl)?, DeviceBuffer::from_slice(&hs)?, DeviceBuffer::from_slice(&q)?);
        let out = DeviceBuffer::<f32>::alloc(rows * nq * dim)?;
        k.blockres(&s, out.ptr(), db.ptr(), rows * dim, nb, dh.ptr(), true, dim, dq.ptr(), nq, dim, rows)?;
        s.sync()?;
        let bf = w(&bl);
        let mut want = vec![0f32; rows * nq * dim];
        for t in 0..rows {
            let st: Vec<Vec<f32>> = (0..=nb)
                .map(|i| {
                    let x: Vec<f32> = if i < nb { bf[i * rows * dim + t * dim..][..dim].to_vec() } else { hs[t * dim..][..dim].to_vec() };
                    let inv = 1.0 / ((x.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-6).sqrt());
                    x.iter().map(|v| v * inv).collect()
                })
                .collect();
            for qq in 0..nq {
                let lg: Vec<f32> = st.iter().map(|x| x.iter().zip(&q[qq * dim..]).map(|(a, b)| a * b).sum::<f32>() / (dim as f32).sqrt()).collect();
                let m = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = lg.iter().map(|v| (v - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for dd in 0..dim {
                    want[t * nq * dim + qq * dim + dd] = (0..=nb).map(|i| e[i] / z * st[i][dd]).sum();
                }
            }
        }
        report("blockres", &down32(&out, rows * nq * dim)?, &want, 1e-5, &mut bad);
    }
    // dynamic short convolution: 512 channels (4 heads), 9 rows
    {
        let (rows, c) = (9, 512);
        let x = g.bf(rows * c, 1.0);
        let stat = g.bf(4 * c, 0.5);
        let dw = g.bf(rows * 16, 0.5);
        let (dx, ds, dd) = (DeviceBuffer::from_slice(&x)?, DeviceBuffer::from_slice(&stat)?, DeviceBuffer::from_slice(&dw)?);
        let st = DeviceBuffer::<f32>::zeroed(3 * c)?;
        let out = DeviceBuffer::<u16>::alloc(rows * c)?;
        k.sconv_dyn(&s, out.ptr(), c, dx.ptr(), c, ds.ptr(), dd.ptr(), 16, st.ptr(), rows, c, false)?;
        s.sync()?;
        let (xf, sf, df) = (w(&x), w(&stat), w(&dw));
        let want: Vec<f32> = (0..rows * c)
            .map(|i| {
                let (t, ch) = (i / c, i % c);
                let mut y = 0f32;
                for lag in 0..4 {
                    if t >= lag {
                        y += xf[(t - lag) * c + ch] * (sf[lag * c + ch] + df[t * 16 + ch / 128 * 4 + lag]);
                    }
                }
                rb((y + xf[t * c + ch]) / 3.0)
            })
            .collect();
        report("sconv_dyn", &down16(&out, rows * c)?, &want, 4e-3, &mut bad);
    }
    // reference attention: 12 heads over 3 kv heads (gqa 4), 40 rows, rel 32, window 16 and 0
    for window in [16usize, 0] {
        let (rows, hq, hk, rel) = (40, 12, 3, 32);
        let q = g.bf(rows * hq * 128, 0.3);
        let kk = g.bf(rows * hk * 128, 0.3);
        let v = g.bf(rows * hk * 128, 1.0);
        let rs = g.bf(rows * hq * 16, 0.5);
        let proj = g.bf(16 * rel, 0.5);
        let sink = g.bf(rows * hq, 1.0);
        let d = |x: &Vec<u16>| DeviceBuffer::from_slice(x);
        let (dq, dk, dv, dr, dp, dsk) = (d(&q)?, d(&kk)?, d(&v)?, d(&rs)?, d(&proj)?, d(&sink)?);
        let out = DeviceBuffer::<u16>::alloc(rows * hq * 128)?;
        k.attn_ref(&s, out.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), dp.ptr(), dsk.ptr(), hq, hk, rel, window, rows)?;
        s.sync()?;
        let (qf, kf, vf, rf, pf, sf) = (w(&q), w(&kk), w(&v), w(&rs), w(&proj), w(&sink));
        let mut want = vec![0f32; rows * hq * 128];
        for i in 0..rows {
            for h in 0..hq {
                let kh = h / (hq / hk);
                let mut sc = Vec::new();
                for j in 0..=i {
                    if window > 0 && i - j >= window {
                        continue;
                    }
                    let dot: f32 = (0..128).map(|e| qf[(i * hq + h) * 128 + e] * kf[(j * hk + kh) * 128 + e]).sum();
                    let mut s_ = rb(rb(dot) * 0.088388347648318);
                    if i - j < rel {
                        let b: f32 = (0..16).map(|cc| rf[(i * hq + h) * 16 + cc] * pf[cc * rel + i - j]).sum();
                        s_ = rb(s_ + rb(b));
                    }
                    sc.push((j, s_));
                }
                let sk = sf[i * hq + h];
                let m = sc.iter().map(|x| x.1).fold(sk, f32::max);
                let z: f32 = sc.iter().map(|x| (x.1 - m).exp()).sum::<f32>() + (sk - m).exp();
                for e in 0..128 {
                    let o: f32 = sc.iter().map(|&(j, s_)| rb((s_ - m).exp() / z) * vf[(j * hk + kh) * 128 + e]).sum();
                    want[(i * hq + h) * 128 + e] = rb(o);
                }
            }
        }
        report(&format!("attn_ref w{window}"), &down16(&out, rows * hq * 128)?, &want, 4e-3, &mut bad);
    }
    // cache attention: against attn_ref at pos0 0, and chunked (28 + 12 rows, sliding ring of window + 12 slots) == one chunk, bitwise
    for window in [16usize, 0] {
        let (rows, hq, hk, rel) = (40, 12, 3, 32);
        let q = g.bf(rows * hq * 128, 0.3);
        let kk = g.bf(rows * hk * 128, 0.3);
        let v = g.bf(rows * hk * 128, 1.0);
        let rs = g.bf(rows * hq * 16, 0.5);
        let proj = g.bf(16 * rel, 0.5);
        let sink = g.bf(rows * hq, 1.0);
        let d = |x: &Vec<u16>| DeviceBuffer::from_slice(x);
        let (dq, dk, dv, dr, dp, dsk) = (d(&q)?, d(&kk)?, d(&v)?, d(&rr(&rs))?, d(&proj)?, d(&sink)?);
        let kw = hk * 128;
        let one = DeviceBuffer::<u16>::alloc(rows * hq * 128)?;
        let refo = DeviceBuffer::<u16>::alloc(rows * hq * 128)?;
        k.attn_ref(&s, refo.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), dp.ptr(), dsk.ptr(), hq, hk, rel, window, rows)?;
        k.attn_cache(&s, one.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), dp.ptr(), dsk.ptr(), hq, hk, rel, window, 0, rows, rows)?;
        s.sync()?;
        report(&format!("attn_cache w{window}"), &down16(&one, rows * hq * 128)?, &down16(&refo, rows * hq * 128)?, 4e-3, &mut bad);
        // chunked through a ring cache
        let ring = if window > 0 { window + 12 } else { rows };
        let (kc, vc) = (DeviceBuffer::<u16>::alloc(ring * kw)?, DeviceBuffer::<u16>::alloc(ring * kw)?);
        let two = DeviceBuffer::<u16>::alloc(rows * hq * 128)?;
        for (p0, n) in [(0usize, 28usize), (28, 12)] {
            k.kv_store(&s, kc.ptr(), dk.ptr().add::<u16>(p0 * kw), kw, p0, ring, n)?;
            k.kv_store(&s, vc.ptr(), dv.ptr().add::<u16>(p0 * kw), kw, p0, ring, n)?;
            k.attn_cache(&s, two.ptr().add::<u16>(p0 * hq * 128), dq.ptr().add::<u16>(p0 * hq * 128), kc.ptr(), vc.ptr(),
                dr.ptr().add::<u16>(p0 * hq * 16), dp.ptr(), dsk.ptr().add::<u16>(p0 * hq), hq, hk, rel, window, p0, ring, n)?;
        }
        s.sync()?;
        let (x1, x2) = (down16(&one, rows * hq * 128)?, down16(&two, rows * hq * 128)?);
        let same = x1.iter().zip(&x2).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("{:<16} chunked through a ring of {ring} == one chunk: {}", format!("attn_cache w{window}"), if same { "bitwise" } else { "DIFFERENT" });
        if !same {
            bad = true;
        }
    }
    // 6-bit K / V: attention against the bf16 one (6-bit noise), chunked through a 64-slot ring == one chunk (bitwise)
    {
        let (rows, hq, hk, rel) = (40, 12, 3, 32);
        let q = g.bf(rows * hq * 128, 0.3);
        let kk = g.bf(rows * hk * 128, 0.3);
        let v = g.bf(rows * hk * 128, 1.0);
        let rs = g.bf(rows * hq * 16, 0.5);
        let proj = g.bf(16 * rel, 0.5);
        let sink = g.bf(rows * hq, 1.0);
        let d = |x: &Vec<u16>| DeviceBuffer::from_slice(x);
        let (dq, dk, dv, dr, dp, dsk) = (d(&q)?, d(&kk)?, d(&v)?, d(&rs)?, d(&proj)?, d(&sink)?);
        let ring = 64;
        let rec = ring * hk * 104;
        let (k6, v6) = (DeviceBuffer::<u8>::alloc(rec)?, DeviceBuffer::<u8>::alloc(rec)?);
        let refo = DeviceBuffer::<u16>::alloc(rows * hq * 128)?;
        k.attn_cache(&s, refo.ptr(), dq.ptr(), dk.ptr(), dv.ptr(), dr.ptr(), dp.ptr(), dsk.ptr(), hq, hk, rel, 0, 0, rows, rows)?;
        let one = DeviceBuffer::<u16>::alloc(rows * hq * 128)?;
        k.kv_store6(&s, k6.ptr(), dk.ptr(), hk, 0, ring, rows)?;
        k.kv_store6(&s, v6.ptr(), dv.ptr(), hk, 0, ring, rows)?;
        k.attn_cache6(&s, one.ptr(), dq.ptr(), k6.ptr(), v6.ptr(), dr.ptr(), dp.ptr(), dsk.ptr(), hq, hk, rel, 0, 0, ring, rows)?;
        s.sync()?;
        report("attn 6-bit kv", &down16(&one, rows * hq * 128)?, &down16(&refo, rows * hq * 128)?, 5e-2, &mut bad);
        let two = DeviceBuffer::<u16>::alloc(rows * hq * 128)?;
        let kw = hk * 128;
        for (p0, n) in [(0usize, 28usize), (28, 12)] {
            k.kv_store6(&s, k6.ptr(), dk.ptr().add::<u16>(p0 * kw), hk, p0, ring, n)?;
            k.kv_store6(&s, v6.ptr(), dv.ptr().add::<u16>(p0 * kw), hk, p0, ring, n)?;
            k.attn_cache6(&s, two.ptr().add::<u16>(p0 * hq * 128), dq.ptr().add::<u16>(p0 * hq * 128), k6.ptr(), v6.ptr(),
                dr.ptr().add::<u16>(p0 * hq * 16), dp.ptr(), dsk.ptr().add::<u16>(p0 * hq), hq, hk, rel, 0, p0, ring, n)?;
        }
        s.sync()?;
        let (x1, x2) = (down16(&one, rows * hq * 128)?, down16(&two, rows * hq * 128)?);
        let same = x1.iter().zip(&x2).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("{:<16} chunked == one chunk: {}", "attn 6-bit kv", if same { "bitwise" } else { "DIFFERENT" });
        if !same {
            bad = true;
        }
    }
    tc_tests(&k, &s, &mut g, &mut bad)?;
    ew_tests(&k, &s, &mut g, &mut bad)?;
    // router picks: 384 experts, top 8
    {
        let (rows, e, topk) = (6, 384, 8);
        let lg: Vec<f32> = (0..rows * e).map(|_| g.f() * 4.0).collect();
        let bias: Vec<f32> = (0..e).map(|_| g.f() * 0.1).collect();
        let (dl, db) = (DeviceBuffer::from_slice(&lg)?, DeviceBuffer::from_slice(&bias)?);
        let ids = DeviceBuffer::<i32>::alloc(rows * topk)?;
        let wts = DeviceBuffer::<f32>::alloc(rows * topk)?;
        k.router_pick(&s, ids.ptr(), wts.ptr(), dl.ptr(), db.ptr(), e, topk, 8.0, rows)?;
        s.sync()?;
        let mut gi = vec![0i32; rows * topk];
        memcpy_dtoh(&mut gi, ids.ptr())?;
        let gw = down32(&wts, rows * topk)?;
        let mut wi = Vec::new();
        let mut ww = Vec::new();
        for r in 0..rows {
            let sg: Vec<f32> = (0..e).map(|x| 1.0 / (1.0 + (-lg[r * e + x]).exp())).collect();
            let mut idx: Vec<usize> = (0..e).collect();
            idx.sort_by(|&a, &b| (sg[b] + bias[b]).partial_cmp(&(sg[a] + bias[a])).unwrap().then(a.cmp(&b)));
            let mut top: Vec<usize> = idx[..topk].to_vec();
            top.sort();
            let sum: f32 = top.iter().map(|&x| sg[x]).sum();
            for &x in &top {
                wi.push(x as i32);
                ww.push(sg[x] / (sum + 1e-20) * 8.0);
            }
        }
        if gi != wi {
            println!("router picks     FAIL (ids differ)");
            bad = true;
        } else {
            report("router weights", &gw, &ww, 1e-5, &mut bad);
        }
    }
    if bad {
        bail!("kernel self-test failed");
    }
    println!("all ok");
    Ok(())
}

/// INKS_KTEST_SW2=1: Kern::gemm_small2 (inksd_gemm_sw2) against gemm_small (ink_gemm_sw) bit for bit, on the draft head's
/// shapes at world 1 and 2 (q, k / v, o, gate / up, down) with 1..=16 rows, odd N, row strides wider than K and a C stride
/// wider than N; then the time of both on 8 rows (median of 50, weights larger than L2 cycled so each call streams them).
fn sw2_tests(k: &Kern, s: &Stream, g: &mut Rng) -> Result<()> {
    let shapes: Vec<(usize, usize)> = vec![(6144, 4608), (3072, 4608), (1024, 4608), (512, 4608), (4608, 6144), (4608, 3072),
        (18432, 4608), (9216, 4608), (4608, 18432), (4608, 9216), (1000, 4608), (40, 512), (8, 256), (33, 768)];
    let mut bad = 0;
    for &(n, kk) in &shapes {
        for &m in &[1usize, 2, 7, 8, 9, 16] {
            let (lda, ldc) = (kk + 256, n + 24);
            let a = DeviceBuffer::from_slice(&g.bf(m * lda, 1.0))?;
            let w = DeviceBuffer::from_slice(&g.bf(n * kk, 0.05))?;
            let c1 = DeviceBuffer::from_slice(&vec![0x7fc0u16; m * ldc])?;
            let c2 = DeviceBuffer::from_slice(&vec![0x7fc0u16; m * ldc])?;
            k.gemm_small(s, c1.ptr(), ldc, a.ptr(), lda, w.ptr(), m, n, kk)?;
            k.gemm_small2(s, c2.ptr(), ldc, a.ptr(), lda, w.ptr(), m, n, kk)?;
            s.sync()?;
            let (h1, h2) = (c1.to_vec()?, c2.to_vec()?);
            let diff = h1.iter().zip(&h2).filter(|(x, y)| x != y).count();
            if diff > 0 {
                bad += 1;
                println!("sw2 FAIL n {n} k {kk} m {m}: {diff} of {} values differ", h1.len());
            }
        }
    }
    println!("sw2: {} shapes x 6 row counts, {bad} differ from gemm_small", shapes.len());
    // timing: 8 rows; several weight copies so a call does not find its weights in L2
    for &(n, kk) in &[(3072usize, 4608usize), (512, 4608), (4608, 3072), (9216, 4608), (4608, 9216), (6144, 4608), (1024, 4608),
        (18432, 4608), (4608, 18432)] {
        let copies = (256usize << 20).div_ceil(n * kk * 2).max(2);
        let ws: Vec<DeviceBuffer<u16>> = (0..copies).map(|_| DeviceBuffer::from_slice(&g.bf(n * kk, 0.05))).collect::<std::result::Result<_, _>>()?;
        let a = DeviceBuffer::from_slice(&g.bf(8 * kk, 1.0))?;
        let c = DeviceBuffer::<u16>::zeroed(8 * n)?;
        let mut t = [Vec::new(), Vec::new()];
        for rep in 0..50 {
            for (v, tv) in t.iter_mut().enumerate() {
                let wp = ws[(rep * 2 + v) % copies].ptr();
                s.sync()?;
                let t0 = std::time::Instant::now();
                for j in 0..16 {
                    let wp = if j == 0 { wp } else { ws[(rep * 2 + v + j) % copies].ptr() };
                    if v == 0 {
                        k.gemm_small(s, c.ptr(), n, a.ptr(), kk, wp, 8, n, kk)?;
                    } else {
                        k.gemm_small2(s, c.ptr(), n, a.ptr(), kk, wp, 8, n, kk)?;
                    }
                }
                s.sync()?;
                tv.push(t0.elapsed().as_secs_f64() / 16.0);
            }
        }
        for tv in t.iter_mut() {
            tv.sort_by(|x, y| x.partial_cmp(y).unwrap());
        }
        let gb = (n * kk * 2) as f64 / 1e9;
        println!("8 rows n {n} k {kk}: gemm_small {:.1} us {:.0} GB/s | gemm_small2 {:.1} us {:.0} GB/s", t[0][25] * 1e6, gb / t[0][25],
            t[1][25] * 1e6, gb / t[1][25]);
    }
    if bad > 0 {
        bail!("gemm_small2 differs from gemm_small");
    }
    println!("all ok");
    Ok(())
}
