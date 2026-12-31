//! museg-dfbench: synthetic timing of the DFlash2 drafter linears (one TP2 rank) on the visible card, no weights.
//! Shapes as in dflash.rs split: qkv 6144x6656, o 6656x4096, gu 19968x6656, down 6656x9984, bf proj 1664x6656 x2,
//! hproj 256x6656, lm_head 101024x6656. Rows given on the command line (default 64,48,36,32,24,16).
use anyhow::Result;
use fe_cuda::{DevPtr, DeviceBuffer, Module, Stream};
use fe_muse::engine::{D, LDQKVG};

const PROJ: usize = 1664;
const GB_KS: usize = D / 64 / 8;
const GB_ROWS: usize = 32;

fn gemv_ctas() -> usize { std::env::var("MUSE_GEMV_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(280) }

fn ks_of(n: usize, k: usize, rows: usize) -> usize {
    let ctas = n.div_ceil(128);
    let kst = k / 64;
    let mut ks = gemv_ctas().div_ceil(ctas).clamp(1, 8);
    while ks > 1 && kst / ks < 8 { ks -= 1; }
    let gpart = 8 * 32 * LDQKVG;
    while ks > 1 && ks * rows.min(32) * n > gpart { ks -= 1; }
    ks
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let rows_v: Vec<usize> = if a.len() > 1 { a[1..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![64, 48, 36, 32, 24, 16] };
    let reps: usize = std::env::var("DFB_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
    let cu = fe_cuda::Context::new(0)?;
    let s = Stream::new()?;
    let m = Module::load(fe_muse::K_MUSE_CUBIN)?;
    let f = |n: &str| m.function(n);
    let xbf = f("muse_x_bf16")?;
    let g4ms = f("muse_gemv4ms1")?; g4ms.set_max_dynamic_smem(64 * 144)?;
    let g4ms0 = f("muse_gemv4ms")?; g4ms0.set_max_dynamic_smem(64 * 528)?;
    let g4m = f("muse_gemv4m")?;
    let red = f("muse_gemv416_red")?;
    let gemvb = f("muse_df_gemvb")?; gemvb.set_max_dynamic_smem((GB_ROWS * (32 * 8 + 4) * 4) as u32)?;
    let gred = f("muse_gemv416_red")?;
    let attn = f("muse_df_attn")?;
    let attn2 = f("muse_df_attn2")?;
    let attn4 = f("muse_df_attn4")?;
    let ones = DeviceBuffer::from_slice(&vec![1.0f32; PROJ.max(D)])?;
    let nv: Vec<(&str, usize, usize)> = vec![("qkv", 6144, D), ("o", 6656, 4096), ("gu", 19968, D), ("down", 6656, 9984)];
    let mut ws = vec![];
    for &(name, n, k) in &nv {
        let codes = DeviceBuffer::<u8>::zeroed(n * k / 2)?;
        let sf = DeviceBuffer::<u8>::zeroed(n * k / 16)?;
        let wsc = DeviceBuffer::<f32>::zeroed(n)?;
        let mut x = DeviceBuffer::<f32>::zeroed(64 * k)?;
        for i in 0..x.len() { x.copy_from(&vec![0.01f32; 64 * k])?; break; }
        let y = DeviceBuffer::<f32>::zeroed(64 * n)?;
        let part = DeviceBuffer::<f32>::zeroed(8 * 64 * n)?;
        let xb = DeviceBuffer::<u32>::zeroed(64 * k / 2)?;
        ws.push((name, n, k, codes, sf, wsc, x, y, part, xb));
    }
    // bf16 weights for att/mlp proj (1664x6656) and hproj (256x6656)
    let bf_proj = DeviceBuffer::<u16>::zeroed(PROJ * D)?;
    let bf_h = DeviceBuffer::<u16>::zeroed(256 * D)?;
    let bh_in = DeviceBuffer::<f32>::zeroed(64 * D)?;
    let bh_out = DeviceBuffer::<f32>::zeroed(64 * PROJ)?;
    let bh_hout = DeviceBuffer::<f32>::zeroed(64 * 256)?;
    let gbp = DeviceBuffer::<f32>::zeroed(GB_KS * GB_ROWS * PROJ)?;
    let gbph = DeviceBuffer::<f32>::zeroed(GB_KS * GB_ROWS * 256)?;
    // lm_head rank slice
    let vh = 101024usize;
    let mut lh_codes = DeviceBuffer::<u8>::zeroed(vh * D / 2)?;
    let mut lh_sf = DeviceBuffer::<u8>::zeroed(vh * D / 16)?;
    let mut lh_ws = DeviceBuffer::<f32>::zeroed(vh)?;
    let mut lh_x = DeviceBuffer::<f32>::zeroed(64 * D)?;
    let lh_y = DeviceBuffer::<f32>::zeroed(64 * vh)?;
    let lh_xb = DeviceBuffer::<u32>::zeroed(64 * D / 2)?;
    let _ = (&bh_in, &bh_out, &bh_hout, &gbp, &gbph, &lh_x, &lh_y, &lh_xb);

    // Synthetic DFlash drafter attention: CPS ring, 4 slots, absolute positions that wrap the ring.
    let cps = 2304usize;
    let kvd = 1024usize;
    let ldq = 6144usize;
    let ld_attn_out = 32 * 128usize;
    let mut rng = 0x1234abcdu32;
    let mut nxt = || { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; rng };
    let kvlen = 4 * cps * kvd;
    let kvu: Vec<u16> = (0..kvlen).map(|_| 0x3800u16 | ((nxt() & 0x03ff) as u16) | (((nxt() & 1) as u16) << 15)).collect();
    let vvu: Vec<u16> = (0..kvlen).map(|_| 0x3800u16 | ((nxt() & 0x03ff) as u16) | (((nxt() & 1) as u16) << 15)).collect();
    let kc = DeviceBuffer::from_slice(&kvu)?;
    let vc = DeviceBuffer::from_slice(&vvu)?;
    let qv: Vec<f32> = (0..64 * ldq).map(|_| ((nxt() % 2001) as f32 - 1000.0) * 1e-5).collect();
    let qbuf = DeviceBuffer::from_slice(&qv)?;
    let posv: Vec<u32> = (0..64).map(|r| 3008 + (r / 16) as u32 * 16 + (r % 16) as u32).collect();
    let posb = DeviceBuffer::from_slice(&posv)?;
    let cbv: Vec<u64> = (0..64).map(|r| ((r / 16) as u64 * cps as u64 * kvd as u64)).collect();
    let cbb = DeviceBuffer::from_slice(&cbv)?;
    let out0 = DeviceBuffer::<f32>::zeroed(64 * ld_attn_out)?;
    let out1 = DeviceBuffer::<f32>::zeroed(64 * ld_attn_out)?;
    let launch_attn = |f: &fe_cuda::Function, out: &DeviceBuffer<f32>, rows: usize, kind: u8| -> Result<()> {
        let (blk, gy) = match kind {
            1 => (128u32, (rows / 2) as u32),
            2 => (512u32, (rows / 4) as u32),
            _ => (128u32, rows as u32),
        };
        unsafe {
            s.launch(f, (8u32, gy), blk, 0, (out.ptr(), qbuf.ptr(), ldq as u32, kc.ptr(), vc.ptr(), 2048u32,
                1.0f32 / 128.0f32.sqrt(), posb.ptr(), cbb.ptr(), cps as u32))?;
        }
        Ok(())
    };

    if std::env::var_os("DFB_CHECK").is_some() {
        for &rows in &[64usize, 48, 32, 16] {
            launch_attn(&attn, &out0, rows, 0)?;
            s.sync()?;
            let a = out0.to_vec()?;
            for (name, f, kind) in [("attn2", &attn2, 1u8), ("attn4", &attn4, 2u8)] {
                launch_attn(f, &out1, rows, kind)?;
                s.sync()?;
                let b = out1.to_vec()?;
                let d = a[..rows * ld_attn_out].iter().zip(&b[..rows * ld_attn_out]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                println!("check {} rows {:2}: {} diffs of {}", name, rows, d, rows * ld_attn_out);
                if d > 0 {
                    let i = a[..rows * ld_attn_out].iter().zip(&b[..rows * ld_attn_out]).position(|(p, q)| p.to_bits() != q.to_bits()).unwrap();
                    println!("  first diff at {}: new {:?} old {:?}", i, b[i], a[i]);
                }
            }
        }
        let mut rng = 123456789u32;
        let mut nxt = || { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; rng };
        for (_, n, k, codes, sf, wsc, x, _, _, _) in ws.iter_mut() {
            let cv: Vec<u8> = (0..codes.len()).map(|_| nxt() as u8).collect();
            let sv: Vec<u8> = (0..sf.len()).map(|_| (nxt() & 0x6f) as u8).collect();
            codes.copy_from(&cv)?; sf.copy_from(&sv)?;
            wsc.copy_from(&vec![1.0f32; *n])?;
            x.copy_from(&vec![0.01f32; 64 * *k])?;
        }
        {
            let cv: Vec<u8> = (0..lh_codes.len()).map(|_| nxt() as u8).collect();
            let sv: Vec<u8> = (0..lh_sf.len()).map(|_| (nxt() & 0x6f) as u8).collect();
            lh_codes.copy_from(&cv)?; lh_sf.copy_from(&sv)?;
            lh_ws.copy_from(&vec![1.0f32; vh])?;
            lh_x.copy_from(&vec![0.01f32; 64 * D])?;
        }
        let g4m = f("muse_gemv4m")?;
        let mut bad = 0usize;
        let mut tot = 0usize;
        for &rows in &[64usize, 29, 16] {
            for (name, n, k, codes, sf, wsc, x, y, part, xb) in ws.iter_mut() {
                let ks = ks_of(*n, *k, rows);
                let sm = (rows.div_ceil(8) * 8 * 144) as u32;
                unsafe { s.launch(&xbf, ((rows * *k / 2) as u32).div_ceil(256), 256, 0, (xb.ptr(), x.ptr(), *k as u32, rows as u32, *k as u32))?; }
                unsafe { s.launch(&g4ms, ((*n / 128) as u32, ks as u32), 256, sm, (y.ptr(), *n as u32, part.ptr(), xb.ptr(), rows as u32, *k as u32, codes.ptr(), sf.ptr(), wsc.ptr(), *n as u32, 1.0f32, ks as u32))?; }
                if ks > 1 { unsafe { s.launch(&red, ((rows * *n) as u32).div_ceil(256), 256, 0, (y.ptr(), *n as u32, part.ptr(), ks as u32, rows as u32, *n as u32, wsc.ptr(), 1.0f32))?; } }
                s.sync()?; let a = y.to_vec()?;
                unsafe { s.launch(&g4ms0, ((*n / 128) as u32, ks as u32), 256, (rows.div_ceil(8) * 8 * 528) as u32, (y.ptr(), *n as u32, part.ptr(), xb.ptr(), rows as u32, *k as u32, codes.ptr(), sf.ptr(), wsc.ptr(), *n as u32, 1.0f32, ks as u32))?; }
                if ks > 1 { unsafe { s.launch(&red, ((rows * *n) as u32).div_ceil(256), 256, 0, (y.ptr(), *n as u32, part.ptr(), ks as u32, rows as u32, *n as u32, wsc.ptr(), 1.0f32))?; } }
                s.sync()?; let b = y.to_vec()?;
                unsafe { s.launch(&g4m, ((*n / 128) as u32, ks as u32), 256, 0, (y.ptr(), *n as u32, part.ptr(), xb.ptr(), rows as u32, *k as u32, codes.ptr(), sf.ptr(), wsc.ptr(), *n as u32, 1.0f32, ks as u32))?; }
                if ks > 1 { unsafe { s.launch(&red, ((rows * *n) as u32).div_ceil(256), 256, 0, (y.ptr(), *n as u32, part.ptr(), ks as u32, rows as u32, *n as u32, wsc.ptr(), 1.0f32))?; } }
                s.sync()?; let c = y.to_vec()?;
                let dd = b.iter().zip(&c).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                println!("  old-vs-g4m {} diffs", dd);
                let d = a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                println!("check {:8} rows {:2} ks {}: {} diffs of {}", name, rows, ks, d, a.len());
                if d>0 { let bb=&b; let i=a.iter().zip(bb).position(|(p,q)| p.to_bits()!=q.to_bits()).unwrap(); println!("  first diff at {}: new {:?} old {:?} (bits {:08x} {:08x})", i, a[i], bb[i], a[i].to_bits(), bb[i].to_bits()); }
                bad += d; tot += a.len();
            }
            let call_lh = |f: &fe_cuda::Function, dynb: u32| -> Result<Vec<f32>> {
                unsafe {
                    s.launch(&xbf, ((rows * D / 2) as u32).div_ceil(256), 256, 0, (lh_xb.ptr(), lh_x.ptr(), D as u32, rows as u32, D as u32))?;
                    s.launch(f, ((vh / 128) as u32, 1u32), 256, dynb,
                        (lh_y.ptr(), vh as u32, lh_x.ptr(), lh_xb.ptr(), rows as u32, D as u32, lh_codes.ptr(), lh_sf.ptr(), lh_ws.ptr(), vh as u32, 1.0f32, 1u32))?;
                }
                s.sync()?; Ok(lh_y.to_vec()?)
            };
            let a = call_lh(&g4ms, (rows.div_ceil(8) * 8 * 144) as u32)?;
            let b = call_lh(&g4ms0, (rows.div_ceil(8) * 8 * 528) as u32)?;
            let d = a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            println!("check {:8} rows {:2} ks 1: {} diffs of {}", "lm_head", rows, d, a.len());
            bad += d; tot += a.len();
        }
        println!("DFB_CHECK: {} diffs of {} values", bad, tot);
        return Ok(());
    }

    println!("{:<8} {:>4} {:>7} {:>8} {:>10} {:>9}", "name", "rows", "ks", "MB/tot", "us", "GB/s");
    for &rows in &rows_v {
        if rows % 16 == 0 {
            for (lbl, f, kind) in [("attn", &attn, 0u8), ("attn2", &attn2, 1u8), ("attn4", &attn4, 2u8)] {
                for _ in 0..5 { launch_attn(f, &out0, rows, kind)?; }
                s.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..reps { launch_attn(f, &out0, rows, kind)?; }
                s.sync()?;
                let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                println!("{:<8} {:>4} {:>7} {:>8.1} {:>10.1} {:>9.0}", lbl, rows, 0, 0.0, us, 0.0);
            }
        }
        let mut t_tot = 0f64;
        let mut b_tot = 0usize;
        for (name, n, k, codes, sf, wsc, x, y, part, xb) in ws.iter_mut() {
            let ks = ks_of(*n, *k, rows);
            let sm = (rows.div_ceil(8) * 8 * 144) as u32;
            let call = || -> Result<()> {
                unsafe {
                    s.launch(&xbf, ((rows * *k / 2) as u32).div_ceil(256), 256, 0, (xb.ptr(), x.ptr(), *k as u32, rows as u32, *k as u32))?;
                    s.launch(&g4ms, ((*n / 128) as u32, ks as u32), 256, sm, (y.ptr(), *n as u32, part.ptr(), xb.ptr(), rows as u32,
                        *k as u32, codes.ptr(), sf.ptr(), wsc.ptr(), *n as u32, 1.0f32, ks as u32))?;
                    if ks > 1 {
                        s.launch(&red, ((rows * *n) as u32).div_ceil(256), 256, 0, (y.ptr(), *n as u32, part.ptr(), ks as u32,
                            rows as u32, *n as u32, wsc.ptr(), 1.0f32))?;
                    }
                }
                Ok(())
            };
            for _ in 0..5 { call()?; }
            s.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..reps { call()?; }
            s.sync()?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let mb = (codes.bytes() + sf.bytes()) as f64 / 1e6;
            println!("{:<8} {:>4} {:>7} {:>8.1} {:>10.1} {:>9.0}", name, rows, ks, mb, us, mb / us * 1e3);
            t_tot += us; b_tot += codes.bytes() + sf.bytes();
        }
        // bf gemvb current chunking (32 rows a pass) on att_proj shape
        for (lbl, w, x, y, gp, n) in [("proj", &bf_proj, &bh_in, &bh_out, &gbp, PROJ), ("hproj", &bf_h, &bh_in, &bh_hout, &gbph, 256usize)] {
            let rr = if lbl == "hproj" { rows.min(60) } else { rows };
            let call = || -> Result<()> {
                let mut r0 = 0;
                while r0 < rr {
                    let mm = (rr - r0).min(GB_ROWS);
                    unsafe {
                        s.launch(&gemvb, ((n.div_ceil(128)) as u32, GB_KS as u32), 256, (mm * (32 * 8 + 4) * 4) as u32,
                            (gp.ptr(), x.at(r0 * D), D as u32, mm as u32, D as u32, w.ptr(), n as u32, GB_KS as u32))?;
                        s.launch(&gred, ((mm * n) as u32).div_ceil(256), 256, 0, (y.at(r0 * n), n as u32, gp.ptr(),
                            GB_KS as u32, mm as u32, n as u32, ones.ptr(), 1.0f32))?;
                    }
                    r0 += mm;
                }
                Ok(())
            };
            for _ in 0..5 { call()?; }
            s.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..reps { call()?; }
            s.sync()?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let mb = (n * D * 2 * rr.div_ceil(GB_ROWS)) as f64 / 1e6;
            println!("{:<8} {:>4} {:>7} {:>8.1} {:>10.1} {:>9.0}", lbl, rr, 0, mb, us, mb / us * 1e3);
            if lbl == "proj" { t_tot += us * 2.0; b_tot += n * D * 2 * rr.div_ceil(GB_ROWS); }
        }
        // lm_head (ks=1)
        let call = || -> Result<()> {
            unsafe {
                s.launch(&xbf, ((rows * D / 2) as u32).div_ceil(256), 256, 0, (lh_xb.ptr(), lh_x.ptr(), D as u32, rows as u32, D as u32))?;
                s.launch(&g4ms, ((vh / 128) as u32, 1u32), 256, (rows.div_ceil(8) * 8 * 144) as u32,
                    (lh_y.ptr(), vh as u32, lh_x.ptr(), lh_xb.ptr(), rows as u32, D as u32, lh_codes.ptr(), lh_sf.ptr(), lh_ws.ptr(), vh as u32, 1.0f32, 1u32))?;
            }
            Ok(())
        };
        for _ in 0..5 { call()?; }
        s.sync()?;
        let t0 = std::time::Instant::now();
        for _ in 0..reps { call()?; }
        s.sync()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let mb = (lh_codes.bytes() + lh_sf.bytes()) as f64 / 1e6;
        println!("{:<8} {:>4} {:>7} {:>8.1} {:>10.1} {:>9.0}", "lm_head", rows, 1, mb, us, mb / us * 1e3);
        let per_layer = t_tot + us; // lm_head once, not per layer
        println!("total: linears/layer {:.0} us, draft (5 layers + lm_head) {:.0} us, weight {:.2} GB", t_tot, t_tot * 5.0 + us, (b_tot * 5 + lh_codes.bytes() + lh_sf.bytes()) as f64 / 1e9);
    }
    let _ = cu;
    Ok(())
}
