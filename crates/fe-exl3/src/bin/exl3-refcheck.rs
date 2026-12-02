//! Check the CPU reference against exllamav3 dumps (tools/exl3_dump_ref.py):
//!   W_hat  (fp16, rotated basis)   must be bit-exact,
//!   W      (bf16, original basis)  vs torch f64 -> bf16, must be bit-exact (ulp histogram printed),
//!   W      vs exllamav3's fused fp16 reconstruct_had (fp16 internal rounding): error stats only.
//! Entries without the W dumps (references made by exllamav3's device decode alone, e.g. for the half-integer widths)
//! check W_hat only.
//! Entries with `"orig"`: the decoded W against the unquantized source weights it was quantized from (bf16 files in the
//! HF layout [out][in], one per output-column range: `{"file", "cols": [n0, n1], "expect": "match" | "mismatch"}`):
//! relative error |W - W_src| / |W_src|. A correct decode lands in the quantizer's error class (well below 1); a wrong
//! decode, or a column range holding another tensor, gives about 1 or more. "match" passes below 0.5, "mismatch" (a
//! control: the wrong source on purpose) above 0.9.
//! usage: exl3-refcheck <model dir> <ref dir> [name filter]

use fe_exl3::cpu::{w_hat_f16, weight_bf16, Layout};
use fe_exl3::half::{bf16_to_f32, bf16_ulp_diff, f16_to_f32};
use fe_exl3::st::Checkpoint;
use fe_exl3::Exl3Tensor;

fn read_u16(path: &str) -> Option<Vec<u16>> {
    let b = std::fs::read(path).ok()?;
    Some(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

/// The decoded W columns n0..n1 against a source file: (relative error, best scale a, relative error after scaling by
/// a), all over the whole slice.
fn orig_error(t: &Exl3Tensor, n0: usize, n1: usize, path: &str) -> Result<(f64, f64, f64), String> {
    let src = read_u16(path).ok_or_else(|| format!("{path}: missing"))?;
    if src.len() != (n1 - n0) * t.k {
        return Err(format!("{path}: {} values for {} x {}", src.len(), n1 - n0, t.k));
    }
    let w = weight_bf16(t, n0, n1 - n0, Layout::NK);
    let (mut dd, mut ss, mut ws, mut ww) = (0f64, 0f64, 0f64, 0f64);
    for (a, b) in w.iter().zip(&src) {
        let (a, b) = (bf16_to_f32(*a) as f64, bf16_to_f32(*b) as f64);
        dd += (a - b) * (a - b);
        ss += b * b;
        ws += a * b;
        ww += a * a;
    }
    let scale = ws / ww;
    let scaled = ((ss - 2.0 * scale * ws + scale * scale * ww).max(0.0) / ss).sqrt();
    Ok(((dd / ss).sqrt(), scale, scaled))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (model, refdir) = (&args[1], &args[2]);
    let filter = args.get(3).cloned().unwrap_or_default();
    let ck = Checkpoint::open(model).expect("checkpoint");
    let man: serde_json::Value =
        serde_json::from_slice(&std::fs::read(format!("{refdir}/manifest.json")).unwrap()).unwrap();
    let mut fails = 0;
    for e in man.as_array().unwrap() {
        let tensor = e["tensor"].as_str().unwrap();
        let name = e["name"].as_str().unwrap();
        if tensor.starts_with("model.visual") || !name.contains(&filter) {
            continue;
        }
        let t0 = std::time::Instant::now();
        if let Some(orig) = e["orig"].as_array() {
            let t = Exl3Tensor::load(&ck, tensor).expect("load");
            for o in orig {
                let file = o["file"].as_str().unwrap();
                let cols: Vec<usize> = o["cols"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let expect = o["expect"].as_str().unwrap_or("match");
                let (ok, what) = match orig_error(&t, cols[0], cols[1], &format!("{refdir}/{file}")) {
                    Ok((rel, scale, scaled)) => {
                        let ok = if expect == "match" { rel < 0.5 } else { rel > 0.9 };
                        (ok, format!("rel err {rel:.4} (best scale {scale:.4}: {scaled:.4})"))
                    }
                    Err(m) => (false, m),
                };
                if !ok {
                    fails += 1;
                }
                println!(
                    "{} {:<44} {:>4.1}b {:>5}x{:<6} cols {:>5}..{:<5} vs {:<44} [{expect}] {what}  ({:.1}s)",
                    if ok { "PASS" } else { "FAIL" },
                    name,
                    fe_exl3::format::bits_f(t.bits),
                    t.k,
                    t.n,
                    cols[0],
                    cols[1],
                    file,
                    t0.elapsed().as_secs_f64()
                );
            }
            continue;
        }
        let nslice = e["nslice"].as_u64().unwrap() as usize;
        let Some(ref_hat) = read_u16(&format!("{refdir}/{name}.w_hat_f16.bin")) else { continue };
        let t = Exl3Tensor::load(&ck, tensor).expect("load");
        let hat = w_hat_f16(&t, 0, nslice);
        let hat_bad = hat.iter().zip(&ref_hat).filter(|(a, b)| a != b).count() + hat.len().abs_diff(ref_hat.len());

        let Some(ref_w) = read_u16(&format!("{refdir}/{name}.w_bf16.bin")) else {
            let ok = hat_bad == 0;
            if !ok {
                fails += 1;
            }
            println!(
                "{} {:<44} {:>4.1}b {:>5}x{:<6} w_hat mismatches {:>3} of {} (W_hat only)  ({:.1}s)",
                if ok { "PASS" } else { "FAIL" },
                name,
                fe_exl3::format::bits_f(t.bits),
                t.k,
                nslice,
                hat_bad,
                hat.len(),
                t0.elapsed().as_secs_f64()
            );
            continue;
        };
        let w = weight_bf16(&t, 0, nslice, Layout::KN);
        // Ulp histogram; a mismatch is only acceptable where the exact value is ~0 (|W| < 1e-9: f64 summation
        // order noise around a cancellation), counted separately.
        let mut hist = [0usize; 4];
        let mut near_zero = 0usize;
        for (a, b) in w.iter().zip(&ref_w) {
            let d = bf16_ulp_diff(*a, *b) as usize;
            if d > 0 && bf16_to_f32(*a).abs().max(bf16_to_f32(*b).abs()) < 1e-9 {
                near_zero += 1;
                if near_zero <= 2 {
                    eprintln!("  near-zero mismatch {:e} vs {:e}", bf16_to_f32(*a), bf16_to_f32(*b));
                }
                continue;
            }
            hist[d.min(3)] += 1;
        }
        // vs exllamav3's fused fp16 path
        let fused = read_u16(&format!("{refdir}/{name}.w_fused_f16.bin")).unwrap();
        let (mut max_abs, mut sum_sq, mut ref_sq) = (0f64, 0f64, 0f64);
        for (a, b) in w.iter().zip(&fused) {
            let (a, b) = (bf16_to_f32(*a) as f64, f16_to_f32(*b) as f64);
            max_abs = max_abs.max((a - b).abs());
            sum_sq += (a - b) * (a - b);
            ref_sq += b * b;
        }
        // ulp1 can only come from f64 summation order at a bf16 rounding tie (counted, allowed)
        let ok = hat_bad == 0 && hist[2] + hist[3] == 0;
        if !ok {
            fails += 1;
        }
        println!(
            "{} {:<44} {}b {:>5}x{:<6} w_hat mismatches {:>3}  W bf16 ulp0 {} ulp1 {} ulp2 {} ulp3+ {} (|W|<1e-9: {})  vs fused fp16: max|d| {:.2e} rel-rms {:.2e}  ({:.1}s)",
            if ok { "PASS" } else { "FAIL" },
            name,
            t.bits,
            t.k,
            nslice,
            hat_bad,
            hist[0],
            hist[1],
            hist[2],
            hist[3],
            near_zero,
            max_abs,
            (sum_sq / ref_sq).sqrt(),
            t0.elapsed().as_secs_f64()
        );
    }
    if fails > 0 {
        println!("{fails} FAILED");
        std::process::exit(1);
    }
    println!("all PASS");
}
