//! Prompt GEMM vs the decode GEMV (same rotated input, f32 outputs: only the fp32 summation order differs) and vs the
//! f64 CPU reference (first rows), one tensor per (kind, bits), at odd row counts; then speed at 4096 rows.
//! Then the other weight-ring setting (FE_PGEMM_RING flipped: exl3_pgemmcr vs exl3_pgemmc) at the timing rows: bitwise
//! and its speed.
//! Row invariance: rotate_input and gemm_rotated over sub-ranges of the rows (counts 1..129 at offsets 0, 5, 77) must give
//! every row the bits of the full call over the largest row count (needs that count >= 206 for every leg).
//! usage: exl3-pgemmcheck <model dir> [name filter] [rows,rows,..] [timing rows]
use std::collections::BTreeMap;

use fe_cuda::{Context, DeviceBuffer, Event, Stream};
use fe_exl3::cpu::{gemv_ref, w_hat_f16};
use fe_exl3::gpu::{DeviceExl3, Kernels};
use fe_exl3::half::f32_to_bf16;
use fe_exl3::linear::{default_blocks, Dtype, Linear, Workspace};
use fe_exl3::st::Checkpoint;
use fe_exl3::{exl3_bases, Exl3Tensor};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ck = Checkpoint::open(&a[1]).unwrap();
    let filter = a.get(2).cloned().unwrap_or_default();
    let rows_list: Vec<u32> = a.get(3).map(|r| r.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![1, 77, 128, 300]);
    let trows: u32 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(4096);
    // FE_DRY_RUN=1: the arguments as parsed and the tensors the filter picks, no GPU
    if std::env::var("FE_DRY_RUN").is_ok_and(|v| v == "1") {
        let n = exl3_bases(&ck).into_iter().filter(|b| !b.starts_with("model.visual") && b.contains(&filter)).count();
        println!("DRY exl3-pgemmcheck: filter {filter:?} ({n} tensors) rows {rows_list:?} timing rows {trows} FE_PGEMM_RING={:?} B={:?}",
            std::env::var("FE_PGEMM_RING").ok(), std::env::var("FE_PGEMM_RING_B").ok());
        assert!(n > 0 && !rows_list.is_empty() && trows > 0, "bad arguments");
        return;
    }
    let ctx = Context::new(0).unwrap();
    let blocks = default_blocks(ctx.sm_count().unwrap() as u32);
    let kern = Kernels::load().unwrap();
    // the second setting: FE_PGEMM_RING_B, else "1" (TMA) when the main one is none, else none
    let ring_a = std::env::var("FE_PGEMM_RING").unwrap_or_else(|_| "2".into()); // Kernels::load's default
    let ring_b = std::env::var("FE_PGEMM_RING_B").unwrap_or_else(|_| if ring_a == "0" { "1".into() } else { "0".into() });
    unsafe { std::env::set_var("FE_PGEMM_RING", &ring_b) };
    let kern2 = Kernels::load().unwrap();
    unsafe { std::env::set_var("FE_PGEMM_RING", &ring_a) };
    let s = Stream::new().unwrap();
    let mut picked: BTreeMap<(String, u32), String> = BTreeMap::new();
    for b in exl3_bases(&ck) {
        if b.starts_with("model.visual") || !b.contains(&filter) {
            continue;
        }
        let bits = fe_exl3::format::code_from_tile_i16(ck.info(&format!("{b}.trellis")).unwrap().shape[2]).unwrap_or(0);
        let kind: String = b.split('.').filter(|p| p.parse::<u32>().is_err()).collect::<Vec<_>>().join(".");
        picked.entry((kind, bits)).or_insert(b);
    }
    let maxr = *rows_list.iter().max().unwrap().max(&trows);
    let mut fails = 0;
    for (_, base) in picked {
        let t = Exl3Tensor::load(&ck, &base).unwrap();
        let (k, n) = (t.k, t.n);
        if k % 32 != 0 {
            println!("SKIP {base}: k {k}");
            continue;
        }
        let lin = Linear::new(&kern, DeviceExl3::upload_strips(&t).unwrap(), blocks).unwrap();
        let ws = Workspace::new(&[&lin], maxr).unwrap();
        let xb: Vec<u16> = (0..maxr as usize * k).map(|i| f32_to_bf16(((i * 7919 % 2003) as f32 / 1001.0) - 1.0 + ((i % 13) as f32) * 0.01)).collect();
        let x = DeviceBuffer::from_slice(&xb).unwrap();
        let yg = DeviceBuffer::<f32>::alloc(maxr as usize * n).unwrap();
        let yp = DeviceBuffer::<f32>::alloc(maxr as usize * n).unwrap();
        let y2r = DeviceBuffer::<f32>::alloc(maxr as usize * n).unwrap();
        let mut line = format!("{base:<44} {}b {k:>5}x{n:<6} |", t.bits);
        let mut ok = true;
        for &rows in &rows_list {
            // the GEMV in 64-row calls on the same rotated rows
            lin.rotate_input(&kern, &s, x.ptr(), Dtype::Bf16, rows, &ws).unwrap();
            let mut r0 = 0;
            while r0 < rows {
                let rr = (rows - r0).min(64);
                lin.gemv_rotated(&s, ws.xh.ptr().add::<u16>(r0 as usize * k), yg.ptr().add::<f32>(r0 as usize * n), Dtype::F32, rr, &ws).unwrap();
                r0 += rr;
            }
            s.memset_d32(yp.ptr(), 0x7fc0_0000, maxr as usize * n).unwrap();
            lin.gemm_rotated(&kern, &s, ws.xh.ptr(), yp.ptr(), Dtype::F32, rows).unwrap();
            s.sync().unwrap();
            let a: Vec<f32> = yg.to_vec().unwrap();
            let b: Vec<f32> = yp.to_vec().unwrap();
            let nn = rows as usize * n;
            let rms = (a[..nn].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / nn as f64).sqrt();
            let maxd = a[..nn].iter().zip(&b[..nn]).map(|(x, y)| ((*x - *y) as f64).abs()).fold(0f64, |m, d| if d.is_nan() { f64::INFINITY } else { m.max(d) });
            let untouched = rows < maxr && b[nn].is_nan();
            let rel = maxd / rms;
            if !(rel < 1e-4) || !untouched && rows < maxr {
                ok = false;
            }
            line += &format!(" m{rows} {rel:.1e}");
            if rows == *rows_list.get(1).unwrap_or(&rows_list[0]) {
                // f64 reference for 4 rows on the GPU's own rotated input
                let xh: Vec<u16> = ws.xh.to_vec().unwrap()[..4 * k].to_vec();
                let nc = n.min(4096);
                let hat = w_hat_f16(&t, 0, nc);
                let yr = gemv_ref(&t, &hat, nc, &xh, 4);
                let rr = (yr.iter().map(|v| v * v).sum::<f64>() / yr.len() as f64).sqrt();
                let mut md = 0f64;
                for r in 0..4 {
                    for c in 0..nc {
                        md = md.max((b[r * n + c] as f64 - yr[r * nc + c]).abs());
                    }
                }
                if !(md / rr < 1e-4) {
                    ok = false;
                }
                line += &format!(" (f64 {:.1e})", md / rr);
            }
        }
        // row invariance: rotate_input and gemm_rotated over sub-ranges (row counts 1, 7, 64, 127, 128, 129 at offsets 0, 5, 77)
        // give each row the f32 bits of the full call over maxr rows (no row depends on the call's row count or its tile slot)
        {
            lin.rotate_input(&kern, &s, x.ptr(), Dtype::Bf16, maxr, &ws).unwrap();
            s.sync().unwrap();
            let xh_full: Vec<u16> = ws.xh.to_vec().unwrap()[..maxr as usize * k].to_vec();
            let xh_keep = DeviceBuffer::from_slice(&xh_full).unwrap();
            lin.gemm_rotated(&kern, &s, xh_keep.ptr(), yp.ptr(), Dtype::F32, maxr).unwrap();
            s.sync().unwrap();
            let full: Vec<f32> = yp.to_vec().unwrap();
            let (mut bad_y, mut bad_x, mut calls) = (0usize, 0usize, 0usize);
            for &off in &[0u32, 5, 77] {
                for &cnt in &[1u32, 7, 64, 127, 128, 129] {
                    if off + cnt > maxr {
                        continue;
                    }
                    calls += 1;
                    lin.rotate_input(&kern, &s, x.ptr().add::<u16>(off as usize * k), Dtype::Bf16, cnt, &ws).unwrap();
                    s.sync().unwrap();
                    let xh: Vec<u16> = ws.xh.to_vec().unwrap()[..cnt as usize * k].to_vec();
                    bad_x += xh.iter().zip(&xh_full[off as usize * k..]).filter(|(a, b)| a != b).count();
                    lin.gemm_rotated(&kern, &s, xh_keep.ptr().add::<u16>(off as usize * k), y2r.ptr(), Dtype::F32, cnt).unwrap();
                    s.sync().unwrap();
                    let got: Vec<f32> = y2r.to_vec().unwrap();
                    bad_y += got[..cnt as usize * n].iter().zip(&full[off as usize * n..]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                }
            }
            if bad_y + bad_x > 0 {
                ok = false;
            }
            line += &format!(" | rowinv {calls} calls: {}", if bad_y + bad_x == 0 { "ok".to_string() } else { format!("DIFF y {bad_y} xh {bad_x}") });
        }
        // speed
        lin.rotate_input(&kern, &s, x.ptr(), Dtype::Bf16, trows, &ws).unwrap();
        let (e0, e1) = (Event::new().unwrap(), Event::new().unwrap());
        lin.gemm_rotated(&kern, &s, ws.xh.ptr(), yp.ptr(), Dtype::Bf16, trows).unwrap();
        s.record(&e0).unwrap();
        let it = 10;
        for _ in 0..it {
            lin.gemm_rotated(&kern, &s, ws.xh.ptr(), yp.ptr(), Dtype::Bf16, trows).unwrap();
        }
        s.record(&e1).unwrap();
        s.sync().unwrap();
        let ms = e1.elapsed_since(&e0).unwrap() as f64 / it as f64;
        let tf = 2.0 * trows as f64 * k as f64 * n as f64 / (ms * 1e-3) / 1e12;
        line += &format!(" | {trows} rows ring {ring_a} {ms:.3} ms {tf:.1} TFLOPS");
        if t.bits <= 6 || fe_exl3::format::is_half(t.bits) {
            // the other ring setting: the same bits (f32 outputs), and its speed
            let y2 = DeviceBuffer::<f32>::alloc(maxr as usize * n).unwrap();
            lin.gemm_rotated(&kern, &s, ws.xh.ptr(), yp.ptr(), Dtype::F32, trows).unwrap();
            lin.gemm_rotated(&kern2, &s, ws.xh.ptr(), y2.ptr(), Dtype::F32, trows).unwrap();
            s.sync().unwrap();
            let (pa, pb): (Vec<f32>, Vec<f32>) = (yp.to_vec().unwrap(), y2.to_vec().unwrap());
            let nn = trows as usize * n;
            let d = pa[..nn].iter().zip(&pb[..nn]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            if d > 0 {
                ok = false;
            }
            s.record(&e0).unwrap();
            for _ in 0..it {
                lin.gemm_rotated(&kern2, &s, ws.xh.ptr(), yp.ptr(), Dtype::Bf16, trows).unwrap();
            }
            s.record(&e1).unwrap();
            s.sync().unwrap();
            let ms2 = e1.elapsed_since(&e0).unwrap() as f64 / it as f64;
            line += &format!(" | ring {ring_a} vs {ring_b}: {d} differ, {ms2:.3} ms {:.1} TFLOPS",
                2.0 * trows as f64 * k as f64 * n as f64 / (ms2 * 1e-3) / 1e12);
        }
        if !ok {
            fails += 1;
        }
        println!("{} {line}", if ok { "PASS" } else { "FAIL" });
    }
    if fails > 0 {
        println!("{fails} FAILED");
        std::process::exit(1);
    }
    println!("all PASS");
}
