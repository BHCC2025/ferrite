//! PLE (layer 1) after the key / value projections, fused for decode / verify / prompt rows of one slot:
//!   kn = rms(key) * nk, qn = rms(X) * nq (grouped per stream of 2048), g_s = kn_s . qn_s / sqrt(2048),
//!   gated_s = value * sigmoid(sign(g) sqrt(max(|g|, 1e-6))), cn = rms(gated) * nc,
//!   X += gated + silu(w0 cn[t-9] + w1 cn[t-6] + w2 cn[t-3] + w3 cn[t]) (dilated depthwise conv, history of 9).
//! One block of 1024 threads a slot, rows in order. Stream s uses threads 256 s .. 256 s + 255, thread i of a stream
//! takes elements i, i + 256, .. (fe-q4's 256-thread kernels' order), its 8 warps reduce with the butterfly and
//! combine as warp::block_sum does: every sum is bit-identical to q4_rmsnorm / q4_ple_gate / q4_ple_conv.
use kcommon::math::{exp, maxf, sqrt};
use kcommon::smem::Shared;
use kcommon::*;

const D: u32 = 2048;
const HD: u32 = 8192;
const HIST: u32 = 9;

/// Sum of one value per thread over the 256 threads of each stream (block_sum's combine of the 8 warp totals).
#[inline(always)]
unsafe fn stream_sum(v: f32, red: Shared<f32>) -> f32 {
    let w = warp::sum(v);
    let wid = warp_id();
    let l = lane();
    if l == 0 {
        red.set(wid, w);
    }
    sync_threads();
    let base = (wid / 8) * 8;
    let mut t = if l < 8 { red.at(base + l) } else { 0.0 };
    t = warp::sum(t);
    sync_threads();
    t
}

/// grid = 1 (one slot; launch per slot), block = 1024. res [rows][4][2048] (updated), key [rows][8192], value
/// [rows][2048], nk / nq / nc [8192] (+1 folded), conv_w [8192][4], hist [9][8192] (oldest first; written unless ro),
/// cn [rows][8192] scratch (the conv inputs; fe-q4 keeps them for commit when ro).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_ple_post(res: *mut f32, key: *const f32, value: *const f32, nk: *const f32,
    nq: *const f32, nc: *const f32, conv_w: *const f32, hist: *mut f32, cn: *mut f32, rows: u32, ro: u32, eps: f32, fl: u32) {
    // PDL: nothing before this reads what earlier kernels wrote or writes anything (kcommon::pdl_wait)
    kcommon::pdl_wait();
    kcommon::pdl_trigger();
    let red: Shared<f32> = static_shared!(q4f_ple_red, f32, 32 * 4);
    let t = tid_x();
    let s = t / 256;
    let i = t % 256;
    let mut r = 0;
    while r < rows {
        let kr = key.add((r * HD + s * D) as usize);
        let xr = res.add((r * HD + s * D) as usize);
        let vr = value.add((r * D) as usize);
        let mut kv = [0.0f32; 8];
        let mut xv = [0.0f32; 8];
        let mut ks = 0.0f32;
        let mut xs = 0.0f32;
        kcommon::unroll!(e in 8 => {
            kv[e] = *kr.add((i + 256 * e as u32) as usize);
            xv[e] = *xr.add((i + 256 * e as u32) as usize);
            ks += kv[e] * kv[e];
            xs += xv[e] * xv[e];
        });
        let kinv = 1.0 / sqrt(stream_sum(ks, red) / D as f32 + eps);
        let xinv = 1.0 / sqrt(stream_sum(xs, red) / D as f32 + eps);
        let mut dot = 0.0f32;
        kcommon::unroll!(e in 8 => {
            let c = s * D + i + 256 * e as u32;
            let kn = kv[e] * kinv * *nk.add(c as usize);
            let qn = xv[e] * xinv * *nq.add(c as usize);
            dot += kn * qn;
        });
        let g = stream_sum(dot, red) / sqrt(D as f32);
        let mag = sqrt(maxf(if g < 0.0 { -g } else { g }, 1e-6));
        let sg = if g > 0.0 { 1.0 } else if g < 0.0 { -1.0 } else { 0.0 };
        let gate = 1.0 / (1.0 + exp(-(sg * mag)));
        let mut gv = [0.0f32; 8];
        let mut gs = 0.0f32;
        kcommon::unroll!(e in 8 => {
            gv[e] = *vr.add((i + 256 * e as u32) as usize) * gate;
            gs += gv[e] * gv[e];
        });
        let ginv = 1.0 / sqrt(stream_sum(gs, red) / D as f32 + eps);
        kcommon::unroll!(e in 8 => {
            let c = s * D + i + 256 * e as u32;
            let cv = gv[e] * ginv * *nc.add(c as usize);
            *cn.add((r * HD + c) as usize) = cv;
        });
        // conv: sequence index q = r + 9 of concat(hist, cn); this thread wrote every cn it reads
        kcommon::unroll!(e in 8 => {
            let c = s * D + i + 256 * e as u32;
            let at = |q: u32| -> f32 { if q < HIST { *hist.add((q * HD + c) as usize) } else { *cn.add(((q - HIST) * HD + c) as usize) } };
            let q = r + HIST;
            let mut acc = 0.0f32;
            kcommon::unroll!(k in 4 => {
                acc += *conv_w.add((c * 4) as usize + k) * at(q - (3 - k as u32) * 3);
            });
            let sv = acc / (1.0 + exp(-acc));
            let o = (r * HD + c) as usize;
            if fl != 0 {
                *res.add(o) = bf16::round(*res.add(o) + bf16::round(gv[e] + sv));
            } else {
                *res.add(o) += gv[e] + sv;
            }
        });
        r += 1;
    }
    if ro == 0 {
        // hist = the last 9 of concat(hist, cn): forward order, each thread on its own channels
        kcommon::unroll!(e in 8 => {
            let c = s * D + i + 256 * e as u32;
            let mut j = 0u32;
            while j < HIST {
                let q = rows + j;
                let v = if q < HIST { *hist.add((q * HD + c) as usize) } else { *cn.add(((q - HIST) * HD + c) as usize) };
                *hist.add((j * HD + c) as usize) = v;
                j += 1;
            }
        });
    }
}
