//! CPU side of an image: decode, RGB conversion, the processor's resize, and the encoder's index layouts.
//!
//! Reference: the HF `MuseGlimmerImageProcessor` (smart_resize to a multiple of patch * merge = 28 pixels under
//! `max_image_tokens` merged tokens, LANCZOS with antialias, (x - 127.5) / 127.5) and vLLM PR 75696's
//! `MuseGlimmerVisionEncoder` (bilinear position-table taps with `use_ij_pos_encoding`, 32 x 32 patch windows,
//! 2-D RoPE positions row + 1 / col + 1, 2 x 2 pixel shuffle).
use anyhow::{anyhow, ensure, Result};

/// A decoded image, 8-bit RGB, row-major.
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Decode PNG / JPEG / WebP / GIF (first frame). Transparency is composited onto white (HF `convert_to_rgb`).
pub fn decode(bytes: &[u8]) -> Result<Rgb> {
    use image::ImageFormat as F;
    let fmt = image::guess_format(bytes).map_err(|e| anyhow!("image: unknown format ({e})"))?;
    ensure!(matches!(fmt, F::Png | F::Jpeg | F::WebP | F::Gif), "image: PNG, JPEG, WebP and GIF are accepted (got {fmt:?})");
    let img = image::load_from_memory_with_format(bytes, fmt).map_err(|e| anyhow!("image: decode failed ({e})"))?;
    let (width, height) = (img.width() as usize, img.height() as usize);
    ensure!(width > 0 && height > 0, "image: empty");
    let data = if img.color().has_alpha() {
        let rgba = img.to_rgba8().into_raw();
        let mut out = vec![0u8; width * height * 3];
        for (o, p) in out.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
            let a = p[3] as u32;
            for c in 0..3 {
                o[c] = ((p[c] as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
            }
        }
        out
    } else {
        img.to_rgb8().into_raw()
    };
    Ok(Rgb { width, height, data })
}

fn rgba_to_rgb(width: usize, height: usize, rgba: &[u8]) -> Rgb {
    let mut data = vec![0u8; width * height * 3];
    for (o, p) in data.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
        let a = p[3] as u32;
        for c in 0..3 {
            o[c] = ((p[c] as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
        }
    }
    Rgb { width, height, data }
}

/// Decode an animated GIF or WebP into frames (composited, transparency onto white) and each frame's start time (s).
/// A still image gives one frame at 0.
pub fn decode_animation(bytes: &[u8]) -> Result<(Vec<Rgb>, Vec<f64>)> {
    use image::AnimationDecoder;
    use image::ImageFormat as F;
    let fmt = image::guess_format(bytes).map_err(|e| anyhow!("video: unknown format ({e})"))?;
    let frames: Vec<image::Frame> = match fmt {
        F::Gif => image::codecs::gif::GifDecoder::new(std::io::Cursor::new(bytes))
            .map_err(|e| anyhow!("gif: {e}"))?.into_frames().collect_frames().map_err(|e| anyhow!("gif: {e}"))?,
        F::WebP => {
            let d = image::codecs::webp::WebPDecoder::new(std::io::Cursor::new(bytes)).map_err(|e| anyhow!("webp: {e}"))?;
            if !d.has_animation() {
                let r = decode(bytes)?;
                return Ok((vec![r], vec![0.0]));
            }
            d.into_frames().collect_frames().map_err(|e| anyhow!("webp: {e}"))?
        }
        _ => {
            let r = decode(bytes)?;
            return Ok((vec![r], vec![0.0]));
        }
    };
    ensure!(!frames.is_empty(), "video: no frames");
    let mut out = Vec::with_capacity(frames.len());
    let mut times = Vec::with_capacity(frames.len());
    let mut t = 0f64;
    for f in frames {
        let (num, den) = f.delay().numer_denom_ms();
        let buf = f.into_buffer();
        out.push(rgba_to_rgb(buf.width() as usize, buf.height() as usize, buf.as_raw()));
        times.push(t);
        // browsers show a 0 / 10 ms GIF delay as 100 ms
        let ms = if den == 0 { 0.0 } else { num as f64 / den as f64 };
        t += if ms <= 10.0 { 100.0 } else { ms } / 1000.0;
    }
    Ok((out, times))
}

/// vLLM `_sample_video_indices`: frames sampled at `VIDEO_FPS` (2) from `total` frames at `avg_fps`, at most
/// `max_frames`, an even count; `torch.linspace(0, total - 1, n).long()`.
pub fn sample_video(total: usize, avg_fps: f64, sampling_fps: f64, max_frames: usize) -> Vec<usize> {
    let mut n = (total as f64 * sampling_fps / avg_fps) as usize;
    n = n.max(2).min(max_frames).min(total);
    n = 2.max(n / 2 * 2);
    let end = (total.max(1) - 1) as f64;
    if n == 1 {
        return vec![0];
    }
    let step = end / (n - 1) as f64;
    // torch's linspace fills the first half from the start and the second half from the end
    (0..n).map(|i| {
        let v = if i < n / 2 { i as f64 * step } else { end - (n - 1 - i) as f64 * step };
        v as usize
    }).collect()
}

/// HF `smart_resize`: the (height, width) in pixels, multiples of `unit`, closest in aspect under `max_tokens` units.
pub fn smart_resize(height: usize, width: usize, unit: usize, max_tokens: usize) -> (usize, usize) {
    let mut ih = height as f64 / unit as f64;
    let mut iw = width as f64 / unit as f64;
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).sqrt();
        iw = ih * ratio;
    }
    // the reference: list(set(itertools.product(...))), filtered, then min() (first of equal keys). Ties are common
    // (a square image: h/h == (h+1)/(h+1)), so the candidates are visited in CPython's set order.
    let prod: Vec<(i64, i64)> = [ih.floor() as i64, ih.ceil() as i64].iter()
        .flat_map(|&h| [iw.floor() as i64, iw.ceil() as i64].map(|w| (h, w))).collect();
    let mut cands: Vec<(i64, i64)> = py_set_order(&prod).into_iter()
        .filter(|&(h, w)| h >= 1 && w >= 1 && (h * w) as usize <= max_tokens).collect();
    if cands.is_empty() {
        // python's round() is round-half-even
        let r = |x: f64| { let f = x.floor(); if x - f == 0.5 { if f as i64 % 2 == 0 { f } else { f + 1.0 } } else { x.round() } };
        cands.push(((r(ih) as i64).max(1), (r(iw) as i64).max(1)));
    }
    let target = height as f64 / width as f64;
    let mut best = cands[0];
    for &c in &cands[1..] {
        if ((c.0 as f64 / c.1 as f64) - target).abs() < ((best.0 as f64 / best.1 as f64) - target).abs() {
            best = c;
        }
    }
    (best.0 as usize * unit, best.1 as usize * unit)
}

/// CPython's hash of a tuple of two small ints (xxHash form, Python >= 3.8).
fn py_tuple_hash(a: i64, b: i64) -> u64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P5: u64 = 2870177450012600261;
    let mut acc = P5;
    for x in [a, b] {
        let lane = (if x == -1 { -2 } else { x }) as u64;
        acc = acc.wrapping_add(lane.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    }
    acc = acc.wrapping_add(2u64 ^ (P5 ^ 3527539));
    if acc == u64::MAX { 1546275796 } else { acc }
}

/// Iteration order of a CPython set built from `items` (at most 4 distinct: an 8-slot table, one slot a probe,
/// perturbation shift 5, no resize).
fn py_set_order(items: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut table: [Option<(i64, i64)>; 8] = [None; 8];
    for &it in items {
        if table.contains(&Some(it)) {
            continue;
        }
        let h = py_tuple_hash(it.0, it.1);
        let mut perturb = h;
        let mut i = h & 7;
        loop {
            if table[i as usize].is_none() {
                table[i as usize] = Some(it);
                break;
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & 7;
        }
    }
    table.iter().flatten().copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn set_order_matches_cpython() {
        let p = |a: (i64, i64), b: (i64, i64)| -> Vec<(i64, i64)> {
            py_set_order(&[(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)])
        };
        // python3.12: list(set(itertools.product(a, b)))
        assert_eq!(p((57, 58), (57, 58)), vec![(57, 58), (58, 57), (58, 58), (57, 57)]);
        assert_eq!(p((1, 2), (3, 4)), vec![(2, 3), (2, 4), (1, 3), (1, 4)]);
        assert_eq!(p((10, 11), (20, 21)), vec![(10, 21), (11, 20), (11, 21), (10, 20)]);
        assert_eq!(p((63, 64), (64, 65)), vec![(64, 64), (63, 64), (63, 65), (64, 65)]);
        assert_eq!(p((5, 6), (5, 6)), vec![(6, 6), (5, 5), (5, 6), (6, 5)]);
        assert_eq!(p((36, 37), (26, 27)), vec![(37, 26), (37, 27), (36, 26), (36, 27)]);
        assert_eq!(smart_resize(1598, 1600, 28, 4096), (58 * 28, 58 * 28));
    }
}

fn lanczos(x: f64) -> f64 {
    fn sinc(x: f64) -> f64 {
        if x == 0.0 {
            1.0
        } else {
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
    }
    if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 }
}

/// Antialiased LANCZOS taps (support 3, widened by the scale when shrinking), as Pillow's `precompute_coeffs` and
/// torch's `_compute_weights_aa` (double), then torch's uint8 form (`_compute_int16_weights_aa`): int16 weights with
/// the largest precision (< 22 bits) at which the largest weight still fits. Per output pixel (xmin, taps).
fn coeffs(in_size: usize, out_size: usize, pil: bool) -> (usize, Vec<(usize, usize)>, Vec<i32>, u32) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 3.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut wf = vec![0f64; out_size * ksize];
    let mut wmax = 0f64;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let k = &mut wf[xx * ksize..xx * ksize + xmax];
        let mut ww = 0.0;
        for (x, kv) in k.iter_mut().enumerate() {
            *kv = lanczos((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += *kv;
        }
        if ww != 0.0 {
            for kv in k.iter_mut() {
                *kv /= ww;
                wmax = wmax.max(*kv);
            }
        }
        bounds.push((xmin, xmax));
    }
    // Pillow: 22-bit int32 weights; torch's uint8 kernel: int16 weights at the largest precision that fits
    let mut prec = if pil { 22 } else { 0u32 };
    while prec < 22 {
        if (0.5 + wmax * (1u64 << (prec + 1)) as f64) as i64 >= 1 << 15 {
            break;
        }
        prec += 1;
    }
    let kk = wf.iter().map(|&v| {
        let x = v * (1u64 << prec) as f64;
        let r = if x < 0.0 { x - 0.5 } else { x + 0.5 };
        if pil { r as i32 } else { r as i16 as i32 }
    }).collect();
    (ksize, bounds, kk, prec)
}

#[inline]
fn clip8(v: i32, prec: u32) -> u8 {
    (v >> prec).clamp(0, 255) as u8
}

/// LANCZOS resize of an RGB image, the HF processor's way: torchvision LANCZOS with antialias on a CPU uint8 tensor,
/// which is torch's uint8 antialias kernel (Pillow's algorithm with int16 weights): horizontal pass first, 8-bit
/// intermediate.
pub fn resize(src: &Rgb, ow: usize, oh: usize) -> Rgb {
    resize_with(src, ow, oh, false)
}

/// Pillow's `Image.resize(LANCZOS)` on 8-bit RGB (the vLLM video path resizes frames this way).
pub fn resize_pil(src: &Rgb, ow: usize, oh: usize) -> Rgb {
    resize_with(src, ow, oh, true)
}

fn resize_with(src: &Rgb, ow: usize, oh: usize, pil: bool) -> Rgb {
    let (iw, ih) = (src.width, src.height);
    let mut cur = Rgb { width: iw, height: ih, data: src.data.clone() };
    if ow != iw {
        let (ks, b, kk, prec) = coeffs(iw, ow, pil);
        let mut out = vec![0u8; ow * ih * 3];
        for y in 0..ih {
            let row = &cur.data[y * iw * 3..(y + 1) * iw * 3];
            for x in 0..ow {
                let (xmin, n) = b[x];
                let k = &kk[x * ks..x * ks + n];
                for c in 0..3 {
                    let mut s: i32 = 1 << (prec - 1);
                    for (j, &kv) in k.iter().enumerate() {
                        s += row[(xmin + j) * 3 + c] as i32 * kv;
                    }
                    out[(y * ow + x) * 3 + c] = clip8(s, prec);
                }
            }
        }
        cur = Rgb { width: ow, height: ih, data: out };
    }
    if oh != ih {
        let (ks, b, kk, prec) = coeffs(ih, oh, pil);
        let w = cur.width;
        let mut out = vec![0u8; w * oh * 3];
        for y in 0..oh {
            let (ymin, n) = b[y];
            let k = &kk[y * ks..y * ks + n];
            for x in 0..w * 3 {
                let mut s: i32 = 1 << (prec - 1);
                for (j, &kv) in k.iter().enumerate() {
                    s += cur.data[(ymin + j) * w * 3 + x] as i32 * kv;
                }
                out[y * w * 3 + x] = clip8(s, prec);
            }
        }
        cur = Rgb { width: w, height: oh, data: out };
    }
    cur
}

/// Position-table taps (vLLM `_get_pos_emb_layout`, ij indexing): idx/weights `[4][gh*gw]`.
pub fn pos_taps(gh: usize, gw: usize, pe_h: usize, pe_w: usize) -> (Vec<u32>, Vec<f32>) {
    let n = gh * gw;
    let grid = |g: usize, pe: usize| -> Vec<(i64, i64, f32, bool, bool)> {
        (0..g).map(|i| {
            let v = (i as f32 + 0.5f32) * (pe as f32 / g as f32) - 0.5f32;
            let f = v.floor();
            let fl = f as i64;
            let ce = fl + 1;
            let frac = v - fl as f32;
            let fv = fl >= 0 && fl < pe as i64;
            let cv = ce >= 0 && ce < pe as i64;
            (fl.clamp(0, pe as i64 - 1), ce.clamp(0, pe as i64 - 1), frac, fv, cv)
        }).collect()
    };
    let hg = grid(gh, pe_h);
    let wg = grid(gw, pe_w);
    let mut idx = vec![0u32; 4 * n];
    let mut wt = vec![0f32; 4 * n];
    for (r, &(hf, hc, hfr, hfv, hcv)) in hg.iter().enumerate() {
        for (c, &(wf, wc, wfr, wfv, wcv)) in wg.iter().enumerate() {
            let p = r * gw + c;
            let taps = [(hf, wf, (1.0 - hfr) * (1.0 - wfr), hfv && wfv), (hf, wc, (1.0 - hfr) * wfr, hfv && wcv),
                (hc, wf, hfr * (1.0 - wfr), hcv && wfv), (hc, wc, hfr * wfr, hcv && wcv)];
            for (j, &(h, w, x, ok)) in taps.iter().enumerate() {
                idx[j * n + p] = (h * pe_w as i64 + w) as u32;
                wt[j * n + p] = if ok { x } else { 0.0 };
            }
        }
    }
    (idx, wt)
}

/// Window order (vLLM `_get_sparse_permutation`, 32 x 32 patch blocks, raster over blocks, raster inside) and the
/// window lengths.
pub fn windows(gh: usize, gw: usize, bh: usize, bw: usize) -> (Vec<u32>, Vec<usize>) {
    let mut order = Vec::with_capacity(gh * gw);
    let mut lens = vec![];
    for br in 0..gh.div_ceil(bh) {
        for bc in 0..gw.div_ceil(bw) {
            let before = order.len();
            for r in br * bh..((br + 1) * bh).min(gh) {
                for c in bc * bw..((bc + 1) * bw).min(gw) {
                    order.push((r * gw + c) as u32);
                }
            }
            lens.push(order.len() - before);
        }
    }
    (order, lens)
}

/// Flash tiles `(segment start, segment length, query offset, 0)` of 64 query rows for consecutive segments.
pub fn tiles(lens: &[usize]) -> Vec<[u32; 4]> {
    let mut t = vec![];
    let mut s0 = 0;
    for &l in lens {
        let mut q = 0;
        while q < l {
            t.push([s0 as u32, l as u32, q as u32, 0]);
            q += 64;
        }
        s0 += l;
    }
    t
}

/// RoPE table `[positions][24][2]` (cos, sin of p * 10000^(-2j/48)), positions 0 ..= max_pos.
pub fn rope_table(max_pos: usize, head_dim: usize, theta: f64) -> Vec<[f32; 2]> {
    let spatial = head_dim / 2;
    let nf = spatial / 2;
    let inv: Vec<f32> = (0..nf).map(|j| (1.0 / theta.powf((2 * j) as f64 / spatial as f64)) as f32).collect();
    let mut t = Vec::with_capacity((max_pos + 1) * nf);
    for p in 0..=max_pos {
        for &f in &inv {
            // torch: f32 outer product, then cos / sin of the f32 angle
            let a = (p as f32 * f) as f64;
            t.push([a.cos() as f32, a.sin() as f32]);
        }
    }
    t
}
