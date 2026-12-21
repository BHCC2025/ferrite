//! Muse Glimmer 1.5 vision on Ferrite: the perception encoder (ViT-G/14, 50 layers, width 1536), the vision adapter
//! and the vision projection, on one GPU. See README.md.
//!
//! Entry point: [`VisionModel::load`], [`VisionModel::prepare`] (CPU: decode, resize, layouts),
//! [`VisionModel::encode`] (GPU, stream-ordered: n_tokens x 6656 bf16 rows), [`Prepared::prompt_tokens`].
pub mod pre;

use anyhow::{anyhow, ensure, Context as _, Result};
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Stream};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

pub static K_MUSEV_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_musev.cubin"));

/// `<|patch|>`: one per embedding row.
pub const IMAGE_TOKEN: u32 = 200092;
pub const IMAGE_START: u32 = 200080;
pub const IMAGE_END: u32 = 200081;
/// `<|video|>`: one per video embedding row.
pub const VIDEO_TOKEN: u32 = 200091;
pub const VID_START: u32 = 200082;
pub const VID_END: u32 = 200083;
pub const VID_SEP: u32 = 200087;
/// Video sampling of the processor: frames a second, at most this many frames, tokens a temporal group.
pub const VIDEO_FPS: f64 = 2.0;
pub const VIDEO_MAX_FRAMES: usize = 600;
pub const VIDEO_MAX_GROUP_TOKENS: usize = 256;

const D: usize = 1536;
const NH: usize = 16;
const HD: usize = 96;
const FF: usize = 8960;
const LAYERS: usize = 50;
const PATCH: usize = 14;
const MERGE: usize = 2;
const PE: usize = 32;
const KP: usize = 2368; // patch-embedding K: hi 1176 + 8 pad, lo 1176 + 8 pad
const OUT_HIDDEN: usize = 6144;
const PROJ_HIDDEN: usize = 4096;
/// Text width (embedding row length).
pub const TEXT_D: usize = 6656;
const MAX_IMAGE_TOKENS: usize = 4096;

const FMT_BF16: u32 = 0;
const FMT_FP8: u32 = 1;
const FMT_FP4: u32 = 2;
const EP_BF16: u32 = 0;
const EP_GELU: u32 = 1;
const EP_RESID: u32 = 2;
const EP_F32: u32 = 3;
const fn gemm_smem(fmt: u32) -> u32 {
    let a = 128 * 32 * 2;
    let raw = match fmt {
        FMT_BF16 => a,
        FMT_FP8 => 128 * 32 + 128,
        _ => 128 * 16 + 256,
    };
    3 * (a + raw) + if fmt == FMT_BF16 { 0 } else { a }
}
const FLASH_SMEM: u32 = 64 * 208 + 4 * 64 * 208;
const NUL: DevPtr = DevPtr(0);

// ---- safetensors -----------------------------------------------------------------------------------

struct St {
    maps: Vec<memmap2::Mmap>,
    t: HashMap<String, (usize, String, Vec<usize>, usize, usize)>,
}

impl St {
    fn open(dir: &Path, want: impl Fn(&str) -> bool) -> Result<St> {
        let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))
            .context("model.safetensors.index.json")?)?;
        let wm = idx["weight_map"].as_object().ok_or_else(|| anyhow!("index: no weight_map"))?;
        let mut files: Vec<String> = wm.iter().filter(|(k, _)| want(k)).map(|(_, v)| v.as_str().unwrap_or("").to_string()).collect();
        files.sort();
        files.dedup();
        let mut st = St { maps: vec![], t: HashMap::new() };
        for f in files {
            let file = std::fs::File::open(dir.join(&f)).with_context(|| f.clone())?;
            let map = unsafe { memmap2::Mmap::map(&file)? };
            let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
            let h: serde_json::Value = serde_json::from_slice(&map[8..8 + n])?;
            let fi = st.maps.len();
            for (k, v) in h.as_object().ok_or_else(|| anyhow!("{f}: bad header"))? {
                if k == "__metadata__" || !want(k) {
                    continue;
                }
                let dt = v["dtype"].as_str().unwrap_or("").to_string();
                let sh: Vec<usize> = v["shape"].as_array().ok_or_else(|| anyhow!("{k}: shape"))?.iter()
                    .map(|x| x.as_u64().unwrap_or(0) as usize).collect();
                let o = v["data_offsets"].as_array().ok_or_else(|| anyhow!("{k}: offsets"))?;
                let (a, b) = (o[0].as_u64().unwrap() as usize + 8 + n, o[1].as_u64().unwrap() as usize + 8 + n);
                st.t.insert(k.clone(), (fi, dt, sh, a, b));
            }
            st.maps.push(map);
        }
        Ok(st)
    }
    fn get(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&[u8]> {
        let (f, dt, sh, a, b) = self.t.get(name).ok_or_else(|| anyhow!("tensor {name} missing"))?;
        ensure!(dt == dtype && sh == shape, "{name}: {dt} {sh:?}, expected {dtype} {shape:?}");
        Ok(&self.maps[*f][*a..*b])
    }
}

// ---- model ------------------------------------------------------------------------------------------

struct Layer {
    n1w: DevPtr,
    n1b: DevPtr,
    n2w: DevPtr,
    n2b: DevPtr,
    qkv_w: DevPtr,
    qkv_s: DevPtr,
    qkv_b: DevPtr,
    proj_w: DevPtr,
    proj_s: DevPtr,
    proj_b: DevPtr,
    fc1_w: DevPtr,
    fc1_s: DevPtr,
    fc1_b: DevPtr,
    fc1_g: f32,
    fc2_w: DevPtr,
    fc2_s: DevPtr,
    fc2_b: DevPtr,
    full: bool,
}

struct Kern {
    g_bf16: Function,
    g_fp8: Function,
    g_fp4: Function,
    flash: Function,
    ln: Function,
    pos_ln: Function,
    rope: Function,
    post: Function,
    rms: Function,
    patchify: Function,
}

/// Device scratch, sized for `max_patches` at load (aliases noted at the uses).
struct Scratch {
    res: DeviceBuffer<f32>,  // [P][1536] residual (window order)
    xn: DeviceBuffer<u16>,   // [P][1536] normed; later the pixel-shuffled tower output [P/4][6144]
    qkv: DeviceBuffer<u16>,  // [P][4608]; first the patch matrix [P][2368]; last the projection f32 [P/4][6656]
    ao: DeviceBuffer<u16>,   // [P][1536] attention out; first the u8 image; later adapter fc1 out
    h: DeviceBuffer<u16>,    // MLP hidden [chunk][8960]; first the patch embedding f32 [P][1536]; later adapter fc2 out
    tab: DeviceBuffer<u32>,  // index tables
    chunk: usize,
}

/// The CPU side of the vision path (decode, resize, layouts, token counts): no device needed, so a server can count
/// a picture's prompt tokens on its own threads. `max_patches` must equal the encoder's (`MUSEV_MAX_PATCHES`).
#[derive(Clone, Copy, Debug)]
pub struct Preprocessor {
    pub max_patches: usize,
}

impl Preprocessor {
    /// `MUSEV_MAX_PATCHES` (default 16384 = 4096 tokens), as [`VisionModel::load`] reads it.
    pub fn from_env() -> Result<Preprocessor> {
        let max_patches = max_patches_env()?;
        Ok(Preprocessor { max_patches })
    }

    /// Decode + resize + layouts (CPU).
    pub fn prepare(&self, image_bytes: &[u8]) -> Result<Prepared> {
        let rgb = pre::decode(image_bytes)?;
        self.prepare_rgb(&rgb)
    }

    pub fn prepare_rgb(&self, rgb: &pre::Rgb) -> Result<Prepared> {
        let unit = PATCH * MERGE;
        let max_tok = (self.max_patches / (MERGE * MERGE)).min(MAX_IMAGE_TOKENS);
        let (th, tw) = pre::smart_resize(rgb.height, rgb.width, unit, max_tok);
        let img = if th == rgb.height && tw == rgb.width { rgb.data.clone() } else { pre::resize(rgb, tw, th).data };
        self.layouts(tw, th, 1, 1, img, vec![])
    }

    /// A video from decoded frames already sampled at the processor's rate (see [`pre::sample_video`]) and their
    /// times in seconds. An odd frame count repeats the last frame. Frames are resized (Pillow LANCZOS, as vLLM does)
    /// to one grid of 56-pixel units under 256 units (patch * merge * pool, max_video_frame_tokens), then encoded 2
    /// frames a group; the
    /// tower output is pooled 2 x 2 before the pixel shuffle.
    pub fn prepare_video(&self, frames: &[pre::Rgb], times: &[f64]) -> Result<Prepared> {
        ensure!(!frames.is_empty() && frames.len() == times.len(), "video: no frames, or frames and times differ");
        let (h0, w0) = (frames[0].height, frames[0].width);
        ensure!(frames.iter().all(|f| f.height == h0 && f.width == w0), "video: frames of different sizes");
        let pool = 2;
        let (th, tw) = pre::smart_resize(h0, w0, PATCH * MERGE * pool, VIDEO_MAX_GROUP_TOKENS);
        let nf = frames.len().div_ceil(2) * 2;
        let mut img = Vec::with_capacity(nf * th * tw * 3);
        for i in 0..nf {
            let f = &frames[i.min(frames.len() - 1)];
            if th == h0 && tw == w0 {
                img.extend_from_slice(&f.data);
            } else {
                img.extend_from_slice(&pre::resize_pil(f, tw, th).data);
            }
        }
        let ts = (0..nf / 2).map(|g| times[(2 * g).min(times.len() - 1)]).collect();
        self.layouts(tw, th, nf / 2, pool, img, ts)
    }

    /// A video from an animated GIF / WebP file (a still image gives a 2-frame video of that picture): frames sampled at
    /// `VIDEO_FPS` (the processor's rate, at most `VIDEO_MAX_FRAMES`), group times at index / average fps.
    pub fn prepare_animation(&self, bytes: &[u8]) -> Result<Prepared> {
        let (frames, times) = pre::decode_animation(bytes)?;
        let dur = times.last().copied().unwrap_or(0.0) + if times.len() > 1 { times[1] - times[0] } else { 1.0 };
        let avg_fps = frames.len() as f64 / dur.max(1e-6);
        let idx = pre::sample_video(frames.len(), avg_fps, VIDEO_FPS, VIDEO_MAX_FRAMES);
        let sf: Vec<pre::Rgb> = idx.iter().map(|&i| pre::Rgb { width: frames[i].width, height: frames[i].height,
            data: frames[i].data.clone() }).collect();
        let st: Vec<f64> = idx.iter().map(|&i| i as f64 / avg_fps).collect();
        self.prepare_video(&sf, &st)
    }

    fn layouts(&self, tw: usize, th: usize, groups: usize, pool: usize, img: Vec<u8>, timestamps: Vec<f64>) -> Result<Prepared> {
        let (gh, gw) = (th / PATCH, tw / PATCH);
        let n = gh * gw;
        ensure!(n <= self.max_patches, "image: {n} patches > {}", self.max_patches);
        let (order, wlens) = pre::windows(gh, gw, PE, PE);
        let mut inv = vec![0u32; n];
        for (i, &o) in order.iter().enumerate() {
            inv[o as usize] = i as u32;
        }
        let (pidx, pw) = pre::pos_taps(gh, gw, PE, PE);
        let cs = pre::rope_table(gh.max(gw) + 1, HD, 10000.0);
        Ok(Prepared { width: tw, height: th, gh, gw, groups, pool, img, timestamps, order, inv, wlens, pidx, pw, cs })
    }

}

pub struct VisionModel {
    _m: Module,
    k: Kern,
    layers: Vec<Layer>,
    patch_w: DevPtr,
    pos_t: DevPtr,
    ln_pre: (DevPtr, DevPtr),
    ln_post: (DevPtr, DevPtr),
    a1: DevPtr,
    a2: DevPtr,
    proj: DevPtr,
    eps: f32,
    max_patches: usize,
    weight_bytes: usize,
    bufs: Vec<DeviceBuffer<u8>>,
    scratch: Mutex<Scratch>,
    scratch_bytes: usize,
}

fn max_patches_env() -> Result<usize> {
    let max_patches = std::env::var("MUSEV_MAX_PATCHES").ok().and_then(|v| v.parse().ok())
        .unwrap_or(MAX_IMAGE_TOKENS * MERGE * MERGE);
    ensure!(max_patches >= 64 && max_patches % 4 == 0, "MUSEV_MAX_PATCHES must be a multiple of 4, >= 64");
    Ok(max_patches)
}

/// One piece of the prompt run of a prepared image or video: token ids as they are, or text to tokenize
/// (`add_special_tokens = false`), in order.
#[derive(Clone, Debug, PartialEq)]
pub enum PromptPart {
    Tokens(Vec<u32>),
    Text(String),
}

/// A prepared image or video: the resized RGB frames and the encoder's index layouts for one temporal group
/// (CPU only; every group of a video has the same grid).
pub struct Prepared {
    /// Resized frame size (pixels): a multiple of 28 (image) or 56 (video) on both sides.
    pub width: usize,
    pub height: usize,
    /// Patch grid of one temporal group (14-pixel patches).
    pub gh: usize,
    pub gw: usize,
    /// Temporal groups (1 for an image; frames / 2 for a video).
    pub groups: usize,
    /// Patch pooling before the pixel shuffle (1 for an image; 2 for a video: video_compression_ratio 4).
    pub pool: usize,
    /// Frames, `[frames][height][width][3]` (one frame for an image).
    pub img: Vec<u8>,
    /// Video: the time of each group's first frame (seconds), for the prompt's `Time: {t:.1f}s`.
    pub timestamps: Vec<f64>,
    order: Vec<u32>,
    inv: Vec<u32>,
    wlens: Vec<usize>,
    pidx: Vec<u32>,
    pw: Vec<f32>,
    cs: Vec<[f32; 2]>,
}

impl Prepared {
    pub fn is_video(&self) -> bool {
        self.pool > 1
    }
    /// Embedding rows of one temporal group.
    pub fn tokens_per_group(&self) -> usize {
        self.gh * self.gw / (MERGE * MERGE * self.pool * self.pool)
    }
    /// Embedding rows `encode` writes (= placeholder tokens: `<|patch|>` for an image, `<|video|>` for a video).
    pub fn n_tokens(&self) -> usize {
        self.groups * self.tokens_per_group()
    }
    /// The token id whose prompt rows the embedding rows replace.
    pub fn embed_token(&self) -> u32 {
        if self.is_video() { VIDEO_TOKEN } else { IMAGE_TOKEN }
    }
    /// Image: the prompt run `<|image_start|>`, n_tokens x `<|patch|>`, `<|image_end|>`. Video: the token parts of
    /// `prompt_parts` with the timestamp texts left out (use `prompt_parts`).
    pub fn prompt_tokens(&self) -> Vec<u32> {
        self.prompt_parts().into_iter().flat_map(|p| match p {
            PromptPart::Tokens(t) => t,
            PromptPart::Text(_) => vec![],
        }).collect()
    }
    /// The prompt run that replaces the template's one placeholder. Image: one `Tokens` part. Video (vLLM PR 75696):
    /// `<|vid_start|>`, then per group `Text("Time: {t:.1f}s")`, tokens_per_group x `<|video|>`, and
    /// `<|vid_frame_separator|>` between groups / `<|vid_end|>` after the last.
    pub fn prompt_parts(&self) -> Vec<PromptPart> {
        let n = self.tokens_per_group();
        if !self.is_video() {
            let mut v = Vec::with_capacity(n + 2);
            v.push(IMAGE_START);
            v.extend(std::iter::repeat_n(IMAGE_TOKEN, n));
            v.push(IMAGE_END);
            return vec![PromptPart::Tokens(v)];
        }
        let mut parts = vec![PromptPart::Tokens(vec![VID_START])];
        for g in 0..self.groups {
            parts.push(PromptPart::Text(format!("Time: {:.1}s", self.timestamps.get(g).copied().unwrap_or(0.0))));
            let mut t: Vec<u32> = std::iter::repeat_n(VIDEO_TOKEN, n).collect();
            t.push(if g + 1 < self.groups { VID_SEP } else { VID_END });
            parts.push(PromptPart::Tokens(t));
        }
        parts
    }
    /// The processor's pixel values `[groups*gh*gw][1176]` f32 (for checks against a reference).
    pub fn pixel_values(&self) -> Vec<f32> {
        let ng = self.gh * self.gw;
        let fb = self.width * self.height * 3;
        let mut out = vec![0f32; self.groups * ng * 1176];
        for p in 0..self.groups * ng {
            let (g, q) = (p / ng, p % ng);
            let (pr, pc) = (q / self.gw, q % self.gw);
            for e in 0..1176 {
                let tt = e / 588;
                let r = e % 588;
                let (ch, qq) = (r / 196, r % 196);
                let (y, x) = (pr * PATCH + qq / 14, pc * PATCH + qq % 14);
                let f = if self.is_video() { 2 * g + tt } else { 0 };
                let u = self.img[f * fb + (y * self.width + x) * 3 + ch] as f32;
                out[p * 1176 + e] = (u - 127.5) / 127.5;
            }
        }
        out
    }
}

fn upload(bufs: &mut Vec<DeviceBuffer<u8>>, total: &mut usize, bytes: &[u8]) -> Result<DevPtr> {
    let b = DeviceBuffer::<u8>::from_slice(bytes)?;
    let p = b.ptr();
    *total += bytes.len();
    bufs.push(b);
    Ok(p)
}

/// ue8m0 / e4m3 block scales `[N][KB]` -> k-tile major: fp8 `[K/32][N]`, fp4 `[K/32][N][2]`.
fn relay_scales(s: &[u8], n: usize, kb: usize, per_tile: usize) -> Vec<u8> {
    let kt = kb / per_tile;
    let mut o = vec![0u8; s.len()];
    for r in 0..n {
        for t in 0..kt {
            for j in 0..per_tile {
                o[(t * n + r) * per_tile + j] = s[r * kb + t * per_tile + j];
            }
        }
    }
    o
}

impl VisionModel {
    /// Load the vision tower, adapter and projection from `dir` onto the current CUDA context's device.
    /// `MUSEV_MAX_PATCHES` (default 16384 = 4096 tokens) sizes the scratch.
    pub fn load(dir: &Path) -> Result<VisionModel> {
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("config.json")?)?;
        let vc = &cfg["vision_config"];
        ensure!(vc["hidden_size"].as_u64() == Some(D as u64) && vc["num_hidden_layers"].as_u64() == Some(LAYERS as u64)
            && vc["num_attention_heads"].as_u64() == Some(NH as u64) && vc["intermediate_size"].as_u64() == Some(FF as u64)
            && vc["use_ij_pos_encoding"].as_bool() == Some(true), "vision_config: not the Muse Glimmer 1.5 encoder");
        ensure!(cfg["text_config"]["hidden_size"].as_u64() == Some(TEXT_D as u64), "text hidden size");
        let eps = cfg["text_config"]["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let types: Vec<bool> = vc["layer_types"].as_array().ok_or_else(|| anyhow!("layer_types"))?.iter()
            .map(|t| t.as_str() == Some("full_attention")).collect();
        ensure!(types.len() == LAYERS);

        let st = St::open(dir, |k| k.starts_with("model.vision_"))?;
        let m = Module::load(K_MUSEV_CUBIN)?;
        let f = |n: &str| m.function(n);
        let k = Kern {
            g_bf16: f("musev_gemm_bf16")?,
            g_fp8: f("musev_gemm_fp8")?,
            g_fp4: f("musev_gemm_fp4")?,
            flash: f("musev_flash")?,
            ln: f("musev_ln")?,
            pos_ln: f("musev_pos_ln")?,
            rope: f("musev_rope")?,
            post: f("musev_post")?,
            rms: f("musev_rms")?,
            patchify: f("musev_patchify")?,
        };
        k.flash.set_max_dynamic_smem(FLASH_SMEM)?;
        for (g, fmt) in [(&k.g_bf16, FMT_BF16), (&k.g_fp8, FMT_FP8), (&k.g_fp4, FMT_FP4)] {
            g.set_max_dynamic_smem(gemm_smem(fmt))?;
        }

        let mut bufs = vec![];
        let mut total = 0usize;
        let pre = "model.vision_tower.";
        let bf = |name: &str, shape: &[usize]| st.get(name, "BF16", shape);
        // patch embedding [1536][1176] -> [1536][2368] = W | 0 | W | 0 (hi and lo halves of the pixels)
        let pw = bf(&format!("{pre}patch_embedder.patch_embedding.weight"), &[D, 1176])?;
        let mut pw2 = vec![0u8; D * KP * 2];
        for r in 0..D {
            let src = &pw[r * 1176 * 2..(r + 1) * 1176 * 2];
            pw2[r * KP * 2..r * KP * 2 + 1176 * 2].copy_from_slice(src);
            pw2[r * KP * 2 + 1184 * 2..r * KP * 2 + (1184 + 1176) * 2].copy_from_slice(src);
        }
        let patch_w = upload(&mut bufs, &mut total, &pw2)?;
        let pos_t = upload(&mut bufs, &mut total, bf(&format!("{pre}patch_embedder.position_embedding_table.weight"), &[PE * PE, D])?)?;
        let mut vec_pair = |a: &str| -> Result<(DevPtr, DevPtr)> {
            Ok((upload(&mut bufs, &mut total, bf(&format!("{a}.weight"), &[D])?)?,
                upload(&mut bufs, &mut total, bf(&format!("{a}.bias"), &[D])?)?))
        };
        let ln_pre = vec_pair(&format!("{pre}ln_pre"))?;
        let ln_post = vec_pair(&format!("{pre}ln_post"))?;
        let mut layers = Vec::with_capacity(LAYERS);
        for (li, &full) in types.iter().enumerate() {
            let p = format!("{pre}layers.{li}.");
            let fp8w = |n: &str, rows: usize, kk: usize| st.get(&format!("{p}{n}.weight"), "F8_E4M3", &[rows, kk]);
            let fp8s = |n: &str, rows: usize, kk: usize| st.get(&format!("{p}{n}.weight_scale_inv"), "U8", &[rows, kk / 32]);
            let bias = |n: &str, rows: usize| st.get(&format!("{p}{n}.bias"), "BF16", &[rows]);
            // qkv: rows q | k | v
            let mut w = Vec::with_capacity(3 * D * D);
            let mut s = Vec::with_capacity(3 * D * 48);
            let mut b = Vec::with_capacity(3 * D * 2);
            for n in ["attn.q_proj", "attn.k_proj", "attn.v_proj"] {
                w.extend_from_slice(fp8w(n, D, D)?);
                s.extend_from_slice(fp8s(n, D, D)?);
                b.extend_from_slice(bias(n, D)?);
            }
            let qkv_w = upload(&mut bufs, &mut total, &w)?;
            let qkv_s = upload(&mut bufs, &mut total, &relay_scales(&s, 3 * D, D / 32, 1))?;
            let qkv_b = upload(&mut bufs, &mut total, &b)?;
            let proj_w = upload(&mut bufs, &mut total, fp8w("attn.proj", D, D)?)?;
            let proj_s = upload(&mut bufs, &mut total, &relay_scales(fp8s("attn.proj", D, D)?, D, D / 32, 1))?;
            let proj_b = upload(&mut bufs, &mut total, bias("attn.proj", D)?)?;
            let fc1_w = upload(&mut bufs, &mut total, st.get(&format!("{p}mlp.fc1.weight"), "U8", &[FF, D / 2])?)?;
            let fc1_s = upload(&mut bufs, &mut total,
                &relay_scales(st.get(&format!("{p}mlp.fc1.weight_scale"), "F8_E4M3", &[FF, D / 16])?, FF, D / 16, 2))?;
            let g = st.get(&format!("{p}mlp.fc1.weight_scale_2"), "F32", &[1])
                .or_else(|_| st.get(&format!("{p}mlp.fc1.weight_scale_2"), "F32", &[]))?;
            let fc1_g = f32::from_le_bytes(g[..4].try_into().unwrap());
            let fc1_b = upload(&mut bufs, &mut total, bias("mlp.fc1", FF)?)?;
            let fc2_w = upload(&mut bufs, &mut total, fp8w("mlp.fc2", D, FF)?)?;
            let fc2_s = upload(&mut bufs, &mut total, &relay_scales(fp8s("mlp.fc2", D, FF)?, D, FF / 32, 1))?;
            let fc2_b = upload(&mut bufs, &mut total, bias("mlp.fc2", D)?)?;
            let (n1w, n1b) = (upload(&mut bufs, &mut total, st.get(&format!("{p}norm1.weight"), "BF16", &[D])?)?,
                upload(&mut bufs, &mut total, bias("norm1", D)?)?);
            let (n2w, n2b) = (upload(&mut bufs, &mut total, st.get(&format!("{p}norm2.weight"), "BF16", &[D])?)?,
                upload(&mut bufs, &mut total, bias("norm2", D)?)?);
            layers.push(Layer { n1w, n1b, n2w, n2b, qkv_w, qkv_s, qkv_b, proj_w, proj_s, proj_b, fc1_w, fc1_s, fc1_b, fc1_g,
                fc2_w, fc2_s, fc2_b, full });
        }
        let a1 = upload(&mut bufs, &mut total, bf("model.vision_adapter.fc1.weight", &[PROJ_HIDDEN, OUT_HIDDEN])?)?;
        let a2 = upload(&mut bufs, &mut total, bf("model.vision_adapter.fc2.weight", &[PROJ_HIDDEN, PROJ_HIDDEN])?)?;
        let proj = upload(&mut bufs, &mut total, bf("model.vision_projection.weight", &[TEXT_D, PROJ_HIDDEN])?)?;

        let max_patches = max_patches_env()?;
        let p = max_patches;
        let hbytes = (p * D * 4).max(4096 * FF * 2).max(p / 4 * PROJ_HIDDEN * 2);
        let chunk = (hbytes / (FF * 2)) / 128 * 128;
        let qkv_elems = (p * 3 * D).max(p * KP).max(p / 4 * TEXT_D * 2);
        let ao_elems = (p * D).max(p * PATCH * PATCH * 3 / 2 + 8).max(p / 4 * PROJ_HIDDEN);
        let tab_words = 18 * p + 4 * 2 * (p.div_ceil(64) + p / 64 + 64) + 2 * 24 * (p + 2) + 64;
        let scratch = Scratch {
            res: DeviceBuffer::alloc(p * D)?,
            xn: DeviceBuffer::alloc(p * D)?,
            qkv: DeviceBuffer::alloc(qkv_elems)?,
            ao: DeviceBuffer::alloc(ao_elems)?,
            h: DeviceBuffer::alloc(hbytes / 2)?,
            tab: DeviceBuffer::alloc(tab_words)?,
            chunk,
        };
        let scratch_bytes = scratch.res.bytes() + scratch.xn.bytes() + scratch.qkv.bytes() + scratch.ao.bytes()
            + scratch.h.bytes() + scratch.tab.bytes();
        Ok(VisionModel { _m: m, k, layers, patch_w, pos_t, ln_pre, ln_post, a1, a2, proj, eps, max_patches, weight_bytes: total,
            bufs, scratch: Mutex::new(scratch), scratch_bytes })
    }

    /// Device bytes held: weights + scratch.
    pub fn vram_bytes(&self) -> usize {
        let _ = &self.bufs;
        self.weight_bytes + self.scratch_bytes
    }
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }
    /// Patches one encoder pass holds (`MUSEV_MAX_PATCHES`).
    pub fn max_patches(&self) -> usize {
        self.max_patches
    }

    /// The CPU preprocessing of this model (the same `MUSEV_MAX_PATCHES` cap as the scratch).
    pub fn preprocessor(&self) -> Preprocessor {
        Preprocessor { max_patches: self.max_patches }
    }

    /// Decode + resize + layouts (CPU), as [`Preprocessor::prepare`].
    pub fn prepare(&self, image_bytes: &[u8]) -> Result<Prepared> {
        self.preprocessor().prepare(image_bytes)
    }

    pub fn prepare_rgb(&self, rgb: &pre::Rgb) -> Result<Prepared> {
        self.preprocessor().prepare_rgb(rgb)
    }

    /// As [`Preprocessor::prepare_video`].
    pub fn prepare_video(&self, frames: &[pre::Rgb], times: &[f64]) -> Result<Prepared> {
        self.preprocessor().prepare_video(frames, times)
    }

    unsafe fn gemm(&self, s: &Stream, fmt: u32, c: DevPtr, a: DevPtr, w: DevPtr, ws: DevPtr, bias: DevPtr, m: usize, n: usize,
        k: usize, lda: usize, ldc: usize, alpha: f32, mode: u32) -> Result<()> {
        let f = match fmt {
            FMT_BF16 => &self.k.g_bf16,
            FMT_FP8 => &self.k.g_fp8,
            _ => &self.k.g_fp4,
        };
        debug_assert!(k % 32 == 0 && n % 128 == 0);
        unsafe {
            s.launch(f, ((m as u32).div_ceil(128), (n / 128) as u32), 256u32, gemm_smem(fmt),
                (c, a, w, ws, bias, m as u32, n as u32, k as u32, lda as u32, ldc as u32, alpha, mode))?;
        }
        Ok(())
    }

    /// Encode one image or video on `stream`: `p.n_tokens()` rows of 6656 bf16 at `out` (row stride 6656). A video
    /// runs in chunks of whole temporal groups that fit the scratch (each group is encoded on its own, as in the
    /// reference).
    pub fn encode(&self, stream: &Stream, p: &Prepared, out: DevPtr) -> Result<()> {
        self.encode_dump(stream, p, out, &mut |_, _| Ok(()))
    }

    /// `encode` with a hook called (stage name, residual or tower pointer) after ln_pre, layers 0, 3, 49 and the tower
    /// (first chunk only).
    pub fn encode_dump(&self, s: &Stream, p: &Prepared, out: DevPtr,
        dump: &mut dyn FnMut(&str, DevPtr) -> Result<()>) -> Result<()> {
        let sc = self.scratch.lock().map_err(|_| anyhow!("musev scratch poisoned"))?;
        let ng = p.gh * p.gw;
        ensure!(ng <= self.max_patches && p.gh % (2 * p.pool) == 0 && p.gw % (2 * p.pool) == 0, "prepared input does not fit");
        let gpc = (self.max_patches / ng).max(1);
        let fbytes = p.width * p.height * 3;
        let mut g0 = 0;
        while g0 < p.groups {
            let k = (p.groups - g0).min(gpc);
            let frames = if p.is_video() { &p.img[2 * g0 * fbytes..2 * (g0 + k) * fbytes] } else { &p.img[..] };
            let o = out.add::<u16>(g0 * p.tokens_per_group() * TEXT_D);
            if g0 == 0 {
                self.encode_chunk(s, &sc, p, k, frames, o, dump)?;
            } else {
                self.encode_chunk(s, &sc, p, k, frames, o, &mut |_, _| Ok(()))?;
            }
            g0 += k;
        }
        Ok(())
    }

    fn encode_chunk(&self, s: &Stream, sc: &Scratch, p: &Prepared, groups: usize, frames: &[u8], out: DevPtr,
        dump: &mut dyn FnMut(&str, DevPtr) -> Result<()>) -> Result<()> {
        let ng = p.gh * p.gw;
        let n = groups * ng;
        let nt = groups * p.tokens_per_group();
        // tables: the group's layouts repeated with the group offset
        let rep = |v: &[u32]| -> Vec<u32> {
            (0..groups).flat_map(|g| v.iter().map(move |&x| x + (g * ng) as u32)).collect()
        };
        let lens: Vec<usize> = (0..groups).flat_map(|_| p.wlens.iter().copied()).collect();
        let tiles_win = pre::tiles(&lens);
        let tiles_full = pre::tiles(&vec![ng; groups]);
        let mut words: Vec<u32> = Vec::with_capacity(12 * n);
        let mut put = |v: &[u32]| -> usize {
            let o = words.len();
            words.extend_from_slice(v);
            while words.len() % 4 != 0 {
                words.push(0);
            }
            o
        };
        let o_order = put(&rep(&p.order));
        let o_inv = put(&rep(&p.inv));
        let o_pidx = put(&p.pidx);
        let pw_bits: Vec<u32> = p.pw.iter().map(|x| x.to_bits()).collect();
        let o_pw = put(&pw_bits);
        let cs_bits: Vec<u32> = p.cs.iter().flat_map(|c| [c[0].to_bits(), c[1].to_bits()]).collect();
        let o_cs = put(&cs_bits);
        let tw: Vec<u32> = tiles_win.iter().flatten().copied().collect();
        let o_tw = put(&tw);
        let tf: Vec<u32> = tiles_full.iter().flatten().copied().collect();
        let o_tf = put(&tf);
        ensure!(words.len() <= sc.tab.len(), "musev: table scratch too small");
        ensure!(frames.len() <= sc.ao.bytes(), "musev: frame scratch too small");
        let tab = |o: usize| sc.tab.ptr().byte_add(o * 4);
        let fb = (p.width * p.height * 3) as u64;
        let (gstride, tstride) = if p.is_video() { (2 * fb, fb) } else { (0, 0) };
        unsafe {
            s.memcpy_htod(sc.tab.ptr(), &words)?;
            // frames in `ao`, patch matrix in `qkv`, patch embedding (f32) in `h`
            s.memcpy_htod(sc.ao.ptr(), frames)?;
            s.launch(&self.k.patchify, n as u32, 256u32, 0, (sc.qkv.ptr(), sc.ao.ptr(), p.width as u32, p.gw as u32, ng as u32,
                gstride, tstride))?;
            self.gemm(s, FMT_BF16, sc.h.ptr(), sc.qkv.ptr(), self.patch_w, NUL, NUL, n, D, KP, KP, D, 1.0, EP_F32)?;
            s.launch(&self.k.pos_ln, n as u32, 256u32, 128, (sc.res.ptr(), sc.h.ptr(), self.pos_t, tab(o_pidx), tab(o_pw),
                tab(o_order), ng as u32, self.ln_pre.0, self.ln_pre.1))?;
        }
        dump("ln_pre", sc.res.ptr())?;
        let scale_log2 = std::f32::consts::LOG2_E / (HD as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            unsafe {
                s.launch(&self.k.ln, n as u32, 256u32, 128, (sc.xn.ptr(), sc.res.ptr(), l.n1w, l.n1b))?;
                self.gemm(s, FMT_FP8, sc.qkv.ptr(), sc.xn.ptr(), l.qkv_w, l.qkv_s, l.qkv_b, n, 3 * D, D, D, 3 * D, 1.0, EP_BF16)?;
                s.launch(&self.k.rope, n as u32, 256u32, 0, (sc.qkv.ptr(), tab(o_order), p.gw as u32, ng as u32, tab(o_cs)))?;
                let (tiles, nt_) = if l.full { (tab(o_tf), tiles_full.len()) } else { (tab(o_tw), tiles_win.len()) };
                s.launch(&self.k.flash, (nt_ as u32, NH as u32), 128u32, FLASH_SMEM, (sc.ao.ptr(), sc.qkv.ptr(), tiles, scale_log2))?;
                self.gemm(s, FMT_FP8, sc.res.ptr(), sc.ao.ptr(), l.proj_w, l.proj_s, l.proj_b, n, D, D, D, D, 1.0, EP_RESID)?;
                s.launch(&self.k.ln, n as u32, 256u32, 128, (sc.xn.ptr(), sc.res.ptr(), l.n2w, l.n2b))?;
                let mut r0 = 0;
                while r0 < n {
                    let rows = (n - r0).min(sc.chunk);
                    self.gemm(s, FMT_FP4, sc.h.ptr(), sc.xn.ptr().add::<u16>(r0 * D), l.fc1_w, l.fc1_s, l.fc1_b, rows, FF, D, D, FF,
                        l.fc1_g, EP_GELU)?;
                    self.gemm(s, FMT_FP8, sc.res.ptr().add::<f32>(r0 * D), sc.h.ptr(), l.fc2_w, l.fc2_s, l.fc2_b, rows, D, FF, FF, D,
                        1.0, EP_RESID)?;
                    r0 += rows;
                }
            }
            if li == 0 || li == 3 || li == LAYERS - 1 {
                dump(&format!("layer{li}"), sc.res.ptr())?;
            }
        }
        unsafe {
            s.launch(&self.k.post, nt as u32, 256u32, (4 * D * 4 + 128) as u32, (sc.xn.ptr(), sc.res.ptr(), tab(o_inv),
                p.gw as u32, ng as u32, p.pool as u32, self.ln_post.0, self.ln_post.1))?;
        }
        dump("tower", sc.xn.ptr())?;
        unsafe {
            self.gemm(s, FMT_BF16, sc.ao.ptr(), sc.xn.ptr(), self.a1, NUL, NUL, nt, PROJ_HIDDEN, OUT_HIDDEN, OUT_HIDDEN, PROJ_HIDDEN,
                1.0, EP_GELU)?;
            self.gemm(s, FMT_BF16, sc.h.ptr(), sc.ao.ptr(), self.a2, NUL, NUL, nt, PROJ_HIDDEN, PROJ_HIDDEN, PROJ_HIDDEN,
                PROJ_HIDDEN, 1.0, EP_GELU)?;
            self.gemm(s, FMT_BF16, sc.qkv.ptr(), sc.h.ptr(), self.proj, NUL, NUL, nt, TEXT_D, PROJ_HIDDEN, PROJ_HIDDEN, TEXT_D,
                1.0, EP_F32)?;
            s.launch(&self.k.rms, nt as u32, 256u32, 128, (out, sc.qkv.ptr(), TEXT_D as u32, TEXT_D as u32, self.eps))?;
        }
        // `words` and `p.img` are pageable: cuMemcpyHtoDAsync stages them before it returns, so they may go now
        Ok(())
    }
}
