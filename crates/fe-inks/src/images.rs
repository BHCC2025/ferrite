//! Image input for Inkling-2-Small: Mini's tower and request handling (crates/fe-ink `vision` / `images`), on rank 0.
//!
//! The vision tower is Mini's (23 layers, width 1024, one image token a 40 x 40 pixel cell); only the projector's output
//! is Small's width (4608). Its weights (`model.visual.*`, bf16, the same bytes as the original checkpoint) are read from
//! the pack into pinned host memory with the first picture and streamed through a small device buffer during an encode
//! (fe-ink `Vision`), so nothing of the tower stays on the GPU.
//!
//! Rank 0 encodes. The rows (bf16 [tokens][4608]) reach rank 1 as activations with the forward that needs them (the
//! follower's call), and `Model::set_images` gives them to the lane on both ranks: both build the same embedding rows.
//! Picture identity, prompt ids (`IMG_ID_BASE | number`), limits, shrinking and omit-oldest are Mini's (fe-ink `images`).
use crate::st::MultiSt;
use anyhow::{ensure, Context, Result};
use fe_cuda::Stream;
use fe_ink::engine::ImageSpan;
use fe_ink::images::{Placed, Report};
use fe_ink::vision::{self, Rgb, Vision, VisionSrc, CELL};
use std::collections::HashMap;
use std::sync::Arc;

impl VisionSrc for MultiSt {
    fn tensor_info(&self, name: &str) -> Result<(String, Vec<usize>, usize)> {
        let i = self.info(name)?;
        Ok((format!("{:?}", i.dtype), i.shape.clone(), i.bytes as usize))
    }
    fn tensor_bytes(&self, name: &str) -> Result<Vec<u8>> {
        self.read(name)
    }
}

/// MemAvailable of this node in bytes (/proc/meminfo). On a DGX Spark device memory is the same memory.
pub fn mem_available() -> Result<usize> {
    let m = std::fs::read_to_string("/proc/meminfo")?;
    let kb = m.lines().find_map(|l| l.strip_prefix("MemAvailable:")).and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<usize>().ok());
    kb.map(|k| k << 10).context("MemAvailable not in /proc/meminfo")
}

/// Memory rules of rank 0's encode (rank 0 runs beside the server, on a node where a memory overrun can reboot the machine):
/// - INKS_IMAGE_WORK_MB (default 2048): the most one encode may take beyond the tower's 0.64 GB of pinned weights
///   (device buffers + the f32 / bf16 rows in host memory); a picture needing more is refused. At the default picture
///   budget (2304 image tokens, 2560 x 1440) an encode takes about 0.4 GB.
/// - INKS_IMAGE_GUARD_MB (default 6144): MemAvailable that must remain after the encode (and after loading the tower);
///   below it the picture is refused instead of risking an OOM. The server sizes its K/V / park budget with
///   `peak_bytes` taken off.
#[derive(Clone, Copy, Debug)]
pub struct MemRules {
    pub work_max: usize,
    pub guard: usize,
}

impl MemRules {
    pub fn from_env() -> MemRules {
        let mb = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(d) << 20;
        MemRules { work_max: mb("INKS_IMAGE_WORK_MB", 2048), guard: mb("INKS_IMAGE_GUARD_MB", 6144) }
    }

    /// The most image input adds on rank 0's node: the tower's pinned weights plus one encode at the cap (what the server
    /// takes off its K/V / park budget).
    pub fn peak_bytes(&self, tower_bytes: usize) -> usize {
        tower_bytes + self.work_max
    }
}

/// Bytes of the tower's weights in the pack (`model.visual.*`): the pinned host memory image input holds.
pub fn tower_bytes(st: &MultiSt) -> usize {
    st.tensors.iter().filter(|(k, _)| k.starts_with("model.visual.")).map(|(_, i)| i.bytes as usize).sum()
}

/// Bytes one encode of `tokens` image tokens takes beyond the tower's weights: the encoder's device buffers and the rows
/// in host memory (f32 projector output, bf16 copy).
pub fn encode_bytes(vis: &Vision, tokens: usize, hidden: usize) -> usize {
    vis.work_bytes(tokens) + tokens * hidden * (4 + 2)
}

/// Refuse when `need` more bytes would leave less than the guard (or, with `cap`, exceed INKS_IMAGE_WORK_MB): a clear
/// error, never an OOM.
pub fn check_room(rules: &MemRules, need: usize, what: &str, cap: bool) -> Result<()> {
    let mib = |b: usize| b as f64 / 1048576.0;
    ensure!(!cap || need <= rules.work_max, "image refused: {what} needs {:.0} MiB, above INKS_IMAGE_WORK_MB ({:.0} MiB)", mib(need), mib(rules.work_max));
    let avail = mem_available()?;
    ensure!(avail >= need + rules.guard, "image refused: {what} needs {:.0} MiB and MemAvailable is {:.0} MiB (INKS_IMAGE_GUARD_MB keeps {:.0} MiB free)",
        mib(need), mib(avail), mib(rules.guard));
    Ok(())
}

/// The vision tower from the pack, for a text model of width `hidden`.
pub fn load_vision(st: &MultiSt, hidden: usize) -> Result<Vision> {
    let t = std::time::Instant::now();
    let v = Vision::load_from(st, hidden).context("vision encoder weights")?;
    eprintln!("inks vision: encoder weights loaded, {:.0} MiB in pinned host memory ({:.2} s)", v.host_bytes() as f64 / 1048576.0,
        t.elapsed().as_secs_f64());
    Ok(v)
}

/// Rank 0's image state: the tower (loaded with the first picture) and the row cache (INK_IMAGE_CACHE_MB, default 256).
pub struct Images {
    hidden: usize,
    pub rules: MemRules,
    vis: Option<Vision>,
    cache: HashMap<u32, (Arc<Vec<u16>>, u64)>,
    bytes: usize,
    budget: usize,
    tick: u64,
}

impl Images {
    pub fn new(hidden: usize) -> Images {
        let mb = std::env::var("INK_IMAGE_CACHE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(256);
        Images { hidden, rules: MemRules::from_env(), vis: None, cache: HashMap::new(), bytes: 0, budget: mb << 20, tick: 0 }
    }

    /// Host bytes of the cached rows.
    pub fn cache_bytes(&self) -> usize {
        self.bytes
    }

    /// The tower (loading it on first use, if the memory guard allows its pinned weights).
    pub fn vision(&mut self, st: &MultiSt) -> Result<&Vision> {
        if self.vis.is_none() {
            check_room(&self.rules, tower_bytes(st), "loading the vision tower", false)?;
            self.vis = Some(load_vision(st, self.hidden)?);
        }
        Ok(self.vis.as_ref().unwrap())
    }

    /// The rows a prefill from position `from` needs (Mini's `Images::prepare` without the expert moves of small cards):
    /// nothing for a picture that ends at or before `from`, cached rows, or one encode on stream `s` (rank 0's).
    pub fn prepare(&mut self, st: &MultiSt, s: &Stream, pics: &[Placed], from: usize) -> Result<(Vec<ImageSpan>, Report)> {
        let mut rep = Report::default();
        let mut spans = Vec::new();
        let mut done: Vec<(u32, Arc<Vec<u16>>)> = Vec::new();
        for p in pics {
            let tokens = p.height.div_ceil(CELL) * p.width.div_ceil(CELL);
            if p.pos + tokens <= from {
                rep.in_prompt_cache += 1;
                continue;
            }
            self.tick += 1;
            if let Some(e) = self.cache.get_mut(&p.key) {
                e.1 = self.tick;
                spans.push(ImageSpan { pos: p.pos, rows: e.0.clone() });
                rep.from_row_cache += 1;
                continue;
            }
            if let Some(r) = done.iter().find(|d| d.0 == p.key).map(|d| d.1.clone()) {
                spans.push(ImageSpan { pos: p.pos, rows: r });
                rep.from_row_cache += 1;
                continue;
            }
            let (hidden, rules) = (self.hidden, self.rules);
            let vis = self.vision(st)?;
            check_room(&rules, encode_bytes(vis, tokens, hidden), &format!("a {} x {} picture ({tokens} image tokens)", p.width, p.height), true)?;
            let pt = vision::preprocess(&Rgb { width: p.width, height: p.height, data: p.rgb.to_vec() });
            ensure!(pt.tokens() == tokens, "image: {} tokens after preprocessing, {tokens} placed", pt.tokens());
            let t = std::time::Instant::now();
            let enc = vis.encode(s, &pt, false).with_context(|| {
                format!("vision encoder ({} x {} pixels, {tokens} tokens, {:.0} MiB of device memory while it runs)", p.width, p.height,
                    vis.work_bytes(tokens) as f64 / 1048576.0)
            })?;
            rep.encode_ms += t.elapsed().as_secs_f64() * 1e3;
            rep.encoded += 1;
            rep.encoded_tokens += tokens;
            let rows = Arc::new(enc.bf16());
            ensure!(rows.len() == tokens * hidden, "vision: {} values for {tokens} tokens", rows.len());
            self.put(p.key, rows.clone());
            done.push((p.key, rows.clone()));
            spans.push(ImageSpan { pos: p.pos, rows });
        }
        Ok((spans, rep))
    }

    fn put(&mut self, key: u32, rows: Arc<Vec<u16>>) {
        let b = rows.len() * 2;
        if b > self.budget {
            return;
        }
        while self.bytes + b > self.budget {
            let Some((&old, _)) = self.cache.iter().min_by_key(|(_, v)| v.1) else { break };
            if let Some((r, _)) = self.cache.remove(&old) {
                self.bytes -= r.len() * 2;
            }
        }
        if let Some((r, _)) = self.cache.insert(key, (rows, self.tick)) {
            self.bytes -= r.len() * 2;
        }
        self.bytes += b;
    }
}

/// A token set made by the HF processor (each picture's placeholder `vision::IMAGE_TOKEN` repeated rows x cols times):
/// every run of placeholders becomes the ids `IMG_ID_BASE | k` (k = 1, 2, .. in order), as the server's prompts carry
/// them; returns the runs (first position, tokens).
pub fn image_runs(ids: &mut [u32]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == vision::IMAGE_TOKEN {
            let s = i;
            while i < ids.len() && ids[i] == vision::IMAGE_TOKEN {
                i += 1;
            }
            runs.push((s, i - s));
            let id = fe_ink::images::IMG_ID_BASE | runs.len() as u32;
            ids[s..i].iter_mut().for_each(|t| *t = id);
        } else {
            i += 1;
        }
    }
    runs
}

/// (span index, row in that span) of position `pos` of a lane whose pictures are `spans` (rows of `hidden` values), if a
/// picture covers it.
pub fn image_at(spans: &[ImageSpan], pos: usize, hidden: usize) -> Option<(usize, usize)> {
    spans.iter().enumerate().find_map(|(i, sp)| {
        let tokens = sp.rows.len() / hidden;
        (pos >= sp.pos && pos < sp.pos + tokens).then_some((i, pos - sp.pos))
    })
}

/// The embedding row of position `pos` (see `image_at`).
pub fn image_row(spans: &[ImageSpan], pos: usize, hidden: usize) -> Option<&[u16]> {
    image_at(spans, pos, hidden).map(|(i, r)| &spans[i].rows[r * hidden..][..hidden])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_rules() {
        let r = MemRules { work_max: 2 << 30, guard: 6 << 30 };
        assert_eq!(r.peak_bytes(640 << 20), (2 << 30) + (640 << 20));
        assert!(check_room(&r, (2 << 30) + 1, "x", true).unwrap_err().to_string().contains("INKS_IMAGE_WORK_MB"));
        let avail = mem_available().unwrap();
        assert!(avail > 0);
        assert!(check_room(&r, avail, "x", false).is_err()); // nothing left for the guard
        let lax = MemRules { work_max: usize::MAX, guard: 0 };
        assert!(check_room(&lax, 1 << 20, "x", true).is_ok());
    }

    #[test]
    fn rows_by_position() {
        let h = 4;
        let a = ImageSpan { pos: 10, rows: Arc::new((0..3 * h as u16).collect()) };
        let b = ImageSpan { pos: 20, rows: Arc::new((100..100 + 2 * h as u16).collect()) };
        let sp = vec![a, b];
        assert_eq!(image_row(&sp, 10, h), Some(&[0u16, 1, 2, 3][..]));
        assert_eq!(image_row(&sp, 12, h), Some(&[8u16, 9, 10, 11][..]));
        assert_eq!(image_row(&sp, 13, h), None);
        assert_eq!(image_row(&sp, 21, h), Some(&[104u16, 105, 106, 107][..]));
        assert_eq!(image_row(&sp, 9, h), None);
        assert_eq!(image_at(&sp, 21, h), Some((1, 1)));
        let mut ids = vec![5, vision::IMAGE_TOKEN, vision::IMAGE_TOKEN, 6, vision::IMAGE_TOKEN, 7];
        assert_eq!(image_runs(&mut ids), vec![(1, 2), (4, 1)]);
        let b = fe_ink::images::IMG_ID_BASE;
        assert_eq!(ids, vec![5, b | 1, b | 1, 6, b | 2, 7]);
    }

    /// The pack's tower has Mini's shapes and Small's projector (no GPU: headers only).
    #[test]
    fn pack_tower_shapes() {
        let dir = crate::model_dir();
        let Ok(st) = MultiSt::open_dir(&dir) else {
            eprintln!("skipped: no pack at {}", dir.display());
            return;
        };
        let (d, s, _) = st.tensor_info("model.visual.proj_out.weight").unwrap();
        assert_eq!((d.as_str(), s), ("BF16", vec![4608, 4096]));
        assert_eq!(st.tensor_info("model.visual.proj_in.weight").unwrap().1, vec![4096, 4 * vision::VD]);
        assert_eq!(st.tensor_info("model.visual.backbone.embeddings.patch_embedding.weight").unwrap().1, vec![vision::VD, 1200]);
        assert!(st.tensor_info(&format!("model.visual.backbone.layers.{}.ln_1.weight", vision::VLAYERS - 1)).is_ok());
        assert!(st.tensor_info(&format!("model.visual.backbone.layers.{}.ln_1.weight", vision::VLAYERS)).is_err());
        assert_eq!(st.tensor_f32("model.visual.backbone.embeddings.position_embedding").unwrap().len(), vision::POS_GRID * vision::POS_GRID * vision::VD);
    }
}
