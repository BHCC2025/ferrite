//! Muse-Glimmer vision input for `--engine muse` (crates/fe-musev): image and video parts of chat requests.
//!
//! Server side ([`take_media`], [`place_media`], on the request threads, CPU only):
//! - `image_url` / `input_image` / `image` parts (PNG, JPEG, WebP, GIF first frame) and `video_url` / `input_video` /
//!   `video` parts (animated GIF / WebP; a still picture is a two-frame video), as base64 `data:` URLs or http(s)
//!   URLs, which the server fetches (curl, `MUSEV_FETCH_S` seconds, `MUSEV_MEDIA_MB` MiB a file);
//! - each part is decoded and preprocessed (fe_musev::Preprocessor: the HF processor's resize and token count), kept
//!   in the media store under a key, and left as `{"type": "image_url"}` / `{"type": "video_url"}` for the chat
//!   template, which writes one `<|patch|>` (200092) / `<|video|>` (200091) for it;
//! - after tokenizing, each placeholder becomes the processor's run (`<|image_start|>`, n x `<|patch|>`,
//!   `<|image_end|>`; a video: `<|vid_start|>`, per frame group `Time: t s` and its `<|video|>` rows, separators,
//!   `<|vid_end|>`). The embedding rows carry picture ids (`PIC_FLAG | key << 17 | row`) instead of the placeholder
//!   token, so the prompt cache tells pictures apart and resumes a conversation that sends the same picture again
//!   (same bytes, same key).
//!
//! Engine side ([`Splicer`], on the engine thread): a prompt piece with picture ids gets them back as the placeholder
//! token, the picture is encoded on the card (fe_musev::VisionModel, kept in a small LRU of `MUSEV_CACHE_MB`), and the
//! rows go to `fe_muse::engine::Model::prefill_spliced`.
use std::collections::{HashMap, VecDeque};
use std::hash::Hasher;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context as _, Result, anyhow, ensure};
use fe_cuda::{DevPtr, DeviceBuffer, Stream};
use fe_musev::{IMAGE_TOKEN, Prepared, Preprocessor, PromptPart, TEXT_D, VIDEO_TOKEN};
use serde_json::{Value as Json, json};

/// Prompt ids of embedding rows: flag bit, 14-bit picture key, 17-bit row.
pub const PIC_FLAG: u32 = 0x8000_0000;
const ROW_BITS: u32 = 17;
const KEY_MASK: u32 = (1 << 14) - 1;

pub fn pic_id(key: u32, row: usize) -> u32 {
    PIC_FLAG | ((key & KEY_MASK) << ROW_BITS) | row as u32
}

/// (key, row) of a picture id.
pub fn pic_of(id: u32) -> Option<(u32, usize)> {
    (id & PIC_FLAG != 0).then(|| ((id >> ROW_BITS) & KEY_MASK, (id & ((1 << ROW_BITS) - 1)) as usize))
}

fn envu(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The prepared pictures and videos of recent requests by key (LRU by bytes, `MUSEV_STORE_MB`, default 1024).
struct Store {
    pre: Preprocessor,
    by_hash: HashMap<u64, u32>,
    items: HashMap<u32, (u64, Arc<Prepared>)>,
    order: VecDeque<u32>,
    bytes: usize,
    cap: usize,
    next: u32,
}

static STORE: OnceLock<Mutex<Store>> = OnceLock::new();

/// The engine has loaded the encoder: chat requests may carry pictures from now on.
pub fn enable(pre: Preprocessor) {
    let _ = STORE.set(Mutex::new(Store { pre, by_hash: HashMap::new(), items: HashMap::new(), order: VecDeque::new(), bytes: 0,
        cap: envu("MUSEV_STORE_MB", 1024) << 20, next: 0 }));
}

pub fn enabled() -> bool {
    STORE.get().is_some()
}

fn store() -> Result<std::sync::MutexGuard<'static, Store>> {
    STORE.get().ok_or_else(|| anyhow!("vision is not loaded"))?.lock().map_err(|_| anyhow!("media store poisoned"))
}

/// The prepared picture of `key`, if still held.
pub fn get(key: u32) -> Option<Arc<Prepared>> {
    let st = store().ok()?;
    st.items.get(&key).map(|v| v.1.clone())
}

fn held_bytes(p: &Prepared) -> usize {
    p.img.len() + 64 * 1024
}

impl Store {
    fn touch(&mut self, key: u32) {
        if let Some(i) = self.order.iter().position(|&k| k == key) {
            self.order.remove(i);
        }
        self.order.push_back(key);
    }

    fn remove(&mut self, key: u32) {
        if let Some((h, p)) = self.items.remove(&key) {
            self.bytes -= held_bytes(&p);
            self.by_hash.remove(&h);
        }
        if let Some(i) = self.order.iter().position(|&k| k == key) {
            self.order.remove(i);
        }
    }

    /// The key of the media `hash`, preparing it with `make` when not held; `keep` keys are not evicted (this request's).
    fn key_of(&mut self, hash: u64, keep: &[u32], make: impl FnOnce(&Preprocessor) -> Result<Prepared>) -> Result<(u32, Arc<Prepared>)> {
        if let Some(&k) = self.by_hash.get(&hash) {
            self.touch(k);
            return Ok((k, self.items[&k].1.clone()));
        }
        let p = Arc::new(make(&self.pre)?);
        let key = self.next;
        self.next = (self.next + 1) & KEY_MASK;
        self.remove(key);
        self.bytes += held_bytes(&p);
        self.items.insert(key, (hash, p.clone()));
        self.by_hash.insert(hash, key);
        self.order.push_back(key);
        while self.bytes > self.cap {
            let Some(old) = self.order.iter().copied().find(|k| *k != key && !keep.contains(k)) else { break };
            self.remove(old);
        }
        Ok((key, p))
    }
}

/// One picture or video of a request, in prompt order.
pub struct Media {
    pub key: u32,
    pub video: bool,
    pub p: Arc<Prepared>,
}

fn b64(data: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() / 4 * 3);
    let (mut acc, mut nb) = (0u32, 0u32);
    for c in data.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            _ => return None,
        } as u32;
        acc = (acc << 6) | v;
        nb += 6;
        if nb >= 8 {
            nb -= 8;
            out.push((acc >> nb) as u8);
        }
    }
    Some(out)
}

/// The bytes of a media URL: a base64 `data:` URL, or http(s) fetched with curl.
fn fetch(url: &str, at: &str) -> Result<Vec<u8>, String> {
    let max = envu("MUSEV_MEDIA_MB", 32) << 20;
    let head = url.chars().take(8).collect::<String>().to_ascii_lowercase();
    if head.starts_with("data:") {
        let comma = url.find(',').ok_or_else(|| format!("{at}: a data: URL without ',' before the data"))?;
        if !url[5..comma].to_ascii_lowercase().split(';').any(|p| p.trim() == "base64") {
            return Err(format!("{at}: the data: URL must be base64 (data:image/png;base64,...)"));
        }
        if (url.len() - comma) / 4 * 3 > max + 3 {
            return Err(format!("{at}: the file is larger than {} MiB (MUSEV_MEDIA_MB)", max >> 20));
        }
        return b64(&url[comma + 1..]).ok_or_else(|| format!("{at}: the base64 data is not valid"));
    }
    if !(head.starts_with("http://") || head.starts_with("https://")) {
        return Err(format!("{at}: the URL must be a data: URL or http(s)"));
    }
    let out = std::process::Command::new("curl")
        .args(["-sSfL", "--proto", "=http,https", "--max-time", &envu("MUSEV_FETCH_S", 30).to_string(), "--max-filesize",
            &max.to_string(), "-o", "-", "--", url])
        .output()
        .map_err(|e| format!("{at}: fetching the URL: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("{at}: fetching {url}: {}", err.trim()));
    }
    if out.stdout.len() > max {
        return Err(format!("{at}: the file is larger than {} MiB (MUSEV_MEDIA_MB)", max >> 20));
    }
    Ok(out.stdout)
}

fn part_url(p: &Json, field: &str) -> Option<String> {
    match p.get(field) {
        Some(Json::String(u)) => Some(u.clone()),
        Some(Json::Object(o)) => o.get("url").and_then(Json::as_str).map(str::to_string),
        _ => None,
    }
    .or_else(|| p.get("url").and_then(Json::as_str).map(str::to_string))
}

/// Take the pictures and videos out of the image / video parts of `messages` (prompt order), each part left as
/// `{"type": "image_url"}` / `{"type": "video_url"}` for the template.
pub fn take_media(messages: &mut [Json]) -> Result<Vec<Media>, String> {
    let max_items = envu("MUSEV_MAX_MEDIA", 16);
    let mut out: Vec<Media> = Vec::new();
    for (i, m) in messages.iter_mut().enumerate() {
        let Some(Json::Array(parts)) = m.get_mut("content") else { continue };
        for (j, p) in parts.iter_mut().enumerate() {
            let ty = p.get("type").and_then(Json::as_str).unwrap_or("").to_string();
            let video = match ty.as_str() {
                "image_url" | "input_image" | "image" => false,
                "video_url" | "input_video" | "video" => true,
                _ => continue,
            };
            let at = format!("messages[{i}].content[{j}]");
            if out.len() >= max_items {
                return Err(format!("{at}: more than {max_items} pictures / videos in one request (MUSEV_MAX_MEDIA)"));
            }
            let field = if video { "video_url" } else { "image_url" };
            let url = part_url(p, field).or_else(|| part_url(p, &ty))
                .ok_or_else(|| format!("{at}: a {ty} part needs {field}.url (a data: URL or an http(s) URL)"))?;
            let bytes = fetch(&url, &at)?;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            h.write_u8(video as u8);
            h.write(&bytes);
            let hash = h.finish();
            let keep: Vec<u32> = out.iter().map(|m| m.key).collect();
            let (key, prep) = store().map_err(|e| e.to_string())?
                .key_of(hash, &keep, |pre| if video { pre.prepare_animation(&bytes) } else { pre.prepare(&bytes) })
                .map_err(|e| format!("{at}: {e:#}"))?;
            out.push(Media { key, video, p: prep });
            *p = json!({"type": field});
        }
    }
    Ok(out)
}

/// Each `<|patch|>` / `<|video|>` the template wrote (one a part, in order) becomes the media's prompt run, its
/// embedding rows as picture ids; `tok` tokenizes the video timestamps.
pub fn place_media(ids: Vec<u32>, media: &[Media], tok: impl Fn(&str) -> Result<Vec<u32>, String>) -> Result<Vec<u32>, String> {
    let n = ids.iter().filter(|&&t| t == IMAGE_TOKEN || t == VIDEO_TOKEN).count();
    if n != media.len() {
        return Err(format!("the chat template placed {n} of the {} pictures / videos of this request", media.len()));
    }
    let mut out = Vec::with_capacity(ids.len() + media.iter().map(|m| m.p.n_tokens() + 8 * m.p.groups).sum::<usize>());
    let mut it = media.iter();
    for t in ids {
        if t != IMAGE_TOKEN && t != VIDEO_TOKEN {
            out.push(t);
            continue;
        }
        let m = it.next().expect("counted above");
        if (t == VIDEO_TOKEN) != m.video {
            return Err("the chat template placed the pictures and videos of this request out of order".into());
        }
        let et = m.p.embed_token();
        let mut row = 0usize;
        for part in m.p.prompt_parts() {
            match part {
                PromptPart::Tokens(v) => {
                    for x in v {
                        if x == et {
                            out.push(pic_id(m.key, row));
                            row += 1;
                        } else {
                            out.push(x);
                        }
                    }
                }
                PromptPart::Text(s) => out.extend(tok(&s)?),
            }
        }
        debug_assert_eq!(row, m.p.n_tokens());
    }
    let rows: usize = media.iter().map(|m| m.p.n_tokens()).sum();
    tracing::info!("chat request with {} picture(s) / video(s) ({}): {rows} embedding rows of {} prompt tokens", media.len(),
        media.iter().map(|m| format!("{}{} x {}", if m.video { format!("video {} groups ", m.p.groups) } else { String::new() },
            m.p.width, m.p.height)).collect::<Vec<_>>().join(", "), out.len());
    Ok(out)
}

/// Engine side: the encoder and the encoded rows of recent pictures (LRU, `MUSEV_CACHE_MB`, default 256).
pub struct Splicer {
    pub vm: fe_musev::VisionModel,
    s: Stream,
    cache: Vec<(u32, Arc<Prepared>, DeviceBuffer<u16>, u64)>,
    budget: usize,
    clock: u64,
}

impl Splicer {
    pub fn load(dir: &std::path::Path) -> Result<Splicer> {
        let vm = fe_musev::VisionModel::load(dir).context("vision encoder")?;
        Ok(Splicer { vm, s: Stream::new()?, cache: vec![], budget: envu("MUSEV_CACHE_MB", 256) << 20, clock: 0 })
    }

    /// The encoded rows of `key` (encoding it now if not cached).
    fn rows_of(&mut self, key: u32) -> Result<DevPtr> {
        self.clock += 1;
        let p = get(key).ok_or_else(|| anyhow!("picture {key} is no longer held (MUSEV_STORE_MB)"))?;
        if let Some(c) = self.cache.iter_mut().find(|c| c.0 == key && Arc::ptr_eq(&c.1, &p)) {
            c.3 = self.clock;
            return Ok(c.2.ptr());
        }
        self.cache.retain(|c| c.0 != key);
        let n = p.n_tokens() * TEXT_D;
        let t = std::time::Instant::now();
        let buf = DeviceBuffer::<u16>::zeroed(n)?;
        self.vm.encode(&self.s, &p, buf.ptr())?;
        self.s.sync()?;
        tracing::info!("muse vision: encoded {}{} x {} into {} rows in {:.0} ms", if p.is_video() { format!("a video of {} groups, ", p.groups) } else { String::new() },
            p.width, p.height, p.n_tokens(), t.elapsed().as_secs_f64() * 1e3);
        let ptr = buf.ptr();
        self.cache.push((key, p, buf, self.clock));
        Ok(ptr)
    }

    /// A prompt piece with picture ids: the piece with the placeholder tokens back, and (row, embedding) pairs.
    pub fn map(&mut self, toks: &[u32]) -> Result<Option<(Vec<u32>, Vec<(usize, DevPtr)>)>> {
        Ok(self.map_many(&[toks])?.map(|(mut t, r)| (t.pop().unwrap_or_default(), r)))
    }

    /// The pieces of one forward (a batched step: prompt pieces beside decoding rows), mapped as `map`, rows
    /// numbered over the pieces in order. The cache keeps every picture this forward uses (one LRU pass at the end).
    pub fn map_many(&mut self, pieces: &[&[u32]]) -> Result<Option<(Vec<Vec<u32>>, Vec<(usize, DevPtr)>)>> {
        if !pieces.iter().any(|p| p.iter().any(|&t| t & PIC_FLAG != 0)) {
            return Ok(None);
        }
        let now = self.clock + 1;
        let mut outs = Vec::with_capacity(pieces.len());
        let mut rows = vec![];
        let mut i0 = 0;
        for toks in pieces {
            let mut out = Vec::with_capacity(toks.len());
            let mut cur: Option<(u32, DevPtr, u32, usize)> = None;
            for (i, &t) in toks.iter().enumerate() {
                let Some((key, row)) = pic_of(t) else {
                    out.push(t);
                    continue;
                };
                let (base, et, n) = match cur {
                    Some((k, b, e, n)) if k == key => (b, e, n),
                    _ => {
                        let b = self.rows_of(key)?;
                        let p = get(key).ok_or_else(|| anyhow!("picture {key} is no longer held"))?;
                        let c = (key, b, p.embed_token(), p.n_tokens());
                        cur = Some(c);
                        (c.1, c.2, c.3)
                    }
                };
                ensure!(row < n, "picture {key}: row {row} of {n}");
                out.push(et);
                rows.push((i0 + i, base.add::<u16>(row * TEXT_D)));
            }
            i0 += toks.len();
            outs.push(out);
        }
        // the LRU, keeping what this forward uses
        let mut total: usize = self.cache.iter().map(|c| c.2.bytes()).sum();
        while total > self.budget {
            let Some(i) = self.cache.iter().enumerate().filter(|(_, c)| c.3 < now).min_by_key(|(_, c)| c.3).map(|(i, _)| i) else { break };
            total -= self.cache[i].2.bytes();
            self.cache.remove(i);
        }
        Ok(Some((outs, rows)))
    }
}
