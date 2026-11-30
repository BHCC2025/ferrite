//! Loading: non-expert tensors and card experts to a card, RAM experts into fe-tq's striped store.
use crate::cfg::Cfg;
use crate::st::StFile;
use anyhow::{bail, Context as _, Result};
use fe_cuda::DeviceBuffer;
use fe_glmt::Desc;
use fe_tq::exec::{Exec, Placement, Src, Store};
use fe_tq::model::Entry;
use fe_tq::pool::{Pool, Topo};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};

/// An FP8 matrix on the card: E4M3 codes [n][k] and one f32 scale per 128 x 128 block.
pub struct Fp8 {
    pub w: DeviceBuffer<u8>,
    pub s: DeviceBuffer<f32>,
    pub n: usize,
    pub k: usize,
}

fn up<T: Copy>(bytes: &[u8]) -> Result<DeviceBuffer<T>> {
    let b = DeviceBuffer::<T>::alloc(bytes.len() / std::mem::size_of::<T>())?;
    fe_cuda::memcpy_htod(b.ptr(), bytes)?;
    Ok(b)
}
pub fn fp8(st: &StFile, name: &str, n: usize, k: usize) -> Result<Fp8> {
    let w = st.read(&format!("{name}.weight"), "F8_E4M3", n * k)?;
    let s = st.read(&format!("{name}.weight_scale_inv"), "F32", n.div_ceil(128) * (k / 128))?;
    Ok(Fp8 { w: up(&w)?, s: up(&s)?, n, k })
}
/// FP8 matrices with the same k stacked by rows (each part's rows a multiple of 128, the last part any count).
pub fn fp8_cat(st: &StFile, parts: &[(String, usize)], k: usize) -> Result<Fp8> {
    let (mut w, mut s) = (Vec::new(), Vec::new());
    for (i, (name, n)) in parts.iter().enumerate() {
        if i + 1 < parts.len() && n % 128 != 0 {
            bail!("fp8_cat: {name} has {n} rows, not a multiple of 128");
        }
        w.extend_from_slice(&st.read(&format!("{name}.weight"), "F8_E4M3", n * k)?);
        s.extend_from_slice(&st.read(&format!("{name}.weight_scale_inv"), "F32", n.div_ceil(128) * (k / 128))?);
    }
    let n = parts.iter().map(|p| p.1).sum();
    Ok(Fp8 { w: up(&w)?, s: up(&s)?, n, k })
}
/// The output rows r0 .. r1 (multiples of 128) of an FP8 matrix given as its file bytes: codes `w` [n][k] and block scales `s`.
pub fn fp8_rows(w: &[u8], s: &[u8], k: usize, r0: usize, r1: usize) -> Result<Fp8> {
    let sb = (k / 128) * 4;
    Ok(Fp8 { w: up(&w[r0 * k..r1 * k])?, s: up(&s[r0 / 128 * sb..r1.div_ceil(128) * sb])?, n: r1 - r0, k })
}
/// bf16 values (file bytes) to the current card.
pub fn up16(bytes: &[u8]) -> Result<DeviceBuffer<u16>> {
    up(bytes)
}
pub fn bf16(st: &StFile, name: &str, elems: usize) -> Result<DeviceBuffer<u16>> {
    up(&st.read(name, "BF16", elems)?)
}

pub struct Idx {
    pub wq_b: Fp8,
    pub knw: DeviceBuffer<u16>,
    pub knb: DeviceBuffer<u16>,
    pub wproj: DeviceBuffer<u16>,
    /// Indexer keys [ctx][128] bf16.
    pub key: DeviceBuffer<u16>,
}
pub enum Mlp {
    Dense { gate: Fp8, up: Fp8, down: Fp8 },
    /// `sgu`: the shared expert's gate and up rows as one FP8 matrix (gate rows 0 .. moe_inter, then up); `sg` / `su` are
    /// views of its halves (each row keeps its own codes and scales).
    Moe { rgate: DeviceBuffer<u16>, bias: DeviceBuffer<f32>, sgu: Fp8, sg: Fp8, su: Fp8, sd: Fp8, desc: DeviceBuffer<Desc>,
        /// The table on the host (which experts this card holds, and where).
        desc_h: Vec<Desc>, _blobs: DeviceBuffer<u8> },
}
pub struct LayerW {
    pub l: usize,
    pub in_norm: DeviceBuffer<u16>,
    pub post_norm: DeviceBuffer<u16>,
    pub qa_norm: DeviceBuffer<u16>,
    pub kva_norm: DeviceBuffer<u16>,
    /// q_a_proj, the indexer's wk (a full layer) and kv_a_proj_with_mqa as one FP8 matrix (rows 0 .. 2048 q_a, then
    /// 128 rows of wk, then 576 rows of kv_a from `kv_off`; every part starts on a 128-row scale block, so each row
    /// keeps its own codes and scales): one GEMM for the three projections of the input norm. Every output element
    /// is the same dot product as from its own matrix.
    pub qkv: Fp8,
    pub kv_off: usize,
    /// q_b_proj: all rows, or only this card's heads when the q split keeps each head's rows on one card
    /// ([`LayerW::qparts`]).
    pub q_b: Fp8,
    /// Where every head's q_b rows and W_k^T live: (first head, end, q_b codes, q_b scales, W_k^T), ascending heads,
    /// covering all heads; a part may be another card's memory (read by peer access). Each part starts on a head, so
    /// on a 256-row boundary (two 128-row scale blocks).
    pub qparts: Vec<QPart>,
    /// kv_b_proj as bf16(e4m3 * scale), split for the absorbed form: W_k^T per head [64][512][192] and W_v per head
    /// [64][256][512].
    pub wkt: DeviceBuffer<u16>,
    pub wv: DeviceBuffer<u16>,
    /// This card's output rows of o_proj (the row split, `engine::Tp`).
    pub o: Fp8,
    pub idx: Option<Idx>,
    pub mlp: Mlp,
    /// Latent K/V rows [ctx][576] bf16.
    pub lat: DeviceBuffer<u16>,
}

#[derive(Clone, Copy, Debug)]
pub struct QPart {
    pub h0: usize,
    pub h1: usize,
    pub w: fe_cuda::DevPtr,
    pub s: fe_cuda::DevPtr,
    pub wkt: fe_cuda::DevPtr,
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn e4m3(b: u8) -> f32 {
    let (e, m) = (((b >> 3) & 15) as u32, (b & 7) as u32);
    let v = if e == 0 { m as f32 * (1.0 / 512.0) } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    if b & 0x80 != 0 { -v } else { v }
}
/// Round to nearest even to bf16 bits.
fn to_bf16(f: f32) -> u16 {
    let b = f.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
/// kv_b_proj (E4M3 [heads * (nope + vdim)][kv_lora], one scale per 128 x 128 block) as bf16(q * scale):
/// W_k^T [heads][kv_lora][nope] and W_v [heads][vdim][kv_lora].
fn kv_b_split(cfg: &Cfg, st: &StFile, name: &str) -> Result<(Vec<u16>, Vec<u16>)> {
    let (nh, per, lat) = (cfg.heads, cfg.nope + cfg.vdim, cfg.kv_lora);
    let w = st.read(&format!("{name}.weight"), "F8_E4M3", nh * per * lat)?;
    let sb = st.read(&format!("{name}.weight_scale_inv"), "F32", (nh * per).div_ceil(128) * (lat / 128))?;
    let sc: Vec<f32> = sb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let v = |row: usize, c: usize| to_bf16(e4m3(w[row * lat + c]) * sc[(row / 128) * (lat / 128) + c / 128]);
    let mut wkt = vec![0u16; nh * lat * cfg.nope];
    let mut wv = vec![0u16; nh * cfg.vdim * lat];
    for h in 0..nh {
        for j in 0..cfg.nope {
            for c in 0..lat {
                wkt[(h * lat + c) * cfg.nope + j] = v(h * per + j, c);
            }
        }
        for i in 0..cfg.vdim {
            for c in 0..lat {
                wv[(h * cfg.vdim + i) * lat + c] = v(h * per + cfg.nope + i, c);
            }
        }
    }
    Ok((wkt, wv))
}

/// Layer `l` to the current context. `entries` / `on_card`: the layer's routed experts and which of them this card holds.
/// `o_rows`: the output rows of o_proj this card keeps. Returns the layer and o_proj's file bytes (codes, block scales) for
/// the cards that take the other rows.
pub fn load_layer(cfg: &Cfg, model: &Path, l: usize, ctx: usize, entries: &[Entry], on_card: &[bool], o_rows: (usize, usize))
    -> Result<(LayerW, Vec<u8>, Vec<u8>)> {
    let st = StFile::open(&model.join(format!("base/L{l:02}.safetensors")))?;
    let p = format!("model.layers.{l}.");
    let a = format!("{p}self_attn.");
    let (hid, nh) = (cfg.hid, cfg.heads);
    let idx = if cfg.full[l] {
        let i = format!("{a}indexer.");
        Some(Idx {
            wq_b: fp8(&st, &format!("{i}wq_b"), cfg.idx_heads * cfg.idx_dim, cfg.q_lora)?,
            knw: bf16(&st, &format!("{i}k_norm.weight"), cfg.idx_dim)?,
            knb: bf16(&st, &format!("{i}k_norm.bias"), cfg.idx_dim)?,
            wproj: bf16(&st, &format!("{i}weights_proj.weight"), cfg.idx_heads * hid)?,
            key: DeviceBuffer::zeroed(ctx * cfg.idx_dim)?,
        })
    } else {
        None
    };
    let mlp = if cfg.dense[l] {
        Mlp::Dense {
            gate: fp8(&st, &format!("{p}mlp.gate_proj"), cfg.inter, hid)?,
            up: fp8(&st, &format!("{p}mlp.up_proj"), cfg.inter, hid)?,
            down: fp8(&st, &format!("{p}mlp.down_proj"), hid, cfg.inter)?,
        }
    } else {
        let s = format!("{p}mlp.shared_experts.");
        let total: usize = entries.iter().zip(on_card).filter(|(_, c)| **c).map(|(e, _)| e.bytes as usize).sum();
        let blobs = DeviceBuffer::<u8>::alloc(total + fe_glmt::BLOB_SLACK)?;
        let mut desc = vec![Desc::default(); cfg.n_exp];
        if total > 0 {
            let f = File::open(model.join(format!("experts/L{l:02}.bin")))?;
            let mut buf: Vec<u8> = Vec::new();
            let mut off = 0usize;
            for (i, e) in entries.iter().enumerate() {
                if !on_card[i] {
                    continue;
                }
                buf.resize(e.bytes as usize, 0);
                f.read_exact_at(&mut buf, e.offset).with_context(|| format!("experts/L{l:02}.bin expert {i}"))?;
                unsafe { libc::posix_fadvise(f.as_raw_fd(), e.offset as i64, e.bytes as i64, libc::POSIX_FADV_DONTNEED) };
                fe_cuda::memcpy_htod(blobs.ptr().byte_add(off), &buf)?;
                desc[i] = Desc { base: blobs.ptr().byte_add(off).0, bits: e.fmt.bits as u32, group: e.fmt.group as u32 };
                off += e.bytes as usize;
            }
            unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
        // joined only when GLM_SGU=1 at load; otherwise the two matrices as before and an empty `sgu`
        let (sgu, sg, su) = if std::env::var("GLM_SGU").is_ok_and(|v| v == "1") {
            let sgu = fp8_cat(&st, &[(format!("{s}gate_proj"), cfg.moe_inter), (format!("{s}up_proj"), cfg.moe_inter)], hid)?;
            let half = |i: usize| -> Fp8 {
                let (n, sb) = (cfg.moe_inter, hid / 128);
                unsafe { Fp8 { w: DeviceBuffer::view(sgu.w.ptr().add::<u8>(i * n * hid), n * hid), s: DeviceBuffer::view(sgu.s.ptr().add::<f32>(i * n / 128 * sb), n / 128 * sb), n, k: hid } }
            };
            let (sg, su) = (half(0), half(1));
            (sgu, sg, su)
        } else {
            let e = Fp8 { w: DeviceBuffer::zeroed(1)?, s: DeviceBuffer::zeroed(1)?, n: 0, k: hid };
            (e, fp8(&st, &format!("{s}gate_proj"), cfg.moe_inter, hid)?, fp8(&st, &format!("{s}up_proj"), cfg.moe_inter, hid)?)
        };
        Mlp::Moe {
            sgu,
            sg,
            su,
            rgate: bf16(&st, &format!("{p}mlp.gate.weight"), cfg.n_exp * hid)?,
            bias: up(&st.read(&format!("{p}mlp.gate.e_score_correction_bias"), "F32", cfg.n_exp)?)?,
            sd: fp8(&st, &format!("{s}down_proj"), hid, cfg.moe_inter)?,
            desc: DeviceBuffer::from_slice(&desc)?,
            desc_h: desc,
            _blobs: blobs,
        }
    };
    let mut parts = vec![(format!("{a}q_a_proj"), cfg.q_lora)];
    if cfg.full[l] {
        parts.push((format!("{a}indexer.wk"), cfg.idx_dim));
    }
    parts.push((format!("{a}kv_a_proj_with_mqa"), cfg.kv_lora + cfg.rope));
    let kv_off = if cfg.full[l] { cfg.q_lora + cfg.idx_dim } else { cfg.q_lora };
    let qkv = fp8_cat(&st, &parts, hid)?;
    let (wkt, wv) = kv_b_split(cfg, &st, &format!("{a}kv_b_proj"))?;
    let ka = nh * cfg.vdim;
    let ow = st.read(&format!("{a}o_proj.weight"), "F8_E4M3", hid * ka)?;
    let os = st.read(&format!("{a}o_proj.weight_scale_inv"), "F32", hid.div_ceil(128) * (ka / 128))?;
    let q_b = fp8(&st, &format!("{a}q_b_proj"), nh * (cfg.nope + cfg.rope), cfg.q_lora)?;
    let wkt: DeviceBuffer<u16> = up(bytes_of(&wkt))?;
    let qparts = vec![QPart { h0: 0, h1: nh, w: q_b.w.ptr(), s: q_b.s.ptr(), wkt: wkt.ptr() }];
    Ok((LayerW {
        l,
        qparts,
        in_norm: bf16(&st, &format!("{p}input_layernorm.weight"), hid)?,
        post_norm: bf16(&st, &format!("{p}post_attention_layernorm.weight"), hid)?,
        qa_norm: bf16(&st, &format!("{a}q_a_layernorm.weight"), cfg.q_lora)?,
        kva_norm: bf16(&st, &format!("{a}kv_a_layernorm.weight"), cfg.kv_lora)?,
        qkv,
        kv_off,
        q_b,
        wkt,
        wv: up(bytes_of(&wv))?,
        o: fp8_rows(&ow, &os, ka, o_rows.0, o_rows.1)?,
        idx,
        mlp,
        lat: DeviceBuffer::zeroed(ctx * (cfg.kv_lora + cfg.rope))?,
    }, ow, os))
}

/// Free memory of every NUMA node in MiB (free pages + droppable page cache).
pub fn node_free_mib() -> Vec<u64> {
    let mut v = Vec::new();
    for n in 0.. {
        let Ok(s) = std::fs::read_to_string(format!("/sys/devices/system/node/node{n}/meminfo")) else { break };
        let kb = |k: &str| s.lines().find(|l| l.contains(k)).and_then(|l| l.split_whitespace().rev().nth(1)?.parse::<u64>().ok()).unwrap_or(0);
        // free + page cache that can be dropped (file pages without shared memory)
        v.push((kb("MemFree:") + kb("FilePages:").saturating_sub(kb("Shmem:"))) / 1024);
    }
    v
}

/// Resident memory of this process in MiB.
pub fn rss_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
    }).unwrap_or(0) / 1024
}

/// One staged expert blob in a recycled, page-aligned buffer (it goes back to `home` when the last user drops it).
struct Blob<'a> {
    buf: Vec<u8>,
    off: usize,
    len: usize,
    home: &'a Mutex<Vec<Vec<u8>>>,
}
impl Blob<'_> {
    fn data(&self) -> &[u8] {
        &self.buf[self.off..self.off + self.len]
    }
}
impl Drop for Blob<'_> {
    fn drop(&mut self) {
        self.home.lock().unwrap().push(std::mem::take(&mut self.buf));
    }
}

/// GLM_MLOCK=1 (default OFF): the RAM store is locked in memory as it fills (fe_tq::exec::set_mlock), so the memory the rest of
/// the load takes after it cannot swap stripes of the store out. Needs RLIMIT_MEMLOCK of the store's size: the soft limit is
/// raised to the hard one; GLM_MLOCK_SUDO=1 also asks `sudo -n prlimit` to lift this process's limit. Without the room the
/// store is not locked (warning). OFF by default: on the full model (2026-11-27, session s3) the registration of the locked
/// store with the driver (cuMemHostRegister -> pin_user_pages, long-term pin) then stalled in direct compaction / page migration
/// for more than 10 minutes with 16 GB free, and 264 of 8192 sampled store pages landed off their node.
fn mlock_setup(need: u64) {
    if !std::env::var("GLM_MLOCK").is_ok_and(|v| v == "1") {
        fe_tq::exec::set_mlock(false);
        return;
    }
    let get = || {
        let mut r = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut r) };
        r
    };
    let mut r = get();
    if r.rlim_cur < need && r.rlim_max > r.rlim_cur {
        let n = libc::rlimit { rlim_cur: r.rlim_max, rlim_max: r.rlim_max };
        unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &n) };
        r = get();
    }
    if r.rlim_cur < need && std::env::var("GLM_MLOCK_SUDO").is_ok_and(|v| v == "1") {
        let pid = std::process::id().to_string();
        let ok = std::process::Command::new("sudo").args(["-n", "prlimit", "--pid", &pid, "--memlock=unlimited:unlimited"]).status().map_or(false, |s| s.success());
        r = get();
        eprintln!("glm: sudo prlimit for the memory lock: {}", if ok { "done" } else { "refused" });
    }
    let fits = r.rlim_cur == libc::RLIM_INFINITY || r.rlim_cur >= need;
    fe_tq::exec::set_mlock(fits);
    if fits {
        eprintln!("glm: the RAM store is locked in memory as it fills ({:.1} GiB, RLIMIT_MEMLOCK {})", need as f64 / (1u64 << 30) as f64,
            if r.rlim_cur == libc::RLIM_INFINITY { "unlimited".to_string() } else { format!("{:.1} GiB", r.rlim_cur as f64 / (1u64 << 30) as f64) });
    } else {
        eprintln!("glm: WARNING: RLIMIT_MEMLOCK {:.1} GiB is below the RAM store ({:.1} GiB): the store is NOT locked and can be swapped out at the \
            load's end (GLM_MLOCK_SUDO=1, or raise the limit)", r.rlim_cur as f64 / (1u64 << 30) as f64, need as f64 / (1u64 << 30) as f64);
    }
}

/// System-wide memory in GiB: anonymous, page cache, shared memory, slab, unevictable.
fn meminfo_gib() -> String {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let g = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()).unwrap_or(0.0) / 1048576.0;
    format!("anon {:.1} cache {:.1} shmem {:.1} slab {:.1} unevictable {:.1} free {:.1}", g("AnonPages:"), g("Cached:"), g("Shmem:"),
        g("Slab:"), g("Unevictable:"), g("MemFree:"))
}

/// The RAM experts (`list`: layer and index entry, in file order) into a striped store, read by ONE sequential
/// reader (O_DIRECT, so nothing lands in the page cache) a window of blobs ahead of the pool threads, which copy
/// their own slices (first touch on their node). Stops when a NUMA node's free memory falls under `min_free_mib`.
pub fn load_ram(model: &Path, list: &[(usize, Entry)], min_free_mib: u64) -> Result<Exec> {
    let topo = Topo::detect();
    mlock_setup(list.iter().map(|x| x.1.bytes).sum::<u64>() + (1 << 30));
    let mut pool = Pool::new(&topo.flat(), std::time::Duration::from_millis(20));
    let srcs: Vec<Src> = list.iter().map(|(_, e)| Src { file: 0, offset: 0, src: e.fmt, fmt: e.fmt, node: e.node.max(0) as usize }).collect();
    let n = list.len();
    // fetches a blob takes: 6 parts a thread, + 2 a socket-1 partner with FE_TQ_MIRROR (glm53-tail)
    let mir = fe_tq::exec::mirror_rows(Placement::Striped, topo.nodes(), topo.threads()) > 0;
    let per = (topo.threads() * 6 + if mir { topo.threads() } else { 0 }) as u32;
    let home: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
    let total: u64 = list.iter().map(|x| x.1.bytes).sum();
    let biggest = list.iter().map(|x| x.1.bytes as usize).max().unwrap_or(0);
    let mut warned = false;
    let slots: Vec<Mutex<Option<Arc<Blob>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let left: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(per)).collect();
    let freed = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let why: Mutex<Option<String>> = Mutex::new(None);
    const WINDOW: usize = 16;
    let t0 = std::time::Instant::now();
    let store = std::thread::scope(|sc| -> Result<Store> {
        let (slots, freed, abort, why, home) = (&slots, &freed, &abort, &why, &home);
        sc.spawn(move || {
            let fail = |m: String| {
                *why.lock().unwrap() = Some(m);
                abort.store(true, SeqCst);
            };
            let mut cur: Option<(usize, File)> = None;
            let mut bytes = 0u64;
            for (i, (layer, e)) in list.iter().enumerate() {
                while i - freed.load(Acquire) >= WINDOW {
                    if abort.load(Acquire) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                if cur.as_ref().map(|c| c.0) != Some(*layer) {
                    let p = model.join(format!("experts/L{layer:02}.bin"));
                    let f = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(&p).or_else(|_| File::open(&p));
                    match f {
                        Ok(f) => cur = Some((*layer, f)),
                        Err(x) => return fail(format!("open {p:?}: {x}")),
                    }
                }
                let len = e.bytes as usize;
                let mut buf = home.lock().unwrap().pop().unwrap_or_else(|| vec![0u8; biggest + 4096]);
                let off = (4096 - buf.as_ptr() as usize % 4096) % 4096;
                if let Err(x) = cur.as_ref().unwrap().1.read_exact_at(&mut buf[off..off + len], e.offset) {
                    return fail(format!("experts/L{layer:02}.bin at {}: {x}", e.offset));
                }
                bytes += len as u64;
                *slots[i].lock().unwrap() = Some(Arc::new(Blob { buf, off, len, home: &home }));
                if i % 64 == 63 {
                    // stop while the rest still would not fit the machine; a full node alone only spills to its neighbours
                    let free = node_free_mib();
                    let (all, rest) = (free.iter().sum::<u64>(), (total - bytes) >> 20);
                    if all < rest + min_free_mib * free.len() as u64 {
                        return fail(format!("{all} MiB free on all NUMA nodes for {rest} MiB of RAM experts still to load (+ {min_free_mib} MiB a \
                            node to keep) after {i} of {n}: load stopped. Process {} MiB; per node {free:?}; {}", rss_mib(), meminfo_gib()));
                    }
                    if !warned && free.iter().any(|f| *f < min_free_mib) {
                        warned = true;
                        eprintln!("glm: a NUMA node is full after {i} of {n} RAM experts (its threads now get memory of other nodes): \
                            per node {free:?} MiB; process {} MiB; {}", rss_mib(), meminfo_gib());
                    }
                }
                if i % 512 == 511 || i + 1 == n {
                    let s = t0.elapsed().as_secs_f64();
                    eprintln!("glm: RAM experts {}/{n}, {:.1} GiB, {:.0} s, {:.0} MB/s, process {:.1} GiB, free per node {:?} MiB; {}", i + 1,
                        bytes as f64 / (1u64 << 30) as f64, s, bytes as f64 / 1e6 / s, rss_mib() as f64 / 1024.0, node_free_mib(), meminfo_gib());
                }
            }
        });
        let fetch = |e: usize, off: usize, dst: &mut [u8]| -> std::result::Result<(), String> {
            let b = loop {
                if abort.load(Acquire) {
                    return Err("load stopped".into());
                }
                if let Some(b) = slots[e].lock().unwrap().clone() {
                    break b;
                }
                std::thread::sleep(std::time::Duration::from_micros(100));
            };
            dst.copy_from_slice(&b.data()[off..off + dst.len()]);
            if left[e].fetch_sub(1, AcqRel) == 1 {
                *slots[e].lock().unwrap() = None;
                freed.fetch_add(1, AcqRel);
            }
            Ok(())
        };
        let r = Store::load_with(&mut pool, &topo, Placement::Striped, &srcs, true, &fetch);
        if r.is_err() {
            abort.store(true, SeqCst);
        }
        r
    });
    if let Some(m) = why.lock().unwrap().take() {
        bail!("{m}");
    }
    let store = store?;
    let (pages, bad) = store.check_nodes(256);
    let (locked, lerr) = fe_tq::exec::mlock_stats();
    eprintln!("glm: RAM store {:.1} GiB in {:.0} s; {bad} of {pages} sampled pages off their node; locked {:.1} GiB{}", store.bytes as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64(), locked as f64 / (1u64 << 30) as f64, if lerr != 0 { format!(" (mlock failed: errno {lerr})") } else { String::new() });
    // FE_TQ_SMT=1 (glm53-tail): Exec::new adds the SMT helpers (not the engine CPU, GLM_ENGINE_CPU)
    Ok(Exec::new(pool, store))
}
