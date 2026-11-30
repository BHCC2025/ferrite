//! Park pool (GLM_PARK): the rows of conversations the cards no longer hold, kept in host RAM and on disk, so a request that
//! continues one of them resumes at its longest common prefix instead of feeding it again.
//!
//! A sequence's state is position-indexed and append-only (PORT.md section 5): per position, every layer's latent row (576
//! bf16), the full layers' indexer key (128 bf16), the MTP layer's latent row; nothing else. Parking copies rows 0 .. n of those
//! buffers off the cards, byte for byte; a restore writes them back to the same positions, so the cards hold exactly the rows
//! they held (checked by `Engine::park_test`: the restored rows read back equal, and the next step's logits equal those
//! without the park).
//!
//! - Tiers: RAM first (`GLM_PARK=RAM_MIB[,DISK_MIB]`), then files in `GLM_PARK_DIR` (default /var/tmp/ferrite/glm-park, mode 0700, cleared
//!   at start and on exit). Least recently used goes down a tier, then out.
//! - RAM is only taken while MemAvailable stays above `GLM_PARK_RESERVE_MIB` (default 8,192) after the entry: the RAM expert store
//!   must never be pushed into swap. Files are written and read with the page cache dropped behind them.
//! - Match: every request, the held sequence's common prefix with the prompt against every parked one's; a parked one is restored
//!   when it is longer by `GLM_PARK_MIN` rows (default 512). The held sequence is parked first when the request would drop at
//!   least that many of its rows (switching to another conversation, or to a parked one).
//! - Restores write only rows the cards do not already hold (from the common prefix of the held and the parked sequence).
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context as _, Result};

/// Rows a copy chunk moves at most (bytes = rows x bytes a row of the buffer).
const CHUNK_BYTES: usize = 64 << 20;

/// What the pool needs of the engine.
pub trait Dev {
    /// Bytes a row of every per-position buffer, in a fixed order, and whether it is the MTP layer's.
    fn layout(&self) -> Result<Vec<(usize, bool)>>;
    /// Rows of the MTP layer that hold real rows (positions below), 0 without one.
    fn mtp_next(&self) -> usize;
    /// Rows r0 .. r0 + out.len() / bytes a row of buffer `b` into `out`.
    fn read_rows(&mut self, b: usize, r0: usize, out: &mut [u8]) -> Result<()>;
    /// `data` into rows r0 .. of buffer `b`.
    fn write_rows(&mut self, b: usize, r0: usize, data: &[u8]) -> Result<()>;
    /// After a restore: the cards hold the parked rows below `upto` (rows below `keep` were the held sequence's and identical),
    /// the MTP layer real rows below `mtp_next`.
    fn restored(&mut self, keep: usize, upto: usize, mtp_next: usize) -> Result<()>;
}

/// The common prefix of two token sequences.
pub fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

enum Store {
    Ram(Vec<u8>),
    Disk(PathBuf),
}

struct Entry {
    toks: Vec<u32>,
    mtp_next: usize,
    bytes: u64,
    store: Store,
    last: u64,
    /// the entry a running prepare restores: never spilled or dropped meanwhile
    pinned: bool,
}

pub struct Pool {
    /// false: prepare does nothing (the parked entries stay; GLM_CTL `park=0` / `park=1`)
    pub enabled: bool,
    pub ram_cap: u64,
    pub disk_cap: u64,
    pub reserve: u64,
    pub min_rows: usize,
    dir: PathBuf,
    entries: Vec<Entry>,
    tick: u64,
    files: u64,
    /// MemAvailable in bytes (a function so tests can fake it).
    avail: fn() -> u64,
}

/// MemAvailable of /proc/meminfo in bytes (0 when unreadable: then RAM is never taken).
pub fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
        s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
    }).map_or(0, |kb| kb * 1024)
}

fn drop_cache(f: &std::fs::File) {
    use std::os::fd::AsRawFd;
    unsafe {
        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

/// A park file that never holds much page cache: every 256 MiB written are synced and dropped from the cache, so are the reads
/// (the RAM expert store must not be pushed out to make room for file pages).
struct Lean {
    f: std::fs::File,
    since: u64,
}
const LEAN_STEP: u64 = 256 << 20;
impl Lean {
    fn new(f: std::fs::File) -> Lean {
        Lean { f, since: 0 }
    }
    fn settle(&mut self, write: bool) -> std::io::Result<()> {
        if write {
            self.f.sync_data()?;
        }
        drop_cache(&self.f);
        self.since = 0;
        Ok(())
    }
}
impl Write for Lean {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let n = self.f.write(b)?;
        self.since += n as u64;
        if self.since >= LEAN_STEP {
            self.settle(true)?;
        }
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.settle(true)
    }
}
impl Read for Lean {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let n = self.f.read(b)?;
        self.since += n as u64;
        if self.since >= LEAN_STEP {
            self.settle(false)?;
        }
        Ok(n)
    }
}
impl Seek for Lean {
    fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
        self.f.seek(p)
    }
}

impl Pool {
    /// From GLM_PARK / GLM_PARK_DIR / GLM_PARK_RESERVE_MIB / GLM_PARK_MIN; None when GLM_PARK is unset or 0.
    pub fn from_env() -> Result<Option<Pool>> {
        let Ok(v) = std::env::var("GLM_PARK") else { return Ok(None) };
        let f: Vec<u64> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let (ram, disk) = (f.first().copied().unwrap_or(0), f.get(1).copied().unwrap_or(0));
        if ram == 0 && disk == 0 {
            return Ok(None);
        }
        let mib = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(d);
        let dir = PathBuf::from(std::env::var("GLM_PARK_DIR").unwrap_or_else(|_| "/var/tmp/ferrite/glm-park".into()));
        let p = Pool::new(ram << 20, disk << 20, mib("GLM_PARK_RESERVE_MIB", 8192) << 20,
            mib("GLM_PARK_MIN", 512) as usize, dir, mem_available)?;
        Ok(Some(p))
    }

    pub fn new(ram_cap: u64, disk_cap: u64, reserve: u64, min_rows: usize, dir: PathBuf, avail: fn() -> u64) -> Result<Pool> {
        if disk_cap > 0 {
            use std::os::unix::fs::PermissionsExt;
            std::fs::create_dir_all(&dir).with_context(|| format!("park folder {}", dir.display()))?;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
            for e in std::fs::read_dir(&dir)?.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with("park-") && n.ends_with(".bin") {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        Ok(Pool { enabled: true, ram_cap, disk_cap, reserve, min_rows: min_rows.max(1), dir, entries: Vec::new(), tick: 0, files: 0, avail })
    }

    /// Drops every parked entry (RAM freed, files removed); the pool stays as enabled as it was.
    pub fn clear(&mut self) {
        while !self.entries.is_empty() {
            self.remove(0);
        }
    }
    pub fn ram_used(&self) -> u64 {
        self.entries.iter().filter(|e| matches!(e.store, Store::Ram(_))).map(|e| e.bytes).sum()
    }
    pub fn disk_used(&self) -> u64 {
        self.entries.iter().filter(|e| matches!(e.store, Store::Disk(_))).map(|e| e.bytes).sum()
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// One line: entries, rows, RAM and disk use against the caps.
    pub fn state(&self) -> String {
        format!("{} parked ({} rows), RAM {} of {} MiB, disk {} of {} MiB, MemAvailable {} MiB", self.entries.len(),
            self.entries.iter().map(|e| e.toks.len()).sum::<usize>(), self.ram_used() >> 20, self.ram_cap >> 20, self.disk_used() >> 20,
            self.disk_cap >> 20, (self.avail)() >> 20)
    }

    /// Before a request. `seq`: the tokens whose rows the cards hold; `prompt`: the request's. Parks the held sequence when the
    /// request would drop `min_rows` or more of its rows, restores the parked one with the longest common prefix when it beats the
    /// held one by `min_rows`. On return `seq` names the rows the cards hold. Returns a log line ("" when nothing happened).
    pub fn prepare<D: Dev>(&mut self, d: &mut D, seq: &mut Vec<u32>, prompt: &[u32]) -> Result<String> {
        if !self.enabled {
            return Ok(String::new());
        }
        let cap = prompt.len().saturating_sub(1);
        let held = lcp(seq, prompt).min(cap);
        let best = self.entries.iter().enumerate().map(|(i, e)| (i, lcp(&e.toks, prompt).min(cap), e.last))
            .max_by_key(|&(_, l, t)| (l, t));
        let mut log = String::new();
        let restore = best.filter(|&(_, l, _)| l >= held + self.min_rows);
        if let Some((i, _, _)) = restore {
            self.entries[i].pinned = true;
        }
        if restore.is_some() || seq.len() - held >= self.min_rows {
            let r = self.park(d, seq);
            if r.is_err() {
                self.entries.iter_mut().for_each(|e| e.pinned = false);
            }
            log += &r?;
        }
        if let Some((_, l, _)) = restore {
            // parking may have moved it in the list
            let i = self.entries.iter().position(|e| e.pinned).context("parked entry vanished")?;
            self.entries[i].pinned = false;
            let t0 = Instant::now();
            let keep = lcp(seq, &self.entries[i].toks).min(l);
            let disk = matches!(self.entries[i].store, Store::Disk(_));
            if let Err(x) = self.restore(d, i, keep, l) {
                // a file that went away, a short read: the entry is dropped so the next request does not try it again
                self.remove(i);
                return Err(x);
            }
            self.tick += 1;
            self.entries[i].last = self.tick;
            *seq = self.entries[i].toks[..l].to_vec();
            if !log.is_empty() {
                log += "; ";
            }
            log += &format!("restored {l} rows ({} written, the first {keep} already held) from {} in {:.0} ms", l - keep,
                if disk { "disk" } else { "RAM" }, t0.elapsed().as_secs_f64() * 1e3);
        }
        if !log.is_empty() {
            log += &format!("; pool: {}", self.state());
        }
        Ok(log)
    }

    /// Parks the held sequence `seq` (all its rows); entries it extends are dropped, nothing is done when an entry extends it.
    fn park<D: Dev>(&mut self, d: &mut D, seq: &[u32]) -> Result<String> {
        if seq.len() < self.min_rows {
            return Ok(String::new());
        }
        if self.entries.iter().any(|e| e.toks.len() >= seq.len() && e.toks[..seq.len()] == *seq) {
            return Ok(String::new());
        }
        let lay = d.layout()?;
        let per_row: u64 = lay.iter().map(|x| x.0 as u64).sum();
        let bytes = per_row * seq.len() as u64;
        // superseded entries (prefixes of this one) go first
        let gone: Vec<usize> = (0..self.entries.len()).filter(|&i| !self.entries[i].pinned && seq.starts_with(&self.entries[i].toks)).collect();
        for &i in gone.iter().rev() {
            self.remove(i);
        }
        let t0 = Instant::now();
        let to_ram = self.make_room_ram(bytes)?;
        let to_disk = !to_ram && self.make_room_disk(bytes);
        if !to_ram && !to_disk {
            return Ok(format!("{} rows ({} MiB) not parked: larger than the room", seq.len(), bytes >> 20));
        }
        let mtp_next = d.mtp_next().min(seq.len());
        let store = if to_ram {
            let mut v: Vec<u8> = Vec::with_capacity(bytes as usize);
            save_rows(d, &lay, seq.len(), &mut v)?;
            Store::Ram(v)
        } else {
            let path = self.next_file();
            let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)
                .with_context(|| format!("park file {}", path.display()))?;
            {
                use std::os::unix::fs::PermissionsExt;
                f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
            }
            let mut w = Lean::new(f);
            save_rows(d, &lay, seq.len(), &mut w)?;
            w.flush()?;
            Store::Disk(path)
        };
        self.tick += 1;
        self.entries.push(Entry { toks: seq.to_vec(), mtp_next, bytes, store, last: self.tick, pinned: false });
        Ok(format!("parked {} rows ({} MiB) in {} in {:.0} ms", seq.len(), bytes >> 20, if to_ram { "RAM" } else { "a file" },
            t0.elapsed().as_secs_f64() * 1e3))
    }

    fn next_file(&mut self) -> PathBuf {
        self.files += 1;
        self.dir.join(format!("park-{}-{}.bin", std::process::id(), self.files))
    }

    fn remove(&mut self, i: usize) {
        let e = self.entries.remove(i);
        if let Store::Disk(p) = e.store {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Room for `bytes` in RAM (spilling or dropping least recently used RAM entries); false when RAM cannot take it.
    fn make_room_ram(&mut self, bytes: u64) -> Result<bool> {
        if bytes > self.ram_cap {
            return Ok(false);
        }
        loop {
            let fits_cap = self.ram_used() + bytes <= self.ram_cap;
            let fits_mem = (self.avail)() >= bytes + self.reserve;
            if fits_cap && fits_mem {
                return Ok(true);
            }
            let Some(i) = self.lru(true) else { return Ok(false) };
            self.spill(i)?;
        }
    }

    /// Room for `bytes` on disk (dropping least recently used files); false when the cap is smaller.
    fn make_room_disk(&mut self, bytes: u64) -> bool {
        if bytes > self.disk_cap {
            return false;
        }
        while self.disk_used() + bytes > self.disk_cap {
            match self.lru(false) {
                Some(i) => self.remove(i),
                None => return false,
            }
        }
        true
    }

    fn lru(&self, ram: bool) -> Option<usize> {
        self.entries.iter().enumerate().filter(|(_, e)| !e.pinned && matches!(e.store, Store::Ram(_)) == ram).min_by_key(|(_, e)| e.last)
            .map(|(i, _)| i)
    }

    /// RAM entry `i` to a file (or out, when the disk cannot take it).
    fn spill(&mut self, i: usize) -> Result<()> {
        let bytes = self.entries[i].bytes;
        if !self.make_room_disk(bytes) {
            self.remove(i);
            return Ok(());
        }
        // make_room_disk removes disk entries only, so `i` still names the RAM entry
        let path = self.next_file();
        let Store::Ram(v) = &self.entries[i].store else { bail!("spill of a disk entry") };
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
        {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        let mut w = Lean::new(f);
        w.write_all(v)?;
        w.flush()?;
        self.entries[i].store = Store::Disk(path);
        Ok(())
    }

    fn restore<D: Dev>(&mut self, d: &mut D, i: usize, keep: usize, upto: usize) -> Result<()> {
        let lay = d.layout()?;
        let e = &self.entries[i];
        let n = e.toks.len();
        match &e.store {
            Store::Ram(v) => restore_rows(d, &lay, n, keep, upto, e.mtp_next, &mut std::io::Cursor::new(v.as_slice()))?,
            Store::Disk(p) => {
                let mut f = Lean::new(std::fs::File::open(p)?);
                restore_rows(d, &lay, n, keep, upto, e.mtp_next, &mut f)?;
                f.settle(false)?;
            }
        }
        d.restored(keep, upto, e.mtp_next.min(upto))
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        while !self.entries.is_empty() {
            self.remove(0);
        }
    }
}

/// Rows 0 .. n of every buffer, buffer after buffer, through chunks.
fn save_rows<D: Dev>(d: &mut D, lay: &[(usize, bool)], n: usize, out: &mut dyn Write) -> Result<()> {
    let mut buf = Vec::new();
    for (b, &(rb, _)) in lay.iter().enumerate() {
        let step = (CHUNK_BYTES / rb).max(1);
        let mut r = 0;
        while r < n {
            let m = step.min(n - r);
            buf.resize(m * rb, 0);
            d.read_rows(b, r, &mut buf)?;
            out.write_all(&buf)?;
            r += m;
        }
    }
    Ok(())
}

/// Rows keep .. upto of the main buffers and 0 .. min(mtp_next, upto) of the MTP layer's from a blob of `n` rows a buffer.
fn restore_rows<D: Dev, R: Read + Seek>(d: &mut D, lay: &[(usize, bool)], n: usize, keep: usize, upto: usize, mtp_next: usize, inp: &mut R)
    -> Result<()> {
    if upto > n || keep > upto {
        bail!("park restore of rows {keep} .. {upto} from {n}");
    }
    let mut buf = Vec::new();
    let mut off = 0u64;
    for (b, &(rb, mtp)) in lay.iter().enumerate() {
        let (a, z) = if mtp { (0, mtp_next.min(upto)) } else { (keep, upto) };
        let step = (CHUNK_BYTES / rb).max(1);
        inp.seek(SeekFrom::Start(off + (a * rb) as u64))?;
        let mut r = a;
        while r < z {
            let m = step.min(z - r);
            buf.resize(m * rb, 0);
            inp.read_exact(&mut buf)?;
            d.write_rows(b, r, &buf)?;
            r += m;
        }
        off += (n * rb) as u64;
    }
    Ok(())
}

// ---- the engine's side --------------------------------------------------------------------------------------------------------

impl crate::engine::Engine {
    /// Every per-position buffer: (card, base, bytes a row, MTP layer's), in the pool's order.
    fn park_bufs(&self) -> Result<Vec<(usize, fe_cuda::DevPtr, usize, bool)>> {
        if self.lanes != 1 {
            bail!("GLM_PARK: one lane only (the engine has {})", self.lanes);
        }
        let mut v = Vec::new();
        let mut add = |ci: usize, lw: &crate::load::LayerW, mtp: bool| {
            let cells = lw.lat.len() / crate::engine::LATW;
            v.push((ci, lw.lat.ptr(), crate::engine::LATW * 2, mtp));
            if let Some(idx) = &lw.idx {
                v.push((ci, idx.key.ptr(), idx.key.len() / cells * 2, mtp));
            }
        };
        for (ci, card) in self.cards.iter().enumerate() {
            for lw in &card.layers {
                add(ci, lw, false);
            }
            if let Some(m) = &card.mtp {
                add(ci, &m.lw, true);
            }
        }
        Ok(v)
    }

    /// Bit check of the park pool on the cards (glm-tf parktest): the cards hold A = toks[..a]; a request for B (A's first k
    /// tokens, then other tokens, b in all) parks A and overwrites its rows from k; a request for toks[..a + 1] restores A. The
    /// restored rows 0 .. a must read back as they were, and the logits of row a must equal those of feeding toks[..a + 1] at
    /// once, bit for bit; once through RAM, once through a file in `dir`.
    pub fn park_test(&mut self, toks: &[u32], a: usize, k: usize, b: usize, dir: PathBuf) -> Result<String> {
        if !(k < a && a < toks.len() && b > k && b <= toks.len() && toks.len() < self.cells) {
            bail!("parktest: needs k < a < {} tokens, k < b <= the tokens, within {} cells", toks.len(), self.cells);
        }
        let path = crate::dec::Path::Auto;
        let read_all = |e: &mut Self, n: usize| -> Result<Vec<u8>> {
            let lay = e.layout()?;
            let mut v = Vec::new();
            save_rows(e, &lay, n, &mut v)?;
            Ok(v)
        };
        self.feed(&toks[..a + 1], 0, path)?;
        let want: Vec<u32> = self.last_logits().iter().map(|x| x.to_bits()).collect();
        let rows_a = read_all(self, a)?;
        let mut other: Vec<u32> = toks[..k].to_vec();
        other.extend(toks[k..].iter().rev().take(b - k));
        let mut out = format!("parktest: A {a} tokens, B {b} sharing {k}, {} MiB a sequence of A:", rows_a.len() >> 20);
        let mut bad = 0usize;
        for (tier, ram, disk) in [("RAM", 1u64 << 40, 0u64), ("file", 0, 1 << 40)] {
            let mut pool = Pool::new(ram, disk, 0, 1, dir.clone(), mem_available)?;
            self.feed(&toks[..a], 0, path)?;
            let mut seq = toks[..a].to_vec();
            let l1 = pool.prepare(self, &mut seq, &other)?;
            let from = lcp(&seq, &other).min(other.len() - 1);
            self.feed(&other[from..], from, path)?;
            seq = other.clone();
            let prompt = &toks[..a + 1];
            let l2 = pool.prepare(self, &mut seq, prompt)?;
            let from = lcp(&seq, prompt).min(a);
            let back = read_all(self, a)?;
            let drows = back.iter().zip(&rows_a).filter(|(x, y)| x != y).count();
            self.feed(&prompt[from..], from, path)?;
            let got: Vec<u32> = self.last_logits().iter().map(|x| x.to_bits()).collect();
            let dl = got.iter().zip(&want).filter(|(x, y)| x != y).count();
            bad += drows + dl + (from != a) as usize;
            out += &format!("\n  {tier}: [{l1}] [{l2}]; resumed at {from}; restored rows: {drows} of {} bytes differ; logits of row {a}: {dl} of {} differ",
                rows_a.len(), want.len());
        }
        out += &format!("\nparktest {}", if bad == 0 { "PASS" } else { "FAIL" });
        if bad > 0 {
            bail!("{out}");
        }
        Ok(out)
    }
}

impl Dev for crate::engine::Engine {
    fn layout(&self) -> Result<Vec<(usize, bool)>> {
        Ok(self.park_bufs()?.into_iter().map(|x| (x.2, x.3)).collect())
    }
    fn mtp_next(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.next)
    }
    fn read_rows(&mut self, b: usize, r0: usize, out: &mut [u8]) -> Result<()> {
        let (ci, p, rb, _) = self.park_bufs()?[b];
        self.cards[ci].ctx.bind()?;
        fe_cuda::memcpy_dtoh(out, fe_cuda::DevPtr(p.0 + (r0 * rb) as u64))?;
        Ok(())
    }
    fn write_rows(&mut self, b: usize, r0: usize, data: &[u8]) -> Result<()> {
        let (ci, p, rb, _) = self.park_bufs()?[b];
        self.cards[ci].ctx.bind()?;
        fe_cuda::memcpy_htod(fe_cuda::DevPtr(p.0 + (r0 * rb) as u64), data)?;
        Ok(())
    }
    fn restored(&mut self, keep: usize, upto: usize, mtp_next: usize) -> Result<()> {
        // rows past `upto` below the graph bound may hold another sequence's rows: the next graph step clears them
        self.dirty[0] = self.dirty[0].max(upto.min(crate::engine::TOPK));
        if let Some(m) = self.mtp.as_mut() {
            m.park_restored(keep, mtp_next);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Buffers in host memory: two main ones (rows of 3 and 5 bytes) and an MTP one (4 bytes).
    struct Fake {
        bufs: Vec<Vec<u8>>,
        rb: Vec<(usize, bool)>,
        mtp_next: usize,
        restores: Vec<(usize, usize, usize)>,
    }
    impl Fake {
        fn new(cells: usize) -> Fake {
            let rb = vec![(3, false), (5, false), (4, true)];
            Fake { bufs: rb.iter().map(|x| vec![0u8; cells * x.0]).collect(), rb, mtp_next: 0, restores: Vec::new() }
        }
        /// The rows a sequence's tokens make (a function of the prefix, like a model's K/V).
        fn feed(&mut self, toks: &[u32], from: usize) {
            for p in from..toks.len() {
                let h = toks[..=p].iter().fold(17u64, |a, &t| a.wrapping_mul(31).wrapping_add(t as u64));
                for (b, &(rb, _)) in self.rb.iter().enumerate() {
                    for k in 0..rb {
                        self.bufs[b][p * rb + k] = (h >> (k * 3 % 56)) as u8 ^ b as u8;
                    }
                }
            }
            self.mtp_next = toks.len();
        }
        fn rows(&self, n: usize) -> Vec<Vec<u8>> {
            self.bufs.iter().zip(&self.rb).map(|(v, &(rb, _))| v[..n * rb].to_vec()).collect()
        }
    }
    impl Dev for Fake {
        fn layout(&self) -> Result<Vec<(usize, bool)>> {
            Ok(self.rb.clone())
        }
        fn mtp_next(&self) -> usize {
            self.mtp_next
        }
        fn read_rows(&mut self, b: usize, r0: usize, out: &mut [u8]) -> Result<()> {
            let rb = self.rb[b].0;
            out.copy_from_slice(&self.bufs[b][r0 * rb..r0 * rb + out.len()]);
            Ok(())
        }
        fn write_rows(&mut self, b: usize, r0: usize, data: &[u8]) -> Result<()> {
            let rb = self.rb[b].0;
            self.bufs[b][r0 * rb..r0 * rb + data.len()].copy_from_slice(data);
            Ok(())
        }
        fn restored(&mut self, keep: usize, upto: usize, mtp_next: usize) -> Result<()> {
            self.restores.push((keep, upto, mtp_next));
            self.mtp_next = mtp_next;
            Ok(())
        }
    }

    fn big() -> u64 {
        1 << 40
    }
    fn small() -> u64 {
        0
    }
    fn dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("fe-glm-park-test-{name}-{}", std::process::id()))
    }
    fn conv(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| if i < 100 { i } else { seed * 1000 + i }).collect()
    }

    /// One request of the server: prepare, then feed from the common prefix, then the held rows are the prompt.
    fn request(p: &mut Pool, d: &mut Fake, seq: &mut Vec<u32>, prompt: &[u32]) -> (usize, String) {
        let log = p.prepare(d, seq, prompt).unwrap();
        let from = lcp(seq, prompt).min(prompt.len() - 1);
        d.feed(prompt, from);
        *seq = prompt.to_vec();
        (from, log)
    }

    fn switch_case(ram: u64, disk: u64, avail: fn() -> u64, name: &str) {
        let mut d = Fake::new(10_000);
        let mut p = Pool::new(ram, disk, 0, 64, dir(name), avail).unwrap();
        let mut seq = Vec::new();
        let (a1, b1) = (conv(1, 2_000), conv(2, 3_000));
        let mut a2 = a1.clone();
        a2.extend(5_000..5_040);
        let mut b2 = b1.clone();
        b2.extend(6_000..6_040);
        assert_eq!(request(&mut p, &mut d, &mut seq, &a1).0, 0);
        assert_eq!(request(&mut p, &mut d, &mut seq, &b1).0, 100, "the shared first 100 tokens stay");
        assert_eq!(p.len(), 1, "A was parked");
        let (from, log) = request(&mut p, &mut d, &mut seq, &a2);
        assert_eq!(from, 2_000, "A resumes where it was: {log}");
        assert_eq!(*d.restores.last().unwrap(), (100, 2_000, 2_000));
        // the rows are what feeding a2 from 0 makes
        let mut fresh = Fake::new(10_000);
        fresh.feed(&a2, 0);
        assert_eq!(d.rows(a2.len()), fresh.rows(a2.len()));
        let (from, _) = request(&mut p, &mut d, &mut seq, &b2);
        assert_eq!(from, 3_000);
        let mut fresh = Fake::new(10_000);
        fresh.feed(&b2, 0);
        assert_eq!(d.rows(b2.len()), fresh.rows(b2.len()));
        // B was parked as b1 before; the restore replaced nothing, a2 (longer than a1) superseded a1
        assert_eq!(p.len(), 2, "{}", p.state());
    }

    #[test]
    fn switch_ram() {
        switch_case(1 << 30, 0, big, "ram");
    }
    #[test]
    fn switch_disk() {
        switch_case(0, 1 << 30, big, "disk");
    }
    #[test]
    fn switch_disk_when_memory_is_short() {
        // MemAvailable below the entry: RAM is never taken, the disk is
        switch_case(1 << 30, 1 << 30, small, "short");
    }

    #[test]
    fn lru_spills_then_drops() {
        let mut d = Fake::new(10_000);
        let per_row = 12u64;
        // RAM holds one 1,000-row entry, disk one more
        let mut p = Pool::new(1_000 * per_row, 1_000 * per_row, 0, 64, dir("lru"), big).unwrap();
        let mut seq = Vec::new();
        let convs: Vec<Vec<u32>> = (1..=3).map(|s| conv(s, 1_000)).collect();
        for c in &convs {
            request(&mut p, &mut d, &mut seq, c);
        }
        // conv 1 parked to RAM, then conv 2 parked: conv 1 spilled to disk; conv 3 held
        assert_eq!(p.len(), 2);
        assert_eq!(p.ram_used(), 1_000 * per_row);
        assert_eq!(p.disk_used(), 1_000 * per_row);
        let mut c4 = convs[0].clone();
        c4.push(9);
        let (from, log) = request(&mut p, &mut d, &mut seq, &c4);
        assert_eq!(from, 1_000, "{log}");
        assert!(log.contains("from disk"), "{log}");
        let mut fresh = Fake::new(10_000);
        fresh.feed(&c4, 0);
        assert_eq!(d.rows(c4.len()), fresh.rows(c4.len()));
        // a fourth conversation pushes the oldest out
        request(&mut p, &mut d, &mut seq, &conv(7, 1_000));
        assert!(p.len() <= 2 && p.ram_used() <= 1_000 * per_row && p.disk_used() <= 1_000 * per_row, "{}", p.state());
        let files = std::fs::read_dir(dir("lru")).unwrap().count();
        assert_eq!(files as u64 * 1_000 * per_row, p.disk_used(), "one file a disk entry");
        drop(p);
        assert_eq!(std::fs::read_dir(dir("lru")).unwrap().count(), 0, "files removed on exit");
    }

    #[test]
    fn clear_frees_ram_and_removes_files() {
        let mut d = Fake::new(10_000);
        let mut p = Pool::new(12_000, 1 << 30, 0, 64, dir("clear"), big).unwrap();
        let mut seq = Vec::new();
        for c in 1..=3 {
            request(&mut p, &mut d, &mut seq, &conv(c, 1_000));
        }
        assert!(p.ram_used() > 0 && p.disk_used() > 0, "{}", p.state());
        p.clear();
        assert_eq!((p.len(), p.ram_used(), p.disk_used()), (0, 0, 0));
        assert_eq!(std::fs::read_dir(dir("clear")).unwrap().count(), 0);
    }

    #[test]
    fn a_lost_file_drops_its_entry() {
        let mut d = Fake::new(10_000);
        let mut p = Pool::new(0, 1 << 30, 0, 64, dir("lost"), big).unwrap();
        let mut seq = Vec::new();
        let (a, b) = (conv(1, 1_000), conv(2, 1_000));
        request(&mut p, &mut d, &mut seq, &a);
        request(&mut p, &mut d, &mut seq, &b);
        for e in std::fs::read_dir(dir("lost")).unwrap().flatten() {
            std::fs::remove_file(e.path()).unwrap();
        }
        let mut a2 = a.clone();
        a2.push(9);
        assert!(p.prepare(&mut d, &mut seq, &a2).is_err());
        assert!(p.entries.iter().all(|e| e.toks != a), "the lost entry is gone");
        // B (parked again, to a new file, by the failed request) still serves the shared first 100 rows; A's 1,000 are gone
        seq.clear();
        let log = p.prepare(&mut d, &mut seq, &a2).unwrap();
        assert!(!log.contains("restored 1000"), "{log}");
    }

    #[test]
    fn short_sequences_and_small_gains_are_left_alone() {
        let mut d = Fake::new(10_000);
        let mut p = Pool::new(1 << 30, 0, 0, 512, dir("min"), big).unwrap();
        let mut seq = Vec::new();
        request(&mut p, &mut d, &mut seq, &conv(1, 300));
        request(&mut p, &mut d, &mut seq, &conv(2, 300));
        assert_eq!(p.len(), 0, "below GLM_PARK_MIN rows nothing is parked");
    }
}
