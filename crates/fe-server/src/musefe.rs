//! `--engine muse`: the q4 scheduler (crate::q4: lanes, batched decode, prompt cache, park pool) over Muse-Glimmer-1.5-30B
//! (crates/fe-muse, `fe_muse::engine::Model`) on one card.
//!
//! Load: --weights-dir / --model-dir (the checkpoint folder), MUSE_LANES slots (4), the server's context (each slot up
//! to it; the global layers' page pool holds MUSE_KV_POSITIONS positions over all slots, default the context + a page
//! a slot). Snapshots: the sliding layers' last 2048 positions (82 MB host memory each); the global layers' K / V
//! stays in the slot's pages (positions are only appended).
//!
//! Tensor parallel (feature muse-tp, tools/serve-muse-gb10-tp2.sh): with FE_TP_RANK set this is rank 0 of two
//! (crates/fe-musetp): it loads its share of the text model, keeps the drafter and the vision encoder, and sends every
//! state-changing model call to the follower (`muse-follow`) before running it (the `tp_*` calls of fe-muse
//! engine/tp.rs; on one card they are the plain calls).
use std::path::PathBuf;

use anyhow::{Result, bail, ensure};

use crate::q4::{Cfg, Item, ItemOut, Q4Engine, Q4Model};
use fe_muse::engine::tp::{TpPark as Park, TpSnap as Snap};
use fe_muse::engine::{Model, VOCAB};

pub struct MuseFe {
    pub m: Model,
    /// the vision encoder (crate::musevis), MUSE_VISION=0: none
    pub vis: Option<crate::musevis::Splicer>,
    _cu: std::sync::Arc<fe_cuda::Context>,
    mem_available: usize,
}

fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<usize>().ok()))
        .map_or(0, |kb| kb * 1024)
}

impl Q4Model for MuseFe {
    type Snap = Snap;
    type Park = Park;
    fn n_slots(&self) -> usize {
        self.m.slots
    }
    fn ctx(&self) -> usize {
        self.m.ctx
    }
    fn has_mtp(&self) -> bool {
        self.m.dfl.is_some()
    }
    fn has_snapshots(&self) -> bool {
        true
    }
    fn max_drafts(&self) -> usize {
        15
    }
    fn mem_available(&self) -> usize {
        self.mem_available
    }
    fn snap_bytes(&self) -> usize {
        self.m.snap_bytes()
    }
    fn reset_slot(&mut self, s: usize) -> Result<()> {
        self.m.tp_reset_slot(s)
    }
    fn prefill(&mut self, s: usize, toks: &[u32], logits: bool) -> Result<Option<Vec<f32>>> {
        let want: Vec<usize> = if logits { vec![toks.len() - 1] } else { vec![] };
        if let Some((t, rows)) = self.vis.as_mut().map(|v| v.map(toks)).transpose()?.flatten() {
            let (_, lg) = self.m.tp_prefill(s, &t, &want, &rows)?;
            return Ok(logits.then_some(lg));
        }
        let (_, lg) = self.m.tp_prefill(s, toks, &want, &[])?;
        Ok(logits.then_some(lg))
    }
    fn step(&mut self, items: &[Item]) -> Result<Vec<ItemOut>> {
        // a prompt piece with pictures read beside decoding rows (crate::musevis)
        let pieces: Vec<&[u32]> = items.iter().map(|it| it.rows).collect();
        let vis = self.vis.as_mut().map(|v| v.map_many(&pieces)).transpose()?.flatten();
        let v: Vec<(usize, &[u32])> = match &vis {
            Some((t, _)) => items.iter().zip(t).map(|(it, t)| (it.slot, t.as_slice())).collect(),
            None => items.iter().map(|it| (it.slot, it.rows)).collect(),
        };
        if let Some((_, rows)) = &vis {
            self.m.img_rows = rows.clone();
        }
        let total: usize = items.iter().map(|it| it.rows.len()).sum();
        let lr: Vec<usize> = (0..total).collect();
        let mut copy = Vec::with_capacity(total);
        for it in items {
            copy.extend(std::iter::repeat_n(it.logits, it.rows.len()));
        }
        let (ids, lg) = self.m.tp_step(&v, &lr, &copy)?;
        let nc = copy.iter().filter(|&&c| c).count();
        if ids.len() != total || lg.len() != nc * VOCAB {
            bail!("step: {} ids / {} logits for {total} rows ({nc} copied)", ids.len(), lg.len());
        }
        let mut outs = Vec::with_capacity(items.len());
        let (mut r, mut j) = (0, 0);
        for it in items {
            let mut o = ItemOut::default();
            for _ in 0..it.rows.len() {
                o.argmax.push(ids[r]);
                if it.logits {
                    o.logits.push(lg[j * VOCAB..(j + 1) * VOCAB].to_vec());
                    j += 1;
                }
                r += 1;
            }
            outs.push(o);
        }
        Ok(outs)
    }
    fn commit(&mut self, s: usize, n: usize) -> Result<()> {
        self.m.tp_commit_rows(s, n)
    }
    fn commit_many(&mut self, c: &[(usize, usize)]) -> Result<()> {
        self.m.tp_commit_rows_many(c)
    }
    fn mtp_draft(&mut self, items: &[(usize, u32)], ks: &[usize]) -> Result<Vec<Vec<u32>>> {
        let mut out = vec![vec![]; items.len()];
        if self.m.dfl.is_none() {
            return Ok(out);
        }
        ensure!(ks.len() == items.len(), "mtp_draft: {} k of {} items", ks.len(), items.len());
        // a draft block takes 16 positions of the slot: none in the last 16 (plain decode there)
        let ok: Vec<usize> = (0..items.len()).filter(|&i| ks[i] >= 1
            && self.m.lens[items[i].0] + fe_muse::dflash::BLK <= self.m.ctx).collect();
        if !ok.is_empty() {
            let sub: Vec<(usize, u32)> = ok.iter().map(|&i| items[i]).collect();
            let subk: Vec<usize> = ok.iter().map(|&i| ks[i]).collect();
            for (&i, d) in ok.iter().zip(self.m.dflash_draft_ks(&sub, &subk)?) {
                out[i] = d;
            }
        }
        Ok(out)
    }
    fn snap_save(&mut self, s: usize) -> Result<Snap> {
        self.m.tp_snap_save(s)
    }
    fn snap_restore(&mut self, s: usize, sn: &Snap) -> Result<()> {
        self.m.tp_snap_restore(s, sn)
    }
    fn park(&mut self, s: usize, sn: &Snap) -> Result<Park> {
        self.m.tp_park(s, sn)
    }
    fn unpark(&mut self, s: usize, pk: &Park) -> Result<()> {
        self.m.tp_unpark(s, pk)
    }
    fn park_bytes(&self, pos: usize) -> usize {
        self.m.park_bytes(pos)
    }
    fn kv_pool(&self) -> Option<(usize, usize, usize)> {
        Some(self.m.kv_pool())
    }
    fn kv_held(&self, s: usize) -> usize {
        self.m.held_pages(s)
    }
}

/// Start the engine: the checkpoint in `dir`, MUSE_LANES slots (4), `ctx` positions a slot.
pub fn start(dir: PathBuf, ctx: usize) -> Result<Q4Engine> {
    const DRAFT_LANES: usize = 0;
    let mut cfg = Cfg::from_env();
    // the DFlash2 drafter: MUSE_DFLASH=0 turns it off; MUSE_DFLASH_DIR, default <checkpoint>-assistant beside it
    let dd = std::env::var("MUSE_DFLASH_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let n = dir.file_name().map(|n| format!("{}-assistant", n.to_string_lossy())).unwrap_or_default();
        dir.with_file_name(n)
    });
    let want_df = std::env::var("MUSE_DFLASH").map_or(true, |v| v != "0") && dd.join("config.json").exists();
    cfg.draft = want_df;
    cfg.drafter = "dflash".into();
    cfg.both = false;
    cfg.drafts = std::env::var("MUSE_DRAFTS").ok().and_then(|v| v.parse().ok()).unwrap_or(7usize).clamp(1, 15);
    // MUSE_DRAFT_LANES (0: every lane drafts) / MUSE_DRAFT_EMA (2.0): above that many decoding lanes only streams
    // that recently accepted MUSE_DRAFT_EMA drafts a step draft. With the small-M GEMVs (8f57f56c) drafting pays at every
    // lane count: gate streams 1-4, A B C C B A, 3 runs each, code 4 streams 170.8 (all) / 142.1 (lanes 2, ema 2) /
    // 150.6 (lanes 2, ema 1), prose 113.7 / 116.8 / 109.1; 1-3 streams within 1% except code 3 streams 159.2 / 154.0.
    if std::env::var_os("Q4_DRAFT_LANES").is_none() {
        cfg.draft_lanes = std::env::var("MUSE_DRAFT_LANES").ok().and_then(|v| v.parse().ok()).unwrap_or(DRAFT_LANES);
    }
    if std::env::var_os("Q4_DRAFT_EMA").is_none() {
        cfg.draft_ema = std::env::var("MUSE_DRAFT_EMA").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0);
    }
    let slots = std::env::var("MUSE_LANES").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize).clamp(1, 8);
    let kvpos = std::env::var("MUSE_KV_POSITIONS").ok().and_then(|v| v.parse::<usize>().ok());
    let cfg_drafts = cfg.drafts;
    Q4Engine::start("muse (Muse-Glimmer-1.5-30B)", cfg, move || {
        let t = std::time::Instant::now();
        let cu = fe_cuda::Context::new(0)?;
        let pages = kvpos.map(|p| p.div_ceil(fe_muse::engine::PAGE) + slots);
        let comm = tp_connect(&dir)?;
        let tp = match comm {
            Some(mut c) => {
                fe_muse::engine::tp::Shape { slots, ctx, pages }.send(c.as_mut())?;
                Some(fe_muse::engine::tp::Tp::new(c)?)
            }
            None => None,
        };
        let mut m = Model::load_tp(&dir, slots, ctx, pages, tp)?;
        if let Some(t) = m.tp.as_mut() {
            // the follower has loaded too: the first call (the split drafter's load) meets it in its replay loop
            t.comm.barrier()?;
            tracing::info!("muse: tensor parallel rank {} of {} up", t.rank, t.world);
        }
        if want_df {
            let (taps, en) = fe_muse::dflash::env_conv();
            m.load_dflash(&dd, taps, en)?;
            tracing::info!("muse: DFlash2 drafter {} ({:.2} GB), up to {} drafts a step", dd.display(),
                m.dfl.as_ref().map_or(0, |d| d.weight_bytes) as f64 / 1e9, cfg_drafts);
        }
        let vis = load_vision(&dir);
        let (free, total) = fe_cuda::mem_info().unwrap_or((0, 0));
        tracing::info!("muse: loaded {} in {:.0} s ({:.1} GB of weights, {:.2} GB K/V; card {:.1} of {:.1} GB free)", dir.display(),
            t.elapsed().as_secs_f64(), m.weight_bytes as f64 / 1e9, m.kv_bytes as f64 / 1e9, free as f64 / 1e9, total as f64 / 1e9);
        Ok(MuseFe { m, vis, _cu: cu, mem_available: mem_available() })
    })
}

/// The vision encoder of the checkpoint (fe-musev), after the text model and drafter: MUSE_VISION=0 leaves it out; a
/// load failure (e.g. no room on the card) is logged and the engine stays text-only.
fn load_vision(dir: &std::path::Path) -> Option<crate::musevis::Splicer> {
    if std::env::var("MUSE_VISION").is_ok_and(|v| v == "0") {
        return None;
    }
    let t = std::time::Instant::now();
    match crate::musevis::Splicer::load(dir) {
        Ok(v) => {
            crate::musevis::enable(v.vm.preprocessor());
            tracing::info!("muse: vision encoder loaded in {:.0} s ({:.2} GB weights + scratch, up to {} patches a pass)",
                t.elapsed().as_secs_f64(), v.vm.vram_bytes() as f64 / 1e9, v.vm.max_patches());
            Some(v)
        }
        Err(e) => {
            tracing::warn!("muse: no vision encoder ({e:#}); image and video parts are answered as text placeholders");
            None
        }
    }
}

/// Rank 0's fabric when FE_TP_RANK is set (tools/tp2.sh; feature muse-tp), else one card.
/// MUSE_TP_LOCAL=N: N ranks on this machine's cards (musev TP3, fe-musetp local.rs), the others started here.
#[cfg(feature = "muse-tp")]
fn tp_connect(dir: &std::path::Path) -> Result<Option<Box<dyn fe_muse::engine::tp::Comm>>> {
    if let Some(c) = fe_musetp::connect_local(dir)? {
        return Ok(Some(c));
    }
    let c = fe_musetp::connect_env()?;
    if let Some(c) = &c {
        if c.rank() != 0 {
            bail!("fe-server is TP rank 0 (FE_TP_RANK={}); the other ranks run muse-follow", c.rank());
        }
    }
    Ok(c)
}

#[cfg(not(feature = "muse-tp"))]
fn tp_connect(_dir: &std::path::Path) -> Result<Option<Box<dyn fe_muse::engine::tp::Comm>>> {
    if std::env::var_os("FE_TP_RANK").is_some() || std::env::var_os("MUSE_TP_LOCAL").is_some() {
        bail!("FE_TP_RANK is set but this fe-server is built without tensor parallel Muse (--features fe-server/muse-tp)");
    }
    Ok(None)
}
