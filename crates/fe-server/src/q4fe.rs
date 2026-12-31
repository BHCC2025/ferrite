//! `--engine q4`: the q4 scheduler (crate::q4) over fe-q4's model (crates/fe-q4, `fe_q4::engine::Model`).
//!
//! Load: Q4_DIR or --weights-dir / --model-dir (the checkpoint folder), Q4_LANES slots (4), the server's context,
//! a workspace of Q4_PIECE rows (prompt pieces) and lanes x 8 logit rows (verify items).
use std::path::PathBuf;

use anyhow::{Result, bail, ensure};

use crate::q4::{Cfg, Item, ItemOut, Q4Engine, Q4Model};

pub struct Q4Fe {
    pub m: fe_q4::engine::Model,
    mem_available: usize,
    snaps: bool,
}

/// A slot's state as fe-q4 saves it.
pub type Snap = fe_q4::snap::Snap;

fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<usize>().ok()))
        .map_or(0, |kb| kb * 1024)
}

impl Q4Fe {
    pub fn load(dir: &std::path::Path, slots: usize, ctx: usize, cfg: &Cfg) -> Result<Q4Fe> {
        let vmax = fe_q4::engine::VMAX;
        let rows = cfg.piece.max(slots * vmax);
        // the MTP block is loaded only when a stream can draft with it (Q4_DRAFT=mtp, or both)
        let want_mtp = cfg.draft && (cfg.drafter != "dflash" || cfg.both);
        let mut m = fe_q4::engine::Model::load_with(dir, slots, ctx, rows, slots * vmax, if want_mtp { None } else { Some(false) })?;
        // Q4_DRAFT=off: the MTP block is not run at all (no catch-up passes); dflash: the DFlash2 drafter (Q4_DFLASH_DIR,
        // default <checkpoint>-Dflash2 beside it) replaces it
        if !cfg.draft {
            m.mtp_on = false;
        } else if cfg.drafter == "dflash" {
            let dd = std::env::var("Q4_DFLASH_DIR").map(PathBuf::from).unwrap_or_else(|_| {
                let n = dir.file_name().map(|n| n.to_string_lossy().replace("-NVFP4", "-Dflash2")).unwrap_or_default();
                dir.with_file_name(n)
            });
            m.load_dflash(&dd)?;
            // Q4_DRAFT=both: the MTP block keeps its cache too, a stream drafts with either (the scheduler picks)
            if cfg.both {
                m.mtp_on = m.has_mtp();
                ensure!(m.mtp_on, "Q4_DRAFT=both: the checkpoint has no MTP block");
            }
            tracing::info!("q4: DFlash2 drafter {} ({:.2} GB)", dd.display(), m.dflash_weight_bytes() as f64 / 1e9);
        }
        // the staging floor again, now that the drafter is on the card
        m.stage_guard()?;
        let snaps = m.has_snapshots();
        Ok(Q4Fe { m, mem_available: mem_available(), snaps })
    }
}

impl Q4Model for Q4Fe {
    type Snap = Snap;
    fn n_slots(&self) -> usize {
        self.m.slots
    }
    fn ctx(&self) -> usize {
        self.m.ctx
    }
    fn has_mtp(&self) -> bool {
        self.m.mtp_on || self.m.has_dflash()
    }
    fn has_snapshots(&self) -> bool {
        self.snaps
    }
    fn max_drafts(&self) -> usize {
        fe_q4::engine::VMAX - 1
    }
    fn mem_available(&self) -> usize {
        self.mem_available
    }
    fn snap_bytes(&self) -> usize {
        self.m.snap_bytes()
    }
    fn reset_slot(&mut self, s: usize) -> Result<()> {
        self.m.reset_slot(s)
    }
    fn prefill(&mut self, s: usize, toks: &[u32], logits: bool) -> Result<Option<Vec<f32>>> {
        let lr: Vec<usize> = if logits { vec![toks.len() - 1] } else { vec![] };
        // prompt rows always through the prompt kernels (fe-q4: the kind picks the kernels, so the cuts keep the bits)
        let lg = self.m.forward_pf(&[(s, toks)], &lr)?;
        Ok(logits.then_some(lg))
    }
    fn step(&mut self, items: &[Item]) -> Result<Vec<ItemOut>> {
        let v: Vec<(usize, &[u32], bool)> = items.iter().map(|it| (it.slot, it.rows, true)).collect();
        let total: usize = items.iter().map(|it| it.rows.len()).sum();
        let lr: Vec<usize> = (0..total).collect();
        // argmax of every row on the card; full logits only for the rows of requests that sample
        let mut copy = vec![];
        let mut r = 0;
        for it in items {
            if it.logits {
                copy.extend(r..r + it.rows.len());
            }
            r += it.rows.len();
        }
        let (ids, lg) = self.m.forward_ids_logits(&v, &lr, &copy)?;
        let vocab = self.m.c.vocab;
        if ids.len() != total || lg.len() != copy.len() * vocab {
            bail!("step: {} ids / {} logits for {total} rows ({} copied)", ids.len(), lg.len(), copy.len());
        }
        let mut outs = Vec::with_capacity(items.len());
        let (mut r, mut j) = (0, 0);
        for it in items {
            let mut o = ItemOut::default();
            for _ in 0..it.rows.len() {
                o.argmax.push(ids[r]);
                if it.logits {
                    o.logits.push(lg[j * vocab..(j + 1) * vocab].to_vec());
                    j += 1;
                }
                r += 1;
            }
            outs.push(o);
        }
        Ok(outs)
    }
    fn commit(&mut self, s: usize, n: usize) -> Result<()> {
        self.m.commit(s, n)
    }
    fn commit_many(&mut self, c: &[(usize, usize)]) -> Result<()> {
        self.m.commit_many(c)
    }
    fn mtp_only_draft(&mut self, items: &[(usize, u32)], ks: &[usize]) -> Result<Vec<Vec<u32>>> {
        let k = ks.iter().copied().max().unwrap_or(0);
        self.m.mtp_draft_ids(items, k)
    }
    fn mtp_draft(&mut self, items: &[(usize, u32)], ks: &[usize]) -> Result<Vec<Vec<u32>>> {
        let kmax = ks.iter().copied().max().unwrap_or(0);
        if self.m.has_dflash() {
            // a draft block takes 8 positions of the slot: none in the last 8 (plain decode there)
            let ok: Vec<usize> = (0..items.len()).filter(|&i| self.m.tokens[items[i].0].len() + 8 <= self.m.ctx).collect();
            let mut out = vec![vec![]; items.len()];
            if !ok.is_empty() {
                let sub: Vec<(usize, u32)> = ok.iter().map(|&i| items[i]).collect();
                for (p, (&i, mut d)) in ok.iter().zip(self.m.dflash_draft(&sub)?).enumerate() {
                    d.truncate(ks[ok[p]]);
                    out[i] = d;
                }
            }
            return Ok(out);
        }
        self.m.mtp_draft_ids(items, kmax)
    }
    fn snap_save(&mut self, s: usize) -> Result<Snap> {
        self.m.snap_save(s)
    }
    fn snap_restore(&mut self, s: usize, sn: &Snap) -> Result<()> {
        self.m.snap_restore(s, sn)
    }
    type Park = fe_q4::snap::Park;
    fn park(&mut self, s: usize, sn: &Snap) -> Result<Self::Park> {
        self.m.park(s, sn)
    }
    fn unpark(&mut self, s: usize, pk: &Self::Park) -> Result<()> {
        self.m.unpark(s, pk)
    }
    fn park_bytes(&self, pos: usize) -> usize {
        self.m.park_bytes(pos)
    }
    fn kv_pool(&self) -> Option<(usize, usize, usize)> {
        self.m.kv_pool()
    }
    fn kv_held(&self, s: usize) -> usize {
        self.m.kv_held(s)
    }
}

/// Start the engine: the checkpoint in `dir`, Q4_LANES slots (4), `ctx` positions a slot.
pub fn start(dir: PathBuf, ctx: usize) -> Result<Q4Engine> {
    let cfg = Cfg::from_env();
    let slots = std::env::var("Q4_LANES").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize).clamp(1, 8);
    let c2 = cfg.clone();
    Q4Engine::start("q4 (Qwen4-35B-A3B)", cfg, move || {
        let t = std::time::Instant::now();
        let m = Q4Fe::load(&dir, slots, ctx, &c2)?;
        tracing::info!("q4: loaded {} in {:.0} s ({:.1} GB of weights)", dir.display(), t.elapsed().as_secs_f64(), m.m.weight_bytes as f64 / 1e9);
        Ok(m)
    })
}
