//! Prompt-cache snapshots of a slot (used by fe-server's q4 scheduler, crates/fe-server/src/q4.rs).
//!
//! A snapshot is the slot's state at its current length WITHOUT the attention K / V and the indexer keys: those are
//! per position and only appended to (cells at or past the length are overwritten by later rows), so a restore on the
//! same slot only needs the state that rows overwrite in place: every GDN layer's conv state and recurrent state, the
//! PLE conv history, the MTP block's last trunk streams and its entry count (its K / V is per position too). Pooled indexer groups are rebuilt from the raw keys when a group
//! completes, so a group left open at the snapshot needs nothing. ~64 MB a snapshot, in device memory.
use anyhow::{Result, ensure};
use fe_cuda::{DevPtr, DeviceBuffer, HostBuffer};

/// Where snapshots and parked conversations are kept: card memory (GB10: it is host memory anyway), or pinned host
/// memory on discrete cards (Q4_SNAP_HOST, default on for them): the card keeps its memory for K / V, and a model
/// split over several cards copies every card's pieces to one place.
pub enum Store {
    Dev(DeviceBuffer<u8>),
    Host(HostBuffer<u8>),
}

impl Store {
    fn alloc(bytes: usize, host: bool) -> Result<Store> {
        Ok(if host { Store::Host(HostBuffer::alloc(bytes.max(1))?) } else { Store::Dev(DeviceBuffer::alloc(bytes.max(1))?) })
    }
    fn ptr(&self) -> DevPtr {
        match self {
            Store::Dev(b) => b.ptr(),
            Store::Host(b) => b.dev(),
        }
    }
    pub fn bytes(&self) -> usize {
        match self {
            Store::Dev(b) => b.bytes(),
            Store::Host(b) => b.len(),
        }
    }
}

use crate::engine::{Mixer, Model};

pub struct Snap {
    pub slot: usize,
    pub pos: usize,
    /// a hash of the slot's tokens 0..pos: a restore checks the slot still holds them
    pub toks_hash: u64,
    pub mtp_len: usize,
    buf: Store,
    /// Q4_TP rank 0: the worker ranks' snapshots of the same slot (rank 1 ..)
    pub(crate) ranks: Vec<Snap>,
}

impl Snap {
    pub fn bytes(&self) -> usize {
        self.buf.bytes() + self.ranks.iter().map(|r| r.bytes()).sum::<usize>()
    }
}

/// Every card's piece list [(card, address, bytes)] copied in order to / from one store at `base`, card by card.
fn copy_parts(m: &mut Model, parts: &[(usize, DevPtr, usize)], base: DevPtr, to_store: bool) -> Result<()> {
    let mut off = 0;
    for &(d, p, b) in parts {
        m.to_dev(d)?;
        let st = base.byte_add(off);
        if to_store { m.s.memcpy_any(st, p, b)? } else { m.s.memcpy_any(p, st, b)? }
        off += b;
    }
    m.s.sync()?;
    Ok(())
}

fn hash(t: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in t {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    h
}

impl Model {
    /// (card, device pointer, bytes) of every per-slot state piece, in a fixed order
    /// (card, device pointer, bytes) of a slot's state at length `pos`: GDN / PLE / MTP states and the raw indexer
    /// keys of the open key group (the ring cells of group pos / kpool; the complete groups are pooled cells)
    fn snap_parts(&self, slot: usize, pos: usize) -> Vec<(usize, DevPtr, usize)> {
        let c = &self.c;
        let (dd, kp) = (c.idx_dim, c.kpool);
        let mut v = vec![];
        for (li, l) in self.layers.iter().enumerate() {
            let d = self.ldev[li];
            if let Mixer::Attn(at) = &l.mix {
                let g = (pos / kp) % (self.rring / kp);
                v.push((d, at.raw.ptr().add::<f32>((slot * self.rring + g * kp) * dd), kp * dd * 4));
            }
            if let Mixer::Gdn(gd) = &l.mix {
                let (cn, sn) = ((c.conv_k - 1) * c.conv_dim(), c.gv * c.ghd * c.ghd);
                v.push((d, gd.conv_state.ptr().add::<f32>(slot * cn), cn * 4));
                v.push((d, gd.ssm.ptr().add::<f32>(slot * sn), sn * 4));
            }
            if let Some(p) = &l.ple {
                let hn = (c.ple_conv - 1) * c.ngram * c.hc_dim();
                v.push((d, p.hist.ptr().add::<f32>(slot * hn), hn * 4));
            }
        }
        if let Some(m) = &self.mtp {
            let hd = c.hc_dim();
            v.push((self.ldev[self.n_trunk], m.last.ptr().add::<f32>(slot * hd), hd * 4));
        }
        // the DFlash2 drafter's window ring (its cells are reused, so a snapshot keeps them: drafts only, but a restored
        // or moved conversation drafts exactly as before)
        // PLANTED FAULT (gate suite only, Q4_FAULT=dfl-ring): the ring is left out of snapshots
        let ring_fault = std::env::var("Q4_FAULT").is_ok_and(|v| v == "dfl-ring");
        if let Some(d) = self.dfl.as_ref().filter(|d| d.cps < self.ctx && !ring_fault) {
            let ld = self.last_dev();
            v.extend(d.cell_parts(slot, pos).into_iter().map(|(p, b)| (ld, p, b)));
        }
        v
    }

    /// Snapshots / parks in pinned host memory: Q4_SNAP_HOST, default on for discrete cards
    fn snap_host(&self) -> bool {
        // Q4_TP: always host memory (portable pinned: rank 0's thread frees the worker ranks' copies)
        if self.tp.is_some() {
            return true;
        }
        // CU_DEVICE_ATTRIBUTE_INTEGRATED = 18
        std::env::var("Q4_SNAP_HOST").map(|v| v != "0").unwrap_or_else(|_| self.cu.attribute(18).map_or(true, |i| i == 0))
    }

    pub fn has_snapshots(&self) -> bool {
        true
    }

    /// Q4_TP rank 0: the worker ranks' byte counts (snapshot: None, park of pos positions: Some(pos)).
    fn tp_bytes(&self, pos: Option<usize>) -> usize {
        if !self.tp_lead() {
            return 0;
        }
        let tp = self.tp.as_ref().unwrap();
        if tp.send(|| crate::tp::Cmd::Bytes(pos)).is_err() {
            return 0;
        }
        tp.collect().map_or(0, |o| o.iter().map(|x| x.bytes).sum())
    }

    /// Bytes of one snapshot (every rank's under Q4_TP).
    pub fn snap_bytes(&self) -> usize {
        self.snap_parts(0, 0).iter().map(|p| p.2).sum::<usize>() + self.tp_bytes(None)
    }

    /// The slot's state at its current length (no verify pending). Q4_TP: every rank saves its own; rank 0's Snap
    /// holds the others'.
    pub fn snap_save(&mut self, slot: usize) -> Result<Snap> {
        if self.tp_lead() {
            self.tp.as_ref().unwrap().send(|| crate::tp::Cmd::SnapSave(slot))?;
            let r = self.snap_save_local(slot);
            let o = self.tp.as_ref().unwrap().collect();
            let mut sn = r?;
            sn.ranks = o?.into_iter().map(|x| x.snap.ok_or_else(|| anyhow::anyhow!("Q4_TP: a rank returned no snapshot")))
                .collect::<Result<_>>()?;
            return Ok(sn);
        }
        self.snap_save_local(slot)
    }

    fn snap_save_local(&mut self, slot: usize) -> Result<Snap> {
        self.join_replay()?;
        ensure!(slot < self.slots, "snap_save: slot {slot}");
        ensure!(self.pending[slot].is_empty(), "snap_save: slot {slot} has an uncommitted verify");
        let pos = self.tokens[slot].len();
        let parts = self.snap_parts(slot, pos);
        let n: usize = parts.iter().map(|p| p.2).sum();
        let buf = Store::alloc(n, self.snap_host())?;
        copy_parts(self, &parts, buf.ptr(), true)?;
        Ok(Snap { slot, pos, toks_hash: hash(&self.tokens[slot]), mtp_len: self.mtp_len[slot], buf, ranks: vec![] })
    }

    /// Back to `sn` on the slot it was taken from, whose tokens 0..pos must be unchanged since.
    pub fn snap_restore(&mut self, slot: usize, sn: &Snap) -> Result<()> {
        if self.tp_lead() {
            let tp = self.tp.as_ref().unwrap();
            ensure!(sn.ranks.len() == tp.workers.len(), "snap_restore: a snapshot without every rank's state");
            tp.send_each(|i| crate::tp::Cmd::SnapRestore(slot, crate::tp::Ptr(&sn.ranks[i])))?;
            let r = self.snap_restore_local(slot, sn);
            let o = self.tp.as_ref().unwrap().collect();
            r?;
            return o.map(|_| ());
        }
        self.snap_restore_local(slot, sn)
    }

    fn snap_restore_local(&mut self, slot: usize, sn: &Snap) -> Result<()> {
        self.join_replay()?;
        ensure!(sn.slot == slot, "snap_restore: a snapshot of slot {} on slot {slot}", sn.slot);
        ensure!(self.tokens[slot].len() >= sn.pos && hash(&self.tokens[slot][..sn.pos]) == sn.toks_hash,
            "snap_restore: slot {slot} no longer holds the snapshot's {} tokens", sn.pos);
        let parts = self.snap_parts(slot, sn.pos);
        copy_parts(self, &parts, sn.buf.ptr(), false)?;
        self.tokens[slot].truncate(sn.pos);
        if let Some(kv) = self.kv.as_mut() {
            kv.shrink(slot, sn.pos);
        }
        self.pending[slot].clear();
        self.mtp_len[slot] = sn.mtp_len;
        Ok(())
    }
}

/// A conversation parked off its slot: a snapshot's state (with the open key group's raw indexer keys) plus the
/// per-position cells 0..pos of every attention layer (K / V, the pooled key groups up to the open one; the MTP
/// layer's too), restorable on ANY slot.
pub struct Park {
    pub pos: usize,
    /// positions whose cells are kept (pos; one less under the planted fault Q4_FAULT=park-cells)
    cells_pos: usize,
    pub toks: Vec<u32>,
    pub mtp_len: usize,
    state: Store,
    cells: Store,
    /// Q4_TP rank 0: the worker ranks' parks of the same conversation (rank 1 ..)
    pub(crate) ranks: Vec<Park>,
}

impl Park {
    pub fn bytes(&self) -> usize {
        self.state.bytes() + self.cells.bytes() + self.ranks.iter().map(|r| r.bytes()).sum::<usize>()
    }
}

impl Model {
    /// (card, device pointer, bytes) of the per-position cells 0..pos of a slot, in a fixed order
    fn cell_parts(&self, slot: usize, pos: usize) -> Vec<(usize, DevPtr, usize)> {
        let c = &self.c;
        let (kvd, dd, kp) = (c.n_kv * c.head_dim, c.idx_dim, c.kpool);
        let mut v = vec![];
        for (li, l) in self.layers.iter().enumerate() {
            let d = self.ldev[li];
            if let Mixer::Attn(at) = &l.mix {
                if let Some(kv) = &self.kv {
                    // paged: page by page (a conversation moved to another slot lands in that slot's pages)
                    for (o, n) in kv.runs(slot, pos) {
                        v.push((d, at.kc.ptr().add::<u16>(o * kvd), n * kvd * 2));
                        v.push((d, at.vc.ptr().add::<u16>(o * kvd), n * kvd * 2));
                    }
                } else {
                    v.push((d, at.kc.ptr().add::<u16>(slot * self.ctx * kvd), pos * kvd * 2));
                    v.push((d, at.vc.ptr().add::<u16>(slot * self.ctx * kvd), pos * kvd * 2));
                }
                v.push((d, at.pooled.ptr().add::<u16>(slot * (self.ctx / kp + 1) * dd), (pos / kp + 1).min(self.ctx / kp + 1) * dd * 2));
            }
        }
        // the DFlash2 drafter's context K / V (its last window): drafts only, but a moved conversation keeps its acceptance
        if let Some(d) = self.dfl.as_ref().filter(|d| d.cps == self.ctx) {
            let ld = self.last_dev();
            v.extend(d.cell_parts(slot, pos).into_iter().map(|(p, b)| (ld, p, b)));
        }
        v
    }

    /// Bytes a conversation of `pos` positions takes parked.
    pub fn park_bytes(&self, pos: usize) -> usize {
        self.snap_parts(0, 0).iter().map(|p| p.2).sum::<usize>() + self.cell_parts(0, pos).iter().map(|p| p.2).sum::<usize>()
            + self.tp_bytes(Some(pos))
    }

    /// Park the conversation of `slot` at its snapshot `sn` (the slot must still hold the snapshot's tokens). Q4_TP:
    /// every rank parks its own part; rank 0's Park holds the others'.
    pub fn park(&mut self, slot: usize, sn: &Snap) -> Result<Park> {
        if self.tp_lead() {
            let tp = self.tp.as_ref().unwrap();
            ensure!(sn.ranks.len() == tp.workers.len(), "park: a snapshot without every rank's state");
            tp.send_each(|i| crate::tp::Cmd::Park(slot, crate::tp::Ptr(&sn.ranks[i])))?;
            let r = self.park_local(slot, sn);
            let o = self.tp.as_ref().unwrap().collect();
            let mut pk = r?;
            pk.ranks = o?.into_iter().map(|x| x.park.ok_or_else(|| anyhow::anyhow!("Q4_TP: a rank returned no park")))
                .collect::<Result<_>>()?;
            return Ok(pk);
        }
        self.park_local(slot, sn)
    }

    fn park_local(&mut self, slot: usize, sn: &Snap) -> Result<Park> {
        self.join_replay()?;
        ensure!(sn.slot == slot, "park: a snapshot of slot {} on slot {slot}", sn.slot);
        ensure!(self.tokens[slot].len() >= sn.pos && hash(&self.tokens[slot][..sn.pos]) == sn.toks_hash,
            "park: slot {slot} no longer holds the snapshot's {} tokens", sn.pos);
        // PLANTED FAULT (gate suite only): the last position's cells are not parked
        let cells_pos = if std::env::var("Q4_FAULT").is_ok_and(|v| v == "park-cells") { sn.pos.saturating_sub(1) } else { sn.pos };
        let parts = self.cell_parts(slot, cells_pos);
        let n: usize = parts.iter().map(|p| p.2).sum();
        let host = self.snap_host();
        let cells = Store::alloc(n, host)?;
        let state = Store::alloc(sn.buf.bytes(), host)?;
        self.s.memcpy_any(state.ptr(), sn.buf.ptr(), sn.buf.bytes())?;
        copy_parts(self, &parts, cells.ptr(), true)?;
        Ok(Park { pos: sn.pos, cells_pos, toks: self.tokens[slot][..sn.pos].to_vec(), mtp_len: sn.mtp_len, state, cells,
            ranks: vec![] })
    }

    /// Put a parked conversation on `slot` (any slot; its own conversation is dropped).
    pub fn unpark(&mut self, slot: usize, pk: &Park) -> Result<()> {
        if self.tp_lead() {
            let tp = self.tp.as_ref().unwrap();
            ensure!(pk.ranks.len() == tp.workers.len(), "unpark: a park without every rank's part");
            tp.send_each(|i| crate::tp::Cmd::Unpark(slot, crate::tp::Ptr(&pk.ranks[i])))?;
            let r = self.unpark_local(slot, pk);
            let o = self.tp.as_ref().unwrap().collect();
            r?;
            return o.map(|_| ());
        }
        self.unpark_local(slot, pk)
    }

    fn unpark_local(&mut self, slot: usize, pk: &Park) -> Result<()> {
        self.join_replay()?;
        ensure!(slot < self.slots && pk.pos < self.ctx, "unpark: slot {slot}, {} positions", pk.pos);
        if let Some(kv) = self.kv.as_mut() {
            // the slot's own conversation is dropped: its pages go back, the parked one takes what it needs
            kv.shrink(slot, 0);
            if let Err(e) = kv.grow(slot, pk.cells_pos) {
                self.tokens[slot].clear();
                self.pending[slot].clear();
                return Err(e);
            }
        }
        let cp = self.cell_parts(slot, pk.cells_pos);
        copy_parts(self, &cp, pk.cells.ptr(), false)?;
        let sp = self.snap_parts(slot, pk.pos);
        copy_parts(self, &sp, pk.state.ptr(), false)?;
        self.tokens[slot] = pk.toks.clone();
        self.pending[slot].clear();
        self.mtp_len[slot] = pk.mtp_len;
        Ok(())
    }
}
