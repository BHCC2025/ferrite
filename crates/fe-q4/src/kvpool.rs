//! Paged K / V for the attention layers (Q4_KV_PAGED). Every attention layer's K and V caches are one pool of pages
//! of [`P`] cells; logical cell c of a slot lives at cell `table[slot][c >> PSH] * P + (c & (P - 1))` of the pool.
//! One table a slot, shared by every layer (page i names the same cells in each layer's pool), with a device copy
//! on each card ([slots][per_slot + 1] u32: the extra entry keeps a 32-cell window load past the last page inside
//! the slot's row). The kernels take (table row, PSH); a null table means the old layout (cells = slot * ctx + c).
//!
//! Q4_KV_PAGED=1 keeps slots x ctx cells and fixes each slot's pages at load: in order (identity: the same cells as
//! the old layout, so the same bits by construction), or with Q4_KV_SHUFFLE=<seed> a random permutation of all the
//! pages (the gate's kv-shuffle check: same tokens; the planted fault Q4_FAULT=kv-pt has the reading kernels ignore
//! the table and must go RED). Q4_KV_PAGES=<n> gives a shared pool of n pages handed out as a slot's positions grow
//! and returned when it is reset (the admission side lives in the server).
use anyhow::{Result, bail, ensure};
use fe_cuda::{DevPtr, DeviceBuffer};

pub const PSH: u32 = 10;
pub const P: usize = 1 << PSH;

/// How the K / V cells are laid out, decided before the layers are allocated.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub per_slot: usize,
    pub pages: usize,
    /// every slot holds all its pages from load (no allocation while serving)
    pub fixed: bool,
    pub shuffle: Option<u64>,
}

impl Plan {
    /// None: Q4_KV_PAGED off (the old layout).
    pub fn from_env(slots: usize, ctx: usize) -> Result<Option<Plan>> {
        // Q4_KV_PAGES=auto: as many pages as the cards hold after the load (crate::engine sizes it, Model::load_with);
        // the plan starts with every page
        let auto = std::env::var("Q4_KV_PAGES").is_ok_and(|v| v.trim() == "auto");
        let pages_env = std::env::var("Q4_KV_PAGES").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let on = std::env::var("Q4_KV_PAGED").is_ok_and(|v| v != "0") || pages_env.is_some() || auto;
        if !on {
            return Ok(None);
        }
        let per_slot = ctx.div_ceil(P);
        let full = slots * per_slot;
        let shuffle = std::env::var("Q4_KV_SHUFFLE").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let pages = pages_env.unwrap_or(full);
        ensure!(pages >= per_slot.min(2) && pages <= full, "Q4_KV_PAGES {pages}: between 2 and {full} (slots x ctx / {P})");
        Ok(Some(Plan { per_slot, pages, fixed: pages == full, shuffle }))
    }

    /// Cells of one layer's K (and of its V) pool.
    pub fn cells(&self) -> usize {
        self.pages * P
    }
}

pub struct KvPool {
    pub plan: Plan,
    /// each slot's pages, logical page order
    pub table: Vec<Vec<u32>>,
    free: Vec<u32>,
    /// one copy a card, [slots][per_slot + 1]
    pub dev: Vec<DeviceBuffer<u32>>,
    dirty: bool,
}

/// xorshift64*: a fixed permutation from a seed (no dependency, same on every host)
fn shuffle(v: &mut [u32], seed: u64) {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in (1..v.len()).rev() {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let j = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

impl KvPool {
    /// The pool's tables; `dev_alloc(d)` is called with card d bound and returns that card's table buffer.
    pub fn new(plan: Plan, slots: usize, cards: usize, mut dev_alloc: impl FnMut(usize, &[u32]) -> Result<DeviceBuffer<u32>>)
        -> Result<KvPool> {
        let mut order: Vec<u32> = (0..plan.pages as u32).collect();
        if let Some(seed) = plan.shuffle {
            shuffle(&mut order, seed);
        }
        let (table, free) = if plan.fixed {
            ((0..slots).map(|s| order[s * plan.per_slot..(s + 1) * plan.per_slot].to_vec()).collect(), vec![])
        } else {
            // handed out from the end: reverse so the first pages go first
            order.reverse();
            (vec![vec![]; slots], order)
        };
        let mut kv = KvPool { plan, table, free, dev: vec![], dirty: false };
        let flat = kv.flat();
        for d in 0..cards {
            kv.dev.push(dev_alloc(d, &flat)?);
        }
        Ok(kv)
    }

    fn flat(&self) -> Vec<u32> {
        let w = self.plan.per_slot + 1;
        let mut v = vec![0u32; self.table.len() * w];
        for (s, t) in self.table.iter().enumerate() {
            v[s * w..s * w + t.len()].copy_from_slice(t);
        }
        v
    }

    /// The slot's table row on card d, for the kernels.
    pub fn row(&self, d: usize, slot: usize) -> DevPtr {
        self.dev[d].ptr().add::<u32>(slot * (self.plan.per_slot + 1))
    }

    pub fn dirty(&self) -> bool {
        self.dirty
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// Pages to add for `slot` to hold `cells` positions.
    pub fn need(&self, slot: usize, cells: usize) -> usize {
        cells.div_ceil(P).saturating_sub(self.table[slot].len())
    }

    /// Give `slot` pages for `cells` positions (no-op in the fixed modes).
    pub fn grow(&mut self, slot: usize, cells: usize) -> Result<()> {
        let n = self.need(slot, cells);
        if n == 0 {
            return Ok(());
        }
        ensure!(!self.plan.fixed, "kv pool: slot {slot} lacks pages in a fixed layout");
        ensure!(cells.div_ceil(P) <= self.plan.per_slot, "kv pool: {cells} cells past the context");
        if n > self.free.len() {
            bail!("kv pool full: slot {slot} needs {n} more pages of {P} cells, {} free of {}", self.free.len(), self.plan.pages);
        }
        for _ in 0..n {
            let p = self.free.pop().unwrap();
            self.table[slot].push(p);
        }
        self.dirty = true;
        Ok(())
    }

    /// Return the slot's pages past `cells` positions (all of them for 0).
    pub fn shrink(&mut self, slot: usize, cells: usize) {
        if self.plan.fixed {
            return;
        }
        let keep = cells.div_ceil(P);
        while self.table[slot].len() > keep {
            let p = self.table[slot].pop().unwrap();
            self.free.push(p);
            self.dirty = true;
        }
    }

    /// Upload the tables to every card after a change (call with nothing in flight that reads them).
    pub fn sync(&mut self, mut upload: impl FnMut(usize, &DeviceBuffer<u32>, &[u32]) -> Result<()>) -> Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let flat = self.flat();
        for (d, b) in self.dev.iter().enumerate() {
            upload(d, b, &flat)?;
        }
        self.dirty = false;
        Ok(())
    }

    /// (pool cell offset, cells) runs covering logical cells 0 .. cells of `slot`, page by page. A page the slot does
    /// not hold reads as page 0: only sizes are right then (park_bytes); park / unpark hold or grow the pages first.
    pub fn runs(&self, slot: usize, cells: usize) -> Vec<(usize, usize)> {
        let mut v = vec![];
        let mut c = 0;
        while c < cells {
            let n = (cells - c).min(P);
            v.push((self.table[slot].get(c / P).map_or(0, |&p| p as usize * P), n));
            c += n;
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shuffle_is_a_permutation() {
        let mut v: Vec<u32> = (0..512).collect();
        shuffle(&mut v, 7);
        let mut s = v.clone();
        s.sort();
        assert_eq!(s, (0..512).collect::<Vec<u32>>());
        assert_ne!(v, s);
    }
}
