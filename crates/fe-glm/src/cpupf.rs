//! RAM experts of a prompt pass computed where they are stored (the CPU pool, fe-tq `pexec`), next to the experts
//! uploaded to the cards.
//!
//! - A (stationary pass, `GLM_PF_CPU_ROWS`): a prompt pass of at most R rows uploads nothing. The layer's card runs
//!   attention, router, shared expert and its resident experts; every RAM expert runs on the CPU.
//! - B (mixed pass, `GLM_PF_CPU_M`): in an upload pass of n rows, a RAM expert is uploaded only if it expects at least m*
//!   rows (n x its picks per token from the model index). The others stay in RAM and run on the CPU while the cards run theirs.
//!   The upload of a layer starts before its router has run, so the choice uses the expected count, not the actual one.
//!   Either way the bits are the same.
//!
//! The pure parts (which experts go where, the pairs of a sub-window, the result addresses) are here, with tests;
//! `pf.rs` does the copies and launches.
use anyhow::{bail, Result};
use fe_glmt::{GJob, GJOB_ROWS};
use fe_tq::pexec::PJob;

/// `card_of` value of an expert computed on the CPU.
pub const CPU: u8 = 255;

/// Defaults until the card session sets them: A off (0; the integration branch keeps the live server's prompt path
/// until the window measures it: GLM_PF_CPU_ROWS=512 is the provisional setting from the CPU prompt-path
/// measurements), decode steps below 32 rows once A is on, B off.
pub const CPU_ROWS: usize = 0;
pub const CPU_MIN: usize = 32;
pub const CPU_M: usize = 0;

pub fn env_or(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// One RAM expert of a layer: store index, expert number, router picks per token (model index heat).
#[derive(Clone, Copy, Debug)]
pub struct RamExp {
    pub si: usize,
    pub e: u32,
    pub heat: f64,
}

/// How a pass treats one MoE layer: the store indices uploaded to every card (in store order) and the expert table.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct LayerPlan {
    /// `up[c]`: store indices card c gets, rising.
    pub up: Vec<Vec<usize>>,
    /// `card_of[e]`: the card that runs expert e, or [`CPU`].
    pub card_of: Vec<u8>,
    /// RAM experts left on the CPU.
    pub cpu: usize,
    /// GLM_PF_HALVES: `split[c]`: card c's first `split[c]` uploaded experts (`up[c][..split[c]]`) are its first half (slot region A),
    /// the rest its second (region B). Empty: no halves.
    pub split: Vec<usize>,
}

impl LayerPlan {
    /// Consecutive store indices of card c merged into runs [a, b).
    pub fn runs(&self, c: usize) -> Vec<(usize, usize)> {
        runs(&self.up[c])
    }
}

pub fn runs(v: &[usize]) -> Vec<(usize, usize)> {
    let mut r: Vec<(usize, usize)> = Vec::new();
    for &s in v {
        match r.last_mut() {
            Some(l) if l.1 == s => l.1 = s + 1,
            _ => r.push((s, s + 1)),
        }
    }
    r
}

/// The plan of one layer for a pass of `n` rows. `home`: the layer's card (its resident experts); `ram`: the layer's RAM
/// experts in store order; `wts`: shares of the uploaded experts per card (GLM_PF_DEAL); `all_cpu`: A (nothing uploaded);
/// `m_star`: B threshold (0: every RAM expert is uploaded, today's pass).
pub fn plan_layer(n_exp: usize, home: u8, ram: &[RamExp], nc: usize, wts: &[f64], n: usize, m_star: usize, all_cpu: bool) -> LayerPlan {
    let mut card_of = vec![home; n_exp];
    let busy: Vec<&RamExp> = ram.iter().filter(|r| !all_cpu && (m_star == 0 || n as f64 * r.heat >= m_star as f64)).collect();
    for r in ram {
        card_of[r.e as usize] = CPU;
    }
    let mut up = vec![Vec::new(); nc];
    let total: f64 = wts.iter().sum();
    let (mut cum, mut a) = (0.0, 0usize);
    let m = busy.len();
    for c in 0..nc {
        cum += wts[c];
        let b = (if c == nc - 1 { m } else { (m as f64 * cum / total).round() as usize }).max(a).min(m);
        for r in &busy[a..b] {
            up[c].push(r.si);
            card_of[r.e as usize] = c as u8;
        }
        a = b;
    }
    LayerPlan { up, card_of, cpu: ram.len() - m, split: Vec::new() }
}

/// Moves experts of card c (from the end of its list) to the CPU until `fits(runs)` holds. `exp_of(si)` = expert number.
/// Returns how many moved.
/// GLM_PF_HALVES: card c's uploads cut into a first half (the longest prefix that `fits_half`) and a second half (the rest,
/// trimmed from its end to the CPU until it `fits_half`). Returns how many went to the CPU.
pub fn halve(p: &mut LayerPlan, c: usize, exp_of: &dyn Fn(usize) -> u32, fits_half: &dyn Fn(&[(usize, usize)]) -> bool) -> usize {
    let nc = p.up.len();
    if p.split.len() != nc {
        p.split = p.up.iter().map(|u| u.len()).collect();
    }
    let mut k = 0;
    while k < p.up[c].len() && fits_half(&runs(&p.up[c][..k + 1])) {
        k += 1;
    }
    p.split[c] = k;
    let mut moved = 0;
    while p.up[c].len() > k && !fits_half(&runs(&p.up[c][k..])) {
        let si = p.up[c].pop().unwrap();
        p.card_of[exp_of(si) as usize] = CPU;
        p.cpu += 1;
        moved += 1;
    }
    moved
}

pub fn trim(p: &mut LayerPlan, c: usize, exp_of: &dyn Fn(usize) -> u32, fits: &dyn Fn(&[(usize, usize)]) -> bool) -> usize {
    let mut k = 0;
    while !p.up[c].is_empty() && !fits(&runs(&p.up[c])) {
        let si = p.up[c].pop().unwrap();
        p.card_of[exp_of(si) as usize] = CPU;
        p.cpu += 1;
        k += 1;
    }
    k
}

/// Caps of one sub-window: pairs a card takes (`pcap`), pairs of the other cards on the layer's card (`rcap`), pairs on
/// the CPU (`ycap`).
#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub pcap: usize,
    pub rcap: usize,
    pub ycap: usize,
}

/// The rows r .. r2 of the window that fit the caps (at least one row, or an error).
pub fn take_rows(ids: &[i32], r: usize, rows: usize, card_of: &[u8], nc: usize, ci: usize, caps: Caps) -> Result<usize> {
    let ne = card_of.len();
    let mut cnt = vec![0usize; nc];
    let mut cpu = 0usize;
    let mut r2 = r;
    while r2 < rows {
        let mut add = vec![0usize; nc];
        let mut addc = 0usize;
        for k in 0..8 {
            let e = ids[r2 * 8 + k];
            if e < 0 || e as usize >= ne {
                bail!("router pick {e} out of range");
            }
            match card_of[e as usize] {
                CPU => addc += 1,
                c => add[c as usize] += 1,
            }
        }
        let peers: usize = (0..nc).filter(|&c| c != ci).map(|c| cnt[c] + add[c]).sum();
        if (0..nc).any(|c| cnt[c] + add[c] > caps.pcap) || (nc > 1 && peers > caps.rcap) || cpu + addc > caps.ycap {
            break;
        }
        for c in 0..nc {
            cnt[c] += add[c];
        }
        cpu += addc;
        r2 += 1;
    }
    if r2 == r {
        bail!("the pair buffers ({} pairs a card, {} on the CPU) do not take one row", caps.pcap, caps.ycap);
    }
    Ok(r2)
}

/// The pairs of rows r .. r2: per card its pair rows and grouped jobs, the CPU's jobs and rows (store indices,
/// window rows), and every pick's result address.
#[derive(Debug, Default)]
pub struct Sub {
    pub arow: Vec<Vec<u32>>,
    pub jobs: Vec<Vec<GJob>>,
    pub npairs: Vec<usize>,
    /// With `h1` given to [`build`]: card c's first `h1_jobs[c]` jobs and first `h1_pairs[c]` pairs belong to first-half experts.
    pub h1_jobs: Vec<usize>,
    pub h1_pairs: Vec<usize>,
    /// Where the other cards' results land in the layer card's receive buffer (pairs).
    pub recv_off: Vec<usize>,
    pub recv_pairs: usize,
    pub cpu_jobs: Vec<PJob>,
    pub cpu_rows: Vec<u32>,
    /// `src[(row - r) * 8 + k]`: device address of the pick's result row.
    pub src: Vec<u64>,
}

/// Addresses of the result buffers: the layer card's own results, its receive buffer, the CPU's results (mapped host
/// memory), and the bytes of one result row.
#[derive(Clone, Copy, Debug)]
pub struct Bases {
    pub y_home: u64,
    pub y_recv: u64,
    pub y_cpu: u64,
    pub row_bytes: u64,
}

/// Builds the sub-window r .. r2. `store_ix[e]`: store index of RAM expert e (used for the CPU jobs). `h1[e]`: expert e is in its
/// card's first half (GLM_PF_HALVES): a card's first-half experts take its first jobs and pairs.
pub fn build(ids: &[i32], r: usize, r2: usize, card_of: &[u8], store_ix: &[i32], nc: usize, ci: usize, b: Bases) -> Result<Sub> {
    build_h(ids, r, r2, card_of, store_ix, nc, ci, b, None)
}

pub fn build_h(ids: &[i32], r: usize, r2: usize, card_of: &[u8], store_ix: &[i32], nc: usize, ci: usize, b: Bases, h1: Option<&[bool]>) -> Result<Sub> {
    let ne = card_of.len();
    let mut byexp: Vec<Vec<u32>> = vec![Vec::new(); ne];
    for row in r..r2 {
        for k in 0..8 {
            byexp[ids[row * 8 + k] as usize].push(row as u32);
        }
    }
    let mut base = vec![0u32; ne];
    let mut s = Sub { arow: vec![Vec::new(); nc], jobs: vec![Vec::new(); nc], npairs: vec![0; nc], recv_off: vec![0; nc],
        h1_jobs: vec![0; nc], h1_pairs: vec![0; nc], ..Default::default() };
    let mut roff = 0usize;
    for c in 0..nc {
        let (arow, jobs) = (&mut s.arow[c], &mut s.jobs[c]);
        // first-half experts first (all of them when there are no halves), then the others
        let order: Vec<usize> = match h1 {
            Some(h) => (0..ne).filter(|&e| h[e]).chain((0..ne).filter(|&e| !h[e])).collect(),
            None => (0..ne).collect(),
        };
        let mut first = true;
        for &e in order.iter() {
            if first && h1.is_some_and(|h| !h[e]) {
                first = false;
                s.h1_jobs[c] = jobs.len();
                s.h1_pairs[c] = arow.len();
            }
            if card_of[e] as usize != c || byexp[e].is_empty() {
                continue;
            }
            let b0 = arow.len();
            base[e] = b0 as u32;
            arow.extend_from_slice(&byexp[e]);
            let len = byexp[e].len();
            let mut o = 0;
            while o < len {
                let m = (len - o).min(GJOB_ROWS);
                jobs.push(GJob { e: e as u32, p0: (b0 + o) as u32, cnt: m as u32, pad: 0 });
                o += m;
            }
        }
        s.npairs[c] = arow.len();
        if h1.is_none() || first {
            s.h1_jobs[c] = jobs.len();
            s.h1_pairs[c] = arow.len();
        }
        if c != ci {
            s.recv_off[c] = roff;
            roff += arow.len();
        }
    }
    s.recv_pairs = roff;
    // CPU: one job an expert, experts ascending, its rows ascending; pairs numbered in that order
    for e in 0..ne {
        if card_of[e] != CPU || byexp[e].is_empty() {
            continue;
        }
        let si = store_ix[e];
        if si < 0 {
            bail!("expert {e} is on the CPU list but not in the RAM store");
        }
        let p0 = s.cpu_rows.len() as u32;
        base[e] = p0;
        s.cpu_rows.extend_from_slice(&byexp[e]);
        s.cpu_jobs.push(PJob { expert: si as u32, r0: p0, n: byexp[e].len() as u32, p0 });
    }
    let mut cur = vec![0u32; ne];
    s.src = vec![0u64; (r2 - r) * 8];
    for row in r..r2 {
        for k in 0..8 {
            let e = ids[row * 8 + k] as usize;
            let p = (base[e] + cur[e]) as u64;
            cur[e] += 1;
            s.src[(row - r) * 8 + k] = match card_of[e] {
                CPU => b.y_cpu + p * b.row_bytes,
                c if c as usize == ci => b.y_home + p * b.row_bytes,
                c => b.y_recv + (s.recv_off[c as usize] as u64 + p) * b.row_bytes,
            };
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn layer(rng: &mut Rng, ne: usize, nram: usize) -> (Vec<RamExp>, Vec<i32>) {
        // RAM experts: a random subset, store indices consecutive from 1000 in expert order
        let mut is_ram = vec![false; ne];
        let mut k = 0;
        while k < nram {
            let e = (rng.next() % ne as u64) as usize;
            if !is_ram[e] {
                is_ram[e] = true;
                k += 1;
            }
        }
        let mut ram = Vec::new();
        let mut store_ix = vec![-1i32; ne];
        for e in 0..ne {
            if is_ram[e] {
                store_ix[e] = 1000 + ram.len() as i32;
                ram.push(RamExp { si: 1000 + ram.len(), e: e as u32, heat: (rng.next() % 1000) as f64 / 1000.0 * 0.06 });
            }
        }
        (ram, store_ix)
    }

    fn ids(rng: &mut Rng, rows: usize, ne: usize) -> Vec<i32> {
        let mut v = Vec::with_capacity(rows * 8);
        for _ in 0..rows {
            let mut s: Vec<i32> = Vec::new();
            while s.len() < 8 {
                let e = (rng.next() % ne as u64) as i32;
                if !s.contains(&e) {
                    s.push(e);
                }
            }
            s.sort();
            v.extend(s);
        }
        v
    }

    #[test]
    fn plan_modes() {
        let mut rng = Rng(77);
        let (ram, _) = layer(&mut rng, 256, 200);
        let w = [1.0, 2.0, 2.0, 1.0];
        // today's pass: every RAM expert uploaded, contiguous ranges, shares 1:2:2:1
        let p = plan_layer(256, 2, &ram, 4, &w, 4096, 0, false);
        assert_eq!(p.cpu, 0);
        assert_eq!(p.up.iter().map(|u| u.len()).sum::<usize>(), 200);
        for c in 0..4 {
            assert!(p.runs(c).len() <= 1, "one run a card when nothing is skipped");
        }
        assert_eq!(p.up.iter().map(|u| u.len()).collect::<Vec<_>>(), vec![33, 67, 67, 33]);
        // A: nothing uploaded, every RAM expert on the CPU, resident experts on the home card
        let a = plan_layer(256, 2, &ram, 4, &w, 300, 0, true);
        assert_eq!(a.cpu, 200);
        assert!(a.up.iter().all(|u| u.is_empty()));
        for r in &ram {
            assert_eq!(a.card_of[r.e as usize], CPU);
        }
        assert_eq!(a.card_of.iter().filter(|&&c| c == 2).count(), 56);
        // B: exactly the experts with n * heat >= m* are uploaded
        let b = plan_layer(256, 2, &ram, 4, &w, 1000, 30, false);
        for r in &ram {
            let busy = 1000.0 * r.heat >= 30.0;
            assert_eq!(b.card_of[r.e as usize] != CPU, busy, "expert {}", r.e);
        }
        assert_eq!(b.cpu, ram.iter().filter(|r| 1000.0 * r.heat < 30.0).count());
        // a larger pass uploads a superset
        let b2 = plan_layer(256, 2, &ram, 4, &w, 4000, 30, false);
        for r in &ram {
            if b.card_of[r.e as usize] != CPU {
                assert_ne!(b2.card_of[r.e as usize], CPU);
            }
        }
        // trim: a byte budget per card moves the tail to the CPU
        let mut t = b2.clone();
        let exp_of = |si: usize| ram.iter().find(|r| r.si == si).unwrap().e;
        let moved = trim(&mut t, 1, &exp_of, &|rs: &[(usize, usize)]| rs.iter().map(|r| r.1 - r.0).sum::<usize>() <= 10);
        assert!(t.up[1].len() <= 10);
        assert_eq!(t.cpu, b2.cpu + moved);
        assert_eq!(t.card_of.iter().filter(|&&c| c == 1).count(), t.up[1].len());
    }

    #[test]
    fn subwindows() {
        let mut rng = Rng(5);
        for case in 0..40 {
            let (ram, store_ix) = layer(&mut rng, 256, 150 + case);
            let w = [1.0, 2.0, 2.0, 1.0];
            let ci = (case % 4) as u8;
            let p = match case % 3 {
                0 => plan_layer(256, ci, &ram, 4, &w, 2048, 0, false),
                1 => plan_layer(256, ci, &ram, 4, &w, 2048, 0, true),
                _ => plan_layer(256, ci, &ram, 4, &w, 2048, 40, false),
            };
            let rows = 300 + 37 * case;
            let ids = ids(&mut rng, rows, 256);
            let caps = Caps { pcap: 700, rcap: 1400, ycap: 900 };
            let bb = Bases { y_home: 1 << 40, y_recv: 2 << 40, y_cpu: 3 << 40, row_bytes: 6144 * 4 };
            let mut r = 0;
            let mut seen_cpu = 0usize;
            while r < rows {
                let r2 = take_rows(&ids, r, rows, &p.card_of, 4, ci as usize, caps).unwrap();
                let s = build(&ids, r, r2, &p.card_of, &store_ix, 4, ci as usize, bb).unwrap();
                // caps
                assert!(s.npairs.iter().all(|&n| n <= caps.pcap));
                assert!(s.recv_pairs <= caps.rcap);
                assert!(s.cpu_rows.len() <= caps.ycap);
                // the next row would not have fit (unless the window ended)
                if r2 < rows {
                    assert_eq!(take_rows(&ids, r, r2 + 1, &p.card_of, 4, ci as usize, caps).unwrap(), r2);
                }
                // every pick has exactly one result row, in the buffer of whoever runs its expert
                let mut used = std::collections::HashSet::new();
                for row in r..r2 {
                    for k in 0..8 {
                        let e = ids[row * 8 + k] as usize;
                        let a = s.src[(row - r) * 8 + k];
                        assert!(used.insert(a), "two picks share a result row");
                        let (lo, pairs) = match p.card_of[e] {
                            CPU => (bb.y_cpu, s.cpu_rows.len()),
                            c if c == ci => (bb.y_home, s.npairs[ci as usize]),
                            _ => (bb.y_recv, s.recv_pairs),
                        };
                        assert!(a >= lo && a < lo + pairs as u64 * bb.row_bytes);
                        let pi = ((a - lo) / bb.row_bytes) as usize;
                        if p.card_of[e] == CPU {
                            // the CPU pair is this row of this expert's job
                            let j = s.cpu_jobs.iter().find(|j| pi >= j.p0 as usize && pi < (j.p0 + j.n) as usize).unwrap();
                            assert_eq!(j.expert as i32, store_ix[e]);
                            assert_eq!(s.cpu_rows[pi], row as u32);
                        }
                    }
                }
                // CPU jobs: experts ascending, rows ascending inside a job, contiguous pair numbers
                let mut last = -1i64;
                let mut p0 = 0u32;
                for j in &s.cpu_jobs {
                    assert!(j.expert as i64 > last);
                    last = j.expert as i64;
                    assert_eq!(j.p0, p0);
                    assert_eq!(j.r0, j.p0);
                    p0 += j.n;
                    let rr = &s.cpu_rows[j.r0 as usize..(j.r0 + j.n) as usize];
                    assert!(rr.windows(2).all(|w| w[0] < w[1]));
                }
                // card jobs cover their pair rows in GJOB_ROWS pieces
                for c in 0..4 {
                    assert_eq!(s.jobs[c].iter().map(|j| j.cnt as usize).sum::<usize>(), s.npairs[c]);
                    assert!(s.jobs[c].iter().all(|j| j.cnt as usize <= GJOB_ROWS && p.card_of[j.e as usize] as usize == c));
                }
                seen_cpu += s.cpu_rows.len();
                r = r2;
            }
            let want_cpu = ids.iter().filter(|&&e| p.card_of[e as usize] == CPU).count();
            assert_eq!(seen_cpu, want_cpu);
        }
    }

    #[test]
    fn halves_order() {
        let mut rng = Rng(23);
        let (ram, store_ix) = layer(&mut rng, 256, 200);
        let mut p = plan_layer(256, 1, &ram, 4, &[1.0, 2.0, 2.0, 1.0], 4096, 0, false);
        let exp_of = |si: usize| ram.iter().find(|r| r.si == si).unwrap().e;
        let cpu0 = p.cpu;
        let mut moved_all = 0;
        for c in 0..4 {
            // a half takes at most 30 experts
            let orig = p.up[c].len();
            let moved = halve(&mut p, c, &exp_of, &|rs: &[(usize, usize)]| rs.iter().map(|r| r.1 - r.0).sum::<usize>() <= 30);
            assert_eq!(p.up[c].len(), orig.min(60));
            assert_eq!(moved, orig - p.up[c].len());
            assert_eq!(p.split[c], p.up[c].len().min(30));
            moved_all += moved;
        }
        assert_eq!(p.cpu, cpu0 + moved_all);
        let mut h1 = vec![false; 256];
        for c in 0..4 {
            for &si in &p.up[c][..p.split[c]] {
                h1[exp_of(si) as usize] = true;
            }
        }
        let rows = 700;
        let ids = ids(&mut rng, rows, 256);
        let bb = Bases { y_home: 1 << 40, y_recv: 2 << 40, y_cpu: 3 << 40, row_bytes: 4 };
        let r2 = take_rows(&ids, 0, rows, &p.card_of, 4, 1, Caps { pcap: 1 << 20, rcap: 1 << 21, ycap: 1 << 20 }).unwrap();
        let a = build(&ids, 0, r2, &p.card_of, &store_ix, 4, 1, bb).unwrap();
        let b = build_h(&ids, 0, r2, &p.card_of, &store_ix, 4, 1, bb, Some(&h1)).unwrap();
        for c in 0..4 {
            assert_eq!(a.npairs[c], b.npairs[c]);
            // first-half jobs come first and cover exactly the first h1_pairs pairs
            for (j, job) in b.jobs[c].iter().enumerate() {
                assert_eq!(j < b.h1_jobs[c], h1[job.e as usize] && p.card_of[job.e as usize] as usize == c);
                if j < b.h1_jobs[c] {
                    assert!((job.p0 + job.cnt) as usize <= b.h1_pairs[c]);
                } else {
                    assert!(job.p0 as usize >= b.h1_pairs[c]);
                }
            }
        }
        // the same pick -> result row mapping as a set of rows per expert (each pick still has its own row)
        let mut sa: Vec<u64> = a.src.clone();
        let mut sb: Vec<u64> = b.src.clone();
        sa.sort();
        sb.sort();
        assert_eq!(sa, sb);
    }

    #[test]
    fn same_as_todays_split_without_cpu() {
        // with nothing on the CPU, take_rows / build give today's sub-windows (the loop pf.rs had)
        let mut rng = Rng(11);
        let (ram, store_ix) = layer(&mut rng, 256, 200);
        let p = plan_layer(256, 1, &ram, 4, &[1.0, 2.0, 2.0, 1.0], 4096, 0, false);
        let rows = 2048;
        let ids = ids(&mut rng, rows, 256);
        let (pcap, rcap) = (1000usize, 2000usize);
        let old = |r: usize| -> usize {
            let mut cnt = vec![0usize; 4];
            let mut r2 = r;
            while r2 < rows {
                let mut add = vec![0usize; 4];
                for k in 0..8 {
                    add[p.card_of[ids[r2 * 8 + k] as usize] as usize] += 1;
                }
                let peers: usize = (0..4).filter(|&c| c != 1).map(|c| cnt[c] + add[c]).sum();
                if (0..4).any(|c| cnt[c] + add[c] > pcap) || peers > rcap {
                    break;
                }
                for c in 0..4 {
                    cnt[c] += add[c];
                }
                r2 += 1;
            }
            r2
        };
        let mut r = 0;
        while r < rows {
            let r2 = take_rows(&ids, r, rows, &p.card_of, 4, 1, Caps { pcap, rcap, ycap: 0 }).unwrap();
            assert_eq!(r2, old(r));
            let s = build(&ids, r, r2, &p.card_of, &store_ix, 4, 1, Bases { y_home: 0, y_recv: 1 << 40, y_cpu: 2 << 40, row_bytes: 4 }).unwrap();
            assert!(s.cpu_jobs.is_empty());
            r = r2;
        }
    }
}
