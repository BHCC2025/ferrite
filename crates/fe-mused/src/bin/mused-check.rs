//! fe-mused against the CPU oracle (mused_sim.py): the oracle's target features and its speculative rounds along
//! the target's greedy sequence, replayed on the GPU (teacher forcing: each round absorbs the rows the oracle
//! accepted). Per round: the 15 draft ids vs the oracle's, KL(oracle || GPU) of every draft row's logits, the top-16
//! overlap, and the GPU's own acceptance against the target's greedy tokens. Then 4 slots at once through CUDA graphs
//! (one per request count), which must give the single-slot bits.
//!   mused-check DRAFTER_DIR TARGET_DIR ORACLE_DIR prompt[,prompt..] [--bench]
use anyhow::{ensure, Result};
use fe_cuda::{DeviceBuffer, Stream};
use fe_fp4::Checkpoint;
use fe_mused::{Drafter, OwnedHead, Req, DRAFT, FEAT, VOCAB, WINDOW};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

struct Prompt {
    name: String,
    seq: Vec<u32>,
    p: Vec<u32>,
    anchor: Vec<u32>,
    acc: Vec<u32>,
    draft: Vec<u32>,
    top_ids: Vec<u32>,
    logits: Vec<f32>,
    feats: DeviceBuffer<u16>,
}

fn i32s(ck: &Checkpoint, n: &str) -> Result<Vec<u32>> {
    Ok(ck.read(n)?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32).collect())
}

fn load_prompt(dir: &Path, name: &str) -> Result<Prompt> {
    let d = dir.join(name);
    let ck = Checkpoint::open(&d)?;
    let fb = std::fs::read(d.join("feats.bf16"))?;
    let feats: Vec<u16> = fb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let lb = std::fs::read(d.join("logits.f32"))?;
    let logits: Vec<f32> = lb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let p = Prompt { name: name.into(), seq: i32s(&ck, "seq")?, p: i32s(&ck, "P")?, anchor: i32s(&ck, "anchor")?,
        acc: i32s(&ck, "accepted")?, draft: i32s(&ck, "draft")?, top_ids: i32s(&ck, "top_ids")?, logits,
        feats: DeviceBuffer::from_slice(&feats)? };
    ensure!(p.logits.len() == p.p.len() * DRAFT * VOCAB && p.draft.len() == p.p.len() * DRAFT, "{name}: oracle sizes");
    Ok(p)
}

#[derive(Default)]
struct Stat {
    rows: usize,
    same: usize,
    rounds: usize,
    rounds_same: usize,
    kl_sum: f64,
    kl_max: f64,
    top_overlap: usize,
    gpu_acc: usize,
    orc_acc: usize,
}

impl Stat {
    fn line(&self, tag: &str) -> String {
        format!("{tag:28} rounds {:4}  draft ids = oracle {:.4} ({} of {}), rounds all-15 equal {:.3}  KL mean {:.2e} max {:.2e}  \
            top16 overlap {:.4}  accepted/round GPU {:.3} oracle {:.3}",
            self.rounds, self.same as f64 / self.rows.max(1) as f64, self.same, self.rows,
            self.rounds_same as f64 / self.rounds.max(1) as f64, self.kl_sum / self.rows.max(1) as f64, self.kl_max,
            self.top_overlap as f64 / (self.rows * 16).max(1) as f64, self.gpu_acc as f64 / self.rounds.max(1) as f64,
            self.orc_acc as f64 / self.rounds.max(1) as f64)
    }
}

fn kl(o: &[f32], g: &[f32]) -> f64 {
    let mo = o.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mg = g.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let zo: f64 = o.iter().map(|&x| (x as f64 - mo).exp()).sum();
    let zg: f64 = g.iter().map(|&x| (x as f64 - mg).exp()).sum();
    let (lzo, lzg) = (zo.ln() + mo, zg.ln() + mg);
    o.iter().zip(g).map(|(&a, &b)| {
        let lp = a as f64 - lzo;
        lp.exp() * (lp - (b as f64 - lzg))
    }).sum::<f64>().max(0.0)
}

/// The request of prompt round r for `slot` (teacher forcing).
fn req(p: &Prompt, r: usize, slot: u32) -> Req {
    if r == 0 {
        Req { slot, row0: 0, n_acc: 0, pos0: p.p[0], anchor: p.anchor[0] }
    } else {
        let pp = p.p[r - 1];
        Req { slot, row0: pp, n_acc: p.acc[r - 1] + 1, pos0: pp, anchor: p.anchor[r] }
    }
}

fn score(st: &mut Stat, p: &Prompt, r: usize, d: &[u32; DRAFT], lg: &[f32], top: &[u32]) {
    let od = &p.draft[r * DRAFT..(r + 1) * DRAFT];
    let mut all = true;
    for e in 0..DRAFT {
        st.rows += 1;
        if d[e] == od[e] { st.same += 1 } else { all = false }
        let k = kl(&p.logits[(r * DRAFT + e) * VOCAB..(r * DRAFT + e + 1) * VOCAB], &lg[e * VOCAB..(e + 1) * VOCAB]);
        st.kl_sum += k;
        st.kl_max = st.kl_max.max(k);
        let ot = &p.top_ids[(r * DRAFT + e) * 16..(r * DRAFT + e + 1) * 16];
        st.top_overlap += top[e * 16..(e + 1) * 16].iter().filter(|t| ot.contains(t)).count();
    }
    st.rounds += 1;
    if all { st.rounds_same += 1 }
    let pp = p.p[r] as usize;
    let mut k = 0;
    while k < DRAFT && d[k] == p.seq[pp + 1 + k] {
        k += 1;
    }
    st.gpu_acc += k;
    st.orc_acc += p.acc[r] as usize;
    if std::env::var_os("MUSED_VERBOSE").is_some() {
        let row: Vec<String> = (0..DRAFT).map(|e| {
            let kk = kl(&p.logits[(r * DRAFT + e) * VOCAB..(r * DRAFT + e + 1) * VOCAB], &lg[e * VOCAB..(e + 1) * VOCAB]);
            format!("{}{:.0e}", if d[e] == od[e] { "" } else { "*" }, kk)
        }).collect();
        println!("  {} r{r:2} P {} acc {}: {}", p.name, p.p[r], p.acc[r], row.join(" "));
    }
}

/// Drafts, logits of block rows 1..15 and top-16 ids of request i of the last step.
fn fetch(dr: &Drafter, s: &Stream, n: usize, i: usize) -> Result<([u32; DRAFT], Vec<f32>, Vec<u32>)> {
    let d = dr.read_drafts(s, n)?[i];
    let mut lg = vec![0f32; DRAFT * VOCAB];
    fe_cuda::memcpy_dtoh(&mut lg, dr.logits().add::<f32>((i * 16 + 1) * VOCAB))?;
    let mut t = vec![0u32; DRAFT * 16];
    fe_cuda::memcpy_dtoh(&mut t, dr.top16().1.add::<u32>((i * 16 + 1) * 16))?;
    Ok((d, lg, t))
}

fn prompt_absorb(dr: &Drafter, s: &Stream, p: &Prompt, slot: usize) -> Result<()> {
    let p0 = p.p[0] as usize;
    let lo = p0.saturating_sub(WINDOW - 1);
    dr.absorb(s, slot, p.feats.ptr().add::<u16>(lo * FEAT), FEAT, p0 - lo, lo)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() >= 4 && a[3] == "--probe" {
        let _ctx = fe_cuda::Context::new(0)?;
        let head = OwnedHead::load(Path::new(&a[2]))?;
        let dr = Drafter::load(Path::new(&a[1]), head.head, 4)?;
        let s = Stream::new()?;
        {
            let bytes = 512usize << 20;
            let (a0, a1) = (DeviceBuffer::<u8>::zeroed(bytes)?, DeviceBuffer::<u8>::zeroed(bytes)?);
            s.memcpy_dtod(a1.ptr(), a0.ptr(), bytes)?;
            s.sync()?;
            let t0 = Instant::now();
            for _ in 0..10 {
                s.memcpy_dtod(a1.ptr(), a0.ptr(), bytes)?;
            }
            s.sync()?;
            let dt = t0.elapsed().as_secs_f64() / 10.0;
            println!("dtod copy 512 MiB: {:.0} us, read + write {:.0} GB/s", dt * 1e6, 2.0 * bytes as f64 / dt / 1e9);
        }
        for rows in [1usize, 16, 32, 64] {
            for (name, mb, ours, q4f) in dr.probe_gemv(&s, rows, 20)? {
                println!("rows {rows:2} {name:8} {mb:7.1} MB: mused_gemv4 {ours:8.1} us ({:5.0} GB/s), q4f_gemv_f4 {q4f:8.1} us ({:5.0} GB/s)",
                    mb * 1e-3 / (ours * 1e-6), mb * 1e-3 / (q4f * 1e-6));
            }
        }
        return Ok(());
    }
    ensure!(a.len() >= 5, "usage: mused-check DRAFTER_DIR TARGET_DIR ORACLE_DIR prompt[,prompt..] [--bench]");
    let _ctx = fe_cuda::Context::new(0)?;
    let t0 = Instant::now();
    let head = OwnedHead::load(Path::new(&a[2]))?;
    let dr = Drafter::load(Path::new(&a[1]), head.head, 4)?;
    eprintln!("drafter loaded in {:.1} s: weights {:.0} MB, all {:.0} MB (+ the target's embed / lm_head)",
        t0.elapsed().as_secs_f64(), dr.weight_bytes() as f64 / 1e6, dr.vram_bytes() as f64 / 1e6);
    let s = Stream::new()?;
    let prompts: Vec<Prompt> = a[4].split(',').map(|n| load_prompt(Path::new(&a[3]), n)).collect::<Result<_>>()?;
    let mut single: HashMap<(usize, usize), [u32; DRAFT]> = HashMap::new();
    let mut tot = Stat::default();
    // 1. one slot, eager
    for (pi, p) in prompts.iter().enumerate() {
        let mut st = Stat::default();
        prompt_absorb(&dr, &s, p, 0)?;
        let t = Instant::now();
        for r in 0..p.p.len() {
            let q = req(p, r, 0);
            ensure!(q.pos0 + q.n_acc == p.p[r], "round {r}: positions");
            dr.plan(&s, &[q])?;
            let dump = std::env::var_os("MUSED_DUMP");
            if dump.is_some() && r < 3 {
                *dr.debug.borrow_mut() = Some(vec![]);
            }
            dr.step(&s, p.feats.ptr(), FEAT)?;
            if let (Some(dir), Some(v)) = (dump.as_ref(), dr.debug.borrow_mut().take()) {
                use std::io::Write;
                let mut o = std::fs::File::create(Path::new(dir).join(format!("{}.r{r}.dbg.f32", p.name)))?;
                for a in &v {
                    o.write_all(unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) })?;
                }
            }
            let (d, lg, top) = fetch(&dr, &s, 1, 0)?;
            if let Some(dir) = std::env::var_os("MUSED_DUMP") {
                use std::io::Write;
                let f = Path::new(&dir).join(format!("{}.gpu_logits.f32", p.name));
                let mut o = std::fs::OpenOptions::new().create(true).append(true).open(f)?;
                o.write_all(unsafe { std::slice::from_raw_parts(lg.as_ptr() as *const u8, lg.len() * 4) })?;
            }
            score(&mut st, p, r, &d, &lg, &top);
            single.insert((pi, r), d);
        }
        println!("{}  ({:.1} ms a round incl. checks)", st.line(&format!("{} 1 slot eager", p.name)),
            t.elapsed().as_secs_f64() * 1e3 / p.p.len() as f64);
        for (x, y) in [(&mut tot.rows, st.rows), (&mut tot.same, st.same), (&mut tot.rounds, st.rounds),
            (&mut tot.rounds_same, st.rounds_same), (&mut tot.top_overlap, st.top_overlap), (&mut tot.gpu_acc, st.gpu_acc),
            (&mut tot.orc_acc, st.orc_acc)] {
            *x += y;
        }
        tot.kl_sum += st.kl_sum;
        tot.kl_max = tot.kl_max.max(st.kl_max);
    }
    println!("{}", tot.line("all prompts 1 slot"));

    // 2. four slots in lockstep (prompts round-robin, each slot a stream), graph per request count
    let streams: Vec<usize> = (0..4).map(|j| j % prompts.len()).collect();
    for (j, &pi) in streams.iter().enumerate() {
        prompt_absorb(&dr, &s, &prompts[pi], j)?;
    }
    let feats = feat_all(&prompts)?;
    let mut graphs: HashMap<usize, fe_cuda::Graph> = HashMap::new();
    let mut st = Stat::default();
    let mut diff = 0usize;
    // slot j starts j rounds late, so the request count changes over the run
    let len = |j: usize| prompts[streams[j]].p.len() + j;
    let tmax = (0..4).map(len).max().unwrap();
    let mut steps = 0;
    for t in 0..tmax {
        let act: Vec<(usize, usize)> = (0..4).filter(|&j| t >= j && t < len(j)).map(|j| (j, t - j)).collect();
        if act.is_empty() {
            continue;
        }
        // the slots' feature rows live in one combined buffer (each prompt at its offset)
        let reqs2: Vec<Req> = act.iter().map(|&(j, r)| {
            let mut q = req(&prompts[streams[j]], r, j as u32);
            q.row0 += feats.1[streams[j]] as u32;
            q
        }).collect();
        let n = reqs2.len();
        dr.plan(&s, &reqs2)?;
        if !graphs.contains_key(&n) {
            s.begin_capture()?;
            dr.step(&s, feats.0.ptr(), FEAT)?;
            graphs.insert(n, s.end_capture()?);
        }
        graphs[&n].launch(&s)?;
        steps += 1;
        for (i, &(j, r)) in act.iter().enumerate() {
            let (d, lg, top) = fetch(&dr, &s, n, i)?;
            score(&mut st, &prompts[streams[j]], r, &d, &lg, &top);
            if single[&(streams[j], r)] != d {
                diff += 1;
            }
        }
    }
    println!("{}  ({steps} graph steps, {} graphs; drafts differing from the 1-slot run: {diff})", st.line("4 slots, graphs"),
        graphs.len());

    if a.iter().any(|x| x == "--bench") {
        let p = &prompts[0];
        for n in 1..=4usize {
            let reqs: Vec<Req> = (0..n).map(|j| { let mut q = req(p, 1, j as u32); q.row0 += feats.1[0] as u32; q }).collect();
            dr.plan(&s, &reqs)?;
            s.begin_capture()?;
            dr.step(&s, feats.0.ptr(), FEAT)?;
            let g = s.end_capture()?;
            g.launch(&s)?;
            s.sync()?;
            let it = 30;
            let t = Instant::now();
            for _ in 0..it {
                g.launch(&s)?;
            }
            s.sync()?;
            let gt = t.elapsed().as_secs_f64() * 1e3 / it as f64;
            let t = Instant::now();
            for _ in 0..it {
                dr.step(&s, feats.0.ptr(), FEAT)?;
            }
            s.sync()?;
            let et = t.elapsed().as_secs_f64() * 1e3 / it as f64;
            println!("step, {n} request(s) (absorb 16 rows + draft a block each): graph {gt:.2} ms, eager {et:.2} ms");
        }
    }
    Ok(())
}

/// All prompts' features in one device buffer, and each prompt's first row in it.
fn feat_all(ps: &[Prompt]) -> Result<(DeviceBuffer<u16>, Vec<usize>)> {
    let rows: Vec<usize> = ps.iter().map(|p| p.feats.len() / FEAT).collect();
    let buf = DeviceBuffer::<u16>::zeroed(rows.iter().sum::<usize>() * FEAT)?;
    let mut off = vec![];
    let mut o = 0;
    for (p, &n) in ps.iter().zip(&rows) {
        fe_cuda::memcpy_dtod(buf.ptr().add::<u16>(o * FEAT), p.feats.ptr(), n * FEAT * 2)?;
        off.push(o);
        o += n;
    }
    Ok((buf, off))
}
