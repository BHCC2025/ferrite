//! Copy-pass check through the serving calls (TP rank 0; rank 1 is `inks-follow`, which tools/tp2.sh starts with
//! FOLLOW=<pack>). A copy pass verifies [current, copied rows] with `spec_verify` and commits with `spec_commit` without a
//! `draft_run`, so plain rows staged for the draft context must go into it first (spec_commit's flush). This forces copy
//! passes with full, partial and zero landings right after plain stretches of 0, 1, 3, 63, 64, 65 and 130 rows (the stage
//! flushes at 64), and head passes in between. The copies are the plain reference's own next tokens with one planted wrong
//! token, so every landing is known in advance.
//!
//! Pass: (1) the tokens equal plain greedy decode bitwise (the reference run: the same prompt, the drafting lane, one
//!       plain row a step); (2) every copy pass lands exactly where its planted error is.
//! Shown: the draft head's 7 drafts after each pass against the reference run's at the same position (the draft context
//!       is in order; drafts change speed only, so this is a count, not a pass condition).
//!
//! usage (node A, after `cargo build --release -p fe-inks --bins`):
//!   FE_BIN=$PWD/target/release/inks-follow TP2_TIMEOUT=1200 TP_ENV="INKS_CTX=8192 INKS_LANES=1 INKS_ATTN=tc INKS_ATTN_DECODE=tcg" \
//!     FOLLOW=<pack> INKS_CTX=8192 INKS_LANES=1 INKS_ATTN=tc INKS_ATTN_DECODE=tcg \
//!     tools/tp2.sh target/release/inks-copycheck <pack> <prompt.u32> [tokens 400]
use anyhow::{bail, ensure, Context, Result};
use fe_inks::follow::Seg;
use fe_inks::model::{with_served, Model, Opts};

/// The prompt through the serving prefill (chunks of opts.cap rows); returns the first generated token.
fn prefill(m: &mut Model, prompt: &[u32]) -> Result<u32> {
    let cap = m.opts.cap;
    let (mut pos, mut first) = (0, None);
    while pos < prompt.len() {
        let e = (pos + cap).min(prompt.len());
        let nlog = (e == prompt.len()) as usize;
        let outs = m.forward_serve(&[Seg { lane: 0, pos0: pos, toks: prompt[pos..e].to_vec(), nlog, prefill: true }])?;
        if nlog == 1 {
            first = Some(m.pick_greedy(outs[0])?);
        }
        pos = e;
    }
    first.context("empty prompt")
}

/// One plain row of the drafting lane at `pos` (its taps staged for the draft context); returns the next token.
fn plain(m: &mut Model, pos: usize, cur: u32) -> Result<u32> {
    let outs = m.forward_serve(&[Seg { lane: 0, pos0: pos, toks: vec![cur], nlog: 1, prefill: false }])?;
    m.pick_greedy(outs[0])
}

/// A verify pass of [cur, rows] at `pos` and its commit; returns (accepted rows, the target's pick after them).
fn verify(m: &mut Model, pos: usize, cur: u32, rows: &[u32]) -> Result<(usize, u32)> {
    let mut toks = vec![cur];
    toks.extend_from_slice(rows);
    let k = toks.len();
    m.spec_verify(Seg { lane: 0, pos0: pos, toks, nlog: k, prefill: false })?;
    let mut acc = 0;
    let mut pick = m.pick_greedy(0)?;
    while acc < rows.len() && rows[acc] == pick {
        acc += 1;
        pick = m.pick_greedy(acc)?;
    }
    m.spec_commit(0, acc + 1)?;
    Ok((acc, pick))
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        bail!("usage: inks-copycheck <pack> <prompt.u32> [tokens 400]  (TP rank 0; see the module doc)");
    }
    let raw = std::fs::read(&a[1]).with_context(|| a[1].clone())?;
    let prompt: Vec<u32> = raw.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let n_gen: usize = a.get(2).map(|s| s.parse()).transpose()?.unwrap_or(400);
    let env = |n: &str| std::env::var(n).with_context(|| format!("{n} is not set"));
    let rank: usize = env("FE_TP_RANK")?.parse()?;
    let world: usize = std::env::var("FE_TP_WORLD").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    ensure!(rank == 0, "inks-copycheck is rank 0 (rank 1: inks-follow)");
    let addr = std::env::var("FE_TP_ADDR").unwrap_or_default();
    let ctx: usize = std::env::var("INKS_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
    let opts = Opts::from_env(ctx);
    ensure!(opts.draft && opts.dec, "the check needs the draft head and the decode path (INKS_DRAFT, INKS_DEC not 0)");
    ensure!(prompt.len() + n_gen + 16 < ctx, "prompt {} + {n_gen} tokens do not fit INKS_CTX {ctx}", prompt.len());
    with_served(std::path::Path::new(&a[0]), rank, world, &addr, opts, |m| run(m, &prompt, n_gen))
}

fn run(m: &mut Model, prompt: &[u32], n_gen: usize) -> Result<()> {
    let vocab = m.ld.c.text.vocab_used as u32;
    let p = prompt.len();
    // the reference: plain greedy decode on the drafting lane, and the head's 7 drafts at every position
    m.serve_reset(0)?;
    m.draft_begin(0)?;
    let t0 = std::time::Instant::now();
    let mut refs = vec![prefill(m, prompt)?];
    let mut ref_drafts = Vec::with_capacity(n_gen);
    for i in 0..n_gen {
        let cur = refs[i];
        ref_drafts.push(m.draft_run(cur, 7)?);
        refs.push(plain(m, p + i, cur)?);
    }
    eprintln!("reference: {} tokens of plain decode in {:.1} s", refs.len(), t0.elapsed().as_secs_f64());

    // the copy schedule: plain stretch, then a copy pass (full / partial / zero landing) or a head pass
    m.serve_reset(0)?;
    m.draft_begin(0)?;
    let t1 = std::time::Instant::now();
    let mut out = vec![prefill(m, prompt)?];
    let stretches = [0usize, 1, 3, 63, 64, 65, 2, 0, 130];
    let (mut copies, mut heads, mut plains, mut landings_off) = (0usize, 0usize, 0usize, 0usize);
    let (mut drafts_same, mut drafts_n) = (0usize, 0usize);
    let mut i = 0usize;
    while out.len() <= n_gen {
        let l = stretches[i % stretches.len()];
        for _ in 0..l {
            if out.len() > n_gen {
                break;
            }
            let g = out.len() - 1;
            out.push(plain(m, p + g, out[g])?);
            plains += 1;
        }
        let g = out.len() - 1;
        let left = n_gen + 1 - out.len();
        if left < 2 {
            if left == 1 {
                out.push(plain(m, p + g, out[g])?);
            }
            break;
        }
        let cur = out[g];
        if i % 4 == 3 {
            let d = (1 + i % 7).min(left - 1);
            let drafts = m.draft_run(cur, d)?;
            let (acc, pick) = verify(m, p + g, cur, &drafts)?;
            out.extend_from_slice(&drafts[..acc]);
            out.push(pick);
            heads += 1;
        } else {
            let n = (1 + (i * 3) % 7).min(left - 1);
            let mut rows: Vec<u32> = refs[g + 1..g + 1 + n].to_vec();
            // planted error: none (a full landing), at row 0 (zero), inside (partial)
            let err = match i % 4 {
                0 => None,
                1 if n > 1 => Some(1 + i % (n - 1)),
                _ => Some(0),
            };
            if let Some(e) = err {
                rows[e] = (rows[e] + 1) % vocab;
            }
            let (acc, pick) = verify(m, p + g, cur, &rows)?;
            let want = err.unwrap_or(n);
            if acc != want {
                landings_off += 1;
                eprintln!("copy pass at {}: {n} rows, error at {err:?}: {acc} landed, {want} expected", p + g);
            }
            out.extend_from_slice(&rows[..acc]);
            out.push(pick);
            copies += 1;
        }
        // the draft context after the pass: the head's drafts against the reference run's at this position
        let g = out.len() - 1;
        if g < n_gen {
            let d = m.draft_run(out[g], 7)?;
            drafts_n += 1;
            drafts_same += (d == ref_drafts[g]) as usize;
        }
        i += 1;
    }
    out.truncate(refs.len());
    let first_diff = out.iter().zip(&refs).position(|(x, y)| x != y);
    eprintln!("schedule: {copies} copy passes, {heads} head passes, {plains} plain rows in {:.1} s; draft-head drafts after a pass equal the \
               reference run's at the same position: {drafts_same} of {drafts_n}", t1.elapsed().as_secs_f64());
    match first_diff {
        None if landings_off == 0 => {
            println!("copy check: {} tokens IDENTICAL to plain greedy decode; every copy pass landed at its planted error", out.len());
            Ok(())
        }
        None => bail!("copy check: tokens identical, but {landings_off} copy passes landed elsewhere than their planted error"),
        Some(j) => bail!("copy check: token {j} differs from plain greedy decode ({} against {}); {landings_off} landings off", out[j], refs[j]),
    }
}
