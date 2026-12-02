//! Greedy generation through the decode path (`dec::Dec`) on the whole model, one or two ranks, checked against the
//! reference decode in the same process: the prompt as one reference forward, then --n tokens by `Model::forward`
//! (reference), then the same prompt again and --n tokens through the decode path (its CUDA graph unless
//! --no-graph). Every step's gathered logits must be bitwise equal and the tokens the same; prints both decode
//! times. --roce: the fabric's RoCE one-shot reductions (both ranks). --only dec: skip the reference pass.
//! --stages K: then K more decode steps without the graph, GPU time per stage (events between the launches).
//! --ab K [--ab-what presend,fork,pf]: then, per listed switch, A B B A blocks of K graph steps, A = the plan as
//! configured, B = that switch flipped (presend needs --roce; fork = the GEMV on a second stream; pf = the bar prefetch).
//! --spec P: then, with the draft taps on, P verify passes of 8 rows on lane 0 each followed by a rollback (keep 1..7),
//! once by `Model::forward_spec` (reference) and once by `dec::forward_spec_dec`; logits and taps of every pass
//! bitwise equal.
//! --spec-sweep P: then the verify cost curve: P passes of n = 1..8 rows (spec, taps on, rollback keep 1) through the
//! decode path (graph) and 3 through the reference, medians a pass; plain 1-row rows with taps on / off; and the decode
//! path's stage times at n = 1 and 8. --sweep-ctx N: the same again after filling lane 0 to about N positions.
//! --plain-ctx N1,N2,..: then lane 0 filled (prefill chunks of 512) to about each N in turn, and 8 plain decode rows
//! (graph) timed there through the decode path, plus one row's stage split (attention, MoE); with INKS_ATTN=tc
//! INKS_ATTN_DECODE=tc the decode rows take the tc split decode attention.
//! --spec-inv N: row-count invariance of the verify rows: lane 1 decodes 2N tokens as plain 1-row rows (decode path) and
//! lane 0 (same prompt, same tokens committed) runs verify segments of n = 1..N rows, each followed by rollback(1); row t
//! of every n-row verify must have the logits of the plain row at its position bit for bit (under INKS_ATTN_DECODE=tcg:
//! global segments of <= 2 rows take attn_tcp, of >= 3 rows attn_tcs, plain rows attn_tcp). --inv-ctx C: both lanes are
//! filled to about C positions first (prefill chunks of 512). --tokens FILE: the prompt from a u32 token file (e.g. code0.u32);
//! --inv-fill N: then N real-text tokens from the other token files beside it, and the verify / plain tokens continue that
//! stream. --inv-modes tcg:1,tcg:0,tc:1,tc:0 (decode attention : INKS_DEC_TCP; default all four when loaded with
//! INKS_ATTN=tc and INKS_ATTN_DECODE=tc|tcg), a fresh decode plan for each.
//! --lanes L (L > 1): then L lanes with their own prompts decode together through `Model::forward_segs` (one
//! 1-row decode segment a lane): first on the reference decode family, then routed to the decode path
//! (`Model::enable_dec`); every step's logits of every lane must be bitwise equal; prints both step times.
//!
//! inks-dgen --prompt TEXT [--chat] [--n 48] [--pack DIR] [--no-graph] [--roce] [--only dec]
//!           [--rank R --world 2 --fabric HOST:PORT]
use anyhow::{bail, ensure, Context, Result};
use fe_inks::dec;
use fe_inks::model::{open, Model};
use fe_inks::weights::Loader;
use std::path::PathBuf;

fn med(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s.get(s.len() / 2).copied().unwrap_or(0.0)
}

fn logits_raw(m: &Model) -> Result<Vec<u16>> {
    let n = m.head.n as usize * m.ld.world;
    let mut v = vec![0u16; n];
    fe_cuda::memcpy_dtoh(&mut v, m.lgall.ptr())?;
    Ok(v)
}

fn logits_raw_rows(m: &Model, rows: usize) -> Result<Vec<u16>> {
    let n = m.head.n as usize * m.ld.world * rows;
    let mut v = vec![0u16; n];
    fe_cuda::memcpy_dtoh(&mut v, m.lgall.ptr())?;
    Ok(v)
}

fn read_u32(f: &std::path::Path) -> Result<Vec<u32>> {
    let b = std::fs::read(f).with_context(|| format!("{f:?}"))?;
    ensure!(b.len() % 4 == 0, "{f:?}: {} bytes", b.len());
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn main() -> Result<()> {
    let mut pack = fe_inks::model_dir();
    let mut prompt = String::from("The capital of France is Paris. The capital of Germany is");
    let (mut chat, mut n_gen, mut graph, mut roce, mut only_dec, mut stages, mut ab) = (false, 48usize, true, false, false, 0usize, 0usize);
    let mut lanes = 1usize;
    let mut ab_what = String::from("presend");
    let mut spec_passes = 0usize;
    let mut sweep = 0usize;
    let mut sweep_ctx = 0usize;
    let mut spec_inv = 0usize;
    let mut inv_ctx = 0usize;
    let mut tokens_file: Option<PathBuf> = None;
    let mut inv_fill = 0usize;
    let mut inv_modes = String::new();
    let mut plain_ctx: Vec<usize> = Vec::new();
    let (mut rank, mut world, mut fab_addr) = (0usize, 1usize, std::env::var("INKS_FABRIC").unwrap_or_default());
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--pack" => pack = a.next().context("--pack")?.into(),
            "--prompt" => prompt = a.next().context("--prompt")?,
            "--chat" => chat = true,
            "--n" => n_gen = a.next().context("--n")?.parse()?,
            "--no-graph" => graph = false,
            "--roce" => roce = true,
            "--stages" => stages = a.next().context("--stages")?.parse()?,
            "--ab" => ab = a.next().context("--ab")?.parse()?,
            "--lanes" => lanes = a.next().context("--lanes")?.parse()?,
            "--ab-what" => ab_what = a.next().context("--ab-what")?,
            "--spec" => spec_passes = a.next().context("--spec")?.parse()?,
            "--spec-sweep" => sweep = a.next().context("--spec-sweep")?.parse()?,
            "--sweep-ctx" => sweep_ctx = a.next().context("--sweep-ctx")?.parse()?,
            "--spec-inv" => spec_inv = a.next().context("--spec-inv")?.parse()?,
            "--inv-ctx" => inv_ctx = a.next().context("--inv-ctx")?.parse()?,
            "--tokens" => tokens_file = Some(a.next().context("--tokens")?.into()),
            "--inv-fill" => inv_fill = a.next().context("--inv-fill")?.parse()?,
            "--inv-modes" => inv_modes = a.next().context("--inv-modes")?,
            "--plain-ctx" => plain_ctx = a.next().context("--plain-ctx")?.split(',').map(|x| x.parse()).collect::<std::result::Result<_, _>>()?,
            "--only" => only_dec = a.next().context("--only")? == "dec",
            "--rank" => rank = a.next().context("--rank")?.parse()?,
            "--world" => world = a.next().context("--world")?.parse()?,
            "--fabric" => fab_addr = a.next().context("--fabric")?,
            o => bail!("unknown argument {o}"),
        }
    }
    let tok = tokenizers::Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let text = if chat {
        format!("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|><|message_model|><|content_text|>")
    } else {
        prompt.clone()
    };
    let ids: Vec<u32> = match &tokens_file {
        Some(f) => read_u32(f)?,
        None => tok.encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec(),
    };
    // --inv-fill: the token stream after the prompt, from the other token sets beside --tokens (sorted by name)
    let fill_stream: Vec<u32> = match (&tokens_file, inv_fill) {
        (Some(f), n) if n > 0 => {
            let dir = f.parent().context("--tokens directory")?;
            let mut names: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "u32") && p != f).collect();
            names.sort();
            let mut v = Vec::new();
            for nm in names {
                if v.len() >= n + 64 {
                    break;
                }
                v.extend(read_u32(&nm)?);
            }
            ensure!(v.len() >= n + 64, "--inv-fill {n}: only {} tokens beside {f:?}", v.len());
            v
        }
        _ => Vec::new(),
    };
    let (c, st) = open(&pack)?;
    let ld = Loader::new(&c, &st, rank, world)?;
    let ctx = fe_cuda::Context::new(0)?;
    let fab = if world > 1 { Some(fe_fabric::Fabric::connect(rank as u32, &fe_inks::fabric_addr(&fab_addr)?)?) } else { None };
    let blocks_n = fe_exl3::linear::default_blocks(ctx.sm_count()? as u32);
    let texts = [
        "The capital of France is Paris. The capital of Germany is",
        "def fibonacci(n):",
        "Write a short poem about the sea and the wind over the harbour at night.",
        "Q: What is 17 times 23? A:",
    ];
    let lprompts: Vec<Vec<u32>> = (0..lanes)
        .map(|i| -> Result<Vec<u32>> { Ok(tok.encode(texts[i % texts.len()], false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec()) })
        .collect::<Result<_>>()?;
    let lmax = lprompts.iter().map(|p| p.len()).max().unwrap_or(1).max(lanes);
    let mut m = Model::load(&ld, fab, ids.len().max(lmax).max(8).max(if sweep_ctx > 0 || !plain_ctx.is_empty() { 512 } else { 1 }), lmax + ids.len() + n_gen + stages + 12 * ab + 8 * spec_passes + 24 * sweep + 64 + sweep_ctx.max(plain_ctx.iter().copied().max().unwrap_or(0)) + 64 + 32 * plain_ctx.len() + 3 * spec_inv + inv_ctx + inv_fill, blocks_n)?;
    if roce {
        if let Some(f) = m.fab.as_mut() {
            let on = f.enable_roce(1 << 20)?;
            eprintln!("rank {rank}: RoCE reductions {}", if on { "on" } else { "off (a rank said FE_ROCE=0)" });
        }
    }
    let mut dec = dec::for_model(&m, 1)?;
    // reference pass
    let mut ref_toks = Vec::new();
    let mut ref_lg = Vec::new();
    let mut t_ref = Vec::new();
    let mut ttft = 0.0;
    if !only_dec {
        m.reset()?;
        let t0 = std::time::Instant::now();
        m.forward(&ids)?;
        ttft = t0.elapsed().as_secs_f64();
        let mut next = m.argmax(ids.len() - 1)?;
        ref_toks.push(next);
        for _ in 1..n_gen {
            if next == c.eos {
                break;
            }
            let t1 = std::time::Instant::now();
            m.forward(&[next])?;
            next = m.argmax(0)?;
            t_ref.push(t1.elapsed().as_secs_f64() * 1e3);
            ref_lg.push(logits_raw(&m)?);
            ref_toks.push(next);
        }
    }
    // decode path
    m.reset()?;
    let t0 = std::time::Instant::now();
    m.forward(&ids)?;
    let ttft2 = t0.elapsed().as_secs_f64();
    let mut next = m.argmax(ids.len() - 1)?;
    let mut toks = vec![next];
    let mut t_dec = Vec::new();
    let mut bad_lg = 0usize;
    for step in 1..n_gen {
        if next == c.eos {
            break;
        }
        let t1 = std::time::Instant::now();
        dec::forward_model(&mut m, &mut dec, 0, next, graph)?;
        next = m.argmax(0)?;
        t_dec.push(t1.elapsed().as_secs_f64() * 1e3);
        if !only_dec {
            if let Some(r) = ref_lg.get(step - 1) {
                let got = logits_raw(&m)?;
                let n = got.iter().zip(r).filter(|(x, y)| x != y).count();
                if n > 0 {
                    bad_lg += 1;
                    if bad_lg <= 5 {
                        println!("rank {rank} step {step}: {n} logits differ from the reference decode");
                    }
                }
            }
        }
        toks.push(next);
    }
    if stages > 0 {
        dec.stages = Some(Vec::new());
        for _ in 0..stages {
            dec::forward_model(&mut m, &mut dec, 0, next, false)?;
            dec.fold()?;
            next = m.argmax(0)?;
        }
    }
    // A B B A per toggle: A = the plan as configured, B = that switch flipped (a separate plan, so its own graph)
    let mut abres: Vec<(String, f64, f64, (f64, f64), (f64, f64))> = Vec::new();
    if ab > 0 {
        dec.stages = None;
        for what in ab_what.split(',') {
            let mut d2 = dec::for_model(&m, 1)?;
            let label = match what {
                "presend" => {
                    d2.presend = !dec.presend;
                    format!("presend {} / {}", dec.presend, d2.presend)
                }
                "fork" => {
                    d2.fork = !dec.fork;
                    format!("fork {} / {}", dec.fork, d2.fork)
                }
                "pf" => {
                    d2.set_prefetch(!dec.prefetch)?;
                    format!("bar prefetch {} / {}", dec.prefetch, d2.prefetch)
                }
                "mb" => {
                    d2.bar_mb = !dec.bar_mb;
                    format!("multi-block bar {} / {}", dec.bar_mb, d2.bar_mb)
                }
                "barpre" => {
                    d2.set_barpre(!dec.barpre)?;
                    format!("precomputed block-state sums {} / {}", dec.barpre, d2.barpre)
                }
                "tcp" => {
                    d2.tc_packed = !dec.tc_packed;
                    format!("packed tc decode on global layers {} / {}", dec.tc_packed, d2.tc_packed)
                }
                "gemvu" => {
                    d2.gemv_unroll = !dec.gemv_unroll;
                    format!("gemv unrolled loads {} / {}", dec.gemv_unroll, d2.gemv_unroll)
                }
                "attn1" => {
                    d2.attn1 = !dec.attn1;
                    format!("one-launch sliding attention {} / {}", dec.attn1, d2.attn1)
                }
                "gemvgr" => {
                    d2.set_gemv_gr(if dec.gemv_gr == 8 { 4 } else { 8 })?;
                    format!("gemv outputs a block {} / {}", dec.gemv_gr, d2.gemv_gr)
                }
                "routepick" => {
                    d2.route_pick = !dec.route_pick;
                    format!("route pick {} / {}", dec.route_pick, d2.route_pick)
                }
                "fusepick" => {
                    d2.fuse_pick = !dec.fuse_pick;
                    format!("fused pick {} / {}", dec.fuse_pick, d2.fuse_pick)
                }
                o => bail!("--ab-what {o}"),
            };
            let mut abt: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
            for blk in [0usize, 1, 1, 0] {
                let dd = if blk == 0 { &mut dec } else { &mut d2 };
                for k in 0..ab {
                    let t1 = std::time::Instant::now();
                    dec::forward_model(&mut m, dd, 0, next, true)?;
                    next = m.argmax(0)?;
                    if k > 0 {
                        abt[blk].push(t1.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            let mm = |v: &Vec<f64>| (v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(0.0, f64::max));
            abres.push((label, med(&abt[0]), med(&abt[1]), mm(&abt[0]), mm(&abt[1])));
        }
    }
    if rank == 0 {
        for (label, a, b, sa, sb) in &abres {
            println!("A B B A over {ab}-step blocks (graph), {label}: A median {a:.2} ms (spread {:.2}-{:.2}), B median {b:.2} ms (spread {:.2}-{:.2})",
                sa.0, sa.1, sb.0, sb.1);
        }
    }
    if rank == 0 {
        let txt = tok.decode(&toks, false).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
        println!("prompt ({} tokens): {prompt:?}", ids.len());
        println!("output ({} tokens): {txt:?}", toks.len());
        println!("prompt forward {ttft:.2} s (reference pass), {ttft2:.2} s (second)");
        if !only_dec {
            let same = toks == ref_toks;
            println!("tokens {} the reference decode; logits of {} steps: {}", if same { "EQUAL to" } else { "DIFFER from" }, t_dec.len(),
                if bad_lg == 0 { "BITWISE EQUAL".to_string() } else { format!("{bad_lg} steps differ") });
            println!("reference decode median {:.2} ms a token ({:.1} tok/s)", med(&t_ref), 1e3 / med(&t_ref).max(1e-9));
        }
        let md = med(&t_dec[1.min(t_dec.len())..]);
        println!("decode path ({}) median {md:.2} ms a token ({:.1} tok/s) over {} steps (first excluded: {:.2} ms)",
            if graph { "graph" } else { "launches" }, 1e3 / md.max(1e-9), t_dec.len().saturating_sub(1), t_dec.first().copied().unwrap_or(0.0));
        if let Some(v) = dec.stages.as_ref() {
            let tot: f64 = v.iter().map(|x| x.1).sum();
            println!("decode-path stages over {stages} steps without the graph (GPU ms a token, events between launches), total {:.2}:", tot / stages as f64);
            for (n, ms) in v {
                println!("  {n:<36} {:7.3}  {:4.1} %", ms / stages as f64, 100.0 * ms / tot);
            }
        }
    }
    if lanes > 1 {
        for _ in 1..lanes {
            m.add_lane()?;
        }
        let mut runs: Vec<(Vec<Vec<u32>>, Vec<Vec<u16>>, Vec<f64>)> = Vec::new();
        for pass in 0..2 {
            if pass == 1 {
                m.enable_dec(lanes)?;
                m.dec_graph = graph;
            }
            m.reset()?;
            let mut next: Vec<u32> = Vec::new();
            for (lane, pr) in lprompts.iter().enumerate() {
                m.forward_segs(&[(lane, pr, true)])?;
                next.push(m.argmax(pr.len() - 1)?);
            }
            let (mut toks, mut lgs, mut ts) = (vec![next.clone()], Vec::new(), Vec::new());
            for _ in 1..n_gen {
                let one: Vec<[u32; 1]> = next.iter().map(|&x| [x]).collect();
                let segs: Vec<(usize, &[u32], bool)> = one.iter().enumerate().map(|(lane, x)| (lane, &x[..], false)).collect();
                let t1 = std::time::Instant::now();
                m.forward_segs(&segs)?;
                next = (0..lanes).map(|r| m.argmax(r)).collect::<Result<_>>()?;
                ts.push(t1.elapsed().as_secs_f64() * 1e3);
                lgs.push(logits_raw_rows(&m, lanes)?);
                toks.push(next.clone());
            }
            runs.push((toks, lgs, ts));
        }
        if rank == 0 {
            let bad = runs[0].1.iter().zip(&runs[1].1).filter(|(a, b)| a != b).count();
            println!("{lanes} lanes, {} steps: tokens {} ; logits {}", runs[0].1.len(), if runs[0].0 == runs[1].0 { "EQUAL" } else { "DIFFER" },
                if bad == 0 { "BITWISE EQUAL".to_string() } else { format!("{bad} steps differ") });
            for lane in 0..lanes {
                let t: Vec<u32> = runs[1].0.iter().map(|v| v[lane]).collect();
                println!("lane {lane}: {:?}", tok.decode(&t, false).map_err(|e| anyhow::anyhow!("decode: {e}"))?);
            }
            println!("{lanes} rows a step: reference decode family median {:.2} ms, decode path ({}) median {:.2} ms",
                med(&runs[0].2), if graph { "graph" } else { "launches" }, med(&runs[1].2[1..]));
        }
    }
    if spec_passes > 0 {
        m.enable_taps()?;
        let nt = m.ld.c.mtp.taps.len();
        let d = m.ld.c.text.hidden;
        let vids: Vec<u32> = tok.encode(" Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon.", false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
        let mut res: Vec<Vec<(Vec<u16>, Vec<u16>)>> = Vec::new();
        let noise_f = fe_cuda::DeviceBuffer::<f32>::zeroed(8 * d)?;
        let noise_i = fe_cuda::DeviceBuffer::<i32>::zeroed(8)?;
        let mut tsp = [Vec::new(), Vec::new()];
        let (mut am_t, mut am_rows, mut am_bad) = ([Vec::new(), Vec::new()], 0usize, 0usize);
        for pass in 0..2 {
            // pass 0: Model::forward_spec on the reference family (no decode plan); pass 1: the same calls with the
            // decode plan enabled (forward_spec routes to dec::forward_spec_dec)
            if pass == 0 {
                m.dec = None;
            } else {
                m.enable_dec(8)?;
            }
            m.reset()?;
            m.forward_segs(&[(0, &ids, true)])?;
            let mut out = Vec::new();
            // one plain (non-speculative) row with taps on first: the reference family (the hook stands aside with taps)
            // vs the decode path
            let first = vids[0];
            if pass == 0 {
                m.forward_segs(&[(0, &[first], false)])?;
            } else {
                let mut sd = m.dec.take().unwrap();
                let r = dec::forward_lanes(&mut m, &mut sd, &[(0, first)], graph);
                m.dec = Some(sd);
                r?;
            }
            out.push((logits_raw_rows(&m, 1)?, m.taps.as_ref().unwrap().buf.to_vec()?[..nt * d].to_vec()));
            let mut off = 0usize;
            // draft-like fabric traffic on the engine stream before each verify (WP6's hang): an f32 all-reduce of 8 x hidden and
            // two i32 all-gathers; and verify row counts 3, 8, 2, 5, .. (the first verify after the prompt has 3 rows)
            let noise = |m: &Model| -> Result<()> {
                if let Some(f) = m.fab.as_ref() {
                    f.all_reduce_sum(&m.eng.s, noise_f.ptr(), noise_f.ptr(), 8 * d, fe_fabric::DataType::F32)?;
                    f.all_gather(&m.eng.s, noise_i.ptr(), noise_i.ptr().add::<i32>(2), 2, fe_fabric::DataType::I32)?;
                    f.all_gather(&m.eng.s, noise_i.ptr(), noise_i.ptr().add::<i32>(2), 2, fe_fabric::DataType::I32)?;
                    m.eng.s.sync()?;
                }
                Ok(())
            };
            for i in 0..spec_passes {
                noise(&m)?;
                let nr = [3usize, 8, 2, 5, 8, 1, 7, 4][i % 8];
                let v: Vec<u32> = (0..nr).map(|j| vids[(off + j) % vids.len()]).collect();
                let t1 = std::time::Instant::now();
                m.dec_graph = graph;
                m.forward_spec(&v)?;
                tsp[pass].push(t1.elapsed().as_secs_f64() * 1e3);
                let lg = logits_raw_rows(&m, nr)?;
                if pass == 1 {
                    // Model::pick_rows (INKS_DEC_PICK=1: the device pass) against pick_greedy(r) on every row
                    let ta = std::time::Instant::now();
                    let dev = m.pick_rows(nr)?;
                    am_t[0].push(ta.elapsed().as_secs_f64() * 1e3);
                    let ta = std::time::Instant::now();
                    let host = (0..nr).map(|r| m.pick_greedy(r)).collect::<Result<Vec<u32>>>()?;
                    am_t[1].push(ta.elapsed().as_secs_f64() * 1e3);
                    am_rows += nr;
                    am_bad += dev.iter().zip(&host).filter(|(a, b)| a != b).count();
                }
                let tp = m.taps.as_ref().unwrap().buf.to_vec()?[..nr * nt * d].to_vec();
                out.push((lg, tp));
                let keep = 1 + i % nr;
                m.rollback(keep)?;
                off += keep;
            }
            res.push(out);
        }
        if rank == 0 {
            let bl = res[0].iter().zip(&res[1]).filter(|(a, b)| a.0 != b.0).count();
            let bt = res[0].iter().zip(&res[1]).filter(|(a, b)| a.1 != b.1).count();
            println!("a plain row then {spec_passes} verify passes of 3, 8, 2, 5, .. rows with draft-like fabric traffic before each and rollbacks (taps on): logits {}, taps {}; verify ms (median) reference {:.2}, decode path {:.2}",
                if bl == 0 { "BITWISE EQUAL".to_string() } else { format!("{bl} passes differ") },
                if bt == 0 { "BITWISE EQUAL".to_string() } else { format!("{bt} passes differ") }, med(&tsp[0]), med(&tsp[1][1..]));
            println!("pick_rows (INKS_DEC_PICK {}, INKS_DEC_ROLLBACK {}): {am_rows} rows, {} differ from pick_greedy(r); ms a pass (median) pick_rows {:.3}, per-row pick_greedy {:.3}",
                std::env::var("INKS_DEC_PICK").unwrap_or_default(), std::env::var("INKS_DEC_ROLLBACK").unwrap_or_default(),
                am_bad, med(&am_t[0]), med(&am_t[1]));
        }
    }
    if spec_inv > 0 {
        let nl = m.eng.lanes.len();
        for _ in nl..2 {
            m.add_lane()?;
        }
        m.dec = None;
        if m.taps.is_none() {
            m.enable_taps()?;
        }
        let vids: Vec<u32> = tok.encode(" Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of Austria is Vienna.", false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
        let filler: Vec<u32> = tok.encode("The quick brown fox jumps over the lazy dog near the river bank. ".repeat(40).as_str(), false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
        // the context: the prompt, the --inv-fill tokens (real text), then lane 0 / lane 1 continue with the next 2N tokens
        let total = 2 * spec_inv;
        let (fill, toks): (Vec<u32>, Vec<u32>) = if inv_fill > 0 {
            (fill_stream[..inv_fill].to_vec(), fill_stream[inv_fill..inv_fill + total].to_vec())
        } else {
            (Vec::new(), (0..total).map(|j| vids[j % vids.len()]).collect())
        };
        // configurations: --inv-modes tcg:1,tcg:0,tc:1,tc:0 (decode attention : INKS_DEC_TCP); default all four when the tc
        // decode attention is loaded, else the configured one
        let tc_loaded = m.eng.attn_tc.is_some() && m.eng.attn_tc_decode;
        let modes: Vec<(String, bool)> = if !inv_modes.is_empty() {
            inv_modes.split(',').map(|x| -> Result<(String, bool)> {
                let (a, b) = x.split_once(':').context("--inv-modes tcg:1,..")?;
                ensure!(tc_loaded || a == "ref", "mode {a} needs INKS_ATTN=tc INKS_ATTN_DECODE=tc|tcg at load");
                ensure!(["tc", "tcg", "ref"].contains(&a), "mode {a}");
                Ok((a.to_string(), b != "0"))
            }).collect::<Result<_>>()?
        } else if tc_loaded {
            vec![("tcg".into(), true), ("tcg".into(), false), ("tc".into(), true), ("tc".into(), false)]
        } else {
            vec![("ref".into(), true)]
        };
        let nv = m.head.n as usize;
        let world = m.ld.world;
        let row_of = |v: &[u16], rows: usize, t: usize| -> Vec<u16> {
            (0..world).flat_map(|wr| v[(wr * rows + t) * nv..(wr * rows + t + 1) * nv].to_vec()).collect()
        };
        let (glob0, dec0) = (m.eng.attn_tc_decode_global, m.eng.attn_tc_decode);
        let mut all_ok = true;
        for (mode, tcp) in &modes {
            m.eng.attn_tc_decode = mode != "ref";
            m.eng.attn_tc_decode_global = mode == "tcg";
            let mut sd = dec::for_model(&m, spec_inv.max(2))?;
            sd.tc_packed = *tcp;
            m.reset()?;
            for lane in 0..2 {
                m.forward_segs(&[(lane, &ids, true)])?;
                let mut off = 0;
                while off < fill.len() {
                    let c = (fill.len() - off).min(512);
                    m.forward_segs(&[(lane, &fill[off..off + c], true)])?;
                    off += c;
                }
                while inv_ctx > 0 && m.lane_pos[lane] + 512 <= inv_ctx {
                    let chunk: Vec<u32> = (0..512).map(|j| filler[(m.lane_pos[lane] + j) % filler.len()]).collect();
                    m.forward_segs(&[(lane, &chunk, true)])?;
                }
            }
            let p0 = m.lane_pos[0];
            ensure!(m.lane_pos[1] == p0, "lanes filled to {} and {}", p0, m.lane_pos[1]);
            // lane 1: the plain rows, logits of the row at position p0 + j
            let mut plain = Vec::with_capacity(total);
            for &id in &toks {
                dec::forward_lanes(&mut m, &mut sd, &[(1, id)], graph)?;
                plain.push(row_of(&logits_raw_rows(&m, 1)?, 1, 0));
            }
            // lane 0: verify n rows at p0 + k, then keep 1 (k + 1 committed: the same tokens as lane 1)
            let mut k = 0usize;
            let mut res = Vec::new();
            for n in 1..=spec_inv {
                dec::forward_spec_dec(&mut m, &mut sd, 0, &toks[k..k + n], graph)?;
                let lg = logits_raw_rows(&m, n)?;
                let bad: Vec<usize> = (0..n).filter(|&t| row_of(&lg, n, t) != plain[k + t]).collect();
                all_ok &= bad.is_empty();
                res.push((n, k, bad));
                m.rollback(1)?;
                k += 1;
            }
            drop(sd);
            if rank == 0 {
                let what = match mode.as_str() {
                    "tcg" => "tcg: tc on the full-attention layers, reference on the sliding ones",
                    "tc" => "tc: every layer",
                    _ => "reference decode attention",
                };
                println!("verify row-count invariance at position {p0} ({what}; INKS_DEC_TCP {}; 2 ranks): row t of an n-row verify vs the plain 1-row decode at its position, logits",
                    if *tcp { 1 } else { 0 });
                for (n, k, bad) in &res {
                    println!("  n {n:2} at +{k}: {}", if bad.is_empty() { "all rows BITWISE EQUAL".to_string() } else { format!("rows {bad:?} DIFFER") });
                }
            }
        }
        m.eng.attn_tc_decode_global = glob0;
        m.eng.attn_tc_decode = dec0;
        if rank == 0 {
            println!("verify row-count invariance: {}", if all_ok { "ALL CONFIGURATIONS BITWISE EQUAL" } else { "DIFFERENCES (see above)" });
        }
    }
    if sweep > 0 {
        // the reference verifies below must not route to a decode plan
        m.dec = None;
        if m.taps.is_none() {
            m.enable_taps()?;
        }
        let mut sd = dec::for_model(&m, 8)?;
        let vids: Vec<u32> = tok.encode(" Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon.", false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
        let filler: Vec<u32> = tok.encode("The quick brown fox jumps over the lazy dog near the river bank. ".repeat(40).as_str(), false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
        m.reset()?;
        m.forward_segs(&[(0, &ids, true)])?;
        let mut off = 0usize;
        let ctxs: Vec<usize> = if sweep_ctx > 0 { vec![0, sweep_ctx] } else { vec![0] };
        for &cx in &ctxs {
            // fill lane 0 to about cx positions (prefill chunks of 512 rows)
            while cx > 0 && m.lane_pos[0] + 512 <= cx {
                let chunk: Vec<u32> = (0..512).map(|j| filler[(m.lane_pos[0] + j) % filler.len()]).collect();
                m.forward_segs(&[(0, &chunk, true)])?;
            }
            let at = m.lane_pos[0];
            let mut curve = Vec::new();
            for n in 1..=8usize {
                let mut td = Vec::new();
                let mut tr = Vec::new();
                for i in 0..sweep + 3 {
                    let v: Vec<u32> = (0..n).map(|j| vids[(off + j) % vids.len()]).collect();
                    let t1 = std::time::Instant::now();
                    if i < sweep {
                        dec::forward_spec_dec(&mut m, &mut sd, 0, &v, graph)?;
                        td.push(t1.elapsed().as_secs_f64() * 1e3);
                    } else {
                        m.forward_spec(&v)?;
                        tr.push(t1.elapsed().as_secs_f64() * 1e3);
                    }
                    m.rollback(1)?;
                    off += 1;
                }
                curve.push((n, med(&td[1..]), med(&tr)));
            }
            // plain 1-row decode rows (not speculative), taps on and off
            let mut plain = [Vec::new(), Vec::new()];
            for (k, taps_on) in [true, false, false, true].iter().enumerate() {
                let saved = if *taps_on { None } else { m.taps.take() };
                for i in 0..sweep {
                    let id = vids[(off + i) % vids.len()];
                    let t1 = std::time::Instant::now();
                    dec::forward_lanes(&mut m, &mut sd, &[(0, id)], graph)?;
                    if i > 0 {
                        plain[(!taps_on) as usize].push(t1.elapsed().as_secs_f64() * 1e3);
                    }
                }
                off += sweep;
                if saved.is_some() {
                    m.taps = saved;
                }
                let _ = k;
            }
            let mut st = Vec::new();
            for n in [1usize, 8] {
                sd.stages = Some(Vec::new());
                for _ in 0..3 {
                    let v: Vec<u32> = (0..n).map(|j| vids[(off + j) % vids.len()]).collect();
                    dec::forward_spec_dec(&mut m, &mut sd, 0, &v, false)?;
                    sd.fold()?;
                    m.rollback(1)?;
                    off += 1;
                }
                let v = sd.stages.take().unwrap();
                let tot: f64 = v.iter().map(|x| x.1).sum::<f64>() / 3.0;
                let moe: f64 = v.iter().filter(|x| x.0.starts_with("MoE")).map(|x| x.1).sum::<f64>() / 3.0;
                let att: f64 = v.iter().filter(|x| x.0.starts_with("attention")).map(|x| x.1).sum::<f64>() / 3.0;
                st.push((n, tot, moe, att));
            }
            if rank == 0 {
                println!("verify cost curve at position ~{at} (2 ranks, spec + taps, ms a pass, medians of {} graph passes / 3 reference): rows | decode path | reference",
                    sweep - 1);
                for (n, d, r) in &curve {
                    println!("  {n} | {d:.2} | {r:.2}");
                }
                println!("  plain 1-row decode (decode path, graph): taps on {:.2} ms, taps off {:.2} ms (A B B A blocks of {})", med(&plain[0]), med(&plain[1]),
                    sweep - 1);
                for (n, tot, moe, att) in &st {
                    println!("  decode path {n} rows without the graph: GPU {tot:.2} ms a pass, MoE {moe:.2} ms ({:.0} %), attention {att:.2} ms", 100.0 * moe / tot);
                }
            }
        }
    }
    if !plain_ctx.is_empty() {
        // plain rows without the draft taps (the same in every mode)
        m.taps = None;
        let mut pd = dec::for_model(&m, 1)?;
        let mut pd2: Option<dec::Dec> = None;
        let filler: Vec<u32> = tok.encode("The quick brown fox jumps over the lazy dog near the river bank. ".repeat(40).as_str(), false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
        m.reset()?;
        let mut next = filler[0];
        let mut res = Vec::new();
        for &cx in &plain_ctx {
            let t0 = std::time::Instant::now();
            while m.lane_pos[0] + 512 <= cx {
                let chunk: Vec<u32> = (0..512).map(|j| filler[(m.lane_pos[0] + j) % filler.len()]).collect();
                m.forward_segs(&[(0, &chunk, true)])?;
            }
            let fill_s = t0.elapsed().as_secs_f64();
            let mut tt = Vec::new();
            for i in 0..9 {
                let t1 = std::time::Instant::now();
                dec::forward_lanes(&mut m, &mut pd, &[(0, next)], graph)?;
                next = m.argmax(0)?;
                if i > 0 {
                    tt.push(t1.elapsed().as_secs_f64() * 1e3);
                }
            }
            // with tc decode: A B B A of the packed global-layer form (attn_tcp) vs attn_tcs, blocks of 6 graph steps
            if m.eng.attn_tc_decode && m.eng.attn_tc.is_some() {
                if pd2.is_none() {
                    let mut x = dec::for_model(&m, 1)?;
                    x.tc_packed = !pd.tc_packed;
                    pd2 = Some(x);
                }
                let mut ab = [Vec::new(), Vec::new()];
                for blk in [0usize, 1, 1, 0] {
                    for k in 0..6 {
                        let dd = if blk == 0 { &mut pd } else { pd2.as_mut().unwrap() };
                        let t1 = std::time::Instant::now();
                        dec::forward_lanes(&mut m, dd, &[(0, next)], graph)?;
                        next = m.argmax(0)?;
                        if k > 0 {
                            ab[blk].push(t1.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                }
                if rank == 0 {
                    println!("  position {}: A B B A packed global-layer tc decode {} / {}: {:.2} / {:.2} ms a token", m.lane_pos[0], pd.tc_packed,
                        !pd.tc_packed, med(&ab[0]), med(&ab[1]));
                }
            }
            pd.stages = Some(Vec::new());
            dec::forward_lanes(&mut m, &mut pd, &[(0, next)], false)?;
            pd.fold()?;
            next = m.argmax(0)?;
            let v = pd.stages.take().unwrap();
            let tot: f64 = v.iter().map(|x| x.1).sum();
            let att: f64 = v.iter().filter(|x| x.0.starts_with("attention")).map(|x| x.1).sum();
            let moe: f64 = v.iter().filter(|x| x.0.starts_with("MoE")).map(|x| x.1).sum();
            res.push((m.lane_pos[0], fill_s, med(&tt), tot, att, moe));
        }
        if rank == 0 {
            let mode = if m.eng.attn_tc_decode && m.eng.attn_tc.is_some() { "tc split decode attention (INKS_ATTN_DECODE=tc)" } else { "reference-bitwise decode attention" };
            println!("plain decode at long context, decode path ({mode}), 2 ranks:");
            for (pos, fs, ms, tot, att, moe) in &res {
                println!("  position {pos}: {ms:.2} ms a token (graph, median of 8); one row without the graph: GPU {tot:.2} ms, attention {att:.2}, MoE {moe:.2}; fill {fs:.0} s");
            }
        }
    }
    Ok(())
}
