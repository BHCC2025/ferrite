//! Free-running greedy generation (one or two ranks): the prompt as one forward, then one row a step. Prints the text
//! and the per-token decode time; with --prof, the per-layer times of the decode steps.
//!
//! inks-gen --prompt TEXT [--chat] [--n 64] [--pack DIR] [--prof] [--rank R --world 2 --fabric HOST:PORT]
use anyhow::{bail, Context, Result};
use fe_inks::model::{open, Model, Prof};
use fe_inks::weights::Loader;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut pack = fe_inks::model_dir();
    let mut prompt = String::from("The capital of France is");
    let mut chat = false;
    let mut n_gen = 64usize;
    let mut prof = false;
    let mut lanes_check = false;
    let mut det: Option<String> = None;
    let (mut rank, mut world, mut fab_addr) = (0usize, 1usize, std::env::var("INKS_FABRIC").unwrap_or_default());
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--pack" => pack = a.next().context("--pack")?.into(),
            "--prompt" => prompt = a.next().context("--prompt")?,
            "--chat" => chat = true,
            "--n" => n_gen = a.next().context("--n")?.parse()?,
            "--prof" => prof = true,
            "--lanes-check" => lanes_check = true,
            "--det" => det = Some(a.next().context("--det HASH_FILE")?),
            "--rank" => rank = a.next().context("--rank")?.parse()?,
            "--world" => world = a.next().context("--world")?.parse()?,
            "--fabric" => fab_addr = a.next().context("--fabric")?,
            o => bail!("unknown argument {o}"),
        }
    }
    let tok = tokenizers::Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    // chat: the Inkling markers of chat_template.jinja for one user turn with thinking effort 0, then the model turn
    let text = if chat {
        format!("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|><|message_model|><|content_text|>")
    } else {
        prompt.clone()
    };
    let ids: Vec<u32> = tok.encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
    let (c, st) = open(&pack)?;
    let ld = Loader::new(&c, &st, rank, world)?;
    let ctx = fe_cuda::Context::new(0)?;
    let fab = if world > 1 { Some(fe_fabric::Fabric::connect(rank as u32, &fe_inks::fabric_addr(&fab_addr)?)?) } else { None };
    let blocks_n = fe_exl3::linear::default_blocks(ctx.sm_count()? as u32);
    let mut m = Model::load(&ld, fab, (2 * ids.len()).max(2), ids.len() + n_gen + 1, blocks_n)?;
    m.reset()?;
    if let Some(path) = det {
        // determinism: the same prompt + greedy steps twice in this process, every intermediate hashed; the second
        // run's hashes are also written to HASH_FILE (compare two processes with `cmp`), the first difference printed
        let mut runs: Vec<(Vec<u32>, Vec<(String, u64)>)> = Vec::new();
        for _ in 0..2 {
            m.reset()?;
            m.hashes = Some(vec![("forward 0 (prompt)".into(), 0)]);
            m.forward(&ids)?;
            let mut toks = vec![m.argmax(ids.len() - 1)?];
            for step in 1..n_gen {
                m.hashes.as_mut().unwrap().push((format!("forward {step}"), 0));
                m.forward(&[*toks.last().unwrap()])?;
                toks.push(m.argmax(0)?);
            }
            runs.push((toks, m.hashes.take().unwrap()));
        }
        let (a, b) = (&runs[0], &runs[1]);
        let first = a.1.iter().zip(&b.1).position(|(x, y)| x != y);
        if rank == 0 {
            println!("determinism in one process: tokens {}, {} hashed intermediates, {}",
                if a.0 == b.0 { "equal" } else { "DIFFERENT" }, a.1.len(),
                match first {
                    None => "all equal".to_string(),
                    Some(i) => format!("first difference at {} in {}", a.1[i].0,
                        a.1[..=i].iter().rev().find(|x| x.0.starts_with("forward")).map(|x| x.0.as_str()).unwrap_or("?")),
                });
            println!("tokens: {:?}", tok.decode(&a.0, false).unwrap_or_default());
        }
        let txt: String = b.1.iter().map(|(n, h)| format!("{n} {h:016x}\n")).collect();
        std::fs::write(&path, txt)?;
        return Ok(());
    }
    if lanes_check {
        // lane 0: the prompt, lane 1: the prompt reversed; greedy steps of both lanes in one call each, then each alone
        // again; every token and logit row of the two-lane run must equal the one-lane runs
        let other: Vec<u32> = ids.iter().rev().copied().collect();
        m.add_lane()?;
        // lane 0 prefills alone, then its first decode step shares one pass with lane 1's whole prefill (a decode row
        // and prefill rows of two families in one call), then both decode together
        let run_two = |m: &mut Model| -> Result<(Vec<u32>, Vec<u32>, Vec<Vec<f32>>)> {
            m.reset()?;
            m.forward_segs(&[(0, &ids, true)])?;
            let mut a = vec![m.argmax(ids.len() - 1)?];
            m.forward_segs(&[(0, &[a[0]], false), (1, &other, true)])?;
            let mut rows = vec![m.logits(0)?];
            a.push(m.argmax(0)?);
            let mut b = vec![m.argmax(other.len())?];
            for _ in 2..n_gen {
                let (x, y) = (*a.last().unwrap(), *b.last().unwrap());
                m.forward_segs(&[(0, &[x], false), (1, &[y], false)])?;
                rows.push(m.logits(0)?);
                a.push(m.argmax(0)?);
                b.push(m.argmax(1)?);
            }
            Ok((a, b, rows))
        };
        let run_one = |m: &mut Model, p: &[u32]| -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
            m.reset()?;
            m.forward(p)?;
            let mut a = vec![m.argmax(p.len() - 1)?];
            let mut rows = Vec::new();
            for _ in 1..n_gen {
                m.forward(&[*a.last().unwrap()])?;
                rows.push(m.logits(0)?);
                a.push(m.argmax(0)?);
            }
            Ok((a, rows))
        };
        let (a2, b2, rows2) = run_two(&mut m)?;
        let (a1, rows1) = run_one(&mut m, &ids)?;
        let (mut b1, _) = run_one(&mut m, &other)?;
        // lane 1 ran one step fewer in the two-lane run
        b1.truncate(b2.len());
        let same_rows = rows1.iter().zip(&rows2).all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
        if rank == 0 {
            println!("lanes check: lane 0 tokens {}, lane 1 tokens {}, lane 0 logit rows {}",
                if a1 == a2 { "equal" } else { "DIFFERENT" }, if b1 == b2 { "equal" } else { "DIFFERENT" },
                if same_rows { "bitwise equal" } else { "DIFFERENT" });
            println!("lane 0: {:?}", tok.decode(&a2, false).unwrap_or_default());
            println!("lane 1: {:?}", tok.decode(&b2, false).unwrap_or_default());
        }
        return Ok(());
    }
    let t0 = std::time::Instant::now();
    m.forward(&ids)?;
    let ttft = t0.elapsed().as_secs_f64();
    let mut next = m.argmax(ids.len() - 1)?;
    let mut out = vec![next];
    let mut step_ms = Vec::new();
    let mut profs: Vec<Prof> = Vec::new();
    if prof {
        m.prof = Some(Prof::default());
    }
    let stages = std::env::var("INKS_STAGES").is_ok();
    for step in 1..n_gen {
        if stages && step == 4 {
            // per-stage times over the remaining steps (each stage synced; the sum exceeds the free-running step)
            *m.eng.stages.borrow_mut() = Some(Vec::new());
        }
        if next == c.eos {
            break;
        }
        let t1 = std::time::Instant::now();
        m.forward(&[next])?;
        next = m.argmax(0)?;
        step_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        if let Some(p) = &m.prof {
            profs.push(p.clone());
        }
        out.push(next);
    }
    if rank == 0 {
        let txt = tok.decode(&out, false).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
        println!("prompt ({} tokens): {prompt:?}", ids.len());
        println!("output ({} tokens): {txt:?}", out.len());
        let mut sorted = step_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        println!("prompt {ttft:.2} s; decode median {med:.1} ms a token ({:.1} tok/s) over {} steps", 1e3 / med.max(1e-9), sorted.len());
        if !profs.is_empty() {
            let nl = profs[0].layer_ms.len();
            let avg: Vec<f64> = (0..nl).map(|l| profs.iter().map(|p| p.layer_ms[l]).sum::<f64>() / profs.len() as f64).collect();
            let head = profs.iter().map(|p| p.head_ms).sum::<f64>() / profs.len() as f64;
            println!("per-layer ms (synced after each layer, mean over steps): sum {:.2}, head + gather {head:.2}", avg.iter().sum::<f64>());
            for (l, v) in avg.iter().enumerate() {
                print!("L{l:02} {v:.2}{}", if l % 8 == 7 { "\n" } else { "  " });
            }
        }
        if let Some(v) = m.eng.stages.borrow().as_ref() {
            let steps = (out.len() - 4).max(1) as f64;
            let tot: f64 = v.iter().filter(|x| x.0 != "start").map(|x| x.1).sum();
            println!("stages, ms a token (48 layers, synced at each stage end), total {:.2}:", tot / steps);
            for (n, ms) in v.iter().filter(|x| x.0 != "start") {
                println!("  {n:<48} {:7.2}  {:4.1} %", ms / steps, 100.0 * ms / tot);
            }
        }
    }
    Ok(())
}
