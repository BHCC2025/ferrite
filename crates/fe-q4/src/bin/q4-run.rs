//! q4-run: load Qwen4-35B-A3B, prefill token ids (chunked), greedy-decode, optional taps and invariance checks.
//!
//!   q4-run --heat-list LIST --heat-out OUT [--chunk C]   prefill every ids file of LIST (lines: source path) on a reset
//!          slot, count the routed experts per layer and source, write OUT (json); no generation
//!   q4-run --ids 1,2,3 | --ids-file F   [--ngen N] [--chunk C] [--slots S] [--ctx N] [--rows R]
//!          [--taps DIR [--taps-only a,b]]   capture named intermediates of the prefill into DIR (index.json + .f32)
//!          [--chunk-check C2]               prefill again in chunks of C2 on slot 1: final logits must be bit-equal
//!          [--slots-check]                  decode the same prompt on every slot at once: tokens must equal slot 0 alone
//!          [--snap-check]                   prompt cache: slot 1 snapshots the prompt's first half, runs on, restores,
//!                                           reads the rest and decodes; then parks that snapshot and continues the
//!                                           conversation on slot 2: last prompt logits and tokens must equal slot 0's
//!          [--logits FILE]                  write the last prompt row's logits (f32 LE)
use anyhow::{bail, Context, Result};
use fe_q4::engine::Model;
use std::time::Instant;

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b as u32
}

fn top5(v: &[f32]) -> Vec<(u32, f32)> {
    let mut o: Vec<usize> = (0..v.len()).collect();
    o.select_nth_unstable_by(5, |&a, &b| v[b].partial_cmp(&v[a]).unwrap());
    let mut t: Vec<(u32, f32)> = o[..5].iter().map(|&i| (i as u32, v[i])).collect();
    t.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    t
}

fn prefill(m: &mut Model, slot: usize, ids: &[u32], chunk: usize) -> Result<Vec<f32>> {
    let mut last = vec![];
    for (i, ch) in ids.chunks(chunk).enumerate() {
        let n = ch.len();
        let want = (i + 1) * chunk >= ids.len();
        let lr: Vec<usize> = if want { vec![n - 1] } else { vec![] };
        last = m.forward_pf(&[(slot, ch)], &lr)?;
    }
    Ok(last)
}

fn read_ids(f: &str) -> Result<Vec<u32>> {
    Ok(std::fs::read_to_string(f).with_context(|| f.to_string())?.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect())
}

/// Expert heat for placement: prompt routing counts per layer, per source.
fn heat(list: &str, out: &str, chunk: usize) -> Result<()> {
    fe_q4::check_arch().map_err(anyhow::Error::msg)?;
    let entries: Vec<(String, String)> = std::fs::read_to_string(list)?.lines().filter_map(|l| {
        let mut it = l.split_whitespace();
        Some((it.next()?.to_string(), it.next()?.to_string()))
    }).collect();
    let mut seqs = vec![];
    for (src, f) in &entries {
        seqs.push((src.clone(), read_ids(f)?));
    }
    let maxlen = seqs.iter().map(|s| s.1.len()).max().unwrap_or(1);
    let t = Instant::now();
    let mut m = Model::load(&fe_q4::default_model(), 1, (maxlen + 64).next_multiple_of(1024), chunk, 8)?;
    eprintln!("q4-run heat: loaded in {:.1} s; {} sequences, longest {maxlen}", t.elapsed().as_secs_f32(), seqs.len());
    fe_q4::engine::heat_enable();
    // the counts come from the host-side MoE (ffn): a tap name that is never captured keeps the device-routed
    // fast MoE off (same routing, the ids reach the host)
    m.taps.on = true;
    m.taps.only = vec!["mlp.heat-count-only".into()];
    let mut by: std::collections::BTreeMap<String, (Vec<u64>, usize)> = Default::default();
    let t = Instant::now();
    let mut ntok = 0;
    for (i, (src, ids)) in seqs.iter().enumerate() {
        m.reset_slot(0)?;
        let _ = fe_q4::engine::heat_take();
        prefill(&mut m, 0, ids, chunk)?;
        let h = fe_q4::engine::heat_take();
        let e = by.entry(src.clone()).or_insert((vec![0; h.len()], 0));
        if e.0.len() < h.len() {
            e.0.resize(h.len(), 0);
        }
        for (a, b) in e.0.iter_mut().zip(&h) {
            *a += b;
        }
        e.1 += ids.len();
        ntok += ids.len();
        if i % 4 == 3 {
            eprintln!("q4-run heat: {} / {} sequences, {ntok} tokens, {:.0} tok/s", i + 1, seqs.len(), ntok as f64 / t.elapsed().as_secs_f64());
        }
    }
    let j: serde_json::Map<String, serde_json::Value> = by.into_iter().map(|(k, (h, n))| (k, serde_json::json!({
        "tokens": n, "layers": h.len() / 256, "counts": h }))).collect();
    std::fs::write(out, serde_json::to_string(&j)?)?;
    eprintln!("q4-run heat: {ntok} tokens in {:.1} s -> {out}", t.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let has = |k: &str| a.iter().any(|x| x == k);
    if has("--dump") {
        return fe_q4::dump::cli(&a[1..]);
    }
    let num = |k: &str, d: usize| get(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    if let Some(list) = get("--heat-list") {
        return heat(&list, &get("--heat-out").context("--heat-out")?, num("--chunk", 2048));
    }
    let ids: Vec<u32> = if let Some(s) = get("--ids") {
        s.split(',').map(|x| x.trim().parse().unwrap()).collect()
    } else if let Some(f) = get("--ids-file") {
        std::fs::read_to_string(&f).with_context(|| f.clone())?.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()
    } else {
        bail!("--ids or --ids-file");
    };
    fe_q4::check_arch().map_err(anyhow::Error::msg)?;
    let ngen = num("--gen", 16);
    let chunk = num("--chunk", 256);
    let slots = num("--slots", if has("--chunk-check") || has("--slots-check") || has("--verify-check") || has("--snap-check") { 4 } else { 1 });
    let ctx = num("--ctx", (ids.len() + ngen + 64).next_multiple_of(1024));
    let rows = num("--rows", chunk.max(slots).max(8));
    let t = Instant::now();
    let mut m = Model::load(&fe_q4::default_model(), slots, ctx, rows, num("--logit-rows", slots.max(8)))?;
    if let Some(d) = get("--dflash") {
        m.load_dflash(std::path::Path::new(&d))?;
        eprintln!("q4-run: DFlash2 drafter {d}");
    }
    eprintln!("q4-run: loaded in {:.1} s, {:.2} GB weights, ctx {} x {} slots", t.elapsed().as_secs_f32(),
        m.weight_bytes as f64 / 1e9, m.ctx, m.slots);
    if let Some(dir) = get("--taps") {
        m.taps.on = true;
        m.taps.only = get("--taps-only").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
        let t = Instant::now();
        let lg = prefill(&mut m, 0, &ids, chunk)?;
        eprintln!("q4-run: prefill with taps {:.2} s", t.elapsed().as_secs_f32());
        std::fs::create_dir_all(&dir)?;
        let mut index = vec![];
        for (i, (name, il, cols, v)) in m.taps.list.iter().enumerate() {
            let f = format!("{i:04}-{name}-L{il}.f32");
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/{f}"), bytes)?;
            index.push(serde_json::json!({"name": name, "layer": il, "rows": v.len() / cols.max(&1), "cols": cols, "file": f}));
        }
        let bytes: Vec<u8> = lg.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{dir}/logits_last.f32"), bytes)?;
        std::fs::write(format!("{dir}/index.json"), serde_json::to_string_pretty(&serde_json::json!({"ids": ids, "taps": index}))?)?;
        eprintln!("q4-run: {} taps -> {dir}", m.taps.list.len());
        m.taps.on = false;
        m.taps.list.clear();
        m.reset_slot(0)?;
    }
    let t = Instant::now();
    let lg = prefill(&mut m, 0, &ids, chunk)?;
    let pt = t.elapsed().as_secs_f64();
    if let Some(p) = m.prof.as_mut() {
        let tot: f64 = p.values().map(|v| v.0).sum();
        let line: Vec<String> = p.iter().map(|(k, v)| format!("{k} {:.1}%", 100.0 * v.0 / tot)).collect();
        println!("prof prefill ({tot:.3} s): {}", line.join(", "));
        p.clear();
    }
    println!("prefill {} tokens in {:.3} s ({:.1} tok/s); top5 {:?}", ids.len(), pt, ids.len() as f64 / pt, top5(&lg));
    // --pf-reps N: N more prefills of the same ids on a reset slot 0 (warm timings; the first one above is cold)
    for rep in 0..num("--pf-reps", 0) {
        m.reset_slot(0)?;
        let t = Instant::now();
        let lg2 = prefill(&mut m, 0, &ids, chunk)?;
        let pt = t.elapsed().as_secs_f64();
        let same = lg2.iter().zip(&lg).all(|(x, y)| x.to_bits() == y.to_bits());
        println!("prefill-rep {rep} {} tokens in {:.4} s ({:.1} tok/s){}", ids.len(), pt, ids.len() as f64 / pt,
            if same { "" } else { " LOGITS DIFFER" });
    }
    if let Some(f) = get("--logits") {
        std::fs::write(&f, lg.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    if let Some(c2) = get("--chunk-check").and_then(|v| v.parse::<usize>().ok()) {
        let lg2 = prefill(&mut m, 1, &ids, c2)?;
        let same = lg.iter().zip(&lg2).all(|(a, b)| a.to_bits() == b.to_bits());
        let md = lg.iter().zip(&lg2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("chunk-check: chunk {chunk} vs {c2}: {} (max |diff| {md:e})", if same { "BIT-EQUAL" } else { "DIFFERENT" });
        m.reset_slot(1)?;
    }
    // Q4_IDS=1 (default): greedy ids from the device argmax (no logits copy); verify-check below uses host argmax
    let ids_mode = std::env::var("Q4_IDS").map(|v| v != "0").unwrap_or(true);
    let mut out = vec![argmax(&lg)];
    let t = Instant::now();
    for _ in 1..ngen {
        if ids_mode {
            let id = m.forward_ids(&[(0, &[*out.last().unwrap()], false)], &[0])?;
            out.push(id[0]);
        } else {
            let lg = m.forward(&[(0, &[*out.last().unwrap()])], &[0])?;
            out.push(argmax(&lg));
        }
    }
    let dt = t.elapsed().as_secs_f64();
    if let Some(p) = m.prof.as_mut() {
        let tot: f64 = p.values().map(|v| v.0).sum();
        let line: Vec<String> = p.iter().map(|(k, v)| format!("{k} {:.2} ms", 1e3 * v.0 / (ngen.max(2) - 1) as f64)).collect();
        println!("prof decode per token ({:.2} ms): {}", 1e3 * tot / (ngen.max(2) - 1) as f64, line.join(", "));
        let (zg, zf) = fe_cuda::zero_grid_launches();
        println!("prof zero-grid launches skipped: {zg}{}", zf.map(|n| format!(" (first: {n})")).unwrap_or_default());
        p.clear();
    }
    println!("greedy {} tokens: {:?}", out.len(), out);
    println!("decode {:.2} tok/s (engine)", (ngen.max(2) - 1) as f64 / dt);
    if has("--verify-check") && out.len() >= 6 {
        // slot 1: prefill, then verify [out0 out1 out2 out3 X] (X wrong): the 5 logit rows must equal plain decode's,
        // commit 4, then plain-decode the rest: tokens must equal `out`
        m.reset_slot(1)?;
        let lg0 = prefill(&mut m, 1, &ids, chunk)?;
        let mut dec_logits = vec![lg0];
        m.reset_slot(2)?;
        prefill(&mut m, 2, &ids, chunk)?;
        for i in 0..5 {
            let t = if i < 4 { out[i] } else { 7 };
            dec_logits.push(m.forward(&[(2, &[t])], &[0])?);
        }
        let v: Vec<u32> = vec![out[0], out[1], out[2], out[3], 7];
        let lr: Vec<usize> = (0..5).collect();
        let vl = m.forward_v(&[(1, &v, true)], &lr)?;
        let vocab = m.c.vocab;
        let mut same = true;
        for r in 0..5 {
            let a = &vl[r * vocab..(r + 1) * vocab];
            let b = &dec_logits[r + 1];
            same &= a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        }
        m.commit(1, 4)?;
        let mut o2 = out[..4].to_vec();
        let mut lg = vl[3 * vocab..4 * vocab].to_vec();
        while o2.len() < out.len() {
            let t = argmax(&lg);
            o2.push(t);
            lg = m.forward(&[(1, &[t])], &[0])?;
        }
        println!("verify-check: verify logits {} decode logits; after commit 4: tokens {}",
            if same { "BIT-EQUAL to" } else { "DIFFERENT from" }, if o2 == out { "EQUAL" } else { "DIFFERENT" });
        m.reset_slot(1)?;
        m.reset_slot(2)?;
    }
    if let Some(k) = get("--spec").and_then(|v| v.parse::<usize>().ok()) {
        // MTP speculative greedy decode on slot 0: tokens must equal plain greedy `out`
        m.reset_slot(0)?;
        let lg = prefill(&mut m, 0, &ids, chunk)?;
        let mut t = argmax(&lg);
        let mut so = vec![t];
        let (mut cycles, mut acc_tot) = (0usize, 0usize);
        let vocab = m.c.vocab;
        let ts = Instant::now();
        while so.len() < out.len() {
            let drafts = if ids_mode { m.mtp_draft_ids(&[(0, t)], k)?.remove(0) } else { m.mtp_draft(&[(0, t)], k)?.remove(0).0 };
            let mut v = vec![t];
            v.extend_from_slice(&drafts);
            let lr: Vec<usize> = (0..v.len()).collect();
            let am: Vec<u32> = if ids_mode {
                m.forward_ids(&[(0, &v, true)], &lr)?
            } else {
                let vl = m.forward_v(&[(0, &v, true)], &lr)?;
                (0..v.len()).map(|r| argmax(&vl[r * vocab..(r + 1) * vocab])).collect()
            };
            let mut na = 1;
            let mut nt = am[0];
            while na < v.len() && nt == v[na] {
                nt = am[na];
                na += 1;
            }
            m.commit(0, na)?;
            for j in 1..na {
                so.push(v[j]);
            }
            so.push(nt);
            t = nt;
            cycles += 1;
            acc_tot += na;
        }
        so.truncate(out.len());
        let dt = ts.elapsed().as_secs_f64();
        println!("spec-check (MTP k={k}): tokens {}; accept length {:.2} tokens/cycle over {cycles} cycles; {:.2} tok/s (engine)",
            if so == out { "EQUAL to plain greedy" } else { "DIFFERENT" }, acc_tot as f64 / cycles.max(1) as f64,
            so.len() as f64 / dt);
        if so != out {
            println!("  spec: {:?}", so);
        }
    }
    // --dgraph-check (with --dflash): drafts of every item count and two slot orders, drafter graphs off (eager)
    // against on, three calls each on (first sighting eager, capture, replay; the replays see other inputs than the
    // capture), then the draft step's time off and on
    if has("--dgraph-check") && m.has_dflash() {
        let mut cur = vec![];
        for s in 0..m.slots {
            m.reset_slot(s)?;
            let lg = prefill(&mut m, s, &ids[..ids.len() - 3 * s], chunk)?;
            cur.push(argmax(&lg));
        }
        let mut sets: Vec<Vec<(usize, u32)>> = vec![];
        for ni in 1..=m.slots {
            sets.push((0..ni).map(|s| (s, cur[s])).collect());
            sets.push((0..ni).map(|s| (m.slots - 1 - s, cur[m.slots - 1 - s])).collect());
        }
        m.dflash_graphs(false);
        m.dflash_qkv1(false);
        let want: Vec<Vec<Vec<u32>>> = sets.iter().map(|it| m.dflash_draft(it)).collect::<Result<_>>()?;
        let (mut calls, mut bad) = (0, 0);
        // (graphs, one-launch qkv, rounds): the fused form eager, then graphed in both forms (eager, capture, replays)
        for (gon, q1, rounds) in [(false, true, 1), (true, false, 3), (true, true, 3)] {
            m.dflash_graphs(gon);
            m.dflash_qkv1(q1);
            for _ in 0..rounds {
                for (it, w) in sets.iter().zip(&want) {
                    calls += 1;
                    if m.dflash_draft(it)? != *w {
                        bad += 1;
                        println!("dgraph-check: graphs {gon} qkv1 {q1} items {:?} DIFFERENT",
                            it.iter().map(|x| x.0).collect::<Vec<_>>());
                    }
                }
            }
        }
        println!("dgraph-check: {calls} draft calls (graphs / one-launch qkv, {} item sets): {}", sets.len(),
            if bad == 0 { "drafts EQUAL to eager".to_string() } else { format!("{bad} DIFFERENT") });
        // the context write in the fused form: slot 0 re-prefilled with qkv1 on, then its drafts against the eager ones
        m.dflash_graphs(false);
        m.reset_slot(0)?;
        prefill(&mut m, 0, &ids, chunk)?;
        let c1 = m.dflash_draft(&sets[0])? == want[0];
        println!("dgraph-check: context written with one-launch qkv, slot 0 drafts: {}", if c1 { "EQUAL" } else { "DIFFERENT" });
        m.dflash_qkv1(std::env::var("Q4_DFLASH_QKV").map(|v| v != "0").unwrap_or(true));
        let mut line = String::from("dgraph-check: draft step ms, graphs off / on:");
        for ni in 1..=m.slots {
            let it = &sets[2 * (ni - 1)];
            let mut ms = [0.0f64; 2];
            for on in [false, true, true, false] {
                m.dflash_graphs(on);
                let t = Instant::now();
                for _ in 0..40 {
                    m.dflash_draft(it)?;
                }
                ms[on as usize] += t.elapsed().as_secs_f64() * 1e3 / 80.0;
            }
            line += &format!(" {ni} items {:.3} / {:.3};", ms[0], ms[1]);
        }
        println!("{line}");
        m.dflash_graphs(true);
    }
    if let Some(k) = get("--step-bench").and_then(|v| v.parse::<usize>().ok()) {
        // one batched verify step: every slot a verify item of k rows (the server's N-lane step), timed, with a
        // Q4_GDN_SEG 0 / 1 bit check (verify and plain decode rows)
        let iters = num("--iters", 20);
        let set = |v: &str| unsafe { std::env::set_var("Q4_GDN_SEG", v) };
        let prof = m.prof.take();
        let mut plain = vec![];
        for seg in ["0", "1"] {
            set(seg);
            for s in 0..m.slots {
                m.reset_slot(s)?;
            }
            let mut cur = vec![];
            for s in 0..m.slots {
                let lg = prefill(&mut m, s, &ids[..ids.len() - s], chunk)?;
                cur.push(argmax(&lg));
            }
            let mut lgs = vec![];
            for _ in 0..3 {
                let items: Vec<(usize, Vec<u32>)> = (0..m.slots).map(|s| (s, vec![cur[s]])).collect();
                let it: Vec<(usize, &[u32])> = items.iter().map(|(s, v)| (*s, &v[..])).collect();
                let lr: Vec<usize> = (0..m.slots).collect();
                let lg = m.forward(&it, &lr)?;
                for s in 0..m.slots {
                    cur[s] = argmax(&lg[s * m.c.vocab..(s + 1) * m.c.vocab]);
                }
                lgs.push(lg);
            }
            plain.push((cur.clone(), lgs));
        }
        let cur = plain[1].0.clone();
        let same_plain = plain[0].1.iter().flatten().zip(plain[1].1.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits());
        println!("step-bench: plain decode {} slots x 3 steps, Q4_GDN_SEG 0 vs 1: {}", m.slots, if same_plain { "BIT-EQUAL" } else { "DIFFERENT" });
        let items: Vec<(usize, Vec<u32>)> = (0..m.slots)
            .map(|s| (s, (0..k).map(|j| if j == 0 { cur[s] } else { ids[(j * 7 + s) % ids.len()] }).collect())).collect();
        let it: Vec<(usize, &[u32], bool)> = items.iter().map(|(s, v)| (*s, &v[..], true)).collect();
        let lr: Vec<usize> = (0..m.slots * k).collect();
        set("0");
        let a0 = m.forward_v(&it, &lr)?;
        set("1");
        let a1 = m.forward_v(&it, &lr)?;
        let same = a0.iter().zip(&a1).all(|(x, y)| x.to_bits() == y.to_bits());
        println!("step-bench: verify {} slots x {k} rows, Q4_GDN_SEG 0 vs 1: {}", m.slots, if same { "BIT-EQUAL" } else { "DIFFERENT" });
        let mut res: Vec<(&str, Vec<f64>)> = vec![];
        for seg in ["0", "1", "1", "0"] {
            set(seg);
            for _ in 0..3 {
                m.forward_ids(&it, &lr)?;
            }
            let mut v = vec![];
            for _ in 0..iters {
                let t = Instant::now();
                m.forward_ids(&it, &lr)?;
                v.push(1e3 * t.elapsed().as_secs_f64());
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("step-bench: Q4_GDN_SEG={seg} verify step {} x {k} rows: median {:.2} ms (min {:.2} max {:.2})", m.slots,
                v[v.len() / 2], v[0], v[v.len() - 1]);
            res.push((seg, v));
        }
        if let Some(mut p) = prof {
            p.clear();
            m.prof = Some(p);
            for _ in 0..iters {
                m.forward_ids(&it, &lr)?;
            }
            let p = m.prof.as_ref().unwrap();
            let tot: f64 = p.values().map(|v| v.0).sum();
            let line: Vec<String> = p.iter().map(|(k, v)| format!("{k} {:.2} ms", 1e3 * v.0 / iters as f64)).collect();
            println!("step-bench: prof per step ({:.2} ms, synced sections): {}", 1e3 * tot / iters as f64, line.join(", "));
            m.prof = None;
        }
        // commit: per slot vs commit_many (Q4_GDN_SEG=1 forward both), logits of the following verify steps
        set("1");
        let vocab = m.c.vocab;
        let mut outs = vec![];
        for many in [false, true] {
            for s in 0..m.slots {
                m.reset_slot(s)?;
            }
            let mut cur = vec![];
            for s in 0..m.slots {
                let lg = prefill(&mut m, s, &ids[..ids.len() - s], chunk)?;
                cur.push(argmax(&lg));
            }
            let (mut lgs, mut tc) = (vec![], vec![]);
            for step in 0..6 {
                let items: Vec<(usize, Vec<u32>)> = (0..m.slots)
                    .map(|s| (s, (0..k).map(|j| if j == 0 { cur[s] } else { ids[(j * 7 + s + step) % ids.len()] }).collect())).collect();
                let it: Vec<(usize, &[u32], bool)> = items.iter().map(|(s, v)| (*s, &v[..], true)).collect();
                let lg = m.forward_v(&it, &lr)?;
                let keep: Vec<(usize, usize)> = (0..m.slots).map(|s| (s, 1 + (s + step) % k)).collect();
                let t = Instant::now();
                if many {
                    m.commit_many(&keep)?;
                } else {
                    for &(s, n) in &keep {
                        m.commit(s, n)?;
                    }
                }
                tc.push(format!("{:.2}", 1e3 * t.elapsed().as_secs_f64()));
                for s in 0..m.slots {
                    let r = s * k + keep[s].1 - 1;
                    cur[s] = argmax(&lg[r * vocab..(r + 1) * vocab]);
                }
                lgs.push(lg);
                if m.has_dflash() {
                    // the drafter's context after commit (dfl_commit): its drafts from every slot
                    let it2: Vec<(usize, u32)> = (0..m.slots).map(|s| (s, cur[s])).collect();
                    let dr = m.dflash_draft(&it2)?;
                    if step == 5 {
                        println!("step-bench: {} drafts after step 6: {:?}", if many { "commit_many" } else { "per slot" }, dr);
                    }
                    lgs.push(dr.iter().flatten().map(|&t| t as f32).collect());
                }
            }
            println!("step-bench: commit {} slots, {}: ms per step {:?}", m.slots, if many { "commit_many" } else { "per slot" }, tc);
            outs.push(lgs);
        }
        let same_c = outs[0].iter().flatten().zip(outs[1].iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits());
        println!("step-bench: 6 verify + commit steps, commit_many vs per-slot commit: {}", if same_c { "BIT-EQUAL" } else { "DIFFERENT" });
    }
    if has("--snap-check") {
        // the cut on the 32-row grid (prompt-kind GDN chunks): a snapshot at k, the rest read after the restore
        let k = ((ids.len() / 2) / 32 * 32).max(32).min(ids.len() - 1);
        let greedy = |m: &mut Model, slot: usize, first: u32| -> Result<Vec<u32>> {
            let mut o = vec![first];
            for _ in 1..ngen {
                let id = m.forward_ids(&[(slot, &[*o.last().unwrap()], false)], &[0])?;
                o.push(id[0]);
            }
            Ok(o)
        };
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for s in 1..3 {
            m.reset_slot(s)?;
        }
        prefill(&mut m, 1, &ids[..k], chunk)?;
        let sn = m.snap_save(1)?;
        // run on past the snapshot (the states it must undo), then back
        let lj = prefill(&mut m, 1, &ids[k..], chunk)?;
        greedy(&mut m, 1, argmax(&lj))?;
        m.snap_restore(1, &sn)?;
        let l1 = prefill(&mut m, 1, &ids[k..], chunk)?;
        let o1 = greedy(&mut m, 1, argmax(&l1))?;
        let ok1 = bits(&l1, &lg) && o1 == out;
        // park the conversation at the snapshot, drop the slot, continue it on slot 2
        let pk = m.park(1, &sn)?;
        m.reset_slot(1)?;
        m.unpark(2, &pk)?;
        let l2 = prefill(&mut m, 2, &ids[k..], chunk)?;
        let o2 = greedy(&mut m, 2, argmax(&l2))?;
        let ok2 = bits(&l2, &lg) && o2 == out;
        println!("snap-check: snapshot at {k} of {} ({:.1} MB), restore {}, park ({:.1} MB) + unpark on another slot {}", ids.len(),
            sn.bytes() as f64 / 1e6, if ok1 { "EQUAL" } else { "DIFFERENT" }, pk.bytes() as f64 / 1e6, if ok2 { "EQUAL" } else { "DIFFERENT" });
        if !ok1 || !ok2 {
            println!("  restore: {:?}\n  park:    {:?}", o1, o2);
        }
        for s in 1..3 {
            m.reset_slot(s)?;
        }
    }
    if has("--slots-check") {
        for s in 0..m.slots {
            m.reset_slot(s)?;
        }
        // prefill each slot alone, then decode all slots in one step each
        let mut cur = vec![];
        for s in 0..m.slots {
            let lg = prefill(&mut m, s, &ids, chunk)?;
            cur.push(argmax(&lg));
        }
        let mut outs: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
        for _ in 1..ngen {
            let items: Vec<(usize, Vec<u32>)> = (0..m.slots).map(|s| (s, vec![*outs[s].last().unwrap()])).collect();
            let it: Vec<(usize, &[u32])> = items.iter().map(|(s, v)| (*s, &v[..])).collect();
            let lr: Vec<usize> = (0..m.slots).collect();
            let lg = m.forward(&it, &lr)?;
            for s in 0..m.slots {
                outs[s].push(argmax(&lg[s * m.c.vocab..(s + 1) * m.c.vocab]));
            }
        }
        let ok = outs.iter().all(|o| *o == out);
        println!("slots-check: {} slots batched decode {}", m.slots, if ok { "EQUAL to slot 0 alone" } else { "DIFFERENT" });
        if !ok {
            for (s, o) in outs.iter().enumerate() {
                println!("  slot {s}: {:?}", o);
            }
        }
    }
    Ok(())
}
