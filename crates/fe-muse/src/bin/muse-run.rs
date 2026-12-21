//! muse-run: load the model on the visible card, run a prompt (ids JSON {"ids": [..]}) and dump what kl.py reads.
//!
//!   muse-run --model DIR --ids prompts/code.ids.json --out DIR [--gen 32] [--ctx 65536] [--full-max 1024]
//!   muse-run --model DIR --ids A.json,B.json --outs DA,DB ...   (several prompts, one load)
//!
//! logits.safetensors: ids, top_ids / top_vals [T,64], lse [T] (+ logits [T,V] when T <= full-max);
//! decode.safetensors: gen_ids [G] (greedy; gen_ids[0] = argmax of the last prompt row), top_ids / top_vals / lse of
//! the G - 1 decode steps (one row each, the decode kernels).
//!
//! Tensor parallel: crates/fe-musetp's muse-tprun is this program with the model loaded as TP rank 0 (`run` with its
//! loader; the model calls are the `tp_*` ones, the plain calls on one card).
//!
//! --dflash DIR: the DFlash2 drafter too (MUSE_DFLASH_TAPS after|before, MUSE_DFLASH_EMBNORM 1|0): after the plain
//! greedy decode the prompt is run again and decoded with drafts verified by the target (16-row verify forwards);
//! the tokens must equal the plain ones. dflash.safetensors: the first block's drafts, final hidden rows, top-16.
use anyhow::{Context as _, Result};
use fe_muse::engine::{Model, VOCAB};
use fe_muse::st::{T, save};
use std::path::PathBuf;

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn top64(row: &[f32]) -> (Vec<i32>, Vec<f32>, f32) {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.select_nth_unstable_by(63, |&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    let mut t: Vec<usize> = idx[..64].to_vec();
    t.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + row.iter().map(|&x| ((x as f64) - m).exp()).sum::<f64>().ln();
    (t.iter().map(|&i| i as i32).collect(), t.iter().map(|&i| row[i]).collect(), lse as f32)
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run(|dir, ctx| Model::load(dir, 1, ctx, None))
}

/// muse-run with `load` (checkpoint, context) making the model of one slot.
pub fn run(load: impl FnOnce(&std::path::Path, usize) -> Result<Model>) -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(arg(&a, "--model").context("--model")?);
    let ids_files: Vec<String> = arg(&a, "--ids").context("--ids")?.split(',').map(|s| s.to_string()).collect();
    let outs: Vec<String> = arg(&a, "--outs").or(arg(&a, "--out")).context("--out")?.split(',').map(|s| s.to_string()).collect();
    anyhow::ensure!(ids_files.len() == outs.len(), "--ids and --outs differ in length");
    let ngen: usize = arg(&a, "--gen").map(|v| v.parse().unwrap()).unwrap_or(32);
    let ctx: usize = arg(&a, "--ctx").map(|v| v.parse().unwrap()).unwrap_or(65536);
    let full_max: usize = arg(&a, "--full-max").map(|v| v.parse().unwrap()).unwrap_or(1024);
    let _cu = fe_cuda::Context::new(0)?;
    let mut m = load(dir.as_path(), ctx)?;
    let dfl = arg(&a, "--dflash").map(PathBuf::from);
    if let Some(dd) = &dfl {
        let (taps, en) = fe_muse::dflash::env_conv();
        m.load_dflash(dd, taps, en)?;
    }
    for (f, o) in ids_files.iter().zip(&outs) {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(f)?)?;
        let ids: Vec<u32> = v["ids"].as_array().context("ids")?.iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let tn = ids.len();
        let out = PathBuf::from(o);
        std::fs::create_dir_all(&out)?;
        m.tp_reset_slot(0)?;
        let t0 = std::time::Instant::now();
        // MUSE_RUN_LAST=1: logits of the last prompt row only (long prompts: all rows would not fit in host memory)
        let last_only = std::env::var_os("MUSE_RUN_LAST").is_some();
        let all: Vec<usize> = if last_only { vec![tn - 1] } else { (0..tn).collect() };
        let lr = all.len();
        m.taps = (tn <= full_max).then(Default::default);
        if std::env::var_os("MUSE_STAGE").is_some() {
            m.stage = Some(vec![]);
        }
        let (am, lg) = m.tp_prefill(0, &ids, &all, &[])?;
        let t_pf = t0.elapsed().as_secs_f64();
        let mut nan = 0usize;
        let (mut ti, mut tv, mut ls) = (vec![], vec![], vec![]);
        for r in 0..lr {
            let row = &lg[r * VOCAB..(r + 1) * VOCAB];
            nan += row.iter().filter(|x| !x.is_finite()).count();
            let (i, v, l) = top64(row);
            ti.extend(i);
            tv.extend(v);
            ls.push(l);
        }
        let idsi: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        let mut ts = vec![("ids", T::I32(&idsi, vec![tn])), ("top_ids", T::I32(&ti, vec![lr, 64])),
            ("top_vals", T::F32(&tv, vec![lr, 64])), ("lse", T::F32(&ls, vec![lr]))];
        if tn <= full_max && !last_only {
            ts.push(("logits", T::F32(&lg, vec![tn, VOCAB])));
        }
        save(&out.join("logits.safetensors"), &ts)?;
        if let Some(stg) = m.stage.take().filter(|v| !v.is_empty()) {
            let tt: Vec<(&str, T)> = stg.iter().map(|(k, v)| (k.as_str(), T::F32(v, vec![v.len()]))).collect();
            save(&out.join("stage.safetensors"), &tt)?;
        }
        if let Some(taps) = m.taps.take() {
            let tp: Vec<i32> = (0..tn as i32).collect();
            let names: Vec<String> = taps.keys().map(|l| format!("layer{l}")).collect();
            let mut tt = vec![("tap_positions", T::I32(&tp, vec![tn]))];
            for ((_, v), nm) in taps.iter().zip(&names) {
                tt.push((nm.as_str(), T::F32(v, vec![tn, fe_muse::engine::D])));
            }
            save(&out.join("taps.safetensors"), &tt)?;
        }
        drop(lg);
        // greedy decode on the decode kernels
        let mut g = vec![*am.last().unwrap()];
        let (mut di, mut dv, mut dl) = (vec![], vec![], vec![]);
        let t1 = std::time::Instant::now();
        while g.len() < ngen {
            let last = *g.last().unwrap();
            let (a1, l1) = m.tp_step(&[(0, &[last])], &[0], &[true])?;
            m.tp_commit_rows(0, 1)?;
            let (i, v, l) = top64(&l1);
            di.extend(i);
            dv.extend(v);
            dl.push(l);
            g.push(a1[0]);
        }
        let t_dec = t1.elapsed().as_secs_f64();
        let gi: Vec<i32> = g.iter().map(|&x| x as i32).collect();
        let nd = dl.len();
        if ngen > 0 {
            save(&out.join("decode.safetensors"), &[("gen_ids", T::I32(&gi, vec![gi.len()])), ("top_ids", T::I32(&di, vec![nd, 64])),
                ("top_vals", T::F32(&dv, vec![nd, 64])), ("lse", T::F32(&dl, vec![nd]))])?;
        }
        let mut meta = serde_json::json!({"n_tokens": tn, "prefill_s": t_pf, "decode_s": t_dec, "gen": g, "nonfinite": nan});
        if dfl.is_some() && ngen > 1 {
            m.tp_reset_slot(0)?;
            let (am2, _) = m.tp_prefill(0, &ids, &[tn - 1], &[])?;
            let mut sg = vec![am2[0]];
            let (mut steps, mut acc_tot) = (0usize, 0usize);
            let mut accs = vec![];
            let t2 = std::time::Instant::now();
            while sg.len() < ngen {
                let anchor = *sg.last().unwrap();
                let dr = m.dflash_draft(&[(0, anchor)])?.remove(0);
                if steps == 0 {
                    let (h, v, c) = m.dflash_debug(1)?;
                    let dri: Vec<i32> = dr.iter().map(|&x| x as i32).collect();
                    let ci: Vec<i32> = c.iter().map(|&x| x as i32).collect();
                    save(&out.join("dflash.safetensors"), &[("drafts", T::I32(&dri, vec![dri.len()])),
                        ("hf", T::F32(&h, vec![16, fe_muse::engine::D])), ("vals", T::F32(&v, vec![15, 16])),
                        ("cand", T::I32(&ci, vec![15, 16]))])?;
                }
                let mut rows = vec![anchor];
                rows.extend_from_slice(&dr);
                let lr: Vec<usize> = (0..rows.len()).collect();
                let (a1, _) = m.tp_step(&[(0, &rows)], &lr, &[])?;
                let mut j = 0;
                while j < dr.len() && dr[j] == a1[j] {
                    j += 1;
                }
                m.tp_commit_rows(0, j + 1)?;
                sg.extend_from_slice(&dr[..j]);
                sg.push(a1[j]);
                steps += 1;
                acc_tot += j;
                accs.push(j);
            }
            let t_sp = t2.elapsed().as_secs_f64();
            sg.truncate(ngen);
            let same = sg == g;
            let first_diff = sg.iter().zip(&g).position(|(x, y)| x != y);
            eprintln!("muse-run {f}: DFlash2 {steps} steps, mean accepted {:.2} ({:.2} tokens a step), {:.1} tok/s, tokens equal to plain greedy: {same}{}; accepted {:?}",
                acc_tot as f64 / steps as f64, sg.len() as f64 / steps as f64, sg.len() as f64 / t_sp,
                first_diff.map_or(String::new(), |i| format!(" (first difference at {i})")), &accs[..accs.len().min(40)]);
            meta["dflash"] = serde_json::json!({"steps": steps, "accepted": accs, "same": same, "spec_s": t_sp, "gen": sg});
        }
        std::fs::write(out.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
        eprintln!("muse-run {f}: T={tn} prefill {t_pf:.2} s ({:.0} tok/s), {} decode steps {t_dec:.2} s ({:.1} tok/s), nonfinite {nan}, gen {:?}",
            tn as f64 / t_pf, nd, nd as f64 / t_dec.max(1e-9), &g[..g.len().min(16)]);
    }
    m.tp_stop()?;
    Ok(())
}
