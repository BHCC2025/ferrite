//! Greedy generation with the model's draft head (one or two ranks), checked against plain greedy decode: the prompt as one
//! forward (taps on), then per pass the head drafts block - 1 tokens after the anchor, the target verifies [anchor, drafts]
//! as speculative rows, the longest prefix that equals the target's own picks is kept (`Model::rollback`) and the target's
//! pick after it is the next anchor. With --check, the same prompt is then decoded plainly (one row a step) and every token
//! must be identical. Prints accepted drafts per pass and the timings.
//!
//! With --dec the plain decode of --check runs through the decode path (Model::enable_dec; taps off), so draft on == off
//! also compares the spec rows (reference decode family) with the decode path's bits, and plain tok/s is the decode path's.
//!
//! inks-spec --prompt TEXT [--chat] [--n 128] [--pack DIR] [--fold FILE] [--dec-verify] [--check [--dec]] [--rank R --world 2 --fabric HOST:PORT]
use anyhow::{bail, ensure, Context, Result};
use fe_inks::draft::Draft;
use fe_inks::model::{open, Model};
use fe_inks::weights::Loader;
use std::path::PathBuf;

/// Rank 0's plan code on every rank (one-word all-gather on eng.s).
fn rank0_code(m: &Model, code: u32, xu: &fe_cuda::DeviceBuffer<u32>) -> Result<u32> {
    let Some(f) = m.fab.as_ref() else { return Ok(code) };
    let s = &m.eng.s;
    unsafe { s.memcpy_htod(xu.ptr(), &[code])? };
    f.all_gather(s, xu.ptr(), xu.ptr().add::<u32>(1), 1, fe_fabric::DataType::I32)?;
    s.sync()?;
    let mut v = [0u32; 3];
    fe_cuda::memcpy_dtoh(&mut v, xu.ptr())?;
    Ok(v[1])
}

fn main() -> Result<()> {
    let mut pack = fe_inks::model_dir();
    let mut prompt = String::from("The capital of France is");
    let mut chat = false;
    let mut n_gen = 128usize;
    let mut fold: Option<PathBuf> = None;
    let mut check = false;
    let mut dec = false;
    let mut dec_verify = false;
    let (mut rank, mut world, mut fab_addr) = (0usize, 1usize, std::env::var("INKS_FABRIC").unwrap_or_default());
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--pack" => pack = a.next().context("--pack")?.into(),
            "--prompt" => prompt = a.next().context("--prompt")?,
            "--chat" => chat = true,
            "--n" => n_gen = a.next().context("--n")?.parse()?,
            "--fold" => fold = Some(a.next().context("--fold")?.into()),
            "--check" => check = true,
            "--dec" => dec = true,
            "--dec-verify" => dec_verify = true,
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
    let ids: Vec<u32> = tok.encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
    let p = ids.len();
    let (c, st) = open(&pack)?;
    let ld = Loader::new(&c, &st, rank, world)?;
    let ctx = fe_cuda::Context::new(0)?;
    let fab = if world > 1 { Some(fe_fabric::Fabric::connect(rank as u32, &fe_inks::fabric_addr(&fab_addr)?)?) } else { None };
    let blocks_n = fe_exl3::linear::default_blocks(ctx.sm_count()? as u32);
    let bs = c.mtp.block_size;
    let ctx_n = p + n_gen + bs + 1;
    let mut m = Model::load(&ld, fab, p.max(bs), ctx_n, blocks_n)?;
    m.enable_taps()?;
    if dec_verify {
        // the decode path for the verify rows (Model::forward_spec routes there) and the plain rows, taps recorded there
        m.enable_dec(c.mtp.block_size)?;
    }
    let t0 = std::time::Instant::now();
    let mut dr = Draft::load(&m.target(), ctx_n, fold.as_deref())?;
    if rank == 0 {
        eprintln!("draft head loaded in {:.1} s", t0.elapsed().as_secs_f64());
    }
    let (d, nt) = (c.text.hidden, c.mtp.taps.len());
    let row_taps = |m: &Model, r: usize| m.taps.as_ref().unwrap().buf.ptr().add::<u16>(r * nt * d);
    // prompt
    m.reset()?;
    dr.reset();
    m.forward(&ids)?;
    let mut anchor = m.argmax(p - 1)?;
    dr.extend(&m.target(), row_taps(&m, 0), p, 0)?;
    let mut out = vec![anchor];
    let (mut passes, mut acc_sum, mut hist) = (0usize, 0usize, vec![0usize; bs]);
    let (mut t_draft, mut t_verify) = (0f64, 0f64);
    // the lane's drafting policy (fe_inks::spec): d a pass and suspension; INKS_DRAFT_FIXED=7 gives the fixed 7-draft passes
    // seeded from the decode path's verify cost (inks-wp9 54c6557, 2 ranks, short context: 30.6 + 5.4 d ms) plus ~16 ms of draft
    let mut pol = fe_inks::spec::Policy::new(bs - 1, 30.2, (46.6, 5.4));
    let xu = fe_cuda::DeviceBuffer::<u32>::alloc(3)?;
    // taps of plainly decoded tokens, staged and added to the draft context in one extend before the next verify pass (as
    // Mini does): a plain row costs a plain token, not a token plus a 1-row extend
    const STAGE: usize = 64;
    let stage = fe_cuda::DeviceBuffer::<u16>::alloc(STAGE * nt * d)?;
    let mut staged = 0usize;
    let mut last_ptr = row_taps(&m, p - 1);
    let log = std::env::var("INKS_SPEC_LOG").is_ok_and(|v| v == "1");
    let mut plain_steps = 0usize;
    let tg = std::time::Instant::now();
    while out.len() < n_gen {
        let t1 = std::time::Instant::now();
        // rank 0 decides every pass (plain or verify, d) and every plain stretch; the other rank runs its plan
        let plan = pol.agreed(m.lane_pos[0], |c| rank0_code(&m, c, &xu))?;
        if log {
            eprintln!("rank {rank} pass at {}: {plan:?}", m.lane_pos[0]);
        }
        match plan {
            fe_inks::spec::Plan::Plain { n } => {
                // a stretch of plain rows (taps on), no exchange inside it; their taps are staged for the draft context
                let mut tp = t1;
                for _ in 0..n {
                    if out.len() >= n_gen {
                        break;
                    }
                    if staged == STAGE {
                        dr.extend(&m.target(), stage.ptr(), staged, dr.ctx_len)?;
                        staged = 0;
                    }
                    m.forward(&[anchor])?;
                    let pick = m.argmax(0)?;
                    m.eng.s.memcpy_dtod(stage.ptr().add::<u16>(staged * nt * d), row_taps(&m, 0), nt * d * 2)?;
                    last_ptr = stage.ptr().add::<u16>(staged * nt * d);
                    staged += 1;
                    out.push(pick);
                    anchor = pick;
                    plain_steps += 1;
                    pol.after_plain(tp.elapsed().as_secs_f64() * 1e3);
                    tp = std::time::Instant::now();
                }
            }
            fe_inks::spec::Plan::Spec { d: nd, explore } => {
                if staged > 0 {
                    dr.extend(&m.target(), stage.ptr(), staged, dr.ctx_len)?;
                    staged = 0;
                }
                let drafts = dr.draft_n(&m.target(), anchor, last_ptr, nd)?;
                let t2 = std::time::Instant::now();
                let mut rows = vec![anchor];
                rows.extend_from_slice(&drafts);
                m.forward_spec(&rows)?;
                let mut k = 0;
                let mut pick = m.argmax(0)?;
                while k < drafts.len() && drafts[k] == pick {
                    k += 1;
                    pick = m.argmax(k)?;
                }
                m.rollback(k + 1)?;
                // the committed rows (anchor + k drafts) extend the draft context; the last of them feeds f_rnn
                dr.extend(&m.target(), row_taps(&m, 0), k + 1, dr.ctx_len)?;
                last_ptr = row_taps(&m, k);
                out.extend_from_slice(&drafts[..k]);
                out.push(pick);
                anchor = pick;
                t_draft += (t2 - t1).as_secs_f64();
                t_verify += t2.elapsed().as_secs_f64();
                passes += 1;
                acc_sum += k;
                hist[k] += 1;
                pol.after_spec(nd, k, t1.elapsed().as_secs_f64() * 1e3, explore);
            }
        }
    }
    let gen_s = tg.elapsed().as_secs_f64();
    out.truncate(n_gen);
    if rank == 0 {
        println!("{}", tok.decode(&out, false).map_err(|e| anyhow::anyhow!("decode: {e}"))?);
        println!(
            "spec: {} tokens: {passes} verify passes (mean accepted drafts {:.3}, {:.3} tokens a pass, hist {hist:?}) + {plain_steps} plain rows, {} suspensions; {:.1} tok/s; draft {:.1} ms, verify+commit {:.1} ms a pass; cost fit a + b d = {:.1} + {:.2} d ms, plain {:.1} ms",
            out.len(), acc_sum as f64 / passes.max(1) as f64, (acc_sum + passes) as f64 / passes.max(1) as f64, pol.stats.suspensions,
            out.len() as f64 / gen_s, 1e3 * t_draft / passes.max(1) as f64, 1e3 * t_verify / passes.max(1) as f64, pol.cost_model().0,
            pol.cost_model().1, pol.plain_ms
        );
    }
    if check {
        if dec {
            m.taps = None;
            m.enable_dec(1)?;
        }
        m.reset()?;
        m.forward(&ids)?;
        let mut plain = vec![m.argmax(p - 1)?];
        let tp = std::time::Instant::now();
        while plain.len() < n_gen {
            m.forward(&[*plain.last().unwrap()])?;
            plain.push(m.argmax(0)?);
        }
        let ps = tp.elapsed().as_secs_f64();
        let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
        if rank == 0 {
            println!("plain: {:.1} tok/s; draft on == off: {}", plain.len() as f64 / ps,
                if same == n_gen { "IDENTICAL".to_string() } else { format!("DIFFER at token {same}") });
        }
        ensure!(same == n_gen, "drafted output differs from plain decode at token {same}");
    }
    Ok(())
}
