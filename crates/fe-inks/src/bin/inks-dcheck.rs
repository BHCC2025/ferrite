//! Decode-row check on one GPU: the first --layers layers of one rank's slices (no fabric: every partial sum stays
//! this rank's, the same in both paths). Each of --lanes lanes gets its own prompt (different lengths) through the
//! reference engine (prompt family), then --steps decode steps run twice: each lane's row alone through
//! `Engine::layer_segs` (the reference decode family), and all lanes' rows in one `dec::Dec` step (its CUDA graph with
//! --graph). Every layer output of every row (without --graph; the last layer's with it) and every lane's K / V caches
//! must be bitwise equal. --mixed: the reference row of lane 0 at step 0 runs in one pass beside a 100-row prefill
//! segment of an extra lane (the per-segment families), so it must equal the decode path too. Prints the step times
//! of both; --bench N times N more graph steps; --stages K the GPU time per stage of K steps without the graph.
//!
//! inks-dcheck [--pack DIR] [--layers 7] [--lanes 1] [--rank 0] [--world 2] [--steps 16] [--graph] [--mixed]
//!             [--bench N] [--stages K]
use anyhow::{bail, ensure, Context, Result};
use fe_cuda::{memcpy_dtoh, memcpy_htod, DevPtr, DeviceBuffer, Stream};
use fe_exl3::linear::{Linear, Workspace};
use fe_inks::dec::{Dec, Tail};
use fe_inks::engine::{Engine, Hooks, Seg, TapView};
use fe_inks::model::open;
use fe_inks::moe::Moe;
use fe_inks::weights::{embed_rows, Globals, LayerW, Loader};
use std::path::PathBuf;

struct H<'a> {
    moe: &'a Moe,
    hidden: usize,
}

impl Hooks for H<'_> {
    fn tap(&mut self, _s: &Stream, _n: &str, _v: TapView) -> Result<()> {
        Ok(())
    }
    fn moe(&mut self, s: &Stream, l: usize, xm: DevPtr, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize) -> Result<()> {
        self.moe.forward(s, l, xm, self.hidden, ids, wts, out, rows)
    }
    fn moe_family(&mut self, s: &Stream, l: usize, xm: DevPtr, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize, prefill: bool) -> Result<()> {
        self.moe.forward_family(s, l, xm, self.hidden, ids, wts, out, rows, prefill)
    }
}

struct Ctx<'a> {
    layers: &'a [LayerW],
    ws: &'a Workspace,
    g: &'a Globals,
    ld: &'a Loader<'a>,
    moe: &'a Moe,
    x: DeviceBuffer<u16>,
    hb: [DeviceBuffer<u16>; 2],
    blocks: DeviceBuffer<u16>,
}

/// Segments (lane, ids, pos0, prefill) in one reference pass; every layer's output rows of the first segment.
fn ref_pass(eng: &mut Engine, c: &Ctx, segs: &[(usize, &[u32], usize, bool)]) -> Result<Vec<Vec<u16>>> {
    let d = eng.c.text.hidden;
    let ids: Vec<u32> = segs.iter().flat_map(|x| x.1.iter().copied()).collect();
    let n = ids.len();
    let sg: Vec<Seg> = segs.iter().map(|&(lane, x, pos0, prefill)| Seg { lane, pos0, rows: x.len(), prefill }).collect();
    eng.set_segments(&sg)?;
    memcpy_htod(c.x.ptr(), &embed_rows(c.ld, &ids)?)?;
    eng.k.rms(&eng.s, c.hb[0].ptr(), d, c.x.ptr(), false, d, c.g.embed_norm.ptr(), d, n)?;
    let (mut nb, mut cur) = (0, 0);
    let mut outs = Vec::new();
    let mut hk = H { moe: c.moe, hidden: d };
    // every layer's output rows of the first segment
    let r0 = segs[0].1.len();
    for lw in c.layers {
        nb = eng.layer_segs(lw, c.ws, c.hb[cur].ptr(), c.blocks.ptr(), nb, c.hb[1 - cur].ptr(), &mut hk)?;
        cur = 1 - cur;
        eng.s.sync()?;
        let mut h = vec![0u16; r0 * d];
        memcpy_dtoh(&mut h, c.hb[cur].ptr())?;
        outs.push(h);
    }
    Ok(outs)
}

/// Per lane and layer: K, V, and the four convolution states (staged rows included) as u16 words.
fn caches(eng: &Engine, nl: usize) -> Result<Vec<Vec<u16>>> {
    let words = |b: &DeviceBuffer<f32>| -> Result<Vec<u16>> { Ok(b.to_vec()?.iter().flat_map(|x| { let u = x.to_bits(); [u as u16, (u >> 16) as u16] }).collect()) };
    let mut v = Vec::new();
    for lane in &eng.lanes {
        for st in &lane[..nl] {
            v.push(st.k.to_vec()?);
            v.push(st.v.to_vec()?);
            for b in [&st.st_k, &st.st_v, &st.st_a, &st.st_m] {
                v.push(words(b)?);
            }
        }
    }
    Ok(v)
}

fn diff(a: &[u16], b: &[u16]) -> (usize, f32) {
    let f = |h: u16| f32::from_bits((h as u32) << 16);
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let m = a.iter().zip(b).map(|(x, y)| (f(*x) - f(*y)).abs()).fold(0.0f32, f32::max);
    (n, m)
}

fn med(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s.get(s.len() / 2).copied().unwrap_or(0.0)
}

fn main() -> Result<()> {
    let mut pack = fe_inks::model_dir();
    let (mut nl, mut lanes, mut rank, mut world, mut steps) = (7usize, 1usize, 0usize, 2usize, 16usize);
    let (mut graph, mut mixed, mut bench, mut stages, mut bar_times) = (false, false, 0usize, 0usize, false);
    let mut spec_d = 0usize;
    let mut fill = 0usize;
    let mut no_ref = false;
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--pack" => pack = a.next().context("--pack")?.into(),
            "--layers" => nl = a.next().context("--layers")?.parse()?,
            "--lanes" => lanes = a.next().context("--lanes")?.parse()?,
            "--rank" => rank = a.next().context("--rank")?.parse()?,
            "--world" => world = a.next().context("--world")?.parse()?,
            "--steps" => steps = a.next().context("--steps")?.parse()?,
            "--graph" => graph = true,
            "--mixed" => mixed = true,
            "--bar-times" => bar_times = true,
            "--spec" => spec_d = a.next().context("--spec")?.parse()?,
            "--fill" => fill = a.next().context("--fill")?.parse()?,
            "--no-ref" => no_ref = true,
            "--bench" => bench = a.next().context("--bench")?.parse()?,
            "--stages" => stages = a.next().context("--stages")?.parse()?,
            o => bail!("unknown argument {o}"),
        }
    }
    let tok = tokenizers::Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let enc = |s: &str| -> Result<Vec<u32>> { Ok(tok.encode(s, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec()) };
    let texts = [
        "The capital of France is Paris. The capital of Germany is",
        "def fibonacci(n):",
        "Write a short poem about the sea and the wind over the harbour at night.",
        "Q: What is 17 times 23? A:",
    ];
    let mut prompts: Vec<Vec<u32>> = (0..lanes).map(|i| enc(texts[i % texts.len()])).collect::<Result<_>>()?;
    if fill > 0 {
        // lane 0's prompt behind `fill` filler tokens (long-context attention; prefilled in chunks of 256)
        let f = enc(&"The quick brown fox jumps over the lazy dog near the river bank. ".repeat(fill / 8 + 8))?;
        let mut p = f[..fill].to_vec();
        p.extend_from_slice(&prompts[0]);
        prompts[0] = p;
    }
    let mut cont = enc(" Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of Greece is Athens.")?;
    let total = steps + 2 * bench + stages + lanes + 8;
    while cont.len() < total {
        cont.extend_from_within(..);
    }
    let filler = enc(&"lorem ipsum dolor sit amet, consectetur adipiscing elit. ".repeat(20))?;
    ensure!(filler.len() >= 100, "filler");
    let (c, st) = open(&pack)?;
    let ld = Loader::new(&c, &st, rank, world)?;
    let ctx = fe_cuda::Context::new(0)?;
    let blocks_n = fe_exl3::linear::default_blocks(ctx.sm_count()? as u32);
    let pmax = prompts.iter().map(|p| p.len()).max().unwrap();
    let cap = pmax.min(256).max(if mixed { 101 } else { 1 }).max(lanes).max(spec_d + 1);
    let ctxn = pmax + steps + 2 * bench + stages + 128;
    let d = c.text.hidden;
    let mut eng = Engine::new(c.clone(), rank, world, cap, ctxn)?;
    for _ in 1..lanes + mixed as usize {
        eng.add_lane()?;
    }
    let t0 = std::time::Instant::now();
    let layers: Vec<LayerW> = (0..nl).map(|l| LayerW::load(&ld, &eng.xk, blocks_n, l)).collect::<Result<_>>()?;
    let g = Globals::load(&ld)?;
    let mut moe = Moe::new(c.text.layers, cap)?;
    for l in 0..nl {
        moe.load(&ld, l)?;
    }
    eprintln!("rank {rank} of {world}: {nl} layers loaded in {:.1} s; {lanes} lanes", t0.elapsed().as_secs_f64());
    let lin: Vec<&Linear> = layers.iter().flat_map(|lw| lw.linears()).collect();
    let ws = Workspace::new(&lin, cap as u32)?;
    let cx = Ctx {
        layers: &layers,
        ws: &ws,
        g: &g,
        ld: &ld,
        moe: &moe,
        x: DeviceBuffer::alloc(cap * d)?,
        hb: [DeviceBuffer::alloc(cap * d)?, DeviceBuffer::alloc(cap * d)?],
        blocks: DeviceBuffer::alloc(16 * cap * d)?,
    };
    let tokid = |lane: usize, k: usize| cont[k + lane];
    // reference: prompts, then each lane's decode rows alone (lane 0 at step 0 beside a prefill with --mixed)
    eng.reset()?;
    for (lane, pr) in prompts.iter().enumerate() {
        for (ci, ch) in pr.chunks(cap).enumerate() {
            ref_pass(&mut eng, &cx, &[(lane, ch, ci * cap, true)])?;
        }
    }
    let mut want: Vec<Vec<Vec<Vec<u16>>>> = Vec::new();
    let mut t_ref = Vec::new();
    for k in 0..if no_ref { 0 } else { steps } {
        let mut per = Vec::new();
        let t1 = std::time::Instant::now();
        for lane in 0..lanes {
            let id = [tokid(lane, k)];
            let pos = prompts[lane].len() + k;
            let o = if mixed && k == 0 && lane == 0 {
                ref_pass(&mut eng, &cx, &[(0, &id, pos, false), (lanes, &filler[..100], 0, true)])?
            } else {
                ref_pass(&mut eng, &cx, &[(lane, &id, pos, false)])?
            };
            per.push(o);
        }
        t_ref.push(t1.elapsed().as_secs_f64() * 1e3);
        want.push(per);
    }
    let spec_ids: Vec<u32> = cont[steps..steps + spec_d + 1].to_vec();
    let spec_pos = prompts[0].len() + steps;
    let mut want_spec = Vec::new();
    if spec_d > 0 {
        eng.spec = true;
        want_spec = ref_pass(&mut eng, &cx, &[(0, &spec_ids, spec_pos, false)])?;
        eng.spec = false;
    }
    let kv_ref = caches(&eng, nl)?;
    // decode path: the same prompts, then all lanes' rows in one step
    let mut dec = Dec::new(&eng, lanes.max(spec_d + 1), &layers, Tail::Slice, &lin, 0)?;
    eng.reset()?;
    for (lane, pr) in prompts.iter().enumerate() {
        for (ci, ch) in pr.chunks(cap).enumerate() {
            ref_pass(&mut eng, &cx, &[(lane, ch, ci * cap, true)])?;
        }
    }
    if mixed {
        // the extra lane gets the same prefill as in the reference run (its caches are compared too)
        ref_pass(&mut eng, &cx, &[(lanes, &filler[..100], 0, true)])?;
    }
    let mut t_dec = Vec::new();
    let mut bad = 0usize;
    let rows_at = |k: usize| -> (Vec<(usize, usize)>, Vec<u32>) {
        ((0..lanes).map(|ln| (ln, prompts[ln].len() + k)).collect(), (0..lanes).map(|ln| tokid(ln, k)).collect())
    };
    for k in 0..steps {
        let (rows, ids) = rows_at(k);
        let emb = embed_rows(&ld, &ids)?;
        if !graph {
            dec.dump = Some(Vec::new());
        }
        let t1 = std::time::Instant::now();
        dec.step(&eng, &layers, &moe, None, g.embed_norm.ptr(), None, &rows, &emb, graph)?;
        eng.s.sync()?;
        t_dec.push(t1.elapsed().as_secs_f64() * 1e3);
        let got: Vec<Vec<u16>> = match dec.dump.take() {
            Some(v) => v,
            None => {
                let mut h = vec![0u16; lanes * d];
                memcpy_dtoh(&mut h, dec.hb[nl % 2].ptr())?;
                let mut v = vec![Vec::new(); nl - 1];
                v.push(h);
                v
            }
        };
        ensure!(got.len() == nl, "{} layer outputs from the decode path", got.len());
        for l in 0..if no_ref { 0 } else { nl } {
            if got[l].is_empty() {
                continue;
            }
            for lane in 0..lanes {
                let (n, m) = diff(&got[l][lane * d..(lane + 1) * d], &want[k][lane][l]);
                if n > 0 {
                    bad += 1;
                    if bad <= 20 {
                        println!("step {k} lane {lane} layer {l}: {n} of {d} values differ (max |diff| {m:.3e})");
                    }
                }
            }
        }
    }
    if spec_d > 0 {
        let n = spec_d + 1;
        let rows: Vec<(usize, usize, usize, bool)> = (0..n).map(|t| (0, spec_pos + t, t, true)).collect();
        let emb = embed_rows(&ld, &spec_ids)?;
        dec.dump = if graph { None } else { Some(Vec::new()) };
        dec.step_rows(&eng, &layers, &moe, None, g.embed_norm.ptr(), None, &rows, &emb, graph)?;
        eng.s.sync()?;
        let got: Vec<Vec<u16>> = match dec.dump.take() {
            Some(v) => v,
            None => {
                let mut h = vec![0u16; n * d];
                memcpy_dtoh(&mut h, dec.hb[nl % 2].ptr())?;
                let mut v = vec![Vec::new(); nl - 1];
                v.push(h);
                v
            }
        };
        let mut sbad = 0;
        for l in 0..nl {
            if got[l].is_empty() {
                continue;
            }
            let (nd, m) = diff(&got[l][..n * d], &want_spec[l]);
            if nd > 0 {
                sbad += 1;
                println!("verify pass ({n} rows, spec) layer {l}: {nd} of {} values differ (max |diff| {m:.3e})", n * d);
            }
        }
        bad += sbad;
        println!("verify pass of {n} rows (spec) on lane 0: {}", if sbad == 0 { "BITWISE EQUAL to the reference verify (states compared below)" } else { "MISMATCH" });
    }
    let kv_dec = caches(&eng, nl)?;
    for (i, (x, y)) in kv_dec.iter().zip(&kv_ref).enumerate().filter(|_| !no_ref) {
        let (n, m) = diff(x, y);
        if n > 0 {
            bad += 1;
            println!("lane {} layer {} {}: {n} words differ", i / (6 * nl), (i / 6) % nl, ["K cache", "V cache", "k conv state", "v conv state", "attn conv state", "mlp conv state"][i % 6]);
            let _ = m;
        }
    }
    println!("{steps} decode steps x {lanes} lanes over {nl} layers ({}{}): {}", if graph { "graph" } else { "launches, every layer compared" },
        if mixed { "; lane 0 step 0 reference beside a 100-row prefill" } else { "" },
        if no_ref { "not compared (--no-ref)".to_string() } else if bad == 0 { "BITWISE EQUAL to the reference decode rows".to_string() } else { format!("{bad} MISMATCHES") });
    if !no_ref {
        println!("step ms (median, first excluded): reference ({lanes} lone rows) {:.3}, decode path ({lanes} rows) {:.3}", med(&t_ref[1..]), med(&t_dec[1..]));
    }
    let mut k = steps;
    if bench > 0 {
        let mut tb = Vec::new();
        for _ in 0..bench {
            let (rows, ids) = rows_at(k);
            let emb = embed_rows(&ld, &ids)?;
            let t1 = std::time::Instant::now();
            dec.step(&eng, &layers, &moe, None, g.embed_norm.ptr(), None, &rows, &emb, true)?;
            eng.s.sync()?;
            tb.push(t1.elapsed().as_secs_f64() * 1e3);
            k += 1;
        }
        println!("bench {bench} graph steps of {lanes} rows: median {:.3} ms ({:.3} ms a layer), min {:.3}, max {:.3}", med(&tb), med(&tb) / nl as f64,
            tb.iter().cloned().fold(f64::MAX, f64::min), tb.iter().cloned().fold(0.0, f64::max));
    }
    if bar_times && bench > 0 {
        dec.enable_bar_timing()?;
        for _ in 0..bench {
            let (rows, ids) = rows_at(k);
            let emb = embed_rows(&ld, &ids)?;
            dec.step(&eng, &layers, &moe, None, g.embed_norm.ptr(), None, &rows, &emb, true)?;
            k += 1;
        }
        eng.s.sync()?;
        let bt = dec.bar_times()?;
        let launches = (bench * (2 * nl + 1)) as f64;
        let names = ["prologue", "block sums (pass 1)", "softmax", "mix (pass 2)"];
        let mut line = String::new();
        for (i, nm) in names.iter().enumerate() {
            line += &format!("{nm} {:.2} us, ", bt[i] as f64 / launches / 1e3);
        }
        println!("inksd_bar phases (row 0, thread 0, mean a launch over {bench} graph steps): {line}(the norms after the mix are not timed)");
    }
    if stages > 0 {
        dec.stages = Some(Vec::new());
        for _ in 0..stages {
            let (rows, ids) = rows_at(k);
            let emb = embed_rows(&ld, &ids)?;
            dec.step(&eng, &layers, &moe, None, g.embed_norm.ptr(), None, &rows, &emb, false)?;
            dec.fold()?;
            k += 1;
        }
        let v = dec.stages.as_ref().unwrap();
        let tot: f64 = v.iter().map(|x| x.1).sum();
        println!("stages over {stages} steps without the graph (GPU ms a step of {nl} layers, {lanes} rows), total {:.3}:", tot / stages as f64);
        for (n, ms) in v {
            println!("  {n:<36} {:7.3}  {:4.1} %", ms / stages as f64, 100.0 * ms / tot);
        }
    }
    if bad > 0 {
        std::process::exit(1);
    }
    Ok(())
}
