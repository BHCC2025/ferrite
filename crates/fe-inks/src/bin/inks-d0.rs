//! D0 layer-slice check against the oracle's per-tensor dumps (one rank, TP1): for each chosen layer, the layer
//! input and block states come from the dump, the engine runs the layer, and every intermediate the dump holds is
//! compared (rel_l2 = ||engine - oracle|| / ||oracle||, max |diff|).
//!
//! inks-d0 --pack DIR --ref SETDIR [--layers 0-6,40-47] [--mode chain|forced] [--rows N] [--moe fe|ref|oracle]
//!         [--rank R --world 2 --fabric HOST:PORT]
//! With --world 2 both Sparks run it (rank 0 listens on the fabric address): each rank holds its slices, the
//! o_proj and MoE partials are summed over the fabric, and each rank compares its slice of the per-head tensors.
//! - chain: only the layer input and block states come from the oracle; errors accumulate through the layer.
//! - forced: after each compared stage the engine's tensor is replaced by the oracle's, so each row of the table is
//!   that stage's own error given exact inputs.
//! --moe fe (default): fe-moe's mixed-width experts; --moe ref: the reference MoE (refmoe.rs: experts decoded to bf16
//! on the GPU, HF order); --moe oracle: the dump's MoE output (row "moe_out" is then exact by construction).
use anyhow::{bail, ensure, Context, Result};
use fe_cuda::{memcpy_dtoh, memcpy_htod, DevPtr, DeviceBuffer, Stream};
use fe_inks::engine::{Engine, Hooks, TapView};
use fe_inks::refmoe::RefMoe;
use fe_inks::st::MultiSt;
use fe_inks::taps::{bf16_to_f32, f32_to_bf16, rel_l2, TapFile};
use fe_inks::weights::{embed_rows, Globals, LayerW, Loader};
use fe_inks::InksConfig;
use std::path::PathBuf;

struct H<'a> {
    tf: &'a TapFile,
    ld: &'a Loader<'a>,
    rm: Option<RefMoe>,
    fm: Option<&'a fe_inks::moe::Moe>,
    fab: Option<&'a fe_fabric::Fabric>,
    /// the reference was made from the same EXL3 weights: every stage is gated
    gate_all: bool,
    /// chain mode with the oracle's expert picks and weights (separates routing flips from arithmetic)
    force_router: bool,
    forced: bool,
    l: usize,
    lines: Vec<(String, f64, f64, &'static str)>,
}

/// Download a tap view as f32 rows [rows][cols] (i32 views converted).
fn down(s: &Stream, v: &TapView, int: bool) -> Result<Vec<f32>> {
    s.sync()?;
    let esz = if v.f32 || int { 4 } else { 2 };
    // the view may start inside a wider row (a column block of a fused projection): read up to its last element only
    let mut raw = vec![0u8; ((v.rows - 1) * v.ld + v.cols) * esz];
    memcpy_dtoh(&mut raw, v.p)?;
    let mut out = Vec::with_capacity(v.rows * v.cols);
    for r in 0..v.rows {
        for c in 0..v.cols {
            let o = (r * v.ld + c) * esz;
            out.push(if int {
                i32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as f32
            } else if v.f32 {
                f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]])
            } else {
                bf16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]))
            });
        }
    }
    Ok(out)
}

/// Upload f32 rows into a tap view (in its dtype and stride).
fn up(v: &TapView, x: &[f32], int: bool) -> Result<()> {
    for r in 0..v.rows {
        let row = &x[r * v.cols..(r + 1) * v.cols];
        let dst = v.p.byte_add(r * v.ld * if v.f32 || int { 4 } else { 2 });
        if int {
            memcpy_htod(dst, &row.iter().map(|&f| f as i32).collect::<Vec<_>>())?;
        } else if v.f32 {
            memcpy_htod(dst, row)?;
        } else {
            memcpy_htod(dst, &row.iter().map(|&f| f32_to_bf16(f)).collect::<Vec<_>>())?;
        }
    }
    Ok(())
}

impl H<'_> {
    /// The oracle tensor in the engine's layout ([rows][cols]), first `rows` rows; None if the dump lacks it.
    fn oracle(&self, name: &str, v: &TapView) -> Result<Option<Vec<f32>>> {
        if !self.tf.has(name) {
            return Ok(None);
        }
        let (x, sh) = self.tf.f32(name)?;
        let n = self.tf.n_tokens;
        let (rank, world) = (self.ld.rank, self.ld.world);
        let tag = name.split_once('.').map(|x| x.1).unwrap_or(name);
        // tensors a rank holds a slice of (whole KV groups / their query heads)
        let sliced = matches!(tag, "q_lin" | "o_gate_logits" | "k_lin" | "v_lin" | "q" | "k" | "v" | "k_conv" | "v_conv" | "rel_lin"
            | "rel_states" | "sink" | "attn_pre_o");
        let wf = if sliced { world } else { 1 };
        let rk = if sliced { rank } else { 0 };
        let mut out = vec![0f32; v.rows * v.cols];
        match v.heads {
            None => {
                let cols: usize = sh[1..].iter().product();
                ensure!(cols == v.cols * wf && sh[0] == n, "{name}: oracle {sh:?}, engine [{}][{}] x {wf}", v.rows, v.cols);
                for r in 0..v.rows {
                    out[r * v.cols..(r + 1) * v.cols].copy_from_slice(&x[r * cols + rk * v.cols..r * cols + (rk + 1) * v.cols]);
                }
            }
            Some(h) => {
                let w = v.cols / h;
                ensure!(sh == vec![h * wf, n, w], "{name}: oracle {sh:?}, engine [{}][{h}][{w}] x {wf}", v.rows);
                for r in 0..v.rows {
                    for hh in 0..h {
                        let src = ((rk * h + hh) * n + r) * w;
                        out[r * v.cols + hh * w..r * v.cols + hh * w + w].copy_from_slice(&x[src..src + w]);
                    }
                }
            }
        }
        Ok(Some(out))
    }
}

impl Hooks for H<'_> {
    fn reduce(&mut self, s: &Stream, p: DevPtr, n: usize) -> Result<()> {
        if let Some(f) = self.fab {
            f.all_reduce_sum(s, p, p, n, fe_fabric::DataType::F32)?;
        }
        Ok(())
    }

    fn tap(&mut self, s: &Stream, name: &str, v: TapView) -> Result<()> {
        let tag = name.split_once('.').map(|x| x.1).unwrap_or(name);
        if (tag == "router_idx" || tag == "router_w") && !self.tf.has(tag) {
            return Ok(());
        }
        if tag == "router_w" {
            // the oracle's weights of this layer [48][S][8]; compared on rows whose picks agree, forced with the picks
            let (ow, _) = self.tf.f32("router_w")?;
            let base = self.l * self.tf.n_tokens * v.cols;
            let o: Vec<f32> = ow[base..base + v.rows * v.cols].to_vec();
            if self.forced || self.force_router {
                up(&v, &o, false)?;
            }
            return Ok(());
        }
        if tag == "router_idx" {
            // picks: rows whose 8 experts all agree; forced: the oracle's picks and weights
            let (oi, _) = self.tf.i32("router_idx")?;
            let n = self.tf.n_tokens;
            let e = down(s, &v, true)?;
            let base = self.l * n * v.cols;
            let same = (0..v.rows).filter(|&r| (0..v.cols).all(|c| e[r * v.cols + c] as i32 == oi[base + r * v.cols + c])).count();
            let miss = 1.0 - same as f64 / v.rows as f64;
            self.lines.push((format!("{name} (rows differing)"), miss, 0.0, if miss == 0.0 { "exact" } else { "" }));
            if self.forced || self.force_router {
                let ids: Vec<f32> = (0..v.rows * v.cols).map(|i| oi[base + i] as f32).collect();
                up(&v, &ids, true)?;
            }
            return Ok(());
        }
        if std::env::var("INKS_D0_HASH").is_ok() {
            let e = down(s, &v, false)?;
            let b: Vec<u8> = e.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
            println!("  hash {name} {:016x}", fe_inks::model::fnv(&b));
        }
        let Some(o) = self.oracle(name, &v)? else { return Ok(()) };
        let e = down(s, &v, false)?;
        let (r, m) = rel_l2(&e, &o);
        let quant = !self.gate_all && (matches!(tag, "q_lin" | "o_gate_logits" | "k_lin" | "v_lin" | "attn_out") || (tag == "moe_out" && (self.rm.is_some() || self.fm.is_some())));
        let note = if quant { "EXL3 vs source weights" } else if r <= 5e-3 { "ok" } else { "ABOVE 5e-3" };
        self.lines.push((name.to_string(), r, m, note));
        if self.forced && !name.ends_with(".out") {
            up(&v, &o, false)?;
        }
        Ok(())
    }

    fn moe(&mut self, s: &Stream, l: usize, xm: DevPtr, ids: DevPtr, wts: DevPtr, out: DevPtr, rows: usize) -> Result<()> {
        if let Some(rm) = self.rm.as_mut() {
            return rm.run(self.ld, s, l, xm, ids, wts, out, rows);
        }
        if let Some(fm) = self.fm {
            return fm.forward(s, l, xm, self.ld.c.text.hidden, ids, wts, out, rows);
        }
        let name = format!("L{l:02}.moe_out");
        let (x, sh) = self.tf.f32(&name).with_context(|| format!("{name}: the engine has no MoE yet, the dump must hold it"))?;
        ensure!(sh[1] * rows <= x.len());
        s.sync()?;
        memcpy_htod(out, &x[..rows * sh[1]])?;
        Ok(())
    }
}

fn parse_layers(s: &str) -> Result<Vec<usize>> {
    let mut v = Vec::new();
    for part in s.split(',') {
        if let Some((a, b)) = part.split_once('-') {
            v.extend(a.parse::<usize>()?..=b.parse::<usize>()?);
        } else {
            v.push(part.parse()?);
        }
    }
    v.sort();
    v.dedup();
    Ok(v)
}

fn main() -> Result<()> {
    let mut pack = fe_inks::model_dir();
    let mut refd: Option<PathBuf> = None;
    let mut layers = "0-6,40-47".to_string();
    let mut mode = "forced".to_string();
    let mut rows_arg: Option<usize> = None;
    let mut no_final = false;
    let mut gate_all = false;
    let mut force_router = false;
    let mut moe_mode = "fe".to_string();
    let (mut rank, mut world, mut fab_addr) = (0usize, 1usize, std::env::var("INKS_FABRIC").unwrap_or_default());
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--pack" => pack = a.next().context("--pack")?.into(),
            "--ref" => refd = Some(a.next().context("--ref")?.into()),
            "--layers" => layers = a.next().context("--layers")?,
            "--mode" => mode = a.next().context("--mode")?,
            "--rows" => rows_arg = Some(a.next().context("--rows")?.parse()?),
            "--no-final" => no_final = true,
            "--gate-all" => gate_all = true,
            "--force-router" => force_router = true,
            "--moe" => moe_mode = a.next().context("--moe")?,
            "--rank" => rank = a.next().context("--rank")?.parse()?,
            "--world" => world = a.next().context("--world")?.parse()?,
            "--fabric" => fab_addr = a.next().context("--fabric")?,
            o => bail!("unknown argument {o}"),
        }
    }
    let refd = refd.context("--ref SETDIR (taps.json + taps.bin of a D0 set)")?;
    ensure!(mode == "chain" || mode == "forced", "--mode chain|forced");
    let tf = TapFile::open(&refd)?;
    let rows = rows_arg.unwrap_or(tf.n_tokens).min(tf.n_tokens);
    let c = InksConfig::load_pack(&pack)?;
    for o in &c.overrides {
        eprintln!("config: {o}");
    }
    let st = MultiSt::open_dir(&pack)?;
    let ld = Loader::new(&c, &st, rank, world)?;
    let ctx = fe_cuda::Context::new(0)?;
    let fab = if world > 1 {
        let f = fe_fabric::Fabric::connect(rank as u32, &fe_inks::fabric_addr(&fab_addr)?)?;
        eprintln!("rank {rank} of {world}: fabric up ({fab_addr})");
        Some(f)
    } else {
        None
    };
    let blocks_n = fe_exl3::linear::default_blocks(ctx.sm_count()? as u32);
    let d = c.text.hidden;
    let mut eng = Engine::new(c.clone(), rank, world, rows, rows)?;
    println!("D0 {} ({} tokens, {rows} rows), mode {mode}, layers {layers}, rank {rank} of {world}", tf.set, tf.n_tokens);
    // the embedding path: pack rows -> embed_norm, against the dump's `embed`
    {
        let ids_path = refd.join("../../tokens").join(format!("{}.u32", tf.set));
        if let Ok(b) = std::fs::read(&ids_path) {
            let ids: Vec<u32> = b.chunks_exact(4).take(rows).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let g = Globals::load(&ld)?;
            let x = DeviceBuffer::from_slice(&embed_rows(&ld, &ids)?)?;
            let y = DeviceBuffer::<u16>::alloc(rows * d)?;
            eng.k.rms(&eng.s, y.ptr(), d, x.ptr(), false, d, g.embed_norm.ptr(), d, rows)?;
            let v = TapView { p: y.ptr(), f32: false, rows, cols: d, ld: d, heads: None };
            let e = down(&eng.s, &v, false)?;
            let (o, _) = tf.f32("embed")?;
            let (r, m) = rel_l2(&e, &o[..rows * d]);
            println!("  {:<28} rel_l2 {r:.3e}  max {m:.3e}  {}", "embed (pack rows + norm)", if r <= 5e-3 { "ok" } else { "ABOVE 5e-3" });
        } else {
            println!("  (no token file at {ids_path:?}: embedding path not checked)");
        }
    }
    let blocks = DeviceBuffer::<u16>::alloc(16 * rows * d)?;
    let hbuf = DeviceBuffer::<u16>::alloc(rows * d)?;
    let obuf = DeviceBuffer::<u16>::alloc(rows * d)?;
    let load_bf = |name: &str, dst: DevPtr| -> Result<()> {
        let (x, _) = tf.bf16(name)?;
        Ok(memcpy_htod(dst, &x[..rows * d])?)
    };
    ensure!(["fe", "ref", "oracle"].contains(&moe_mode.as_str()), "--moe fe|ref|oracle");
    let mut fm = fe_inks::moe::Moe::new(c.text.layers, rows)?;
    let mut worst = 0f64;
    for l in parse_layers(&layers)? {
        if l > 0 {
            fm.drop_layer(l - 1);
        }
        let t0 = std::time::Instant::now();
        let lw = LayerW::load(&ld, &eng.xk, blocks_n, l)?;
        let ws = eng.workspace(&lw)?;
        let tl = t0.elapsed().as_secs_f64();
        // the layer input and the block states before it: embed, L05.out, L11.out, ...
        load_bf(if l == 0 { "embed".to_string() } else { format!("L{:02}.out", l - 1) }.as_str(), hbuf.ptr())?;
        let nb = l.div_ceil(c.text.block_layers);
        for i in 0..nb {
            let n = if i == 0 { "embed".to_string() } else { format!("L{:02}.out", i * c.text.block_layers - 1) };
            load_bf(&n, blocks.ptr().add::<u16>(i * rows * d))?;
        }
        let rm = if moe_mode == "ref" { Some(RefMoe::new(d, c.text.inter / world, rows)?) } else { None };
        if moe_mode == "fe" {
            fm.load(&ld, l)?;
        }
        let mut h = H { tf: &tf, ld: &ld, rm, fm: if moe_mode == "fe" { Some(&fm) } else { None }, fab: fab.as_ref(), gate_all, force_router, forced: mode == "forced", l, lines: Vec::new() };
        let t1 = std::time::Instant::now();
        eng.reset()?;
        eng.layer(&lw, &ws, hbuf.ptr(), blocks.ptr(), nb, obuf.ptr(), rows, 0, &mut h)?;
        eng.s.sync()?;
        let tr = t1.elapsed().as_secs_f64();
        println!("layer {l} ({}), load {tl:.1} s, run {tr:.2} s", if lw.global { "full attention" } else { "sliding" });
        for (n, r, m, note) in &h.lines {
            println!("  {n:<28} rel_l2 {r:.3e}  max {m:.3e}  {note}");
            if note.is_empty() || *note == "ok" || *note == "ABOVE 5e-3" {
                if !n.contains("router_idx") {
                    worst = worst.max(*r);
                }
            }
        }
    }
    if tf.has("final.hidden") && tf.has("L47.out") && !no_final && world == 1 {
        worst = worst.max(final_check(&ld, &eng, &tf, rows, blocks_n)?);
    }
    println!("worst rel_l2 over the stages computed from source-identical weights: {worst:.3e} (gate 5e-3)");
    Ok(())
}

/// The final attention residual (8 block states + L47.out, output query) and norm against the dump final.hidden, then the
/// EXL3 head: softcap 30, log-softmax over the used vocabulary, against the dump's top-128 log-probabilities.
fn final_check(ld: &Loader, eng: &Engine, tf: &TapFile, rows: usize, blocks_n: u32) -> Result<f64> {
    let t = &ld.c.text;
    let d = t.hidden;
    let g = Globals::load(ld)?;
    let nb = t.blocks();
    let blocks = DeviceBuffer::<u16>::alloc(nb * rows * d)?;
    for i in 0..nb {
        let n = if i == 0 { "embed".to_string() } else { format!("L{:02}.out", i * t.block_layers - 1) };
        let (x, _) = tf.bf16(&n)?;
        memcpy_htod(blocks.ptr().add::<u16>(i * rows * d), &x[..rows * d])?;
    }
    let (hx, _) = tf.bf16("L47.out")?;
    let h = DeviceBuffer::from_slice(&hx[..rows * d])?;
    let hf = DeviceBuffer::<f32>::alloc(rows * d)?;
    let hn = DeviceBuffer::<u16>::alloc(rows * d)?;
    let (k, s) = (&eng.k, &eng.s);
    k.blockres(s, hf.ptr(), blocks.ptr(), rows * d, nb, h.ptr(), false, d, g.out_q.ptr(), 1, d, rows)?;
    k.rms(s, hn.ptr(), d, hf.ptr(), true, d, g.norm.ptr(), d, rows)?;
    let v = TapView { p: hn.ptr(), f32: false, rows, cols: d, ld: d, heads: None };
    let e = down(s, &v, false)?;
    let (o, _) = tf.f32("final.hidden")?;
    let (r, m) = rel_l2(&e, &o[..rows * d]);
    println!("final");
    println!("  {:<28} rel_l2 {r:.3e}  max {m:.3e}  {}", "final.hidden", if r <= 5e-3 { "ok" } else { "ABOVE 5e-3" });
    // the head on the dump's final hidden (so the head's own error is measured)
    let (ox, _) = tf.bf16("final.hidden")?;
    memcpy_htod(hn.ptr(), &ox[..rows * d])?;
    let head = ld.linear(&eng.xk, "model.llm.unembed_q", blocks_n)?;
    let nv = head.n as usize;
    let ws = fe_exl3::linear::Workspace::new(&[&head], rows as u32)?;
    let lg = DeviceBuffer::<u16>::alloc(rows * nv)?;
    head.forward_rows(&eng.xk, s, hn.ptr(), fe_exl3::linear::Dtype::Bf16, lg.ptr(), fe_exl3::linear::Dtype::Bf16, rows as u32, &ws)?;
    s.sync()?;
    let mut raw = vec![0u16; rows * nv];
    memcpy_dtoh(&mut raw, lg.ptr())?;
    let (oi, _) = tf.i32("top128_ids")?;
    let (ol, _) = tf.f32("top128_logprobs")?;
    let used = t.vocab_used;
    let cap = t.final_softcap as f32;
    let (mut top1, mut kl, mut diffs, mut refs) = (0usize, 0f64, Vec::new(), Vec::new());
    for r in 0..rows {
        let row: Vec<f32> = raw[r * nv..r * nv + used].iter().map(|&b| cap * (bf16_to_f32(b) / cap).tanh()).collect();
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx as f64 + row.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln();
        let am = row.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0;
        if am as i32 == oi[r * 128] {
            top1 += 1;
        }
        for j in 0..128 {
            let id = oi[r * 128 + j] as usize;
            let (lo, le) = (ol[r * 128 + j] as f64, row[id] as f64 - lse);
            kl += lo.exp() * (lo - le);
            diffs.push(le as f32);
            refs.push(lo as f32);
        }
    }
    let (rr, mm) = rel_l2(&diffs, &refs);
    println!("  {:<28} top-1 agreement {:.4}, KL on the oracle top-128 {:.4e} a row, logprob rel_l2 {rr:.3e} (max {mm:.3e})  EXL3 8-bit vs source",
        "head", top1 as f64 / rows as f64, kl / rows as f64);
    Ok(r)
}
