//! Teacher-forced run of token sequences through the GLM-5.3 engine, written in the layout of the M0 reference dump
//! (the reference implementation's dump format): hidden states after chosen layers, every layer at the probe rows, router picks,
//! top-k lists of chosen full-indexer layers, the 64 largest logits and the log-sum-exp per position.
//!
//! glm-tf --model DIR --dump M0_DUMP_DIR --out DIR [--mode decode|prefill] [--layers N] [--rows 1..8] [--seqs 0,2]
//!        [--max-len N] [--ctx N] [--cards 0,1,2] [--force cpu|card] [--reserve-mib N] [--min-free-mib N] [--keep 2,5,..]
//!        [--topk-layers 0,74] [--cuts 18,38,58] [--p2p 0|1] [--pf-rows N] [--time 2048,30000] [--time-reps N] [--handoff 1]
//!
//! `--mode decode`: 1-8 rows a step (the decode path). `--mode prefill`: every sequence as one prompt pass (the prompt
//! path); the files are the same, so two runs can be compared byte for byte. `--time`: after the sequences, prompt
//! passes of the given lengths over the dump's tokens (from its first token on), timed with their split.
//! `--handoff 1`: the hand-over of the row states between neighbouring cards, peer copy against host staging.
use anyhow::{bail, Context as _, Result};
use fe_glm::engine::{Engine, Opts};
use fe_glm::pf::PfOut;
use fe_glm::plan::Force;
use fe_glm::RMAX;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Seconds since the epoch (for lining the log up with system samples).
fn chrono_now() -> String {
    format!("t={}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()))
}
fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn create(dir: &Path, name: &str) -> Result<BufWriter<File>> {
    let p = dir.join(name);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    Ok(BufWriter::with_capacity(1 << 20, File::create(&p).with_context(|| format!("create {p:?}"))?))
}
fn list(s: &str) -> Vec<usize> {
    s.split(',').filter(|x| !x.is_empty()).filter_map(|x| x.trim().parse().ok()).collect()
}

/// The output files. Every file takes its rows in sequence order, so the decode path (row after row) and the prompt
/// path (layer after layer) write the same bytes.
struct Out {
    nl: usize,
    hid: usize,
    keep: Vec<usize>,
    moe: Vec<usize>,
    tl: Vec<usize>,
    f_rows: BufWriter<File>,
    f_hid: Vec<BufWriter<File>>,
    f_probe: Vec<BufWriter<File>>,
    f_prow: BufWriter<File>,
    f_ridx: Vec<BufWriter<File>>,
    f_rw: Vec<BufWriter<File>>,
    f_rm: Vec<BufWriter<File>>,
    f_topk: Vec<BufWriter<File>>,
    f_val: BufWriter<File>,
    f_ids: BufWriter<File>,
    f_lse: BufWriter<File>,
    f_last: BufWriter<File>,
    order: Vec<u32>,
    rec: Vec<i16>,
}
impl Out {
    fn row(&mut self, dump_row: usize, pos: usize, len: usize) -> Result<()> {
        self.f_rows.write_all(&(dump_row as i32).to_le_bytes())?;
        if pos % 16 == 0 || pos == len - 1 {
            self.f_prow.write_all(&(dump_row as i32).to_le_bytes())?;
        }
        Ok(())
    }
    /// Row state after layer `l`.
    fn hidden(&mut self, l: usize, pos: usize, len: usize, h: &[u16]) -> Result<()> {
        if let Some(i) = self.keep.iter().position(|&x| x == l) {
            self.f_hid[i].write_all(bytes_of(h))?;
        }
        if l == self.nl - 1 {
            self.f_last.write_all(bytes_of(h))?;
        }
        if pos % 16 == 0 || pos == len - 1 {
            self.f_probe[l].write_all(bytes_of(h))?;
        }
        Ok(())
    }
    fn route(&mut self, l: usize, ids: &[i32], w: &[f32], m: f32) -> Result<()> {
        let i = self.moe.iter().position(|&x| x == l).context("not a MoE layer")?;
        let b: Vec<u8> = ids.iter().map(|&x| x as u8).collect();
        self.f_ridx[i].write_all(&b)?;
        self.f_rw[i].write_all(bytes_of(w))?;
        self.f_rm[i].write_all(&m.to_le_bytes())?;
        Ok(())
    }
    /// The top-k list of slot `i` (a long sequence): every key below position 2,048, else the engine's list.
    fn topk(&mut self, i: usize, pos: usize, li: Option<&[i32]>) -> Result<()> {
        if pos < 2048 {
            for (j, x) in self.rec.iter_mut().enumerate() {
                *x = if j <= pos { j as i16 } else { -1 };
            }
        } else {
            for (x, y) in self.rec.iter_mut().zip(li.context("no top-k list")?) {
                *x = *y as i16;
            }
        }
        self.f_topk[i].write_all(bytes_of(&self.rec))?;
        Ok(())
    }
    fn logits(&mut self, lg: &[f32]) -> Result<()> {
        let o = &mut self.order;
        o.clear();
        o.extend(0..lg.len() as u32);
        o.select_nth_unstable_by(63, |a, b| lg[*b as usize].total_cmp(&lg[*a as usize]).then(a.cmp(b)));
        o.truncate(64);
        o.sort_unstable_by(|a, b| lg[*b as usize].total_cmp(&lg[*a as usize]).then(a.cmp(b)));
        let mx = lg[o[0] as usize] as f64;
        let sum: f64 = lg.iter().map(|&v| (v as f64 - mx).exp()).sum();
        self.f_lse.write_all(&((mx + sum.ln()) as f32).to_le_bytes())?;
        for &t in o.iter() {
            self.f_val.write_all(&lg[t as usize].to_le_bytes())?;
            self.f_ids.write_all(&(t as i32).to_le_bytes())?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        for f in self.f_hid.iter_mut().chain(&mut self.f_probe).chain(&mut self.f_ridx).chain(&mut self.f_rw).chain(&mut self.f_rm)
            .chain(&mut self.f_topk) {
            f.flush()?;
        }
        for f in [&mut self.f_rows, &mut self.f_prow, &mut self.f_val, &mut self.f_ids, &mut self.f_lse, &mut self.f_last] {
            f.flush()?;
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut a: HashMap<String, String> = HashMap::new();
    let av: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i + 1 < av.len() {
        a.insert(av[i].trim_start_matches("--").to_string(), av[i + 1].clone());
        i += 2;
    }
    let get = |k: &str| a.get(k).cloned();
    let model = PathBuf::from(get("model").context("--model DIR")?);
    let dump = PathBuf::from(get("dump").context("--dump M0_DUMP_DIR")?);
    let out = PathBuf::from(get("out").context("--out DIR")?);
    let mode = |m: &str| -> Result<bool> {
        match m {
            "decode" => Ok(false),
            "prefill" => Ok(true),
            x if x.starts_with("prefill+") => Ok(true),
            x => bail!("mode {x}: decode, prefill, prefill+a / prefill+off / prefill+bM (RAM experts: A, none, B with m* = M on the CPU)"),
        }
    };
    let prefill0 = mode(get("mode").as_deref().unwrap_or("decode"))?;
    let rows_step: usize = get("rows").map_or(RMAX, |v| v.parse().unwrap_or(RMAX)).clamp(1, RMAX);
    let max_len: usize = get("max-len").map_or(usize::MAX, |v| v.parse().unwrap_or(usize::MAX));
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dump.join("meta.json")).context("reading the dump meta.json")?)?;
    let tok_raw = std::fs::read(dump.join("tokens.u32"))?;
    let tokens: Vec<u32> = tok_raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let all: Vec<(usize, usize)> = meta["seqs"].as_array().context("meta.json: seqs")?.iter()
        .map(|s| (s["row"].as_u64().unwrap_or(0) as usize, s["length"].as_u64().unwrap_or(0) as usize)).collect();
    let pick = |s: Option<String>| -> Vec<(usize, usize, usize)> {
        let p: Vec<usize> = match s.as_deref() {
            None | Some("all") => (0..all.len()).collect(),
            Some(s) => list(s),
        };
        p.iter().map(|&i| (i, all[i].0, all[i].1.min(max_len))).collect()
    };
    // the passes of this run: (prompt path?, sequences, output folder)
    let mut passes: Vec<(bool, Vec<(usize, usize, usize)>, PathBuf)> = Vec::new();
    // per pass: the RAM experts' place for its prompt passes (cpu_rows, cpu_m), None: the engine's settings
    let mut pass_cpu: Vec<Option<(usize, usize)>> = Vec::new();
    match get("passes") {
        Some(p) => {
            for part in p.split(';').filter(|x| !x.is_empty()) {
                let f: Vec<&str> = part.splitn(3, ':').collect();
                if f.len() != 3 {
                    bail!("--passes: MODE:SEQS:DIR;...");
                }
                passes.push((mode(f[0])?, pick(Some(f[1].to_string())), PathBuf::from(f[2])));
                pass_cpu.push(match f[0] {
                    "prefill+a" => Some((usize::MAX / 2, 0)),
                    "prefill+off" => Some((0, 0)),
                    x if x.starts_with("prefill+b") => Some((0, x[9..].parse().with_context(|| format!("mode {x}"))?)),
                    _ => None,
                });
            }
        }
        None => {
            passes.push((prefill0, pick(get("seqs")), out.clone()));
            pass_cpu.push(None);
        }
    }
    let seqs: Vec<(usize, usize, usize)> = passes.iter().flat_map(|p| p.1.iter().copied()).collect();
    let prefill = passes.iter().any(|p| p.0);
    let time_lens: Vec<usize> = get("time").map_or(Vec::new(), |s| list(&s));
    let time_reps: usize = get("time-reps").map_or(2, |v| v.parse().unwrap_or(2));
    let handoff = get("handoff").is_some_and(|v| v != "0");
    let longest = seqs.iter().map(|s| s.2).chain(time_lens.iter().copied()).max().context("no sequences")?;
    let ctx: usize = get("ctx").map_or(longest.next_multiple_of(256), |v| v.parse().unwrap_or(0));
    if ctx < longest {
        bail!("--ctx {ctx} is below the longest sequence ({longest})");
    }
    if time_lens.iter().any(|&n| n > tokens.len()) {
        bail!("--time: the dump has {} tokens", tokens.len());
    }
    let cards: Vec<i32> = get("cards").map_or(vec![0], |s| list(&s).into_iter().map(|x| x as i32).collect());
    let force = match get("force").as_deref() {
        None => Force::None,
        Some("cpu") => Force::Cpu,
        Some("card") => Force::Card,
        Some(x) => bail!("--force {x}: cpu or card"),
    };
    let pf_need = passes.iter().filter(|p| p.0).flat_map(|p| p.1.iter().map(|s| s.2)).max().unwrap_or(0).max(time_lens.iter().copied().max().unwrap_or(0))
        .max(if handoff { 2048.min(ctx) } else { 0 });
    let opts = Opts {
        ctx,
        nl: get("layers").map_or(usize::MAX, |v| v.parse().unwrap_or(usize::MAX)),
        force,
        reserve: get("reserve-mib").map_or(768, |v| v.parse().unwrap_or(768)) << 20,
        min_free_mib: get("min-free-mib").map_or(768, |v| v.parse().unwrap_or(768)),
        topk_layers: get("topk-layers").map_or(vec![74], |s| list(&s)),
        cuts: get("cuts").map(|s| list(&s)),
        pf_rows: get("pf-rows").map_or(pf_need, |v| v.parse().unwrap_or(pf_need)),
        p2p: get("p2p").is_none_or(|v| v != "0"),
        lanes: get("lanes").map_or(1, |v| v.parse().unwrap_or(1)),
        mtp: get("mtp").is_some_and(|v| v != "0"),
    };
    // --check 1 (or GLM_TF_CHECK=1): the run's arguments without loading anything: card count against GLM_PF_DEAL / GLM_TP_HEAD /
    // --cuts, every --m3 / --m3-post item (name, numeric fields, its sequence and prompt + tokens against the context), the spec
    // variant lists, the pfab sizes, the files named. Prints "glm-tf check: OK ..." (exit 0) or every problem (exit 1). The
    // sequence-length check above (--ctx against the passes' longest sequence) has already run.
    if get("check").is_some_and(|v| v != "0") || std::env::var("GLM_TF_CHECK").is_ok_and(|v| v == "1") {
        let mut errs: Vec<String> = Vec::new();
        let nc = cards.len();
        for k in ["GLM_PF_DEAL", "GLM_TP_HEAD"] {
            if let Ok(v) = std::env::var(k) {
                let n = v.split(',').filter(|x| !x.trim().is_empty()).count();
                if n != nc {
                    errs.push(format!("{k}={v}: {n} shares for {nc} cards"));
                }
            }
        }
        if let Some(c) = &opts.cuts {
            if c.len() + 1 != nc {
                errs.push(format!("--cuts {c:?}: {} cuts for {nc} cards", c.len()));
            }
            if opts.nl != usize::MAX && c.iter().any(|&x| x >= opts.nl) {
                errs.push(format!("--cuts {c:?} past --layers {}", opts.nl));
            }
        }
        if opts.pf_rows > ctx {
            errs.push(format!("--pf-rows {} above --ctx {ctx}", opts.pf_rows));
        }
        let known = ["account", "asyncy0", "asyncy1", "chain0", "chain1", "cpurows", "cpumin", "cpum", "pfpass", "deal", "direct0", "direct1",
            "gd0", "gd1", "gen", "gsteps", "gv0", "gv1", "gvtest", "parktest", "glmttest", "rprof", "route30", "route31", "route32", "glmtgeo", "s2x0", "s2x1", "gw0", "gw1", "gwtest", "hostcpus0", "hostcpus1", "hybrid", "k20", "k21",
            "kc0", "kc1", "kcp0", "kcp1", "kflag0", "kflag1", "kflag2", "kprof", "lanes", "mtpeval", "mtpfeed", "mtpgiven", "pb256", "pbdef",
            "pfa20", "pfa21", "pfa22", "pfa23", "pfab", "pfab2", "pfattn", "pipetest", "pl0", "pl1", "pl2", "cuth0", "cuth1", "dj0", "dj1", "dyn0", "dyn1", "fb20", "fb21", "fdep0", "fdep1", "fdep2", "fdep4", "fdep8", "fdep16", "qs0", "qs1", "selftest", "setlanes1",
            "setlanes2", "setlanes3", "setlanes4", "sgu0", "sgu1", "side0", "side1", "sleep", "spec", "spec2", "specx", "specl", "early0", "early1", "stagedirect0",
            "stagedirect1", "sside0", "sside1", "halves0", "halves1", "reorder", "ttft", "ttfta", "pollbench", "xsteal0", "xsteal1", "flagflush0", "flagflush1", "pfstage0", "pfstage1", "pfa24", "pfa25", "pfa26", "pfa27", "tqdyn0", "tqdyn1", "tqrec0", "tqrec1", "tqwait0", "tqwait1", "tqwait2", "tqidle0", "tqidle1", "tqidle2", "dflags0", "dflags1", "dflags2", "tqchain0", "tqchain1", "xpf0", "xpf1", "ksb", "msteal0", "msteal1", "nodebw", "enginecpu", "smt0", "smt1", "tqmerge0", "tqmerge1", "tqmergestat", "upload", "xup"];
        let nx = match get("m3-tokens") {
            Some(f) => match std::fs::read(f.replace(".u32", ".json")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
                Some(j) if std::path::Path::new(&f).exists() => j.as_array().map_or(0, |a| a.len()),
                _ => { errs.push(format!("--m3-tokens {f}: file or its .json index missing")); 0 }
            },
            None => 0,
        };
        let seq_default: usize = get("m3-seq").map_or(0, |v| v.parse().unwrap_or(0));
        let mut items = 0;
        for key in ["m3", "m3-post"] {
            let Some(l) = get(key) else { continue };
            for what in l.split(',').filter(|x| !x.is_empty()) {
                items += 1;
                let (name, rest) = what.split_once('@').unwrap_or((what, ""));
                let raw: Vec<&str> = rest.split(':').filter(|x| !x.is_empty()).collect();
                let f: Vec<usize> = raw.iter().filter_map(|x| x.parse().ok()).collect();
                if f.len() != raw.len() {
                    errs.push(format!("--{key} {what}: a field is not a number"));
                }
                let pfa2_mask = name.strip_prefix("pfa2").is_some_and(|m| m.parse::<u8>().is_ok_and(|v| v <= 15));
                if !known.contains(&name) && !name.starts_with("gdv") && !pfa2_mask {
                    errs.push(format!("--{key} {what}: unknown item {name}"));
                    continue;
                }
                let setting = matches!(name, "cpurows" | "cpumin" | "cpum" | "pfpass" | "deal" | "reorder" | "sleep" | "glmtgeo" | "ksb" | "nodebw" | "enginecpu");
                if name == "specx" {
                    if get("m3-tokens").is_none() { errs.push(format!("--{key} {what}: specx without --m3-tokens")); }
                    else if f.first().copied().unwrap_or(0) >= nx { errs.push(format!("--{key} {what}: prompt {} of {nx}", f.first().copied().unwrap_or(0))); }
                } else if !setting && !raw.is_empty() || matches!(name, "spec" | "spec2" | "specl" | "account" | "mtpfeed" | "selftest" | "pipetest" | "pfab" | "pfab2" | "lanes") {
                    let si = f.first().copied().unwrap_or(seq_default);
                    if name == "specl" {
                        let nl = get("m3-specl").map_or(0, |l| l.split(';').count());
                        if f.len() != 4 || f[3] >= nl { errs.push(format!("--{key} {what}: specl@SEQ:PROMPT:N:LIST, list of {nl} in --m3-specl")); }
                    }
                    if si >= all.len() {
                        errs.push(format!("--{key} {what}: sequence {si} of {}", all.len()));
                    } else if matches!(name, "spec" | "spec2" | "specl" | "account" | "lanes" | "pipetest") {
                        let len = all[si].1.min(max_len);
                        let pl = f.get(1).copied().unwrap_or(get("m3-prompt").map_or(256, |v| v.parse().unwrap_or(256))).min(len);
                        let n = f.get(2).copied().unwrap_or(get("m3-n").map_or(64, |v| v.parse().unwrap_or(64)));
                        if pl + n + 64 > ctx / opts.lanes.max(1) {
                            errs.push(format!("--{key} {what}: prompt {pl} + {n} tokens past the lane's {} cells", ctx / opts.lanes.max(1)));
                        }
                    }
                }
                if name.starts_with("setlanes") {
                    let n: usize = name[8..].parse().unwrap_or(1);
                    if n > 1 && (ctx / n) % 256 != 0 { errs.push(format!("--{key} {what}: {ctx} cells over {n} lanes")); }
                }
            }
        }
        // spec variants: [s:]NAME[.f][.x][.m][.q][.n][.e][.g][.p][.cN][/1], NAME = plain | kK | autoK? | confX | gate[S][m1] | cK
        for key in ["m3-spec", "m3-spec2", "m3-specx", "m3-specl"] {
            let Some(l) = get(key) else { continue };
            for v in l.split([',', ';']).filter(|x| !x.is_empty()) {
                let n = v.strip_prefix("s:").unwrap_or(v);
                let n = n.strip_suffix("/1").unwrap_or(n);
                let mut parts = n.split('.');
                let base = parts.next().unwrap_or("");
                let mut ok = parts.all(|x| x == "f" || x == "x" || x == "m" || x == "q" || x == "n" || x == "e" || x == "g" || x == "p" || x == "y" || x.strip_prefix('c').is_some_and(|d| d.parse::<usize>().is_ok()));
                let num = |x: &str| x.is_empty() || x.parse::<f32>().is_ok();
                ok &= base == "plain" || base.strip_prefix("conf").is_some_and(|x| !x.is_empty() && num(x))
                    || base.strip_prefix("gate").is_some_and(|x| num(x.strip_suffix("m1").unwrap_or(x)))
                    || base.strip_prefix("auto").is_some_and(num)
                    || base.strip_prefix('k').is_some_and(|x| x.parse::<usize>().is_ok())
                    || base.strip_prefix('c').is_some_and(|x| x.parse::<usize>().is_ok());
                if !ok { errs.push(format!("--{key}: variant {v}")); }
            }
        }
        for key in ["m3-sizes", "m3-sizes2"] {
            if let Some(l) = get(key) {
                for n in list(&l) { if n > ctx { errs.push(format!("--{key}: {n} rows past --ctx {ctx}")); } }
            }
        }
        for k in ["GLM_PLACE_HEAT"] {
            if let Ok(v) = std::env::var(k) { if !std::path::Path::new(&v).exists() { errs.push(format!("{k}={v}: no such file")); } }
        }
        if let Ok(v) = std::env::var("GLM_PICKS") {
            if let Some(d) = std::path::Path::new(&v).parent() { if !d.as_os_str().is_empty() && !d.exists() { errs.push(format!("GLM_PICKS={v}: no folder {}", d.display())); } }
        }
        for p in &passes {
            if let Some(d) = p.2.parent() { if !d.as_os_str().is_empty() && !d.exists() { errs.push(format!("--passes: no folder {}", d.display())); } }
        }
        if errs.is_empty() {
            println!("glm-tf check: OK ({items} items, {} passes, {nc} cards, context {ctx}, prompt rows {})", passes.len(), opts.pf_rows);
            std::process::exit(0);
        }
        for x in &errs { println!("glm-tf check: {x}"); }
        println!("glm-tf check: FAILED ({} problems)", errs.len());
        std::process::exit(1);
    }
    // GLM_ENGINE_CPU: this thread spins on the cards' flags (the server's launcher gives it a hardware thread of the head card's node)
    let ecpu = fe_glm::engine::engine_cpu_before_load();
    let t_load = std::time::Instant::now();
    let mut e = Engine::new(&model, &cards, &opts)?;
    fe_glm::engine::engine_cpu_after_load(ecpu);
    eprintln!("glm: {}", fe_glm::proc_mem());
    eprintln!("glm-tf: loaded in {:.0} s; cards {:?}; {} sequences, {} tokens, context {ctx}, {}", t_load.elapsed().as_secs_f64(), e.ranges(),
        seqs.len(), seqs.iter().map(|s| s.2).sum::<usize>(), if prefill { "prompt path" } else { "decode steps" });
    let load_s = t_load.elapsed().as_secs_f64();
    // --m3 selftest,gen,hybrid,account,kprof,upload,direct0,direct1: the M3 checks and measurements, then exit. An item may name its
    // sequence, prompt length and token count: account@4:600:96 (defaults --m3-seq, --m3-prompt, --m3-n). direct0 / direct1 switch the
    // CPU rows' way into the mailbox (a copy / written in place). --m3-post LIST: the same after the passes (and --m3 does not exit).
    // --m3-tokens FILE (u32 prompts one after the other) with FILE.json ([{kind, offset, length}]): prompts of specx@IDX:N
    let (xt, xi): (Vec<u32>, Vec<(usize, usize, String)>) = match get("m3-tokens") {
        Some(f) => {
            let b = std::fs::read(&f)?;
            let t: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let j: serde_json::Value = serde_json::from_slice(&std::fs::read(f.replace(".u32", ".json"))?)?;
            let i = j.as_array().context("m3-tokens index")?.iter().map(|x| (x["offset"].as_u64().unwrap_or(0) as usize,
                x["length"].as_u64().unwrap_or(0) as usize, x["kind"].as_str().unwrap_or("").to_string())).collect();
            (t, i)
        }
        None => (Vec::new(), Vec::new()),
    };
    let srcs: Vec<String> = meta["seqs"].as_array().map(|a| a.iter().map(|s| s["source"].as_str().unwrap_or("").to_string()).collect()).unwrap_or_default();
    let run_m3 = |e: &mut Engine, m: &str| -> Result<()> {
        for what in m.split(',').filter(|x| !x.is_empty()) {
            e.note = format!("glm-tf item {what}");
            let (name, rest) = what.split_once('@').unwrap_or((what, ""));
            let f: Vec<usize> = rest.split(':').filter_map(|x| x.parse().ok()).collect();
            let setting = matches!(name, "cpurows" | "cpumin" | "cpum" | "pfpass" | "deal" | "reorder" | "glmtgeo" | "ksb" | "nodebw" | "enginecpu");
            let si: usize = if name == "sleep" || setting { 0 } else { f.first().copied().unwrap_or(get("m3-seq").map_or(0, |v| v.parse().unwrap_or(0))) };
            let (row0, len) = all[si];
            let toks = &tokens[row0..row0 + len.min(max_len)];
            let pl: usize = f.get(1).copied().unwrap_or(get("m3-prompt").map_or(256, |v| v.parse().unwrap_or(256))).min(toks.len());
            let n: usize = f.get(2).copied().unwrap_or(get("m3-n").map_or(64, |v| v.parse().unwrap_or(64)));
            let t0 = std::time::Instant::now();
            let rep: Result<String> = (|| Ok(match name {
                "selftest" => e.selftest(toks)?,
                // RAM experts of prompt passes (fe_glm::cpupf): cpurows@R (A up to R rows, 0 off), cpumin@N, cpum@M (B, 0 off), pfpass@N (rows a pass)
                "cpurows" | "cpumin" | "cpum" | "pfpass" => {
                    let v = f.first().copied().unwrap_or(0);
                    match name {
                        "cpurows" => e.pf_cpu_rows = v,
                        "cpumin" => e.pf_cpu_min = v,
                        "cpum" => e.pf_cpu_m = v,
                        _ => e.pf_pass = v,
                    }
                    format!("cpu_rows {}, cpu_min {}, cpu_m {}, pf_pass {}", e.pf_cpu_rows, e.pf_cpu_min, e.pf_cpu_m, e.pf_pass)
                }
                // pfab@SEQ:PRE: TTFT A B B A of --m3-sizes (default 64,200,500,1000,2000,4000), B for every m* of --m3-ms (default 32),
                // A also above 4,096 rows with --m3-abig 1; the tokens of SEQ, repeated as far as the sizes need
                "pfab" | "pfab2" => {
                    // pfab2: the same with --m3-sizes2 / --m3-ms2 (a second set, e.g. the long prompts with fewer variants)
                    let (ks, km) = if name == "pfab2" { ("m3-sizes2", "m3-ms2") } else { ("m3-sizes", "m3-ms") };
                    let sizes = get(ks).map_or(vec![64, 200, 500, 1000, 2000, 4000], |s| list(&s));
                    let ms = get(km).map_or(vec![32], |s| list(&s));
                    let pre = f.get(1).copied().unwrap_or(0);
                    let need = pre + sizes.iter().copied().max().unwrap_or(0);
                    let long: Vec<u32> = tokens[row0..].iter().chain(tokens.iter()).cycle().take(need).copied().collect();
                    // GLM_PFAB2_RUNS: the run count of pfab2 items (GLM_PFAB_RUNS while the item runs)
                    let keep = std::env::var("GLM_PFAB_RUNS").ok();
                    if name == "pfab2" { if let Ok(v) = std::env::var("GLM_PFAB2_RUNS") { unsafe { std::env::set_var("GLM_PFAB_RUNS", v) } } }
                    let r = e.pf_ab(&long, pre, &sizes, &ms, get("m3-abig").is_some_and(|v| v != "0"));
                    match keep { Some(v) => unsafe { std::env::set_var("GLM_PFAB_RUNS", v) }, None => unsafe { std::env::remove_var("GLM_PFAB_RUNS") } }
                    r?
                }
                // pipetest@SEQ:PROMPT:K (lanes = --lanes), lanes@SEQ:PROMPT:N (streams --m3-streams, default 1,2,3,4)
                "pipetest" => e.pipe_test(toks, e.lanes, pl, n)?,
                // parktest@SEQ:A:K:B: the park pool's bit check (fe_glm::park): A = the first A tokens, parked by B (K shared, B in all),
                // restored from RAM and from a file (GLM_PARK_DIR, default /var/tmp/ferrite/glm-park); defaults 1,500 / 200 / 1,800
                "parktest" => {
                    let a = f.get(1).copied().unwrap_or(1500);
                    let k = f.get(2).copied().unwrap_or(200);
                    let b = f.get(3).copied().unwrap_or(1800);
                    let dir = std::path::PathBuf::from(std::env::var("GLM_PARK_DIR").unwrap_or_else(|_| "/var/tmp/ferrite/glm-park".into()));
                    let need = a.max(b) + 1;
                    let t: Vec<u32> = toks.iter().cycle().take(need).copied().collect();
                    e.park_test(&t, a, k, b, dir)?
                }
                "lanes" => e.lanes_bench(toks, &get("m3-streams").map_or(vec![1, 2, 3, 4], |s| list(&s)), pl, n, get("m3-reps").map_or(2, |v| v.parse().unwrap_or(2)))?,
                "xup" => e.xup_bench(get("m3-reps").map_or(20, |v| v.parse().unwrap_or(20)))?,
                // pb256 / pbdef: graph key bound below 2,048 keys for the following items (GLM_PIPE_BOUND=256 / the default)
                // pl0 / pl1: serial graph launches / launches of cards 1.. from their own threads (GLM_PAR_LAUNCH) for the items after;
                // pl2: every card's from its own thread, a started pass's (.f) not waited for by the drafting chain
                "pl0" | "pl1" | "pl2" => {
                    unsafe { std::env::set_var("GLM_PAR_LAUNCH", &name[2..]) };
                    format!("GLM_PAR_LAUNCH {}", &name[2..])
                }
                // glm53-fixed pass-shape switches for the items after (read at every pass; a new key a setting, graphs captured once):
                // cuth: GLM_CUT_HELP (the previous card's o_proj help for a card's first layer right after its own hand-over),
                // dj: GLM_DENSE_JOIN (card 0's dense FFN of both groups in one call), dyn: GLM_LANE_DYN (CPU lane in arrival order),
                // fb2: GLM_FILL_B2 (the rest of a started pass: group B's card-0 part on the second streams)
                // fdepN: GLM_FILL_DEPTH=N for the items after (a started pass runs group A through card 0's first N + 1 MoE layers and
                // the CPU lane serves them while the MTP chain drafts)
                "fdep0" | "fdep1" | "fdep2" | "fdep4" | "fdep8" | "fdep16" => {
                    unsafe { std::env::set_var("GLM_FILL_DEPTH", &name[4..]) };
                    format!("GLM_FILL_DEPTH {}", &name[4..])
                }
                "cuth0" | "cuth1" | "dj0" | "dj1" | "dyn0" | "dyn1" | "fb20" | "fb21" => {
                    let (k, v) = name.split_at(name.len() - 1);
                    let var = match k { "cuth" => "GLM_CUT_HELP", "dj" => "GLM_DENSE_JOIN", "dyn" => "GLM_LANE_DYN", _ => "GLM_FILL_B2" };
                    unsafe { std::env::set_var(var, v) };
                    format!("{var} {v}")
                }
                // GLM_MTP_EARLY for the items after it (the MTP step's sum and head enqueued before its CPU lane)
                "early0" | "early1" => {
                    unsafe { std::env::set_var("GLM_MTP_EARLY", &name[5..]) };
                    format!("GLM_MTP_EARLY {}", &name[5..])
                }
                "pb256" | "pbdef" => {
                    if name == "pb256" { unsafe { std::env::set_var("GLM_PIPE_BOUND", "256") } } else { unsafe { std::env::remove_var("GLM_PIPE_BOUND") } }
                    format!("GLM_PIPE_BOUND {}", std::env::var("GLM_PIPE_BOUND").unwrap_or_else(|_| "default".into()))
                }
                "side0" | "side1" => {
                    e.pipe_side = name == "side1";
                    format!("pipelined steps: shared + card experts {}", if e.pipe_side { "on the side stream" } else { "on the main stream" })
                }
                "setlanes1" | "setlanes2" | "setlanes3" | "setlanes4" => {
                    e.set_lanes(name[8..].parse().unwrap_or(1))?;
                    format!("{} lanes of {} cells", e.lanes, e.ctx)
                }
                "gen" => e.gen_check(&toks[..pl], n, &[], 8)?.0,
                "hybrid" => e.hybrid_bench(toks, pl, &get("m3-sizes").map_or(vec![16, 64, 128, 256, 512], |s| list(&s)))?,
                "account" => e.account(&toks[..pl], n, &[])?,
                // rprof: the decode MoE layer's small kernels one by one, and shared + card experts on one stream vs two, on every
                // --m3-layers layer that is MoE, 1 / 2 / 3 rows
                "rprof" => {
                    let mut r = String::new();
                    for l in get("m3-layers").map_or(vec![3], |s| list(&s)) {
                        for rows in [1usize, 2, 3] {
                            match e.rprof(l, rows, 200) {
                                Ok(v) => r += &v,
                                Err(x) => r += &format!("layer {l}: {x}"),
                            }
                            r.push('\n');
                        }
                    }
                    r
                }
                "kprof" => {
                    let mut r = String::new();
                    for l in get("m3-layers").map_or(vec![0, 3], |s| list(&s)) {
                        for rows in [1usize, 8] {
                            r += &e.kprof(l, rows, pl, 200)?;
                            r.push('\n');
                        }
                    }
                    r
                }
                "gvtest" => e.gv_test()?,
                // glmttest: the card experts' launch geometries (GLM_GLMT_LPR / _DOWN / _WARPS) bit for bit and timed, 1-3 rows x 1-4 picks
                "glmttest" => e.glmt_test()?,
                // gwtest@SEQ:ROWS: glm_gemm8w against glm_gemm8m bit for bit on the cards' matrices, then times at ROWS (default 1,024); gw0 / gw1: GLM_GW
                "gwtest" => e.gw_test(f.get(1).copied().unwrap_or(1024))?,
                "gw0" | "gw1" => format!("FP8 GEMMs of >= GLM_GW_MIN rows: {}", if e.set_gw(name == "gw1") { "glm_gemm8w (128 x 64 tiles)" } else { "glm_gemm8m" }),
                // pfattn@0:ROWS:REPS: prompt-path attention of one window at the positions GLM_PFA_POS (default 8192,16384,30000)
                // on every --m3-layers layer, kernel groups timed by event marks
                "pfattn" => {
                    let rows = f.get(1).copied().unwrap_or(1024);
                    let reps = f.get(2).copied().unwrap_or(3);
                    let mut r = String::new();
                    for p in std::env::var("GLM_PFA_POS").map_or(vec![8192, 16384, 30000], |v| list(&v)) {
                        for l in get("m3-layers").map_or(vec![0, 1, 3], |s| list(&s)) {
                            r += &e.pfattn(l, p, rows, reps).unwrap_or_else(|x| format!("layer {l} at {p}: FAILED {x:#}"));
                            r.push('\n');
                        }
                    }
                    r
                }
                // gsteps@SEQ:PROMPT:N: the prompt, 24 warm-up tokens, then N one-row graph steps inside cuProfilerStart / Stop
                // (nsys --capture-range=cudaProfilerApi records only these)
                "gsteps" => {
                    e.feed(&toks[..pl], 0, fe_glm::dec::Path::Auto)?;
                    let warm = e.greedy(pl, 24, &[])?;
                    let pos = pl + warm.len();
                    e.reset_dstats();
                    unsafe { cuProfilerStart() };
                    let o = e.greedy(pos, n, &[])?;
                    unsafe { cuProfilerStop() };
                    format!("{} graph steps at positions {pos}..: {}", o.len(), e.dstats.line())
                }
                "qs0" | "qs1" => {
                    e.set_qs(name == "qs1");
                    format!("q_b / W_k^T heads of a decode step: {}", if name == "qs1" { "split over the layer's card and its peers" } else { "all on the layer's card" })
                }
                x if x.starts_with("pfa2") && x[4..].parse::<u8>().is_ok() => {
                    let m = x[4..].parse::<u8>().unwrap_or(0) & 15;
                    e.set_pfa2(m);
                    format!("rows past 2,048 keys: MLA scores by {}, output by {}; indexer scores by {}; top-k by {}", if m & 1 != 0 { "glm_attn_sc2" } else { "glm_bgemm_f4" },
                        if m & 2 != 0 { "glm_attn_out2" } else { "glm_attn_out" }, if m & 4 != 0 { "glm_idx_score2k" } else { "glm_idx_score4" },
                        if m & 8 != 0 { "glm_topk2" } else { "glm_topk" })
                }
                // s2x0 / s2x1: GLM_SIDE2 (card experts on their own side stream beside the shared expert in pipelined steps)
                // route30 / route31: GLM_ROUTE3 (post norm + router logits + pick in one launch for decode groups of 1-2 rows)
                "route30" | "route31" | "route32" => {
                    let m = name.as_bytes()[6] - b'0';
                    e.set_route3(m);
                    format!("post norm + router: {}", ["three kernels + copies + flag", "glm_route3", "glm_route3 with mailbox + flag"][m as usize])
                }
                "s2x0" | "s2x1" => {
                    e.set_side2(name == "s2x1");
                    format!("card experts beside the shared expert: {}", if name == "s2x1" { "own stream" } else { "after it" })
                }
                // glmtgeo@G0:G1:G2:G3:D0:D1:D2:D3:WG:WD: the card experts' launch geometry (lanes a row for 1 / 2 / 3-4 / more sharing tokens,
                // gu then down, then warps a block)
                "glmtgeo" => {
                    let f: Vec<u32> = rest.split(':').filter_map(|x| x.parse().ok()).collect();
                    if f.len() != 10 {
                        anyhow::bail!("glmtgeo@{rest}: 10 numbers");
                    }
                    e.set_glmt_geo([f[0], f[1], f[2], f[3]], [f[4], f[5], f[6], f[7]], f[8], f[9])?;
                    format!("glmt geometry gu {:?} down {:?} warps {},{}", &f[0..4], &f[4..8], f[8], f[9])
                }
                "sgu0" | "sgu1" => {
                    e.set_sgu(name == "sgu1");
                    format!("shared expert gate | up: {}", if name == "sgu1" { "one GEMM" } else { "two GEMMs" })
                }
                "kc0" | "kc1" => {
                    e.set_kcopy(name == "kc1");
                    format!("copies through the pinned staging: {}", if name == "kc1" { "copy kernels" } else { "memcpy nodes" })
                }
                x if x.starts_with("gdv") => {
                    let v = &x[3..];
                    let ok = e.set_gdv(if v == "off" || v.is_empty() { None } else { Some(v) });
                    format!("long-k FP8 GEMMs (with gd1): {}{}", if v == "off" || v.is_empty() { "glm_gemm8d" } else { v }, if ok { "" } else { " (NO SUCH VARIANT: glm_gemm8d)" })
                }
                "gd0" | "gd1" => {
                    e.set_kern3(None, None, Some(name == "gd1"));
                    format!("FP8 GEMMs of up to 16 rows, k >= 8192: {}", if name == "gd1" { "glm_gemm8d (8 stages)" } else { "not glm_gemm8d" })
                }
                "k20" | "k21" => {
                    e.set_kern(None, Some(name == "k21"));
                    format!("rms / gemv / router_pick: {}", if name == "k21" { "k2.rs versions" } else { "first versions" })
                }
                "gv0" | "gv1" => {
                    e.set_gv(name == "gv1");
                    format!("FP8 GEMMs of up to 16 rows, k >= 8192: {}", if name == "gv1" { "glm_gemv8" } else { "not glm_gemv8" })
                }
                "upload" => e.upload_bench(get("m3-reps").map_or(2, |v| v.parse().unwrap_or(2)))?,
                // mtpeval@SEQ:LEN: teacher-forced MTP acceptance (depth 1) over the first LEN tokens of the sequence
                "mtpeval" => {
                    let len = if f.len() > 1 { f[1] } else { toks.len() }.min(toks.len());
                    let t0 = std::time::Instant::now();
                    let (c, am, at) = e.mtp_eval(&toks[..len])?;
                    format!("sequence {si} (source {}): {len} tokens, {c} MTP rows: top-1 = the main model's pick of the next row {am} ({:.2}%), = the text's token {at} ({:.2}%); {:.1} s",
                        srcs.get(si).cloned().unwrap_or_default(), 100.0 * am as f64 / c.max(1) as f64, 100.0 * at as f64 / c.max(1) as f64, t0.elapsed().as_secs_f64())
                }
                // mtpfeed@SEQ:PROMPT: the prompt through the prompt path, then through decode steps; after each, 3 drafts with their
                // confidences and the FNV of the last draft logits row: the MTP layer's prompt pass must give its decode steps' rows
                "mtpfeed" => {
                    let mut r = String::new();
                    let mut prev: Option<(Vec<u32>, u64)> = None;
                    for path in [fe_glm::dec::Path::Card, fe_glm::dec::Path::Decode, fe_glm::dec::Path::Card] {
                        e.mtp_reset();
                        let fs = e.feed(&toks[..pl], 0, path)?;
                        let mut seq = toks[..pl].to_vec();
                        seq.push(fe_glm::dec::argmax(e.last_logits()));
                        let (d, c) = e.mtp_draft(&seq, 0, pl, 3, true)?;
                        let h = e.mtp_logits_fnv();
                        let same = prev.as_ref().map_or("first".to_string(), |p| if p.0 == d && p.1 == h { "SAME as the run before".into() } else { "DIFFERS from the run before".into() });
                        r += &format!("prompt {pl} through {} path ({:.2} s): drafts {d:?} confidences {c:?} last-row logits fnv {h:x}: {same}\n",
                            if fs.card_path { "the prompt" } else { "the decode-step" }, fs.secs);
                        prev = Some((d, h));
                    }
                    r
                }
                // mtpgiven@SEQ:LEN: the MTP rows over the dump's own final states (chain f, after layer 77) and tokens, top-64 / lse per row
                // into OUT/mtp_given/s<SEQ>.{ids.i32,val.f32,lse.f32} (the torch reference runs the same rows)
                "mtpgiven" => {
                    let len = if f.len() > 1 { f[1] } else { toks.len() }.min(toks.len());
                    let (row0, _) = all[si];
                    let hid = e.cfg.hid;
                    let hf = std::fs::File::open(dump.join("hidden/h_f_L77.bf16"))?;
                    let dir = out.join("mtp_given");
                    std::fs::create_dir_all(&dir)?;
                    let mut fi = create(&dir, &format!("s{si}.ids.i32"))?;
                    let mut fvv = create(&dir, &format!("s{si}.val.f32"))?;
                    let mut fl = create(&dir, &format!("s{si}.lse.f32"))?;
                    let mut raw = vec![0u8; RMAX * hid * 2];
                    let mut order: Vec<u32> = Vec::new();
                    e.mtp_reset();
                    let t0 = std::time::Instant::now();
                    let mut j = 0;
                    while j + 1 < len {
                        let m = RMAX.min(len - 1 - j);
                        use std::os::unix::fs::FileExt;
                        hf.read_exact_at(&mut raw[..m * hid * 2], ((row0 + j) * hid * 2) as u64)?;
                        let h: Vec<u16> = raw[..m * hid * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                        e.mtp_put_states(&h, j)?;
                        let mut w = |_q: usize, lg: &[f32]| -> Result<()> {
                            order.clear();
                            order.extend(0..lg.len() as u32);
                            order.select_nth_unstable_by(63, |a, b| lg[*b as usize].total_cmp(&lg[*a as usize]).then(a.cmp(b)));
                            order.truncate(64);
                            order.sort_unstable_by(|a, b| lg[*b as usize].total_cmp(&lg[*a as usize]).then(a.cmp(b)));
                            let mx = lg[order[0] as usize] as f64;
                            let sum: f64 = lg.iter().map(|&v| (v as f64 - mx).exp()).sum();
                            fl.write_all(&((mx + sum.ln()) as f32).to_le_bytes())?;
                            for &t in order.iter() {
                                fvv.write_all(&lg[t as usize].to_le_bytes())?;
                                fi.write_all(&(t as i32).to_le_bytes())?;
                            }
                            Ok(())
                        };
                        e.mtp_rows_logits(toks, j, j + m, &mut w)?;
                        j += m;
                    }
                    fi.flush()?; fvv.flush()?; fl.flush()?;
                    format!("sequence {si}: {} MTP rows over the dump's states in {:.1} s -> {dir:?}", len - 1, t0.elapsed().as_secs_f64())
                }
                // spec@SEQ:PROMPT:N: plain decode and drafted decode of N tokens after the first PROMPT tokens; variants --m3-spec
                // (comma list: plain, kK, auto, autoK (kmax), cK (copy rows K + MTP auto), confX (auto, confidence bar X/100); prefix s: =
                // seeded sampling at temperature 0.8). The list runs forwards then backwards (A B B A). Every run's tokens and logits rows
                // (FNV) are compared with the first plain run of the same picker.
                // spec2: the same with the variant list --m3-spec2 (a second list in the same load, e.g. plain,k3 for A B B A of a switch)
                // specx@IDX:N: prompt IDX of --m3-tokens (whole), N tokens, variants --m3-spec
                // specl@SEQ:PROMPT:N:LIST: spec with list LIST (0-based) of --m3-specl (lists separated by ';')
                "spec" | "spec2" | "specx" | "specl" => {
                    let (toks, pl, n): (&[u32], usize, usize) = if name == "specx" {
                        let (o, l, _) = xi.get(si).cloned().context("specx: no such prompt in --m3-tokens")?;
                        (&xt[o..o + l], l, f.get(1).copied().unwrap_or(256))
                    } else {
                        (toks, pl, n)
                    };
                    if name == "specx" {
                        eprintln!("glm-tf: specx prompt {si} ({}), {pl} tokens", xi[si].2);
                    }
                    let list = match name {
                        "spec2" => get("m3-spec2"),
                        "specl" => get("m3-specl").and_then(|l| l.split(';').nth(f.get(3).copied().unwrap_or(0)).map(|x| x.to_string())),
                        "specx" => get("m3-specx").or_else(|| get("m3-spec")),
                        _ => get("m3-spec"),
                    }.unwrap_or_else(|| "plain,k1,k2,k3,auto".into());
                    let vs: Vec<String> = list.split(',').map(|x| x.to_string()).collect();
                    let order: Vec<String> = vs.iter().cloned().chain(vs.iter().rev().cloned()).collect();
                    let mut refs: std::collections::HashMap<bool, (Vec<u32>, Vec<u64>)> = std::collections::HashMap::new();
                    let mut model = fe_glm::spec::Model::default();
                    let mut r = String::new();
                    for v in &order {
                        e.note = format!("glm-tf item {what} variant {v}");
                        let (samp, name) = match v.strip_prefix("s:") { Some(x) => (true, x), None => (false, v.as_str()) };
                        // suffix /1: every row of a pass in one group (no A / B overlap of the cards with the CPU lane)
                        let (name, one_group) = match name.strip_suffix("/1") { Some(x) => (x, true), None => (name, false) };
                        let mut g = fe_glm::spec::Greedy;
                        let mut sd = fe_glm::spec::Seeded::new(get("m3-seed").map_or(1234, |x| x.parse().unwrap_or(1234)), 0.8);
                        let pk: &mut dyn fe_glm::spec::Picker = if samp { &mut sd } else { &mut g };
                        let mut so = fe_glm::spec::SpecOpts::default();
                        if one_group {
                            so.split = Some(|r| r);
                        }
                        let q0 = e.stats.tq[6];
                        let a0 = e.tq_acc();
                        let o = if name == "plain" {
                            e.plain_run(&toks[..pl], n, pk)?
                        } else {
                            // kK fixed, autoK adaptive (kmax K), confX bar X%, gate / gateS confidence-gated chains (stop S%), cK copy rows;
                            // a suffix .f starts the pass early (GLM_FILL) while the deeper drafts are made
                            // suffixes after dots: .f (fill), .q (fast confidences), .n (no probe draft with a fixed k), .e / .g (early MTP catch-up, with the guess row), .p (prelaunch, fixed k), .cN (copy runs of up to N rows beside the base policy), .x (cost-aware
                            // stop), .m (measured monotone calibration of the gate, GLM_DRAFT_CAL), e.g. gatem1.c7.f, gatem1.x.m
                            let mut parts = name.split('.');
                            let name = parts.next().unwrap_or("");
                            for sfx in parts {
                                if sfx == "x" {
                                    so.cost = true;
                                } else if sfx == "m" {
                                    so.cal = true;
                                } else if sfx == "f" {
                                    so.fill = true;
                                } else if sfx == "q" {
                                    so.fast_conf = true;
                                } else if sfx == "n" {
                                    so.noprobe = true;
                                } else if sfx == "e" {
                                    so.early = so.early.max(1);
                                } else if sfx == "g" {
                                    so.early = 2;
                                } else if sfx == "p" {
                                    so.prelaunch = true;
                                } else if sfx == "y" {
                                    so.copy2 = true;
                                } else if let Some(n) = sfx.strip_prefix('c') {
                                    so.copy = n.parse()?;
                                } else {
                                    bail!("spec variant suffix .{sfx}");
                                }
                            }
                            if let Some(x) = name.strip_prefix("conf") {
                                so.conf_min = x.parse::<f32>()? / 100.0;
                            } else if let Some(x) = name.strip_prefix("gate") {
                                // gate, gateS (stop S%), gatem1 (at least one draft a pass)
                                so.conf_policy = true;
                                let (x, m1) = match x.strip_suffix("m1") { Some(y) => (y, true), None => (x, false) };
                                if m1 { so.kmin = 1; }
                                if !x.is_empty() { so.stop_cum = x.parse::<f32>()? / 100.0; }
                            } else if let Some(k) = name.strip_prefix("auto") {
                                if !k.is_empty() { so.kmax = k.parse()?; }
                            } else if let Some(k) = name.strip_prefix('k') {
                                so.k = Some(k.parse()?);
                            } else if let Some(k) = name.strip_prefix('c') {
                                so.copy = k.parse()?;
                            } else {
                                bail!("spec variant {name}");
                            }
                            e.spec_run(&toks[..pl], n, &so, pk, &mut model)?
                        };
                        let same = match refs.get(&samp) {
                            None => {
                                refs.insert(samp, (o.toks.clone(), o.fnv.clone()));
                                "reference".to_string()
                            }
                            Some((t, h)) => {
                                let m = t.len().min(o.toks.len());
                                let dt = (0..m).find(|&i| t[i] != o.toks[i]);
                                let dh = (0..m.min(h.len()).min(o.fnv.len())).find(|&i| h[i] != o.fnv[i]);
                                match (dt, dh) {
                                    (None, None) if t.len() == o.toks.len() => format!("SAME tokens and logits rows as the reference ({m})"),
                                    _ => format!("DIFFERS from the reference: first token difference {dt:?}, first logits row difference {dh:?}, lengths {} / {}", t.len(), o.toks.len()),
                                }
                            }
                        };
                        let pool = 100.0 * (e.stats.tq[6] - q0) / o.stats.t_total.max(1e-9);
                        let acc = e.tq_acc().minus(&a0);
                        r += &format!("{}{name}{}: {} | CPU pool busy {pool:.0}% [epoch {:.1}-{:.1}] | {same}\n", if samp { "sampled " } else { "greedy " }, if one_group { "/1" } else { "" }, o.stats.line(), o.stats.ep.0, o.stats.ep.1);
                        r += &format!("    CPU lane detail, a pass: {}\n", acc.line(o.stats.passes as f64));
                        if name != "plain" {
                            r += &format!("    pipelined passes: {}\n    {}\n", o.pipe.line(), o.mtp.line());
                            r += &format!("    {}\n", fe_glm::spec::fixed_line(&o.stats, &o.pipe, &o.mtp));
                        } else {
                            r += &format!("    decode steps: {}\n", e.dstats.line());
                        }
                    }
                    r += &format!("model after the runs: acceptance {:?}, pass ms by rows {:?}, drafting ms {:?}\n",
                        model.acc.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                        model.t_rows.iter().map(|x| x.round()).collect::<Vec<_>>(), model.t_draft.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>());
                    r
                }
                "sleep" => {
                    std::thread::sleep(std::time::Duration::from_secs(f.first().copied().unwrap_or(60) as u64));
                    "slept".to_string()
                }
                "chain0" | "chain1" => {
                    e.chain = name == "chain1";
                    format!("one-row graph steps: {}", if e.chain { "all cards launched at the start (chained)" } else { "a card launched when the one before it has finished" })
                }
                "kflag0" | "kflag1" | "kflag2" => {
                    e.set_kflag(name[5..].parse().unwrap_or(0));
                    format!("hand-shake flags on the cards: {}", ["stream write / wait", "kernels that write / poll, the stream's wait behind the poll", "kernels that write / poll"][e.kflag() as usize])
                }
                "tqwait0" | "tqwait1" | "tqwait2" => {
                    let m = e.set_tq_wait(name[6..].parse().unwrap_or(0));
                    format!("engine thread waits for the CPU pool by {}", ["spinning", "mwaitx", "a futex sleep"][m as usize])
                }
                "ksb" => {
                    // ksb@MASK:N:PF (glm53-tail): fe-tq's superblock-pass kernel for the row counts in MASK (bit r-1), N superblocks a pass, PF prefetch
                    use std::sync::atomic::Ordering::Relaxed;
                    let (mk, n, p) = (f.first().copied().unwrap_or(0), f.get(1).copied().unwrap_or(4), f.get(2).copied().unwrap_or(0));
                    fe_tq::kern::KSB.store((mk & 15) as u8, Relaxed);
                    fe_tq::kern::KSB_N.store(n.clamp(1, 8), Relaxed);
                    fe_tq::kern::KSB_PF.store(p != 0, Relaxed);
                    format!("fe-tq kernel: superblock passes for row mask {} ({} superblocks a pass, prefetch {})", mk & 15, n.clamp(1, 8), p != 0)
                }
                "tqmerge0" | "tqmerge1" => {
                    e.tq_merge = name == "tqmerge1";
                    format!("CPU lane chain: same-layer row groups {}", if e.tq_merge { "merged when both are in (needs tqchain1 tqrec1)" } else { "separate" })
                }
                "tqmergestat" => {
                    use std::sync::atomic::Ordering::Relaxed;
                    let (p, d) = (fe_glm::engine::MERGE_PAIRS.swap(0, Relaxed), fe_glm::engine::MERGE_DONE.swap(0, Relaxed));
                    format!("GLM_TQ_MERGE since the last tqmergestat: {d} of {p} same-layer group pairs merged ({:.1}%)", 100.0 * d as f64 / p.max(1) as f64)
                }
                "smt0" | "smt1" => {
                    let on = e.set_tq_smt(name == "smt1");
                    format!("CPU pool SMT helpers: {}", if on { "on (FE_TQ_SMT)" } else { "off" })
                }
                "msteal0" | "msteal1" => {
                    let on = e.set_tq_msteal(name == "msteal1");
                    format!("CPU lane socket-0 slice tails: {}", if on { "shared with the socket-1 copies (FE_TQ_MIRROR)" } else { "owner only" })
                }
                "xpf0" | "xpf1" => {
                    let on = e.set_tq_xpf(name == "xpf1");
                    format!("CPU lane node copy: {}", if on { "record lines prefetched first" } else { "plain copy" })
                }
                "tqchain0" | "tqchain1" => {
                    e.tq_chain = name == "tqchain1";
                    format!("CPU lane of a pipelined pass: {}", if e.tq_chain { "one fe-tq chain (needs tqrec1)" } else { "one fe-tq call a layer and group" })
                }
                "dflags0" | "dflags1" | "dflags2" => {
                    let m = e.set_dflags(name[6..].parse().unwrap_or(0));
                    format!("hand-shake flags the cards wait on: {}", ["pinned host memory (polled over PCIe)", "done flags in card memory", "done + peer start flags in card memory"][m as usize])
                }
                "tqidle0" | "tqidle1" | "tqidle2" => {
                    let m = e.set_tq_idle(name[6..].parse().unwrap_or(0));
                    format!("CPU pool threads wait between jobs by {}", ["spinning", "mwaitx (C0)", "mwaitx (C1 hint)"][m as usize])
                }
                "nodebw" => e.node_bench_report(f.first().copied().unwrap_or(3) as f64, f.get(1).copied().unwrap_or(0) as u32)?,
                "enginecpu" => {
                    // enginecpu@N (glm53-tail W8): the engine (this) thread pinned to cpu N from here on (buffers stay where they are)
                    let c = f.first().copied().unwrap_or(35);
                    fe_glm::engine::pin_thread(c);
                    format!("engine thread on cpu {c} (now on {})", unsafe { libc::sched_getcpu() })
                }
                "pollbench" => e.poll_bench(f.first().copied().unwrap_or(5) as f64, f.get(1).copied().unwrap_or(2), f.get(2).copied().unwrap_or(4))?,
                "flagflush0" | "flagflush1" => {
                    fe_glm::engine::FLAG_FLUSH.store(name == "flagflush1", std::sync::atomic::Ordering::Relaxed);
                    format!("host flag writes the cards poll: {}", if name == "flagflush1" { "flushed from the CPU caches" } else { "left in the cache" })
                }
                "pfstage0" | "pfstage1" => {
                    // read by the prompt path at every window (GLM_PF_CPU_STAGE)
                    unsafe { std::env::set_var("GLM_PF_CPU_STAGE", if name == "pfstage1" { "1" } else { "0" }) };
                    format!("prompt path: CPU result rows {}", if name == "pfstage1" { "copied to the layer card during the CPU run" } else { "read by fin from pinned host memory" })
                }
                "xsteal0" | "xsteal1" => {
                    let on = e.set_tq_xsteal(name == "xsteal1");
                    format!("CPU experts: units of other nodes at the end of a call {}", if on { "taken" } else { "not taken" })
                }
                "hostcpus0" | "hostcpus1" => {
                    let n = fe_glm::engine::place_cuda_threads(name == "hostcpus1");
                    format!("CUDA driver threads ({n}): {}", if name == "hostcpus1" { "on the SMT siblings except the engine CPU" } else { "on the engine CPU" })
                }
                "tqrec0" | "tqrec1" => {
                    e.tq_rec = name == "tqrec1";
                    format!("CPU lane: {}", if e.tq_rec { "fe-tq reads the mailbox records and writes the mailbox rows (run_rec)" } else { "x converted and results copied on the engine thread" })
                }
                "tqdyn0" | "tqdyn1" => {
                    let on = e.set_tq_dyn(name == "tqdyn1");
                    format!("CPU experts: {}", if on { "in-node dynamic executor + faster 1-4 row kernels (glm53-dec)" } else { "executor and kernels before glm53-dec" })
                }
                "kcp0" | "kcp1" => {
                    e.mb_kcp = name == "kcp1";
                    format!("picks and activation record to the mailbox: {}", if e.mb_kcp { "copy kernel" } else { "stream copies" })
                }
                // deal@A:B:C:D: shares of the uploaded experts per card from the next pass on; asyncy0 / asyncy1: GLM_PF_ASYNC_Y
                "deal" => e.set_deal(&f.iter().map(|&x| x as f64).collect::<Vec<_>>())?,
                // reorder@R: GLM_PF_REORDER_ROWS at run time (up to the start's buffers); ttft@SEQ:ROWS:REPS / ttfta@...: TTFT of ROWS rows
                // (tokens of SEQ repeated as far as needed) through the upload pass / A, REPS runs (default 2)
                "reorder" => format!("reordered windows for passes of up to {} rows", e.set_reorder(f.first().copied().unwrap_or(0))),
                "ttft" | "ttfta" => {
                    let rows = f.get(1).copied().unwrap_or(600);
                    let reps = f.get(2).copied().unwrap_or(2).max(1);
                    let long: Vec<u32> = tokens[row0..].iter().chain(tokens.iter()).cycle().take(rows).copied().collect();
                    e.ttft_rows(&long, 0, rows, reps, name == "ttfta")?
                }
                "halves0" | "halves1" => format!("prompt-path uploads in halves with the next layer prefetched: {}", e.set_halves(name == "halves1")),
                "sside0" | "sside1" => format!("prompt-path shared expert: {}", if e.set_shared_side(name == "sside1") { "on the side stream beside the routed experts" } else { "before the routed experts" }),
                "asyncy0" | "asyncy1" => format!("result copies of the prompt path: {}", if e.set_async_y(name == "asyncy1") { "event-ordered, beside the experts" } else { "one by one after all cards" }),
                "stagedirect0" | "stagedirect1" => {
                    let on = e.set_stage_direct(name == "stagedirect1");
                    format!("near store threads' expert uploads: {}", if on { "by the copy threads (GLM_PF_STAGE_ALL=2)" } else { "by the engine thread (pageable, as before)" })
                }
                "direct0" | "direct1" => {
                    e.mb_direct = name == "direct1";
                    format!("CPU rows of a one-row step: {}", if e.mb_direct { "written into the mailbox" } else { "copied into the mailbox" })
                }
                x => bail!("--m3 {x}: selftest, gen, hybrid, account, kprof, upload, sleep, direct0|1, chain0|1, kflag0|1|2, kcp0|1, tqwait0|1|2, tqidle0|1|2, dflags0|1|2, tqchain0|1, xpf0|1, ksb@MASK:N:PF, msteal0|1, smt0|1, tqmerge0|1, tqmergestat, nodebw@SECS:MODE, enginecpu@N, tqdyn0|1, tqrec0|1, hostcpus0|1, xsteal0|1, pfstage0|1, flagflush0|1, pollbench@SECS:ROWS:NODE"),
            }))();
            // a failed item is reported and the list goes on (a session costs a 30-minute load)
            let rep = rep.unwrap_or_else(|x| {
                // a watchdog error leaves card work queued behind a flag: release it, so the next item does not hang
                let un = match e.unstick() {
                    Ok(true) => "streams released and drained".to_string(),
                    Ok(false) => "a stream is still busy after the release".to_string(),
                    Err(u) => format!("release failed: {u:#}"),
                };
                format!("FAILED: {x:#} ({un})")
            });
            for l in rep.lines() {
                eprintln!("glm-tf: M3 {what}: {l}");
            }
            eprintln!("glm-tf: M3 {what} took {:.1} s ({})", t0.elapsed().as_secs_f64(), chrono_now());
        }
        Ok(())
    };
    if let Some(m) = get("m3") {
        run_m3(&mut e, &m)?;
        if get("m3-post").is_none() {
            eprintln!("glm-tf: done");
            std::process::exit(0);
        }
    }
    let (nl, hid, vocab) = (e.nl, e.cfg.hid, e.cfg.vocab);
    let keep: Vec<usize> = get("keep").map_or(vec![2, 5, 17, 37, 57, 77], |s| list(&s)).into_iter().filter(|&l| l < nl).collect();
    let moe: Vec<usize> = (0..nl).filter(|&l| !e.cfg.dense[l]).collect();
    let tl = e.topk_layers.clone();
    let mut run_pass = |e: &mut Engine, prefill: bool, seqs: &[(usize, usize, usize)], out: &Path| -> Result<(Vec<serde_json::Value>, usize, Vec<String>, fe_glm::engine::Stats, f64)> {
    let s0 = e.stats;
    std::fs::create_dir_all(&out)?;
    let mut o = Out {
        nl, hid,
        f_rows: create(&out, "rows.i32")?,
        f_hid: keep.iter().map(|l| create(&out, &format!("hidden/h_L{l:02}.bf16"))).collect::<Result<_>>()?,
        f_probe: (0..nl).map(|l| create(&out, &format!("probe/p_L{l:02}.bf16"))).collect::<Result<_>>()?,
        f_prow: create(&out, "probe/rows.i32")?,
        f_ridx: moe.iter().map(|l| create(&out, &format!("route/r_L{l:02}.idx.u8"))).collect::<Result<_>>()?,
        f_rw: moe.iter().map(|l| create(&out, &format!("route/r_L{l:02}.w.f32"))).collect::<Result<_>>()?,
        f_rm: moe.iter().map(|l| create(&out, &format!("route/r_L{l:02}.margin.f32"))).collect::<Result<_>>()?,
        f_topk: tl.iter().map(|l| create(&out, &format!("topk/t_L{l:02}.i16"))).collect::<Result<_>>()?,
        f_val: create(&out, "final/top.val.f32")?,
        f_ids: create(&out, "final/top.ids.i32")?,
        f_lse: create(&out, "final/lse.f32")?,
        f_last: create(&out, &format!("hidden/h_last_L{:02}.bf16", nl - 1))?,
        keep: keep.clone(), moe: moe.clone(), tl: tl.clone(), order: Vec::with_capacity(vocab), rec: vec![0i16; 2048],
    };
    let mut out_seqs = Vec::new();
    let mut out_row = 0usize;
    let t_run = std::time::Instant::now();
    let mut pf_lines: Vec<String> = Vec::new();
    for &(si, row0, len) in seqs {
        let toks = &tokens[row0..row0 + len];
        e.preload_embeddings(toks)?;
        let long = len > 2048;
        let t_seq = std::time::Instant::now();
        if prefill {
            let mut cb = |po: &PfOut| -> Result<()> {
                let l = po.layer;
                for pos in 0..len {
                    o.hidden(l, pos, len, &po.hid[pos * hid..(pos + 1) * hid])?;
                    if !po.ids.is_empty() {
                        o.route(l, &po.ids[pos * 8..(pos + 1) * 8], &po.wts[pos * 8..(pos + 1) * 8], po.mrg[pos])?;
                    }
                    if long {
                        if let Some(i) = o.tl.iter().position(|&x| x == l) {
                            o.topk(i, pos, po.lists.map(|v| &v[pos * 2048..(pos + 1) * 2048]))?;
                        }
                    }
                }
                Ok(())
            };
            let st = e.prefill(toks, 0, Some(&mut cb))?;
            pf_lines.push(format!("sequence {si}: {}", st.line()));
            eprintln!("glm-tf: prompt pass, {}", pf_lines.last().unwrap());
            let mut p = 0;
            while p < len {
                let n = RMAX.min(len - p);
                e.head_rows(p, n)?;
                for r in 0..n {
                    o.row(row0 + p + r, p + r, len)?;
                    o.logits(&e.logits.as_slice()[r * vocab..(r + 1) * vocab])?;
                }
                p += n;
            }
        } else {
            let mut p = 0;
            while p < len {
                let n = rows_step.min(len - p);
                e.step(&toks[p..p + n], p)?;
                let h = e.hid_all.as_slice();
                for r in 0..n {
                    let pos = p + r;
                    o.row(row0 + pos, pos, len)?;
                    for l in 0..nl {
                        o.hidden(l, pos, len, &h[(l * RMAX + r) * hid..(l * RMAX + r + 1) * hid])?;
                    }
                    for &l in &moe {
                        o.route(l, &e.route_ids[(l * RMAX + r) * 8..(l * RMAX + r + 1) * 8], &e.route_w[(l * RMAX + r) * 8..(l * RMAX + r + 1) * 8],
                            e.route_m[l * RMAX + r])?;
                    }
                    if long {
                        for i in 0..tl.len() {
                            o.topk(i, pos, Some(&e.lists.as_slice()[(i * RMAX + r) * 2048..(i * RMAX + r + 1) * 2048]))?;
                        }
                    }
                    o.logits(&e.logits.as_slice()[r * vocab..(r + 1) * vocab])?;
                }
                p += n;
            }
        }
        let s = t_seq.elapsed().as_secs_f64();
        eprintln!("glm-tf: sequence {si}: {len} tokens in {s:.1} s ({:.1} tokens/s); total {:.0} s", len as f64 / s,
            t_run.elapsed().as_secs_f64());
        out_seqs.push(serde_json::json!({"seq": si, "dump_row": row0, "length": len, "out_row": out_row, "long": long}));
        out_row += len;
    }
    o.flush()?;
    let mut st = e.stats;
    st.steps -= s0.steps; st.rows -= s0.rows; st.t_step -= s0.t_step; st.t_cpu -= s0.t_cpu; st.t_wait -= s0.t_wait;
    st.ram_picks -= s0.ram_picks; st.card_picks -= s0.card_picks; st.ram_experts -= s0.ram_experts;
    let run_s = t_run.elapsed().as_secs_f64();
    Ok((out_seqs, out_row, pf_lines, st, run_s))
    };
    let mut results = Vec::new();
    for (pi, (pfm, sq, dir)) in passes.iter().enumerate() {
        let keep = (e.pf_cpu_rows, e.pf_cpu_m);
        if let Some((r, m)) = pass_cpu[pi] {
            (e.pf_cpu_rows, e.pf_cpu_m) = (r, m);
            eprintln!("glm-tf: pass {} into {}: RAM experts of prompt passes: cpu_rows {r}, cpu_m {m}", pi + 1, dir.display());
        }
        let r = run_pass(&mut e, *pfm, sq, dir);
        (e.pf_cpu_rows, e.pf_cpu_m) = keep;
        let r = r?;
        results.push((pfm, dir.clone(), r));
    }
    // timed prompt passes
    let mut timed = Vec::new();
    for &n in &time_lens {
        for rep in 0..time_reps {
            let st = e.prefill(&tokens[..n], 0, None)?;
            eprintln!("glm-tf: TIMED prompt pass of {n} rows, run {}: {}", rep + 1, st.line());
            timed.push(serde_json::json!({"rows": n, "run": rep + 1, "total_s": st.t_total, "stream_wait_s": st.t_stream_wait, "stream_busy_s": st.t_stream_busy,
                "stream_gb": st.stream_bytes as f64 / 1e9, "routed_gemm_s": st.t_routed, "dense_gemm_s": st.t_dense, "attention_s": st.t_attn,
                "cpu_s": st.t_cpu, "copies_s": st.t_xfer, "copies_gb": st.xfer_bytes as f64 / 1e9, "sums_s": st.t_fin, "handover_s": st.t_handoff,
                "handover_gb": st.handoff_bytes as f64 / 1e9, "sub_windows": st.sub_windows, "jobs": st.jobs, "pairs_home": st.pairs_home,
                "pairs_peer": st.pairs_peer}));
        }
    }
    let mut hand = Vec::new();
    if handoff {
        for rows in [1usize, 8, 2048.min(e.pf_rows()), e.pf_rows()] {
            if rows == 0 {
                continue;
            }
            let iters = if rows <= 8 { 2000 } else { 20 };
            for (a, b, tp, th) in e.handoff_bench(rows, iters)? {
                eprintln!("glm-tf: HAND-OVER of {rows} rows ({:.3} MB) card {a} -> card {b}: peer copy {:.1} us, host-staged {:.1} us", (rows * hid * 2) as f64 / 1e6,
                    tp * 1e6, th * 1e6);
                hand.push(serde_json::json!({"rows": rows, "from": a, "to": b, "peer_us": if tp.is_nan() { None } else { Some(tp * 1e6) }, "host_us": th * 1e6}));
            }
        }
    }
    for (pfm, out, (out_seqs, out_row, pf_lines, st, run_s)) in results {
        let m = serde_json::json!({
            "model": model, "dump": dump, "layers": nl, "rows_per_step": rows_step, "context": ctx, "n_tokens": out_row,
            "mode": if *pfm { "prefill" } else { "decode" },
            "seqs": out_seqs, "keep_layers": keep, "moe_layers": moe, "topk_layers": tl,
            "card_ranges": e.ranges().iter().map(|r| vec![r.start, r.end]).collect::<Vec<_>>(),
            "kernel_arch": fe_glm::KARCH,
            "p2p": e.p2p, "prompt_passes": pf_lines, "timed_prompt_passes": timed, "handover": hand,
            "stats": {"steps": st.steps, "rows": st.rows, "step_s": st.t_step, "cpu_expert_s": st.t_cpu, "wait_ready_s": st.t_wait,
                "topk_checked": st.topk_checked, "topk_bad": st.topk_bad, "ram_picks": st.ram_picks, "card_picks": st.card_picks, "ram_expert_runs": st.ram_experts,
                "load_s": load_s, "run_s": run_s},
        });
        std::fs::write(out.join("meta.json"), serde_json::to_vec_pretty(&m)?)?;
        if st.steps > 0 {
            eprintln!("glm-tf: {} tokens in {:.1} s of steps ({:.2} tokens/s, {:.1} ms a step): CPU experts {:.1} s, waiting for the card {:.1} s; \
                picks RAM {} / card {}; top-k lists checked {} bad {}", st.rows, st.t_step, st.rows as f64 / st.t_step, 1e3 * st.t_step / st.steps as f64, st.t_cpu, st.t_wait,
                st.ram_picks, st.card_picks, st.topk_checked, st.topk_bad);
        }
    }
    if let Some(m) = get("m3-post") {
        run_m3(&mut e, &m)?;
    }
    eprintln!("glm-tf: done");
    // the cards' buffers belong to several contexts: leave without running their destructors
    std::process::exit(0);
}

unsafe extern "C" {
    fn cuProfilerStart() -> i32;
    fn cuProfilerStop() -> i32;
}
