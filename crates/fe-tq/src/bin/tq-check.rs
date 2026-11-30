//! Check of the t-format kernels and the executor against the canonical arithmetic (test tool, feature `cref`).
//!
//! 1. Kernel: real experts of a model folder (the test pack), all nine formats. The scalar reference
//!    (`fe_tq::spec`, the text of ARITH.md) computes h and y for 8 activation rows; the AVX2 serial expert must
//!    give the same bits for 1 to 8 rows, taken as the first rows and as a scattered subset (so a row's bits do
//!    not depend on the rows it is run with). t2g16 and t2g32 do not occur in model-v1: their experts are the low
//!    two bit planes of real t3g16 / t3g32 experts (valid t2 bytes with real scales).
//! 2. Format bench: the C kernel the format was measured with (`cref/tq_ref.c`) on the same bytes. It sums in
//!    another order and uses libm's expf, so this is a closeness check, not a bitwise one.
//! 3. Executor: both placements and the store's serial path against the serial experts, bitwise.
//!
//! `--dump DIR` writes test vectors (inputs and reference outputs) for other implementations of ARITH.md.
use anyhow::{Context, Result, bail};
use fe_tq::exec::{Exec, Pick, Placement, Src, Store, out_rows};
use fe_tq::kern::{Act, ExpertParts, Serial};
use fe_tq::model::{Entry, blob_layout, read_pack};
use fe_tq::pool::{Pool, Topo};
use fe_tq::{Fmt, HID, INTER, RMAX, spec};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::Duration;

unsafe extern "C" {
    fn tq_ref_expert(q: *const *const u8, meta: *const *const u8, b: i32, g: i32, r: i32, x: *const f32, h_out: *mut f32, y_out: *mut f32);
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    fn gauss(&mut self) -> f32 {
        let (u1, u2) = (self.unit() + 1e-12, self.unit());
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

/// One expert in memory as three padded (q, meta) parts.
struct Blob {
    fmt: Fmt,
    q: [Vec<u8>; 3],
    meta: [Vec<u8>; 3],
}

impl Blob {
    fn read(f: &File, e: &Entry, fmt: Fmt) -> Result<Blob> {
        let lay = blob_layout(e.fmt);
        let mut b = Blob { fmt, q: Default::default(), meta: Default::default() };
        for t in 0..3 {
            let (rows, nsb) = if t < 2 { (INTER, HID / 256) } else { (HID, INTER / 256) };
            let mut q = vec![0u8; rows * nsb * e.fmt.q_sb()];
            f.read_exact_at(&mut q, e.offset + lay[t].0 as u64)?;
            if fmt.bits != e.fmt.bits {
                q = q.chunks_exact(e.fmt.q_sb()).flat_map(|c| c[..fmt.q_sb()].to_vec()).collect();
            }
            q.resize(q.len() + 64, 0);
            let mut m = vec![0u8; rows * nsb * fmt.meta_sb() + 64];
            f.read_exact_at(&mut m[..rows * nsb * fmt.meta_sb()], e.offset + lay[t].1 as u64)?;
            b.q[t] = q;
            b.meta[t] = m;
        }
        Ok(b)
    }
    fn parts(&self) -> ExpertParts {
        ExpertParts { fmt: self.fmt, q: [self.q[0].as_ptr(), self.q[1].as_ptr(), self.q[2].as_ptr()], meta: [self.meta[0].as_ptr(), self.meta[1].as_ptr(), self.meta[2].as_ptr()] }
    }
}

fn diff_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Row masks for a call of r rows out of the 8 reference rows: the first r, and a scattered set of r.
fn masks(r: usize) -> [u8; 2] {
    let scattered = [0b1000_0000u8, 0b0100_0010, 0b0101_0010, 0b1010_0101, 0b1011_0110, 0b0111_1011, 0b1111_1101, 0b1111_1111];
    [((1u16 << r) - 1) as u8, scattered[r - 1]]
}

fn main() -> Result<()> {
    let mut pack = PathBuf::from("pack");
    let mut per = 2usize;
    let mut dump: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pack" => pack = args.next().context("--pack DIR")?.into(),
            "--per-format" => per = args.next().context("--per-format N")?.parse()?,
            "--dump" => dump = Some(args.next().context("--dump DIR")?.into()),
            _ => bail!("usage: tq-check [--pack DIR] [--per-format N] [--dump DIR]"),
        }
    }
    let index = read_pack(&pack.join("pack.json"))?;
    let find = |f: Fmt| index.iter().find(|(g, _)| *g == f).map(|(_, v)| v.as_slice());
    // (format to test, source format, file, entries)
    let mut cases: Vec<(Fmt, Fmt, usize, Vec<Entry>)> = Vec::new();
    let mut files: Vec<File> = Vec::new();
    for f in Fmt::ALL {
        let src = if find(f).is_some() { f } else { Fmt { bits: 3, group: f.group } };
        let ents = find(src).with_context(|| format!("the pack has neither {} nor {}", f.tag(), src.tag()))?;
        files.push(File::open(pack.join(format!("{}.bin", src.tag())))?);
        // derived formats take experts the t3 test does not use
        let skip = if src == f { 0 } else { per };
        cases.push((f, src, files.len() - 1, ents.iter().skip(skip).take(per).cloned().collect()));
    }
    let mut fail = 0usize;

    // 8 activation rows of different size (so every row has its own steps), quantised by the scalar text
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let x: Vec<f32> = (0..RMAX * HID).map(|i| rng.gauss() * [1.0f32, 0.37, 2.5, 0.05, 11.0, 1.0, 0.8, 4.0][i / HID]).collect();
    let mut xq = vec![0i8; RMAX * HID];
    let dx: Vec<f32> = (0..RMAX * HID / 256).map(|b| spec::quant_block(&x[b * 256..], &mut xq[b * 256..])).collect();
    let mut ax = Act::new(HID);
    ax.quant(&x, RMAX);
    let quant_same = (0..RMAX).all(|r| ax.xq_row(r) == &xq[r * HID..(r + 1) * HID] && diff_bits(ax.dx_row(r), &dx[r * 24..(r + 1) * 24]) == 0);
    println!("activation quantiser (AVX2 against the scalar text, 8 rows x 6144): {}", if quant_same { "identical" } else { "DIFFERENT" });
    fail += !quant_same as usize;
    ax.set_codes(&xq, &dx, RMAX);

    let mut blobs: Vec<Blob> = Vec::new();
    for (f, _, file, ents) in &cases {
        for e in ents {
            blobs.push(Blob::read(&files[*file], e, *f)?);
        }
    }
    // the scalar reference: (h, y) of every expert for the 8 rows
    let xqr: Vec<&[i8]> = xq.chunks_exact(HID).collect();
    let dxr: Vec<&[f32]> = dx.chunks_exact(HID / 256).collect();
    let t = std::time::Instant::now();
    let refs: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)> = std::thread::scope(|s| {
        let hs: Vec<_> = blobs
            .iter()
            .map(|b| {
                let (xqr, dxr) = (&xqr, &dxr);
                s.spawn(move || spec::expert(b.fmt, [&b.q[0], &b.q[1], &b.q[2]], [&b.meta[0], &b.meta[1], &b.meta[2]], xqr, dxr))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("scalar reference: {} experts x 8 rows in {:.1} s", blobs.len(), t.elapsed().as_secs_f64());

    println!("== 1. kernel: AVX2 serial expert against the scalar reference (bitwise) ==");
    println!("{:<7} {:<13} {:>7} {:>16} {:>12} {:>10}", "format", "source", "experts", "rows per call", "values", "different");
    let mut ser = Serial::new();
    let (mut total_vals, mut total_runs) = (0usize, 0usize);
    let mut y = vec![0f32; RMAX * HID];
    for (ci, (f, src, _, ents)) in cases.iter().enumerate() {
        let (mut vals, mut bad) = (0usize, 0usize);
        for ei in 0..ents.len() {
            let b = &blobs[ci * per + ei];
            let (hr, yr) = &refs[ci * per + ei];
            for r in 1..=RMAX {
                for mask in masks(r) {
                    unsafe { ser.run(&b.parts(), &ax.rows(mask), r, y.as_mut_ptr()) };
                    let rows: Vec<usize> = (0..RMAX).filter(|i| mask >> i & 1 == 1).collect();
                    for (k, &row) in rows.iter().enumerate() {
                        bad += diff_bits(&y[k * HID..(k + 1) * HID], &yr[row]) + diff_bits(&ser.h.as_slice()[k * INTER..(k + 1) * INTER], &hr[row]);
                        vals += HID + INTER;
                    }
                    total_runs += 1;
                }
            }
            if yr.iter().flatten().all(|v| *v == 0.0) || yr.iter().flatten().any(|v| !v.is_finite()) {
                println!("  {} expert {ei}: reference output is all zero or not finite", f.tag());
                fail += 1;
            }
        }
        println!("{:<7} {:<13} {:>7} {:>16} {:>12} {:>10}", f.tag(), if src == f { "model-v1".to_string() } else { format!("{} planes", src.tag()) }, ents.len(), "1-8, 2 sets", vals, bad);
        total_vals += vals;
        fail += bad;
    }
    println!("kernel: {total_runs} expert runs, {total_vals} values compared");

    println!("== 2. format bench kernel (C, other summation order, libm expf): closeness ==");
    let (mut worst_y, mut worst_h) = (0f64, 0f64);
    for (ci, (f, ..)) in cases.iter().enumerate() {
        let b = &blobs[ci * per];
        let parts = b.parts();
        let (mut yc, mut hc) = (vec![0f32; RMAX * HID], vec![0f32; RMAX * INTER]);
        unsafe { tq_ref_expert(parts.q.as_ptr(), parts.meta.as_ptr(), f.bits as i32, f.group as i32, RMAX as i32, x.as_ptr(), hc.as_mut_ptr(), yc.as_mut_ptr()) };
        let (hr, yr) = &refs[ci * per];
        for r in 0..RMAX {
            let rel = |a: &[f32], b: &[f32]| {
                let rms = (b.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
                a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0f64, f64::max) / rms
            };
            worst_h = worst_h.max(rel(&hc[r * INTER..(r + 1) * INTER], &hr[r]));
            worst_y = worst_y.max(rel(&yc[r * HID..(r + 1) * HID], &yr[r]));
        }
    }
    println!("9 formats x 8 rows: largest difference / rms of the row: h {worst_h:.2e}, y {worst_y:.2e}");
    if worst_y > 2e-2 || worst_h > 1e-3 {
        println!("  too far from the format bench kernel");
        fail += 1;
    }
    // accuracy of the fixed exp recipe against f64
    let mut worst_e = 0f64;
    for i in 0..2_000_000 {
        let g = -30.0 + 60.0 * (i as f32 / 2_000_000.0);
        let want = g as f64 / (1.0 + (-(g as f64)).exp());
        worst_e = worst_e.max(((spec::swiglu(g, 1.0) as f64 - want) / want.abs().max(1e-30)).abs());
    }
    println!("silu by the fixed recipe against f64, g in [-30, 30]: largest relative error {worst_e:.2e}");
    fail += (worst_e > 1e-6) as usize;

    if let Some(dir) = &dump {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("x_f32.bin"), bytes_of(&x))?;
        std::fs::write(dir.join("xq_i8.bin"), bytes_of(&xq))?;
        std::fs::write(dir.join("dx_f32.bin"), bytes_of(&dx))?;
        let mut list = Vec::new();
        for (ci, (f, src, _, ents)) in cases.iter().enumerate() {
            let (hr, yr) = &refs[ci * per];
            std::fs::write(dir.join(format!("{}_h_f32.bin", f.tag())), bytes_of(&hr.concat()))?;
            std::fs::write(dir.join(format!("{}_y_f32.bin", f.tag())), bytes_of(&yr.concat()))?;
            list.push(format!(
                "{{\"format\": \"{}\", \"blob_file\": \"{}\", \"blob_offset\": {}, \"blob_format\": \"{}\", \"model_layer\": {}, \"model_expert\": {}, \"h\": \"{}_h_f32.bin\", \"y\": \"{}_y_f32.bin\"}}",
                f.tag(), pack.join(format!("{}.bin", src.tag())).display(), ents[0].offset, src.tag(), ents[0].layer, ents[0].expert, f.tag(), f.tag()
            ));
        }
        std::fs::write(dir.join("vectors.json"), format!("{{\"rows\": 8, \"x\": \"x_f32.bin [8][6144] f32\", \"xq\": \"xq_i8.bin [8][6144] i8\", \"dx\": \"dx_f32.bin [8][24] f32\", \"h\": \"[8][2048] f32\", \"y\": \"[8][6144] f32\", \"note\": \"a t2 format with a t3 blob_format uses the first 64 bytes of each 96-byte superblock of q\", \"experts\": [\n{}\n]}}\n", list.join(",\n")))?;
        println!("test vectors written to {}", dir.display());
    }

    println!("== 3. executor: whole and striped placement against the serial experts (bitwise) ==");
    let topo = Topo::detect();
    println!("topology: {} nodes x {} cores, cpus {:?}", topo.nodes(), topo.tpn(), topo.flat());
    let mut pool = Pool::new(&topo.flat(), Duration::from_millis(2));
    let mut srcs = Vec::new();
    for (f, src, file, ents) in &cases {
        for e in ents {
            srcs.push(Src { file: *file, offset: e.offset, src: *src, fmt: *f, node: srcs.len() % topo.nodes() });
        }
    }
    let mut rng = Rng(4242);
    let mut calls: Vec<(usize, Vec<Pick>)> = Vec::new();
    for &r in &[1usize, 2, 4, 6, 8, 3, 6, 8] {
        for full in [true, false] {
            let all = ((1u16 << r) - 1) as u8;
            let n = 1 + (rng.next() % 8) as usize;
            calls.push((r, (0..n).map(|_| Pick { expert: (rng.next() % srcs.len() as u64) as u32, rows: if full { all } else { ((rng.next() as u8) & all).max(1) } }).collect()));
        }
    }
    // one call that names every expert once on all 8 rows
    calls.push((8, (0..srcs.len()).map(|e| Pick { expert: e as u32, rows: 255 }).collect()));
    // expected output: the reference rows of each (pick, row)
    let want: Vec<Vec<f32>> = calls
        .iter()
        .map(|(_, picks)| {
            let mut o = Vec::new();
            for p in picks {
                for row in 0..RMAX {
                    if p.rows >> row & 1 == 1 {
                        o.extend_from_slice(&refs[p.expert as usize].1[row]);
                    }
                }
            }
            o
        })
        .collect();
    for placement in [Placement::Whole, Placement::Striped] {
        let store = Store::load(&mut pool, &topo, placement, &files, &srcs, true)?;
        let (pages, wrong) = store.check_nodes(64);
        let mut bad = 0usize;
        let mut vals = 0usize;
        if placement == Placement::Whole {
            // the store's serial path, every expert, 1 and 6 rows
            for e in 0..srcs.len() {
                for r in [1usize, 6] {
                    unsafe { store.run_serial(e, &ax.rows(((1u16 << r) - 1) as u8), r, &mut ser, y.as_mut_ptr()) };
                    for k in 0..r {
                        bad += diff_bits(&y[k * HID..(k + 1) * HID], &refs[e].1[k]);
                    }
                    vals += r * HID;
                }
            }
        }
        let mut ex = Exec::new(pool, store);
        for rep in 0..3 {
            for ((r, picks), w) in calls.iter().zip(&want) {
                let mut out = vec![f32::NAN; out_rows(picks) * HID];
                ex.run(&xq, &dx, *r, picks, &mut out);
                bad += diff_bits(&out, w);
                vals += out.len();
                if rep == 0 && out.iter().any(|v| !v.is_finite()) {
                    fail += 1;
                }
            }
        }
        println!("{placement:?}: {} calls x 3, {vals} values compared, {bad} different; memory: {pages} pages sampled, {wrong} on another node, {} MB in huge pages", calls.len(), fe_tq::mem::anon_huge_bytes() >> 20);
        fail += bad + wrong;
        let (p, _store) = ex.into_parts();
        pool = p;
    }
    if fail != 0 {
        println!("FAILED: {fail} differences");
        std::process::exit(1);
    }
    println!("PASS: bit-exact against the canonical arithmetic");
    Ok(())
}
