//! Checks and timings of the t-format expert kernels.
//!
//!   glmt-check acc <cases dir> [vec dir]          correctness against the float64 reference (cases from kgpu/mkcases.py), the
//!                                          bit-exact host model, and the determinism checks
//!   glmt-check vec <vectors dir>           bit equality with the CPU reference vectors (kcpu/vectors, ARITH.md)
//!   glmt-check speed <model dir> <layer> [experts]   launches on real experts of one layer (mixed formats)
//!   glmt-check fmt [experts]               one format at a time on random blobs (speed does not depend on the data)
//!
//! Pick the card with CUDA_VISIBLE_DEVICES=<GPU uuid>. GLMT_LPR_GU / GLMT_LPR_DOWN / GLMT_WARPS_DOWN override the
//! work split; GLMT_ITERS the launches per timing.
use anyhow::{Context as _, Result, bail};
use fe_cuda::{Context, DevPtr, DeviceBuffer, Stream};
use fe_glmt::*;
use std::time::Instant;

const NFF: usize = 2048;
const HID: usize = 6144;

fn rd_f32(path: &str) -> Result<Vec<f32>> {
    let b = std::fs::read(path).with_context(|| path.to_string())?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}
fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 11) as usize % n
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.unit().max(1e-7), self.unit());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos()
    }
}
fn l2(a: &[f32]) -> f64 {
    a.iter().map(|v| *v as f64 * *v as f64).sum::<f64>().sqrt()
}
fn l2d(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>().sqrt()
}
fn bits_differ(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn open() -> Result<(std::sync::Arc<Context>, Stream, Glmt)> {
    let ctx = Context::new(0)?;
    let s = Stream::new()?;
    let mut k = Glmt::new(NFF as u32, HID as u32)?;
    let tab = |name: &str, def: [u32; 4]| -> [u32; 4] {
        match std::env::var(name) {
            Ok(v) => {
                let p: Vec<u32> = v.split(',').map(|x| x.parse().unwrap()).collect();
                if p.len() == 1 { [p[0]; 4] } else { [p[0], p[1], p[2], p[3]] }
            }
            Err(_) => def,
        }
    };
    k.lpr_gu = tab("GLMT_LPR_GU", k.lpr_gu);
    k.lpr_down = tab("GLMT_LPR_DOWN", k.lpr_down);
    k.warps_gu = env_u32("GLMT_WARPS_GU", k.warps_gu);
    k.warps_down = env_u32("GLMT_WARPS_DOWN", k.warps_down);
    let (rg, rd) = k.regs()?;
    println!("card: {} ({} SMs), kernels built for {}; registers b1/b2/b4/b8: gate+up {:?}, down {:?}; lanes/row for 1 / 2 / 3-4 / 5-8 tokens an expert: gate+up {:?} ({} warps a block), down {:?} ({} warps)",
        ctx.name(), ctx.sm_count()?, KARCH, rg, rd, k.lpr_gu, k.warps_gu, k.lpr_down, k.warps_down);
    Ok((ctx, s, k))
}
fn upload(blob: &[u8]) -> Result<DeviceBuffer<u8>> {
    let mut b = DeviceBuffer::<u8>::alloc(blob.len() + BLOB_SLACK)?;
    b.copy_from(blob)?;
    Ok(b)
}

// ---- acc -------------------------------------------------------------------------------------------------------

struct Run {
    hf: Vec<f32>,
    hq: Vec<i8>,
    hd: Vec<f32>,
    y: Vec<f32>,
}
/// `share` = the entry to use (most tokens an expert), 0 = by the token count.
unsafe fn run_pairs(k: &Glmt, s: &Stream, ws: &Ws, desc: DevPtr, x: DevPtr, ids: &[i32], topk: u32, share: u32) -> Result<Run> {
    let np = ids.len() as u32;
    let idb = DeviceBuffer::from_slice(ids)?;
    // poison the outputs so a pair that is not written cannot pass by leftovers
    s.memset_d32(ws.y.ptr(), 0x7fc0_0000, ws.y.len())?;
    s.memset_d32(ws.hf.ptr(), 0x7fc0_0000, ws.hf.len())?;
    unsafe {
        k.quantize(s, ws, x, HID as u32, np / topk)?;
        k.experts(s, ws, desc, idb.ptr(), np, topk, if share == 0 { np / topk } else { share })?;
    }
    s.sync()?;
    let (hq, hd) = act_split(&ws.ha.to_vec()?, ws.max_pairs, NFF);
    Ok(Run { hf: ws.hf.to_vec()?, hq, hd, y: ws.y.to_vec()? })
}

#[derive(Default, Clone)]
struct Acc {
    n: usize,
    y_sum: f64,
    y_max: f64,
    h_sum: f64,
    h_max: f64,
    el_max: f64,
    model_bits: usize,
    det_bits: usize,
    cpu_bits: usize,
    cpu_vals: usize,
    cases: usize,
}

fn acc(dir: &str, vdir: Option<&str>) -> Result<()> {
    let (_ctx, s, k) = open()?;
    let index = std::fs::read_to_string(format!("{dir}/index.tsv"))?;
    let cases: Vec<(String, Fmt)> = index.lines().filter(|l| !l.is_empty()).map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f[0].to_string(), Fmt { bits: f[1].parse().unwrap(), group: f[2].parse().unwrap() })
    }).collect();
    let n = cases.len();
    let mut blobs = Vec::new();
    let mut bufs = Vec::new();
    let mut desc = Vec::new();
    for (name, f) in &cases {
        let blob = std::fs::read(format!("{dir}/{name}.blob"))?;
        if blob.len() != layout(*f, NFF, HID).1 {
            bail!("{name}: blob size {} != layout", blob.len());
        }
        let b = upload(&blob)?;
        desc.push(Desc { base: b.ptr().0, bits: f.bits, group: f.group });
        bufs.push(b);
        blobs.push(blob);
    }
    desc.push(Desc::default()); // index n: an expert that is not on the card
    let descb = DeviceBuffer::from_slice(&desc)?;
    let ws = k.ws(8, 64)?;
    let mut per: std::collections::BTreeMap<Fmt, Acc> = Default::default();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let t_all = Instant::now();
    for (i, (name, f)) in cases.iter().enumerate() {
        let x = rd_f32(&format!("{dir}/{name}.x"))?;
        let yref = rd_f32(&format!("{dir}/{name}.y"))?;
        let href = rd_f32(&format!("{dir}/{name}.h"))?;
        assert!(x.len() == 8 * HID && yref.len() == 8 * HID && href.len() == 8 * NFF);
        let xb = DeviceBuffer::from_slice(&x)?;
        let a = acc_entry(&mut per, *f);
        a.cases += 1;
        // A: all 8 rows pick the expert
        let ra = unsafe { run_pairs(&k, &s, &ws, descb.ptr(), xb.ptr(), &[i as i32; 8], 1, 0)? };
        let rms = l2(&yref) / ((8 * HID) as f64).sqrt();
        for r in 0..8 {
            let (yr, yy) = (&yref[r * HID..(r + 1) * HID], &ra.y[r * HID..(r + 1) * HID]);
            let e = l2d(yy, yr) / l2(yr);
            let eh = l2d(&ra.hf[r * NFF..(r + 1) * NFF], &href[r * NFF..(r + 1) * NFF]) / l2(&href[r * NFF..(r + 1) * NFF]);
            a.n += 1;
            a.y_sum += e;
            a.y_max = a.y_max.max(e);
            a.h_sum += eh;
            a.h_max = a.h_max.max(eh);
            let em = yy.iter().zip(yr).map(|(p, q)| (*p as f64 - *q as f64).abs()).fold(0f64, f64::max) / rms;
            a.el_max = a.el_max.max(em);
        }
        // bit-exact host model
        let (parts, _) = layout(*f, NFF, HID);
        let blob = &blobs[i];
        let un = |p: &Part| unpack(&blob[p.q_off..p.q_off + p.q_bytes], &blob[p.meta_off..p.meta_off + p.meta_bytes], p.rows, p.cols, *f);
        let (pg, dg) = un(&parts[0]);
        let (pu, du) = un(&parts[1]);
        let (pd, dd) = un(&parts[2]);
        let (aqd, add) = act_split(&ws.xa.to_vec()?, 8, HID);
        let mut bad = 0usize;
        for r in 0..8 {
            let (xq, xd) = act_q8(&x[r * HID..(r + 1) * HID]);
            bad += xq.iter().zip(&aqd[r * HID..]).filter(|(p, q)| p != q).count();
            bad += bits_differ(&xd, &add[r * HID / 256..(r + 1) * HID / 256]);
            let h: Vec<f32> = (0..NFF).map(|j| {
                let g = row_dot(&pg[j * HID..(j + 1) * HID], &dg[j * 24..(j + 1) * 24], &xq, &xd);
                let u = row_dot(&pu[j * HID..(j + 1) * HID], &du[j * 24..(j + 1) * 24], &xq, &xd);
                swiglu(g, u)
            }).collect();
            bad += bits_differ(&h, &ra.hf[r * NFF..(r + 1) * NFF]);
            let (hq, hd) = act_q8(&h);
            bad += hq.iter().zip(&ra.hq[r * NFF..]).filter(|(p, q)| p != q).count();
            bad += bits_differ(&hd, &ra.hd[r * NFF / 256..(r + 1) * NFF / 256]);
            let y: Vec<f32> = (0..HID).map(|o| row_dot(&pd[o * NFF..(o + 1) * NFF], &dd[o * 8..(o + 1) * 8], &hq, &hd)).collect();
            bad += bits_differ(&y, &ra.y[r * HID..(r + 1) * HID]);
        }
        a.model_bits += bad;
        // the CPU scalar reference's vectors for this case (written by glm53-kcpu's tq-vec), when present
        if let Some(v) = vdir {
            let i8f = |ext: &str| -> Result<Vec<i8>> { Ok(std::fs::read(format!("{v}/{name}.{ext}"))?.iter().map(|b| *b as i8).collect()) };
            let (xq, xd) = (i8f("xq")?, rd_f32(&format!("{v}/{name}.xd"))?);
            let (hv, hq, hd, yv) = (rd_f32(&format!("{v}/{name}.h"))?, i8f("hq")?, rd_f32(&format!("{v}/{name}.hd"))?, rd_f32(&format!("{v}/{name}.y"))?);
            assert!(xq.len() == 8 * HID && xd.len() == 8 * 24 && hv.len() == 8 * NFF && hq.len() == 8 * NFF && hd.len() == 64 && yv.len() == 8 * HID);
            let off = xq.iter().zip(&aqd).filter(|(p, q)| p != q).count() + bits_differ(&xd, &add[..8 * 24])
                + bits_differ(&hv, &ra.hf[..8 * NFF]) + hq.iter().zip(&ra.hq).filter(|(p, q)| p != q).count()
                + bits_differ(&hd, &ra.hd[..64]) + bits_differ(&yv, &ra.y[..8 * HID]);
            a.cpu_bits += off;
            a.cpu_vals += 8 * (HID + 24 + NFF + NFF + 8 + HID);
        }
        // determinism: the same launch again; 3 of 8 rows; 1 row; 5 of 6 rows among two other experts and an absent one
        let mut det = 0usize;
        let rb = unsafe { run_pairs(&k, &s, &ws, descb.ptr(), xb.ptr(), &[i as i32; 8], 1, 0)? };
        det += bits_differ(&ra.y[..8 * HID], &rb.y[..8 * HID]) + bits_differ(&ra.hf[..8 * NFF], &rb.hf[..8 * NFF]);
        let ii = i as i32;
        // 3 of 8 rows through the b8 and the b4 entry
        for share in [0u32, 4] {
            let rc = unsafe { run_pairs(&k, &s, &ws, descb.ptr(), xb.ptr(), &[ii, -1, -1, ii, -1, ii, -1, -1], 1, share)? };
            for r in [0usize, 3, 5] {
                det += bits_differ(&ra.y[r * HID..(r + 1) * HID], &rc.y[r * HID..(r + 1) * HID]);
            }
        }
        // 1 row (b1), 2 rows (b2), 4 rows (b4), 8 rows one expert each through b1
        let r1 = unsafe { run_pairs(&k, &s, &ws, descb.ptr(), xb.ptr(), &[ii], 1, 0)? };
        det += bits_differ(&ra.y[..HID], &r1.y[..HID]);
        let r2 = unsafe { run_pairs(&k, &s, &ws, descb.ptr(), xb.ptr(), &[ii, ii], 1, 0)? };
        det += bits_differ(&ra.y[..2 * HID], &r2.y[..2 * HID]);
        let r4 = unsafe { run_pairs(&k, &s, &ws, descb.ptr(), xb.ptr(), &[ii, ii, ii, ii], 1, 0)? };
        det += bits_differ(&ra.y[..4 * HID], &r4.y[..4 * HID]);
        let own: Vec<i32> = (0..8).map(|t| if t == 6 { ii } else { ((i + 1 + t) % n) as i32 }).collect();
        let r8 = unsafe { run_pairs(&k, &s, &ws, descb.ptr(), xb.ptr(), &own, 1, 1)? };
        det += bits_differ(&ra.y[6 * HID..7 * HID], &r8.y[6 * HID..7 * HID]);
        let (o1, o2, absent) = (((i + 1) % n) as i32, ((i + 2) % n) as i32, n as i32);
        let mut ids = Vec::new();
        for t in 0..6usize {
            let mut row = [o1, o2, absent, -1];
            if t != 1 {
                row[t % 4] = ii;
            }
            ids.extend_from_slice(&row);
        }
        let re = unsafe { run_pairs(&k, &s, &ws, descb.ptr(), xb.ptr(), &ids, 4, 0)? };
        let mut seen = 0;
        for (p, id) in ids.iter().enumerate() {
            if *id == ii {
                let t = p / 4;
                det += bits_differ(&ra.y[t * HID..(t + 1) * HID], &re.y[p * HID..(p + 1) * HID]);
                seen += 1;
            }
        }
        assert!(seen == 5);
        // the weighted sum: device against fma in pair order over the per-pair results
        let w: Vec<f32> = (0..24).map(|_| rng.unit() * 0.5).collect();
        let (wb, idb) = (DeviceBuffer::from_slice(&w)?, DeviceBuffer::from_slice(&ids)?);
        let out = DeviceBuffer::<f32>::zeroed(6 * HID)?;
        unsafe { k.combine(&s, &ws, descb.ptr(), idb.ptr(), wb.ptr(), 24, 4, out.ptr(), HID as u32, false)? };
        s.sync()?;
        let outv = out.to_vec()?;
        for t in 0..6 {
            let want: Vec<f32> = (0..HID).map(|o| {
                let mut acc = 0f32;
                for kk in 0..4 {
                    let p = t * 4 + kk;
                    if ids[p] >= 0 && ids[p] != absent {
                        acc = w[p].mul_add(re.y[p * HID + o], acc);
                    }
                }
                acc
            }).collect();
            det += bits_differ(&want, &outv[t * HID..(t + 1) * HID]);
        }
        a.det_bits += det;
        println!("{name}: y rel err mean {:.5} | model mismatches {bad} | determinism mismatches {det}",
            (0..8).map(|r| l2d(&ra.y[r * HID..(r + 1) * HID], &yref[r * HID..(r + 1) * HID]) / l2(&yref[r * HID..(r + 1) * HID])).sum::<f64>() / 8.0);
    }
    println!("\n| format | cases | y rel err mean | y rel err max | worst element / rms(y) | h rel err mean | h rel err max | values off the host model | determinism mismatches | values compared with the CPU reference | of those off |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    let (mut tm, mut td) = (0, 0);
    for (f, a) in &per {
        println!("| {} | {} | {:.5} | {:.5} | {:.4} | {:.5} | {:.5} | {} | {} | {} | {} |", f.name(), a.cases, a.y_sum / a.n as f64, a.y_max,
            a.el_max, a.h_sum / a.n as f64, a.h_max, a.model_bits, a.det_bits, a.cpu_vals, a.cpu_bits);
        tm += a.model_bits + a.cpu_bits;
        td += a.det_bits;
    }
    println!("\nrel err = |y - ref| / |ref| per input row (8 rows a case; ref = float64 math on the unpacked weights).");
    println!("total: host-model mismatches {tm}, determinism mismatches {td}, {:.0} s", t_all.elapsed().as_secs_f64());
    if tm + td != 0 {
        bail!("FAILED");
    }
    println!("ACC OK");
    Ok(())
}
fn acc_entry(m: &mut std::collections::BTreeMap<Fmt, Acc>, f: Fmt) -> &mut Acc {
    m.entry(f).or_default()
}

// ---- vec: the CPU reference vectors ----------------------------------------------------------------------------

fn vec_check(dir: &str) -> Result<()> {
    let (_ctx, s, k) = open()?;
    let x = rd_f32(&format!("{dir}/x_f32.bin"))?;
    let xq_ref: Vec<i8> = std::fs::read(format!("{dir}/xq_i8.bin"))?.iter().map(|b| *b as i8).collect();
    let dx_ref = rd_f32(&format!("{dir}/dx_f32.bin"))?;
    assert!(x.len() == 8 * HID && xq_ref.len() == 8 * HID && dx_ref.len() == 8 * 24);
    let js = std::fs::read_to_string(format!("{dir}/vectors.json"))?;
    let xb = DeviceBuffer::from_slice(&x)?;
    let ws = k.ws(8, 64)?;
    // host quantiser against the reference codes
    let mut hostq = 0usize;
    for r in 0..8 {
        let (q, d) = act_q8(&x[r * HID..(r + 1) * HID]);
        hostq += q.iter().zip(&xq_ref[r * HID..]).filter(|(a, b)| a != b).count() + bits_differ(&d, &dx_ref[r * 24..(r + 1) * 24]);
    }
    println!("| format | expert | x codes + steps off (card) | h values off (card) | y values off (card) | y off, row subsets and entries b1-b8 | y off (host model) |");
    println!("|---|---|---|---|---|---|---|");
    let (mut total, mut values) = (hostq, 0usize);
    for part in js.split("{\"format\":").skip(1) {
        let field = |key: &str| -> &str {
            let i = part.find(key).unwrap() + key.len();
            let rest = part[i..].trim_start_matches([' ', ':', '"']);
            &rest[..rest.find([',', '"', '}']).unwrap()]
        };
        let tag = part.trim_start_matches([' ', '"']);
        let f = Fmt::parse(&tag[..tag.find('"').unwrap()]).unwrap();
        let bf = Fmt::parse(field("\"blob_format\"")).unwrap();
        let off: u64 = field("\"blob_offset\"").parse()?;
        let (bparts, bsize) = layout(bf, NFF, HID);
        let mut src = vec![0u8; bsize];
        use std::os::unix::fs::FileExt;
        std::fs::File::open(field("\"blob_file\""))?.read_exact_at(&mut src, off)?;
        // a t2 expert kept in a t3 blob: the low two planes of every superblock, same meta
        let (parts, size) = layout(f, NFF, HID);
        let mut blob = vec![0u8; size];
        for (p, bp) in parts.iter().zip(&bparts) {
            for sb in 0..p.rows * (p.cols / 256) {
                blob[p.q_off + sb * f.qsb()..][..f.qsb()].copy_from_slice(&src[bp.q_off + sb * bf.qsb()..][..f.qsb()]);
            }
            blob[p.meta_off..p.meta_off + p.meta_bytes].copy_from_slice(&src[bp.meta_off..bp.meta_off + bp.meta_bytes]);
        }
        let href = rd_f32(&format!("{dir}/{}", field("\"h\"")))?;
        let yref = rd_f32(&format!("{dir}/{}", field("\"y\"")))?;
        let buf = upload(&blob)?;
        let desc = DeviceBuffer::from_slice(&[Desc { base: buf.ptr().0, bits: f.bits, group: f.group }])?;
        let ra = unsafe { run_pairs(&k, &s, &ws, desc.ptr(), xb.ptr(), &[0; 8], 1, 0)? };
        let (aq, ad) = act_split(&ws.xa.to_vec()?, 8, HID);
        let xoff = aq.iter().zip(&xq_ref).filter(|(a, b)| a != b).count() + bits_differ(&ad, &dx_ref);
        let hoff = bits_differ(&ra.hf[..8 * NFF], &href);
        let yoff = bits_differ(&ra.y[..8 * HID], &yref);
        // rows alone and in subsets, through every entry
        let mut sub = 0usize;
        for (ids, share) in [(vec![0], 1u32), (vec![-1, 0], 1), (vec![0, 0], 2), (vec![-1, -1, 0, 0, 0], 4), (vec![0, -1, 0, 0, -1, 0], 4),
            (vec![0, 0, 0, 0, 0, -1, -1, 0], 8), (vec![-1, -1, -1, -1, -1, -1, -1, 0], 8), (vec![0, 0, 0, 0, 0, 0, 0], 8)]
        {
            let r = unsafe { run_pairs(&k, &s, &ws, desc.ptr(), xb.ptr(), &ids, 1, share)? };
            for (t, id) in ids.iter().enumerate() {
                if *id == 0 {
                    sub += bits_differ(&r.y[t * HID..(t + 1) * HID], &yref[t * HID..(t + 1) * HID]);
                }
            }
        }
        // host model
        let un = |p: &Part| unpack(&blob[p.q_off..p.q_off + p.q_bytes], &blob[p.meta_off..p.meta_off + p.meta_bytes], p.rows, p.cols, f);
        let (pg, dg) = un(&parts[0]);
        let (pu, du) = un(&parts[1]);
        let (pd, dd) = un(&parts[2]);
        let mut host = 0usize;
        for r in 0..8 {
            let (xq, xd) = (&xq_ref[r * HID..(r + 1) * HID], &dx_ref[r * 24..(r + 1) * 24]);
            let h: Vec<f32> = (0..NFF).map(|j| swiglu(row_dot(&pg[j * HID..(j + 1) * HID], &dg[j * 24..(j + 1) * 24], xq, xd),
                row_dot(&pu[j * HID..(j + 1) * HID], &du[j * 24..(j + 1) * 24], xq, xd))).collect();
            host += bits_differ(&h, &href[r * NFF..(r + 1) * NFF]);
            let (hq, hd) = act_q8(&h);
            let y: Vec<f32> = (0..HID).map(|o| row_dot(&pd[o * NFF..(o + 1) * NFF], &dd[o * 8..(o + 1) * 8], &hq, &hd)).collect();
            host += bits_differ(&y, &yref[r * HID..(r + 1) * HID]);
        }
        println!("| {} | L{} e{} | {xoff} | {hoff} | {yoff} | {sub} | {host} |", f.name(), field("\"model_layer\""), field("\"model_expert\""));
        total += xoff + hoff + yoff + sub + host;
        values += 8 * (NFF + HID);
    }
    println!("\nhost quantiser against the reference x codes and steps: {hostq} off");
    println!("{values} h and y values of the CPU reference compared on the card; values off in total (all columns): {total}");
    if total != 0 {
        bail!("FAILED");
    }
    println!("VEC OK: the card kernels and the host model give the bits of the CPU reference");
    Ok(())
}

// ---- speed -----------------------------------------------------------------------------------------------------

struct Pool {
    _bufs: Vec<DeviceBuffer<u8>>,
    desc: DeviceBuffer<Desc>,
    payload: Vec<usize>,
}
#[derive(Clone, Copy)]
enum Pat {
    /// every token picks the same `topk` experts
    Shared,
    /// every token picks its own `topk` experts
    Own,
    /// tokens (0, 1), (2, 3), .. share their `topk` experts
    Two,
}
struct Res {
    experts: f64,
    bytes: f64,
    ms_q: f64,
    ms_s: f64,
}
fn bench(k: &Glmt, s: &Stream, ws: &Ws, pool: &Pool, ntok: usize, topk: usize, pat: Pat, iters: usize, rng: &mut Rng) -> Result<Res> {
    let (np, n) = (ntok * topk, pool.payload.len());
    let mut ids = vec![0i32; iters * np];
    let (mut bytes, mut experts) = (0usize, 0usize);
    let mut perm: Vec<usize> = (0..n).collect();
    for it in 0..iters {
        let groups = match pat {
            Pat::Shared => 1,
            Pat::Own => ntok,
            Pat::Two => ntok.div_ceil(2),
        };
        let need = groups * topk;
        assert!(need <= n, "pool too small");
        for j in 0..need {
            let r = j + rng.below(n - j);
            perm.swap(j, r);
        }
        for t in 0..ntok {
            let g = match pat {
                Pat::Shared => 0,
                Pat::Own => t,
                Pat::Two => t / 2,
            };
            for kk in 0..topk {
                ids[it * np + t * topk + kk] = perm[g * topk + kk] as i32;
            }
        }
        experts += need;
        bytes += perm[..need].iter().map(|e| pool.payload[*e]).sum::<usize>();
    }
    let idb = DeviceBuffer::from_slice(&ids)?;
    let w: Vec<f32> = (0..np).map(|_| rng.unit()).collect();
    let wb = DeviceBuffer::from_slice(&w)?;
    let x: Vec<f32> = (0..ntok * HID).map(|_| rng.normal()).collect();
    let xb = DeviceBuffer::from_slice(&x)?;
    let out = DeviceBuffer::<f32>::zeroed(ntok * HID)?;
    let share = match pat {
        Pat::Shared => ntok,
        Pat::Own => 1,
        Pat::Two => 2,
    } as u32;
    let share = if std::env::var("GLMT_NOHINT").is_ok() { ntok as u32 } else { share };
    let go = |it: usize| unsafe {
        k.run(s, ws, pool.desc.ptr(), idb.at(it * np), wb.ptr(), np as u32, topk as u32, share, xb.ptr(), HID as u32, out.ptr(),
            HID as u32, false)
    };
    for it in 0..iters.min(8) {
        go(it)?;
    }
    s.sync()?;
    let t0 = Instant::now();
    for it in 0..iters {
        go(it)?;
    }
    s.sync()?;
    let ms_q = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let mut each = Vec::with_capacity(iters);
    for it in 0..iters {
        let t = Instant::now();
        go(it)?;
        s.sync()?;
        each.push(t.elapsed().as_secs_f64() * 1e3);
    }
    each.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(Res { experts: experts as f64 / iters as f64, bytes: bytes as f64 / iters as f64, ms_q, ms_s: each[iters / 2] })
}
fn row(label: &str, r: &Res) {
    println!("| {label} | {:.0} | {:.1} | {:.3} | {:.3} | {:.0} | {:.0} | {:.0} |", r.experts, r.bytes / 1e6, r.ms_q, r.ms_s,
        r.experts / r.ms_q * 1e3, r.bytes / r.ms_q / 1e6, r.bytes / r.ms_s / 1e6);
}
const HEAD: &str = "| launch | experts | MB read | ms queued | ms synced (median) | experts/s | GB/s queued | GB/s synced |\n|---|---|---|---|---|---|---|---|";

fn overhead(k: &Glmt, s: &Stream, ws: &Ws, desc: DevPtr) -> Result<()> {
    let ids = DeviceBuffer::from_slice(&[-1i32; 8])?;
    let w = DeviceBuffer::from_slice(&[0f32; 8])?;
    let x = DeviceBuffer::<f32>::zeroed(HID)?;
    let out = DeviceBuffer::<f32>::zeroed(HID)?;
    let go = |np: u32| unsafe { k.run(s, ws, desc, ids.ptr(), w.ptr(), np, np, 1, x.ptr(), HID as u32, out.ptr(), HID as u32, false) };
    for np in [1u32, 8] {
        for _ in 0..50 {
            go(np)?;
        }
        s.sync()?;
        let n = 2000;
        let t0 = Instant::now();
        for _ in 0..n {
            go(np)?;
        }
        s.sync()?;
        let q = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        let mut each = Vec::new();
        for _ in 0..n {
            let t = Instant::now();
            go(np)?;
            s.sync()?;
            each.push(t.elapsed().as_secs_f64() * 1e6);
        }
        each.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("launch overhead, 1 token x {np} pairs that all skip (5 kernels: quantise x, gate/up, quantise h, down, sum): {q:.1} us queued, {:.1} us synced (median), {:.1} us p99",
            each[n / 2], each[n * 99 / 100]);
    }
    Ok(())
}

fn speed(model: &str, layer: usize, nexp: usize) -> Result<()> {
    let (_ctx, s, k) = open()?;
    let idx = std::fs::read_to_string(format!("{model}/experts/L{layer:02}.json"))?;
    // the index is flat JSON; pull format / offset / bytes of each expert without a JSON dependency
    let mut ents = Vec::new();
    for part in idx.split("{\"expert\":").skip(1) {
        let field = |key: &str| -> &str {
            let i = part.find(key).unwrap() + key.len();
            let rest = part[i..].trim_start_matches([' ', ':', '"']);
            &rest[..rest.find([',', '"', '}']).unwrap()]
        };
        ents.push((Fmt::parse(field("\"format\"")).unwrap(), field("\"offset\"").parse::<usize>()?, field("\"bytes\"").parse::<usize>()?));
    }
    let nexp = nexp.min(ents.len());
    let file = std::fs::File::open(format!("{model}/experts/L{layer:02}.bin"))?;
    use std::os::unix::fs::FileExt;
    let (mut bufs, mut desc, mut payload) = (Vec::new(), Vec::new(), Vec::new());
    let mut hist: std::collections::BTreeMap<Fmt, usize> = Default::default();
    let t0 = Instant::now();
    for (f, off, bytes) in ents.iter().take(nexp) {
        let mut blob = vec![0u8; *bytes];
        file.read_exact_at(&mut blob, *off as u64)?;
        let b = upload(&blob)?;
        desc.push(Desc { base: b.ptr().0, bits: f.bits, group: f.group });
        payload.push(payload_bytes(*f, NFF, HID));
        bufs.push(b);
        *hist.entry(*f).or_default() += 1;
    }
    let total: usize = payload.iter().sum();
    println!("layer {layer}: {nexp} experts on the card, {:.2} GB, {:.3} bpw mean, loaded in {:.0} s; formats {}", total as f64 / 1e9,
        total as f64 * 8.0 / (nexp * 3 * NFF * HID) as f64, t0.elapsed().as_secs_f64(),
        hist.iter().map(|(f, n)| format!("{} x{}", f.name(), n)).collect::<Vec<_>>().join(", "));
    let pool = Pool { desc: DeviceBuffer::from_slice(&desc)?, _bufs: bufs, payload };
    let ws = k.ws(8, 64)?;
    let iters = env_u32("GLMT_ITERS", 200) as usize;
    let mut rng = Rng(12345);
    overhead(&k, &s, &ws, pool.desc.ptr())?;
    println!("\n{HEAD}");
    for (label, ntok, topk, pat) in [("1 row x 1 expert", 1, 1, Pat::Shared), ("1 row x 2 experts", 1, 2, Pat::Shared),
        ("1 row x 3 experts", 1, 3, Pat::Shared), ("1 row x 4 experts", 1, 4, Pat::Shared), ("1 row x 8 experts", 1, 8, Pat::Shared),
        ("2 rows, both on the same 4 experts", 2, 4, Pat::Shared), ("3 rows, all on the same 4 experts", 3, 4, Pat::Shared),
        ("4 rows, all on the same 4 experts", 4, 4, Pat::Shared), ("6 rows, all on the same 1 expert", 6, 1, Pat::Shared), ("6 rows, all on the same 2 experts", 6, 2, Pat::Shared),
        ("6 rows, all on the same 3 experts", 6, 3, Pat::Shared), ("6 rows, all on the same 4 experts", 6, 4, Pat::Shared),
        ("6 rows, 2 rows an expert, 3 experts", 6, 1, Pat::Two), ("6 rows, 2 rows an expert, 6 experts", 6, 2, Pat::Two),
        ("6 rows, 1 row an expert, 6 experts", 6, 1, Pat::Own), ("6 rows, 1 row an expert, 12 experts", 6, 2, Pat::Own),
        ("6 rows, 1 row an expert, 18 experts", 6, 3, Pat::Own), ("8 rows, all on the same 4 experts", 8, 4, Pat::Shared)]
    {
        if ntok * topk > nexp {
            continue;
        }
        let r = bench(&k, &s, &ws, &pool, ntok, topk, pat, iters, &mut rng)?;
        row(label, &r);
    }
    Ok(())
}

fn fmt_speed(nexp: usize) -> Result<()> {
    let (_ctx, s, k) = open()?;
    let ws = k.ws(8, 64)?;
    let iters = env_u32("GLMT_ITERS", 200) as usize;
    let mut rng = Rng(777);
    println!("{nexp} random blobs a format\n");
    println!("| format | bpw | 1 row x 4 experts: ms, experts/s, GB/s | 6 rows on the same 4 experts: ms, experts/s, GB/s | 6 rows, 1 row an expert, 6 experts: ms, experts/s, GB/s |");
    println!("|---|---|---|---|---|");
    for f in Fmt::ALL {
        let (parts, size) = layout(f, NFF, HID);
        let (mut bufs, mut desc, mut payload) = (Vec::new(), Vec::new(), Vec::new());
        let mut blob = vec![0u8; size];
        for _ in 0..nexp {
            for c in blob.chunks_exact_mut(8) {
                c.copy_from_slice(&rng.next().to_le_bytes());
            }
            for p in &parts {
                for sb in 0..p.rows * (p.cols / 256) {
                    // a finite step: f16 0x1000..0x13ff
                    let o = p.meta_off + sb * f.msb();
                    blob[o + 1] = 0x10 | (blob[o + 1] & 3);
                }
            }
            let b = upload(&blob)?;
            desc.push(Desc { base: b.ptr().0, bits: f.bits, group: f.group });
            payload.push(payload_bytes(f, NFF, HID));
            bufs.push(b);
        }
        let pool = Pool { desc: DeviceBuffer::from_slice(&desc)?, _bufs: bufs, payload };
        let a = bench(&k, &s, &ws, &pool, 1, 4, Pat::Shared, iters, &mut rng)?;
        let b = bench(&k, &s, &ws, &pool, 6, 4, Pat::Shared, iters, &mut rng)?;
        let c = bench(&k, &s, &ws, &pool, 6, 1, Pat::Own, iters, &mut rng)?;
        let cell = |r: &Res| format!("{:.3}, {:.0}, {:.0}", r.ms_q, r.experts / r.ms_q * 1e3, r.bytes / r.ms_q / 1e6);
        println!("| {} | {:.4} | {} | {} | {} |", f.name(), f.bpw(), cell(&a), cell(&b), cell(&c));
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("acc") if a.len() >= 3 => acc(&a[2], a.get(3).map(|s| s.as_str())),
        Some("vec") if a.len() >= 3 => vec_check(&a[2]),
        Some("speed") if a.len() >= 4 => speed(&a[2], a[3].parse()?, a.get(4).map_or(Ok(256), |v| v.parse())?),
        Some("fmt") => fmt_speed(a.get(2).map_or(Ok(40), |v| v.parse())?),
        _ => bail!("usage: glmt-check acc <cases dir> [cpu vectors dir] | vec <vectors dir> | speed <model dir> <layer> [experts] | fmt [experts]"),
    }
}
