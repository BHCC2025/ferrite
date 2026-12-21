//! musea-check DUMP_DIR [--layers 0,3]
//! Runs fe-musea on the oracle's per-layer projections (musea_ref.py dumps: lL.{q,k,v,gate,qr,kr,out}.bf16, meta.json)
//! in several step patterns and compares every output row with the oracle's attention output:
//!   prefill   slot 0: chunks of 512 from position 0
//!   mixed     slot 1: chunks of 384 to 2900, then 1-row decode steps, then 16-row verify blocks, each verify block
//!             first sent with wrong rows (a rejected draft) and then again with the right ones
//!   batch     slots 2 and 3 in the same steps: slot 2 prefills in chunks of 256 while slot 3 decodes from 2000
//!             (prefilled to 2000 first); 4 streams at once at the end (slots 0..3, one row each, fresh slots)
//! Prints per pattern and layer: rows, bit-identical fraction, max |d| in bf16 ulps of the reference, worst row cosine.
use anyhow::{ensure, Context, Result};
use fe_cuda::{DeviceBuffer, Stream};
use fe_musea::{Attn, GlobalKv, Io, Seq, HD, NKV, NQ};
use std::time::Instant;

const DQ: usize = NQ * HD;
const DK: usize = NKV * HD;

fn read_bf16(path: &str) -> Result<Vec<u16>> {
    let b = std::fs::read(path).with_context(|| path.to_string())?;
    Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

fn f(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

struct Lay {
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
    g: Vec<u16>,
    out: Vec<u16>,
    qr: Vec<u16>,
}

struct Bufs {
    q: DeviceBuffer<u16>,
    k: DeviceBuffer<u16>,
    v: DeviceBuffer<u16>,
    g: DeviceBuffer<u16>,
    o: DeviceBuffer<u16>,
}

#[derive(Default)]
struct Stat {
    rows: usize,
    same: usize,
    total: usize,
    max_ulp: f32,
    over1: usize,
    max_rel: f64,
    min_cos: f64,
    worst: (usize, usize),
}

impl Stat {
    fn add(&mut self, pos: usize, slot: usize, got: &[u16], want: &[u16]) {
        if self.rows == 0 {
            self.min_cos = 1.0;
        }
        self.rows += 1;
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (&g, &w) in got.iter().zip(want) {
            self.total += 1;
            if g == w {
                self.same += 1;
            }
            let (a, b) = (f(w) as f64, f(g) as f64);
            ab += a * b;
            aa += a * a;
            bb += b * b;
            // distance in bf16 steps (same sign: difference of the bit patterns)
            let d = if (g ^ w) & 0x8000 == 0 { (g as i32 - w as i32).unsigned_abs() as f32 } else { (g & 0x7fff) as f32 + (w & 0x7fff) as f32 };
            if d > 1.0 {
                self.over1 += 1;
            }
            if d > self.max_ulp {
                self.max_ulp = d;
            }
        }
        let rms = (aa / want.len() as f64).sqrt();
        for (&g, &w) in got.iter().zip(want) {
            let r = (f(g) as f64 - f(w) as f64).abs() / rms.max(1e-30);
            if r > self.max_rel {
                self.max_rel = r;
            }
        }
        let c = if aa == 0.0 && bb == 0.0 { 1.0 } else { ab / (aa.sqrt() * bb.sqrt() + 1e-300) };
        if c < self.min_cos {
            self.min_cos = c;
            self.worst = (slot, pos);
        }
    }
    fn line(&self, name: &str) -> String {
        format!("{name:22} rows {:5}  bit-identical {:.5}  >1 ulp {:.6}  max {:.0} ulp  max |d|/rms(row) {:.4}  worst row cos {:.7} (slot {} pos {})",
            self.rows, self.same as f64 / self.total.max(1) as f64, self.over1 as f64 / self.total.max(1) as f64, self.max_ulp,
            self.max_rel, self.min_cos, self.worst.0, self.worst.1)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as u32;
    if e == 0 {
        let v = m as f32 * (1.0 / 16777216.0);
        return if s != 0 { -v } else { v };
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | (((e + 112) as u32) << 23) | (m << 13))
}

fn bf16_of_f32(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Gather the oracle rows of `seqs` (row offset `shift` for a wrong draft) into the Io buffers; returns the row count.
fn upload(s: &Stream, b: &Bufs, ly: &Lay, seqs: &[Seq], shift: &[usize]) -> Result<usize> {
    let mut q = vec![];
    let mut k = vec![];
    let mut v = vec![];
    let mut g = vec![];
    for (sq, &sh) in seqs.iter().zip(shift) {
        for p in sq.pos0 as usize..(sq.pos0 + sq.t) as usize {
            let r = p + sh;
            q.extend_from_slice(&ly.q[r * DQ..(r + 1) * DQ]);
            k.extend_from_slice(&ly.k[r * DK..(r + 1) * DK]);
            v.extend_from_slice(&ly.v[r * DK..(r + 1) * DK]);
            g.extend_from_slice(&ly.g[r * DQ..(r + 1) * DQ]);
        }
    }
    unsafe {
        s.memcpy_htod(b.q.ptr(), &q)?;
        s.memcpy_htod(b.k.ptr(), &k)?;
        s.memcpy_htod(b.v.ptr(), &v)?;
        s.memcpy_htod(b.g.ptr(), &g)?;
    }
    Ok(q.len() / DQ)
}

fn io_of(b: &Bufs) -> Io {
    Io { q: b.q.ptr(), ldq: DQ, k: b.k.ptr(), ldk: DK, v: b.v.ptr(), ldv: DK, gate: b.g.ptr(), ldg: DQ, out: b.o.ptr(), ldo: DQ }
}

/// One step for one layer: upload the rows, plan, attend, return the output rows.
fn step(at: &Attn, s: &Stream, b: &Bufs, layer: usize, ly: &Lay, seqs: &[Seq], shift: &[usize]) -> Result<Vec<u16>> {
    let rows = upload(s, b, ly, seqs, shift)?;
    at.plan(s, seqs)?;
    at.attend(s, layer, &io_of(b))?;
    s.sync()?;
    let mut o = vec![0u16; rows * DQ];
    fe_cuda::memcpy_dtoh(&mut o, b.o.ptr())?;
    Ok(o)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 2, "usage: musea-check DUMP_DIR [--layers 0,3]");
    let dir = &a[1];
    if dir == "--rcp-table" {
        let _ctx = fe_cuda::Context::new(0)?;
        let at = Attn::with_kv(1, 64, 16, 16, GlobalKv::Bf16)?;
        let t = at.rcp_table(&Stream::new()?)?;
        let b: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&a[2], b)?;
        println!("rcp table: 257 f32 -> {} (rcp(6) = {:#010x})", a[2], t[256]);
        return Ok(());
    }
    let layers: Vec<usize> = a.iter().position(|x| x == "--layers").and_then(|i| a.get(i + 1))
        .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![0, 3]);
    let meta = std::fs::read_to_string(format!("{dir}/meta.json"))?;
    let n: usize = meta.split("\"n\":").nth(1).and_then(|x| x.trim().split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|x| x.parse().ok()).context("meta.json n")?;
    let _ctx = fe_cuda::Context::new(0)?;
    let max_chunk = 512;
    let max_rows = 1024;
    let t0 = Instant::now();
    let at = Attn::new(4, n.div_ceil(64) * 64, max_chunk, max_rows)?;
    println!("Attn::new {:.2}s, {:.1} MB (ring {} positions), oracle n = {n}", t0.elapsed().as_secs_f64(), at.vram_bytes() as f64 / 1e6,
        at.ring_positions());
    let s = Stream::new()?;
    let b = Bufs { q: DeviceBuffer::alloc(max_rows * DQ)?, k: DeviceBuffer::alloc(max_rows * DK)?, v: DeviceBuffer::alloc(max_rows * DK)?,
        g: DeviceBuffer::alloc(max_rows * DQ)?, o: DeviceBuffer::alloc(max_rows * DQ)? };
    let mut all_ok = true;
    for &layer in &layers {
        let p = |x: &str| format!("{dir}/l{layer}.{x}.bf16");
        let fq = !fe_musea::is_sliding(layer) && at.global_kv() == GlobalKv::Nvfp4;
        let refname = if fq { "out_fq" } else { "out" };
        let ly = Lay { q: read_bf16(&p("q"))?, k: read_bf16(&p("k"))?, v: read_bf16(&p("v"))?, g: read_bf16(&p("gate"))?,
            out: read_bf16(&p(refname))?, qr: read_bf16(&p("qr"))? };
        let out_bf = if fq { Some(read_bf16(&p("out"))?) } else { None };
        ensure!(ly.out.len() == n * DQ, "l{layer}.out: {} values, want {}", ly.out.len(), n * DQ);
        println!("layer {layer} ({}, KV {}; reference l{layer}.{refname})", if fe_musea::is_sliding(layer) { "sliding, RoPE" } else { "global, NoPE" },
            if fe_musea::is_sliding(layer) || !fq { "bf16" } else { "NVFP4" });
        let want = |pos: usize| &ly.out[pos * DQ..(pos + 1) * DQ];

        // prefill: slot 0, chunks of 512; also check the rotated q of the first chunk
        let mut st = Stat::default();
        let mut stq = Stat::default();
        let mut short = Stat::default();
        let mut long = Stat::default();
        let mut pos = 0;
        let mut dumpv: Vec<u16> = vec![];
        let tp = Instant::now();
        while pos < n {
            let t = (n - pos).min(512);
            let o = step(&at, &s, &b, layer, &ly, &[Seq { slot: 0, pos0: pos as u32, t: t as u32 }], &[0])?;
            if pos == 0 {
                let mut qq = vec![0u16; t * DQ];
                fe_cuda::memcpy_dtoh(&mut qq, at.q_rot())?;
                if fq {
                    // NVFP4 global layers keep q in f16: convert back to bf16 bits for the comparison
                    for x in qq.iter_mut() {
                        *x = bf16_of_f32(f16_to_f32(*x));
                    }
                }
                for r in 0..t {
                    stq.add(r, 0, &qq[r * DQ..(r + 1) * DQ], &ly.qr[r * DQ..(r + 1) * DQ]);
                }
            }
            dumpv.extend_from_slice(&o);
            for r in 0..t {
                let row = &o[r * DQ..(r + 1) * DQ];
                st.add(pos + r, 0, row, want(pos + r));
                if pos + r < 2048 { short.add(pos + r, 0, row, want(pos + r)) } else { long.add(pos + r, 0, row, want(pos + r)) }
            }
            pos += t;
        }
        if let Ok(d) = std::env::var("MUSEA_DUMP") {
            let b: Vec<u8> = dumpv.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{d}.l{layer}.out.bf16"), b)?;
        }
        println!("  {}", stq.line("q after norm+RoPE"));
        println!("  {}  ({:.0} ms incl. copies)", st.line("prefill 512-chunks"), tp.elapsed().as_secs_f64() * 1e3);
        if let Some(ob) = &out_bf {
            let mut sq = Stat::default();
            for p in 0..n {
                sq.add(p, 0, &dumpv[p * DQ..(p + 1) * DQ], &ob[p * DQ..(p + 1) * DQ]);
            }
            println!("  {}", sq.line("prefill vs bf16-KV ref"));
        }
        println!("  {}", short.line("  positions < 2048"));
        println!("  {}", long.line("  positions >= 2048"));

        // mixed: slot 1
        let mut sm = Stat::default();
        let mut pos = 0;
        while pos < 2900 {
            let t = (2900 - pos).min(384);
            let o = step(&at, &s, &b, layer, &ly, &[Seq { slot: 1, pos0: pos as u32, t: t as u32 }], &[0])?;
            for r in 0..t {
                sm.add(pos + r, 1, &o[r * DQ..(r + 1) * DQ], want(pos + r));
            }
            pos += t;
        }
        while pos < 3100.min(n) {
            let o = step(&at, &s, &b, layer, &ly, &[Seq { slot: 1, pos0: pos as u32, t: 1 }], &[0])?;
            sm.add(pos, 1, &o, want(pos));
            pos += 1;
        }
        let mut rejected = 0;
        while pos < n {
            let t = (n - pos).min(16);
            if pos + t + 200 < n {
                // a rejected draft: wrong rows written at these positions first
                step(&at, &s, &b, layer, &ly, &[Seq { slot: 1, pos0: pos as u32, t: t as u32 }], &[200])?;
                rejected += 1;
            }
            let o = step(&at, &s, &b, layer, &ly, &[Seq { slot: 1, pos0: pos as u32, t: t as u32 }], &[0])?;
            for r in 0..t {
                sm.add(pos + r, 1, &o[r * DQ..(r + 1) * DQ], want(pos + r));
            }
            pos += t;
        }
        println!("  {}  ({rejected} rejected 16-row drafts)", sm.line("mixed prefill/dec/ver"));

        // batch: slot 3 prefilled to 2000 alone, then slot 2 prefill chunks of 256 with slot 3 decoding beside it
        let mut sb = Stat::default();
        let mut p3 = 0;
        while p3 < 2000 {
            let t = (2000 - p3).min(512);
            step(&at, &s, &b, layer, &ly, &[Seq { slot: 3, pos0: p3 as u32, t: t as u32 }], &[0])?;
            p3 += t;
        }
        let mut p2 = 0;
        while p2 < n {
            let t = (n - p2).min(256);
            let mut seqs = vec![Seq { slot: 2, pos0: p2 as u32, t: t as u32 }];
            if p3 < n {
                seqs.push(Seq { slot: 3, pos0: p3 as u32, t: 1 });
            }
            let o = step(&at, &s, &b, layer, &ly, &seqs, &[0, 0])?;
            for r in 0..t {
                sb.add(p2 + r, 2, &o[r * DQ..(r + 1) * DQ], want(p2 + r));
            }
            if seqs.len() > 1 {
                sb.add(p3, 3, &o[t * DQ..(t + 1) * DQ], want(p3));
                p3 += 1;
            }
            p2 += t;
        }
        while p3 < n {
            let t = (n - p3).min(512);
            step(&at, &s, &b, layer, &ly, &[Seq { slot: 3, pos0: p3 as u32, t: t as u32 }], &[0])?;
            p3 += t;
        }
        // 4 streams decoding together: slots 0..3 hold the whole prompt now; re-decode the last 64 positions
        // as 4 one-row sequences per step (slot k takes position n - 64 + 4 i + k)
        let mut i = 0;
        while n >= 64 + 4 * i + 4 && i < 16 {
            let seqs: Vec<Seq> = (0..4).map(|k| Seq { slot: k, pos0: (n - 64 + 4 * i + k as usize) as u32, t: 1 }).collect();
            let o = step(&at, &s, &b, layer, &ly, &seqs, &[0; 4])?;
            for (k, sq) in seqs.iter().enumerate() {
                sb.add(sq.pos0 as usize, k, &o[k * DQ..(k + 1) * DQ], want(sq.pos0 as usize));
            }
            i += 1;
        }
        println!("  {}", sb.line("batch 2-4 slots"));

        // graph: capture attend once per shape after plan_fixed, then replay at other positions / slots
        let mut sg = Stat::default();
        let shapes: Vec<Vec<u32>> = vec![vec![1], vec![1, 1, 1, 1], vec![16], vec![16, 16, 16, 16]];
        let mut replays = 0;
        for shape in &shapes {
            let mk = |i: usize| -> Vec<Seq> {
                shape.iter().enumerate().map(|(k, &t)| {
                    // every slot holds the whole prompt; the sliding rings hold its last ring_positions() positions, so
                    // re-running a position is valid only where its window is still in the ring
                    let lo = n - at.ring_positions() + 2048;
                    let p = lo + (37 * i + 53 * k) % (n - 16 - lo);
                    Seq { slot: k as u32, pos0: p as u32, t }
                }).collect()
            };
            let s0 = mk(0);
            upload(&s, &b, &ly, &s0, &vec![0; s0.len()])?;
            at.plan_fixed(&s, &s0)?;
            s.sync()?;
            s.begin_capture()?;
            at.attend(&s, layer, &io_of(&b))?;
            let graph = s.end_capture()?;
            for i in 0..8 {
                let sq = mk(i);
                let rows = upload(&s, &b, &ly, &sq, &vec![0; sq.len()])?;
                at.plan_fixed(&s, &sq)?;
                graph.launch(&s)?;
                s.sync()?;
                let mut o = vec![0u16; rows * DQ];
                fe_cuda::memcpy_dtoh(&mut o, b.o.ptr())?;
                let mut r = 0;
                for q in &sq {
                    for p in q.pos0..q.pos0 + q.t {
                        sg.add(p as usize, q.slot as usize, &o[r * DQ..(r + 1) * DQ], want(p as usize));
                        r += 1;
                    }
                }
                replays += 1;
            }
        }
        println!("  {}  ({replays} graph replays, shapes [1] [1x4] [16] [16x4])", sg.line("graph replays"));
        for x in [&st, &sm, &sb, &sg] {
            if x.min_cos < 0.9999 {
                all_ok = false;
            }
        }
    }
    println!("{}", if all_ok { "PASS (every row cos >= 0.9999)" } else { "FAIL" });
    Ok(())
}
