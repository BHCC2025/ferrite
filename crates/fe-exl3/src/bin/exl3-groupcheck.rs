//! LinearGroup vs each member's Linear::forward, bitwise: the rotation + GEMV path at rows 1..64 (all v8 forms) and
//! the fused-rotation launch at rows 1..8, on a TP2 rank's slices of DeepSeek-V4.1's grouped attention linears:
//! - attn_in: wq_a + wkv (+ the compressor's wkv / wgate at a compressing layer) on one bf16 input, f32 outputs;
//! - wo_a: the rank's wo_a groups on [groups][rows][4096] (the attention kernel's layout, `x_mstride`), bf16 outputs
//!   into one [rows][groups x 1024] buffer (`y_ld`);
//! - wo_a_strided: the same groups on strided slices of one [rows][groups x 4096] input (`x_stride`), f32 outputs.
//!
//! Then us a call over L2-cold weight copies (back-to-back PDL calls): every member's Linear::forward, every member's
//! Linear::forward_rows, the group's rotation + GEMV path and its fused launch.
//! usage: exl3-groupcheck <model dir> [layer=2] [rank=0] [iters=200]
use fe_cuda::{Context, DevPtr, DeviceBuffer, Stream};
use fe_exl3::gpu::{DeviceExl3, Kernels};
use fe_exl3::group::{LinearGroup, Member};
use fe_exl3::half::f32_to_bf16;
use fe_exl3::linear::{Dtype, Linear, Workspace};
use fe_exl3::st::Checkpoint;
use fe_exl3::tp::dsv41_split;
use fe_exl3::Exl3Tensor;

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    /// one input [rows][k] for every member, contiguous outputs
    Shared,
    /// member i's input [rows][4096] at x + i * rows * 4096, outputs columns i * n.. of one [rows][members x n]
    Moving,
    /// member i's input columns i * 4096.. of [rows][members x 4096], contiguous outputs
    Strided,
}

struct Set<'a> {
    lins: Vec<&'a Linear>,
    x: DevPtr,
    /// Strided: member i's slices as a contiguous [rows][4096] input (Linear::forward's view of them)
    xc: Vec<DevPtr>,
    layout: Layout,
    y_dtype: Dtype,
}

impl Set<'_> {
    fn esz(&self) -> usize {
        if self.y_dtype == Dtype::F32 { 4 } else { 2 }
    }
    fn x_of(&self, i: usize, rows: u32) -> DevPtr {
        match self.layout {
            Layout::Shared => self.x,
            Layout::Moving => self.x.add::<u16>(i * rows as usize * 4096),
            Layout::Strided => self.xc[i],
        }
    }
    fn members(&self, y: &[DevPtr]) -> Vec<Member<'_>> {
        let nm = self.lins.len() as u32;
        self.lins
            .iter()
            .enumerate()
            .map(|(i, l)| match self.layout {
                Layout::Shared => Member::new(l, self.x, Dtype::Bf16, y[i], self.y_dtype),
                Layout::Moving => Member::new(l, self.x, Dtype::Bf16, y[0].add::<u8>(i * l.n as usize * self.esz()), self.y_dtype)
                    .x_mstride(i as u32 * 4096)
                    .y_ld(nm * l.n),
                Layout::Strided => Member::new(l, self.x.add::<u16>(i * 4096), Dtype::Bf16, y[i], self.y_dtype).x_stride(nm * 4096),
            })
            .collect()
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ck = Checkpoint::open(&a[1]).unwrap();
    let layer: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(2);
    let rank: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(0);
    let iters: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(200);
    let ctx = Context::new(0).unwrap();
    let blocks = fe_exl3::linear::default_blocks(ctx.sm_count().unwrap() as u32);
    let kern = Kernels::load().unwrap();
    let s = Stream::new().unwrap();
    let max_rows = 64u32;
    let mr = max_rows as usize;
    let load = |b: &str| -> Option<Exl3Tensor> {
        if !ck.has(&format!("{b}.trellis")) {
            return None;
        }
        let t = Exl3Tensor::load(&ck, b).unwrap();
        let sp = dsv41_split(b, t.k, t.n, rank, 2)?;
        Some(t.split(&sp).unwrap())
    };
    let attn_in: Vec<Exl3Tensor> = ["attn.wq_a", "attn.wkv", "attn.compressor.wkv", "attn.compressor.wgate"]
        .iter()
        .filter_map(|m| load(&format!("layers.{layer}.{m}")))
        .collect();
    let wo_a: Vec<Exl3Tensor> = (0..8).filter_map(|g| load(&format!("layers.{layer}.attn.wo_a.slice.{g}"))).collect();
    let mut fails = 0;
    for (label, ts, layout, y_dtype) in [
        ("attn_in", &attn_in, Layout::Shared, Dtype::F32),
        ("wo_a", &wo_a, Layout::Moving, Dtype::Bf16),
        ("wo_a_strided", &wo_a, Layout::Strided, Dtype::F32),
    ] {
        // weight copies for L2-cold timing: copy 0 is the one checked
        let bytes: usize = ts.iter().map(|t| t.trellis_bytes()).sum();
        let copies = (96usize << 20).div_ceil(bytes).clamp(1, 32);
        let devs: Vec<Vec<DeviceExl3>> = (0..copies).map(|_| ts.iter().map(|t| DeviceExl3::upload_strips(t).unwrap()).collect()).collect();
        let lins: Vec<Vec<Linear>> = devs
            .iter()
            .map(|c| {
                c.iter()
                    .zip(ts.iter())
                    .map(|(d, t)| Linear::from_view(&kern, &d.name, d.view, Linear::plan_for(t.k as u32, t.n as u32, t.bits, blocks)).unwrap())
                    .collect()
            })
            .collect();
        let nm = ts.len();
        let kx = match layout {
            Layout::Shared => ts[0].k,
            _ => 4096 * nm,
        };
        let xb: Vec<u16> = (0..mr * kx).map(|i| f32_to_bf16(((i * 7919 % 2003) as f32 / 1001.0) - 1.0 + (i % 7) as f32 * 0.01)).collect();
        let x = DeviceBuffer::from_slice(&xb).unwrap();
        let esz = if y_dtype == Dtype::F32 { 4 } else { 2 };
        let ntot: usize = ts.iter().map(|t| t.n).sum();
        // group outputs (one buffer a member, or one shared buffer), per-member references
        let ys: Vec<DeviceBuffer<u8>> = if layout == Layout::Moving {
            vec![DeviceBuffer::zeroed(mr * ntot * esz).unwrap()]
        } else {
            ts.iter().map(|t| DeviceBuffer::zeroed(mr * t.n * esz).unwrap()).collect()
        };
        let refs: Vec<DeviceBuffer<u8>> = ts.iter().map(|t| DeviceBuffer::zeroed(mr * t.n * esz).unwrap()).collect();
        let yp: Vec<DevPtr> = ys.iter().map(|b| b.ptr()).collect();
        let xcs: Vec<DeviceBuffer<u16>> = if layout == Layout::Strided {
            (0..nm).map(|i| DeviceBuffer::from_slice(&(0..mr).flat_map(|r| xb[r * kx + i * 4096..r * kx + (i + 1) * 4096].to_vec()).collect::<Vec<u16>>()).unwrap()).collect()
        } else {
            Vec::new()
        };
        let xc: Vec<DevPtr> = xcs.iter().map(|b| b.ptr()).collect();
        let sets: Vec<Set> = lins.iter().map(|c| Set { lins: c.iter().collect(), x: x.ptr(), xc: xc.clone(), layout, y_dtype }).collect();
        let groups: Vec<LinearGroup> = match sets.iter().map(|st| LinearGroup::new(&kern, &st.members(&yp), max_rows)).collect() {
            Ok(g) => g,
            Err(e) => {
                println!("SKIP {label}: {e}");
                continue;
            }
        };
        let g = &groups[0];
        let all: Vec<&Linear> = lins.iter().flatten().collect();
        let ws = Workspace::new(&all, max_rows).unwrap();
        let st = &sets[0];
        // the group's outputs of member i as [rows][n] bytes
        let got = |i: usize, rows: usize| -> Vec<u8> {
            let n = ts[i].n;
            if layout == Layout::Moving {
                let v: Vec<u8> = ys[0].to_vec().unwrap();
                (0..rows).flat_map(|r| v[(r * ntot + i * n) * esz..(r * ntot + (i + 1) * n) * esz].to_vec()).collect()
            } else {
                ys[i].to_vec().unwrap()[..rows * n * esz].to_vec()
            }
        };
        let mut line = String::new();
        let mut set_diff = 0usize;
        for fused in [false, true] {
            if fused && !g.has_fused() {
                line += " | no fused form";
                continue;
            }
            let top = if fused { 8 } else { max_rows };
            let mut diff = 0usize;
            for rows in 1..=top {
                for (i, l) in st.lins.iter().enumerate() {
                    l.forward(&kern, &s, st.x_of(i, rows), Dtype::Bf16, refs[i].ptr(), y_dtype, rows, &ws).unwrap();
                }
                g.forward_path(&s, rows, fused).unwrap();
                s.sync().unwrap();
                for i in 0..nm {
                    let a = got(i, rows as usize);
                    let b: Vec<u8> = refs[i].to_vec().unwrap();
                    diff += a.chunks(esz).zip(b[..a.len()].chunks(esz)).filter(|(p, q)| p != q).count();
                }
            }
            set_diff += diff;
            line += &format!(" | {} rows 1..{top}: {diff} differ", if fused { "fused" } else { "rot+gemv" });
        }
        let names: Vec<String> = ts.iter().map(|t| t.name.rsplit('.').take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(".")).collect();
        if set_diff > 0 {
            fails += 1;
        }
        println!("{} {label}: {} members {:?} ({} bits, {} warps, plans {:?}){line}", if set_diff == 0 { "PASS" } else { "FAIL" },
            nm, names, g.bits, g.wk, st.lins.iter().map(|l| (l.plan.sk, l.plan.wk)).collect::<Vec<_>>());
        // timing
        let mut tl = format!("  us/call {label}:");
        for rows in [1u32, 2, 3, 4, 6, 8, 12, 16] {
            let run = |mode: u32| -> f64 {
                let call = |s: &Stream, c: usize| match mode {
                    0 | 1 => {
                        for (i, l) in sets[c].lins.iter().enumerate() {
                            let y = refs[i].ptr();
                            if mode == 0 {
                                l.forward(&kern, s, sets[c].x_of(i, rows), Dtype::Bf16, y, y_dtype, rows, &ws).unwrap();
                            } else {
                                l.forward_rows(&kern, s, sets[c].x_of(i, rows), Dtype::Bf16, y, y_dtype, rows, &ws).unwrap();
                            }
                        }
                    }
                    _ => groups[c].forward_path(s, rows, mode == 3).unwrap(),
                };
                for c in 0..copies.min(4) {
                    call(&s, c);
                }
                s.time(|s| {
                    for i in 0..iters {
                        call(s, i % copies);
                    }
                    Ok(())
                })
                .unwrap() as f64
                    * 1e3
                    / iters as f64
            };
            let (f, fr, gu) = (run(0), run(1), run(2));
            let gf = if rows <= 8 && g.has_fused() { format!("{:.1}", run(3)) } else { "-".into() };
            tl += &format!(" {rows}r fwd {f:.1} rows {fr:.1} grp {gu:.1} fused {gf} |");
        }
        println!("{tl}");
    }
    if fails > 0 {
        println!("{fails} FAILED");
        std::process::exit(1);
    }
    println!("all PASS");
}
