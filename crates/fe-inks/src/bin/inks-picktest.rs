//! Device greedy pick and rollback copies (k-inkm inksd_argmax / inksd_rollback, dec.rs) against their host rules, one GPU:
//! - inksd_argmax vs greedy_of (Model::pick_greedy's rule: lowest index of the largest softcap-table value, strict `>`,
//!   NaN never wins, index 0 when nothing beats -inf) on full-width two-rank logit rows: every bf16 pattern at several
//!   offsets, the tie rows of the host test placed at rank and vocabulary edges, padding columns past the used vocabulary
//!   holding winners that must be ignored, saturated bands (all ties) and random rows;
//! - inksd_rollback vs Engine::rollback's ordered memcpys (rows keep..keep+2 to 0..2) on random state buffers, keep 1..=8.
//! Prints PASS / FAIL counts; exit status 1 on any difference.
use anyhow::{bail, Result};
use fe_cuda::{memcpy_dtoh, DeviceBuffer, Module, Stream};
use fe_inks::taps::bf16_to_f32;

fn greedy_of(raw: &[u16], tab: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &b) in raw.iter().enumerate() {
        let v = tab[b as usize];
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0 as u32
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn main() -> Result<()> {
    let _ctx = fe_cuda::Context::new(0)?;
    let s = Stream::new()?;
    let m = Module::load(fe_inks::kern::K_INKM_CUBIN)?;
    let f_am = m.function("inksd_argmax")?;
    let f_rb = m.function("inksd_rollback")?;
    let cap = 30.0f32;
    let tab: Vec<f32> = (0..=u16::MAX).map(|b| cap * (bf16_to_f32(b) / cap).tanh()).collect();
    let dtab = DeviceBuffer::<f32>::from_slice(&tab)?;
    // the served shape: 2 ranks of 100,512 head rows, 200,058 used
    let (world, nv, used, rows) = (2usize, 100_512usize, 200_058usize, 8usize);
    let bf = |x: f32| (x.to_bits() >> 16) as u16;
    let mut g = Rng(0x2545_F491_4F6C_DD1D);
    // logical rows (used entries, vocabulary order) + padding values for the columns past `used`
    let mut cases: Vec<(String, Vec<u16>, u16)> = Vec::new();
    for off in [0usize, 1, 12345, 65535, 99_999] {
        cases.push((format!("all patterns offset {off}"), (0..used).map(|i| ((i + off) % 65536) as u16).collect(), 0x7f7f));
        cases.push((format!("all patterns reversed offset {off}"), (0..used).map(|i| (65535 - (i + off) % 65536) as u16).collect(), 0x7f80));
    }
    let fixed: Vec<Vec<u16>> = vec![
        vec![bf(300.0), bf(512.0)],
        vec![bf(1.0), bf(300.0), bf(1e30), bf(400.0)],
        vec![bf(-0.0), bf(0.0)],
        vec![bf(0.0), bf(-0.0)],
        vec![0x7fc0, bf(1.0)],
        vec![0xff80, 0xff80],
        vec![0x7fc0, 0x7fc0],
        vec![bf(5.0), 0x7f80, bf(300.0)],
        vec![bf(7.0), bf(7.0), bf(6.0)],
    ];
    for (n, fx) in fixed.iter().enumerate() {
        for at in [0usize, nv - 1, nv - fx.len().min(2) + 1, used - fx.len(), 77_777] {
            for fill in [0xff80u16, 0x7fc0, bf(-50.0)] {
                let mut r = vec![fill; used];
                r[at..at + fx.len()].copy_from_slice(fx);
                cases.push((format!("tie row {n} at {at} fill {fill:04x}"), r, 0x7f80));
            }
        }
    }
    cases.push(("all -inf".into(), vec![0xff80; used], 0x7f80));
    cases.push(("all NaN".into(), vec![0x7fc0; used], 0x7f80));
    cases.push(("all +0 / -0".into(), (0..used).map(|i| if i % 3 == 0 { 0x8000 } else { 0 }).collect(), 0x7f80));
    for row in 0..240 {
        let r: Vec<u16> = (0..used)
            .map(|_| {
                let x = g.next();
                match row % 4 {
                    0 => x as u16,
                    1 => 0x4300 + (x % 0x0400) as u16,
                    2 => 0x42c0 + (x % 0x00d0) as u16,
                    _ => bf(((x % 4000) as f32 - 2000.0) / 100.0),
                }
            })
            .collect();
        cases.push((format!("random row {row} band {}", row % 4), r, 0x7f80));
    }
    let lg = DeviceBuffer::<u16>::zeroed(world * rows * nv)?;
    let out = DeviceBuffer::<u32>::zeroed(rows)?;
    let (mut bad, mut n) = (0usize, 0usize);
    for chunk in cases.chunks(rows) {
        let nr = chunk.len();
        // device layout [world][nr][nv]; rank wr holds vocabulary wr * nv ..; columns past `used` get the padding value
        let mut h = vec![0u16; world * nr * nv];
        for (r, (_, raw, pad)) in chunk.iter().enumerate() {
            for wr in 0..world {
                for i in 0..nv {
                    let v = wr * nv + i;
                    h[(wr * nr + r) * nv + i] = if v < used { raw[v] } else { *pad };
                }
            }
        }
        fe_cuda::memcpy_htod(lg.ptr(), &h)?;
        unsafe {
            s.launch(&f_am, (nr as u32, 1u32), 1024u32, 0, (lg.ptr(), dtab.ptr(), nv as u32, nr as u32, world as u32, used as u32, out.ptr()))?;
        }
        s.sync()?;
        let mut o = vec![0u32; nr];
        memcpy_dtoh(&mut o, out.ptr())?;
        for (r, (name, raw, _)) in chunk.iter().enumerate() {
            let want = greedy_of(raw, &tab);
            n += 1;
            if o[r] != want {
                bad += 1;
                if bad <= 20 {
                    println!("argmax FAIL {name}: device {} host {want}", o[r]);
                }
            }
        }
    }
    // timing of the served case: 8 rows
    let t = std::time::Instant::now();
    for _ in 0..200 {
        unsafe {
            s.launch(&f_am, (8u32, 1u32), 1024u32, 0, (lg.ptr(), dtab.ptr(), nv as u32, 8u32, world as u32, used as u32, out.ptr()))?;
        }
    }
    s.sync()?;
    let us8 = t.elapsed().as_secs_f64() * 1e6 / 200.0;
    println!("argmax: {n} rows, {bad} differ from the host rule; 8 rows {us8:.1} us a launch");
    // rollback: buffers of f32 [3 + 8][c] with the layer channel counts of a lane, keep 1..=8
    let mut rbad = 0usize;
    let cs = [4608usize, 1024, 512, 4608 * 2, 768, 1];
    let bufs: Vec<DeviceBuffer<f32>> = cs.iter().map(|&c| DeviceBuffer::<f32>::zeroed(11 * c)).collect::<std::result::Result<_, _>>()?;
    let mut tabv: Vec<u64> = Vec::new();
    for (b, &c) in bufs.iter().zip(&cs) {
        tabv.push(b.ptr().0);
        tabv.push(c as u64);
    }
    let dt = DeviceBuffer::<u64>::from_slice(&tabv)?;
    let cmax = *cs.iter().max().unwrap() as u32;
    for keep in 1..=8usize {
        let init: Vec<Vec<f32>> = cs.iter().map(|&c| (0..11 * c).map(|_| f32::from_bits(g.next() as u32)).collect()).collect();
        for (b, v) in bufs.iter().zip(&init) {
            fe_cuda::memcpy_htod(b.ptr(), v)?;
        }
        unsafe { s.launch(&f_rb, (cmax.div_ceil(256), bufs.len() as u32), 256u32, 0, (dt.ptr(), keep as u32))? };
        s.sync()?;
        for ((b, v), &c) in bufs.iter().zip(&init).zip(&cs) {
            // Engine::rollback: for j in 0..3, row keep + j -> row j, in order
            let mut want = v.clone();
            for j in 0..3 {
                let src: Vec<f32> = want[(keep + j) * c..(keep + j + 1) * c].to_vec();
                want[j * c..(j + 1) * c].copy_from_slice(&src);
            }
            let mut got = vec![0f32; 11 * c];
            memcpy_dtoh(&mut got, b.ptr())?;
            if got.iter().zip(&want).any(|(a, b)| a.to_bits() != b.to_bits()) {
                rbad += 1;
                println!("rollback FAIL keep {keep} channels {c}");
            }
        }
    }
    println!("rollback: keep 1..=8 x {} buffers, {rbad} differ from the ordered copies", cs.len());
    if bad > 0 || rbad > 0 {
        bail!("FAIL");
    }
    println!("PASS");
    Ok(())
}
