//! musev: timing of the decode / verify linears (musev-gbench): microseconds and achieved weight GB/s per shape, and
//! the MUSE_SMG path against muse_gemv416 / 432 bit for bit.
use super::*;

impl Model {
    /// The decode linears of layer `li` at `m` rows, each `reps` times back to back, on random bf16 inputs:
    /// (name, weight bytes, us a call with muse's GEMVs, us with MUSE_SMG (0: no such path), output words that differ).
    pub fn bench_linears(&self, li: usize, m: usize, reps: usize) -> Result<Vec<(&'static str, usize, f64, f64, usize)>> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ m as u64;
        let mut rnd = |len: usize| -> Vec<f32> {
            (0..len).map(|_| {
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                let u = (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
                f32::from_bits((u * 3.0).to_bits() & 0xffff_0000)
            }).collect()
        };
        let (hf, ao) = (rnd(m * D), rnd(m * NQ * HD));
        unsafe {
            self.s.memcpy_htod(self.b.hf.ptr(), &hf)?;
            self.s.memcpy_htod(self.b.ao.ptr(), &ao)?;
            let hb: Vec<u16> = hf.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            self.s.memcpy_htod(self.b.hb.ptr(), &hb)?;
        }
        let mut out = vec![];
        for (name, which) in [("qkvg", 0), ("o", 1), ("mlp (gu+down)", 2), ("lm_head", 3)] {
            let mut res = [0.0f64; 2];
            let mut outs: Vec<Vec<f32>> = vec![];
            let mut bytes = 0;
            for pass in 0..2 {
                if pass == 1 && self.smg.is_none() {
                    break;
                }
                if let Some(g) = &self.smg {
                    g.on.set(pass == 1);
                }
                let l = &self.layers[li];
                let b = &self.b;
                let (y, ny, call): (DevPtr, usize, Box<dyn Fn() -> Result<()> + '_>) = match which {
                    0 => (b.qkvg.ptr(), m * LDQKVG, Box::new(move || unsafe { self.gemv_dec(b.qkvg.ptr(), LDQKVG, b.hf.ptr(), D, m, &l.qkvg) })),
                    1 => (b.y.ptr(), m * D, Box::new(move || unsafe { self.gemv_dec(b.y.ptr(), D, b.ao.ptr(), NQ * HD, m, &l.o) })),
                    2 => (b.yb.ptr(), m * D / 2, Box::new(move || unsafe { self.mlp_dec(l, m) })),
                    _ => (b.logits.ptr(), m * VOCAB, Box::new(move || unsafe { self.gemv_dec(b.logits.ptr(), VOCAB, b.hf.ptr(), D, m, &self.head) })),
                };
                bytes = match which {
                    0 => l.qkvg.bytes(),
                    1 => l.o.bytes(),
                    2 => l.gu.w.bytes() + l.gu.sw.as_ref().map_or(0, |x| x.bytes()) + l.down.w.bytes() + l.down.sw.as_ref().map_or(0, |x| x.bytes()),
                    _ => self.head.bytes(),
                };
                for _ in 0..3 {
                    call()?;
                }
                self.s.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    call()?;
                }
                self.s.sync()?;
                res[pass] = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                let mut h = vec![0f32; ny];
                unsafe { self.s.memcpy_dtoh(&mut h, y)? };
                self.s.sync()?;
                outs.push(h);
            }
            let diff = if outs.len() == 2 { outs[0].iter().zip(&outs[1]).filter(|(a, b)| a.to_bits() != b.to_bits()).count() } else { 0 };
            out.push((name, bytes, res[0], res[1], diff));
        }
        if let Some(g) = &self.smg {
            g.on.set(true);
        }
        Ok(out)
    }
}

impl Model {
    /// One W4A16 shape (n x k) with random NVFP4 weights and random bf16 x at `m` rows, through gemv_dec_raw with
    /// muse's GEMVs and with MUSE_SMG: (weight bytes, us, us smg (0: no smg), output words that differ).
    pub fn bench_shape(&self, n: usize, k: usize, m: usize, reps: usize) -> Result<(usize, f64, f64, usize)> {
        let mut seed = 0x2545_f491_4f6c_dd1du64 ^ (n * 31 + k * 7 + m) as u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let codes: Vec<u8> = (0..n * k / 2).map(|_| next() as u8).collect();
        let sf: Vec<u8> = (0..n * k / 16).map(|_| 0x28 + (next() % 24) as u8).collect();
        let ws: Vec<f32> = (0..n).map(|_| 1.0 / 64.0).collect();
        let x: Vec<f32> = (0..m * k).map(|_| f32::from_bits(((((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).to_bits()) & 0xffff_0000)).collect();
        let (dc, ds, dw, dx) = (DeviceBuffer::from_slice(&codes)?, DeviceBuffer::from_slice(&sf)?, DeviceBuffer::from_slice(&ws)?, DeviceBuffer::from_slice(&x)?);
        let dy = DeviceBuffer::<f32>::zeroed(m * n)?;
        let bytes = codes.len() + sf.len();
        let mut res = [0.0f64; 2];
        let mut outs = vec![];
        for pass in 0..2 {
            if pass == 1 && self.smg.is_none() {
                break;
            }
            if let Some(g) = &self.smg {
                g.on.set(pass == 1);
            }
            let call = || unsafe { self.gemv_dec_raw(dy.ptr(), n, dx.ptr(), k, m, dc.ptr(), ds.ptr(), dw.ptr(), n, k) };
            for _ in 0..3 {
                call()?;
            }
            self.s.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                call()?;
            }
            self.s.sync()?;
            res[pass] = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let mut h = vec![0f32; m * n];
            unsafe { self.s.memcpy_dtoh(&mut h, dy.ptr())? };
            self.s.sync()?;
            outs.push(h);
        }
        if let Some(g) = &self.smg {
            g.on.set(true);
        }
        let diff = if outs.len() == 2 { outs[0].iter().zip(&outs[1]).filter(|(a, b)| a.to_bits() != b.to_bits()).count() } else { 0 };
        Ok((bytes, res[0], res[1], diff))
    }
}
