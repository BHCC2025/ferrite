//! Writes reference vectors of the canonical arithmetic (scalar text, `fe_tq::spec`) for a folder of test cases.
//!
//!   tq-vec CASES_DIR OUT_DIR
//!
//! CASES_DIR: `index.tsv` (name, bits, group, ... per line; a header line is skipped), `<name>.blob` (one expert,
//! model folder layout) and `<name>.x` (f32 [8][6144]). OUT_DIR gets per case `.xq` (int8 [8][6144]), `.xd`
//! (f32 [8][24]), `.h` (f32 [8][2048]), `.hq` (int8 [8][2048]), `.hd` (f32 [8][8]) and `.y` (f32 [8][6144]).
use anyhow::{Context, Result, bail};
use fe_tq::model::blob_layout;
use fe_tq::{Fmt, HID, INTER, spec};
use std::path::Path;

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 {
        bail!("usage: tq-vec CASES_DIR OUT_DIR");
    }
    let (cases, out) = (Path::new(&a[1]), Path::new(&a[2]));
    std::fs::create_dir_all(out)?;
    for line in std::fs::read_to_string(cases.join("index.tsv"))?.lines() {
        let c: Vec<&str> = line.split('\t').collect();
        let (Some(name), Some(Ok(bits)), Some(Ok(group))) = (c.first(), c.get(1).map(|s| s.parse::<u8>()), c.get(2).map(|s| s.parse::<u8>())) else { continue };
        let f = Fmt { bits, group };
        if !Fmt::ALL.contains(&f) {
            bail!("{name}: unknown format t{bits}g{group}");
        }
        let blob = std::fs::read(cases.join(format!("{name}.blob")))?;
        let xb = std::fs::read(cases.join(format!("{name}.x")))?;
        if xb.len() != 8 * HID * 4 {
            bail!("{name}.x: {} bytes, expected {}", xb.len(), 8 * HID * 4);
        }
        let x: Vec<f32> = xb.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let lay = blob_layout(f);
        let part = |t: usize, meta: bool| -> Result<&[u8]> {
            let (rows, nsb) = if t < 2 { (INTER, HID / 256) } else { (HID, INTER / 256) };
            let (off, n) = if meta { (lay[t].1, rows * nsb * f.meta_sb()) } else { (lay[t].0, rows * nsb * f.q_sb()) };
            blob.get(off..off + n).with_context(|| format!("{name}.blob is too short for {}", f.tag()))
        };
        let mut xq = vec![0i8; 8 * HID];
        let xd: Vec<f32> = (0..8 * HID / 256).map(|b| spec::quant_block(&x[b * 256..], &mut xq[b * 256..])).collect();
        let xqr: Vec<&[i8]> = xq.chunks_exact(HID).collect();
        let xdr: Vec<&[f32]> = xd.chunks_exact(HID / 256).collect();
        let (h, y) = spec::expert(f, [part(0, false)?, part(1, false)?, part(2, false)?], [part(0, true)?, part(1, true)?, part(2, true)?], &xqr, &xdr);
        let (h, y) = (h.concat(), y.concat());
        let mut hq = vec![0i8; 8 * INTER];
        let hd: Vec<f32> = (0..8 * INTER / 256).map(|b| spec::quant_block(&h[b * 256..], &mut hq[b * 256..])).collect();
        for (ext, data) in [("xq", bytes_of(&xq)), ("xd", bytes_of(&xd)), ("h", bytes_of(&h)), ("hq", bytes_of(&hq)), ("hd", bytes_of(&hd)), ("y", bytes_of(&y))] {
            std::fs::write(out.join(format!("{name}.{ext}")), data)?;
        }
        println!("{name} {}: y[0][0..3] = {:?}", f.tag(), &y[..3]);
    }
    Ok(())
}
