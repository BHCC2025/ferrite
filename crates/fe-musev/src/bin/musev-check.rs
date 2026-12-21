//! musev-check MODEL_DIR IMAGE OUT_PREFIX [--dump] [--reps N]
//! Runs the vision encoder on one image (CUDA device 0 of the visible set) and writes
//!   OUT_PREFIX.emb.f32   [n_tokens][6656] f32 (the bf16 rows widened)
//!   OUT_PREFIX.pix.f32   [patches][1176] f32 (the processor's pixel values, this crate's preprocessing)
//!   OUT_PREFIX.grid.txt  "gh gw"
//!   with --dump: OUT_PREFIX.{ln_pre,layer0,layer3,layer49}.f32 [patches][1536] (raster order), .tower.f32 [n][6144]
//! and prints tokens, encoder time (median of --reps runs after one warm-up) and device memory.
use anyhow::{Context, Result};
use fe_cuda::{DeviceBuffer, Stream};
use fe_musev::{VisionModel, TEXT_D};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn write_f32(path: &str, v: &[f32]) -> Result<()> {
    let mut f = std::fs::File::create(path).with_context(|| path.to_string())?;
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    f.write_all(b)?;
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: musev-check MODEL_DIR IMAGE OUT_PREFIX [--dump] [--reps N]");
        std::process::exit(2);
    }
    let dumpf = a.iter().any(|x| x == "--dump");
    let reps: usize = a.iter().position(|x| x == "--reps").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(3);
    let out = &a[3];
    let ctx = fe_cuda::Context::new(0)?;
    let (free0, _) = ctx.mem_info()?;
    let t = Instant::now();
    let vm = VisionModel::load(Path::new(&a[1]))?;
    let (free1, total) = ctx.mem_info()?;
    println!("load {:.2}s weights {:.1} MB, vram_bytes {:.1} MB (cuMemGetInfo delta {:.1} MB of {:.0} MB)", t.elapsed().as_secs_f64(),
        vm.weight_bytes() as f64 / 1e6, vm.vram_bytes() as f64 / 1e6, (free0 - free1) as f64 / 1e6, total as f64 / 1e6);
    let bytes = std::fs::read(&a[2]).with_context(|| a[2].clone())?;
    if let Ok(path) = std::env::var("MUSEV_DUMP_RGB") {
        let rgb = fe_musev::pre::decode(&bytes)?;
        std::fs::write(&path, &rgb.data)?;
        println!("decoded {}x{} RGB -> {path}", rgb.width, rgb.height);
    }
    let t = Instant::now();
    let p = if a.iter().any(|x| x == "--video") {
        let (frames, times) = fe_musev::pre::decode_animation(&bytes)?;
        let dur = times.last().copied().unwrap_or(0.0) + if times.len() > 1 { times[1] - times[0] } else { 1.0 };
        let avg_fps = frames.len() as f64 / dur.max(1e-6);
        let idx = fe_musev::pre::sample_video(frames.len(), avg_fps, fe_musev::VIDEO_FPS, fe_musev::VIDEO_MAX_FRAMES);
        println!("video: {} frames, {:.2} fps, {:.2} s; sampled {:?}", frames.len(), avg_fps, dur, idx);
        let sf: Vec<fe_musev::pre::Rgb> = idx.iter().map(|&i| fe_musev::pre::Rgb { width: frames[i].width,
            height: frames[i].height, data: frames[i].data.clone() }).collect();
        let st: Vec<f64> = idx.iter().map(|&i| i as f64 / avg_fps).collect();
        vm.prepare_video(&sf, &st)?
    } else {
        vm.prepare(&bytes)?
    };
    let prep = t.elapsed().as_secs_f64();
    if p.is_video() {
        let parts: Vec<String> = p.prompt_parts().iter().take(6).map(|x| match x {
            fe_musev::PromptPart::Text(t) => format!("{t:?}"),
            fe_musev::PromptPart::Tokens(v) => format!("{}x{}..{}", v.len(), v[0], v[v.len() - 1]),
        }).collect();
        println!("video groups {} pool {} tokens/group {} timestamps {:?}; prompt parts {} ...", p.groups, p.pool,
            p.tokens_per_group(), p.timestamps, parts.join(" "));
    }
    let nt = p.n_tokens();
    println!("image {}: resized {}x{} grid {}x{} patches {} tokens {} prompt run {} (prepare {:.1} ms)", a[2], p.width, p.height,
        p.gh, p.gw, p.gh * p.gw, nt, p.prompt_tokens().len(), prep * 1e3);
    std::fs::write(format!("{out}.grid.txt"), format!("{} {} {}\n", p.gh, p.gw, p.groups))?;
    write_f32(&format!("{out}.pix.f32"), &p.pixel_values())?;
    let s = Stream::new()?;
    let ob = DeviceBuffer::<u16>::alloc(nt * TEXT_D)?;
    // the first chunk's groups; un-permute a window-order residual to raster order
    let ng = p.gh * p.gw;
    let k = p.groups.min((vm.max_patches() / ng).max(1));
    let n = k * ng;
    let ntd = k * p.tokens_per_group();
    let inv_order: Vec<u32> = {
        let (order, _) = fe_musev::pre::windows(p.gh, p.gw, 32, 32);
        (0..k).flat_map(|g| order.iter().map(move |&x| x + (g * ng) as u32)).collect()
    };
    let mut dump = |name: &str, ptr: fe_cuda::DevPtr| -> Result<()> {
        if !dumpf {
            return Ok(());
        }
        s.sync()?;
        if name == "tower" {
            let mut h = vec![0u16; ntd * 6144];
            fe_cuda::memcpy_dtoh(&mut h, ptr)?;
            let f: Vec<f32> = h.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect();
            return write_f32(&format!("{out}.tower.f32"), &f);
        }
        let mut w = vec![0f32; n * 1536];
        fe_cuda::memcpy_dtoh(&mut w, ptr)?;
        let mut r = vec![0f32; n * 1536];
        for (i, &src) in inv_order.iter().enumerate() {
            r[src as usize * 1536..(src as usize + 1) * 1536].copy_from_slice(&w[i * 1536..(i + 1) * 1536]);
        }
        write_f32(&format!("{out}.{name}.f32"), &r)
    };
    vm.encode_dump(&s, &p, ob.ptr(), &mut dump)?;
    s.sync()?;
    let mut times = vec![];
    for _ in 0..reps {
        let t = Instant::now();
        vm.encode(&s, &p, ob.ptr())?;
        s.sync()?;
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = if times.is_empty() { 0.0 } else { times[times.len() / 2] };
    let mut h = vec![0u16; nt * TEXT_D];
    ob.copy_to(&mut h)?;
    let f: Vec<f32> = h.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect();
    let bad = f.iter().filter(|x| !x.is_finite()).count();
    write_f32(&format!("{out}.emb.f32"), &f)?;
    println!("encode median {:.1} ms over {} runs (min {:.1} ms), {:.0} tokens/s; non-finite {}", med * 1e3, reps,
        times.first().copied().unwrap_or(0.0) * 1e3, nt as f64 / med.max(1e-9), bad);
    Ok(())
}
