// k-moe through fe-kbuild, then launch bounds (as fe-exl3's build.rs): kernels named `..._w{warps}_o{programs}` get
// `.maxntid {32 * warps}, 1, 1` and `.minnctapersm {programs}` after their parameter list, and the PTX is assembled
// again. k-moe compiles k-exl3's body.rs / util.rs (`#[path]`), which fe-kbuild does not watch for another crate, so
// watch them here.
use std::path::PathBuf;

fn launch_bounds(name: &str) -> Option<String> {
    let (mut warps, mut occ) = (None, None);
    for part in name.split('_') {
        if let Some(v) = part.strip_prefix('w') {
            warps = v.parse::<u32>().ok();
        }
        if let Some(v) = part.strip_prefix('o') {
            occ = v.parse::<u32>().ok();
        }
    }
    Some(format!(".maxntid {}, 1, 1\n.minnctapersm {}", 32 * warps?, occ?))
}

fn main() {
    let root = fe_kbuild::workspace_root();
    for f in ["body.rs", "util.rs", "ptile.rs"] {
        println!("cargo:rerun-if-changed={}", root.join("kernels/k-exl3/src").join(f).display());
    }
    let cubin = fe_kbuild::build("k-moe");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let ptx = std::fs::read_to_string(out.join("k_moe.ptx")).unwrap();
    let mut patched = String::with_capacity(ptx.len() + 4096);
    let mut pending: Option<String> = None;
    for line in ptx.lines() {
        if let Some(rest) = line.strip_prefix(".visible .entry ") {
            let name = rest.split('(').next().unwrap_or("");
            pending = if name.contains("_o") { launch_bounds(name) } else { None };
        }
        patched.push_str(line);
        patched.push('\n');
        if pending.is_some() && line.starts_with(')') {
            patched.push_str(&pending.take().unwrap());
            patched.push('\n');
        }
    }
    let pp = out.join("k_moe.lb.ptx");
    std::fs::write(&pp, patched).unwrap();
    fe_kbuild::assemble(&pp, &cubin);
}
