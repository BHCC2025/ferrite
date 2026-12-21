// k-muse through fe-kbuild, then launch bounds (as fe-moe's build.rs): a kernel whose name ends in `_t{threads}` gets
// `.maxntid {threads}, 1, 1` after its parameter list (ptxas then keeps its registers to what that block size allows),
// and the PTX is assembled again.
use std::path::PathBuf;

fn main() {
    let cubin = fe_kbuild::build("k-muse");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let ptx = std::fs::read_to_string(out.join("k_muse.ptx")).unwrap();
    let mut patched = String::with_capacity(ptx.len() + 4096);
    let mut pending: Option<String> = None;
    let mut any = false;
    for line in ptx.lines() {
        if let Some(rest) = line.strip_prefix(".visible .entry ") {
            let name = rest.split('(').next().unwrap_or("");
            pending = name.rsplit_once("_t").and_then(|(_, t)| t.parse::<u32>().ok()).map(|t| format!(".maxntid {t}, 1, 1"));
        }
        patched.push_str(line);
        patched.push('\n');
        if pending.is_some() && line.starts_with(')') {
            patched.push_str(&pending.take().unwrap());
            patched.push('\n');
            any = true;
        }
    }
    if any {
        let pp = out.join("k_muse.lb.ptx");
        std::fs::write(&pp, patched).unwrap();
        fe_kbuild::assemble(&pp, &cubin);
    }
}
