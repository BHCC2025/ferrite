// With the test feature `cref`: compiles cref/tq_ref.c (the C reference kernel, the flags of bench/build3.sh) into a
// static library for tq-check. Without it this script does nothing, so the engine build needs no C compiler.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=cref/tq_ref.c");
    println!("cargo:rerun-if-env-changed=TQ_CREF_CC");
    if env::var_os("CARGO_FEATURE_CREF").is_none() {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cc = env::var("TQ_CREF_CC").unwrap_or_else(|_| "gcc".into());
    let obj = out.join("tq_ref.o");
    let lib = out.join("libtqref.a");
    let st = Command::new(&cc)
        .args(["-O3", "-march=znver3", "-mavx2", "-mfma", "-mf16c", "-fno-math-errno", "-fno-trapping-math", "-c", "cref/tq_ref.c", "-o"])
        .arg(&obj)
        .status()
        .expect("fe-tq cref: could not run the C compiler (TQ_CREF_CC, default gcc)");
    assert!(st.success(), "fe-tq cref: tq_ref.c did not compile");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar").arg("crs").arg(&lib).arg(&obj).status().expect("fe-tq cref: could not run ar");
    assert!(st.success(), "fe-tq cref: ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=tqref");
}
