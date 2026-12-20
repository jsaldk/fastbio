//! Compiles the portable C SIMD kernels with the system C compiler. Each
//! kernel carries its own `target(...)` attribute; the file itself is built
//! for baseline x86-64 (no -march=native) with FMA contraction disabled so
//! results are bit-identical to the scalar path.
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let obj = out.join("simd.o");
    let st = Command::new(&cc)
        .args(["-O3", "-fPIC", "-ffp-contract=off", "-fno-fast-math", "-c", "csrc/simd.c", "-o"])
        .arg(&obj)
        .status()
        .expect("C compiler");
    assert!(st.success(), "compiling csrc/simd.c failed");
    let lib = out.join("libdssp_simd.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new(env::var("AR").unwrap_or_else(|_| "ar".into()))
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("ar");
    assert!(st.success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=dssp_simd");
    println!("cargo:rerun-if-changed=csrc/simd.c");
    println!("cargo:rerun-if-changed=build.rs");
}
