//! Compiles portable C11 SIMD kernels (`csrc/hmmbuild_kern.c`) into a static
//! archive using plain `cc` (zero build crates). Per-function target attributes
//! are dispatched at runtime by CPUID, so baseline x86-64 is never violated.
//! CUDA libraries are built separately by `scripts/build_cuda.sh` and loaded
//! dynamically via `dlopen` only when `--device gpu|cuda` is requested.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let obj = out.join("hmmbuild_kern.o");
    let lib = out.join("libhmmbuild_kern.a");

    let st = Command::new(&cc)
        .args([
            "-O3",
            "-fPIC",
            "-std=gnu11",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-fno-strict-aliasing",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-c",
            "csrc/hmmbuild_kern.c",
            "-Icsrc",
            "-o",
        ])
        .arg(&obj)
        .status()
        .expect("failed to invoke C compiler");
    assert!(st.success(), "C compilation failed: {st}");

    let _ = std::fs::remove_file(&lib);
    let st = Command::new(&ar)
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to invoke ar");
    assert!(st.success(), "ar failed: {st}");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=hmmbuild_kern");
    println!("cargo:rerun-if-changed=csrc/hmmbuild_kern.c");
    println!("cargo:rerun-if-changed=csrc/hmmbuild_kern.h");
    println!("cargo:rerun-if-env-changed=CC");
}
