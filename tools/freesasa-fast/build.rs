// Builds the portable C11 SIMD kernels (csrc/sasa_simd.c) into a static archive
// using the system C compiler. Wide AVX2+FMA and AVX-512F paths use per-function
// target attributes with runtime CPUID dispatch so the binary runs on any x86-64 CPU.
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());

    println!("cargo:rerun-if-changed=csrc/sasa_simd.c");
    println!("cargo:rerun-if-changed=csrc/sasa_simd.h");
    println!("cargo:rerun-if-changed=build.rs");

    let obj = out.join("sasa_simd.o");
    let st = Command::new(&cc)
        .args([
            "-O3",
            "-fPIC",
            "-std=c11",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-g0",
            "-Wall",
            "-Wextra",
            "-Icsrc",
            "-c",
            "csrc/sasa_simd.c",
            "-o",
        ])
        .arg(&obj)
        .status()
        .expect("failed to invoke C compiler");
    assert!(st.success(), "C compilation failed for csrc/sasa_simd.c");

    let lib = out.join("libfreesasa_simd.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new(&ar)
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to invoke ar");
    assert!(st.success(), "ar failed for libfreesasa_simd.a");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=freesasa_simd");
    println!("cargo:rustc-link-lib=m");
}
