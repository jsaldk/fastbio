// Compiles the C SIMD kernels (csrc/) into a static archive with the system C
// compiler. No external crates; wide paths use per-function target
// attributes so the binary runs on any x86-64 CPU.
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let srcs = ["csrc/fpf_mc.c"];
    let mut objs = Vec::new();
    for s in srcs {
        println!("cargo:rerun-if-changed={}", s);
        let o = out
            .join(PathBuf::from(s).file_stem().unwrap())
            .with_extension("o");
        let st = Command::new(&cc)
            .args([
                "-O3",
                "-fPIC",
                "-std=c11",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-g0",
                "-Wall",
                "-Icsrc",
                "-c",
                s,
                "-o",
            ])
            .arg(&o)
            .status()
            .expect("failed to run the C compiler");
        assert!(st.success(), "C compile failed for {}", s);
        objs.push(o);
    }
    println!("cargo:rerun-if-changed=csrc/fpf_mc.h");
    let lib = out.join("libfpf_simd.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .args(&objs)
        .status()
        .expect("failed to run ar");
    assert!(st.success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fpf_simd");
}
