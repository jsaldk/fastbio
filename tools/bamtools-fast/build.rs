use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/bamtools_simd.c");
    println!("cargo:rerun-if-changed=csrc/bamtools_simd.h");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj = out_dir.join("bamtools_simd.o");
    let lib = out_dir.join("libbamtools_simd.a");

    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let status = Command::new(&cc)
        .args([
            "-std=c11",
            "-O3",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-fno-strict-aliasing",
            "-c",
            "csrc/bamtools_simd.c",
            "-o",
        ])
        .arg(&obj)
        .status()
        .expect("failed to invoke C compiler");
    assert!(status.success(), "C compiler failed for csrc/bamtools_simd.c");

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed for libbamtools_simd.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bamtools_simd");
    println!("cargo:rustc-link-arg=-rdynamic");
}
