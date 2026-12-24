use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=c/gcta_simd.c");
    println!("cargo:rerun-if-changed=c/gcta_simd.h");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("gcta_simd.o");
    let lib_path = out_dir.join("libgcta_simd.a");

    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    let status = Command::new(&cc)
        .args([
            "-std=c11",
            "-O3",
            "-ffp-contract=off",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-c",
            "c/gcta_simd.c",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke C compiler");
    assert!(status.success(), "C compilation of c/gcta_simd.c failed");

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "archiving libgcta_simd.a failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=gcta_simd");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=c");
}
