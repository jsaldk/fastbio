//! Builds the C SIMD kernels in csrc/. ISA flags are chosen by file-name suffix so every
//! file is compiled for exactly one instruction set and dispatched at runtime via CPUID:
//!   *_avx512.c -> AVX-512 F/BW/VL/DQ ; *_avx2.c -> AVX2+FMA+BMI2 ; other *.c -> baseline x86-64.
//! Never uses -march=native.
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-changed=build.rs");
    let mut files: Vec<_> = std::fs::read_dir("csrc")
        .map(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).collect())
        .unwrap_or_default();
    files.sort();
    for f in files.iter().filter(|f| f.extension().map(|e| e == "c").unwrap_or(false)) {
        println!("cargo:rerun-if-changed={}", f.display());
        let stem = f.file_stem().unwrap().to_string_lossy().to_string();
        if stem == "fixed_seeds" && std::env::var_os("CARGO_FEATURE_FIXED_SEEDS").is_none() {
            continue;
        }
        let mut b = cc::Build::new();
        b.file(f).include("csrc").opt_level(3).flag("-fno-math-errno").flag("-fPIC").warnings(true);
        if stem.ends_with("_avx512") {
            for fl in ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx2", "-mfma", "-mbmi2", "-mpopcnt"] {
                b.flag(fl);
            }
        } else if stem.ends_with("_avx2") {
            for fl in ["-mavx2", "-mfma", "-mbmi2", "-mpopcnt"] {
                b.flag(fl);
            }
        }
        b.compile(&format!("mmsf_{stem}"));
    }
    let _ = Path::new("cuda");
}
