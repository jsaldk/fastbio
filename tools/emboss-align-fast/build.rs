use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());

    // Compiled-in EMBOSS matrices (data/matrices/*).
    let mdir = manifest.join("data/matrices");
    let mut names: Vec<String> = fs::read_dir(&mdir)
        .expect("data/matrices")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    let mut src = String::from("pub static BUILTIN_MATRICES: &[(&str, &str)] = &[\n");
    for n in &names {
        let p = mdir.join(n);
        src.push_str(&format!("    ({:?}, include_str!({:?})),\n", n, p.to_string_lossy()));
        println!("cargo:rerun-if-changed={}", p.display());
    }
    src.push_str("];\n");
    fs::write(out.join("builtin_matrices.rs"), src).unwrap();

    // Portable C SIMD kernels: per-function target attributes, runtime CPUID
    // dispatch on the Rust side. Never -march=native.
    println!("cargo:rerun-if-changed=csrc/simd_kernels.c");
    println!("cargo:rerun-if-changed=csrc/simd_kernels.h");
    cc::Build::new()
        .file("csrc/simd_kernels.c")
        .opt_level(3)
        .flag_if_supported("-fno-strict-aliasing")
        .flag_if_supported("-fno-fast-math")
        .flag_if_supported("-ffp-contract=off")
        .warnings(true)
        .compile("eaf_simd");
}
