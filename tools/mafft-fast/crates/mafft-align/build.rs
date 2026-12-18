//! Compiles the C SIMD kernels (csrc/) into three isolated static units:
//! a portable baseline (no -march), an AVX2 unit and an AVX-512 unit. The
//! AVX units are only entered after runtime CPUID dispatch, so the binary
//! never raises SIGILL on AVX2-only or pre-AVX2 hosts.
use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../csrc");
    for f in ["mafft_kernels.h", "mafft_dp_template.h", "mafft_cpu_base.c", "mafft_cpu_avx2.c", "mafft_cpu_avx512.c"] {
        println!("cargo:rerun-if-changed={}", root.join(f).display());
    }
    let common = |b: &mut cc::Build| {
        b.include(&root).opt_level(3).flag_if_supported("-fno-math-errno")
            .flag_if_supported("-ffp-contract=off").flag_if_supported("-fno-strict-aliasing").flag_if_supported("-Wno-psabi");
    };
    let mut b = cc::Build::new();
    common(&mut b);
    b.file(root.join("mafft_cpu_base.c")).compile("mafft_cpu_base");

    let mut b = cc::Build::new();
    common(&mut b);
    b.file(root.join("mafft_cpu_avx2.c")).flag("-mavx2").compile("mafft_cpu_avx2");

    let mut b = cc::Build::new();
    common(&mut b);
    b.file(root.join("mafft_cpu_avx512.c"))
        .flag("-mavx512f").flag("-mavx512bw").flag("-mavx512vl")
        .compile("mafft_cpu_avx512");
}
