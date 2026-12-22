fn main() {
    println!("cargo:rerun-if-changed=csrc/trimal_kernels.h");
    println!("cargo:rerun-if-changed=csrc/trimal_cpu_base.c");
    println!("cargo:rerun-if-changed=csrc/trimal_cpu_avx2.c");
    println!("cargo:rerun-if-changed=csrc/trimal_cpu_avx512.c");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let mut base = cc::Build::new();
    base.file("csrc/trimal_cpu_base.c")
        .include("csrc")
        .opt_level(3)
        .flag("-ffp-contract=off")
        .flag_if_supported("-fno-math-errno");
    base.compile("trimal_cpu_base");

    if target_arch == "x86_64" {
        cc::Build::new()
            .file("csrc/trimal_cpu_avx2.c")
            .include("csrc")
            .opt_level(3)
            .flag("-mavx2")
            .flag("-mfma")
            .flag("-ffp-contract=off")
            .flag_if_supported("-fno-math-errno")
            .compile("trimal_cpu_avx2");

        cc::Build::new()
            .file("csrc/trimal_cpu_avx512.c")
            .include("csrc")
            .opt_level(3)
            .flag("-mavx512f")
            .flag("-mavx512bw")
            .flag("-mavx512dq")
            .flag("-mavx512vl")
            .flag("-mfma")
            .flag("-ffp-contract=off")
            .flag_if_supported("-fno-math-errno")
            .compile("trimal_cpu_avx512");
    }

    println!("cargo:rustc-link-lib=dylib=m");
}
