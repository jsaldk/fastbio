fn main() {
    println!("cargo:rerun-if-changed=csrc/simd_kernels.h");
    println!("cargo:rerun-if-changed=csrc/ssv_scalar.c");
    println!("cargo:rerun-if-changed=csrc/ssv_avx2.c");
    println!("cargo:rerun-if-changed=csrc/ssv_avx512.c");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    cc::Build::new()
        .file("csrc/ssv_scalar.c")
        .include("csrc")
        .opt_level(3)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-fno-math-errno")
        .compile("barrnap_simd_scalar");

    if target_arch == "x86_64" {
        cc::Build::new()
            .file("csrc/ssv_avx2.c")
            .include("csrc")
            .opt_level(3)
            .flag("-std=c11")
            .flag("-mavx2")
            .flag("-mfma")
            .flag("-fno-math-errno")
            .compile("barrnap_simd_avx2");

        let mut avx512 = cc::Build::new();
        avx512
            .file("csrc/ssv_avx512.c")
            .include("csrc")
            .opt_level(3)
            .flag("-std=c11")
            .flag("-mavx512f")
            .flag("-mavx512bw")
            .flag("-fno-math-errno");
        avx512.compile("barrnap_simd_avx512");
    }
}
