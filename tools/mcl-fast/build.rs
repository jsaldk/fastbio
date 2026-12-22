fn main() {
    println!("cargo:rerun-if-changed=csrc/mcl_simd.h");
    println!("cargo:rerun-if-changed=csrc/mcl_simd_dispatch.c");
    println!("cargo:rerun-if-changed=csrc/mcl_simd_base.c");
    println!("cargo:rerun-if-changed=csrc/mcl_simd_avx2.c");
    println!("cargo:rerun-if-changed=csrc/mcl_simd_avx512.c");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    cc::Build::new()
        .file("csrc/mcl_simd_dispatch.c")
        .file("csrc/mcl_simd_base.c")
        .include("csrc")
        .opt_level(3)
        .flag_if_supported("-std=c11")
        .flag("-ffp-contract=off")
        .flag_if_supported("-fno-math-errno")
        .compile("mcl_simd_base");

    if target_arch == "x86_64" {
        cc::Build::new()
            .file("csrc/mcl_simd_avx2.c")
            .include("csrc")
            .opt_level(3)
            .flag_if_supported("-std=c11")
            .flag("-mavx2")
            .flag("-mfma")
            .flag("-ffp-contract=off")
            .flag_if_supported("-fno-math-errno")
            .compile("mcl_simd_avx2");

        cc::Build::new()
            .file("csrc/mcl_simd_avx512.c")
            .include("csrc")
            .opt_level(3)
            .flag_if_supported("-std=c11")
            .flag("-mavx512f")
            .flag("-mavx512dq")
            .flag("-mavx512vl")
            .flag("-mfma")
            .flag("-ffp-contract=off")
            .flag_if_supported("-fno-math-errno")
            .compile("mcl_simd_avx512");
    }

    println!("cargo:rustc-link-lib=dylib=m");
}
