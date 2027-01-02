use std::env;

fn main() {
    println!("cargo:rerun-if-changed=csrc/clustalw_simd.h");
    println!("cargo:rerun-if-changed=csrc/simd_dispatch.c");
    println!("cargo:rerun-if-changed=csrc/simd_scalar.c");
    println!("cargo:rerun-if-changed=csrc/simd_avx2.c");
    println!("cargo:rerun-if-changed=csrc/simd_avx512.c");

    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let mut base = cc::Build::new();
    base.file("csrc/simd_dispatch.c")
        .file("csrc/simd_scalar.c")
        .include("csrc")
        .opt_level(3)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-ffp-contract=off")
        .flag_if_supported("-fno-math-errno")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra");
    if arch == "x86_64" {
        base.define("CW_HAVE_X86_SIMD", "1");
    }
    base.compile("clustalw_simd_base");

    if arch == "x86_64" {
        cc::Build::new()
            .file("csrc/simd_avx2.c")
            .include("csrc")
            .opt_level(3)
            .flag_if_supported("-std=c11")
            .flag("-mavx2")
            .flag_if_supported("-ffp-contract=off")
            .flag_if_supported("-fno-math-errno")
            .flag_if_supported("-Wall")
            .flag_if_supported("-Wextra")
            .compile("clustalw_simd_avx2");

        cc::Build::new()
            .file("csrc/simd_avx512.c")
            .include("csrc")
            .opt_level(3)
            .flag_if_supported("-std=c11")
            .flag("-mavx512f")
            .flag("-mavx512bw")
            .flag("-mavx512dq")
            .flag_if_supported("-ffp-contract=off")
            .flag_if_supported("-fno-math-errno")
            .flag_if_supported("-Wall")
            .flag_if_supported("-Wextra")
            .compile("clustalw_simd_avx512");
    }
}
