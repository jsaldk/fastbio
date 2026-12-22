use std::env;

fn main() {
    println!("cargo:rerun-if-changed=csrc/simd_kernels.h");
    println!("cargo:rerun-if-changed=csrc/scoring_inlines.h");
    println!("cargo:rerun-if-changed=csrc/simd_dispatch.c");
    println!("cargo:rerun-if-changed=csrc/kernels_scalar.c");
    println!("cargo:rerun-if-changed=csrc/kernels_avx2.c");
    println!("cargo:rerun-if-changed=csrc/kernels_avx512.c");
    println!("cargo:rerun-if-changed=csrc/mt_scanner.h");
    println!("cargo:rerun-if-changed=csrc/mt_scanner.c");

    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let mut base = cc::Build::new();
    base.include("csrc")
        .file("csrc/simd_dispatch.c")
        .file("csrc/kernels_scalar.c")
        .file("csrc/mt_scanner.c")
        .std("c11")
        .opt_level(3)
        .warnings(false)
        .flag_if_supported("-fno-math-errno")
        .flag_if_supported("-fdebug-prefix-map=/=.")
        .flag_if_supported("-ffile-prefix-map=/=.");

    if arch == "x86_64" {
        base.define("AF_HAVE_X86_SIMD", "1");
    }
    base.compile("aragorn_simd_base");

    if arch == "x86_64" {
        let mut avx2 = cc::Build::new();
        avx2.include("csrc")
            .file("csrc/kernels_avx2.c")
            .define("AF_HAVE_X86_SIMD", "1")
            .std("c11")
            .opt_level(3)
            .warnings(true)
            .flag("-mavx2")
            .flag_if_supported("-fno-math-errno")
            .flag_if_supported("-fdebug-prefix-map=/=.")
            .flag_if_supported("-ffile-prefix-map=/=.");
        avx2.compile("aragorn_simd_avx2");

        let mut avx512 = cc::Build::new();
        avx512
            .include("csrc")
            .file("csrc/kernels_avx512.c")
            .define("AF_HAVE_X86_SIMD", "1")
            .std("c11")
            .opt_level(3)
            .warnings(true)
            .flag("-mavx512f")
            .flag("-mavx512bw")
            .flag_if_supported("-fno-math-errno")
            .flag_if_supported("-fdebug-prefix-map=/=.")
            .flag_if_supported("-ffile-prefix-map=/=.");
        avx512.compile("aragorn_simd_avx512");
    }
}
