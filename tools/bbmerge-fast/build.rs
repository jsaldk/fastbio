fn main() {
    println!("cargo:rerun-if-changed=csrc/simd_kernels.h");
    println!("cargo:rerun-if-changed=csrc/simd_dispatch.c");
    println!("cargo:rerun-if-changed=csrc/simd_scalar.c");
    println!("cargo:rerun-if-changed=csrc/simd_avx2.c");
    println!("cargo:rerun-if-changed=csrc/simd_avx512.c");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let mut base = cc::Build::new();
    base.include("csrc")
        .std("c11")
        .opt_level(3)
        .warnings(true)
        .file("csrc/simd_scalar.c")
        .file("csrc/simd_dispatch.c");

    if target_arch == "x86_64" {
        base.define("BBMERGE_ARCH_X86_64", "1");

        cc::Build::new()
            .include("csrc")
            .std("c11")
            .opt_level(3)
            .warnings(true)
            .flag("-mavx2")
            .define("BBMERGE_ARCH_X86_64", "1")
            .file("csrc/simd_avx2.c")
            .compile("bbmerge_simd_avx2");

        cc::Build::new()
            .include("csrc")
            .std("c11")
            .opt_level(3)
            .warnings(true)
            .flag("-mavx512f")
            .flag("-mavx512bw")
            .flag("-mavx512vl")
            .define("BBMERGE_ARCH_X86_64", "1")
            .file("csrc/simd_avx512.c")
            .compile("bbmerge_simd_avx512");
    }

    base.compile("bbmerge_simd_core");
}
