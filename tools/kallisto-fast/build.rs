fn main() {
    println!("cargo:rerun-if-changed=csrc/kfast_simd.h");
    println!("cargo:rerun-if-changed=csrc/kfast_dispatch.c");
    println!("cargo:rerun-if-changed=csrc/kfast_scalar.c");
    println!("cargo:rerun-if-changed=csrc/kfast_avx2.c");
    println!("cargo:rerun-if-changed=csrc/kfast_avx512.c");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    // Common scalar + dispatch translation units (no target-specific ISA flags)
    cc::Build::new()
        .file("csrc/kfast_scalar.c")
        .file("csrc/kfast_dispatch.c")
        .include("csrc")
        .opt_level(3)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .compile("kfast_core");

    if target_arch == "x86_64" {
        cc::Build::new()
            .file("csrc/kfast_avx2.c")
            .include("csrc")
            .opt_level(3)
            .flag("-std=c11")
            .flag("-mavx2")
            .flag("-mbmi2")
            .flag("-mpopcnt")
            .flag_if_supported("-Wall")
            .flag_if_supported("-Wextra")
            .compile("kfast_avx2");

        cc::Build::new()
            .file("csrc/kfast_avx512.c")
            .include("csrc")
            .opt_level(3)
            .flag("-std=c11")
            .flag("-mavx512f")
            .flag("-mavx512bw")
            .flag("-mavx512vl")
            .flag("-mbmi2")
            .flag("-mpopcnt")
            .flag_if_supported("-Wall")
            .flag_if_supported("-Wextra")
            .compile("kfast_avx512");
    }
}
