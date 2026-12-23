fn main() {
    println!("cargo:rerun-if-changed=c/simd_kernels.h");
    println!("cargo:rerun-if-changed=c/simd_fmi_impl.h");
    println!("cargo:rerun-if-changed=c/simd_dispatch.c");
    println!("cargo:rerun-if-changed=c/simd_scalar.c");
    println!("cargo:rerun-if-changed=c/simd_avx2.c");
    println!("cargo:rerun-if-changed=c/simd_avx512.c");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    cc::Build::new()
        .file("c/simd_scalar.c")
        .file("c/simd_dispatch.c")
        .flag("-O3")
        .flag("-std=c11")
        .flag("-Wall")
        .flag("-Wextra")
        .compile("kaiju_simd_base");

    if arch == "x86_64" {
        cc::Build::new()
            .file("c/simd_avx2.c")
            .flag("-O3")
            .flag("-std=c11")
            .flag("-mavx2")
            .flag("-mpopcnt")
            .flag("-Wall")
            .flag("-Wextra")
            .compile("kaiju_simd_avx2");

        cc::Build::new()
            .file("c/simd_avx512.c")
            .flag("-O3")
            .flag("-std=c11")
            .flag("-mavx512f")
            .flag("-mavx512bw")
            .flag("-mavx512vl")
            .flag("-mpopcnt")
            .flag("-Wall")
            .flag("-Wextra")
            .compile("kaiju_simd_avx512");
    }
}
