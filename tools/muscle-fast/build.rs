fn main() {
    println!("cargo:rerun-if-changed=csrc/muscle_core.h");
    println!("cargo:rerun-if-changed=csrc/muscle_kernels.h");
    println!("cargo:rerun-if-changed=csrc/muscle_dp_impl.h");
    println!("cargo:rerun-if-changed=csrc/muscle_simd_impl.h");
    println!("cargo:rerun-if-changed=csrc/muscle_cpu_base.c");
    println!("cargo:rerun-if-changed=csrc/muscle_cpu_avx2.c");
    println!("cargo:rerun-if-changed=csrc/muscle_cpu_avx512.c");

    // 1. Portable baseline x86-64 C CPU dispatch + scalar kernels
    cc::Build::new()
        .file("csrc/muscle_cpu_base.c")
        .include("csrc")
        .opt_level(3)
        .flag("-ffp-contract=off")
        .flag_if_supported("-fno-math-errno")
        .compile("muscle_cpu_base");

    // 2. Isolated AVX2 + FMA unit (runtime CPUID gated)
    cc::Build::new()
        .file("csrc/muscle_cpu_avx2.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mavx2")
        .flag("-mfma")
        .flag("-ffp-contract=off")
        .flag_if_supported("-fno-math-errno")
        .compile("muscle_cpu_avx2");

    // 3. Isolated AVX-512F + BW + DQ + VL unit (runtime CPUID gated)
    cc::Build::new()
        .file("csrc/muscle_cpu_avx512.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mavx512f")
        .flag("-mavx512bw")
        .flag("-mavx512dq")
        .flag("-mavx512vl")
        .flag("-mfma")
        .flag("-ffp-contract=off")
        .flag_if_supported("-fno-math-errno")
        .compile("muscle_cpu_avx512");

    // Only libc, libm, libgcc_s
    println!("cargo:rustc-link-lib=dylib=m");
}
