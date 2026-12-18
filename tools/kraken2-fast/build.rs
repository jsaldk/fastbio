// Compiles the C SIMD kernels. No global -march: each kernel carries its own
// target attribute and is selected at runtime via CPUID, so the binary runs
// on AVX2-only and pre-AVX2 hosts alike.
fn main() {
    println!("cargo:rerun-if-changed=csrc/k2f_simd.c");
    println!("cargo:rerun-if-changed=csrc/k2f_simd.h");
    cc::Build::new()
        .file("csrc/k2f_simd.c")
        .flag_if_supported("-O3")
        .flag_if_supported("-fno-strict-aliasing")
        .warnings(true)
        .compile("k2f_simd");
}
