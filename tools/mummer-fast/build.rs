fn main() {
    println!("cargo:rerun-if-changed=csrc/simd_kernels.c");
    let mut build = cc::Build::new();
    build
        .file("csrc/simd_kernels.c")
        .opt_level(3)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-fno-math-errno")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra");
    build.compile("mummer_simd_kernels");
}
