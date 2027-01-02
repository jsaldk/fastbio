// Compiles the C SIMD kernels (csrc/*.c) into a static archive linked into the
// crate. Uses the system C compiler directly (no build-dependencies).
// Flags: baseline x86-64 + per-function target attributes for AVX2/AVX-512,
// -ffp-contract=off so no FMA contraction ever changes upstream rounding.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut srcs = vec!["csrc/ft_kernels.c"];
    if std::env::var_os("CARGO_FEATURE_LEAF_MASK").is_some() {
        srcs.push("csrc/ft_leaf_mask.c");
    }
    let mut objs = Vec::new();
    for s in srcs.iter() {
        println!("cargo:rerun-if-changed={}", s);
        let obj = out.join(PathBuf::from(s).file_stem().unwrap()).with_extension("o");
        let st = Command::new(&cc)
            .args(["-O3", "-fPIC", "-std=gnu11", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-c", s, "-o"])
            .arg(&obj)
            .status()
            .expect("failed to run the C compiler");
        assert!(st.success(), "C compilation failed for {}", s);
        objs.push(obj);
    }
    let lib = out.join("libft_kernels.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar").arg("crs").arg(&lib).args(&objs).status().expect("ar failed");
    assert!(st.success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=ft_kernels");
    println!("cargo:rerun-if-changed=build.rs");
}
