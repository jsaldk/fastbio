// Compiles the C SIMD kernels (csrc/*.c) with the system C compiler; no build crates.
// Kernels select instruction sets with per-function target attributes, so the object is
// portable (no -march flags) and dispatch happens at run time.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let srcs = ["band.c", "dense.c", "lf_bitmap.c"];
    let mut objs = Vec::new();
    for s in srcs {
        println!("cargo:rerun-if-changed=csrc/{}", s);
        let obj = out.join(s.replace(".c", ".o"));
        let st = Command::new(&cc)
            .current_dir("csrc")
            .args(["-O3", "-fPIC", "-std=c11", "-Wall", "-fno-plt", "-ffile-prefix-map=..=.", "-c", s, "-o"])
            .arg(&obj)
            .status()
            .expect("C compiler not found (set CC)");
        assert!(st.success(), "compiling csrc/{} failed", s);
        objs.push(obj);
    }
    let lib = out.join("libcdhitfast_c.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar").arg("crs").arg(&lib).args(&objs).status().expect("ar not found");
    assert!(st.success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=cdhitfast_c");
    println!("cargo:rerun-if-changed=build.rs");
}
