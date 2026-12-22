use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let mut objs = Vec::new();
    let base_flags = [
        "-O3",
        "-fPIC",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-fno-plt",
        "-ffile-prefix-map=..=.",
    ];

    let mut sources: Vec<(&str, Vec<&str>)> = vec![
        ("fastani_simd_scalar.c", vec![]),
        ("fastani_simd_dispatch.c", vec![]),
    ];

    if target_arch == "x86_64" {
        sources.push(("fastani_simd_avx2.c", vec!["-mavx2"]));
        sources.push((
            "fastani_simd_avx512.c",
            vec!["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"],
        ));
    }

    println!("cargo:rerun-if-changed=csrc/fastani_simd.h");
    for (src, extra) in sources {
        println!("cargo:rerun-if-changed=csrc/{}", src);
        let obj = out.join(src.replace(".c", ".o"));
        let mut cmd = Command::new(&cc);
        cmd.current_dir("csrc")
            .args(base_flags)
            .args(&extra)
            .args(["-c", src, "-o"])
            .arg(&obj);
        let st = cmd.status().expect("C compiler not found (set CC)");
        assert!(st.success(), "compiling csrc/{} failed", src);
        objs.push(obj);
    }

    let lib = out.join("libfastani_simd.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .args(&objs)
        .status()
        .expect("ar not found");
    assert!(st.success(), "archiving libfastani_simd.a failed");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fastani_simd");
    println!("cargo:rerun-if-changed=build.rs");
}
