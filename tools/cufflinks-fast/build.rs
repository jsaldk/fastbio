use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_unit(cc: &str, src: &str, obj: &PathBuf, manifest_dir: &str, extra_flags: &[&str]) {
    let mut cmd = Command::new(cc);
    cmd.arg("-std=c11")
        .arg("-O3")
        .arg("-fPIC")
        .arg("-fno-ident")
        .arg("-g0")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-fno-stack-protector")
        .arg(format!("-ffile-prefix-map={manifest_dir}=/build"))
        .arg("-Icsrc");
    for f in extra_flags {
        cmd.arg(f);
    }
    cmd.arg("-c").arg(src).arg("-o").arg(obj);
    let st = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {cc}: {e}"));
    assert!(st.success(), "{cc} failed on {src}");
}

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".into());
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    for f in [
        "build.rs",
        "csrc/cufflinks_simd.h",
        "csrc/cufflinks_simd_dispatch.c",
        "csrc/cufflinks_simd_scalar.c",
        "csrc/cufflinks_simd_avx2.c",
        "csrc/cufflinks_simd_avx512.c",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }

    let units: Vec<(&str, &str, Vec<&str>)> = if target_arch == "x86_64" {
        vec![
            (
                "csrc/cufflinks_simd_dispatch.c",
                "cufflinks_simd_dispatch.o",
                vec![],
            ),
            (
                "csrc/cufflinks_simd_scalar.c",
                "cufflinks_simd_scalar.o",
                vec![],
            ),
            (
                "csrc/cufflinks_simd_avx2.c",
                "cufflinks_simd_avx2.o",
                vec!["-mavx2", "-fno-tree-vectorize"],
            ),
            (
                "csrc/cufflinks_simd_avx512.c",
                "cufflinks_simd_avx512.o",
                vec!["-mavx512f", "-mavx512bw", "-mavx512vl", "-fno-tree-vectorize"],
            ),
        ]
    } else {
        vec![
            (
                "csrc/cufflinks_simd_dispatch.c",
                "cufflinks_simd_dispatch.o",
                vec![],
            ),
            (
                "csrc/cufflinks_simd_scalar.c",
                "cufflinks_simd_scalar.o",
                vec![],
            ),
        ]
    };

    let mut objs = Vec::with_capacity(units.len());
    for (src, name, flags) in &units {
        let obj = out_dir.join(name);
        compile_unit(&cc, src, &obj, &manifest_dir, flags);
        objs.push(obj);
    }

    let lib = out_dir.join("libcufflinks_fast_simd.a");
    let _ = std::fs::remove_file(&lib);
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&lib);
    for o in &objs {
        ar.arg(o);
    }
    let st = ar.status().expect("failed to run ar");
    assert!(st.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cufflinks_fast_simd");
    println!("cargo:rustc-link-lib=m");
}
