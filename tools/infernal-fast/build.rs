use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());

    let common_sources = [
        ("csrc/simd_dispatch.c", vec![]),
        ("csrc/ssv_scalar.c", vec![]),
        ("csrc/hmm_scalar.c", vec![]),
        ("csrc/cm_scalar.c", vec![]),
    ];

    let x86_sources: Vec<(&str, Vec<&str>)> = if target_arch == "x86_64" {
        vec![
            ("csrc/ssv_avx2.c", vec!["-mavx2", "-mfma"]),
            ("csrc/hmm_avx2.c", vec!["-mavx2", "-mfma"]),
            ("csrc/cm_avx2.c", vec!["-mavx2", "-mfma"]),
            (
                "csrc/ssv_avx512.c",
                vec!["-mavx512f", "-mavx512bw", "-mavx512vl", "-mfma"],
            ),
            (
                "csrc/hmm_avx512.c",
                vec!["-mavx512f", "-mavx512bw", "-mavx512vl", "-mfma"],
            ),
            (
                "csrc/cm_avx512.c",
                vec!["-mavx512f", "-mavx512bw", "-mavx512vl", "-mfma"],
            ),
        ]
    } else {
        vec![]
    };

    println!("cargo:rerun-if-changed=csrc/simd_kernels.h");
    println!("cargo:rerun-if-changed=csrc/cm_dp_body.inc");
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let prefix_map_flag = format!("-ffile-prefix-map={}=", manifest_dir);
    let mut objects = Vec::new();

    for (src, extra_flags) in common_sources.iter().chain(x86_sources.iter()) {
        println!("cargo:rerun-if-changed={}", src);
        let stem = PathBuf::from(src)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let obj = out_dir.join(format!("{}.o", stem));
        let mut cmd = Command::new(&cc);
        cmd.arg("-O3")
            .arg("-std=c11")
            .arg("-fPIC")
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-Wno-unused-parameter")
            .arg(&prefix_map_flag)
            .arg("-Icsrc");
        if target_arch == "x86_64" {
            cmd.arg("-DINFERNAL_FAST_X86_64=1");
        }
        for flag in extra_flags {
            cmd.arg(flag);
        }
        cmd.arg("-c").arg(src).arg("-o").arg(&obj);
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke C compiler {} on {}: {}", cc, src, e));
        if !status.success() {
            panic!("C compilation failed for {}", src);
        }
        objects.push(obj);
    }

    let lib_path = out_dir.join("libinfernal_simd.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for obj in &objects {
        ar.arg(obj);
    }
    let status = ar.status().expect("failed to invoke ar");
    if !status.success() {
        panic!("ar failed to create libinfernal_simd.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=infernal_simd");
    println!("cargo:rustc-link-lib=m");
}
