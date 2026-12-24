use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_c(cc: &str, src: &str, out_obj: &PathBuf, extra_flags: &[&str]) {
    let mut cmd = Command::new(cc);
    cmd.arg("-c")
        .arg("-O3")
        .arg("-std=c11")
        .arg("-fPIC")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Wno-unused-parameter")
        .arg("-Icsrc");
    for f in extra_flags {
        cmd.arg(f);
    }
    cmd.arg(src).arg("-o").arg(out_obj);
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {cc} on {src}: {e}"));
    assert!(status.success(), "{cc} failed compiling {src}");
}

fn main() {
    for f in [
        "csrc/gmap_simd.h",
        "csrc/gmap_simd_dispatch.c",
        "csrc/gmap_simd_base.c",
        "csrc/gmap_simd_avx2.c",
        "csrc/gmap_simd_avx512.c",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());

    let mut objs = Vec::new();
    let base_flags: &[&str] = if arch == "x86_64" {
        &["-march=x86-64-v2"]
    } else {
        &[]
    };

    let obj_base = out_dir.join("gmap_simd_base.o");
    compile_c(&cc, "csrc/gmap_simd_base.c", &obj_base, base_flags);
    objs.push(obj_base);

    let obj_disp = out_dir.join("gmap_simd_dispatch.o");
    compile_c(&cc, "csrc/gmap_simd_dispatch.c", &obj_disp, base_flags);
    objs.push(obj_disp);

    if arch == "x86_64" {
        let obj_avx2 = out_dir.join("gmap_simd_avx2.o");
        compile_c(
            &cc,
            "csrc/gmap_simd_avx2.c",
            &obj_avx2,
            &["-mavx2", "-mbmi2", "-mpopcnt"],
        );
        objs.push(obj_avx2);

        let obj_avx512 = out_dir.join("gmap_simd_avx512.o");
        compile_c(
            &cc,
            "csrc/gmap_simd_avx512.c",
            &obj_avx512,
            &["-mavx512f", "-mavx512bw", "-mavx512vl", "-mbmi2", "-mpopcnt"],
        );
        objs.push(obj_avx512);
    }

    let lib_path = out_dir.join("libgmap_simd.a");
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("crs").arg(&lib_path);
    for o in &objs {
        ar_cmd.arg(o);
    }
    let status = ar_cmd.status().expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating libgmap_simd.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=gmap_simd");
}
