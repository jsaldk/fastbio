use std::env;
use std::path::PathBuf;
use std::process::Command;

fn run(cmd: &mut Command) {
    let st = cmd.status().expect("failed to spawn C compiler/archiver");
    assert!(st.success(), "command failed: {:?}", cmd);
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    let common = [
        "-O3",
        "-std=gnu11",
        "-fPIC",
        "-fno-fast-math",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-DNDEBUG",
        "-Wall",
        "-Wextra",
        "-Wno-unused-function",
        "-Wno-unused-parameter",
        "-Wno-psabi",
        "-fno-ident",
        "-ffile-prefix-map=.=.",
        "-fno-stack-protector",
    ];
    let units: [(&str, &str, &[&str]); 4] = [
        ("csrc/mm2_simd_scalar.c", "mm2_simd_scalar.o", &[]),
        (
            "csrc/mm2_simd_avx2.c",
            "mm2_simd_avx2.o",
            &["-mavx2", "-mbmi2", "-mpopcnt"],
        ),
        (
            "csrc/mm2_simd_avx512.c",
            "mm2_simd_avx512.o",
            &[
                "-mavx512f",
                "-mavx512bw",
                "-mavx512vl",
                "-mavx512dq",
                "-mavx2",
                "-mbmi2",
                "-mpopcnt",
            ],
        ),
        ("csrc/mm2_simd_dispatch.c", "mm2_simd_dispatch.o", &[]),
    ];
    let mut objs = Vec::new();
    for (src, obj, extra) in units {
        let o = out.join(obj);
        let mut c = Command::new(&cc);
        c.args(common)
            .args(extra)
            .arg("-Icsrc")
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(&o);
        run(&mut c);
        objs.push(o);
    }
    let lib = out.join("libmm2fastcore.a");
    let _ = std::fs::remove_file(&lib);
    run(Command::new("ar").arg("crs").arg(&lib).args(&objs));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=mm2fastcore");
    println!("cargo:rustc-link-lib=m");
    for f in [
        "build.rs",
        "csrc/mm2_simd.h",
        "csrc/mm2_simd_scalar.c",
        "csrc/mm2_simd_avx2.c",
        "csrc/mm2_simd_avx512.c",
        "csrc/mm2_simd_dispatch.c",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
}
