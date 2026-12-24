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
        "-ffp-contract=off",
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
    let units: [(&str, &str, &[&str]); 3] = [
        ("csrc/mb2_simd_scalar.c", "mb2_simd_scalar.o", &[]),
        (
            "csrc/mb2_simd_avx2.c",
            "mb2_simd_avx2.o",
            &["-mavx2", "-mfma"],
        ),
        (
            "csrc/mb2_simd_avx512.c",
            "mb2_simd_avx512.o",
            &["-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl", "-mavx2", "-mfma"],
        ),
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

    let lib = out.join("libmb2simd.a");
    let _ = std::fs::remove_file(&lib);
    run(Command::new("ar").arg("crs").arg(&lib).args(&objs));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=mb2simd");
    println!("cargo:rustc-link-lib=m");

    for f in [
        "build.rs",
        "csrc/mb2_simd.h",
        "csrc/mb2_math.h",
        "csrc/mb2_simd_common.h",
        "csrc/mb2_simd_scalar.c",
        "csrc/mb2_simd_avx2.c",
        "csrc/mb2_simd_avx512.c",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
}
