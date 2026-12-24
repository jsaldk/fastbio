use std::env;
use std::path::PathBuf;
use std::process::Command;

fn run(cmd: &mut Command) {
    let st = cmd.status().expect("failed to spawn compiler/archiver");
    assert!(st.success(), "command failed: {:?}", cmd);
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());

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
        ("csrc/abyss_simd_scalar.c", "abyss_simd_scalar.o", &[]),
        (
            "csrc/abyss_simd_avx2.c",
            "abyss_simd_avx2.o",
            &["-mavx2", "-mbmi2", "-mpopcnt"],
        ),
        (
            "csrc/abyss_simd_avx512.c",
            "abyss_simd_avx512.o",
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
        ("csrc/abyss_simd_dispatch.c", "abyss_simd_dispatch.o", &[]),
    ];

    let mut objs = Vec::with_capacity(units.len());
    for (src, obj, extra) in units {
        println!("cargo:rerun-if-changed={}", src);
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
    println!("cargo:rerun-if-changed=csrc/abyss_simd.h");

    let lib = out.join("libabyss_simd.a");
    let mut a = Command::new(&ar);
    a.arg("rcs").arg(&lib);
    for o in &objs {
        a.arg(o);
    }
    run(&mut a);

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=abyss_simd");
}
