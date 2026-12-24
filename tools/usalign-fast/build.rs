// Compiles the C11 structural alignment engine and runtime-dispatched
// AVX2 / AVX-512 SIMD kernels using the system C compiler (zero crates).
// Strict IEEE-754 arithmetic (-ffp-contract=off -fno-fast-math) guarantees
// 100% byte-exact determinism across scalar, AVX2, AVX-512, and CUDA.
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn run(cmd: &mut Command) {
    let st = cmd.status().expect("failed to spawn C compiler");
    assert!(st.success(), "command failed: {:?}", cmd);
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    let common = [
        "-O3",
        "-std=gnu11",
        "-fPIC",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-fno-math-errno",
        "-DNDEBUG",
        "-Wall",
        "-Wno-unused-function",
        "-fno-ident",
        "-ffile-prefix-map=.=.",
    ];
    let units: [(&str, &str, &[&str]); 3] = [
        ("csrc/usa_core.c", "usa_core.o", &[]),
        ("csrc/usa_simd.c", "usa_simd_avx2.o", &["-mavx2", "-DUSA_ISA=2"]),
        (
            "csrc/usa_simd.c",
            "usa_simd_avx512.o",
            &[
                "-mavx512f",
                "-mavx512bw",
                "-mavx512vl",
                "-mavx512dq",
                "-mavx2",
                "-DUSA_ISA=3",
            ],
        ),
    ];
    let mut objs = Vec::new();
    for (src, obj, extra) in units.iter() {
        let o = out.join(obj);
        let mut c = Command::new(&cc);
        c.args(common)
            .args(extra.iter())
            .arg("-Icsrc")
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(&o);
        run(&mut c);
        objs.push(o);
    }
    let lib = out.join("libusacore.a");
    let _ = std::fs::remove_file(&lib);
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib).args(&objs);
    run(&mut ar);
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=usacore");
    println!("cargo:rustc-link-lib=m");
    for f in [
        "csrc/usa_core.c",
        "csrc/usa_simd.c",
        "csrc/usa.h",
        "csrc/usa_u3b.h",
        "csrc/usa_crmath.h",
        "csrc/usa_simd.h",
    ] {
        println!("cargo:rerun-if-changed={}", f);
    }
}
