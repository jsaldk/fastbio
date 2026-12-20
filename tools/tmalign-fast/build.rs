// Compiles the C engine with the system C compiler (no crates). Floating
// point must stay strict IEEE: no FMA contraction, no fast-math.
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
        "-O3", "-std=gnu11", "-fPIC", "-ffp-contract=off", "-fno-fast-math",
        "-fno-math-errno", "-DNDEBUG", "-Wall", "-Wno-unused-function",
        "-fno-ident", "-ffile-prefix-map=.=.",
    ];
    // (source, object, extra flags): one portable baseline object plus
    // ISA-specific kernels selected at run time by CPUID.
    let units: [(&str, &str, &[&str]); 3] = [
        ("csrc/tmf_core.c", "tmf_core.o", &[]),
        ("csrc/tmf_simd.c", "tmf_simd_avx2.o", &["-mavx2", "-DTMF_ISA=2"]),
        ("csrc/tmf_simd.c", "tmf_simd_avx512.o", &["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx2", "-DTMF_ISA=3"]),
    ];
    let mut objs = Vec::new();
    for (src, obj, extra) in units.iter() {
        let o = out.join(obj);
        let mut c = Command::new(&cc);
        c.args(common).args(extra.iter()).arg("-Icsrc").arg("-c").arg(src).arg("-o").arg(&o);
        run(&mut c);
        objs.push(o);
    }
    let lib = out.join("libtmfcore.a");
    let _ = std::fs::remove_file(&lib);
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib).args(&objs);
    run(&mut ar);
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=tmfcore");
    println!("cargo:rustc-link-lib=m");
    for f in ["csrc/tmf_core.c", "csrc/tmf_simd.c", "csrc/tmf.h", "csrc/tmf_u3b.h", "csrc/tmf_crmath.h", "csrc/tmf_tables.h", "csrc/tmf_simd.h"] {
        println!("cargo:rerun-if-changed={}", f);
    }
}
