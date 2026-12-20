// Compiles the C engine three times (scalar, AVX2+FMA, AVX-512) plus a CPUID dispatcher.
// The engine is compiled with -ffp-contract=off: every multiply-add the reference build fuses is written as an
// explicit fma, so results do not depend on the compiler's contraction choices (and match on CPUs without FMA).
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
        "-O3", "-std=gnu11", "-fPIC", "-ffp-contract=off", "-fno-fast-math", "-fno-math-errno",
        "-fno-trapping-math", "-DNDEBUG", "-Wall", "-Wno-unused-function", "-Wno-psabi", "-fno-ident",
        "-ffile-prefix-map=.=.", "-fno-stack-protector",
    ];
    let avx512: &[&str] = &["-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq", "-mavx2", "-mfma", "-mprefer-vector-width=256", "-DLOL_ISA=3"];
    let units: [(&str, &str, &[&str]); 7] = [
        ("csrc/lol_3di.c", "lol_3di_fma.o", &["-mavx2", "-mfma", "-ffp-contract=fast", "-DLOL_3DI_FMA"]),
        ("csrc/lol_3di.c", "lol_3di_nofma.o", &["-ffp-contract=fast"]),
        ("csrc/lol_core.c", "lol_scalar.o", &["-DLOL_ISA=0"]),
        ("csrc/lol_core.c", "lol_avx2.o", &["-mavx2", "-mfma", "-DLOL_ISA=2"]),
        ("csrc/lol_core.c", "lol_avx512.o", avx512),
        ("csrc/lol_dispatch.c", "lol_dispatch.o", &[]),
        ("csrc/lol_finish.c", "lol_finish.o", &[]),
    ];
    // developer hook for instrumented builds (e.g. -DLOL_TRACE); empty in releases
    let extra_env = env::var("LOLALIGN_EXTRA_CFLAGS").unwrap_or_default();
    println!("cargo:rerun-if-env-changed=LOLALIGN_EXTRA_CFLAGS");
    let mut objs = Vec::new();
    for (src, obj, extra) in units.iter() {
        let o = out.join(obj);
        let mut c = Command::new(&cc);
        c.args(common).args(extra.iter()).args(extra_env.split_whitespace()).arg("-Icsrc").arg("-c").arg(src).arg("-o").arg(&o);
        run(&mut c);
        objs.push(o);
    }
    let lib = out.join("liblolcore.a");
    let _ = std::fs::remove_file(&lib);
    run(Command::new("ar").arg("crs").arg(&lib).args(&objs));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=lolcore");
    println!("cargo:rustc-link-lib=m");
    for f in ["csrc/lol_core.c", "csrc/lol_3di.c", "csrc/lol_dispatch.c", "csrc/lol_finish.c", "csrc/lol_core.h", "csrc/lol_fwbw.h", "csrc/lol_vec.h", "csrc/lol_weights.h", "csrc/lol_blosum.inc", "csrc/lol_m3di.inc", "csrc/lol_libm.h", "csrc/lol_vecfn.inc"] {
        println!("cargo:rerun-if-changed={}", f);
    }
}
