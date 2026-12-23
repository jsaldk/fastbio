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
        "-Wno-unused-function",
        "-Wno-psabi",
        "-fno-ident",
        "-ffile-prefix-map=.=.",
        "-fno-stack-protector",
    ];
    let units: [(&str, &str, &[&str]); 5] = [
        (
            "csrc/fs_3di.c",
            "fs_3di_fma.o",
            &["-mavx2", "-mfma", "-ffp-contract=fast", "-DFS_3DI_FMA"],
        ),
        ("csrc/fs_3di.c", "fs_3di_nofma.o", &["-ffp-contract=fast"]),
        ("csrc/fm_dp_scalar.c", "fm_dp_scalar.o", &[]),
        (
            "csrc/fm_dp_avx2.c",
            "fm_dp_avx2.o",
            &["-mavx2", "-mfma", "-mbmi2", "-mpopcnt"],
        ),
        (
            "csrc/fm_dp_avx512.c",
            "fm_dp_avx512.o",
            &[
                "-mavx512f",
                "-mavx512bw",
                "-mavx512vl",
                "-mavx512dq",
                "-mavx2",
                "-mfma",
                "-mbmi2",
                "-mpopcnt",
            ],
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
    let lib = out.join("libfmfastcore.a");
    let _ = std::fs::remove_file(&lib);
    run(Command::new("ar").arg("crs").arg(&lib).args(&objs));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fmfastcore");
    println!("cargo:rustc-link-lib=m");
    for f in [
        "build.rs",
        "csrc/fs_weights.h",
        "csrc/fs_3di.c",
        "csrc/fm_dp.h",
        "csrc/fm_dp_scalar.c",
        "csrc/fm_dp_avx2.c",
        "csrc/fm_dp_avx512.c",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
}
