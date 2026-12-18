use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run_checked(cmd: &mut Command, label: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to launch {label}: {e}"));
    if !status.success() {
        panic!("{label} failed with status {status}");
    }
}

fn compile_cuda_so(
    nvcc: &str,
    out_dir: &Path,
    out_name: &str,
    gencodes: &[&str],
) -> Option<PathBuf> {
    if !Path::new(nvcc).exists() {
        println!("cargo:warning=nvcc not found at {nvcc}, skipping {out_name}");
        return None;
    }
    let so_path = out_dir.join(out_name);
    let cuda_root = Path::new(nvcc)
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
    let cuda_inc = cuda_root.join("include");

    let mut cmd = Command::new(nvcc);
    cmd.args([
        "-O3",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "-std=c++17",
        "-Icsrc",
        &format!("-I{}", cuda_inc.display()),
    ]);
    for gc in gencodes {
        cmd.arg("-gencode").arg(gc);
    }
    cmd.args([
        "-cudart",
        "static",
        "csrc/am3d_cuda.cu",
        "-o",
        so_path.to_str().unwrap(),
    ]);

    match cmd.status() {
        Ok(s) if s.success() => {
            if let Some(target_profile_dir) = out_dir.ancestors().nth(3) {
                let dst = target_profile_dir.join(out_name);
                let _ = std::fs::copy(&so_path, &dst);
            }
            Some(so_path)
        }
        Ok(s) => {
            println!("cargo:warning={nvcc} ({out_name}) failed with status {s}");
            None
        }
        Err(e) => {
            println!("cargo:warning={nvcc} ({out_name}) launch failed ({e})");
            None
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/am3d_kernels.h");
    println!("cargo:rerun-if-changed=csrc/am3d_cpu.c");
    println!("cargo:rerun-if-changed=csrc/am3d_cpu_avx2.c");
    println!("cargo:rerun-if-changed=csrc/am3d_cpu_avx512.c");
    println!("cargo:rerun-if-changed=csrc/am3d_cuda.cu");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());

    let obj_base = out_dir.join("am3d_cpu.o");
    let obj_avx2 = out_dir.join("am3d_cpu_avx2.o");
    let obj_avx512 = out_dir.join("am3d_cpu_avx512.o");
    let lib_cpu = out_dir.join("libam3d_cpu.a");

    run_checked(
        Command::new(&cc).args([
            "-O3",
            "-fPIC",
            "-fno-math-errno",
            "-Icsrc",
            "-c",
            "csrc/am3d_cpu.c",
            "-o",
            obj_base.to_str().unwrap(),
        ]),
        "gcc am3d_cpu.c",
    );

    run_checked(
        Command::new(&cc).args([
            "-O3",
            "-fPIC",
            "-mavx2",
            "-mfma",
            "-Icsrc",
            "-c",
            "csrc/am3d_cpu_avx2.c",
            "-o",
            obj_avx2.to_str().unwrap(),
        ]),
        "gcc am3d_cpu_avx2.c",
    );

    run_checked(
        Command::new(&cc).args([
            "-O3",
            "-fPIC",
            "-mavx512f",
            "-mfma",
            "-Icsrc",
            "-c",
            "csrc/am3d_cpu_avx512.c",
            "-o",
            obj_avx512.to_str().unwrap(),
        ]),
        "gcc am3d_cpu_avx512.c",
    );

    run_checked(
        Command::new("ar").args([
            "rcs",
            lib_cpu.to_str().unwrap(),
            obj_base.to_str().unwrap(),
            obj_avx2.to_str().unwrap(),
            obj_avx512.to_str().unwrap(),
        ]),
        "ar libam3d_cpu.a",
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=am3d_cpu");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=m");
    println!("cargo:rustc-link-lib=dylib=pthread");

    // Dual CUDA 13/12 helper shared libraries (loaded at runtime via dlopen; ZERO libcufft)
    let cu13_nvcc = "/usr/local/cuda-13.2/bin/nvcc";
    let cu13_gencodes = [
        "arch=compute_75,code=sm_75",
        "arch=compute_80,code=sm_80",
        "arch=compute_86,code=sm_86",
        "arch=compute_89,code=sm_89",
        "arch=compute_90,code=sm_90",
        "arch=compute_120,code=sm_120",
        "arch=compute_120,code=compute_120",
    ];
    if let Some(so) = compile_cuda_so(
        cu13_nvcc,
        &out_dir,
        "liballmetal3d_cuda_cu13.so",
        &cu13_gencodes,
    ) {
        println!("cargo:rustc-env=AM3D_CUDA_CU13_SO={}", so.display());
    }

    let cu12_nvcc = "/usr/local/cuda-12.8/bin/nvcc";
    let cu12_gencodes = [
        "arch=compute_75,code=sm_75",
        "arch=compute_80,code=sm_80",
        "arch=compute_86,code=sm_86",
        "arch=compute_89,code=sm_89",
        "arch=compute_90,code=sm_90",
        "arch=compute_90,code=compute_90",
    ];
    if let Some(so) = compile_cuda_so(
        cu12_nvcc,
        &out_dir,
        "liballmetal3d_cuda_cu12.so",
        &cu12_gencodes,
    ) {
        println!("cargo:rustc-env=AM3D_CUDA_CU12_SO={}", so.display());
    }
}
