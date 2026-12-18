use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_c_static_lib(out_dir: &Path, src: &str, lib_name: &str, extra_flags: &[&str]) {
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    let obj = out_dir.join(format!("{lib_name}.o"));
    let lib = out_dir.join(format!("lib{lib_name}.a"));

    let mut cmd = Command::new(&cc);
    cmd.args(["-O3", "-fPIC", "-fno-math-errno", "-Icsrc", "-c", src, "-o"])
        .arg(&obj);
    for f in extra_flags {
        cmd.arg(f);
    }
    let status = cmd.status().unwrap_or_else(|e| panic!("failed to run {cc}: {e}"));
    assert!(status.success(), "{cc} failed compiling {src}");

    let status = Command::new("ar")
        .args(["crs"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to run ar");
    assert!(status.success(), "ar failed creating {}", lib.display());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={lib_name}");
}

fn compile_cuda_so(
    out_dir: &Path,
    nvcc: &str,
    out_name: &str,
    gencodes: &[&str],
    extra_rpaths: &str,
) -> Option<PathBuf> {
    if Command::new(nvcc).arg("--version").output().is_err() {
        return None;
    }
    let so_path = out_dir.join(out_name);
    let cuda_root = Path::new(nvcc)
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
    let cuda_inc = cuda_root.join("include");
    let cuda_lib_targets = cuda_root.join("targets/x86_64-linux/lib");
    let cuda_lib_dir = if cuda_lib_targets.join("libcudart.so").exists() {
        cuda_lib_targets
    } else {
        cuda_root.join("lib64")
    };
    let rpath = format!("{}:{}", cuda_lib_dir.display(), extra_rpaths);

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
        cmd.args(["-gencode", gc]);
    }
    cmd.args([
        "csrc/grasp_cuda.cu",
        "-o",
        so_path.to_str().unwrap(),
        &format!("-L{}", cuda_lib_dir.display()),
        &format!("-Xlinker=-rpath,{rpath}"),
        "-lcudart",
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
    println!("cargo:rerun-if-changed=csrc/grasp_cpu_kernels.h");
    println!("cargo:rerun-if-changed=csrc/grasp_cpu_kernels.c");
    println!("cargo:rerun-if-changed=csrc/grasp_cpu_avx2.c");
    println!("cargo:rerun-if-changed=csrc/grasp_cpu_avx512f.c");
    println!("cargo:rerun-if-changed=csrc/grasp_cuda.h");
    println!("cargo:rerun-if-changed=csrc/grasp_cuda.cu");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // 1. Portable baseline C CPU kernels
    compile_c_static_lib(&out_dir, "csrc/grasp_cpu_kernels.c", "grasp_cpu_base", &[]);

    // 2. AVX2 + FMA kernels (runtime CPUID gated)
    compile_c_static_lib(
        &out_dir,
        "csrc/grasp_cpu_avx2.c",
        "grasp_cpu_avx2",
        &["-mavx2", "-mfma"],
    );

    // 3. AVX-512F + FMA kernels (runtime CPUID gated)
    compile_c_static_lib(
        &out_dir,
        "csrc/grasp_cpu_avx512f.c",
        "grasp_cpu_avx512f",
        &["-mavx512f", "-mfma"],
    );

    // Zero external runtime deps on main binary: only libdl + libm
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=m");

    // 4. Dual CUDA 13/12 companion shared libraries loaded via dlopen at runtime
    if Path::new("csrc/grasp_cuda.cu").exists() {
        let cu13_nvcc = "/usr/local/cuda-13.2/bin/nvcc";
        if Path::new(cu13_nvcc).exists() {
            let gencodes_cu13 = [
                "arch=compute_75,code=sm_75",
                "arch=compute_80,code=sm_80",
                "arch=compute_86,code=sm_86",
                "arch=compute_89,code=sm_89",
                "arch=compute_90,code=sm_90",
                "arch=compute_120,code=sm_120",
                "arch=compute_120,code=compute_120",
            ];
            if let Some(so) = compile_cuda_so(
                &out_dir,
                cu13_nvcc,
                "libgrasp_cuda_cu13.so",
                &gencodes_cu13,
                "/usr/local/cuda-13.2/targets/x86_64-linux/lib:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/lib64",
            ) {
                println!("cargo:rustc-env=GRASP_CUDA13_SO_PATH={}", so.display());
            }
        }

        let cu12_nvcc = "/usr/local/cuda-12.8/bin/nvcc";
        if Path::new(cu12_nvcc).exists() {
            let gencodes_cu12 = [
                "arch=compute_75,code=sm_75",
                "arch=compute_80,code=sm_80",
                "arch=compute_86,code=sm_86",
                "arch=compute_89,code=sm_89",
                "arch=compute_90,code=sm_90",
                "arch=compute_90,code=compute_90",
            ];
            if let Some(so) = compile_cuda_so(
                &out_dir,
                cu12_nvcc,
                "libgrasp_cuda_cu12.so",
                &gencodes_cu12,
                "/usr/local/cuda-12.8/targets/x86_64-linux/lib:/usr/local/cuda-12/targets/x86_64-linux/lib:/usr/local/cuda/lib64",
            ) {
                println!("cargo:rustc-env=GRASP_CUDA12_SO_PATH={}", so.display());
            }
        }
    }
}
