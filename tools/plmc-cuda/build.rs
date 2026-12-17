use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/plmc_cpu_kernels.h");
    println!("cargo:rerun-if-changed=csrc/plmc_cpu_kernels.c");
    println!("cargo:rerun-if-changed=csrc/plmc_cpu_avx2.c");
    println!("cargo:rerun-if-changed=csrc/plmc_cpu_avx512.c");
    println!("cargo:rerun-if-changed=csrc/plmc_cuda.h");
    println!("cargo:rerun-if-changed=csrc/plmc_cuda.cu");
    println!("cargo:rerun-if-env-changed=PLMC_SKIP_CUDA_BUILD");
    println!("cargo:rerun-if-env-changed=NVCC");

    // 1. Generic portable x86_64 C CPU kernels + runtime CPUID dispatch
    cc::Build::new()
        .file("csrc/plmc_cpu_kernels.c")
        .include("csrc")
        .opt_level(3)
        .flag_if_supported("-fno-math-errno")
        .compile("plmc_cpu_base");

    // 2. Isolated AVX2+FMA C translation unit (runtime CPUID gated)
    cc::Build::new()
        .file("csrc/plmc_cpu_avx2.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mavx2")
        .flag("-mfma")
        .flag_if_supported("-fno-math-errno")
        .compile("plmc_cpu_avx2");

    // 3. Isolated AVX-512F+BW+FMA C translation unit (runtime CPUID gated)
    cc::Build::new()
        .file("csrc/plmc_cpu_avx512.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mavx512f")
        .flag("-mavx512bw")
        .flag("-mfma")
        .flag_if_supported("-fno-math-errno")
        .compile("plmc_cpu_avx512");

    // Zero hard link dependency on CUDA or OpenBLAS: only libm (+ libc/libgcc_s)
    println!("cargo:rustc-link-lib=dylib=m");

    // 4. Optional dual CUDA shared libraries (libplmc_cuda.so + libplmc_cuda_cu12.so), loaded via dlopen
    if env::var("PLMC_SKIP_CUDA_BUILD").ok().as_deref() == Some("1") {
        return;
    }

    if Path::new("csrc/plmc_cuda.cu").exists() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
        let compile_cuda_so = |nvcc: &str, out_name: &str, extra_rpaths: &str| -> Option<PathBuf> {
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
            let output = Command::new(nvcc)
                .args([
                    "-O3",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    "-std=c++17",
                    "-Icsrc",
                    &format!("-I{}", cuda_inc.display()),
                    "-gencode", "arch=compute_75,code=sm_75",
                    "-gencode", "arch=compute_80,code=sm_80",
                    "-gencode", "arch=compute_86,code=sm_86",
                    "-gencode", "arch=compute_89,code=sm_89",
                    "-gencode", "arch=compute_90,code=sm_90",
                    "-gencode", "arch=compute_120,code=sm_120",
                    "-gencode", "arch=compute_120,code=compute_120",
                    "csrc/plmc_cuda.cu",
                    "-o",
                    so_path.to_str().unwrap(),
                    &format!("-L{}", cuda_lib_dir.display()),
                    &format!("-Xlinker=-rpath,{rpath}"),
                    "-lcublas",
                    "-lcudart",
                ])
                .output();
            match output {
                Ok(out) if out.status.success() => {
                    if let Some(target_profile_dir) = out_dir.ancestors().nth(3) {
                        let dst = target_profile_dir.join(out_name);
                        let _ = std::fs::copy(&so_path, &dst);
                    }
                    Some(so_path)
                }
                Ok(out) => {
                    println!("cargo:warning={nvcc} ({out_name}) failed with status {}", out.status);
                    for line in String::from_utf8_lossy(&out.stderr).lines().take(30) {
                        println!("cargo:warning=nvcc: {line}");
                    }
                    None
                }
                Err(e) => {
                    println!("cargo:warning={nvcc} ({out_name}) launch failed ({e})");
                    None
                }
            }
        };

        let primary_nvcc = env::var("NVCC").unwrap_or_else(|_| {
            if Path::new("/usr/local/cuda/bin/nvcc").exists() {
                "/usr/local/cuda/bin/nvcc".to_string()
            } else {
                "nvcc".to_string()
            }
        });
        if let Some(so) = compile_cuda_so(
            &primary_nvcc,
            "libplmc_cuda.so",
            "$ORIGIN:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/cuda-13/targets/x86_64-linux/lib:/usr/local/cuda-13/lib64:/usr/local/cuda-13.2/targets/x86_64-linux/lib:/usr/local/cuda-13.2/lib64:/usr/local/cuda-13.1/targets/x86_64-linux/lib:/usr/local/cuda-13.1/lib64:/usr/local/cuda-13.0/targets/x86_64-linux/lib:/usr/local/cuda-13.0/lib64",
        ) {
            println!("cargo:rustc-env=PLMC_CUDA_SO_PATH={}", so.display());
        }

        // Build CUDA 12 companion library when cuda-12.8 is installed (for CUDA 12 nodes)
        let cu12_nvcc = "/usr/local/cuda-12.8/bin/nvcc";
        if Path::new(cu12_nvcc).exists() && primary_nvcc != cu12_nvcc {
            let _ = compile_cuda_so(
                cu12_nvcc,
                "libplmc_cuda_cu12.so",
                "$ORIGIN:/usr/local/cuda-12/targets/x86_64-linux/lib:/usr/local/cuda-12/lib64:/usr/local/cuda-12.9/lib64:/usr/local/cuda-12.8/targets/x86_64-linux/lib:/usr/local/cuda-12.8/lib64:/usr/local/cuda-12.6/lib64:/usr/local/cuda-12.4/lib64:/usr/local/cuda-12.2/lib64:/usr/local/cuda-12.1/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/lib64",
            );
        }
    }
}
