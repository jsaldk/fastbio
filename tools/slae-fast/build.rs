use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/slae_cpu_kernels.h");
    println!("cargo:rerun-if-changed=csrc/slae_cpu_kernels.c");
    println!("cargo:rerun-if-changed=csrc/slae_cpu_avx2.c");
    println!("cargo:rerun-if-changed=csrc/slae_cpu_avx512f.c");
    println!("cargo:rerun-if-changed=csrc/slae_cpu_amx.c");
    println!("cargo:rerun-if-changed=csrc/slae_cpu_avx512.c");
    println!("cargo:rerun-if-changed=csrc/slae_cuda.h");
    println!("cargo:rerun-if-changed=csrc/slae_cuda.cu");

    // 1. Generic C CPU kernels (portable baseline x86_64; dlopens OpenBLAS at runtime)
    cc::Build::new()
        .file("csrc/slae_cpu_kernels.c")
        .include("csrc")
        .opt_level(3)
        .flag_if_supported("-fno-math-errno")
        .compile("slae_cpu_base");

    // 2. Isolated AVX2+FMA FP32 kernels (runtime CPUID gated; runs on older Xeon/EPYC/SGE)
    cc::Build::new()
        .file("csrc/slae_cpu_avx2.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mavx2")
        .flag("-mfma")
        .compile("slae_cpu_avx2");

    // 3. Isolated AVX-512F+FMA FP32 kernels (runtime CPUID gated; no BF16/AMX required)
    cc::Build::new()
        .file("csrc/slae_cpu_avx512f.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mavx512f")
        .flag("-mfma")
        .compile("slae_cpu_avx512f");

    // 4. Isolated AMX-BF16 translation unit (runtime CPUID gated)
    cc::Build::new()
        .file("csrc/slae_cpu_amx.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mamx-tile")
        .flag("-mamx-bf16")
        .flag("-mavx512bf16")
        .flag("-mavx512f")
        .flag("-mavx512vl")
        .flag("-mavx512bw")
        .flag("-mfma")
        .compile("slae_cpu_amx");

    // 5. Isolated AVX-512 BF16 translation unit (runtime CPUID gated)
    cc::Build::new()
        .file("csrc/slae_cpu_avx512.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mavx512bf16")
        .flag("-mavx512f")
        .flag("-mavx512vl")
        .flag("-mavx512bw")
        .flag("-mfma")
        .compile("slae_cpu_avx512");

    // Zero hard link dependency on libopenblas or CUDA: only libm + libdl
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=m");

    // 6. Optional CUDA shared libraries (libslae_cuda.so + libslae_cuda_cu12.so), loaded via dlopen
    if Path::new("csrc/slae_cuda.cu").exists() {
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
            let cuda_lib_dir = if cuda_lib_targets.join("libcublasLt.so").exists() {
                cuda_lib_targets
            } else {
                cuda_root.join("lib64")
            };
            let rpath = format!("{}:{}", cuda_lib_dir.display(), extra_rpaths);
            let status = Command::new(nvcc)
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
                    "csrc/slae_cuda.cu",
                    "-o",
                    so_path.to_str().unwrap(),
                    &format!("-L{}", cuda_lib_dir.display()),
                    &format!("-Xlinker=-rpath,{rpath}"),
                    "-lcublasLt",
                    "-lcudart",
                ])
                .status();
            match status {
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
            "libslae_cuda.so",
            "/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/lib64",
        ) {
            println!("cargo:rustc-env=SLAE_CUDA_SO_PATH={}", so.display());
        }

        // Also build CUDA 12 companion library when cuda-12.8 is installed (for CUDA 12 nodes)
        let cu12_nvcc = "/usr/local/cuda-12.8/bin/nvcc";
        if Path::new(cu12_nvcc).exists() && primary_nvcc != cu12_nvcc {
            let _ = compile_cuda_so(
                cu12_nvcc,
                "libslae_cuda_cu12.so",
                "/usr/local/cuda-12/targets/x86_64-linux/lib:/usr/local/cuda-12/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/lib64",
            );
        }
    }
}
