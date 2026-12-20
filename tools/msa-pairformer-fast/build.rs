use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/mpf_cpu_kernels.h");
    println!("cargo:rerun-if-changed=csrc/mpf_cpu_kernels.c");
    println!("cargo:rerun-if-changed=csrc/mpf_cpu_avx2.c");
    println!("cargo:rerun-if-changed=csrc/mpf_cuda.h");
    println!("cargo:rerun-if-changed=csrc/mpf_cuda.cu");

    // 1. Portable CPU kernels (runtime dlopen of OpenBLAS + CPUID AVX2+FMA dispatch + scalar fallback)
    cc::Build::new()
        .file("csrc/mpf_cpu_kernels.c")
        .include("csrc")
        .opt_level(3)
        .flag_if_supported("-fno-math-errno")
        .compile("mpf_cpu_kernels");

    // 1b. Isolated AVX2+FMA FP32 SGEMM kernels (runtime CPUID gated)
    cc::Build::new()
        .file("csrc/mpf_cpu_avx2.c")
        .include("csrc")
        .opt_level(3)
        .flag("-mavx2")
        .flag("-mfma")
        .flag_if_supported("-fno-math-errno")
        .compile("mpf_cpu_avx2");

    // Zero external runtime deps on main binary: only libdl + libm
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=m");

    // 2. Dual CUDA 13 and CUDA 12 shared helper libraries (optional during CPU-only build)
    if Path::new("csrc/mpf_cuda.cu").exists() && env::var("MPF_SKIP_CUDA_BUILD").is_err() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

        let compile_cuda_so = |nvcc_candidates: &[&str], out_name: &str, gencodes: &[&str], extra_rpaths: &str| -> Option<PathBuf> {
            let nvcc = nvcc_candidates.iter().copied().find(|p| Path::new(p).exists())?;
            let so_path = out_dir.join(out_name);
            let cuda_root = Path::new(nvcc)
                .parent()
                .and_then(|p| p.parent())
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
            let cuda_inc = cuda_root.join("include");
            let lib_targets = cuda_root.join("targets/x86_64-linux/lib");
            let cuda_lib_dir = if lib_targets.join("libcublas.so").exists() {
                lib_targets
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
                "csrc/mpf_cuda.cu",
                "-o",
                so_path.to_str().unwrap(),
                &format!("-L{}", cuda_lib_dir.display()),
                &format!("-Xlinker=-rpath,{rpath}"),
                "-lcublas",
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
                    println!("cargo:warning={nvcc} ({out_name}) exited with {s}");
                    None
                }
                Err(e) => {
                    println!("cargo:warning=failed to run {nvcc} ({out_name}): {e}");
                    None
                }
            }
        };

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
            &[
                "/usr/local/cuda-13.2/bin/nvcc",
                "/usr/local/cuda-13.1/bin/nvcc",
                "/usr/local/cuda-13/bin/nvcc",
            ],
            "libmpf_cuda_cu13.so",
            &cu13_gencodes,
            "/usr/local/cuda-13.2/targets/x86_64-linux/lib:/usr/local/cuda-13.1/targets/x86_64-linux/lib:/usr/local/cuda-13.0/targets/x86_64-linux/lib:/usr/local/cuda-13/targets/x86_64-linux/lib:/usr/local/cuda-13/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/lib64",
        ) {
            println!("cargo:rustc-env=MPF_CUDA_CU13_PATH={}", so.display());
        }

        let cu12_gencodes = [
            "arch=compute_75,code=sm_75",
            "arch=compute_80,code=sm_80",
            "arch=compute_86,code=sm_86",
            "arch=compute_89,code=sm_89",
            "arch=compute_90,code=sm_90",
            "arch=compute_90,code=compute_90",
        ];
        if let Some(so) = compile_cuda_so(
            &[
                "/usr/local/cuda-12.8/bin/nvcc",
                "/usr/local/cuda-12.6/bin/nvcc",
                "/usr/local/cuda-12/bin/nvcc",
            ],
            "libmpf_cuda_cu12.so",
            &cu12_gencodes,
            "/usr/local/cuda-12.8/targets/x86_64-linux/lib:/usr/local/cuda-12.6/targets/x86_64-linux/lib:/usr/local/cuda-12/targets/x86_64-linux/lib:/usr/local/cuda-12/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/lib64",
        ) {
            println!("cargo:rustc-env=MPF_CUDA_CU12_PATH={}", so.display());
        }
    }
}
