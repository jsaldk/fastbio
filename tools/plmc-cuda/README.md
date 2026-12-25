# plmc-cuda

> **Original Tool:** [PLMC](https://github.com/debbiemarkslab/plmc) by **Thomas A. Hopf, John B. Ingraham, Frank J. Poelwijk, Charlotta P. Schärfe, Michael Springer, Chris Sander, and Debora S. Marks (Marks Lab)** (building on Naoaki Okazaki's `liblbfgs` and Nishimura & Matsumoto's Mersenne Twister)  
> **Paper:** [*Mutation effects predicted from sequence co-variation* (*Nature Biotechnology* 2017)](https://www.nature.com/articles/nbt.3769) · **Upstream License:** MIT  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their paper!

A pure Rust, C, and CUDA rewrite of **PLMC** (Potts-model L-BFGS direct-coupling analysis / coevolution inference). Drop-in compatible with upstream `plmc` flags, `.ec` coupling tables, and binary `.params` files — no weights required.

## Speed and Memory: Before vs After

Benchmarked on `E. coli` `DHFR` (`L = 159, N = 3,616, m = 100`) against upstream OpenMP PLMC (`177.7 s` 1-thread / `37.1 s` 16-thread).

| Mode | Hardware / Precision | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA H200 `fp32` split | **491.4x** vs 1t · **102.5x** vs 16t | `177.7 s` (1t) / `37.1 s` (16t) -> `0.362 s` | `0 -> 0.5–2.0 GiB` VRAM | `2.76 MSA/s` | `159/159` top-L (`r = 0.999987`) |
| **GPU** | NVIDIA H200 `fp64` (default) | **321.1x** vs 1t · **67.1x** vs 16t | `177.7 s` (1t) / `37.1 s` (16t) -> `0.553 s` | `0 -> 0.5–2.0 GiB` VRAM | `1.81 MSA/s` | `159/159` top-L, byte-exact `.params` |
| **GPU** | NVIDIA RTX 5090 `fp32` / `fp64` | **370x / 143x** vs 1t | `177.7 s` -> `0.480 s` / `1.240 s` | `0 -> <2.0 GiB` VRAM | `2.08 / 0.81 MSA/s` | `159/159` top-L |
| **GPU** | NVIDIA A40 CU12 `fp32` / `fp64` | **138x / 44x** vs 1t | `177.7 s` -> `1.290 s` / `4.040 s` | `0 -> <2.0 GiB` VRAM | `0.78 / 0.25 MSA/s` | `159/159` top-L |
| **CPU** | Xeon AVX-512 `fp32` (64t) | **49.4x** vs 1t · **10.3x** vs 16t | `177.7 s` (1t) / `37.1 s` (16t) -> `3.600 s` | `n/r -> 0.25–2 GB` RAM (`0.00 GiB` VRAM) | `0.28 MSA/s` | `159/159` top-L |
| **CPU** | Xeon AVX-512 `fp64` (64t) | **29.2x** vs 1t · **6.1x** vs 16t | `177.7 s` (1t) / `37.1 s` (16t) -> `6.080 s` | `n/r -> 0.25–2 GB` RAM (`0.00 GiB` VRAM) | `0.16 MSA/s` | `159/159` top-L, exact FP64 |

## v0.2.0 CPU Upgrade: v0.1.0 -> v0.2.0

Measured on `E. coli` `DHFR` (`L = 159, N = 3,616, m = 100`, `--device cpu`) on an AMD EPYC 7452 (AVX2+FMA, 0 MiB VRAM, 0 `libcuda` loads). `8t` and `16t` report median of 3 alternating runs; `1t` reports 1 run per version.

| Precision | Threads | Speedup | Time (v0.1.0 -> v0.2.0) | Peak RSS (v0.1.0 -> v0.2.0) | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP64** | 1t | **1.14x** | `117.33 s -> 102.76 s` | `878 MiB -> 878 MiB` | `12560/12561` `.ec` exact (`max diff 1e-6`) |
| **FP64** | 8t | **1.09x** | `18.27 s -> 16.79 s` | `876 MiB -> 875 MiB` | `8t == 16t` byte-exact `.ec` |
| **FP64** | 16t | **1.08x** | `12.17 s -> 11.25 s` | `873 MiB -> 869 MiB` | `12560/12561` `.ec` exact (`max diff 1e-6`) |
| **FP32** | 1t | **1.05x** | `76.92 s -> 73.16 s` | `459 MiB -> 459 MiB` | byte-exact vs v0.1.0 |
| **FP32** | 8t | **1.05x** | `11.84 s -> 11.33 s` | `457 MiB -> 457 MiB` | byte-exact vs v0.1.0 |
| **FP32** | 16t | **1.03x** | `7.37 s -> 7.14 s` | `452 MiB -> 452 MiB` | byte-exact vs v0.1.0 |

Key v0.2.0 changes:
- Upgraded `plmc_avx2_site_eval_f64` to `S_BATCH = 256`, `J_BLK = 16` tiling, 2-way YMM register blocking (`q_pad == 24`), and run-length coalesced backward accumulation (matching AVX2 FP32 and AVX-512 FP64).
- Replaced non-atomic global CPUID flags cache in `plmc_cpu_kernels.c` with `__ATOMIC_ACQUIRE` / `__ATOMIC_RELEASE` loads and stores.
- Reused `CpuBackendF64` and sampling scratch buffers across iterations in `--fast` Adam SGD instead of reallocating 17 parameter vectors per step.
- Cleared all `clippy --all-targets -- -D warnings` lints.

## Drop-In Usage

```bash
# Identical flags to upstream plmc (auto GPU -> CPU, exact FP64 default)
plmc-cuda -le 16.0 -lh 0.01 -m 100 -g -f DYR_ECOLI -c dhfr.ec -o dhfr.params DHFR.a2m

# Fast 2xFP16-split FP32 Tensor Cores (100% top-L parity)
plmc-cuda --precision fp32 -le 16.0 -lh 0.01 -m 100 -g -c out.ec msa.a3m

# Explicit CPU-only execution
plmc-cuda --device cpu -n 16 -le 16.0 -lh 0.01 -m 100 -g -c out.ec msa.a3m
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only), zero external weights.
- **Build:** `cargo build --release` (+ optional `nvcc` for `libplmc_cuda.so`).
