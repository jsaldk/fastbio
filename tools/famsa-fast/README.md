# famsa-fast

> **Original Tool:** [FAMSA 2 (v2.5.2)](https://github.com/refresh-bio/FAMSA) by **Adam Gudyś, Andrzej Zieleziński, Cedric Notredame, Agnieszka Debudaj-Grabysz, and Sebastian Deorowicz (REFRESH Bioinformatics Group)**  
> **Papers:** [*FAMSA 2* (*Nature Biotechnology* 2026)](https://doi.org/10.1038/s41587-026-03095-3) · [*FAMSA* (*Scientific Reports* 2016)](https://www.nature.com/articles/srep33964) · **Upstream License:** GPL-3.0  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their papers!

A clean-room Rust, C, and CUDA rewrite of **FAMSA 2 (v2.5.2)** multiple sequence alignment (`v0.4.0`). Default CUDA execution is **hybrid**: Stage 1 guide-tree MST runs on GPU using a CUDA-Graph exact Prim MST kernel for sequences `<= 2304 aa` (adapted from `yunyun3906/WarpMSA @ f4da3190`, GPL-3.0-only, with automatic fallback to `O(log N)` GPU Boruvka MST with 3-instruction PTX `LOP3` bit-parallel LCS for sequences `> 2304 aa` or VRAM pressure), while Stage 2 progressive alignment runs on host CPU threads via a dynamic critical-path + wavefront SIMD scheduler (`AVX-512` prefix-max `H` scan / `AVX2` 64-bit profile dot products + GPR carry loop, lazy `O(N*W)` gap materialization) — with **100.00% bit-exact parity** and identical FAMSA 2 CLI flags. Legacy GPU anti-diagonal wave-batched profile DP remains available via `FAMSA_GPU_WAVE_DP=1`.

## Speed and Memory: Before vs After

Benchmarked against upstream **FAMSA 2.5.2** (C++ SIMD) across official FAMSA families (`adeno_fiber`, `hemopexin`, `LRR 15k/50k/100k`) and 500-aa families (`long500 5k/15k`).

| Mode | Dataset / Hardware | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | `LRR 100k` (100k, 21 aa) · H200 | **6.89x** e2e · **42.1x** tree | `22.65 s -> 3.29 s` (tree `15.84 s -> 0.376 s`) | `0 -> 0.34 GiB` VRAM (`O(N)`) | `30,421 seq/s` | Exact MST (`0.0` diff) |
| **GPU** | `LRR 50k` (50k, 21 aa) · H200 | **5.76x** e2e · **55.7x** tree | `9.29 s -> 1.61 s` (tree `6.09 s -> 0.109 s`) | `0 -> 0.28 GiB` VRAM | `30,972 seq/s` | Exact MST (`0.0` diff) |
| **GPU** | `LRR 15k` (15k, 21 aa) · H200 | **8.95x** vs 1t · **348x** 1t tree | `6.50 s` (1t) / `2.29 s` (32t) -> `0.73 s` (tree `0.018 s`) | `0 -> 0.26 GiB` VRAM | `20,638 seq/s` | Exact MST (`0.0` diff) |
| **GPU** | `long500 15k` (15k, 500 aa) · H200 | **3.36x** 16t · **1.77x** 32t | `33.41 s` (16t) / `17.61 s` (32t) -> `9.94 s` | `0 -> 0.35 GiB` VRAM | `1,509 seq/s` | Exact MST (legacy GPU wave DP baseline) |
| **CPU** | `LRR 100k` · EPYC AVX2 (32t) | **2.38x** e2e · **2.17x** tree | `22.65 s -> 9.54 s` (tree `15.84 s -> 7.30 s`) | `O(N*L)` RAM (`0.00 GiB` VRAM) | `10,488 seq/s` | Exact MST (`0.0` diff) |
| **CPU** | `LRR 50k` · EPYC AVX2 (32t) | **3.62x** e2e · **3.84x** tree | `9.29 s -> 2.56 s` (tree `6.09 s -> 1.58 s`) | `O(N*L)` RAM (`0.00 GiB` VRAM) | `19,501 seq/s` | Exact MST (`0.0` diff) |
| **CPU** | `LRR 15k` · EPYC AVX2 (32t) | **4.62x** e2e · **6.76x** tree | `2.29 s -> 0.50 s` (tree `1.54 s -> 0.228 s`) | `O(N*L)` RAM (`0.00 GiB` VRAM) | `30,242 seq/s` | Exact MST (`0.0` diff) |
| **CPU** | `hemopexin` (4,188) · EPYC AVX2 (32t) | **2.41x** e2e · **5.48x** tree | `0.49 s -> 0.20 s` (tree `0.285 s -> 0.052 s`) | `O(N*L)` RAM (`0.00 GiB` VRAM) | `20,733 seq/s` | `100.00%` bit-exact GPU == CPU |

## Drop-In Usage

```bash
# Identical flags to upstream FAMSA 2.5.2 (auto Hybrid GPU Stage 1 MST + CPU SIMD Stage 2 -> CPU)
famsa-fast -v input.fasta output.aln
famsa-fast -gt upgma -gz input.fasta output.aln.gz
famsa-fast -dist_export -pid -square_matrix input.fasta pid.csv
famsa-fast --device cpu -t 16 input.fasta output.aln
```

### Runtime Environment Controls

- `FAMSA_CUDA_MST=auto|prim|boruvka` (default `auto`): Stage 1 GPU MST backend. `auto` uses CUDA-Graph Prim (`<= 2304 aa`) and falls back to CUDA Boruvka on unsupported length or VRAM pressure (never masking invariant violations); `prim` and `boruvka` fail closed if the requested GPU backend cannot run.
- `FAMSA_GPU_WAVE_DP=0|1` (default `0`): Set `1` to opt into legacy GPU anti-diagonal wave-batched profile DP for Stage 2 instead of the default dynamic CPU SIMD wavefront scheduler.
- `FAMSA_PRIM_STATS=1`: Print `FAMSA_PRIM_STATS` diagnostics (sequence count, max length, rank count, internal device allocations, kernel ms, and mode flags) to `stderr` after full MST validation succeeds.
- Verbose output (`-v`) always reports the exact executed Stage 1 and Stage 2 backends (`stage1.mst_backend`, optional `stage1.mst_fallback_reason`, and `stage2.aln_backend`).

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only), zero external weights (`PFASUM43/31/60` and `MIQS` are compiled in).
- **Build:** `cargo build --release` (compiles CPU + CUDA automatically if `nvcc` is on `PATH`; set `FAMSA_SKIP_CUDA=1` for CPU-only).
