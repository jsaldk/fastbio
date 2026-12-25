# squidly-fast

> **Original Tool:** [Squidly 3B](https://github.com/WRiegs/Squidly) by **WRiegs et al.** + [ESM-2](https://github.com/facebookresearch/esm) (`esm2_t36_3B_UR50D`) by **Zeming Lin et al. (Meta FAIR)**  
> **Papers:** [*Squidly* (bioRxiv 2025)](https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1) · [*ESM-2* (*Science* 2023)](https://www.science.org/doi/10.1126/science.ade2574) · **Upstream License:** MIT  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing these tools; please cite their papers!

A standalone Rust, C SIMD (`AVX-512F` / `AVX2+FMA+F16C` / scalar), and dual CUDA 13/12 inference engine for **ESM2-3B** (`esm2_t36_3B_UR50D`, reusable via `--embed-only`) and the **Squidly 3B** 5-model `ContrastiveModel` + 2-layer BiLSTM catalytic-residue ensemble. Runs natively on Blackwell `sm_120` GPUs in `6.16 GiB` VRAM (vs upstream Squidly's `~25 GiB` VRAM and Blackwell crash) and on pure CPU nodes with `0.00 GiB` VRAM and zero `libcuda` loads.

## What Changed in v0.2.0

- **Fused FP16-weight GEMM (`squidly_cpu_gemm_f16_nt_rows`):** streams FP16 weights directly from `mmap` with `MR=4` token tiling and fused bias, eliminating the 314 MB/layer FP32 `w_buf` materialization (`~28.3 GB -> 5.66 GB` memory traffic per pass).
- **Isolated AVX-512F & AVX2+FMA+F16C kernels:** unaligned ZMM/YMM loads and stores only for `gemm_f16_nt_rows`, `sgemm_nt`, `matvec_add`, `f16_to_f32`, `dot_f32`, and `axpy_f32`, with runtime CPUID dispatch and `SQUIDLY_ISA=scalar|avx2|avx512` override for parity testing.
- **Layer-major CPU batching & parallelism:** batches multiple sequences through ESM2-3B in a single pass over the 5.66 GB weights, parallelizing GEMM column strips, attention heads, LayerNorm, and exact `erf` GELU across `rayon` threads.
- **Thread-safe atomic caps cache & hoisted LSTM scratch:** replaces non-atomic initialization with `pthread_once` + acquire/release flags and reuses BiLSTM buffers across directions and layers.

## Speed and Memory: Before vs After

### GPU (vs upstream Squidly 3B)

Benchmarked on `example.fasta` (4 enzymes, `1,646` res) and `bench100.fasta` (100 enzymes, `38,555` res) on NVIDIA RTX 5090 vs upstream Squidly 3B on NVIDIA A40 (`132 s` for 2 seqs, `~8.1 res/s`).

| Mode | Hardware / Precision | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | RTX 5090 `fp16` (e2e, 1t heads) | **~53x** e2e · **4.1x** less VRAM | `132 s` (2 seqs A40) -> `4.79 s` (4 seqs) / `89.39 s` (100 seqs) | `~25.0 GiB -> 6.16 GiB` VRAM (**-75%**) | `431.3 res/s` (`1.12 seq/s`) | `r = 0.99999985`, `4/4` exact calls |
| **GPU** | RTX 5090 `fp16` `--embed-only` | Native `sm_120` ESM2-3B | `-> 1.91 s` (100 seqs, 38,555 res) | `~25.0 GiB -> 6.16 GiB` VRAM (**-75%**) | `20,190 res/s` (`52.4 seq/s`) | `r = 0.99999992` (`fp32`) |

### CPU (v0.1.0 -> v0.2.0, `--device cpu`, warm page cache)

Median of 3 runs on a 20-residue sequence (`smoke20.fa`) using an x86-64 AVX2+FMA+F16C CPU (AMD EPYC 7452, `0.00 GiB` VRAM, `0` `libcuda` loads).

| Threads | ESM2-3B (v0.1.0 -> v0.2.0) | 5-Model Heads (v0.1.0 -> v0.2.0) | End-to-End Inference | Wall Time | Peak RSS | Speedup (e2e / wall) | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1t** | `12.794 s -> 7.954 s` | `0.349 s -> 0.339 s` | `13.140 s -> 8.293 s` | `13.59 s -> 8.68 s` | `5.38 GiB -> 5.38 GiB` | **1.58x** / **1.57x** | byte-exact |
| **8t** | `12.813 s -> 2.294 s` | `0.117 s -> 0.101 s` | `12.930 s -> 2.385 s` | `13.31 s -> 2.83 s` | `5.39 GiB -> 5.39 GiB` | **5.42x** / **4.70x** | byte-exact |
| **16t** | `12.992 s -> 2.981 s` | `0.097 s -> 0.110 s` | `13.082 s -> 3.085 s` | `13.54 s -> 3.48 s` | `5.40 GiB -> 5.38 GiB` | **4.24x** / **3.89x** | byte-exact |

*(`--threads 8` is optimal for single-sequence CPU inference before memory-bandwidth saturation across the 5.66 GB FP16 weights. All outputs across `1t`, `8t`, `16t`, `scalar`, and `avx2` match v0.1.0 byte-for-byte on SHA-256.)*

## Drop-In Usage

```bash
# Native CLI (auto GPU -> CPU)
squidly-fast -i enzymes.fasta -o predictions.tsv --threads 8

# Pure CPU mode (0 MiB VRAM, zero libcuda loads)
squidly-fast -i enzymes.fasta -o predictions.tsv --device cpu --threads 8

# Reusable ESM2-3B 2560-D per-residue embeddings only
squidly-fast -i enzymes.fasta -o embeddings.bin --embed-only

# Exact upstream Squidly CLI syntax (via wrappers/squidly)
squidly run enzymes.fasta esm2_t36_3B_UR50D ./out my_run
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libdl`, `libgcc_s` only; optional runtime `dlopen` of OpenBLAS / CUDA helper libraries).
- **Weights:** Export once from `esm2_t36_3B_UR50D.pt` and Squidly 3B models via `python3 tools/export_weights.py` (`~5.7 GB`).
- **Build:** `cargo build --release` (CPU-only builds can set `SQUIDLY_SKIP_CUDA_BUILD=1`).
