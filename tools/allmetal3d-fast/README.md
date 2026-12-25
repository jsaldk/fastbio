# allmetal3d-fast

> **Original Tool:** [AllMetal3D & Water3D](https://lcbc-epfl.github.io/allmetal3d/) ([HF Space](https://huggingface.co/spaces/simonduerr/allmetal3d)) by **Simon L. Dürr and Ursula Rothlisberger (LCBC, EPFL)**  
> **Paper:** [*AllMetal3D: joint prediction of localization, identity and coordination geometry of common metal ions in proteins* (bioRxiv 2025)](https://doi.org/10.1101/2025.02.05.636627) · **Upstream License:** MIT  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their paper!

A standalone Rust, C SIMD, and dual CUDA 13/12 rewrite of **AllMetal3D 0.7.3** (and **Water3D**) for 3D CNN metal-binding site prediction. Includes a native 8-channel `32^3` voxelizer and a custom `64^3` pruned radix-2 3D FFT convolution (zero `libcufft` dependency, `~1,666x` FLOP reduction on `conv5`).

## Speed and Memory: Before vs After

Benchmarked on 5 public metalloproteins (`1hfc`, `1bg9`, `2cba`, `1ca2`, `1atl`; `246` probe boxes) against upstream AllMetal3D 0.7.3.

| Mode | Hardware | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA RTX 5090 FP32 | **13.9x** e2e | `168.98 s -> 12.14 s` (5 PDBs, 246 boxes) | `n/r -> 2.41 GiB` VRAM (zero `cuFFT`) | `30.1 boxes/s` (`0.41 pdb/s`) | `r = 1.0000000` (`<2.4e-6` vox, `0.000` A isolated) |
| **CPU** | AVX-512 (8t FP32) | **56.6x** vs PyTorch CPU | Upstream CLI fails on CPU -> `1.19 boxes/s` native | `n/r -> ~1 GB` RAM (`0.00 GiB` VRAM) | `1.19 boxes/s` | `r = 1.0000000` (`2.24e-7`) |

## v0.1.0 -> v0.2.0 CPU Upgrade

Key v0.2.0 CPU optimizations (zero parity loss, zero `libcuda` loads in `--device cpu` mode):
- Reusable per-thread scratch workspace (`Am3dCpuScratch`) eliminating per-box and per-FFT `malloc`/`free` page-fault thrashing.
- Input-slice-outer `conv3d_same_k6_32` loop building 2D `im2col` once per input slice (6x less `im2col` work) with branch-free `memcpy` row shifts.
- L2-tiled (`NB=128, KB=128/256`) SGEMM with contiguous `B`-panel packing (eliminating 4 KiB cache-set aliasing at `ldb=1024`), `6x16` AVX2 and `8x32` AVX-512 unaligned register-blocked micro-kernels.
- Register-hoisted `X_hat` complex GEMV (`am3d_cgemv_f_avx2` / `am3d_cgemv_f_avx512`) with 2-way output-channel unrolling.
- Thread-safe `pthread_once` SIMD/twiddle initialization and dynamic `AtomicUsize` work-stealing across boxes.

Measured on `AF-P42399-F1-model_v4.pdb` (1,783 heavy atoms, AMD EPYC AVX2, median of 3 runs, `--device cpu --no-cube`):

| Workload | Threads | Wall (v0.1.0 -> v0.2.0) | Speedup | Infer (v0.1.0 -> v0.2.0) | Speedup | Peak RSS (v0.1.0 -> v0.2.0) | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `site` (4 boxes) | 1 | `56.00 s -> 34.40 s` | **1.63x** | `50.74 s -> 28.72 s` | **1.77x** | `1679.0 -> 1650.9 MB` | Byte-exact |
| `fast` (44 boxes) | 8 | `86.98 s -> 50.55 s` | **1.72x** | `82.37 s -> 46.85 s` | **1.76x** | `2684.0 -> 2465.5 MB` | Byte-exact |
| `fast` (44 boxes) | 16 | `53.57 s -> 31.04 s` | **1.73x** | `46.98 s -> 25.35 s` | **1.85x** | `3654.9 -> 3347.0 MB` | Byte-exact |

Verified byte-exact parity across `v0.1.0 == v0.2.0`, `1t == 8t == 16t`, and `scalar == avx2 == avx512`.

## Drop-In Usage

```bash
# Native CLI (auto GPU -> CPU)
allmetal3d-fast predict protein.pdb -o out_dir/ --water --mode fast

# Exact upstream AllMetal3D 0.7.3 CLI syntax (via wrappers/allmetal3d)
allmetal3d -i protein.pdb -a all -m fast -o out_dir/
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only; zero `libcufft`/`libcublas`).
- **Weights:** Export once from upstream AllMetal3D `.pth` weights via `python3 tools/export_weights.py` (`~391 MB` total `.am3d`).
- **Build:** `cargo build --release`.
