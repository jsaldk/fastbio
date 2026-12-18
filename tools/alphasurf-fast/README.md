# alphasurf-fast

> **Original Tool:** [AlphaSurf](https://github.com/VictorGtn/AlphaSurf) by **Victor Gertner, Frédéric Cazals, and Vincent Mallet** (building on [AtomSurf](https://github.com/Vincentx15/atomsurf) by Vincent Mallet, Souhaib Attaiki, Yangyang Miao, Bruno Correia, and Maks Ovsjanikov)  
> **Paper:** [*AlphaSurf: On-the-Fly Surface Computations for Protein Representation Learning* (ICLR / OpenReview)](https://github.com/VictorGtn/AlphaSurf) · **Upstream License:** MIT  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their paper!

A clean-room Rust, C, and CUDA rewrite of **AlphaSurf 0.1.0** — replacing Python, Biotite, SciPy, Qhull, CGAL, and ARPACK with native PDB/mmCIF parsing, exact 3D weighted Delaunay triangulation (Shewchuk predicates + Simulation of Simplicity), cotangent Laplace-Beltrami spectral decomposition, and DiffusionNet encoding.

## Speed and Memory: Before vs After

Benchmarked end-to-end from raw structure files on (A) **163 public PDB + AFDB complexes** (`828k` vertices, `178k` residues) and (B) **96 public AFDB monomers** against upstream AlphaSurf 0.1.0.

| Mode | Cohort / Hardware | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | 163 complexes · H200 `fp32` | **32.6x** vs GPU · **36.4x** vs 12t CPU | `87.7 s` (GPU) / `97.9 s` (CPU) -> `2.69 s` | `0.09 GiB` (6 mono) -> `2.86 GiB` VRAM | `60.7 cplx/s` | `23,423/23,423` (`100.00%` exact) |
| **GPU** | 163 complexes · A40 CU12 `fp16` | **24.8x** vs GPU · **27.7x** vs 12t CPU | `87.7 s` (GPU) / `97.9 s` (CPU) -> `3.53 s` | `-> ~2.8 GiB` VRAM | `46.2 cplx/s` | `100.00%` (15 structs) |
| **GPU** | 96 AFDB mono · H200 `fp16` | **36.6x** vs GPU · **53.4x** vs 1t CPU | `0.56 s` (6 mono GPU) -> `0.243 s` (96 mono) | `0.09 GiB -> 2.86 GiB` VRAM | `394.5 mono/s` | `99.97%` `code64` (6 flips) |
| **CPU** | 96 AFDB mono · Xeon AMX 32t | **56.7x** vs 1t CPU · **38.9x** vs GPU | `0.81 s` (6 mono CPU) -> `0.229 s` (96 mono) | `n/r -> 0.5–2 GB` RAM (`0.00 GiB` VRAM) | `419.3 mono/s` | `99.90%` `code64` |
| **CPU** | 96 AFDB mono · EPYC FP32 64t | **66.3x** vs 1t CPU · **35.5x** vs GPU | `0.81 s` (6 mono CPU) -> `0.251 s` (96 mono) | `n/r -> 0.5–2 GB` RAM (`0.00 GiB` VRAM) | `382.4 mono/s` | `100.00%` `code64` (0 flips) |
| **CPU** | 163 complexes · Xeon AMX 32t | **27.5x** vs 12t CPU · **24.6x** vs GPU | `97.9 s` (CPU) / `87.7 s` (GPU) -> `3.57 s` | `n/r -> 0.5–2 GB` RAM (`0.00 GiB` VRAM) | `45.7 cplx/s` | `99.90%` `code64` |

## Drop-In Usage

```bash
# Large complexes on GPU (fastest + 100.00% exact FP32)
alphasurf-fast encode --precision fp32 --weights alphasurf_cleanroom_seed2.asurf --output ./out complexes/

# Massive monomer sweeps on CPU-only nodes
alphasurf-fast encode --device cpu --precision fp32 --weights alphasurf_cleanroom_seed2.asurf --output ./out monomers/
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only; zero Qhull/CGAL/SciPy).
- **Weights:** Export once from upstream AlphaSurf `.pt` via `tools/export_weights.py` (`~3.5 MB` `.asurf`).
- **Build:** `cargo build --release` (+ optional `nvcc` for `libalphasurf_cuda.so`).
