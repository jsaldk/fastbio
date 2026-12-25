# enzymm-fast

> **Original Tool:** [EnzyMM 0.3.1](https://github.com/RayHackett/enzymm) by **Raymund E. Hackett (LUMC)** and the [M-CSA](https://www.ebi.ac.uk/thornton-srv/m-csa/) / Jess template authors  
> **Paper:** [*EnzyMM: The Enzyme Motif Miner* (bioRxiv 2026)](https://doi.org/10.64898/2026.02.10.705182) · **Upstream License:** MIT  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their paper!

A pure Rust, C SIMD, and CUDA rewrite of **EnzyMM 0.3.1** for 3D geometric M-CSA catalytic motif matching (Jess-style subgraph search + exact Jacobi-SVD Kabsch superposition). Accepts the exact same command-line flags as upstream `enzymm`.

## Speed and Memory: Before vs After

Benchmarked on 165–825 public PDB/AlphaFold DB structures searched against all `6,778` active M-CSA catalytic templates vs upstream EnzyMM 0.3.1 on Dual AMD EPYC 7452.

| Mode | Hardware | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA H200 CU13 (825 str) | **655.6x** vs 1t · **44.9x** vs 64t | `392.49 s` (1t, 165 str) -> `2.99 s` kernel (825 str) | `0 -> 3.64 GiB` VRAM | `276 struct/s` (`1.87M q/s`) | `2,055/2,055` bit-exact |
| **GPU** | NVIDIA H200 CU13 (165 str) | **596.0x** vs 1t · **40.8x** vs 64t | `392.49 s` (1t) / `26.81 s` (64t) -> `0.66 s` kernel | `0 -> 1.56 GiB` VRAM | `251 struct/s` (`1.70M q/s`) | `411/411` (`0.000000` A/logE/deg) |
| **GPU** | NVIDIA A40 CU12 (165 str) | **389.3x** vs 1t · **26.7x** vs 64t | `392.49 s` (1t) / `26.81 s` (64t) -> `1.01 s` kernel | `0 -> ~1.6 GiB` VRAM | `164 struct/s` | `411/411` bit-exact |
| **CPU** | EPYC AVX2+FMA (64t, `.ezm`) | **299.7x** vs 1t · **20.5x** vs 64t | `392.49 s` (1t) / `26.81 s` (64t) -> `1.31 s` wall | `n/r -> ~256 MB` RAM (`0.00 GiB` VRAM) | `126 struct/s` | `411/411` bit-exact |
| **CPU** | EPYC AVX2+FMA (1t, v0.1.0) | **23.1x** vs 1t · **1.58x** vs 64t | `392.49 s` (1t) / `26.81 s` (64t) -> `17.0 s` wall | `n/r -> ~256 MB` RAM (`0.00 GiB` VRAM) | `9.7 struct/s` | `411/411` bit-exact |

### v0.1.0 -> v0.2.0 CPU Update (165 PDB/AFDB/mmCIF Structures, 6,778 Templates)

Measured on Dual AMD EPYC 7452 (AVX2+FMA, median of 3 runs, `--device cpu`, `0` MiB VRAM, `411/411` exact match parity).

| Threads | v0.1.0 Search | v0.2.0 Search | Search Speedup | v0.1.0 Wall | v0.2.0 Wall | Peak RSS (Before -> After) | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1t** | `15.688 s` | `13.696 s` | **1.15x** | `16.63 s` | `14.67 s` | `775.5 -> 785.2 MiB` | `411/411` exact |
| **8t** | `2.279 s` | `2.171 s` | **1.05x** | `2.59 s` | `2.50 s` | `770.0 -> 781.7 MiB` | `411/411` exact |
| **16t** | `1.354 s` | `1.435 s` (`min 1.322 s`) | `0.94x` (noise-limited) | `1.62 s` | `1.74 s` (`min 1.61 s`) | `766.2 -> 776.5 MiB` | `411/411` exact |

Key v0.2.0 changes: lock-free atomic CPU SIMD capability cache, 3-pair diagonal `(0,0)+(1,1)+(2,2)` SIMD filtering in AVX2 and unaligned AVX-512F kernels, precomputed exact FP64 upper-triangle squared-distance bounds (zero `sqrt` in inner verification), zero-allocation residue counting during structure parsing, `clear+reserve` buffer reuse in DFS, and direct unit tests verifying `scalar == avx2 == avx512`.

## Drop-In Usage

```bash
# Identical flags to upstream EnzyMM 0.3.1 (auto GPU -> CPU)
enzymm-fast -i structure.pdb -o matches.tsv
enzymm-fast -l structures.list -j 64 --device cpu -o matches.tsv

# Optional pocket-gated search (P2Rank / prank-rs CSV)
enzymm-fast -i structure.pdb --pockets structure_predictions.csv --min-pocket-residues 2 -o matches.tsv
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only).
- **Templates:** Pack upstream M-CSA Jess templates once with `enzymm-fast --build-pack mcsa_templates.ezm -t <jess_templates_dir>` (`~8.7 MB`).
- **Build:** `cargo build --release` (+ optional `nvcc` for `libenzymm_cuda.so`).
