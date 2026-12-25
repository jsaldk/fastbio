# grasp-fast

> **Original Tool:** [GrASP](https://github.com/tiwarylab/GrASP) by **Zachary Smith, Pratyush Tiwary et al. (Tiwary Research Group, UMD)**  
> **Paper:** [*Graph Attention Site Prediction (GrASP)* (*JCIM* 2024)](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698)  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their paper!

A standalone Rust, C SIMD (`AVX-512F` / `AVX2`), and dual CUDA 13/12 rewrite of **GrASP** (Graph Attention Site Prediction, GATv2 protein binding-site predictor). Eliminates OpenBabel, RDKit, MDAnalysis, MDTraj, PyTorch, and PyG at runtime.

## Speed and Memory: v0.1.0 vs v0.2.0 CPU Upgrade

Measured on a 16-PDB corpus (1,555 to 43,460 surface-subgraph nodes; 61,855 surface atoms total) on an AMD EPYC 7452 (AVX2+FMA, `--device cpu`, median of 3 runs, `0 MiB` VRAM, `0` `libcuda` loads).

| Threads | v0.1.0 Time | v0.2.0 Time | Speedup | v0.1.0 Peak RSS | v0.2.0 Peak RSS | RSS Delta | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1t** | `13.84 s` (`13.77–14.07 s`) | `8.99 s` (`8.95–9.01 s`) | **1.54x** | `388 MB` | `217 MB` | **-44%** | `r = 1.0000000000`, `0/16` pocket mismatch |
| **8t** | `5.51 s` (`5.50–5.57 s`) | `3.20 s` (`3.19–3.23 s`) | **1.72x** | `509 MB` | `205 MB` | **-60%** | `1t == 8t` byte-exact (`0` diffs) |
| **16t** | `5.29 s` (`5.04–5.31 s`) | `3.14 s` (`3.14–3.17 s`) | **1.68x** | `707 MB` | `198 MB` | **-72%** | `1t == 16t` byte-exact (`0` diffs) |

Single-thread breakdown (v0.1.0 -> v0.2.0): featurization `5.01 s -> 4.39 s` (`1.14x`), GATv2 inference `8.57 s -> 4.30 s` (`1.99x`). With 16 threads, featurization scales to `0.58 s` (`7.6x`).

### v0.2.0 Key Improvements

- Pre-transposed weights with 4-row register-blocked outer-product GEMM microkernels (zero horizontal reductions) in AVX2 and AVX-512F (unaligned ZMM loads/stores only).
- Zero-JK streaming `decoder[0]` accumulation eliminates the `[N, 832]` JumpingKnowledge buffer and 13 scattered row-copy passes.
- SIMD `InstanceNorm` (double-precision mean/variance accumulation) in AVX2 and AVX-512F.
- GATv2 edge-feature sparsity check hoisted outside the 4-head loop and stack-backed attention score buffer (`deg <= 256`).
- Cached SIMD capability detection via `OnceLock`.
- Flat open-addressed CSR spatial cell grid and inline neighbor coordinates in Shrake-Rupley SASA.
- Reusable line buffer in PDB/mmCIF parsing and lock-free 4-row-aligned intra-structure multithreading.
- Fixed worker timing aggregation (`feat`/`infer` totals reported for all thread counts).

## Speed and Memory: Upstream Baseline (v0.1.0)

Benchmarked on 5 public PDBs (`184L`, `1AFL`, `1AHP`, `1CZS`, `1HI4`) against upstream GrASP (`88.12 s` end-to-end: `79.87 s` parse + `5.46 s` dataset + `2.79 s` 4t CPU infer).

| Mode | Hardware | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA RTX 5090 CU13 | **140.3x** e2e · **391.7x** GNN | `88.12 s -> 0.63 s` (5 PDBs) | `n/r -> 0.11 GiB` (`108 MiB`) VRAM | `7.96 pdb/s` · `701 graphs/s` | `r = 1.00000000` (`<=2.21e-6` GNN), `5/5` pockets |
| **CPU** | AVX-512 (4t) | **80.7x** e2e | `88.12 s -> 1.09 s` (5 PDBs) | `n/r -> <256 MB` RAM (`0.00 GiB` VRAM) | `4.58 pdb/s` | `r = 1.00000000` (`<=2.33e-6` GNN), `5/5` pockets |
| **CPU** | AVX-512 (1t) | **72.3x** e2e | `88.12 s -> 1.22 s` (5 PDBs) | `n/r -> <256 MB` RAM (`0.00 GiB` VRAM) | `4.11 pdb/s` | `r = 1.00000000` (`<=2.33e-6` GNN), `5/5` pockets |

## Drop-In Usage

```bash
# End-to-end PDB or mmCIF directory -> JSON pockets + per-residue probabilities
grasp-fast predict /path/to/pdbs -o ./out --device auto

# Force CPU SIMD with 8 threads
grasp-fast predict protein.pdb -o ./out --device cpu --threads 8 --format json

# Exact isolated GNN inference on pre-exported .gbin graphs
grasp-fast predict-graph /path/to/graphs -o ./out --device auto
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only).
- **Weights:** Export once from upstream GrASP `epoch_49` checkpoint via `python3 tools/export_weights.py` (`~1.6 MB` `.grsp`).
- **Build:** `cargo build --release`.
