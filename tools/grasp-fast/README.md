# grasp-fast

> **Original Tool:** [GrASP](https://github.com/tiwarylab/GrASP) by **Zachary Smith, Pratyush Tiwary et al. (Tiwary Research Group, UMD)**  
> **Paper:** [*Graph Attention Site Prediction (GrASP)* (*JCIM* 2024)](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698)  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their paper!

A standalone Rust, C SIMD (`AVX-512F` / `AVX2`), and dual CUDA 13/12 rewrite of **GrASP** (Graph Attention Site Prediction, GATv2 protein binding-site predictor). Eliminates OpenBabel, RDKit, MDAnalysis, MDTraj, PyTorch, and PyG at runtime.

## Speed and Memory: Before vs After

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

# Force CPU SIMD with 4 threads
grasp-fast predict protein.pdb -o ./out --device cpu --threads 4 --format json

# Exact isolated GNN inference on pre-exported .gbin graphs
grasp-fast predict-graph /path/to/graphs -o ./out --device auto
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only).
- **Weights:** Export once from upstream GrASP `epoch_49` checkpoint via `python3 tools/export_weights.py` (`~1.6 MB` `.grsp`).
- **Build:** `cargo build --release`.
