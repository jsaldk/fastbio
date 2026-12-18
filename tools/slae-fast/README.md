# slae-fast

> **Original Tool:** [SLAE](https://github.com/ProteinDesignLab/SLAE) by **Yilin Chen et al. (ProteinDesignLab)**  
> **Paper:** [*Strictly Local All-atom Environment for Protein Representation* (bioRxiv 2025)](https://www.biorxiv.org/content/10.1101/2025.10.03.680398v1) · **Upstream License:** Apache-2.0  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their paper!

A pure Rust, C, and CUDA rewrite of **SLAE** (Strictly Local All-atom Environment) for protein structure encoding. It turns PDB or mmCIF structures into continuous embeddings (`atom`, `residue`, `protein` in `fp32`/`bf16`/`fp16`) and/or discrete structure tokens (`code64`, `k512`, or custom `.npy` codebooks) on both NVIDIA GPUs and CPU-only hosts.

## Speed and Memory: Before vs After

Benchmarked on 56 public PDB structures (`49,997` residues, `15.46M` edges at `r = 6.0 A`) and 6 AFDB monomers (`1,241` residues) against upstream PyTorch/e3nn SLAE.

| Mode | Hardware / Precision | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA H200 `fp16` (default) | **~7.7x** vs GPU · **456–954x** vs CPU | `2.42 s` (10 PDB GPU) / `12.43 s` (3 PDB CPU) -> `~1.33 s` (56 PDBs) | `32.4+ GB -> 0.64 GB` VRAM (**50x less**) | `~37,400 res/s` | `100.00%` `code64` (`0/1,241` flips) |
| **GPU** | NVIDIA H200 `bf16` | **8.14x** vs GPU · **480–1,005x** vs CPU | `2.42 s` (10 PDB GPU) -> `1.270 s` (56 PDBs) | `32.4+ GB -> 0.64 GB` VRAM (**50x less**) | `39,382 res/s` | `99.84%` `code64` (`min_cos 0.999993`) |
| **GPU** | NVIDIA H200 `fp32` | **1.06x** vs GPU · **62–130x** vs CPU | `12.43 s` (3 PDB CPU) -> `9.774 s` (56 PDBs) | `32.4+ GB -> 1.10 GB` VRAM (**29x less**) | `5,115 res/s` | `100.00%` (`max_abs 2.38e-5`) |
| **CPU** | Xeon AMX-BF16 (64t) | **32.1–67.3x** vs CPU | `12.43 s` (3 PDB CPU) -> `18.942 s` (56 PDBs) | `n/r -> ~256 MB` RAM (`0.00 GB` VRAM) | `2,639 res/s` | `99.92%` (`100%` at `r = 8`) |
| **CPU** | OpenBLAS FP32 (64t) | **15.8x** vs CPU | `12.43 s` (3 PDB) -> `2.000 s` (6 AFDB) | `n/r -> ~256 MB` RAM (`0.00 GB` VRAM) | `620 res/s` | `100.00%` (`max_abs 2.77e-5`) |

## Drop-In Usage

```bash
# Encode structures (auto GPU -> CPU fallback, default FP16 on GPU)
slae-fast encode --weights ~/.cache/fastbio/slae-fast/autoencoder.slae --out ./out structures/*.pdb

# Continuous + discrete code64 tokens in one pass
slae-fast encode --weights autoencoder.slae --codebook codebooks_k64/ --output-mode both --out ./out structures/

# Force CPU-only exact FP32
slae-fast encode --device cpu --precision fp32 --weights autoencoder.slae --out ./out structures/

# Inspect detected CPU SIMD ISAs and GPU availability
slae-fast info
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`ldd` links only `libc`, `libm`, `libgcc_s`). Optional NVIDIA driver (`sm_75..sm_120`, CUDA 12/13 loaded via `dlopen`).
- **Weights:** Export once from upstream SLAE `.ckpt` via `python3 tools/export_weights.py` (`~45 MB` `.slae`).
- **Build:** `cargo build --release` (CPU + C SIMD), plus `nvcc -O3 --shared -Xcompiler -fPIC ... csrc/slae_cuda.cu -o target/release/libslae_cuda.so -lcublasLt -lcublas` for GPU.
