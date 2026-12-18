# squidly-fast

> **Original Tool:** [Squidly 3B](https://github.com/WRiegs/Squidly) by **WRiegs et al.** + [ESM-2](https://github.com/facebookresearch/esm) (`esm2_t36_3B_UR50D`) by **Zeming Lin et al. (Meta FAIR)**  
> **Papers:** [*Squidly* (bioRxiv 2025)](https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1) · [*ESM-2* (*Science* 2023)](https://www.science.org/doi/10.1126/science.ade2574) · **Upstream License:** MIT  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing these tools; please cite their papers!

A standalone Rust, C SIMD, and dual CUDA 13/12 inference engine for **ESM2-3B** (`esm2_t36_3B_UR50D`, reusable via `--embed-only`) and the **Squidly 3B** 5-model `ContrastiveModel` + 2-layer BiLSTM catalytic-residue ensemble. Runs natively on Blackwell `sm_120` GPUs in `6.16 GiB` VRAM (vs upstream Squidly's `~25 GiB` VRAM and Blackwell crash).

## Speed and Memory: Before vs After

Benchmarked on `example.fasta` (4 enzymes, `1,646` res) and `bench100.fasta` (100 enzymes, `38,555` res) on NVIDIA RTX 5090 vs upstream Squidly 3B on NVIDIA A40 (`132 s` for 2 seqs, `~8.1 res/s`).

| Mode | Hardware / Precision | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | RTX 5090 `fp16` (e2e, 1t heads) | **~53x** e2e · **4.1x** less VRAM | `132 s` (2 seqs A40) -> `4.79 s` (4 seqs) / `89.39 s` (100 seqs) | `~25.0 GiB -> 6.16 GiB` VRAM (**-75%**) | `431.3 res/s` (`1.12 seq/s`) | `r = 0.99999985`, `4/4` exact calls |
| **GPU** | RTX 5090 `fp16` `--embed-only` | Native `sm_120` ESM2-3B | `-> 1.91 s` (100 seqs, 38,555 res) | `~25.0 GiB -> 6.16 GiB` VRAM (**-75%**) | `20,190 res/s` (`52.4 seq/s`) | `r = 0.99999992` (`fp32`) |
| **CPU** | OpenBLAS FP32 (8t) | Works on CPU-only nodes | `7.05 s` ESM2 + `0.059 s` 5-model heads (20-aa smoke) | `0.00 GiB` VRAM | CPU fallback | Exact FP32 path |

*(Note: Passing `--threads 8` drops the 5-model BiLSTM heads from `~0.87 s/seq` on 1 core to `~0.06 s/seq`.)*

## Drop-In Usage

```bash
# Native CLI (auto GPU -> CPU)
squidly-fast -i enzymes.fasta -o predictions.tsv --threads 8

# Reusable ESM2-3B 2560-D per-residue embeddings only
squidly-fast -i enzymes.fasta -o embeddings.bin --embed-only

# Exact upstream Squidly CLI syntax (via wrappers/squidly)
squidly run enzymes.fasta esm2_t36_3B_UR50D ./out my_run
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only).
- **Weights:** Export once from `esm2_t36_3B_UR50D.pt` and Squidly 3B models via `python3 tools/export_weights.py` (`~5.7 GB`).
- **Build:** `cargo build --release`.
