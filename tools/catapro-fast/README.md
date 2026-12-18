# catapro-fast

> **Original Tool:** [CataPro](https://github.com/zchwang/CataPro) by **Zechen Wang et al. (Shandong University)**, built on [ProtT5-XL-UniRef50](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc) (**Elnaggar et al., Rostlab**) and [MolT5-base](https://huggingface.co/laituan245/molt5-base-smiles2caption) (**Edwards et al.**)  
> **Paper:** [*Robust enzyme discovery and engineering with deep learning using CataPro* (*Nature Communications* 2025)](https://doi.org/10.1038/s41467-025-58038-4)  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing these tools; please cite their papers!

A single-binary Rust, C, and CUDA rewrite of **CataPro** that combines **ProtT5-XL-UniRef50**, **MolT5-base**, a pure-Rust **MACCS-167** SMILES fingerprint engine, and the **10-fold CataPro** kinetics ensemble (`log10 kcat`, `log10 Km`, `log10 kcat/Km`). Also exposes standalone ProtT5-XL protein embedding (`catapro-fast embed`).

## Speed and Memory: Before vs After

Benchmarked on public BRENDA/SABIO-RK enzyme-substrate pairs against upstream PyTorch/HuggingFace/RDKit CataPro.

| Mode | Hardware / Precision | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA H200 `fp16` (cached) | **88.4x** vs GPU · **461–3,537x** vs CPU | `58.73 s` (256 pairs) -> `2.656 s` (1,024 pairs) | `5.10 GB -> 3.55 GB` VRAM (**-30%**) | `385.5 pairs/s` | `r = 0.99999996` (`4.19e-4`) |
| **GPU** | NVIDIA H200 `fp16` (zero-cache) | **69.9x** vs GPU · **364–2,794x** vs CPU | `58.73 s` (256 pairs) -> `0.840 s` (256 pairs) | `5.10 GB -> 3.55 GB` VRAM (**-30%**) | `304.6 pairs/s` | `r = 0.99999946` (`1.18e-3`) |
| **GPU** | NVIDIA A40 CU12 `fp16` | **42.0x** vs A40 GPU · **98–754x** vs CPU | `1.96 pairs/s` -> `0.779 s` (64 pairs) | `5.10 GB -> 2.95 GB` VRAM (**-42%**) | `82.2 pairs/s` | `r = 0.99999998` (`2.70e-4`) |
| **GPU** | H200 standalone ProtT5-XL `embed` | **6.3–8.3x** vs HF FP32 | `25.7 seq/s` -> `214.6 seq/s` warm (`160.8` cold) | `-> 3.55 GB` VRAM | `68,223 res/s` | `min_cos = 0.99999998` |
| **CPU** | Xeon AMX-BF16 (32t) | **7.3–56x** vs CPU (**1.8x** vs Ref H200) | `5.97 s` (5 pairs) -> `10.521 s` (64 pairs) | `n/r -> ~4 GB` RAM (`0.00 GB` VRAM) | `6.1 pairs/s` | `r = 0.99999938` (`8.42e-4`) |
| **CPU** | OpenBLAS FP32 (64t) | **3.0–23x** vs CPU | `5.97 s` (5 pairs) -> `25.789 s` (64 pairs) | `n/r -> ~4 GB` RAM (`0.00 GB` VRAM) | `2.5 pairs/s` | `r = 1.00000000` (`1.86e-6`) |

## Drop-In Usage

```bash
# Native subcommand (auto GPU -> CPU fallback)
catapro-fast predict --weights-dir ~/.cache/fastbio/catapro-fast -i pairs.csv -o preds.csv

# Drop-in upstream CataPro syntax (via wrappers/catapro)
catapro -inp_fpath pairs.csv -model_dpath ../models -batch_size 64 -device cuda:0 -out_fpath preds.csv

# Standalone ProtT5-XL embeddings
catapro-fast embed --weights-dir ~/.cache/fastbio/catapro-fast -i enzymes.fasta -o emb.npy
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libm`, `libgcc_s` only; CUDA 12/13 and OpenBLAS loaded via `dlopen`).
- **Weights:** Export once from `Rostlab/prot_t5_xl_half_uniref50-enc`, `laituan245/molt5-base-smiles2caption`, and `CataPro/models` via `tools/export_weights.py` (`~3.0 GB`).
- **Build:** `cargo build --release` (+ optional `nvcc` for `libcatapro_cuda.so`).
