# ephod-fast

> **Original Tool:** [EpHod](https://github.com/beckham-lab/EpHod) · **Original Authors:** Japheth E. Gado, Matthew Knotts, Ada Y. Shaw et al. (NREL / Beckham Lab)
> **Paper:** [Nature Machine Intelligence 2025](https://doi.org/10.1038/s42256-025-01026-6) · **Upstream License:** `MIT`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Fast ESM-1v + RLAT enzyme optimum pH predictor using mmap + meta-device loading (skips 5.22 GB unused Adam optimizer states), zero-pandas startup, length-sorted token-budgeted batches, and pre-fused QKV SDPA attention.

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4 / L40, 250–300 enzymes) | **2.5–3.5×** e2e (`5.1×` warm / `8–10×` cold load) | `12.75 s` L4 (300p) / `10.8 s` L40 (250p, `43.9 seq/s`) | `3.89 GiB` peak VRAM | Exact ESM-1v + RLAT parity |
| **CPU** (`--cpu` fallback) | Fallback verified | `n/r` | `0.00 GiB` VRAM | Exact FP32 |

## Drop-In Usage

```bash
EPHOD_ROOT=/path/to/EpHod python3 tools/ephod-fast/ephod_fast.py \
  --fasta enzymes.faa --out ephod.csv --precision fp16 --token-budget 65536
# Or via wrappers/ephod (supports upstream --fasta_path/--save_dir/--csv_name)
```

## Requirements & Notes

Requires `torch`, `fair-esm`, and an upstream EpHod checkout (`EPHOD_ROOT`). Weights are obtained from the original EpHod Zenodo release.
