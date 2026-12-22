# monoyield-fast

> **Original Tool:** [monoyield-predictor](https://github.com/tsubo-lab/monoyield-predictor) · **Original Authors:** Tsubo Lab et al.
> **Paper:** [bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.11.02.763507v1) · **Upstream License:** `Apache-2.0`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Standalone pure-PyTorch ESMC-6B encoder with 33-token AA LUT tokenizer, direct local safetensors loader (eliminating `transformers`/`huggingface_hub`/`xformers`/`peft` import stalls), and 5-fold stacked LoRA `r=4` MLP inference.

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA RTX 5090, 100 enzymes, 5 folds) | **2.72×** median (`3.39×` mean) | `101.85 s → 37.41 s` | `13.64 → 13.63 GiB` VRAM | Exact `0.000000` (2,400 rows) |
| **GPU** (NVIDIA L4, 100 enzymes, 5 folds) | **1.22×** warm / **1.60×** cold | `79.28 s → 65.16 s` | `13.62 → 13.61 GiB` VRAM | Exact `0.000000` (2,400 rows) |
| **CPU** (`--cpu --threads 16`, EPYC 7452, 4 enzymes, mean 393 aa, 5 folds) | Auto FP32 SDPA fallback (6B × 5-fold lockstep) | `267.63 s` total (`261.52 s` inf, `66.9 s/seq`; `103×` slower than L4 / `179×` vs RTX 5090) | `27.33 GiB` RSS (`0.00 GiB` VRAM) | Exact FP32 (4/4 finite) |

## Drop-In Usage

```bash
python3 tools/monoyield-fast/monoyield_fast.py \
  --fasta enzymes.faa --tool /path/to/monoyield --out monoyield.tsv --dtype bfloat16
# Optional env vars: MONOYIELD_BF16_SNAPSHOT, MONOYIELD_CACHE_ROOTS, HF_HOME
```

## Requirements & Notes

Requires `torch`, `safetensors`, `numpy`, upstream `monoyield-predictor` weights, and a local `biohub/ESMC-6B` snapshot.
