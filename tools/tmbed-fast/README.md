# tmbed-fast

> **Original Tool:** [TMbed](https://github.com/BernhoferM/TMbed) · **Original Authors:** Michael Bernhofer & Burkhard Rost (TU Munich)
> **Paper:** [BMC Bioinformatics 2022](https://doi.org/10.1186/s12859-022-04873-x) · **Upstream License:** `Apache-2.0`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Accelerated shared ProtT5-XL pipeline combining optional native `catapro-fast` ProtT5-XL embeddings, PyTorch `FlexAttention` 1D relative-position bias LUT fallback (`-6.82 GiB` VRAM), `10.8×` faster exact Viterbi decoding, and optional cross-tool FP16 embedding cache.

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4, native `catapro-fast` ProtT5-XL, 250 enzymes) | **3.0×** vs cold Flex | `74.21 s → ~24.5 s` cold (`13.40 s` cached head) | `9.24 → 3.67 GiB` embed (`1.33 GiB` head) | `250/250` exact |
| **GPU** (NVIDIA L4, PyTorch FlexAttention, 300 enzymes) | **1.49×** vs SDPA | `51.45 s → 34.52 s` | `11.12 → 4.30 GiB` VRAM | `300/300` exact |
| **CPU** (`--cpu --threads 16`, EPYC 7452, 20 enzymes, mean 411 aa) | Native `catapro-fast` CPU ProtT5 + 16t TMbed (`3.0×` faster than PyTorch CPU fallback) | `38.85 s` total (`33.13 s` embed + `0.16 s` head, `1.94 s/seq`; `19.8×` slower than L4 native) | `8.33 GiB` RSS (`0.00 GiB` VRAM) | `4/4` class & segment exact vs GPU ref & PyTorch CPU |

## Drop-In Usage

```bash
python3 tools/tmbed-fast/tmbed_run.py \
  --fasta enzymes.faa --model-dir /path/to/prot_t5_xl_half_uniref50-enc \
  --work ./work --out tmbed.tsv
# Set ENZO_PROTT5_CACHE_DIR to share FP16 embeddings with light-attention-fast & unizyme-fast
```

## Requirements & Notes

Requires `torch`, `tmbed`, `transformers` (for PyTorch fallback), and optionally `catapro-fast` from this repository (`CATAPRO_FAST_BIN`).
