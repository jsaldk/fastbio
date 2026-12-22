# light-attention-fast

> **Original Tool:** [Light Attention (protein-localization)](https://github.com/HannesStark/protein-localization) · **Original Authors:** Hannes Stärk, Christian Dallago, Michael Heinzinger & Burkhard Rost (TU Munich)
> **Paper:** [Bioinformatics Advances 2021](https://doi.org/10.1093/bioadv/vbab035) · **Upstream License:** `MIT`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Subcellular localization (10 DeepLoc compartments) reusing the shared accelerated ProtT5-XL pipeline (`catapro-fast` native backend + PyTorch `FlexAttention` 1D-LUT fallback + cross-tool `ENZO_PROTT5_CACHE_DIR`).

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4, native `catapro-fast` ProtT5-XL, 250 enzymes) | **~2.9×** uncached · **9×** cached | `48.58 s → ~16.5 s` (`5.37 s` cached hit) | `11.12 → 3.67 GiB` embed (`1.46 GiB` head) | `250/250` class, `p_extra r=0.99999995` |
| **GPU** (NVIDIA L4, PyTorch FlexAttention, 300 enzymes) | **1.55×** vs SDPA | `48.58 s → 31.31 s` | `11.12 → 4.30 GiB` VRAM | `300/300` class, `max_prob=0.001253` |
| **CPU** (`--cpu --threads 16`, EPYC 7452, 20 enzymes, mean 411 aa) | Native `catapro-fast` CPU ProtT5 + 16t LA head | `36.89 s` total (`33.50 s` embed, `1.84 s/seq`; `27.9×` slower than L4 native uncached) | `8.33 GiB` RSS (`0.00 GiB` VRAM) | `4/4` class exact, `max_p_extra_diff=6.0e-5` vs GPU ref |

## Drop-In Usage

```bash
python3 tools/light-attention-fast/localisation_run.py \
  --fasta enzymes.faa --model-dir /path/to/prot_t5_xl_half_uniref50-enc \
  --checkpoint /path/to/checkpoint.pt --out localisation.tsv
```

## Requirements & Notes

Self-contained directory (bundles `tmbed_run.py` for shared ProtT5-XL embedding). Requires `torch` and the upstream Light Attention `checkpoint.pt`.
