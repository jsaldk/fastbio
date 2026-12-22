# catpred-fast

> **Original Tool:** [CatPred](https://github.com/maranasgroup/CatPred) · **Original Authors:** Veda Sheersh Boorla & Costas D. Maranas (Penn State)
> **Paper:** [Nature Communications 2025](https://www.nature.com/articles/s41467-025-57215-9) · **Upstream License:** `MIT`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Single-pass ESM-2 650M (`bf16`/`fp16` RoPE-preserving SDPA) with in-memory embeddings, shared substrate SMILES MPN encoding, and exact length-grouped `kcat`/`Km` 10-model MVE ensembles (zero batch-partner padding leakage).

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4, 100–300 enzymes) | **1.6–7.2×** | `18.96 s` warm (250–300 enzymes) | `1.82 GiB` peak VRAM (100 enzymes) | Exact length-grouped parity |
| **CPU** (`--cpu --threads 16`, EPYC 7452, 20 enzymes, mean 411 aa) | Auto FP32 fallback (budget `4096`, `1.56×` faster than 12k budget) | `42.89 s` total (`32.97 s` ESM-2 + `5.13 s` 20× MVE, `2.14 s/seq`; `~31.1×` slower than L4 warm) | `3.67 GiB` RSS (`0.00 GiB` VRAM) | Exact FP32 (`bs=1` vs batched `≤2.4e-6`) |

## Drop-In Usage

```bash
python3 tools/catpred-fast/catpred_fast.py \
  --fasta enzymes.faa --substrate substrate.smi \
  --checkpoints /path/to/CatPred/production_models \
  --catpred /path/to/CatPred --out catpred.tsv
# Or via wrappers/catpred (portable drop-in)
```

## Requirements & Notes

Requires an existing Python environment with `torch`, `fair-esm`, `rdkit`, and upstream CatPred checkpoints (`maranasgroup/CatPred`). No weights are distributed.
