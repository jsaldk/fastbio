# seq2topt-fast

> **Original Tool:** [Seq2Topt](https://github.com/SizheQiu/Seq2Topt) · **Original Authors:** Sizhe Qiu, Bo Hu, Jian Zhao, Wei Xu & Aidong Yang
> **Paper:** [Briefings in Bioinformatics 2025](https://doi.org/10.1093/bib/bbaf114) · **Upstream License:** `GPL-3.0`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Length-sorted token-budgeted ESM2-8M + MultiAttModel batching with exact padding masks on both encoder and conv/attention/pooling head (zero batch-partner padding leakage).

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4, 300 enzymes) | **1.5–2.6×** | `5.5–6.0 s` total (`2.0 s` inference) | `0.43 GiB` peak VRAM | Exact zero-leakage masked parity |
| **CPU** (`--cpu --threads 16`, EPYC 7452, 100 enzymes, mean 457 aa) | Auto FP32 fallback (budget `2048`, `17.5 seq/s` e2e) | `5.71 s` total (`2.28 s` load + `2.79 s` inf, `57.1 ms/seq`; `3.0×` slower than L4 e2e) | `0.76 GiB` RSS (`0.00 GiB` VRAM) | Exact FP32 (`bs=1` vs batched `≤1.4e-5`) |

## Drop-In Usage

```bash
python3 tools/seq2topt-fast/seq2topt_run.py \
  --fasta enzymes.faa --code /path/to/Seq2Topt/code \
  --weights /path/to/model_topt_window.3_r2.0.57.pth \
  --esm /path/to/esm2_t6_8M_UR50D.pt --out seq2topt.tsv
```

## Requirements & Notes

Requires `torch`, `fair-esm`, and upstream Seq2Topt code + released model weights.
