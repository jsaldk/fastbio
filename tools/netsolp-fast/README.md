# netsolp-fast

> **Original Tool:** [NetSolP-1.0](https://github.com/tvinet/NetSolP-1.0) · **Original Authors:** Vineet Thumuluri, Henrik Nielsen et al. (DTU)
> **Paper:** [Bioinformatics 2022](https://doi.org/10.1093/bioinformatics/btab801) · **Upstream License:** `BSD-3-Clause`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Parses upstream quantized distilled ESM-1b ONNX models directly into pure-PyTorch batched SDPA on GPU, eliminating ORT `DynamicQuantizeLinear` CPU-fallback ping-pong and `--TOKS_PER_BATCH 1` serialization.

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4, 300 enzymes) | **>300×** vs ONNX CPU-fallback | `10.55 s` warm / `18.9 s` cold (`13.5 s` inf, `1.8 s` load) | `2.4 GiB` peak VRAM | Exact distilled ESM-1b parity |
| **CPU** (auto FP32 fallback) | Fallback verified | `n/r` | `0.00 GiB` VRAM | Exact FP32 |

## Drop-In Usage

```bash
NETSOLP_MODELS=/path/to/NetSolP-1.0/models python3 tools/netsolp-fast/netsolp_fast.py \
  --fasta enzymes.faa --out netsolp.tsv --precision fp16 --token-budget 32768
# Or via wrappers/netsolp
```

## Requirements & Notes

Requires `torch`, `numpy`, and upstream NetSolP-1.0 distilled ONNX model files (`NETSOLP_MODELS`).
