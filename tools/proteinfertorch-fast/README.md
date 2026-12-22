# proteinfertorch-fast

> **Original Tool:** [ProteInferTorch / ProteInfer](https://github.com/samirchar/proteinfertorch) · **Original Authors:** Samir Char (ProteInferTorch); Theo Sanderson, Maxwell L. Bileschi, David Belanger & Lucy J. Colwell (Google Research)
> **Paper:** [eLife 2023 / Zenodo 2024](https://doi.org/10.7554/eLife.80942) · **Upstream License:** `Apache-2.0`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Self-contained `FastProteInfer` EC predictor with direct safetensors mmap loading (`16×` faster startup), 6 minimal in-place padding masks (bit-exact `0.00e+00`), precomputed FP16 one-hot LUT, and length-sorted token-budgeted batching.

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4 / L40, 250–300 enzymes) | **3–5×** e2e (`16×` startup `24.3 → 1.5 s`) | `5.13 s` warm L4 / `5.30 s` L40 (`108 seq/s`) | `0.76 GiB` peak VRAM | Bit-exact (`0.00e+00` max diff) |
| **CPU** (`--cpu` fallback) | Fallback verified | `n/r` | `0.00 GiB` VRAM | Bit-exact FP32 |

## Drop-In Usage

```bash
PROTEINFER_ROOT=/path/to/proteinfertorch python3 tools/proteinfertorch-fast/proteinfertorch_ec_fast.py \
  --input enzymes.faa --weights-dir /path/to/ec-snapshot --out-tsv ec_results.tsv
# Or via wrappers/proteinfertorch
```

## Requirements & Notes

Requires `torch`, `safetensors`, `numpy`, and upstream ProteInferTorch vocab/parenthood/weights files (`PROTEINFER_ROOT`).
