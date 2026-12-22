# canya-fast

> **Original Tool:** [CANYA](https://github.com/lehner-lab/canya) · **Original Authors:** Mike Thompson, Ben Lehner, Benedetta Bolognesi et al. (CRG)
> **Paper:** [bioRxiv 2024](https://www.biorxiv.org/content/10.1101/2024.07.13.603366v2) · **Upstream License:** `MIT`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Vectorized ASCII lookup-table one-hot window encoding (`10,000`-window streaming batches) matching upstream float64 encoding and zero-padding exactly while skipping pandas overhead.

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | N/A (CPU TensorFlow model) | N/A | N/A | N/A |
| **CPU** (4 cores, 250 enzymes / 104,623 windows) | **3.1×** | `28 s → 9 s` median | `449 MiB` RSS (`0.00 GiB` VRAM) | Exact float64 window parity |
| **CPU** (`--cpu --threads 16`, EPYC 7452, 100 enzymes, mean 457 aa) | Multithreaded TF (`19.4 seq/s`) | `5.15 s` total (`51.5 ms/seq`) | `436 MiB` RSS (`0.00 GiB` VRAM) | Bit-exact (`0.00e+00` med/max & hotspot vs ref) |

## Drop-In Usage

```bash
python3 tools/canya-fast/canya_run.py --fasta enzymes.faa --out canya.tsv
```

## Requirements & Notes

Requires `numpy`, `tensorflow`, and the upstream `canya` package.
