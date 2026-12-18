# squidly-fast

Standalone native Rust + C + dual CUDA 13/12 (`dlopen`) inference engine for **ESM2-3B** (`esm2_t36_3B_UR50D`, reusable `--embed-only` core) and the **Squidly 3B** 5-model `ContrastiveModel` + 2-layer BiLSTM `ProteinLSTM` catalytic-residue ensemble.

## Highlights

- **Zero external runtime `ldd` dependencies** on `bin/squidly-fast` (`linux-vdso`, `libm`, `libgcc_s`, `libc`, `ld-linux` only).
- **Dual CUDA 13.2 / 12.8 `dlopen`**: ships `bin/libsquidly_cuda_cu13.so` (`sm_75..sm_120`) and `bin/libsquidly_cuda_cu12.so` (`sm_75..sm_90`) alongside the binary, with automatic fallback to pure Rust + C AVX2/FMA (+ optional `dlopen` OpenBLAS) CPU execution (`--device auto|cuda|cpu`).
- **Native Blackwell `sm_120` (RTX 5090) support in `6.16 GiB` peak VRAM** (vs upstream Squidly's ~25 GiB VRAM and `sm_120` PyTorch crash).
- **Reusable ESM2-3B core**: `--embed-only` writes per-residue 2560-D FP32 embeddings (`<cls>`/`<eos>` stripped) at **20,190 res/s** (**52.4 seq/s**) on RTX 5090.
- **Strict numerical parity** vs untouched upstream Squidly:
  - 4/4 exact catalytic residue call agreement on `example.fasta` (`A0A009IHW8` -> `207`, `A0A023I7E1` -> `499|577|581`, `A0A024SC78` -> `163|215|228`, `A0A059TC02` -> `160`).
  - Overall per-residue probability Pearson **`r = 0.99999985`**, `max_abs_diff = 1.22e-3` (FP16 ESM2-3B -> FP32 heads), and `max_abs_diff = 2.06e-6` for FP32 heads vs PyTorch on identical embeddings.

## Usage

```bash
# Default catalytic residue prediction (TSV to stdout or -o file)
squidly-fast -i enzymes.fasta -o predictions.tsv

# Full per-residue probabilities & ensemble variances (JSON)
squidly-fast -i enzymes.fasta -o predictions.json --format json --per-residue

# Reusable ESM2-3B per-residue 2560-D embeddings only
squidly-fast -i enzymes.fasta -o embeddings.bin --embed-only

# Explicit device / precision / batch size
squidly-fast -i enzymes.fasta -o out.tsv --device cuda --precision fp16 --max-tokens 4096 --threads 8
```

## Weight Export

Weights are not committed to git. Export locally from upstream checkpoints with:

```bash
python tools/export_weights.py \
  --esm2-ckpt ~/.cache/torch/hub/checkpoints/esm2_t36_3B_UR50D.pt \
  --squidly-dir /path/to/squidly/models/3B \
  --out-dir ~/.cache/fastbio/squidly-fast
```

## Benchmarks on RTX 5090 (`sm_120`, `md_fill`)

| Workload | Sequences | Residues | ESM2-3B Time | ESM2-3B Throughput | End-to-End Time (1 CPU core heads) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `example.fasta` | 4 | 1,646 | 0.271 s | 6,073 res/s | 4.794 s | 6.16 GiB |
| `bench20.fasta` | 20 | 7,819 | 0.575 s | 13,590 res/s | 18.324 s | 6.16 GiB |
| `bench100.fasta` | 100 | 38,555 | 1.918 s | 20,097 res/s | 89.385 s | 6.16 GiB |
| `bench100 --embed-only` | 100 | 38,555 | 1.910 s | 20,190 res/s | 1.910 s (compute) | 6.16 GiB |

## License

MIT (`LICENSE`). See `NOTICE.md` for upstream ESM2 and Squidly licenses and citations.
