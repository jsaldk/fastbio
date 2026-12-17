# slae-fast

Pure Rust + C + CUDA rewrite of the **SLAE** (Structure-based Local Atomic Environment) protein encoder, supporting both **continuous** (`atom`, `residue`, `protein` in `fp32`/`bf16`/`fp16`) and **discrete** (`code64`, `k512`, or custom `.npy` codebooks) outputs across CUDA GPUs and CPU-only nodes.

## Highlights

- **Zero external runtime links**: `ldd` on `slae-fast` and `libslae_fast.so` links only `libc`, `libm`, and `libgcc_s`.
- **Automatic GPU -> CPU dispatch (`--device auto`)**: Loads `libslae_cuda.so` / `libslae_cuda_cu12.so` (`sm_75..sm_120`) via `dlopen` when a CUDA GPU is available; otherwise falls back cleanly to multithreaded CPU (`AMX-BF16 -> AVX-512-BF16 -> OpenBLAS FP32 -> AVX-512F/AVX2 FP32`).
- **Exact parity**:
  - GPU default `fp16` (with automatic TF32/FP32 clash retry): `100.00%` exact `code64` (`0/1,241` flips, `min_cos = 0.9999997`).
  - GPU/CPU `--precision fp32`: `100.00%` exact (`max_abs = 2.4e-5`).
  - CPU auto `AMX-BF16`: `99.92%` (`1/1,241` flip at `r=6.0`, `100.00%` at `r=8.0`).

## Build

```bash
cargo build --release
```

To build the optional CUDA backend (`libslae_cuda.so`), run `../../scripts/build_all.sh` with `nvcc` on `PATH`.

## Export Weights

Export an upstream SLAE checkpoint (`.ckpt`) into the binary `.slae` format:

```bash
python3 tools/export_weights.py --ckpt /path/to/slae.ckpt --slae-src /path/to/SLAE/src --out ~/.cache/fastbio/slae-fast/autoencoder.slae
```

## Usage

```bash
# Auto GPU/CPU continuous BF16 embeddings
slae-fast encode --weights ~/.cache/fastbio/slae-fast/autoencoder.slae \
  --output-mode continuous --out-dtype bf16 --out ./out structures/*.pdb

# Discrete codebook tokens (MmapResidueIndex)
slae-fast encode --weights ~/.cache/fastbio/slae-fast/autoencoder.slae \
  --codebook /path/to/codebook_k64 --output-mode discrete --format mmap \
  --out ./out_code64 structures/

# Strict FP32 on CPU
slae-fast encode --weights ~/.cache/fastbio/slae-fast/autoencoder.slae \
  --device cpu --precision fp32 --out ./out_fp32 structures/*.pdb
```
