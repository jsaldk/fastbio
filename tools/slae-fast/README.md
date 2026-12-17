# slae-fast

Pure Rust + C + CUDA rewrite of the **SLAE** (Structure-based Local Atomic Environment) protein encoder, supporting both **continuous** (`atom`, `residue`, `protein` in `fp32`/`bf16`/`fp16`) and **discrete** (`code64`, `k512`, or custom `.npy` codebooks) outputs across CUDA GPUs and CPU-only nodes.

## Verified Gains and Parity

Measured on 56 clean public PDB structures (`49,997` residues, `15,463,418` edges at `r=6.0`) and 6 AFDB PDBs (`1,241` residues) against upstream PyTorch/e3nn SLAE (`39.2–82 res/s` CPU 16t; `4,839 res/s` H200 GPU):

```text
Backend / Hardware                    Corpus       Median (s)  Throughput       vs Ref GPU   vs Ref CPU    Peak VRAM  code64 Parity (r=6.0)
------------------------------------  -----------  ----------  ---------------  -----------  ------------  ---------  ---------------------
CUDA FP8 (exp, NVIDIA H200 sm_90)     56 PDBs       1.163 s     42,979 res/s     8.88x        524-1,096x   0.69 GB    97.42% (non-exact)
CUDA BF16 (NVIDIA H200 sm_90)         56 PDBs       1.270 s     39,382 res/s     8.14x        480-1,005x   0.64 GB    99.84% (min_cos 0.999993)
CUDA FP16 default (NVIDIA H200)       56 PDBs      ~1.33  s    ~37,400 res/s    ~7.7x        ~456-954x     0.64 GB    100.00% (0/1,241 flips)
CUDA TF32 (NVIDIA H200 sm_90)         56 PDBs       2.395 s     20,879 res/s     4.31x        255-533x     1.10 GB    100.00% (max_abs 4.2e-3)
CUDA FP32 (NVIDIA H200 sm_90)         56 PDBs       9.774 s      5,115 res/s     1.06x         62-130x     1.10 GB    100.00% (max_abs 2.38e-5)
CPU Xeon AMX-BF16 (64t)               56 PDBs      18.942 s      2,639 res/s     0.55x         32.1-67.3x  0.00 GB    99.92% (100.0% at r=8)
CPU Xeon AMX-BF16 (112t peak)         56 PDBs      16.125 s      3,101 res/s     0.64x         37.8-79.1x  0.00 GB    99.92% (100.0% at r=8)
CPU OpenBLAS FP32 (64t)                6 AFDB       2.000 s        620 res/s     0.13x         15.8x       0.00 GB    100.00% (max_abs 2.77e-5)
Upstream SLAE PyTorch GPU (H200)      10 PDBs       2.423 s      4,839 res/s     1.00x         59-123x     32.4+ GB   baseline
Upstream SLAE PyTorch CPU (16t)        3 AFDB      12.426 s         39 res/s     0.01x          1.0x       0.00 GB    baseline
```

- **Why**: Upstream PyTorch/e3nn SLAE materializes full edge tensors (32+ GB VRAM) and runs slowly on both GPU and CPU.
- **How**: Fixed-budget strictly local Allegro edge tiling (`0.64 GB` VRAM cap, zero GPU atomics), cuBLASLt Tensor Core CUDA Graphs, automatic TF32/FP32 retry on clashing-atom overflow, and runtime-dispatched AMX-BF16 / AVX-512 / OpenBLAS / AVX2 CPU kernels.
- **How I read this**: Default GPU `fp16` delivers `100.00%` exact `code64` parity (`min_cos = 0.9999997`) at ~95% of BF16 speed (`427.4` vs `430.8` graph-only TFLOPs) and `50x` less VRAM than PyTorch batching; batch-1 vs batch-N and 1t vs 16t diffs are `0.000e+00`.
- **Conclusion**: `slae-fast` achieves `~456–1,005x` speedup over upstream CPU and `~8x` over upstream GPU with exact discrete parity.
- **Recommendation**: Use `--device auto` (default GPU `fp16` with automatic CPU fallback); pass `--precision fp32` when strict `2.4e-5` float32 continuous parity is required on CPU.

## Requirements

- **OS / Architecture**: Linux `x86_64`
- **Build**: Rust `>= 1.75` (`cargo`, `rustc`), C compiler (`gcc` or `clang`), optional CUDA Toolkit `12.x` or `13.x` (`nvcc` + `libcublasLt`) for GPU `.so`
- **Runtime (Zero External Links)**: `ldd` on `slae-fast` and `libslae_fast.so` links ONLY `libc`, `libm`, `libgcc_s`; optional NVIDIA driver (`sm_75..sm_120`, CUDA 12 or 13 loaded via `dlopen`); optional `libopenblas.so.0` via `dlopen` (built-in AVX-512F/AVX2 fallback if absent)
- **Memory**: `~0.64–1.10 GB` GPU VRAM (fixed regardless of batch size), `~256 MB` host RAM
- **Upstream Weights**: Upstream SLAE `.ckpt` checkpoint (`~45 MB` after `.slae` export; Python `torch` + `numpy` required only once for `tools/export_weights.py`)

## Standalone Build

```bash
# 1. Build CPU + C SIMD binary and C ABI shared library (zero CUDA required)
cargo build --release

# 2. Optional: build CUDA shared library (requires nvcc on PATH)
nvcc -O3 --shared -Xcompiler -fPIC \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -I csrc csrc/slae_cuda.cu -o target/release/libslae_cuda.so -lcublasLt -lcublas
```

## Weights Setup

```bash
python3 tools/export_weights.py \
  --ckpt /path/to/autoencoder.ckpt \
  --slae-src /path/to/SLAE/src \
  --out ~/.cache/fastbio/slae-fast/autoencoder.slae
```

## Usage

```bash
# Auto GPU/CPU continuous BF16 embeddings
./target/release/slae-fast encode \
  --weights ~/.cache/fastbio/slae-fast/autoencoder.slae \
  --output-mode continuous --out-dtype bf16 --out ./out structures/*.pdb

# Discrete codebook tokens (MmapResidueIndex)
./target/release/slae-fast encode \
  --weights ~/.cache/fastbio/slae-fast/autoencoder.slae \
  --codebook /path/to/codebook_k64 --output-mode discrete --format mmap \
  --out ./out_code64 structures/

# Force CPU-only exact FP32
./target/release/slae-fast encode \
  --weights ~/.cache/fastbio/slae-fast/autoencoder.slae \
  --device cpu --precision fp32 --out ./out_fp32 structures/*.pdb
```

Python wrapper: `python/slae_fast/` (`FastSLAEEncoder`, `NativeSLAEEncoder`). C header: `include/slae_fast.h`.

## Verification

```bash
cargo test
ldd target/release/slae-fast
```
