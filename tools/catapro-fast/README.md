# catapro-fast

Pure Rust + C + CUDA rewrite combining **ProtT5-XL-UniRef50**, **MolT5-base**, a pure-Rust **MACCS-167** SMILES fingerprint engine, and the **10-fold CataPro** kinetic ensemble (`kcat`, `Km`, `kcat/Km`) in one native binary.

## Verified Gains and Parity

Measured on public BRENDA/SABIO-RK enzyme-substrate pairs against upstream PyTorch/HuggingFace/RDKit CataPro (H200 GPU `3.4–4.4 pairs/s`, Xeon 16t CPU `0.84 pairs/s`, EPYC 32t CPU `0.11 pairs/s`):

```text
Backend / Hardware                    Corpus       Median (s)  Throughput           vs Ref GPU  vs Ref CPU   Peak VRAM  Parity vs Ref
------------------------------------  -----------  ----------  -------------------  ----------  -----------  ---------  ------------------------
CUDA FP16 default (NVIDIA H200)       1,024 pairs    2.656 s   385.5 pairs/s        88.4x       461-3,537x   3.55 GB    r=0.99999996 (4.19e-4)
CUDA BF16 (NVIDIA H200)               1,024 pairs    2.704 s   378.6 pairs/s        86.8x       452-3,473x   3.55 GB    r=0.99999819 (3.98e-3)
CUDA FP16 zero-cache (NVIDIA H200)      256 pairs    0.840 s   304.6 pairs/s        69.9x       364-2,794x   3.55 GB    r=0.99999946 (1.18e-3)
CUDA FP32 (NVIDIA H200)                  64 pairs    -         exact reference      -           -            -          r=1.00000000 (2.50e-6)
CUDA 12 FP16 (NVIDIA A40 sm_86)          64 pairs    0.779 s    82.2 pairs/s        42.0x*       98-754x     2.95 GB    r=0.99999998 (2.70e-4)
CPU Xeon AMX-BF16 (32t)                  64 pairs   10.521 s     6.1 pairs/s         1.8x       7.3-56x      0.00 GB    r=0.99999938 (8.42e-4)
CPU OpenBLAS FP32 (64t)                  64 pairs   25.789 s     2.5 pairs/s         0.7x       3.0-23x      0.00 GB    r=1.00000000 (1.86e-6)
CPU EPYC AVX2 FP32 (64t)                 64 pairs   90.591 s     0.7 pairs/s         0.2x       6.2x (EPYC)  0.00 GB    r=1.00000000 (1.86e-6)
Reference CataPro PyTorch GPU (H200)    256 pairs   58.725 s     4.4 pairs/s         1.0x       5.2-40x      5.10 GB    baseline
Reference CataPro PyTorch CPU (16t)       5 pairs    5.971 s     0.84 pairs/s        0.2x       1.0x (Xeon)  0.00 GB    baseline
```

*\*A40 `42.0x` is matched against Reference CataPro measured on the same A40 (`1.96 pairs/s`).*

Standalone **ProtT5-XL** (`catapro-fast embed`, 128 public BRENDA enzymes, 54,320 residues, NVIDIA H200):
- **`160.8 seq/s` cold / `214.6 seq/s` warm** (`68,223 res/s`, `6.3–8.3x` vs HuggingFace FP32 bs=1 `25.7 seq/s`, `2.4–3.1x` vs batched HF FP16 bs=16 `68.4 seq/s`; `min_cos = 0.99999998`).
- Pure-Rust **MACCS-167** vs RDKit: `99.9700%` bit accuracy across all `4,468` BRENDA/SABIO-RK SMILES (`4,424/4,468` exact; `100.0%` on benchmark pairs).

- **Why**: Running ProtT5-XL + MolT5 + RDKit + 10-fold CataPro in Python is bottlenecked by framework overhead, un-fused T5 attention, and repeated per-pair substrate encoding.
- **How**: Single-binary fused T5 CUDA Graph + Flash-style attention kernels, binary `CSUB` substrate cache with live zero-cache MolT5 + pure-Rust MACCS-167 fallback, and AMX-BF16/AVX-512/AVX2 CPU backends.
- **How I read this**: H200 reaches `385.5 pairs/s` (`88.4x` vs Ref H200 GPU, `461–3,537x` vs Ref CPU) at `r = 0.99999996`, and Xeon 32t CPU AMX-BF16 (`6.1 pairs/s`, `0 GB` VRAM) beats PyTorch CataPro on an H200 GPU (`3.4–4.4 pairs/s`).
- **Conclusion**: `catapro-fast` unlocks million-scale enzyme kinetics screening and standalone ProtT5-XL embedding in a single zero-dep binary.
- **Recommendation**: Use default GPU `fp16` for bulk screening (`r=0.99999996`) and `--precision fp32` when `2.5e-6` exact float32 parity is required.

## Requirements

- **OS / Architecture**: Linux `x86_64`
- **Build**: Rust `>= 1.75`, C compiler (`gcc`/`clang`), optional CUDA Toolkit `12.x`/`13.x` (`nvcc` + `libcublasLt`)
- **Runtime (Zero External Links)**: `ldd` links ONLY `libc`, `libm`, `libgcc_s`; optional NVIDIA driver (`sm_75..sm_120`, CUDA 12/13 via `dlopen`); optional `libopenblas.so.0` via `dlopen`
- **Memory**: `~3.55 GB` GPU VRAM (H200) / `~2.95 GB` (A40), `~4 GB` host RAM
- **Upstream Weights**: `Rostlab/prot_t5_xl_half_uniref50-enc`, `laituan245/molt5-base-smiles2caption`, and upstream `CataPro/models` (~3.0 GB exported; Python `torch` + `transformers` + `rdkit` required once for `tools/export_weights.py` / `tools/build_substrate_cache.py`)

## Standalone Build

```bash
# 1. Build CPU + C SIMD binary
cargo build --release

# 2. Optional: build CUDA shared library (requires nvcc on PATH)
nvcc -O3 --shared -Xcompiler -fPIC \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -I csrc csrc/catapro_cuda.cu -o target/release/libcatapro_cuda.so -lcublasLt -lcublas
```

## Weights Setup

```bash
python3 tools/export_weights.py \
  --prott5-dir /path/to/prot_t5_xl_half_uniref50-enc \
  --molt5-dir /path/to/molt5-base-smiles2caption \
  --catapro-models /path/to/CataPro/models \
  --out-dir ~/.cache/fastbio/catapro-fast
```

## Usage

```bash
# Predict kcat / Km / kcat_Km (auto GPU/CPU)
./target/release/catapro-fast predict \
  --weights-dir ~/.cache/fastbio/catapro-fast -i pairs.csv -o preds.csv

# Strict FP32 parity or live zero-cache SMILES
./target/release/catapro-fast predict \
  --weights-dir ~/.cache/fastbio/catapro-fast --precision fp32 --no-substrate-cache \
  -i pairs.csv -o preds_fp32.csv

# Standalone ProtT5-XL embeddings
./target/release/catapro-fast embed \
  --weights-dir ~/.cache/fastbio/catapro-fast -i enzymes.fasta -o prott5.npy
```

C header: `include/catapro_fast.h`.

## Verification

```bash
cargo test
ldd target/release/catapro-fast
```
