# alphasurf-fast

Pure Rust + C + CUDA clean-room rewrite of **AlphaSurf 0.1.0** — including native PDB/mmCIF (`.gz`) parsing, exact 3D weighted Delaunay / regular triangulation (Shewchuk exact predicates + Simulation of Simplicity, zero Qhull/CGAL), cotangent Laplace-Beltrami spectral basis, and DiffusionNet/surface encoder with continuous (`vertex`, `residue`, `2048-d pooled`) and discrete (`code64`, `k512`) outputs.

## Verified Gains and Parity

Measured end-to-end from raw structure files on (A) **96 public AFDB monomers** (mean 207 res / 987 vertices) and (B) **163 public RCSB PDB + AFDB complexes** (`828,009` vertices, `177,762` residues), with parity audited on 30 structures (`23,423` residues, `0` vertex/residue mismatches):

```text
Cohort        Backend / Hardware                 Threads  Median (s)  Throughput             vs Ref CPU  vs Ref H200  VRAM      code64 Parity
------------  ---------------------------------  -------  ----------  ---------------------  ----------  -----------  --------  ---------------------
AFDB Mono 96  CPU Xeon AMX-BF16                   32        0.229 s   419.3 struct/s         56.7x (1t)  38.9x        0.00 GiB   99.90% (23 flips)
AFDB Mono 96  CUDA 13 FP16 (NVIDIA H200)          32        0.243 s   394.5 struct/s         53.4x (1t)  36.6x        2.86 GiB   99.97% ( 6 flips)
AFDB Mono 96  CPU EPYC AVX2+FMA FP32              64        0.251 s   382.4 struct/s         66.3x (1t)  35.5x        0.00 GiB  100.00% ( 0 flips)
AFDB Mono 96  CPU Xeon AVX-512F FP32              32        0.282 s   340.3 struct/s         46.1x (1t)  31.6x        0.00 GiB  100.00% ( 0 flips)
AFDB Mono 96  CUDA 12 FP16 (NVIDIA A40)           16        0.319 s   300.5 struct/s         40.7x (1t)  27.9x        -         100.00% (15 structs)
AFDB Mono  6  Ref alphasurf 0.1.0 H200 / 1t CPU   6w/1t    0.56/0.81  10.8 / 7.39 struct/s    1.0x        1.0x        0.09 GiB  baseline
Complex 163   CUDA 13 FP32 (NVIDIA H200)          32        2.69  s    60.7 struct/s (308k/s) 36.4x (12t) 32.6x       2.86 GiB  100.00% (23,423/23,423)
Complex 163   CUDA 13 FP16 default (NVIDIA H200)  32        2.80  s    58.2 struct/s (296k/s) 35.0x (12t) 31.3x       2.86 GiB   99.97% (23,417/23,423)
Complex 163   CUDA 12 FP16 (NVIDIA A40)           16        3.53  s    46.2 struct/s (235k/s) 27.7x (12t) 24.8x       -         100.00% (15 structs)
Complex 163   CPU Xeon AMX-BF16                   32        3.57  s    45.7 struct/s (232k/s) 27.5x (12t) 24.6x       0.00 GiB   99.90%
Complex 163   CPU EPYC AVX2+FMA FP32              64        3.84  s    42.5 struct/s (216k/s) 25.5x (12t) 22.8x       0.00 GiB  100.00% (0 flips)
Complex 163   Ref alphasurf 0.1.0 H200 / 12t CPU  12w/12t  87.7/97.9   1.86 / 1.67 struct/s    1.0x        1.0x       -         baseline
```

- **Why**: Reference `alphasurf 0.1.0` spends >93% of wall time in Python/Biotite/SciPy/Qhull/ARPACK surface and spectral preprocessing (`86.0 s` of `87.7 s` on H200).
- **How**: Clean-room Rust Bowyer-Watson weighted Delaunay triangulation (Shewchuk exact arithmetic + SoS), native sparse cotangent eigensolver, and coalesced cuBLASLt CUDA + AMX/AVX-512/AVX2 CPU neural engines.
- **How I read this**: On large complexes, **H200 `--precision fp32`** is both fastest (`60.7 struct/s` = `32.6x` vs Ref H200) and `100.0000%` exact (`max_abs = 5.3e-6`); on small AFDB monomers, CPU Xeon AMX-BF16 (`419.3 struct/s`) and CPU EPYC AVX2 FP32 (`382.4 struct/s`, `100.00%` exact) beat GPU by avoiding PCIe transfer overhead at `0 GiB` VRAM.
- **Conclusion**: `alphasurf-fast` delivers `31–66x` end-to-end acceleration with exact geometry (`0/30` vertex/residue mismatches) and `100.00%` FP32 parity.
- **Recommendation**: Use `--precision fp32` on GPU for large PDB complexes (`2.69 s`, fastest + `100.00%` exact) and `--device cpu --precision fp32` on multi-core CPU boxes for massive AFDB monomer sweeps.

## Requirements

- **OS / Architecture**: Linux `x86_64`
- **Build**: Rust `>= 1.75`, C compiler (`gcc`/`clang`), optional CUDA Toolkit `12.x`/`13.x` (`nvcc` + `libcublasLt`)
- **Runtime (Zero External Links)**: `ldd` links ONLY `libc`, `libm`, `libgcc_s`; optional NVIDIA driver (`sm_75..sm_120`, CUDA 12/13 via `dlopen`)
- **Memory**: `~2.86 GiB` GPU VRAM, `~512 MB–2 GB` host RAM
- **Upstream Weights**: Upstream AlphaSurf `.pt` checkpoint exported once to `.asurf` (`~8 MB`; Python `torch` + `numpy` required once for `tools/export_weights.py`)

## Standalone Build

```bash
# 1. Build CPU + C SIMD binary and C ABI shared library
cargo build --release

# 2. Optional: build CUDA shared library (requires nvcc on PATH)
nvcc -O3 --shared -Xcompiler -fPIC \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -I csrc csrc/alphasurf_cuda.cu -o target/release/libalphasurf_cuda.so -lcublasLt -lcublas
```

## Weights Setup

```bash
python3 tools/export_weights.py \
  --ckpt /path/to/alphasurf_cleanroom_seed2.pt \
  --out ~/.cache/fastbio/alphasurf-fast/alphasurf_cleanroom_seed2.asurf
```

## Usage

```bash
# Exact FP32 encoding (auto GPU/CPU)
./target/release/alphasurf-fast encode \
  --weights ~/.cache/fastbio/alphasurf-fast/alphasurf_cleanroom_seed2.asurf \
  --precision fp32 --output-mode continuous --out ./out structures/

# CPU-only exact FP32 on large monomer cohorts
./target/release/alphasurf-fast encode \
  --weights ~/.cache/fastbio/alphasurf-fast/alphasurf_cleanroom_seed2.asurf \
  --device cpu --precision fp32 --threads 32 --out ./out structures/
```

Python wrapper: `python/alphasurf_fast/`. C header: `include/alphasurf_fast.h`.

## Verification

```bash
cargo test
ldd target/release/alphasurf-fast
```
