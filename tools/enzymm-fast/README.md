# enzymm-fast

Pure Rust + C + CUDA rewrite of **EnzyMM 0.3.1** (3D geometric M-CSA catalytic motif matching via Jess-style template search and Kabsch superposition).

## Verified Gains and Parity

Measured on 165–825 public PDB/AlphaFold DB structures searched against all `6,778` active M-CSA catalytic templates (`1,118,370` structure-template pairs on 165 structures) vs upstream EnzyMM 0.3.1 (`0.42 struct/s` 1t, `6.15 struct/s` 64t on Dual AMD EPYC 7452):

```text
Backend / Hardware                    Corpus       Time (s)       Throughput              vs Ref 1t  vs Ref 64t  Peak VRAM  Parity vs Ref
------------------------------------  -----------  -------------  ----------------------  ---------  ----------  ---------  ----------------------------
CUDA 13 (NVIDIA H200 sm_90)           825 structs   2.99 s kern   276.0 struct/s (1.87M/s) 655.6x     44.9x      3.64 GiB   2,055/2,055 (100.00% exact)
CUDA 13 (NVIDIA H200 sm_90)           165 structs   0.66 s kern   251.0 struct/s (1.70M/s) 596.0x     40.8x      1.56 GiB   411/411 (0.000000 A/logE/deg)
CUDA 12 (NVIDIA A40 sm_86)            165 structs   1.01 s kern   164.0 struct/s (1.11M/s) 389.3x     26.7x      -          411/411 bit-exact vs H200/CPU
CPU EPYC AVX2+FMA (64t, .ezm pack)    165 structs   1.31 s wall   126.0 struct/s (0.85M/s) 299.7x     20.5x      0.00 GiB   411/411 bit-exact
CPU EPYC AVX2+FMA (64t, raw PDB dir)  165 structs   1.95 s wall    84.5 struct/s (0.57M/s) 201.0x     13.7x      0.00 GiB   411/411 bit-exact
CPU EPYC AVX2+FMA (1t)                165 structs  17.0  s wall     9.7 struct/s            23.1x      1.58x     0.00 GiB   411/411 bit-exact
Reference EnzyMM 0.3.1 (64t)          165 structs  26.81 s wall     6.15 struct/s           14.6x      1.00x     0.00 GiB   411 hits (baseline)
Reference EnzyMM 0.3.1 (1t)           165 structs 392.49 s wall     0.42 struct/s            1.0x      0.07x     0.00 GiB   411 hits (baseline)
```

*(Note: `1.87M/s` denotes structure-template queries per second. GPU kernel times exclude ~1–3s cold CUDA init + PDB parse on small batches.)*

- **Why**: Proteome-scale catalytic site calling in EnzyMM/PyJess is limited by Python startup, per-template file I/O, and unvectorized geometric subgraph search.
- **How**: Binary `.ezm` template pack, cache-blocked SIMD distance-matrix screening (`AVX-512F`/`AVX2`), exact Jacobi-SVD Kabsch superposition, and GPU warp-parallel geometric matching.
- **How I read this**: Single-core `enzymm-fast` beats 64-core reference EnzyMM (`1.58x`), 64-core CPU hits `300x` vs 1t (`126 struct/s`), and H200 reaches `276 struct/s` (`656x`) with `0.000000 A` RMSD, `0.000000` `log_evalue`, and `0.000000 deg` orientation drift.
- **Conclusion**: `enzymm-fast` is `100.0000%` bit-exact across CUDA 13, CUDA 12, AVX-512, and AVX2 with up to `656x` speedup.
- **Recommendation**: Use `--device auto` (or `--device cpu` for `<200`-structure interactive runs to skip ~1 s cold CUDA init).

## Requirements

- **OS / Architecture**: Linux `x86_64`
- **Build**: Rust `>= 1.75`, C compiler (`gcc`/`clang`), optional CUDA Toolkit `12.x`/`13.x` (`nvcc`)
- **Runtime (Zero External Links)**: `ldd` links ONLY `libc`, `libm`, `libgcc_s`; optional NVIDIA driver (`sm_75..sm_120`, CUDA 12/13 via `dlopen`)
- **Memory**: `~1.56–3.64 GiB` GPU VRAM, `~256 MB` host RAM
- **Upstream Data**: Upstream EnzyMM M-CSA template directory (`jess_templates_20230210` + `data/logistic_regression_models.json`, packed once with `enzymm-fast --build-pack` into `~12 MB` `.ezm` binary)

## Standalone Build

```bash
# 1. Build CPU + C SIMD binary and C ABI shared library
cargo build --release

# 2. Optional: build CUDA shared library (requires nvcc on PATH)
nvcc -O3 --shared -Xcompiler -fPIC \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -I csrc csrc/enzymm_cuda.cu -o target/release/libenzymm_cuda.so
```

## Template Pack Setup

```bash
./target/release/enzymm-fast \
  --build-pack ~/.cache/fastbio/enzymm-fast/mcsa_templates.ezm \
  -t /path/to/EnzyMM/enzymm/jess_templates_20230210
```

## Usage

```bash
# Auto GPU/CPU catalytic motif search (.pdb, .pdb.gz, .cif, .cif.gz)
./target/release/enzymm-fast -i structure.pdb -o matches.tsv
./target/release/enzymm-fast -l structures.list -j 64 --device cpu -o matches.tsv

# Pocket-gated search (P2Rank / prank-rs CSV)
./target/release/enzymm-fast -i structure.pdb --pockets structure_predictions.csv \
  --min-pocket-residues 2 -o matches.tsv
```

Python wrapper: `python/enzymm_fast/`. C header: `include/enzymm_fast.h`.

## Verification

```bash
cargo test
ldd target/release/enzymm-fast
```
