# alphasurf-fast

Pure Rust + C + CUDA clean-room rewrite of **AlphaSurf 0.1.0** — including native PDB/mmCIF (`.gz`) parsing, exact 3D weighted Delaunay / regular triangulation (Shewchuk exact predicates + Simulation of Simplicity, zero Qhull/CGAL), cotangent Laplace-Beltrami spectral basis, and DiffusionNet/surface encoder with continuous (`vertex`, `residue`, `2048-d pooled`) and discrete (`code64`, `k512`) outputs.

## Highlights

- **Zero external runtime links**: `ldd` links only `libc`, `libm`, and `libgcc_s`; dual CUDA 12/13 (`sm_75..sm_120`) via `dlopen` with automatic lock-free CPU fallback (`AMX-BF16 -> AVX-512-BF16 -> AVX-512F -> AVX2+FMA -> scalar`).
- **Verified parity** (30 public PDB/AFDB/mmCIF structures = `23,423` residues, `0` vertex/residue count mismatches):
  - GPU & CPU `--precision fp32`: `23,423/23,423 (100.0000%)` `code64`, `3,201/3,201 (100.0000%)` `k512`, `pooled max_abs = 5.3e-6`, `min_cos = 1.00000000`.
  - GPU `fp16` default: `23,417/23,423 (99.9744%)` `code64`, `min_cos = 0.99999999`, `pooled max_abs = 9.26e-4`.
  - CPU `AMX-BF16`: `23,400/23,423 (99.9018%)` `code64`, `min_cos = 0.99999947`.
- **Verified speedups** (end-to-end from raw structure files):
  - Public AFDB monomers (96 structs): CPU Xeon AMX 32t `419.3 struct/s` (`56.7x` 1t / `38.9x` ref H200); H200 FP16 `394.5/s` (peak `443/s`); AMD EPYC AVX2 FP32 64t `382.4/s` (`66.3x`).
  - 163 public PDB+AFDB complexes (`828k` vertices): H200 FP32 `2.69 s` (`60.7 struct/s`, `36.4x` vs 12t CPU / `32.6x` vs ref H200).

## Build & Export Weights

```bash
cargo build --release

python3 tools/export_weights.py \
  --ckpt /path/to/alphasurf_cleanroom_seed2.pt \
  --out ~/.cache/fastbio/alphasurf-fast/alphasurf_cleanroom_seed2.asurf
```

## Usage

```bash
# Exact FP32 encoding (auto GPU/CPU)
alphasurf-fast encode --weights ~/.cache/fastbio/alphasurf-fast/alphasurf_cleanroom_seed2.asurf \
  --precision fp32 --output-mode continuous --out ./out structures/
```
