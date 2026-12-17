# fastbio

**AI accelerated evolution of AI tools for Bio (all CUDA, Rust, kernels)** — a collection of pure **Rust + C + CUDA** rewrites of widely used open-science bioinformatics and protein ML tools, engineered for **35x–656x speedups**, **exact numerical parity**, **zero external runtime dependencies**, and seamless **GPU-to-CPU auto-fallback**.

## Tool Catalog

| Tool | Upstream Target | Peak Verified Speedup | Exact Parity (Strict Mode) | Default Mode Parity | Docs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`slae-fast`** | SLAE local atomic structure encoder | 100x+ GPU / AMX-BF16 CPU | `100.00%` `code64`, `max_abs = 2.4e-5` (`fp32`) | GPU `fp16`: `100.00%` `code64` (`0/1,241` flips) | [README](tools/slae-fast/README.md) |
| **`catapro-fast`** | ProtT5-XL + MolT5 + MACCS-167 + 10-fold CataPro | `88.4x` H200 GPU (`385.5 pairs/s`), `461–3,537x` CPU | `r = 1.00000000`, `max_abs = 2.50e-6` (`fp32`) | GPU `fp16` cached: `r = 0.99999996` (`4.19e-4`) | [README](tools/catapro-fast/README.md) |
| **`enzymm-fast`** | EnzyMM 0.3.1 M-CSA 3D catalytic motif matcher | `656x` H200 (`276 struct/s`), `300x` CPU AVX2 | `411/411` (`100.0000%`), `0.000000 A/logE/deg` | Default is `100.0000%` bit-exact GPU == CPU | [README](tools/enzymm-fast/README.md) |
| **`plmc-cuda`** | PLMC Potts-model L-BFGS coevolution | `321x` FP64 / `491x` FP32 H200 (`67–102x` vs 16t) | `100.0%` top-L, `ec_r = 1.00000000`, byte-exact `.params` | Default `fp64` is `100.0000%` exact | [README](tools/plmc-cuda/README.md) |
| **`alphasurf-fast`** | AlphaSurf 0.1.0 geometric + spectral + neural encoder | `36.4x` complexes / `56.7–66.3x` AFDB monomers | `23,423/23,423` (`100.0000%`) `code64` (`fp32`) | GPU `fp16`: `99.9744%` `code64` (`6/23,423` flips) | [README](tools/alphasurf-fast/README.md) |

## Design Principles

1. **Zero-Python, Zero-External-Link Binaries**: Every CLI and shared library links only `libc`, `libm`, and `libgcc_s` (`ldd`). No Conda/PyTorch/SciPy/Qhull/RDKit runtime required.
2. **Seamless `--device auto` GPU-to-CPU Fallback**: Each tool dynamically loads its CUDA 13 or CUDA 12 backend (`sm_75..sm_120`) via `dlopen` when a compatible GPU is present, and automatically falls back to multithreaded CPU SIMD (`AMX-BF16 -> AVX-512-BF16 -> OpenBLAS/AVX-512F -> AVX2+FMA`) on CPU-only nodes.
3. **Numerical Parity First**: Every tool is validated against its upstream reference implementation across public PDB, AlphaFold DB, Rfam, OpenProteinSet, M-CSA, and BRENDA/SABIO-RK cohorts, with a strict `--precision fp32` (or default `fp64` / exact geometric) path for `100.00%` parity.
4. **No Redistributed Weights**: Model checkpoints and databases are exported locally from their original upstream sources using the included `tools/export_weights.py` / `pack` utilities. See [NOTICE.md](NOTICE.md).

## Quickstart

### Build All Tools

```bash
./scripts/build_all.sh
```

Release binaries (and optional `lib*_cuda.so` libraries if `nvcc` is on `PATH`) are placed in `dist/bin/`.

### Run Unit Tests

```bash
for dir in tools/*; do
  (cd "$dir" && cargo test)
done
```

### Public Hygiene Check

```bash
./scripts/check_public_hygiene.sh
```

## License & Attribution

The rewrite code in this repository is licensed under the [MIT License](LICENSE). Upstream models, algorithms, datasets, and weights remain subject to their original licenses; see [NOTICE.md](NOTICE.md).
