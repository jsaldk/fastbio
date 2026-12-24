# gcta-fast

Clean-room MIT-licensed drop-in replacement for GCTA v1.93.2 beta (`gcta64`), built in pure-`std` Rust (zero external crates) with runtime-dispatched C11 SIMD kernels (AVX-512 / AVX2 / scalar) and an opt-in dual CUDA 13/12 driver-API backend.

## Features

- **Unmodified GCTA CLI**: `--bfile`, `--make-grm` / `--make-grm-bin`, `--make-grm-gz`, `--grm`, `--pca [k]`, `--mlma`, `--pheno`, `--mpheno`, `--out`, `--thread-num`, `--autosome`, `--maf`, `--version`.
- **Full PLINK binary reader**: SNP-major `.bed` / `.bim` / `.fam` with 2-bit unpacking, missing-genotype handling, `--autosome` (chr 1–22), and `--maf` filtering.
- **Exact Yang 2010 GRM**: Computes `W W^T / M` with exact pairwise non-missing counts `N_ij` using compact per-individual bitsets. Binary `.grm.bin`, `.grm.N.bin`, and `.grm.id` outputs are directly compatible with stock `gcta64`. Also includes a pure-`std` RFC 1952 gzip writer for `--make-grm-gz`.
- **Bit-exact reproducibility**: Fixed chunking with 8-lane IEEE-754 `f64` dot products (no FMA contraction) guarantees SHA-256 bit-identical `.grm.bin` outputs across `--simd {auto,avx512,avx2,scalar}`, `1t` vs `16t`, and CPU vs FP64 CUDA.
- **Exact PCA & MLMA**: Pure-Rust Householder tridiagonalization + implicit QL shift eigendecomposition for `--pca` and exact eigen-rotated 1D REML + blocked GLS scan for `--mlma`.
- **Zero-dependency portability**:
  - `gcta-fast` links only against `libc.so.6`, `libm.so.6`, and `libgcc_s.so.1`.
  - Pure CPU default (`--device cpu`, `0 MiB` VRAM, zero `libcuda` dynamic-loader hits).
  - Dual CUDA libraries (`libgcta_fast_cuda.so` for CUDA 13 `sm_75..120` + `compute_120` PTX, `libgcta_fast_cuda_cu12.so` for CUDA 12 `sm_75..90` + `compute_90` PTX) use `dlopen("libcuda.so.1")` and link only against `libc.so.6` (zero `libstdc++`, zero `libcudart`).

## Extra Flags

| Flag | Values | Default | Description |
| --- | --- | --- | --- |
| `--device` | `cpu`, `gpu`, `cuda` | `cpu` | Execution backend (GPU accelerates `--make-grm` SYRK) |
| `--simd` | `auto`, `avx512`, `avx2`, `scalar` | `auto` | Runtime-dispatched CPU kernel |
| `--grm-v1-diag` | flag | enabled | Use classic `(g - 2p)^2 / (2p(1-p))` diagonal |

## Benchmarks

Whole-command wall times (including startup, I/O, and GPU host/device transfers) measured against stock GCTA v1.93.2 beta on synthetic PLINK cohorts with 1% missingness, `h^2 = 0.5`, and planted causal SNPs:

### CPU (32-core x86-64 EPYC AVX2)

| Task | Cohort | Stock (1t) | Stock (16t) | `gcta-fast` (1t) | `gcta-fast` (16t) | Speedup vs stock 1t / 16t | Peak RSS (fast 16t) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--make-grm` | N=1,000, M=20,000 | 5.56 s | 10.84 s | 1.94 s | 0.65 s | 8.6x / 16.7x | 21.0 MiB |
| `--make-grm` | N=2,000, M=50,000 | 96.86 s | 112.51 s | 18.41 s | 3.89 s | 24.9x / 28.9x | 101.0 MiB |
| `--make-grm-gz` | N=1,000, M=20,000 | — | — | — | 0.91 s | — | 21.0 MiB |
| `--pca 20` | N=1,000, M=20,000 | 0.83 s | 0.48 s | 3.10 s | 2.97 s | 0.27x / 0.16x | 28.5 MiB |
| `--mlma` | N=1,000, M=20,000 | 3.41 s | 3.12 s | 6.36 s | 3.90 s | 0.54x / 0.80x | 42.8 MiB |

### GPU (NVIDIA RTX A5000, 24 GiB VRAM, exact IEEE-754 FP64 kernel)

| Task | Cohort | Backend | Whole-command time | Compute time | Speedup vs stock 1t / 16t | Peak Host RSS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `--make-grm` | N=1,000, M=20,000 | CUDA 13 (`libgcta_fast_cuda.so`) | 1.23 s | 0.434 s | 4.5x / 8.8x | 192.2 MiB |
| `--make-grm` | N=1,000, M=20,000 | CUDA 12 (`libgcta_fast_cuda_cu12.so`) | 1.52 s | 0.483 s | 3.7x / 7.1x | 191.6 MiB |
| `--make-grm` | N=2,000, M=50,000 | CUDA 13 (`libgcta_fast_cuda.so`) | 5.79 s | 4.048 s | 16.7x / 19.4x | 282.8 MiB |
| `--make-grm` | N=2,000, M=50,000 | CUDA 12 (`libgcta_fast_cuda_cu12.so`) | 4.88 s | 3.610 s | 19.8x / 23.1x | 282.3 MiB |

*Notes:*
- `--pca` and `--mlma` are currently slower than stock `gcta64` because the zero-dependency pure-Rust eigensolver (`syev_desc`) is single-threaded whereas stock GCTA links multithreaded BLAS/LAPACK.
- On the RTX A5000 (1:64 FP64 ratio), the exact FP64 GPU kernel is slightly slower than 16-thread CPU AVX2 on `N=2,000, M=50,000` while maintaining exact SHA-256 bit-identity with CPU.

## Parity & Cross-Tool Interop

- **GRM `test` (N=3,925, M=1,000)**: `max_abs_diff = 0.0`, `max_N_diff = 0.0`.
- **GRM `c1k` (N=1,000, M=20,000)**: `max_abs_diff = 0.0`, `max_N_diff = 0.0`.
- **GRM `c2k` (N=2,000, M=50,000)**: `max_abs_diff = 1.819e-12`, `max_N_diff = 0.0`.
- **Cross-tool interop**: Passing `gcta-fast` `.grm.bin` directly into stock `gcta64 --pca 20` produces `max_rel_eigenval = 0.0`.
- **PCA `c1k`**: `max_rel_eigenval = 3.400e-6`, `min |cos| = 1.000000`, `mean |cos| = 1.000000`.
- **MLMA `c1k` (20,000/20,000 SNPs)**: `beta r = 1.00000000`, `se r = 1.00000000`, `p r = 1.00000000`, `-log10(p) r = 1.00000000`, `max |delta beta| = 6.0e-7`, `max |delta se| = 1.0e-7`.
- **Bit-exactness (SHA-256)**:
  - `c1k.grm.bin`: identical across CPU `1t auto`, `16t auto`, `1t scalar`, CUDA 13, and CUDA 12 (`2a923325...`).
  - `c2k.grm.bin`: identical across CPU `1t auto`, `16t auto`, CUDA 13, and CUDA 12 (`4d52867e...`).
  - `c1k.mlma`: identical across CPU `1t auto` and `16t auto` (`ef86aa8f...`).

## Build

```sh
cargo build --release
```

Requires only a Rust toolchain and a C11 compiler (`gcc`/`clang`). No external crates are downloaded.

## License

MIT — see [LICENSE](LICENSE).
