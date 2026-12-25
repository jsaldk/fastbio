# fasta3-fast

> **Original Tool:** [FASTA3 (`ssearch34` / `fasta34`)](https://fasta.bioch.virginia.edu/)  
> **Original Authors:** William R. Pearson, David J. Lipman, Temple F. Smith, Michael S. Waterman  
> **Key Papers:**  
> - Smith, T. F. & Waterman, M. S. (1981). *Identification of common molecular subsequences.* J. Mol. Biol. 147(1):195–197. [doi:10.1016/0022-2836(81)90087-5](https://doi.org/10.1016/0022-2836(81)90087-5)  
> - Pearson, W. R. & Lipman, D. J. (1988). *Improved tools for biological sequence comparison.* PNAS 85(8):2444–2448. [doi:10.1073/pnas.85.8.2444](https://doi.org/10.1073/pnas.85.8.2444)  
> - Pearson, W. R. (1991). *Searching protein sequence libraries: comparison of the sensitivity and selectivity of the Smith-Waterman and FASTA algorithms.* Genomics 11(3):635–650. [doi:10.1016/0888-7543(91)90071-L](https://doi.org/10.1016/0888-7543(91)90071-L)  
> - Pearson, W. R. (1998). *Empirical statistical estimates for sequence similarity searches.* J. Mol. Biol. 276(1):71–84. [doi:10.1006/jmbi.1997.1525](https://doi.org/10.1006/jmbi.1997.1525)  
> - Farrar, M. (2007). *Striped Smith-Waterman speeds database searches six times over other SIMD implementations.* Bioinformatics 23(2):156–161. [doi:10.1093/bioinformatics/btl582](https://doi.org/10.1093/bioinformatics/btl582)  
> **Upstream License:** Apache-2.0 (FASTA3) / MIT (`fasta3-fast` clean-room implementation)  
>
> *This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!*

---

## Plain-English Summary

`fasta3-fast` is a clean-room, MIT-licensed, `std`-only Rust + C11 SIMD + opt-in dual CUDA 13/12 drop-in replacement for FASTA3 (`ssearch` / `ssearch34` / `fasta3` / `fasta34`).

- **Exact Smith-Waterman (`ssearch`):** Multi-threaded Farrar striped AVX-512 (64-lane `u8` / 32-lane `i16`) and AVX2 (32-lane `u8` / 16-lane `i16`) kernels with automatic overflow-free fallback (`u8 -> i16 -> i32`) and lock-free dynamic tile scheduling. Produces **100.00% mathematically identical raw Smith-Waterman scores** to stock `ssearch34` across BLOSUM50, BLOSUM62, PAM250, PAM120, custom gap penalties, and DNA (`-n`) both-strand search.
- **Fast K-Tuple Heuristic (`fasta`):** Clean-room k-tuple diagonal seeding (`ktup=2` protein, `ktup=6` DNA), exact ungapped diagonal rescoring (`init1`), colinear diagonal chaining (`initn`), and banded Smith-Waterman refinement (`opt`).
- **Pure-CPU Default + Opt-In Dual CUDA 13/12:** Default `--device cpu` opens **zero** CUDA/NVIDIA shared libraries (`0 MiB` VRAM). Passing `--device gpu` / `--gpu 1` / `--device auto` dynamically loads `libfasta3_fast_cuda.so` (CUDA 13: `sm_75,80,86,89,90,120` + `sm_120` PTX) or `libfasta3_fast_cuda_cu12.so` (CUDA 12: `sm_75,80,86,89,90` + `sm_90` PTX) via `dlopen` with warp-cooperative exact `int32` Smith-Waterman kernels.
- **Zero External Dependencies:** Binary links only `libc`, `libm`, and `libgcc_s`; CUDA shims link only `libc`. Native `.fa.gz` decompression is built in with zero `libz` dependency.
- **Byte-Exact Determinism:** Identical SHA-256 outputs across `-T 1`, `-T 16`, `--simd scalar/avx2/avx512`, cgroup oversubscription (`taskset -c 0 -T 8`), and multiple NVIDIA GPUs × CUDA 13 & CUDA 12.

---

## Performance Benchmarks

Measured head-to-head against stock FASTA3 (`ssearch34` / `ssearch34_t` / `fasta34` / `fasta34_t` v3.4t23) on real fungal protein queries (`20` queries, 133–1,766 aa) against real SwissProt databases (`10,000` and `50,000` sequences) and real fungal DNA queries (`5` queries × `500` targets, both strands). CPU runs on AMD EPYC 7452 (AVX2); GPU runs on NVIDIA RTX A5000, A40, and L40.

### `ssearch` — Exact Smith-Waterman (20 protein queries × 10,000 SwissProt targets, BL50 `-12/-2`)

| Mode | Configuration | Speedup vs Stock 1t | Speedup vs Stock 16t | Wall Time (Before → After) | Host RAM (Before → After) | GPU VRAM | Raw SW Score Parity |
|---|---|---:|---:|---|---|---:|---|
| **CPU (1t)** | `ssearch34` → `fasta3-fast -T 1` | **39.1×** | 20.0× | `240.97s → 6.16s` | `3.0 MiB → 10.0 MiB` | `0 MiB` | **100.00% exact** |
| **CPU (16t)** | `ssearch34_t -T 16` → `fasta3-fast -T 16` | **330.5×** | **169.0×** | `123.17s → 0.73s` | `14.0 MiB → 18.5 MiB` | `0 MiB` | **100.00% exact** |
| **GPU (RTX A5000)** | `fasta3-fast --device gpu` (CU12 / CU13) | **83.4×** | **42.6×** | `240.97s → 2.89s` | `3.0 MiB → 181.0 MiB` | `258 MiB` | **100.00% exact** |
| **GPU (A40)** | `fasta3-fast --device gpu` (CU12 / CU13) | **82.9×** | **42.4×** | `240.97s → 2.91s` | `3.0 MiB → 195.0 MiB` | `332 MiB` | **100.00% exact** |
| **GPU (L40)** | `fasta3-fast --device gpu` (CU13 / CU12) | **76.1×** | **38.9×** | `240.97s → 3.17s` | `3.0 MiB → 178.4 MiB` | `530 MiB` | **100.00% exact** |

### Large-Scale & DNA Workloads

| Workload | Mode | Speedup | Wall Time (Before → After) | Host RAM (Before → After) | GPU VRAM | Parity |
|---|---|---:|---|---|---:|---|
| **FASTA protein** (20 × 50,000 SwissProt) | **CPU (16t)** (`fasta34_t -T 16` → `fasta3-fast -T 16`) | **7.1×** (14.8× vs 1t) | `29.23s → 4.11s` (`60.65s` 1t) | `12.0 MiB → 49.0 MiB` | `0 MiB` | 85.4% E<1e-3 recall; beats `fasta34` on 2/6 top-1 true SW homologs |
| **SSEARCH protein** (20 × 50,000 SwissProt) | **CPU (16t)** (`fasta3-fast -T 16`) | **~250×** est. | `2.42s` (1t: `22.36s`) | `49.0 MiB` | `0 MiB` | **100.00% exact** |
| **SSEARCH protein** (20 × 50,000 SwissProt) | **GPU** (RTX A5000 / A40 / L40) | **~110×** est. | `5.47s` / `5.62s` / `5.64s` | `221–237 MiB` | `300–546 MiB` | **100.00% exact** (byte-identical to CPU) |
| **SSEARCH DNA `-n`** (5 × 500, both strands) | **CPU (1t)** (`ssearch34 -n` → `fasta3-fast -n -T 1`) | **30.0×** | `48.96s → 1.63s` | `4.0 MiB → 17.0 MiB` | `0 MiB` | **100.00% exact** (`5000/5000`) |
| **SSEARCH DNA `-n`** (5 × 500, both strands) | **CPU (16t)** (`ssearch34_t -n -T 16` → `fasta3-fast -n -T 16`) | **95.8×** | `48.84s → 0.51s` | `5.0 MiB → 22.7 MiB` | `0 MiB` | **100.00% exact** (`5000/5000`) |
| **SSEARCH DNA `-n`** (5 × 500, both strands) | **GPU** (RTX A5000) | **29.0×** | `48.96s → 1.69s` | `4.0 MiB → 183.1 MiB` | `214 MiB` | **100.00% exact** (byte-identical to CPU) |

### v0.1.0 → v0.2.0 CPU Upgrade (AMD EPYC 7452 AVX2, median of 3 runs)

v0.2.0 adds unaligned AVX-512 ZMM loads/stores (`_mm512_loadu_*/_mm512_storeu_*`), atomic SIMD capability caching, reusable per-thread aligned `SwWorkspace` buffers, persistent single-scope worker pools across all `(query, tile)` tasks, end-of-target saturation checks and redundant `max(..., 0)` removal in striped `i16` Smith-Waterman, packed 16-byte diagonal state (`DiagState`), specialized rolling k-tuple loops for protein `ktup=2` and DNA, bounds-check-free `rescore_diagonal`, and `restrict`/branchless `max` in scalar/banded SW.

| Workload | Threads | Wall Time (v0.1.0 → v0.2.0) | CPU Time (v0.1.0 → v0.2.0) | Speedup | Peak RSS (v0.1.0 → v0.2.0) | Parity |
|---|---:|---|---|---:|---|---|
| **`ssearch` protein** (20 × 10,000) | 1t | `5.670s → 5.600s` | `5.620s → 5.550s` | 1.01× | `10.0 MiB → 10.0 MiB` | Byte-exact |
| **`ssearch` protein** (20 × 10,000) | 8t | `0.890s → 0.870s` | `5.740s → 5.650s` | 1.02× | `10.9 MiB → 10.9 MiB` | Byte-exact |
| **`ssearch` protein** (20 × 10,000) | 16t | `0.560s → 0.540s` | `5.850s → 5.740s` | 1.04× | `13.9 MiB → 13.9 MiB` | Byte-exact |
| **`fasta` protein** (20 × 10,000) | 1t | `14.910s → 13.610s` | `14.830s → 13.510s` | **1.10×** | `10.0 MiB → 10.0 MiB` | Byte-exact |
| **`fasta` protein** (20 × 10,000) | 8t | `2.060s → 1.860s` | `15.050s → 13.730s` | **1.11×** | `10.0 MiB → 10.0 MiB` | Byte-exact |
| **`fasta` protein** (20 × 10,000) | 16t | `1.130s → 1.010s` | `15.220s → 13.850s` | **1.12×** | `10.0 MiB → 10.0 MiB` | Byte-exact |
| **`ssearch` DNA `-n`** (5 × 500) | 1t | `1.560s → 1.580s` | `1.510s → 1.530s` | 0.99× | `7.4 MiB → 7.5 MiB` | Byte-exact |
| **`ssearch` DNA `-n`** (5 × 500) | 8t | `0.330s → 0.350s` | `1.560s → 1.560s` | 0.94× | `11.0 MiB → 11.0 MiB` | Byte-exact |
| **`ssearch` DNA `-n`** (5 × 500) | 16t | `0.380s → 0.270s` | `1.570s → 1.570s` | **1.41×** | `10.0 MiB → 14.0 MiB` | Byte-exact |

### Parity Summary Across Scoring Matrices (5 queries × 2,000 SwissProt targets)

| Matrix & Gap Penalty | Exact Raw SW Score Match | Top-20 Recall | Bit-Score Pearson `r` | `log10(E)` Pearson `r` |
|---|---:|---:|---:|---:|
| `BL50` default (`-12/-2`) | `10,000 / 10,000` (**100.00%**) | 99.0% | `0.9911` | `0.9876` |
| `BL62` default (`-8/-1`) | `10,000 / 10,000` (**100.00%**) | 100.0% | `0.9997` | `0.9998` |
| `BL62` custom (`-11/-1`) | `10,000 / 10,000` (**100.00%**) | 100.0% | `0.9972` | `0.9960` |
| `BL50` custom (`-14/-3`) | `10,000 / 10,000` (**100.00%**) | 99.0% | `0.9980` | `0.9968` |
| `PAM250` (`-12/-2`) | `10,000 / 10,000` (**100.00%**) | 99.0% | `0.999+` | `0.999+` |
| `PAM120` (`-20/-3`) | `9,746 / 9,746` non-zero (**100.00%**) | 99.0% | `0.999+` | `0.999+` |
| DNA `-n` (`+5/-4`, `-16/-4`, both strands) | `5,000 / 5,000` (**100.00%**) | 85.0% (borderline ties) | `0.9996` | `0.9996` |

---

## Drop-In Usage

Drop-in wrappers (`wrappers/ssearch`, `wrappers/ssearch34`, `wrappers/fasta3`, `wrappers/fasta34`) accept standard FASTA3 arguments unchanged, and `fasta3-fast` also dispatches directly via `argv[0]` or `--program ssearch|fasta`.

```bash
# Exact Smith-Waterman protein search (classic -m 0 report, 16 threads)
ssearch34 -Q -q -T 16 query.faa library.faa

# BLAST-style 12-column tabular output (-m 8) with BLOSUM62 -11/-1
ssearch34 -Q -q -s BL62 -f -11 -g -1 -m 8 -T 16 query.faa library.faa.gz

# Fast k-tuple FASTA search (default ktup=2 protein, ktup=6 DNA)
fasta34 -Q -q -T 16 -E 0.01 -b 50 -d 20 query.faa library.faa

# DNA / nucleotide search (both strands; use -3 forward-only, -i rev-comp-only)
ssearch34 -Q -q -n -T 16 query.fna db.fna

# Opt-in GPU acceleration (auto-selects CUDA 13 or CUDA 12 shared library via dlopen)
ssearch34 --device gpu -Q -q -m 8 query.faa library.faa

# Explicit CPU SIMD ISA override (auto | avx512 | avx2 | scalar)
fasta3-fast --program ssearch --simd avx2 -Q -q -T 8 -O out.txt query.faa library.faa
```

### Supported Flags

- **FASTA3 flags:** `-Q`, `-q`, `-m 0|8|8C|9|10`, `-s BL50|BL62|BP62|PAM250|PAM120|BL80|DNA|<file>`, `-f <open>` (positive or negative), `-g <ext>` (positive or negative), `-E <evalue>`, `-b <scores>`, `-d <alns>`, `-T <threads>`, `-n` (DNA), `-3` (forward only), `-i` (rev-comp only), `-O <outfile>`, `-z <stats_mode>`, `-H`, `-w <width>`, positional `<query.fa[.gz]> <library.fa[.gz]> [ktup]`.
- **FastBio extensions:** `--program ssearch|fasta`, `--device cpu|gpu|auto` (default `cpu`), `--gpu 0|1`, `--gpu-id <idx>`, `--simd auto|avx512|avx2|scalar`.

---

## Requirements & Build

### CPU Binary (Rust 1.75+ & C11 compiler)

```bash
cargo test
cargo build --release
```

Produces `target/release/fasta3-fast` with runtime CPUID dispatch across AVX-512, AVX2, and scalar fallbacks.

### Optional Dual CUDA 13 / CUDA 12 Shims

```bash
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

Place `libfasta3_fast_cuda.so` and `libfasta3_fast_cuda_cu12.so` alongside the binary or in `../lib/` relative to `bin/fasta3-fast`. They are loaded via `dlopen` only when `--device gpu`, `--gpu 1`, or `--device auto` is requested.

---

## License

MIT License. See [LICENSE](LICENSE).
