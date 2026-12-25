# viennarna-fast

> **Original Tool:** ViennaRNA Package 2.5.1 (`RNAfold`, `RNAeval`)  
> **Original Authors:** Ronny Lorenz, Stephan H. Bernhart, Christian Höner zu Siederdissen, Hakim Tafer, Christoph Flamm, Peter F. Stadler, Ivo L. Hofacker (Theoretical Biochemistry Group, University of Vienna)  
> **Key Papers:** Lorenz et al., *Algorithms for Molecular Biology* **6**:26 (2011), <https://doi.org/10.1186/1748-7188-6-26>; Mathews et al., *PNAS* **101**(19):7287–7292 (2004) (Turner 2004 nearest-neighbor RNA thermodynamics)  
> **License:** MIT (clean-room reimplementation; zero upstream source code copied)  
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original ViennaRNA and Turner-model authors. Please cite their papers!*

---

## Overview

`viennarna-fast` (`v0.2.0`) is a clean-room, zero-external-crate pure-Rust (`std`-only) + C11 AVX-512/AVX2 SIMD + optional dual CUDA 13 / CUDA 12 (`dlopen`) drop-in acceleration of **ViennaRNA 2.5.1 `RNAfold` and `RNAeval`**.

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM, zero CUDA initialization):** ships as a single ~830 KB native binary linking only `libc`, `libm`, and `libgcc_s`. Runtime CPUID selects AVX-512, AVX2, or portable scalar automatically.
- **Opt-in GPU acceleration (`--device gpu` / `--gpu 1` / `--device auto`):** dynamically loads `libviennarna_fast_cuda.so` (CUDA 13: `sm_75..sm_120 + compute_120` PTX) or `libviennarna_fast_cuda_cu12.so` (CUDA 12: `sm_75..sm_90 + compute_90` PTX) via `dlopen` (override path with `VIENNARNA_FAST_CUDA_LIB`). Bounded to a `<= 768 MiB` VRAM workspace slab with seamless CPU fallback when no GPU is visible.
- **Exact Turner 2004 Thermodynamics:** full integer `dcal/mol` (`0.01 kcal/mol`) nearest-neighbor free energy model with temperature rescaling (`-T`), dangling ends (`-d 0|1|2`), special tri-/tetra-/hexaloops (`-4`), `--noLP`, `--noGU`, `--noClosingGU`, `--circ`, McCaskill partition function (`-p`: ensemble free energy, base-pair probability summary, centroid, MFE frequency, ensemble diversity), and `--MEA[=gamma]`.
- **100% Drop-In Multi-Call CLI:** supports `RNAfold` / `RNAeval` via symlinked wrappers or explicit subcommand (`viennarna-fast RNAfold|RNAeval ...`), stdin/file input including native `.gz` decompression, and exact ViennaRNA 2.5.1 output formatting.

---

## Performance Benchmarks (vs. Stock ViennaRNA 2.5.1)

Measured head-to-head on identical inputs (CPU: AMD EPYC 7452 AVX2; GPUs: NVIDIA L40, NVIDIA L4, NVIDIA A40, NVIDIA H100 PCIe, NVIDIA RTX PRO 6000 Blackwell).

### Pure CPU (Default — `0 MiB` VRAM)

| Workload | Mode | Speedup vs. Stock `1t` | Speedup vs. Stock `16t` | Time (`Before -> After`) | Peak Host RAM (`Before -> After`) | Parity |
|---|---|---:|---:|---|---|---|
| `RNAfold` MFE (500 RNAs, 100–400 nt) | CPU `1t` | **3.97x** | — | `23.97s -> 6.04s` | `3.0 MiB -> 8.4 MiB` | `0.00 kcal/mol` exact |
| `RNAfold` MFE (500 RNAs, 100–400 nt) | CPU `16t` | **61.5x** | **4.03x** | `23.97s (1t) / 1.57s (16t) -> 0.39s` | `10.0 MiB -> 65.0 MiB` | `0.00 kcal/mol` exact |
| `RNAfold` MFE (2,000 RNAs, 100–400 nt) | CPU `16t` | — | **4.11x** | `6.21s (16t) -> 1.51s` | `9.0 MiB -> 66.9 MiB` | `0.00 kcal/mol` exact |
| `RNAfold -p` PF (50 RNAs, 150–350 nt) | CPU `1t` | **2.48x** | — | `7.77s -> 3.13s` | `4.0 MiB -> 14.3 MiB` | `mean \|dG_ens\| 0.0006` |
| `RNAfold -p` PF (50 RNAs, 150–350 nt) | CPU `16t` | **32.4x** | **2.92x** | `7.77s (1t) / 0.70s (16t) -> 0.24s` | `38.3 MiB -> 150.8 MiB` | `mean \|dG_ens\| 0.0006` |
| `RNAfold` Long MFE (1,500 + 2,000 nt) | CPU `1t` | **3.89x** | — | `5.29s -> 1.36s` | `24.1 MiB -> 108.1 MiB` | `0.00 kcal/mol` exact |
| `RNAfold` Long MFE (1,500 + 2,000 nt) | CPU `16t` | **20.3x** | — | `5.29s -> 0.26s` | `24.1 MiB -> 168.0 MiB` | `0.00 kcal/mol` exact |
| `RNAeval` (500 structures, 100–400 nt) | CPU `1t` | **> 10x** | — | `0.030s -> <0.005s` | `2.0 MiB -> 3.0 MiB` | `0.00 kcal/mol` exact |

### `v0.1.0` -> `v0.2.0` Pure CPU Upgrade (AMD EPYC 7452 AVX2, `0 MiB` VRAM)

Key `v0.2.0` changes: reusable per-worker `MfeWorkspace` / `PfWorkspace` DP scratch buffers, aliased `c_use`/`qb_use` matrices when `--noLP` is off, cached temperature-level Boltzmann tables, single-spawn spin-barrier tiled parallelism for long RNAs, cached `SimdOps` function-pointer dispatch, 2x-unrolled `vrna_min_add4_i32`, fused `vrna_dot4_f64` for 4-column `Qm2` batching, fused `vrna_int_generic_dot_f64` for PF generic internal loops, and branchless `PAIR_TYPE_LUT`.

| Workload | Threads | Speedup (`v0.2.0` vs. `v0.1.0`) | Time (`v0.1.0 -> v0.2.0`) | Peak Host RAM (`v0.1.0 -> v0.2.0`) | Parity vs. `v0.1.0` |
|---|---|---:|---|---|---|
| `RNAfold` MFE (500 RNAs, 100–400 nt) | `1t` | **1.16x** | `5.83s -> 5.04s` | `7.4 MiB -> 6.0 MiB` | **100% SHA-256 exact** |
| `RNAfold` MFE (500 RNAs, 100–400 nt) | `8t` | **1.09x** | `0.71s -> 0.65s` | `34.1 MiB -> 26.0 MiB` | **100% SHA-256 exact** |
| `RNAfold` MFE (500 RNAs, 100–400 nt) | `16t` | **1.09x** | `0.38s -> 0.35s` | `63.0 MiB -> 50.0 MiB` | **100% SHA-256 exact** |
| `RNAfold -p` PF (50 RNAs, 150–350 nt) | `1t` | **1.17x** | `2.92s -> 2.49s` | `14.9 MiB -> 16.3 MiB` | **100% SHA-256 exact** |
| `RNAfold -p` PF (50 RNAs, 150–350 nt) | `8t` | **1.03x** | `0.40s -> 0.39s` | `82.9 MiB -> 82.8 MiB` | **100% SHA-256 exact** |
| `RNAfold -p` PF (50 RNAs, 150–350 nt) | `16t` | **1.15x** | `0.23s -> 0.20s` | `138.8 MiB -> 138.1 MiB` | **100% SHA-256 exact** |
| `RNAfold` Long MFE (1,500 + 2,000 nt) | `1t` | **1.06x** | `1.29s -> 1.22s` | `108.6 MiB -> 93.0 MiB` | **100% SHA-256 exact** |
| `RNAfold` Long MFE (1,500 + 2,000 nt) | `16t` | **1.30x** | `0.26s -> 0.20s` | `168.0 MiB -> 144.0 MiB` | **100% SHA-256 exact** |
| `RNAeval` (500 structures, 100–400 nt) | `1t` | — | `<0.01s -> <0.01s` | `3.0 MiB -> 3.0 MiB` | **100% SHA-256 exact** |

### Optional GPU (Opt-In `--device gpu` / `--gpu 1`, Dual CUDA 13 & CUDA 12)

| Workload | GPU Backend | Speedup vs. Stock `1t` | Time (`Before -> After`) | Host RAM / VRAM Budget | Parity vs. CPU |
|---|---|---:|---|---|---|
| `RNAfold` MFE (500 RNAs, 100–400 nt) | NVIDIA L40 (CU12 / CU13) | **40.6x / 36.3x** | `23.97s -> 0.59s / 0.66s` | `162 MiB` / `<= 768 MiB` | **100% byte-exact** |
| `RNAfold` MFE (500 RNAs, 100–400 nt) | NVIDIA L4 (CU12 / CU13) | **25.8x / 25.5x** | `23.97s -> 0.93s / 0.94s` | `163 MiB` / `<= 768 MiB` | **100% byte-exact** |
| `RNAfold` MFE (2,000 RNAs, 100–400 nt) | NVIDIA L40 (CU13) | **4.34x vs. 16t** | `6.21s (16t) -> 1.43s` | `165 MiB` / `<= 768 MiB` | **100% byte-exact** |
| `RNAfold` MFE (2,000 RNAs, 100–400 nt) | NVIDIA RTX PRO 6000 (CU12) | **3.93x vs. 16t** | `6.21s (16t) -> 1.58s` | `106 MiB` / `<= 768 MiB` | **100% byte-exact** |
| `RNAfold` MFE (2,000 RNAs, 100–400 nt) | NVIDIA L4 (CU13) | **3.17x vs. 16t** | `6.21s (16t) -> 1.96s` | `166 MiB` / `<= 768 MiB` | **100% byte-exact** |
| `RNAfold -p` PF (50 RNAs, 150–350 nt) | NVIDIA L40 (CU12 / CU13) | **7.54x / 6.94x** | `7.77s -> 1.03s / 1.12s` | `162 MiB` / `<= 768 MiB` | **100% byte-exact** |
| `RNAfold -p` PF (50 RNAs, 150–350 nt) | NVIDIA L4 (CU13 / CU12) | **6.64x / 6.48x** | `7.77s -> 1.17s / 1.20s` | `163 MiB` / `<= 768 MiB` | **100% byte-exact** |
| `RNAfold` Long MFE (1,500 + 2,000 nt) | NVIDIA RTX PRO 6000 (CU13) | **2.53x** | `5.29s -> 2.09s` | `105 MiB` / `<= 768 MiB` | **100% byte-exact** |

*Note: GPU wall times include cold process CUDA context initialization (~0.25–0.40s per CLI invocation). All 5 tested NVIDIA architectures (L40, L4, A40, H100 PCIe, RTX PRO 6000 Blackwell) across both CU13 and CU12 produce **100% byte-exact identical SHA-256 outputs** matching CPU `1t`, CPU `16t`, scalar, AVX2, and CPU fallback.*

---

## Thermodynamic Parity (200 Diverse RNAs, 50–300 nt)

Verified head-to-head against stock ViennaRNA 2.5.1 across 200 diverse RNAs (tRNA + balanced, GC-rich, AU-rich, and GU-rich sequences):

- **`RNAfold` MFE:** `200/200` (`100.0%`) exact `0.00 kcal/mol` MFE match across all 10 tested modes (`-d 2`, `-d 0`, `-d 1`, `--noLP`, `--noGU`, `--noClosingGU`, `--circ`, `-T 25`, `-T 60`, `-4`), with `mean F1 = 0.9972` on default `-d 2` (`1.0000` on `-d 0` and `-T 60`).
- **`RNAeval`:** `1,400/1,400` (`100.0%`) exact `0.00 kcal/mol` match across all 7 tested modes (`-d 2`, `-d 0`, `-d 1`, `--circ`, `-T 25`, `-T 60`, `-4`).
- **`RNAfold -p --MEA` (50 RNAs):** `mean |dG_ens| = 0.0006 kcal/mol`, `max |dG_ens| = 0.0200 kcal/mol`, `centroid F1 = 1.0000`, `MEA F1 = 1.0000` (`0.0000 kcal/mol` exact on `-p -d 0` and `-p --circ`).

---

## Drop-In Usage

```bash
# Default pure-CPU MFE folding (0 MiB VRAM, 16 threads)
RNAfold --noPS -j 16 -i transcripts.fa.gz > folded.txt

# Partition function + centroid + diversity + MEA
RNAfold --noPS --noDP -p --MEA -j 16 -i panel.fa

# Temperature rescaling, circular RNA, no lonely pairs, no G-U pairs
RNAfold --noPS -T 25.0 --circ --noLP --noGU -i seqs.fa

# Opt-in GPU acceleration (auto-loads CU13 or CU12 shared library via dlopen)
RNAfold --noPS --device gpu -i transcripts.fa > folded.txt
RNAfold --noPS --gpu 1 -p -i panel.fa

# Evaluate exact Turner 2004 free energy (and verbose loop breakdown)
RNAeval -i structures.fold
RNAeval -v -T 25.0 < single.fold
```

---

## Building from Source

### CPU Binary (Zero External Crates)
```bash
cargo build --release --offline
cargo test --release --offline
```

### Optional Dual CUDA 13 & CUDA 12 Shared Libraries
```bash
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

### Stage Self-Contained Release Bundle
```bash
./scripts/stage_dist.sh ./dist target/release/viennarna-fast ./lib
```
