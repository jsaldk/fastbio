# megahit-fast

> **Upstream Credit & License:** `megahit-fast` is a GPL-3.0-or-later derivative of **MEGAHIT `v1.2.9`** ([voutcn/megahit](https://github.com/voutcn/megahit), pinned commit `d729cca1e201ca16749b67f750b0bc5465c9a990`) by **Dinghua Li, Chi-Man Liu, Ruibang Luo, Kunihiko Sadakane, and Tak-Wah Lam** (The University of Hong Kong & L3 Bioinformatics Limited). All scientific credit for the MEGAHIT metagenome assembler belongs to the original authors. Please cite:
> - Li D., Liu C-M., Luo R., Sadakane K., Lam T-W. (2015). *MEGAHIT: An ultra-fast single-node solution for large and complex metagenomics assembly via succinct de Bruijn graph*. **Bioinformatics**, 31(10):1674–1676. https://doi.org/10.1093/bioinformatics/btv033
> - Li D., Luo R., Liu C-M., Leung C-M., Ting H-F., Sadakane K., Yamashita H., Lam T-W. (2016). *MEGAHIT v1.0: A fast and scalable metagenome assembler driven by advanced methodologies and community practices*. **Methods**, 102:3–11. https://doi.org/10.1016/j.ymeth.2016.02.020

`megahit-fast` accelerates **MEGAHIT `v1.2.9`** with both standalone multithreaded **CPU** optimizations (default, zero CUDA toolkit or driver required) and an optional **NVIDIA CUDA** backend loaded dynamically via `dlopen("libcuda.so.1")` with zero `libcudart_static.a` linkage. All upstream MEGAHIT `v1.2.9` CLI flags, defaults, presets, checkpoint files, and `final.contigs.fa` outputs are preserved.

This directory is isolated as a standalone **GNU GPL v3.0 or later (`GPL-3.0-or-later`)** codebase separate from the MIT-licensed `fastbio` harness. See [LICENSE](LICENSE), [UPSTREAM_NOTICES.md](UPSTREAM_NOTICES.md), [CHANGES.md](CHANGES.md), and [CUDA_LICENSE_AUDIT.md](CUDA_LICENSE_AUDIT.md).

## Key Optimizations

### Standalone CPU Backend (Default `--device cpu`)
- **Local assembly (`local`, >50% of stock wall time):**
  - Replaced the globally spinlocked `phmap` seed table in `HashMapper::LoadAndBuild` with a lock-free parallel open-addressed 64-bit `MegahitSeedSlot` table (`seed_kmer_size <= 31`) plus an L2-resident 1-word blocked 2-bit Bloom prefilter and register-native 64-bit rolling `TryMapFlat`.
  - Replaced spinlocked insert-size histograms with thread-local vectors and cached `EstimateInsertSize` `MappingRecord`s so `MapToContigs` does not remap the estimation prefix.
  - Replaced linked-list `HashTableST` in `HashGraph` with a cache-local dense vertex vector + open-addressed index table (`FlatVertexTable`), reused `HashGraph` per thread, eliminated per-read `Sequence` copies in `LaunchIDBA`, tracked rolling reverse-complement k-mers without per-base `ReverseComplement()`, replaced `std::map` coverage histograms with a flat percentile pass, and short-circuited impossible odd-length `IsPalindrome()` checks.
  - Replaced `std::deque` and `phmap` in `ContigGraph` with `std::vector` + a compact flat `BeginSlot` index and skipped no-op `Refresh()` / `MergeSimplePaths()` rebuilds in `Trim()`, `RemoveBubble()`, and `RemoveLowCoverage()`.
- **K-mer counting & SdBG construction (`count`, `read2sdbg`, `seq2sdbg`):**
  - Register-native 64-bit rolling k-mer fast paths for `k <= 31` in `KmerCounter` and `Read2SdbgS1`.
  - Thread-local L1-cache 3-pass 10/10/8-bit LSD radix sort (`FastRadixSort2x2`) for `Substr<2, 2>`.
  - Adaptive `--mem-flag 1` Lv1 scan budget (up to `min(mem_remained / 4, 2 GiB)`, strictly bounded by `--memory`; `--mem-flag 0` strict low-RAM mode unchanged).
  - Parallel 256-way MSD radix sort for `mercy_cand` in `Read2SdbgS2::Initialize()`.
  - Word-level bulk packing in `CompactVector::push_words_bulk` and `SequencePackage::AppendStringSequence`.
- **Iterative edge extraction (`iterate`) & assembly (`assemble`):**
  - L1-resident 1-word blocked Bloom prefilter + rolling 64-bit prefix scan + zero-loop `Kmer<1, uint64_t>` construction in `ContigFlankIndex`, and lock-free `FeedBatchContigs`, `InferMinDepth`, and `UnitigGraph` construction.
  - `-mavx2 -mbmi2 -mpopcnt` on `megahit_core` with runtime AVX2+BMI2+POPCNT CPUID dispatch (preserving portable `megahit_core_popcnt` and `megahit_core_no_hw_accel`).

### Optional NVIDIA CUDA Backend (`--device gpu` / `--device auto`)
- Compiled from our GPLv3 `cuda/megahit_cuda_kernels.cu` via `nvcc --fatbin` (dual CUDA 13 `sm_75..sm_120` + `compute_120` PTX and CUDA 12 `sm_75..sm_90` + `compute_90` PTX) and wrapped in a pure-C `gcc -shared -fPIC -ldl` Driver API shim (`cuda/megahit_cuda_driver.c`) that opens only `libcuda.so.1` at runtime (`ldd` links only `libc.so.6`; zero `libcudart_static.a`).
- **Active GPU kernels:**
  - `k_map_reads` (`local` stage, all 7 rounds): uploads the compact flat seed table + 2-bit contigs and maps up to 2M reads per batch in parallel with exact `__popc` `Match()` alignment (`6–13 ms` per 2M reads on L40, `31–48 ms` on RTX A5000, `~141 MiB` peak VRAM).
  - `k_iterate_filter` (`iterate` stage, enabled automatically when `num_reads >= 4M` or `MEGAHIT_GPU_ITERATE=1`): parallel rolling 64-bit flank-prefix read prefilter (`~156 MiB` peak VRAM).
  - `k_radix_hist` / `k_radix_scan_*` / `k_radix_scatter` (`count` / `read2sdbg` Lv2 `(uint64_t, uint64_t)` sort, opt-in via `MEGAHIT_GPU_SORT=1` or direct `megahit_core count --device gpu`; `~248 MiB` peak VRAM, bit-exact, kept opt-in because PCIe transfer + host pack/unpack makes `count` slower than the L1-cache CPU radix sort at <=3M pairs).

## Verified Benchmarks & Parity

Synthetic 5-genome + 2.5%-SNP strain metagenome benchmarks (2×150 bp paired-end reads, default MEGAHIT `v1.2.9` parameters `--k-list 21,29,39,59,79,99,119,141 --min-count 2 --mem-flag 1`). All timings are full end-to-end wall clock (`/usr/bin/time -v`) including startup and PCIe transfers.

### Standalone CPU Benchmarks (AMD EPYC, 128 cores, zero CUDA installed/loaded)

```text
Workload        Threads  Stock v1.2.9   megahit-fast CPU  Speedup  RAM Before -> After      N50 Before -> After
------------------------------------------------------------------------------------------------------------------
meta_200k (60M)  16t     21.49s (2r)    12.40s (2r)       1.73x    286 MiB -> 374 MiB       114,184 -> 114,184 bp
meta_200k (60M)   8t     31.75s         17.75s            1.79x    279 MiB -> 362 MiB       114,184 -> 114,184 bp
meta_1m  (300M)  16t     50.83s (2r)    27.65s (2r)       1.84x    379 MiB -> 1,232 MiB     118,086 -> 118,086 bp
meta_1m  (300M)   8t     74.05s         42.57s            1.74x    368 MiB -> 1,221 MiB     118,086 -> 118,086 bp
meta_3m  (900M)  16t    105.80s (2r)    61.91s (2r)       1.71x    825 MiB -> 2,698 MiB     118,124 -> 118,124 bp
```

### Same-Node Matched GPU vs CPU vs Stock Benchmarks (8 CPU threads)

```text
Hardware (8 CPU threads)        Workload  Mode         Wall Time  vs Stock  vs OptCPU  Host RAM    Peak VRAM  GPU Stages
---------------------------------------------------------------------------------------------------------------------------
EPYC 7642 + NVIDIA L40 (sm_89)  meta_1m   Stock v1.2.9   89.76s    1.00x     0.55x       282 MiB      0 MiB   none
EPYC 7642 + NVIDIA L40 (sm_89)  meta_1m   Opt CPU        49.14s    1.83x     1.00x     1,157 MiB      0 MiB   none
EPYC 7642 + NVIDIA L40 (sm_89)  meta_1m   CUDA (CU13)    45.88s    1.96x     1.07x     1,157 MiB    141 MiB   local (7/7)
EPYC 7642 + NVIDIA L40 (sm_89)  meta_1m   CUDA (CU12)    45.82s    1.96x     1.07x     1,155 MiB    141 MiB   local (7/7)
EPYC 7642 + NVIDIA L40 (sm_89)  meta_3m   Stock v1.2.9  210.34s    1.00x     0.52x       686 MiB      0 MiB   none
EPYC 7642 + NVIDIA L40 (sm_89)  meta_3m   Opt CPU       108.41s    1.94x     1.00x     2,520 MiB      0 MiB   none
EPYC 7642 + NVIDIA L40 (sm_89)  meta_3m   CUDA (CU13)    95.65s    2.20x     1.13x     2,523 MiB    156 MiB   local+iterate
EPYC 7642 + NVIDIA L40 (sm_89)  meta_3m   CUDA (CU12)    97.90s    2.15x     1.11x     2,520 MiB    156 MiB   local+iterate
Xeon E5-2680v4 + A5000 (sm_86)  meta_1m   Stock v1.2.9  106.95s    1.00x     0.52x       285 MiB      0 MiB   none
Xeon E5-2680v4 + A5000 (sm_86)  meta_1m   Opt CPU        55.61s    1.92x     1.00x     1,161 MiB      0 MiB   none
Xeon E5-2680v4 + A5000 (sm_86)  meta_1m   CUDA (CU13)    51.69s    2.07x     1.08x     1,161 MiB    141 MiB   local (7/7)
Xeon E5-2680v4 + A5000 (sm_86)  meta_1m   CUDA (CU12)    51.87s    2.06x     1.07x     1,161 MiB    141 MiB   local (7/7)
```

- **Reference accuracy vs `truth_refs.fa` (exact 31-mer recall / precision):**
  - `meta_200k`: Stock `91.65% / 99.922%` vs `megahit-fast` `91.58% / 99.925%` (identical N50 `114,184 bp` & max `220,660 bp`).
  - `meta_1m`: Stock `91.68% / 99.985%` vs `megahit-fast` `91.65% / 99.990%` (identical N50 `118,086 bp` & max `386,953 bp`).
  - `meta_3m`: Stock `91.87% / 99.989%` vs `megahit-fast` `91.90% / 99.991%` (identical N50 `118,124 bp` & max `386,903 bp`).
- **GPU parity:** `CU13 == CU12` bit-exact canonical contig sets on `meta_1m` (`137 == 137`, `diff=0`) and `meta_3m` (`157 == 157`, `diff=0`); `GPU == Opt CPU` exact (`157 == 157`, `diff=0` on `meta_3m`, `137 == 137`, `diff=0` on `meta_1m` on RTX A5000, `140 == 140`, `diff=0` on `meta_200k`).
- **Tests:** Upstream `make simple_test` passes; `LD_DEBUG=libs` confirms zero CUDA libraries opened under default `--device cpu`; `taskset -c 0 ./megahit --test -t 8` completes in `1.25s`; fail-closed `--device gpu` with `CUDA_VISIBLE_DEVICES=""` exits non-zero; `--device auto` with `CUDA_VISIBLE_DEVICES=""` logs `[INFO] CUDA fallback to CPU` and completes with identical output.

## Build & Usage

### 1. Build Standalone CPU Binaries (No CUDA Required)

```bash
bash scripts/build_cpu.sh build
# Optional upstream regression suite:
cmake --build build --target simple_test
```

### 2. Build Optional CUDA Driver API Shared Library (CU13 / CU12)

```bash
# Auto-detect nvcc version (or specify cu13 / cu12 explicitly):
bash scripts/build_cuda.sh build auto
# Example dual build:
NVCC=/usr/local/cuda-13/bin/nvcc   bash scripts/build_cuda.sh build cu13
NVCC=/usr/local/cuda-12.8/bin/nvcc bash scripts/build_cuda.sh build cu12
```

### 3. Run (Drop-In MEGAHIT v1.2.9 CLI)

```bash
# Default CPU mode (zero CUDA initialization):
./build/megahit -1 reads_R1.fq.gz -2 reads_R2.fq.gz -t 16 -o out_cpu

# Opt-in NVIDIA CUDA mode (fail-closed if no GPU or library unavailable):
./build/megahit -1 reads_R1.fq.gz -2 reads_R2.fq.gz -t 16 --device gpu -o out_gpu
# Shorthand: --gpu 1 (same as --device gpu), --gpu 0 (same as --device cpu)

# Automatic CUDA with logged CPU fallback:
./build/megahit -1 reads_R1.fq.gz -2 reads_R2.fq.gz -t 16 --device auto -o out_auto

# Verbose per-stage GPU telemetry (upload/kernel/download ms, items, peak VRAM):
MEGAHIT_VERBOSE_GPU=1 ./build/megahit -1 reads_R1.fq.gz -2 reads_R2.fq.gz -t 16 --device gpu -o out_gpu

# Override shared library search path:
MEGAHIT_FAST_CUDA_LIB=/path/to/libmegahit_fast_cuda_cu12.so ./build/megahit --device gpu ...
```

Library search order when `--device gpu` or `--device auto` is requested:
1. `$MEGAHIT_FAST_CUDA_LIB` (if set)
2. `<exe_dir>/libmegahit_fast_cuda.so` and `<exe_dir>/../lib/libmegahit_fast_cuda.so`
3. `<exe_dir>/libmegahit_fast_cuda_cu12.so` and `<exe_dir>/../lib/libmegahit_fast_cuda_cu12.so`
