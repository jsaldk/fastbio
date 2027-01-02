# megahit-fast

> **Upstream Credit & License:** `megahit-fast` is a GPL-3.0-or-later derivative of **MEGAHIT `v1.2.9`** ([voutcn/megahit](https://github.com/voutcn/megahit), pinned commit `d729cca1e201ca16749b67f750b0bc5465c9a990`) by **Dinghua Li, Chi-Man Liu, Ruibang Luo, Kunihiko Sadakane, and Tak-Wah Lam** (The University of Hong Kong & L3 Bioinformatics Limited). All scientific credit for the MEGAHIT metagenome assembler belongs to the original authors. Please cite:
> - Li D., Liu C-M., Luo R., Sadakane K., Lam T-W. (2015). *MEGAHIT: An ultra-fast single-node solution for large and complex metagenomics assembly via succinct de Bruijn graph*. **Bioinformatics**, 31(10):1674–1676. https://doi.org/10.1093/bioinformatics/btv033
> - Li D., Luo R., Liu C-M., Leung C-M., Ting H-F., Sadakane K., Yamashita H., Lam T-W. (2016). *MEGAHIT v1.0: A fast and scalable metagenome assembler driven by advanced methodologies and community practices*. **Methods**, 102:3–11. https://doi.org/10.1016/j.ymeth.2016.02.020

`megahit-fast` accelerates **MEGAHIT `v1.2.9`** with both standalone multithreaded **CPU** optimizations (default `--device cpu`, zero CUDA toolkit or driver required) and an optional **NVIDIA CUDA** backend (`--device gpu` / `--device auto`) loaded dynamically via `dlopen("libcuda.so.1")` with zero `libcudart_static.a` linkage. All upstream MEGAHIT `v1.2.9` CLI flags, defaults (`--k-list 21,29,39,59,79,99,119,141 --min-count 2 --mem-flag 1`), presets, checkpoint files, and `final.contigs.fa` outputs are preserved.

This directory is isolated as a standalone **GNU GPL v3.0 or later (`GPL-3.0-or-later`)** codebase separate from the MIT-licensed `fastbio` harness. See [LICENSE](LICENSE), [UPSTREAM_NOTICES.md](UPSTREAM_NOTICES.md), [CHANGES.md](CHANGES.md), and [CUDA_LICENSE_AUDIT.md](CUDA_LICENSE_AUDIT.md).

## Key Optimizations

### Unified In-Process Pipeline (`megahit_core pipeline`)
- Replaces ~25 separate per-stage `megahit_core` subprocess invocations (`buildlib`, `count`, `seq2sdbg`, `assemble`, `local`, `iterate`, final merge) with a single in-process pipeline when running under `--mem-flag 1` or `--mem-flag 2` (automatically falling back to the disk-streaming subprocess path for `--mem-flag 0`, `--continue`, or tight `--memory` caps).
- Keeps the 2-bit packed read library resident in host RAM across all `k`-mer rounds (eliminating repeated binary read-library disk writes and `7x` full-read disk re-reads) and performs a single CUDA initialization per command (eliminating `8–15x` repeated `cuInit` / module-load overhead on small and medium datasets).
- Parallel 2-thread paired plain-FASTQ reader and word-level 16-base in-place sequence reversal (`ReverseAllSequencesInPlace`).

### Standalone CPU Backend (Default `--device cpu`)
- **Local assembly (`local`, >50% of stock wall time):**
  - Lock-free parallel open-addressed 64-bit `MegahitSeedSlot` table (`seed_kmer_size <= 31`) + L2-resident blocked 2-bit Bloom prefilter + register-native rolling `TryMapFlat`.
  - Templated direct open-addressed `CompactHashGraph<W>` (`W = 1..5`, covering `k <= 159`) with 16–48 byte vertices, sparse O(|V|) clearing, insertion-order tracking (`order_`), branchless 2-bit read insertion (`InsertBases2Bit`), LPT descending `(cid, strand)` task scheduling, and thread-local flat unpacked read buffers.
  - Compact vector-backed `ContigGraph` with 1-word (`k <= 31`) and direct byte-slice (`k <= 256`) begin-kmer lookup (eliminating 72-byte `IdbaKmer` construction), dead write-only `ContigInfo::counts_` removal, and fast-forwarded `IterateCoverage`.
- **K-mer counting & SdBG construction (`count`, `read2sdbg`, `seq2sdbg`):**
  - Exact 2-pass interleaved blocked-Bloom + prefetched open-addressed hash k-mer counter (`TryRunFastCount`) with L1-resident tip Bloom prefiltering (`k + 1 <= 32`) and bounded `--mem-flag 1` Lv1 budget (`min(mem_remained / 4, 512 MiB)`), reducing peak host RSS to match or beat stock `v1.2.9`.
  - Thread-local L1-cache LSD radix sort (`FastRadixSort2x2`), 128-bit reciprocal multiply in legacy `Lv2ExtractSubString` (`--mem-flag 0`), and parallel 256-way MSD radix sort for `mercy_cand`.
- **SdBG assembly (`assemble`) & iterative edge extraction (`iterate`):**
  - Tighter `RankAndSelect` select sampling (`4096 -> 512`), parallelized `from_packed_array`, and a transient 1-pass `SDBG` adjacency cache (`BuildAdjCache` / `FreeAdjCache`) with exact incremental `Trim` updates.
  - L1-resident blocked Bloom prefilter + rolling 64-bit prefix scan + lock-free thread-local iterative k-mer deduplication in `ContigFlankIndex`, plus runtime AVX2+BMI2+POPCNT CPUID dispatch (preserving portable `megahit_core_popcnt` and `megahit_core_no_hw_accel`).

### Optional NVIDIA CUDA Backend (`--device gpu` / `--device auto`)
- Compiled from GPLv3 `cuda/megahit_cuda_kernels.cu` via `nvcc --fatbin` (dual CUDA 13 `sm_75,80,86,89,90,120` + `compute_120` PTX and CUDA 12 `sm_75..90` + `compute_90` PTX) and wrapped in a pure-C `gcc -shared -fPIC -ldl` Driver API shim (`cuda/megahit_cuda_driver.c`) that opens only `libcuda.so.1` at runtime (`ldd` links only `libc.so.6`; zero `libcudart_static.a`).
- **GPU-resident multi-stage acceleration (single upload of the 2-bit read library per run):**
  - `count` (`k_count_bloom`, `k_count_insert`, `k_count_compact`, `k_count_tips`): exact 2-pass GPU blocked-Bloom + open-addressed hash table with `~canon` empty-zero `cuMemsetD32`, L2-resident tip Bloom, and bounded overflow guards (`41s -> 2.0s` on `meta_3m`, `~20x` stage speedup).
  - `local` (`k_map_reads`, resident VRAM reads across all 7 rounds): parallel seed lookup + exact `__popc` alignment (`24s -> 0.15s` mapping time across 7 rounds on `meta_3m`).
  - `iterate` (`k_iterate_filter`, resident VRAM reads when `num_reads >= 200k`): parallel rolling 64-bit flank-prefix read prefilter (`32s -> 3.0s` total across 7 rounds on `meta_3m`).

## Verified Benchmarks & Parity

All timings below are **3-repeat interleaved end-to-end whole-command wall times** (`/usr/bin/time -v`, median with min–max range) under default MEGAHIT `v1.2.9` parameters (`--k-list 21,29,39,59,79,99,119,141 --min-count 2 --mem-flag 1`) across two synthetic 5-genome + 2.5%-SNP strain metagenomes (`meta_1m` 300 Mbp, `meta_3m` 900 Mbp, 2×150 bp PE) and two real public Illumina PE datasets (`shovill` 50k×150 bp, `phyloFlash` 60k×101 bp).

### Standalone CPU Benchmarks (AMD EPYC 7452, 16 threads, zero CUDA libraries loaded)

```text
Workload         Stock v1.2.9 (med, range)    megahit-fast CPU (med, range)  vs Stock  Host RAM (Stock -> Fast)
----------------------------------------------------------------------------------------------------------------
shovill  (PE)     16.46s (15.53-18.91s)         4.72s ( 4.66- 5.27s)          3.49x    272 MiB -> 315 MiB
phylo    (PE)      5.09s ( 4.74- 5.13s)         2.27s ( 2.22- 2.28s)          2.24x    263 MiB -> 281 MiB
meta_1m (300M)    50.73s (50.43-54.29s)        17.40s (17.10-18.21s)          2.92x    381 MiB -> 435 MiB
meta_3m (900M)   107.46s (105.81-109.14s)      43.01s (39.34-43.71s)          2.50x    824 MiB -> 657 MiB
meta_1m (mem0)    98.44s (1r, --mem-flag 0)    50.56s (1r, --mem-flag 0)      1.95x    284 MiB -> 284 MiB
```

### Same-Node Matched GPU vs Opt CPU vs Stock Benchmarks (8 CPU threads, 3 interleaved repeats)

```text
Hardware (8t)            Workload  Mode          Wall Time (med, range)      vs Stock  vs OptCPU  Host RAM  Peak VRAM
---------------------------------------------------------------------------------------------------------------------
EPYC + NVIDIA L40        shovill   Stock v1.2.9   18.41s ( 18.32- 19.49s)     1.00x     0.32x     270 MiB      0 MiB
EPYC + NVIDIA L40        shovill   Opt CPU         5.89s (  5.89-  7.10s)     3.13x     1.00x     311 MiB      0 MiB
EPYC + NVIDIA L40        shovill   CUDA (CU13)     6.26s (  6.16-  9.14s)     2.94x     0.94x     443 MiB     62 MiB
EPYC + NVIDIA L40        phylo     Stock v1.2.9    5.00s (  4.92-  5.29s)     1.00x     0.44x     263 MiB      0 MiB
EPYC + NVIDIA L40        phylo     Opt CPU         2.19s (  2.08-  2.28s)     2.28x     1.00x     278 MiB      0 MiB
EPYC + NVIDIA L40        phylo     CUDA (CU13)     2.76s (  2.75-  4.62s)     1.81x     0.79x     440 MiB     35 MiB
EPYC + NVIDIA L40        meta_1m   Stock v1.2.9   87.04s ( 86.14- 89.05s)     1.00x     0.36x     285 MiB      0 MiB
EPYC + NVIDIA L40        meta_1m   Opt CPU        31.38s ( 30.95- 33.51s)     2.77x     1.00x     428 MiB      0 MiB
EPYC + NVIDIA L40        meta_1m   CUDA (CU13)    20.60s ( 19.94- 20.65s)     4.23x     1.52x     550 MiB    631 MiB
EPYC + NVIDIA L40        meta_1m   CUDA (CU12)    20.19s (1r parity)          4.31x     1.55x     549 MiB    631 MiB
EPYC + NVIDIA L40        meta_3m   Stock v1.2.9  202.38s (202.34-202.69s)     1.00x     0.39x     687 MiB      0 MiB
EPYC + NVIDIA L40        meta_3m   Opt CPU        78.73s ( 78.58- 78.83s)     2.57x     1.00x     655 MiB      0 MiB
EPYC + NVIDIA L40        meta_3m   CUDA (CU13)    41.45s ( 41.23- 42.40s)     4.88x     1.90x     741 MiB    804 MiB
EPYC + NVIDIA L40        meta_3m   CUDA (CU12)    40.35s (1r parity)          5.02x     1.95x     738 MiB    804 MiB
Xeon + RTX A5000         shovill   Stock v1.2.9   21.23s ( 21.17- 21.36s)     1.00x     0.35x     279 MiB      0 MiB
Xeon + RTX A5000         shovill   Opt CPU         7.35s (  7.14-  7.47s)     2.89x     1.00x     315 MiB      0 MiB
Xeon + RTX A5000         shovill   CUDA (CU13)     7.38s (  7.30-  7.61s)     2.88x     1.00x     468 MiB     62 MiB
Xeon + RTX A5000         phylo     Stock v1.2.9    5.65s (  5.60-  5.75s)     1.00x     0.43x     264 MiB      0 MiB
Xeon + RTX A5000         phylo     Opt CPU         2.41s (  2.41-  2.44s)     2.34x     1.00x     279 MiB      0 MiB
Xeon + RTX A5000         phylo     CUDA (CU13)     3.01s (  2.80-  3.02s)     1.88x     0.80x     461 MiB     35 MiB
Xeon + RTX A5000         meta_1m   Stock v1.2.9  107.53s (107.42-107.60s)     1.00x     0.35x     285 MiB      0 MiB
Xeon + RTX A5000         meta_1m   Opt CPU        37.85s ( 37.84- 37.86s)     2.84x     1.00x     434 MiB      0 MiB
Xeon + RTX A5000         meta_1m   CUDA (CU13)    24.42s ( 24.27- 24.47s)     4.40x     1.55x     571 MiB    631 MiB
Xeon + RTX A5000         meta_1m   CUDA (CU12)    24.75s (1r parity)          4.34x     1.53x     571 MiB    631 MiB
Xeon + RTX A5000         meta_3m   Stock v1.2.9  253.21s (252.39-253.76s)     1.00x     0.37x     693 MiB      0 MiB
Xeon + RTX A5000         meta_3m   Opt CPU        93.27s ( 93.14- 93.71s)     2.71x     1.00x     663 MiB      0 MiB
Xeon + RTX A5000         meta_3m   CUDA (CU13)    51.58s ( 51.00- 51.64s)     4.91x     1.81x     763 MiB    804 MiB
```

### Memory-Bounded Runs on `meta_3m` (L40, 8 CPU threads)

```text
Memory Limit         Mode          Wall Time  vs Stock  Host RAM  Peak VRAM
----------------------------------------------------------------------------
--mem-flag 0         Stock v1.2.9   462.03s    1.00x    317 MiB      0 MiB
--mem-flag 0         Opt CPU        199.47s    2.32x    473 MiB      0 MiB
--mem-flag 0         CUDA (CU13)    207.24s    2.23x    812 MiB    248 MiB
-m 1000000000 (1GB)  Stock v1.2.9   201.77s    1.00x    684 MiB      0 MiB
-m 1000000000 (1GB)  Opt CPU         79.01s    2.55x    655 MiB      0 MiB
-m 1000000000 (1GB)  CUDA (CU13)     40.54s    4.98x    745 MiB    804 MiB
```

### Accuracy, Parity & Safety Verification
- **Reference accuracy vs `truth_refs.fa` (exact 31-mer recall / precision across 2,311,774 reference 31-mers):**
  - `meta_1m`: Stock `91.675% / 99.9844%` (N50 `118,086 bp`, 140 contigs) vs `megahit-fast` CPU / CUDA CU13 / CUDA CU12 / `--device auto` fallback `91.646% / 99.9899%` (N50 `118,086 bp`, 137 contigs).
  - `meta_3m`: Stock `91.874% / 99.9889%` (N50 `118,124 bp`, 156 contigs) vs `megahit-fast` CPU / CUDA CU13 / CUDA CU12 / `--mem-flag 0` / `-m 1G` `91.896% / 99.9904%` (N50 `118,124 bp`, 157 contigs).
- **Exact parity:** `CU13 == CU12 == Opt CPU == --mem-flag 0 == -m 1G` canonical contig sets are bit-exact on `meta_3m` (SHA256 prefix `3eabdef2441d6eae`) and `meta_1m` (SHA256 prefix `cdc993a4eabaf720`, including `--device auto` fallback).
- **Tests:** Upstream `make simple_test` passes; `LD_DEBUG=libs` confirms `0` CUDA libraries opened on a full `--device cpu` run; `taskset -c 0 ./megahit --test -t 8` passes in `0.89s`; fail-closed `--device gpu` with `CUDA_VISIBLE_DEVICES=""` exits non-zero (`rc=1`); `--device auto` with `CUDA_VISIBLE_DEVICES=""` logs `[INFO] CUDA fallback to CPU` and produces bit-exact CPU output.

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
