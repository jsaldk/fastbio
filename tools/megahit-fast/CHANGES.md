# Changelog (`megahit-fast`, GPLv3 Section 5(a) Notice of Modifications)

All modifications below are derived from **MEGAHIT `v1.2.9`** (`https://github.com/voutcn/megahit`, commit `d729cca1e201ca16749b67f750b0bc5465c9a990`) and are released under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**.

## 2026-12-24 — Standalone CPU + Opt-In CUDA Driver API Acceleration

### Added Files

- `cuda/megahit_cuda.h`: Plain C ABI (`extern "C"`) header for optional GPU acceleration (zero CUDA headers included).
- `cuda/megahit_cuda_kernels.cu`: GPLv3 CUDA device kernels (`k_map_reads` for local-assembly read-to-contig seed lookup and exact `__popc` alignment; `k_radix_hist`, `k_radix_scan_blocks`, `k_radix_scan_digits`, `k_radix_scatter` for stable multi-block 8-bit LSD radix sort of `(uint64_t, uint64_t)` pairs; `k_iterate_filter` for parallel rolling 64-bit flank-prefix read filtering).
- `cuda/megahit_cuda_driver.c`: Pure C CUDA Driver API host shim compiled with `gcc -shared -fPIC -ldl` that embeds the compiled fatbin and dynamically loads only `libcuda.so.1` via `dlopen` (zero `libcudart_static.a` or NVIDIA Toolkit runtime linkage).
- `src/utils/cuda_loader.h`, `src/utils/cuda_loader.cpp`: Runtime `dlopen` loader for `libmegahit_fast_cuda.so` / `libmegahit_fast_cuda_cu12.so` with `MEGAHIT_FAST_CUDA_LIB` override, default `--device cpu` zero-CUDA-init behavior, fail-closed `--device gpu`, and logged `--device auto` CPU fallback.
- `scripts/build_cpu.sh`: Standalone CPU CMake release build script (zero CUDA dependency).
- `scripts/build_cuda.sh`: Dual CUDA 13 (`sm_75,80,86,89,90,120` + `compute_120` PTX) and CUDA 12 (`sm_75..90` + `compute_90` PTX) fatbin + Driver API shared library build script with automated `ldd` and `strings` zero-`cudart` verification.
- `UPSTREAM_NOTICES.md`: Upstream provenance and bundled third-party license attribution.
- `CUDA_LICENSE_AUDIT.md`: GPLv3 + NVIDIA CUDA Driver API System Library compliance audit.
- `CHANGES.md`: This GPLv3 Section 5(a) modification log.

### Modified Files (Derived from `voutcn/megahit@v1.2.9`)

- `CMakeLists.txt`: Added `src/utils/cuda_loader.cpp`, `${CMAKE_DL_LIBS}`, `-mavx2` on `megahit_core` (preserving portable `megahit_core_popcnt` and `megahit_core_no_hw_accel`), and bumped `cmake_minimum_required` to 3.5.
- `src/megahit`: Added `--device <cpu|gpu|auto>` (default `cpu`) and `--gpu <0|1>` flags, early `checkgpu` validation, `MEGAHIT_VERBOSE_GPU=1` telemetry passthrough, and `megahit_core_no_hw_accel` CPUID probing.
- `src/main.cpp`: Added `checkgpu` subcommand and AVX2 detection in `checkcpu`.
- `src/utils/cpu_dispatch.h`: Added `HasAvx2()` CPUID leaf 7 check.
- `src/main_local_assemble.cpp`, `src/main_sdbg_build.cpp`, `src/main_iterate.cpp`: Added `--device` option forwarding to `local`, `count`, `read2sdbg`, and `iterate`.
- `src/localasm/hash_mapper.h`, `src/localasm/hash_mapper.cpp`: Replaced spinlocked `phmap` build with lock-free parallel open-addressed 64-bit `MegahitSeedSlot` table (`seed_kmer_size <= 31`), L2-resident 1-word blocked Bloom prefilter, register-native 64-bit rolling `TryMapFlat`, and read-only GPU upload accessors.
- `src/localasm/local_assemble.h`, `src/localasm/local_assemble.cpp`: Reused thread-local `HashGraph` across contig ends, eliminated per-read `Sequence` copies in `LaunchIDBA`, replaced spinlocked insert-size `Histgram` with thread-local vectors, cached `EstimateInsertSize` `MappingRecord`s to eliminate duplicate mapping in `MapToContigs`, and integrated chunked GPU `megahit_cuda_map_reads_batch` with exact CPU overflow fallback.
- `src/localasm/mapping_result_collector.h`: Switched per-contig mapping buckets from `std::deque<uint64_t>` to `std::vector<uint64_t>`.
- `src/idba/kmer.h`: Restricted `hash()`, `operator==`, `operator!=`, `operator<`, `operator>` to active `used_words`, added `EqualWithWords`/`LessWithWords`/`HashWithWords`, and short-circuited `IsPalindrome()` for odd `k`.
- `src/idba/hash_graph.h`, `src/idba/hash_graph.cpp`: Replaced linked-list `HashTableST` with cache-local `FlatVertexTable` (dense `std::vector<HashGraphVertex>` + open-addressed `int32_t` bucket table), added rolling reverse-complement k-mer insertion with single-word fast path for `k <= 31`, added flat `coverage_percentile()` without `std::map` allocation, and removed redundant `ReverseComplement()` in `IsLoop()`.
- `src/idba/contig_graph.h`, `src/idba/contig_graph.cpp`: Replaced `std::deque<ContigGraphVertex>` and `phmap` with `std::vector` + compact flat `BeginSlot` index, hoisted `end_kmer` out of edge loops, guarded `Trim()`/`RemoveBubble()`/`RemoveLowCoverage()`/`MergeSimplePaths()` to skip no-op graph rebuilds, and broke early in `IterateCoverage()` when `<= 1` vertex remains.
- `src/idba/sequence.cpp`: Short-circuited odd-length `IsPalindrome()` and vectorized 64-bit word packing in `GetIdbaKmer()`.
- `src/sorting/base_engine.h`, `src/sorting/base_engine.cpp`: Added adaptive `--mem-flag 1` Lv1 scan budget (up to `min(mem_remained/4, 2 GiB)`, strictly bounded by `--memory`, `--mem-flag 0` unchanged) and batched GPU Lv2 `(uint64_t, uint64_t)` radix sort dispatch.
- `src/sorting/kmer_counter.h`, `src/sorting/kmer_counter.cpp`: Added register-native 64-bit fast paths for `k + 1 <= 32` in `Lv0CalcBucketSize`, `Lv1FillOffsets`, and fixed-length `Lv2ExtractSubString`.
- `src/sorting/read_to_sdbg.h`, `src/sorting/read_to_sdbg_s1.cpp`, `src/sorting/read_to_sdbg_s2.cpp`: Added register-native 64-bit fast paths for `k - 1 <= 32` in `Read2SdbgS1` and parallel 256-way MSD radix sort for `mercy_cand` in `Read2SdbgS2::Initialize()`.
- `src/sorting/seq_to_sdbg.cpp`: Eliminated per-base division/modulo in `Lv0CalcBucketSize` and `Lv1FillOffsets`.
- `src/sorting/kmsort_selector.cpp`: Added thread-local L1-cache LSD radix sort (`FastRadixSort2x2`, 3-pass 10/10/8-bit when active span `<= 30` bits) for `Substr<2, 2>`.
- `src/iterate/contig_flank_index.h`: Replaced spinlocked `FeedBatchContigs` with thread-local merge, added L1-resident 1-word blocked Bloom prefilter + rolling 64-bit prefix scan + zero-loop `Kmer<1, uint64_t>` construction, and integrated GPU `megahit_cuda_iterate_filter`.
- `src/sequence/kmer.h`: Exposed `mutable_data()` for fast single-word `Kmer<1, uint64_t>` initialization.
- `src/kmlib/kmcompactvector.h`, `src/sequence/sequence_package.h`: Added word-level bulk packing (`push_words_bulk`) and fast 16-base word assembly in `AppendStringSequence` plus read-only GPU buffer accessors.
- `src/assembly/sdbg_pruning.cpp`: Replaced spinlocked `Histgram` in `InferMinDepth` with thread-local histograms.
- `src/assembly/unitig_graph.cpp`: Replaced global `SpinLock` in `UnitigGraph` constructor with thread-local vertex vectors.
- `README.md`: Replaced with `megahit-fast` documentation, upstream credits, build instructions, and verified CPU + CUDA benchmark/parity tables.
