# glimmer3-fast

Clean-room pure-Rust multi-call drop-in accelerated replacement for **Glimmer 3.02** (`glimmer3`, `build-icm`, `long-orfs`, `extract`, and `multi-extract`), using runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels and Rayon multi-threading.

- **Single multi-call binary** (`glimmer3-fast`, ~770 KiB stripped, zero `libstdc++` dependency): dispatches via `argv[0]` symlink name (`glimmer3-fast`, `build-icm-fast`, `long-orfs-fast`, `extract-fast`, `multi-extract-fast`, plus `_fast` and stock basenames) or explicit subcommand (`glimmer3-fast <subcmd> ...`).
- **100% binary-compatible `.icm` format**: `.icm` models built by `build-icm-fast` are directly readable by stock Glimmer 3.02 `glimmer3`, and `glimmer3-fast` directly reads `.icm` models built by stock `build-icm`.
- **Byte-exact determinism**: `1t == 16t` identical MD5 output across all five tools.
- **License**: MIT (clean-room implementation).

## Benchmarks (CPU)

Measured on a 32-core x86_64 AVX2 Linux server (median of 3 runs via `/usr/bin/time -v`), comparing single-threaded stock Glimmer 3.02 against `glimmer3-fast` at 1 thread (`--threads 1`) and 16 threads (`--threads 16`):

```text
Workload                        | Stock (1t) | Fast (1t)       | Fast (16t)      | Peak RSS (Stock -> Fast 16t)
--------------------------------+------------+-----------------+-----------------+-----------------------------
5 Mbp circular: long-orfs       |    1.226 s | 0.100 s (12.3x) | 0.085 s (14.4x) |  11.3 MiB ->  20.8 MiB
5 Mbp circular: extract -t      |    0.134 s | 0.030 s  (4.5x) | 0.037 s  (3.6x) |  11.3 MiB ->  11.0 MiB
5 Mbp circular: build-icm -r    |    9.928 s | 0.606 s (16.4x) | 0.138 s (71.9x) |  52.0 MiB ->  46.2 MiB
5 Mbp circular: glimmer3        |   24.121 s | 2.476 s  (9.7x) | 0.519 s (46.5x) |  23.2 MiB -> 318.5 MiB
20 Mbp (100x200k): multi-extract|    0.529 s | 0.124 s  (4.3x) | 0.126 s  (4.2x) |   5.0 MiB ->  40.0 MiB
20 Mbp (100x200k): glimmer3 -l  |   94.824 s | 7.537 s (12.6x) | 1.350 s (70.2x) |  22.0 MiB -> 336.7 MiB
50,000-ORF build-icm -d7 -w12 -r|  104.339 s | 5.530 s (18.9x) | 1.128 s (92.5x) |  83.0 MiB -> 507.9 MiB
```

End-to-end 5 Mbp circular genome pipeline (`long-orfs` -> `extract` -> `build-icm -r` -> `glimmer3`): **35.41 s -> 0.78 s (45.4x)**.

## Verification & Parity

- **`long-orfs`**: 100% identical gene coordinates and frames vs stock Glimmer 3.02 (both default and `-t 1.15`).
- **`extract` & `multi-extract`**: byte-identical output across `-t`, `-s`, `-w`, `-d`, `-2`, and circular wrap-around coordinates.
- **`build-icm` bidirectional `.icm` interop**:
  - Stock `glimmer3` reading `build-icm-fast` `.icm` matches stock `glimmer3` reading stock `.icm`: 41/41 (100.0%) exact start/stop on the 42 kbp circular fixture; 4,849/4,905 (98.86%) stop-codon match and 4,481/4,905 (91.36%) exact start match on the 5 Mbp circular genome.
- **`glimmer3` gene calling**:
  - 42 kbp circular & multi-contig fixtures: 41/41 (100.0%) exact stop and exact start match; median score diff 0.08.
  - 5 Mbp circular genome: 4,881/4,905 (99.51%) stop-codon match, 4,384/4,905 (89.38%) exact start match, median score diff 0.06.
  - 20 Mbp multi-contig draft genome (100 contigs): 20,936/21,378 (97.93%) stop-codon match, 17,911/21,378 (83.78%) exact start match, median score diff 0.04.
- **Determinism & robustness**: byte-exact `1t == 16t` MD5 across all five tools, clean single-core `taskset -c 0` 8-thread oversubscription, and `<10 ms` non-zero fail-fast on malformed or missing inputs.

## Key Engineering Highlights

1. **SIMD 6-frame codon scanning (`src/simd.rs`)**: Runtime-dispatched AVX-512 (`avx512bw`), AVX2, and scalar kernels for DNA 2-bit encoding + GC counting, 6-frame stop-codon scanning (`32–64` bp/iter), and vectorized reverse-complement.
2. **Exact `O(M log M)` `long-orfs` length optimization (`src/long_orfs.rs`)**: Active-set interval overlap detection combined with a sweep-line threshold optimizer and Rayon-parallel 20-AA entropy distance scoring.
3. **Packed-word radix-partitioned parallel `build-icm` (`src/build_icm.rs`)**: Packs `w <= 16` context windows into 4-byte `u32` words (8-byte `u64` for `w = 17..32`), computes joint 4×4 contingency tables in parallel chunks, and recursively builds all periodic trees and shallow subtrees concurrently with Rayon.
4. **L1-resident SoA ICM + `O(1)` prefix-sum 6-frame scoring (`src/icm.rs`, `src/glimmer3.rs`)**: Separates tree split-position bytes (`mut_pos: Vec<i8>`, 21.8 KiB/tree — fits in L1 cache) from leaf log-probabilities (`[f32; 4]`), precomputes 6-frame prefix sums in parallel directly in-place without scratch arrays, and scores every ORF and candidate start codon in `O(1)` before running 6-frame overlap and start-site dynamic programming.

## Usage

Drop-in CLI compatibility with Glimmer 3.02 (`--threads N` / `--jobs N` / `RAYON_NUM_THREADS=N` optional):

```bash
# 1. Identify long non-overlapping training ORFs
long-orfs-fast -n -t 1.15 genome.fa genome.longorfs

# 2. Extract training sequences (excluding stop codons)
extract-fast -t genome.fa genome.longorfs > genome.train

# 3. Build binary-compatible reverse Interpolated Context Model
build-icm-fast -r genome.icm < genome.train

# 4. Predict genes (writes genome.predict and genome.detail)
glimmer3-fast genome.fa genome.icm genome

# Multi-contig draft genome / metagenome mode
glimmer3-fast --threads 16 -l contigs.fa genome.icm contigs_out
multi-extract-fast -t contigs.fa contigs.coords > extracted.fa
```

## Building from Source

```bash
cargo build --release
cargo test
```
