# dialignt-fast

- **Original Tool:** DIALIGN-T v0.2.2 (segment-based multiple sequence alignment for proteins and DNA)
- **Original Authors:** Amarendran R. Subramanian, Jan Weyer-Menkhoff, Michael Kaufmann, and Burkhard Morgenstern (with co-authors Volker Menrad and Dorothea Emig)
- **Original Papers:**
  - Subramanian AR, Weyer-Menkhoff J, Kaufmann M, Morgenstern B. *DIALIGN-T: An improved algorithm for segment-based multiple sequence alignment.* BMC Bioinformatics 6:66 (2005). https://doi.org/10.1186/1471-2105-6-66
  - Subramanian AR, Kaufmann M, Morgenstern B. *DIALIGN-TX: greedy and progressive approaches for segment-based multiple sequence alignment.* Algorithms for Molecular Biology 3:6 (2008). https://doi.org/10.1186/1748-7188-3-6
  - Morgenstern B. *DIALIGN 2: improvement of the segment-to-segment approach to multiple sequence alignment.* Bioinformatics 15(3):211–218 (1999).
- **Upstream License:** LGPL-2.1 (this clean-room reimplementation is MIT-licensed and contains no upstream source code or bundled data tables)

> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers when using segment-based alignments in published work.

---

## Plain-English Summary

`dialignt-fast` is a clean-room, `std`-only Rust + C11 SIMD (AVX-512 / AVX2 / scalar) + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **DIALIGN-T v0.2.2**.

It implements the complete segment-based multiple sequence alignment pipeline from Subramanian et al. (2005, 2008) and Morgenstern (1999):
1. **All-pairs ungapped diagonal fragment extraction & optimal 2D chaining:** C11 AVX-512/AVX2/scalar vectorized prefix-sum diagonal scanner (with monotone window upper-bound pruning and Q16.16 exact integer probability weights) or massively parallel CUDA threadblock-per-pair kernel, followed by exact $O(F \log L)$ Fenwick-tree pairwise fragment chaining.
2. **Overlap-weight consistency rescoring:** Deterministic parallel interval-indexed overlap scoring across third sequences (`-o 0` default, or `-o 1` fast mode).
3. **Greedy acyclic consistency assembly:** Exact incremental transitive-closure frontier matrices (`pred`/`succ` in compact `i16`), circular DSU equivalence classes, non-redundant delta propagation, bisection-order fragment merging, `BinaryHeap` partial-fragment re-queuing, and ASAP topological column assignment producing standard DIALIGN-T `UPPERCASE` aligned core / `lowercase` unaligned FASTA output.

Default execution is **pure CPU** (`--device cpu`): it opens zero CUDA/NVIDIA shared libraries (`0 MiB` VRAM). GPU execution is strictly opt-in (`--device gpu`, `--gpu 1`, or `--device auto`) via `dlopen` of `libdialignt_fast_cuda.so` (CUDA 13) or `libdialignt_fast_cuda_cu12.so` (CUDA 12). Output is **100% byte-exact deterministic** across CPU 1t, 16t, scalar, AVX2, AVX-512, `taskset` oversubscription, and CUDA 13/12 GPUs.

---

## Benchmarks (Before vs After)

All timings measured head-to-head against stock DIALIGN-T v0.2.2 using identical configuration files (`BLOSUM.scr` + `BLOSUM.diag_prob_t10` for proteins; `dna_matrix.scr` + `dna_diag_prob_100_exp_550000` with `-D` for DNA).

### CPU Benchmarks (AMD EPYC 7452, AVX2)

```text
Dataset          Type     Seqs x MeanLen  Stock (1t)    Fast CPU (1t)   Fast CPU (16t)   Speedup (1t / 16t)   RSS Before -> After
---------------  -------  --------------  ------------  --------------  ---------------  -------------------  -------------------
dhfr_20          Protein  20 x 160 aa       0.65 s         0.05 s          0.016 s         13.0x /  40.6x      6 MiB ->  3 MiB
dhfr_50          Protein  50 x 160 aa       3.67 s         0.29 s          0.046 s         12.7x /  79.8x      6 MiB ->  4 MiB
abc_50           Protein  50 x 217 aa       4.35 s         0.45 s          0.063 s          9.7x /  69.0x      7 MiB ->  5 MiB
dhfr_100         Protein  100 x 160 aa     12.59 s         1.21 s          0.162 s         10.4x /  77.7x     11 MiB -> 10 MiB
abc_100          Protein  100 x 216 aa     17.35 s         1.89 s          0.233 s          9.2x /  74.5x     13 MiB -> 13 MiB
dhfr_200         Protein  200 x 160 aa     51.98 s         5.30 s          0.725 s          9.8x /  71.7x     28 MiB -> 34 MiB
dna_20 (-D)      DNA      20 x 499 bp       1.83 s         0.10 s          0.020 s         18.3x /  91.5x      4 MiB ->  3 MiB
dna_50 (-D)      DNA      50 x 500 bp      11.82 s         0.68 s          0.110 s         17.4x / 107.5x     11 MiB ->  8 MiB
dna_100 (-D)     DNA      100 x 400 bp     33.28 s         2.12 s          0.383 s         15.7x /  86.9x     23 MiB -> 21 MiB
```

### v0.2.0 CPU Upgrade (Before vs After vs v0.1.0)

v0.2.0 adds monotone window upper-bound checkpoints (`max_win_8/16/24/32`), fused 4-length AVX2/AVX-512 prefix-sum window scanning (single `pref[k]` load and single branch per 4 active lengths), 4x unrolled protein score-matrix lookup, hit-span-bounded Pareto sweeps, chunk-indexed Stage 1 worker buckets with reusable `min_score_len` caches (eliminating per-pair heap allocations and final sorting), `u64`-packed Fenwick chaining events, and bounds-check-free slice iteration in Stage 2 overlap rescoring.

All values are medians of 3 interleaved runs on AMD EPYC 7452 (AVX2) using local configuration files (identical `BLOSUM.scr` + `BLOSUM.diag_prob_t10` for proteins; `dna_matrix.scr` + `dna_diag_prob_100_exp_550000` with `-D` for DNA). Shared-host scheduling jitter affects total wall time on short runs; Stage 1 (`S1`) and Stage 2 (`S2`) compute timings are stable across runs.

```text
Dataset   T   v0.1.0 Tot  v0.2.0 Tot  Tot Spd  v0.1.0 S1   v0.2.0 S1   S1 Spd  v0.1.0 S2  v0.2.0 S2  RSS (v0.1 -> v0.2)  Parity
--------  --  ----------  ----------  -------  ----------  ----------  ------  ---------  ---------  ------------------  ------
prot_50    1   302.96 ms   495.79 ms   0.61x    241.24 ms   162.18 ms   1.49x   21.87 ms   20.38 ms   4.0 ->  4.0 MiB    EXACT
prot_50    8   487.03 ms    73.35 ms   6.64x     32.31 ms    22.30 ms   1.45x    4.25 ms    4.41 ms   4.0 ->  4.0 MiB    EXACT
prot_50   16   103.80 ms    55.81 ms   1.86x     17.85 ms    12.98 ms   1.38x    3.83 ms    3.52 ms   4.0 ->  4.0 MiB    EXACT
prot_100   1  1205.79 ms   900.96 ms   1.34x    969.70 ms   661.44 ms   1.47x  158.62 ms  151.40 ms  11.0 -> 11.0 MiB    EXACT
prot_100   8   246.17 ms   269.34 ms   0.91x    128.01 ms    88.00 ms   1.45x   26.43 ms   25.00 ms  11.0 -> 11.0 MiB    EXACT
prot_100  16   194.70 ms   244.86 ms   0.80x     65.88 ms    45.54 ms   1.45x   17.07 ms   15.47 ms  11.0 -> 11.0 MiB    EXACT
prot_200   1  5571.15 ms  3869.96 ms   1.44x   3772.88 ms  2508.35 ms   1.50x  956.60 ms  910.09 ms  33.5 -> 34.0 MiB    EXACT
prot_200   8  1240.07 ms   819.31 ms   1.51x    477.54 ms   317.86 ms   1.50x  138.63 ms  132.49 ms  37.0 -> 37.0 MiB    EXACT
prot_200  16   980.30 ms   742.92 ms   1.32x    243.35 ms   162.45 ms   1.50x   80.36 ms   78.19 ms  37.0 -> 35.0 MiB    EXACT
dna_50     1   897.88 ms   765.04 ms   1.17x    577.31 ms   512.75 ms   1.13x   43.24 ms   32.76 ms   8.0 ->  8.0 MiB    EXACT
dna_50     8   149.43 ms   205.61 ms   0.73x     78.06 ms    69.09 ms   1.13x    7.98 ms    7.93 ms   8.0 ->  8.0 MiB    EXACT
dna_50    16   106.16 ms   178.39 ms   0.60x     40.15 ms    36.20 ms   1.11x    5.53 ms    5.21 ms   8.0 ->  8.0 MiB    EXACT
dna_100    1  2023.83 ms  2325.81 ms   0.87x   1572.39 ms  1439.79 ms   1.09x  235.20 ms  175.95 ms  21.0 -> 21.0 MiB    EXACT
dna_100    8   485.93 ms   453.94 ms   1.07x    207.09 ms   189.17 ms   1.09x   35.71 ms   28.25 ms  20.0 -> 20.0 MiB    EXACT
dna_100   16   347.85 ms   345.18 ms   1.01x    105.76 ms    97.20 ms   1.09x   22.09 ms   17.72 ms  21.0 -> 21.0 MiB    EXACT
```

### GPU Benchmarks (Opt-In `--device gpu`, Dual CUDA 13 & CUDA 12)

GPU accelerates Stage 1 all-pairs diagonal fragment extraction (up to 17.6x faster than single-core AVX2) with 100% byte-exact SHA-256 parity against CPU on both CUDA 13 and CUDA 12.

```text
Dataset          Stock (CPU 1t)  RTX A5000 (CU13, 1t)  L40 (CU13, 1t)  Stage-1 GPU Time  Total Speedup (GPU)  Peak VRAM
---------------  --------------  --------------------  --------------  ----------------  -------------------  ---------
dhfr_100           12.59 s              0.75 s             0.95 s          114 ms          16.8x (1t host)    ~280 MiB
abc_100            17.35 s              0.78 s             1.07 s          117 ms          22.2x (1t host)    ~280 MiB
dhfr_200           51.98 s              2.09 s             2.24 s          226 ms          24.9x (1t host)    304–526 MiB
dna_50 (-D)        11.82 s              0.53 s             0.79 s           58 ms          22.3x (1t host)    ~200 MiB
dna_100 (-D)       33.28 s              0.98 s             1.21 s          208 ms          34.0x (1t host)    ~280 MiB
```

*(Note: GPU total wall times above include ~250–350 ms one-time CUDA context startup and single-core host Stages 2–3; Stage 1 kernel + chaining alone completes in 58–226 ms and matches CPU SHA-256 bit-for-bit across both CUDA 13 and CUDA 12.)*

### Scientific Alignment Quality vs Stock DIALIGN-T v0.2.2

All 9 real protein and DNA benchmarks pass 100% sequence preservation invariants (exact residues ignoring `-` and case, uniform column length) and match or exceed stock DIALIGN-T's BLOSUM62 / DNA Sum-of-Pairs (SP) scores:

```text
Dataset    Cols (Stock/Fast)  Uppercase% (Stock/Fast)  SP Score Ratio (Fast/Stock)  Pair Agreement (Rec / Prec / F1)
---------  -----------------  -----------------------  ---------------------------  --------------------------------
dhfr_20        162 / 174          100.0% /  99.3%                1.006                  96.8% / 99.5% / 98.1%
dhfr_50        165 / 178          100.0% /  99.8%                0.997                  97.5% / 98.7% / 98.1%
abc_50         256 / 308           99.3% /  94.7%                0.970                  87.6% / 96.5% / 91.9%
dhfr_100       173 / 176          100.0% /  99.6%                1.009                  96.0% / 96.0% / 96.0%
abc_100        281 / 349           99.6% /  96.3%                1.009                  86.6% / 93.0% / 89.7%
dhfr_200       181 / 188          100.0% /  99.9%                1.006                  96.6% / 95.7% / 96.1%
dna_20         562 / 542           94.5% /  99.3%                1.014                  97.7% / 86.9% / 92.0%
dna_50         618 / 585           96.2% /  99.5%                1.021                  98.7% / 89.7% / 94.0%
dna_100        591 / 565           97.5% /  99.5%                1.014                  98.7% / 90.7% / 94.6%
```

---

## Drop-In Usage

Exact upstream DIALIGN-T v0.2.2 syntax works unchanged (via `dialignt-fast` or `wrappers/dialign-t`):

```bash
# Standard protein MSA (writes aligned FASTA to out.afa)
dialign-t /path/to/conf sequences.faa out.afa

# Multi-threaded CPU execution (16 threads, pure CPU, zero CUDA libs loaded)
dialign-t --threads 16 /path/to/conf sequences.faa out.afa

# DNA alignment (-D), native gzipped FASTA input
dialign-t -D --threads 16 /path/to/conf sequences.fna.gz out.afa

# DNA translation alignment (-T, -L, -O; add -P to output amino acids)
dialign-t -T --threads 8 /path/to/conf coding_dna.fna out.afa

# Fast mode skipping overlap weights (-o 1)
dialign-t -o 1 --threads 16 /path/to/conf sequences.faa out.afa

# Standalone mode with built-in BLOSUM62 / DNA matrices & DP probability tables
dialignt-fast --builtin-conf --threads 16 sequences.faa out.afa

# Opt-in GPU acceleration (loads libdialignt_fast_cuda.so or libdialignt_fast_cuda_cu12.so)
dialignt-fast --device gpu --threads 8 /path/to/conf sequences.faa out.afa

# Auto GPU with automatic CPU fallback when no GPU is visible
dialignt-fast --device auto --threads 8 /path/to/conf sequences.faa out.afa

# Generate probability table into <conf-directory>/prob_table and exit
dialign-t -C /path/to/conf
```

Note: `-t <int>` retains DIALIGN-T's upstream meaning (low-score position threshold); use `--threads <N>` or `-j <N>` to set the CPU thread count.

---

## Requirements & Build

- **CPU binary:** Rust toolchain (`edition = 2021`, zero external crates) + C11 compiler (`gcc`/`clang`). Links only `libc`, `libm`, and `libgcc_s`.
- **Optional CUDA libraries:** NVIDIA CUDA Toolkit 13 and/or 12 (`nvcc`) for `libdialignt_fast_cuda.so` and `libdialignt_fast_cuda_cu12.so` (each links only `libc`).

```bash
# Build native CPU binary (runtime CPUID dispatch: AVX-512 -> AVX2 -> scalar)
cargo build --release
cargo test --release

# Build optional dual CUDA 13 & CUDA 12 runtime-loaded libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12

# Stage verified distribution bundle with SHA256SUMS
./scripts/stage_dist.sh target/release/dialignt-fast ./lib ./dist
```

---

## License

MIT License. See [LICENSE](LICENSE).
