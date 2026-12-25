# jet2-fast

> **Original Tool:** [JET2](http://www.lcqb.upmc.fr/JET2/) (Joint Evolutionary Trees 2)  
> **Original Authors:** Elodie Laine, Alessandra Carbone (LCQB, UMR 7238 CNRS, Sorbonne Université); original JET by Stefan Engelen, Ladislas A. Trojan, Sophie Sacquin-Mora, Richard Lavery, Alessandra Carbone  
> **Papers:** Laine E, Carbone A. *Local Geometry and Evolutionary Conservation of Protein Surfaces Reveal the Multiple Recognition Patches in Protein–Protein Interactions*. *PLoS Computational Biology*, 2015;11(12):e1004580. <https://doi.org/10.1371/journal.pcbi.1004580>  
> Engelen S, Trojan LA, Sacquin-Mora S, Lavery R, Carbone A. *Joint Evolutionary Trees: A Large-Scale Method to Predict Protein Interfaces Based on Sequence Sampling*. *PLoS Computational Biology*, 2009;5(1):e1000267. <https://doi.org/10.1371/journal.pcbi.1000267>  
> **Upstream License:** LCQB Sorbonne JET2 Java distribution (no bundled OSI license file; academic/research distribution). `jet2-fast` is an independent clean-room Rust reimplementation from the published 2009/2015 *PLoS Comput. Biol.* papers.  
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!*

---

Clean-room pure-Rust, zero-dependency, deterministic reimplementation of JET2 evolutionary trace scoring for aligned MSAs (`.fasta` / `.a2m`), eliminating the upstream Java + `MUSCLE v3` re-alignment bottleneck while producing identical `*_jet.res` output consumed verbatim by `gemme-fast`.

## Key differences from upstream Java JET2

- Reads already-aligned MSA columns directly (`.fasta` and `.a2m` with lowercase/`.` insertion stripping) without shelling out to `MUSCLE v3`.
- Uses O(N·L) hash deduplication, symmetric BLOSUM62/GONNET/HSDM substitution matrices, exact Neighbor-Joining + midpoint rooting, and bitset evolutionary trace traversal.
- Deterministic SplitMix64 PRNG keyed by `(seed, iter, tree)` — single-threaded, multi-threaded, and CPU-pinned runs produce byte-for-byte identical outputs.
- Zero external runtime dependencies (`libc`, `libm`, `libgcc_s` only).

## Build

```bash
cargo build --release --offline
cargo test --release --offline
```

## Usage

```bash
jet2-fast --ali <msa.fasta|msa.a2m> -o <prot>_jet.res \
  [--n-iter 2] [--n-seqs 20000] [--seed 0] [-t <threads>]
```

Aliases: `-f` (`--ali`), `-n` (`--n-iter`), `-N` (`--n-seqs`), `--output` (`-o`), `--threads` (`-t`).

Additional options: `--min-identity 20`, `--max-identity 98`, `--max-load 500000`, `--max-coverage 0.99999`, `--freq-cutoff 0.0`, `--chain A`, `--verbose`.

## Experimental CUDA pair scoring

The CPU remains the default. The optional Linux build batches the first BLOSUM62
pass across all sampled trees. One warp per pair returns exact integer substitution
sums and aligned counts. Rust retains random sampling, self scores, floating-point
distances, GONNET/HSDM retries, neighbor joining, rooting and trace aggregation.
A missing CUDA backend or failed request exits with an error. The packed inputs
and pair outputs together must fit within 128 MiB.

```bash
# Portable lane replay with g++ and Python 3.8+
python3 cuda/check_pairs.py
python3 cuda/test_benchmark.py

# On the CUDA host with Cargo and nvcc. Override CUDA_ARCH for cross-building.
bash cuda/build.sh
target/cuda/release/jet2-fast --cuda-pairs --ali test.fasta -o test_jet.res -t 8
python3 cuda/benchmark.py test.fasta more.a2m
python3 cuda/benchmark.py --iterations 32 --warm-repeats 7 test.fasta more.a2m
```

The build runs CPU tests, CUDA-vs-CPU bitwise trace checks and direct device checks
against an independent scalar reference. The host replay tests shared indexing
and lane arithmetic only. Keep the shared library beside the CUDA executable.

The benchmark first checks unrounded values in separate, untimed CPU and GPU
processes. Only this verification pass requests temporary files with
`--trace-bits <FILE>`. These store the eight-byte JET2BIT1 marker, two little-endian
u64 dimensions (residue count and iteration count), then little-endian f64 bits
for pc, tr, freq, trace_max and every trace in iteration order.

Optional `--warm-repeats` reuses loaded data and the CUDA context in those
processes. Each timed scoring call includes sampling, transfers, allocation and
tree analysis. Input parsing, copying the initial bins, verifying all trace bits
after each repeat and file output are outside this timer. These samples appear
under `warm_scoring` and do not determine the speedup target.

The main benchmark alternates full processes against the optimized Rust CPU using the
same MSA, seed, iterations and thread count. Each time includes startup, transfer,
CPU work and file I/O. It requires identical output SHA-256 values across all runs
and a positive device pair count. JSON lines include raw times, medians and the
5× and 100× targets. Exit code 2 signals a missed 5× target on any input.
No hardware speedup has been established. Short runs may be dominated by CUDA
initialization and the remaining CPU phases.

## Benchmarks (CPU, v0.1.0 -> v0.2.0)

v0.2.0 adds:
- Transposed column-major SIMD batch pair scoring (`avx512`, `avx2`, and `scalar` runtime dispatch via atomic capability cache; unaligned ZMM loads/stores only) for BLOSUM62 and GONNET integer substitution matrices.
- Sparse undo-log Fisher-Yates stratified sampling (`O(part[b])` per draw instead of copying entire identity bins).
- Reusable `TreeScratch` buffers (eliminating per-tree heap allocations for NJ distance matrices and active lists) and word-batched backtrace bitset accumulation.
- Atomic work-stealing across worker threads with deterministic task-index reduction.
- Raw-byte FASTA/A2M reader, branchless 256-entry `AA_LUT` encoding, and `FxHasher` name deduplication.

Median of 3 runs on a 32-core x86_64 AVX2 CPU (`--seed 0`, pure CPU default, 0 MiB VRAM, 0 `libcuda` loads):

| Workload | Threads | v0.1.0 s | v0.2.0 s | Speedup | Peak RSS v0.1.0 -> v0.2.0 | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `2k_L250_i20` (2,000 seqs, L=250, `--n-iter 20`) | 1 | 0.510 | 0.260 | **1.96x** | 4.0 -> 4.0 MiB | byte-identical |
| `2k_L250_i20` | 8 | 0.050 | 0.030 | **1.67x** | 3.0 -> 3.0 MiB | byte-identical |
| `2k_L250_i20` | 16 | 0.060 | 0.040 | **1.50x** | 3.0 -> 3.0 MiB | byte-identical |
| `10k_L320_i50` (10,000 seqs, L=320, `--n-iter 50 --max-load 2000000`) | 1 | 1.730 | 0.910 | **1.90x** | 12.0 -> 12.0 MiB | byte-identical |
| `10k_L320_i50` | 8 | 0.260 | 0.140 | **1.86x** | 7.0 -> 14.0 MiB | byte-identical |
| `10k_L320_i50` | 16 | 0.180 | 0.120 | **1.50x** | 7.0 -> 7.0 MiB | byte-identical |
| `5k_L500a2m_i20` (5,000 seqs, L=500 A2M, `--n-iter 20`) | 1 | 0.270 | 0.160 | **1.69x** | 7.0 -> 7.0 MiB | byte-identical |
| `5k_L500a2m_i20` | 8 | 0.060 | 0.040 | **1.50x** | 5.0 -> 5.0 MiB | byte-identical |
| `5k_L500a2m_i20` | 16 | 0.040 | 0.030 | **1.33x** | 5.0 -> 5.0 MiB | byte-identical |

All modes are byte-for-byte identical across `v0.1.0 == v0.2.0 == 1t == 8t == 16t == scalar == avx2 == avx512`.

## Benchmarks (CPU, 8 threads, `--n-iter 2 --n-seqs 20000`)

Measured against upstream Java `JET2` + `MUSCLE v3.7`, both feeding `gemme-fast` (`--device cpu -t 8`):

| Target | L | JET2 Before -> After | Speedup | Peak RSS Before -> After | `traceMax` Spearman | End-to-End GEMME Spearman | `1t == 8t == pin` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| BLAT (`BLAT_ECOLX`) | 215 | 123.80s -> 0.040s | **3,095x** | 893.8 MiB -> 9.0 MiB | 0.9759 | **0.9948** | byte-identical (`0.0`) |
| DYR (`DYR_ECOLI`) | 154 | 154.98s -> 0.030s | **5,166x** | 857.6 MiB -> 8.0 MiB | 0.9889 | **0.9984** | byte-identical (`0.0`) |
| AMIE (`AMIE_PSEAE`) | 251 | 140.48s -> 0.040s | **3,512x** | 920.0 MiB -> 10.0 MiB | 0.9872 | **0.9967** | byte-identical (`0.0`) |
| OXDA (`OXDA_RHOTO`) | 319 | 136.92s -> 0.050s | **2,738x** | 963.2 MiB -> 10.0 MiB | 0.8830 | **0.9580** | byte-identical (`0.0`) |

Note on `OXDA`: all 1,566 filtered homologs lie in the 20–39% identity bin and columns 38–42 contain 43–53% gaps. Upstream `MUSCLE v3` re-alignment shifts flanking residues onto columns 39–41 (0.0–0.1% query match, falsely scored 0.77–0.88). Using the aligned MSA directly achieves higher experimental DMS Spearman on `OXDA` (`0.3282` vs `0.3228` overall; `0.2203` vs `0.1617` on columns 38–42) and `0.9859–0.9866` inter-seed `traceMax` Spearman.

End-to-end (`JET2 + gemme-fast`) wall time:
- BLAT: `124.08s -> 0.27s` (**460x**)
- DYR: `155.13s -> 0.18s` (**862x**)
- AMIE: `140.65s -> 0.21s` (**670x**)
- OXDA: `137.62s -> 0.78s` (**176x**)

## License

MIT
