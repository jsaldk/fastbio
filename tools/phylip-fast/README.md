# phylip-fast (v0.2.0)

Clean-room Rust + SIMD (AVX-512 / AVX2 / scalar) + Rayon multi-threaded multi-call drop-in replacement for the 5 core phylogenetic tools of **PHYLIP 3.697**: `neighbor`, `dnadist`, `protdist`, `seqboot`, and `consense`.

- **100% drop-in PHYLIP 3.697 interactive stdin compatibility**: reads `infile` / `intree` from the current working directory, accepts classic PHYLIP menu letters, `Y`, and existing-file `R`/`A`/`F`/`Q` prompts, and writes `outfile` / `outtree` (`printf "Y\n" | neighbor-fast`, `printf "D\nY\n" | dnadist-fast`).
- **Optional non-interactive CLI mode**: `-i <infile>`, `-o <outfile>`, `--outtree <outtree>`, `-t`/`--threads <N>`, `--model`, `-V`/`--version`, `-h`/`--help`.
- **Single multi-call binary**: dispatches via `argv[0]` symlink basename (`neighbor-fast`, `dnadist-fast`, `protdist-fast`, `seqboot-fast`, `consense-fast`, `_fast` aliases, or base names) or explicit subcommand (`phylip-fast neighbor ...`).
- **Strict determinism**: `RAYON_NUM_THREADS=1` and `RAYON_NUM_THREADS=16` produce byte-exact identical MD5 outputs across all 5 tools.
- **Pure CPU default**: 0 VRAM, zero `libcuda` dependencies, strictly unaligned SIMD loads/stores (`_loadu`/`_storeu`).
- **Zero-panic fail-fast**: unconditional SIMD `memchr(b'\n')` parsing rejects missing or malformed inputs cleanly (`rc != 0`, `<10 ms`, zero panics, zero deadlocks).

## What Changed in v0.2.0

- **`seqboot`**: bounded parallel batch streaming with 1 MB `BufWriter` cuts peak RSS by **8x-15x** (`115 MB -> 7.9 MB` at 1t, `107 MB -> 13.2 MB` at 16t) and speeds up 8t throughput by **1.46x** while keeping byte-exact MD5 parity.
- **`consense`**: single-pass zero-AST streaming Newick split extractor with per-thread hoisted bitset stacks (`rayon::map_init`), contiguous flattened `MRe` compatibility array, and reusable split-pattern formatting buffer (`1.31x` faster at 1t).
- **`protdist`**: compact 210-entry upper-triangular contingency counter (`prot_pair_counts_210`), row-wise L1-hot Rayon parallelism (no `pairs` Vec allocation), and 4-wide unrolled inner dot-product loops in ML Newton-Raphson (`1.25x` faster at 1t).
- **`dnadist`**: row-wise L1-hot Rayon parallelism eliminating the `O(n^2)` `pairs` Vec allocation.
- **`neighbor` / `simd`**: in-place zero-reallocation matrix compaction (`-18%` to `-20%` peak RSS on 1,000-1,500 taxa), raised inner Rayon threshold (`m >= 160`), and added unaligned AVX-512F `upgma_row_min_f64` kernel.

## Tools & Models Supported

| Tool | Models & Modes | Key Optimizations |
|---|---|---|
| `neighbor` | Neighbor-Joining (default), UPGMA (`N`), Lower (`L`), Upper (`R`), Subreplicates (`S`), Outgroup (`O`), Randomize order (`J`), Multiple datasets (`M`) | Cache-blocked flat `f64` matrix with periodic compaction, branchless `+INF` dead-column masking, AVX-512/AVX2 row-min `Q(i,j)` search, incremental row sums, outer multi-dataset Rayon parallelism |
| `dnadist` | F84 (default), Kimura 2P (`D`), Jukes-Cantor (`D` 2x), LogDet (`D` 3x), Similarity (`D` 4x), Ts/Tv (`T`), Gamma (`G`), User/Empirical freqs (`F`), Lower-triangular (`L`), Sequential/Interleaved (`I`), Multiple datasets (`M`) | AVX-512BW/AVX2 32/64-site-per-step 7-count DNA kernel (`c_AA, c_CC, c_GG, c_TT, c_ts_R, c_ts_Y, c_tv`) + 1D safeguarded Newton-Raphson ML across Rayon threads |
| `protdist` | JTT (default), PMB (`P`), Dayhoff PAM (`P` 2x), Kimura (`P` 3x), Similarity (`P` 4x), Categories (`P` 5x), Gamma (`G`), Lower-triangular (`L`), Sequential/Interleaved (`I`), Multiple datasets (`M`) | Precomputed 20x20 reversible eigensystem (Jacobi) + branchless 20x20 site-pair contingency table + sparse-nonzero Newton-Raphson ML across Rayon threads; AVX-512BW/AVX2 Kimura/Similarity kernel |
| `seqboot` | Bootstrap (default), Jackknife (`J`), Permute (`J` 2x), Rewrite (`J` 3x), Block bootstrap (`B`), Replicates (`R`), Weights-only (`S`), Sampling fraction (`%`), Interleaved/Sequential (`I`) | Deterministic per-replicate SplitMix64 PRNG + parallel Rayon replicate rendering into pre-sized byte buffers |
| `consense` | Majority-rule extended (`MRe`, default), Strict (`C`), Majority-rule (`C` 2x), `M_l` (`C` 3x), Rooted (`R`), Outgroup (`O`), Tree weights | Zero-copy `memchr` Newick splitting, parallel Rayon `Vec<u64>` bitset split extraction, deterministic accumulation and fast word-level compatibility checks |

## v0.1.0 -> v0.2.0 Delta (CPU, x86-64 AVX2, Median of 3 Runs)

Measured on AMD EPYC 7452 (x86-64 AVX2) comparing `phylip-fast v0.1.0` vs `phylip-fast v0.2.0` with identical inputs and byte-exact MD5 parity (`1t == 8t == 16t == v0.1.0`):

| Workload | Threads | `v0.1.0` Wall | `v0.2.0` Wall | `v0.1.0` RSS | `v0.2.0` RSS | MD5 Parity |
|---|---:|---:|---:|---:|---:|---|
| `seqboot` (500 x 200 x 1,000 bp) | 1t | 3.209 s | 2.979 s | 115.0 MB | **7.9 MB** | Exact |
| `seqboot` (500 x 200 x 1,000 bp) | 8t | 3.021 s | **2.076 s** | 113.0 MB | **8.9 MB** | Exact |
| `seqboot` (500 x 200 x 1,000 bp) | 16t | 2.902 s | **2.278 s** | 107.0 MB | **13.2 MB** | Exact |
| `consense` MRe (500 x 500 leaves) | 1t | 1.269 s | **0.970 s** | 34.0 MB | 34.0 MB | Exact |
| `consense` MRe (500 x 500 leaves) | 8t | 1.178 s | **1.054 s** | 33.0 MB | 33.0 MB | Exact |
| `protdist` JTT (250 x 300 aa) | 1t | 0.474 s | **0.381 s** | 3.0 MB | 3.0 MB | Exact |
| `protdist` JTT (250 x 300 aa) | 8t | 0.071 s | **0.065 s** | 3.0 MB | 3.0 MB | Exact |
| `neighbor` NJ (1,000 taxa) | 1t | 0.268 s | 0.275 s | 41.0 MB | **33.0 MB** | Exact |
| `neighbor` NJ (1,500 taxa) | 1t | 0.676 s | 0.700 s | 89.0 MB | **73.0 MB** | Exact |
| `dnadist` F84 (400 x 1,000 bp) | 16t | 0.037 s | **0.036 s** | 6.0 MB | **5.0 MB** | Exact |
| `dnadist` K2P (400 x 1,000 bp) | 1t | 0.077 s | 0.078 s | 5.0 MB | 5.0 MB | Exact |

*Note: wall-clock timings on shared multi-tenant hardware carry ~5-10% run-to-run jitter.*

## Benchmarks (CPU, x86-64 AVX2, Median of 3 Runs)

Measured on AMD EPYC 7452 (x86-64-v3 / AVX2) comparing stock PHYLIP 3.697 vs `phylip-fast` at matched `1t` (`RAYON_NUM_THREADS=1`) and `16t` (`RAYON_NUM_THREADS=16`). Wall-time and Peak RSS recorded via `/usr/bin/time -v`.

| Workload | Stock PHYLIP 3.697 | `phylip-fast` (1t) | `phylip-fast` (16t) | Speedup (1t) | Speedup (16t) | Peak RSS (Stock -> 16t) |
|---|---:|---:|---:|---:|---:|---:|
| `neighbor` NJ (1,000 taxa) | 6.535 s | 0.454 s | 0.351 s | 14.4x | **18.6x** | 19.0 MB -> 41.0 MB |
| `neighbor` NJ (2,000 taxa) | 97.146 s | 3.775 s | 1.841 s | 25.7x | **52.8x** | 68.0 MB -> 158.0 MB |
| `neighbor` NJ (100 x 200 taxa) | 4.446 s | 0.491 s | 0.456 s | 9.1x | **9.7x** | 3.0 MB -> 84.0 MB |
| `dnadist` F84 (500 x 1,000 bp) | 46.790 s | 0.126 s | 0.072 s | 370.5x | **646.5x** | 30.0 MB -> 7.0 MB |
| `dnadist` K2P (500 x 1,000 bp) | 7.904 s | 0.151 s | 0.057 s | 52.3x | **137.8x** | 30.0 MB -> 7.0 MB |
| `dnadist` F84 (100 x 100 x 500 bp) | 81.226 s | 0.453 s | 0.112 s | 179.2x | **724.9x** | 5.0 MB -> 20.0 MB |
| `protdist` JTT (300 x 300 aa) | 93.453 s | 0.741 s | 0.079 s | 126.1x | **1183.1x** | 3.0 MB -> 4.0 MB |
| `protdist` Kimura (300 x 300 aa) | 0.197 s | 0.018 s | 0.018 s | 10.8x | **11.0x** | 3.0 MB -> 4.0 MB |
| `protdist` JTT (100 x 80 x 200 aa) | 421.461 s | 3.405 s | 0.265 s | 123.8x | **1590.0x** | 2.0 MB -> 6.0 MB |
| `consense` MRe (1,000 x 500 leaves) | 2.454 s | 0.338 s | 0.141 s | 7.3x | **17.4x** | 5.0 MB -> 56.0 MB |
| `seqboot` (1,000 x 200 x 1,000 bp) | 4.575 s | 0.809 s | 0.346 s | 5.7x | **13.2x** | 4.0 MB -> 221.0 MB |

*CPU-only native tool (no GPU path).*

## Parity Verification (51 / 51 Passed vs Stock PHYLIP 3.697)

| Tool / Gate | Cases | Result |
|---|---:|---|
| `neighbor` (NJ, UPGMA, Lower, Upper, Outgroup, Multi-20) | 6 / 6 | Exact topology (RF = 0), max branch-length diff `0.00e+00` |
| `dnadist` (F84, Ts/Tv, Gamma, User freqs, K2P, JC69, LogDet, Similarity, Lower+Seq, Multi-5) | 10 / 10 | Max abs diff `<= 1.00e-06` (`0.00e+00` on JC69, LogDet, Similarity) |
| `protdist` (JTT, PMB, PAM, Kimura, Similarity, Sequential, Multi-5, Lower interop) | 8 / 8 | Max abs diff `0.00e+00` (Kimura/Sim), `1e-6` (PAM), `2e-6` (JTT), `3.7e-5` (PMB) |
| `seqboot` (DNA 100x, Protein 20x, Jackknife, Block-5) | 4 / 4 | Bidirectional interop with stock `dnadist` and `protdist` |
| `consense` (MRe 100-tree split counts, MRe exact, Strict, MR, Ml 0.75, Rooted) | 6 / 6 | 100% exact split counts (`95/95` splits) & exact `outtree` topology (`0.00e+00` diff) |
| Mixed stock + fast E2E pipeline & non-interactive CLI | 2 / 2 | Full pipeline interop verified across all 5 subcommands |
| Malformed/missing fail-fast, `1t == 16t` MD5 determinism, 1-CPU 8t oversubscription | 15 / 15 | All pass (`<5 ms` fail-fast, zero panics, byte-exact MD5, zero livelock) |

## Usage

### Classic Interactive PHYLIP 3.697 Style
```bash
printf "Y\n" | dnadist-fast
printf "D\nY\n" | dnadist-fast           # Kimura 2-parameter
printf "P\nP\nP\nY\n" | protdist-fast    # Kimura protein distance
printf "N\nY\n" | neighbor-fast          # UPGMA
printf "R\n100\nY\n7\n" | seqboot-fast   # 100 bootstrap replicates
printf "C\nY\n" | consense-fast          # Strict consensus
```

### Non-Interactive CLI Mode
```bash
phylip-fast seqboot  -i alignment.phy -o boot.phy -r 100 --seed 7 -t 16
phylip-fast dnadist  -i boot.phy -o dists.txt --model f84 --datasets 100 -t 16
phylip-fast neighbor -i dists.txt -o nj.out --outtree nj.trees --datasets 100 -t 16
phylip-fast consense -i nj.trees -o cons.out --outtree cons.tree --type mre -t 16
```

## Build from Source

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

## License

BSD-3-Clause. See [LICENSE](LICENSE).
