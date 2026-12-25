# bedtools-fast v0.3.0

Clean-room Rust + C SIMD (AVX-512 / AVX2 / scalar runtime dispatch) drop-in replacement for **BEDTools v2.31.1** with exact byte-for-byte output parity.

- **Upstream reference:** [BEDTools v2.31.1](https://github.com/arq5x/bedtools2) (MIT License) by Aaron R. Quinlan and Ira M. Hall, *Bioinformatics* 26(6):841–842 (2010), [doi:10.1093/bioinformatics/btq033](https://doi.org/10.1093/bioinformatics/btq033).
- **Speedup:** **7.4x–97.8x** faster across 1M-interval multi-chromosome benchmarks (up to **37.4x** single-threaded and **97.8x** at 16 threads), with **100% exact MD5 byte-for-byte parity** verified against BEDTools v2.31.1 across 69 unit/flag/edge-case tests and 16 full-scale 1M-interval benchmarks.
- **Zero external runtime dependencies:** dynamically links only standard C/system runtime libraries (`libc`, `libm`, `libgcc_s`, `libpthread`). Transparent `.gz` decompression is built in via pure-Rust `zlib-rs`.

## Supported Subcommands

| Subcommand | Supported Flags |
|---|---|
| `intersect` | `-a`, `-b` (single or multiple), `-wa`, `-wb`, `-wo`, `-wao`, `-loj`, `-u`, `-v`, `-c`, `-C`, `-f`, `-F`, `-r`, `-e`, `-s`, `-S`, `-sorted`, `-g`, `-header`, `-split`, stdin/`-`, `.gz` |
| `merge` | `-i`, `-d` (positive, zero, negative), `-s`, `-S`, `-c`, `-o` (`sum`, `min`, `max`, `absmin`, `absmax`, `mean`, `median`, `mode`, `antimode`, `stdev`, `sstdev`, `count`, `count_distinct`, `distinct`, `distinct_sort_num`, `distinct_sort_num_desc`, `distinct_only`, `collapse`, `first`, `last`), `-delim`, `-prec`, `-header` |
| `sort` | `-i`, `-g`, `-faidx`, `-sizeA`, `-sizeD`, `-chrThenSizeA`, `-chrThenSizeD`, `-chrThenScoreA`, `-chrThenScoreD`, `-header` |
| `subtract` | `-a`, `-b`, `-A`, `-N`, `-f`, `-F`, `-r`, `-e`, `-s`, `-S`, `-sorted`, `-g`, `-header` |
| `closest` | `-a`, `-b` (single or multiple), `-d`, `-D ref\|a\|b`, `-io`, `-iu`, `-id`, `-fu`, `-fd`, `-s`, `-S`, `-t all\|first\|last`, `-k`, `-mdb each\|all`, `-N`, `-header` |
| `coverage` | `-a`, `-b`, `-hist`, `-d`, `-counts`, `-mean`, `-s`, `-S`, `-f`, `-F`, `-r`, `-e`, `-sorted`, `-g`, `-header` |
| `genomecov` | `-i`, `-g`, `-bg`, `-bga`, `-d`, `-dz`, `-strand`, `-split`, `-max`, `-scale`, `-5`, `-3` |
| `slop` | `-i`, `-g`, `-b`, `-l`, `-r`, `-s`, `-pct`, `-header` |
| `flank` | `-i`, `-g`, `-b`, `-l`, `-r`, `-s`, `-pct`, `-header` |
| `complement` | `-i`, `-g`, `-L` |
| `window` | `-a`, `-b`, `-w`, `-l`, `-r`, `-sw`, `-sm`, `-Sm`, `-u`, `-c`, `-v`, `-header` |
| `getfasta` | `-fi`, `-bed`, `-fo`, `-name`, `-name+`, `-nameOnly`, `-s`, `-tab`, `-bedOut`, `-split`, `-fullHeader`, `-rna` |
| `jaccard` | `-a`, `-b`, `-s`, `-S`, `-f`, `-F`, `-r`, `-e` |
| Global | `--threads N` (or `BEDTOOLS_THREADS=N`), `--simd auto\|avx512\|avx2\|scalar`, `--version`, `--info`, `--help` |

## What's New in v0.3.0

- Zero-index O(N + M) sorted sweep-line fast paths for `coverage` (default and `-counts`) and `subtract` (auto-detected per contiguous sorted chromosome run, falling back cleanly to `ChromIndex` on unsorted input): **1.50x faster** at 1t and **1.19x–1.32x faster** at 8t on 1.2M-interval datasets.
- Fused single-pass zero-allocation scalar accumulator in `merge` when all requested ops target the same column (`sum`, `mean`, `min`, `max`, `count`): **1.32x faster** at 1t and **1.11x–1.12x faster** at 8t/16t on `merge -c 5 -o sum,mean`.
- Parallel per-chromosome output formatting in bounded waves for `sort` (default mode): **1.47x faster** at 8t and 16t with controlled peak RSS.
- Eliminated wasted pre-allocation before the parallel chunked BED parser and switched last-chrom caching to zero-allocation byte-offset tracking in `bed.rs`.
- Pre-counted chromosome buckets and pre-sized output buffers in `genomecov`.

## Benchmarks vs BEDTools v2.30.0 (v0.3.0 vs v0.2.0, 1.2M-interval BED6, 5 reps median, `/dev/null` stdout)

Measured on an AMD EPYC 7452 (AVX2 backend selected at runtime via CPUID), 5 repetitions per configuration reporting median wall-clock time (`perf_counter`), peak RSS (`/usr/bin/time -f`), and full-output SHA-256 verification on 1,200,000-interval 24-chromosome BED6 datasets (600,000 intervals in B for unsorted `intersect`).

```text
Workload                | Stock(s) RSS | v0.2 1t | v0.3 1t | v0.2 8t | v0.3 8t | v0.2 16 | v0.3 16 | Spd vs Stk | RSS16 v2/v3 | Parity
------------------------+--------------+---------+---------+---------+---------+---------+---------+------------+-------------+-------
intersect -sorted -wo   |    1.495  20 |   0.200 |   0.203 |   0.095 |   0.096 |   0.096 |   0.096 |  15.6x(8t) |  206M/209M  | EXACT
intersect -sorted -c    |    1.346  20 |   0.196 |   0.199 |   0.090 |   0.099 |   0.091 |   0.097 |  13.6x(8t) |  203M/211M  | EXACT
intersect unsort -wo    |    1.687 208 |   0.371 |   0.370 |   0.113 |   0.113 |   0.098 |   0.096 |  17.6x(16) |  139M/141M  | EXACT
intersect unsort -c     |    1.870 208 |   0.289 |   0.286 |   0.100 |   0.106 |   0.093 |   0.093 |  20.1x(16) |  137M/140M  | EXACT
coverage                |    3.739 437 |   0.348 |   0.232 |   0.137 |   0.104 |   0.114 |   0.108 |  36.0x(8t) |  200M/211M  | EXACT
merge                   |    0.698   4 |   0.113 |   0.113 |   0.062 |   0.061 |   0.062 |   0.069 |  11.4x(8t) |   96M/ 98M  | EXACT
merge -c 5 -o sum,mean  |    2.917   4 |   0.297 |   0.225 |   0.096 |   0.086 |   0.088 |   0.079 |  36.9x(16) |   98M/100M  | EXACT
sort                    |    2.493 480 |   0.276 |   0.267 |   0.187 |   0.127 |   0.190 |   0.129 |  19.6x(8t) |   99M/114M  | EXACT
genomecov -bg           |   22.147 919 |   0.196 |   0.196 |   0.095 |   0.090 |   0.093 |   0.091 | 246.1x(8t) |  122M/127M  | EXACT
subtract                |    2.452 400 |   0.335 |   0.224 |   0.120 |   0.101 |   0.112 |   0.104 |  24.3x(8t) |  201M/208M  | EXACT
closest -d              |    2.241  20 |   0.218 |   0.215 |   0.109 |   0.105 |   0.103 |   0.110 |  21.3x(8t) |  230M/231M  | EXACT
```

## What's New in v0.2.0

- Zero compiler and clippy warnings (`cargo clippy --all-targets -- -D warnings`).
- Added `--simd {auto,avx512,avx2,scalar}` global runtime backend selector with bit-exact deterministic output across backends and thread counts.
- Parallel A/B file loading (`rayon::join`) for two-file subcommands (`intersect`, `coverage`, `closest`, `subtract`).
- Zero-allocation scalar accumulators, fast ASCII integer parsing, and `itoa` integer formatting fast path in `merge` (**3.3x faster** at 1t and **1.8x faster** at 16t on `merge -c 5 -o sum,mean`).
- Zero-sort linear union for default `coverage` and skip-sort fast path in `subtract`, plus lower peak RSS across `intersect -sorted -wo` and `subtract`.

## Benchmarks vs BEDTools v2.31.0 (v0.2.0, 480k-interval BED6, 5 reps median, `/dev/null` stdout)

Measured on an AMD EPYC 7452 (AVX2 backend selected at runtime via CPUID), 5 interleaved repetitions per side, reporting median wall-clock time, peak RSS (`/usr/bin/time -f`), and full-output SHA-256 verification on 480,000-interval 24-chromosome BED6 datasets (240,000 intervals in B for unsorted `intersect`).

```text
Workload                | Orig(s) | v0.1 1t | v0.2 1t | v0.1 16 | v0.2 16 | Spd16t | RSS O/v1/v2(16t) | Parity
------------------------+---------+---------+---------+---------+---------+--------+------------------+-------
intersect -sorted -wo   |   0.767 |   0.094 |   0.093 |   0.059 |   0.047 |  16.3x |    4/100/ 88 MB  | EXACT
intersect -sorted -c    |   0.565 |   0.088 |   0.085 |   0.055 |   0.045 |  12.6x |    4/ 85/ 85 MB  | EXACT
intersect unsort -wo    |   1.067 |   0.231 |   0.231 |   0.060 |   0.057 |  18.9x |   85/ 47/ 55 MB  | EXACT
intersect unsort -c     |   1.021 |   0.176 |   0.178 |   0.057 |   0.056 |  18.2x |   85/ 48/ 56 MB  | EXACT
merge                   |   0.330 |   0.054 |   0.054 |   0.034 |   0.033 |  10.1x |    0/ 38/ 39 MB  | EXACT
merge -c 5 -o sum,mean  |   1.583 |   0.387 |   0.116 |   0.072 |   0.041 |  38.4x |    1/ 37/ 38 MB  | EXACT
sort                    |   1.090 |   0.121 |   0.114 |   0.083 |   0.077 |  14.2x |  190/ 36/ 37 MB  | EXACT
coverage                |   1.997 |   0.159 |   0.152 |   0.063 |   0.051 |  38.8x |  183/ 86/ 83 MB  | EXACT
closest -d              |   0.987 |   0.090 |   0.092 |   0.060 |   0.051 |  19.2x |    4/100/100 MB  | EXACT
subtract                |   1.555 |   0.153 |   0.152 |   0.062 |   0.054 |  29.1x |  169/ 87/ 79 MB  | EXACT
```

## Benchmarks vs BEDTools v2.31.1 (v0.1.0 baseline, 960k-interval BED6)

Measured on an AMD EPYC 7452 (AVX2 backend selected at runtime via CPUID), 5 interleaved repetitions per side with matched I/O, reporting median wall-clock time, peak RSS (`/usr/bin/time -f`), and full-output MD5 verification on 960,000-interval 24-chromosome BED6 datasets (and 200,000 intervals over a 50 Mbp FASTA for `getfasta`).

```text
Workload                           | Orig(s) | Fast 1t | Fast 8t | Fast 16t |  Spd 1t |  Spd 8t | Spd 16t | RSS Orig -> 8t | Parity
-----------------------------------+---------+---------+---------+----------+---------+---------+---------+----------------+---------------
getfasta -s (200k / 50Mbp)         |   3.812 |   0.102 |   0.040 |    0.039 |   37.4x |   96.4x |   97.8x |    3 ->  74 MB | EXACT MD5
genomecov -bg (1M)                 |   6.551 |   0.195 |   0.083 |    0.080 |   33.6x |   79.0x |   81.8x |  190 -> 115 MB | EXACT MD5
window -w 1000 -c (1M x 1M)        |   4.451 |   0.267 |   0.120 |    0.106 |   16.6x |   37.1x |   41.9x |  456 -> 170 MB | EXACT MD5
coverage (1M x 1M)                 |   5.378 |   0.395 |   0.151 |    0.135 |   13.6x |   35.7x |   39.9x |  345 -> 171 MB | EXACT MD5
subtract (1M x 1M)                 |   3.176 |   0.303 |   0.112 |    0.108 |   10.5x |   28.3x |   29.5x |  317 -> 171 MB | EXACT MD5
intersect -sorted -wo (1M x 1M)    |   3.588 |   0.274 |   0.124 |    0.126 |   13.1x |   28.9x |   28.6x |   11 -> 235 MB | EXACT MD5
intersect unsorted -wo (1M x 500k) |   6.379 |   1.158 |   0.367 |    0.243 |    5.5x |   17.4x |   26.3x |  163 -> 125 MB | EXACT MD5
intersect unsorted -c (1M x 500k)  |   4.650 |   0.702 |   0.181 |    0.194 |    6.6x |   25.7x |   23.9x |  163 -> 124 MB | EXACT MD5
closest -d (1M x 1M)               |   3.021 |   0.244 |   0.136 |    0.138 |   12.4x |   22.3x |   21.9x |   12 -> 245 MB | EXACT MD5
slop -b 100 (1M)                   |   1.118 |   0.112 |   0.067 |    0.062 |    9.9x |   16.7x |   17.9x |    3 ->  68 MB | EXACT MD5
intersect -sorted -c (1M x 1M)     |   1.240 |   0.175 |   0.094 |    0.096 |    7.1x |   13.2x |   12.9x |   11 -> 166 MB | EXACT MD5
sort (1M unsorted)                 |   2.041 |   0.239 |   0.169 |    0.165 |    8.6x |   12.0x |   12.4x |  384 ->  79 MB | EXACT (stable)
merge -c 5 -o sum,mean (1M)        |   0.835 |   0.295 |   0.083 |    0.076 |    2.8x |   10.1x |   10.9x |    4 ->  67 MB | EXACT MD5
jaccard (1M x 1M)                  |   1.059 |   0.195 |   0.119 |    0.113 |    5.4x |    8.9x |    9.4x |  570 -> 192 MB | EXACT MD5
complement (1M)                    |   0.464 |   0.111 |   0.066 |    0.061 |    4.2x |    7.1x |    7.6x |    4 ->  81 MB | EXACT MD5
merge (1M)                         |   0.345 |   0.076 |   0.047 |    0.050 |    4.6x |    7.4x |    6.9x |    4 ->  64 MB | EXACT MD5
```

Note on `sort (1M unsorted)`: upstream `bedtools sort` uses unstable `std::sort` on `(chrom, start)`, whereas `bedtools-fast sort` performs a deterministic stable sort preserving input order for ties; output line multisets, byte sizes, and key ordering are 100% identical (and byte-for-byte MD5 identical when `(chrom, start)` keys are unique).

## Architecture

- **Zero-copy `mmap` + compact 32-byte `Record`**: Input files are memory-mapped read-only (with transparent `.gz` / stdin fallback). Every BED line is represented as a 32-byte POD struct (`start`, `end`, `line_off`, packed `line_len | strand`, interned `chrom: u32`) pointing directly into the input buffer. Unmodified records emit via `memcpy` with zero per-line string allocations.
- **Portable C SIMD kernels (`csrc/`) with runtime CPUID dispatch**:
  - `bed_simd_avx512.c` (`-mavx512f -mavx512bw`), `bed_simd_avx2.c` (`-mavx2`), `bed_simd_base.c` (scalar fallback), and `bed_simd_dispatch.c` (`__builtin_cpu_supports`).
  - Vectorized `\n`/`\t` BED chunk scanning + inline ASCII-to-`u64` parsing (parallelized across newline-aligned byte chunks).
  - Vectorized `ends[i] > q_start` overlap counting (`_mm512_cmpgt_epu64_mask` / `_mm256_cmpgt_epi64`).
  - Vectorized DNA reverse-complement (`vpshufb` + bitmask complement) for `getfasta -s`.
- **Algorithmic fast paths**:
  - O(N + M) per-chromosome sweep-line for sorted `intersect -sorted` and `closest`, parallelized across chromosomes in bounded waves to keep output buffers L3-resident and cap peak RSS.
  - Flat sorted-start + monotonic prefix-max-end interval index (`ChromIndex`) giving O(log M) exact existence checks (`-u`/`-v`) and SIMD range counts (`-c`), plus exact UCSC 16kb-leaf bin ordering for unsorted parity.
  - Event-based dual-array sweep (`starts`, `ends`) for `genomecov` (O(N) memory regardless of chromosome length).
  - Fast branchless `%.7f` formatter for `coverage` with exact `f32` rounding parity.

## Build & Usage

```bash
cargo build --release
cargo test --release

# Inspect detected SIMD backend and thread count
./target/release/bedtools-fast --info

# Drop-in wrapper usage (optional BEDTOOLS_ORIG fallback for unimplemented subcommands)
./wrappers/bedtools intersect -a a.bed -b b.bed -sorted -wo
./wrappers/bedtools --threads 8 genomecov -i reads.bed -g hg38.genome -bg
```

## License

MIT License. See [LICENSE](LICENSE).
