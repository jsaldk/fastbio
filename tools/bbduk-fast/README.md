# bbduk-fast

Clean-room Rust + C11 runtime-dispatched SIMD (AVX-512 / AVX2 / scalar) drop-in acceleration of **BBDuk** (BBTools / BBMap `38.94`, originally written by Brian Bushnell, Lawrence Berkeley National Laboratory, BSD-3-Clause).

## Highlights

- **100% byte-exact parity** with stock BBDuk `38.94` across SE and PE adapter trimming (`ktrim=r`, `ktrim=l`, `mink`, `hdist=0/1/2`), paired-end overlap & even trimming (`tbo`, `tpe`), Mott quality trimming (`qtrim=r|l|rl|w`, `trimq`), quality/length/N/GC/polymer/entropy filtering (`minlen`, `maxlen`, `maq`, `maxns`, `ftl`, `ftr`, `ftr2`, `ftm`, `trimpolyg`, `trimpolya`, `entropy`), PhiX contaminant binning (`out=`, `outm=`, `outs=`, `stats=`), and `.fastq.gz` I/O.
- **Zero JVM startup & tiny memory footprint:** native binary (~830 KiB), pure `libc`/`libm`/`libgcc_s` dynamic linkage (`zlib-rs` via `flate2`, zero `libz` dependency), 5–73x lower peak RSS than JVM BBDuk (`-Xmx4g`).
- **Runtime-dispatched C11 SIMD kernels:** separate compilation units for AVX-512 (`-mavx512f -mavx512bw -mavx512vl`), AVX2 (`-mavx2`), and portable scalar C11, selected automatically at startup via CPU feature detection (override with `BBDUK_SIMD=scalar|avx2|avx512`).
- **Deterministic & deadlock-free:** ordered chunked output guarantees 100% byte-identical output between `t=1` and `t=16` (both plain `.fq` and `.fq.gz`), unconditional SIMD `memchr(b'\n')` FASTQ/FASTA scanning, and immediate fail-fast teardown on malformed FASTQ or corrupt `.fq.gz`.

## v0.2.0 Upgrades

- **4-bit 16-bits/key Bloom prefilter** (capped at 1 MiB for <= 600K keys, ~0.24% false-positive rate vs ~4.6% in v0.1.0): cuts false-positive open-addressed table probes ~19x with zero extra hash computation.
- **Zero-churn FASTQ input buffer recycling:** reader and worker threads reuse contiguous raw FASTQ chunk buffers via `read_raw_fastq_chunk_into` through the shared buffer pool.
- **Reusable per-worker gzip deflate state (`GzMemberCompressor`):** replaces per-chunk `GzEncoder` allocation/teardown with `flate2::Compress::reset()` and `flate2::Crc` wrapping RFC 1952 gzip members.
- **LUT-accelerated `expected_errors`:** speeds up `tbo` pre-filtering while keeping bit-exact floating-point accumulation.
- **Clippy-clean release build:** passes `cargo clippy --all-targets -- -D warnings` with zero warnings and ships an 832 KiB stripped binary with zero aligned ZMM user-buffer ops.

## Benchmarks: v0.1.0 -> v0.2.0 (AMD EPYC 7452, 1M SE/PE 150 bp reads, median of 3 runs)

Matched head-to-head on identical synthetic 1M PE (plain `.fq` and `.fq.gz`) and 1M SE PhiX-spiked datasets (median of 3 runs; shared-node I/O introduced wall-time variance on plain `.fq` writes, so `CPU(s)` is the cleanest compute metric):

```text
Workload | Thr | v0.1.0 Wall | v0.2.0 Wall | v0.1.0 CPU | v0.2.0 CPU | CPU Delta | v0.1.0 RSS | v0.2.0 RSS | RSS Delta
---------+-----+-------------+-------------+------------+------------+-----------+------------+------------+----------
pe_plain |  1t |     16.761s |     22.871s |     6.680s |     6.370s |    -4.6%  |    32.0 MB |    32.0 MB |     0.0%
pe_plain |  8t |     11.538s |     16.639s |     7.640s |     7.080s |    -7.3%  |    74.0 MB |    75.0 MB |    +1.4%
pe_plain | 16t |     11.479s |     10.385s |     7.940s |     7.410s |    -6.7%  |   132.2 MB |   132.0 MB |    -0.2%
pe_gz    |  1t |     10.962s |     10.881s |     9.460s |     9.300s |    -1.7%  |    34.0 MB |    32.0 MB |    -5.9%
pe_gz    |  8t |      5.271s |      2.377s |    10.560s |    10.060s |    -4.7%  |    91.9 MB |   157.2 MB |   +71.1%
pe_gz    | 16t |      4.137s |      4.174s |    11.130s |    10.540s |    -5.3%  |   112.3 MB |   165.0 MB |   +46.9%
se_phix  |  1t |     14.799s |      8.610s |     2.270s |     2.210s |    -2.6%  |    18.0 MB |    19.0 MB |    +5.6%
se_phix  |  8t |      9.304s |      7.641s |     2.960s |     2.560s |   -13.5%  |    42.0 MB |    42.0 MB |     0.0%
se_phix  | 16t |      6.024s |      7.840s |     2.890s |     2.670s |    -7.6%  |    64.4 MB |    62.0 MB |    -3.7%
se_qtrim |  1t |      6.712s |      4.688s |     0.840s |     0.820s |    -2.4%  |     5.0 MB |     5.0 MB |     0.0%
se_qtrim |  8t |      7.566s |      7.011s |     1.090s |     1.140s |    +4.6%  |    32.2 MB |    25.0 MB |   -22.4%
se_qtrim | 16t |      6.060s |      7.952s |     1.090s |     1.110s |    +1.8%  |    49.5 MB |    43.0 MB |   -13.1%
```

Parity: `1t == 8t == 16t == scalar == avx2 == avx512` byte-exact against v0.1.0 across `pe_plain`, `pe_gz` (decompressed), and `se_phix` (FASTQ + `outm` + `stats`).

## Benchmarks vs Stock BBDuk 38.94 (v0.1.0 baseline, AMD EPYC 7452, 1M SE/PE 150 bp Illumina reads, median of 3 runs)

Matched head-to-head against stock BBDuk `38.94` (`bbduk.sh -Xmx4g`, identical `t=1` and `t=16` thread budgets, real file I/O):

```text
Workload                                 | Thr | Stock Wall | Fast Wall | Speedup | Stock CPU | Fast CPU | CPU Gain | Stock RSS | Fast RSS | RSS Gain
-----------------------------------------+-----+------------+-----------+---------+-----------+----------+----------+-----------+----------+---------
1M PE adapt+qtrim+tpe+tbo (plain .fq)    |  1t |     29.91s |     8.31s |   3.60x |    38.13s |    7.53s |    5.06x |  388.6 MB |  32.0 MB |    12.1x
1M PE adapt+qtrim+tpe+tbo (plain .fq)    | 16t |      3.43s |     0.66s |   5.20x |    45.25s |    8.27s |    5.47x |  710.6 MB | 115.0 MB |     6.2x
1M PE adapt+qtrim+tpe+tbo (.fq.gz E2E)   |  1t |     31.81s |    17.61s |   1.81x |    52.84s |   17.12s |    3.09x |  446.9 MB |  34.0 MB |    13.1x
1M PE adapt+qtrim+tpe+tbo (.fq.gz E2E)   | 16t |      3.80s |     1.77s |   2.15x |    82.18s |   21.22s |    3.87x |  702.5 MB | 110.2 MB |     6.4x
1M SE PhiX filter (k=31 hdist=1 + stats) |  1t |     11.18s |     2.39s |   4.68x |    14.79s |    1.92s |    7.70x |  309.6 MB |  18.0 MB |    17.2x
1M SE PhiX filter (k=31 hdist=1 + stats) | 16t |      1.69s |     0.44s |   3.84x |    21.49s |    2.65s |    8.11x |  325.3 MB |  67.1 MB |     4.9x
1M SE quality trim (qtrim=rl trimq=10)   |  1t |      2.86s |     1.29s |   2.22x |     3.92s |    0.46s |    8.52x |  366.6 MB |   5.0 MB |    73.3x
1M SE quality trim (qtrim=rl trimq=10)   | 16t |      2.63s |     0.63s |   4.17x |    10.16s |    0.66s |   15.39x |  342.5 MB |  51.6 MB |     6.6x
```

- On smaller cohorts (20K–100K reads), eliminating the ~1.0–1.5 s JVM startup delivers **30–50x** wall-clock speedups.
- GPU acceleration: N/A (CPU-only SIMD bioinformatics tool).

## Parity Verification Matrix vs Stock BBDuk 38.94

Every scenario verified **100% byte-exact** (`cmp -s`) against stock BBDuk `38.94` (`ordered=t`):

| # | Scenario | Status |
|---|---|---|
| 1 | `ktrim=r k=23 mink=11 hdist=1` (SE & PE) | 100% byte-exact |
| 2 | `ktrim=r k=23 mink=11 hdist=1 tpe tbo` (PE) | 100% byte-exact |
| 3 | `ktrim=l k=23 mink=11 hdist=1` (SE) | 100% byte-exact |
| 4 | `qtrim=rl trimq=10 minlen=50 maq=15 maxns=2` (SE) | 100% byte-exact |
| 5 | `ftl=5 ftr=140` & `ftr2=10 ftm=5` (SE) | 100% byte-exact |
| 6 | PhiX contaminant filter `k=31 hdist=1 out= outm= stats=` | 100% byte-exact (FASTQ + stats TSV) |
| 7 | Combined Illumina pipeline (`ktrim=r k=23 mink=11 hdist=1 qtrim=rl trimq=10 minlen=50 tpe tbo`) | 100% byte-exact |
| 8 | `.fastq.gz` end-to-end I/O (PE) | 100% byte-exact |
| 9 | Multi-thread determinism (`t=1` vs `t=16`, plain & `.fq.gz`) | 100% byte-exact |
| 10 | Polymer + entropy + singleton outputs (`trimpolyg`, `trimpolya`, `entropy`, `outs=`) | 100% byte-exact |

## Usage

Drop-in `key=value` CLI compatible with `bbduk.sh` (JVM flags `-Xmx*`, `-Xms*`, `-da`, `-ea`, `-eoom` are accepted and ignored):

```bash
# Paired-end Illumina adapter + overlap + Mott quality trimming
bbduk.sh -Xmx4g in=R1.fq.gz in2=R2.fq.gz out=clean_R1.fq.gz out2=clean_R2.fq.gz \
  ref=adapters.fa ktrim=r k=23 mink=11 hdist=1 qtrim=rl trimq=10 minlen=50 tpe tbo t=16

# PhiX contaminant filtering with match output and per-scaffold stats TSV
bbduk.sh in=reads.fq.gz out=clean.fq.gz outm=phix.fq.gz \
  ref=phix174.fa.gz k=31 hdist=1 stats=stats.txt t=16

# Quality, length, N-count, and forced positional trimming
bbduk.sh in=reads.fq out=trimmed.fq qtrim=rl trimq=10 minlen=50 maq=15 maxns=2 ftl=5 ftr=140 t=16

# Print active SIMD dispatch level and build info
bbduk-fast --info
```

## Architecture

- **Zero-allocation FASTQ chunking & parallel parsing:** reader splits raw byte blocks strictly on 4-line FASTQ boundaries via unconditional SIMD `memchr(b'\n')` (with parallel dual-reader decompression for paired `.fq.gz`); workers parse, validate, trim, scan, and format in-place with recycled chunk buffers (zero steady-state `mmap`/`munmap` churn).
- **L2-resident blocked Bloom prefilter + open-addressed 64-bit k-mer table:** pre-expands `hdist=1/2` reference mutations and `mink..k-1` tip k-mers; `ktrim=r` exits immediately on the first matching k-mer while preserving exact `minLoc` and scaffold attribution.
- **Runtime-dispatched C11 SIMD kernels (`csrc/`):** vectorized base validation/clamping, Mott quality fast-path check, `vpshufb` DNA reverse-complement, fused early-exit AVX2/AVX-512 `tbo` overlap ratio scan with bit-exact float accumulation, rolling 2-bit k-mer scanning with software prefetching, and vectorized Phred ASCII serialization.
- **Parallel block gzip output:** each worker compresses its output chunk into a standard RFC 1952 gzip member via `flate2` (`zlib-rs`), concatenated in deterministic chunk order by the writer thread.

## Building from Source

```bash
cargo build --release
cargo test --release
```

## License & Attribution

BSD-3-Clause (`Copyright (c) 2026 jsaldk`). Clean-room native implementation inspired by and CLI-compatible with BBDuk from BBTools / BBMap `38.94` (Brian Bushnell, Lawrence Berkeley National Laboratory, BSD-3-Clause).
