# bedops-fast

Clean-room Rust + SIMD drop-in accelerated replacement for the core BEDOPS 2.4.1 genomic interval utilities (`sort-bed`, `bedops`, `bedmap`, `closest-features`, `bedextract`).

Version: `0.3.0`.

Built as a single static-style multi-call binary (`bedops-fast`) dispatching via `argv[0]` symlink name (with optional `-fast`/`_fast` suffix) or explicit subcommand (`bedops-fast <subcommand> ...`).

## Features

- **Unconditional SIMD scanning**: uses `memchr` (AVX2/SSE2) for newline and tab-delimited field scanning with zero-copy `mmap` input.
- **Per-chromosome parallel execution**: O(C log N) binary-search chromosome indexing feeds Rayon worker waves for `bedops`, `bedmap`, `closest-features`, and bucketed parallel `sort-bed`, preserving exact lexicographic output order (`t=1 == t=16` byte-exact determinism).
- **Zero-allocation numeric hot paths**: custom ASCII integer parser, `fast-float2` score parser, `itoa` integer formatter, and zero-allocation fixed-point float formatter.
- **Full CLI drop-in compatibility**:
  - `sort-bed`: BEDOPS stable lexicographic order (`chrom`, `start`, `end`), `--max-mem`, `--tmpdir`, `--check-sort`, `--unique`, `--duplicates`, `--threads`, multi-file, stdin `-`.
  - `bedops`: `-u`/`--everything`, `-m`/`--merge`, `-i`/`--intersect`, `-d`/`--difference`, `-s`/`--symmdiff`, `-p`/`--partition`, `-c`/`--complement` (`-L`), `-e`/`--element-of`, `-n`/`--not-element-of`, `--chop` (`--stagger`), `--chrom`, `--range`, `--ec`, `--header`.
  - `bedmap`: sweep-line mapping and aggregation (`--count`, `--bases`, `--bases-uniq`, `--bases-uniq-f`, `--indicator`, `--sum`, `--mean`, `--median`, `--min`, `--max`, `--min-element`, `--max-element`, `--stdev`, `--variance`, `--cv`, `--mad`, `--kth`, `--tmean`, `--echo`, `--echo-ref-name`, `--echo-ref-size`, `--echo-map*`, `--fraction-*`, `--bp-ovr`, `--exact`, `--range`, `--delim`, `--multidelim`, `--prec`, `--sci`, `--skip-unmapped`, `--chrom`, `--ec`, `--faster`, `--sweep-all`, single-file self-map).
  - `closest-features`: `--closest`, `--dist`, `--no-overlaps`, `--no-ref`, `--no-query`, `--shortest`, `--delim`, `--chrom`, `--ec`, `--header`.
  - `bedextract`: `--list-chr`, `<chrom>` binary-search byte-slice extraction, and `<query> <target>` overlap extraction.

## Benchmarks (v0.3.0)

Matched CPU benchmarks on a 128-thread x86-64 Linux host (median of 5 interleaved runs, 500,000 intervals per file across 24 chromosomes; Peak RSS via `wait4` `ru_maxrss`; output verified SHA-256 byte-exact against v0.2.0 across 15/15 workloads and deterministic `t=1 == t=8 == t=16`):

```text
Workload                     | BEDOPS 2.4.1 | v0.2.0 (16t) | v0.3.0 (16t) | v0.3.0 vs stock | v0.3.0 vs v0.2.0 | 16t RSS | Parity
-----------------------------+--------------+--------------+--------------+-----------------+------------------+---------+-------
sort-bed (500K, 16t)         |       672.1ms|       42.7ms |       43.1ms |          15.61x |            0.99x |  56.0MB | EXACT
sort-bed (500K, 1t)          |       672.1ms|      126.8ms |       98.4ms |           6.83x |            1.29x |  39.0MB | EXACT
bedops -u (500K x 500K)      |       777.9ms|       35.5ms |       24.6ms |          31.60x |            1.44x |  69.0MB | EXACT
bedops -m (500K x 500K)      |       524.8ms|       26.0ms |       20.0ms |          26.19x |            1.30x |  36.0MB | EXACT
bedops -i (500K x 500K)      |       563.1ms|       31.9ms |       23.0ms |          24.49x |            1.39x |  44.0MB | EXACT
bedops -d (500K x 500K)      |       539.1ms|       29.7ms |       22.6ms |          23.91x |            1.32x |  39.0MB | EXACT
bedops -p (500K x 500K)      |       971.5ms|       58.3ms |       39.7ms |          24.50x |            1.47x |  77.0MB | EXACT
bedops -e -1 (500K x 500K)   |       596.1ms|       30.7ms |       23.4ms |          25.50x |            1.31x |  51.0MB | EXACT
bedmap 4-ops (500K x 500K)   |      1236.5ms|       42.4ms |       30.7ms |          40.28x |            1.38x |  45.0MB | NOTE**
bedmap med+sd (500K x 500K)  |      1069.6ms|       38.9ms |       28.6ms |          37.46x |            1.36x |  36.0MB | NOTE**
closest-features (500Kx500K) |       857.5ms|       41.7ms |       30.5ms |          28.11x |            1.37x |  71.0MB | NOTE*
```

\*`closest-features` matches BEDOPS 2.4.1 single-row output across all tested rows; on multi-hit overlapping regions, BEDOPS 2.4.1 exhibits a history-dependent sweep tie-break quirk where the answer depends on preceding rows, while `bedops-fast` remains stateless per row.

\*\*`bedmap` matches v0.2.0 byte-for-byte; vs BEDOPS 2.4.1, 4/500,000 (`--mean`) and 2/500,000 (`--stdev`) rows differ by 1 ULP at the 6th decimal place on exact-halfway IEEE-754 rounding ties.

Note: `bedops-fast` RSS includes OS-resident `mmap` input pages (~21 MB per 500K-interval file). Single-core oversubscription (`taskset -c 0 sort-bed --threads 16`) completes cleanly with no stall.

## Changelog

### v0.3.0
- Replaced multi-pass `memchr` + `parse_u64` coordinate parsing with single-pass `parse_u64_until_tab`, and changed `BedStream` to borrow `path: &'a str` (zero per-chromosome allocations).
- Consolidated `OutBuf` writes to single-match reserved writes and added `OutBuf::push_score`, eliminating the per-row `fbuf` scratch copy in `bedmap`.
- Added 8-bit LSD radix sort (skipping uniform coordinate bytes) with exact stability tie-breaking, last-chromosome lookup caching, single-chunk zero-copy bucket transfer, and direct single-threaded execution (no Rayon pool) in `sort-bed`.
- Added dedicated 2-file streaming `bedops -u` fast path and packed 8-byte `u64` sweep events in `bedops -p` and `bedops -s` (with automatic fallback for coordinates `>= 2^63`).
- Removed chromosome wave synchronization barriers across `bedops`, `bedmap`, `closest-features`, and `sort-bed` for 1.30x-1.47x faster 16-thread wall time while preserving exact `t=1 == t=8 == t=16` determinism.

### v0.2.0
- Fixed `bedmap --kth 0.0` to accept `0.0` and return the minimum score (matching BEDOPS 2.4.1); verified `bedmap --tmean` parity across `n=1..20` and asymmetric bounds.
- Eliminated all compiler and clippy warnings (`cargo clippy --all-targets -- -D warnings`).
- Centralized version reporting via a single `VERSION` constant across all subcommands.
- Pre-sized per-chromosome output buffers in `bedops` and `bedmap` based on slice size and operation, and removed redundant full-bucket scan + nested Rayon sort overhead in `sort-bed`.

## Parity & Verification

- 43/43 byte-exact (`cmp -s`) parity tests passing against BEDOPS 2.4.1 across all 5 utilities (every `bedops` set op, multi-file and external `--max-mem` `sort-bed`, 15-op `bedmap`, all `closest-features` modes, and `bedextract` `--list-chr` and chromosome slicing, plus empty, single-chrom, touching, nested, header, stdin, and `--range` edge cases).
- Deterministic `t=1 == t=16` MD5 verified across 1M-interval `sort-bed`, `bedops -p`, `bedmap`, and `closest-features`.
- Fail-fast non-zero exit verified on malformed BED, `start >= end`, unsorted `--ec` inputs, and missing files at `t=1, 2, 4` (<2s, zero panics, zero deadlocks).

## Build

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

## License

GPL-2.0-only (see `LICENSE`).
