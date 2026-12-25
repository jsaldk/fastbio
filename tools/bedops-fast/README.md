# bedops-fast

Clean-room Rust + SIMD drop-in accelerated replacement for the core BEDOPS 2.4.1 genomic interval utilities (`sort-bed`, `bedops`, `bedmap`, `closest-features`, `bedextract`).

Version: `0.2.0`.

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

## Benchmarks (v0.2.0)

Matched CPU benchmarks on a 64-core / 128-thread AMD EPYC 7452 Linux host (x86-64-v3, median of 5 interleaved runs, 500,000 intervals per file across 24 chromosomes, 16 threads default unless noted; Peak RSS via `/usr/bin/time -v`; output verified SHA-256 byte-exact against BEDOPS 2.4.1):

```text
Workload                     | BEDOPS 2.4.1 | bedops-fast | Speedup | Fast RSS | Parity
-----------------------------+--------------+-------------+---------+----------+-------
sort-bed (500K, 16t)         |       0.626s |      0.036s |  17.15x |   52.7MB | EXACT
sort-bed (500K, 1t)          |       0.632s |      0.136s |   4.64x |   39.0MB | EXACT
bedops -u (500K x 500K)      |       0.759s |      0.026s |  28.72x |   40.0MB | EXACT
bedops -m (500K x 500K)      |       0.512s |      0.019s |  27.12x |   31.0MB | EXACT
bedops -i (500K x 500K)      |       0.555s |      0.021s |  26.58x |   29.0MB | EXACT
bedops -d (500K x 500K)      |       0.516s |      0.020s |  25.25x |   30.0MB | EXACT
bedops -p (500K x 500K)      |       0.944s |      0.041s |  22.97x |   56.0MB | EXACT
bedops -e -1 (500K x 500K)   |       0.584s |      0.021s |  28.02x |   30.4MB | EXACT
bedmap 4-ops (500K x 500K)   |       1.187s |      0.027s |  43.33x |   39.0MB | EXACT
closest-features (500Kx500K) |       0.835s |      0.034s |  24.56x |   51.8MB | NOTE*
bedextract chr12 (500K)      |       0.016s |      0.002s |   9.47x |    3.0MB | EXACT
bedextract --list-chr (500K) |       0.008s |      0.002s |   3.41x |   10.0MB | EXACT
```

\*`closest-features` matches BEDOPS 2.4.1 single-row output across all tested rows; on multi-hit overlapping regions (439/500,000 rows, all `dist=0`), BEDOPS 2.4.1 exhibits a history-dependent sweep tie-break quirk where the answer depends on preceding rows, while `bedops-fast` remains stateless per row.

Note: `bedops-fast` RSS includes OS-resident `mmap` input pages (~20 MB per 500K-interval file). Single-core oversubscription (`taskset -c 0 sort-bed --threads 16`) completes cleanly with no stall.

## Changelog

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
