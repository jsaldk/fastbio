# bedops-fast

Clean-room Rust + SIMD drop-in accelerated replacement for the core BEDOPS 2.4.1 genomic interval utilities (`sort-bed`, `bedops`, `bedmap`, `closest-features`, `bedextract`).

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

## Benchmarks

Matched CPU benchmarks on a 64-core / 128-thread AMD EPYC 7452 Linux host (x86-64-v3, median of 3 interleaved runs, 1,000,000 intervals across 24 chromosomes, 16 threads default unless noted; Peak RSS via `/usr/bin/time -v`; output verified SHA-256 byte-exact against BEDOPS 2.4.1 on every workload):

```text
Workload                     | BEDOPS 2.4.1 | bedops-fast | Speedup | Fast RSS | Parity
-----------------------------+--------------+-------------+---------+----------+-------
sort-bed (1M, 16t)           |       1.477s |      0.090s |  16.35x |   96.8MB | EXACT
sort-bed (1M, 1t)            |       1.493s |      0.294s |   5.08x |   76.0MB | EXACT
bedops -m (1M x 1M)          |       1.034s |      0.043s |  23.98x |   74.0MB | EXACT
bedops -i (1M x 1M)          |       1.212s |      0.047s |  25.51x |   84.0MB | EXACT
bedops -d (1M x 1M)          |       1.069s |      0.046s |  23.15x |   79.8MB | EXACT
bedops -e -1 (1M x 1M)       |       1.329s |      0.049s |  27.31x |   79.3MB | EXACT
bedops -p (1M x 1M)          |       2.276s |      0.096s |  23.79x |  128.7MB | EXACT
bedmap 4-ops (1M x 1M)       |       2.798s |      0.076s |  36.69x |   87.0MB | EXACT
closest-features (1M x 1M)   |       1.775s |      0.069s |  25.81x |   86.1MB | EXACT
bedextract chr12 (1M)        |       0.038s |      0.005s |   7.49x |    3.0MB | EXACT
bedextract --list-chr (1M)   |       0.013s |      0.006s |   2.06x |   12.0MB | EXACT
```

Note: BEDOPS 2.4.1 static binaries report 54.0 MB Peak RSS on `sort-bed` and <2 MB (`ru_maxrss` = 0 KB) on streaming ops; `bedops-fast` RSS includes OS-resident `mmap` input pages (~40 MB per 1M-interval file). Single-core oversubscription (`taskset -c 0 sort-bed --threads 16`) completes cleanly with no stall.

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
