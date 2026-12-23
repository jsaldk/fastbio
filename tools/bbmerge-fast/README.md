# bbmerge-fast

Clean-room Rust + C11 runtime-dispatched SIMD (AVX-512 / AVX2 / scalar) drop-in acceleration of **BBMerge** (BBTools / BBMap `38.94`, originally written by Brian Bushnell, Lawrence Berkeley National Laboratory, BSD-3-Clause).

## Highlights

- **High parity & 100% consensus sequence exactness** with stock BBMerge `38.94` across default ratio mode, sensitivity presets (`strict`, `verystrict`, `ultrastrict`, `maxstrict`, `loose`, `veryloose`, `maxloose`, `fast`), quality-aware `flatmode`, read-through adapter trimming and `outadapter=` consensus inference, Mott `qtrim`/`trimq`, `maq`, `ihist=`, interleaved `in=`/`outu=`, and end-to-end `.fq.gz` I/O.
- **Zero JVM startup & tiny memory footprint:** stripped native binary (~688 KiB), pure `libc`/`libm`/`libgcc_s` dynamic linkage (`zlib-rs` via `flate2`, zero `libz` dependency), up to **103x lower peak RSS** than JVM BBMerge (`-Xmx4g`).
- **Runtime-dispatched C11 SIMD kernels:** separate compilation units for AVX-512 (`-mavx512f -mavx512bw -mavx512vl`), AVX2 (`-mavx2`), and portable scalar C11, selected automatically at startup via CPU feature detection (override with `BBMERGE_SIMD=scalar|avx2|avx512`).
- **Deterministic & deadlock-free:** ordered chunked output guarantees 100% byte-identical MD5 between `t=1` and `t=16` (both plain `.fq` and `.fq.gz`) and between `scalar` and `avx2`, unconditional SIMD `memchr(b'\n')` FASTQ scanning (handling variable-length reads and `Q=10` `'+'` quality lines), and immediate fail-fast teardown on malformed FASTQ or corrupt `.fq.gz`.

## Benchmarks (AMD EPYC 7452, 500K PE 150 bp Illumina reads, median of 3 runs)

Matched head-to-head against stock BBMerge `38.94` (`bbmerge.sh -Xmx4g ordered=t`, identical `t=1` and `t=16` thread budgets, real file I/O writing merged, unmerged R1/R2, and `ihist`):

```text
Workload                             | Thr | Stock Wall | Fast Wall | Speedup | Stock CPU | Fast CPU | CPU Gain | Stock RSS | Fast RSS | RSS Gain
-------------------------------------+-----+------------+-----------+---------+-----------+----------+----------+-----------+----------+---------
CPU: 500K PE 150 bp (plain .fq)      |  1t |     15.19s |     4.74s |   3.20x |    18.08s |    2.10s |    8.61x |  515.1 MB |   5.0 MB |   103.0x
CPU: 500K PE 150 bp (plain .fq)      | 16t |      6.33s |     4.43s |   1.43x |    33.97s |    2.60s |   13.07x |  318.7 MB |  84.4 MB |     3.8x
CPU: 500K PE 150 bp (.fq.gz E2E)     |  1t |     11.70s |     4.06s |   2.88x |    19.32s |    3.37s |    5.73x |  402.6 MB |   9.0 MB |    44.7x
CPU: 500K PE 150 bp (.fq.gz E2E)     | 16t |      3.22s |     0.89s |   3.62x |    43.57s |    4.33s |   10.06x |  310.7 MB |  70.0 MB |     4.4x
GPU: N/A (CPU-only SIMD tool)        |  -- |         -- |        -- |      -- |        -- |       -- |       -- |        -- |       -- |       --
```

- Plain `.fq` at `16t` writes ~330 MB of uncompressed FASTQ and hits storage write bandwidth while using **13.07x less CPU** (`2.60s` vs `33.97s`). End-to-end compressed `.fq.gz` reaches **560K PE reads/s** (`0.89s`, **3.62x wall speedup**, **10.06x CPU gain**).
- On smaller cohorts (2K–50K pairs), eliminating JVM startup delivers **20–40x** wall-clock speedups.

## Parity Verification Matrix vs Stock BBMerge 38.94

Evaluated on a 2,000-pair realistic 150 bp paired-end cohort (overlapping 160–285 bp inserts, 55–145 bp read-through inserts with TruSeq adapters, marginal 6–14 bp overlaps, non-overlapping pairs, low-quality tails, and tandem repeats) against stock BBMerge `38.94` (`-Xmx2g ordered=t`):

```text
#  | Scenario                   | StockM | FastM | Decision Agree | Seq Exact | Qual Exact
---+----------------------------+--------+-------+----------------+-----------+-----------
1  | Default PE (ratiomode)     |   1486 |  1479 |         98.65% |   100.00% |    100.00%
2  | strict=t                   |   1399 |  1421 |         97.70% |   100.00% |    100.00%
3  | verystrict=t               |   1132 |  1156 |         97.60% |   100.00% |    100.00%
4  | ultrastrict=t              |    899 |   984 |         92.65% |   100.00% |     99.54%
5  | maxstrict=t                |    879 |   937 |         92.40% |   100.00% |     99.76%
6  | loose=t                    |   1551 |  1563 |         98.30% |   100.00% |    100.00%
7  | veryloose=t                |   1606 |  1608 |         96.80% |   100.00% |    100.00%
8  | maxloose=t                 |   1655 |  1654 |         97.35% |   100.00% |    100.00%
9  | fast=t                     |   1493 |  1479 |         97.20% |   100.00% |    100.00%
10 | flatmode=t ratiomode=f     |   1385 |  1388 |         95.95% |   100.00% |     98.81%
11 | qtrim=rl trimq=10          |   1429 |  1417 |         98.80% |   100.00% |    100.00%
12 | maq=10                     |   1386 |  1379 |         98.65% |   100.00% |    100.00%
13 | Interleaved in=/outu=      |   1486 |  1479 |         98.65% |   100.00% |    100.00%
14 | End-to-end .fq.gz          |   1486 |  1479 |         98.65% |   100.00% |    100.00%
15 | outadapter= + ihist=       |   1486 |  1479 |  Exact TruSeq Read1/2 consensus & ihist TSV
16 | Determinism & oversub      |   t=1 == t=16 (plain & .fq.gz), scalar == avx2, taskset -c 0 t=8: 100% MD5 exact
```

## Usage

Drop-in `key=value` CLI compatible with `bbmerge.sh` (JVM flags `-Xmx*`, `-Xms*`, `-da`, `-ea`, `-eoom`, `eoom` are accepted and ignored):

```bash
# Paired-end merge with unmerged outputs and insert-size histogram
bbmerge.sh -Xmx4g in1=R1.fq.gz in2=R2.fq.gz out=merged.fq.gz \
  outu1=unmerged_R1.fq.gz outu2=unmerged_R2.fq.gz ihist=ihist.txt t=16

# Strict merging with read-through adapter inference
bbmerge.sh in1=R1.fq.gz in2=R2.fq.gz out=merged.fq.gz \
  outadapter=adapters.fa strict=t t=16

# Interleaved input/output with Mott quality trimming and average quality filter
bbmerge.sh in=interleaved.fq.gz out=merged.fq.gz outu=unmerged.fq.gz \
  qtrim=rl trimq=10 maq=10 t=16

# Print active SIMD dispatch level and build info
bbmerge-fast --info
```

## Architecture

- **Unconditional SIMD `memchr(b'\n')` FASTQ scanning:** reader parses 4-line FASTQ records without fixed-length assumptions (supporting variable-length reads and `Q=10` `'+'` quality lines), with parallel dual-reader `.fq.gz` decompression via `flate2` (`zlib-rs`) and strict malformed/truncated/count-mismatch validation.
- **Two-pass tight-cap C11 SIMD overlap scanner (`csrc/`):** AVX-512 (`_mm512_cmpneq_epi8_mask`), AVX2 (`_mm256_cmpeq_epi8` + `popcnt`), and scalar backends run a tight `max_ratio`-bounded first pass (exiting on the first 32–64 byte vector for non-matching shifts) and skip the secondary margin pass whenever `best_ratio * ratio_margin <= max_ratio`.
- **Vectorized Phred consensus merge:** SIMD base sanitization, R2 reverse-complement, Bayesian Phred consensus quality computation (`max(q1,q2) + min(q1,q2)/4` on match, `|q1-q2|` on mismatch, `N` at ties), and ASCII `+33` formatting.
- **Deadlock-free ordered multi-threaded pipeline:** bounded queues with explicit `close()`/`abort()` broadcast wakeups guarantee clean fail-fast exit under any reader, worker, or writer error, paired with recycled batch buffers and deterministic per-chunk RFC 1952 gzip compression.

## Building from Source

```bash
cargo build --release
cargo test --release
```

## License & Attribution

BSD-3-Clause (`Copyright (c) 2026 jsaldk`). Clean-room native implementation inspired by and CLI-compatible with BBMerge from BBTools / BBMap `38.94` (Brian Bushnell, Lawrence Berkeley National Laboratory, BSD-3-Clause).
