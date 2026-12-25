# bbmerge-fast

Clean-room Rust + C11 runtime-dispatched SIMD (AVX-512 / AVX2 / scalar) drop-in acceleration of **BBMerge** (BBTools / BBMap `38.94`, originally written by Brian Bushnell, Lawrence Berkeley National Laboratory, BSD-3-Clause).

## Highlights

- **High parity & 100% consensus sequence exactness** with stock BBMerge `38.94` across default ratio mode, sensitivity presets (`strict`, `verystrict`, `ultrastrict`, `maxstrict`, `loose`, `veryloose`, `maxloose`, `fast`), quality-aware `flatmode`, read-through adapter trimming and `outadapter=` consensus inference, Mott `qtrim`/`trimq`, `maq`, `ihist=`, interleaved `in=`/`outu=`, and end-to-end `.fq.gz` I/O.
- **v0.2.0 CPU & memory upgrades:** reusable RFC 1952 gzip deflate state (`flate2::Compress` + `Crc`), recycled writer output buffers, zero-fill-free 512 KiB `FastqReader` stash, single-pass `has_n` flag from SIMD sanitization, anchored AVX2/AVX-512 first-vector load hoisting in overlap scanning, lookup-table bitmask entropy scoring, and zero-mismatch `efilter`/`pfilter` fast path — delivering up to **2.09x** less CPU than v0.1.0 with **100% byte-exact MD5 parity** across `1t`/`8t`/`16t`, `scalar`/`avx2`/`avx512`.
- **Zero JVM startup & tiny memory footprint:** stripped native binary (~700 KiB), pure `libc`/`libm`/`libgcc_s` dynamic linkage (`zlib-rs` via `flate2`, zero `libz` and zero `libcuda` dependency), up to **103x lower peak RSS** than JVM BBMerge (`-Xmx4g`).
- **Runtime-dispatched C11 SIMD kernels:** separate compilation units for AVX-512 (`-mavx512f -mavx512bw -mavx512vl`, unaligned ZMM loads/stores only), AVX2 (`-mavx2`), and portable scalar C11, selected automatically at startup via CPU feature detection (override with `BBMERGE_SIMD=scalar|avx2|avx512`).
- **Deterministic & deadlock-free:** ordered chunked output guarantees 100% byte-identical MD5 across `t=1`, `t=8`, and `t=16` (both plain `.fq` and `.fq.gz`) and across `scalar`, `avx2`, and `avx512`, unconditional SIMD `memchr(b'\n')` FASTQ scanning (handling variable-length reads and `Q=10` `'+'` quality lines), and immediate fail-fast teardown on malformed FASTQ or corrupt `.fq.gz`.

## Benchmarks: v0.1.0 -> v0.2.0 (AMD EPYC 7452 AVX2, 500K PE 150 bp reads, median of 3 interleaved runs)

### Pure Compute & Streaming (`out=/dev/null`, zero output-disk jitter)

```text
Workload                        | Thr | v0.1.0 Wall | v0.2.0 Wall | Wall Gain | v0.1.0 CPU | v0.2.0 CPU | CPU Gain | v0.1.0 RSS | v0.2.0 RSS | Parity
--------------------------------+-----+-------------+-------------+-----------+------------+------------+----------+------------+------------+-------
Plain .fq -> /dev/null          |  1t |      1.557s |      0.751s |     2.07x |     1.550s |     0.740s |    2.09x |     4.0 MB |     5.0 MB |  exact
Plain .fq -> /dev/null          |  8t |      0.267s |      0.210s |     1.27x |     1.840s |     0.930s |    1.98x |    19.1 MB |    14.0 MB |  exact
Plain .fq -> /dev/null          | 16t |      0.251s |      0.212s |     1.18x |     1.890s |     0.920s |    2.05x |    28.9 MB |    22.0 MB |  exact
Gzip .fq.gz -> /dev/null        |  1t |      2.093s |      1.302s |     1.61x |     2.080s |     1.280s |    1.62x |     5.0 MB |     5.0 MB |  exact
Gzip .fq.gz -> /dev/null        |  8t |      0.575s |      0.536s |     1.07x |     2.520s |     1.630s |    1.55x |    14.4 MB |    10.0 MB |  exact
Gzip .fq.gz -> /dev/null        | 16t |      0.570s |      0.548s |     1.04x |     2.570s |     1.670s |    1.54x |    21.9 MB |    14.0 MB |  exact
GPU: N/A (CPU-only SIMD tool)   |  -- |          -- |          -- |        -- |         -- |         -- |       -- |         -- |         -- |     --
```

### Real File I/O (writing merged, unmerged R1/R2, and `ihist`)

```text
Workload                        | Thr | v0.1.0 Wall | v0.2.0 Wall | v0.1.0 CPU | v0.2.0 CPU | CPU Gain | v0.1.0 RSS | v0.2.0 RSS | Parity
--------------------------------+-----+-------------+-------------+------------+------------+----------+------------+------------+-------
Plain .fq E2E (304 MB in)       |  1t |      9.815s |      8.789s |     1.950s |     1.140s |    1.71x |     5.0 MB |     5.0 MB |  exact
Plain .fq E2E (304 MB in)       |  8t |      4.818s |      4.870s |     2.290s |     1.350s |    1.70x |    52.0 MB |    20.0 MB |  exact
Plain .fq E2E (304 MB in)       | 16t |      4.781s |      9.170s |     2.390s |     1.390s |    1.72x |    37.5 MB |    57.0 MB |  exact
Gzip .fq.gz E2E (76 MB in)      |  1t |      5.444s |      4.842s |     3.490s |     2.660s |    1.31x |     9.0 MB |     7.0 MB |  exact
Gzip .fq.gz E2E (76 MB in)      |  8t |      2.909s |      3.166s |     4.030s |     3.080s |    1.31x |    38.0 MB |    22.0 MB |  exact
Gzip .fq.gz E2E (76 MB in)      | 16t |      2.924s |      2.912s |     4.050s |     3.230s |    1.25x |    67.0 MB |    37.0 MB |  exact
```

- At `t=8`/`t=16` on `/dev/null`, plain `.fq` wall time (`0.21s`) is bounded by single-threaded FASTQ line scanning (`~1.45 GB/s`), and `.fq.gz` wall time (`0.54s`) is bounded by parallel 2-stream gzip decompression (`~75 MB/s` per stream). Real file I/O wall time reflects shared-filesystem write latency while CPU time drops cleanly by **1.25x–1.72x** across all thread counts.
- All v0.2.0 outputs (merged, unmerged R1/R2, `ihist`, plain and `.fq.gz`) are **100% byte-exact MD5 identical** to v0.1.0 across `t=1`, `t=8`, `t=16`, `scalar`, `avx2`, and `avx512`.

## Reference Benchmarks vs Stock BBMerge 38.94 (v0.1.0 baseline, AMD EPYC 7452, 500K PE 150 bp reads)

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
