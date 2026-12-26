# fastgz

Fast, MIT-licensed, pure-Rust parallel RFC 1952 gzip and BGZF compressor/decompressor built on `zlib-rs` (via `flate2`), `crc32fast`, `memchr`, and `crossbeam-channel`. Zero external C library dependencies.

## Thread budget

The default and `-p0` select a budget for each input. A positive `-p N` can
lower the ceiling. The limit includes the calling thread, reader and codec
workers. It cannot exceed 24, available parallelism, a positive
`SLURM_CPUS_PER_TASK`, or the detected CPU quota (rounded down, minimum one).
At a budget of 24, a streaming job uses at most 22 codec workers plus the
reader and writer. In-memory decoding uses up to 23 workers plus the writer.
When fewer than two codec workers fit, the job runs inline.

Auto mode keeps inputs up to 256 KiB inline and sizes regular files by block
count. For compression from stdin it buffers at most 256 KiB plus one byte
before selecting the inline or parallel path. Streaming BGZF decompression
processes the prefix inline, then starts the pool when input crosses that
threshold. Ordinary single-member streaming inflate remains serial.

On Linux, build with `cargo build --release` and run
`python3 check_thread_budget.py target/release/fastgz` to sample live threads
and verify round trips. The unit tests check the budget arithmetic independently.

## Balanced compression and large ordinary gzip (experimental)

The explicit **`--balanced`** flag selects level 4, with the usual 1 MiB
ordinary gzip member size unless overridden by `-b`. A later explicit level
flag takes precedence, just as with `--fast` and `--best`. The default remains
level 6. BGZF retains its own format-specific block size.

```sh
fastgz --balanced -p16 -c input.txt > input.txt.gz
fastgz -dc --parallel-large -p16 input.txt.gz > decoded.txt
# Optional external rapidgzip 0.17.0, installed separately:
fastgz -dc --rapidgzip -p16 input.txt.gz > decoded.txt
```

- **Native `--parallel-large`** targets ordinary concatenated gzip files
  above the existing 512 MiB compressed threshold. It scans an 8 MiB
  compressed window and probes ordered batches of candidate member starts;
  only a contiguous chain with validated DEFLATE termination, CRC32 and ISIZE
  is published. A wave has at most the existing worker budget; speculative
  output acceptance is limited to 2 MiB per member. These are working-set
  controls, not a measured hard RSS limit. Larger members, unusual headers,
  BGZF and corruption retain the existing decoder behavior at a verified
  boundary. Native single-member DEFLATE remains serial.
- **Experimental `--rapidgzip`** is an explicit bridge for seekable ordinary
  gzip files including single-member streams. It uses the separately
  installed upstream executable, CRC verification enabled, and a deliberately
  conservative worker count (at most `(budget - 4) / 2` workers). The native
  default stays pure Rust. This path requires `-dc` or `-t` and a budget of
  at least six threads. No implicit subprocess, source deletion, reused
  index, or silent fallback after an external failure. Aggregate child
  thread and memory peaks must be measured for the exact upstream version
  before recommending it. It is a qualification path, not a verified hard
  process-tree thread bound.
- The [rapidgzip project](https://github.com/mxmlnkn/rapidgzip) uses
  speculative DEFLATE block discovery and reconstruction of the preceding
  32 KiB dictionary. For a future native arbitrary-single-member decoder,
  compare that technique with checkpoints and an ordered CRC-combining
  validator. The native implementation here only speculates at independent
  gzip member boundaries. No copied upstream source.

### Reproduce large-file benchmarks

Use `bench_large_decode.py` with pinned baseline and candidate binaries and
local, non-sensitive files (one traditional single-member and one independent
multi-member gzip, ideally each >512 MiB compressed; include BGZF separately).
The script records interleaved file-to-file and null-sink passes, SHA-256
parity for actual file outputs, elapsed time, memory, process-tree thread
samples, exact compressed/uncompressed bytes, and reference rapidgzip
verified-decode timing. It also measures separately generated and reused
rapidgzip indexes. It never uses a shared or preexisting index, replaces an
original, or clears system page caches. Record warm/first-pass behavior
separately. See `--help`. Retain the current release defaults until native
qualification, corruption tests, actual peak thread counts and speed/RSS
results are reviewed.

## Features

- Drop-in gzip-compatible CLI (`-d`/`--decompress`, `-t`/`--test`, `-c`/`--stdout`, `-k`/`--keep`, `-f`/`--force`, `-p N`/`--threads N`, `-1..-9`, `--fast`, `--best`, `--bgzf`, `-b`/`--block-size`, `-q`/`--quiet`, `--version`, `--help`, files or stdin).
- **Parallel compression:** bounded ordered pipeline producing standard multi-member RFC 1952 gzip streams (default 1 MiB blocks) or valid BGZF streams (`--bgzf`, 64 KiB max compressed blocks with `BC` extra field and 28-byte EOF marker). Fully readable by `gzip -d`, `zcat`, `pigz -d`, Python `gzip`, and BGZF-aware tools.
- **Parallel decompression:**
  - Exact `BSIZE`-indexed parallel inflate for BGZF streams.
  - SIMD `memchr` candidate scan with full deflate + CRC-32 + ISIZE verification for concatenated multi-member gzip streams (cannot accept false positives).
  - Fast single-stream `zlib-rs` streaming inflate fallback for single-member gzip streams and stdin.
- Reuses per-worker `Compress`/`Decompress` states with non-blocking recycled buffer pools (deadlock-free by construction).

## Build

```bash
cargo build --release --offline
cargo test --release --offline
cargo clippy --all-targets --offline -- -D warnings
```

## Benchmark (50.00 MiB Illumina-like FASTQ, level 6)

Measured on a 128-core Linux x86_64 host (local NVMe scratch, 1 cold + 2 warm runs; reported throughput uses best warm time relative to uncompressed 50.00 MiB). All outputs verified byte-exact by SHA-256 against the original input and cross-checked with `gzip -dc`, `pigz -dc`, and Python `gzip`.

### Compress (level 6)

```
Tool                     Cold      Warm    MB/s     Size   Ratio   RSS    Parity
gzip -6 (1t)             6.876s    7.021s     7.1   17.80M  0.356    1.0M OK
pigz -6 -p 1             4.924s    4.872s    10.3   17.82M  0.356    2.0M OK
pigz -6 -p 8             0.791s    0.769s    65.0   17.82M  0.356    4.0M OK
pigz -6 -p 16            0.606s    0.478s   104.6   17.82M  0.356    6.0M OK
fastgz -6 -p 1           1.684s    1.680s    29.8   17.45M  0.349    3.0M OK
fastgz -6 -p 8           0.382s    0.348s   143.9   17.45M  0.349   25.0M OK
fastgz -6 -p 16          0.334s    0.314s   159.3   17.45M  0.349   43.0M OK
fastgz -6 --bgzf -p 16   0.381s    0.286s   174.7   17.94M  0.359    7.0M OK
```

### Decompress

```
Input / Tool             Cold      Warm    MB/s     RSS    Parity
single / gzip -dc (1t)   1.060s    1.114s    44.9    1.0M  OK
single / pigz -dc -p 1   0.981s    0.745s    67.1    2.0M  OK
single / pigz -dc -p 16  0.772s    0.773s    64.7    2.0M  OK
single / fastgz -dc -p 1 0.764s    0.749s    66.8    2.0M  OK
multi  / gzip -dc (1t)   0.890s    0.955s    52.3    1.0M  OK
multi  / pigz -dc -p 16  0.994s    0.978s    51.1    2.0M  OK
multi  / fastgz -dc -p 1 0.640s    0.674s    74.2    2.0M  OK
multi  / fastgz -dc -p 8 0.600s    0.640s    78.1   49.0M  OK
multi  / fastgz -dc -p16 0.761s    0.497s   100.5   65.0M  OK
bgzf   / gzip -dc (1t)   1.432s    0.923s    54.2    1.0M  OK
bgzf   / fastgz -dc -p 8 0.695s    0.631s    79.2   20.0M  OK
bgzf   / fastgz -dc -p16 0.858s    0.824s    60.7   20.0M  OK
```

## BGZF Interoperability & Benchmark (50.00 MiB FASTQ, level 6)

Measured on a 128-core Linux x86_64 host (local NVMe scratch, 1 cold + 2 warm runs, `timeout 30` per command, `/usr/bin/time` max RSS; throughput uses best warm time relative to uncompressed 50.00 MiB). Compared against `htslib 1.3.2` `bgzip`, `pigz`, and `gzip`. `libdeflate-gzip` and `rapidgzip` were not installed on the test host and are omitted.

### Compress (BGZF vs `bgzip` / `pigz` / `gzip`)

```
Tool                       Cold      Warm    MB/s     Size   Ratio    RSS   Parity
gzip -6 (1t)               7.187s    7.306s     6.8   19.16M  0.383    2.0M OK
pigz -6 -p 1               5.187s    5.261s     9.5   19.18M  0.384    2.0M OK
pigz -6 -p 8               0.647s    0.891s    56.1   19.18M  0.384    3.0M OK
pigz -6 -p 16              0.340s    0.586s    85.3   19.18M  0.384    6.0M OK
bgzip 1.3.2 -@ 1           4.689s    4.664s    10.7   19.85M  0.397    2.0M OK
bgzip 1.3.2 -@ 8           0.961s    1.022s    48.9   19.85M  0.397   56.0M OK
bgzip 1.3.2 -@ 16          0.759s    0.862s    58.0   19.85M  0.397   64.0M OK
fastgz -6 --bgzf -p 1      1.283s    1.524s    32.8   19.78M  0.396    2.0M OK
fastgz -6 --bgzf -p 8      0.404s    0.452s   110.7   19.78M  0.396    4.0M OK
fastgz -6 --bgzf -p 16     0.096s    0.247s   202.6   19.78M  0.396    7.0M OK
```

`fastgz -6 --bgzf` is 3.1x faster than `bgzip -@ 1` (1t), 2.3x faster at 8t (14x lower RSS), and 3.5x faster at 16t (9.1x lower RSS; 2.4x faster than `pigz -p 16`, 29.6x faster than `gzip`).

### Decompress (bidirectional BGZF)

```
Input / Tool                     Cold      Warm    MB/s     RSS   Parity
gzip.gz / gzip -dc (1t)          0.347s    1.042s    48.0    2.0M OK
gzip.gz / pigz -dc -p 16         0.852s    0.850s    58.8    2.0M OK
gzip.gz / fastgz -dc -p 1        0.741s    1.112s    45.0    2.0M OK
pigz.gz / pigz -dc -p 16         1.451s    0.767s    65.2    2.0M OK
hts.bgzf / gzip -dc (1t)         1.715s    1.032s    48.4    2.0M OK
hts.bgzf / bgzip -dc (1t)        0.844s    0.894s    55.9    2.0M OK
hts.bgzf / fastgz -dc -p 1       0.936s    0.865s    57.8    2.0M OK
hts.bgzf / fastgz -dc -p 8       1.521s    0.973s    51.4   22.0M OK
hts.bgzf / fastgz -dc -p 16      1.190s    1.115s    44.9   23.0M OK
fast.bgzf / gzip -dc (1t)        1.465s    1.400s    35.7    2.0M OK
fast.bgzf / bgzip -dc (1t)       1.050s    1.072s    46.6    2.0M OK
fast.bgzf / fastgz -dc -p 1      1.086s    1.004s    49.8    2.0M OK
fast.bgzf / fastgz -dc -p 8      1.885s    1.400s    35.7   22.0M OK
fast.bgzf / fastgz -dc -p 16     2.659s    1.597s    31.3   23.0M OK
```

Under shared-host load, 50 MiB BGZF decompression is small enough that `-p 1` matches or beats `bgzip -dc` and `gzip -dc` while avoiding thread fan-out overhead.

### Interoperability & Fail-Closed Checks

- **Bidirectional byte-exact parity (SHA-256):** `bgzip -dc` reads `fastgz --bgzf` output byte-exact; `fastgz -dc` (`-p 1`, `-p 8`, `-p 16`) reads `bgzip` output byte-exact.
- **Format detection & indexing:** `htsfile` identifies `fastgz --bgzf` output as BGZF-compressed data; `tabix -p vcf` indexes a `fastgz --bgzf` VCF and returns exact region hits (`chr1:500-700`, 3/3 records); `bcftools-fast view -H` reads all 99/99 records.
- **Fail-closed error handling:** both `-t` and `-dc` exit non-zero (`1`) on truncated BGZF, bad-CRC BGZF, truncated multi-member gzip, and bad-CRC multi-member gzip inputs.

## Compression-Level Sweep & Multi-Chromosome `tabix` Parity

Measured on a 128-core Linux x86_64 host (local NVMe scratch, 50.00 MiB synthetic Illumina-like FASTQ, 1 cold + 2 warm runs, `/usr/bin/time` max RSS; throughput uses best warm time relative to uncompressed 50.00 MiB). `htslib 1.3.2` `bgzip` has no compression-level flag and always compresses at its fixed default (level 6). Bidirectional SHA-256 decompress parity checked with `fastgz -dc -p 16`, `gzip -dc`, and `bgzip -dc` (via stdin for `.bgzf` outputs because `bgzip 1.3.2` ignores non-`.gz` suffixes on positional arguments).

### Level Sweep (`1`, `6`, `9`)

```
Tool                         Cold      Warm    MB/s     Size   Ratio    RSS   Parity
gzip -1 (1t)               0.910s    1.122s    44.6   20.06M  0.401    1.0M  OK
pigz -1 -p 16              0.059s    0.256s   194.9   20.08M  0.402    6.0M  OK
fastgz -1 -p 16            0.059s    0.295s   169.3   27.41M  0.548   54.0M  OK
fastgz -1 --bgzf -p 16     0.044s    0.299s   167.3   27.82M  0.556    6.0M  OK
gzip -6 (1t)               3.437s    3.626s    13.8   13.87M  0.277    1.0M  OK
pigz -6 -p 16              0.190s    0.353s   141.8   13.89M  0.278    6.0M  OK
bgzip 1.3.2 -@ 16 (def=6)  0.519s    0.524s    95.4   14.77M  0.295   64.0M  OK
fastgz -6 -p 16            0.082s    0.230s   217.1   13.86M  0.277   43.0M  OK
fastgz -6 --bgzf -p 16     0.058s    0.220s   227.5   14.63M  0.293    6.0M  OK
gzip -9 (1t)               5.029s    5.181s     9.7   13.69M  0.274    1.0M  OK
pigz -9 -p 16              0.278s    0.435s   114.9   13.71M  0.274    6.0M  OK
fastgz -9 -p 16            0.266s    0.478s   104.5   13.80M  0.276   42.0M  OK
fastgz -9 --bgzf -p 16     0.176s    0.375s   133.5   14.71M  0.294    6.0M  OK
```

At default level 6 on the shared host, `fastgz -6 --bgzf -p 16` is 2.4x faster than `bgzip 1.3.2 -@ 16` (10.7x lower RSS, slightly smaller output: 14.63M vs 14.77M) and 1.6x faster than `pigz -6 -p 16`. At level 1, `zlib-rs` produces a larger stream than `gzip`/`pigz` (27.41M vs 20.06M), whereas levels 6 and 9 match `gzip`/`pigz` ratios within 0.002.

### Multi-Chromosome `tabix` Random-Access Parity

A sorted 5,000-record synthetic VCFv4.2 (`chr1`..`chr5`, 1,000 records each, positions `100..100000` step `100`) was compressed with `bgzip 1.3.2` and `fastgz -6 --bgzf -p 16`, checked with `htsfile` (detected as `VCF version 4.2 BGZF-compressed variant calling data`), verified byte-exact on full bidirectional decompress (`bgzip -dc` and `fastgz -dc -p 16`), and indexed with `tabix -p vcf`:

```
Region              bgzip 1.3.2              fastgz --bgzf            Parity
chr1:100-1500       15 (3f241c27d557)        15 (3f241c27d557)        OK
chr2:20000-25000    51 (e4120762afe8)        51 (e4120762afe8)        OK
chr3:50000-50500     6 (53d03b501dce)         6 (53d03b501dce)        OK
chr4:75000-80000    51 (5a4617ff81cd)        51 (5a4617ff81cd)        OK
chr5:99000-100000   11 (52075de4ffcb)        11 (52075de4ffcb)        OK
```

## Streaming Pipe Mode, Decompress Scaling & Edge Cases (100.00 MiB FASTQ)

Measured on a 128-core Linux x86_64 host (local NVMe scratch, 100.00 MiB synthetic Illumina-like FASTQ, 453,930 records; `multi.gz` 26.15 MiB ratio 0.262, `multi.bgzf` 27.64 MiB ratio 0.276; 1 cold + 2 warm runs, `/usr/bin/time` max RSS; throughput uses best warm time relative to uncompressed 100.00 MiB). All outputs verified byte-exact by SHA-256 against the original input.

### Streaming `stdin`/`stdout` Pipe Round-Trip (`cat -> compress -> decompress`)

```
Pipeline                                     Cold      Warm     MB/s     RSS   Parity
cat | gzip -c -6 | gzip -dc                14.402s   14.363s      7.0    3.0M  OK
cat | pigz -c -6 -p 16 | pigz -dc -p 16     0.620s    0.617s    162.2    6.0M  OK
cat | fastgz -c -6 -p 16 | fastgz -dc       0.309s    0.317s    315.3   43.0M  OK
cat | fastgz -c -6 --bgzf -p 16 | fastgz -dc 0.235s   0.246s    406.3    7.0M  OK
```

In streaming pipe mode, `fastgz -6 --bgzf -p 16` is 58.4x faster than `gzip -6` (14.363s -> 0.246s) and 2.5x faster than `pigz -6 -p 16` (0.617s -> 0.246s) at 7.0M max RSS.

### Multi-Member & BGZF Decompress Scaling (`1t` / `8t` / `16t`)

```
Input / Tool                  Cold      Warm     MB/s     RSS   Parity
multi / gzip -dc (1t)        0.493s    0.484s    206.5    1.0M  OK
multi / pigz -dc -p 16       0.321s    0.320s    312.4    2.0M  OK
multi / fastgz -dc -p 1      0.170s    0.169s    593.1    2.0M  OK
multi / fastgz -dc -p 8      0.078s    0.078s   1276.7   46.0M  OK
multi / fastgz -dc -p 16     0.061s    0.059s   1681.0   62.0M  OK
bgzf  / fastgz -dc -p 1      0.177s    0.176s    566.7    2.0M  OK
bgzf  / fastgz -dc -p 8      0.076s    0.074s   1345.6   30.0M  OK
bgzf  / fastgz -dc -p 16     0.055s    0.051s   1973.4   31.0M  OK
```

On 100.00 MiB multi-member gzip, `fastgz -dc -p 16` is 8.2x faster than `gzip -dc`, 5.4x faster than `pigz -dc -p 16`, and 2.9x faster than `fastgz -dc -p 1`. On BGZF, `fastgz -dc -p 16` reaches 1973.4 MB/s (3.5x faster than `-p 1`, 31.0M max RSS).

### Edge-Case Integration Suite

`tests/edge_cases.rs` verifies end-to-end CLI SHA-256 round-trip parity and `gzip -dc` / `bgzip -dc` interoperability for empty 0-byte input, 1-byte input, exact 64 KiB (65,536-byte) and 65,280-byte BGZF block boundaries, and concatenated multi-member gzip streams (>= 128 KiB parallel scan trigger).

## Iterations T5–T14 (Measured Keep/Revert Receipts)

Measured on a 128-core Linux x86_64 host (local scratch, medians over repeated runs, `/usr/bin/time` max RSS, SHA-256 byte-exact parity). Baselines: `gzip 1.10`, `pigz 2.6`, `bgzip (htslib) 1.3.2` (`rapidgzip`, `libdeflate-gzip`, and `igzip` not installed; `libdeflate.so.0` probed via `ctypes`).

- **T5 (`read_chunk` short-read fix) — KEEP (`-13` LOC):** Resize once outside the loop and reuse initialized buffer instead of repeated `resize`/`truncate` zero-fill. Verified with `t5_read_chunk_fragmented_and_partial_eof` (`128B` max read into `256 KiB` chunks). Python pipe harness overhead dominated wall time (`frag128B_8M`: `0.165s -> 0.184s`, `frag512B_32M`: `0.348s -> 0.362s`, `frag4K_32M`: `0.268s -> 0.259s`, all `3.0M` RSS).
- **T6 (bounded out-of-order compression memory) — KEEP:** Slot-gated `pending + in_flight <= threads * 2 + 2` plus shared `cancelled: AtomicBool` for read/compress/write errors and broken stdout pipes (`t6_broken_pipe_exits_cleanly` PASS). Skewed `64 MiB` (`1 MiB` random + `63 MiB` fast, `-9 -p 16`): `0.072s / 38.0M` -> `0.083s / 39.0M` RSS; broken pipe exits `rc=1` in `0.048s` (no hang).
- **T7 (block-size sweep, 100 MiB repetitive FASTQ, level 6) — KEEP `DEFAULT_BLOCK_SIZE = 1M`:** At `p=16`, `256K` hits `1,439.5 MB/s` (`12.0M` RSS, `3.50M` out) vs `1M` `1,135.1 MB/s` (`37.0M` RSS, `3.38M` out) vs `4M` `728.0 MB/s` (`107.0M` RSS, `3.35M` out). Defaults kept until both throughput and output size qualify on realistic data; `-b 256K` documented as a fast low-RSS tuning knob.
- **T8 (level 1 & level 9 sweep vs `gzip`/`pigz`) — KEEP (no silent level change):** On `100 MiB` repetitive FASTQ (`p=16`), `fastgz -9` runs `937.0 MB/s` (`0.107s`, `3.20M`) — **2.21x** faster than `pigz -9 -p16` (`423.4 MB/s`, `2.99M`) and **34.3x** faster than `gzip -9` (`27.3 MB/s`, `2.97M`). On realistic Illumina-like FASTQ (`64 MiB`, `1t`), `zlib-rs` level 1 emits `45.42M` vs `libdeflate -1` `30.28M` (see T12); levels are never silently remapped.
- **T9 (remove speculative `remainder * 4` in inflate) — KEEP:** Capped initial reservation (`64 KiB` BGZF, `min(rem*2, 1 MiB)` ordinary) + `16 MiB` per-member speculative cap + bounded `256 KiB` streaming fallback (`t9_oversized_member_and_false_positive_magic` PASS). On `200 MiB` realistic FASTQ multi-member decode (`p=16`): `0.175s` -> **`0.166s`** (`1,206.2 MB/s`, `127.0M` RSS).
- **T10 (bounded parallel BGZF streaming decode for pipes & files >512 MiB) — KEEP:** `decompress_stream_auto` with concat EOF block support, ordered writes, strict backpressure, error cancellation, and seamless non-BGZF fallback (`t10_bgzf_streaming_concat_and_non_bgzf_fallback` PASS; `tabix` `11/11`, truncated/corrupt pipe fail-closed). `200 MiB` BGZF pipe (`-p 16`): `0.596s` -> **`0.058s`** (**3,440.0 MB/s**, `4.0M` RSS, **10.3x** vs base, **12.8x** vs `bgzip 1.3.2 -@ 16`).
- **T11 (200 MiB ordinary gzip, single- vs multi-member, realistic FASTQ) — BENCHMARKED:** Sizes: `fastgz multi=91.03M`, `fastgz bgzf=92.51M`, `gnu=93.72M`, `pigz=93.81M`. Single-member `gnu.gz`: `gzip -dc 1.494s`, `pigz -dc -p16 0.971s`, **`fastgz -dc -p16 0.740s`** (**2.02x** `gzip`, **1.31x** `pigz`). Single-member `pigz.gz`: `gzip -dc 1.514s`, `pigz -dc -p16 0.993s`, **`fastgz -dc -p16 0.747s`**. Multi-member: `pigz -dc -p16 0.919s`, **`fastgz -dc -p16 0.163s`** (`1,224.3 MB/s`, **5.64x** `pigz`).
- **T12 (CPU codec & CRC cost, 64 MiB realistic FASTQ, 1t) — BENCHMARKED (pure-Rust default kept):** `libdeflate_crc32` = **`10,654.2 MB/s`** (`0.0060s`, <4% of 1t inflate). `libdeflate` vs `zlib-rs` compress (`1t`): `-1` `121.0 MB/s / 30.28M` vs `131.2 MB/s / 45.42M`; `-6` `44.5 MB/s / 28.07M` vs `30.0 MB/s / 29.13M` (**1.48x** faster, `-3.6%` size); `-9` `17.1 MB/s / 27.78M` vs `6.3 MB/s / 29.97M` (**2.70x** faster, `-7.3%` size). Inflate `-6` (`1t`): `libdeflate` `430.3 MB/s` vs `zlib-rs` `~336 MB/s` (**1.28x**). Optional `libdeflate` backend flagged as top future codec lever.
- **T13 (real `fq_stats` C consumer, 200 MiB realistic FASTQ, `653,318` reads / `gc=0.5000`) — BENCHMARKED:** Plain file `0.329s` (`608.5 MB/s`), **`fastgz -dc -p16 | fq_stats (bgzf)` `0.336s` (`595.8 MB/s`, 97.9% of raw file speed)**, `bgzip -dc -@16` `0.791s` (`252.8 MB/s`), `fastgz -dc -p16 (multi.gz)` `0.862s` (`232.1 MB/s`), `pigz -dc -p16` `0.924s` (`216.5 MB/s`).
- **T14 (held-out 1.5 GiB realistic FASTQ, `710.5 MiB` BGZF >512 MiB threshold, `699.1 MiB` multi.gz) — PASS:**
  - Compress `-6 --bgzf -p 16`: **`2.651s` (`579.3 MB/s`, `6.0M` RSS)** vs `bgzip 1.3.2 -@ 16` `9.547s` (`160.9 MB/s`, `257.0M` RSS) = **3.60x** faster, **42.8x** lower RSS.
  - Compress `-6 -p 16` (multi): **`3.123s` (`491.9 MB/s`, `45.0M` RSS)** vs `pigz -6 -p 16` `8.833s` (`173.9 MB/s`) = **2.83x** faster.
  - Decompress `710.5 MiB` BGZF (`-dc -p 16`): `BASE` `4.509s` (`340.6 MB/s`) -> **`NEW` `0.407s` (`3,775.1 MB/s`, `4.0M` RSS)** = **11.1x** vs base, **13.9x** vs `bgzip 1.3.2 -@ 16` (`5.650s`), SHA-256 exact (`63386cc43fb6598e`).
  - Decompress `699.1 MiB` multi.gz (`-dc -p 16`): `pigz` `7.058s` (`217.6 MB/s`), `NEW` `4.558s` (`337.0 MB/s`, `3.0M` RSS, streaming fallback >512 MiB).

## License

MIT — see [LICENSE](LICENSE).
