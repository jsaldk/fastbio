# fastgz

Fast, MIT-licensed, pure-Rust parallel RFC 1952 gzip and BGZF compressor/decompressor built on `zlib-rs` (via `flate2`), `crc32fast`, `memchr`, and `crossbeam-channel`. Zero external C library dependencies.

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

## License

MIT — see [LICENSE](LICENSE).
