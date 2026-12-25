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

## License

MIT — see [LICENSE](LICENSE).
