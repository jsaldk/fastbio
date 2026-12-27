# fastgz short-read experiment

The default `read_chunk` in [FastBio 262b2dc](https://github.com/jsaldk/fastbio/blob/262b2dca8e17850554d390925573c661264e8fc5/tools/fastgz/src/gzip.rs#L223) zero-fills all remaining space before every read. With 128 reads of 8 KiB that would zero 64.5 MiB to fill a 1 MiB block. The manual Blood port keeps the initialized buffer intact and advances a cursor. The Rust backport does the same, preserving interrupted-read retry and truncating to the valid prefix at EOF or error. Its opt-in Cargo feature is `reuse-input`. Block boundaries, codec, compression level and trailer validation are unchanged.

## Measurements

Single-threaded `fastgz -1 -p 1 -c`, 8 MiB + 17 bytes of repetitive ASCII. Results are median within-round speedups against stock. The direct Rust control initializes once per block. The backport reuses full blocks between calls.

| Block / source | Control | Backport | 95% interval |
|---|---:|---:|---:|
| 1 MiB / file | 1.01× | 1.00× | 0.94–1.08 |
| 1 MiB / default 64 KiB pipe | 1.12× | 1.07× | 0.995–1.190 |
| 1 MiB / 8 KiB pipe | 1.70× | 1.66× | 1.57–1.83 |
| 4 MiB / file | 1.04× | 1.04× | 0.98–1.18 |
| 4 MiB / default 64 KiB pipe | 1.24× | 1.37× | 1.24–1.52 |
| 4 MiB / 8 KiB pipe | 3.43× | 3.39× | 3.10–3.60 |

The largest gain required a small pipe and larger blocks. In that case the median time fell from 44.81 to 12.79 ms with identical 98,956-byte gzip output. At the default 1 MiB block size, variable synthetic logs at level 6 saw 0.97–1.06× across input modes and random binary at level 1 saw 0.99–1.15×. Most of those intervals include 1. The backport had no consistent advantage over the direct control.

Native Blood 0.0.24 tests isolate only the block reader, echoing stdin to stdout with no compression. Relative to the literal port, reuse gave 1.32× on the default pipe and 2.31× with 8 KiB capacity. This identifies a portable loop optimization. The CLI remains Rust throughout.

## Reproduce

Use Linux with Python 3.10+, GNU patch, gzip, Blood 0.0.24, clang 19 and Rust. Start from this directory and point `repo` at a clean checkout of the pinned revision. The script patches a disposable copy. Cargo needs the locked dependencies in its cache.

```sh
repo=/path/to/fastbio
tmp=$(mktemp -d)
cargo fetch --locked --manifest-path "$repo/tools/fastgz/Cargo.toml"
python3 build.py "$repo" "$tmp"
python3 run.py "$tmp" --cpu 2
```

With the patch already applied, build the candidate directly with `cargo build --release --locked --features reuse-input` inside `tools/fastgz`. Blood is only needed for the experiment.

On an AMD EPYC 9V74, the driver and compressor shared one logical CPU. Timings cover process launch, pipe transfer or a warm file read, and output to /dev/null. Two warmups preceded 25 rounds with shuffled variant order. Intervals use 5,000 paired bootstrap resamples on this shared host. All raw samples, fixture hashes and output sizes are in `results.json`. Pipe capacity is -1 for the OS default, 0 for file input and 8192 for the explicit small pipe.

Both Cargo configurations passed all seven tests. All 13 timed compression cases and 30 extra one- and four-worker boundary cases had byte-identical compressed output across builds. Python gzip recovered every input and GNU gzip independently checked all timed compression cases. The native Blood probes echoed the exact input. No production workload or multi-core throughput was measured.
