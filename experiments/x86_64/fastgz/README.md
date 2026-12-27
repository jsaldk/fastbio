# fastgz input blocks in handwritten x86-64

The Linux System V routine in `fill.S` is 47 bytes of machine code. It reads a full block or stops at EOF, retries interrupted reads, and reports both the initialized prefix and any error. The Rust adapter reserves space and exposes only the successful prefix. This experiment targets direct files and first-use standard input. It bypasses Rust buffering, so it must not be used on descriptors with buffered read-ahead.

The temporary fastgz build swaps the compression input loop. The original framing, compressor, worker pool, checksums, output and decompressor remain in place. The 145 bytes of code in `copy.S` and `fill.S` together implement a standalone Linux copier with no libc or Rust runtime. It does no compression.

## Findings

Keep PR 57’s Rust reader. Across 13 complete compression workloads the median of assembly’s per-workload speedups over that reader was **1.002×**, ranging from 0.984× to 1.025×.

| Synthetic input | Assembly vs stock | Assembly vs PR 57 |
|---|---:|---:|
| Repeated text, default pipe | 1.144× | 1.025× |
| Repeated text, 8 KiB pipe | 1.706× | 1.019× |
| Same pipe, 4 MiB blocks | 3.183× | 0.994× |
| Variable logs, default pipe | 1.027× | 1.002× |
| Random bytes, file | 0.987× | 0.996× |

The standalone assembly copier was 1.545× faster than the Rust probe on the default pipe and 1.382× on the smaller pipe. Neither copier performs gzip work.

Compressed bytes matched in all 13 timed cases and 30 additional boundary cases. Python recovered each input. GNU gzip independently verified all timed compressed outputs. Ten successful and ten failing CLI cases matched process status, stdout and stderr, including partial reads followed by EAGAIN. The guard-page and signal tests passed. This is measured parity on these fixtures.

## Replay

Run from this directory in a repository containing commits [262b2dc](https://github.com/jsaldk/fastbio/commit/262b2dca8e17850554d390925573c661264e8fc5) and [PR 57 at e3a9786](https://github.com/jsaldk/fastbio/commit/e3a9786960036295ebe36e4e0fb9719382dd8b1b). Use Linux x86-64, GNU as and ld, gcc, gzip, Rust and Python 3.10+. Choose an available CPU.

```sh
set -eu
repo=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
mkdir "$tmp/old" "$tmp/pr"
git -C "$repo" archive 262b2dca8e17850554d390925573c661264e8fc5 tools/fastgz | tar xf - -C "$tmp/old"
git -C "$repo" archive e3a9786960036295ebe36e4e0fb9719382dd8b1b tools/fastgz | tar xf - -C "$tmp/pr"
cargo build --manifest-path "$tmp/old/tools/fastgz/Cargo.toml" --target-dir "$tmp/stock-target" --locked --release -j2
stock="$tmp/stock-target/release/fastgz"
python3 build.py "$tmp/pr" "$tmp/work"
python3 check_cli.py "$tmp/work" "$stock"
python3 run.py "$tmp/work" --original "$stock" --cpu 2
```

The build script modifies only a temporary crate. The C harness exercises a guard page, exact and short reads, interrupted reads without automatic restart, EBADF and EAGAIN after a partial block. Seven inherited Rust tests use the generic reader. Assembly is checked directly by C and through the real CLI. `check_cli.py` compares process status, stdout and stderr including malformed streams, bad CRCs, nonblocking input and write errors. `run.py` writes raw measurements into the work directory.

## Method

The Python driver and one-worker command share one logical AMD EPYC 9V74 CPU. Timings include process startup, pipe transfer or warm file input and output to /dev/null. Two warmups precede 25 rounds with variant order shuffled. Speedups are medians of paired time ratios. The intervals in `results.json` are percentile estimates from 5,000 paired bootstrap resamples on one shared host. Pipe size -1 means the Linux default of 64 KiB here, 8192 forces a short-read workload and 0 means file input. The fixtures are synthetic text and random bytes. The standalone comparison includes setup, writes and different runtime costs.
