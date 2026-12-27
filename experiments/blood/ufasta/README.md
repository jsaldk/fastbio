# Decimal formatting in ufasta-fast

This is a manual Rust → Blood → Rust experiment on the decimal formatter in FastBio [262b2dc](https://github.com/jsaldk/fastbio/blob/262b2dca8e17850554d390925573c661264e8fc5/tools/ufasta-fast/src/fasta.rs#L433). The patch applies to an isolated Rust function and adds the upstream MIT license. It has no Blood runtime dependency.

## Results on AMD EPYC 9V74

Median paired speedup vs FastBio's original Rust across 30 timed rounds, with a descriptive 95% bootstrap interval for the backport. The Rust control uses a two-digit lookup table.

| CLI input | Control | Backport | Interval |
|---|---:|---:|---:|
| Short | 1.157× | 1.280× | 1.255–1.297 |
| Medium | 1.096× | 1.128× | 1.097–1.144 |
| Long | 0.979× | 0.988× | 0.965–1.035 |

The short CLI case took 46.29 ms at baseline and 35.68 ms after the backport. It beat the Rust control by 1.112× in paired rounds. On medium inputs the advantage over that control was uncertain. On long inputs there was no clear gain over either comparator. The optimized and original binaries were 631,424 and 631,936 bytes respectively.

| Formatter | Lengths + offsets | Full range |
|---|---:|---:|
| Blood literal | 0.943× | 0.990× |
| Blood standard library | 1.432× | 2.251× |
| Direct Rust control | 1.473× | 1.493× |
| Rust backport | 1.531× | 1.731× |

All parity checks passed. The two measured Rust builds have identical executable code sections, as does the release CLI built from the final patch, which includes a passing unit test. The cut in formatting work only helps when that work takes up an appreciable share of command runtime.

## What changed

The original formatter emits one digit per division. A literal port to Blood establishes the comparison. A second native Blood build uses its standard library's `Bytes.push_u64`. In Blood 0.0.24 the latter takes a fast path that packs eight decimal digits into one 64-bit word. To inspect that implementation in a Blood package, run `blood show std.bytes.Bytes.push_u64`, `blood show std.write_decimal_fit20` and `blood show std.swar_pack_8`.

The Rust backport adapts that packed arithmetic and the decimal-length estimate. It uses safe byte appends and truncation, works in eight-digit blocks for large integers and keeps the existing public interface. The direct Rust control consumes pairs of digits using a small table. Both optimizations avoid external crates.

## How to reproduce

On Linux x86-64-v3 with Blood 0.0.24, clang 19, GCC 14, Rust 1.101.0, GNU ar and Python 3, start in this directory. Use a clean FastBio checkout at the pinned revision and an empty temporary build directory. Adjust the CPU number for the local affinity mask. There are no downloads during the test.

```sh
repo=/path/to/fastbio
tmp=$(mktemp -d)
git -C "$repo" apply --check "$PWD/decimal.patch"
python3 build.py "$repo" "$tmp"
cargo test --locked --offline --manifest-path "$tmp/pkg_backport/Cargo.toml"
rustc -C overflow-checks=yes -O --edition=2021 exhaust.rs -o "$tmp/exhaust"
"$tmp/exhaust"
python3 run.py "$tmp" --cpu 2
python3 analyze.py "$tmp/results.json"
```

The build script copies the crate into three independent directories. The two native Blood harnesses are generated from the same package with a single call-site substitution. Use `python3 analyze.py results.json repeat.json` for the supplied pooled summary. Each CLI binary uses the original Cargo release profile and auto-detected SIMD. Kernel-only Rust and Blood builds both target x86-64-v3 with overflow checks enabled. The native Blood harness is only used for the kernel.

## Reading the results

The in-process kernel timer includes decoding consecutive little-endian 64-bit numbers from memory, formatting them with line separators, and appending into preallocated output. Input loading, initial allocation and writing the result to stdout are excluded. Results can reflect different first-touch memory costs between runtimes. The offsets workload reuses the 1.5 million length, start and end values of the short CLI fixture. The full-range workload adds 254 boundary cases to 600,000 uniform random unsigned integers.

Each CLI timing covers launching a new process, reading a warm local file, formatting all sizes and offsets, and sending stdout to /dev/null. Inputs contain synthetic ASCII X characters. Short means 500,000 records of 20–110 characters. Medium means 170,000 records of 200–600 characters. Long means 24,000 records of 3,000–5,000 characters. The single-threaded command is `ufasta-fast -j 1 sizes -i`. This trial does not measure storage contention, gzip, production corpora, multi-thread speed, GPU work or other FastBio tools.

Every timed workload first passes full byte equality against an independent Python oracle. Twenty extra combinations compare the three Rust CLIs on boundary cases including empty records, missing final newlines and CRLF, with different output options. The exhaustive test checks packed digits and unpadded Rust output independently for all integers from 0 through 99,999,999. It does not enumerate all 64-bit values.

Every run pins one logical CPU and uses two warm-up rounds then 15 timed rounds with the implementations shuffled within each round. Speedup is the median of within-round time ratios. It can differ from the ratio of the two medians. The paired percentile bootstrap resamples rounds 10,000 times and reports a descriptive 95% interval. All samples are retained, including noticeable scheduling outliers on this shared host. Repeated trials share hardware, input and randomization order. Their intervals describe timing variability here and do not estimate generalization across machines or datasets.
