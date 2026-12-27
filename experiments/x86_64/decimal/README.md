# Handwritten x86-64 unsigned decimal formatting

Two assembly routines append unsigned decimal digits. The experiment compares them with [14 original Rust helpers](../../blood/decimal/helpers.json) from 13 tools and the [packed Rust backport](../../blood/ufasta/backport.rs). It measures formatting and tab insertion in memory. Whole-command throughput depends on how much time the tool spends writing numbers.

## Results

On mixed values the assembly batch ran **2.34× as fast as original Rust** and **1.36× as fast as packed Rust**. The mixed range across helpers was 2.06–2.81× and 1.23–1.39× respectively. A Rust loop calling scalar assembly once per value achieved 2.10× and 1.17×.

| Inputs | Batch vs original | Batch vs packed |
|---|---:|---:|
| Single digits | 5.69× | 4.94× |
| 0–99 | 2.38× | 1.68× |
| Full range | 2.19× | 1.19× |
| Boundaries | 2.62× | 1.50× |
| Mixed | 2.34× | 1.36× |

The batch routine beat both Rust versions in each of the 70 pooled comparisons. **Mash's single-digit case** shows why call placement matters. The scalar assembly call from Rust achieved just 0.66× against Mash's existing fast path. Handling a single digit and tab together inside the assembly loop achieved 1.70×.

Every timed case passed two full-buffer comparisons against Rust `Display` per variant before timing. A separate C harness passed 2,000,253 checks against `snprintf`, including canaries around the output, one million consecutive values, one million pseudorandom numbers, powers of ten and two with their neighbors, and the maximum value. It also checked both ends of a protected page, a batch and an empty batch. This samples the 64-bit domain.

## Interfaces

Both functions use Linux x86-64 System V calling conventions, no libc calls and no SIMD extensions.

```c
size_t fb_u64(unsigned char *dst, uint64_t value);
size_t fb_tabbed(unsigned char *dst, const uint64_t *src, size_t count);
```

* [decimal.S](decimal.S) writes exactly 1–20 ASCII bytes with no NUL or padding. Reserve 20 bytes. A bit-length estimate and a power-of-ten comparison determine the endpoint. Multiplication by a reciprocal divides the value into four-digit blocks. A 200-byte table supplies digit pairs.
* [batch.S](batch.S) appends a tab after every number, including the last. The caller must provide disjoint buffers, valid inputs and capacity for `21 * count` bytes without overflow. For numbers below ten it stores the digit and tab together. Otherwise it calls `fb_u64`. Both routines return the number of bytes written.

## Reproduce

Run here on Linux x86-64-v3 with Python 3.10+, GNU-compatible cc and assembler, taskset and rustc. The measured CPU was an AMD EPYC 9V74, logical CPU 4. Choose an allowed CPU. The standalone C test needs only the local files and a C toolchain.

```sh
tmp=$(mktemp -d)
cc -O2 -Wall -Wextra -Werror check.c decimal.S batch.S -o "$tmp/check"
"$tmp/check"
python3 -B compare.py /path/to/fastbio "$tmp/batch.json" --cpu 4
python3 -B compare.py /path/to/fastbio "$tmp/scalar.json" --cpu 4 --scalar
python3 -B summarize.py "$tmp/batch.json" "$tmp/scalar.json"
```

Use a clean checkout with the baseline functions at [262b2dc](https://github.com/jsaldk/fastbio/tree/262b2dca8e17850554d390925573c661264e8fc5). The benchmark imports the [offline harness](../../blood/decimal/README.md) from this experiment tree. If stored separately, pass `--screen /path/to/blood/decimal --refs /path/to/blood/ufasta` to each comparison. Source hashes guard the original functions. Running `python3 -B summarize.py` with no arguments reads the retained [batch](batch.json) and [scalar](scalar.json) samples.

The harness retains the five deterministic 262,144-value inputs, one tab per integer and the two Rust references. Mixed samples take equal shares from 0–99, 0–99,999, 0–99,999,999 and the helper's full range. The batch adapter reserves output space once. The scalar adapter checks spare space and the returned length for each value. All variants reuse a preallocated vector. Buffer preparation, allocation, I/O and verification are outside the timed interval.

Each mode uses two runs of 21 shuffled rounds on one core. Paired speedups divide each Rust time by the assembly time from the same round. The table takes the median of those 42 ratios per helper, then the median across 14 helpers. In the raw samples, the order string uses 0 for original, 1 for assembly and 2 for packed. Nanoseconds follow in that fixed order. The same machine, data and shuffle seed were reused. Several original helpers share code, and their measurements are correlated.

## Integrating the scalar formatter

[build_tools.py](build_tools.py) copies the eleven crates from [#60](https://github.com/jsaldk/fastbio/pull/60) into a fresh directory, links the assembly scalar routine and exercises the twelve wrapper sites. Use a checkout of d430898b8ab4ed1bab904fe4154ba994801f7d42 with its dependencies in the Cargo cache. The locks in this directory pin the four crates without checked-in locks.

```sh
python3 -B build_tools.py /path/to/pr60 "$tmp/eleven" --jobs 2
```

All [11 release builds](builds.json) succeeded. The 24 focused tests passed. Help, version and invalid-option output, including exit status and stderr, matched the 262b2dc binaries in 33 comparisons. Use `--original /path/to/stock-binaries` for prebuilt controls. By default the script builds the unchanged default path in each copy. Full processing speed and error behavior in those eleven tools remain unmeasured.
