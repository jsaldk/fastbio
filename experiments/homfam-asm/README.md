# Exact nearest-neighbour scans in Linux x86-64 assembly

An isolated CPU experiment for the search order of `find_nearest` in
[FastBio's MAFFT tree builder](../../tools/mafft-fast/crates/mafft-tree/src/musclesupg.rs).
It tests the candidate list idea from
[fast-mafft](https://github.com/yih0nk/fast-mafft/blob/main/CHANGES.md).
All three binaries use only GNU as, ld, SSE2 and Linux syscalls. Python
generates fixtures, runs a separate oracle and records measurements.

```sh
make audit
make check
taskset -c 2 make bench  # select an allowed logical CPU
python3 verify.py ./full ./nearest /path/to/another/implementation
```

The two scan binaries share a source. `full` performs a fresh scan.
`nearest` uses that strategy for one mask. For multiple masks it builds a
stable list of up to 16 closest neighbours per row during the first scan,
including inactive neighbours. A list costs 256 bytes per row. Every omitted
neighbour is at least as late in the stable ordering as every retained one.
Thus the first active candidate wins. If all 16 are inactive the routine
rescans the entire row. At equal distance, the forward interval wins over
the lower interval, then the smaller index wins. No floating-point sums
are reordered.

**Scope.** The triangle is immutable within one invocation. Changing
distances during a tree merge requires maintaining or invalidating the
cache. Reusing these lists blindly across such updates would be incorrect.
This measures one scan kernel on synthetic data. Full guide trees, HomFam
alignments and default tool behaviour remain separate.

## Binary protocol

All fields are little-endian. Stdin starts with two unsigned 64-bit counts,
`n` in 1..100000 and `rounds` in 1..1000000. The next n(n−1)/2 binary64
entries are the strict upper triangle in row order, starting at (0,1).
Each round supplies n bytes of 0 or 1. One indicates active. Stdout has n
records per round, each a zero-based u64 neighbour followed by its binary64
distance. For active i, visit active j strictly above i in ascending order,
then active j below i in ascending order, accepting only a strict improvement
over the current minimum. Inactive rows and rows without an improvement
emit (0, f64::MAX). The executable exits 2 on invalid counts, illegal masks
or short input. Consume output only on success. Input beyond the specified
rounds is rejected.

## Measurement

`make bench` first runs byte comparisons against the Python oracle. It then
compares complete SHA-256 digests with `full` for each timed case. The timing
includes the small `measure` launcher, process creation and file I/O. The
launcher forks after Python has been replaced, so Linux wait4 measures the
child's peak RSS without counting fixture generator memory. Each variant
gets a warm-up then seven runs in alternating order. The report gives median
elapsed milliseconds and maximum peak RSS in KiB. Dense fixtures use 95%
to about 46% active rows. Sparse fixtures use 5%. An initial cache build
can cost more than it saves on sparse masks.
