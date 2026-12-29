# Blood nearest-neighbor experiment

This standalone Blood program implements the active-neighbor search in
[FastBio's MAFFT guide tree](https://github.com/jsaldk/fastbio/blob/262b2dca8e17850554d390925573c661264e8fc5/tools/mafft-fast/crates/mafft-tree/src/musclesupg.rs#L246).
It accepts a **fixed** distance matrix and changing active masks. There is no
foreign function, runtime helper program or alternate implementation in the
executable. The Python checker runs separately.

## Correctness boundary

The [fast-mafft candidate-list approach](https://github.com/yih0nk/fast-mafft/blob/main/CHANGES.md)
motivated this experiment. One pass over the upper triangle retains each row's
16 smallest entries, including the original column order in ties. For fixed
distances and arbitrary changes to active flags, the first active cached entry
is provably first among all active entries. If all 16 expire, scan the entire
row in the original order. Signed zeros tie and the winning bits survive.
NaNs, positive infinity and the initial maximum finite value never win.

The program holds one triangle of 4n(n−1) bytes, 16 candidates per row with
three u64 fields each, one mask and one round of output. First-round setup
can outweigh savings. Only use this benchmark to assess repeated scans.
Changes to matrix entries require updating or rebuilding the cached rows
before another query. Production MAFFT updates distances during each merge.
That integration, the rest of the guide tree and full alignments remain open.
This program cannot establish HomFam alignment speed or overall parity.

## Build and validate

Use the [FastBio PR 72 toolchain](https://github.com/jsaldk/fastbio/blob/d9d54b52496835e44233910a7c6996100c397d98/.github/workflows/blood-single.yml).
Its Linux x86-64 Blood v0.0.24 archive has SHA-256
`e17a873659d8efbc8b772a50fdfda5d4caa34918f03d69b7bbc519028aceda94`.
On an x86-64-v3 host with that compiler and Clang 18 installed, run from
this directory:

```sh
set -eu
export BLOOD_TOOLCHAIN=local BLOOD_CLANG=clang-18 BLOOD_CPU=x86-64-v3
blood --version
blood lint
blood test
work=$(mktemp -d)
blood build --release -o "$work/nearest-blood"
python3 check.py "$work/nearest-blood"
```

The checker compares all output bytes to a direct binary64 scan over 33
fixtures with changing masks, ties, NaNs, infinities and subnormals. It also
checks malformed inputs. To compare with the sibling assembly experiment
once both trees are present, run in the same shell:

```sh
cd ../homfam-asm
make
python3 verify.py ./full ./nearest "$work/nearest-blood"
python3 verify.py --bench ./full ./nearest "$work/nearest-blood"
```

## Binary protocol

All integers and binary64 values are little-endian. Stdin starts with u64
n (1 to 100,000), u64 rounds (1 to 1,000,000), and n(n−1)/2 binary64 values
in upper-triangle row order, omitting the diagonal. Each round supplies n
bytes, each 0 or 1. Stdout emits n records per round, each a zero-based u64
neighbor and its binary64 distance. Inactive rows and rows with no eligible
candidate return index zero and the largest finite binary64. Invalid input
or I/O failure returns exit code 2. Discard output on any failure because
prior rounds may have already been written.
