# Mixed-linkage guide tree in native Blood

This experiment implements the default `ClusterMethod::Mix { sueff: 0.1 }` path of
[FastBio’s guide tree](https://github.com/jsaldk/fastbio/blob/262b2dca8e17850554d390925573c661264e8fc5/tools/mafft-fast/crates/mafft-tree/src/musclesupg.rs).
It starts with pairwise distances. Its output encodes the complete merge order,
both children and both unrounded branch lengths per join. Pairwise distance
generation, progressive alignment and final alignment formatting are separate
stages. This package has no FFI or child commands.

## Storage and ordering

The input buffer doubles as a mutable, packed triangle of 4n(n−1) bytes.
Row offsets, active links, heights, nearest hits, invalidated rows and the output
are all linear in n. For 3,000 rows, the triangle contains 35,988,000 bytes.
That figure is a storage calculation. Measure process peak RSS independently.

Each live row caches a single winner. During the initial sequential input scan
the first forward tie displaces a backward tie, replicating the source's cyclic
order. A join keeps the lower representative and removes the higher one.
Only a distance increase at a cached winner triggers a full rescan, performed
after unlinking the removed row. The merged row chooses the first minimum in
ascending live order. The global search skips the last live row.

The two products in the mixed update round separately according to Blood's
[noncontracting arithmetic](https://github.com/anomalyco/blood/blob/v0.0.24/std/math.blood)
and the [Linux reference policy](https://github.com/jsaldk/fastbio/blob/262b2dca8e17850554d390925573c661264e8fc5/tools/mafft-fast/crates/mafft-types/src/fp.rs).
The tests include a case where either fused product changes the final bit.

## Build and check

Use the pinned Linux x86-64 Blood v0.0.24 toolchain from
[FastBio PR 72](https://github.com/jsaldk/fastbio/blob/d9d54b52496835e44233910a7c6996100c397d98/.github/workflows/blood-single.yml).
Run in this directory on an x86-64-v3 host with Clang 18.

```sh
set -eu
export BLOOD_TOOLCHAIN=local BLOOD_CLANG=clang-18 BLOOD_CPU=x86-64-v3
blood --version
blood lint
blood test
work=$(mktemp -d)
blood build --release -o "$work/mixedtree"
"$work/mixedtree" < "$INPUT" > "$work/joins.bin"
cmp "$REFERENCE_JOINS" "$work/joins.bin"
```

Set `INPUT` to a fixture and `REFERENCE_JOINS` to that fixture's unrounded
Rust output. Compare the entire stream before accepting a timed run.

## Protocol

All numbers are little-endian. Stdin starts with u64 n in [2, 100000], then
n(n−1)/2 binary64 distances in [0, 10], ordered (0, 1), (0, 2), …, (n−2, n−1).
The program rejects trailing data, truncation and invalid distances with exit
code 2 before writing output. Stdout holds n−1 records in Python struct format
`<QQdd`. Each record contains the retained representative, the removed
representative, the left length and the right length. Representatives use
zero-based input IDs. A retained ID denotes its entire current cluster in all
subsequent records.
