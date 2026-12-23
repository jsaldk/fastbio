# FoldMason | Select ordered Kruskal prefixes for guide trees

Original authors and algorithm credit go to Gilchrist, Mirdita and Steinegger, [Science 2026](https://doi.org/10.1126/science.ads6733). [Source revision](https://github.com/steineggerlab/foldmason/tree/b4fa29907f8b5197212507968874bf04c94945cc) and [licence](LICENSE). GPLv3. This directory contains experimental FastBio changes dated 23 December 2026 and a comparison using extracted upstream logic. No upstream package, models or databases are bundled.

Process the top 4n edges first, then double the next block if the graph is still disconnected. Each block uses the original descending score, ascending query and target order. Previously accepted edges never cross into the unsorted suffix. Use the upstream UnionFind. No change to pair scores, tree balancing, externally supplied trees or MSA refinement. Dense graphs can stop early. Disconnected inputs may pay extra for multiple partitions.

## CPU kernel comparison

500 tied, sparse, disconnected and duplicate-edge graphs matched the full ordered tree edge list. The timing uses 1,024 vertices and 523,776 synthetic edges, a packed edge type and a single-thread std::sort reference. Compare the threaded upstream sort separately.

```text
baseline_ms=42.7993 candidate_ms=6.08533 ratio=7.03319
```

AMD EPYC 9V45, GCC 14.2, one thread, median of seven alternating pairs after warmup. These are isolated synthetic kernel timings. Full workflow performance, real-data equivalence and multithread scaling remain unverified. Any moved coverage check is outside the kernel benchmark. Use validated inputs. Earlier rejection can change which malformed data are visited.

## Reproduce

From this pilot directory, using a local source mirror with dependencies already present and a fresh isolated checkout at the exact revision in SRC, run

```bash
set -eu
g++ -O3 -std=c++14 -mpopcnt check.cpp -o check
./check
test "$(git -C "$SRC" rev-parse HEAD)" = b4fa29907f8b5197212507968874bf04c94945cc
test -z "$(git -C "$SRC" status --porcelain)"
git -C "$SRC" apply --check "$PWD/pilot.patch"
cp fastbio_*.h "$SRC/src/strucclustutils/"
git -C "$SRC" apply "$PWD/pilot.patch"
```

Build this checkout and an unchanged checkout separately with identical upstream compiler, SIMD and thread settings. The local microbenchmark uses an x86 CPU with POPCNT. For native comparisons pass the two executables and local fixtures using Python 3.11+.

```bash
python3 native.py "$BASE" "$PILOT" "$STRUCTURES"/*.pdb --threads 1
python3 native.py "$BASE" "$PILOT" "$STRUCTURES"/*.pdb --threads 8
```

Use --extra last for additional upstream flags. Confirm invocation of the accelerated stage in verbose logs. Include small, large and low-coverage cases. Check identical nonempty outputs and medians on the same host, plus peak RSS. Inspect order-only differences manually and retain any failures. Require native qualification before using this outside the isolated checkout.
