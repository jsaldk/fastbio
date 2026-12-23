# Foldseek cluster | Fuse diagonal scans and move coverage before decoding

Original authors and algorithm credit go to van Kempen et al., [Nature Biotechnology 2023](https://doi.org/10.1038/s41587-023-01773-0). [Source revision](https://github.com/steineggerlab/foldseek/tree/da3e12287c662f91caa07313f83f6731b7ced430) and [licence](LICENSE). GPLv3. This directory contains experimental FastBio changes dated 23 December 2026 and a comparison using extracted upstream logic. No upstream package, models or databases are bundled.

In the initial structurerescorediagonal pass of structurecluster.sh move the unchanged coverage predicate before target decoding and keep the reject counter. Fuse forward and reverse scans in a single traversal. Only retain reverse score. Preserve the existing asymmetric negative-diagonal operands exactly, including its surprising use of qRevSeqAA. This is a parity pilot. The meaning of those operands merits separate upstream review.

## CPU kernel comparison

8,192 randomized scan pairs checked forward endpoints, score and reverse score, with lengths from 0 to 512 and both operand layouts. Timing uses 8,192 pairs at length 512. The small gain is sensitive to compiler and machine. Check mixed lengths, negative offsets and cascade versus single-step separately.

```text
baseline_ms=22.1494 candidate_ms=20.9178 ratio=1.05888
```

AMD EPYC 9V45, GCC 14.2, one thread, median of seven alternating pairs after warmup. These are isolated synthetic kernel timings. Full workflow performance, real-data equivalence and multithread scaling remain unverified. Any moved coverage check is outside the kernel benchmark. Use validated inputs. Earlier rejection can change which malformed data are visited.

## Reproduce

From this pilot directory, using a local source mirror with dependencies already present and a fresh isolated checkout at the exact revision in SRC, run

```bash
set -eu
g++ -O3 -std=c++14 -mpopcnt check.cpp -o check
./check
test "$(git -C "$SRC" rev-parse HEAD)" = da3e12287c662f91caa07313f83f6731b7ced430
test -z "$(git -C "$SRC" status --porcelain)"
git -C "$SRC" apply --check "$PWD/pilot.patch"
cp fastbio_*.h "$SRC/src/strucclustutils/"
git -C "$SRC" apply "$PWD/pilot.patch"
```

Build this checkout and an unchanged checkout separately with identical upstream compiler, SIMD and thread settings. The local microbenchmark uses an x86 CPU with POPCNT. For native comparisons pass the two executables and local fixtures using Python 3.11+.

```bash
python3 native.py "$BASE" "$PILOT" "$STRUCTURES" --threads 1
python3 native.py "$BASE" "$PILOT" "$STRUCTURES" --threads 8
```

Use --extra last for additional upstream flags. Confirm invocation of the accelerated stage in verbose logs. Include small, large and low-coverage cases. Check identical nonempty outputs and medians on the same host, plus peak RSS. Inspect order-only differences manually and retain any failures. Require native qualification before using this outside the isolated checkout.
