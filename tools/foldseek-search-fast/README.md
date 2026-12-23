# Foldseek search | Skip impossible target decoding and count stand-in overlaps in words

Original authors and algorithm credit go to van Kempen et al., [Nature Biotechnology 2023](https://doi.org/10.1038/s41587-023-01773-0). [Source revision](https://github.com/steineggerlab/foldseek/tree/da3e12287c662f91caa07313f83f6731b7ced430) and [licence](LICENSE). GPLv3. This directory contains experimental FastBio changes dated 23 December 2026 and a comparison using extracted upstream logic. No upstream package, models or databases are bundled.

Move the unchanged coverage predicate before fetching and mapping target payloads. Keep the reject counter and candidate order. For stand-in rescoring only, pack stand-in position masks, and intersect dense ordered query positions with 64-bit popcounts. Keep the original loop for short batches, sparse rows or a bitmap table over 8 MiB. Preserve first-winner ties and the empty-region sentinel.

## CPU kernel comparison

160 synthetic configurations matched the complete overlap matrix, winning region and nearest stand-in. The timing covers only that optional loop on 4,096 hits, length 1,024, 16 stand-ins with dense and sparse rows. The speedup requires efficient popcount. Include both ordinary searches and --standin-rescore enabled with multiple stand-ins.

```text
baseline_ms=6.22915 candidate_ms=1.74746 ratio=3.56469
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
python3 native.py "$BASE" "$PILOT" "$QUERIES" "$TARGETS" --threads 1
python3 native.py "$BASE" "$PILOT" "$QUERIES" "$TARGETS" --threads 8
```

Use --extra last for additional upstream flags. Confirm invocation of the accelerated stage in verbose logs. Include small, large and low-coverage cases. Check identical nonempty outputs and medians on the same host, plus peak RSS. Inspect order-only differences manually and retain any failures. Require native qualification before using this outside the isolated checkout.
