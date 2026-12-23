# Foldseek cluster | Fuse diagonal scans and move coverage before decoding

Original authors and algorithm credit go to van Kempen et al., [Nature Biotechnology 2023](https://doi.org/10.1038/s41587-023-01773-0). [Source revision](https://github.com/steineggerlab/foldseek/tree/da3e12287c662f91caa07313f83f6731b7ced430) and [licence](LICENSE). GPLv3. This directory contains experimental FastBio changes dated 23 December 2026 and a comparison using extracted upstream logic. No upstream package, models or databases are bundled.

In the initial structurerescorediagonal pass of structurecluster.sh move the unchanged coverage predicate before target decoding and keep the reject counter. Fuse forward and reverse scans in a single traversal. Only retain reverse score. Preserve the existing asymmetric negative-diagonal operands exactly, including its surprising use of qRevSeqAA. This is a parity pilot. The meaning of those operands merits separate upstream review.

## CPU kernel comparison

8,192 randomized scan pairs checked forward endpoints, score and reverse score, with lengths from 0 to 512 and both operand layouts. Timing uses 8,192 pairs at length 512. The small gain is sensitive to compiler and machine. Check mixed lengths, negative offsets and cascade versus single-step separately.

```text
baseline_ms=22.1494 candidate_ms=20.9178 ratio=1.05888
```

AMD EPYC 9V45, GCC 14.2, one thread, median of seven alternating pairs after warmup. These are isolated synthetic kernel timings. Full workflow performance, real-data equivalence and multithread scaling remain unverified. The scan timings exclude coverage checks and target decoding. Use validated inputs. Earlier rejection can change which malformed data are visited.

## Packed target decoding

The second kernel uses two 256-byte tables per worker. They come from the actual substitution matrices. For codes 0 through 251 the tables encode exactly the quotient and remainder mappings in [StructureUtil.h](https://github.com/steineggerlab/foldseek/blob/da3e12287c662f91caa07313f83f6731b7ced430/src/commons/StructureUtil.h#L84-L109). Code 252 returns X for both outputs. The fast path rejects malformed codes 253–255. Smaller alphabets fall back to upstream decoding. Query masking is unchanged.

The four-way check uses a length-512 query and 16,384 synthetic targets of lengths 128–896 with 8,356,395 uniformly sampled packed bytes in total. The bidirectional coverage threshold varies without changing the targets. The columns below are median milliseconds over eight rotated rounds per threshold on the same host. Stock decodes each target before applying the coverage predicate, lookup changes the decoder, early moves the predicate, and both does both.

| Coverage | Stock | Lookup | Early | Both |
|---|---:|---:|---:|---:|
| 0.0 | 9.452 | 3.451 | 9.628 | 3.428 |
| 0.5 | 9.213 | 4.937 | 9.623 | 3.224 |
| 0.8 | 8.984 | 3.365 | 2.897 | 1.247 |
| 0.9 | 8.945 | 3.255 | 1.348 | 0.627 |

The lookup alone measured 2.74× at zero filtering. Moving the predicate alone was slightly slower at 0.0 and 0.5, where all or 93.6% of residues survived. At 0.8, 4,849 targets and 30.4% of residues survived and the combined kernel measured 7.20×. At 0.9 only 2,242 targets and 13.8% of residues survived. The gains depend heavily on the candidate length distribution and the fraction of time spent decoding packed targets. These timings exclude database access, sequence mapping, alignment, and clustering. Do not combine these ratios with the scan benchmark.

The test checks all valid codes, another 1,000 randomized buffers, all invalid codes, fallback for small alphabets and both output arrays for every retained candidate at all four thresholds. The uninstrumented run and ASan/UBSan with leak detection disabled passed. Full binary parity still needs a packed database fixture.

## Reproduce

From this pilot directory, using a local source mirror with dependencies already present and a fresh isolated checkout at the exact revision in SRC, run

```bash
set -eu
g++ -O3 -std=c++14 -mpopcnt check.cpp -o check
./check
g++ -O3 -std=c++14 -Wall -Wextra -Werror split.cpp -o split
./split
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
