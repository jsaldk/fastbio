# Affine local alignment and traceback

`trace.s` implements a full-matrix Smith–Waterman alignment of one candidate in pure Linux x86-64 assembly. It emits the raw integer score, both spans, identity and gap statistics and an optional run-length CIGAR. The score row uses signed 32-bit cells. A positive signed overflow fails with -75 instead of returning a saturated score. The function uses no external symbols and preserves System V callee-saved registers.

## Build and test

From this directory run the following commands.

```sh
as --64 --fatal-warnings -o trace.o trace.s
nm -u trace.o
python3 -B test_trace.py
```

The Python test assembles the same source, checks for undefined symbols, links a temporary test-only shared object and exercises it via ctypes. It compares all eleven fields and every CIGAR byte against a separate full-matrix implementation. Cases include unequal query and target lengths, masks represented by symbol 20, score 71,400, endpoint ties, independent positional profiles, gaps in both directions, long sequences, insufficient scratch and invalid residue codes.

## Calling convention

The exported function has signature `int asm_sw_trace(const uint64_t args[16], uint64_t out[11])`. Pass args in RDI and out in RSI. Pointers in args are native 64-bit addresses. Each input and output region must be valid and disjoint from scratch. Identity arrays can alias read-only input arrays. The caller must pass correct buffer lengths.

| Input index | Meaning |
|---|---|
| 0, 1 | Query length n and target length m, each at most INT32_MAX |
| 2 | Primary profile, 21 × n unsigned bytes in target-symbol-major order |
| 3 | Primary target, m bytes, symbols 0–20 |
| 4, 5 | Query and target codes for identity, n and m bytes |
| 6, 7 | Optional second profile and target with identical dimensions, both zero for a single profile |
| 8 | Total row bias, up to 255 for single or 510 for dual |
| 9, 10 | Gap open and extension costs, 1 ≤ extension ≤ open ≤ 1,073,741,823 |
| 11, 12 | Private scratch pointer and byte capacity, or both zero for internal mmap and munmap |
| 13, 14 | CIGAR pointer and byte capacity including NUL, or both zero to omit encoding |
| 15 | 0 selects MMseqs gap ties, 1 selects Foldseek gap ties. Dual always selects Foldseek |

Reserve at least `8*(n+1) + n*m + n + m` scratch bytes per worker and `2*(n+m)+1` bytes for CIGAR. A caller-owned scratch area avoids mapping on each candidate. The direction matrix currently consumes one byte per cell. For long pairs, bound peak scratch via caller-side admission according to the host memory budget. A rejected candidate must fail the run rather than be silently skipped.

For an aligned residue pair at zero-based indices i and j, the local update adds `primary[target[j]*n+i] + secondary[target2[j]*n+i] - total_bias` to its diagonal predecessor. Omit the secondary term for single-profile alignment. Supply precomputed profiles with the alignment matrix, its intended scale and composition correction. A prefilter profile may use a different scale. For dual structural scoring, pass 3Di and AA profiles, include the composition correction exactly once, pass AA identity codes and double the base gap costs as in FastBio. Gap lengths k cost `open + (k-1)*extension`.

| Output index | Meaning |
|---|---|
| 0 | Maximum raw score |
| 1, 2 | Query start and end, 1-based inclusive |
| 3, 4 | Target start and end, 1-based inclusive |
| 5 | Alignment columns including gaps |
| 6, 7 | Identities and mismatches among M columns |
| 8 | Gap opens |
| 9 | Encoded CIGAR length in bytes excluding NUL, zero when omitted |
| 10 | Total gap residues |

CIGAR uses M for a residue pair, I for a query-only residue and D for a target-only residue. An empty alignment has all-zero outputs and an empty CIGAR. The function returns zero on success, -22 for invalid arguments or target symbols, -28 for insufficient declared capacity, -75 for score overflow, or a negative Linux mapping error. Discard output on error.

## Equivalence boundary

Maximum score ties select the first target endpoint, then the first query endpoint. The diagonal wins cell ties. Among positive tied gaps, MMseqs uses D before I and Foldseek uses I before D. Extension wins a tied opening. This follows the respective scalar traceback preferences in the FastBio sources. The implementation traces from a full local matrix, so equivalent paths can still differ from upstream reverse-pass or narrow-band choices. The scalar test establishes this recurrence only. Independently compare every field and CIGAR against each complete command on the same input before making parity or timing claims. This function does not implement seeding, significance calibration, structural metrics or hit filtering.
