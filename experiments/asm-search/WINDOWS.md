# Buffered FASTA experiments

Run `make window-check` in this directory on a Linux x86-64 AVX2/FMA host.
The unchanged default build produces the mapped #78 control. The optional
`make windows` target assembles both alphabets as standalone static programs
in `build/normal` and `build/tiny` with the same arguments and output format.
No application defaults change.

Each database uses an independent buffered read cursor. The reader decodes
runs of 32 uppercase letters with AVX2 and handles mixed case, wrapping, CRLF
and split headers across refills. A window ends only at a record boundary.
The last record can exceed the nominal limit. Its arena grows geometrically
with the longest record. A bad input can leave partial stdout, so discard
output after any nonzero exit.

The normal build uses 128 KiB refills, 4 MiB decoded windows, at most 32
queries per batch and 65,536 bytes of buffered output. It replays the
seekable target for each query batch. The tiny build forces 37-byte refills,
1 KiB windows and three-query batches. Memory also includes the descriptor
arrays, per-worker query scratch, the batch by window score bytes and O(K)
ranked hits per query. It does not grow with the full target file size for
fixed record lengths, thread count and K.

A stable counting pass keeps each window's best K. The merge orders packed
keys by (255 minus score, original target ordinal) so equal scores at a
boundary preserve input order. Self hits use global indices. The verification
suite includes byte comparisons against mapped assembly for long queries,
wrapped sequences, ties, self hits, multiple query batches, saturation and
output buffer rollover. Also run `make check` against the FastBio CPU code.

## Twenty native tuning trials per alphabet

Prepare disjoint query FASTAs for tuning and confirmation with known hits.
Include full-length proteins on both sides of the register cutovers. Use
the same full target for both sets and a fresh output directory per run.
From this directory, inside a single-node 16 CPU allocation, run

```bash
set -eu
export EXCLUDE_HOST=puma
make window-check audit oracles
python3 -B check_fastscore.py
python3 -B tune20.py aa "$AA_TUNE" "$FULL_SP" "$AA_CONFIRM" "$AA_OUT" --threads 16
python3 -B tune20.py ss "$SS_TUNE" "$FULL_3DI" "$SS_CONFIRM" "$SS_OUT" --threads 16
```

The scheduler checks in bench.py support one Slurm task or a shared-memory
SGE parallel environment with all slots on this host. See KERNELS.md for
the five score variants. The four plans use 1, 4, 16 or 32 MiB decoded
windows with corresponding read sizes of 64, 128, 512 or 1024 KiB and
batches of 16, 32, 32 or 64 queries. Each kernel runs on the 4 MiB plan
first. Measured median speed ratios by kernel and plan prioritize the
remaining configurations. All 20 combinations must be attempted.

Times include process startup, input and output. Record one warmup, then
paired AB and BA against the #78 mapped executable. Each output must be
nonempty and match a one-thread FastBio scorer byte for byte in original
order. Keep the observations, stderr, manifest and iterations.jsonl even
if no candidate wins. Freeze the best candidate winning in both orders,
then confirm on held-out queries against both references at 1, 4 and 16
threads. These are warm-cache mode 1 screening workloads. The 2× flag
is per reference and thread count. Full stock and FastBio commands need
a separate end-to-end comparison before drawing a conclusion about search.
