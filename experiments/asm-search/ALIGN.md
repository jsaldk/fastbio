# Standalone mode 1 assembly search

These experimental Linux x86-64 programs use AVX2, FMA and Linux system
calls. Build them in this directory with GNU binutils.

```bash
make align
build/mmseqs-align query.fa target.fa 16 300 15 1 > amino.tsv
build/foldseek-pdb 16 300 30 1 query.pdb first.pdb second.pdb > structures.tsv
build/foldseek-align q.3di.fa t.3di.fa 16 300 30 1 q.aa.fa t.aa.fa > paired.tsv
```

The numbers select threads, maximum prefilter candidates, exclusive ungapped
score floor, and composition correction (0 or 1). The MMseqs cutoff is
0.001 with BLOSUM62 and gap costs 11/1. The Foldseek cutoff is 10 with
dual 3Di and AA profiles and costs 20/2. Columns are
`query,target,nident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,cigar`.
Coordinates are 1-based inclusive. Output is TSV with no header.
Discard partial output on any nonzero exit. Provide two explicit inputs,
including for comparisons of the same sequences.

## Data flow and limits

Both paths use 128 KiB refills, complete-record windows, a stable top-K
merge and a second pass over seekable targets for retained hits. Only
filtered pairs enter affine alignment. The standalone MMseqs command
indexes query byte offsets to match the modulo-32 createdb ordering and
rotates target ordinals for tie ordering. This requires a seekable query
file and roughly eight bytes per query, plus capacity slack. Ordinal-only
prefilter output keeps its original order. Lowercase target residues are
masked for AA prefiltering. For reproducible comparisons use uppercase
sequences with low-complexity masking disabled.

The PDB command encodes a query file and one or more targets into four
sealed Linux memory files, then runs the sibling assembly aligner. Include
the memory files when sizing a run. Reuse paired FASTAs for large searches
to avoid repeated conversion. Paired files must have matching IDs, lengths
and ordering. With two or more threads the launcher encodes the query and target
in parallel and waits for both workers before sealing the files. Each
encoder processes its own list serially. See
[structure/README.md](structure/README.md) for accepted single-model input.
The search reuses a single-node worker pool design across the two score
stages. Per worker, the traceback matrix takes one byte per cell plus row
scratch. Memory also includes query profiles, per-window metadata, K hit
slots per query and retained CIGARs. Very long alignments can exceed a
node's memory budget. No fixed RSS limit is claimed.

The default decoded window is 4 MiB. A record can grow past this size.
Worker counts are capped by the number of tasks in each window. Each
alignment worker reuses up to 4 MiB of traceback and CIGAR space until
the window finishes. Larger pairs use a temporary mapping. Only passing
rows keep a copy of the final CIGAR and ID. Output is flushed on filling
the 64 KiB buffer and after the last row of each query.

For MMseqs queries of at least 32 residues a striped AVX2 screen runs the
same affine recurrence in 32 byte lanes using two rolling rows. It reuses
the worker mapping and stores no path. Gap carries cross lane boundaries.
If a byte might have saturated, run full traceback unconditionally. Otherwise
skip traceback only for zero scores and scores rejected by the same E-value
routine and cutoff. No threshold or ranking changes. The extra striped
profile uses 21 times the query length rounded up to 32 bytes per row.
The Foldseek dual alphabet path goes directly to full traceback.

The AVX2 affine forward pass updates 16 columns at a time with a prefix
maximum for horizontal gaps. A saturated 16-bit score retries with the
32-bit scalar recurrence. MMseqs performs a reverse replay on accepted
hits to select the start. If the start changes or the chosen path leaves
the initial FastBio traceback band, replay the cropped path with half-width
`abs(query_span-target_span)+1`. Double the width until the original optimum
is recovered. This resolves ties without changing the raw score or endpoints.
Traceback, selection and output use a fixed tie
order across threads. MMseqs identity counts reproduce the text database
round trip. See [TRACE.md](TRACE.md) and [STATS.md](STATS.md). Printed
E-values may match while binary64 intermediates differ. Compare every
field, including rank, before relying on a given workload.

Supported scope is CPU mode 1 and the flags in check_align.py. Mode 0
seed lookup, easy-linsearch, geometric ranking, TM-score, LDDT, mmCIF,
compressed input and full upstream option handling are outside this build.
The standalone programs do not load or call upstream or Rust executables.
The independent tests and timing harness do. Production commands are unchanged.

## Native qualification

```bash
make align-check
make align OUT="$PWD/build/tiny-align" ALIGN_FLAGS='--defsym WINDOW=1024 --defsym READ_SIZE=37 --defsym BATCH=3'
# Supply independent FastBio builds at build/mmseqs-fast and build/foldseek-fast.
python3 -B check_align.py build
python3 -B check_many.py --long --knob 4 --bench fastscore.s
python3 -B check_fastscore512.py
```

The optional AVX-512 guard test assembles four variants and skips execution
when the host lacks AVX-512F/BW. No AVX-512 routine is required by the
default aligners. The CI job reports baseline disagreements separately
from internal test failures. An overall successful job does not qualify a
candidate. Inspect each CLI_REPORT and END_TO_END record.

## Paired tuning against divergent references

For separate stock and FastBio builds, use [PAIRED20.md](PAIRED20.md).
That runner supports the stock-specific traceback and scoring flags, the
wide prefilter and an immutable single-thread output for each reference.
The older sweep below expects one output to match both references.

## Twenty complete command trials

Use the same node, input paths and thread budget for all three binaries.
On Slurm request one node and one task with 16 CPUs. On SGE request
16 shared-memory slots on one host. Set EXCLUDE_HOST to the reserved
hostname fragment before running either harness under a scheduler.

```bash
export EXCLUDE_HOST="$RESERVED_HOST_FRAGMENT"
python3 -B tune_commands.py aa "$Q" "$FULL_SP" "$OUT_AA" "$MMSEQS" "$MMSEQS_FAST" --threads 16
python3 -B tune_commands.py ss "$Q_PDB" "$T_PDB" "$OUT_SS" "$FOLDSEEK" "$FOLDSEEK_FAST" --threads 16
```

Use a new directory per run. Each mode builds 20 distinct search executables.
Four decoded buffer sizes (1, 4, 16, 32 MiB) are crossed with five schedules.
The first uses striped AVX2 scoring through 384 positions and a fused
single-target AVX2 kernel beyond. The remaining four extend the striped kernel
across longer queries and schedule 1, 4, 8 or 16 times the worker count
before rounding up to a whole number of tasks per query. Start at 4 MiB,
then prioritize plans with the best measured ratios among exact candidates.
When none qualifies, visit all combinations in a deterministic order.

Every trial records one warmup, two measured runs in opposite orders, wall
time including process and file costs, peak RSS, SHA-256 and ordered byte
comparisons. The top-level directory contains iterations.jsonl and
summary.json, with logs, outputs and manifests in each trial directory.
Exit 2 signals an incomplete sweep and 3 means no plan passed both byte
checks. A ratio above one means assembly was faster. Ratios on mismatching
outputs are diagnostic only. The screening threshold is 2× against both
references. Recheck a frozen candidate on disjoint data with at least four
pairs before reporting a speedup.

```bash
python3 -B bench_align.py aa "$HELD" "$FULL_SP" "$CONFIRM" "$MMSEQS" "$MMSEQS_FAST" "$TRIAL/mmseqs-align" --threads 16 --pairs 4
```

For SS, use a distinct PDB pair and the candidate's foldseek-pdb. For the
separate prefilter-only sweep, run the commands in [WINDOWS.md](WINDOWS.md)
with the optional `--striped` flag for the new batch variants.

## Frozen assembly comparison

Use an independent checkout of 77be07f4ef6ab4c4ae1708b1058f076e211e15e8
at PREVIOUS. Both build directories must be new. For Foldseek, retain
the sibling programs in their respective directories.

```bash
make align
make -C "$PREVIOUS/experiments/asm-search" align OUT="$PWD/build/baseline"
make align OUT="$PWD/build/tiny-align" ALIGN_FLAGS='--defsym WINDOW=1024 --defsym READ_SIZE=37 --defsym BATCH=3 --defsym REUSE_LIMIT=8192'
python3 -B check_buffers.py build
python3 -B bench_align.py aa "$Q" "$FULL_SP" "$OUT_AA" "$MMSEQS" "$MMSEQS_FAST" build/mmseqs-align --baseline build/baseline/mmseqs-align --threads 16 --pairs 4
python3 -B bench_align.py ss "$Q_PDB" "$T_PDB" "$OUT_SS" "$FOLDSEEK" "$FOLDSEEK_FAST" build/foldseek-pdb --baseline build/baseline/foldseek-pdb --threads 16 --pairs 4
```

These are warm comparisons. Input hashing precedes timing. The baseline
ratio is the median of paired old/new command times. The RSS field is
the Linux wait4 high water mark, not a simultaneous process-tree sum.
Exit 4 flags unequal or empty assembly output in this comparison. Exit 3
flags a reference mismatch. Inspect both summaries even on a mismatch.
