# Matched Swiss-Prot sizes trials

Start in a clean checkout of this change stacked on #73. Use the existing
[offline toolchain and pinned control commits](README.md), including #73
at 314709ed76ca773d2fc84fd76f19c291d8a80aa4, an x86-64-v3 Linux host
with 4 KiB pages and executable, disk-backed local scratch. Keep inputs,
logs and hashes private. Production builds and dispatch are unchanged.

## Submit on a non-Puma CPU allocation

Set CPU_PARTITION and SWISS_PROT to a non-Puma partition and the absolute
path of the full stable, plain reviewed Swiss-Prot FASTA. Record the release
and verify the file against its local release manifest before submission.
The script verifies the reviewed header format and records counts and hashes.
A file of reviewed entries alone cannot establish release completeness.

```bash
set -euo pipefail
s=experiments/native-blood/stream
for state in warm cold; do
    sbatch --parsable --partition="${CPU_PARTITION:?}" \
        "$s/swiss.sbatch" "$state" "${SWISS_PROT:?}"
done
```

Each job writes a manifest and a JSON report named by job ID and cache
state. Use the same host class, release, binaries and allocation for repeats.
Avoid overlapping jobs on the same local storage. For an assembly-only
smoke test from an allocated CPU node, without Blood:

```bash
bash "$s/replay.sh" --asm smoke.json --window --long128 --sample-rss \
    --cycles 1 --file "$SWISS_PROT"
```

## Optional assembly sweep

Append `sweep` after the FASTA path to include the following builds. This
retains every control in the base run. Submit on a non-Puma CPU allocation.
Chain the two states to avoid overlapping their file traffic.

```bash
set -euo pipefail
s=experiments/native-blood/stream
warm=$(sbatch --parsable --partition="${CPU_PARTITION:?}" \
    "$s/swiss.sbatch" warm "${SWISS_PROT:?}" sweep)
printf 'warm %s\n' "$warm"
sbatch --parsable --dependency="afterany:${warm%%;*}" \
    --partition="$CPU_PARTITION" "$s/swiss.sbatch" cold "$SWISS_PROT" sweep
```

For the smaller assembly-only comparison add `--stream-sweep` after
`--window --long128` in the smoke command. GNU as and ld build each
executable directly. The Python harness drives the trials and is outside
the timed command. The new executables use no C library.

| Program | Control | Change |
| --- | --- | --- |
| read512 | stream-asm | Double read requests to 512 KiB |
| read512-seq | read512 | Give the kernel a sequential access hint |
| window-seq | window | Use the same hint on the mapped file handle |
| window-out | window | Stage 192 KiB of output instead of 128 KiB |
| window-carry | window | Cache the first 64 header bytes on refill |
| window-tally | long128 | Reduce AVX2 line counts in batches |
| window-fused | window-tally | Combine the hint, output buffer and header cache |

`CARRY` checks the absolute offset before using a cached prefix. A partial
prefix is left to pread. A longer word continues from the first unread
byte. This affects the header mode. `TALLY` uses byte lanes for up to
63 spans with LF. At most 4 × 63 = 252 increments can reach any one
lane. The scanner widens counts before the next span, a possible marker
or the window tail. The original ordered path resolves the boundary.
The sequential hint is per open file description. Its kernel effect
depends on the filesystem. Unsupported hints fail that run.

The full sweep takes 34 rounds for -i and 32 for -H -i per cycle.
Each extra executable is subject to the same cap, exact comparison and
peak memory rules as the original bounded builds. See `control`,
`speed_vs_control` and `wins_vs_control` for direct paired comparisons.
The fused build is an interaction test. Compare each isolated change
before attributing any gain. Results from this expanded matrix must be
compared within the same run.

## Interpretation

* File 1 is the original release. File 2 preserves the original record
  bytes for proteins of at least 1,000 residues. File 3 wraps all sequences
  at 60. If the third digest equals the first, report it as a repeat.
* Compare stock Rust, packed #56, Blood #65 (index only), #68, #73 stream,
  new stream, #63 assembly, buffered #73, 512 KiB window #73 and long128.
  One base cycle uses 20 balanced rounds for -i and 18 for -H -i. Every run
  must return zero, keep stderr empty and match stock through EOF.
* Before each timed command and each separate memory probe, pre-read or
  request eviction of the private copy and require all or zero input pages
  resident via mincore. The report stores [program, resident pages, total
  pages] in execution order. Partial residency aborts the run. Cold refers
  to Linux input page cache only. Controller and drive caches are unknown.
  No system cache drop or shared file eviction is performed.
* Timing spans fork through wait4, including output. Residency work, cmp,
  setup and three extra RSS observations are outside that interval. Peak RSS
  is the maximum observed across wait4, VmHWM and smaps_rollup. Polling can
  miss peaks. All bounded assembly arms must also pass a separate
  999,424-byte address-space limit and stay below 1,000,000 bytes observed
  RSS. Missing peak readings fail the cache trial. Controls are uncapped.
* Use speed_vs_63 and speed_vs_window, the median paired ratios of reference
  time to arm time. Above 1 favors the arm. Check wins_vs_63, host and raw
  variance. Repeat both cache states independently. A win on long proteins
  needs parity and memory clearance plus repeatable gains over #63 in each
  mode. Report regressions on full and wrapped inputs separately.

## Changes under test

LONG128 folds four 32-byte LF masks and four shifted marker masks by lane.
A zero intersection excludes every LF-marker pair. A possible pair falls
back to the original 64-byte path for ordered resolution. The final 128
bytes use the original sentinel logic. The new path uses the same fixed
window and output buffers. Its throughput has to be measured.

The Blood index-only path retains up to 1,024 owned numeric rows across
reads. The final end offset bounds all fields. Header rows are still
formatted before discarding their input block. Native build tests, parser
edge comparisons, differential assembly fuzzing and the capped replay run
on the target node. No new native timing is claimed here.
