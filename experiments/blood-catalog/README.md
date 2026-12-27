# Handwritten assembly trials for featured FastBio tools

[71 eligible tools](catalog.tsv) · [Raw comparisons](asm-results.json) · [PTX example](tensor/README.md)

New experiments compare standalone Linux x86-64 assembly with a released
FastBio executable. The [Speedups table](../../README.md#speedups) sets
the scope. CI checks the 61 native names against the default installer
and the ten Python names against the table. The inventory records
eligibility. Only the commands below have been tested here.

## Results on real data

[GitHub Actions 52187299709](https://github.com/jsaldk/fastbio/actions/runs/52187299709) · FastBio v3.5.19 · one AMD EPYC 9V74 CPU

| Command and input | Stock ms | ASM ms | Paired gain |
|---|---:|---:|---:|
| BED merge · 4,302 genes | 1.325 | 0.427 | 3.09× |
| Mask intervals · 270 rows | 0.954 | 0.316 | 3.01× |
| BED merge · 800,000 variants | 59.774 | 32.066 | 1.86× |
| Seqtk · 846 reads | 1.194 | 0.371 | 3.23× |
| SeqKit · 846 reads | 1.470 | 0.372 | 3.98× |
| Seqtk · 50,000 reads | 10.658 | 5.118 | 2.08× |
| SeqKit · 50,000 reads | 9.616 | 5.184 | 1.84× |

All 336 timed pairs matched byte for byte. The runner shuffles 24 pairs
in each launch order per input and measures process start through exit,
including stdout. Wall times are medians. Gains are the median of
stock time divided by assembly time within each pair. The runner copies
and fingerprints each fixture immediately before launch. These are
warm-cache CPU trials. Small cases are sensitive to startup cost.

The [previous run](https://github.com/jsaldk/fastbio/actions/runs/52187103726)
on a different EPYC 9V45 returned 0.95× and 1.26× on the two 50,000-read
commands. The earlier assembly staged the entire output. The current
version retains validated spans and reuses a 128 KiB buffer. Host differences
preclude attributing the entire change to buffering. Neither run measures
GPU performance or qualifies a full application.

## Build and replay

Use GNU binutils on Linux x86-64, Python 3.11+ and a private scratch
directory. From this directory, build the three standalone programs.
They use Linux syscalls, without a dynamic loader or runtime library.

```bash
set -eu
bash intervals/build.sh "$D"
as --64 fastq/convert.S -o "$D/convert.o"
ld -z noexecstack -o "$D/convert-asm" "$D/convert.o"
python3 -B verify.py --audit ../..
python3 -B verify.py --candidate "$D/convert-asm"
python3 -B replay.py --tool bedtools-fast --stock "$STOCK" --asm "$D/bed-asm" \
    --fixture "$FIXTURE" -- merge -i in.bed
```

All inputs must be immutable, local, uncompressed regular files. Unsupported
flags and general invalid-input diagnostics are outside these profiles.
For other commands keep the released executables.

* [BEDTools merge](intervals/bed/command.S) accepts `merge -i in.bed`.
  Use LF-separated BED3 with printable non-space chromosome names sorted
  bytewise, then nondecreasing start. Use canonical decimal coordinates
  from zero through 2,147,483,647. Overlapping and touching intervals
  merge. For insertion points, use the expanded bounds for comparisons
  and retain raw coordinates for a singleton. The large trial includes
  all 1,564 zero-length records and emits 781,644 merged rows.
* [BLAST mask formatting](intervals/mask/command.S) accepts the exact
  `--program convert2blastmask -masking_algorithm dust -masking_options default -outfmt interval -in in.fa`
  argument sequence. It prints inclusive lowercase spans in input order,
  starting coordinates at zero for each record. Use nonempty headers
  and sequences of ASCII letters, with wrapping at LF. This formats
  existing masks and does not compute DUST. Both interval programs
  limit input size to 2,147,483,647 bytes and stage output in memory.
* [FASTQ conversion](fastq/convert.S) handles `seq -A in.fq` for seqtk-fast
  and `fq2fa in.fq` for seqkit-fast. Each record must have four LF-delimited
  lines, a nonempty name, nonempty sequence, plus line and quality string
  of matching length. A final LF is optional. The converter keeps 16 bytes
  of span metadata per record and validates the whole input before the
  first write. Very long records bypass the buffer.

[CI](../../.github/workflows/blood-catalog.yml) pins every download and
runs the [interval checks](intervals.py) and [FASTQ checks](four.py).
The BED cases project hg19 GFF gene boundaries and the first three SNP
columns to sorted BED3. The FASTA case removes alignment gaps from UCSC
mm9 chromosome 10 MAF rows, preserving case, strand and order. The FASTQ
cases use SRR14510134 and SRR6357070_1. Staging and decompression occur
outside timing. All comparisons use matching input files and arguments.

## Earlier multi-language comparisons

The [archived four-way run](https://github.com/jsaldk/fastbio/actions/runs/52186436371)
compared the two original interval profiles before insertion-point support.
See [that revision](https://github.com/jsaldk/fastbio/tree/2dc44d0e8890d8b756326c09531fddceb399a566/experiments/blood-catalog)
for its exact build inputs. The following FASTQ results also predate
the assembly buffer change. Use the linked revisions to reproduce them.

### Two real inputs with the vectorized Rust backport

[Raw trials](four-sse2.json) · [GitHub runner](https://github.com/jsaldk/fastbio/actions/runs/52152279697) · [Second input](https://github.com/nf-core/test-datasets/blob/9dd6d014f560e182047992834a8d267214fbccd1/testdata/GSE110004/SRR6357070_1.fastq.gz)

On one Intel Xeon 6975P-C core, all 192 four-way timed rounds matched
the v3.5.19 release. Read the following as paired median speedups for
converting uncompressed FASTQ to stdout. Decompression and input staging
are outside timing. Both conversion commands use the same candidates.

| Command and records | Pure Blood | Rust port | ASM |
|---|---:|---:|---:|
| seqtk-fast seq -A, 846 | 1.390× | 1.340× | 3.119× |
| seqkit-fast fq2fa, 846 | 1.670× | 1.633× | 3.803× |
| seqtk-fast seq -A, 50,000 | 1.051× | 1.063× | 1.117× |
| seqkit-fast fq2fa, 50,000 | 1.172× | 1.200× | 1.247× |

The second file contains 12,776,642 uncompressed bytes. Assembly won 46/48
pairs on seqtk-fast and 48/48 on seqkit-fast for this input. The original
[scalar Rust scan](https://github.com/jsaldk/fastbio/actions/runs/52152130332)
trailed stock on this file at 0.691× and 0.719×. That run used a different
CPU, so compare implementations within each run. These trials do not
establish large-file throughput or a memory advantage.

### First real input with the initial scalar Rust backport

[Raw trials](four-results.json) · [GitHub runner log](https://github.com/jsaldk/fastbio/actions/runs/52151797445) · [Input](https://github.com/ctglab/isoworm/blob/bc7ec483ba62cf36dbb2a943517b01e4d2fca4a7/results/polyA/fastq/SRR14510134/SRR14510134_fastq_1_clean.fq)

Published FastBio v3.5.19, 846 records, 188,685 bytes, one allowed CPU.
Both profiles passed all 48 timed rounds including all 24 launch orders
twice. Stdout, stderr, status and resulting file tree matched in every
invocation. The two profiles share one converter per candidate language.
Paired median ratios above one favor the candidate.

| Command | Pure Blood | Rust port | ASM |
|---|---:|---:|---:|
| seqtk-fast seq -A | 1.375× | 1.199× | 3.172× |
| seqkit-fast fq2fa | 1.718× | 1.484× | 3.869× |

The fastest runs took about 0.29 ms. Startup contributes materially to
these measurements. All four peak RSS readings were 20,260 KiB, consistent
with the Python launcher's high-water mark. No memory win is established.
Do not extrapolate to sustained throughput, compression, wrapped input,
other flags, or the complete applications.

## Private real-data Slurm qualification

Use an immutable checkout on Linux 5.3+ with Python 3.11+ and trusted,
already built executables. Keep the case file and logs private. Each row
describes one command on one approved real corpus. Use a separate array
for each resource class. Only run implementations that have been reviewed
for the selected command. Review the assembly source and binaries,
data provenance and workload coverage before execution. Use only trusted
programs that write within a private staging directory. This runner does
not sandbox executables. SHA-256 checks establish that the reviewed bytes were used.

The private plan is a JSON array with these required keys on every row.

* `tool`, a name from catalog.tsv, and `case`, a per-tool unique label.
* `data_kind` set to `real`, `source` naming the dataset and release,
  `fixture` giving an absolute readable directory, and `inputs` mapping
  every relative filename under it to its lowercase SHA-256.
* `programs`, `sha256` and `commits`, three maps each keyed by
  `stock` and `asm`. Older three- and four-way plans remain readable.
  Values are respectively the absolute
  executable paths, lowercase binary SHA-256 pins and full Git commit IDs.
  Pin dependencies, models and interpreters separately in the environment.
* `argv`, the shared argument vector after the executable name. Refer to
  files in the copied staging directory using relative paths. No shell
  expansion occurs. Use a node-local TMPDIR outside the fixture, with room
  for a full copy plus outputs, stdout and stderr. Stdin is closed.

Run from experiments/blood-catalog. Use an approved partition that excludes
Puma. Confirm the printed coverage and use one submission per ready plan.
The scheduler command below is an example for single-core CPU cases.

```bash
set -eu
umask 077
python3 -B campaign.py "$PLAN" --check > "$PRIVATE/plan-check.json"
cat "$PRIVATE/plan-check.json"
pin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["plan_sha256"])' "$PRIVATE/plan-check.json")
indices=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["array"])' "$PRIVATE/plan-check.json")
sbatch --parsable --partition="$CPU_PARTITION" --cpus-per-task=1 \
    --array="$indices%1" --output="$PRIVATE/%A_%a.log" campaign.sbatch "$PLAN" "$pin"
```

Use absolute private paths. Verify submission and terminal state against
Slurm accounting. The runner records the allocation reported by Slurm,
checks every trial against stock and emits raw paired timings only after
parity succeeds. Linux wait4 peak RSS is a per-process high-water mark,
which can include launcher overhead and does not measure total concurrent
process-tree or GPU memory. File comparisons cover paths, ordinary modes
and bytes. They do not compare timestamps or transient writes. Success is
limited to the stated command and input. Report missing commands, failed
jobs and unavailable inputs separately.

After submission, reconcile one array against the local accounting service.

```bash
python3 -B reconcile.py "$PLAN" "$ARRAY_ID" "$PRIVATE" > "$PRIVATE/report.json"
```

This checks Slurm state and exit code, task ID, node and partition against
each log. It recalculates paired speedups and withholds them for absent or
inconsistent evidence. An exact case counts once toward tool coverage even
if the same tool has multiple exact cases. A tool with one passing case may
still have failed or untested modes. Keep Slurm's original array logs and
the plan unchanged. A log must contain one JSON receipt with original key
order so execution order can be checked.
