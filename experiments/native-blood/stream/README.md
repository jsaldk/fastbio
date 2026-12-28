# Bounded-memory ufasta index

## Preferred standalone build

[Build and check ufasta-sizes](ports/README.md) with **window-seq**.
This uses a reusable 512 KiB mapping, sequential file advice and 128 KiB
output staging for `-i` and `-H -i` on stable regular files. The installed
CLI and the historical comparison builds are unchanged. The same directory
contains isolated SeqKit and Seqtk experiments.

## Historical read control

The [assembly trial](stream.S) links the exact decimal formatter from
[#63](https://github.com/jsaldk/fastbio/tree/8c12c6693099531ad39d0b19b247ff2de7705fe5/experiments/x86_64).
It replaces the whole-file mapping with a 256 KiB read buffer, a 128 KiB
output buffer and an 8 KiB first-word scratch area. It needs Linux x86-64-v3.
The assembly interface is `stream-asm [-H] -i FILE`. The [Blood trial](main.blood)
uses the same record semantics and is described below. Everything is opt-in.

## Opt-in 512 KiB window

[Real sample results, every program and mode](WINDOW.md) · [Raw data](window-runs.json)

Add `--window` after the report path (after `--all` when used).
This keeps the read build and #63 as controls. The new build replaces
the same reserved page-aligned address range with successive private
file mappings. An extra page accommodates the sentinel and vector tail.
Cross-window identifiers use pread. The file must remain stable for the
entire run. Truncation can cause SIGBUS. Use disk-backed sparse files
for large.sh since accessing holes through mmap on tmpfs can allocate
the entire backing file. Neither the installed tool nor its defaults change.

`--sample-rss` adds three untimed, byte-checked /proc probes per arm.
Request a second CPU for the observer when available. Timings use one CPU.
`speed_vs_63` is the paired median of #63 time over that program's time.
The legacy `speedup` field uses the read build as its denominator.
`observed_peak_KiB` combines wait4, sampled VmHWM and smaps_rollup.
Null means unavailable. An address-space limit alone does not measure RSS.

## Assembly measurements

Two local runs on a shared AMD EPYC 9V74, one pinned logical CPU each, warm
tmpfs inputs and outputs, fresh process per command. The only timed controls
here are the #63 assembly sizes binary and the new assembly. Stock Rust
produces the byte reference. For each case and mode, 16 balanced paired
rounds follow an untimed warmup. Speedups are medians of #63 time divided
by bounded time. Above 1 favors bounded. The last row uses 384 concatenated
copies of the 600-protein repository fixture, 122.3 MiB total.

| Case | -i A / B | -H -i A / B |
|---|---:|---:|
| Short | 1.079 / 0.938 | 1.185 / 1.215 |
| Medium | 0.985 / 0.952 | 0.969 / 1.048 |
| Wrapped | 0.952 / 1.017 | 1.037 / 1.006 |
| Long | 0.853 / 0.828 | 0.794 / 1.246 |
| Tiny | 1.056 / 1.262 | 1.168 / 1.129 |
| Protein ×384 | 0.921 / 0.893 | 0.996 / 1.073 |

Across nine bulk shapes and both modes, the median of 18 paired speedups
was 0.977× and 1.032×. This excludes empty and one-record startup cases.
All 1,408 timed outputs including startup matched stock exactly. Peak
wait4 RSS reached 384 KiB for the candidate and 126,256 KiB for #63.
In each case a separate untimed invocation also had to reproduce stock
under a hard 999,424-byte address-space limit. The limit applies only to
the new executable. The kernel page cache, caller and harness are separate.
Tiny static processes can report zero RSS. The cap independently constrains
the address space. The host was shared and some builds overlapped timing.

The [raw runs](assembly-runs.json) include timings in ns, peak RSS in KiB,
binary digests, exact input and output hashes and the order of every round.
The fixture-only series used the unmodified prot600.fa, dna150.fa and
mtb_cds_120x1400.fa from the stock revision, in that order. The all-commands
smoke test used prot600.fa only. All three are small. Their timings include
a large startup component. No production-file claim follows from these runs.

## Reproduce the assembly runs

Run from the root of #68 with this change. Ensure the pinned commits are
available locally. Offline Cargo needs cached dependencies. The assembly
comparison needs binutils, a C compiler, Python 3.10+ and cmp. Blood and
Clang are only required for the optional all-commands run and Blood trials.

```bash
set -euo pipefail
s=experiments/native-blood/stream
bash "$s/replay.sh" --asm /tmp/assembly.json --cycles 4
bash "$s/replay.sh" --asm /tmp/protein.json --cycles 5 \
  --file tools/cdhit-fast/tests/data/prot600.fa
bash "$s/replay.sh" --asm /tmp/all.json --all --cycles 1 \
  --file tools/cdhit-fast/tests/data/prot600.fa
```

With a checked-out #63 source directory, the standalone version needs only
GNU binutils to build. The sparse test needs a filesystem supporting holes.

```bash
d=$(mktemp -d)
git show 8c12c6693099531ad39d0b19b247ff2de7705fe5:experiments/x86_64/decimal/decimal.S > "$d/decimal.S"
as --64 "$d/decimal.S" -o "$d/decimal.o"
as --64 "$s/stream.S" -o "$d/stream.o"
ld -z noexecstack -o "$d/stream-asm" "$d/stream.o" "$d/decimal.o"
as --64 --defsym WINDOW=1 --defsym BLOCK=524288 "$s/stream.S" -o "$d/window.o"
ld -z noexecstack -o "$d/window" "$d/window.o" "$d/decimal.o"
bash "$s/large.sh" "$d/stream-asm" --asm
bash "$s/large.sh" "$d/window" --asm
python3 -B "$s/fuzz.py" "$d/stream-asm" "$d/window"
```

For real data, submit from the root of the checkout on a non-Puma CPU
partition with x86-64-v3. Choose plain, stable, uncompressed regular FASTA
files. The job reports an aggregate JSON file in the submission directory.
It compares against stock with cmp on every invocation. It verifies the
input digest before and after each series. Allow local temporary space for
two complete outputs plus compiler artifacts. The harness keeps input
paths, sequences and index rows out of its JSON. Keep real-file hashes and
reports private. No upload or auto-submission is performed.

```bash
sbatch --parsable --partition="$CPU_PARTITION" "$s/real.sbatch" \
  "$SHORT_FASTA" "$WRAPPED_FASTA" "$LONG_FASTA"
```

For all supported implementations including the window, use the following
instead of the two-program submission. It requests one balanced cycle
with supplemental memory probes. Blood and cached Rust builds are required.

```bash
sbatch --parsable --partition="$CPU_PARTITION" --cpus-per-task=2 \
  "$s/real.sbatch" --all "$FULL_FASTA" "$LONG_FASTA" "$WRAPPED_FASTA"
```

## Assembly details

Two AVX2 vectors identify LF positions in each 64-byte span. Matching
those positions against the following bytes finds only true header
boundaries. POPCNT removes LF from the length. Readable padding contains
a synthetic LF and marker at the logical end. The continuation path never
counts that sentinel, even if the next block begins with an inline marker.
A completed record can emit its header word directly from this block or
reread fragments with pread. A 37-byte-block test build stresses every
continuation. Decimal offsets and lengths above 99 use fb_u64 unchanged.
Read/write errors exit 74. Unsupported arguments exit 64. Diagnostic text
is outside the valid-input parity contract.

## Blood implementation

This standalone Blood experiment implements the single-worker, plain, stable
regular-file subset of `ufasta-fast sizes -i FILE` and `sizes -H -i FILE`.
Invoke the experimental binary as `stream -i FILE` or `stream -Hi FILE`.
There is no installer, dispatcher, production CLI or default build change.
Other flags, stdin, compressed files, concurrent mutation and matching
arbitrary CLI diagnostics are outside scope. Use a seekable input for -Hi.

## Memory and record semantics

Each read takes at most 256 KiB. Only a marker offset, payload start, count
and line state carry an incomplete record to the next read. The next header
at the beginning of a line, or EOF, seals the prior record. A header at EOF
without LF has an empty payload. Only LF is excluded from payload lengths.
Offsets use bytes from the start of the file, with an exclusive end.

Up to 1,024 completed rows occupy 32 KiB of field data. One native loop
formats all three integers per row, staying inside Blood. Numeric batches
have a single capacity check for at most 63 bytes per row. Output staging
is 128 KiB. For -Hi, a header still in the block is borrowed directly.
An older word is reread from its absolute offset in pieces of at most 8 KiB.
Oversized words can span writes, only after the record ends. This trades an
occasional extra read for bounded space even with arbitrarily long records.
The staging sizes exclude runtime and allocator overhead. The benchmark
driver itself materializes reference bytes outside the measured process.

## Run locally outside Puma

Start at the root of [#68](https://github.com/jsaldk/fastbio/tree/7fece9eb1e058fd9ca9436ff04fe2ca9dbff2096)
with the patch applied. Use Linux x86-64-v3, Blood 0.0.24, Clang 18, GNU
binutils, a C compiler, Python 3.10+ and offline Cargo with dependencies
cached. The clone needs the stock, packed and assembly revisions in
[replay.sh](replay.sh). If absent, fetch the GitHub PR heads for #56,
#63, #65 and #68 first. No hosted runner or downloads are used by the script.

```bash
set -euo pipefail
export BLOOD_TOOLCHAIN=local BLOOD_CPU=x86-64-v3 BLOOD_CLANG=clang-18
cd experiments/native-blood/stream
python3 -B -m unittest -v test_compare
bash replay.sh /tmp/ufasta.json --cycles 1
# Optional candidate-only stress test. TMPDIR must support sparse files.
blood build --release -o /tmp/ufasta-stream
bash large.sh /tmp/ufasta-stream
```

For validation alone use `bash replay.sh /tmp/check.json --check-only`.
To select a CPU in the allocation add `--cpu N`. Use a node-local TMPDIR
with room for the compiler cache, files and outputs. The script refuses
host or Slurm node names containing Puma. Select a non-Puma partition
explicitly if scheduling. It starts no jobs.

The optional environment variable RUST_CONTROLS points to a directory
with the two prebuilt binaries named stock and packed, verified against
[#68 run1](../bounded/run1.json). ASM_SOURCE may point to a local
experiments/x86_64 directory. The script verifies all three assembly
sources before assembling. The default Rust builds use 262b2dc and
94c892b with the blood-backport feature on the latter only.

## Reading the results

The driver combines the 128-case suites from [#65](../sizes.py) and
[#68](../bounded/bench.py) with 30 block, batch and oversized-record
cases in each mode. Cases can overlap. It checks two independent Python
oracles on the edge suites. Each successful command must have status zero,
empty stderr and byte-identical stdout. The candidate must fail on missing
input and a full output device. A separate sparse-file test verifies exact
offsets across 4 GiB under a 16 MiB address-space cap.

One logical CPU, one untimed warmup per program per cell. Each cycle
rotates a shuffled order and its reverse, balancing positions. This gives
12 rounds for -i and 10 for -Hi. The original #65 executable only implements
-i. Empty and one-record startup trials use three times as many rounds.
The [launcher](measure.c) measures wall time immediately before fork through
wait4, including exec, reads, computation, stdout writes and exit. It opens
no target output during the measured region. A fresh tiny parent avoids
inheriting the Python generator's peak RSS. Linux ru_maxrss includes mapped
input pages and can report zero for very small static processes. Zero
does not establish zero memory consumption.

Rows under trials_ns_peak_KiB contain elapsed nanoseconds and peak KiB in
execution order. Throughput divides input MiB by median elapsed seconds.
The paired speedup is the median of comparator time divided by streaming
time within each round. Above 1 favors streaming. Never mix unpaired times
from different runs. The first four non-startup fixtures reproduce #65.
The tiny fixture comes from #68. The protein workloads repeat the repository
[fixture](../../../tools/cdhit-fast/tests/data/prot600.fa) 6, 48 and 384 times.
The giant record has one unwrapped 32 MiB body. This tests warm local files,
without qualifying cold storage or representative production workloads.
