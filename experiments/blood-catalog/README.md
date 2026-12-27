# Standalone Blood trials for featured FastBio tools

[71 featured tools](catalog.tsv) · [Three-way replay](replay.py) · [Conversion source](fastq/main.blood)

Only the main [Speedups table](../../README.md#speedups) is in scope.
It contains 61 native tools listed by `bash install.sh --list` and ten
featured Python runners. The inventory includes only eligible tools.
Replay checks the table before running a program. CI also verifies the
native subset against the default installer listing. Each implementation
still needs its own parity and performance evidence.

## What runs today

This directory implements two command modes with a shared native Blood
converter. It reads a mapped, uncompressed file with four LF-delimited
lines per record, a nonempty name, one nonempty sequence line, a plus
line and an equally long quality line. Output is unwrapped. It does
not parse general compressed, multiline or multi-input files. The
output is buffered in memory. Keep the existing commands for other modes.
The separate [ufasta sizes experiment](../native-blood/sizes/main.blood)
has its own [three-way measurements](../native-blood/README.md).

From the repository root, run the following using Blood 0.0.24 and Python 3.11+.

```bash
cd experiments/blood-catalog
python3 -B verify.py --audit ../..
python3 -B test_replay.py -v
(cd fastq && blood check && blood lint && blood test && blood build -o ../convert)
python3 -B verify.py --blood ./convert
python3 -B verify.py --blood ./convert --stock-dir ../../dist/bin
```

The first conversion check uses 32 generated files and three rejection
tests per mode. The last line requires installed seqtk-fast and seqkit-fast.
It compares 12 pairs per seed on one allowed CPU and checks every output
against an independent oracle. It includes process startup and stdout.
Passing the generated oracle alone does not establish a speedup.

## Check another implementation

Use a trusted executable for each arm. Supply an isolated, synthetic fixture
directory and relative input and output arguments. Use only commands that
write under the current directory. These tests are not a security sandbox.
Keep private inputs and their results on the authorized host.

```bash
python3 -B replay.py --tool seqtk-fast --stock "$STOCK" --blood "$BLOOD_BIN" \
    --backport "$PORT" --fixture "$FIXTURE" -- seq -A in.fq
```

The default gives twelve rounds covering all six orders twice. The runner
checks every output file, relative name, ordinary mode, stdout, stderr,
exit status and input state against a reference run before reporting
any speed. A speedup above one favors the candidate. A matching isolated
helper, a wrapper invoking stock, or a single passing mode does not
qualify a whole application. Compare equivalent work and thread budgets
and retain the original implementation until full-command parity and
representative performance are verified.

## Private real-data Slurm qualification

Use an immutable checkout on Linux 5.3+ with Python 3.11+ and trusted,
already built executables. Keep the case file and logs private. Each row
describes one command on one approved real corpus. Use a separate array
for each resource class. Only run implementations that have been reviewed
for the selected command. Build the standalone Blood implementation first
and then the Rust backport. The operator must independently verify source
provenance, pure Blood implementation, data origin and actual workload
coverage. SHA-256 checks establish that the reviewed bytes were used.

The private plan is a JSON array with these required keys on every row.

* `tool`, a name from catalog.tsv, and `case`, a per-tool unique label.
* `data_kind` set to `real`, `source` naming the dataset and release,
  `fixture` giving an absolute readable directory, and `inputs` mapping
  every relative filename under it to its lowercase SHA-256.
* `programs`, `sha256` and `commits`, three maps each keyed by
  `stock`, `blood`, `backport`. Values are respectively the absolute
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
