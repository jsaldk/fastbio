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
