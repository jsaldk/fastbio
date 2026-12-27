# Standalone Blood trials across the FastBio catalog

[All 123 tools](catalog.tsv) · [Three-way replay](replay.py) · [Conversion source](fastq/main.blood)

The two published tables at `262b2dc` contain 123 distinct tools. The build
script lists 112. The tables also include ufasta and ten Python runners.
89 tools list both CPU and GPU modes. Each row points to the original tool
documentation. A row is an inventory entry, not evidence that a port exists.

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

## Utility trials

Two additional programs are separate from the catalog count. Both accept
immutable UTF-8 paths on Linux x86-64. Keep production binaries for all
uncovered options, changing trees and other file types.

* `manifest hash --threads 1 DIR` writes TSV on stdout, sorts bytewise,
  skips symlinks, preserves escapes and rejects unreadable subdirectories.
  Use an ordinary directory path without a final slash and modification
  times representable as signed 64-bit Unix nanoseconds.
* `audit --pattern WORD FILE` checks a single non-ELF asset, using one
  printable ASCII token without whitespace, comma or pipe. The table,
  first five samples and rejection status are checked. ELF files, folders,
  default pattern sets, JSON and checksum-list validation are out of scope.
  Do not substitute this mode for a release audit.

The Blood implementations use standard-library SHA-256. The mapped Rust
backport imports the repository's existing SHA-256 implementation. The
verification script compares complete stdout, stderr and status with an
independent Python oracle, then times 12 balanced rounds per workload on
one CPU, including launch. It uses synthetic files only.

```bash
cd experiments/blood-catalog
bash build-files.sh
python3 -B verify_files.py --full
```
