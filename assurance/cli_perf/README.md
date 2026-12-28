# Selecting CLI options on a local CPU allocation

Use Python 3.11+ on Linux and trusted release builds. The program writes to a
temporary directory, runs the actual commands and checks every output. It does
not change installed defaults. Keep the input immutable and choose scratch
space on the storage tier the job will actually use.

## Gzip

Put the release fastgz binary in BIN. Supply a local, uncompressed regular
file, a pigz executable and optionally a rapidgzip decoder with CRC verification.

```sh
python3 assurance/cli_perf/sweep.py gzip --bin BIN --input FILE \
    --threads 4 --repeats 6 --balanced --size-budget 15 \
    --pigz pigz --rapidgzip rapidgzip --scratch SCRATCH
```

The general sweep includes the default and a single-thread arm. The
`--balanced` sweep instead samples levels 2 through 6 at 256 KiB, 512 KiB
and 1 MiB, plus a level 1 reference. Both include pigz at levels 1 and 6.
`--size-budget 15` permits a file up to 15% larger than pigz -6. CHOICE
returns the fastest measured explicit fastgz setting within the budget
or a null arm if none qualifies. Compare its reported speed with pigz
before using it. These two options belong to the sweep program.

All encoder outputs are independently decompressed and checked against the
source SHA-256. Decoder arms read the **same archive** within each group.
The script also times decoding the selected option if different from the
reference formats. Different archive producers can change the best decoder.

## File processing

Place seqtk-fast, ufasta-fast with automatic partitioning, and fastmanifest
in BIN. The file suite generates deterministic input without user data.

```sh
python3 assurance/cli_perf/sweep.py io --bin BIN --threads 4 --repeats 8 --scratch SCRATCH
python3 -m unittest discover -s assurance/cli_perf
```

The input cases cover 256 tiny records, 262,144 short records and 13 records
around 2 MiB each. Every case includes repeated names where possible, line
wrapping and an independent expected byte stream. Two directory scans compare
exact ordering, timestamps, sizes, paths and SHA-256 digests on 32 and 8,192
files. For malformed input, resource limits and failure cases, also run the
[boundary suite](../cli_edges/README.md).

## Reading the results

Use a fresh scratch directory with room for input, output and multiple
archives. The Linux CPU affinity mask applies to all children. Worker flags
can count helper threads differently, so the common limit is CPU placement.
The script includes process startup, reads, writes and exit, excluding input
generation, verification, file creation and durable sync. It warms each arm
once then shuffles each pair of rounds and reverses the second order.

SAMPLE holds raw nanoseconds. RESULT reports median and range, decimal MB/s
of uncompressed data and output bytes. Only use runs with a final COMPLETE.
Inspect ranges and repeat close decisions. A fast RAM-backed run can expose
compute differences that disappear when writing to a slower filesystem.

## Four-CPU reference measurements

Use these as starting points. All medians below include output and use a
common four-CPU affinity mask on shared Linux runners. No GPU was involved.

### Compression

[Disk run and raw samples](https://github.com/jsaldk/fastbio/actions/runs/51867567626/job/160356765368)

The 98,943,531-byte input concatenates tracked C sources and headers under
`fs`, `kernel`, `mm` and `net` in Linux 6.12 (`adc218676e`), in C-locale
path order. The input SHA-256 is
`47e5cef93f6b9afbc493658eb789555e78f6dee508fa772e40531e281c26df4e`.
The fastgz build is [11fba02](https://github.com/jsaldk/fastbio/commit/11fba024aef0e5ccb7ac2f56357958c87d647351)
with the total thread budget. The comparison used pigz 2.8 and rapidgzip
0.17.0 with ISA-L and CRC verification. Each setting ran six times.

| Command options | MB/s | Output bytes |
|---|---:|---:|
| pigz -6 -p 4 | 120.99 | 22,973,691 |
| fastgz -6 -p 4 -b 1M | 152.30 | 23,154,151 |
| fastgz -4 -p 4 -b 1M | 236.86 | 23,884,102 |
| fastgz -3 -p 4 -b 1M | 311.51 | 25,016,252 |
| pigz -1 -p 4 | 355.69 | 29,058,164 |
| fastgz -1 -p 4 -b 1M | 512.50 | 36,407,767 |

Level 3 was 2.57× as fast as pigz -6 with an 8.89% larger archive. The
level-matched comparison at 6 was 1.26× with 0.79% more bytes. Reading
the pigz -6 archive with four requested threads gave 265.4, 266.9 and
266.5 MB/s for fastgz, pigz and rapidgzip respectively. Treat this as a tie.

[Smaller input and denser sweep](https://github.com/jsaldk/fastbio/actions/runs/51867722928/job/160357270206)
used a separate 13,555,215-byte source corpus. A 15% budget selected
`-3 -p 4 -b 256K` at 2.43× and +9.95% versus pigz -6. The choice is
workload-specific. Source text does not establish a result for sequencing data.

### File handling

[Memory-backed run](https://github.com/jsaldk/fastbio/actions/runs/51868044990/job/160358263325)
used eight rounds with all outputs checked.

- With seqtk-fast, `-@ 2 seq -A` took 24.74 ms for short records and
  19.81 ms for long records, versus 42.79 and 27.42 ms at one worker.
  Two workers also beat automatic selection in all eight rounds in both
  cases. On the [disk run](https://github.com/jsaldk/fastbio/actions/runs/51867404207/job/160356233511)
  the advantage largely disappeared.
- For ufasta-fast one, one worker took 0.84 ms on the tiny input versus
  1.11 ms at four. On short records, four workers took 26.62 ms versus
  29.71 ms at one. Use `--threads auto` to avoid extra workers on tiny files.
- For fastmanifest hash, one worker took 1.01 ms on 32 files versus 1.10 ms
  at four workers. On 8,192 files, four workers took 78.26 ms versus
  184.04 ms at one worker.

### Same Linux input with memory-backed files

[Full matrix and digests](https://github.com/jsaldk/fastbio/actions/runs/51868072811/job/160358351012)

On an EPYC 9V74, a 15% size budget selected `-3 -p 4 -b 1M`. Its 304.22
MB/s versus pigz -6 at 109.17 MB/s yielded 2.79× with the same 8.89% size
increase as the disk run. Level 6 delivered 141.32 MB/s versus 109.17 MB/s
at matched levels. The 512 KiB and 1 MiB level 3 timing ranges overlap.
Repeat the sweep before treating that block-size difference as significant.

Decoder throughput in MB/s, six measured runs per cell, four requested CPUs
and SHA-256 output checks against the same source digest.

| Decoder | pigz -6 file | fastgz -3, 1 MiB file |
|---|---:|---:|
| fastgz | 535 | 1,204 |
| rapidgzip | 1,009 | 1,174 |
| pigz | 389 | 369 |

Use rapidgzip for this single-stream pigz archive when the output device
keeps up. On the fastgz archive the fastgz and rapidgzip ranges overlap.
The memory-backed and disk runs used different CPU models (EPYC 9V74 and
Xeon 6975P-C). Compare arms within each run. The two runs do not isolate
the effect of storage.
