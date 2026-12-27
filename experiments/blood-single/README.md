# SNAP single-end CPU in Blood

[Raw samples](results.json) · [Sorted votes](https://github.com/jsaldk/fastbio/actions/runs/52138297570) · [Per-stream cache](https://github.com/jsaldk/fastbio/actions/runs/52138510409) · [Final controls](https://github.com/jsaldk/fastbio/actions/runs/52138640308)

The standalone program implements the CPU `single` path from #65. It reads a stock SNAPFAST v2 index, parses four-line FASTQ, scores candidates in both orientations, performs traceback and writes SAM. It uses only Blood and its standard library. The Rust backport changes vote ranking and bounded duplicate handling in a scratch build of [snap-fast](../../tools/snap-fast). It retains the original Rust and C scoring, file I/O and SAM formatting. There is no change to the installed commands.

## What was measured

The runner uses [a public FASTQ from ctglab/isoworm](https://github.com/ctglab/isoworm/blob/bc7ec483ba62cf36dbb2a943517b01e4d2fca4a7/results/polyA/fastq/SRR14510134/SRR14510134_fastq_1_clean.fq) with 846 records and 229 distinct sequences. Stock indexes the odd-numbered records as separate entries outside the timing window. The same index and the same bytes from each query file go to all three binaries.

- **All records** includes the entire unmodified FASTQ. Half of the records also supplied the reference.
- **Held out** uses the other 423 records. This is a row split only. The source repeats 10 identical records across the split and the two sets share 66 distinct sequences.
- **Distinct** keeps one original record per distinct even-row sequence, preserving first occurrence and quality. This removes every duplicate-cache hit.

| Query rows | Blood | Rust port |
|---|---:|---:|
| All · 846 | 3.696× | 4.285× |
| Held out · 423 | 2.716× | 3.049× |
| Distinct · 155 | 0.902× | 1.006× |

Ratios use stock median wall time divided by candidate median time. Each case rotates through all six command orders three times, on one logical CPU. Timings include launch, index loading and output creation. They exclude builds, reference setup and validation. These are small, repetitive record-matching workloads. They do not measure performance or mapping accuracy against a full independent genome.

## Byte comparison

For each timed invocation, the runner verifies successful exit and byte equality of SAM, stdout and stderr. It uses the same program name for all three processes because the command line is part of the SAM header. The timed commands use `--simd scalar` so they report the same CPU backend. An additional untimed run of the original #65 flags compares the complete SAM and stdout, recording the SIMD diagnostics separately. Stock and the Rust backport can dispatch to AVX, while Blood reports scalar. A separate untimed orientation check reverses the held-out inputs and compares all three outputs including 416 reverse rows.

SAM flags on the full sample show 838 mapped reads, 104 with nonzero NM and 11 with insertion or deletion operations. The held-out sample has 416 mapped reads, 93 with nonzero NM and 11 with insertion or deletion operations. Stock reports 839 and 417 respectively on stderr because it counts candidate hits before checking the final reported coordinate. Both candidates preserve this behavior.

## Implementation and limits

Both variants sort and group packed votes instead of linearly traversing prior votes. A 512-slot per-stream table caches alignment decisions by sequence. The full sequence is compared before reuse. Names and quality fields always come from the current input. The first run without caching measured 0.900× in Blood and 1.052× for the Rust backport on all records. CPU models can differ between jobs.

The experimental Blood command requires one plain FASTQ, a trusted v2 index with 20-base seeds and default alignment options, one CPU thread and reads up to 484 bytes. It reads the full input, index and output into memory. Paired, compressed, GPU and other command modes are outside scope. Use distinct input and output paths. Error behavior on malformed data may differ. The measurements only establish parity on these fixtures.

## Reproduce

From this directory on Linux x86-64-v3 with Blood 0.0.24, Clang 18, Rust/Cargo, a C compiler and Python 3.10+ installed, run the following. The [manual workflow](../../.github/workflows/blood-single.yml) verifies the FASTQ SHA-256 and pins the Blood archive.

```sh
export BLOOD_TOOLCHAIN=local BLOOD_CPU=x86-64-v3 BLOOD_CLANG=clang-18
python3 compare.py /path/to/SRR14510134_fastq_1_clean.fq
```
