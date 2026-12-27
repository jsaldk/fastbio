# Exact SGA overlap in Blood and Rust

[Raw timings](results.json) · [Initial run](https://github.com/jsaldk/fastbio/actions/runs/52137154442) · [Direct integer output](https://github.com/jsaldk/fastbio/actions/runs/52137342914)

The standalone Blood executable reads FASTA or four-line FASTQ, including gzip input, and writes the complete `.asqg.gz` file for the single-threaded CPU case in #65. It uses only Blood and its standard library. The Rust backport reuses [sga-fast](../../tools/sga-fast)'s existing Rust file codecs and implements the new matcher and output path independently of the original overlap module. Production commands and install scripts are unchanged.

## Measurements

Both runs passed all 54 timed three-way comparisons per run, including exit status, stdout, stderr and the complete compressed bytes. The table shows stock median time divided by candidate median time on the final run. Higher than one is faster.

| Case | Blood | Rust port |
|---|---:|---:|
| FASTA · 0 edges | 0.891× | 1.098× |
| FASTQ · 34,561 edges | 1.198× | 1.181× |
| Gzipped FASTQ · 34,596 edges | 1.159× | 1.143× |

Each measurement includes process startup, file I/O, matching and compression. The command ran on one logical CPU in a hosted Linux VM. Each variant ran once for warmup, then 18 times per case with all six invocation orders repeated three times. Build, input staging and validation were excluded. The initial Rust formatter using formatted writes measured 0.94× on both FASTQ cases. The final Rust backport follows Blood's direct numeric byte appends. The two runs used different CPU models, so the change in speed cannot be attributed to formatting alone.

The two files are small, and the two FASTQ cases share the same records. The edge-heavy data exercise the 32,768-edge member boundary in gzip. Both timed datasets lack reverse edges, so a separate untimed test compares both reverse-coordinate modes, the minimum-overlap floor, CRLF and an ambiguous record. These results establish parity on the tested cases. More data are needed to judge throughput at scale.

## Design and limits

A short hash chooses candidates. Full suffix checks decide equality. Per-query sorting replaces a global edge buffer. The Blood writer encodes the SG member lengths, fixed-Huffman stream, CRC32 and original sizes directly. There is one member for the header and vertices, followed by one per batch of at most 32,768 edges.

This experiment covers valid inputs with UTF-8 identifiers and exact matching. Use `overlap -m 40 -t 1 input.fa` or the equivalent FASTQ command. The default minimum is 45 and the floor is 15. It supports `--exact`, `-x`, `--exhaustive` and separate-value `--threads 1` and `--min-overlap N`. Other subcommands, device flags, multithreading, nonzero error rates, verbose diagnostics and malformed-input behavior are outside this comparison. The programs read input and assemble compressed output in memory. Individual Blood gzip members and decompressed input are limited to less than 4 GiB. Keep output paths separate from input.

## Reproduce

From this directory on Linux x86-64-v3, with Blood 0.0.24, Clang 18, Rust/Cargo and Python 3.10+ installed, run the following. The [manual workflow](../../.github/workflows/blood-overlap.yml) also pins the toolchain download and verifies the FASTQ SHA-256.

```sh
export BLOOD_TOOLCHAIN=local BLOOD_CPU=x86-64-v3 BLOOD_CLANG=clang-18
python3 compare.py ../../tools/cdhit-fast/tests/data/dna150.fa /path/to/SRR14510134_fastq_1_clean.fq
```

The runner builds all three binaries in scratch, stages the [repository FASTA](../../tools/cdhit-fast/tests/data/dna150.fa) and [ctglab/isoworm FASTQ](https://github.com/ctglab/isoworm/blob/bc7ec483ba62cf36dbb2a943517b01e4d2fca4a7/results/polyA/fastq/SRR14510134/SRR14510134_fastq_1_clean.fq) under fixed names, and requires nonempty edge output on the FASTQ. A third case compresses that FASTQ and sets the minimum to 15. Filenames are significant because the program includes the input path in the ASQG header.
