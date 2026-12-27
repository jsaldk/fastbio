# Bowtie2-fast in Blood

The optional [native package](native) builds six small-index files and runs a restricted single-end search. Its CLI, FASTA and FASTQ readers, suffix sorting, index serialization, FM search and SAM writer are written in Blood. It calls no alignment library or external command. The experiment leaves the production CLI and build unchanged.

**Scope warning** — The default FASTQ command disagrees with stock on the observed-quality sample. See [the diagnostic results](#observed-fastq-qualities) before using it.

## Tested commands

Use Linux x86-64-v3, Blood 0.0.24 and a compatible Clang. Build from the repository root.

```sh
export BLOOD_TOOLCHAIN=local BLOOD_CPU=x86-64-v3 BLOOD_CLANG=clang-18
(cd experiments/blood-bt2/native && blood test && blood build --release -o /tmp/btbuild)
ref=tools/cdhit-fast/tests/data/dna150.fa
/tmp/btbuild build --threads 1 "$ref" /tmp/idx
/tmp/btbuild -x /tmp/idx --threads 1 -f -U "$ref" --score-min L,0,0 --no-hd --quiet > /tmp/reads.sam
```

With a compatible uncompressed single-end FASTQ file, use the argument order from the original command benchmark.

```sh
/tmp/btbuild -p 1 -x /tmp/idx -U in.fq -S out.sam
/tmp/btbuild -p 1 -x /tmp/idx -U in.fq -S exact.sam --score-min L,0,0
```

- **Build** accepts one uncompressed ASCII FASTA with at least one A/C/G/T base. It writes the forward and reverse transform and sample files, fragment records and packed reference. Supported options before the paths include `-q`, `-p 1`, `-t 1..12` and `-o 0..31`. The defaults use 10 prefix characters and an offset rate of 4. Each file is replaced atomically. Use a fresh prefix because the set of six files is not transactional.
- **FASTQ** accepts four LF-delimited lines per record, printable Phred+33 qualities, and A/C/G/T reads at least 22 bases long with exactly one full-length match across both strands. A miss or repeated match stops processing before SAM is written. Reads with alternative gapped or imperfect hits can have different secondary scores or mapping qualities in the general aligner. The exact path cannot assess those alternatives.
- **FASTA** requires the exact-score, headerless flags above. It accepts zero or one exact hit and emits the corresponding unmapped or mapped SAM record. Reads must contain only A/C/G/T.
- Both alignment modes use one worker, uncompressed input and a valid small index. Only the displayed argument orders are supported. The prototype uses assertions to reject unsupported cases. Avoid untrusted input. There is no paired-end, multihit, mismatch, indel, large-index, compressed-file or general CLI support.

## Implementation

The builder sorts suffixes in 8-base buckets with a packed 16-base prefix and a position tie-breaker. Short suffixes use T padding and longer suffixes precede shorter ones on a tie, implementing the terminal symbol above T. Large buckets or long equal runs fall back to cyclic prefix doubling. The fallback needs several full-length integer arrays. All input, output and sorting buffers are in memory.

The reader maps the forward `.1.bt2` file and uses `.2.bt2` and `.4.bt2`. It searches both strands by backward LF steps, resolves singleton intervals via sparse suffix samples and verifies the remaining prefix against packed bases. Fragment boundaries prevent false matches across adjacent records or ambiguous runs.

The [comparison harness](compare.py) builds stock `tools/bowtie2-fast` and then inserts the [sorter](backport.rs) and [single-end search](exact.rs) into a temporary copy. These Rust backports reuse the existing Rust parser, serializers, index loader and SAM formatter. The harness stops if either insertion site changes. The temporary backport is for these constrained profiles only.

## Reproduce

From the repository root with the same environment variables, Python 3 and stable Rust installed, run the following. Choose a new receipt path for each run.

```sh
cargo fetch --manifest-path tools/bowtie2-fast/Cargo.toml --locked
python3 experiments/blood-bt2/compare.py --output /tmp/bt2-receipt.json
```

The runner pins one logical CPU. Each profile warms all three binaries, then repeats the six execution orders twice by default. Timings include process startup, file I/O and exit. Validation happens outside the timer. Every invocation must succeed and match raw stdout, stderr, output filenames and every output byte. The FASTQ runs pass a common program name through `argv[0]` so the full SAM command header is included unchanged. The stock reader also checks each builder's files separately.

The real input is the full [dna150.fa](../../tools/cdhit-fast/tests/data/dna150.fa) fixture. The FASTA search uses those 150 sequences directly against their own index. FASTQ uses the same full records with assigned constant qualities. The two 2,000-read synthetic workloads separately reproduce the 75-base unpaired command from [#65](https://github.com/jsaldk/fastbio/pull/65), seeds 17 and 42. These tests demonstrate byte parity under perfect-match conditions. They do not measure sequencing-error handling or performance on an independent read set. `--input` can select another compatible clean reference with unique sequences.

## Original five profiles

[Raw measurements](receipt.json) · [Verification job](https://github.com/jsaldk/fastbio/actions/runs/52138814810/job/161222650005) · [First measurements](https://github.com/jsaldk/fastbio/blob/9bc0ab0032ef02eef33fa46e5da124b9808ed2a1/experiments/blood-bt2/receipt.json)

Median wall time in milliseconds on one logical CPU, 12 trials per implementation and profile.

| Input | Stock | Blood | Rust port |
|---|---:|---:|---:|
| Build | 20.32 | 18.43 | 19.13 |
| FASTA | 8.64 | 4.19 | 8.60 |
| FASTQ, assigned qualities | 8.54 | 4.31 | 8.50 |
| Synthetic, seed 17 | 9.31 | 6.00 | 9.80 |
| Synthetic, seed 42 | 9.50 | 6.07 | 9.91 |

All 60 measured triples on those five profiles matched byte for byte. The default build produced six files totaling 8,668,204 bytes. The two searches on the real fixture produced 325,022 and 333,435 SAM bytes. The original reader produced the same headerless SAM from all three sets of index files.

The Blood executable maps the forward index and reads only the components it needs, while the Rust backport retains the stock loader. For these short runs, loading and process startup materially affect the result. This comparison cannot isolate language performance.

Additional checks cover six index edge cases, reverse and forward reads, varying qualities, missing reads, a contig boundary and four rejected FASTQ inputs. No generated indexes or reads are stored here.

## Observed FASTQ qualities

The supplementary [runner](measured_fastq.py) uses the [cleaned SRR14510134 FASTQ](https://github.com/ctglab/isoworm/blob/bc7ec483ba62cf36dbb2a943517b01e4d2fca4a7/results/polyA/fastq/SRR14510134/SRR14510134_fastq_1_clean.fq) pinned by revision and SHA-256. It builds a separate temporary reference with one numerically named contig per original read, including duplicates. All 846 records (83,659 bases) contribute to that index.

The standalone command rejects the complete FASTQ. Before running any implementation, the script selects every read of at least 22 bases with exactly one full match across the two strands. This admits 139/846 records (16.4%). The remaining 707 comprise 706 with multiple exact matches and one below the minimum length. All selected records keep their original four FASTQ lines, including 139 observed quality strings (138 distinct). No qualities are assigned or adjusted.

**The default FASTQ command fails byte parity.** On the same 139 eligible reads, Blood and the Rust backport agreed with each other, but 130 SAM rows differed from stock. MAPQ and optional tags differed in all 130. One also differed in reference name and position. Stderr differed too. All three commands preserved all 139 quality strings. The runner skips timing for mismatched commands. One exact hit does not exclude other inexact alignments under default scoring.

With `--score-min L,0,0` appended to all three commands, the same 139 records and index matched byte for byte in all 12 timed triples. The median wall times were 13.08 ms for stock, 2.44 ms for Blood and 7.57 ms for the Rust backport. The separate six-file build comparison on all 846 sequences passed 12 triples at 40.56, 24.81 and 22.85 ms respectively. The exact-score result applies to this filtered self-search alone. It does not resolve the default score mismatch.

[Diagnostic receipt](measured_fastq.json) · [Initial failure](https://github.com/jsaldk/fastbio/actions/runs/52138631566/job/161222059788) · [Both score settings](https://github.com/jsaldk/fastbio/actions/runs/52138814810/job/161222650207)

To repeat the supplementary experiment with the same compiler environment, supply the pinned, unmodified FASTQ. The runner checks its SHA-256 before parsing and again at the end. The receipt includes separate status and output hashes for default and exact scoring. It reports the default command as a diagnostic even when exact-score checks succeed.

```sh
python3 experiments/blood-bt2/measured_fastq.py --fastq /path/to/SRR14510134_fastq_1_clean.fq --output /tmp/bt2-observed.json
```
