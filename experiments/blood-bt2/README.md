# Bowtie2-fast in Blood

The optional [native package](native) builds six small-index files and runs a restricted single-end search. Its CLI, FASTA and FASTQ readers, suffix sorting, index serialization, FM search and SAM writer are written in Blood. It calls no alignment library or external command. The experiment leaves the production CLI and build unchanged.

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

## Recorded run

[Raw measurements](receipt.json) · [Verification job](https://github.com/jsaldk/fastbio/actions/runs/52138181131/job/161220625658) · [Base commit](https://github.com/jsaldk/fastbio/commit/262b2dca8e17850554d390925573c661264e8fc5)

Median wall time in milliseconds on one AMD EPYC 9V74 logical CPU, 12 trials per implementation and profile.

| Input | Stock | Blood | Rust port |
|---|---:|---:|---:|
| Index build | 20.05 | 18.45 | 19.08 |
| FASTA | 9.04 | 4.31 | 8.90 |
| FASTQ, assigned qualities | 8.68 | 4.33 | 8.65 |
| Synthetic, seed 17 | 9.94 | 6.12 | 10.16 |
| Synthetic, seed 42 | 9.87 | 6.11 | 10.10 |

All 60 measured triples matched byte for byte. The default build produced six files totaling 8,668,204 bytes. The two searches on the real fixture produced 325,022 and 333,435 SAM bytes. The original reader produced the same headerless SAM from all three sets of index files.

The median paired stock/Blood ratios were 1.09× for the build, 2.08× for FASTA, 2.01× for assigned qualities and 1.63× and 1.62× for the synthetic inputs. The Rust port had little effect on search time. The Blood executable maps the forward index and reads only the components it needs, while the Rust backport retains the stock loader. For these short runs, loading and process startup materially affect the result. This comparison cannot isolate language performance.

Additional checks cover six index edge cases, reverse and forward reads, varying qualities, missing reads, a contig boundary and four rejected FASTQ inputs. No generated indexes or reads are stored here.
