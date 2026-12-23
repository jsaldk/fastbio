# picard-fast

Clean-room Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) + multi-threaded BGZF drop-in accelerated replacement for Broad Institute Picard 2.23.4.

- **Zero external bio-library or JVM dependencies**: static `zlib-rs` BGZF (`flate2` + `crc32fast`), zero `libhts`, zero `libz`, zero Java runtime. Dynamic linkage is strictly `libc`, `libm`, `libgcc_s`, and `ld-linux`.
- **Drop-in CLI compatibility**: accepts both legacy Picard `KEY=VALUE` syntax (`I=in.bam O=out.bam M=metrics.txt`) and modern `--KEY VALUE` / `-I in.bam -O out.bam` syntax (case-insensitive), plus standard global flags (`CREATE_INDEX`, `COMPRESSION_LEVEL`, `VALIDATION_STRINGENCY`, `MAX_RECORDS_IN_RAM`, `TMP_DIR`, `QUIET`, `VERBOSITY`), optional `THREADS=<n>` / `--THREADS <n>` / `-@ <n>`, and gracefully ignores harmless JVM flags (`-Xmx*`, `-Xms*`, `-D*`, `-XX:*`, `-jar <jar>`).
- **Strict determinism & safety**: byte-identical BAM and metrics outputs across thread counts (`THREADS=1 == THREADS=16`), unconditional `memchr(b'\n')` SAM line scanning, zero-deadlock double-buffered parallel BGZF I/O with fail-fast on truncated/corrupt inputs.

## Supported Subcommands

1. `MarkDuplicates`: exact unclipped 5' coordinate & orientation pairing (`FF`/`RR`/`FR`/`RF` + fragments), SIMD base-quality-sum >= 15 scoring (`SUM_OF_BASE_QUALITIES`, `TOTAL_MAPPED_REFERENCE_LENGTH`, `RANDOM`), exact `0x400` duplicate flagging, Illumina tile/X/Y optical duplicate detection (`OPTICAL_DUPLICATE_PIXEL_DISTANCE`, `READ_NAME_REGEX`), `REMOVE_DUPLICATES`, `REMOVE_SEQUENCING_DUPLICATES`, `TAGGING_POLICY` (`DontTag`/`OpticalOnly`/`All` with `DT:Z:LB`/`SQ`), coordinate & queryname-sorted modes, `CREATE_INDEX`, and exact `METRICS_FILE` TSV + histogram.
2. `SortSam`: `SORT_ORDER=coordinate|queryname|unsorted|duplicate`, `CREATE_INDEX`, parallel in-memory sort with automatic external spill-and-merge at `MAX_RECORDS_IN_RAM`.
3. `AddOrReplaceReadGroups`: updates `@RG` header (`RGID`/`RGLB`/`RGPL`/`RGPU`/`RGSM` + optional `RGCN`/`RGDS`/`RGDT`/`RGFO`/`RGKS`/`RGPI`/`RGPM`) and rewrites `RG:Z:` tags across all records, with optional `SORT_ORDER` and `CREATE_INDEX`.
4. `BuildBamIndex`: binary `.bai` index interoperable with both Picard and `samtools`.
5. `CollectInsertSizeMetrics`: exact `METRICS_FILE` TSV (`MEDIAN_INSERT_SIZE`, `MODE_INSERT_SIZE`, `MEDIAN_ABSOLUTE_DEVIATION`, `MIN_INSERT_SIZE`, `MAX_INSERT_SIZE`, `MEAN_INSERT_SIZE`, `STANDARD_DEVIATION`, `READ_PAIRS`, `PAIR_ORIENTATION`, `WIDTH_OF_*_PERCENT`) and trimmed `## HISTOGRAM` without requiring R.
6. `CollectAlignmentSummaryMetrics`: exact 29-column `METRICS_FILE` TSV (`FIRST_OF_PAIR`, `SECOND_OF_PAIR`, `PAIR`, `UNPAIRED`) and read-length `## HISTOGRAM`.
7. `FixMateInformation`: synchronizes mate `RNEXT`/`PNEXT`/`TLEN`, mate flags (`0x8`, `0x20`, `0x2`), `MC:Z:` and `MQ:i:` tags for primary pairs and supplementary alignments while leaving secondary alignments untouched.
8. `MergeSamFiles`: multi-input `I=a.bam I=b.bam ...`, header merging (with optional `MERGE_SEQUENCE_DICTIONARIES=true`), streaming k-way merge for pre-sorted inputs, and external sort fallback.
9. `SamToFastq`: `F=`/`FASTQ=`, `F2=`/`SECOND_END_FASTQ=`, `FU=`/`UNPAIRED_FASTQ=`, `INTERLEAVE=`, `RE_REVERSE=true` (SIMD reverse-complement + quality reversal), plain `.fq` and multi-threaded `.fq.gz` output.

## Benchmarks

Matched median-of-3 runs on x86-64 Linux (AVX2) against stock Picard `2.23.4` (`java -Xmx8g -jar picard.jar`) on a 596,572-read (36.63 MB BGZF BAM) realistic paired-end dataset with PCR duplicates, optical duplicates, soft-clips, and multiple chromosomes. Peak RSS measured via `/usr/bin/time -v`.

```text
Command                          Stock (s)   Fast 1t (s)   1t Speedup   Fast 16t (s)   16t Speedup   Stock RSS    Fast 1t RSS   Fast 16t RSS
------------------------------------------------------------------------------------------------------------------------------------------
MarkDuplicates                     11.924s        2.685s         4.4x         1.161s         10.3x    3819.6 MiB     32.4 MiB       74.3 MiB
SortSam (coordinate)                7.827s        2.390s         3.3x         0.825s          9.5x     888.3 MiB    121.0 MiB      142.6 MiB
AddOrReplaceReadGroups              6.554s        1.844s         3.6x         0.737s          8.9x     629.4 MiB      7.0 MiB       48.4 MiB
CollectInsertSizeMetrics            3.106s        0.258s        12.0x         0.095s         32.6x     464.2 MiB      4.0 MiB        8.0 MiB
CollectAlignmentSummaryMetrics      3.930s        0.324s        12.1x         0.118s         33.3x     871.9 MiB      3.0 MiB        8.0 MiB
SamToFastq (PE)                     7.242s        2.612s         2.8x         3.436s          2.1x    1068.7 MiB     13.0 MiB       28.8 MiB
```

- **Why**: Picard's JVM startup, Java object allocation per SAMRecord, and single-threaded compression/parsing dominate wall time and memory footprint on routine BAM/SAM workflows.
- **How**: Zero-copy BGZF block batches (`flate2` + `zlib-rs`), C11 AVX2/AVX-512 sequence/quality/scoring kernels, compact flat byte slabs, and parallel sort/compression with deterministic block boundaries.
- **Parity**: Verified exact output parity against stock Picard 2.23.4 across all 9 subcommands (18 test cases covering BAM records, SAM tags, metrics TSVs, histograms, `.bai` region queries via `samtools`, `t=1 == t=16` byte-identical determinism, corrupt-input fail-fast, and CPU oversubscription), plus 100% metrics parity on the 596,572-read benchmark fixture.

## Usage Examples

```bash
# Legacy Picard syntax
picard-fast MarkDuplicates I=aligned.bam O=dedup.bam M=metrics.txt TAGGING_POLICY=All CREATE_INDEX=true THREADS=16

# Modern syntax (and drop-in JVM flag compatibility)
picard-fast -Xmx8g -jar picard.jar SortSam -I unsorted.bam -O sorted.bam -SO coordinate --CREATE_INDEX true --THREADS 16

# Metrics without R/Java
picard-fast CollectInsertSizeMetrics I=sorted.bam O=insert_size.txt H=insert_size.pdf THREADS=8
picard-fast CollectAlignmentSummaryMetrics I=sorted.bam O=alignment_summary.txt THREADS=8

# FASTQ extraction (plain or gzipped)
picard-fast SamToFastq I=sorted.bam F=r1.fq.gz F2=r2.fq.gz FU=unpaired.fq.gz THREADS=8
```

## Building from Source

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
cargo test --release
```

## License

MIT License. See [LICENSE](LICENSE).
