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

## Release Notes (v0.2.0)

- **Zero-allocation BGZF compression slab**: `BgzfWriter` compresses parallel block batches directly into a reusable pre-allocated slab (`comp_slab`) with reusable `block_sizes`, eliminating per-block `Vec<u8>` allocations and shrinking peak RSS on multi-threaded writes (e.g., `AddOrReplaceReadGroups` 16t: `45.1 MiB -> 35.2 MiB`).
- **Tuned L3-resident batch sizing**: `BgzfWriter` caps batch size at `(threads * 8).clamp(32, 128)` blocks for better cache locality while preserving identical deterministic block boundaries.
- **Zero-copy BAM record writes & bulk parallel output**: `MarkDuplicates` Pass 2 and `AddOrReplaceReadGroups` append BAM records directly into parallel chunk slabs with backpatched 4-byte record lengths and single bulk writes when writing BAM without an index.
- **Pooled mate-tracking buffers**: `MarkDuplicates` and `SamToFastq` recycle `Vec<u8>` QNAME keys and formatted mate buffers via bounded free lists (`remove_entry`), plus batched per-sink FASTQ writes.
- **Dense insert-size histogram**: `CollectInsertSizeMetrics` uses a flat `Vec<u64>` histogram for insert sizes `< 2048` with `BTreeMap` overflow for rare large values.
- **Zero-warning clippy & safe resizing**: passes `cargo clippy --all-targets -- -D warnings` on Rust 1.94.0 with safe `resize(..., 0)` in `sam.rs` and `BgzfReader` reusable block-metadata buffer.

## Benchmarks

### v0.1.0 to v0.2.0 (Interleaved Median-of-3, 500k-Read Paired-End BAM, x86-64-v3 AVX2)

```text
Command                          Threads   v0.1.0 (s)   v0.2.0 (s)   Ratio   v0.1.0 RSS   v0.2.0 RSS
-----------------------------------------------------------------------------------------------------
MarkDuplicates                        1t       1.514s       1.516s   1.00x     27.6 MiB     28.3 MiB
MarkDuplicates                        8t       0.688s       0.763s   0.90x     49.8 MiB     49.5 MiB
MarkDuplicates                       16t       0.569s       0.562s   1.01x     66.5 MiB     74.4 MiB
SortSam (coordinate)                  1t       1.615s       1.708s   0.95x    122.0 MiB    122.0 MiB
SortSam (coordinate)                  8t       0.787s       0.751s   1.05x    138.0 MiB    136.0 MiB
SortSam (coordinate)                 16t       0.766s       0.683s   1.12x    140.9 MiB    142.0 MiB
AddOrReplaceReadGroups                1t       1.288s       1.223s   1.05x      7.0 MiB      7.0 MiB
AddOrReplaceReadGroups                8t       0.524s       0.387s   1.35x     29.0 MiB     25.3 MiB
AddOrReplaceReadGroups               16t       0.344s       0.427s   0.81x     45.1 MiB     35.2 MiB
CollectInsertSizeMetrics              1t       0.165s       0.150s   1.10x      4.0 MiB      4.0 MiB
CollectInsertSizeMetrics              8t       0.073s       0.099s   0.74x      7.0 MiB      9.0 MiB
CollectInsertSizeMetrics             16t       0.060s       0.071s   0.85x      8.0 MiB      8.0 MiB
CollectAlignmentSummaryMetrics        1t       0.150s       0.151s   1.00x      4.0 MiB      3.0 MiB
CollectAlignmentSummaryMetrics        8t       0.097s       0.106s   0.92x      7.0 MiB      7.0 MiB
CollectAlignmentSummaryMetrics       16t       0.069s       0.073s   0.95x      8.0 MiB      7.0 MiB
SamToFastq (PE, .fq)                  1t       2.933s       3.115s   0.94x     14.0 MiB     14.0 MiB
SamToFastq (PE, .fq)                  8t       2.799s       3.250s   0.86x     23.0 MiB     23.4 MiB
SamToFastq (PE, .fq)                 16t       2.242s       3.034s   0.74x     30.4 MiB     32.4 MiB
SamToFastq (PE, .fq.gz)               1t       1.531s       1.381s   1.11x     11.0 MiB     12.0 MiB
SamToFastq (PE, .fq.gz)               8t       0.573s       0.516s   1.11x     28.8 MiB     29.8 MiB
SamToFastq (PE, .fq.gz)              16t       0.445s       0.475s   0.94x     42.0 MiB     46.2 MiB
```

- **Limiter**: On the 500k-read BAM fixture, 80-85% of CPU time in `MarkDuplicates`, `SortSam`, `AddOrReplaceReadGroups`, and `SamToFastq (.fq.gz)` is spent in `zlib-rs` deflate level 5 (retained for byte-exact BGZF parity with v0.1.0); plain `.fq` wall time is dominated by disk write stalls (`u=0.17s, s=0.21s` vs `~3s` wall).
- **Parity**: Byte-exact SHA-256 identity verified across all 7 benchmarked commands (`1t == 8t == 16t` and `v0.1.0 == v0.2.0`).

### vs Stock Picard 2.23.4 (596,572-Read BAM, AVX2)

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
