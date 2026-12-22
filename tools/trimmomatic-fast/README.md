# trimmomatic-fast

> **Original Tool:** [Trimmomatic v0.32](http://www.usadellab.org/cms/?page=trimmomatic) (GPL-3.0)
> **Original Authors:** Anthony M. Bolger, Marc Lohse, and Bjoern Usadel
> **Paper:** Bolger AM, Lohse M, Usadel B. *Trimmomatic: a flexible trimmer for Illumina sequence data.* **Bioinformatics**, 30(15):2114–2120, August 2014. https://doi.org/10.1093/bioinformatics/btu170
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!*

A clean-room, zero-dependency Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) drop-in replacement for **Trimmomatic v0.32** delivering up to **21.7x matched-thread CPU speedup** (**42.3x–86.9x** vs single-threaded upstream) with **100% byte-for-byte FASTQ and `-trimlog` parity**, up to **100–214x lower peak RAM**, deterministic multi-threaded output (`-threads 1` == `-threads 16`, including compressed `.fastq.gz` bytes), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Performance

Measured head-to-head against unmodified upstream **Trimmomatic v0.32** (OpenJDK 11) on realistic 150 bp Illumina datasets (500,000 single-end reads with `ILLUMINACLIP:TruSeq3-SE.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36`; 500,000 paired-end pairs = 1,000,000 reads with `ILLUMINACLIP:TruSeq3-PE-2.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36`, including palindrome read-throughs, 3' adapters, N-bases, and low-quality ends). All timings and peak RSS are medians of 5 interleaved repetitions on a 128-core x86_64 AVX2 host, with **100% exact MD5 parity** verified on every output (`1P`, `1U`, `2P`, `2U`) and exact raw-byte `-threads 1 == -threads 16` determinism.

### Compute & Pipeline Throughput (500k SE / 1M PE reads, `/dev/null` output)

```text
Workload                       | Thr | Trimmomatic 0.32 | trimmomatic-fast | Speedup | vs 1t Orig |  Orig RSS | Fast RSS | Parity
-------------------------------+-----+------------------+------------------+---------+------------+-----------+----------+-------
SE plain 500k (TruSeq3-SE)     |  1t |           6.059s |           0.346s |   17.5x |      17.5x | 1285.0 MB |   6.0 MB | EXACT
SE plain 500k (TruSeq3-SE)     | 16t |           1.710s |           0.142s |   12.1x |      42.8x | 1980.7 MB |  20.8 MB | EXACT
PE plain 500k pairs (1M reads) |  1t |          11.653s |           1.061s |   11.0x |      11.0x | 1289.6 MB |  12.0 MB | EXACT
PE plain 500k pairs (1M reads) | 16t |           2.906s |           0.134s |   21.7x |      86.9x | 3268.1 MB |  32.4 MB | EXACT
```

At 16 threads, `trimmomatic-fast` processes **7.46M paired-end reads/sec (448M reads/min)** — **86.9x** faster than single-threaded Trimmomatic v0.32 while using **101x less RAM**.

### End-to-End File-to-File & Compressed `.fastq.gz` I/O (500k SE / 1M PE reads)

```text
Workload                       | Thr | Trimmomatic 0.32 | trimmomatic-fast | Speedup | vs 1t Orig |  Orig RSS | Fast RSS | Parity
-------------------------------+-----+------------------+------------------+---------+------------+-----------+----------+-------
SE plain 500k                  |  1t |           7.138s |           1.298s |    5.5x |       5.5x | 1283.1 MB |   6.0 MB | EXACT
SE plain 500k                  | 16t |           4.011s |           0.904s |    4.4x |       7.9x | 1339.0 MB |  22.4 MB | EXACT
SE .fastq.gz -> .fastq.gz 500k |  1t |          16.947s |           4.303s |    3.9x |       3.9x | 1285.0 MB |   8.0 MB | EXACT
SE .fastq.gz -> .fastq.gz 500k | 16t |          12.133s |           0.794s |   15.3x |      21.3x | 2004.7 MB |  66.3 MB | EXACT
PE plain 500k pairs (1M reads) |  1t |          13.403s |           2.849s |    4.7x |       4.7x | 1290.0 MB |  12.0 MB | EXACT
PE plain 500k pairs (1M reads) | 16t |           3.584s |           0.927s |    3.9x |      14.5x | 4256.4 MB | 112.3 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k |  1t |          33.598s |           7.949s |    4.2x |       4.2x | 1292.3 MB |  13.0 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k | 16t |          11.072s |           0.794s |   13.9x |      42.3x | 5153.2 MB |  69.8 MB | EXACT
```

*(Note: plain-text 16t file-to-file runs are bound by local disk writeback of 170–350 MB uncompressed FASTQ; `.fastq.gz` uses concurrent R1/R2 decompression and deterministic fixed-chunk RFC 1952 multi-member gzip via pure-Rust `zlib-rs` at default compression level, delivering 13.9x–15.3x matched 16t speedup and 42.3x speedup vs 1t upstream with 74x lower RAM.)*

## Architecture

- **Runtime-dispatched C11 SIMD (`csrc/trim_simd_{avx512,avx2,base,dispatch}.c`)**: Detects AVX-512BW+VL, AVX2, or scalar fallback at startup via `__builtin_cpu_supports`, compiling each ISA in an isolated translation unit.
- **Exact `ILLUMINACLIP` SIMD engine (`src/illuminaclip.rs`, `csrc/trim_simd_*.c`)**:
  - **L1-resident 3x5-mer exact Pigeonhole index**: For clean ACGT reads with `seedMismatches <= 2` and `<= 64` seeds across Medium/Long adapters, three 1024-entry `u64` bitmask tables (24 KB total) screen all adapters in one pass with 3-instruction SSE2/AVX2 16-byte Hamming verification — mathematically exact (zero false negatives).
  - **Vectorized 4-bit popcnt fallback & palindrome scanner**: Handles N-bases, Short (`<16` bp) adapters, and arbitrary `seedMismatches` via `pshufb` + `vpsadbw` 4x64-bit (AVX2) / 8x64-bit (AVX-512) parallel popcount; palindrome mode checks 8 steps/iter (AVX2) or 16 steps/iter (AVX-512) with exact v0.32 quality-weighted scoring.
- **Vectorized quality trimmers (`src/trimmers.rs`, `csrc/trim_simd_*.c`)**:
  - SIMD `LEADING`, `TRAILING`, `AVGQUAL`, `SLIDINGWINDOW` (vectorized 16/32-lane fast path for common `windowSize = 4`), `MAXINFO` (exact v0.32 normalized `i64` score tables), `TOPHRED33`/`TOPHRED64`, and zero-copy read slicing (`ReadView`) with exact N-base zeroing semantics.
- **Deterministic zero-copy pipeline (`src/fastq.rs`, `src/pipeline.rs`)**:
  - Zero-copy in-place chunking in single-threaded mode (`-threads 1`).
  - Concurrent R1/R2 readers, bounded multi-threaded worker pool, per-worker RFC 1952 `zlib-rs` gzip compression, and ordered chunk writer using fixed record counts per chunk — guaranteeing byte-identical `-threads 1 == -threads N` outputs.

## Supported Trimmomatic v0.32 CLI Features

- **Modes & flags**: `PE`, `SE`, `-threads <N>`, `-phred33`, `-phred64` (plus automatic Phred33/64 detection over the first 10,000 reads when omitted), `-trimlog <file>`, `-basein <in>`, `-baseout <out>`, `-version`/`--version`, `-h`/`--help`.
- **Trimmers (arbitrary pipeline order)**:
  - `ILLUMINACLIP:<fastaWithAdaptersEtc>:<seedMismatches>:<palindromeClipThreshold>:<simpleClipThreshold>[:<minAdapterLength>[:<keepBothReads>]]`
  - `SLIDINGWINDOW:<windowSize>:<requiredQuality>`
  - `LEADING:<quality>`
  - `TRAILING:<quality>`
  - `CROP:<length>`
  - `HEADCROP:<length>`
  - `MINLEN:<length>`
  - `AVGQUAL:<quality>`
  - `MAXINFO:<targetLength>:<strictness>`
  - `TOPHRED33`, `TOPHRED64`
- **Formats & reporting**: Plain `.fastq`/`.fq` and compressed `.fastq.gz`/`.fq.gz` (multi-member gzip input supported), exact `-trimlog` output, and Trimmomatic stderr summary lines.

## Building & Drop-in Usage

```bash
cargo build --release
```

Drop-in wrapper (safe to symlink into any `PATH` directory):

```bash
# Paired-end
wrappers/trimmomatic PE -threads 16 -phred33 R1.fastq.gz R2.fastq.gz \
  R1_1P.fastq.gz R1_1U.fastq.gz R2_2P.fastq.gz R2_2U.fastq.gz \
  ILLUMINACLIP:TruSeq3-PE-2.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36

# Single-end
wrappers/trimmomatic SE -threads 16 reads.fastq.gz trimmed.fastq.gz \
  ILLUMINACLIP:TruSeq3-SE.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36
```

## License

Copyright (c) 2026 jsaldk. Licensed under the GNU General Public License v3.0 (see [LICENSE](LICENSE)).
