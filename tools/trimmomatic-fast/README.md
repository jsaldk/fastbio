# trimmomatic-fast

> **Original Tool:** [Trimmomatic v0.32](http://www.usadellab.org/cms/?page=trimmomatic) (GPL-3.0)
> **Original Authors:** Anthony M. Bolger, Marc Lohse, and Bjoern Usadel
> **Paper:** Bolger AM, Lohse M, Usadel B. *Trimmomatic: a flexible trimmer for Illumina sequence data.* **Bioinformatics**, 30(15):2114–2120, August 2014. https://doi.org/10.1093/bioinformatics/btu170
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!*

A clean-room, zero-dependency Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) drop-in replacement for **Trimmomatic v0.32** (`trimmomatic-fast` v0.2.0) delivering **11.9x–15.4x matched-thread compute speedup** (up to **79x** vs single-threaded upstream) with **100% byte-for-byte FASTQ and `-trimlog` parity**, **107x–214x lower peak RAM** (and up to **53% lower peak RAM** in gzip mode vs v0.1.0), deterministic multi-threaded output (`-threads 1` == `-threads 16`, including raw compressed `.fastq.gz` bytes), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Performance

Measured head-to-head against unmodified upstream **Trimmomatic v0.32** (OpenJDK 11) on realistic 150 bp Illumina datasets (500,000 single-end reads with `ILLUMINACLIP:TruSeq3-SE.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36`; 500,000 paired-end pairs = 1,000,000 reads with `ILLUMINACLIP:TruSeq3-PE-2.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36`, including palindrome read-throughs, 3' adapters, N-bases, and low-quality ends). All timings and peak RSS are medians of 3 interleaved repetitions on a 128-core x86_64 AVX2 host, with **100% exact SHA-256 parity** verified on every output (`SE`, `1P`, `1U`, `2P`, `2U`) and exact raw-byte `-threads 1 == -threads 16` determinism.

### Compute & Pipeline Throughput (500k SE / 1M PE reads, `/dev/null` output)

```text
Workload                       | Thr | Trimmomatic 0.32 | v0.1.0           | v0.2.0           | Speedup |  Orig RSS | v0.2.0 RSS | Parity
-------------------------------+-----+------------------+------------------+------------------+---------+-----------+------------+-------
SE plain 500k (TruSeq3-SE)     |  1t |           4.634s |           0.341s |           0.340s |   13.6x | 1282.9 MB |     6.0 MB | EXACT
SE plain 500k (TruSeq3-SE)     | 16t |           1.589s |           0.137s |           0.121s |   13.1x | 2093.5 MB |    21.3 MB | EXACT
PE plain 500k pairs (1M reads) |  1t |          12.045s |           1.036s |           1.016s |   11.9x | 1288.0 MB |    12.0 MB | EXACT
PE plain 500k pairs (1M reads) | 16t |           2.355s |           0.147s |           0.153s |   15.4x | 3450.4 MB |    24.8 MB | EXACT
```

At 16 threads, `trimmomatic-fast` v0.2.0 processes **6.54M paired-end reads/sec** — **78.7x** faster than single-threaded Trimmomatic v0.32 while using **139x less RAM**.

### End-to-End File-to-File & Compressed `.fastq.gz` I/O (500k SE / 1M PE reads)

```text
Workload                       | Thr | Trimmomatic 0.32 | v0.1.0 RSS | v0.2.0           | v0.2.0 RSS |  Orig RSS | Speedup | Parity
-------------------------------+-----+------------------+------------+------------------+------------+-----------+---------+-------
SE .fastq.gz -> .fastq.gz 500k |  1t |          19.529s |     8.0 MB |           5.947s |     6.0 MB | 1282.0 MB |    3.3x | EXACT
SE .fastq.gz -> .fastq.gz 500k | 16t |          14.431s |    63.8 MB |           1.286s |    30.0 MB | 2428.8 MB |   11.2x | EXACT
PE .fastq.gz -> .fastq.gz 500k |  1t |          39.960s |    11.0 MB |          11.673s |    10.0 MB | 1280.1 MB |    3.4x | EXACT
PE .fastq.gz -> .fastq.gz 500k | 16t |          13.954s |    87.0 MB |           2.659s |    47.4 MB | 2219.2 MB |    5.2x | EXACT
```

*(Note: end-to-end file-to-file timings include local filesystem writeback; `.fastq.gz` uses concurrent R1/R2 decompression and deterministic fixed-chunk RFC 1952 multi-member gzip via a reusable pure-Rust `zlib-rs` `GzipMemberEncoder` with tightened worker queue depths, cutting 16t gzip peak RSS by **45%–53%** vs v0.1.0 and **47x–81x** vs upstream.)*

## Architecture

- **Runtime-dispatched C11 SIMD (`csrc/trim_simd_{avx512,avx2,base,dispatch}.c`)**: Detects AVX-512BW+VL, AVX2, or scalar fallback at startup via `__builtin_cpu_supports`, compiling each ISA in an isolated translation unit.
- **Exact `ILLUMINACLIP` SIMD engine (`src/illuminaclip.rs`, `csrc/trim_simd_*.c`)**:
  - **L1-resident 3x5-mer exact Pigeonhole index**: For clean ACGT reads with `seedMismatches <= 2` and `<= 64` seeds across Medium/Long adapters, three 1024-entry `u64` bitmask tables (24 KB total) screen all adapters in one pass with 3-instruction SSE2/AVX2 16-byte Hamming verification — mathematically exact (zero false negatives).
  - **Vectorized 4-bit popcnt fallback & palindrome scanner**: Handles N-bases, Short (`<16` bp) adapters, and arbitrary `seedMismatches` via `pshufb` + `vpsadbw` 4x64-bit (AVX2) / 8x64-bit (AVX-512) parallel popcount; palindrome mode checks 8 steps/iter (AVX2) or 16 steps/iter (AVX-512) with exact v0.32 quality-weighted scoring.
- **Vectorized quality trimmers (`src/trimmers.rs`, `csrc/trim_simd_*.c`)**:
  - SIMD `LEADING`, `TRAILING`, `AVGQUAL`, `SLIDINGWINDOW` (vectorized 16/32-lane fast path for common `windowSize = 4`), `MAXINFO` (exact v0.32 normalized `i64` score tables), `TOPHRED33`/`TOPHRED64`, and zero-copy read slicing (`ReadView`) with exact N-base zeroing semantics.
- **Deterministic zero-copy pipeline (`src/fastq.rs`, `src/pipeline.rs`)**:
  - Zero-copy in-place chunking in single-threaded mode (`-threads 1`).
  - Concurrent R1/R2 readers, bounded multi-threaded worker pool with tightened queue depths, reusable per-worker RFC 1952 `zlib-rs` `GzipMemberEncoder` and scratch output buffers, and ordered chunk writer using fixed record counts per chunk — guaranteeing byte-identical `-threads 1 == -threads N` outputs.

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
