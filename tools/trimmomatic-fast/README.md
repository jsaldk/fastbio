# trimmomatic-fast

> **Original Tool:** [Trimmomatic v0.32](http://www.usadellab.org/cms/?page=trimmomatic) (GPL-3.0)
> **Original Authors:** Anthony M. Bolger, Marc Lohse, and Bjoern Usadel
> **Paper:** Bolger AM, Lohse M, Usadel B. *Trimmomatic: a flexible trimmer for Illumina sequence data.* **Bioinformatics**, 30(15):2114–2120, August 2014. https://doi.org/10.1093/bioinformatics/btu170
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!*

A clean-room, zero-dependency Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) drop-in replacement for **Trimmomatic v0.32** (`trimmomatic-fast` v0.3.0) delivering **10.8x–18.2x matched-thread compute speedup** (up to **75x** vs single-threaded upstream) with **100% byte-for-byte FASTQ and `-trimlog` parity**, **65x–214x lower peak RAM**, deterministic multi-threaded output (`-threads 1` == `-threads 8` == `-threads 16`, including raw compressed `.fastq.gz` bytes), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Performance

Measured head-to-head against unmodified upstream **Trimmomatic v0.32** (OpenJDK 11) on realistic 150 bp Illumina datasets (500,000 single-end reads with `ILLUMINACLIP:TruSeq3-SE.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36`; 500,000 paired-end pairs = 1,000,000 reads with `ILLUMINACLIP:TruSeq3-PE-2.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36`, including palindrome read-throughs, 3' adapters, N-bases, and low-quality ends). All `v0.2.0` vs `v0.3.0` timings and peak RSS are medians of 3 interleaved repetitions with freshly unlinked outputs on a 128-core x86_64 AVX2 host, with **100% exact SHA-256 parity** verified on every output (`SE`, `1P`, `1U`, `2P`, `2U`) and exact raw-byte `-threads 1 == -threads 8 == -threads 16` determinism (and raw `.fastq.gz` equality with `v0.2.0`).

### Compute & Pipeline Throughput (500k SE / 1M PE reads, `/dev/null` output)

```text
Workload                       | Thr | Trimmomatic 0.32 | v0.2.0           | v0.3.0           | vs v0.2 | vs Orig |  Orig RSS | v0.3.0 RSS | Parity
-------------------------------+-----+------------------+------------------+------------------+---------+---------+-----------+------------+-------
SE plain 500k (TruSeq3-SE)     |  1t |           4.632s |           0.347s |           0.315s |   1.10x |   14.7x | 1284.4 MB |     6.0 MB | EXACT
SE plain 500k (TruSeq3-SE)     |  8t |           2.066s |           0.156s |           0.136s |   1.15x |   15.2x | 2047.7 MB |    17.6 MB | EXACT
SE plain 500k (TruSeq3-SE)     | 16t |           1.381s |           0.126s |           0.128s |   0.98x |   10.8x | 1458.0 MB |    22.3 MB | EXACT
PE plain 500k pairs (1M reads) |  1t |          11.405s |           1.084s |           0.960s |   1.13x |   11.9x | 1296.0 MB |    12.0 MB | EXACT
PE plain 500k pairs (1M reads) |  8t |           2.916s |           0.186s |           0.160s |   1.16x |   18.2x | 2204.7 MB |    34.1 MB | EXACT
PE plain 500k pairs (1M reads) | 16t |           2.662s |           0.156s |           0.152s |   1.03x |   17.5x | 4436.2 MB |    26.6 MB | EXACT
```

At 16 threads, `trimmomatic-fast` v0.3.0 processes **6.58M paired-end reads/sec** — **75.0x** faster than single-threaded Trimmomatic v0.32 while using **167x less RAM**.

### End-to-End File-to-File & Compressed `.fastq.gz` I/O (500k SE / 1M PE reads)

```text
Workload                       | Thr | Trimmomatic 0.32 | v0.2.0           | v0.3.0           | vs v0.2 | vs Orig |  Orig RSS | v0.3.0 RSS | Parity
-------------------------------+-----+------------------+------------------+------------------+---------+---------+-----------+------------+-------
SE .fastq.gz -> .fastq.gz 500k |  1t |          18.032s |           4.910s |           4.938s |   0.99x |    3.7x | 1282.1 MB |     6.0 MB | EXACT
SE .fastq.gz -> .fastq.gz 500k |  8t |          13.641s |           0.610s |           0.628s |   0.97x |   21.7x | 1985.1 MB |    22.8 MB | EXACT
SE .fastq.gz -> .fastq.gz 500k | 16t |          13.843s |           0.618s |           0.615s |   1.00x |   22.5x | 2441.2 MB |    30.9 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k |  1t |          38.641s |           9.197s |           9.152s |   1.00x |    4.2x | 1290.7 MB |    10.0 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k |  8t |          11.760s |           1.065s |           1.060s |   1.00x |   11.1x | 3885.5 MB |    43.1 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k | 16t |          11.723s |           0.633s |           0.620s |   1.02x |   18.9x | 3274.5 MB |    44.8 MB | EXACT
```

*(Note: end-to-end `.fastq.gz` runs use concurrent R1/R2 decompression and deterministic fixed-chunk RFC 1952 multi-member gzip via a reusable pure-Rust `zlib-rs` `GzipMemberEncoder`, preserving byte-identical compressed `.fastq.gz` outputs across `-threads 1`, `8`, and `16` and matching `v0.2.0` raw bytes.)*

## Architecture

- **Runtime-dispatched C11 SIMD (`csrc/trim_simd_{avx512,avx2,base,dispatch}.c`)**: Detects AVX-512BW+VL, AVX2, or scalar fallback at startup via `__builtin_cpu_supports`, compiling each ISA in an isolated translation unit.
- **Exact `ILLUMINACLIP` SIMD engine (`src/illuminaclip.rs`, `csrc/trim_simd_*.c`)**:
  - **Packed single-table 3x5-mer exact Pigeonhole index (v0.3.0)**: For clean ACGT reads with `seedMismatches <= 2` and `<= 21` seeds across Medium/Long adapters (covering TruSeq2/3-SE, TruSeq3-PE, and TruSeq3-PE-2), packs all three 5-mer masks into a single 8 KB `u64[1024]` table (`3 × 21 = 63` bits) and computes collision-free ASCII 5-mer indices inline in one pass (1 L1 load/base, no `b2[]`/`k5[]` temporaries) with SSE2 16-byte Hamming verification — mathematically exact (zero false negatives). Adapters with `22..=64` seeds fall back to the 24 KB 3-table index.
  - **Fast ASCII AVX2/SSE2 palindrome scanner (v0.3.0)**: For clean ACGT read pairs (`<= 1024` bp total), validates and reverse-complements R2 into a compact stack buffer and checks 2 steps (even + odd) per iteration with branchless SSE2 `pcmpeqb` + `pmovmskb` + `popcnt`, avoiding 4-bit `u64` packing on the common path.
  - **Vectorized 4-bit popcnt fallback**: Handles N-bases, reads `> 1024` bp, Short (`<16` bp) adapters, and arbitrary `seedMismatches` via `pshufb` + `vpsadbw` 4x64-bit (AVX2) / 8x64-bit (AVX-512) parallel popcount.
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
