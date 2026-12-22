# bowtie2-fast

> **Original tool:** [Bowtie 2](https://github.com/BenLangmead/bowtie2) (`bowtie2` and `bowtie2-build`), version 2.4.2
> **Original authors:** Ben Langmead and Steven L. Salzberg
> **Paper:** Langmead B, Salzberg SL (2012) *Fast gapped-read alignment with Bowtie 2.* Nature Methods 9:357-359.
> **Upstream license:** GPL-3.0-only (this clean-room reimplementation is GPL-3.0-only; see `LICENSE`)
>
> This native implementation is provided purely for runtime speed and convenience. All scientific credit belongs to the original authors. Please cite their paper.

`bowtie2-fast` is a clean-room Rust and C11 SIMD (AVX-512BW / AVX2 / scalar runtime CPUID dispatch) drop-in replacement for Bowtie 2 v2.4.2 (`bowtie2` and `bowtie2-build`). It reads and writes standard `.1..4.bt2` and `.rev.1..2.bt2` index files with full bidirectional compatibility with upstream Bowtie 2 v2.4.2.

## Key Engineering Highlights

- **Standard `.bt2` cross-compatibility:** indexes built by upstream `bowtie2-build` load directly with zero conversion, and indexes built by `bowtie2-fast build` load cleanly in unmodified upstream `bowtie2 v2.4.2` with byte-identical alignments.
- **Cache-line-aligned FM-index with fused LF-walk:** `.1.bt2` 64-byte sides (48 B packed 2-bit BWT + 16 B cumulative Occ checkpoints) are queried in-place using hardware `popcnt`, fused `bwt_char + lf_step` walks, `hi - lo == 1` short-circuiting, software prefetching (`_mm_prefetch`), and a 3-anchor early-stop uniqueness proof that eliminates redundant seed walks on clean unique reads while falling back to the full multi-seed grid on repeats, indels, and noisy reads.
- **Runtime-dispatched C11 SIMD kernels (`AVX-512BW`, `AVX2`, scalar):**
  - 64-base (AVX-512BW) / 32-base (AVX2) ungapped verifier with Phred quality mismatch scoring resolves clean placements in nanoseconds without invoking DP.
  - Single-register 32-diagonal (AVX-512BW) / dual-register (AVX2) banded Gotoh affine-gap DP with Farrar Lazy-F propagation for end-to-end and `--local` gapped alignment.
  - SIMD 16-mer window scanner for fast L1-cached paired-end concordant mate rescue.
- **Zero-allocation streaming pipeline:** chunked FASTQ block reader (with transparent `.gz` support via `zlib-rs`), persistent worker pool, and dedicated ordered SAM writer thread deliver deterministic output (`1t == 16t` byte-identical).
- **TLB-friendly 2-level parallel radix `bowtie2-build`:** 256 coarse 4-mer buckets refined in parallel into L1-sized sub-buckets with 2-instruction 32-bp packed `u64` prefix keys and exact `$ > T` tie-breaking.

## Performance

5.0 Mbp multi-contig bacterial genome (4.6 Mbp chromosome with 7 embedded 1.5 kbp rRNA-like repeats, 20 embedded 800 bp IS elements, and N-gaps, plus 250 kbp and 150 kbp plasmids). Simulated 150 bp Illumina reads (~0.6% substitution, ~0.05% indel, 1% soft-clipped adapter reads, 0.5% unmapped): 200,000 single-end reads and 200,000 paired-end pairs (400,000 mates, insert size N(320, 45)).

Measured on AMD EPYC 7452 (AVX2), writing full SAM files to disk, interleaved against unmodified upstream Bowtie 2 v2.4.2 (median of 3 reps at 1t, 5 reps at 16t; peak RSS via `/usr/bin/time -v`).

**CPU** (AMD EPYC 7452, AVX2)

| Workload | Speedup | Time before -> after | Throughput before -> after | Peak RSS before -> after |
|---|---|---|---|---|
| `bowtie2-build` (5 Mbp, 1t) | **3.05x** | 2.033 s -> 0.666 s | 2.46 -> 7.51 Mbp/s | 98.4 -> 39.0 MiB |
| `bowtie2-build` (5 Mbp, 16t) | **8.01x** | 2.360 s -> 0.295 s | 2.12 -> 16.95 Mbp/s | 120.1 -> 67.0 MiB |
| `bowtie2` SE `--sensitive` (200k, 1t) | **6.63x** | 15.234 s -> 2.297 s | 13.1k -> 87.1k reads/s | 19.0 -> 18.1 MiB |
| `bowtie2` SE `--sensitive` (200k, 16t) | **5.41x** | 1.649 s -> 0.305 s | 121.3k -> 655.7k reads/s | 65.0 -> 62.1 MiB |
| `bowtie2` SE `--very-sensitive` (200k, 16t) | **7.41x** | 2.776 s -> 0.375 s | 72.0k -> 533.3k reads/s | 97.0 -> 84.1 MiB |
| `bowtie2` SE `--local` (200k, 16t) | **8.16x** | 2.981 s -> 0.365 s | 67.1k -> 547.9k reads/s | 97.0 -> 54.1 MiB |
| `bowtie2` PE `--sensitive` (200k pairs, 1t) | **11.28x** | 50.560 s -> 4.480 s | 7.9k -> 89.3k reads/s | 24.0 -> 18.1 MiB |
| `bowtie2` PE `--sensitive` (200k pairs, 16t) | **9.83x** | 4.939 s -> 0.503 s | 81.0k -> 795.2k reads/s | 137.0 -> 60.1 MiB |

Note: single-threaded `bowtie2-build` achieves 3.05x (below 5x) due to the two-pass radix scatter and BWT/ftab serialization; multi-threaded `bowtie2-build` (16t) achieves 8.01x and all alignment modes achieve 5.4x to 11.3x speedup with lower peak RSS than upstream.

## Alignment Parity vs Upstream Bowtie 2 v2.4.2

| Mode | Records | Mapped Agree | Exact Coord (incl. ties) | Exact `AS:i:` | Exact CIGAR | Exact `NM:i:` | `samtools quickcheck` |
|---|---|---|---|---|---|---|---|
| SE `--sensitive` | 200,000 | 99.999% | 99.991% | 99.999% | 99.857% | 99.956% | PASS |
| SE `--very-sensitive` | 200,000 | 100.000% | 99.992% | 100.000% | 99.857% | 99.957% | PASS |
| SE `--local` | 200,000 | 100.000% | 99.999% | 99.999% | 99.742% | 99.742% | PASS |
| PE `--sensitive` | 400,000 | 100.000% | 99.997% | 99.999% | 99.999% | 99.998% | PASS |

Additional verification gates passed:
- **Bidirectional index compatibility:** 10,000 / 10,000 (100.000%) byte-identical alignments both when upstream `bowtie2 v2.4.2` reads a `bowtie2-fast build` index and when `bowtie2-fast` reads an upstream `bowtie2-build` index.
- **Thread determinism (`1t == 16t`):** 100.000% byte-identical SAM output (200,004 SE lines; 400,004 PE lines).
- **ISA parity (`BT2_FAST_SIMD=scalar` vs `avx2`):** 100.000% byte-identical SAM output on 10,000 reads and 100/100 randomized DP and ungapped unit tests.

## Drop-In Usage

Use `wrappers/bowtie2` and `wrappers/bowtie2-build` as direct drop-in replacements (both resolve symlinks via `readlink -f`).

```bash
# Build a standard Bowtie 2 index (readable by both bowtie2-fast and upstream bowtie2)
wrappers/bowtie2-build --threads 16 genome.fa genome_idx

# Single-end end-to-end and local alignment
wrappers/bowtie2 -p 16 -x genome_idx -U reads.fq.gz -S out.sam
wrappers/bowtie2 -p 16 --very-sensitive-local -x genome_idx -U reads.fq.gz -S out_local.sam

# Paired-end alignment with read group
wrappers/bowtie2 -p 16 --reorder --rg-id s1 --rg SM:sample1 \
  -x genome_idx -1 r1.fq.gz -2 r2.fq.gz -S paired.sam

# Inspect active SIMD level (override with BT2_FAST_SIMD=scalar|avx2|avx512)
bowtie2-fast --info
```

Supported options include `-x`, `-U`, `-1`, `-2`, `--interleaved`, `-q`, `-f`, `-r`, `.gz` input, `-S`, `--end-to-end`, `--local`, all eight presets (`--very-fast` through `--very-sensitive-local`), `-N 0|1`, `-L`, `-i`, `-D`, `-R`, `-I`/`--minins`, `-X`/`--maxins`, `--fr`/`--rf`/`--ff`, `--dovetail`, `--no-contain`, `--no-overlap`, `--no-mixed`, `--no-discordant`, `-k`, `-a`/`--all`, `--mp`, `--np`, `--rdg`, `--rfg`, `--ma`, `--score-min`, `--n-ceil`, `--dpad`, `--gbar`, `--ignore-quals`, `--nofw`, `--norc`, `--no-unal`, `--no-head`, `--no-sq`, `--rg-id`, `--rg`, `--omit-sec-seq`, `--xeq`, `-p`/`--threads`, `--reorder`, `-5`/`-3`, `-s`/`-u`, `--phred33`/`--phred64`, `--seed`, `--quiet`, `--version`, and `--info`.

## Build and Requirements

- Linux x86-64 with `rustc`/`cargo` (edition 2021) and a C11 compiler (`gcc`/`cc`).
- Runtime shared library dependencies: `libc`, `libm`, and `libgcc_s` only.
- Portable baseline target is `x86-64-v2` (configured in `.cargo/config.toml`), with AVX2 and AVX-512BW kernels compiled in separate translation units and selected at runtime via CPUID.

```bash
cargo test --release
cargo build --release
```
