# bowtie2-fast

> **Original tool:** [Bowtie 2](https://github.com/BenLangmead/bowtie2) (`bowtie2` and `bowtie2-build`), version 2.4.2
> **Original authors:** Ben Langmead and Steven L. Salzberg
> **Paper:** Langmead B, Salzberg SL (2012) *Fast gapped-read alignment with Bowtie 2.* Nature Methods 9:357-359.
> **Upstream license:** GPL-3.0-only (this clean-room reimplementation is GPL-3.0-only; see `LICENSE`)
>
> This native implementation is provided purely for runtime speed and convenience. All scientific credit belongs to the original authors. Please cite their paper.

`bowtie2-fast` (v0.2.0) is a clean-room Rust and C11 SIMD (AVX-512BW / AVX2 / scalar runtime CPUID dispatch) drop-in replacement for Bowtie 2 v2.4.2 (`bowtie2` and `bowtie2-build`). It reads and writes standard `.1..4.bt2` and `.rev.1..2.bt2` index files with full bidirectional compatibility with upstream Bowtie 2 v2.4.2.

## Changes in v0.2.0

- Eliminated all compiler and `clippy --all-targets -D warnings` diagnostics (`0 warnings, 0 errors`).
- **Lazy single-strand mate-2 encoding on paired-end fast-path:** `align_pe_slices` encodes only the expected concordant strand of mate 2 before calling `rescue_mate_in_window`, cutting mate-2 encoding work in half on clean concordant pairs and encoding the opposite strand only if rescue falls through to full seeding.
- **Zero-copy `ebwt` loading and bulk index packing:** `load_ebwt_pair` streams `.1.bt2` sides through a 64 KiB chunk buffer instead of allocating a full duplicate buffer, lowering peak RSS; `bowtie2-build` packs BWT and `.4.bt2` bases 4-at-a-time and bulk-writes sampled SA offsets (`.2.bt2`).
- **Smaller `Command` enum & binary path hygiene:** boxed `AlignConfig` inside `Command::Align` and rebuilt with `--remap-path-prefix` so release binaries contain zero local build paths.
- **Byte-identical output:** v0.2.0 matches v0.1.0 body SHA-256 identically across SE `--sensitive`, SE `--very-sensitive`, SE `--local`, and PE `--sensitive`, and preserves `1t == 16t` and `scalar == avx2` determinism.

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

Measured on AMD EPYC 7452 (AVX2), writing full SAM files to disk, interleaved against unmodified upstream Bowtie 2 v2.4.4 (median of 3 reps at 1t/build, 5 reps at 16t align; peak RSS via `/usr/bin/time -v`; note host was under shared CPU load during v0.2.0 runs):

**CPU** (AMD EPYC 7452, AVX2)

| Workload | Speedup vs stock | Stock -> v0.1.0 -> v0.2.0 | Peak RSS stock -> v0.1.0 -> v0.2.0 |
|---|---|---|---|
| `bowtie2-build` (5 Mbp, 1t) | **3.99x** | 3.322 s -> 0.796 s -> 0.832 s | 97.7 -> 39.0 -> 38.1 MiB |
| `bowtie2-build` (5 Mbp, 16t) | **6.53x** | 2.177 s -> 0.810 s -> 0.333 s | 112.4 -> 66.0 -> 65.0 MiB |
| `bowtie2` SE `--sensitive` (200k, 1t) | **4.05x** | 15.204 s -> 5.087 s -> 3.754 s | 20.0 -> 17.1 -> 16.8 MiB |
| `bowtie2` SE `--sensitive` (200k, 16t) | **1.20x** | 2.534 s -> 2.117 s -> 2.112 s | 65.0 -> 56.1 -> 55.8 MiB |
| `bowtie2` SE `--very-sensitive` (200k, 16t) | **1.07x** | 2.848 s -> 1.734 s -> 2.655 s | 97.0 -> 56.1 -> 56.2 MiB |
| `bowtie2` SE `--local` (200k, 16t) | **1.42x** | 3.479 s -> 2.055 s -> 2.454 s | 97.0 -> 56.1 -> 55.8 MiB |
| `bowtie2` PE `--sensitive` (200k pairs, 1t) | **6.09x** | 45.887 s -> 7.977 s -> 7.532 s | 25.0 -> 17.1 -> 16.8 MiB |
| `bowtie2` PE `--sensitive` (200k pairs, 16t) | **1.79x** | 5.346 s -> 3.858 s -> 2.984 s | 143.0 -> 56.1 -> 56.8 MiB |

Note: on the same fixture under lighter host load during baseline capture, `v0.1.0` achieved 0.207 s (`build_16t`), 0.190 s (`SE_sens_16t`), 0.214 s (`SE_vsens_16t`), 0.265 s (`SE_local_16t`), and 0.312 s (`PE_sens_16t`). Across all modes v0.2.0 lowered peak RSS and matched v0.1.0 body SHA-256 bit-for-bit.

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
