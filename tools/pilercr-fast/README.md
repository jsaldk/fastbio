# pilercr-fast

> **Original Tool:** [PILER-CR v1.06](http://www.drive5.com/piler/) (CRISPR Repeat Identification and Analysis)  
> **Original Author:** Robert C. Edgar  
> **Original Paper:** Edgar R.C., *"PILER-CR: fast and accurate identification of CRISPR repeats"*, *BMC Bioinformatics* 8:18 (2007), [doi:10.1186/1471-2105-8-18](https://doi.org/10.1186/1471-2105-8-18)  
> **Upstream License:** Public Domain  
>
> *This clean-room native implementation is provided purely for convenience, lower memory footprint, and runtime speed — all scientific credit belongs to the original author. Please cite Edgar (2007)!*

## Overview

`pilercr-fast` v0.2.0 is a clean-room, zero-dependency pure-Rust (`std`-only) + C11 exact rolling k-mer / AVX-512 / AVX2 / scalar SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **PILER-CR v1.06**.

- **Pure CPU by default (`--device cpu`, `0 MiB` VRAM):** Never calls `dlopen` on any CUDA or NVIDIA library unless GPU execution is explicitly requested via `--device gpu`, `--gpu 1`, or `--device auto`.
- **Zero external runtime dependencies:** The `pilercr-fast` binary links only `libc.so.6`, `libm.so.6`, and `libgcc_s.so.1` (includes built-in pure-Rust RFC 1952/1951 GZIP decompression for `.fa.gz` / `.fna.gz` inputs). Optional CUDA shared libraries (`libpilercr_fast_cuda.so` and `libpilercr_fast_cuda_cu12.so`) link only `libc.so.6`.
- **100% byte-exact determinism:** Identical report and `-seq` consensus FASTA SHA-256 across 1t, 16t, scalar, AVX2, AVX-512, cgroup oversubscription (`taskset -c 0 -t 8`), `CUDA_VISIBLE_DEVICES="" --device auto`, CUDA 13, and CUDA 12 across multiple GPU architectures.
- **Full PILER-CR v1.06 CLI & report compatibility:** Supports `-in`, `-out`, `-seq`, `-trimseqs`, `-noinfo`, `-quiet`, `-minarray`, `-mincons`, `-minrepeat`, `-maxrepeat`, `-minspacer`, `-maxspacer`, `-minrepeatratio`, `-minspacerratio`, `-minhitlength`, `-minid`, `-options`/`-h`/`--help`, `--version`, plus `-t`/`--threads`, `--device cpu|gpu|auto`, and `--gpu 0|1`, emitting standard Detail Report, Summary by Similarity (`+`/`-` orientation consensus MSA), Summary by Position, and `-seq` consensus FASTA.

## Benchmarks & Parity

Measured head-to-head against unmodified **PILER-CR v1.06** on:
1. **Single microbial genome:** *Methanobrevibacter ruminantium* M1 (`2.94 Mbp`, real biological CRISPR arrays) and *Aquifex aeolicus* VF5 (`1.55 Mbp`, real biological CRISPR arrays).
2. **Parity validation cohort:** `6.13 Mbp` combining real *M. ruminantium* + *A. aeolicus* genomes with 40 diverse planted CRISPR arrays (repeat lengths 20–48 bp, spacer lengths 24–47 bp, 4–18 copies, substitutions, reverse-complement families) and 80 negative decoys (homopolymers and tandem repeats).
3. **100 Mbp metagenome cohort:** `99.53 Mbp` across 192 microbial contigs containing real and planted CRISPR arrays.

### v0.2.0 vs v0.1.0 (3-Run Median, Pure CPU Default, `0 MiB` VRAM)

v0.2.0 adds an exact lossless rolling k-mer seed scanner (`seed_k` in `[6, 8]`), binary-doubling run detection in the AVX-512/AVX2/scalar kernels, streaming DEFLATE decompression with slicing-by-8 CRC32, direct unbuffered-read FASTA streaming, hoisted per-worker DP/seed scratch buffers, and buffered report output. All 7 benchmark runs maintain 100% byte-exact parity against v0.1.0 (identical report body and consensus FASTA SHA-256) and across `1t == 8t == 16t == scalar == avx2`.

```text
Workload                          Mode       Total (v0.1.0 -> v0.2.0)   Scan (v0.1.0 -> v0.2.0)    Peak RAM (v0.1.0 -> v0.2.0)
----------------------------------------------------------------------------------------------------------------------------------
Synthetic genome (5.01 Mbp)       CPU 1t     0.092s -> 0.048s (1.92x)   0.060s -> 0.014s (4.29x)     8.0 MiB ->  8.0 MiB
Synthetic genome (5.01 Mbp)       CPU 8t     0.037s -> 0.032s (1.16x)   0.010s -> 0.005s (2.00x)     8.0 MiB ->  8.0 MiB
Synthetic genome (5.01 Mbp)       CPU 16t    0.035s -> 0.032s (1.09x)   0.007s -> 0.006s (1.17x)     8.0 MiB ->  8.0 MiB
Metagenome (59.43 Mbp, 120 seqs)  CPU 1t     0.876s -> 0.341s (2.57x)   0.699s -> 0.158s (4.42x)    60.0 MiB -> 60.0 MiB
Metagenome (59.43 Mbp, 120 seqs)  CPU 8t     0.212s -> 0.147s (1.44x)   0.092s -> 0.025s (3.68x)    60.0 MiB -> 60.0 MiB
Metagenome (59.43 Mbp, 120 seqs)  CPU 16t    0.160s -> 0.157s (1.02x)   0.050s -> 0.015s (3.33x)    60.0 MiB -> 60.0 MiB
Metagenome (59.43 Mbp, .fa.gz)    CPU 16t    0.586s -> 0.436s (1.34x)   0.048s -> 0.016s (3.00x)   115.5 MiB -> 78.0 MiB (1.48x)
```

*Note:* Plain 16-thread metagenome wall time is I/O/parse-dominated (`0.105s` load vs `0.015s` scan). Gzipped input benefits from streaming DEFLATE + slicing-by-8 CRC32 (`0.529s -> 0.409s` load) and avoids holding the full uncompressed FASTA in memory (`-32.5%` peak RSS).

### CPU Mode vs Stock PILER-CR v1.06 (v0.1.0 Baseline, `0 MiB` VRAM)

```text
Workload                          Mode       Speedup   Time (Before -> After)   Peak RAM (Before -> After)   Parity vs PILER-CR v1.06
----------------------------------------------------------------------------------------------------------------------------------------
M. ruminantium M1 (2.94 Mbp)      CPU 16t    21.2x     1.04s -> 0.049s           9.0 MiB ->   6.0 MiB (1.5x) 100% loci & exact consensus
M. ruminantium M1 (2.94 Mbp)      CPU 1t      3.7x     1.04s -> 0.28s            9.0 MiB ->   6.0 MiB (1.5x) 100% byte-exact == CPU 16t
Parity cohort (6.13 Mbp, plain)   CPU 16t    25.4x     1.78s -> 0.07s           15.6 MiB ->  13.0 MiB (1.2x) 49/49 (100%) recall & cons
Parity cohort (6.13 Mbp, .fa.gz)  CPU 16t    14.8x     1.78s -> 0.12s           15.6 MiB ->  15.0 MiB        100% native gzip parity
Metagenome (99.53 Mbp, 192 seqs)  CPU 16t    64.4x    18.68s -> 0.29s          142.0 MiB ->  99.0 MiB (1.4x) 100% recall, 0 decoys
Metagenome (99.53 Mbp, 192 seqs)  CPU 1t     11.1x    18.68s -> 1.68s          142.0 MiB ->  99.0 MiB (1.4x) 100% byte-exact == CPU 16t
```

### GPU Mode (Opt-In `--device gpu`, Dual CUDA 13 / CUDA 12)

```text
Workload                          Mode                  Speedup vs Stock   Time (Before -> After)   Peak Host RAM   Parity vs CPU
---------------------------------------------------------------------------------------------------------------------------------------
Metagenome (99.53 Mbp, 192 seqs)  GPU L40  + 16t CU12   16.7x              18.68s -> 1.12s          256.7 MiB       100% byte-exact sha256
Metagenome (99.53 Mbp, 192 seqs)  GPU L40  + 16t CU13   14.4x              18.68s -> 1.30s          256.9 MiB       100% byte-exact sha256
Metagenome (99.53 Mbp, 192 seqs)  GPU L40  + 1t  CU13   15.1x (1.35x 1t)   18.68s -> 1.24s          256.9 MiB       100% byte-exact sha256
Metagenome (99.53 Mbp, 192 seqs)  GPU A5000+ 16t CU12   15.1x              18.68s -> 1.24s          277.3 MiB       100% byte-exact sha256
Metagenome (99.53 Mbp, 192 seqs)  GPU A5000+ 1t  CU12   15.3x (1.38x 1t)   18.68s -> 1.22s          277.7 MiB       100% byte-exact sha256
```

*Note:* On multi-core CPUs, the default pure-CPU AVX2/AVX-512 scanner (`0.29s` on 99.5 Mbp at 16t, `0 MiB` VRAM) is fastest because one-time CUDA context initialization (`~0.35s`) exceeds the entire 16-thread CPU runtime. Opt-in GPU mode accelerates 1-thread hosts (`1.68s -> 1.22s` on 99.5 Mbp) and large multi-hundred-Mbp cohorts while preserving 100% byte-exact parity with CPU (`CPU == CU13 == CU12`).

## Drop-In Usage

Use `pilercr-fast` directly or via the drop-in `wrappers/pilercr` symlink with exact PILER-CR v1.06 flags:

```bash
# Default pure-CPU mode (0 MiB VRAM, plain or .fa.gz input)
pilercr -in genome.fa -out crispr.txt -seq consensus.fa

# Fast multi-threaded metagenome scan with custom thresholds
pilercr -in metagenome.fa.gz -out crispr.txt -seq consensus.fa -trimseqs -noinfo -t 16

# Opt-in GPU acceleration (or --device auto with transparent CPU fallback)
pilercr --device gpu -in metagenome.fa -out crispr.txt -noinfo -t 16
```

### Environment Overrides

- `PILERCR_FAST_SIMD=scalar|avx2|avx512` — override runtime CPUID SIMD dispatch (safely bounded by host CPU capabilities).
- `PILERCR_FAST_CUDA_LIB=/path/to/libpilercr_fast_cuda.so` — explicit CUDA backend library path.
- `PILERCR_FAST_CUDA_DIR=/path/to/lib` — directory searched for `libpilercr_fast_cuda.so` (CUDA 13) and `libpilercr_fast_cuda_cu12.so` (CUDA 12).

## Building from Source

```bash
# Build pure-Rust + C11 SIMD binary (zero external crates)
cargo build --release
cargo test --release

# Build optional dual CUDA 13 + CUDA 12 shared libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12

# Stage self-contained dist/ bundle with SHA256SUMS
./scripts/stage_dist.sh target/release/pilercr-fast ./lib ./dist
```

## License

MIT License (see `LICENSE`).
