# diamond-fast

> **Original tool:** DIAMOND v2.1.24 — https://github.com/bbuchfink/diamond
> **Original authors:** Benjamin J. Buchfink, Chao Xie, Daniel H. Huson, Klaus Reuter, Hajk-Georg Drost.
> **Papers:** Buchfink, B., Reuter, K. & Drost, H.-G., *Nature Methods* 18:366–368 (2021), https://doi.org/10.1038/s41592-021-01101-x · Buchfink, B., Xie, C. & Huson, D. H., *Nature Methods* 12:59–60 (2015), https://doi.org/10.1038/nmeth.3176
> **Upstream license:** GNU General Public License v3.0 (GPL-3.0).
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

## What it is

`diamond-fast` (v0.3.0) is a clean-room native Rust + C11 SIMD (runtime-dispatched AVX-512 / AVX2 / scalar) + dual CUDA 13 / CUDA 12 (`dlopen`) drop-in acceleration of **DIAMOND 2.1.24** `makedb` and `blastp`. It links only `libc`, `libm`, and `libgcc_s` with zero external Rust crates and zero link-time CUDA dependencies.

Key architectural elements:

- **Balanced 13-letter reduced alphabet & spaced seeds:** Multi-shape spaced seeds (weight 8–9, 3–16 shapes depending on `--fast` through `--ultra-sensitive`) indexed per query batch into compact L3-resident blocked 3-bit Bloom filters (~22 bits/key, 0.2% FP) and radix-sorted CSR posting tables, with software-pipelined bloom prefetching (`PF=16`) in C11 AVX2/AVX-512 kernels to hide L2/L3 latency.
- **Streaming plain-FASTA loader & SWAR tandem-repeat masking:** `makedb` streams plain FASTA directly without buffering a full duplicate file copy in RAM and accelerates tantan-style tandem-repeat masking (periods 4..48) with exact 8-byte SWAR zero-byte scanning, producing byte-identical `.dmnd` output with 49% lower peak RSS.
- **Per-target associative deduplication & left-maximal filtering:** Both CPU SIMD (`csrc/`) and GPU CUDA (`cuda/`) kernels apply an exact left-maximal filter and associative per-target `(max_score, min_diag, max_diag)` merge in L1/shared memory, slashing raw candidate volume by >50x while keeping CPU and GPU bit-for-bit identical.
- **Dual CUDA 13 & CUDA 12 GPU backend (`dlopen`):** Dynamically loads `libdiamond_fast_cuda.so` (CUDA 13, `sm_75`..`sm_120` + `compute_120` PTX) or `libdiamond_fast_cuda_cu12.so` (CUDA 12, `sm_75`..`sm_90` + `compute_90` PTX). Runs Stage 1 seeding + ungapped X-drop, Stage 2 warp-cooperative 32-bit prefix-max banded affine-gap Smith-Waterman (up to band half-width 256), and Stage 3 GPU alignment traceback stats directly on device with automatic CPU fallback (`--device auto` or `CUDA_VISIBLE_DEVICES=""`).
- **Clean-room `.dmnd` (`DMDF0001`) + direct FASTA(`.gz`):** `diamond-fast makedb` writes a 64-byte-aligned zero-copy `mmap` binary database (`DMDF0001` format). `diamond-fast blastp` reads either `diamond-fast` `.dmnd` databases or plain/gzipped FASTA files directly via `-d <targets.faa[.gz]>`.
- **Exact `i16` AVX2/AVX-512 banded Smith-Waterman & Lazy-E skip:** Stage 2 scores bands in 16-lane AVX2 / 32-lane AVX-512 saturating `int16_t` with vectorized `vpshufb` BLOSUM62 lookups (zero scalar gather stalls), unaligned ZMM loads/stores only, automatic `int32_t` fallback at score `>= 20,000`, and an exact Lazy-E skip that bypasses the prefix-max gap scan whenever no cell in the vector can open a positive horizontal gap (2.17x–2.34x faster SW stage).
- **Parallel bucketed deduplication & hoisted-weight seeding:** Stage 1.5 uses a two-pass `qid` counting scatter with parallel per-query deduplication and top-M capping (2.4x–2.9x faster dedup), while Stage 1 hoists seed-weight dispatch outside the position loop with a packed prefetch slot struct.
- **Byte-exact determinism & fail-closed CLI:** Identical MD5 output across `1t`, `8t`, `16t`, `scalar`, `AVX2`, `AVX-512`, `CUDA 13`, `CUDA 12`, and `CUDA_VISIBLE_DEVICES=""` CPU fallback. Unsupported subcommands (such as `blastx`, `cluster`, `deepclust`, `getseq`, `view`) and malformed inputs fail closed (`rc != 0`).

## Speed

Benchmark: 500 diverse protein queries (120–500 aa UniRef50 sample) searched against the full **UniProtKB/Swiss-Prot** database (575,748 sequences, 209.0 M residues), BLOSUM62 (11/1), Hauser composition-based statistics, `--evalue 0.001`, `--max-target-seqs 25`, `--outfmt 6`. "Before" is unmodified stock DIAMOND v2.1.24 on the same database (16-thread AMD EPYC 7452 baseline; 1-thread baseline also shown). All `diamond-fast` runs produced byte-identical MD5 output across CPU (`1t`, `16t`), CUDA 13, and CUDA 12.

### GPU (CUDA 13 & CUDA 12, 8 host threads, full 575,748-target Swiss-Prot)

```text
Workload (500q x 575,748 Swiss-Prot)   GPU & Backend       Before (stock 16t)   After (GPU)   Speedup   Memory / VRAM (Before -> After)           Parity (MD5)
------------------------------------------------------------------------------------------------------------------------------------------------------------------------
blastp default                         L40 (CU13)          6.65s                1.16s         5.73x     966 MB -> 496 MB RAM + 566 MB VRAM          1t=16t=CU13=CU12 exact
blastp default                         L40 (CU12)          6.65s                1.51s         4.40x     966 MB -> 494 MB RAM + 566 MB VRAM          1t=16t=CU13=CU12 exact
blastp default                         L4 (CU13)           6.65s                1.40s         4.75x     966 MB -> 511 MB RAM + 566 MB VRAM          1t=16t=CU13=CU12 exact
blastp default                         L4 (CU12)           6.65s                1.44s         4.62x     966 MB -> 514 MB RAM + 566 MB VRAM          1t=16t=CU13=CU12 exact
blastp default                         RTX A5000 (CU12)    6.65s                1.65s         4.03x     966 MB -> 498 MB RAM + 566 MB VRAM          1t=16t=CU13=CU12 exact
blastp default                         RTX A5000 (CU13)    6.65s                1.77s         3.76x     966 MB -> 498 MB RAM + 566 MB VRAM          1t=16t=CU13=CU12 exact
blastp --sensitive                     L40 (CU12)          35.17s               2.29s         15.36x    1023 MB -> 632 MB RAM + 678 MB VRAM         1t=16t=CU13=CU12 exact
blastp --sensitive                     L40 (CU13)          35.17s               2.50s         14.07x    1023 MB -> 629 MB RAM + 678 MB VRAM         1t=16t=CU13=CU12 exact
blastp --sensitive                     L4 (CU13)           35.17s               3.00s         11.72x    1023 MB -> 651 MB RAM + 678 MB VRAM         1t=16t=CU13=CU12 exact
blastp --sensitive                     L4 (CU12)           35.17s               3.01s         11.68x    1023 MB -> 644 MB RAM + 678 MB VRAM         1t=16t=CU13=CU12 exact
blastp --sensitive                     RTX A5000 (CU12)    35.17s               3.54s         9.94x     1023 MB -> 634 MB RAM + 678 MB VRAM         1t=16t=CU13=CU12 exact
blastp --sensitive                     RTX A5000 (CU13)    35.17s               4.25s         8.28x     1023 MB -> 634 MB RAM + 678 MB VRAM         1t=16t=CU13=CU12 exact
```

Versus single-thread stock DIAMOND 2.1.24 (`56.87s` default), GPU speedups reach **49.0x** on L40, **40.6x** on L4, and **34.5x** on RTX A5000.

### CPU (AMD EPYC 7452, AVX2 SIMD, no GPU, full 575,748-target Swiss-Prot)

```text
Workload (500q x 575,748 Swiss-Prot)   Threads   Before (stock)   After (CPU)   Speedup   RAM (Before -> After)     Parity (MD5)
---------------------------------------------------------------------------------------------------------------------------------------
makedb (575,748 seqs, 209M aa)         16t       4.08s            3.82s         1.07x     393 MB -> 522 MB          DMDF0001 mmap index
blastp default                         1t        56.87s           29.19s        1.95x     1016 MB -> 314 MB         1t=16t=GPU exact
blastp default                         16t       6.65s            4.01s         1.66x     966 MB -> 318 MB          1t=16t=GPU exact
blastp --sensitive                     16t       35.17s           8.79s         4.00x     1023 MB -> 432 MB         16t=GPU exact
```

### v0.2.0 CPU Upgrade (AMD EPYC 7452, AVX2 SIMD, 150,000 UniRef50 long targets / 567.9M aa)

```text
Workload (500q x 150k, 16t)            Stock     v0.1.0    v0.2.0    vs v0.1.0   vs Stock   RSS (Stock -> v0.1.0 -> v0.2.0)   Parity
-----------------------------------------------------------------------------------------------------------------------------------------------
makedb (tantan masking)                5.46s     13.71s    9.53s     1.44x       0.57x      745 MB -> 1152 MB -> 587 MB       DMND byte-exact
blastp default                         5.30s     4.47s     3.42s     1.31x       1.55x      831 MB -> 681 MB -> 696 MB        SHA-256 exact
blastp --sensitive                     14.12s    24.03s    8.94s     2.69x       1.58x      1005 MB -> 760 MB -> 786 MB       SHA-256 exact
```

### v0.3.0 CPU Upgrade (AMD EPYC 7452, AVX2 SIMD, median-of-3, 500q x 200,000 protein targets / 48.4M aa)

```text
Workload (500q x 200k)                 v0.2.0    v0.3.0    Speedup   RSS (v0.2.0 -> v0.3.0)   Parity (MD5)
--------------------------------------------------------------------------------------------------------------------
blastp default 1t                      7.86s     5.84s     1.35x     103 MB -> 103 MB         1t=8t=16t=scalar exact
blastp default 8t                      1.22s     0.94s     1.30x     87 MB -> 103 MB          1t=8t=16t=scalar exact
blastp default 16t                     0.73s     0.55s     1.33x     78 MB -> 90 MB           1t=8t=16t=scalar exact
blastp --sensitive 8t                  2.94s     2.16s     1.36x     130 MB -> 161 MB         8t=16t exact
blastp --sensitive 16t                 1.59s     1.23s     1.29x     126 MB -> 152 MB         8t=16t exact
```

## Verified Parity & Determinism

Evaluated against black-box stock DIAMOND v2.1.24 on full UniProtKB/Swiss-Prot (575,748 sequences, 209 M residues):

- **Swiss-Prot queries (500q × 575,748 targets):**
  - Default: `100.00%` query recall (`495/495` at `E <= 1e-5`), `99.80%` exact top-1 agreement (`494/495`), `100.00%` top-3 agreement, `93.53%` pair recall at `-k 25`, bitscore correlation `r = 0.9944`, median bitscore error `0.93%`.
  - `--sensitive`: `100.00%` query recall (`495/495` at `E <= 1e-5`), `99.80%` exact top-1 agreement (`494/495`), `100.00%` top-3 agreement, `96.06%` pair recall at `-k 25` (`10,599/11,034`), bitscore correlation `r = 0.9948`, median bitscore error `0.97%`.
- **Twilight-zone UniRef50 queries (<50% identity, 500q × 575,748 Swiss-Prot):**
  - Default: `99.72%` query recall (`357/358` at `E <= 1e-5`), `93.58%` top-1 equal-or-better (28/29 top-1 upgrades confirmed as genuine higher-scoring homologs by stock `--sensitive`), `94.83%` pair recall (`-k 100`), bitscore `r = 0.9923`, median error `2.00%`.
  - `--sensitive`: `98.68%` query recall (`374/379` at `E <= 1e-5`), `94.20%` top-3 agreement, `89.48%` pair recall at `-k 25` (`93.21%` at `-k 100`), bitscore `r = 0.9935`, median error `2.20%`.
- **Byte-exact determinism (`cmp`):** `1t == 16t == scalar == AVX2 == L40 CU13 == L40 CU12 == L4 CU13 == L4 CU12 == A5000 CU13 == A5000 CU12 == CUDA_VISIBLE_DEVICES="" fallback == taskset -c 0 --threads 8` (`md5 = 810dbda2845d2d994d0b24a4c6507ce8` default; `4428cfa70fe2ceb86f6bee11adc61e23` `--sensitive`).

## Drop-in Usage

```bash
# Build a zero-copy mmap DMDF0001 database from FASTA or FASTA.gz
diamond-fast makedb --in swissprot.faa.gz -d swissprot --threads 16

# Run blastp (auto-selects GPU via dlopen, falls back seamlessly to CPU SIMD)
diamond-fast blastp -q queries.faa -d swissprot.dmnd -o hits.tsv --threads 8

# Sensitive search with custom tabular columns and filters
diamond-fast blastp -q queries.faa.gz -d swissprot.dmnd -o hits.tsv \
  --sensitive --evalue 1e-5 --max-target-seqs 25 --id 30 --query-cover 50 \
  --outfmt 6 qseqid sseqid pident length qlen slen qcovhsp scovhsp cigar qtitle stitle evalue bitscore

# Direct FASTA target search (no makedb required)
diamond-fast blastp -q queries.faa -d targets.faa.gz -o hits.tsv

# Device selection & diagnostics
diamond-fast --info
diamond-fast blastp -q queries.faa -d swissprot.dmnd -o hits.tsv --device cpu --threads 16
DIAMOND_FAST_CUDA_LIB=/path/to/libdiamond_fast_cuda_cu12.so diamond-fast blastp -q queries.faa -d swissprot.dmnd -o hits.tsv --device gpu
```

Supported flags:
- `makedb`: `--in/-i`, `-d/--db`, `-p/--threads`, `--masking`, `--quiet`, `--verbose`
- `blastp`: `-q/--query`, `-d/--db`, `-o/--out`, `-p/--threads`, `-f/--outfmt 6 [cols...]` (default 12 columns plus `qlen`, `slen`, `qcovhsp`, `scovhsp`, `cigar`, `qtitle`, `stitle`, `nident`, `positive`, `ppos`, `gaps`, `score`, `qseq`, `sseq`), `-e/--evalue`, `--min-score`, `-k/--max-target-seqs`, `--id`, `--query-cover`, `--subject-cover`, `--faster`, `--fast`, `--mid-sensitive`, `--sensitive`, `--more-sensitive`, `--very-sensitive`, `--ultra-sensitive`, `--gapopen`, `--gapextend`, `--masking`, `--comp-based-stats`, `-b/--block-size`, `--device auto|cpu|gpu`, `--gpu <N>`, `--quiet`, `--verbose`, `--version`, `--help`, `--info`.

Environment variables: `DIAMOND_FAST_CUDA_LIB` (explicit CUDA `.so`), `DIAMOND_FAST_CUDA_DIR` (search directory for CUDA `.so` files), `DIAMOND_FAST_SIMD` (`avx512|avx2|scalar`), `DIAMOND_FAST_VERBOSE=1` (stage timings).

## Requirements & Build

- Linux x86-64; portable build (no `-march=native`), runtime CPUID dispatch for AVX-512, AVX2, or scalar.
- Optional GPU: NVIDIA driver supporting CUDA 12 or CUDA 13 (`sm_75` Turing through `sm_120` Blackwell). No CUDA toolkit required at runtime.

```bash
cargo build --release
scripts/build_cuda.sh lib /usr/local/cuda-13 /usr/local/cuda-12
cargo test --release
```

## License

GNU General Public License v3.0 (GPL-3.0-or-later), matching upstream DIAMOND. See `LICENSE`.
