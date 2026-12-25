# cdhit-fast

> **Original tool:** [CD-HIT 4.8.1](https://github.com/weizhongli/cdhit) (`cd-hit`, `cd-hit-est`, `cd-hit-2d`, `cd-hit-est-2d`)
> **Original authors:** Weizhong Li, Adam Godzik; Limin Fu, Beifang Niu, Zhengwei Zhu, Sitao Wu, Weizhong Li
> **Papers:** Li & Godzik, *Bioinformatics* 22:1658 (2006), [doi:10.1093/bioinformatics/btl158](https://doi.org/10.1093/bioinformatics/btl158) ·
> Fu et al., *Bioinformatics* 28:3150 (2012), [doi:10.1093/bioinformatics/bts565](https://doi.org/10.1093/bioinformatics/bts565)
> **Upstream license:** GPL-2.0 (this port is GPL-2.0 too, see `LICENSE`)
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

`cdhit-fast` is a from-scratch Rust + C SIMD + CUDA re-implementation of CD-HIT's greedy
incremental clustering. It writes **byte-identical** representative FASTA and `.clstr` files
to CD-HIT 4.8.1 for the same arguments, so you can drop it into an existing pipeline.

What makes it fast, in plain words:

- **Same algorithm, same answer.** Sequences are still processed longest-first. Each one either
  joins the first (or with `-g 1` the best) earlier representative it matches, or becomes a new
  representative. The k-mer filter, banded alignment, identity and coverage rules follow
  CD-HIT exactly, down to its integer rounding.
- **Speculative parallel windows (CPU).** Many queries are checked at once against the current
  representatives. A query whose outcome could depend on a representative created inside the same
  window is re-checked, so the result is the same as the serial order, with any thread count.
- **SIMD where the time goes.** The banded Smith–Waterman alignment and the dense short-word
  filter (`-n 2/3`) have AVX-512 and AVX2 kernels plus a scalar fallback, chosen at run time
  from CPUID (no `-march=native`; one binary runs on any x86-64 machine). The word index is a
  flat arena table instead of per-word vectors.
- **GPU path.** With an NVIDIA GPU the word index lives in device memory. Word counting, the
  diagonal pre-filter and the banded alignment run as CUDA kernels over whole batches of
  queries. Only per-pair results go back to the CPU, which applies them in CD-HIT's greedy
  order.
- **Seamless fallback.** The CUDA backend is a separate `dlopen`ed library (CUDA 13 build,
  plus a CUDA 12 build for older drivers). Without a GPU, or with `CUDA_VISIBLE_DEVICES=""`,
  the same binary runs the CPU path.

## Speed

Every speedup below is **thread-matched**: both programs get the same `-T`, the same input
and the same flags. The single-thread upstream time is shown as an extra column for reference.
All inputs are 20k–100k public proteins or genes (see *Benchmark data*).

**Summary (12 cases with exact parity):**

| mode | hardware | speedup vs upstream, same `-T` (geomean · range) | vs upstream `-T 1` (geomean · max) | parity |
|---|---|---|---|---|
| GPU `--device cuda -T 12` | NVIDIA L40 vs AMD EPYC 7452 | **7.6x** · 1.8x – 15.9x | 15.2x · 100.8x | 12/12 byte-identical |
| CPU `-T 32` | AMD EPYC 7702 (AVX2), both tools | **4.2x** · 1.1x – 19.1x | 12.4x · 31.3x | 12/12 byte-identical |

Where the gain comes from: at high identity (`-c 0.9/0.95`) the k-mer filter and bookkeeping
dominate, and cdhit-fast is 5–19x faster on CPU alone. At low identity (`-c 0.5–0.7`) almost all
time is banded alignment. Upstream's threads scale well there, so the CPU path is only
1.1–2.1x faster at the same thread count. The GPU path moves that alignment to the device and is
9–16x faster than upstream at the same thread count.

### GPU: cdhit-fast `--device cuda -T 12` (NVIDIA L40) vs upstream CD-HIT 4.8.1 `-T 12` (AMD EPYC 7452)

| case | upstream -T 12 | cdhit-fast GPU | speedup (matched -T 12) | upstream -T 1 | speedup vs -T 1 | seqs/s After | RAM Before -> After | VRAM peak | parity |
|---|---|---|---|---|---|---|---|---|---|
| sp100k_c90 | 15.39s | 3.23s | 4.8x | 13.40s | 4.1x | 30,960/s | 493 MB -> 629 MB | 4.5 GiB | exact |
| sp100k_c90_g1 | 16.61s | 2.72s | 6.1x | 13.73s | 5.0x | 36,765/s | 493 MB -> 628 MB | 4.5 GiB | exact |
| sp100k_c70 | 22.90s | 2.37s | 9.7x | 78.68s | 33.2x | 42,194/s | 291 MB -> 625 MB | 5.8 GiB | exact |
| sp100k_c50 | 1444s | 90.80s | 15.9x | 9154s | 100.8x | 1,101/s | 251 MB -> 5.58 GB | 23.8 GiB | exact |
| ur50_100k_c90 | 35.90s | 5.10s | 7.0x | 96.45s | 18.9x | 19,608/s | 693 MB -> 1.17 GB | 7.6 GiB | exact |
| ur50_100k_c70 | 122s | 9.93s | 12.3x | 807s | 81.3x | 10,070/s | 535 MB -> 1.14 GB | 9.7 GiB | exact |
| ur50_100k_c50 | >1800s | >600s | n/r | >13817s | n/r | n/r | n/r -> n/r | 32.6 GiB | n/r |
| sp20k_c50_n2_g1 | 103s | 11.14s | 9.2x | 909s | 81.6x | 1,795/s | 155 MB -> 1.07 GB | 5.9 GiB | exact |
| sp20k_c90_local | 6.18s | 0.77s | 8.0x | 1.94s | 2.5x | 25,974/s | 350 MB -> 393 MB | 3.4 GiB | exact |
| sp20k_c95_s_sc | 5.07s | 0.74s | 6.9x | 1.80s | 2.4x | 27,027/s | 353 MB -> 394 MB | 2.0 GiB | exact |
| pg3_50k_c95 | 32.05s | 3.27s | 9.8x | 44.53s | 13.6x | 15,291/s | 398 MB -> 1.25 GB | 6.0 GiB | exact |
| pg3_50k_c90_g1 | 76.88s | 6.96s | 11.0x | 331s | 47.6x | 7,184/s | 340 MB -> 1.21 GB | 6.9 GiB | exact |
| sp2d_20k_100k | 3.65s | 2.05s | 1.8x | 9.58s | 4.7x | 58,537/s | 380 MB -> 362 MB | n/r | exact |
| sp20k_c90_M50 (-M 50) | exit 1 | exit 1 | - | exit 1 | - | - | - | - | same error |

### CPU: cdhit-fast CPU-only `-T 32` vs upstream CD-HIT 4.8.1 `-T 32` (same AMD EPYC 7702, AVX2)

| case | upstream -T 32 | cdhit-fast CPU | speedup (matched -T 32) | upstream -T 1 | speedup vs -T 1 | seqs/s After | RAM Before -> After | parity |
|---|---|---|---|---|---|---|---|---|
| sp100k_c90 | 26.34s | 1.82s | 14.5x | 13.40s | 7.4x | 54,945/s | 700 MB -> 811 MB | exact |
| sp100k_c90_g1 | 23.59s | 1.44s | 16.4x | 13.73s | 9.5x | 69,444/s | 702 MB -> 827 MB | exact |
| sp100k_c70 | 10.72s | 5.02s | 2.1x | 78.68s | 15.7x | 19,920/s | 500 MB -> 621 MB | exact |
| sp100k_c50 | 421s | 391s | 1.1x | 9154s | 23.4x | 256/s | 482 MB -> 511 MB | exact |
| ur50_100k_c90 (-M 0) | 38.24s | 7.59s | 5.0x | 96.45s | 12.7x | 13,175/s | 878 MB -> 2.31 GB | exact |
| ur50_100k_c70 | 57.71s | 34.21s | 1.7x | 807s | 23.6x | 2,923/s | 594 MB -> 1.56 GB | exact |
| ur50_100k_c50 | >2400s | >1800s | n/r | >13817s | n/r | n/r | n/r -> n/r | n/r |
| sp20k_c50_n2_g1 | 34.87s | 29.02s | 1.2x | 909s | 31.3x | 689/s | 372 MB -> 455 MB | exact |
| sp20k_c90_local | 5.36s | 0.28s | 19.1x | 1.94s | 6.9x | 71,429/s | 572 MB -> 299 MB | exact |
| sp20k_c95_s_sc | 5.08s | 0.34s | 14.9x | 1.80s | 5.3x | 58,824/s | 564 MB -> 299 MB | exact |
| pg3_50k_c95 | 18.55s | 3.46s | 5.4x | 44.53s | 12.9x | 14,451/s | 582 MB -> 890 MB | exact |
| pg3_50k_c90_g1 | 24.11s | 17.41s | 1.4x | 331s | 19.0x | 2,872/s | 540 MB -> 808 MB | exact |
| sp2d_20k_100k | 3.90s | 1.55s | 2.5x | 9.58s | 6.2x | 77,419/s | 586 MB -> 355 MB | exact |
| sp20k_c90_M50 (-M 50) | exit 1 | exit 1 | - | exit 1 | - | - | - | same error |

`>Ns` = killed by the time limit after N seconds. On `ur50_100k_c50` neither program finished
(upstream `-T 1` was stopped after 3.8 h), so there is no speedup to report. `exact` = the
representative FASTA **and** the `.clstr` file are byte-identical (md5) to upstream CD-HIT 4.8.1
`-T 1`. `same error` = both exit 1 with the identical "not enough memory, please set -M option
greater than 138" message. For `ur50_100k_c90 (-M 0)` both programs ran with `-M 0`, because upstream
`-T 32` aborts at its default `-M 800` on that input. RAM is peak RSS. VRAM is the peak per-process
use reported by `nvidia-smi`.

**A note on upstream threads.** Upstream CD-HIT with `-T > 1` always picks the same
representatives, but it can put a few members in a different cluster than its own `-T 1` run
(for example 129 of 179,459 `.clstr` lines on `sp100k_c90`, or 16,728 of 142,562 on `sp100k_c50`).
cdhit-fast gives the same output for every thread count and every device: the serial `-T 1`
answer. That is why parity is checked against upstream `-T 1`.


## Drop-in usage

The `wrappers/` scripts make `cdhit-fast` answer to the upstream command names. Put
`wrappers/` (or symlinks named after the upstream tools) first on your `PATH`, and existing
command lines keep working unchanged:

```bash
# protein, 90% identity (identical flags to upstream cd-hit)
cd-hit -i proteins.fa -o nr90 -c 0.9 -n 5 -M 16000 -T 16 -d 0

# protein, 50% identity with best-hit assignment
cd-hit -i proteins.fa -o nr50 -c 0.5 -n 3 -g 1 -T 16

# DNA / genes
cd-hit-est -i genes.fa -o genes95 -c 0.95 -n 10 -T 16

# compare two databases
cd-hit-2d -i db1.fa -i2 db2.fa -o db2_novel -c 0.9 -n 5 -T 16
cd-hit-est-2d -i a.fna -i2 b.fna -o b_novel -c 0.95 -n 10

# or call the single binary directly (subcommand, or by argv[0] via symlink)
cdhit-fast cd-hit -i proteins.fa -o nr90 -c 0.9
```

Supported upstream flags: `-i -o -c -G -b -M -T -n -l -t -d -s -S -B -aL -AL -aS -AS -A -uL
-uS -U -g -p -sc -sf -bak -ap -mask -match -mismatch -gap -gap-ext -r` and, for the 2-D tools,
`-i2 -s2 -S2`. Input may be gzip-compressed. Extra options:

| option | meaning |
|---|---|
| `--device auto\|cuda\|cpu` | `auto` (default) uses the GPU for inputs large enough to benefit; `cuda` forces it; `cpu` never touches CUDA |
| `--info` | print the detected CPU SIMD level and GPU, then exit |
| `CUDA_VISIBLE_DEVICES=""` | hide all GPUs: pure CPU run |

Not supported: paired-end/trim/distance flags (`-P`, `-j`, `-j2`, `-op`, `-cx`, `-cy`, `-D`, `-F`).

### Known differences from upstream

- **Output files are identical; console output is not.** The progress dots and the
  "Approximated minimal memory consumption" summary are not reproduced.
- **`-M` with many threads.** Upstream reserves a word-count buffer per thread, so `-T 12 -M 100`
  can abort with "not enough memory" where `-T 1 -M 100` works. cdhit-fast needs no per-thread
  copies and accepts smaller `-M` at high `-T`; when both programs run, the clusters are the same.
  When the limit is too small for cdhit-fast as well, it stops with the same
  `not enough memory, please set -M option greater than N` error (N can differ).

## Requirements and build

- Run time: Linux x86-64, glibc. The binary links only `libc`, `libm` and `libgcc_s`.
  For the GPU path, an NVIDIA driver supporting CUDA 13 (or CUDA 12 with the `_cu12`
  library); compute capability 7.5 or newer.
- Build: Rust (stable) and a C compiler for the CLI; `nvcc` from CUDA 13 and CUDA 12 for the
  two GPU libraries.

```bash
cargo build --release                       # target/release/cdhit-fast
cargo test --release                        # byte-for-byte parity tests vs CD-HIT 4.8.1 outputs
cuda/build.sh out/lib /usr/local/cuda-13 /usr/local/cuda-12   # libcdhit_fast_cuda{,_cu12}.so
```

Install layout: `bin/cdhit-fast`, `lib/libcdhit_fast_cuda.so`, `lib/libcdhit_fast_cuda_cu12.so`,
`wrappers/cd-hit*`. The binary looks for the GPU libraries in `../lib` next to itself (or in
`$CDHIT_FAST_LIB_DIR`).

## Benchmark data

All inputs are public: random samples of UniProtKB/Swiss-Prot (20k and 100k proteins),
UniRef50 (100k proteins) and proGenomes3 genes (50k), drawn with `bench/make_dataset.py`.
Cases and flags are listed in `bench/cases.tsv`.

## Changes in v0.3.0

- Added order-isomorphic rescaled `int32_t` anti-diagonal banded DP kernels (`fill_avx512_32` 16-lane AVX-512, `fill_avx2_32` 8-lane AVX2, `fill_scalar_32`) with exact overflow and 32-bit edge-wrap safety guards that fall back seamlessly to the existing `int64_t` path (`cdf_band_align`).
- Replaced runtime 64-bit integer division in `WordTable::arena_of` with a precomputed fixed-point reciprocal multiply-shift (`recip`) and monotonic boundary initialization, and added a `has_frozen` flag so unfrozen lookups skip CSR checks completely.
- Extended `diag_test_u32` with `aap_span` + peeled-hit loops and `(c0 | c1 | c2 | c3) < 4` bit-checks for nucleotides, unchecked sliding-window access, and an exact `total_hits < min_aas` early exit before the window scan and trim.
- Hoisted `seen.reserve(n)` with raw-pointer append, unchecked accumulator drain, and `+4`-ahead software prefetching on `acc[r]` inside `Worker::count`.
- Maintained zero compiler/clippy warnings, pure-CPU default (`0` CUDA library loads), and byte-identical cluster parity across all thread counts.

## Changes in v0.2.0

- Added `--version` / `-V` flag printing `cdhit-fast 0.2.0`.
- Added compact `u32` packed `(diag, diag2)` diagonal-test fast path (`diag_test_u32`) with single-lookup `aap_span` table and `j == 1` fast path when window sums fit in 16 bits.
- Specialized `Worker::count` for `qc == 1`, batched segment `limit` checks outside the inner loop, and added early exit when no candidates can reach `min`.
- Reused radix-sort scratch buffer in `Encoder`, replaced `Mutex` buckets in `WordTable::add_many` with lock-free slice writes, and resolved all compiler/clippy warnings (`0 warnings, 0 errors`).
- Preserved byte-exact cluster parity, pure CPU default (`0` CUDA library loads), and runtime-dispatched SIMD kernels.
