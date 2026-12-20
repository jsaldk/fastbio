# lolalign-fast

> **Original Tool:** LoL-align (`foldseek --alignment-type 3`), part of [Foldseek](https://github.com/steineggerlab/foldseek)
> **Original Authors:** Reifenrath L, van Kempen M, Kim G, Kim SH, Radnezhad M, Mirdita M, Steinegger M, Söding J
> **Paper:** Reifenrath L. *et al.*, "LoL-align: sensitive and fast probabilistic protein structure alignment", *Nature Methods* (2026), <https://doi.org/10.1038/s41592-026-03249-w> (preprint: <https://doi.org/10.1101/2025.11.24.690091>)
> **Upstream License:** GPL-3.0 (this reimplementation is GPL-3.0 as well; see `LICENSE`)
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

`lolalign-fast` is a clean-room reimplementation of the LoL-align probabilistic local structure
aligner as one self-contained program: a Rust command line, a C engine with run-time CPU dispatch
(AVX-512 → AVX2 → scalar) and optional CUDA back ends (CUDA 13 and CUDA 12) loaded with `dlopen`.

It reproduces the reference results **exactly**. On every benchmark below, each output row
(normalised LoLscore, homology probability, alignment coordinates, identity, length) is byte-identical
to `foldseek easy-search --alignment-type 3`, and so is the hit ranking of every query (only the order
in which query blocks are written may differ). The CPU and GPU engines agree bit for bit. As in
Foldseek, a structure searched against itself is really aligned, so a short chain can have a self-hit
probability below 1, and with `--lolalign-multidomain 0` a partial self alignment.

## Speed

All runs are all-versus-all exhaustive searches (`--exhaustive-search 1 -e inf`), so every pair is
aligned. "Before" is the reference Foldseek build; Foldseek has no GPU path for LoL-align. Parity
counts output rows that are identical to the reference, out of all rows.

### GPU

| Cohort (pairs) | Device | Before → After | Speed-up | Throughput (pairs/s) | Host RAM Before → After | GPU memory Before → After | Parity |
|---|---|---|---|---|---|---|---|
| AFDB 500 (250,000) | NVIDIA RTX A5000 | 449.44 s → 166.46 s | **2.70x** | 556 → 1,502 | 612 MiB → 905 MiB | 0 → 14,348 MiB | 250,000/250,000 |
| AFDB 200 (40,000) | NVIDIA RTX A5000 | 74.02 s → 33.79 s | **2.19x** | 540 → 1,184 | 616 MiB → 878 MiB | 0 → 14,315 MiB | 40,000/40,000 |
| AFDB 200 (40,000) | NVIDIA L4 | 74.02 s → 42.56 s | **1.74x** | 540 → 940 | 616 MiB → 941 MiB | 0 → 13,458 MiB | 40,000/40,000 |
| Foldseek example (900) | NVIDIA L4 | 0.78 s → 0.58 s | 1.34x | 1,154 → 1,552 | 72 MiB → 217 MiB | 0 → 1,287 MiB | 900/900 |

"Before" for the GPU rows is the reference on 16 threads of an AMD EPYC 7702, the same runs as in the
CPU table. GPU memory is what the program allocates on the device. The workspace adapts to the free
memory (at most 60 % of it, capped with `LOLALIGN_GPU_MEM_MB`). The CUDA 12 library gives the same
output at the same speed (within 5 %).

### CPU (AMD EPYC 7702)

| Cohort (pairs) | Threads | Before → After | Speed-up | Throughput (pairs/s) | RAM Before → After | Parity |
|---|---|---|---|---|---|---|
| AFDB 500 (250,000) | 16 | 449.44 s → 363.12 s | **1.24x** | 556 → 689 | 612 MiB → 704 MiB | 250,000/250,000 |
| AFDB 200 (40,000) | 16 | 74.02 s → 54.32 s | **1.36x** | 540 → 736 | 616 MiB → 700 MiB | 40,000/40,000 |
| AFDB 200, `--lolalign-multidomain 0` (40,000) | 16 | 48.44 s → 34.40 s | 1.41x | 826 → 1,163 | 618 MiB → 706 MiB | 40,000/40,000 |
| Foldseek example (900) | 16 | 0.78 s → 0.30 s | 2.60x | 1,154 → 3,000 | 72 MiB → 34 MiB | 900/900 |
| 3 queries × AFDB 200 (600) | 1 | 18.84 s → 16.15 s | 1.17x | 31.8 → 37.2 | 32 MiB → 48 MiB | 600/600 |

AFDB cohorts are AlphaFold DB models (200 and 500 structures of 37–1,162 residues, median about 250). RAM is the peak
resident set size.

**Where the time goes.** LoL-align spends about three quarters of its time in hundreds of small
forward–backward passes per pair. To give the same numbers as the reference, the program must
perform the same floating-point operations in the same order. That rules out the usual shortcuts
(reduced precision, reordered sums, fast approximate `exp`/`log`), so the speed-ups are modest: a
better parallel layout on the CPU, and one GPU warp per structure pair on the GPU. Exact parity was
the priority over raw speed.

## Drop-In Usage

```bash
# Foldseek-compatible: same arguments, same 12-column output
lolalign-fast easy-search query.pdb targets/ result.m8 tmp --alignment-type 3 --exhaustive-search 1 -e inf

# short form
lolalign-fast query.pdb targets/ -o result.m8 --threads 16 --device auto   # auto | cuda | cpu

# keep existing Foldseek pipelines: the wrapper sends --alignment-type 3 searches to lolalign-fast
# and everything else to the Foldseek binary in $FOLDSEEK_BIN (default: foldseek on PATH)
wrappers/foldseek-lolalign easy-search query.pdb targets/ result.m8 tmp --alignment-type 3
```

* Inputs: PDB or mmCIF files (optionally gzip-compressed), directories (searched recursively) or a
  `.tsv` list of files. Multi-chain entries are split into chains named `<name>_<chain>`.
* Output columns follow Foldseek: `evalue` holds the LoLscore normalised by the query's self score and `bits`
  the homology probability (0–1). `--format-output` accepts `query,target,fident,pident,nident,alnlen,
  mismatch,gapopen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits,prob,cigar,qcov,tcov,qseq,tseq,qaln,taln,
  qheader,theader`.
* `--lolalign-multidomain 0|1` selects single- or multi-domain scoring (default 1, as in Foldseek).
  Prefilter options (`-s`, `--max-seqs`, `-e`, ...) are accepted and ignored: every pair is aligned
  and reported. Foldseek without `--exhaustive-search 1 -e inf` aligns only prefilter hits, so its
  output is a subset of these rows.
* `--device auto` uses a GPU when one is usable and falls back to the CPU otherwise, e.g. with
  `CUDA_VISIBLE_DEVICES=""`. `LOLALIGN_ISA=avx512|avx2|scalar` forces a CPU code path.
* `lolalign-fast --gpu-selftest` checks the GPU `exp`/`log` routines against the CPU reference.

## Layout of a release

```
bin/lolalign-fast                 the program; links only libc, libm and libgcc_s
lib/liblolalign_cuda.so           CUDA 13 back end: sm_75, 80, 86, 89, 90, 120 + compute_120 PTX
lib/liblolalign_cuda_cu12.so      CUDA 12 back end: sm_75, 80, 86, 89, 90 + compute_90 PTX
include/lol_core.h                C interface of the alignment engine
wrappers/foldseek-lolalign        Foldseek-compatible front end
```

The CUDA libraries link the CUDA runtime statically and need only an NVIDIA driver. The CUDA 13
library is tried first, then the CUDA 12 one (for older drivers); `LOLALIGN_CUDA_LIB` selects a file.

## Building

```bash
cargo build --release          # CPU program (gcc or clang for the C engine)
cargo test --release           # parity tests against reference output in tests/data and tests/short_chains
scripts/build_cuda.sh lib/     # both CUDA libraries (needs CUDA 13 and CUDA 12 toolkits)
scripts/compare_m8.py reference.m8 candidate.m8   # row, score and ranking comparison
```

The build never uses `-march=native`; instruction sets are selected at run time.
