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

### CPU v0.1.0 → v0.2.0 (AMD EPYC 7452, AVX2)

Measured on the Foldseek example cohort (30 chains, 900 all-versus-all pairs, `--device cpu`,
median of 3 runs, peak RSS from `/usr/bin/time`):

| Threads | v0.1.0 → v0.2.0 | Speed-up | Peak RSS v0.1.0 → v0.2.0 | Parity |
|---:|---|---|---|---:|
| 1 | 4.55 s → 4.09 s | **1.11×** | 4,096 KiB → 4,096 KiB | 900/900 exact |
| 8 | 0.63 s → 0.58 s | **1.09×** | 18,432 KiB → 19,456 KiB | 900/900 exact |
| 16 | 0.36 s → 0.33 s | **1.09×** | 34,816 KiB → 35,840 KiB | 900/900 exact |

Key v0.2.0 changes (all bit-exact against v0.1.0 and the Foldseek reference across `scalar`, `avx2`,
and `avx512`):
* Fused `fabsf(dq - dtr[j])` into `lol_score_row_fused` (eliminates the `lolDist` store/reload round
  trip in `lol_matrix`) with hoisted MLP weight vectors and a 16-lane AVX-512 path.
* Added a 16-lane AVX-512 (`v16`) path for `fb_init_scores`, `fb_row` (`vlog16` on full 16-column
  blocks), `sum_exp`, and posterior `vexp16` while preserving exact AVX2 reduction order; replaced
  division by exact power-of-2 temperatures (`T = 2.0`, `4.0`) with multiplication by `1.0 / T`.
* Precomputed `seq_dist` (`sd_lut`, sized `2 * cap + 32`) and `pair_score` (`PS_LUT`) lookup tables
  plus lazy demand-paged `calloc` for large workspace matrices.
* Made the runtime CPU-dispatch vtable cache atomic (`_Atomic` acquire/release).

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

## Optional CPU 3Di bounds

To try the AVX2/FMA preprocessing path, build with
`LOLALIGN_EXTRA_CFLAGS=-DLOL_3DI_BOUNDS cargo build --release`.
The default, non-FMA kernels and chains below 128 residues keep the original
search. The option computes boxes around groups of eight virtual centers.
A valid adjacent residue provides an upper bound on the nearest distance.
Four boxes are tested together against that bound, with a roundoff margin.
Surviving candidates are visited in their original order with the original
distance and tie rule. The search remains quadratic in the worst case.
The additional scratch space is 192 bytes per 32 interior residues, rounded
up. If allocation fails the original search runs.

On Linux with AVX2, FMA, Python 3 and GCC, run the focused CPU check from
`tools/lolalign-fast`. Optional PDB arguments extend the four built-in fixtures.

```sh
python3 scripts/check_3di_bounds.py ../tmalign-fast/tests/data/*.pdb
# Include locally available BioPython fixtures for the two longer chains
python3 scripts/check_3di_bounds.py ../tmalign-fast/tests/data/*.pdb \
  "$PDB_DIR/2XHE.pdb" "$PDB_DIR/7DDO.pdb"
```

[Biopython PDB fixtures](https://github.com/biopython/biopython/tree/9692b81eb38688ac3f2ec6bbe02f39e090d95132/Tests/PDB)
use the first ATOM chain in the first model. The driver accepts blank/A
alternate locations and residues with CA. It compares all state and virtual
center bytes with the original native encoder. A local run matched 171/171
synthetic inputs and 10/10 structure fixtures, including two short chains
using the fallback. The stress cases include missing atoms, duplicate
centers, tile tails and degenerate coordinates.

One CPU thread, AMD EPYC 9V74, GCC 14.2.0, median of nine alternating
repeats after a warm-up. Microseconds include the input CB copy, ctypes call
and full C encoder. Parsing, alignment, ranking and output are excluded.

| Chain | Residues | Original → bounded (µs) | Speedup |
|---|---:|---:|---:|
| AF-A1W893, AF-A1WVA4 | 60–62 | fallback | 0.98–0.99× |
| Four built-in domains | 147–154 | 72.58–79.91 → 30.54–32.42 | 2.33–2.47× |
| AF-A1WXD7 | 149 | 75.324 → 33.563 | 2.24× |
| AF-A1WVS9 | 217 | 150.898 → 51.333 | 2.94× |
| 2XHE A | 566 | 983.305 → 143.714 | 6.84× |
| 7DDO A | 597 | 1,139.491 → 159.441 | 7.15× |

This result covers preprocessing only. A complete CPU CLI and GPU search
replay with row parity and wall times is still pending. Large all-pairs
searches may spend very little of their time on this once-per-chain work.
