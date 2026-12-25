# tmalign-fast

> **Original tool:** TM-align — sequence-independent protein structure alignment by TM-score superposition
> **Original authors:** Yang Zhang and Jeffrey Skolnick
> **Paper:** Y. Zhang, J. Skolnick. *TM-align: a protein structure alignment algorithm based on the TM-score.* Nucleic Acids Research 33, 2302–2309 (2005). <https://doi.org/10.1093/nar/gki524>
> **Upstream license:** TM-align permissive notice ("Permission to use, copy, modify, and distribute the Software for any purpose, with or without fee, is hereby granted…"), reproduced in [`LICENSE`](LICENSE).
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

`tmalign-fast` is a drop-in replacement for the `TMalign` executable. It takes the
same command line and prints the same report, **byte for byte**, as the reference
TM-align (version 20190822), and it adds batch modes that align thousands of
pairs in one process on all CPU cores or on an NVIDIA GPU.

## What it is

* A single native binary (Rust driver + C engine). No Python and no runtime
  dependencies: `ldd` lists only `libc`, `libm` and `libgcc_s`.
* The C engine reproduces the reference program's floating-point behaviour
  step by step, so TM-scores, RMSDs, alignments, rotation matrices and the
  formatted text match exactly (difference `0`, not just `< 1e-5`).
* The CPU path picks AVX-512, AVX2 or scalar kernels at run time from CPUID
  (no `-march=native`, so the same binary runs on any x86-64 machine).
* The GPU path is loaded with `dlopen` only when a GPU is present. Two builds
  ship side by side: CUDA 13 (native code for `sm_75 sm_80 sm_86 sm_89 sm_90 sm_120`
  + `compute_90` PTX) and CUDA 12 (`sm_75`…`sm_90` + `compute_90` PTX), so
  Turing through Blackwell run native code and newer GPUs JIT the PTX. One warp aligns one pair, and the whole
  TM-align search runs on the device: all five initial alignments (gapless
  threading, secondary-structure DP, local superposition, gapless + SS,
  fragment search), Kabsch superposition and the iterative TM-score DP
  refinement. Large pairs get a block of 8 warps so they do not set the wall time.
* Without a usable GPU (or with `CUDA_VISIBLE_DEVICES=""`) it falls back to the
  CPU path automatically and prints the same output.

## Speed

Benchmark set: AlphaFold DB models (36–1162 residues; the all-vs-all set spans 63–1052).
**1-vs-1000** = one query against 1,000 structures; **all-vs-all** = every pair of
100 structures (4,950 pairs). "Before" is the upstream `TMalign` executable run
once per pair, as it is normally used. Every "after" output was compared with
`cmp` against the upstream output: **byte-identical in all runs**.

### GPU

Measured on one NVIDIA RTX A5000 (24 GB) with the CUDA 13 library (median of 3 runs;
the CUDA 12 library gave the same output and timings within 2 %). Upstream has no GPU
mode, so "before" is the same single-core upstream baseline as in the CPU table.

| Workload | Mode | Speedup | Time before → after | Throughput before → after | Memory before → after | Parity |
|---|---|---|---|---|---|---|
| 1-vs-1000 | GPU (RTX A5000) | **24×** | 210.7 s → 8.74 s | 4.7 → 114 pairs/s | RAM 22 MB → 156 MB; VRAM 0 → 457 MiB | byte-identical |
| all-vs-all (4,950 pairs) | GPU (RTX A5000) | **31×** | 1415.7 s → 45.29 s | 3.5 → 109 pairs/s | RAM 26 MB → 155 MB; VRAM 0 → 399 MiB | byte-identical |

VRAM is the device memory the library allocates (all of it up front, so this is the
peak), not counting the CUDA context. Run on the GPU machine's own CPU (Intel Xeon
E5-2680 v4), upstream took 245.2 s for 1-vs-1000, which makes the same-host GPU
speedup 28×.

How to read this: to reproduce the reference bit for bit, parts of the TM-align
search run in double precision. Workstation and gaming GPUs such as the RTX A5000
run double precision at 1/32 of single-precision speed, so on these cards a
many-core CPU is faster (see the 128-thread CPU rows below). GPUs with full-rate
double precision (A100, H100, H200 class) are the intended target for the GPU path.
`--device auto` only picks the GPU for batches of 64 pairs or more; use
`--device cpu` on machines with a strong CPU and a workstation GPU.

### CPU (AMD EPYC 7702, 2 × 64 cores)

| Workload | Mode | Speedup | Time before → after | Throughput before → after | Peak RAM before → after | Parity |
|---|---|---|---|---|---|---|
| 1-vs-1000 | 128 threads | **134×** | 210.7 s → 1.57 s | 4.7 → 638 pairs/s | 22 MB → 334 MB | byte-identical |
| all-vs-all (4,950 pairs) | 128 threads | **137×** | 1415.7 s → 10.37 s | 3.5 → 477 pairs/s | 26 MB → 917 MB | byte-identical |
| 1-vs-1000 | 16 threads | 35× | 210.7 s → 5.97 s | 4.7 → 167 pairs/s | 22 MB → 76 MB | byte-identical |
| all-vs-all | 16 threads | 38× | 1415.7 s → 37.59 s | 3.5 → 132 pairs/s | 26 MB → 154 MB | byte-identical |
| 1-vs-1000 | 1 thread | 2.3× | 210.7 s → 90.57 s | 4.7 → 11.0 pairs/s | 22 MB → 27 MB | byte-identical |
| all-vs-all | 1 thread | 2.4× | 1415.7 s → 580.47 s | 3.5 → 8.5 pairs/s | 26 MB → 51 MB | byte-identical |

How to read this: the "before" column is upstream run serially, one process per
pair, which is how `TMalign` is used in practice. Per core, `tmalign-fast` is
about 2.3–2.4× faster (no process start-up and file parsing per pair, cached
structure data, SIMD kernels); the rest of the speedup comes from using every
core in one process. For a matched-core comparison, upstream launched 128 at a
time with `xargs -P 128` took 3.37 s (1-vs-1000) and 22.78 s (all-vs-all), so
`tmalign-fast` is 2.1–2.2× faster than that as well.

### v0.2.0 vs v0.1.0 (CPU, AVX2, 32-core EPYC)

Measured on AlphaFold DB models spanning 60–217 residues (`all-vs-all 32` = 496 pairs,
`1-vs-200` = 217-residue query vs 200 targets). All outputs matched `v0.1.0` byte for byte.

| Workload | Threads | Speedup | Time v0.1.0 → v0.2.0 | Peak RSS v0.1.0 → v0.2.0 | Parity |
|---|---|---|---|---|---|
| pairwise (149 × 217) | 1 | **2.0×** | 0.02 s → 0.01 s | 3.0 MB → 2.0 MB | byte-identical |
| all-vs-all 32 (496 pairs) | 1 | **1.27×** | 3.73 s → 2.94 s | 6.0 MB → 5.0 MB | byte-identical |
| all-vs-all 32 (496 pairs) | 8 | **1.31×** | 0.51 s → 0.39 s | 15.0 MB → 3.0 MB | byte-identical |
| all-vs-all 32 (496 pairs) | 16 | **1.38×** | 0.29 s → 0.21 s | 30.0 MB → 3.0 MB | byte-identical |
| 1-vs-200 | 1 | **1.32×** | 2.48 s → 1.88 s | 5.0 MB → 3.0 MB | byte-identical |
| 1-vs-200 | 8 | **1.36×** | 0.34 s → 0.25 s | 15.0 MB → 2.0 MB | byte-identical |
| 1-vs-200 | 16 | **1.43×** | 0.20 s → 0.14 s | 24.0 MB → 2.0 MB | byte-identical |
| outfmt 2 all-vs-all 32 | 16 | **1.38×** | 0.29 s → 0.21 s | 31.0 MB → 2.0 MB | byte-identical |

Key v0.2.0 changes: fused SIMD rotation + squared distance + reciprocal scoring (8-wide AVX2 / 16-wide AVX-512 with strict IEEE rounding, no FMA), direct SoA/indexed `u3b` sums without `r1`/`r2` packing, specialized implicit wavefront DP steady-state loop with overlapped divisions, right-sized SIMD `dp_bits` and trajectory memo buffers, zero-allocation PDB/mmCIF slice parsing, and lock-free batch worker collection.

## Drop-in usage

```sh
# exactly like TMalign
tmalign-fast A.pdb B.pdb
tmalign-fast A.pdb B.pdb -a T -L 100 -d 3.5 -m matrix.txt -o superposed
tmalign-fast A.pdb B.pdb -I alignment.fasta      # or -i (seeded alignment)

# or keep calling it TMalign: wrappers/TMalign execs bin/tmalign-fast
ln -s /path/to/tmalign-fast/wrappers/TMalign ~/bin/TMalign

# batch modes (one process, all cores or the GPU)
tmalign-fast -dir pdbs/ list.txt                  # all pairs of the structures in list.txt
tmalign-fast query.pdb -dir2 pdbs/ list.txt       # one query against a list
tmalign-fast -dir1 pdbs/ list1.txt target.pdb     # a list against one target
tmalign-fast -dir1 d1/ list1.txt -dir2 d2/ list2.txt   # every list1 x list2 pair
tmalign-fast -dir pdbs/ list.txt -outfmt 2 > hits.tsv  # one tab-separated row per pair
```

Batch output for each pair is exactly what `TMalign A B` prints for that pair,
concatenated in list order.

| Option | Meaning |
|---|---|
| `-a T`, `-L n`, `-d d0`, `-m file`, `-o file`, `-i file`, `-I file` | same as TM-align |
| `-dir DIR list` | all pairs `i < j` of the structures named in `list` |
| `-dir1 DIR list1`, `-dir2 DIR list2` | list against a structure, a structure against a list, or list × list |
| `-suffix S` | append `S` to every name in the lists |
| `-chain1 C`, `-chain2 C` | use only chain `C` of the first/second structure |
| `-outfmt 0\|1\|2` | `0` TM-align report (default), `1` FASTA-like alignment record, `2` one tab-separated line per pair |
| `-fast` | reduced initial-alignment search (fewer threading/fragment starts); faster, may differ from the default |
| `--device auto\|cuda\|cpu` | `auto` (default) uses the GPU for batches of 64 or more pairs when one is available |
| `--threads N` | CPU threads (default: all available) |
| `--info` | print the selected CPU kernel, thread count and GPU back end |

Environment: `TMALIGN_FAST_CUDA_LIB=/path/lib.so` forces a CUDA library;
`TMALIGN_FAST_ISA=scalar|avx2|avx512` forces a CPU kernel (results are identical);
`TMALIGN_FAST_GPU_VERBOSE=1` prints GPU timing and memory to stderr.

## Requirements and build

* Run: Linux x86-64. For the GPU path, an NVIDIA driver supporting CUDA 12 or 13
  (Turing or newer). The CUDA runtime is linked into the libraries, so no
  CUDA toolkit is needed at run time.
* Build the CLI: `cargo build --release` (Rust ≥ 1.70 and a C compiler; no crates).
* Build the GPU libraries: `scripts/build_cuda.sh OUTDIR [CUDA13_HOME] [CUDA12_HOME]`,
  then place them in `lib/` next to `bin/` (or next to the binary).
* Test: `cargo test --release` (compares against outputs of the upstream program).

Layout of a release:

```
bin/tmalign-fast
lib/libtmalign_fast_cuda.so        # CUDA 13
lib/libtmalign_fast_cuda_cu12.so   # CUDA 12
include/tmf_cuda.h
wrappers/TMalign
```

## License

`tmalign-fast` sources are MIT licensed; the upstream TM-align notice is
reproduced in [`LICENSE`](LICENSE). Please cite Zhang & Skolnick (2005) when you
use TM-align results.
