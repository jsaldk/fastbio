# dssp-fast

> **Original tool:** DSSP 2.0.4 (`mkdssp`) — <https://github.com/PDB-REDO/dssp>
> **Original authors:** Wolfgang Kabsch & Christian Sander (algorithm); Maarten L. Hekkelman (DSSP 2.x code); Wouter G. Touw, Robbie P. Joosten, Gert Vriend et al. (DSSP / PDB-REDO maintenance)
> **Papers:**
> Kabsch W, Sander C. *Dictionary of protein secondary structure: pattern recognition of hydrogen-bonded and geometrical features.* Biopolymers 22 (1983) 2577–2637. [doi:10.1002/bip.360221211](https://doi.org/10.1002/bip.360221211)
> Touw WG, Baakman C, Black J, te Beek TAH, Krieger E, Joosten RP, Vriend G. *A series of PDB-related databanks for everyday needs.* Nucleic Acids Res. 43 (2015) D364–D368. [doi:10.1093/nar/gku1028](https://doi.org/10.1093/nar/gku1028)
> **Upstream license:** DSSP 2.0.4 is distributed under the Boost Software License 1.0 (current PDB-REDO/dssp releases use BSD-2-Clause). dssp-fast is distributed under the Boost Software License 1.0; see `LICENSE`.
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

dssp-fast is a re-implementation of DSSP 2.0.4 in Rust with C SIMD kernels and
an optional CUDA backend. It assigns the same 8-state secondary structure
(H, B, E, G, I, T, S, blank), H-bond partners and energies, beta-bridge
partners and sheet labels, and solvent accessibility as `mkdssp` 2.0.4, and
writes the same DSSP file **byte for byte** (only the date in the first line
differs). It needs no Boost and no other library: the binary links only
`libc`, `libm` and `libgcc_s`.

What it adds:

- **Batch mode.** `-i` can be a directory or a list file, `-o` an output
  directory. One process reads, computes and writes all files on all cores.
- **SIMD accessibility.** The 401-dot surface test runs in AVX-512 or AVX2,
  picked at run time from the CPU (scalar fallback); no `-march=native`.
- **CUDA backend.** H-bond energies and accessibility can run on an NVIDIA
  GPU. Two backends are shipped, CUDA 13 (`sm_75`–`sm_120` + PTX) and
  CUDA 12 (`sm_75`–`sm_90` + PTX), loaded with `dlopen` only when a GPU is
  present. Without a GPU, or with `CUDA_VISIBLE_DEVICES=""`, the CPU path
  runs.
- **mmCIF input and output**, gzip input, and a C API (`include/dssp_fast.h`).

Every path is exact: the CPU kernels and the GPU kernels make the same
decisions as upstream's double-precision code (fast float tests are used only
where a guard band proves the answer, with an exact double fallback).

## Speed

Test set: 1,393 PDB-format entries from the Protein Data Bank (1.15 million
residues; 47 entries are rejected by both tools with the same error).
"Before" is DSSP 2.0.4 built from source, run once per file, the way
`mkdssp` is used. Both tools ran in the same 16-CPU allocation; times are
medians of 3 runs, wall clock, including all file reading and writing.
Parity is byte-identical output for all 1,346 structures that upstream accepts.

### GPU (`--device cuda`, 16 CPU threads)

| Hardware | Files | Time before → after | Speedup | Throughput (files/s) | Memory before → after | VRAM | Parity |
|---|---|---|---|---|---|---|---|
| NVIDIA RTX A5000 + Intel Xeon E5-2680 v4 | 1,393 | 80.00 s → 1.64 s | **48.8x** | 17.4 → 849 | 15 MiB/process → 571 MiB | 290 MiB | 100% |
| NVIDIA RTX A5000 + Intel Xeon E5-2680 v4 | 1,000 | 60.31 s → 1.26 s | **47.9x** | 16.6 → 794 | 15 MiB/process → 525 MiB | 290 MiB | 100% |
| NVIDIA RTX A5000 + Intel Xeon E5-2680 v4 | 100 | 7.28 s → 0.59 s | 12.3x | 13.7 → 169 | 14 MiB/process → 240 MiB | 266 MiB | 100% |
| NVIDIA L40 + AMD EPYC 7642 | 1,393 | 84.27 s → 1.93 s | **43.7x** | 16.5 → 722 | 14 MiB/process → 628 MiB | 518 MiB | 100% |
| NVIDIA L40 + AMD EPYC 7642 | 1,000 | 61.62 s → 1.53 s | **40.3x** | 16.2 → 654 | 14 MiB/process → 588 MiB | 518 MiB | 100% |
| NVIDIA L40 + AMD EPYC 7642 | 100 | 7.02 s → 0.79 s | 8.9x | 14.2 → 127 | 11 MiB/process → 298 MiB | 488 MiB | 100% |

The CUDA 12 backend gives the same times (1.64 s and 1.97 s on the full set).
About 0.5–0.9 s of every GPU run is CUDA start-up, so on 100 files the
CPU path is as fast or faster. `--device auto` therefore uses the GPU only
for large batches (≥ 24 MiB of input per CPU thread) or very large single
structures (≥ 150,000 atoms).

### CPU (`--device cpu`)

| Hardware | Files | Threads | Time before → after | Speedup | Throughput (files/s) | Memory before → after | Parity |
|---|---|---|---|---|---|---|---|
| AMD EPYC 7642 (AVX2) | 1,393 | 16 | 84.27 s → 3.20 s | **26.3x** | 16.5 → 435 | 14 MiB/process → 453 MiB | 100% |
| AMD EPYC 7642 (AVX2) | 1,000 | 16 | 61.62 s → 2.31 s | **26.7x** | 16.2 → 433 | 14 MiB/process → 248 MiB | 100% |
| AMD EPYC 7642 (AVX2) | 100 | 16 | 7.02 s → 0.46 s | 15.3x | 14.2 → 217 | 11 MiB/process → 86 MiB | 100% |
| AMD EPYC 7642 (AVX2) | 1,393 | 1 | 84.27 s → 38.05 s | 2.2x | 16.5 → 37 | 14 MiB → 168 MiB | 100% |
| Intel Xeon E5-2680 v4 (AVX2) | 1,393 | 16 | 80.00 s → 4.90 s | **16.3x** | 17.4 → 284 | 15 MiB/process → 469 MiB | 100% |
| Intel Xeon E5-2680 v4 (AVX2) | 1,000 | 16 | 60.31 s → 3.47 s | **17.4x** | 16.6 → 288 | 15 MiB/process → 273 MiB | 100% |
| Intel Xeon E5-2680 v4 (AVX2) | 1,393 | 1 | 80.00 s → 46.77 s | 1.7x | 17.4 → 30 | 15 MiB → 169 MiB | 100% |

Against upstream run in parallel (16 processes with `xargs -P16`, 20.5–22.0 s
on the full set), dssp-fast is 6.4x faster on the CPU and 10–13x faster on
the GPU. A single large structure (PDB 8CPZ) takes 0.10–0.12 s on the CPU
versus 1.2–1.8 s upstream.

**Honest scope.** Per structure, DSSP is already cheap: on one core
dssp-fast is only 1.7–2.2x faster than upstream. Most of the gain comes from
running a whole batch in one process on all cores and from the GPU for the
two heavy stages. The 100x–500x range was not reached on batches of
100–1,393 files; CUDA start-up alone costs about as much as computing the
whole batch on 16 CPU cores.

## Drop-in usage

```sh
# exactly like mkdssp 2.0.4
mkdssp -i 1crn.pdb -o 1crn.dssp
mkdssp-fast -i 1crn.cif.gz -o 1crn.dssp

# mmCIF output
mkdssp-fast -i 1crn.pdb -o 1crn.cif --output-format mmcif

# batch: a directory, or a .list/.lst/.txt file with one path per line
mkdssp-fast -i structures/ -o dssp_out/ --threads 16
mkdssp-fast -i files.txt -o dssp_out/ --device cuda

# force the CPU, show what was detected
CUDA_VISIBLE_DEVICES="" mkdssp-fast -i structures/ -o dssp_out/
mkdssp-fast --info
```

`wrappers/mkdssp` is a shell wrapper that runs `bin/mkdssp-fast`, so existing
scripts that call `mkdssp` work unchanged.

Options: `-i/--input`, `-o/--output`, `-v/--verbose`, `-d/--debug`,
`--version`, `-h/--help` (as upstream), plus `--output-format dssp|mmcif`,
`--device auto|cuda|cpu`, `--threads N` and `--info`. Exit codes and error
messages match upstream for single files; in batch mode failed files are
reported on stderr, the others are written, and the exit code is 2 if any
file failed.

Environment: `DSSP_FAST_CUDA_LIB` (path of a CUDA backend to use),
`DSSP_FAST_CUDA_DEVICE` (GPU index, default 0), `DSSP_FAST_PROFILE=1`
(per-stage timings).

C API (`lib/libdssp_fast.so`, `include/dssp_fast.h`): `dssp_fast_run()` for
file to file, `dssp_fast_compute()` for an in-memory structure to an
in-memory DSSP/mmCIF text, `dssp_fast_free()`, `dssp_fast_version()`.

## Layout of a release

```
bin/mkdssp-fast                 CLI
lib/libdssp_fast.so             C API
lib/libdssp_fast_cuda.so        CUDA 13 backend (dlopen)
lib/libdssp_fast_cuda_cu12.so   CUDA 12 backend (dlopen, used if CUDA 13 cannot start)
include/dssp_fast.h
wrappers/mkdssp
LICENSE  README.md  SHA256SUMS
```

## Build

Requirements: Rust ≥ 1.82 and a C compiler; for the GPU backends, CUDA 13 and
CUDA 12 toolkits (`nvcc`). No other dependency.

```sh
cargo test --release                 # unit tests + parity tests against DSSP 2.0.4 outputs
scripts/stage_dist.sh dist/          # CLI, C API, both CUDA backends, checks ldd/strings/cuobjdump
```

`scripts/build_cuda.sh <dir>` builds only the CUDA backends (`NVCC13` and
`NVCC12` select the compilers). The CUDA code is compiled with
`-fmad=false` and the C code with `-ffp-contract=off`, which keeps GPU and
CPU results identical.

## Differences from mkdssp 2.0.4

- mmCIF files with two-character chain IDs keep them as separate chains
  (in the PDB format the chain ID is a single character).
- `.bz2` input and output are not supported. `.gz` input is; `.gz` output
  is a valid gzip file written without compression.
- Batch mode, `--device`, `--threads`, `--output-format` and `--info` are
  additions.

## Changes in 0.2.0

- Fused 4-bucket distance-ordered candidate gather (`<2.5 A`, `2.5-3.5 A`,
  `3.5-4.5 A`, `>=4.5 A`) in the AVX2/AVX-512 accessibility kernels, removing
  the separate selection-sort pass so buried atoms terminate earlier.
- Lazy 8-wide float angular-cull batches with provably conservative margins
  (eliminating the fixed `CULL_MAX` stack limit and fallback to scalar for
  dense neighborhoods) while keeping exact double-precision fallback on every
  ambiguous dot test.
- Zero `cargo clippy --all-targets` warnings (added `# Safety` docs for C API,
  cleaned type aliases and comparisons).
