# hbplus-fast

> **Original Tool:** [HBPLUS v3.2](https://www.ebi.ac.uk/thornton-srv/software/HBPLUS/)  
> **Original Authors:** Ian K. McDonald, D. N. Naylor, D. T. Jones, and Janet M. Thornton  
> **Original Paper:** McDonald, I. K. & Thornton, J. M. (1994). *Satisfying hydrogen bonding potential in proteins.* **Journal of Molecular Biology**, 238(5), 777–793. https://doi.org/10.1006/jmbi.1994.1334  
> **Upstream License:** Academic / Proprietary (UCL Thornton Group) — this repository is a **100% clean-room MIT-licensed reimplementation** written from scratch from the published geometric criteria.  
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite McDonald & Thornton (1994) in publications that use these results!*

---

## Overview

`hbplus-fast` is a zero-dependency (`std`-only Rust + C11 AVX-512 / AVX2 / scalar SIMD + optional `dlopen` dual CUDA 13 / CUDA 12) drop-in acceleration of **HBPLUS v3.2** for calculating hydrogen bonds (`.hb2`) and non-bonded contacts (`.nb2`) in protein, water, and ligand structures.

Key engineering highlights:
- **Zero external crate or runtime dependencies:** Binary links only `libc`, `libm`, and `libgcc_s`. Default CPU mode (`--device cpu`) loads zero CUDA/NVIDIA shared libraries (`0 MiB` VRAM).
- **Drop-in HBPLUS v3.2 CLI and `.hb2` / `.nb2` / `.h` outputs:** Preserves upstream flag semantics (`-h` is max H–A distance, `-d` is max D–A distance, `-a`/`-A` angles, `-N`/`-n` non-bonded contacts, `-c` CYH labeling, `-x` HIS/ASN/GLN flip exchange, `-O` protonated PDB, `-S` disulphide distance, `-b` B-factor cutoff, `@listfile` batch lists) plus non-conflicting high-throughput extensions (`-t/--threads`, `--dir`, `--out-dir`, `--device`, `--simd`, native `.pdb.gz` and `.cif`/`.cif.gz` support).
- **No hardcoded static atom limits:** Dynamically handles mega-complexes and dense `-N` batches where upstream HBPLUS v3.2 aborts with `Too Many Hydrogen Bonding Atoms`.
- **100% byte-exact determinism:** Shared strict IEEE-754 double-precision geometry kernel (pure `+ - * / sqrt` minimax `acos` with `-ffp-contract=off` and `--fmad=false`) produces identical SHA-256 digests across scalar, AVX2, AVX-512, 1-thread, 16-thread, cgroup-oversubscribed `taskset`, and CUDA 13 / CUDA 12 across L40 and RTX A5000 GPUs.

---

## v0.2.0 CPU Engine Optimizations (v0.1.0 -> v0.2.0)

Interleaved A/B benchmarks (median of 5 runs per side, 100% byte-identical `.hb2`/`.nb2` body parity vs `v0.1.0` and `1t == 16t`, pure CPU AVX2 default, 0 MiB VRAM):

```text
Workload                             Mode              Speedup   v0.1.0 -> v0.2.0       Peak RSS (v0.1.0 -> v0.2.0)   Parity
--------------------------------------------------------------------------------------------------------------------------------
LARGE32 (34k lines, .hb2)            CPU 1t (AVX2)      1.75x    53.85 ms -> 30.84 ms   11.3 MiB -> 11.3 MiB          100% exact
LARGE32 (34k lines, -N .nb2)         CPU 1t (AVX2)      1.51x    275.67 ms -> 182.58 ms 22.3 MiB -> 22.3 MiB          100% exact
LARGE32 (34k lines, -N .nb2)         CPU 8t (AVX2)      2.08x    519.44 ms -> 250.30 ms 25.3 MiB -> 25.3 MiB          100% exact
LARGE32 (34k lines, -N .nb2)         CPU 16t (AVX2)     1.86x    259.75 ms -> 139.73 ms 19.3 MiB -> 19.3 MiB          100% exact
3PTB.cif (.hb2)                      CPU 1t (AVX2)      1.14x    4.78 ms -> 4.19 ms     10.0 MiB -> 10.0 MiB          100% exact
200-PDB batch (.hb2)                 CPU 1t (AVX2)      1.73x    398.36 ms -> 230.32 ms 10.0 MiB -> 10.0 MiB          100% exact
200-PDB batch (-N .nb2)              CPU 1t (AVX2)      1.48x    1068.74 ms -> 723.17 ms 10.0 MiB -> 10.0 MiB         100% exact
200-PDB batch (.hb2)                 CPU 8t (AVX2)      1.15x    366.80 ms -> 320.04 ms 10.0 MiB -> 10.0 MiB          100% exact
200-PDB batch (-N .nb2)              CPU 8t (AVX2)      1.36x    1074.70 ms -> 789.05 ms 10.0 MiB -> 10.0 MiB         100% exact
```

Key v0.2.0 changes:
- Cosine-gated angle rejection (`hb_angle_deg_min`) and squared-distance pre-checks before `sqrt` in H-bond evaluation (skipping the 24-term Taylor series `asin` on failing angles while preserving exact bit-for-bit boundary behavior).
- Fixed-donor `-N` mode selects the closest H by squared distance before computing `sqrt`, `DHA`, and `H-A-AA` once for the winning hydrogen.
- Fast sorted exclusion bounds-check and small-slice linear scan in `hb_is_excluded`; hoisted per-atom coordinates/flags in C11 AVX-512/AVX2/scalar loops with strictly unaligned loads.
- Zero-allocation byte-level PDB coordinate/integer parsing, per-residue `HashMap` removal in PDB parsing and covalent graph construction, compact 16-byte spatial-grid sort keys, lock-free `AtomicBool` error flag in batch workers, and fast exact fixed-point `.hb2`/`.nb2` output formatting.

---

## Performance Benchmarks (HBPLUS v3.2 vs hbplus-fast v0.1.0)

Matched whole-command wall time (best of 3 runs on local NVMe storage), peak host RSS, and GPU VRAM on real wwPDB structures (CPU: AMD EPYC 7452 AVX2; GPU: NVIDIA L40 `sm_89` and NVIDIA RTX A5000 `sm_86`, 1 host CPU core):

```text
Workload                                     Mode                  Speedup   Time Before -> After   RAM / VRAM Before -> After    Parity
---------------------------------------------------------------------------------------------------------------------------------------------------
7ua3A (35,562 atoms, H-bonds .hb2)           CPU 1t (AVX2)          24.5x    0.98s -> 0.04s         18.0 MiB -> 11.2 MiB (0 VRAM)   99.46% F1
7ua3A (35,562 atoms, H-bonds .hb2)           CPU 16t (AVX2)         32.7x    0.98s -> 0.03s         18.0 MiB -> 11.2 MiB (0 VRAM)   99.46% F1
7ua3A (35,562 atoms, H-bonds .hb2)           GPU A5000 (CU13)        2.3x    0.98s -> 0.42s         18.0 MiB -> 199.8 MiB / 6.2 MiB 100% CPU-exact
7ua3A (35,562 atoms, H-bonds .hb2)           GPU L40 (CU13)          1.8x    0.98s -> 0.55s         18.0 MiB -> 179.3 MiB / 6.2 MiB 100% CPU-exact
7ua3A (35,562 atoms, -N contacts .nb2)       CPU 1t (AVX2)          15.1x    3.18s -> 0.21s         21.0 MiB -> 25.2 MiB (0 VRAM)   100% CPU-exact
7ua3A (35,562 atoms, -N contacts .nb2)       CPU 16t (AVX2)         17.7x    3.18s -> 0.18s         21.0 MiB -> 20.2 MiB (0 VRAM)   100% CPU-exact
7ua3A (35,562 atoms, -N contacts .nb2)       GPU A5000 (CU13)        5.7x    3.18s -> 0.56s         21.0 MiB -> 210.6 MiB / 20.9 MiB 100% CPU-exact
7ua3A (35,562 atoms, -N contacts .nb2)       GPU L40 (CU13)          3.5x    3.18s -> 0.90s         21.0 MiB -> 189.9 MiB / 20.9 MiB 100% CPU-exact
200 wwPDB batch (649,367 atoms, .hb2)        CPU 1t (AVX2)           5.4x    3.10s -> 0.57s         26.0 MiB ->  4.0 MiB (0 VRAM)   100% CPU-exact
200 wwPDB batch (649,367 atoms, .hb2)        CPU 16t (AVX2)         62.0x    3.10s -> 0.05s         26.0 MiB -> 19.0 MiB (0 VRAM)   100% CPU-exact
200 wwPDB batch (649,367 atoms, .hb2)        GPU A5000 (CU13)        2.6x    3.10s -> 1.18s         26.0 MiB -> 501.7 MiB / 112.5 MiB 100% CPU-exact
200 wwPDB batch (649,367 atoms, .hb2)        GPU L40 (CU12)          2.2x    3.10s -> 1.41s         26.0 MiB -> 480.3 MiB / 112.5 MiB 100% CPU-exact
35 wwPDB batch (-N contacts .nb2)*           CPU 1t (AVX2)           3.6x    2.39s -> 0.66s         33.0 MiB ->  6.8 MiB (0 VRAM)   100% CPU-exact
35 wwPDB batch (-N contacts .nb2)*           CPU 16t (AVX2)         29.9x    2.39s -> 0.08s         33.0 MiB -> 43.0 MiB (0 VRAM)   100% CPU-exact
200 wwPDB batch (2,086,940 -N contacts)*     CPU 16t (AVX2)          n/a*    crash -> 0.24s         crash    -> 47.0 MiB (0 VRAM)   100% CPU-exact
200 wwPDB batch (2,086,940 -N contacts)*     GPU L40 (CU13)          n/a*    crash -> 4.26s         crash    -> 630.0 MiB / 377.3 MiB 100% CPU-exact
```

*\*Note: Upstream HBPLUS v3.2 aborts on structure #40 (`3nt1A.pdb`) of the 200-PDB `-N` batch with `FATAL ERROR: Too Many Hydrogen Bonding Atoms`. Single-command GPU timings include ~0.3–0.5s CUDA context initialization and single-core PDB parsing/serialization.*

---

## Scientific Parity vs Stock HBPLUS v3.2

Evaluated head-to-head against stock HBPLUS v3.2 across 7 real wwPDB crystal structures (8,423 total oracle hydrogen bonds, including high-resolution, multichain, water, explicit-H, ligand, and 35k-atom mega-structures):

```text
Structure   Atoms   Mode   Oracle   hbplus-fast   Recall     Precision   F1         Prot F1    D-A MAE    DHA MAE
------------------------------------------------------------------------------------------------------------------
1crn          327   HB         38            38   100.00%    100.00%     100.00%    100.00%    0.0000 A   0.08 deg
1qys          692   HB         96           100   100.00%     96.00%      97.96%     99.35%    0.0000 A   0.80 deg
6mrr          690   HB        303           303    99.67%     99.67%      99.67%    100.00%    0.0023 A   0.10 deg
1tim        3,740   HB        421           423    99.76%     99.29%      99.53%     99.53%    0.0000 A   0.92 deg
5caj        4,866   HB      1,899         1,904    98.74%     98.48%      98.61%     98.20%    0.0003 A   1.72 deg
1brs        5,153   HB      1,865         1,880    99.89%     99.10%      99.49%     99.45%    0.0000 A   1.38 deg
7ua3A      35,562   HB      3,801         3,834    99.89%     99.03%      99.46%     99.46%    0.0000 A   0.79 deg
------------------------------------------------------------------------------------------------------------------
1crn          327   -N      1,051         1,051   100.00%    100.00%     100.00%    100.00%    0.0000 A   0.02 deg
1qys          692   -N      2,224         2,224   100.00%    100.00%     100.00%    100.00%    0.0000 A   0.81 deg
1tim        3,740   -N     13,093        13,093   100.00%    100.00%     100.00%    100.00%    0.0000 A   0.53 deg
1brs        5,153   -N     18,148        18,138    99.94%    100.00%      99.97%     99.97%    0.0001 A   1.13 deg
```

---

## Drop-In Usage

```bash
# Standard HBPLUS v3.2 syntax (writes <stem>.hb2 in current directory)
hbplus 1crn.pdb
hbplus -d 3.5 -h 2.3 -a 120 1tim.pdb
hbplus -N 1crn.pdb                         # non-bonded contacts (.nb2)
hbplus -x -c -O 1tim.pdb                   # flip exchange, CYH labels, write .h PDB

# High-throughput FastBio extensions (strictly non-conflicting)
hbplus-fast -t 16 --out-dir out/ --dir pdbs/
hbplus-fast -t 16 --out-dir out/ struct1.pdb.gz struct2.cif.gz
hbplus-fast --device gpu --out-dir out/ --dir pdbs/
hbplus-fast --device auto --simd avx512 7ua3A.pdb
```

Note: Following upstream HBPLUS v3.2, `-h <dist>` specifies the **maximum H–A distance** (default `2.5 Å`). Use `--help` to display CLI usage.

---

## Requirements & Build

- **CPU binary:** Rust (`rustc >= 1.75`, `cargo`) + C11 compiler (`gcc` or `clang`). Zero crate downloads required.
- **Optional GPU libraries:** NVIDIA CUDA Toolkit 13 (`sm_75..sm_120`) and/or CUDA Toolkit 12 (`sm_75..sm_90`).

```bash
# Build CPU binary + run unit/integration tests
cargo build --release
cargo test --release

# Build optional runtime-loaded (dlopen) dual CUDA 13 / CUDA 12 libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

Place `libhbplus_fast_cuda.so` and/or `libhbplus_fast_cuda_cu12.so` under `../lib/` or `./` beside the `hbplus-fast` binary (or set `HBPLUS_FAST_CUDA_LIB`).
