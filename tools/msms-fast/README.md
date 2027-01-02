# msms-fast

> **Original Tool:** [MSMS v2.6.1](https://ccsb.scripps.edu/msms/)  
> **Original Authors:** Michel F. Sanner, Arthur J. Olson, and Jean-Claude Spehner (The Scripps Research Institute)  
> **Original Paper:** Sanner, M. F., Olson, A. J., & Spehner, J.-C. (1996). *Reduced surface: An efficient way to compute molecular surfaces.* **Biopolymers**, 38(3), 305–320. https://doi.org/10.1002/(SICI)1097-0282(199603)38:3%3C305::AID-BIP4%3E3.0.CO;2-Y  
> **Upstream License:** Academic / Proprietary Freeware (Scripps) — this repository is a **100% clean-room MIT-licensed reimplementation** written from scratch from the published Connolly / Sanner et al. (1996) rolling-probe solvent-excluded (SES) and solvent-accessible (SAS) surface algorithms.  
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite Sanner, Olson & Spehner (1996) in publications that use these results!*

---

## Overview

`msms-fast` is a zero-dependency (`std`-only Rust + C11 AVX-512 / AVX2 / scalar SIMD + optional runtime-loaded `dlopen` dual CUDA 13 / CUDA 12) drop-in acceleration of **MSMS v2.6.1** for computing analytical and triangulated Solvent-Excluded Surfaces (SES) and Solvent-Accessible Surfaces (SAS) of biomolecules.

Key engineering highlights:
- **Zero external crate or runtime dependencies:** Binary links only `libc`, `libm`, and `libgcc_s`. Default CPU mode (`--device cpu`) loads zero CUDA/NVIDIA shared libraries (`0 MiB` VRAM).
- **Exact rolling-probe geometry (singularity-safe):** Combines exact 1D circle-arc interval decomposition, Gauss-Bonnet analytical SAS & contact SES integration, Pappus-Guldinus toroidal integration with exact spindle-torus clamping, Oosterom-Strackee concave spherical triangle integration with deterministic barycentric singularity clipping, and narrow-band exact-SDF Dual Surface Nets triangulation with analytical projection onto the exact SES (`phi = 0`).
- **Drop-in MSMS v2.6.1 CLI and `.vert` / `.face` / `.area` outputs:** Preserves upstream flags (`-if`, `-of`, `-af`, `-probe_radius`, `-density`, `-hdensity`, `-surface <tses|ases>`, `-no_area`, `-no_header`, `-noh`, `-all_components`, `-free_vertices`, `-no_rest`, `-no_rest_on_pbr`, abbreviated flag prefixes) plus non-conflicting FastBio extensions (`-t/--threads`, `--device cpu|gpu|auto`, `--gpu 0|1`, `--simd auto|avx512|avx2|scalar`, native `.pdb`, `.cif`, `.xyzr.gz`, `.pdb.gz`, and `.cif.gz` input).
- **100% byte-exact determinism:** Shared strict IEEE-754 double-precision geometry header (`csrc/msms_geom.h`, pure-arithmetic minimax `sin`/`cos`/`acos`/`atan2`, `-ffp-contract=off` on CPU and `--fmad=false -prec-div=true -prec-sqrt=true -ftz=false` on CUDA) produces identical SHA-256 digests across scalar, AVX2, AVX-512, 1-thread, 16-thread, cgroup-oversubscribed `taskset`, and CUDA 13 / CUDA 12 on NVIDIA L40 and RTX A5000 GPUs.

---

## Performance Benchmarks (MSMS v2.6.1 vs msms-fast v0.1.0)

Matched whole-command wall time (best of 3 runs on local NVMe storage), peak host RSS, and GPU VRAM on real wwPDB structures (CPU: AMD EPYC 7452 AVX2; GPU: NVIDIA RTX A5000 `sm_86` and NVIDIA L40 `sm_89`, 1 host CPU core):

```text
Workload                                      Mode                   Speedup   Time Before -> After   RAM / VRAM Before -> After       Parity
--------------------------------------------------------------------------------------------------------------------------------------------------------
7ua3A (35,562 atoms, d=1.0, r=1.5 tses)       CPU 1t (AVX2)            1.6x    5.98s -> 3.72s         130.1 MiB -> 163.2 MiB (0 VRAM)    +0.14% SES
7ua3A (35,562 atoms, d=1.0, r=1.5 tses)       CPU 16t (AVX2)           8.9x    5.98s -> 0.67s         130.1 MiB -> 156.5 MiB (0 VRAM)    +0.14% SES
7ua3A (35,562 atoms, d=1.0, r=1.5 tses)       GPU RTX A5000 (CU12)     3.9x    5.98s -> 1.54s         130.1 MiB -> 349.0 MiB / 42.9 MiB  100% CPU-exact
7ua3A (35,562 atoms, d=1.0, r=1.5 tses)       GPU L40 (CU13)           3.4x    5.98s -> 1.74s         130.1 MiB -> 325.8 MiB / 42.9 MiB  100% CPU-exact
7ua3A (35,562 atoms, d=3.0, r=1.5 tses)       CPU 1t (AVX2)            1.2x    7.86s -> 6.48s         152.1 MiB -> 417.0 MiB (0 VRAM)    +0.14% SES
7ua3A (35,562 atoms, d=3.0, r=1.5 tses)       CPU 16t (AVX2)           6.8x    7.86s -> 1.16s         152.1 MiB -> 424.3 MiB (0 VRAM)    +0.14% SES
7ua3A (35,562 atoms, d=3.0, r=1.5 tses)       GPU RTX A5000 (CU12)     3.2x    7.86s -> 2.49s         152.1 MiB -> 614.4 MiB / 74.4 MiB  100% CPU-exact
7ua3A (35,562 atoms, d=3.0, r=1.5 tses)       GPU L40 (CU13)           3.0x    7.86s -> 2.60s         152.1 MiB -> 601.9 MiB / 74.4 MiB  100% CPU-exact
7ua3A (35,562 atoms, r=1.5 -surface ases)     CPU 1t (AVX2)            1.4x    3.50s -> 2.57s          96.5 MiB ->  78.1 MiB (0 VRAM)    +0.14% SES
7ua3A (35,562 atoms, r=1.5 -surface ases)     CPU 16t (AVX2)           7.0x    3.50s -> 0.50s          96.5 MiB ->  79.5 MiB (0 VRAM)    +0.14% SES
1brs  (5,153 atoms, d=3.0, r=1.5 tses)        CPU 16t (AVX2)           2.4x    0.33s -> 0.14s          20.0 MiB ->  33.8 MiB (0 VRAM)    +0.03% SES
1tim  (3,740 atoms, d=3.0, r=1.5 tses)        CPU 16t (AVX2)           2.6x    0.29s -> 0.11s          18.0 MiB ->  23.7 MiB (0 VRAM)    -0.16% SES
1crn  (327 atoms, d=3.0, r=1.5 tses)          CPU 16t (AVX2)           1.5x    0.03s -> 0.02s           4.0 MiB ->   4.0 MiB (0 VRAM)    +0.03% SES
```

*Note: Single-command GPU timings include ~0.35–0.50s CUDA context initialization and run host grid/mesh assembly on a single Slurm CPU core.*

### v0.2.0 Upgrade Benchmarks (msms-fast v0.1.0 -> v0.2.0, CPU AVX2)

Adds single-pass AVX2/AVX-512 `sqrt`-free and division-free circle-arc neighbor filtering with a 64-sector exact full-coverage early exit, cell-AABB lower-bound pruning and `sqrt`-free contact rejection in exact SDF evaluation, deterministic `FxHash` and root-index tie-breaking (fixing multi-copy `1t != 8t != 16t` component ordering), hoisted Gauss-Bonnet scratch buffers, in-place vertex projection, zero-concat narrow-band SDF evaluation, chord-interval atom splatting, parallel area/volume reduction, and stack-buffered `.vert`/`.face`/`.area` writers:

```text
Workload                                      Mode              Speedup   v0.1.0 -> v0.2.0   RSS v0.1.0 -> v0.2.0         Parity
-----------------------------------------------------------------------------------------------------------------------------------------
prot_3k5 (3,500 atoms dense, d=1.0 tses)      CPU 1t (AVX2)       4.5x    3.962s -> 0.887s   15.0 MiB -> 15.0 MiB (0 VRAM) 100% bit-exact
prot_3k5 (3,500 atoms dense, d=3.0 tses)      CPU 8t (AVX2)       3.6x    0.656s -> 0.181s   13.0 MiB -> 12.0 MiB (0 VRAM) 100% bit-exact
crn_5x5x4 (32,700 atoms, -surface ases)       CPU 1t (AVX2)       1.6x    1.792s -> 1.105s   46.7 MiB -> 52.6 MiB (0 VRAM) 100% bit-exact
crn_5x5x4 (32,700 atoms, -surface ases)       CPU 16t (AVX2)      1.4x    0.260s -> 0.186s   55.1 MiB -> 54.3 MiB (0 VRAM) 100% bit-exact
crn_5x5x4 (32,700 atoms, d=1.0 tses)          CPU 1t (AVX2)       1.4x    2.089s -> 1.498s   64.6 MiB -> 64.1 MiB (0 VRAM) 100% bit-exact
crn_5x5x4 (32,700 atoms, d=1.0 tses)          CPU 16t (AVX2)      1.1x    0.333s -> 0.303s   61.4 MiB -> 65.8 MiB (0 VRAM) 100% bit-exact
crn_5x5x4 (32,700 atoms, d=3.0 tses)          CPU 16t (AVX2)      1.2x    0.431s -> 0.372s   89.7 MiB -> 97.0 MiB (0 VRAM) 100% bit-exact
crn_3x3x3 (8,829 atoms, d=1.0 tses)           CPU 1t (AVX2)       1.3x    0.614s -> 0.483s   21.2 MiB -> 21.0 MiB (0 VRAM) 1t==8t==16t exact
crn_3x3x3 (8,829 atoms, d=1.0 tses)           CPU 8t (AVX2)       1.3x    0.148s -> 0.116s   16.0 MiB -> 17.4 MiB (0 VRAM) 1t==8t==16t exact
crn_3x3x3 (8,829 atoms, d=3.0 tses)           CPU 1t (AVX2)       1.1x    0.859s -> 0.762s   34.2 MiB -> 32.3 MiB (0 VRAM) 100% bit-exact
crn_2x2x2 (2,616 atoms, d=3.0 tses)           CPU 1t (AVX2)       1.2x    0.316s -> 0.267s   14.0 MiB -> 13.8 MiB (0 VRAM) 100% bit-exact
1crn (327 atoms, d=3.0 tses)                  CPU 8t (AVX2)       1.0x    0.027s -> 0.026s   12.0 MiB -> 12.0 MiB (0 VRAM) 100% bit-exact
```

### 10WH CPU Speed & Memory Upgrade (v0.2.0 -> Current, CPU AVX2)

Interleaved 3-repeat medians after warmup on real wwPDB structures (`100%` SHA-256 bit-exact `.vert`/`.face`/`.area` parity across `1t`/`8t`/`16t`, `--simd scalar`/`avx2`/`auto`, `-all_components`, `-surface ases`, cgroup-oversubscribed `taskset -c 0 -t 8`, and hidden-GPU `--device auto`; AMD EPYC AVX2 CPU, `0 MiB` VRAM). Adds slab-streamed Stage 5 Surface Nets with 1-bit `phi <= 0` planes and compact per-slice vertex indices (cutting peak RSS up to `3.39x`), full SoA SIMD SDF and vertex projection (`scalar`/`AVX2`/`AVX-512`), 1-cache-line packed `atom_xyzr`/`atom_xyzt` (`4x4`/`8x4` SIMD transpose) and `f32` arc bounding spheres, exact IEEE-754 SIMD `acos`/`atan2` pair-arc decomposition with large-coverage blocker partitioning, 64-bit word-packed exterior flood-fill, parallel `.xyzr`/`.pdb`/`.cif` parsers, parallel CSR arc tables, and dual-stream `.vert`/`.face` writers:

```text
Workload                                      Mode                Speedup   Before -> After    RSS Before -> After          Mem Cut   Parity
---------------------------------------------------------------------------------------------------------------------------------------------------
7ua3 (150,220 atoms, d=3.0 tses)              CPU 16t (AVX2)        1.71x   3.927s -> 2.300s   1492.4 -> 464.1 MiB (0 VRAM)   3.22x   100% bit-exact
7ua3 (150,220 atoms, d=3.0 tses)              CPU 8t  (AVX2)        1.63x   6.066s -> 3.731s   1455.0 -> 429.5 MiB (0 VRAM)   3.39x   100% bit-exact
7ua3 (150,220 atoms, d=1.0 tses)              CPU 16t (AVX2)        1.46x   1.892s -> 1.294s    607.7 -> 260.9 MiB (0 VRAM)   2.33x   100% bit-exact
7ua3 (150,220 atoms, d=1.0 tses)              CPU 1t  (AVX2)        1.38x  11.585s -> 8.394s    588.0 -> 226.7 MiB (0 VRAM)   2.59x   100% bit-exact
7ua3 (150,220 atoms, -surface ases)           CPU 16t (AVX2)        1.59x   0.969s -> 0.609s    362.5 -> 254.1 MiB (0 VRAM)   1.43x   100% bit-exact
7ua3 (150,220 atoms, -surface ases)           CPU 1t  (AVX2)        1.41x   5.869s -> 4.161s    313.1 -> 195.5 MiB (0 VRAM)   1.60x   100% bit-exact
1aon (58,870 atoms, d=3.0 tses)               CPU 16t (AVX2)        1.41x   1.252s -> 0.888s    438.1 -> 170.1 MiB (0 VRAM)   2.57x   100% bit-exact
1aon (58,870 atoms, d=1.0 tses)               CPU 1t  (AVX2)        1.41x   4.533s -> 3.225s    225.1 -> 148.1 MiB (0 VRAM)   1.52x   100% bit-exact
1aon (58,870 atoms, -surface ases)            CPU 16t (AVX2)        1.69x   0.449s -> 0.265s    140.4 ->  99.3 MiB (0 VRAM)   1.41x   100% bit-exact
crn_5x5x4.xyzr.gz (32,700 atoms, d=1.0)       CPU 16t (AVX2)        1.59x   0.214s -> 0.135s     58.8 ->  41.1 MiB (0 VRAM)   1.43x   100% bit-exact
1brs (5,151 atoms, d=3.0 tses)                CPU 16t (AVX2)        1.31x   0.133s -> 0.101s     40.7 ->  23.9 MiB (0 VRAM)   1.70x   100% bit-exact
1brs (5,151 atoms, d=3.0 --simd scalar)       CPU 4t  (Scalar)      1.14x   0.254s -> 0.223s     39.3 ->  26.0 MiB (0 VRAM)   1.51x   100% bit-exact
1brs (5,151 atoms, d=1.0 -all_components)     CPU 4t  (AVX2)        1.38x   0.149s -> 0.107s     19.1 ->  14.1 MiB (0 VRAM)   1.35x   100% bit-exact
1aon (58,870 atoms, d=1.0 taskset -c 0 -t 8)  CPU 8t on 1 core      1.38x   4.502s -> 3.254s    213.7 -> 121.5 MiB (0 VRAM)   1.76x   100% bit-exact
```

---

## Scientific Parity vs Stock MSMS v2.6.1

Evaluated head-to-head against stock MSMS v2.6.1 across 7 real wwPDB crystal structures (`-probe_radius 1.5`, `-density 1.0` and `3.0`, plus `-probe_radius 1.4` and `2.0`):

```text
Structure   Atoms   Density   SES err%   SAS err%    r_SES     r_SAS     V_oracle   V_fast    Mean O->F   Mean F->O   Outward%
-------------------------------------------------------------------------------------------------------------------------------
1crn          327   1.0       +0.030%    -0.000%     0.99896   1.00000      2,474     2,333   0.0526 A    0.0987 A     99.7%
1crn          327   3.0       +0.030%    -0.000%     0.99896   1.00000      6,044     7,106   0.0226 A    0.0326 A    100.0%
1qys          692   1.0       +0.025%    -0.054%     0.99878   0.99998      4,564     4,129   0.0595 A    0.1233 A     99.6%
1qys          692   3.0       +0.025%    -0.054%     0.99878   0.99998     10,960    12,706   0.0253 A    0.0410 A     99.9%
6mrr        1,273   1.0       +0.227%    +0.038%     0.99809   0.99766      5,944     4,519   0.0619 A    0.1182 A     99.6%
6mrr        1,273   3.0       +0.227%    +0.038%     0.99809   0.99766     13,454    13,869   0.0244 A    0.0385 A     99.9%
1tim*       3,740   1.0       -0.156%    -1.020%*    0.99348   0.98168*    22,050    18,291   0.0650 A    0.1089 A     99.0%
1tim*       3,740   3.0       -0.156%    -1.020%*    0.99348   0.98168*    50,466    56,491   0.0268 A    0.0516 A     99.1%
5caj        4,866   1.0       +0.054%    -0.166%     0.99871   0.99972     22,570    21,164   0.0602 A    0.1134 A     99.7%
5caj        4,866   3.0       +0.054%    -0.166%     0.99871   0.99972     56,579    64,734   0.0245 A    0.0354 A     99.9%
1brs        5,153   1.0       +0.030%    -0.070%     0.99876   0.99994     24,162    23,319   0.0609 A    0.1131 A     99.6%
1brs        5,153   3.0       +0.030%    -0.070%     0.99876   0.99994     61,380    71,209   0.0244 A    0.0371 A     99.9%
7ua3A      35,562   1.0       +0.142%    -0.189%     0.99670   0.99673    209,434   182,475   0.0618 A    0.1090 A     98.5%
7ua3A      35,562   3.0       +0.142%    -0.189%     0.99670   0.99673    487,396   561,264   0.0244 A    0.0376 A     98.7%
```

*\*On `1tim`, stock MSMS v2.6.1 wraps atom #2137 (`R_exp = 3.24 A`, `4*pi*R^2 = 131.9167 A^2`) by `+4*pi*R^2`, reporting an unphysical `SAS = 139.0048 A^2` vs `msms-fast`'s exact `7.0881 A^2`. Additional probe radii verified: `1crn r=1.4` (`+0.019%` SES, `0.000%` SAS), `1crn r=2.0` (`+0.005%` SES, `0.000%` SAS), `1tim r=1.4` (`+0.066%` SES, `-0.146%` SAS), `1tim r=2.0` (`+0.238%` SES, `-0.244%` SAS).*

---

## Drop-In Usage

```bash
# Standard MSMS v2.6.1 syntax (writes out.vert, out.face, area.area)
msms -if 1crn.xyzr -of out -af area -probe_radius 1.5 -density 1.0
msms -if 1crn.xyzrn -of out -af area -density 3.0 -all_components
msms -if 1crn.xyzr -af area -surface ases            # analytical areas only

# High-throughput FastBio extensions (strictly non-conflicting)
msms-fast -t 16 -if 7ua3A.xyzr -of surf -af area -density 3.0
msms-fast -t 16 -if 1crn.pdb -of surf -af area       # direct PDB / mmCIF / .gz input
msms-fast --device gpu -if 7ua3A.xyzr -of surf -af area
msms-fast --device auto --simd avx512 -if 1tim.xyzr -of surf
```

---

## Requirements & Build

- **CPU binary:** Rust (`rustc >= 1.75`, `cargo`) + C11 compiler (`gcc` or `clang`). Zero crate downloads required.
- **Optional GPU libraries:** NVIDIA CUDA Toolkit 13 (`sm_75..sm_120`) and/or CUDA Toolkit 12 (`sm_75..sm_90`).

```bash
# Build CPU binary + run integration tests
cargo build --release
cargo test --release

# Build optional runtime-loaded (dlopen) dual CUDA 13 / CUDA 12 libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

Place `libmsms_fast_cuda.so` and/or `libmsms_fast_cuda_cu12.so` under `../lib/` or `./` beside the `msms-fast` binary (or set `MSMS_FAST_CUDA_LIB`).
