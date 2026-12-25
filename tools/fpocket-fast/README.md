# fpocket-fast

> **Original Tool:** [fpocket](https://github.com/Discngine/fpocket) 4.0 — protein pocket (cavity) detection based on Voronoi tessellation and alpha spheres
> **Original Authors:** Vincent Le Guilloux, Peter Schmidtke & Pierre Tufféry (fpocket is maintained by Discngine)
> **Paper:** Le Guilloux V, Schmidtke P, Tufféry P. *Fpocket: An open source platform for ligand pocket detection.* BMC Bioinformatics 10, 168 (2009). [doi:10.1186/1471-2105-10-168](https://doi.org/10.1186/1471-2105-10-168)
> **Upstream License:** MIT (reproduced in [LICENSE](LICENSE))
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

fpocket-fast is a from-scratch re-implementation of `fpocket` 4.0 in Rust, with
a C SIMD kernel (AVX-512 / AVX2 / scalar, chosen at run time) and an optional
CUDA backend loaded with `dlopen`. It takes the same command line and writes the
same files (`<name>_out/<name>_info.txt`, `<name>_out.pdb|cif`,
`<name>_pockets.pqr`, `pockets/pocket*_atm.pdb|cif`, `pocket*_vert.pqr`,
PyMOL/VMD scripts, `-d` descriptor table). Pocket scores and druggability scores
match the upstream algorithm exactly.

What changed under the hood:

* **No Qhull, no temp files.** fpocket writes all atoms to a temporary file, runs
  qvoronoi, then parses the text output back. fpocket-fast computes the Delaunay
  tetrahedra itself (Bowyer–Watson with exact integer predicates). Only
  tetrahedra with radius ≤ `-M` are needed, so large proteins are split into
  overlapping blocks and triangulated in parallel.
* **No quadratic bookkeeping.** In the upstream code most of the time goes to the
  memory tracker (`remove_bloc`), linear `in_tab` scans and an O(n²)
  single-linkage clustering. Here clustering is a grid-accelerated union-find
  (it gives the same connected components). Solvent-accessible surface
  neighbour searches and per-chain residue counts use cell grids and lookups.
* **Monte-Carlo volume** runs per pocket on cell-binned spheres in a C kernel
  (AVX-512/AVX2/scalar) or on the GPU. A counter-based RNG makes it
  deterministic, so CPU, GPU, CUDA 12, CUDA 13 and any thread count give
  byte-identical output.
* **Batch mode.** `-F list.txt` or a directory runs many structures in one
  process, largest first, on all cores.

## Speed (Before = fpocket 4.0, After = fpocket-fast)

Cohort: 150 diverse public PDB entries (260–98,543 ATOM/HETATM records, including the
GroEL–GroES complex 1AON and the 50S ribosome subunit 1JJ2). Times are
wall-clock. Batch runs of the original tool start one process per structure,
with as many running at once as there are cores (one run each). Single-structure
"Before" times are the original tool run alone. fpocket-fast batch times are
the median of 3 runs; other "After" times are single runs.

### GPU (NVIDIA H200 node, Intel Xeon Platinum 8480C, 12-core allocation)

| Workload | Before | After (`--device cuda`) | Speedup | Throughput | Memory Before → After |
|---|---|---|---|---|---|
| 150 PDBs, 12 cores + 1 GPU | 425.1 s | 3.23 s (CUDA 12 lib: 2.27 s) | **132×** | 0.35 → 46 structures/s | RAM 296 MB per process → 597 MB whole batch; VRAM 0 → 592 MiB |
| 1AON (58,870 atom records) | 80.6 s | 1.38 s | **58×** | — | RAM 194 MB → 181 MB; VRAM 0 → 592 MiB |

The GPU node is shared, so GPU times vary from run to run: nine CUDA 13 batch runs
over three jobs took 2.29–6.33 s, with a median of 3.15 s.

The GPU only runs the Monte-Carlo volumes. After the rewrite they take about 10–20 %
of the run time, and creating the CUDA context costs ~0.5–1.2 s. **On these
inputs the GPU is not faster than fpocket-fast on CPU alone**: the same 150 PDBs
take 2.62 s with `--device cpu` in the same allocation (162×), and 1AON takes
0.31 s. The default `--device auto` starts the GPU in the background and uses
the CPU until the GPU is ready (2.59 s here). Results are byte-identical
whichever path runs.

### CPU (AMD EPYC 7702, AVX2 path, no GPU)

| Workload | Before | After | Speedup | Throughput | RAM Before → After |
|---|---|---|---|---|---|
| 150 PDBs, 16 cores | 525.7 s | 1.33 s | **395×** | 0.29 → 113 structures/s | 293 MB per process → 334 MB whole batch |
| 150 PDBs, 1 core | 983.2 s (sum) | 20.0 s | **49×** | 0.15 → 7.5 structures/s | 293 MB → 115 MB |
| 1AON, 1 core | 77.1 s | 1.65 s | **47×** | — | 193 MB → 56 MB |
| 1AON, 16 cores | 77.1 s | 0.38 s | **203×** | — | 193 MB → 63 MB |
| 1JJ2 (98,543 atom records), 1 core | 510.6 s | 3.11 s | **164×** | — | 293 MB → 117 MB |
| 4HHB (haemoglobin), 1 core | 1.27 s | 0.10 s | **13×** | — | 27 MB → 4 MB |
| 1HSG (HIV protease), 1 core | 0.44 s | 0.03 s | **15×** | — | 16 MB → 2 MB |

The original tool is single-threaded, so it gains nothing from more cores on one
structure. One core oversubscribed with 8 threads (`taskset -c 0 --threads 8`)
runs the 150-PDB batch in 21.5 s.

### v0.2.0 vs v0.1.0 (AMD EPYC 7452, AVX2 path, CPU-only, median of 3 runs)

Changes in `v0.2.0`: single-pass PDB reader fast path for default runs,
zero-allocation fixed-point `atof`, L1-cached neighbor packing with per-atom
grid query hoisting and early-exit in ASA, open-addressed hash table cavity
stitching in Bowyer–Watson Delaunay, flat 2-pass CSR binning in Monte-Carlo
volume setup, hoisted box spans and empty-cell fast path in the C SIMD kernels
(unaligned loads only), zero-allocation PDB/PQR/mmCIF writers with capped
output-directory thread contention, and fixed nested thread oversubscription in
batch mode (`inner = max(1, threads / outer)`).

| Workload | v0.1.0 | v0.2.0 | Speedup | RAM v0.1.0 → v0.2.0 |
|---|---|---|---|---|
| 32-PDB batch (1ROB/1UBQ), 1 core | 1.08 s | 0.73 s | **1.48×** | 3.0 → 3.0 MiB |
| 32-PDB batch (1ROB/1UBQ), 8 cores | 2.28 s | 0.12 s | **19.0×** | 2.0 → 2.0 MiB |
| 32-PDB batch (1ROB/1UBQ), 16 cores | 1.13 s | 0.24 s | **4.71×** | 2.0 → 2.0 MiB |
| 32× tiled 1ROB (34,465 lines), 1 core compute | 651.7 ms | 463.3 ms | **1.41×** | 20.9 → 20.9 MiB |
| 32× tiled 1ROB (34,465 lines), 8 cores wall | 610.0 ms | 370.0 ms | **1.65×** | 24.7 → 24.8 MiB |
| 32× tiled 1ROB (34,465 lines), 16 cores wall | 750.0 ms | 340.0 ms | **2.21×** | 25.1 → 23.3 MiB |
| 1ROB, 1 core compute | 19.1 ms | 13.5 ms | **1.41×** | 3.0 → 2.0 MiB |
| 3PTB (mmCIF), 1 core compute | 31.2 ms | 24.9 ms | **1.25×** | 3.0 → 3.0 MiB |

Per-stage highlights on the 32× tiled 1ROB complex (1 core, median of 3):
PDB read 97.3 → 33.0 ms (**2.95×**), ASA 187.5 → 93.0 ms (**2.02×**),
alpha-sphere Delaunay 229.4 → 207.9 ms (**1.10×**), convex hull 10.1 → 9.2 ms
(**1.10×**), MC volume + binning 116.4 → 109.4 ms (**1.06×**; 1.36–1.46× at
8–16 cores). Outputs are byte-identical to `v0.1.0` across 1 and 16 threads.

## Parity

Checked on the 150-PDB cohort:

* **Compared with fpocket 4.0 after adding the missing `fflush` at its two qvoronoi call sites (item 1 below):** all
  150 structures give the same pocket count and the same top pocket. All 4,828
  pockets have identical score, druggability score and alpha-sphere count.
  96.4 % of pockets match every `_info.txt` field except volume.
* **Compared with the unmodified fpocket 4.0 binary:** 149/150 structures
  have the same top pocket (same residues), and top-pocket scores are
  identical in 139 of the 147 structures that have a pocket (druggability
  142/147). The mean best-match residue overlap of the top-5
  pockets is 0.999 (Jaccard). Pocket counts are equal in 135/150 structures,
  and 4,276 of 4,812 rank-aligned pockets match every field except volume.
  The pocket-count, top-pocket and score differences all disappear against
  the fixed build (item 1 below); the remaining field differences are item 2.
* **Volume:** fpocket seeds its Monte-Carlo volume from the clock, so it is not
  reproducible run to run. Two upstream runs differ by 1.6 % on average.
  fpocket-fast differs from upstream by the same 1.7 %, and is itself fully
  deterministic.
* **`-e b` (cityblock clustering):** the distance is clusterlib's
  `(|dx|+|dy|+|dz|)/3`, as in fpocket 4.0. Compared with the fixed fpocket 4.0
  build on 146 cohort PDBs plus 3HTB, all 147 structures give the same pocket
  count and the same top pocket. All 1,632 pockets have the same druggability
  score and alpha-sphere count. Score is identical in 1,623 of 1,632 pockets.
  The other 9 are giant merged pockets of 208 to 7,357 alpha spheres; their
  Scores differ by at most 0.10 (item 2 below). Four structures were not
  compared. 1JJ2 was skipped because upstream needs 510 s on it even with
  default options. On 1AON, 1HTO and 1KYO the `-e b` top pocket has 9,000 to
  20,000 spheres, and upstream did not finish within 15 minutes. This is
  covered by the integration test
  `cityblock_clustering_matches_upstream`.
* **Byte-identical output** between 1 and N threads, AVX-512, AVX2 and scalar
  paths, CPU and GPU, and the CUDA 13 and CUDA 12 libraries.

Known differences, all traced to upstream behaviour:

1. **Upstream drops part of the Voronoi output.** fpocket 4.0 reads the qvoronoi
   result file before the writing stream is flushed. The last ≤ 4 KB of
   tetrahedra (usually ~1 % of alpha spheres in small proteins) are silently
   lost, which can split, merge or remove a small pocket. fpocket-fast always
   uses the complete tessellation. This accounts for every top-pocket and score
   difference against the unmodified binary (e.g. 4DFR).
2. **Qhull's internal ordering cannot be reproduced.** It decides the order of
   vertices in output files and which pocket last writes a few per-atom fields
   (`_out.pdb` occupancy/B columns). It also decides the summation order of
   surface areas (last-digit differences), the residue-composition scores of
   pockets that touch two chains with the same residue number, and the order of
   `name_chain_1/2` and `num_res_chain_1/2` in `-d` output (23/234 rows in the
   verification cohort have chains A and B swapped with identical values). In
   default mode, scores and druggability scores do not depend on any of these.
   With `-e b`, pockets can grow to thousands of alpha spheres. The alpha-sphere
   density is a single-precision sum over every pair of spheres, and the order
   of that sum follows the vertex order. Score therefore can change in its
   last digits (by at most 0.10, on a 7,357-sphere pocket). Druggability
   scores are not affected. With `-r <ligand>` (explicit ligand mode),
   upstream keeps a sphere if `dist(ligand, centre) <= dist(centre, nb[0])`,
   so surface-atom floating-point ties depend on qhull's neighbour order
   whereas fpocket-fast sorts neighbours by atom index; in 4/47 verified
   metal-porphyrin runs (`1HHO` HEM and `5KIR` COH, both chains) this changes
   pocket alpha-sphere membership (e.g. `1HHO -r 147:HEM:B`: 26 vs 41 spheres,
   Score `-0.341` vs `-0.348`).
3. mmCIF files that the upstream mmCIF reader fails on (it crashed on e.g.
   4HHB/2RH1 here) are read by fpocket-fast.
4. Short option `-A` is absent from upstream fpocket 4.0's `getopt` string,
   so fpocket 4.0 silently ignores `-A N` and runs with the default (3).
   fpocket-fast matches this behaviour; pass `--number_apol_asph_pocket N`
   to set `min_apol_neigh`.

Not implemented: `-x` energy grids and `-y` Amber topologies (a warning is
printed and the option is ignored), clustering methods other than single
linkage (`-C s`, the default), and `-e` distances other than euclidean
(`e`, the default) and cityblock (`b`); for those a warning is printed and
euclidean is used.

## Drop-In Usage

```bash
# exactly like fpocket
fpocket-fast -f protein.pdb
fpocket-fast -f protein.cif -m 3.4 -M 6.2 -i 15 -D 2.4
fpocket-fast -f protein.pdb -d > descriptors.txt          # descriptor table on stdout
fpocket-fast -f complex.pdb -r 1224:PU8:A                 # pocket around an explicit ligand

# or keep the old command name
ln -s /path/to/dist/wrappers/fpocket ~/bin/fpocket
fpocket -f protein.pdb

# batch: list file or a directory of .pdb/.cif files
fpocket-fast -F structures.txt --threads 32
fpocket-fast -f structures_dir/

# backends
fpocket-fast -f protein.pdb --device cpu        # never touch a GPU
fpocket-fast -f protein.pdb --device cuda       # require a GPU (exit 2 if unusable)
CUDA_VISIBLE_DEVICES="" fpocket-fast -f protein.pdb   # CPU fallback
fpocket-fast --info                             # SIMD path, threads, GPU found
```

All fpocket 4.0 options are accepted: `-f -F -m -M -i -p -D -C -e -v -d -x
-y -l -r -c -k -a -w`, with the same long forms (including
`--number_apol_asph_pocket`; short `-A` is ignored to match upstream fpocket 4.0's
`getopt` string). `-s`/`-n` are accepted and
ignored, as in fpocket 4.0 where they do not exist. Additional options:
`--threads N` (default: all CPUs the process may use), `--device
auto|cuda|cpu`, `--info`.

Environment: `FPOCKET_FAST_CUDA=cu12|cu13` pins the CUDA library,
`FPOCKET_FAST_LIB_DIR` adds a library search directory, `FPOCKET_FAST_SIMD=scalar|avx2|avx512`
caps the SIMD path, and `FPOCKET_FAST_PROFILE=1` prints per-stage timings.

## Requirements & Build

* Runtime: x86-64 Linux with glibc. The binary links only `libc`, `libm` and
  `libgcc_s`. GPU use additionally needs an NVIDIA driver: CUDA 13 libraries
  for drivers ≥ 580, CUDA 12 for drivers ≥ 525. The CUDA runtime is linked
  statically into the two optional `.so` files.
* Build: stable Rust (tested with 1.94) and a C compiler (`cargo build --release`). No crates are
  downloaded. The CUDA libraries need `nvcc` from CUDA 13 and CUDA 12
  (`scripts/build_cuda.sh <dir>`, or set `CUDA13_HOME` / `CUDA12_HOME`).
* `scripts/stage_dist.sh <dir>` builds and stages a relocatable release:
  `bin/`, `lib/`, `include/`, `wrappers/`, `LICENSE`, `README.md`, `SHA256SUMS`.
* `cargo test --release` runs unit tests and end-to-end checks against
  reference fpocket output for public PDB/mmCIF entries (`tests/data`).
* `scripts/parity.py <reference_root> <new_root>` compares two output trees.
