# `clustalo-fast`

> **Credits & Original Authors:** Original Tool: [Clustal Omega](http://www.clustal.org/omega/) (v1.2.4) by **Fabian Sievers, Andreas Wilm, David Dineen, Toby J. Gibson, Kevin Karplus, Weizhong Li, Rodrigo Lopez, Hamish McWilliam, Michael Remmert, Johannes Söding, Julie D. Thompson and Desmond G. Higgins** (Paper: [*Molecular Systems Biology* 7:539, 2011](https://doi.org/10.1038/msb.2011.75), upstream license: GPL-2.0). Clustal Omega bundles HHalign (Söding, [*Bioinformatics* 2005](https://doi.org/10.1093/bioinformatics/bti125)), the k-means++ code of Arthur & Vassilvitskii, and mBed (Blackshields et al., [*Algorithms Mol Biol* 2010](https://doi.org/10.1186/1748-7188-5-21)).
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

`clustalo-fast` is a from-scratch **Rust + SIMD (AVX-512 / AVX2, runtime-dispatched) + optional CUDA 13/12** reimplementation of the Clustal Omega 1.2.4 protein alignment pipeline: k-tuple distances, mBed seed embedding, bisecting k-means, UPGMA guide tree, and HHalign profile-profile (MAC) progressive alignment. It produces **byte-for-byte the same alignment files** as `clustalo` 1.2.4 on every tested input, in every output format, at every thread count and on every SIMD/GPU backend.

---

## Speed and memory (before -> after)

Before = untouched upstream `clustalo` 1.2.4 (official static x86-64 binary). After = `clustalo-fast`. Both run on the same machine with the same inputs; times are wall-clock for the whole process (file in -> file out). Parity = MD5 of the output file compared with upstream's.

Cohorts: `hemo*` = Pfam hemopexin-domain sequences (~45 aa), `adeno242` = adenovirus fiber knob domains (~171 aa), `lrr*` = short leucine-rich-repeat segments (~22 aa), `long*` = synthetic ~505-aa protein family (stress test for long sequences).

### CPU (matched, AMD EPYC 7452, 128 threads available, AVX2 path)

Both upstream `clustalo` 1.2.4 and `clustalo-fast` run with `--threads 16` on the same host with default OpenMP settings (best of 3 interleaved runs; upstream `--threads 16` is faster than `--threads 1` on all 7 cohorts).

```text
Cohort (seqs x avg len)  Mode             Speedup (16t vs 16t)  Time before -> after (16t -> 16t)   Fast 1t   RAM before -> after (16t)   Parity
-----------------------  ---------------  --------------------  ----------------------------------  --------  --------------------------  -------------------
adeno242  (242 x 171)    CPU 16 threads   11.1x                 1.22 s   -> 0.11 s                  0.77 s    6.0 MB  -> 5.1 MB           identical (MD5)
hemo1000  (1000 x 45)    CPU 16 threads   11.0x                 2.32 s   -> 0.21 s                  1.07 s    15 MB   -> 12 MB            identical (MD5)
lrr2000   (2000 x 22)    CPU 16 threads   10.5x                 2.83 s   -> 0.27 s                  1.52 s    34 MB   -> 47 MB            identical (MD5)
hemo4188  (4188 x 45)    CPU 16 threads   10.2x                 11.09 s  -> 1.09 s                  6.15 s    66 MB   -> 121 MB           identical (MD5)
lrr10000  (10000 x 22)   CPU 16 threads   10.2x                 25.49 s  -> 2.50 s                  15.38 s   159 MB  -> 370 MB           identical (MD5)
long1000  (1000 x 506)   CPU 16 threads   27.2x                 88.46 s  -> 3.25 s                  37.20 s   210 MB  -> 202 MB           identical (MD5)
long5000  (5000 x 505)   CPU 16 threads   28.3x                 439.46 s -> 15.53 s                 220.1 s   350 MB  -> 302 MB           identical (MD5)
```

Matched `--threads 16` speedups span **10.2x to 28.3x** across the 7 cohorts (single-threaded `--threads 1` vs `--threads 1`: **2.4x / 2.2x / 2.2x / 2.1x / 2.0x / 3.2x / 3.1x**).

### `v0.1.0` -> `v0.2.0` optimization pass (AMD EPYC 7452, AVX2, `--device cpu`)

Measured on an AMD EPYC 7452 (AVX2) CPU node with synthetic 4-subfamily protein benchmarks (250–500 sequences, 250–450 aa). Every output is byte-identical to `v0.1.0` (and `1t == 16t` exact).

```text
Cohort (seqs x avg len)   Threads   Speedup   v0.1.0 -> v0.2.0   RSS v0.1.0 -> v0.2.0   Parity
------------------------  --------  --------  -----------------  ---------------------  -------
prot250_250 (250 x 250)   1t        1.96x     4.54 s -> 2.32 s   6.0 MB -> 6.0 MB       EXACT
prot250_250 (250 x 250)   8t        1.81x     0.76 s -> 0.42 s   9.0 MB -> 10.0 MB      EXACT
prot250_250 (250 x 250)   16t       1.80x     0.63 s -> 0.35 s   10.0 MB -> 10.0 MB     EXACT
prot500_250 (500 x 250)   1t        1.70x     7.32 s -> 4.31 s   7.8 MB -> 7.7 MB       EXACT
prot500_250 (500 x 250)   8t        1.63x     1.11 s -> 0.68 s   15.5 MB -> 17.5 MB     EXACT
prot500_250 (500 x 250)   16t       1.43x     0.77 s -> 0.54 s   22.2 MB -> 26.2 MB     EXACT
prot500_450 (500 x 450)   1t        2.01x     23.05 s -> 11.46 s 13.6 MB -> 12.2 MB     EXACT
prot500_450 (500 x 450)   8t        1.88x     3.16 s -> 1.68 s   34.3 MB -> 37.8 MB     EXACT
prot500_450 (500 x 450)   16t       1.73x     1.89 s -> 1.09 s   55.0 MB -> 62.1 MB     EXACT
```

Key `v0.2.0` changes (all bit-exact, zero aligned ZMM ops, 0 `libcuda` loads under `--device cpu`):
- **HHalign `run_tasks` deduplication (`src/hmm.rs`):** memoizes identical active-member slices within each `m_state`/`d_state`/`i_state` call, cutting `prot500_450` tasks from **137,206 -> 71,242** (`1.93x`).
- **Local weights & Neff (`src/ftw.rs`):** thread-local reusable `FtWork` scratch buffers, single-pass column-major `xs` (drops `xr` transpose and unused `valid` array), skips all-gap columns (`naa == 0`), `m == 1` O(L) fast path, and 8-column interleaved branchless Neff accumulation (`task neff`: **8.60 s -> 2.86 s**, `3.01x`; `task gather`: **6.09 s -> 2.42 s**, `2.52x`; `task weights`: **2.39 s -> 1.06 s**, `2.26x`).
- **MAC Forward/Backward (`src/align.rs`):** thread-local `AlignWork` buffers, removes per-row `gd.clone()`/`im.clone()`, and iterates only over the active `jmin..=jmax` band (`forward`: **1.32 s -> 0.85 s**, `1.54x`).
- **k-tuple & profiling (`src/ktuple.rs`, `src/lib.rs`):** stack-allocated `slope_ranges` window buffer (no per-pair `Vec` alloc) and `CLUSTALO_FAST_PROFILE`-gated timers/atomics.

### GPU

Matched on one node: NVIDIA GeForce RTX 3070 Ti (8 GB) + 16-core Intel Xeon E5-2687W v2 (2013, AVX without AVX2, so the CPU side of `clustalo-fast` runs its scalar path here). Upstream `--threads 16` (default OpenMP settings) vs `clustalo-fast --device cuda --threads 16` (CU13 library) on the same node.

```text
Cohort (seqs x avg len)  Mode                    Speedup   Time before -> after   RAM before -> after   VRAM peak   Parity (CU13 / CU12 / CPU)
-----------------------  ----------------------  --------  ---------------------  --------------------  ----------  --------------------------
hemo1000  (1000 x 45)    GPU RTX 3070 Ti, 16t     4.6x     2.35 s  -> 0.51 s      18 MB  -> 122 MB      9.0 MiB     identical / identical / identical
hemo4188  (4188 x 45)    GPU RTX 3070 Ti, 16t     7.3x     11.36 s -> 1.56 s      71 MB  -> 273 MB      20.2 MiB    identical / identical / identical
long1000  (1000 x 506)   GPU RTX 3070 Ti, 16t    15.2x     85.27 s -> 5.60 s      212 MB -> 310 MB      11.9 MiB    identical / identical / identical
```

On the same RTX 3070 Ti node, `clustalo-fast` also passed byte-identical CU13, CU12, and CPU parity on `adeno242` (0.37 s, 7.4 MiB VRAM), `lrr2000` (0.63 s, 13.0 MiB), `lrr10000` (3.65 s, 43.8 MiB), and `long5000` (25.31 s, 34.4 MiB). With the GPU disabled (`CUDA_VISIBLE_DEVICES=""`, scalar CPU path) on the same node, `clustalo-fast` takes 0.33 s / 1.76 s / 5.29 s on `hemo1000` / `hemo4188` / `long1000` (0.16 / 0.54 / 4.49 / 26.75 s on `adeno242` / `lrr2000` / `lrr10000` / `long5000`), so the GPU mainly accelerates the large k-tuple distance matrices while adding ~100 MB of host RAM for the CUDA context.

**What the GPU does:** the CUDA backend computes the k-tuple pair distances (mBed seed distances and the within-cluster distance matrices) — one warp per sequence pair, bit-identical to the CPU path. The bisecting k-means and the HHalign progressive alignment stay on the CPU threads. So on a GPU node most of the speedup comes from the CPU engine, and `--device auto` (default) gives the same output whether or not a GPU is present. The k-tuple kernel keeps each pair's diagonal counts in shared memory, so a distance batch containing a very long sequence (needs about 24 bytes of shared memory per residue of the batch's longest sequence: beyond ~2,700 residues on sm_75, ~4,200 on sm_86/89, ~6,900 on sm_80, ~9,400 on sm_90) is computed on the CPU path instead, even under `--device cuda` (a one-line notice is printed); the output is unchanged.

### Parity checks that were run

- 10 cohorts (2 to 10,000 sequences, 22 to 506 aa): output MD5 identical to upstream for every one.
- Thread counts 1, 7, 8, 16 and 8 threads pinned to one core: identical.
- SIMD paths AVX-512, AVX2 and scalar: identical.
- CUDA 13 library, CUDA 12 library and CPU-only: identical.
- All output formats (`fasta/a2m`, `clustal` incl. `--resno` and `--wrap`, `msf`, `phylip`, `selex`, `stockholm`, `vienna`) and `--output-order=tree-order`: identical (70 format cases; the MSF date line is the only masked line).
- Determinism note: upstream `clustalo` 1.2.4 accumulates `float` weights (`wi[k]`) and `Neff[i]` using `#pragma omp atomic` in `hhalignment-C.h`, so on inputs with near-tied MAC posterior scores upstream's own `--threads > 1` runs can vary by thread schedule. `clustalo-fast` preserves upstream's exact ascending `--threads 1` reduction order at all thread counts and SIMD/GPU backends, matching upstream `--threads 1` deterministically.

---

## Drop-In Usage

Same command line as `clustalo` 1.2.4 (both `--opt value` and `--opt=value` work):

```bash
# Align a protein FASTA file (uses the GPU when available, else AVX-512/AVX2/scalar CPU)
clustalo-fast -i input.fa -o aligned.fa --threads 16

# Clustal format with residue numbers, 80 columns, guide-tree order, overwrite the output
clustalo-fast -i input.fa -o aligned.aln --outfmt=clu --resno --wrap=80 --output-order=tree-order --force

# Re-align an existing alignment from scratch, write the guide tree too
clustalo-fast -i old_alignment.fa --dealign -o new.fa --guidetree-out=tree.dnd

# Read from stdin, write to stdout, verbose
cat input.fa | clustalo-fast -i - -v > aligned.fa

# Force CPU or GPU, show detected SIMD level / CUDA device
clustalo-fast --info
clustalo-fast --device cpu -i input.fa -o aligned.fa
```

The `wrappers/clustalo` script lets existing pipelines call `clustalo ...` unchanged: put it on `PATH` (it finds `../bin/clustalo-fast` next to itself).

Supported options: `-i/--in/--infile`, `-o/--out/--outfile`, `--outfmt`, `--infmt` (fasta/a2m/vienna input), `--wrap`, `--resno/--residuenumber`, `--output-order`, `--dealign`, `--full`, `--full-iter`, `--cluster-size`, `--guidetree-out`, `--auto` (for `>= 1000` sequences, enabling mBed and `--iter 0` as in upstream), `--use-kimura` (accepted as a no-op on unaligned `--iter 0` inputs, matching upstream), `-t/--seqtype Protein`, `--threads`, `--maxnumseq`, `--maxseqlen`, `--force`, `-v`, `-l/--log`, `--version`, `-h/--help`, plus `--device auto|cuda|cpu` and `--info`.

**Not supported (exits with an error instead of silently doing something different):** `--iter`/`--iterations` > 0 (HMM and guide-tree iteration; `--max-guidetree-iterations` and `--max-hmm-iterations` are accepted but only matter with `--iter`), `--auto` with `< 1000` sequences (upstream enables `--iter 1`), `--use-kimura` on aligned or iterated inputs (neither aligned-input mode nor `--iter > 0` is supported), profile-profile alignment (`--profile1/--profile2`), `--hmm-in`, `--distmat-in/--distmat-out`, `--guidetree-in`, DNA/RNA input, and non-FASTA input formats.

Environment: `CUDA_VISIBLE_DEVICES=""` forces the CPU path; `CLUSTALO_FAST_SIMD=avx512|avx2|scalar` pins the SIMD level; `CLUSTALO_FAST_CUDA_SO=/path/lib.so` picks a specific CUDA library.

---

## How it gets the speed without changing the answer

Every floating-point reduction keeps upstream's operation order (no FMA contraction, no reassociation), so all speedups come from doing the same arithmetic with less waste:

- **k-tuple distances:** CSR k-tuple occurrence lists, SIMD diagonal counting, partial quick-select instead of a full sort of diagonals, and pairs computed in parallel (or on the GPU).
- **Bisecting k-means:** splits of one tree level run in parallel (each split gets the shared `rand()` stream advanced to exactly where the sequential code would be); the k=2 node test packs its four reductions into the four lanes of one AVX2 register.
- **HHalign profile building:** the redundancy filter caches per-pair (difference, coverage) counts across its threshold passes instead of recomputing them, and tests candidates in parallel; column weights and Neff use exact SIMD kernels.
- **Forward/Backward/MAC:** SIMD inner loops over the template profile.
- **Progressive alignment:** each merge starts as soon as both children are done (no level barriers).

---

## Requirements & Build

- Linux x86-64. The binary links only `libc`, `libm`, `libgcc_s`; the CUDA libraries are loaded at run time with `dlopen` and link only `libc` (CUDA runtime linked statically). An NVIDIA driver is needed only for the GPU path.
- CUDA libraries: `libclustalo_cuda.so` (CUDA 13: sm_75, 80, 86, 89, 90, 120 + compute_120 PTX) and `libclustalo_cuda_cu12.so` (CUDA 12: sm_75 to sm_90 + compute_90 PTX). The CUDA 13 one is tried first.

```bash
scripts/build_release.sh              # CLI: target/release/clustalo-fast (no -march=native; SIMD picked at run time;
                                      # plain `cargo build --release` works too, this also strips local paths)
cargo test --release                  # unit + CLI parity tests
scripts/build_cuda.sh <out_dir>       # both CUDA libraries (needs CUDA 13 and CUDA 12 toolkits)
```

Put the `.so` files next to the binary, or in `../lib` relative to it.

## License

GPL-2.0-or-later, same as Clustal Omega (see `LICENSE`).
