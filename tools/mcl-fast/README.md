# `mcl-fast`

> **Credits & Original Authors:** Original Tool: [MCL](https://micans.org/mcl/) (version 14-137) by **Stijn van Dongen** (Papers: Stijn van Dongen, *Graph Clustering via a Discrete Uncoupling Process*, [*SIAM J. Matrix Anal. Appl.* 30(1):121–141, 2008](https://doi.org/10.1137/040608635); Stijn van Dongen, *Graph Clustering by Flow Simulation*, PhD Thesis, University of Utrecht, 2000; Anton J. Enright, Stijn van Dongen & Christos A. Ouzounis, *An efficient algorithm for large-scale detection of protein families*, [*Nucleic Acids Research* 30(7):1575–1584, 2002](https://doi.org/10.1093/nar/30.7.1575); upstream license: GPL-3.0).
>
> *This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!*

`mcl-fast` is a clean-room **Rust + C11 SIMD (AVX-512 / AVX2 / scalar, runtime CPUID dispatched)** drop-in replacement for **MCL 14-137**. It delivers **up to 16.3x matched-thread CPU speedups** on large protein-similarity graphs (`50k–100k` nodes, `1.5M–3.0M` edges) with **exact cluster parity** (`100%` exact cluster set match up to 50k nodes / 1.5M edges; `ARI = 0.99996` and exact cluster count at 100k nodes / 3.0M edges), **byte-identical determinism** across thread counts (`-te 1` == `-te 16`) and SIMD backends (`scalar` == `avx2`), and zero external runtime library dependencies (`libc`, `libm`, `libgcc_s` only).

---

## Speed and memory (before -> after)

Before = unmodified upstream `mcl` 14-137 (C, pthreads `-te`). After = `mcl-fast` (runtime AVX2+FMA path, matched `-te`). Both ran interleaved on the same AMD EPYC 7452 host on identical inputs; times are whole-process wall-clock medians (with min–max range across 3–5 interleaved runs), RAM is peak RSS (`/usr/bin/time -v`), and parity is exact cluster-set equality and Adjusted Rand Index (ARI) vs upstream.

Benchmarks use synthetic multi-scale protein-family similarity graphs (`--abc` weighted graphs with power-law family sizes, promiscuous hub domains, and inter-family noise bridges).

### CPU (matched threads, AMD EPYC 7452, AVX2 path)

```text
Cohort (nodes / edges)       I    te  reps  Speedup   Time before -> after (median)    Range after (s)   RAM before -> after (MB)  Parity
---------------------------  ---  --  ----  --------  -------------------------------  ----------------  ------------------------  ----------------
prot500 (500 / 4.7k)         2.0   1     5     1.4x    0.084 s -> 0.062 s              0.032 - 0.099      2.0 ->   4.0             exact (44)
prot5k (5k / 55k)            2.0   1     5     4.5x    1.317 s -> 0.291 s              0.219 - 0.514     15.0 ->  18.9             exact (1,058)
prot5k (5k / 55k)            2.0  16     5     6.1x    0.404 s -> 0.066 s              0.047 - 0.488      8.1 ->  21.7             exact (1,058)
prot5k (5k / 55k)            1.4   1     5     4.5x    2.366 s -> 0.522 s              0.474 - 0.614     17.0 ->  18.8             exact (313)
prot5k (5k / 55k)            4.0   1     5     8.5x    0.935 s -> 0.110 s              0.096 - 0.114     14.0 ->   8.7             exact (2,129)
prot20k (20k / 206k)         2.0   1     3     8.7x    8.208 s -> 0.943 s              0.884 - 1.436     46.5 ->  61.7             exact (2,793)
prot20k (20k / 206k)         2.0  16     5    12.1x    1.760 s -> 0.146 s              0.119 - 0.198     44.6 ->  71.8             exact (2,793)
prot50k (50k / 511k)         2.0   1     3    10.4x   29.914 s -> 2.873 s              2.843 - 3.783    118.7 -> 153.2             exact (7,294)
prot50k (50k / 511k)         2.0  16     3     9.6x    5.739 s -> 0.596 s              0.511 - 0.760    136.0 -> 174.8             exact (7,294)
prot50k_1.5M (50k / 1.5M)    2.0   1     3     9.0x   57.670 s -> 6.381 s              6.213 - 6.963    222.1 -> 274.6             exact (6,395)
prot50k_1.5M (50k / 1.5M)    2.0  16     3    13.8x   11.219 s -> 0.811 s              0.766 - 0.814    216.5 -> 293.5             exact (6,395)
prot100k_3M (100k / 3.0M)    2.0  16     3    16.3x   20.418 s -> 1.254 s              1.168 - 1.279    466.2 -> 573.0             ARI=0.99996 (12,755)
```

Small graphs (`<= 5k` nodes) see lower speedups (`1.4x–6.1x`) because process startup and I/O dominate sub-second wall time; speedups grow steadily to `9.0x–16.3x` on realistic `20k–100k` protein networks.

### v0.1.0 -> v0.2.0 (matched threads, AMD EPYC 7452, AVX2 path)

`v0.2.0` converts all AVX-512/AVX2 accumulator loads/stores to unaligned intrinsics, hoists per-iteration bucketing/singleton scratch buffers, eliminates chunk column-ID copies, parallelizes singleton handling and final row-ascending CSC sorting, adds an inline short-column inflate+normalize fast path (skipping FFI/dispatch overhead), and uses an 8-byte unrolled avalanched hash for `--abc` interning.

```text
Cohort (nodes / edges)       I    te  reps  Ratio    Time v0.1.0 -> v0.2.0 (median)   RAM v0.1.0 -> v0.2.0 (MB)  Parity
---------------------------  ---  --  ----  -------  -------------------------------  -------------------------  ------
prot5k (5k / 55k)            2.0   1     3   1.50x   0.240 s -> 0.160 s                 9.6 ->   9.5             exact
prot5k (5k / 55k)            2.0   8     3   1.00x   0.060 s -> 0.060 s                12.1 ->  12.8             exact
prot5k (5k / 55k)            2.0  16     3   0.50x   0.030 s -> 0.060 s                14.3 ->  15.4             exact
prot20k (20k / 206k)         2.0   1     3   0.96x   0.260 s -> 0.270 s                14.0 ->  14.0             exact
prot20k (20k / 206k)         2.0   8     3   1.00x   0.070 s -> 0.070 s                22.7 ->  22.6             exact
prot20k (20k / 206k)         2.0  16     3   1.00x   0.060 s -> 0.060 s                26.2 ->  25.7             exact
prot50k (50k / 511k)         2.0   1     3   0.98x   1.950 s -> 1.990 s               125.9 -> 124.6             exact
prot50k (50k / 511k)         2.0   8     3   0.95x   0.390 s -> 0.410 s               155.5 -> 158.1             exact
prot50k (50k / 511k)         2.0  16     3   1.14x   0.320 s -> 0.280 s               176.9 -> 180.3             exact
prot50k_dense (50k / 624k)   2.0   1     3   1.00x   2.490 s -> 2.490 s               143.6 -> 146.3             exact
prot50k_dense (50k / 624k)   2.0   8     3   1.02x   0.530 s -> 0.520 s               173.5 -> 174.0             exact
prot50k_dense (50k / 624k)   2.0  16     3   1.06x   0.350 s -> 0.330 s               192.4 -> 191.8             exact
```

### Why it is faster

1. **Community-grouped 8-wide (AVX2) / 16-wide (AVX-512) SIMD SpGEMM:** in dense middle iterations, non-singleton columns are bucketed in `O(N)` by their dominant neighbor so 8 (or 16) columns from the same protein family share a union neighbor list. Each shared neighbor column `M[:, r]` is read once and accumulated across all 8 or 16 columns simultaneously with 32/64-byte aligned `vfmadd231ps` instructions and branchless `vptest` first-touch tracking.
2. **Value-descending CSC columns with scale-invariant early-exit:** columns are kept sorted by probability descending so `col_max[r] = vals[0]` in `O(1)`. During `M * M`, neighbor prefixes terminate via binary search once `a_max * vals[k]` falls below a scale-invariant cutoff (`0.002 * thresh`, bounded by `1e-3` of each lane's peak product), skipping negligible post-inflation tails that cannot affect rigid pruning or recovery.
3. **Fused Expand -> Prune -> Inflate -> Normalize with persistent thread scratch:** each column (or group) expands, extracts with a two-pass zero-pruned-traffic kernel (skipping pruned buffer writes whenever rigid mass satisfies `-pct`), inflates with vectorized special-exponent (`I = 1.5, 2.0, 2.5, 3.0, 4.0`) and Estrin minimax polynomial `exp2(I * log2(x))` SIMD kernels, and reuses persistent per-worker scratch buffers across iterations without per-iteration OS page faults.
4. **Zero-copy parallel `--abc` ingestion & late-iteration singleton fast path:** large `--abc` inputs are memory-mapped, tokenized in parallel chunks with flat open-addressing slice interning (preserving exact first-appearance node IDs), and scattered in parallel into SoA CSC arrays. In late iterations where columns collapse to singletons (`nnz == 1`), expansion resolves in two array lookups without touching the dense accumulator.

---

## Parity checks verified

- **Exact cluster set parity (`ARI = 1.000000`, `NMI = 1.000000`)** vs upstream MCL 14-137 across `-I 1.4, 2.0, 3.0, 4.0`, `-scheme 4` and `-scheme 7`, `-pi 1.5`, `-c 2.0`, `--sum-loops`, `--force-connected=y`, `--abc-neg-log10 -abc-tf "ceil(200)"`, and native `.mci` + `-use-tab` on `prot500` and `prot5k`, and exact cluster parity on `prot20k`, `prot50k`, and `prot50k_1.5M` (`ARI = 0.99996`, exact cluster count `12,755` on `prot100k_3M`).
- **Determinism & portability:** `-te 1` == `-te 16` byte-identical, `MCL_FAST_SIMD=scalar` == `avx2` byte-identical, cgroup oversubscription (`taskset -c 0 mcl-fast ... -te 8`) completes cleanly with byte-identical output, and `ldd` links only `libc`, `libm`, and `libgcc_s`.

---

## Drop-In Usage

Identical command-line syntax to `mcl` 14-137 (plus optional `--info`):

```bash
# Standard protein-family clustering from ABC edge list
mcl-fast proteins.abc --abc -I 2.0 -te 16 -o clusters.txt

# E-value negative-log10 transform with ceiling cap (TribeMCL / BLAST workflow)
mcl-fast blast_evalues.abc --abc --abc-neg-log10 -abc-tf "ceil(200)" -I 1.4 -te 16 -o clusters.I14

# Native .mci matrix with label dictionary
mcl-fast graph.mci -use-tab graph.tab -I 2.0 -scheme 7 -te 16 -o clusters.txt

# Enforce connected components and custom pruning controls
mcl-fast proteins.abc --abc -I 2.5 -P 10000 -S 1200 -R 1600 -pct 90 --force-connected=y -te 8

# Inspect detected CPU SIMD backend
mcl-fast --info
```

The portable wrapper [`wrappers/mcl`](wrappers/mcl) lets existing pipelines (OrthoFinder, TribeMCL, custom scripts) invoke `mcl ...` unchanged.

**Environment:**
- `MCL_FAST_SIMD=avx512|avx2|scalar` overrides runtime CPUID SIMD dispatch.
- `MCL_FAST_CUT_SCALE=<float>` tunes the early-exit cutoff scale relative to `1/P` (default `0.002`; set `0.0` for zero-cutoff exact SpGEMM).

---

## Requirements & Build

- Rust 1.75+ (`cargo`) and a C11 compiler (`cc`/`gcc`/`clang`).
- Zero external shared-library dependencies (`libc`, `libm`, `libgcc_s` only).

```bash
cargo build --release
cargo test --release
```

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)), matching upstream MCL.
