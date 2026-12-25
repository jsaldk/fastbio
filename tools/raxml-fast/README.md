# raxml-fast

> **Original Tool:** [RAxML 8.2.12](https://github.com/stamatak/standard-RAxML) (Randomized Axelerated Maximum Likelihood)  
> **Original Authors:** Alexandros Stamatakis, Andre Aberer, Simon Berger, Alexey Kozlov, Kassian Kobert, David Dao, Sarah Lutteropp, Nick Pattengale, Wayne Pfeiffer, Akifumi S. Tanabe, and Charlie Taylor  
> **Original Paper:** Stamatakis, A. (2014). *RAxML version 8: a tool for phylogenetic analysis and post-analysis of large phylogenies.* Bioinformatics 30(9): 1312–1313. [doi:10.1093/bioinformatics/btu033](https://doi.org/10.1093/bioinformatics/btu033) (and Stamatakis et al. 2008, *Systematic Biology* 57(5): 758–771)  
> **Upstream License:** GNU GPL-3.0 | **raxml-fast License:** MIT (clean-room reimplementation)  
>
> *This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original RAxML authors. Please cite their papers!*

`raxml-fast` is a clean-room, pure-Rust (`std`-only, zero external crates) + C11 AVX-512/AVX2/scalar SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **RAxML 8.2.12** for maximum-likelihood phylogenetic tree inference and rapid bootstrapping.

By default (`--device cpu`), `raxml-fast` runs purely on CPU with **0 MiB VRAM** and **zero CUDA/NVIDIA shared-library loading**. Passing `--device gpu` (or `--gpu 1` / `--device auto`) dynamically loads `libraxml_fast_cuda.so` (CUDA 13) or `libraxml_fast_cuda_cu12.so` (CUDA 12) for batched GPU pruning, zero-Z fused SPR screening, and lockstep multi-replicate bootstrap inference — producing **100% byte-exact identical** output trees, bootstraps, and bipartitions across CPU (`1t`, `16t`, scalar, AVX2, AVX-512) and GPU (CUDA 13 and CUDA 12).

---

## What's New in v0.2.0

- **Work-Aware Thread Pool (`run_indexed_min`):** Caps active worker threads based on workload granularity so small DNA/AA dispatches avoid condvar barrier overhead (eliminating the `-T 16` regression on medium DNA alignments: `1.812s -> 1.512s`, **1.20×** faster on `50×2000 GTRGAMMA -T 16`).
- **Reusable Per-Thread `WorkerScratch`:** Eliminates per-node and per-candidate heap allocations (`p1`/`p2`, tip tables, SPR midpoint CLVs, spectral `Z`, and chunk reduction buffers) across CLV evaluation, NNI, lazy SPR screening, and parallel level sweeps.
- **AVX-512 / AVX2 Kernel Hygiene:** Added `s += 4` register tiling for `S = 20` in `raxml_spr_screen_avx512` and guarded derivative stores in `raxml_spec_eval_{avx2,avx512}` when `compute_derivs == 0`. Strictly unaligned ZMM loads/stores (`_mm512_loadu_pd` / `_mm512_storeu_pd`) everywhere and zero `libcuda` loads in default CPU mode.

### v0.1.0 -> v0.2.0 CPU Before/After (Exact SHA-256 Parity)

```text
Workload                        v0.1.0    v0.2.0    Speedup   RSS (v0.1.0 -> v0.2.0)   Parity
------------------------------  --------  --------  --------  -----------------------  ------
-f d  DNA  50x2000   -T 1        1.772s    1.723s     1.03x    38.0 ->  38.0 MiB       EXACT
-f d  DNA  50x2000   -T 8        1.545s    1.499s     1.03x    38.0 ->  38.0 MiB       EXACT
-f d  DNA  50x2000   -T 16       1.812s    1.512s     1.20x    37.7 ->  37.7 MiB       EXACT
-f d  DNA 100x2000   -T 16       4.534s    4.496s     1.01x    79.6 ->  79.6 MiB       EXACT
-f d  AA   50x1000   -T 1        6.986s    6.871s     1.02x    94.8 ->  94.8 MiB       EXACT
-f d  AA   50x1000   -T 16       2.926s    2.895s     1.01x    92.7 ->  93.5 MiB       EXACT
```

---

## Performance & Memory Summary (vs RAxML 8.2.12 `raxmlHPC-PTHREADS-AVX`)

Benchmarked on simulated phylogenies (`50×2000` and `100×2000` DNA `GTRGAMMA`; `30×600`, `50×1000`, and `100×1500` Protein `PROTGAMMALG`), comparing stock `raxmlHPC-PTHREADS-AVX -T 16` against `raxml-fast` in **CPU (default, `-T 16`, 0 MiB VRAM)** and **GPU (opt-in `--device gpu`, NVIDIA H100 shard)** modes:

```text
Workload                        Mode              Speedup   Time (Stock -> Fast)    RAM / VRAM (Stock -> Fast)     Parity vs Stock 8.2.12
------------------------------  ----------------  -------   ---------------------   -----------------------------  ---------------------------------
-f d  DNA  50x2000  GTRGAMMA    CPU 16t (default)   3.6x     5.242s ->   1.443s      6.0 MiB ->  37.7 MiB / 0 MiB  RF=0 (47/47), dlnL=+0.0024
-f d  DNA 100x2000  GTRGAMMA    CPU 16t (default)   4.4x    14.912s ->   3.386s     24.0 MiB ->  79.6 MiB / 0 MiB  RF=0 (97/97), dlnL=+0.0051
-f d  AA   50x1000  PROTGAMMALG CPU 16t (default)   8.9x    20.838s ->   2.333s     25.0 MiB ->  93.7 MiB / 0 MiB  RF=0 (47/47), dlnL=-0.0004
-f d  AA   50x1000  PROTGAMMALG GPU (opt-in)       15.0x    20.838s ->   1.393s     25.0 MiB -> 207.3 MiB / 92 MiB RF=0 (47/47), byte-exact == CPU
-f d  AA  100x1500  PROTGAMMALG CPU 16t (default)  14.8x    86.366s ->   5.840s     88.0 MiB -> 282.6 MiB / 0 MiB  RF=0 (97/97), dlnL=-0.0050
-f d  AA  100x1500  PROTGAMMALG GPU (opt-in)       39.6x    86.366s ->   2.179s     88.0 MiB -> 210.3 MiB / 279MiB RF=0 (97/97), byte-exact == CPU
-f a  DNA  30x1000  N=100       CPU 16t (default)  23.4x    26.567s ->   1.133s      8.0 MiB ->  41.6 MiB / 0 MiB  RF=0, -f m Pearson r=0.999949
-f a  DNA  30x1000  N=100       GPU (opt-in)       15.1x    26.567s ->   1.760s      8.0 MiB -> 209.4 MiB / 274MiB RF=0, byte-exact == CPU
-f a  AA   30x600   N=100       CPU 16t (default)  27.1x    89.773s ->   3.307s     13.0 MiB -> 168.9 MiB / 0 MiB  RF=0, -f m Pearson r=0.999949
-f a  AA   30x600   N=100       GPU (opt-in)       44.0x    89.773s ->   2.042s     13.0 MiB -> 208.1 MiB / 908MiB RF=0, byte-exact == CPU
-f a  AA   50x1000  N=100       CPU 16t (default)  25.5x   241.981s ->   9.503s     39.1 MiB -> 445.5 MiB / 0 MiB  RF=0, -f m Pearson r=1.000000
-f a  AA   50x1000  N=100       GPU (opt-in)       64.0x   241.981s ->   3.784s     39.1 MiB -> 188.1 MiB / 1.54GiB RF=0, byte-exact == CPU
```

### Fixed-Tree `-f e` Numerical Parity (8 DNA & Protein Models, 20 Taxa)

```text
Model               Stock 8.2.12 lnL    raxml-fast lnL      Delta lnL     Branch-Length Corr (r)
------------------  ------------------  ------------------  ------------  ----------------------
GTRGAMMA               -10908.312414       -10908.311296       +0.001118        0.99999998
GTRGAMMAI              -10903.846023       -10903.844571       +0.001452        0.99999994
PROTGAMMALG            -18405.092350       -18405.092421       -0.000071        1.00000000
PROTGAMMALGF           -18433.245118       -18433.245119       -0.000001        1.00000000
PROTGAMMAWAG           -18019.150772       -18019.150751       +0.000021        1.00000000
PROTGAMMAJTT           -18227.656246       -18227.656419       -0.000173        1.00000000
PROTGAMMADAYHOFF       -18439.938194       -18439.938489       -0.000295        1.00000000
PROTGAMMABLOSUM62      -17628.123286       -17628.123285       +0.000001        1.00000000
```

*(Note: on `GTRGAMMA`, `raxml-fast` reaches `-10908.311296`, matching stock `--no-bfgs -e 0.0001` `-10908.311430` to `1.3e-4`.)*

---

## Key Algorithmic & Systems Optimizations

- **Orthogonal Spectral Branch Factorization:** Precomputes $Z_{r,m}(p) = (W^T A)_m (W^T B)_m$ once per branch using $W_{i,m} = \sqrt{\pi_i} V_{i,m}$, cutting every Newton-Raphson derivative evaluation (`lnL`, `dL`, `d2L`) from $O(S^2)$ to $O(S)$ (**20× fewer FLOPs on AA**, **4× on DNA**).
- **Precomputed Tip Lookup Tables:** Replaces 20-state / 4-state inner dot products on all tip-tip and tip-inner nodes with L1-resident table lookups (**40× fewer FLOPs on tip-tip AA nodes**).
- **Zero-Invalidation O(N) NNI & Zero-Z Fused `Q_S` SPR Screening:** Evaluates NNI swaps in 2 scratch slots without invalidating tree CLVs, and screens all candidate SPR target edges against a precomputed $Q_S$ subtree vector without writing intermediate CLVs or spectral tensors.
- **Exact Bit-for-Bit Determinism Across Hardware:** Strict IEEE-754 non-contracted arithmetic (`-ffp-contract=off` / `--fmad=false`), shared polynomial `exact_log`/`exact_exp`, and fixed-64 binary tree reductions guarantee identical SHA-256 outputs across CPU `1t`, CPU `16t`, scalar, AVX2, AVX-512, `taskset -c 0 -T 8`, and multiple NVIDIA GPUs under both CUDA 13 and CUDA 12.
- **Zero-Allocation Scoped Thread Pool:** Uses `Condvar` synchronization with zero heap allocations per dispatch and zero busy-spinning (safe under cgroup CPU pinning).
- **Clean Runtime Footprint:** CLI binary links only `libc.so.6`, `libm.so.6`, and `libgcc_s.so.1`; optional CUDA libraries link only `libc.so.6` and are dynamically loaded via `dlopen` only when `--device gpu` or `--device auto` is requested.

---

## Drop-In Usage

All standard RAxML 8.2.12 flags and output filenames (`RAxML_info`, `RAxML_bestTree`, `RAxML_result`, `RAxML_bootstrap`, `RAxML_bipartitions`, `RAxML_bipartitionsBranchLabels`, `RAxML_log`, `RAxML_distances`) work identically via `raxml-fast` or any of the drop-in wrappers (`raxmlHPC`, `raxmlHPC-PTHREADS`, `raxmlHPC-PTHREADS-AVX`, `raxmlHPC-AVX`):

```bash
# Default CPU mode (0 MiB VRAM, zero CUDA dlopen):
raxmlHPC-PTHREADS-AVX -T 16 -f d -s alignment.phy -m PROTGAMMALG -p 12345 -n run1

# Rapid bootstrapping + ML tree + bipartition support (-f a):
raxmlHPC-PTHREADS-AVX -T 16 -f a -s alignment.phy -m GTRGAMMA -p 12345 -x 54321 -N 100 -n boot1

# Fixed-tree model & branch-length optimization (-f e):
raxmlHPC-PTHREADS-AVX -T 8 -f e -s alignment.phy -t tree.nwk -m PROTGAMMALGF -n eval1

# Opt-in GPU acceleration (100% bit-exact with CPU):
raxml-fast --device gpu -f a -s alignment.phy -m PROTGAMMALG -p 12345 -x 54321 -N 100 -n boot_gpu

# Draw bipartitions (-f b) and ML pairwise distances (-f x):
raxml-fast -f b -t RAxML_bestTree.boot1 -z RAxML_bootstrap.boot1 -m GTRGAMMA -n bip1
raxml-fast -f x -s alignment.phy -m GTRGAMMA -p 12345 -n dist1
```

### Supported Models & Input Formats

- **Inputs:** PHYLIP (sequential & interleaved, relaxed long taxon names) and FASTA (`.gz` supported natively with built-in RFC 1951/1952 inflate).
- **DNA models:** `GTRGAMMA`, `GTRGAMMAI`, `GTRCAT`, `GTRCATI` (+ `--JC69`, `--K80`, `--HKY85`, `-V`, `--no-bfgs`).
- **Protein models:** `PROTGAMMA[I]<MAT>[F]`, `PROTGAMMA<MAT>I[F]`, `PROTCAT[I]<MAT>[F]` for `LG`, `WAG`, `JTT`, `DAYHOFF`, `BLOSUM62`, and `GTR`.

---

## Building from Source

```bash
# Pure CPU binary (Rust std-only + C11 AVX-512/AVX2/scalar SIMD):
cargo build --release
cargo test --release

# Optional dual CUDA 13 & CUDA 12 dlopen libraries:
./tools/build_cuda.sh dist/lib
```

Override the CUDA library path explicitly with `RAXML_FAST_CUDA_LIB=/path/to/libraxml_fast_cuda.so` or `--cuda-lib`.
