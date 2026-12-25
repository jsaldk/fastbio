# iqtree-fast

> **Original Tool:** [IQ-TREE](https://iqtree.org)  
> **Original Authors:** Bui Quang Minh, Heiko A. Schmidt, Olga Chernomor, Dominik Schrempf, Michael D. Woodhams, Arndt von Haeseler, and Robert Lanfear  
> **Original Papers:**  
> - Minh, B. Q., Schmidt, H. A., Chernomor, O., Schrempf, D., Woodhams, M. D., von Haeseler, A., & Lanfear, R. (2020). *IQ-TREE 2: New models and efficient methods for phylogenetic inference in the genomic era.* **Molecular Biology and Evolution**, 37(5), 1530–1534. https://doi.org/10.1093/molbev/msaa015  
> - Nguyen, L.-T., Schmidt, H. A., von Haeseler, A., & Minh, B. Q. (2015). *IQ-TREE: A fast and effective stochastic algorithm for estimating maximum-likelihood phylogenies.* **Molecular Biology and Evolution**, 32(1), 268–274. https://doi.org/10.1093/molbev/msu300  
> **Upstream License:** GNU General Public License v2.0 (GPL-2.0)  
>
> *This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original IQ-TREE authors. Please cite their papers!*

---

## Plain-English Summary

`iqtree-fast` is a clean-room, zero-dependency pure-Rust + C11 SIMD (AVX-512 / AVX2+FMA) + dual CUDA 13 / CUDA 12 (`dlopen`) maximum-likelihood phylogenetic inference engine compatible with core IQ-TREE CLI workflows.

Key architectural highlights:
- **Zero external Rust crates (`std`-only):** links only `libc`, `libm`, and `libgcc_s` (`~672 KB` release binary).
- **Site-pattern compression & moving-root Felsenstein pruning:** deduplicates identical alignment columns with pattern multiplicity weights and maintains `(N-2)+2` persistent internal CLVs oriented toward the active branch (`O(1)` CLV update per edge move, zero CLV reallocation during NNI swaps).
- **Eigen-space branch optimization:** projects left/right CLVs once per branch into the reversible model eigenbasis `Q = U diag(lambda) U^-1`, reducing every analytical Newton-Raphson derivative evaluation (`lnL`, `dL/dt`, `d2L/dt2`) from `O(M^2)` to `O(M)`.
- **Dual CUDA 13 & CUDA 12 `dlopen` GPU engine:** persistent SoA CLVs in VRAM, zero-spill 2D-grid pruning kernels with exact power-of-2 underflow scaling, batched on-GPU Newton-Raphson loops with deterministic two-stage FP64 block reductions, and automatic CPU SIMD fallback when no GPU is present.
- **Broad core model & workflow support:** DNA (`JC`, `K2P`/`K80`, `F81`, `HKY`, `TN`/`TN93`, `GTR`), Protein (`LG`, `WAG`, `JTT`, `Dayhoff`, `Blosum62`, `Poisson`), `+I`, `+G` / `+Gk` (Yang 1994 exact mean discrete Gamma), `+F` / `+FO` / `+FQ` / `+FU`, `MFP` (BIC ModelFinder), fixed-tree `-te` / `-blfix`, BioNJ & NNI/stochastic-NNI ML tree search, SH-aLRT (`-alrt`), and RELL ultrafast bootstrap (`-bb`/`-B`).

---

## Performance Benchmarks (Before -> After vs Stock IQ-TREE 1.6.2)

Measured on matched synthetic evolutionary alignments (DNA `GTR+G4` and Protein `LG+G4`) against unmodified stock IQ-TREE (`-nt 1` and `-nt 16` on AMD EPYC 7452 CPU), with `iqtree-fast` running on **GPU** (NVIDIA RTX A5000 & NVIDIA L40, CUDA 13 & CUDA 12) and **CPU** (AVX2+FMA, 1 & 16 threads).

### GPU Acceleration (`--device gpu`, CUDA 13 / CUDA 12)

```text
Workload                 Model    Mode            Stock 1t -> Fast     Speedup(1t)  Stock 16t -> Fast    Speedup(16t)  Host RAM (Before->After)   GPU VRAM
------------------------------------------------------------------------------------------------------------------------------------------------------------
50 taxa x 2000 AA (-ML)  LG+G4    RTX A5000 CU13  198.44s  -> 1.76s    112.8x       42.49s  -> 1.76s     24.1x         55 MiB -> 185 MiB          230 MiB
50 taxa x 2000 AA (-ML)  LG+G4    L40 CU13        198.44s  -> 3.10s     64.0x       42.49s  -> 3.10s     13.7x         55 MiB -> 164 MiB          452 MiB
200 taxa x 5000 AA (-te) LG+G4    L40 CU13         21.72s  -> 1.34s     16.2x        2.87s  -> 1.34s      2.14x       539 MiB -> 182 MiB          696 MiB
200 taxa x 5000 AA (-te) LG+G4    RTX A5000 CU12   21.72s  -> 1.57s     13.8x        2.87s  -> 1.57s      1.83x       539 MiB -> 201 MiB          474 MiB
100 taxa x 4000 AA (-te) LG+G4    L40 CU12         10.30s  -> 0.89s     11.6x        1.10s  -> 0.89s      1.24x       209 MiB -> 168 MiB          532 MiB
100 taxa x 4000 AA (-te) LG+G4    RTX A5000 CU13   10.30s  -> 0.94s     11.0x        1.10s  -> 0.94s      1.17x       209 MiB -> 191 MiB          310 MiB
100 taxa x 4000 AA -fast LG+G4    RTX A5000 CU13      n/r  -> 1.93s        --        3.70s  -> 1.93s      1.92x       209 MiB -> 191 MiB          310 MiB
50 taxa x 2000 AA (-te)  LG+G4    L40 CU13          2.15s  -> 0.63s      3.4x        0.41s  -> 0.63s      0.65x        51 MiB -> 164 MiB          426 MiB
100 taxa x 5000 DNA(-te) GTR+G4   RTX A5000 CU12    5.34s  -> 2.60s      2.1x        1.40s  -> 2.60s      0.54x        56 MiB -> 192 MiB          232 MiB
```

### CPU Mode (`--device cpu`, AVX2+FMA, AMD EPYC 7452)

```text
Workload                 Model    Threads   Stock -> Fast        Speedup   Host RAM (Before->After)
-----------------------------------------------------------------------------------------------------
50 taxa x 2000 AA (-ML)  LG+G4    1t        198.44s ->  8.55s    23.2x     54 MiB ->  52 MiB
50 taxa x 2000 AA (-ML)  LG+G4    16t        42.49s ->  6.56s     6.5x     51 MiB ->  50 MiB
100 taxa x 4000 AA (-te) LG+G4    1t         10.30s ->  7.20s     1.43x   209 MiB -> 208 MiB
200 taxa x 5000 AA (-te) LG+G4    1t         21.72s -> 18.23s     1.19x   539 MiB -> 528 MiB
50 taxa x 2000 AA (-te)  LG+G4    1t          2.15s ->  2.11s     1.02x    51 MiB ->  50 MiB
```

### v0.1.0 -> v0.2.0 CPU Upgrade (`--device cpu`, AVX2+FMA, AMD EPYC 7452)

Key v0.2.0 changes: L1d-tiled `c`-outer pruning and eigen-projection loops for protein (`M=20`) with branchless internal-internal fast paths, work-aware `min_per_thread` scaling to prevent oversubscription on DNA and small alignments, zero-alloc CLV copy and O(1) slot swap on NNI-2 moves, cached invariant-site likelihoods across non-frequency model updates, and longer adaptive spin in the persistent worker pool. All 5 workloads produce byte-identical `.treefile` outputs (`v0.1.0 == v0.2.0` and `1t == 16t`).

```text
Workload                 Model    Threads   v0.1.0 -> v0.2.0     Speedup   Host RAM (Before->After)
-----------------------------------------------------------------------------------------------------
24 taxa x 1200 DNA (-ML) GTR+G4   1t         0.69s -> 0.69s      1.00x     6.0 MiB ->   6.0 MiB
24 taxa x 1200 DNA (-ML) GTR+G4   8t         1.03s -> 0.69s      1.49x     6.0 MiB ->   6.0 MiB
24 taxa x 1200 DNA (-ML) GTR+G4   16t        1.56s -> 0.75s      2.08x     6.0 MiB ->   6.0 MiB
50 taxa x 3000 DNA (-te) GTR+G4   1t         2.66s -> 2.68s      0.99x    22.0 MiB ->  22.0 MiB
50 taxa x 3000 DNA (-te) GTR+G4   8t         2.28s -> 2.19s      1.04x    22.0 MiB ->  22.0 MiB
50 taxa x 3000 DNA (-te) GTR+G4   16t        2.99s -> 2.56s      1.17x    22.0 MiB ->  22.0 MiB
50 taxa x 2000 AA  (-te) LG+G4    1t         2.55s -> 2.37s      1.08x    65.0 MiB ->  65.0 MiB
50 taxa x 2000 AA  (-te) LG+G4    8t         1.84s -> 1.46s      1.26x    64.0 MiB ->  64.0 MiB
50 taxa x 2000 AA  (-te) LG+G4    16t        1.89s -> 1.54s      1.23x    64.0 MiB ->  64.0 MiB
100 taxa x 4000 AA (-te) LG+G4    1t         9.19s -> 8.18s      1.12x   254.0 MiB -> 254.0 MiB
100 taxa x 4000 AA (-te) LG+G4    8t         4.62s -> 4.11s      1.12x   252.0 MiB -> 252.0 MiB
100 taxa x 4000 AA (-te) LG+G4    16t        4.69s -> 4.55s      1.03x   252.0 MiB -> 252.0 MiB
50 taxa x 2000 AA  (-ML) LG+G4    1t         7.49s -> 6.95s      1.08x    67.0 MiB ->  66.0 MiB
50 taxa x 2000 AA  (-ML) LG+G4    8t         5.10s -> 4.86s      1.05x    65.0 MiB ->  64.0 MiB
50 taxa x 2000 AA  (-ML) LG+G4    16t        5.42s -> 5.13s      1.06x    65.0 MiB ->  64.0 MiB
```

---

## Numerical Parity & Determinism

Verified head-to-head against unmodified stock IQ-TREE (`-me 0.0001`):
- **Fixed-tree (`-te`) DNA log-likelihood parity (12 taxa × 500 sites):**
  - `JC`: `|ΔlnL| = 0.000067` (CPU FP64: `0.000013`)
  - `HKY+G4`: `|ΔlnL| = 0.000019`
  - `GTR+G4`: `|ΔlnL| = 0.000034`
  - `GTR+I+G4`: `|ΔlnL| = 0.000042`
- **Fixed-tree (`-te`) Protein log-likelihood parity (12 taxa × 400 sites):**
  - `Poisson+G4`: `|ΔlnL| = 0.000009`
  - `Blosum62+G4`: `|ΔlnL| = 0.000073`
  - `LG`, `WAG+G4`, `JTT+G4`, `Dayhoff+G4`, `LG+G4`: relative `|ΔlnL / lnL| <= 2.1e-7`
- **Full ML tree inference parity:**
  - `dna_20x1000.phy` (interleaved PHYLIP, `GTR+G4`): **Robinson-Foulds distance `RF = 0`** vs stock IQ-TREE across all 6 modes (`cpu_1t`, `cpu_16t`, `cu13`, `cu12`, `auto`, `fallback`), `lnL = -9025.5053` vs stock `-9025.5054`.
  - `aa_24x600.fa` (`LG+G4`): **`RF = 0`** vs stock IQ-TREE across all 6 modes, `lnL = -14689.1887` vs stock `-14689.1883`.
- **Cross-backend determinism (identical `-seed`):**
  - `cpu_1t == cpu_16t == fallback` byte-identical `.treefile`.
  - `cu13 == cu12` and `NVIDIA L40 (sm_89) == NVIDIA RTX A5000 (sm_86)` bit-identical `lnL` (`0.00e+00` delta) and `.treefile`.

---

## Drop-In Usage

```bash
# Fixed-topology ML branch & model optimization (auto GPU with CPU fallback)
iqtree-fast -s alignment.fa -te guide.nwk -m LG+G4 -pre out_lg

# Full ML tree inference with ModelFinder (BIC), SH-aLRT, and ultrafast bootstrap
iqtree-fast -s alignment.phy -m MFP -alrt 1000 -bb 1000 -seed 42 -pre out_ml

# Force CPU SIMD with 16 threads
iqtree-fast -s alignment.fa -m GTR+I+G4 -T 16 --device cpu -pre out_cpu

# Force specific GPU device (fail-closed if unavailable)
iqtree-fast -s alignment.fa -m WAG+G4 --device gpu --gpu 0 -pre out_gpu
```

### Runtime CUDA Library Discovery

`iqtree-fast` dynamically loads CUDA offload libraries via `dlopen` (no hard link dependency):
1. `IQTREE_FAST_CUDA_LIB` environment variable (explicit `.so` path override)
2. `<exe>/../lib/libiqtree_fast_cuda.so` (CUDA 13) then `libiqtree_fast_cuda_cu12.so` (CUDA 12)
3. Automatic fallback to CPU AVX-512 / AVX2+FMA / Scalar when `--device auto` is used.

---

## Build Instructions

### CPU Binary (Rust + C11 AVX-512/AVX2 SIMD)

```bash
cargo build --release --offline
cargo test --release --offline
```

### Dual CUDA 13 & CUDA 12 Offload Libraries

```bash
./tools/build_cuda.sh ./lib
# Produces:
#   ./lib/libiqtree_fast_cuda.so      (CUDA 13: sm_75,80,86,89,90,120 + compute_120 PTX)
#   ./lib/libiqtree_fast_cuda_cu12.so (CUDA 12: sm_75,80,86,89,90 + compute_90 PTX)
```

---

## License

Licensed under the **GNU General Public License v2.0** (`LICENSE`), matching upstream IQ-TREE.
