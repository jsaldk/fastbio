# umap-hdbscan-fast

Dependency-free pure-Rust implementation of exact kNN, UMAP fuzzy simplicial set + seeded SGD 2D layout, and HDBSCAN clustering (`MIT` licensed).

Uses runtime-dispatched AVX2+FMA SIMD kernels on `x86_64` with automatic scalar fallback, bounded `std::thread::scope` parallelism, and deterministic tie-breaking by index so single-thread and multi-thread runs produce identical outputs.

## License

MIT License. See [LICENSE](LICENSE).

## Usage

```text
umap-hdbscan-fast [OPTIONS] <input.{csv,tsv,npy}>

OPTIONS:
  --algo <knn|umap|hdbscan>   Algorithm to run (default: hdbscan)
  --metric <euclidean|cosine> Distance metric (default: euclidean)
  --k <N>                     Number of neighbors for kNN / UMAP (default: 15)
  --min-samples <N>           HDBSCAN core distance k (default: 5)
  --min-cluster-size <N>      HDBSCAN minimum cluster size (default: 5)
  --n-epochs <N>              UMAP SGD epochs (default: 500 for n<=10k, else 200)
  --seed <U64>                RNG seed for UMAP initialization and SGD (default: 42)
  --threads <N>               Worker threads (default: min(ncpus, 8), max 64)
  --out <FILE>                Write TSV/JSON output to FILE instead of stdout
  --json                      Emit structured JSON output
  -V, --version               Print version and exit
  -h, --help                  Print help and exit
```

### Supported Inputs

- `.npy` (NumPy v1.0/v2.0/v3.0, C-order 2D `<f4` or `<f8` arrays)
- `.csv` and `.tsv` (optional non-numeric header row auto-skipped)
- Non-finite values (`NaN`, `Inf`) are rejected with exit code `2` and exact row/column coordinates.

### Algorithms

- **Exact kNN (`--algo knn`):** Parallel row-major top-`k` neighbor search excluding self, with total-order tie-breaking by `(distance, index)`.
- **UMAP (`--algo umap`):** Binary-search `sigma`/`rho` fuzzy simplicial set construction, symmetric t-conorm union, power-iteration Laplacian initialization, and seeded SGD 2D layout using a 5 KB L1-resident `PowLut` (`2^(b*e) * m^b`, max relative error `< 5e-4` on normal positive inputs) and sound relaxed-`AtomicU32` parallel Hogwild SGD across `--threads` (sequential deterministic loop when `--threads 1` or `n_edges < 4096`).
- **HDBSCAN (`--algo hdbscan`):** Exact `min_samples` core distances (matching `hdbscan 0.8.x` excluding-self convention), parallel SoA Prim's mutual-reachability MST in `O(n)` memory with exact `max(core_cur, core_j) >= best_w` lower-bound skipping and double-buffered barrier reduction (bit-exact `(weight, index)` tie-breaking across threads), single-linkage dendrogram condensation (`min_cluster_size`), Excess-of-Mass (EOM) cluster extraction, outlier labels (`-1`), and membership probabilities.

## Build

```sh
cargo build --release --offline
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
```

For path-clean reproducible builds, set `--remap-path-prefix` via `RUSTFLAGS` to replace the local source directory prefix with `/build`.

## Parity

Evaluated on a synthetic 4-cluster Gaussian fixture with 10 uniform outliers (`N=210, D=16`, `min_samples=5`, `min_cluster_size=10`, `k=15`):

- **Exact kNN Euclidean:** `2100/2100` exact index matches vs `scikit-learn 1.8.0` brute kNN (`max_dist_diff=7.67e-06`), `1t == 8t == 16t`.
- **Exact kNN Cosine:** `2096/2100` exact index matches vs `scikit-learn 1.8.0` brute kNN (`max_dist_diff=2.56e-07`, boundary floating-point ties only), `1t == 8t == 16t`.
- **HDBSCAN:** `ARI=1.0000`, `AMI=1.0000`, `ARI_true=1.0000`, `prob_corr=1.0000`, `4` clusters, `10` noise points vs `hdbscan 0.8.41` (`ref_mst=1004.576344`, `fast_mst=1004.492154`, `rel_diff=8.38e-05`), `1t == 8t`.
- **UMAP:** Trustworthiness `0.9005` vs `0.9256` for `umap-learn 0.5.11` (`n_edges=2197`, `epochs=500`), `1t == 8t`.

## Benchmark

CPU end-to-end wall time including file load and JSON output on `N=2,000, D=64` (4 Gaussian clusters + 20 outliers, median of 3 runs, `x86_64` AVX2+FMA):

```text
Workload                          Median (ms)   Min-Max (ms)   Speedup
----------------------------------------------------------------------
kNN sklearn 1.8.0 brute (ref)           238.0    220.2-251.7     1.00x
kNN umap-hdbscan-fast 1t                 90.1      89.3-92.0     2.64x
kNN umap-hdbscan-fast 8t                 26.3      26.1-27.1     9.06x
kNN umap-hdbscan-fast 16t                22.6      22.3-22.6    10.54x

HDBSCAN python 0.8.41 (ref)             217.9    217.9-221.6     1.00x
HDBSCAN umap-hdbscan-fast 1t            101.6    100.2-101.9     2.14x
HDBSCAN umap-hdbscan-fast 8t             47.2      46.4-48.8     4.62x
HDBSCAN umap-hdbscan-fast 16t            43.7      43.5-44.1     4.98x

UMAP umap-learn 0.5.11 warm (ref)      6484.5  6467.9-6496.6     1.00x
UMAP umap-hdbscan-fast 1t               870.6    867.1-871.1     7.45x
UMAP umap-hdbscan-fast 8t               811.7    811.5-813.7     7.99x
UMAP umap-hdbscan-fast 16t              807.2    801.7-810.5     8.03x
```

GPU status: `cuml` / RAPIDS is not installed in the tested Python environments, so this release ships as pure-CPU by default. Exact CUDA kNN/MST backends remain optional future work.

## Scaling Benchmark

Larger-scale CPU benchmark on synthetic 4-cluster Gaussian fixtures with 1% uniform outliers (`D=64`, `k=15`, `min_samples=5`, `min_cluster_size=10`, `x86_64` AVX2+FMA, single run with `/usr/bin/time -f MAXRSS_KB=%M` peak RSS). `scikit-learn 1.8.0` wall times include Python interpreter and library startup; `algo` times exclude startup.

```text
Workload                          Wall (ms)   Algo (ms)   RSS (MB)   Parity
---------------------------------------------------------------------------
N=5,000, D=64 (50 outliers)
kNN sklearn 1.8.0 brute (ref)        1954.4       276.2      155.0   ref
kNN umap-hdbscan-fast 1t              461.5       442.0        5.0   75000/75000 (max 7.63e-6)
kNN umap-hdbscan-fast 8t              153.9        67.0        4.0   75000/75000 (max 7.63e-6)
kNN umap-hdbscan-fast 16t              56.5        34.1        4.0   75000/75000 (max 7.63e-6)

HDBSCAN sklearn 1.8.0 (ref)          2775.3      1275.8      132.0   4 cl, 50 noise
HDBSCAN umap-hdbscan-fast 1t          707.0       644.5        5.0   ARI=1.0000 AMI=1.0000 r=0.9871
HDBSCAN umap-hdbscan-fast 8t          331.3       307.1        5.0   ARI=1.0000 AMI=1.0000 r=0.9871
HDBSCAN umap-hdbscan-fast 16t         367.4       267.8        5.0   ARI=1.0000 AMI=1.0000 r=0.9871

UMAP umap-hdbscan-fast 1t            2475.7      2429.3        7.0   62527 edges, 500 epochs
UMAP umap-hdbscan-fast 8t            2139.2      2088.7        6.0   62527 edges, 500 epochs
UMAP umap-hdbscan-fast 16t           2062.7      2014.6        6.0   62527 edges, 500 epochs

N=10,000, D=64 (100 outliers)
kNN sklearn 1.8.0 brute (ref)        1736.8       293.5      171.0   ref
kNN umap-hdbscan-fast 1t             1638.9      1567.7        7.6   149998/150000 (max 7.63e-6)
kNN umap-hdbscan-fast 8t              236.4       202.7        7.0   149998/150000 (max 7.63e-6)
kNN umap-hdbscan-fast 16t             137.9       103.5        7.0   149998/150000 (max 7.63e-6)

HDBSCAN sklearn 1.8.0 (ref)          6271.0      4653.8      138.8   4 cl, 100 noise
HDBSCAN umap-hdbscan-fast 1t         2502.5      2490.2        8.6   ARI=1.0000 AMI=1.0000 r=0.9893
HDBSCAN umap-hdbscan-fast 8t         1150.4      1137.4        8.6   ARI=1.0000 AMI=1.0000 r=0.9893
HDBSCAN umap-hdbscan-fast 16t        1162.2      1103.8        8.6   ARI=1.0000 AMI=1.0000 r=0.9893

UMAP umap-hdbscan-fast 1t            5651.2      5596.2       10.6   127358 edges, 500 epochs
UMAP umap-hdbscan-fast 8t            4269.1      4208.3       10.6   127358 edges, 500 epochs
UMAP umap-hdbscan-fast 16t           4198.9      4105.3        9.6   127358 edges, 500 epochs
```

Scaling notes:
- At `N=10,000, D=64`, `umap-hdbscan-fast` 16t achieves `2.84x` faster algo time (`12.6x` faster wall) and `24.4x` lower peak RSS vs `sklearn 1.8.0` brute kNN, and `4.22x` faster algo time (`5.40x` faster wall) and `16.1x` lower peak RSS vs `sklearn 1.8.0` HDBSCAN with `ARI=1.0000`, `AMI=1.0000`.
- `umap-learn` was not installed in the scaling benchmark environment, so only `umap-hdbscan-fast` timings are reported above (`knn_ms + umap_ms`).
- Dominant single-threaded bottlenecks identified at 16t (`N=10,000`) in v0.1.0: Prim's MST (~91% of HDBSCAN runtime, `1000 ms` of `1104 ms`) and the SGD negative-sampling `powf` loop (~97% of UMAP runtime, `3991 ms` of `4105 ms`).

## Tranche 3 Optimization

Follow-up optimization targeting both v0.1.0 bottlenecks (same-machine alternating median of 3 runs, `x86_64` AVX2+FMA, synthetic 4-cluster Gaussian fixtures with 1% uniform outliers, `D=64`, `k=15`, `min_samples=5`, `min_cluster_size=10`, peak RSS via `/usr/bin/time -f MAXRSS_KB=%M`):

- **HDBSCAN (`src/hdbscan.rs`):** Replaced single-threaded Prim's MST with parallel SoA chunks, persistent worker threads synchronized by a single double-buffered generation barrier per iteration, and exact `max(core_cur, core_j) >= best_w` distance skipping. Preserves exact `(weight, index)` tie-breaking (`mst_diff=0.00e+00`, bit-identical MST weight, `ARI=1.0000`, `AMI=1.0000`, `r=1.0000`).
- **UMAP (`src/umap.rs`):** Replaced per-sample libm `powf(b)` with a 5 KB L1-resident `PowLut` (`exp_tbl[256]` + `man_tbl[1024]`, zero branches, zero divisions, max relative error `< 5e-4`) and parallelized SGD epochs across `--threads` using sound relaxed-`AtomicU32` Hogwild updates with one epoch barrier per epoch.

```text
Workload             Threads   Algo Base->Opt (ms)   Speedup   Wall Base->Opt (ms)   RSS (MB)    Parity
-------------------------------------------------------------------------------------------------------
N=5,000, D=64 (50 outliers)
HDBSCAN                   1t     625.5 ->   568.5     1.10x      633.8 ->   575.8    5.0-> 5.0   ARI=1.0000 AMI=1.0000 r=1.0000 mst_diff=0.00e+00
HDBSCAN                   8t     281.2 ->   105.7     2.66x      289.2 ->   112.9    5.0-> 5.0   ARI=1.0000 AMI=1.0000 r=1.0000 mst_diff=0.00e+00
HDBSCAN                  16t     266.7 ->    74.6     3.58x      275.6 ->    82.5    5.0-> 5.0   ARI=1.0000 AMI=1.0000 r=1.0000 mst_diff=0.00e+00
UMAP (knn+umap)           1t    2388.9 ->  1548.2     1.54x     2397.3 ->  1557.2    7.0-> 7.0   edges=62336 kp=0.0373->0.0388
UMAP (umap_only)          1t    1956.3 ->  1126.1     1.74x          - ->       -            -   -
UMAP (knn+umap)           8t    2006.3 ->   543.6     3.69x     2014.9 ->   554.2    6.0-> 6.0   edges=62336 kp=0.0373->0.0405
UMAP (umap_only)          8t    1949.3 ->   485.7     4.01x          - ->       -            -   -
UMAP (knn+umap)          16t    1992.5 ->   358.9     5.55x     2001.5 ->   368.4    6.0-> 6.0   edges=62336 kp=0.0373->0.0357
UMAP (umap_only)         16t    1962.8 ->   325.4     6.03x          - ->       -            -   -

N=10,000, D=64 (100 outliers)
HDBSCAN                   1t    2468.7 ->  2158.2     1.14x     2481.3 ->  2170.5    8.6-> 8.6   ARI=1.0000 AMI=1.0000 r=1.0000 mst_diff=0.00e+00
HDBSCAN                   8t    1114.9 ->   361.2     3.09x     1127.4 ->   374.5    8.6-> 8.6   ARI=1.0000 AMI=1.0000 r=1.0000 mst_diff=0.00e+00
HDBSCAN                  16t    1047.5 ->   223.6     4.68x     1061.2 ->   237.1    8.6-> 8.6   ARI=1.0000 AMI=1.0000 r=1.0000 mst_diff=0.00e+00
UMAP (knn+umap)           1t    5556.4 ->  3897.2     1.43x     5571.0 ->  3911.0   11.6->11.6   edges=127125 kp=0.0193->0.0207
UMAP (umap_only)          1t    3942.9 ->  2274.2     1.73x          - ->       -            -   -
UMAP (knn+umap)           8t    4153.5 ->  1220.8     3.40x     4167.4 ->  1234.8   10.6->10.6   edges=127125 kp=0.0193->0.0192
UMAP (umap_only)          8t    3945.1 ->  1013.7     3.89x          - ->       -            -   -
UMAP (knn+umap)          16t    4050.1 ->   688.3     5.88x     4064.4 ->   703.3   10.6->10.6   edges=127125 kp=0.0193->0.0177
UMAP (umap_only)         16t    3943.8 ->   582.7     6.77x          - ->       -            -   -
```

`kp` denotes mean 15-NN overlap between the high-D input and 2D embedding across a deterministic 500-point sample. UMAP coordinate differences vs `793696c` are consistent with stochastic negative sampling and relaxed parallel Hogwild updates while preserving neighborhood overlap.

## Tranche 4 Scaling Benchmark

Follow-up `N=20,000` CPU scaling receipt on the optimized binary (`D=64`, `k=15`, 4 Gaussian clusters + 200 uniform outliers, `min_samples=5`, `min_cluster_size=10`, `x86_64` AVX2+FMA, `16t`, single run with `/usr/bin/time -f MAXRSS_KB=%M` peak RSS, 60s timeout per command).

```text
Workload                          Wall (ms)   Algo (ms)   RSS (MB)   Throughput              Parity
---------------------------------------------------------------------------------------------------
N=20,000, D=64 (200 outliers)
kNN sklearn 1.8.0 brute (16t)        1840.2       343.7      218.1   872,848 edges/s         ref
kNN umap-hdbscan-fast 16t             463.6       400.3       12.0   749,400 edges/s         299998/300000 (max 7.63e-6)

HDBSCAN sklearn 1.8.0 brute (ref)    9948.6      7985.0     6286.9     2,505 pts/s           4 cl, 200 noise
HDBSCAN umap-hdbscan-fast 16t         767.2       744.7       15.0    26,857 pts/s           ARI=1.0000 AMI=1.0000 r=0.9958

UMAP umap-hdbscan-fast 16t           1037.1      1012.4       19.0   438,335 edges/s (umap)  258853 edges, 200 epochs
```

Notes:
- **HDBSCAN (`N=20,000`):** `10.7x` faster algo (`13.0x` faster wall) and `419x` lower peak RSS (`15.0 MB` vs `6286.9 MB`) than `scikit-learn 1.8.0` brute HDBSCAN with `ARI=1.0000`, `AMI=1.0000`, `ARI_true=1.0000`, and `prob_corr=0.9958`.
- **kNN (`N=20,000`):** `3.97x` faster wall (`18.2x` lower peak RSS) than `scikit-learn 1.8.0` brute kNN (`n_jobs=16`); `sklearn` algo time (`343.7 ms` vs `400.3 ms`) uses BLAS SGEMM distance matrix materialization, whereas `umap-hdbscan-fast` streams exact AVX2+FMA distances in `O(n*k)` memory.
- **UMAP (`N=20,000`):** Default `n_epochs=200` (`n > 10k`); `knn_ms=421.9`, `umap_ms=590.5`, `total_ms=1024.9` (`19,754 pts/s` end-to-end `knn+umap`). `umap-learn` was not installed in this environment.
- **Determinism check (`N=2,000`):** `hdbscan` `1t` vs `16t` MST weight matched bit-exact (`20471.98920631`, `diff=0.00e+00`, identical labels and probabilities).
