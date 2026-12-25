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
- **UMAP (`--algo umap`):** Binary-search `sigma`/`rho` fuzzy simplicial set construction, symmetric t-conorm union, power-iteration Laplacian initialization, and deterministic seeded SGD 2D layout.
- **HDBSCAN (`--algo hdbscan`):** Exact `min_samples` core distances (matching `hdbscan 0.8.x` excluding-self convention), Prim's mutual-reachability MST in `O(n)` memory, single-linkage dendrogram condensation (`min_cluster_size`), Excess-of-Mass (EOM) cluster extraction, outlier labels (`-1`), and membership probabilities.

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
- Dominant single-threaded bottlenecks at 16t (`N=10,000`): Prim's MST accounts for ~91% of HDBSCAN runtime (`1000 ms` of `1104 ms`), and the SGD negative-sampling `powf` loop accounts for ~97% of UMAP runtime (`3991 ms` of `4105 ms`).
