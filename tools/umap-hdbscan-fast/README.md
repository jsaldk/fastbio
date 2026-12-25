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
