# UMAP and HDBSCAN: native CPU/CUDA embedding graph and clustering

**Queue rank:** 6/10. **Execution:** Immediate implementation requested. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/lmcinnes/umap ; https://github.com/scikit-learn-contrib/hdbscan ; https://github.com/rapidsai/cuml

## Reuse
existing validated native vector similarity/top-k and graph primitives when applicable; no change to default semantics

## Implementation
Profile neighbor search, fuzzy graph construction, SGD layout, core distances, mutual-reachability MST, condensation and cluster extraction. Implement CPU SIMD/indexed graph backend with deterministic tie handling; optional CUDA kNN/graph/MST and layout. Start exact kNN on small data, then separately opt-in ANN with recall and scientific quality gates. Preserve metric, seed, min_samples/min_cluster_size, sparse/cosine behavior, outlier labels and soft membership. Provide CLI plus documented interchange/API suitable for Atlas consumers; do not ship a new Python dependency as default.

## Benchmark and scientific parity plan
Public protein embeddings or permitted synthetic/real local embeddings, 10k/100k/1M rows with varying dimension/density, duplicates, ties, NaN handling. Compare current umap-learn/hdbscan CPU and RAPIDS cuML GPU (same params, same hardware) including index/input transfer and cold/warm. Exact kNN on small fixtures; topology/layout not byte-identical across implementations: match graph weights when exact, trustworthiness, neighborhood overlap, aligned embedding distance, cluster ARI/noise/size and MST tie-invariant properties against predeclared gates; compare seed distributions. Track RAM/VRAM/wall; no claims based only on approximate kernels. Aim >=2x E2E vs matched best baseline or meaningful memory reduction.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
