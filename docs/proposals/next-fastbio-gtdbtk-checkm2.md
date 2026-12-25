# GTDB-Tk and CheckM2: native genome classification and QC pipelines

**Queue rank:** 5/10. **Execution:** Immediate implementation requested. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/Ecogenomics/GTDBTk ; https://github.com/chklovski/CheckM2

## Reuse
prodigal-fast, hmmer-fast, diamond-fast, fastani-fast/mash-fast only where versions and semantics match

## Implementation
Separate pinned GTDB-Tk and CheckM2 release/data manifests and pipeline adapters. Profile gene calls, marker scans, MSA, reference-tree placement and ANI for GTDB-Tk; gene calls, DIAMOND hits, feature aggregation and model inference for CheckM2. Reuse compatible FastBio components one by one, CPU-first bounded streaming; optional CUDA scan/search and batched ML if measured worthwhile. For placement benchmark current native engine (including gPlace if selected) and preserve exact topology; optimize only demonstrated remaining bottleneck. Retain original unsupported paths; data/models remain local and license-gated.

## Benchmark and scientific parity plan
Public genomes/MAGs spanning bacterial/archaeal clades, complete/fragmented, mixed completeness/contamination, new taxa and edge cases, 10/100/1000 scale. Compare stock, adapter swaps and full pipeline. Exact classification/rank/placement and marker calls, taxonomic version, CheckM2 feature rows and completeness/contamination within predeclared numeric tolerances; no threshold-crossing changes. Report stage/E2E wall, CPU-h, peak RAM/VRAM and reference-cache I/O, CPU/GPU agreement. >=2x preliminary E2E target.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
