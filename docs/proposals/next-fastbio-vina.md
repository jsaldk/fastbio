# AutoDock Vina: native CPU and GPU batch docking

**Queue rank:** 8/10. **Execution:** Queued for implementation; ranks 1–5 have overall priority. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/ccsb-scripps/AutoDock-Vina ; https://github.com/DeltaGroupNJUPT/Vina-GPU-2.0

## Reuse
native geometry, structure parsing and ligand/receptor I/O where exact; existing FamFold docking workflows

## Implementation
Pin Vina version and scoring mode. Profile grid creation, Monte Carlo search, gradients and scoring; cache identical receptor grids and batch ligand CPU SIMD; optional CUDA scoring/trajectory work with explicit reproducible seed policies. Preserve default exhaustiveness/scoring/box and CLI. Compare Vina-GPU as separate alternative, not a drop-in parity baseline.

## Benchmark and scientific parity plan
Public redocking and virtual-screening ligands at 10/100/1000 scale. Fixed seeds and equivalent exhaustiveness; score/energy tolerances, pose symmetry-aware RMSD, top poses and enrichment, distribution across seeds where GPU stochastic. Report grid setup, per-ligand and E2E wall, CPU-h/RAM/VRAM. No speed/quality trade silently; >=2x target.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
