# Flye and hifiasm: profile and accelerate long-read assembly

**Queue rank:** 4/10. **Execution:** Queued for implementation; ranks 1–5 have overall priority. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/mikolmogorov/Flye ; https://github.com/chhylp123/hifiasm

## Reuse
minimap2-fast only where upstream calls a compatible version; shared sequence I/O, k-mer, alignment primitives where semantically identical; lessons from MEGAHIT PR #19

## Implementation
Pin Flye and hifiasm separately; do not treat them as equivalent. Start with Flye overlap/consensus hotspot and hifiasm overlap/correction; test CPU graph/cache/memory layouts, SIMD and optional CUDA batched alignment or overlap scoring. Keep deterministic graph decisions; no heuristic changes to stock mode. Preserve assembly presets and configuration, split each into independently qualified adapters. Avoid massive jobs until small datasets pass; audit upstream licensing.

## Benchmark and scientific parity plan
Public bacterial ONT/HiFi reads then moderate public mixed community/large data if budget permits. Match reference version and seeds, compare cold E2E CPU/GPU against tuned native upstream. Check contig sequence and graph equivalence where deterministic; otherwise predefined QUAST metrics, coverage, misassemblies, consensus QV/completeness and reproducibility with no quality regression; verify graph/consensus stage parity. Report wall, CPU-hours, memory, scratch and VRAM. Aim first >=2x E2E, stretch 5x only if supported.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
