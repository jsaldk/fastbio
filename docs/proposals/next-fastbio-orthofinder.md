# OrthoFinder: accelerate full orthology workflows using existing native tools

**Queue rank:** 2/10. **Execution:** Queued for implementation; ranks 1–5 have overall priority. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/davidemms/OrthoFinder

## Reuse
diamond-fast, mcl-fast, mafft-fast, famsa-fast, fasttree-fast, iqtree-fast where supported

## Implementation
Pin current OrthoFinder v3, profile both core and incremental assignment, plus standalone full inference. Integrate exact drop-in backends one at a time; preserve search scores/coverage, clustering, rooted species/gene trees, reconciliation and orthology semantics. Batch subprocess invocations and consolidate intermediate parsing safely; fix/verify mcl-fast large graph failure #20 before using it at scale. Optional CPU/GPU per stage; CPU remains default.

## Benchmark and scientific parity plan
Use public 8/32/64/128 species sets, then larger core-assign public panel when budget allows. Compare stock v3, versions with one swapped backend, full suite, and native stock optimizations. Match orthogroup memberships (canonical sets), pairwise orthologues, duplication calls, rooted trees/topology and scores with pinned tolerance; exact IDs across threads. Track time by stage and E2E, memory and disk. >=2x E2E initial target, not a measurement.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
