# GATK HaplotypeCaller: native PairHMM and assembly kernel pilot

**Queue rank:** 10/10. **Execution:** Queued for implementation; ranks 1–5 have overall priority. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/broadinstitute/gatk ; https://github.com/fulcrumgenomics/fgkl

## Reuse
validated alignment/DP primitives, samtools-fast and bgzip adapter for I/O only where output remains compatible

## Implementation
Pin current GATK and native library versions; profile local assembly, Smith-Waterman, PairHMM and serialization. Evaluate current GKL/fgkl first, add CPU SIMD and opt-in batched CUDA PairHMM/traceback only if residual bottleneck; preserve precision mode, likelihoods, Java/native ABI and default flags; avoid full rewrite until qualified. License audit, compare Parabricks if locally authorized.

## Benchmark and scientific parity plan
Public GIAB chromosome shards/whole-genome where feasible, varied depth and indel/complex loci. Compare tuned GATK and GKL/fgkl CPU; GPU alternative where approved. Exact genotypes/calls and normalized VCF where deterministic, numerical tolerance on quality/likelihood with explicit thresholds and no precision/recall regression on truth. Report stage and E2E time and resource use including startup/transfer. >=2x E2E exploratory target, not evidence.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
