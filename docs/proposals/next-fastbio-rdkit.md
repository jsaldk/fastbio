# RDKit: target expensive conformer, fingerprint and similarity kernels

**Queue rank:** 9/10. **Execution:** Queued for implementation; ranks 1–5 have overall priority. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/rdkit/rdkit

## Reuse
native linear algebra and structure/SMILES helpers only when semantics validated

## Implementation
Profile ETKDG bounds smoothing/embedding, MMFF optimization, fingerprint generation and batched Tanimoto separately. Start CPU SIMD dense/sparse bitset similarity and parallel conformer batches; optional CUDA for large batches/dense matrices and validated force kernels. Preserve stereochemistry, aromaticity, charge, seed and fallback behavior; keep RDKit parsing as authoritative where implementation not exact; target selected APIs rather than a full rewrite.

## Benchmark and scientific parity plan
Public ChEMBL-like permitted molecules stratified by size/rings/charge/stereochemistry, duplicates and invalid inputs. Exact fingerprints and Tanimoto top-k (tie policy), conformer counts/stereochemistry/energy and RMSD distributions at pinned seeds, no lost valid molecules. Stock optimized multithread RDKit as comparator, report time incl. parsing/transfer, memory, throughput; no claims before evidence.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
