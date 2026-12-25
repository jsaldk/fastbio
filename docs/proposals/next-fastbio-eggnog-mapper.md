# eggNOG-mapper: native search and indexed annotation expansion

**Queue rank:** 3/10. **Execution:** Queued for implementation; ranks 1–5 have overall priority. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/eggnogdb/eggnog-mapper

## Reuse
diamond-fast, hmmer-fast, prodigal-fast where selected by upstream

## Implementation
Pin mapper and database versions; profile seed search versus SQLite/expansion and output. Use exact-compatible DIAMOND backend on CPU/GPU, batched indexed joins with bounded memory, local read-only database and stable taxonomic filtering, no remote access. Retain all supported flags and deterministic annotation order, cache only version-keyed results. Keep upstream fallback for unsupported modes.

## Benchmark and scientific parity plan
Public 1k/10k/100k protein mixes including no-hit and multi-hit cases; optional million scale after storage check. Compare stock current mapper with stock/native search-only, expansion-only, full path. Exact canonical seed orthologues, taxonomic scopes, EC/GO/KEGG/COG terms, scores and missing values; verify CPU/GPU consistency. Separate cold/warm and search/expansion time, database I/O and memory. >=2x E2E initial target.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
