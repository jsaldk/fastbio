# InterProScan: native orchestration and member-database acceleration

**Queue rank:** 1/10. **Execution:** Immediate implementation requested. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/ebi-pf-team/interproscan

## Reuse
hmmer-fast (hmmsearch/hmmscan), phmmer-fast, blastp-fast/RPS BLAST where the pinned member actually uses them, fast sequence parsing

## Implementation
Pin the installed production InterProScan release and latest stable (v5 and v6 interfaces differ). Profile offline stock pipeline per member and orchestrator on novel sequences. First implement an opt-in core runner with local release manifest, content-addressed sequence/member/database-version/flags cache (no network calls), streaming batches, bounded scheduler, deterministic output and resume. Second, audit each enabled member (e.g. Pfam, PANTHER, SMART, SUPERFAMILY, CATH-Gene3D, TIGRFAM/NCBIfam, ProSite, PRINTS, HAMAP, PIRSF; actual availability varies with release/licence): identify actual executable, version, database, postprocessing and whether a FastBio adapter is safe. Replace only supported engines one at a time; keep original for unsupported members, especially member-specific filtering/thresholds. Add standalone CPU and optional CUDA engine dispatch for compatible components; bulk GPU HMM scan only with identical models and threshold semantics. Preserve exact CLI for supported release; no silent approximation. Do not copy restricted member DBs or models.

## Benchmark and scientific parity plan
Public curated UniProt/Swiss-Prot FASTA (small ~100, 1k, 10k, 100k scale), plus permitted local novel proteins; disable remote lookup for fair cold runs. Compare stock, orchestration only, one component at a time, and full combined pipeline, cold/warm caches separately. Test repeated IDs, isoforms, short/long/ambiguous sequences and multiple domains. Compare normalized TSV/JSON/XML/GFF3 as applicable: accession, match intervals, member signatures and InterPro IDs, scores/E-values, sites, GO/pathways, multiplicity, output order if contracted. Record per-member wall time and complete job wall time, CPU-hours, I/O, RSS/VRAM; publish member coverage/fallback matrix. Strict exact annotation set/coordinates and pinned numerical tolerances; no loss in any member. Target >=2x offline E2E and investigate >=5x only if profiled feasible, not a result.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
