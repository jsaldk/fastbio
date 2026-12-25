# gzip/BGZF: shared high-throughput native compressed biosequence I/O

**Queue rank:** 7/10. **Execution:** Immediate implementation requested. **Status:** proposal / not yet implemented or benchmarked.

## Upstream
https://github.com/mxmlnkn/rapidgzip ; https://github.com/ebiggers/libdeflate ; https://github.com/madler/pigz ; https://github.com/samtools/htslib

## Reuse
existing FastBio FASTA/FASTQ/BAM parsing in seqkit-fast, fastp-fast, samtools-fast, cutadapt-fast and assemblers where compatible

## Implementation
Start with a standalone CPU gzip/BGZF reader/writer adapter and benchmark libdeflate, pigz, rapidgzip, stock gzip and htslib bgzip; profile decompression versus filesystem and parsing before rewriting. Add bounded parallel block decoding/encoding, backpressure, fused parse/index where format permits, stable order, streaming stdin/stdout and robust CRC/truncation handling. Optional CUDA batched decompression/compression only if workload and existing open-compatible implementation justify transfer cost; never substitute an incompatible format. Preserve gzip multi-member semantics and BGZF block/virtual offset/index contracts; add shared reusable internal API. Evaluate license/linkage, no new dependency in default binary without approval.

## Benchmark and scientific parity plan
Public FASTA/FASTQ/BGZF/BAM or generated 1/10/100 GB shards, incompressible, repetitive, multi-member, block-boundary, bad CRC/truncation and pipes. Byte-identical uncompressed stream; verify gzip interoperability and BGZF virtual offsets/random seeks (index regenerated or unchanged where required), record equality, errors and deterministic behavior. Compression bytes may differ unless format contract requires identical bytes; compare ratios and levels. Measure end-to-end read-parse-write time including disk/cache, throughput, RSS, CPU-h; test one real pipeline. Baseline tuned rapidgzip/pigz/htslib/libdeflate, not only single-thread gzip. Adopt CPU/GPU only with demonstrated end-to-end wins.

## Shared acceptance gates
- Pin exact upstream versions, commit IDs, data/weights/licences and compiler/build flags. No redistributed restricted material or unapproved hosted services.
- Preserve upstream CLI, defaults and scientific semantics; CPU-default native implementation with explicit `--device cpu|gpu|auto` where relevant, safe CPU fallback and honest device reporting. Unsupported modes stay stock, clearly reported.
- Reuse existing FastBio binaries/kernels instead of duplicating them. Establish baseline on unmodified upstream plus current best open implementation, with tuned thread counts, same inputs/settings and comparable hardware. Report CPU 1/8/16 threads or justified alternatives and available CUDA devices; cold and warm runs, medians/repeats, peak RAM/VRAM, disk/scratch, CPU/GPU utilization, actual time to result. Record version/command/hardware/seed and checksums, include negative results.
- No silent heuristic changes, degraded scientific output, inflated speedups, or default promotion before parity. For stochastic outputs pre-register tolerances and use repeated matched seeds.
- Use small fixtures and CPU tests first, bounded jobs on appropriate local compute, never interfere with priority training, do not overload GPU nodes with heavy CPU workloads, enforce disk/resource limits. Native lead reports real PR commits and job IDs/results; no fabricated receipts.
- Required before ready-for-review: functional implementation, CLI tests, failure/fallback tests, per-stage profiling, matched end-to-end results and parity, license/NOTICE audit, reproducible benchmark script/receipt.
