# Expose query parallelism in small alignment batches

[MMseqs2](https://github.com/soedinglab/MMseqs2) by Martin Steinegger, Johannes Söding and the MMseqs2 team. See [the tool notes and references](../../README.md).

Replace the fixed 16-query work claim with 1 to 16 queries based on four waves per worker. Leave per-query treatment, the existing matcher and output order intact. The optional switch affects all callers of the batched CPU aligner. Include 1, 8, 16, 17 and large query batches when measuring.

Set `FASTBIO_EASY_SEARCH_WAVES=1` for the experimental arm. Unset by default. From tools/mmseqs-fast on an authorized host with the existing Cargo cache, run

```bash
cargo test --offline
cargo build --offline --release
python3 experiments/easy-search/replay.py target/release/mmseqs-fast --threads 8
```

The smoke test alternates paired fresh processes and compares all output file digests. Its deterministic synthetic sequences exercise plumbing. Repeat on local representative inputs and compare to the pinned MMseqs2 18-8cc5c release independently. Report the individual walls, median, peak RSS, hardware, flags and any regressions. Reject missing or mismatching outputs. No speed claim until native comparisons are available.
