# Share a single exhaustive target roster across queries

[MMseqs2](https://github.com/soedinglab/MMseqs2) by Martin Steinegger, Johannes Söding and the MMseqs2 team. See [the tool notes and references](../../README.md).

For prefilter mode 2 only, use one immutable row instead of cloning the target roster per query. Candidate storage falls from Q times T entries to T. The alignment output can still grow quadratically. Keep the actual query index, identity checks and full target database. Applies to search and easy-search. Check self and distinct database cases.

Set `FASTBIO_SEARCH_SHARED=1` for the experimental arm. Unset by default. From tools/mmseqs-fast on an authorized host with the existing Cargo cache, run

```bash
cargo test --offline
cargo build --offline --release
python3 experiments/search/replay.py target/release/mmseqs-fast --threads 8
```

The smoke test alternates paired fresh processes and compares all output file digests. Its deterministic synthetic sequences exercise plumbing. Repeat on local representative inputs and compare to the pinned MMseqs2 18-8cc5c release independently. Report the individual walls, median, peak RSS, hardware, flags and any regressions. Reject missing or mismatching outputs. No speed claim until native comparisons are available.
