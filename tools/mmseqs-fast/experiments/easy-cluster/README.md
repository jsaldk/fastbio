# Move initial member vectors into the final cascade

[MMseqs2](https://github.com/soedinglab/MMseqs2) by Martin Steinegger, Johannes Söding and the MMseqs2 team. See [the tool notes and references](../../README.md).

Consume the owned first step at final merge instead of cloning every cluster. Keep exactly the same append, representative and member order. The earlier linear clustering step and all search passes stay unchanged. Compare peak RSS and wall time on low and high redundancy inputs.

Set `FASTBIO_CLUSTER_MOVE=1` for the experimental arm. Unset by default. From tools/mmseqs-fast on an authorized host with the existing Cargo cache, run

```bash
cargo test --offline
cargo build --offline --release
python3 experiments/easy-cluster/replay.py target/release/mmseqs-fast --threads 8
```

The smoke test alternates paired fresh processes and compares all output file digests. Its deterministic synthetic sequences exercise plumbing. Repeat on local representative inputs and compare to the pinned MMseqs2 18-8cc5c release independently. Report the individual walls, median, peak RSS, hardware, flags and any regressions. Reject missing or mismatching outputs. No speed claim until native comparisons are available.
