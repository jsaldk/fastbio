# Use an exact two-byte cutoff for linclust seeds

[MMseqs2](https://github.com/soedinglab/MMseqs2) by Martin Steinegger, Johannes Söding and the MMseqs2 team. See [the tool notes and references](../../README.md).

Compute the cutoff and inclusive tie population in two byte passes. Only use the pilot above 255 k-mers and rank 15. Preserve the existing iteration direction, tie handling and emitted positions. This CPU extraction path is shared with the cascaded redundancy step. Compare short, long, repetitive and sparse cohorts separately.

Set `FASTBIO_LINCLUST_BUCKETS=1` for the experimental arm. Unset by default. From tools/mmseqs-fast on an authorized host with the existing Cargo cache, run

```bash
cargo test --offline
cargo build --offline --release
python3 experiments/easy-linclust/replay.py target/release/mmseqs-fast --threads 8
```

The smoke test alternates paired fresh processes and compares all output file digests. Its deterministic synthetic sequences exercise plumbing. Repeat on local representative inputs and compare to the pinned MMseqs2 18-8cc5c release independently. Report the individual walls, median, peak RSS, hardware, flags and any regressions. Reject missing or mismatching outputs. No speed claim until native comparisons are available.
