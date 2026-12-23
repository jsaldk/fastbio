# Write borrowed sequence and header slices to the DB buffers

[MMseqs2](https://github.com/soedinglab/MMseqs2) by Martin Steinegger, Johannes Söding and the MMseqs2 team. See [the tool notes and references](../../README.md).

Write the borrowed payload and newline plus NUL directly through the existing buffered writer. Avoid copying both payloads through scratch. Keep index byte lengths, order, file IDs and lookup handling intact. Compare all components including .index and _h.

Set `FASTBIO_CREATEDB_BORROW=1` for the experimental arm. Unset by default. From tools/mmseqs-fast on an authorized host with the existing Cargo cache, run

```bash
cargo test --offline
cargo build --offline --release
python3 experiments/createdb/replay.py target/release/mmseqs-fast --threads 8
```

The smoke test alternates paired fresh processes and compares all output file digests. Its deterministic synthetic sequences exercise plumbing. Repeat on local representative inputs and compare to the pinned MMseqs2 18-8cc5c release independently. Report the individual walls, median, peak RSS, hardware, flags and any regressions. Reject missing or mismatching outputs. No speed claim until native comparisons are available.
