# ips6-postproc

Zero-dependency, pure-`std` Rust prototype (MIT) for InterProScan v6 `ADD_XREFS` indexing/lookup and `REPRESENTATIVE_LOCATIONS` selection.

## Scope

- **`index <entries.json> <out.idx>`**: parses InterPro `entries.json` (uniform 6-field objects) into a compact binary index (`IPS6IDX1`) with interned `database`, `type`, and `representative.type` tables, deduplicated `integrated` strings, and a lexicographically sorted 32-byte record array.
- **`lookup <out.idx> <acc>...`**: performs on-disk `O(log N)` binary search over the sorted record array without loading the JSON or string pool into memory, emitting JSON matching the `entries.json` entry schema (`null` for missing accessions).
- **`ips6_postproc::repr`**: unit-tested exact maximum-coverage independent set solver for `REPRESENTATIVE_LOCATIONS` (`max_locations_per_group = 20`, `overlap_threshold = 0.3`, tie-break preferring `representative_rank == 0`, then lower rank sum, then parsimony).

## Build and Test

```sh
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
cargo build --release --offline
```

Output binary: `target/release/ips6-postproc` (397 KB stripped, LTO enabled, zero external crates).

## Usage

```sh
# Build binary index once per InterPro release
ips6-postproc index entries.json entries.idx

# Query one or more accessions directly from disk
ips6-postproc lookup entries.idx ANF00015 IPR000001
```

## Measured Benchmarks (InterPro 109.0 `entries.json`)

Input: 500,389 entries, `101,845,566` bytes (97.1 MiB).

```text
Workload                          Wall Time    Peak RSS    Output / Notes
--------------------------------  -----------  ----------  --------------------------------------
Cold index (entries.json -> idx)  0.63 s       143.0 MiB   43,105,840 bytes (42.3% of JSON)
Single lookup (ANF00015)          <10 ms       1.0 MiB     1/1 exact JSON match
Batch lookup (101 keys)           10.4 ms      1.0 MiB     101/101 exact match vs Python json.load
Python json.load (101 keys)       2.28 s       605.7 MiB   Baseline full-file parse
```

Note: In the InterProScan v6 AntiFam smoke trace, JVM-based `ADD_XREFS` took 5.8 s realtime (8 s duration, 816.3 MB peak RSS) and `REPRESENTATIVE_LOCATIONS` took 3.9 s realtime (5.6 s duration, 433.4 MB peak RSS).

## License

MIT
