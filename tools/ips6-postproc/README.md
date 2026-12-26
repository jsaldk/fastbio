# ips6-postproc

Zero-dependency, pure-`std` Rust prototype (MIT) for InterProScan v6 `ADD_XREFS` indexing/lookup and `REPRESENTATIVE_LOCATIONS` selection.

## Scope

- **`index <entries.json> <out.idx>`**: parses InterPro `entries.json` (uniform 6-field objects) into a compact binary index (`IPS6IDX1`) with interned `database`, `type`, and `representative.type` tables, deduplicated `integrated` strings, and a lexicographically sorted 32-byte record array.
- **`lookup <out.idx> <acc>...`**: performs on-disk `O(log N)` binary search over the sorted record array without loading the JSON or string pool into memory, emitting JSON matching the `entries.json` entry schema (`null` for missing accessions).
- **`xref-lookup <interpro_dir> <ipr_acc>...`**: loads `databases.json`, `goterms.json`, `goterms.ipr.json`, `pathways.json`, and `pathways.ipr.json`, resolves GO categories (`P`/`C`/`F`) and pathway databases (`t`/`w`/`k`/`r`), and emits JSON arrays of `{accession, goXRefs, pathwayXRefs}` objects matching `ProcessXrefs.groovy`.
- **`add-xrefs <matches.json> <entries.idx|-> <interpro_dir|-> <out.json> [--go] [--pathways] [--panther-paint <dir|->]`**: end-to-end enrichment matching `ProcessXrefs.groovy` (signature/entry metadata, library version backfill + `PIRSR` override, optional GO/pathway xrefs, optional PANTHER paint annotations, `InterPro-N` skip, and no-match sequence preservation) using the cached `IPS6IDX1` index (or automatic `entries.json` fallback when absent) and streaming `BufWriter` JSON output.
- **`add-xrefs-dir <input_dir> <interpro_dir|-> <panther_paint_dir|-> <add_go_terms> <add_pathways> <output_dir> [--entries-idx <path|->]`**: Nextflow-compatible directory-walk mode matching `bin/add-xrefs.groovy` positional arguments. Recursively collects `*.json` files in deterministic relative-path order, writes `1.json`, `2.json`, ... with `BufWriter`, shares entry/xref/paint caches across the batch, supports `interpro_dir == "-"` (PANTHER-only mode without InterPro metadata), and falls back to reading `entries.json` directly when `entries.idx` is absent.
- **`ips6_postproc::repr`**: unit-tested exact maximum-coverage independent set solver for `REPRESENTATIVE_LOCATIONS` (`max_locations_per_group = 20`, `overlap_threshold = 0.3`, tie-break preferring `representative_rank == 0`, then lower rank sum, then parsimony).

## Build and Test

```sh
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
cargo build --release --offline
```

Output binary: `target/release/ips6-postproc` (519 KB stripped, LTO enabled, zero external crates).

## Usage

```sh
# Build binary index once per InterPro release
ips6-postproc index entries.json entries.idx

# Query one or more accessions directly from disk
ips6-postproc lookup entries.idx ANF00015 IPR000001

# Resolve GO and pathway xrefs for InterPro accessions
ips6-postproc xref-lookup interpro/109.0 IPR000003 IPR000023 IPR999999

# Enrich a combined matches JSON file end-to-end
ips6-postproc add-xrefs matches.json entries.idx interpro/109.0 out.json --go --pathways --panther-paint paint/

# Nextflow-compatible directory-walk mode (matches bin/add-xrefs.groovy args minus classpath)
ips6-postproc add-xrefs-dir inputs/ interpro/109.0 paint/ true true outputs/ --entries-idx entries.idx

# PANTHER-only mode without InterPro metadata
ips6-postproc add-xrefs-dir inputs/ - paint/ false false outputs/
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

## Tranche 2: XRef Metadata Loader and Lookup (InterPro 109.0)

Input: `databases.json`, `goterms.json`, `goterms.ipr.json`, `pathways.json`, and `pathways.ipr.json` (`14,825,459` bytes, 14.1 MiB total; 51,968 GO terms, 14,803 GO-linked IPR entries, 15,855 pathways, 18,925 pathway-linked IPR entries).

- Maps GO category codes `P -> BIOLOGICAL_PROCESS`, `C -> CELLULAR_COMPONENT`, `F -> MOLECULAR_FUNCTION` and pathway database codes `t -> MetaCyc`, `w -> UniPathway`, `k -> KEGG`, `r -> Reactome`.
- Preserves unreferenced non-canonical GO term codes (such as obsolete root `GO:0003673` with category `R`) during load, and fails loudly if a requested accession references a missing term/pathway or unknown code.
- Missing or unannotated accessions emit empty `goXRefs` and `pathwayXRefs` arrays.

```text
Workload (20 IPR keys, 35 GO, 1,388 pathways)  Wall Time    Peak RSS    Output / Notes
---------------------------------------------  -----------  ----------  ----------------------------------------
ips6-postproc xref-lookup (median of 3)        0.17 s       67.8 MiB    20/20 exact JSON match vs Python
Python json.load baseline (median of 3)        0.23 s       89.6 MiB    Full-file cold parse (1.35x slower)
```

## Tranche 3: End-to-End `add-xrefs` (InterPro 109.0 + `combined.json.gz`)

Fixture: 103 sequences (101 real InterProScan v6 `tests/data/combined/combined.json.gz` sequences + 1 synthetic sequence with 3 Pfam hits carrying both GO and pathway xrefs + 1 no-match sequence `{}`), 2,219 matches, 1,935 enriched signatures, 1,159 InterPro entries, 1,047 entry GO xrefs, 250,299 pathway xrefs, and 317 PANTHER GO xrefs (63 paint files).

```text
Workload                                First Run    Warm Median    Peak RSS     Parity vs Python
--------------------------------------  -----------  -------------  -----------  ----------------------------------
Python ProcessXrefs (go+pathways+paint) 4.52 s       5.04 s         653.1 MiB    baseline (27,750,865 bytes)
ips6-postproc add-xrefs (full)          0.64 s       1.12 s         231.2 MiB    exact canonical JSON match
Python ProcessXrefs (entries+dbs only)  -            2.57 s         613.2 MiB    baseline (3,614,293 bytes)
ips6-postproc add-xrefs (min)           -            0.17 s         32.0 MiB     exact canonical JSON match
```

## Tranche 4: Nextflow-Compatible `add-xrefs-dir` Batch Benchmark

Fixture: InterProScan `6.0.3.0` `tests/data/combined/combined.json.gz` (101 sequences, 2,216 matches) split into 10 JSON files with InterPro `109.0`, GO + pathways enabled (`true true`).

```text
Workload                                Warm Median    Peak RSS     Notes
--------------------------------------  -------------  -----------  ---------------------------------------
add-xrefs-dir (prebuilt entries.idx)    0.51 s         88.3 MiB     10/10 outputs (1.json..10.json)
add-xrefs-dir (auto entries.json)       1.31 s         360.0 MiB    10/10 byte-for-byte identical to idx
add-xrefs-dir (interpro_dir = "-")      -              -            10/10 outputs, +10 bytes (trailing LF)
```

Parity vs `combined-with-xrefs.json.gz`: `seq_same=True`, `go_ref=1040` / `go_out=1040`, `entry_acc_same=2214/2216` (fixture uses older InterPro database versions: HAMAP `2025_01` vs `2026_01`, NCBIFAM `18.0` vs `19.0`, PROSITE `2025_01` vs `2026_01`, Pfam `38.1` vs `38.2`, and omits pathway xrefs).

## License

MIT
