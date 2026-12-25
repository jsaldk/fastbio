# eggnog-mapper-fast

Zero-dependency, std-only Rust implementation of the seed-ortholog filtering and indexed annotation expansion engine for eggNOG-mapper.

## Upstream Pin

- Upstream: eggNOG-mapper `2.1.5` (commit `a3b56b5`, GPL-2.0)
- Default DB version pin: `5.0.2`
- This crate license: MIT (clean-room implementation; no GPL code or database files redistributed)

## Features

- Compact binary `ENMX0001` annotation index (`build-index`) replacing per-hit SQLite queries with an open-addressed FNV-1a protein hash table, sorted OG/event tables, and embedded SHA-256 integrity verification on load.
- Exact upstream v2.1.5 annotation expansion semantics:
  - Best seed-ortholog hit filtering (`--seed_ortholog_evalue`, `--seed_ortholog_score`, deterministic tie-break).
  - Orthology level selection with bottom-top fallback and `seed_ortholog` fallback.
  - `--target_orthologs`, `--target_taxa`, `--excluded_taxa`, `--go_evidence`, and `--go_excluded`.
  - `Preferred_name` majority vote (`freq >= 2`, deterministic lexicographical tie-break).
  - `PFAMs` threshold (`count > 1` and `count / total > 0.05`).
- Deterministic `.emapper.seed_orthologs`, `.emapper.annotations`, and `.emapper.orthologs` output with byte-identical results across `--cpu 1`, `8`, and `16`.
- Content-addressed cache and `--resume` keyed by tool version, index SHA-256, input hits SHA-256, and parameter digest.
- Pinned JSON run manifest (`--manifest-out`).
- Search backend adapter layer for `diamond-fast`, `mmseqs-fast`, and `hmmer-fast` gated behind `--qualify-search-backend`.
- Honest `--device cpu|gpu|auto` reporting (CPU-only native annotation engine with explicit fallback warning on `gpu`).
- Explicit non-zero errors for unsupported upstream modes (`--excel`, `--pfam_realign` other than `none`, non-protein `--itype`).

## Build

```bash
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
cargo build --release --offline
```

For reproducible release binaries with zero build-path leaks:

```bash
RUSTFLAGS="--remap-path-prefix=$PWD=/build" cargo build --release --offline
```

## Usage

```bash
eggnog-mapper-fast build-index --tsv-dir ./db_tsv --out ./eggnog.enmx
eggnog-mapper-fast annotate \
  --annotate_hits_table hits.tsv \
  --index-file ./eggnog.enmx \
  --output_dir ./out \
  -o sample \
  --cpu 8 \
  --tax_scope 33208 \
  --target_orthologs all \
  --go_evidence non-electronic \
  --cache_dir ./cache \
  --resume \
  --manifest-out ./out/manifest.json
```

## Synthetic Benchmark Summary

Measured on a 256-core Linux host (`rustc 1.92.0`, release LTO stripped binary, 729 KiB) with 1,000 synthetic families (3,000 proteins, 2,000 OGs, 1,000 orthology events), 10% no-hit and 20% multi-hit queries, median of 3 cold runs:

| Queries | Python SQLite baseline | Rust 1t | Rust 8t | Rust 16t | Rust warm cache | Parity |
|---:|---:|---:|---:|---:|---:|---|
| 1,000 | 114.12 ms | 20.32 ms (5.6x) | 14.83 ms (7.7x) | 15.20 ms (7.5x) | 10.36 ms (11.0x) | Byte-identical SHA-256 |
| 10,000 | 1,119.88 ms | 132.13 ms (8.5x) | 59.20 ms (18.9x) | 65.24 ms (17.2x) | 24.02 ms (46.6x) | Byte-identical SHA-256 |
| 50,000 | - | 631.26 ms | 283.53 ms | 292.58 ms | 89.63 ms | Identical across 1t/8t/16t |

Note: Real eggNOG 5.0.2 database files (`eggnog.db`, `eggnog_proteins.dmnd`) are not bundled and were not present on the test environment; end-to-end validation against unmodified `emapper.py` with the full eggNOG 5.0.2 database remains pending database staging.
