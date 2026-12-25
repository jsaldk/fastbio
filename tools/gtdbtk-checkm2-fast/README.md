# gtdbtk-checkm2-fast

Pinned GTDB-Tk and CheckM2 pipeline adapter, separate manifest validator, component qualification registry, content-addressed checkpoint helper, and deterministic streaming smoke harness written in dependency-free standard-library Rust (`MIT` licensed).

## Scope

This crate is a CPU-default adapter and contract layer. It does not bundle or redistribute GTDB-Tk reference packages, CheckM2 DIAMOND databases, or CheckM2 ML weights.

- **Separate manifests:** `gtdbtk` and `checkm2` release/data manifests are strictly distinct and validated independently. Cross-pipeline keys and mismatched `PIPELINE` declarations fail immediately.
- **Explicit component swaps:** FastBio component binaries (`prodigal-fast`, `hmmer-fast`, `diamond-fast`, `fastani-fast`, `mash-fast`) are only selected when explicitly listed via `--allow-fastbio`; missing or unqualified components retain the stock path.
- **Device policy:** Pure-CPU default (`--device cpu`). Requesting `--device gpu` or `--device auto` safely falls back to CPU and reports why.
- **Deterministic streaming & checkpoints:** Genome IDs, gene calls, marker hits, ANI hits, and KO vectors are emitted in deterministic sorted order. Per-genome checkpoints are keyed by `SHA-256(pipeline | genome_id | input_sha256 | manifest_sha256 | component_sig)` and written atomically via temp file + rename.
- **Retained upstream stages:** GTDB-Tk phylogenetic placement and CheckM2 ML inference remain bound to pinned local upstream tools and weights.

## License

MIT License. See [LICENSE](LICENSE).

## Usage

```text
gtdbtk-checkm2-fast validate-manifest --pipeline <gtdbtk|checkm2> --manifest <FILE> [OPTIONS]
gtdbtk-checkm2-fast inspect-components [--allow-fastbio LIST] [--bin-dir DIR] [--device cpu|gpu|auto] [--json]
gtdbtk-checkm2-fast smoke [--checkpoint-dir DIR] [--json]
```

Exit status is `0` when all checks pass, `1` on manifest/parity validation failure, and `2` on CLI or I/O error.

### Manifest schemas

GTDB-Tk (`PIPELINE=gtdbtk`):

```text
PIPELINE=gtdbtk
RELEASE_VERSION=2.3.2
UPSTREAM_COMMIT=<pinned-commit>
DATA_RELEASE=r214
DATA_ROOT=/path/to/gtdbtk_data
LICENSE=GPL-3.0
```

CheckM2 (`PIPELINE=checkm2`):

```text
PIPELINE=checkm2
RELEASE_VERSION=1.0.1
UPSTREAM_COMMIT=<pinned-commit>
MODEL_VERSION=checkm2-v1.0.1
DATA_ROOT=/path/to/checkm2_data
DIAMOND_DB=CheckM2_database/uniref100.KO.1.dmnd
MODELS_DIR=/path/to/checkm2_models
LICENSE=GPL-3.0
```

## Build and test

```sh
cargo build --release --offline
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
```

For reproducible path-clean release builds, set `--remap-path-prefix` via `RUSTFLAGS` to replace the local source directory prefix with `/build`.

## Component parity and timing receipts

Measured on a 128-core Linux x86_64 host (3-run median wall time, CPU-only mode) using three deterministic 1 Mbp synthetic bacterial genomes (GC 40%, 50%, 65%; 3,407 total predicted genes: 1,022 / 1,008 / 1,377) and the GTDB-Tk `r214` marker HMM sets (`Pfam-A.hmm`, 16 profiles; `tigrfam.hmm`, 152 profiles).

| Component | Workload | Stock (1t) | Stock (8t) | FastBio (1t) | FastBio (8t) | Speedup | Parity |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `prodigal-fast 0.3.0` vs Prodigal `V2.6.3` | 3 x 1 Mbp (`-p single -f gff -q`, 3,407 genes) | 5.984 s | n/a | 0.758 s | 0.579 s | **7.90x** (1t) / **10.33x** (8t vs 1t) | Byte-exact `cmp` on `.faa` and `.gff` (1t & 8t) |
| `hmmer-fast 0.3.0` vs HMMER `3.3.2` (`hmmsearch`) | GTDB-Tk `r214` `Pfam-A.hmm` (16 profiles x 3,407 proteins, `-E 10 --domtblout`) | 0.165 s | 0.215 s | 0.115 s | 0.064 s | **1.44x** (1t) / **3.34x** (8t) | Byte-exact non-comment `--domtblout` (1/1 rows; 1t & 8t) |
| `hmmer-fast 0.3.0` vs HMMER `3.3.2` (`hmmsearch`) | GTDB-Tk `r214` `tigrfam.hmm` (152 profiles x 3,407 proteins, `-E 10 --domtblout`) | 1.967 s | 1.771 s | 1.117 s | 0.465 s | **1.76x** (1t) / **3.81x** (8t) | Byte-exact non-comment `--domtblout` (4/4 rows; 1t & 8t) |

Note: synthetic ORFs produce only weak random hits at `-E 10` (0 hits at `E <= 1e-3`); full real-genome GTDB-Tk `r214` marker aggregation and CheckM2 end-to-end validation remain gated on production reference packages.

## Hardening verification

Release tests cover atomic checkpoint resume without overwriting valid outputs, rejection of corrupted or truncated manifests and version drift with non-zero exit codes, and clean removal of temporary checkpoint files (`cargo clippy --all-targets --offline -- -D warnings` clean; `cargo test --release --offline`: 9 unit + 3 CLI resilience integration tests passed).
