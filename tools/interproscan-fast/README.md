# interproscan-fast

Pure-CPU offline core runner, content-addressed cache, and member-adapter scheduler for InterProScan (`MIT` licensed, zero external Rust crates).

This initial release focuses on the offline orchestration layer:

- Local release manifest (`interproscan_version`, member DB versions/paths, adapter kind, flags, batch limits, and qualification status).
- Content-addressed offline cache keyed by `SHA-256(sequence_sha256, member, db_version, flags, adapter)` with atomic writes and **zero network calls**.
- Streaming FASTA parsing with sequence normalization, duplicate-ID handling, within-batch deduplication, and deterministic output ordering.
- Bounded multi-member scheduler (`--jobs`) with safe resume semantics and per-member JSON timing summaries.
- Adapter interface for `hmmer-fast-hmmsearch`, `hmmer-fast-hmmscan`, `phmmer-fast`, and `passthrough` for non-native members (with explicit qualification tracking).

## License

MIT License. See [LICENSE](LICENSE).

## Usage

```text
interproscan-fast manifest init > manifest.tsv
interproscan-fast manifest show --manifest manifest.tsv --format json

interproscan-fast plan \
  --manifest manifest.tsv \
  -i input.fa \
  --cache-dir cache/

interproscan-fast run \
  --manifest manifest.tsv \
  -i input.fa \
  -o results.tsv \
  --cache-dir cache/ \
  --batch-size 500 \
  --jobs 2 \
  --threads 1 \
  --stats-json run_stats.json

interproscan-fast cache stats --cache-dir cache/
interproscan-fast cache clear --cache-dir cache/
```

## Build

```sh
cargo build --release --offline
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
```

For reproducible path-clean release builds, set `--remap-path-prefix` via `RUSTFLAGS` to replace the local source directory prefix with `/build`.

## Member Adapter Qualification

| Member | Adapter | Status | Notes |
| --- | --- | --- | --- |
| Pfam | `hmmer-fast-hmmsearch` | `adapter-ready` | Native HMMER3 `--domtblout` adapter |
| TIGRFAM | `hmmer-fast-hmmsearch` | `adapter-ready` | Native HMMER3 `--domtblout` adapter |
| Gene3D | `hmmer-fast-hmmsearch` | `requires-postprocess` | Needs `cath-resolve-hits` postprocessing |
| PANTHER | `passthrough` | `stock-passthrough` | Member-specific scoring wrapper |
| TMHMM / SignalP / Phobius | `passthrough` | `missing-licensed-binary` | Optional third-party binaries/models |

## Orchestrator Benchmark

Measured on 32 synthetic protein sequences (28 unique, 4 exact duplicates) across 3 member adapters (2 `hmmer-fast-hmmsearch` + 1 `passthrough` local stubs, `--batch-size 16 --jobs 3 --threads 1`) to isolate orchestrator and content-addressed cache overhead without full member-DB scans:

```text
Run    Total Wall (ms)   Cache Hits   Cache Misses   Unique Executed   Batches   Matches
----------------------------------------------------------------------------------------
cold                 7            0             96                84         6        96
warm                 0           96              0                 0         0        96
```

Cold and warm TSV outputs matched byte-for-byte. Cache footprint: 84 entries (20,804 bytes).

## Pfam 33.1 Adapter Parity & Cold/Warm Benchmark

Measured on 10 public InterProScan sample protein sequences (4,997 aa total, 6 from `test_proteins.fasta` and 4 from `test_all_appl.fasta`) against Pfam 33.1 (`pfam_a.hmm`, `--cut_ga --noali --cpu 4`) using `interproscan-fast run --threads 4 --batch-size 500 --jobs 1` with `hmmer-fast 0.3.0` (`hmmer-fast-hmmsearch`) versus stock HMMER 3.3 `hmmsearch`.

```text
Run / Tool                         Wall (ms)   Cache Hits/Misses   Batches   Matches
-------------------------------------------------------------------------------------
interproscan-fast (cold)              15,649               0/10         1        21
interproscan-fast (warm)                   5              10/0          0        21
direct hmmsearch (hmmer-fast 0.3.0)   14,752                n/a       n/a        21
direct hmmsearch (stock HMMER 3.3)    14,119                n/a       n/a        21
```

Parity checks:

- Cold vs warm `interproscan-fast` TSV output: exact byte-for-byte match (3,116 bytes, 22 lines including header).
- `interproscan-fast` TSV vs direct `hmmer-fast` `--domtblout`: exact match on all 21 hits `(seq_id, signature, start, end, score, evalue)`.
- `hmmer-fast 0.3.0` vs stock HMMER 3.3 `--domtblout`: 21/21 exact domain overlap (`only_fast=0`, `only_stock=0`), `max_score_diff=0.000`, `max_env_diff=0`, `max_ali_diff=0`, `max_eval_ratio=1.0000`.
- Cache footprint: 10 entries (2,887 bytes).
- Note: on a 10-sequence query against the full 1.46 GB Pfam 33.1 HMM file, cold runtime is dominated by database load time (`hmmer-fast` 14.8 s vs stock 14.1 s); warm-cache reruns skip the scan entirely (15,649 ms -> 5 ms).

## TIGRFAM 15.0 Adapter Parity & Cold/Warm Benchmark

Measured on the same 10 public InterProScan sample protein sequences (4,997 aa total, 6 from `test_proteins.fasta` and 4 from `test_all_appl.fasta`) against TIGRFAM 15.0 (`TIGRFAMs_HMM.LIB`, 637 MB with pressed `.h3f`/`.h3i`/`.h3m`/`.h3p` indexes, `--cut_tc --noali --cpu 4`) using `interproscan-fast run --threads 4 --batch-size 500 --jobs 1` with `hmmer-fast 0.3.0` (`hmmer-fast-hmmsearch`) versus stock HMMER 3.3 `hmmsearch`.

```text
Run / Tool                         Wall (ms)   Cache Hits/Misses   Batches   Matches
-------------------------------------------------------------------------------------
interproscan-fast (cold)               6,713               0/10         1         5
interproscan-fast (warm)                   2              10/0          0         5
direct hmmsearch (hmmer-fast 0.3.0)    6,470                n/a       n/a         5
direct hmmsearch (stock HMMER 3.3)     5,134                n/a       n/a         5
```

Parity checks:

- Cold vs warm `interproscan-fast` TSV output: exact byte-for-byte match (839 bytes, 6 lines including header).
- `interproscan-fast` TSV vs direct `hmmer-fast` `--domtblout`: exact match on all 5 hits `(seq_id, signature, env_from, env_to, dom_score, i-Evalue)`.
- `hmmer-fast 0.3.0` vs stock HMMER 3.3 `--domtblout`: 5/5 exact domain overlap (`only_fast=0`, `only_stock=0`), `max_score_diff=0.000`, `max_env_diff=0`, `max_ali_diff=0`, `max_eval_ratio=1.0000`.
- Cache footprint: 10 entries (2,054 bytes).
- Note: cold runtime is dominated by database load/scan time (`hmmer-fast` 6.5 s vs stock 5.1 s); warm-cache reruns skip the scan entirely (6,713 ms -> 2 ms, 3,356×).

## Gene3D 4.2.0 Adapter Parity & Cold/Warm Benchmark

Measured on the same 10 public InterProScan sample protein sequences (4,997 aa total) against Gene3D 4.2.0 (`gene3d_main.hmm`, 5.0 GB with pressed `.h3f`/`.h3i`/`.h3m`/`.h3p` indexes, `--noali --cpu 4`; raw HMMER3 stage prior to `cath-resolve-hits` postprocessing, since `gene3d_main.hmm` omits `GA`/`TC`/`NC` cutoffs) using `interproscan-fast run --threads 4 --batch-size 500 --jobs 1` with `hmmer-fast 0.3.0` (`hmmer-fast-hmmsearch`) versus stock HMMER 3.3 `hmmsearch`.

```text
Run / Tool                         Wall (ms)   Cache Hits/Misses   Batches   Matches
-------------------------------------------------------------------------------------
interproscan-fast (cold)              55,776               0/10         1     3,066
interproscan-fast (warm)                   8              10/0          0     3,066
direct hmmsearch (hmmer-fast 0.3.0)   52,903                n/a       n/a     3,066
direct hmmsearch (stock HMMER 3.3)    54,494                n/a       n/a     3,066
```

Parity checks:

- Cold vs warm `interproscan-fast` TSV output: exact byte-for-byte match (456,142 bytes, 3,067 lines including header).
- `interproscan-fast` TSV vs direct `hmmer-fast` `--domtblout`: exact match on all 3,066 hits `(seq_id, signature, env_from, env_to, dom_score, i-Evalue)`.
- `hmmer-fast 0.3.0` vs stock HMMER 3.3 `--domtblout`: 3,066/3,066 exact domain overlap (`only_fast=0`, `only_stock=0`), `max_score_diff=0.000`, `max_env_diff=0`, `max_ali_diff=0`, `max_eval_ratio=1.0000`.
- Cache footprint: 10 entries (167,814 bytes).
- Note: raw HMMER3 stage is slightly faster than stock on this 5.0 GB DB (`hmmer-fast` 52.9 s vs stock 54.5 s); warm-cache reruns skip the scan entirely (55,776 ms -> 8 ms, 6,972×). Gene3D remains marked `requires-postprocess` until `cath-resolve-hits` is wired in.

## Safety & Offline Guarantee

- No HTTP clients, sockets, or remote lookup calls.
- CPU-default execution; requesting `--device gpu` or `--device auto` prints an explicit fallback notice and reports `"effective_device": "cpu"` in `--stats-json`.
- Output TSV rows are sorted deterministically by `(seq_idx, member_idx, signature, start, end)`.
