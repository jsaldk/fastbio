# interproscan-fast

Pure-CPU offline core runner, content-addressed cache, and member-adapter scheduler for InterProScan (`MIT` licensed, zero external Rust crates).

The cache includes the manifest's InterProScan release. Old unversioned entries stay
on disk and are treated as misses on the first run. Duplicate sequences require
one lookup per member. Output IDs, hit counts and ordering remain per input record.
This isolation is preparatory work for side-by-side testing of release manifests.
It does not install or validate the v6 workflow or any member databases.

This initial release focuses on the offline orchestration layer:

- Local release manifest (`interproscan_version`, member DB versions/paths, adapter kind, flags, batch limits, and qualification status).
- Content-addressed offline cache keyed by `SHA-256(interproscan_version, sequence_sha256, member, db_version, flags, adapter)` with atomic writes and **zero network calls**.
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

## Additional Member DB Inventory & Tranche 4 Parity

Read-only inventory of InterProScan `5.48-83.0` member databases and local binaries (excluding already-benchmarked Pfam `33.1`, TIGRFAM `15.0`, and Gene3D `4.2.0`):

```text
Member        Version    Format / Size                 Local Binary Status                 HMMER3 Runnable
-----------------------------------------------------------------------------------------------------------
SFLD          4          HMMER3/f, 50 MB (299 hmm)     sfld_postprocess present            yes (pressed .h3*)
HAMAP         2020_05    HMMER3/f, 356 MB (2,346 hmm)  hamap.prf + profiles present        yes (pressed .h3*)
PIRSF         3.10       HMMER3/f, 581 MB (3,283 hmm)  pirsf.pl + PIRSF.pm present         yes (pressed .h3*)
SUPERFAMILY   1.75       HMMER3/b, 1.2 GB (15,438 hmm) superfamily/1.75 scripts present    yes (pressed .h3*)
PANTHER       15.0       HMMER3, 28 GB                 panther_score.py present            yes (pressed .h3*)
SMART         7.1        HMMER2.0, 70 MB (+37 MB bin)  hmmer2/2.3.2 present                no (HMMER2 format)
CDD           3.18       RPS-BLAST DB, 1.8 GB          rpsblast + rpsbproc present         no (RPS-BLAST)
PRINTS        42.0       kdat/pval, 118 MB             fingerPRINTScan present             no (PRINTS)
ProSite       2019_11    prosite.dat, 46 MB            pfsearchV3/pfscanV3/ps_scan.pl      no (profiles)
Phobius       1.01       data dir empty                bin dir empty (missing licensed)    no
SignalP       4.1        no data dir                   bin dir empty (missing licensed)    no
TMHMM         2.0c       data dir empty                bin dir empty (missing licensed)    no
```

`mobidb` `2.0` and `ncoils` `2.2.1` binaries are also present without separate `data/` directories; `FunFam` is not present in `5.48-83.0`.

Parity, cold/warm scaling, and peak RSS were measured on 11 unique public InterProScan sample protein sequences (5,228 aa total: 6 from `test_proteins.fasta` and 5 from `test_all_appl.fasta`) using `interproscan-fast run --threads 4 --batch-size 500 --jobs 1` with `hmmer-fast 0.3.0` (`hmmer-fast-hmmsearch`) versus stock HMMER 3.3 `hmmsearch` (raw HMMER3 stage prior to member-specific postprocessing):

```text
Member (flags)             Cold (ms)  Cold RSS  Warm (ms)  Warm RSS  Speedup  Fast (ms/MB)   Stock (ms/MB)  Hits  Parity
------------------------------------------------------------------------------------------------------------------------
SFLD 4 (--cut_ga)                520   21.0 MB          4    2.0 MB     130x     528 / 22.0     346 / 10.0     1   1/1 exact
HAMAP 2020_05 (--noali)        3,906   40.4 MB          5    1.0 MB     781x   3,981 / 38.3   3,163 / 23.6    84  84/84 exact
PIRSF 3.10 (--noali)           6,418   70.2 MB          4    2.0 MB   1,605x   6,326 / 70.2   4,576 / 41.1    61  61/61 exact
```

Parity details (all 3 member DBs):

- Cold vs warm `interproscan-fast` TSV output: exact byte-for-byte match (SFLD: 242 bytes / 2 lines; HAMAP: 12,450 bytes / 85 lines; PIRSF: 8,905 bytes / 62 lines).
- `interproscan-fast` TSV vs direct `hmmer-fast` `--domtblout`: exact match on all hits `(seq_id, signature, env_from, env_to, dom_score, i-Evalue)`.
- `hmmer-fast 0.3.0` vs stock HMMER 3.3 `--domtblout`: `only_fast=0`, `only_stock=0`, `max_score_diff=0.000`, `max_ali_diff=0`, `max_eval_ratio=1.0000`.
- Cache footprint (11 entries each): SFLD 1,947 bytes; HAMAP 6,303 bytes; PIRSF 5,223 bytes.
- Verification: `cargo clippy --all-targets --offline -- -D warnings` passed (0 warnings) and `cargo test --release --offline` passed (11/11).

## Tranche 5: SUPERFAMILY 1.75 Parity & PANTHER 15.0 Compatibility

Measured on the same 11 unique public InterProScan sample protein sequences (5,228 aa total: 6 from `test_proteins.fasta` and 5 from `test_all_appl.fasta`) against SUPERFAMILY 1.75 (`hmmlib_1.75`, 1.2 GB `HMMER3/b` with pressed `.h3f`/`.h3i`/`.h3m`/`.h3p` indexes, 15,438 models, `--noali --cpu 4`; raw HMMER3 stage prior to SUPERFAMILY postprocessing) using `interproscan-fast run --threads 4 --batch-size 500 --jobs 1` with `hmmer-fast 0.3.0` (`hmmer-fast-hmmsearch`) versus stock HMMER 3.3 `hmmsearch`:

```text
Member (flags)                 Cold (ms)  Cold RSS  Warm (ms)  Warm RSS  Speedup  Fast (ms/MB)    Stock (ms/MB)   Hits   Parity
-------------------------------------------------------------------------------------------------------------------------------------
SUPERFAMILY 1.75 (--noali)        12,887   37.8 MB          2    2.0 MB   6,444x  12,870 / 38.0   14,255 / 10.0   1,132  1,132/1,132 exact
```

Parity details:

- Cold vs warm `interproscan-fast` TSV output: exact byte-for-byte match (165,870 bytes / 1,133 lines including header).
- `interproscan-fast` TSV vs direct `hmmer-fast` `--domtblout`: exact match on all 1,132 hits `(seq_id, signature, env_from, env_to, dom_score, i-Evalue)` using accession when present.
- `hmmer-fast 0.3.0` vs stock HMMER 3.3 `--domtblout`: 1,132/1,132 exact domain overlap (`only_fast=0`, `only_stock=0`), `max_score_diff=0.000`, `max_env_diff=0`, `max_ali_diff=0`, `max_eval_ratio=1.0000`.
- Cache footprint: 11 entries (56,558 bytes).
- Note: on SUPERFAMILY 1.75, raw `hmmer-fast` is slightly faster than stock HMMER 3.3 (`12,870 ms` vs `14,255 ms`, `1.11x`); warm-cache reruns skip the scan entirely (`12,887 ms` -> `2 ms`, `6,444x`).

PANTHER 15.0 read-only index and metadata check (no full DB scan performed):

- `panther.hmm` (28 GB) is standard `HMMER3/f [3.1b2 | February 2015]` amino format (`LENG 418`, `MM yes`, `CONS yes`, `MAP yes`, no `GA`/`TC`/`NC` cutoffs in the inspected first model header), accompanied by `names.tab` (6.6 MB) and pressed HMMER3 index files `panther.hmm.h3f` (4.5 GB), `panther.hmm.h3i` (6.2 MB), `panther.hmm.h3m` (12 GB), and `panther.hmm.h3p` (14 GB) (57 GB total directory footprint).
- Status: format-compatible with `hmmer-fast-hmmsearch` for raw HMMER3 scanning, but left as `passthrough` (`stock-passthrough`) pending `panther_score.py` subfamily/tree scoring integration and a dedicated high-IO benchmark.
- Verification: `cargo clippy --all-targets --offline -- -D warnings` passed (0 warnings) and `cargo test --release --offline` passed (11/11).

## Tranche 6: Pfam 33.1 Batch-Size Scaling & Cache Invalidation

Measured on warm OS page cache against Pfam 33.1 (`pfam_a.hmm`, 1.46 GB, `--cut_ga --noali`) comparing `interproscan-fast run --batch-size 500 --jobs 1` (`hmmer-fast 0.3.0`) cold/warm against direct `hmmer-fast 0.3.0` and stock HMMER 3.3 `hmmsearch` across `--threads 4` and `--threads 8`.

Input construction (explicitly synthetic-mutated past 11 seeds so `interproscan-fast` cold executes every sequence without deduplicating back to 11):

- `N=11` (5,228 aa): the 11 unique public InterProScan sample sequences (6 from `test_proteins.fasta` and 5 from `test_all_appl.fasta`).
- `N=44` (20,912 aa) and `N=110` (52,280 aa): those 11 public seeds plus deterministic single-site mutated variants (`_v1`..`_v3` and `_v1`..`_v9`) preserving sequence length and composition with distinct SHA-256 hashes (`unique_executed == N` verified on every cold run).

```text
  N  Threads  Cold (ms)  Cold RSS  Warm (ms)  Warm RSS  Fast (ms/MB)   Stock (ms/MB)  Fast/Stock  Warm vs Cold  Hits  Parity
--------------------------------------------------------------------------------------------------------------------------------
 11        4     15,382   35.2 MB          4    2.0 MB  14,993 / 31.7  15,281 /  9.0       1.02x        4,010x    22  22/22 exact
 11        8     14,817   33.2 MB          3    2.0 MB  14,791 / 33.3  23,817 / 15.0       1.61x        4,304x    22  22/22 exact
 44        4     16,403   94.4 MB          5    2.0 MB  16,183 / 91.7  20,489 /  9.0       1.27x        3,582x    87  87/87 exact
 44        8     15,356   92.8 MB          5    2.0 MB  15,097 / 94.8  30,173 / 14.0       2.00x        3,278x    87  87/87 exact
110        4     17,394   92.5 MB          6    2.0 MB  16,949 / 98.8  29,217 / 18.1       1.72x        2,868x   221  221/221 exact
110        8     16,523  154.2 MB          6    2.0 MB  16,517 / 164.6 40,567 / 16.0       2.46x        2,593x   221  221/221 exact
```

Key observations:

- Parity: 100% exact domain overlap across all 6 configurations (`only_fast=0`, `only_stock=0`, `max_score_diff=0.000`, `max_env_diff=0`, `max_eval_ratio=1.0000`) and byte-for-byte cold vs warm TSV equality.
- Crossover & scaling: on warm page cache, `hmmer-fast 0.3.0` edges past stock HMMER 3.3 even at `N=11` (`1.02x` at 4 threads, `1.61x` at 8 threads) and pulls sharply ahead as batch size grows (`1.72x` at `N=110`/4t, `2.46x` at `N=110`/8t). `hmmer-fast` cold runtime stays nearly flat over a 10× batch increase (`14.8 s -> 16.5 s` at 8 threads), while stock HMMER 3.3 climbs steeply (`23.8 s -> 40.6 s` at 8 threads, showing overhead/contention above 4 threads on this host).
- Cache scaling & memory: warm cache lookup scales from `3–4 ms` (11 entries, 3,119 bytes) to `6 ms` (110 entries, 31,235 bytes; `2 ms` internal wall). `hmmer-fast` trades higher peak RSS (`32–165 MB`) for lower wall time compared to stock HMMER 3.3 (`9–18 MB`).
- Cache invalidation test: added end-to-end test `cache_invalidates_on_db_version_and_query_change` verifying that changing `db_version` (`33.1` -> `33.2`) or mutating query bytes under the same FASTA header forces a cache miss and never returns stale cached hits.
- Verification: `cargo clippy --all-targets --offline -- -D warnings` passed (0 warnings) and `cargo test --release --offline` passed (12/12).

## Tranche 7: 6-Member Combined Orchestration & Fail-Closed CLI Checks

Measured end-to-end on the 11 unique public InterProScan `5.48-83.0` sample sequences (`5,228 aa` total: 6 from `test_proteins.fasta` and 5 from `test_all_appl.fasta`) in a single `interproscan-fast run` invocation covering 6 HMMER3 member databases (`Pfam 33.1`, `TIGRFAM 15.0`, `Gene3D 4.2.0`, `SFLD 4`, `HAMAP 2020_05`, and `PIRSF 3.10`) using `hmmer-fast 0.3.0` (`--batch-size 500 --threads 4`).

```text
Run             Jobs  Internal (ms)  Ext Wall   Peak RSS   Cache Hits/Misses  Unique Exec  Batches  Matches
-----------------------------------------------------------------------------------------------------------
cold               1         90,355   1:30.35    80.8 MB                0/66           66        6    3,214
warm               1              6   0:00.00     4.0 MB               66/0             0        0    3,214
cold               2         64,615   1:04.62    77.1 MB                0/66           66        6    3,214
warm               2              6   0:00.00     3.0 MB               66/0             0        0    3,214
```

Per-member breakdown (cold, 11 sequences each, raw HMMER3 stage where postprocessing applies):

```text
Member (version, flags)              Cold j=1 (ms)  Cold j=2 (ms)  Matches
--------------------------------------------------------------------------
Pfam 33.1 (--cut_ga --noali)                14,931         15,679       22
TIGRFAM 15.0 (--cut_tc --noali)              7,098          6,942        5
Gene3D 4.2.0 (--noali)                      57,077         57,651    3,041
SFLD 4 (--cut_ga --noali)                      582            515        1
HAMAP 2020_05 (--noali)                      4,000          3,838       84
PIRSF 3.10 (--noali)                         6,638          6,321       61
```

Key observations:

- Determinism & cache exactness: `cold` and `warm` TSV outputs matched byte-for-byte across both `--jobs 1` and `--jobs 2` (`477,088 bytes`, `3,215` lines including header, SHA-256 `873c481941194264f80fe4e6268754232a5999c540b581f25373497b7f3336cf`).
- Scheduler & warm-cache speedup: `--jobs 2` overlaps the shorter members behind Gene3D `4.2.0` (`90,355 ms` -> `64,615 ms`, `1.40×` cold speedup); warm-cache reruns return all 3,214 matches in `6 ms` (`15,059×` vs cold `--jobs 1`, `10,769×` vs cold `--jobs 2`).
- Cache footprint: `66` entries (`185,057 bytes`) across the 6 members.
- Fail-closed CLI checks:
  - Missing member DB path: exits non-zero (`rc=1`); note that per-member errors are currently recorded in `--stats-json` (`MemberStats.error`) rather than echoed to stderr when `--stats-json` is omitted.
  - Invalid flag (`--bogus-flag`): exits non-zero (`rc=2`) with stderr `interproscan-fast: error: unknown flag '--bogus-flag'`.
- Verification: `cargo clippy --all-targets --offline -- -D warnings` passed (0 warnings) and `cargo test --release --offline` passed (12/12).

## Safety & Offline Guarantee

- No HTTP clients, sockets, or remote lookup calls.
- CPU-default execution; requesting `--device gpu` or `--device auto` prints an explicit fallback notice and reports `"effective_device": "cpu"` in `--stats-json`.
- Output TSV rows are sorted deterministically by `(seq_idx, member_idx, signature, start, end)`.
