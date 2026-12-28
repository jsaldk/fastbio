# CPU tabular streaming experiment

The default build is unchanged. The experiment keeps the existing query
batching, subject scan, traceback, hit limits and report order. It does
not rerank or filter hits. GPU overlap still uses the original batch writer.

- `stream-tabular` writes default columns for formats 6, 7 and 10 through a
  128 KiB buffered writer. It reuses a single row vector and the subject ID.
  It walks the edit script directly, skipping nonpositive runs and merging
  adjacent gaps for the opening count. It avoids building gapped display
  rows, BTOP strings and per-field vectors. Original floating-point and
  accession formatting are retained. Other field layouts use the old path.
- `stream-avx2` includes the above and adds an x86-64 AVX2 and POPCNT
  identity counter with a scalar tail. It checks both CPU features. Only
  complete 32-byte blocks within each aligned run are read. The portable
  path handles other CPUs and short runs.
- `stream-sequential` independently requests sequential read-ahead for
  mapped Linux 64-bit .psq residue volumes. Existing database views remain
  valid for random traceback access. Replacing a live mapping in place
  would invalidate borrowed slices.

The row vector can grow for long identifiers. Database maps, query
batches, alignments and search workspaces are outside the writer. This
is not a sub-1 MB guarantee for BLASTP. An I/O error may leave a partial
report. Always check the process exit code.

## Native checks

Use a non-Puma Linux x86-64 node. From the repository root, run

```bash
cd tools/blastp-fast
cargo test --locked --offline --lib --test io_format --features stream-avx2,stream-sequential
cargo build --locked --offline --release --features stream-avx2,stream-sequential
./target/release/blastp-fast --device cpu -query "$QUERY" -db "$DB" -num_threads 8 -outfmt 6 -out trial.tsv
```

Unit tests compare the existing and new output bytes for gapped and ungapped
runs, vector tails, zero-length operations, score boundaries, delimiters,
empty results and short writes. The integration test exercises the CLI with
recorded BLAST+ alignments and a nonstandard column fallback.

## Matched end-to-end trials

Use the original NCBI BLAST+ 2.9.0 executable, a local **single-volume**
Swiss-Prot database prefix without an extension and two distinct plain
query FASTAs. Use the existing representative cohort and a cohort containing
only proteins at least 1,000 residues long. Use inputs with known hits.
The runner fingerprints the files. Confirm the database release and size
from the local manifest before labeling results as full Swiss-Prot.

Run from the root of a clean checkout with the baseline Git object available.

```bash
sbatch --parsable --partition="$NON_PUMA_PARTITION" \
  tools/blastp-fast/scripts/stream.sbatch "$BLASTP_290" "$DB" "$QUERY" "$LONG"
```

The same script runs locally with `THREADS=8 bash` in place of sbatch and
its options. No network access, installations, or shared cache eviction.
The script builds the original FastBio revision
`262b2dca8e17850554d390925573c661264e8fc5` and four release builds.
The labels in the report are main, advice, rows, asm and both. The last
uses both assembly and sequential advice. The sixth executable is ncbi.

The default six rounds rotate each program through all six positions.
Set ROUNDS=12 for a reversed second cycle. Every measured command starts
a new process. The one-record self comparison includes launch and search,
so it is a startup proxy. Warm and cold refer to verified Linux page
residency on private database copies, not storage hardware caches.
The runner times through wait4, measures whole-process peak RSS, and
compares every nonempty ordered output byte for byte with the NCBI result.
A mismatch stops the comparison. The JSON reports median latency,
queries per second, paired ratios versus both controls and raw trials.
Separate the asm versus rows comparison from the end-to-end benefit.
A faster writer may have little impact when database scanning dominates.
