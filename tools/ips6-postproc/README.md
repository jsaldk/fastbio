# ips6-postproc

Zero-dependency, pure-`std` Rust prototype (MIT) for InterProScan v6 `LOAD_SEQUENCES`, `ADD_XREFS` indexing/lookup, and `REPRESENTATIVE_LOCATIONS` selection.

## Scope

- **`index <entries.json> <out.idx>`**: parses InterPro `entries.json` (uniform 6-field objects) into a compact binary index (`IPS6IDX1`) with interned `database`, `type`, and `representative.type` tables, deduplicated `integrated` strings, and a lexicographically sorted 32-byte record array.
- **`lookup <out.idx> <acc>...`**: performs on-disk `O(log N)` binary search over the sorted record array without loading the JSON or string pool into memory, emitting JSON matching the `entries.json` entry schema (`null` for missing accessions).
- **`xref-lookup <interpro_dir> <ipr_acc>...`**: loads `databases.json`, `goterms.json`, `goterms.ipr.json`, `pathways.json`, and `pathways.ipr.json`, resolves GO categories (`P`/`C`/`F`) and pathway databases (`t`/`w`/`k`/`r`), and emits JSON arrays of `{accession, goXRefs, pathwayXRefs}` objects matching `ProcessXrefs.groovy`.
- **`parse-hmmer <domtblout> <library> <out.json> [--library-version <ver>] [--min-length <N>]`**: unified HMMER3 `--domtblout` parser emitting InterProScan v6 match JSON (`seqMd5 -> { modelAcc -> match }`) for `Pfam`, `NCBIFAM`, `AntiFam`, and `SFLD`. Strips `.version` suffixes for `Pfam`/`NCBIFAM` (matching `PARSE_PFAM`/`PARSE_NCBIFAM`), computes `hmmBounds` (`[]`, `[.`, `.]`, `..`) from `hmmStart`/`hmmEnd`/`hmmLength`, normalizes numeric lexemes, sorts `seqMd5` keys lexicographically, and feeds directly into `combine-matches -> add-xrefs-dir -> repr-locations-dir -> write-{tsv,gff3,json,xml}`. Note: stock `HMMER3.groovy` parses text `hmmsearch.out` (including `queryAlignment`/`targetAlignment` and `!`/`?` inclusion flags), which `--domtblout` omits.
- **`combine-matches <output_dir> <input.json|dir>... [--chunk-size <N>]`**: replaces InterProScan v6 `COMBINE_MATCHES` (`ProcessCombine.groovy`). Merges per-member match JSON files keyed by sequence MD5 (`seqMd5 -> { modelAcc -> match }`), sorts `seqMd5` keys lexicographically, preserves first-seen model key order with last-write-wins overwrite on duplicate `(seqMd5, modelAcc)` pairs (matching `LinkedHashMap.putAll`), skips empty `{}` files (emitting `{}` to `1.json` when all inputs are empty to satisfy `arity: '1..*'`), and writes chunked `1.json`, `2.json`, ... via `BufWriter` (default `--chunk-size 1000`, `0` for single-file output).
- **`add-xrefs <matches.json> <entries.idx|-> <interpro_dir|-> <out.json> [--go] [--pathways] [--panther-paint <dir|->]`**: end-to-end enrichment matching `ProcessXrefs.groovy` (signature/entry metadata, library version backfill + `PIRSR` override, optional GO/pathway xrefs, optional PANTHER paint annotations, `InterPro-N` skip, and no-match sequence preservation) using the cached `IPS6IDX1` index (or automatic `entries.json` fallback when absent) and streaming `BufWriter` JSON output.
- **`add-xrefs-dir <input_dir> <interpro_dir|-> <panther_paint_dir|-> <add_go_terms> <add_pathways> <output_dir> [--entries-idx <path|->]`**: Nextflow-compatible directory-walk mode matching `bin/add-xrefs.groovy` positional arguments. Recursively collects `*.json` files in deterministic relative-path order, writes `1.json`, `2.json`, ... with `BufWriter`, shares entry/xref/paint caches across the batch, supports `interpro_dir == "-"` (PANTHER-only mode without InterPro metadata), and falls back to reading `entries.json` directly when `entries.idx` is absent.
- **`repr-locations <matches.json> <out.json>`**: selects representative locations per sequence using the exact maximum-coverage independent set solver (`max_locations_per_group = 20`, `overlap_threshold = 0.3`, tie-break preferring `representative_rank == 0`, then lower rank sum, then parsimony), skipping `InterPro-N` and preserving no-match sequences.
- **`repr-locations-dir <input_dir> <output_dir>`**: Nextflow-compatible directory-walk mode matching `bin/select-repr-locations.groovy` positional arguments. Recursively collects `*.json` files in deterministic relative-path order and writes `1.json`, `2.json`, ... with `BufWriter`.
- **`load-sequences <input.fasta> <out.db> [--nucleic] [--translated] [--validate] [--split-dir <dir>] [--batch-size <N>]`**: replaces InterProScan v6 `SeqDB.groovy` (`LOAD_SEQUENCES`, `LOAD_ORFS`, `SPLIT_FASTA`) and `FastaFile.validate` (`VALIDATE_FASTA`). Computes RFC 1321 uppercase MD5 digests in pure Rust, streams single-transaction SQL (`BEGIN IMMEDIATE; ... COMMIT;`) directly into the host `sqlite3` CLI using the exact 6-table + 1-index upstream schema, writes atomically via a sibling temp file, optionally validates protein/nucleic IUPAC alphabets, optionally populates `PROTEIN_TO_NUCLEOTIDE` for `esl-translate` headers, and optionally emits 60-char-wrapped `input.<n>.fasta` chunks.
- **`write-tsv <seq.db> <out.tsv> <matches.json>... [--nucleic] [--date <dd-MM-yyyy>]`**: replaces InterProScan v6 `ProcessOutputTSV.groovy` (`WRITE_TSV`). Queries sequence IDs and trimmed lengths read-only via the host `sqlite3` CLI (no `SeqDB.createCopy`), preserves exact JSON key/number lexemes and insertion order (matching Java `Double.toString()`), handles per-library scoring rules, InterPro + PANTHER GO terms, pathway xrefs, `--nucleic` ORF joins, and no-match sequences.
- **`write-gff3 <seq.db> <out.gff3> <matches.json>... [--nucleic] [--interproscan-version <ver>] [--interpro-version <ver>]`**: replaces InterProScan v6 `ProcessOutputGFF3.groovy` (`WRITE_GFF3`). Queries sequences read-only via the host `sqlite3` CLI (no `SeqDB.createCopy`), emits exact GFF3 headers, `##sequence-region` lines, per-library SO feature types, Groovy-truth scoring (`null`/`0.0` -> `.`), `SignalP` `Mode`/`Organism`, `InterPro-N` dual `Dbxref`, deduplicated `Ontology_term`, `representative=`, `--nucleic` CDS + strand coordinates, no-match sequences, and streamed 60-char-wrapped `##FASTA` footer (including blank line on exact multiples of 60).
- **`write-json <seq.db> <out.json> <matches.json>... [--nucleic] [--interproscan-version <ver>] [--interpro-version <ver>] [--jsonlines]`**: replaces InterProScan v6 `ProcessOutputJSON.groovy` (`WRITE_JSON`). Queries sequences read-only via the host `sqlite3` CLI (no `SeqDB.createCopy`), implements all 25 per-application schemas and `Location.getHmmBounds` mappings, preserves raw JSON number lexemes and insertion order, supports `--nucleic` ORF nesting and no-match sequences, and matches both Jackson 2.x `DefaultPrettyPrinter` (with `indentArraysWith(SYSTEM_LINEFEED_INSTANCE)`) and compact `--jsonlines` byte-for-byte.
- **`write-xml <seq.db> <out.xml> <matches.json>... [--nucleic] [--interproscan-version <ver>] [--interpro-version <ver>]`**: replaces InterProScan v6 `ProcessOutputXML.groovy` (`WRITE_XML`). Queries sequences read-only via the host `sqlite3` CLI (no `SeqDB.createCopy`), implements all 25 per-application schemas and `Location.getHmmBounds` mappings, matches Woodstox/Jackson 2.x `DefaultXmlPrettyPrinter` formatting (`<?xml version='1.0' encoding='UTF-8'?>`, 2-space indent, `<tag/>` empty elements, literal `>` inside double-quoted attributes), supports PANTHER `treegrafter` GO xrefs, InterPro GO/pathway xrefs, sites, alignments, `--nucleic` ORF nesting, and no-match sequences byte-for-byte.
- **`nextflow_ips6_postproc.config`**: generic Nextflow configuration and CLI mapping templates for wiring non-member InterProScan `6.0.3.0` stages (`LOAD_SEQUENCES`, `ADD_XREFS`, `REPRESENTATIVE_LOCATIONS`, `WRITE_TSV`, `WRITE_GFF3`, `WRITE_JSON`, `WRITE_XML`) to `ips6-postproc`.

## Build and Test

```sh
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
cargo build --release --offline
```

Output binary: `target/release/ips6-postproc` (996,080 bytes, LTO enabled, zero external crates). Test suite: 44/44 passing (43 lib + 1 bin).

## Usage

```sh
# Build binary index once per InterPro release
ips6-postproc index entries.json entries.idx

# Query one or more accessions directly from disk
ips6-postproc lookup entries.idx ANF00015 IPR000001

# Resolve GO and pathway xrefs for InterPro accessions
ips6-postproc xref-lookup interpro/109.0 IPR000003 IPR000023 IPR999999

# Parse HMMER3 --domtblout for Pfam, NCBIFAM, AntiFam, or SFLD into IPS6 JSON
ips6-postproc parse-hmmer pfam.domtblout Pfam pfam.json
ips6-postproc parse-hmmer ncbifam.domtblout NCBIFAM ncbifam.json --library-version 19.0

# Combine per-member match JSON files into sorted chunks (matches ProcessCombine.groovy)
ips6-postproc combine-matches combined/ shards/ --chunk-size 1000

# Enrich a combined matches JSON file end-to-end
ips6-postproc add-xrefs matches.json entries.idx interpro/109.0 out.json --go --pathways --panther-paint paint/

# Nextflow-compatible directory-walk mode (matches bin/add-xrefs.groovy args minus classpath)
ips6-postproc add-xrefs-dir inputs/ interpro/109.0 paint/ true true outputs/ --entries-idx entries.idx

# PANTHER-only mode without InterPro metadata
ips6-postproc add-xrefs-dir inputs/ - paint/ false false outputs/

# Select representative locations (single file or Nextflow directory-walk mode)
ips6-postproc repr-locations enriched.json out.json
ips6-postproc repr-locations-dir inputs/ outputs/

# Validate, load sequences into SQLite (exact SeqDB.groovy schema), and split batches
ips6-postproc load-sequences assets/test.faa sequences.db --validate --split-dir chunks/ --batch-size 1000
ips6-postproc load-sequences assets/test.fna sequences.db --nucleic --validate
ips6-postproc load-sequences translated.fasta sequences.db --translated --split-dir chunks/ --batch-size 1000

# Write TSV output directly from combined/enriched JSON + seq.db (matches ProcessOutputTSV.groovy)
ips6-postproc write-tsv sequences.db out.tsv matches.json
ips6-postproc write-tsv sequences.db out.tsv matches.json --nucleic --date 26-12-2026

# Write GFF3 output directly from combined/enriched JSON + seq.db (matches ProcessOutputGFF3.groovy)
ips6-postproc write-gff3 sequences.db out.gff3 matches.json --interproscan-version 6.0.3.0 --interpro-version 109.0
ips6-postproc write-gff3 sequences.db out.gff3 matches.json --nucleic --interproscan-version 6.0.3.0 --interpro-version 109.0

# Write JSON or JSONLines output directly from combined/enriched JSON + seq.db (matches ProcessOutputJSON.groovy)
ips6-postproc write-json sequences.db out.json matches.json --interproscan-version 6.0.3.0 --interpro-version 109.0
ips6-postproc write-json sequences.db out.jsonl matches.json --interproscan-version 6.0.3.0 --interpro-version 109.0 --jsonlines
ips6-postproc write-json sequences.db out.json matches.json --nucleic --interproscan-version 6.0.3.0 --interpro-version 109.0

# Write XML output directly from combined/enriched JSON + seq.db (matches ProcessOutputXML.groovy)
ips6-postproc write-xml sequences.db out.xml matches.json --interproscan-version 6.0.3.0 --interpro-version 109.0
ips6-postproc write-xml sequences.db out.xml matches.json --nucleic --interproscan-version 6.0.3.0 --interpro-version 109.0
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

## Tranche 5-6: `REPRESENTATIVE_LOCATIONS` and Nextflow 26.04.3 End-to-End Smoke

Environment: Linux x86_64 (128 CPUs), Nextflow `26.04.3` offline, InterPro `109.0`, Java 17, Apptainer `1.2.5`. Input: InterProScan `6.0.3.0` bundled `tests/data/combined/combined.json.gz` (101 sequences, 2,216 matches) + `tests/data/panther/paint.tar.gz` (63 paint files) + `tests/data/sequences/faa.db` (exercised directly through `ADD_XREFS -> REPRESENTATIVE_LOCATIONS -> WRITE_JSON / WRITE_TSV / WRITE_GFF3`).

Stock ran the exact upstream `modules/add_xrefs` and `modules/representative_locations` inside `interpro-groovy-4.0.27-1.img` (Apptainer + JVM/Groovy); the drop-in override replaced only those two processes with host `ips6-postproc add-xrefs-dir --entries-idx` and `ips6-postproc repr-locations-dir`.

```text
Process                   Mode            Duration   Realtime   Peak RSS    Peak VMem   Speedup (RT)  RSS Ratio
------------------------  --------------  ---------  ---------  ----------  ----------  ------------  ---------
ADD_XREFS (1)             Stock (Groovy)  8.6 s      6.8 s      1.4 GB      46.1 GB     1.0x          1.0x
ADD_XREFS (1)             ips6-postproc   778 ms     614 ms     105.5 MB    111.2 MB    11.1x         13.6x lower
REPRESENTATIVE_LOCATIONS  Stock (Groovy)  15.7 s     14.0 s     1.8 GB      44.2 GB     1.0x          1.0x
REPRESENTATIVE_LOCATIONS  ips6-postproc   577 ms     453 ms     138.9 MB    145.0 MB    30.9x         13.3x lower
Combined postproc         Stock (Groovy)  24.3 s     20.8 s     1.8 GB      46.1 GB     1.0x          1.0x
Combined postproc         ips6-postproc   1.36 s     1.07 s     138.9 MB    145.0 MB    19.5x         13.3x lower
```

Output parity (stock vs `ips6-postproc`, exact same byte sizes across all three formats):

- **`out.tsv`**: `16,692,480` B, 3,939/3,939 lines, **byte-for-byte identical**.
- **`out.json`**: `53,076,814` B, **100/101 sequences identical**; 1 sequence (`sp|P27918|PROP_HUMAN`, len 469) differed on a single `representative` flag tie-break (`G3DSA:2.20.100.10` `Homologous_superfamily` 63-134 vs `PS50092` `Repeat` 77-134, both `representativeInfo: null`).
- **`out.gff3`**: `699,256` B, **5,339/5,341 lines identical**; only the corresponding 2 `representative=` lines on `sp|P27918|PROP_HUMAN` swapped.

## Tranche 7: `LOAD_SEQUENCES` (`SeqDB.groovy` + `FastaFile.validate`)

Upstream `modules/prepare_sequences/main.nf` implements `LOAD_SEQUENCES`, `LOAD_ORFS`, `SPLIT_FASTA`, and `VALIDATE_FASTA` as Nextflow `exec:` blocks running in-process inside the Nextflow JVM via `groovy-sql-4.0.27.jar` and `sqlite-jdbc-3.49.1.0.jar` (so Nextflow traces report `native_id = -` and `-` for `peak_rss`). In the AntiFam smoke trace (`smoke_antifam_trace_20261225.tsv`), cold `LOAD_SEQUENCES` took 11.5 s realtime (11.6 s duration).

`ips6-postproc load-sequences` stays pure-`std` zero-crate Rust by computing RFC 1321 MD5 digests, validating FASTA alphabets, and batching escaped SQL into the host `sqlite3` CLI inside a single transaction (exact 6-table + 1-index schema: `PROTEIN_SEQUENCE`, `PROTEIN`, `NUCLEOTIDE_SEQUENCE`, `NUCLEOTIDE`, `idx_nucleotide_id`, `PROTEIN_TO_NUCLEOTIDE`).

Isolated Nextflow `26.04.3` parity and trace check on Linux x86_64 (128 CPUs) using `interproscan-6.0.3.0/assets/test.faa` (103 records, 101 unique MD5s, `batch_size = 1000`):

```text
Process                           Mode               Duration   Realtime   Peak RSS     Notes
--------------------------------  -----------------  ---------  ---------  -----------  ---------------------------------------
LOAD_SEQUENCES + SPLIT_FASTA      Stock (JVM exec)   1.27 s     1.21 s     - (in-JVM)   1.2 s + 6 ms realtime (warm)
LOAD_SEQUENCES_FAST               ips6-postproc      274 ms     16 ms      3.0 MiB*     75.0x faster RT, 4.6x faster duration
```

`*` Nextflow polled `0` for `peak_rss` because the 16 ms subprocess exited before sampling; standalone `/usr/bin/time` measured `maxrss=3072 KiB` (`3.0 MiB`), `real=0.00 s`.

Parity verification (stock Nextflow vs `ips6-postproc` vs upstream `tests/data/sequences/faa.db` and `input.1.fasta`):

- All 5 SQLite tables match row-for-row: `PROTEIN_SEQUENCE` (101), `PROTEIN` (103), `NUCLEOTIDE_SEQUENCE` (0), `NUCLEOTIDE` (0), `PROTEIN_TO_NUCLEOTIDE` (0).
- `input.1.fasta` is **byte-for-byte identical** (`71,118` bytes) to both stock Nextflow output and upstream `tests/data/sequences/input.1.fasta`.

## Tranche 8: `WRITE_TSV` (`ProcessOutputTSV.groovy`)

All three `modules/write_output/main.nf` processes (`WRITE_TSV`, `WRITE_GFF3`, `WRITE_JSON`) run as Nextflow `executor 'local'` in-JVM `exec:` blocks that call `SeqDB.createCopy` and process JSON via Jackson + `sqlite-jdbc` (so Nextflow traces report `native_id = -` and `-` for `peak_rss`).

Isolated Nextflow `26.04.3` parity and trace check on Linux x86_64 (128 CPUs, Java 17, offline) using `interproscan-6.0.3.0/tests/data/combined/combined.json.gz` enriched via `ips6-postproc add-xrefs-dir` + `repr-locations-dir` with InterPro `109.0`, `tests/data/panther/paint.tar.gz`, and `tests/data/sequences/faa.db` (101 sequences, 3,939 TSV rows):

```text
Process           Mode                 Duration   Realtime   Peak RSS     Notes
----------------  -------------------  ---------  ---------  -----------  ---------------------------------------
WRITE_TSV         Stock (in-JVM exec)  3.2 s      3.2 s      - (in-JVM)   16,692,480 bytes (baseline)
WRITE_TSV_FAST    ips6-postproc        592 ms     463 ms     141.2 MB     6.9x faster RT, 5.4x faster duration
WRITE_GFF3        Stock (in-JVM exec)  2.9 s      2.8 s      - (in-JVM)   699,256 bytes
WRITE_JSON        Stock (in-JVM exec)  1.6 s      1.5 s      - (in-JVM)   53,076,814 bytes
```

Standalone `/usr/bin/time` for `ips6-postproc write-tsv`: `real=0.41s`, `user=0.27s`, `sys=0.14s`, `maxrss=172032KiB` (`168.0 MiB`).

Parity verification (`stock.tsv` vs `out_fast.tsv` vs standalone `ips6-postproc write-tsv`): **byte-for-byte identical** (`16,692,480` bytes, `3,939` lines).

## Tranche 9: `WRITE_GFF3` (`ProcessOutputGFF3.groovy`)

Isolated Nextflow `26.04.3` parity and trace check on Linux x86_64 (128 CPUs, Java 17, offline) using `interproscan-6.0.3.0/tests/data/combined/combined.json.gz` enriched via `ips6-postproc add-xrefs-dir` + `repr-locations-dir` with InterPro `109.0`, `tests/data/panther/paint.tar.gz`, and `tests/data/sequences/faa.db` (103 sequence headers, 3,939 features, 5,341 lines):

```text
Process           Mode                 Duration   Realtime   Peak RSS     Notes
----------------  -------------------  ---------  ---------  -----------  ---------------------------------------
WRITE_GFF3        Stock (in-JVM exec)  2.3 s      2.3 s      - (in-JVM)   699,256 bytes (baseline)
WRITE_GFF3_FAST   ips6-postproc        589 ms     397 ms     142.5 MB     5.8x faster RT, 3.9x faster duration
```

Standalone `/usr/bin/time` for `ips6-postproc write-gff3`: `real=0.38s`, `user=0.23s`, `sys=0.14s`, `maxrss=173056KiB` (`169.0 MiB`).

Parity verification (`stock.gff3` vs `fast_nf.gff3` vs `fast_cli.gff3`): **byte-for-byte identical** (`699,256` bytes, `5,341` lines, SHA-256 `061ce2d75f61d0bf50b665433d698544f70429b9af31e52613dd01f817b057cb`).

## Tranche 10-11: `WRITE_JSON` (`ProcessOutputJSON.groovy`) and 6/6 Summary

Isolated Nextflow `26.04.3` parity and trace check (Java 17, offline) using `interproscan-6.0.3.0/tests/data/combined/combined.json.gz` enriched via `ips6-postproc add-xrefs-dir` + `repr-locations-dir` with InterPro `109.0`, `tests/data/panther/paint.tar.gz`, and `tests/data/sequences/faa.db` (101 sequences, 2,216 matches):

```text
Process           Mode                 Duration   Realtime   Peak RSS     Notes
----------------  -------------------  ---------  ---------  -----------  ---------------------------------------
WRITE_JSON        Stock (in-JVM exec)  1.3 s      1.2 s      - (in-JVM)   53,076,814 bytes (baseline)
WRITE_JSON_FAST   ips6-postproc        685 ms     550 ms     143.3 MB     2.2x faster RT, 1.9x faster duration
```

Standalone `/usr/bin/time` for `ips6-postproc write-json`:

- Pretty JSON: `real=0.51s`, `user=0.34s`, `sys=0.17s`, `maxrss=174080KiB` (`170.0 MiB`).
- JSONLines (`--jsonlines`): `real=0.46s`, `user=0.28s`, `sys=0.18s`, `maxrss=174080KiB` (`170.0 MiB`).

Parity verification:

- **Pretty JSON** (`stock.json` vs `fast_nf.json` vs `fast_cli.json`): **byte-for-byte identical** (`53,076,814` bytes, SHA-256 `6662d97ba20c84425331025c68ed0df685c1cda19c5b8c78d15b231938d6962e`).
- **JSONLines** (`stock.jsonl` vs `fast_cli.jsonl`): **byte-for-byte identical** (`26,151,576` bytes, SHA-256 `215be8ea8b958deb072bfb547c566582fb7215c5a6bc930516ef1d3142ad82e6`).

### Complete 6-Stage Non-Member Summary (InterProScan `6.0.3.0`)

```text
Stage                     Subcommand           Stock RT   Fast RT   Speedup   Peak RSS     Parity
------------------------  -------------------  ---------  --------  --------  -----------  ---------------------------------
LOAD_SEQUENCES + SPLIT    load-sequences       1.21 s     16 ms     75.0x     3.0 MiB*     Exact 5-table DB + byte-exact fa
ADD_XREFS                 add-xrefs-dir        6.8 s      614 ms    11.1x     105.5 MB     100% GO/entry parity vs stock
REPRESENTATIVE_LOCATIONS  repr-locations-dir   14.0 s     453 ms    30.9x     138.9 MB     100/101 seqs (1 tie-break swap)
WRITE_TSV                 write-tsv            3.2 s      463 ms    6.9x      141.2 MB     Byte-exact (16,692,480 B)
WRITE_GFF3                write-gff3           2.3 s      397 ms    5.8x      142.5 MB     Byte-exact (699,256 B)
WRITE_JSON                write-json           1.2 s      550 ms    2.2x      143.3 MB     Byte-exact pretty & jsonlines
```

`*` Measured via standalone `/usr/bin/time`; Nextflow polled `0` because the 16 ms subprocess exited before sampling.

See [`nextflow_ips6_postproc.config`](nextflow_ips6_postproc.config) for generic Nextflow CLI templates covering all six stages.

## Tranche 12: `COMBINE_MATCHES` (`ProcessCombine.groovy`)

Split InterProScan `6.0.3.0` `tests/data/combined/combined.json.gz` (101 sequences, 2,216 matches) into 18 per-library JSON shards plus 1 empty `{}` shard and recombined on Linux x86_64 (median of 5 runs via `/usr/bin/time`):

```text
Mode                             Wall Time   Peak RSS    Parity
-------------------------------  ----------  ----------  ----------------------------------------------------
Python ProcessCombine mirror     129.8 ms    33.2 MiB    baseline (3,321,446 bytes)
ips6-postproc combine-matches    67.3 ms     24.0 MiB    byte-exact vs Python mirror, JSON-exact vs original
```

Speedup: `1.93x` wall, `1.38x` RSS reduction. Chunked mode (`--chunk-size 25`) also matched the Python mirror byte-for-byte across all 5 output files (`1.json` through `5.json`, 25+25+25+25+1 = 101 sequences).

## Tranche 13: `WRITE_XML` (`ProcessOutputXML.groovy`)

Isolated Nextflow `26.04.3` parity and trace check (Java 17, offline) using `interproscan-6.0.3.0/tests/data/combined/combined.json.gz` enriched via `ips6-postproc add-xrefs-dir` + `repr-locations-dir` with InterPro `109.0`, `tests/data/panther/paint.tar.gz`, and `tests/data/sequences/faa.db` (101 sequences, 2,216 matches), closing **8/8** non-member InterProScan `6.0.3.0` stages:

```text
Process           Mode                 Duration   Realtime   Peak RSS     Notes
----------------  -------------------  ---------  ---------  -----------  ---------------------------------------
WRITE_XML         Stock (in-JVM exec)  2.5 s      2.5 s      - (in-JVM)   29,381,160 bytes (baseline)
WRITE_XML_FAST    ips6-postproc        561 ms     447 ms     159 MB       5.6x faster RT, 4.5x faster duration
```

Standalone `/usr/bin/time` for `ips6-postproc write-xml`: `real=0.44s`, `user=0.28s`, `sys=0.15s`, `maxrss=173056KiB` (`169.0 MiB`).

Parity verification (`stock.xml` vs `fast_nf.xml` vs `fast_cli.xml`): **byte-for-byte identical** (`29,381,160` bytes, SHA-256 `712e559fb87da58e41698cfaf74259cc5d7d530808b11f85840a566b3b267791`).

## Tranche 14: `parse-hmmer` (`Pfam`, `NCBIFAM`, `AntiFam`, `SFLD` `--domtblout`)

Stock InterProScan `6.0.3.0` (`HMMER3.groovy`) parses text `hmmsearch.out` for all four libraries (with `SEARCH_SFLD` also writing `--domtblout` for `sfld_postprocess`). `ips6-postproc parse-hmmer` parses HMMER3 `--domtblout` directly into exact InterProScan v6 match JSON using zero external crates, computing `hmmBounds` (`[]`, `[.`, `.]`, `..`) from HMM coordinates and length.

Smoke test on Linux x86_64 (`assets/test.faa`, 103 records / 101 unique MD5s, Pfam 33.1 `--cut_ga`, 519 `--domtblout` lines, 98 seqs / 256 matches / 506 domain locations):

```text
Mode                             Wall Time   Peak RSS    Parity
-------------------------------  ----------  ----------  ----------------------------------------------------
Python domtblout mirror          50 ms       11.0 MiB    baseline
ips6-postproc parse-hmmer        <10 ms      3.0 MiB     EXACT JSON vs mirror; 256/256 vs pfam.out coords
```

- Cross-check against stock `tests/data/sfld/hmmsearch.tab` vs `sfld.json`: `55/55` leaf `SFLDF*` matches exact (non-leaf `SFLDS*`/`SFLDG*` differences reflect `PARSE_SFLD` hierarchy promotion).
- Full end-to-end pipe confirmed with zero errors: `parse-hmmer -> combine-matches -> add-xrefs-dir -> repr-locations-dir -> write-{tsv,gff3,json,xml}` (510 TSV rows, 510 GFF3 features, 98 seqs / 256 matches in JSON and XML).

## License

MIT
