# Find the first observed difference

Compare saved outputs from two runs, in pipeline order. Requires Python 3.10+
and its standard library. Run from the repository root. Exit codes are 0 for
agreement, 1 for differences with a report, and 2 for input or I/O errors.

## Replay the MMseqs comparison

With existing default format-mode 0 outputs, start at the Python command
and omit `--trace-dir trace-new` if no traces were captured.
For a new controlled comparison, point `stock` at a verified upstream
MMseqs2 18-8cc5c executable. A FastBio install can put its own `mmseqs`
wrapper on PATH. Use a fresh directory, two plain FASTA files with no
prebuilt index, and the same explicit seed matrix and masking on both
sides. Stock 18-8cc5c `easy-linsearch` rejects the spacing flag. Verify
that its new index uses spaced seeds in the verbose log before interpreting
results. Specify that spacing on FastBio. This is a new unmasked control.
Keep historical and masked reference outputs and settings separate.

```sh
set -eu
stock=/path/to/upstream/mmseqs
fast=$(command -v mmseqs-fast)
set -- --threads 16 --seed-sub-mat blosum62.out --mask 0
printf '%s\n' "$@" > shared-options.txt
printf '%s\n' --spaced-kmer-mode 1 --max-seqs 0 --device cpu > fast-options.txt
sha256sum queries.fa targets.fa "$stock" "$fast" > inputs.sha256
grep '^>' queries.fa > ordered-query-headers.txt
"$stock" easy-linsearch queries.fa targets.fa stock.m8 tmp-stock "$@" >stock.log 2>&1
test -s stock.m8
sha256sum stock.m8 > reference.sha256
FASTBIO_LINSEARCH_TRACE="$PWD/trace-new" \
  "$fast" easy-linsearch queries.fa targets.fa fast.m8 tmp-fast "$@" \
  --spaced-kmer-mode 1 --max-seqs 0 --device cpu >fast.log 2>&1
sha256sum -c inputs.sha256
sha256sum -c reference.sha256
```

Save both FASTA files or immutable input locations alongside the logs,
checksums, exact commands, options and outputs. To isolate the candidate
limit, repeat the FastBio command in a fresh directory with `--max-seqs 300`.
Treat a rejected option as a failed run. Compare
all candidates for a given reference against the same saved stock output.
A matching hit count alone cannot identify the original workload.

```sh
status=0
python3 scripts/diagnostics/divergence.py --tool mmseqs-fast \
  --stage final m8 stock.m8 fast.m8 --out report.json \
  --trace-dir trace-new --details all.tsv --missing missing.m8 || status=$?
test "$status" -le 1 || exit "$status"
cut -f1 missing.m8 | LC_ALL=C sort -u > replay-query-ids.txt
```

Use the IDs to inspect the original queries. Keep the full target database and
original parameters when replaying. Confirm any suspected fix on the full run.
A final output alone can only establish that a difference exists there.

## Trace missing IDs through FastBio

Set `FASTBIO_LINSEARCH_TRACE=/path/to/new_dir` for the candidate run above.
It exports `prefilter.tsv`, `aligned.tsv` and `retained.tsv` with stable query
and target IDs, tab-separated without headers. Omit the variable for timing.
Pass that same directory to `--trace-dir`. For each final m8 pair with fewer
copies in the candidate, the JSON examples and full TSV report show the
candidate's row counts in `candidate_prefilter`, `candidate_aligned` and
`candidate_retained`. The reader streams the three files and matches full IDs
before shortening them for display. Missing files and malformed rows fail the
comparison. Use a fresh directory from the same run.

The final JSON stage includes `missing_trace_000` through `missing_trace_111` for distinct
pairs absent from the candidate output. The three digits indicate presence
at prefilter, alignment and retention, in that order. For example, `000`
means the candidate never reported the pair and `110` narrows inspection
to retention. This histogram excludes pairs still present with fewer copies.
The TSV preserves counts at each step. A count of
two means that the pair appeared twice. These are candidate observations only.
They cannot establish when upstream and FastBio first diverged. That requires
paired stage outputs as shown below.

## Add evidence from intermediate outputs

If both runs also captured comparable query/target pairs after filtering, add
that stage before the final comparison. Use the same ID namespace at each
stage. The script does not generate intermediate traces.

```sh
python3 scripts/diagnostics/divergence.py --tool mmseqs-fast \
  --stage filter pairs stock-filter.tsv fast-filter.tsv \
  --stage final m8 stock.m8 fast.m8 --out trace.json --details trace.tsv
```

For any other tool, compare binary or text artifacts byte for byte.

```sh
python3 scripts/diagnostics/divergence.py --tool example \
  --stage index bytes ref/index.bin new/index.bin \
  --stage export bytes ref/results.txt new/results.txt --out trace.json
```

- **bytes** reports the first differing offset (zero-based) and file sizes.
  Even changes in ordering or line endings count. Opaque binaries can differ
  in metadata despite equivalent results.
- **pairs** accepts two nonempty TSV fields per line. **m8** accepts query
  and target IDs followed by ten finite numeric fields. Both expect UTF-8
  without headers and compare unordered rows with duplicates. Numeric spelling
  matters. Empty files are valid. Each pair of stage files must fit in memory
  as parsed records. Byte comparison streams in 1 MiB blocks.
- **Distinct pairs** use `shared_pairs / reference_pairs` for hit recall
  when the denominator is positive. `missing_pairs` counts completely absent
  pairs. Duplicate counts are rows beyond the first per pair on each side.
- **Row counts** preserve multiplicity. For each ID pair, identical rows cancel first.
  Remaining copies match as changed up to the smaller remaining count. Surplus
  reference copies are missing, surplus candidate copies are extra. When
  duplicates are ambiguous, changed rows consume lexicographically first
  residual copies. The optional missing file contains all surplus reference
  rows from the last stage, in this deterministic order.
- **First observations** are scoped to the supplied stages. The JSON summary
  reports the earliest difference of any kind. The JSON shows at most five
  missing pair examples per stage, with IDs shortened to 80 characters.
  The optional TSV lists every differing pair at each pairs or m8 stage.
  `first_deficit` records when the candidate first had fewer copies than the
  reference. `first_absent` records when the reference contained the pair and
  the candidate had none. Either gap may later recover. Neither proves cause.

Keep reports and exports local when identifiers are sensitive. Run the tests
with `python3 scripts/diagnostics/test_divergence.py`.
