# FastBio execution explorer

Produce a single offline HTML file from saved observations with Python 3.10+.
The explorer works across the native catalog, Python runners, additional tools
and standalone tool directories with a README. Opt-in consumers remain separate.
It never runs a tool, installs anything or uploads data.

## Start with one local trace

Run from the checkout on a Linux host with perf sampling permissions. Use a
fresh directory, a trusted command and absolute input paths. Set `tool` to the
catalog name and `cmd` to a Bash array containing the actual command to measure.

```bash
tool=mmseqs-fast
work=$(mktemp -d)
cmd=(/path/to/mmseqs-fast easy-linsearch /inputs/q.fa /inputs/t.fa "$work/results.m8" "$work/tmp")
perf record -o "$work/perf.data" -e cycles:u -F 199 -- "${cmd[@]}" &&
perf script -i "$work/perf.data" -F time,ip,sym,dso > "$work/samples.txt" &&
python3 scripts/diagnostics/explorer.py --samples "$tool=$work/samples.txt" \
  --out "$work/explorer.html" --inventory > "$work/inventory.tsv"
```

Open the HTML locally. Move the slider to inspect a time interval. Select a row
to see the symbol, image and fraction of all samples within that interval.
Each row has its own brightness scale. The view retains the 48 most sampled
symbols and reports omitted sample counts. The interval boundaries span the
first to the last sample, which can be shorter than the full run. Use symbolized
binaries. Unresolved addresses may differ between runs. For Python, perf
typically sees the interpreter and native extensions.

These are CPU samples. They cannot establish instruction counts, CUDA execution,
wall-clock speedup or uncovered branches. Collect timings in separate runs
with tracing and coverage disabled.

## Combine reports across the catalog

The explorer also accepts JSON reports for parity (`divergence`), instrumented
test reach (`coverage`) and paired build trials (`profile`). Each has a catalog
`tool`, a `kind`, a flat `summary` object and a `rows` array of flat objects.
Use distinct filenames for workload, build and backend. Keep raw inputs, run
manifests and full comparison outputs separately. The HTML embeds report names,
identifiers, paths and summaries. Treat it as local diagnostic data.

```bash
python3 scripts/diagnostics/explorer.py --inventory > catalog.tsv
python3 scripts/diagnostics/explorer.py --inventory --out bundle.html \
  --samples mmseqs-fast=samples.txt results/*.json > inventory.tsv
python3 -m unittest discover -s scripts/diagnostics -p test_explorer.py
```

Repeat `--samples` for independent recordings. Each report is selectable.
Kind columns count supplied reports, including failed comparisons. The
completed_profiles column requires a full set of timing pairs with valid
output checks for every variant. The headline counts each catalog tool once,
even if several runs completed. Opt-in and standalone tools stay separate.
A fixture can also complete, so verify workload provenance before reporting
real benchmark coverage. A zero does not establish a failure.
