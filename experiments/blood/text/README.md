# A first pass across the catalog

[All 127 sites and both sets of ratios](screen.tsv) · [Blood reference](native/main.blood) · [Host code](probe.rs)

This is a way to reject weak ideas cheaply. The script locates one text operation in each tool directory using a source scan, with a preference for trimming. It builds synthetic fields from tokens in the matching file. It runs the corresponding **isolated equivalent**, even for calls that might be used only once at startup. The site names are leads for profiling. The source scan cannot tell how often an operation runs or infer all argument types. The timings do not measure any of the applications.

For ASCII trimming, ASCII case conversion and lossy UTF-8 conversion, the Blood program and host variants had to agree with the byte oracle before accepting any results. Only the host operations are timed for comparison. Each Rust sample includes writing the processed fields into a preallocated buffer. The lowercase candidate writes directly into it, saving a temporary allocation. Code requiring an owned string may not have this option. Trimming has a separate Rust check with every Unicode scalar at the edges. Python entries compare string operations on ASCII inputs, even if a particular call site handles bytes.

## Results at 262b2dc

Two passes on an AMD EPYC 9V74 used 16,384 and 32,768 fields per tool, one warmup, and nine shuffled rounds. All 127 comparisons passed the output check in both passes. Columns show the median across sites of each run's paired original time divided by candidate time. Sites using the same operation share a harness. They are correlated.

| Operation | Sites | First | Second |
|---|---:|---:|---:|
| Rust trim | 102 | 0.973× | 0.972× |
| Rust trim start | 3 | 1.016× | 1.058× |
| Rust lowercase | 6 | 1.843× | 1.734× |
| Rust lossy UTF-8 | 5 | 1.081× | 1.084× |
| Python strip | 11 | 0.587× | 0.580× |

In the TSV, direct and backport are speedups against stock. The last ratio for each run compares backport against direct. The exploratory inspect flag identifies 10 sites exceeding 1.05× over both controls twice. This threshold was applied after examining the data. Profiling a representative command is the next check for those sites. None of the text changes are enabled.

## Run locally

From this directory use Linux, Python 3.10+, rustc and Blood 0.0.24. Choose permitted CPU IDs. Supply a clean checkout and a fresh output directory. The inventory step requires only Python.

```sh
repo=/path/to/fastbio
tmp=$(mktemp -d)
python3 screen.py "$repo" "$tmp/sites.json" --inventory-only
python3 screen.py "$repo" "$tmp/a.json" --cpu 7
python3 screen.py "$repo" "$tmp/b.json" --cpu 6 --fields 32768
python3 compare.py "$tmp/a.json" "$tmp/b.json" > "$tmp/screen.tsv"
```

The two JSON files preserve fixture digests and raw timings. On other revisions, an unmatched tool has no trial. Inspect the inventory and add a representative probe before comparing.

## Do the ten sites justify a patch?

Five lowercase sites are in CLI modules, one handles SIMD mode selection, and the leading-trim site checks the first line of a manifest. Those calls have little opportunity to save time. Three lossy UTF-8 sites can retain owned strings. A more relevant [isolated check](owned.rs) measures creating 65,536 owned strings at once, with valid ASCII and with a malformed final byte at different frequencies. It does not time the callers.

The candidate first tries checked UTF-8 and copies valid text, falling back to standard lossy decoding. The direct Rust control copies first and validates that vector. Against the original lossy conversion, the candidate scored 1.69× and 1.78× for valid 54-byte fields, close to the control at 1.69× and 1.77×. For 14-byte fields with every string malformed it fell to 0.88× and 0.92×. Keep the original until a representative command and malformed inputs justify the change.

[First run](owned.tsv) · [Repeat](owned-repeat.tsv). Ratios are within-round medians from 21 shuffled rounds after two warmups. Every string must match the original. Each batch timer includes allocations and excludes verification and dropping the results. An invalid_every value of 0 means no malformed fields. Run twice on permitted cores.

```sh
rustc -O --edition=2021 owned.rs -o "$tmp/owned"
taskset -c 5 "$tmp/owned"
taskset -c 6 "$tmp/owned"
```
