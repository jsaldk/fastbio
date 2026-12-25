# FoldDisco batch adapter

This optional Python 3.9+ tool runs a separately installed local FoldDisco.
It requires only the Python standard library. The [FoldDisco 3.0.0 query
workflow](https://github.com/steineggerlab/folddisco/blob/c2da49dcce1f0492899166ba6a8963095b955583/src/cli/workflows/query_pdb.rs#L351-L383)
already loads its index once per batch. This adapter groups identical requests
before that batch and copies their output bytes to independent files. All
matching and scoring remain upstream. No code, executable or index from
[FoldDisco](https://github.com/steineggerlab/folddisco/blob/c2da49dcce1f0492899166ba6a8963095b955583/LICENSE.md)
is bundled.

Use an existing, trusted UTF-8 manifest with three tab-separated fields per line.
There is no header. The fields are an existing source path, literal query text
and a distinct output basename. Relative paths resolve from the current working
directory. The first two fields form the exact key. The tool preserves paths
and order without normalizing aliases or changing query text. It only supports
the default stock query settings and the optional output header. Use stock
FoldDisco directly for other settings, shared outputs and stdout streaming.

Keep inputs and indexes immutable during a run. There is no cross-run cache.
The output directory must be new and its parent must exist. A failed subprocess
or missing output prevents directory publication. A zero-byte file is valid.

```sh
python3 folddisco_fast.py --binary /path/to/folddisco --index PREFIX \
    --manifest requests.tsv --out-dir results
```

The default CPU budget takes the minimum of 24, available CPUs, affinity,
the root cgroup-v2 quota and a positive SLURM allocation. A positive
`--threads` can lower it. Two slots are reserved for the launcher and
the stock main thread, with a minimum of one Rayon worker. A budget below
three still requires those two coordinating processes. The launcher
does not police threads created internally by external libraries.

## Offline evaluation

```sh
python3 -m unittest -v test_folddisco_fast
python3 folddisco_fast.py --binary /path/to/folddisco --index PREFIX \
    --manifest requests.tsv --benchmark 6 --scratch /path/to/scratch
```

The tests use an opaque local stand-in. They exercise argument handling, launch
counts, exact grouping, independent copies, error propagation, incomplete
output and byte drift. They do not measure FoldDisco performance.

The benchmark rotates three arms over the same immutable corpus, stock binary,
index, thread count and output settings.

- `single` starts stock once per record.
- `native` uses one stock TSV batch containing all records.
- `coalesced` runs one batch of distinct requests and copies duplicate outputs.

Timings include command launch, per-arm staging, processing and output writes.
Input manifest validation, output SHA-256 comparison and cleanup are outside
the timed region. The output JSON includes all samples and medians. A missing,
extra or different file in any arm fails the run. Benchmark outputs are
temporary. Repeated trials share the OS page cache.

Use an all-unique workload as a negative control and a representative mixed
workload. Record stock version, index revision and filesystem separately.
The important comparison is against `native`. Repeat under a controlled
cold-cache setup if that reflects deployment. Duplicates with large output
files may cost more to copy than to recompute. Validate byte stability first,
especially when stock output order can vary between runs.
