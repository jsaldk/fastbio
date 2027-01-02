# NextLib · Optional Fast-PDB and FastGZ Batch I/O

Optional reusable local batch I/O for family-scale `.pdb` and opt-in `.pdb.gz` structure workloads. Plain `.pdb` remains the default (`allow_gz=False`); `.pdb.gz` and mixed plain+gzip batches are strictly opt-in (`allow_gz=True`).

## Local setup

No external downloads or global installation required:

```bash
# Optional: build in-process libfastgz.so (pure-Rust zlib-rs + fused GIL-free CA parser)
cargo build --release --manifest-path tools/fastgz/Cargo.toml

# Source-only usage (or editable install into an isolated venv)
export PYTHONPATH="$PWD/nextlib/src:${PYTHONPATH:-}"
```

Without `libfastgz.so`, `pdb_batch` falls back cleanly to pure-Python stdlib `gzip` with identical deterministic ordering, duplicate-stem rejection, bounded decompression, and RFC 1952 integrity checks.

## Batch API (`nextlib.pdb_batch`)

```python
from nextlib import DecompressionBudget, iter_pdb_batch_bytes, load_family_chains

budget = DecompressionBudget(max_file_bytes=16 * 1024 * 1024, max_total_bytes=512 * 1024 * 1024)
for stem, raw in iter_pdb_batch_bytes("family_dir", allow_gz=True, workers=8, budget=budget):
    process(stem, raw)

chains = load_family_chains("family_dir", allow_gz=True, workers=8, budget=budget, fallback_parser=my_fallback)
```

- Canonical stems (`foo.pdb`, `foo.pdb.gz` -> `foo`) are sorted deterministically; duplicate stems in the same directory raise `ValueError`.
- In-process `libfastgz.so` (`tools/fastgz`) validates multi-member RFC 1952 streams, FHCRC, CRC32, ISIZE, truncated tails, and trailing garbage while enforcing per-file and total decompression budgets.
- Complex structures (multi-model, multi-chain, altloc, noncanonical residue, or non-metadata records) raise `FastPdbFallbackRequired` or invoke `fallback_parser(stem, raw_bytes)`. Atomic loaders (`load_pdb_batch_bytes`, `load_family_chains`) cancel pending work on late failures without returning partial results.

## Verification

```bash
cargo test --release --manifest-path tools/fastgz/Cargo.toml
PYTHONPATH="$PWD/nextlib/src" python3 -m unittest discover -s nextlib/tests -v
```
