# NextLib · FASTA and PDB I/O

Stream FASTA records, count sequence lengths or copy a PDB file byte for byte. Plain files and gzip paths share the same interface. A native CPython extension scans ASCII blocks. The portable implementation covers Unicode, uncommon line separators and builds without a C compiler. Callers keep their existing text decoder, gzip handling and sequence policies.

## Local setup

From a FastBio checkout with Python 3.10+ and setuptools 77+ installed, run the following. The build uses the local compiler. No model or data download is required.

```bash
python3 -m pip install --no-build-isolation --no-index --no-deps ./nextlib
python3 -c 'from nextlib.fasta import BACKEND; print(BACKEND)'
export NEXTLIB_FASTA=1
```

Check for `native` to benchmark the compiled extension. For source-only use, add `$PWD/nextlib/src` to `PYTHONPATH` instead. Set the environment variable only in programs that opt in. Without it the ten [tested FastBio Python entry points](tests/test_consumers.py) keep their current readers. Requesting the new path with the package absent raises an import error.

## Read and write files

```python
from nextlib import read_fasta, write_fasta, read_pdb, write_pdb, iter_pdb, read_pdb_many

# Keep one sequence in memory at a time.
count = write_fasta("copy.fa.gz", read_fasta("input.fa"), width=80)

# Retain the complete PDB byte stream, including the final newline if present.
data = read_pdb("input.pdb.gz")
size = write_pdb("copy.pdb", data)
write_pdb("streamed.pdb.gz", iter_pdb("copy.pdb"))

# Request order and duplicates are preserved. Missing paths yield None.
paths = ["copy.pdb", "missing.pdb", "copy.pdb"]
for path, content in zip(paths, read_pdb_many(paths, workers=4)):
    print(path, None if content is None else len(content))
```

- A `.gz` suffix selects gzip on paths. Paths use UTF-8 for FASTA and binary mode for PDB. With open streams, callers handle compression and keep ownership.
- `read_fasta` takes the same options as `records`. `write_fasta` consumes ordered pairs of strings, retaining duplicates, case and empty records. Width 0 writes each sequence on one line. Embedded line breaks, outer header whitespace and wrapping that would turn a sequence fragment into a header or strip spaces raise an error. Rewriting FASTA normalizes line endings and wrapping.
- PDB I/O keeps the original uncompressed bytes, including comments, ATOM, HETATM, MODEL, CONECT, padding, alternate locations and mixed line endings. There is no structure parser or coordinate transformation. Gzip output uses a fixed timestamp and empty filename. The compressed container can differ from the input.
- `read_pdb_many` reads up to `workers` files at a time (default 1). A zero-byte file yields `b""`. Permission and gzip decoding errors propagate. `iter_pdb` and `write_pdb` also support streaming a single large file in chunks.
- Writes to paths stage a private file alongside the destination. By default publication uses a hard link and fails if the destination exists. Set `overwrite=True` to replace the destination atomically on success. A failed write to an open stream can leave a partial record.

## Stream FASTA records and lengths

```python
from nextlib.fasta import records, lengths

with open("input.fa", encoding="utf-8") as source:
    for key, sequence in records(source, header="id"):
        print(key, len(sequence))

with open("input.fa", encoding="utf-8") as source:
    total = sum(lengths(source))
```

- Open streams in text mode with universal newlines. For gzip, use `gzip.open(path, "rt", encoding="utf-8")`. The caller owns the stream.
- Records keep their input order, case, internal spaces, duplicates and empty sequences. Body lines are stripped at both ends and concatenated.
- Header mode `full` strips both ends, `literal` preserves spaces after the marker and `id` takes the first word. Empty IDs raise `IndexError` in ID mode. Set `indented=True` to detect headers after leading whitespace.
- Set `splitlines=True` to match all line breaks recognized by `str.splitlines()`. To reject content before a header, supply the message via `preamble_error`.
- Reads use 65,536 characters by default and extend to the end of the last line. Memory depends on the block and the longest line, plus one record for full sequences. No full-file copy or file-size assumption is needed. A list or dictionary built by a caller still costs memory.
- Use only for stable input files. Streaming can expose an earlier valid record before a later read or decode error. Collect the result first if the caller needs all-or-nothing publication.

## Check correctness and speed

```bash
python3 -m unittest discover -s nextlib/tests -v
python3 nextlib/bench.py input.fa --rounds 16
```

The timing compares UTF-8 input, full headers and ordered outputs against a simple whole-file Python reader. Each pair alternates execution order. The script checks every result, including empty records. Medians use a warm filesystem cache. The ratio is the median of paired times. This isolates loading and does not measure downstream work.
