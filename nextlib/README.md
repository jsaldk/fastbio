# NextLib · shared FASTA input

Read FASTA records or just sequence lengths with a single iterator API. A native CPython extension scans ASCII blocks. The portable implementation covers Unicode, uncommon line separators and builds without a C compiler. Callers keep their existing text decoder, gzip handling and sequence policies.

## Local setup

From a FastBio checkout with Python 3.10+ and setuptools 77+ installed, run the following. The build uses the local compiler. No model or data download is required.

```bash
python3 -m pip install --no-build-isolation --no-index --no-deps ./nextlib
python3 -c 'from nextlib.fasta import BACKEND; print(BACKEND)'
```

If the command prints `native`, the ten [tested FastBio Python entry points](tests/test_consumers.py) now use the compiled reader automatically. No shell setup is required. If it prints `python`, check your C compiler and Python development headers to enable acceleration.

| NEXTLIB_FASTA | Behavior |
| --- | --- |
| unset or `auto` | Select NextLib when the compiled scanner is available. Otherwise keep the original reader. |
| `0` | Use the original reader, even with NextLib installed. |
| `1` | Require NextLib. Accept its portable reader if the extension is missing. |

These settings affect the integrated runners. Direct calls to `nextlib.fasta` always use NextLib. For source-only testing, add `$PWD/nextlib/src` to `PYTHONPATH`. Input errors propagate without retries.

## Use from Python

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
