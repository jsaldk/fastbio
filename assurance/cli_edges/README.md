# CLI boundary checks

Run on 64-bit Linux with Python 3.10+ and trusted release builds. The checks
create synthetic files in a temporary directory, require no network and
perform no machine-wide memory or cache changes.

```sh
for t in seqtk-fast ufasta-fast fastgz fastmanifest; do
    cargo build --offline --release --manifest-path "tools/$t/Cargo.toml" || exit 1
done
python3 assurance/cli_edges/check.py
python3 assurance/cli_edges/replay.py --controls
python3 assurance/cli_edges/replay.py --seqtk-fast tools/seqtk-fast/target/release/seqtk-fast
```

Pass a subset of tool names to `check.py` or `--bin DIR` to use an existing
directory of executables. Missing tools are errors. Each child has a timeout.
Use an ordinary Linux installation with /dev/full to include disk-full checks.

## Contracts

- Compare exact bytes for empty files, one-byte records, repeated names,
  wrapped lines, no final newline, CRLF and lengths immediately around powers
  of two through 2 MiB. Check scalar and automatic dispatch for ufasta.
  [seqtk 1.1](https://github.com/lh3/seqtk/blob/v1.1/kseq.h) counts the byte
  already read before stripping CR. [ufasta 0.0.3](https://github.com/gmarcais/ufasta/blob/v0.0.3/one.cc)
  retains each CR when joining lines. These are distinct output contracts.
- Round-trip gzip and BGZF with Python as a second decoder. Check an empty
  middle member, corruption of the last member, truncation, test mode,
  failed writes and removal of partial file output.
- Limit only the fastgz child to 12 MiB of virtual address space. A request
  for two 8 MiB buffers must fail with a diagnostic and no output. Reject
  overflowing block sizes before allocation. A panic or signal fails the
  check. This covers explicit compression buffer requests. It cannot
  guarantee recovery from kernel OOM kills or arbitrary allocator failures.
- Compare manifest sizes, paths, ordering and digests with Python. Recheck
  same-size edits, repeated paths or fields, unsigned overflow, trailing
  input and escaped Unicode. Duplicate entries are rejected even if equal.

## Diagnostics and independent checks

`PROBE` lines are separate from the required checks. They describe success
under 24 and 96 MiB address-space caps and how the seqtk CLI handles bad
gzip and short quality strings. Upstream seqtk 1.1 can stop on short
qualities with exit status zero. Never use successful conversion as the
only validation of malformed input.

`replay.py` runs all 40 prefixes through length three over three records,
including duplicates, with one and four requested threads. It compares
raw bytes and prints a trace label, status and output digest for independent
replay. Use `--upstream PATH` for the same cases against stock seqtk 1.1.
This verifies bounded input histories. It does not enumerate thread schedules.

`--fixtures NEW_DIR` emits two valid and five faulty representations of
the same output. Pipe one file to `--oracle` for a single PASS or a named
FAIL verdict. The control oracle permits legal line wrapping. Native
comparisons always require the exact byte stream.
