# Check FastBio output locally

From the repository root, run `./parity --build` once if you need the CPU tools. This uses the existing build script and requires Bash, Cargo, a C compiler and any missing build dependencies. For a smaller build, try `./parity --build seqtk`. With binaries installed, only Python 3.8+ and its standard library are needed for the runner. No network access or GPU is required for the comparisons.

## Pick the checks

```sh
./parity --list
./parity ufasta.index
./parity seqtk seqkit.lengths
./parity
./parity --bin-dir ./dist/bin --json
```

The runner looks for each `*-fast` binary in `dist/bin`, its tool's `target/release` directory and then `PATH`. Use `--bin-dir` to test a specific build in isolation.

| Check | Upstream arguments |
| --- | --- |
| `seqtk.clean` | `seq -C -l 0` |
| `seqtk.upper` | `seq -U -l 60` |
| `seqkit.lengths` | `fx2tab -n -i -l` |
| `seqkit.upper` | `seq -u -w 60` |
| `ufasta.index` | `sizes -H -i` |
| `ufasta.one` | `one` |

A full pass covers **42 comparisons and 61,670 stdout bytes**. Each row reports matches across files. The first different byte is numbered from 1. Bytes are shown in hex, with `EOF` for a shorter output. Tests continue after a mismatch. The exit code is 0 for a complete match, 1 for any failed check (including a missing executable) and 2 for invalid usage, fixtures or build failure.

## Run the originals on your files

Use an independent installation of each selected original. The short names installed by FastBio can be aliases. The runner checks for the same file, copies and known FastBio wrappers. Check the printed paths to confirm your builds.

```sh
./parity --stock-dir /usr/bin
./parity seqtk --stock-dir /usr/bin --input reads.fa
./parity ufasta.index --stock-dir /opt/originals/bin --input a.fa --input b.fa
```

Use `--input` once per file, or `--here` to select all visible regular files ending in `.fa`, `.faa`, `.fasta`, `.fas`, `.fna`, `.ffn` or `.frn` (case-insensitive). The runner scans only the current working directory. It ignores subdirectories and fails on an empty selection. Use plain, stable FASTA files.

With `--here`, `--input` or `--bench`, the runner needs the original binaries. It checks `PATH` in order, skipping known FastBio aliases, or uses only the directory named by `--stock-dir`. It never uses saved outputs for custom inputs or timing comparisons.

Each tool gets one file per invocation. Both sides must exit successfully and produce nonempty output. The comparison reads stdout through EOF with no sorting, tolerance, whitespace changes or newline conversion. Stderr is diagnostic only. Live checks use temporary disk space for both outputs of one file at a time.

## Measure speed

```sh
# In the checkout, remember the runner's absolute path for this shell
export PARITY="$PWD/parity"
# From any folder with FASTA files
"$PARITY" --here --bench
"$PARITY" seqtk.clean --here --bench --rounds 8 --json
```

For each command and input, the runner checks one warm-up pair and then four timed pairs. It alternates which executable runs first. Set `--rounds` to an even count of at least two. Every invocation uses one worker. SeqKit uses `-j 1` on both sides. FastBio uses `-@ 1` for seqtk and `-j 1` for ufasta to match the original single-threaded programs.

Each measurement includes launching the process, reading the file and writing stdout to temporary storage. It excludes compilation, comparison and setup. This is a warmed-file test. There is no cache eviction. For a check over multiple files, each round sums the times for all files per tool. The reported speedup divides the original median by the FastBio median. A value below 1 means FastBio was slower. A failed check receives no speedup.

`--json` includes the paths, byte counts, failures, median milliseconds and all individual round totals. The summary counts each file once per command, even when timing repeats. Total elapsed time includes verification and warm-ups.

For the optional [standalone assembly builds](https://github.com/jsaldk/fastbio/pull/79), `./parity --asm-dir ./trial-bin` checks only `seqtk.clean`, `seqkit.lengths` and `ufasta.index`. These binaries have separate names and argument lists. Results do not cover other flags, tools or datasets.

## References

[expected.json](expected.json) stores raw ASCII stdout and SHA-256 input checksums. The same uppercase bytes serve both tools after checking that they agree. To reproduce the file independently, put [seqtk 1.1](https://github.com/lh3/seqtk/tree/2ac30555a8501e43f42d607cff829bc48f28c8e7), [SeqKit 2.8.0](https://github.com/shenwei356/seqkit/tree/9f6b0884db8a8acc4d463e2a3faaf20a6c8fd92d) and [ufasta 0.0.3](https://github.com/gmarcais/ufasta/tree/e99f8aa71475aa30212c5fb3b0d9746f1add00b2) in one directory and run the following from the repository root.

```sh
python3 tests/parity/capture.py /opt/originals/bin | cmp tests/parity/expected.json -
python3 tests/parity/test_runner.py
```

The [GitHub workflow](../../.github/workflows/fasta-parity.yml) builds pinned upstream revisions and runs the direct and saved comparisons. Its extra two-file check downloads the complete MMseqs2 examples into temporary storage on the runner only.

## Seven inputs · 15,489 bytes

- Six [Computer Language Benchmarks Game FASTA](https://github.com/hanabi1224/Programming-Language-Benchmarks/blob/ad18b203dd1769724f4eea94fc3ac1e99f6593e0/bench/algorithm/fasta/1.py) outputs use N = 1, 12, 31, 60, 127 and 1000. Each file is the unmodified stdout of `python3 1.py N`. They cover short, exactly wrapped and multiline records, mixed case and ambiguity codes. The largest matches the published `1000_out`. [License](LICENSE.benchmarks)
- [mmseqs.fa](fasta/mmseqs.fa) contains records 1, 2 and 7 from [MMseqs2 QUERY.fasta](https://github.com/soedinglab/MMseqs2/blob/7a7ac874432c0cfead8e46ed43b76ce36347c3a5/examples/QUERY.fasta). Trailing spaces were removed from the three headers. Protein sequences and IDs are unchanged. The original [UniProt](https://www.uniprot.org/help/license) accessions are A7TBS3, Q8WWJ3 and A0A0C6CEA5. Credit to the UniProt Consortium ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and the [MMseqs2 developers](LICENSE.mmseqs2).
