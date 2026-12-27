# Linux x86-64 catalog listing

The same hand-written assembler runs in two builds. The standalone command supports `list` and `ls`, with optional `--all`. It enters through `_start` and calls the Linux kernel directly. The second build replaces only `cmd_list` in a temporary Rust launcher and enters the assembly through the SysV ABI. All other launcher commands retain their Rust implementation.

## Measured effect

For `list --all` on a mixed mock install, the integrated launcher saved **0.22 ms** on the first run and **0.07 ms** on repeat versus [PR #58](https://github.com/jsaldk/fastbio/pull/58). These small differences favor keeping the Rust implementation unless catalog startup dominates a workload.

| Build | Run 1 | Run 2 |
|---|---:|---:|
| Original | 3.732 ms | 3.259 ms |
| #58 enabled | 3.043 ms | 2.456 ms |
| Full CLI + assembly | 2.820 ms | 2.388 ms |
| Assembly command | 1.656 ms | 1.439 ms |

The full CLI with assembly saw **1.09× / 1.11×** median paired gains over #58. The standalone executable saw **1.82× / 1.84×**. Differences in runtime startup, binary size, static formatting and output buffering all contribute to this comparison. The listing-only executable was 80,888 bytes and the combined launcher was 920,392 bytes. #58 was 846,640 bytes. No tool throughput was measured.

## Implementation and checks

- `metadata.py` extracts the pinned catalog and emits only data directives for static strings, column padding, row pointers and visibility. It checks the registry digest and maximum output size. The source of all executed instructions in the standalone command is `listing.s`.
- Assembly resolves the launcher directory, repository and PATH, follows symlinks, checks binary and library file types and assembles the table. It supports color on a terminal and suppresses color under `NO_COLOR`. The PATH cache falls back to scanning beyond 256 directories. A single buffered output retries short writes and interrupted writes.
- Tests compared the complete stdout, stderr and process exit code for 61 featured and 113 total entries across five layouts. All ten listings matched in both runs. The mixed fixture included 39 CPU entries, 32 with mock CUDA libraries and 42 absent tools. The other fixtures covered an empty installation, empty checkout, all binaries with partial CUDA availability, and all binaries with all declared libraries.
- Five extra PATH checks covered non-UTF-8 bytes, empty and unset values, 260 directories and a 5,000-byte component. Two raw pseudo-terminal checks covered ANSI color and suppression. The integrated launcher also passed 226 mock dispatch checks per run for all 113 names and aliases, preserving non-UTF-8 argument bytes and exit status 23.
- The assembly is single-use per process. It expects a stable filesystem and environment, UTF-8 `FASTBIO_ROOT` for the standalone command, a usable procfs and normal Linux paths below 4,096 bytes. Concurrent installation changes, denied syscalls, nonblocking output and broken-pipe behavior remain unqualified. The integrated bridge passes private copies of environment strings. The standalone entry splits its own initial PATH buffer in place.

## Reproduce

Use two local FastBio source trees with the following revisions. The script verifies the launcher source and manifest by digest.

- `BASE` at `262b2dca8e17850554d390925573c661264e8fc5`
- `PR58` at `83e167b8d92cd4f17377358ca2a00748ffe3d1a1`

From this directory on Linux x86-64 with Python 3, Rust/Cargo and GNU binutils, set BASE and PR58 to the checkout roots and run the following. Omit CPU to use the first CPU available.

```sh
CPU=3 OUT=first.json python3 replay.py "$BASE" "$PR58"
CPU=3 ORDER_SEED=614921 OUT=second.json python3 replay.py "$BASE" "$PR58"
```

For just the standalone listing command, build in a disposable directory with EXP pointing to this experiment.

```sh
python3 "$EXP/metadata.py" "$BASE/cli/src/main.rs" > metadata.inc
as --64 "$EXP/listing.s" -o listing.o
ld -o list-x86 listing.o
./list-x86 list --all
```

Each run used 41 randomized paired rounds per layout and command following two warmups. Wall times include process startup with output sent to a null sink. Separate parity checks captured complete outputs. Both runs used the same host and warm local filesystems. In `results.json` and `repeat.json`, `orig`, `pr58`, `integrated` and `asm` report median times and paired speedups over the original. The two `_vs_pr58` entries compare against #58. The bounds use 5,000 bootstrap resamples of the paired ratios. Medians of ratios can differ from ratios of medians.
