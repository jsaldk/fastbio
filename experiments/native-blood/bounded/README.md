# Whole-file index with bounded output buffering

Experimental Linux x86-64, single-file, single-thread CPU test. This extends
the [earlier Blood index](../sizes/main.blood). The new executable accepts
`-i PATH` for `ufasta-fast sizes -i PATH` and `-Hi PATH` for
`ufasta-fast sizes -H -i PATH`. The latter also writes the first header word.
Valid invocations use a readable regular file. Stdin, other flags, arbitrary
CLI diagnostics and concurrent file mutation are outside this experiment.

The file is mapped read-only. The output buffer holds up to 256 KiB and flushes
between records. Very long header words bypass the staging buffer. Peak RSS
can still include the full file mapping. Read and write failures propagate.
The implementation stays outside the installer and production builds.

## Synthetic results

[Run one](run1.json) · [Run two](run2.json)

One logical CPU on a shared host, cached inputs, one controlled benchmark
process. End-to-end times include startup, parsing and stdout to a local
temporary file. Timing excludes opening that destination, input preparation,
output comparison, compilation and the separate memory probes. All permutations
of the commands ran twice per cell. The basic index used 48 paired trials and
the first-word index used 12. Each speedup is a median of paired comparator
time divided by the new Blood time. These runs used identical synthetic inputs.

| Workload | Stock Rust | Packed Rust | Earlier Blood |
|---|---:|---:|---:|
| -i tiny | 1.78× / 1.70× | 1.38× / 1.30× | 1.13× / 1.16× |
| -i medium | 1.30× / 1.16× | 1.17× / 1.06× | 1.10× / 1.00× |
| -i wrapped | 1.14× / 1.15× | 1.03× / 1.03× | 1.06× / 1.04× |
| -i long | 1.08× / 1.12× | 1.12× / 1.09× | 1.00× / 1.01× |
| -Hi tiny | 1.50× / 1.70× | 1.22× / 1.29× | — |
| -Hi medium | 1.25× / 1.28× | 1.13× / 1.15× | — |
| -Hi wrapped | 1.15× / 1.14× | 1.02× / 1.00× | — |
| -Hi long | 1.09× / 1.11× | 1.11× / 1.10× | — |

On tiny records with header words the new process reached 13,272 / 13,280 KiB
peak RSS against 21,844 / 21,748 KiB for stock Rust. Wrapped records had
little advantage against the packed Rust control. The original Blood index
was effectively tied on long inputs.

Each run checked 128 boundary cases in both modes. Cases include embedded
NUL, non-UTF8 headers, CRLF, inline `>`, missing LF at EOF, a long run of empty
records and header lengths on both sides of the buffer limit. Every invocation
must produce exact stdout, empty stderr and zero exit status. The independent
Python byte oracle also checks the Rust and previous Blood executables.
The RSS probe forks from a small fresh Linux executable to avoid inheriting
the generator's large working set. Reported RSS is the median of three
untimed probes per command in KiB. It includes mapped input pages.

## Reproduce

From this checkout, using Bash, Blood 0.0.24 with Clang 18, Rust/Cargo, a C
compiler and Python 3. Use a clone containing the two pinned public Git objects.
The packed Rust control is from [PR #56](https://github.com/jsaldk/fastbio/pull/56).
The earlier Blood command has no header mode, so only participates in `-i`.

```bash
set -euo pipefail
top="$(git rev-parse --show-toplevel)"
d="$(mktemp -d)"
git -C "$top" worktree add --detach "$d/stock" 262b2dca8e17850554d390925573c661264e8fc5
git -C "$top" worktree add --detach "$d/packed" 94c892b05030081758675853a1fde265c4715126
(cd "$d/stock/tools/ufasta-fast" && CARGO_TARGET_DIR="$d/a" cargo build --offline --locked --release)
(cd "$d/packed/tools/ufasta-fast" && CARGO_TARGET_DIR="$d/b" cargo build --offline --locked --release --features blood-backport)
cd "$top/experiments/native-blood/bounded"
blood --version
blood test
blood build --release -o "$d/bounded"
(cd ../sizes && blood build --release -o "$d/prior")
cc -O2 -Wall -Wextra -Werror peak.c -o "$d/peak"
python3 -m unittest -v test_bench
python3 bench.py --stock "$d/a/release/ufasta-fast" --packed "$d/b/release/ufasta-fast" \
  --prior "$d/prior" --blood "$d/bounded" --probe "$d/peak" --out "$d/report.json"
git -C "$top" worktree remove "$d/stock"
git -C "$top" worktree remove "$d/packed"
```

Qualification on production-scale files and cold storage remains open.
These measurements do not separate the language from the algorithm.

## Additional control against standalone x86-64

[Matched trial](asm.json) · [Assembly source](https://github.com/jsaldk/fastbio/tree/8c12c6693099531ad39d0b19b247ff2de7705fe5/experiments/x86_64)

The existing #63 assembly command won all eight comparisons. The median of
assembly time divided by Blood time for tiny, medium, wrapped and long files
was 0.735×, 0.853×, 0.856× and 0.745× for the basic index. With header words
the ratios were 0.807×, 0.905×, 0.921× and 0.778×. Keep the existing paths.

This separate CPU run used the same Blood binary, input digests and complete
output digests as both Rust comparisons. Each command passed 128 edge cases
per mode. Each cell has 20 alternating pairs. All 320 timed invocations
matched the byte oracle, exited successfully and produced empty stderr.
The two benchmark series are independent. Compare commands within one series.

Run from the same directory after building the Blood command above, with
GNU binutils (2.44 here) and the #63 Git object available locally.

```bash
top="$(git rev-parse --show-toplevel)"
git -C "$top" worktree add --detach "$d/asm-src" 8c12c6693099531ad39d0b19b247ff2de7705fe5
(
  cd "$d/asm-src/experiments/x86_64"
  as --64 common/io.S -o "$d/io.o"
  as --64 ufasta/sizes.S -o "$d/sizes.o"
  as --64 decimal/decimal.S -o "$d/decimal.o"
  ld -z noexecstack -o "$d/sizes" "$d/io.o" "$d/sizes.o" "$d/decimal.o"
)
python3 assembly_control.py --asm "$d/sizes" --blood "$d/bounded" --out "$d/asm.json"
git -C "$top" worktree remove "$d/asm-src"
```
