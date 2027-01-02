# ufasta-fast

Clean-room MIT-licensed pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512 / AVX2 / scalar drop-in replacement for `ufasta 0.0.3`.

## Subcommands

`one`, `sizes`, `head`, `tail`, `rc`, `n50`, `stats`, `extract`, `format`, `hsort`, `sort`, `dsort`, `rsort`, `split` (plus `--version`, `--help`).

## Extra flags

- `--simd {auto,avx512,avx2,scalar}`: select runtime SIMD backend (default: `auto`, CPUID + OSXSAVE checked).
- `--threads N` / `-j N`: deterministic multi-threaded execution for `sizes`, `n50`/`stats`, `one`, `rc`, and `format` (`1t == Nt` byte-exact).
- `--device cpu`: pure CPU execution (default; 0 MiB VRAM, no `libcuda` dependency).

## AVX-512 safety

All AVX-512 kernels use strictly unaligned loads/stores (`_mm512_loadu_si512` / `_mm512_storeu_si512`) with zero aligned ZMM memory operations on user buffers.

## Build

```sh
cargo build --release --offline
```

## What changed in v0.2.0

- Implemented full AVX2 `copy_strip_nl_case` with branchless ASCII case conversion (previously fell back to scalar).
- Replaced per-byte scalar fallback loops in AVX2 and AVX-512 `copy_strip_nl`, `copy_strip_ws`, and `copy_strip_nl_case` with `ctz`/`ctzll` bitmask span-copy loops.
- Switched `one`, `sizes`, `rc`, `n50`/`stats`, and `format` on regular files to zero-copy POSIX `mmap` with direct-into-buffer output (no intermediate sequence/scratch copies) and batched line-wrapping for `format`.
- Added deterministic `--threads N` parallel execution for `sizes`, `one`, and `format` via FASTA-record-boundary partitioning + `writev`.
- Added zero-allocation decimal `u64` formatting for `sizes`.

## Benchmarks: v0.1.0 -> v0.2.0 (98 MiB FASTA, 20,000 records x 5,040 bp, median of 3 runs, AVX2 CPU)

| Command | v0.1.0 (s) | v0.2.0 (s) | Speedup | v0.1.0 RSS (MiB) | v0.2.0 RSS (MiB) | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sizes 1t` | 0.0434 | 0.0334 | 1.30x | 10.0 | 100.0 | PASS |
| `sizes 8t` | 0.0442 | 0.0154 | 2.87x | 10.0 | 98.0 | PASS |
| `sizes 16t` | 0.0465 | 0.0150 | 3.11x | 10.0 | 99.0 | PASS |
| `n50 -a 1t` | 0.0424 | 0.0313 | 1.36x | 10.0 | 100.0 | PASS |
| `n50 -a 8t` | 0.0152 | 0.0150 | 1.01x | 98.0 | 98.0 | PASS |
| `n50 -a 16t` | 0.0153 | 0.0156 | 0.98x | 99.0 | 99.0 | PASS |
| `one 1t` | 0.1016 | 0.0526 | 1.93x | 18.0 | 108.0 | PASS |
| `one 8t` | 0.0950 | 0.0405 | 2.35x | 18.0 | 194.0 | PASS |
| `one 16t` | 0.0928 | 0.0356 | 2.60x | 18.0 | 195.0 | PASS |
| `rc 1t` | 0.0540 | 0.0447 | 1.21x | 18.0 | 116.0 | PASS |
| `rc 8t` | 0.0407 | 0.0417 | 0.98x | 194.0 | 194.0 | PASS |
| `rc 16t` | 0.0365 | 0.0361 | 1.01x | 195.0 | 195.0 | PASS |
| `format -l 60 -U 1t` | 0.2419 | 0.0604 | 4.01x | 18.0 | 108.0 | PASS |
| `format -l 60 -U 8t` | 0.2099 | 0.0442 | 4.75x | 18.0 | 194.0 | PASS |
| `format -l 60 -U 16t` | 0.2102 | 0.0376 | 5.59x | 18.0 | 195.0 | PASS |
| `hsort 1t` | 0.0376 | 0.0401 | 0.94x | 101.0 | 101.0 | PASS |
| `sort 1t` | 0.0373 | 0.0392 | 0.95x | 101.0 | 101.0 | PASS |

Peak RSS for v0.2.0 `1t` reflects clean read-only file-backed `mmap` pages counted by `ru_maxrss` (shared with the kernel page cache rather than private heap). Multi-threaded `one`, `rc`, and `format` additionally buffer one chunk per thread for deterministic `writev` output.

## Parity

- 53 / 53 byte-exact SHA-256 parity checks pass against v0.1.0 across `sizes`, `sizes -H -i`, `n50 -a`, `one`, `rc`, `format -l 60 -U`, `format -l 70 -L -s`, `format -l 80`, `hsort`, `sort`, `--threads 1/8/16`, and `--simd scalar/avx2`.
- All 4 SIMD backends (`auto`, `avx512`, `avx2`, `scalar`) verified byte-exact on Xeon AVX-512 with zero `libcuda` loads.

## License

MIT

## Experimental decimal output

Build with `cargo build --release --features blood-backport` to try the packed decimal formatter on `sizes -i`. It appends up to eight digits at a time using a technique from [Blood 0.0.24](https://github.com/anomalyco/blood/releases/tag/v0.0.24). See [the MIT notice](BLOOD-LICENSE.txt). The default build keeps the original formatter. Both builds use Rust and the existing C helpers.
