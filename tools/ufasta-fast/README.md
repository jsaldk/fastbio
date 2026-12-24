# ufasta-fast

Clean-room MIT-licensed pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512 / AVX2 / scalar drop-in replacement for `ufasta 0.0.3`.

## Subcommands

`one`, `sizes`, `head`, `tail`, `rc`, `n50`, `stats`, `extract`, `format`, `hsort`, `sort`, `dsort`, `rsort`, `split` (plus `--version`, `--help`).

## Extra flags

- `--simd {auto,avx512,avx2,scalar}`: select runtime SIMD backend (default: `auto`, CPUID + OSXSAVE checked).
- `--threads N` / `-j N`: deterministic multi-threaded execution for `rc` and `n50`/`stats` (`1t == Nt` byte-exact).
- `--device cpu`: pure CPU execution (default; 0 MiB VRAM, no `libcuda` dependency).

## AVX-512 safety

All AVX-512 kernels use strictly unaligned loads/stores (`_mm512_loadu_si512` / `_mm512_storeu_si512`) with zero aligned ZMM memory operations on user buffers.

## Build

```sh
cargo build --release --offline
```

## Benchmarks (98 MiB FASTA, 20,000 records x 5,040 bp, median of 5 runs)

| Command | Stock (s) | Fast 1t (s) | Speedup 1t | Fast 16t (s) | Speedup 16t | Stock RSS | Fast 1t RSS | Fast 16t RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sizes` | 0.079 | 0.047 | 1.68x | - | - | 3.0 MiB | 10.0 MiB | - |
| `n50 -a` | 0.085 | 0.042 | 2.01x | 0.016 | 5.41x | 3.0 MiB | 10.0 MiB | 99.0 MiB |
| `one` | 0.151 | 0.086 | 1.74x | - | - | 3.0 MiB | 18.0 MiB | - |
| `rc` | 0.249 | 0.068 | 3.68x | 0.040 | 6.22x | 3.0 MiB | 18.0 MiB | 195.0 MiB |
| `format -l 60` | 0.244 | 0.163 | 1.50x | - | - | 3.0 MiB | 18.0 MiB | - |
| `hsort` | 0.072 | 0.043 | 1.67x | - | - | 102.0 MiB | 102.0 MiB | - |
| `sort` | 0.082 | 0.039 | 2.06x | - | - | 102.0 MiB | 102.0 MiB | - |

`hsort`/`sort` use zero-copy POSIX `mmap` + `writev` with cached key slices; `n50`/`stats` and `rc` with `--threads N` partition the mmap'd file directly on FASTA record boundaries in parallel.

## Parity

- 107 / 107 byte-exact SHA-256 parity checks pass against stock `ufasta 0.0.3` (including `--version`, `--help`, all 14 subcommands, edge cases, `1t`/`16t`, and `--simd auto/avx512/avx2/scalar`).
- 7 / 7 98 MiB SHA-256 checks (`sizes`, `n50 -a`, `one`, `rc`, `format -l 60 -U`, `hsort`, `sort`) match stock byte-for-byte across all 4 SIMD modes and `16t` (`n50 -a`, `rc`).

## License

MIT
