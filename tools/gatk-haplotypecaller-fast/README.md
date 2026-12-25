# gatk-haplotypecaller-fast

Zero-dependency Rust + C11 SIMD pilot implementing the exact **GATK PairHMM Forward** algorithm (`LOGLESS_CACHING` semantics with automatic `f64` overflow/underflow fallback) and a deterministic local **de Bruijn graph assembly** kernel.

License: MIT.

## Scope

- Exact PairHMM Forward likelihood computation in `f32` (`INITIAL_CONSTANT = 2^120`, `MIN_ACCEPTED = 1e-28`) with per-pair automatic fallback to a dynamically rescaled `f64` reference path.
- Inter-haplotype batched C11 SIMD kernels (`avx2` 8-lane with FMA, `avx512` 16-lane with unaligned loads/stores, and `scalar` fallback) selected at runtime via CPUID or explicitly with `--simd auto|avx512|avx2|scalar`.
- Deterministic `std::thread::scope` parallel execution across reads with bitwise-identical output across thread counts (`1t == 8t == 16t`).
- Deterministic local de Bruijn graph builder (`k`-mer edge counting, support pruning, cycle-safe source-to-sink path enumeration) for active-region haplotype extraction.
- Not a full replacement for GATK HaplotypeCaller VCF emission or annotation pipelines.

## Build

Requires Rust (`rustc`/`cargo`, edition 2021) and a C11 compiler (`gcc`/`clang`) on `x86_64`.

```bash
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
cargo build --release --offline
```

Release binary: `target/release/gatk-hc-fast` (zero external crate dependencies, pure `libc`/`libm`/`libgcc_s` linkage).

## CLI

```bash
gatk-hc-fast smoke [--json]
gatk-hc-fast pairhmm [--reads N] [--haps M] [--read-len L] [--hap-len H] \
  [--reads-file PATH --haps-file PATH] [--seed U64] [--threads T] \
  [--simd auto|avx512|avx2|scalar] [--precision auto|f32|f64] \
  [--dump-scores PATH] [--json]
gatk-hc-fast assemble (--synthetic | --reads-file PATH) \
  [--k 25] [--min-support 2] [--max-haplotypes 64] [--seed U64] [--json]
```

## Benchmarks

Measured on AMD EPYC 7702 (`avx2` + `fma`, no `avx512`), synthetic matrix `256 reads x 64 haplotypes`, `read_len = 150 bp`, `hap_len = 200 bp`, `491,520,000` DP cells (`seed = 42`, `fallback_count = 0`):

```text
Mode         Threads   Wall ms   GCUPS    Speedup vs f64-1t   Speedup vs scalar-1t
----------------------------------------------------------------------------------
scalar-f64         1  2505.036   0.196               1.00x                    --
scalar-f32         1  1169.549   0.420               2.14x                 1.00x
scalar-f32         8   148.739   3.305              16.84x                 7.86x
scalar-f32        16    76.482   6.427              32.75x                15.29x
avx2-f32           1   152.556   3.222              16.42x                 7.67x
avx2-f32           8    20.992  23.415             119.33x                55.71x
avx2-f32          16    12.754  38.538             196.41x                91.70x
```

## Parity and Determinism

- Built-in `smoke --json`: `max_err_scalar = 1.095e-6`, `max_err_simd = 1.095e-6`, `det_err_1v4 = 0.000e0`, `fallback_triggered = 1`, `fallback_err = 0.000e0`.
- Python TSV parity (`64 x 32`, `2048` pairs, `avx2` vs `scalar-f64`): `max_abs_err = 2.000e-6` (`< 1e-4` gate).
- Determinism (`1t == 8t == 16t`): identical SHA-256 `23bdacea0d7f8c8596eb1223697bde011c499cc327cdef4dc3b75c4963037ff6`.
