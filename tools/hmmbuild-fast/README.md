# hmmbuild-fast

**Original Tool:** HMMER 3.4 (`hmmbuild`, `hmmalign`, `hmmemit`) — Sean R. Eddy & Howard Hughes Medical Institute ([http://hmmer.org/](http://hmmer.org/), BSD-3-Clause).
> *This clean-room MIT-licensed native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original HMMER authors. Please cite the HMMER3 papers.*

`hmmbuild-fast` is a pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512/AVX2/scalar + opt-in dual CUDA 13/12 multi-call drop-in replacement for `hmmbuild`, `hmmalign`, and `hmmemit`.

## Key Features

- **Zero external Rust crates**, zero Python, zero runtime CUDA dependency (`ldd` links `libc`, `libm`, `libgcc_s` only).
- **Safe portable SIMD**: runtime CPUID dispatch (`--simd auto|avx512|avx2|scalar`) with unaligned AVX-512 loads/stores (`aligned_zmm_mem_ops == 0`).
- **Pure CPU default** (`--device cpu`, `0 MiB` VRAM, `0` `libcuda` hits in `LD_DEBUG=libs`).
- **Opt-in dual CUDA 13 / CUDA 12 plugins** loaded dynamically via `dlopen("libcuda.so.1")` using the pure C driver API (`ldd` shows `libc.so.6` only).
  - `libhmmbuild_fast_cuda.so`: CUDA 13 (`sm_75,80,86,89,90,120` + `compute_120` PTX)
  - `libhmmbuild_fast_cuda_cu12.so`: CUDA 12 (`sm_75,80,86,89,90` + `compute_90` PTX)
- **Bit-exact determinism**: identical SHA-256 outputs across `--simd {auto,avx2,scalar}`, `1t == 16t`, and CPU == GPU.
- **HMMER 3.4 interop**: emits valid `HMMER3/f` profiles accepted directly by stock `hmmstat`, `hmmpress`, and `hmmsearch`.

## Usage

```bash
# Multi-call subcommands or drop-in wrappers (wrappers/{hmmbuild,hmmalign,hmmemit})
hmmbuild-fast hmmbuild -o /dev/null family.hmm family.sto
hmmbuild-fast hmmalign --trim --outformat stockholm -o aligned.sto family.hmm queries.fa
hmmbuild-fast hmmemit -c family.hmm
hmmbuild-fast hmmemit -N 1000 --seed 42 -o sampled.fa family.hmm

# Optional flags
--device {cpu,gpu,cuda}           # default: cpu
--simd {auto,avx512,avx2,scalar}  # default: auto
```

## Build

```bash
# CPU binary (pure std + C11 SIMD)
cargo build --release

# Optional dual CUDA 13 / CUDA 12 driver-API plugins
bash scripts/build_cuda.sh dist/lib build_cuda_tmp
```

## Performance (HMMER 3.4, AMD EPYC 7452 AVX2, 3-run min)

| Workload | Stock HMMER 3.4 | v0.1.0 | v0.2.0 | Speedup vs stock |
|---|---:|---:|---:|---:|
| `hmmbuild` `1000x350` (1t) | `0.1831s` | `0.0166s` | `0.0160s` | `11.4x` |
| `hmmbuild` `multi_50` (16t) | `0.3539s` | `0.1463s` | `0.0433s` | `8.2x` |
| `hmmalign` `5k` seqs (1t, auto) | `2.3848s` | `2.6421s` | `0.4616s` | `5.2x` |
| `hmmalign` `5k` seqs (16t, auto) | — | `0.2193s` | `0.0797s` | `29.9x` vs 1t |
| `hmmemit` `10k` seqs | — | `0.0946s` | `0.0984s` | — |

All v0.2.0 outputs match v0.1.0 SHA-256 bit-for-bit across `--simd {auto,avx2,scalar}` and `1t`/`16t`, with stock `hmmsearch` interop at `r = 0.999487` (`20/20` top hits).

## What Changed in v0.2.0

- **8-sequence lockstep AVX2 Plan 7 Viterbi DP** (`hmm_viterbi_dp_batch8`): vectorizes `M`, `I`, and `D` states simultaneously across 8 sequences per lane using node-major L1-resident emission tables, register-carried transitions, and direct 8-byte packed traceback writes.
- **Reusable per-worker scratch arenas** (`pool::parallel_map_with_state`): eliminates per-sequence heap allocation and zero-fill across both batch-8 and single-sequence alignment paths.
- **Flat sparse inserts & zero-alloc formatter**: replaces per-sequence `Vec<Vec<u8>>` insert tables and per-row temporary buffers with compact `(slot, start, len)` runs written straight into a single pre-allocated byte buffer.
- **Parallel multi-MSA `hmmbuild`**: distributes multi-family builds (e.g. `multi_50`) across `--cpu` worker threads with single-threaded inner builds and deterministic output ordering.

## 10WH Streaming Flat-MSA, Slice-by-8 CRC32 & Batched DP Optimization

Replaces `Vec<Vec<u8>>` + column-major `cols_cm` materialization on the CPU `hmmbuild` path with a
contiguous `FlatMsa` streaming FASTA reader and zero-copy parallel multi-Stockholm block parser,
adds 256-byte alphabet LUTs, parallel slice-by-8 CRC32 with exact GF(2) `crc32_combine`, row-major
Henikoff PB weighting (zero `cols_cm` allocation on CPU), fixed-block deterministic parallel
match/transition/insert counting, length-sorted 8-way AVX2 `hmmalign` pairing with hoisted `k==1`
and `v_row_max` tracking, and branchless zero-intermediate `hmmemit` streaming.

Measured on a 32-core AMD EPYC 7371 (AVX2, `--device cpu`, median of 3 interleaved repeats on
local NVMe; 100% SHA-256 byte-exact parity across all 17 cases):

```text
Workload                 Threads   Before (s)   After (s)   Speedup   RSS (MiB)          RSS Cut
hmmbuild aliBLAT 14.8k   1         0.1024       0.0509      2.01x     15.54 -> 6.64      2.34x
hmmbuild aliBLAT 14.8k   8         0.1000       0.0254      3.93x     15.52 -> 6.65      2.33x
hmmbuild x8 118.3k×263   1         1.0738       0.3795      2.83x     102.43 -> 35.64    2.87x
hmmbuild x8 118.3k×263   8         1.0785       0.1205      8.95x     101.84 -> 33.12    3.07x
hmmbuild x8 118.3k×263   16        1.0593       0.1020      10.38x    102.38 -> 33.16    3.09x
hmmbuild sdr3k 3k×1446   8         0.0647       0.0283      2.28x     12.62 -> 7.14      1.77x
hmmbuild multi_50 sto    16        0.1282       0.0665      1.93x     50.13 -> 42.02     1.19x
hmmalign 5k mixed        1         0.6191       0.4744      1.31x     8.10 -> 8.56       0.95x
hmmalign 5k mixed        16        0.0683       0.0515      1.33x     13.55 -> 14.54     0.93x
hmmemit -N 20000         1         0.1351       0.0655      2.06x     14.64 -> 8.14      1.80x
```

## Scope & Limitations (v0.2.0)

- `hmmbuild` supports Stockholm (including multi-MSA), aligned FASTA, and Clustal inputs with `--fast`/`--hand`, `--symfrac`, `--wpb`/`--wnone`/`--wgiven`, `--eent`/`--enone`/`--eset`/`--ere`, `--plaplace`/`--pnone`, and analytic HMMER3-scale E-value calibration (`STATS LOCAL MSV/VITERBI/FORWARD`). It does not yet implement full 9-component Dirichlet mixtures, `--wgsc`/`--wblosum`, or Gumbel/Exp-tail simulation fitting.
- `hmmalign` performs Plan 7 local Viterbi alignment with `--trim` and `stockholm|pfam|afa|a2m` output. It does not yet implement full Forward-Backward posterior accuracy decoding (`PP_cons`) or `--mapali` merging.
- `hmmemit` supports `-c`, `-C` (`--minl`/`--minu`), `-N`, `-a`, `-p`/`-L`, and deterministic `--seed`.
- CUDA plugins accelerate Henikoff position-based weighting (`hmmbuild`) and batched Plan 7 Viterbi forward scoring (`hmmalign`); full traceback remains on CPU for compact memory footprint and bit-exact alignment output.

## License

MIT — see `LICENSE`.
