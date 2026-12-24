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

## Scope & Limitations (v0.2.0)

- `hmmbuild` supports Stockholm (including multi-MSA), aligned FASTA, and Clustal inputs with `--fast`/`--hand`, `--symfrac`, `--wpb`/`--wnone`/`--wgiven`, `--eent`/`--enone`/`--eset`/`--ere`, `--plaplace`/`--pnone`, and analytic HMMER3-scale E-value calibration (`STATS LOCAL MSV/VITERBI/FORWARD`). It does not yet implement full 9-component Dirichlet mixtures, `--wgsc`/`--wblosum`, or Gumbel/Exp-tail simulation fitting.
- `hmmalign` performs Plan 7 local Viterbi alignment with `--trim` and `stockholm|pfam|afa|a2m` output. It does not yet implement full Forward-Backward posterior accuracy decoding (`PP_cons`) or `--mapali` merging.
- `hmmemit` supports `-c`, `-C` (`--minl`/`--minu`), `-N`, `-a`, `-p`/`-L`, and deterministic `--seed`.
- CUDA plugins accelerate Henikoff position-based weighting (`hmmbuild`) and batched Plan 7 Viterbi forward scoring (`hmmalign`); full traceback remains on CPU for compact memory footprint and bit-exact alignment output.

## License

MIT — see `LICENSE`.
