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

## Scope & Limitations (v0.1.0)

- `hmmbuild` supports Stockholm (including multi-MSA), aligned FASTA, and Clustal inputs with `--fast`/`--hand`, `--symfrac`, `--wpb`/`--wnone`/`--wgiven`, `--eent`/`--enone`/`--eset`/`--ere`, `--plaplace`/`--pnone`, and analytic HMMER3-scale E-value calibration (`STATS LOCAL MSV/VITERBI/FORWARD`). It does not yet implement full 9-component Dirichlet mixtures, `--wgsc`/`--wblosum`, or Gumbel/Exp-tail simulation fitting.
- `hmmalign` performs Plan 7 local Viterbi alignment with `--trim` and `stockholm|pfam|afa|a2m` output. It does not yet implement full Forward-Backward posterior accuracy decoding (`PP_cons`) or `--mapali` merging.
- `hmmemit` supports `-c`, `-C` (`--minl`/`--minu`), `-N`, `-a`, `-p`/`-L`, and deterministic `--seed`.
- CUDA plugins accelerate Henikoff position-based weighting (`hmmbuild`) and batched Plan 7 Viterbi forward scoring (`hmmalign`); full traceback remains on CPU for compact memory footprint and bit-exact alignment output.

## License

MIT — see `LICENSE`.
