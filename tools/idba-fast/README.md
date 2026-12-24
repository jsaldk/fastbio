# idba-fast (v0.2.0)

Clean-room MIT, zero-dependency (std-only Rust + C11 AVX-512/AVX2/scalar SIMD + optional dual CUDA 13/12 Driver API shims) drop-in acceleration of **IDBA-UD v1.1.1** (`idba_ud` + `fq2fa`).

## Features

- **Drop-in multi-call CLI:** dispatches by `argv[0]` basename (`idba_ud`, `fq2fa`) or `--program idba_ud|fq2fa`.
- **Direct compressed I/O & streaming `fq2fa`:** built-in pure-Rust RFC 1952/1951 DEFLATE reader accepts `.fa`, `.fq`, `.fa.gz`, and `.fq.gz` directly without external subprocesses; uncompressed `fq2fa` streams with constant memory.
- **Unaligned AVX-512 / AVX2 / scalar SIMD:** C11 2-bit DNA encoding and reverse-complement kernels with runtime CPUID/XGETBV dispatch (`--simd auto|avx512|avx2|scalar`), zero aligned `zmm` user-memory ops.
- **Low-memory iterative multi-k DBG:** canonical `(k+1)`-mer edge counting (`u64` / `u128` / 256-bit `Kmer`) with shared batched shards, SWAR word-parallel `revcomp`, uneven-depth relative-coverage pruning, tip clipping, strain-aware bubble merging, previous-k contig seeding, and paired-end scaffolding (`contig-<k>.fa`, `contig.fa`, `scaffold.fa`).
- **Deterministic outputs:** bit-exact identical `contig.fa` SHA-256 across thread counts, SIMD backends, and GPU shims.
- **Optional dual CUDA 13/12 GPU shims:** pure Driver API (`dlopen("libcuda.so.1")`, `ldd` -> `libc.so.6` only) loaded only when `--device gpu` / `--gpu 1` / `--device auto` is requested; zero CUDA libraries opened in default `--device cpu` mode.

## Usage

```bash
# Paired-end FASTQ to interleaved FASTA
fq2fa --merge --filter R1.fq R2.fq reads.fa

# Iterative multi-k metagenome assembly (CPU default)
idba_ud -r reads.fa -o out --mink 20 --maxk 100 --step 20 --num_threads 16

# Direct gzipped input with optional GPU edge counting
idba_ud -r reads.fq.gz -o out --device gpu --num_threads 8
```

### FastBio Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--program <idba_ud\|fq2fa>` | from `argv[0]` | Explicit subcommand dispatch |
| `--device <cpu\|gpu\|auto>` | `cpu` | Execution backend |
| `--gpu <0\|1>` | `0` | Shorthand for `--device cpu\|gpu` |
| `--simd <auto\|avx512\|avx2\|scalar>` | `auto` | Override SIMD backend |

## License

MIT. Clean-room implementation with no upstream IDBA source code.
