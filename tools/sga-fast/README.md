# sga-fast

Clean-room MIT-licensed pure-`std` Rust + C11 runtime-dispatched SIMD (AVX-512 / AVX2 / scalar) + opt-in dual CUDA 13/12 native drop-in replacement for **SGA (String Graph Assembler) v0.10.13**.

> **Credit:** All scientific credit for the String Graph Assembler belongs to Jared Simpson and the Wellcome Trust Sanger Institute.
> Original paper: Simpson & Durbin, *Efficient de novo assembly of large genomes using compressed data structures*, Genome Research (2012).
> This clean-room implementation is provided solely for speed, portability, and zero-dependency deployment.

## Features

- **Zero external Rust crates:** pure `std` only (`ldd` links only `libc.so.6` and `libgcc_s.so.1`).
- **Runtime-dispatched C11 SIMD:** automatic CPUID + XGETBV dispatch (`avx512 -> avx2 -> scalar`) with strictly unaligned AVX-512 loads/stores (`aligned_zmm_mem_ops == 0`).
- **Opt-in dual CUDA 13 / CUDA 12 acceleration:** `libsga_fast_cuda.so` (`sm_75,80,86,89,90,120` + `compute_120` PTX) and `libsga_fast_cuda_cu12.so` (`sm_75..sm_90` + `compute_90` PTX), loaded dynamically via `dlopen("libcuda.so.1")` with zero `libstdc++` or `libcudart` dependencies.
- **CPU default (`--device cpu`):** `0 MiB` VRAM, `0` `libcuda` hits in `LD_DEBUG=libs`.
- **Unmodified core SGA CLI:** `preprocess`, `index`, `correct`, `filter`, `overlap`, `assemble`, `--version`, `--help`, `-t`/`--threads`, `-m`/`--min-overlap`, `-o`/`--out`, `-p`/`--prefix`, `--pe-mode`, `-k`, `-x`.
- **Clean-room pure-`std` gzip:** reads and writes `.gz` (including `.asqg.gz`) with zero external `zlib` dependency. v0.2.0 uses slicing-by-4 CRC-32, 9-bit primary Huffman lookup tables, fixed-chunk parallel RFC 1952 gzip member compression with optional `SG` `FEXTRA` length subfields (ignored by `gzip -t` and stock `sga`), and parallel multi-member decompression.
- **v0.2.0 performance (`200 kb`, `35x`, `100 bp` PE vs stock SGA v0.10.13 on EPYC AVX2):**
  - `overlap`: `1t` `6.913s -> 0.763s` (`9.06x`), `16t` `2.349s -> 0.176s` (`13.36x`)
  - `assemble`: `1t` `0.568s -> 0.425s` (`1.33x`), `16t` (`-t 16`) `0.555s -> 0.231s` (`2.40x`)
  - End-to-end pipeline: `1t` `32.941s -> 9.374s` (`3.51x`), `16t` (`assemble -t 16`) `10.417s -> 2.006s` (`5.19x`), peak RSS `219.7 MiB -> 82.9–93.9 MiB`
  - Parity: `1 contig, 199808 bp, k31 J=0.9990, P=1.0000`, `100%` SHA-256 bit-exact `asm-contigs.fa` and `filt.asqg.gz` across `1t`/`16t`/`avx2`/`scalar`, `gzip -t` OK.

## Usage

```bash
# Drop-in replacement via wrapper
./wrappers/sga preprocess --pe-mode 1 -o pp.fq reads_R1.fq reads_R2.fq
./wrappers/sga index -a ropebwt -t 16 --no-reverse pp.fq
./wrappers/sga correct -k 31 --learn -t 16 -o ec.fa pp.fq
./wrappers/sga index -a ropebwt -t 16 ec.fa
./wrappers/sga filter -x 2 -k 27 -t 16 -o filt.fa ec.fa
./wrappers/sga overlap -m 45 -t 16 filt.fa
./wrappers/sga assemble -m 45 -t 16 -o asm filt.asqg.gz

# Explicit SIMD or GPU backend selection
sga-fast --simd avx512 overlap -m 45 -t 16 filt.fa
sga-fast --device gpu overlap -m 45 filt.fa
```

## Build

```bash
# CPU binary (pure std Rust + C11 SIMD)
cargo build --release

# Optional dual CUDA shims (pure C driver API + embedded fatbin)
./scripts/build_cuda_shim.sh cu13 dist/lib
./scripts/build_cuda_shim.sh cu12 dist/lib
```

## License

MIT — see [LICENSE](LICENSE).
