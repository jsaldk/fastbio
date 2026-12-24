# bowtie1-fast

> **Original Tool:** [Bowtie 1 (v0.12.7)](https://bowtie-bio.sourceforge.net/) — Ultrafast, memory-efficient short-read aligner  
> **Original Authors:** Ben Langmead, Cole Trapnell, Mihai Pop, and Steven L. Salzberg (University of Maryland / Johns Hopkins University)  
> **Paper:** Langmead B, Trapnell C, Pop M, Salzberg SL. *Ultrafast and memory-efficient alignment of short DNA sequences to the human genome.* **Genome Biology** 2009, 10:R25. <https://doi.org/10.1186/gb-2009-10-3-r25>  
> **Upstream License:** Artistic License 1.0 (this clean-room native rewrite is MIT-licensed)  
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!*

Clean-room MIT, zero-dependency (`std`-only Rust + C11 AVX-512/AVX2/scalar SIMD + optional `dlopen` dual CUDA 13/12 GPU backend) drop-in replacement for **Bowtie 1 v0.12.7** (`bowtie` and `bowtie-build`).

## Highlights

- **100% Bidirectional `.ebwt` Index Compatibility:** `bowtie-build` produces stock-compatible Bowtie 1 `.1/.2/.3/.4/.rev.1/.rev.2.ebwt` files readable by stock Bowtie 0.12.7 and `bowtie-inspect`, and `bowtie` reads stock `.ebwt` indexes directly.
- **Drop-In Upstream CLI Parity:** Multi-call binary (`bowtie`, `bowtie-build`, or `bowtie1-fast align|build`) supporting `-v 0..3`, `-n 0..3` (`-l`, `-e`, Maq quality rounding, `--nomaqround`), `--best`, `--strata`, `-k`, `-a`, `-m`, `-M`, `-S`/`--sam` (`--sam-nohead`, `--sam-nosq`, `--sam-RG`, `--mapq`), single-end & paired-end (`-1`/`-2`, `--12`, `-I`, `-X`, `--fr`/`--rf`/`--ff`), `-q`/`-f`/`-r`/`-c`, transparent `.gz` decompression, `--al`/`--un`/`--max`, and deterministic `-p`/`--threads` ordering.
- **Fast Cache-Aligned Planar FM-Index + Bidirectional Pigeonhole Search:**
  - Single-cache-line 64-byte planar bitplane FM-index blocks (128 BWT rows/block) with branchless `valid` bitmasking and single-fetch `occ4`.
  - Early-exit unique-interval (`hi - lo == 1`) exact search + 2-bit XOR `fast_k` mutation lookup for 28 bp Maq seeds (`-n 2`).
  - Zero-allocation parallel FASTQ chunking and output formatting.
- **Portable All-Node CPU SIMD + Optional Dual CUDA 13/12 GPU:**
  - Runtime CPUID dispatch (`AVX-512` -> `AVX2` -> `scalar`) using strictly unaligned AVX-512 loads/stores (`0` aligned ZMM memory ops).
  - Pure `dlopen` dual CUDA 13 (`sm_75..sm_120` + `sm_120` PTX) and CUDA 12 (`sm_75..sm_90` + `sm_90` PTX) shared libraries (`ldd` links `libc.so.6` only; zero CUDA libraries opened in default `--device cpu` mode).

## Head-to-Head Benchmarks vs Stock Bowtie 0.12.7

Measured on real biological genomes: *E. coli* K-12 MG1655 (4.64 Mbp, 1,000,000 × 50 bp SE reads and 500,000 × 50 bp PE pairs) and *A. oryzae* RIB40 (37.9 Mbp, 500,000 × 100 bp SE reads).

### Index Construction (`bowtie-build`)

```
Workload                       Mode      Stock (0.12.7)    bowtie1-fast     Speedup   RAM (Before -> After)
-----------------------------  --------  ----------------  ---------------  --------  -----------------------
E. coli K-12 (4.64 Mbp)        CPU       3.37 s            0.68 s           4.96x     104 MiB -> 103 MiB
A. oryzae RIB40 (37.9 Mbp)     CPU       31.65 s           9.73 s           3.25x     193 MiB -> 820 MiB
```

### Short-Read Alignment (`bowtie`)

```
Workload (Real Genomes)           Mode                Stock (0.12.7)   bowtie1-fast   Speedup   Memory / VRAM (Before -> After)    Mapped Parity
--------------------------------  ------------------  ---------------  -------------  --------  -----------------------------------  -------------
E. coli 1M x 50bp (-v 0)          CPU 1t              5.42 s           2.62 s         2.07x     9 MiB -> 64 MiB                      100.00%
E. coli 1M x 50bp (-v 0)          CPU 16t             3.53 s           0.68 s         5.19x     9 MiB -> 56 MiB                      100.00%
E. coli 1M x 50bp (-v 0)          GPU (RTX A5000)     5.42 s (1t)      1.15 s         4.71x     9 MiB -> 255 MiB RAM / ~350 MiB VRAM 100.00%
E. coli 1M x 50bp (-v 0)          GPU (L40)           5.42 s (1t)      1.24 s         4.37x     9 MiB -> 254 MiB RAM / ~350 MiB VRAM 100.00%
E. coli 1M x 50bp (-v 2 --best)   CPU 1t              29.82 s          5.75 s         5.19x     15 MiB -> 74 MiB                     100.00%
E. coli 1M x 50bp (-v 2 --best)   CPU 16t             2.64 s           0.93 s         2.84x     15 MiB -> 57 MiB                     100.00%
E. coli 1M x 50bp (-v 2 --best)   GPU (RTX A5000)     29.82 s (1t)     1.42 s         21.00x    15 MiB -> 264 MiB RAM / ~350 MiB VRAM 100.00%
E. coli 1M x 50bp (-v 2 --best)   GPU (L40)           29.82 s (1t)     1.59 s         18.75x    15 MiB -> 261 MiB RAM / ~350 MiB VRAM 100.00%
E. coli 1M x 50bp (-n 2 --best)   CPU 1t              22.16 s          5.87 s         3.78x     15 MiB -> 74 MiB                     100.00%
E. coli 1M x 50bp (-n 2 --best)   CPU 16t             3.25 s           0.92 s         3.53x     15 MiB -> 57 MiB                     100.00%
E. coli 1M x 50bp (-n 2 --best)   GPU (RTX A5000)     22.16 s (1t)     1.46 s         15.18x    15 MiB -> 264 MiB RAM / ~350 MiB VRAM 100.00%
E. coli 1M x 50bp (-n 2 --best)   GPU (L40)           22.16 s (1t)     1.67 s         13.27x    15 MiB -> 269 MiB RAM / ~350 MiB VRAM 100.00%
E. coli 1M x 50bp (-a -v 2)       CPU 16t             3.66 s           1.13 s         3.24x     15 MiB -> 60 MiB                     100.00%
E. coli 1M x 50bp (-a -v 2)       GPU (L40)           3.66 s (16t)     1.61 s         2.27x     15 MiB -> 296 MiB RAM / ~380 MiB VRAM 100.00%
E. coli 1M x 50bp (-S SAM -v 2)   CPU 16t             2.66 s           0.87 s         3.06x     15 MiB -> 99 MiB                     100.00%
E. coli 1M x 50bp (-S SAM -v 2)   GPU (RTX A5000)     2.66 s (16t)     1.55 s         1.72x     15 MiB -> 284 MiB RAM / ~350 MiB VRAM 100.00%
A. oryzae 500k x 100bp (-v 2)     CPU 16t             2.75 s           2.52 s         1.09x     40 MiB -> 117 MiB                    100.00%
A. oryzae 500k x 100bp (-v 2)     GPU (RTX A5000)     2.75 s (16t)     2.87 s         0.96x     40 MiB -> 318 MiB RAM / 626 MiB VRAM 100.00%
A. oryzae 500k x 100bp (-n 2)     CPU 16t             2.29 s           3.28 s         0.70x     59 MiB -> 113 MiB                    99.995%
A. oryzae 500k x 100bp (-n 2)     GPU (RTX A5000)     2.29 s (16t)     2.74 s         0.84x     59 MiB -> 318 MiB RAM / 626 MiB VRAM 99.995%
E. coli PE 500k x 50bp (-v 2)     CPU 16t             5.75 s           2.48 s         2.32x     16 MiB -> 108 MiB                    100.00%
E. coli PE 500k x 50bp (-v 2)     GPU (L40)           5.75 s (16t)     2.49 s         2.31x     16 MiB -> 390 MiB RAM / ~420 MiB VRAM 100.00%
```

- **Determinism:** 100% SHA-256 bit-exact across CPU 1t, CPU 16t, `--simd scalar`, `--simd avx2`, `taskset -c 0 -p 8`, `CUDA_VISIBLE_DEVICES="" --device auto`, GPU L40 (CU13 & CU12), and GPU RTX A5000 (CU13 & CU12).
- **Exact All-Hits Parity:** 100.00% exact hit-set match vs stock Bowtie 0.12.7 on `-a -v 2` (738/738), `-a -v 2 --best --strata` (730/730), `-a -n 2 --best --strata` (775/775), and `-m 1 -v 2` (633/633).

## Drop-In Usage

```bash
# Build a stock-compatible Bowtie 1 index (reads plain or .gz FASTA)
bowtie-build reference.fa ref_idx

# End-to-end alignment (<=2 mismatches, best stratum, 16 threads)
bowtie -v 2 --best -p 16 ref_idx reads.fq hits.map

# Maq seed mode with SAM output
bowtie -n 2 -l 28 -e 70 --best -S -p 16 ref_idx reads.fq.gz out.sam

# Paired-end alignment
bowtie -v 2 --best -I 0 -X 250 -S -p 16 ref_idx -1 R1.fq -2 R2.fq out.sam

# Optional GPU acceleration (requires libbowtie1_fast_cuda.so or libbowtie1_fast_cuda_cu12.so)
bowtie -v 2 --best --device gpu -p 8 ref_idx reads.fq hits.map
```

## Build from Source

Requires Rust 1.75+ and a C11 compiler (`gcc`/`clang`). No external Rust crates or system libraries beyond `libc`/`libm`.

```bash
cargo build --release
cargo test --release

# Optional dual CUDA 13 + CUDA 12 shared libraries
./scripts/build_cuda.sh ./lib both
```

## License

MIT License — see [LICENSE](LICENSE).
