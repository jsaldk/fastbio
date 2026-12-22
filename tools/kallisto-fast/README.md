# kallisto-fast

- **Original Tool:** [kallisto](https://pachterlab.github.io/kallisto/) (v0.43.0)
- **Original Authors:** Nicolas L. Bray, Harold Pimentel, Páll Melsted, and Lior Pachter
- **Paper:** Bray et al., *Near-optimal probabilistic RNA-seq quantification*, Nature Biotechnology **34**, 525–527 (2016), [doi:10.1038/nbt.3519](https://doi.org/10.1038/nbt.3519)
- **Upstream License:** BSD-2-Clause

> This clean-room native Rust + C11 SIMD implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite Bray et al. (2016) when using this tool in research.

## Overview

`kallisto-fast` is a zero-dependency, drop-in native replacement for `kallisto` v0.43.0 written from the published mathematical specification in Rust + C11 SIMD (`AVX-512` / `AVX2` / scalar runtime CPUID dispatch, pure-Rust `flate2`/`zlib-rs` for `.gz` I/O, and zero external library dependencies beyond `libc`, `libm`, and `libgcc_s`).

Key engineering highlights:
- **Flat Cache-Friendly T-DBG Index (`index`):** Sharded parallel canonical 2-bit k-mer aggregation (`u64`), maximal unitig compaction with exact deduplicated equivalence classes, parallel lock-free open-addressed hash table construction (16-byte slots with Lemire fast-range indexing), and zero-copy 8-byte-aligned `mmap` loading.
- **Runtime-Dispatched C11 SIMD (`AVX-512` / `AVX2` / scalar):** Vectorized ASCII-to-2-bit DNA encoding, batched SplitMix64 hashing with software prefetch pipelining (`__builtin_prefetch`), vectorized sorted equivalence-class intersection, and O(1) 2-bit contig k-jump verification.
- **Safe Multi-Threaded I/O & Determinism:** Zero-copy SIMD `memchr` FASTQ framing (no speculative newline skips, safe on variable-length `L -> L-2` reads), parallel paired-end `.fastq.gz` decompression, unconditional RAII queue closing (deadlock-free on malformed FASTQ or corrupt `.gz`), and bit-exact `-t 1 == -t N` determinism across threads and plain/gzipped inputs.
- **Connected-Component EM & Parallel Bootstraps:** Gene-level connected-component EM with exact O(E) sequential-binomial (BTPE) multinomial sampling and parallel zero-allocation bootstrap TSV output.

## Benchmark Results (CPU)

Measured on a synthetic 15,000-transcript multi-isoform transcriptome (4,000 genes, 32.7 Mbp, 10,884,233 unique 31-mers, 41,770 contigs) with 500,000 variable-length SE and PE reads (plain `.fq` and `.fq.gz`, 0.4% sequencing errors). Wall time and peak RSS are medians of 3 interleaved runs on an x86_64 AVX2 Linux server (capped at 16 threads):

```text
Workload                | Mode | kallisto v0.43.0 | kallisto-fast | Speedup | Peak RSS (Before -> After)
------------------------+------+------------------+---------------+---------+---------------------------
index (1t)              | CPU  | 27.87s           |  4.59s        |  6.07x  | 614.7 MiB -> 942.5 MiB
index (16t vs orig 1t)  | CPU  | 25.73s           |  3.89s        |  6.61x  | 613.7 MiB -> 1007.8 MiB
quant PE plain (1t)     | CPU  |  4.30s           |  1.80s        |  2.39x  | 418.0 MiB -> 260.0 MiB
quant PE plain (16t)    | CPU  |  1.73s           |  0.26s        |  6.65x  | 548.0 MiB -> 286.0 MiB
quant PE .fq.gz (1t)    | CPU  |  4.70s           |  1.61s        |  2.92x  | 418.0 MiB -> 260.0 MiB
quant PE .fq.gz (16t)   | CPU  |  2.26s           |  0.36s        |  6.28x  | 548.0 MiB -> 269.0 MiB
quant SE plain (1t)     | CPU  |  2.56s           |  0.86s        |  2.98x  | 418.0 MiB -> 260.0 MiB
quant SE plain (16t)    | CPU  |  1.79s           |  0.18s        |  9.94x  | 543.0 MiB -> 260.0 MiB
quant SE .fq.gz (16t)   | CPU  |  1.98s           |  0.36s        |  5.50x  | 543.0 MiB -> 259.0 MiB
quant PE -b 100 (16t)   | CPU  |  4.06s           |  1.44s        |  2.82x  | 548.0 MiB -> 285.0 MiB
```

### Numerical & Alignment Parity vs kallisto v0.43.0

```text
Mode     | n_pseudoaligned         | n_unique              | est_counts Pearson r | tpm Pearson r | -t 1 == -t 16
---------+-------------------------+-----------------------+----------------------+---------------+--------------
PE plain | 499,946 / 499,946 (100%)| 51,732 / 51,732 (100%)| 0.99999983           | 0.99999925    | bit-exact
SE plain | 495,499 / 495,499 (100%)| 27,549 / 27,549 (100%)| 0.99999980           | 0.99999986    | bit-exact
```

## Drop-In Usage

Identical command-line syntax to `kallisto` v0.43.0:

```bash
# Build transcriptome index (supports -t/--threads)
kallisto index -i transcripts.idx -k 31 -t 16 transcripts.fa.gz

# Paired-end quantification (plain or .fastq.gz)
kallisto quant -i transcripts.idx -o out_pe -t 16 --plaintext reads_1.fq.gz reads_2.fq.gz

# Single-end quantification with bootstraps
kallisto quant -i transcripts.idx -o out_se --single -l 200 -s 20 -b 100 -t 16 --plaintext reads.fq.gz

# Stranded and sequence-bias modes
kallisto quant -i transcripts.idx -o out_fr --fr-stranded --bias -t 16 --plaintext reads_1.fq.gz reads_2.fq.gz

# Pseudoalignment equivalence classes only
kallisto pseudo -i transcripts.idx -o out_pseudo -t 16 reads_1.fq.gz reads_2.fq.gz

# Inspect index and export GFA
kallisto inspect --gfa=tdbg.gfa transcripts.idx
```

## Requirements & Build

- Rust 1.80+ and a C11 compiler (`gcc` or `clang`)
- No external runtime libraries (`ldd` links only `libc`, `libm`, and `libgcc_s`)

```bash
cargo build --release
cargo test --release
```

Set `KALLISTO_FAST_SIMD=scalar|avx2|avx512` to override runtime CPUID dispatch for testing.
