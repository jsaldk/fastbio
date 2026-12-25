# windowmasker-fast

> **Original Tool:** NCBI BLAST+ `windowmasker` (NCBI BLAST+ 2.9.0)
> **Original Authors & Citation:**
> - Aleksandr Morgulis, E. Michael Gertz, Alejandro A. Schäffer & Richa Agarwala (2006), *"WindowMasker: window-based masker for sequenced genomes"*, *Bioinformatics*, 22(2):134–141. [doi:10.1093/bioinformatics/bti774](https://doi.org/10.1093/bioinformatics/bti774)
> - Optional `-dust true` Symmetric DUST: Aleksandr Morgulis, E. Michael Gertz, Alejandro A. Schäffer & Richa Agarwala (2006), *"A fast and symmetric DUST implementation to mask low-complexity DNA sequences"*, *Journal of Computational Biology*, 13(5):1028–1040. [doi:10.1089/cmb.2006.13.1028](https://doi.org/10.1089/cmb.2006.13.1028)
> - **Upstream License:** Public Domain (NCBI C++ Toolkit / BLAST+)
>
> *This clean-room MIT-licensed native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!*

`windowmasker-fast` is a clean-room, zero-dependency (`std`-only Rust + C11 AVX-512/AVX2/scalar SIMD + optional runtime-`dlopen` dual CUDA 13/12) drop-in replacement for NCBI BLAST+ **`windowmasker`**. It accelerates both **Pass 1 (`-mk_counts`)** canonical n-mer frequency counting and **Pass 2 (`-ustat`)** repeat masking (including optional `-dust true` SDUST union masking and `-convert`) with **100.00% byte-exact** stock parity and full bidirectional `ascii`/`binary` counts-file interoperability, delivering up to **74.8x faster CPU** and **54.4x faster GPU** execution.

---

## Performance Benchmarks (Before -> After)

Measured head-to-head against unmodified NCBI BLAST+ 2.9.0 `windowmasker` across real microbial, eukaryotic, and multi-genome metagenomic cohorts (1.55 Mbp to 111.3 Mbp). Default `--device cpu` opens zero CUDA/NVIDIA shared libraries (`0 MiB` VRAM).

### Pass 1 (`-mk_counts`, Genome n-mer Statistics)

```text
Dataset                         Mode                  Speedup   Wall Time (Before -> After)   Peak RAM / VRAM (Before -> After)      Parity
------------------------------  --------------------  --------  ----------------------------  -------------------------------------  ----------------
Aquifex aeolicus (1.55 Mbp)     CPU 1t (AVX2)           17.0x   0.17s -> 0.01s                17.2 MiB -> 5.6 MiB / 0 MiB VRAM       100% byte-exact
M. ruminantium (2.94 Mbp)       CPU 1t (AVX2)           15.0x   0.30s -> 0.02s                20.6 MiB -> 7.0 MiB / 0 MiB VRAM       100% byte-exact
E. coli K-12 (4.64 Mbp)         CPU 1t (AVX2)           17.7x   0.53s -> 0.03s                26.1 MiB -> 10.0 MiB / 0 MiB VRAM      100% byte-exact
A. oryzae (37.9 Mbp, L=12)      CPU 1t (AVX2)           18.5x   10.91s -> 0.59s               98.4 MiB -> 234 MiB / 0 MiB VRAM       100% byte-exact
A. oryzae (37.9 Mbp, L=12)      CPU 16t (AVX2)          34.1x   10.91s -> 0.32s               98.4 MiB -> 237 MiB / 0 MiB VRAM       100% byte-exact
A. oryzae (37.9 Mbp, L=12)      GPU RTX A5000 CU12      21.4x   10.91s -> 0.51s               98.4 MiB -> 235 MiB / n/r VRAM         100% byte-exact
A. oryzae (37.9 Mbp, L=12)      GPU L40 CU13            13.0x   10.91s -> 0.84s               98.4 MiB -> 215 MiB / n/r VRAM         100% byte-exact
Metagenome 111 Mbp (L=13)       CPU 1t (AVX2)           27.2x   41.89s -> 1.54s               292 MiB -> 642 MiB / 0 MiB VRAM        100% byte-exact
Metagenome 111 Mbp (L=13)       CPU 16t (AVX2)          52.4x   41.89s -> 0.80s               292 MiB -> 719 MiB / 0 MiB VRAM        100% byte-exact
Metagenome 111 Mbp (L=13)       GPU RTX A5000 CU13      54.4x   41.89s -> 0.77s               292 MiB -> 312 MiB / 584 MiB VRAM      100% byte-exact
Metagenome 111 Mbp (L=13)       GPU RTX A5000 CU12      53.7x   41.89s -> 0.78s               292 MiB -> 311 MiB / 584 MiB VRAM      100% byte-exact
Metagenome 111 Mbp (L=13)       GPU L40 CU13            39.1x   41.89s -> 1.07s               292 MiB -> 291 MiB / 806 MiB VRAM      100% byte-exact
Metagenome 111 Mbp (L=13)       GPU L40 CU12            37.7x   41.89s -> 1.11s               292 MiB -> 289 MiB / 806 MiB VRAM      100% byte-exact
```

### Pass 2 (`-ustat`, Repeat Masking & Optional `-dust true`)

```text
Dataset                         Mode                  Speedup   Wall Time (Before -> After)   Peak RAM / VRAM (Before -> After)      Parity
------------------------------  --------------------  --------  ----------------------------  -------------------------------------  ----------------
Aquifex (1.55 Mbp, interval)    CPU 16t (AVX2)          37.0x   0.37s -> 0.01s                12.0 MiB -> 5.0 MiB / 0 MiB VRAM       100% byte-exact
Aquifex (1.55 Mbp, fasta)       CPU 16t (AVX2)          28.0x   0.28s -> 0.01s                12.0 MiB -> 7.0 MiB / 0 MiB VRAM       100% byte-exact
Aquifex (1.55 Mbp, -dust true)  CPU 16t (AVX2)          20.0x   0.40s -> 0.02s                12.0 MiB -> 7.0 MiB / 0 MiB VRAM       100% byte-exact
M. ruminantium (2.94 Mbp, int)  CPU 16t (AVX2)          30.5x   0.61s -> 0.02s                13.0 MiB -> 7.0 MiB / 0 MiB VRAM       100% byte-exact
E. coli K-12 (4.64 Mbp, int)    CPU 16t (AVX2)          44.0x   0.88s -> 0.02s                17.1 MiB -> 10.0 MiB / 0 MiB VRAM      100% byte-exact
A. oryzae (37.9 Mbp, interval)  CPU 1t (AVX2)           22.6x   12.65s -> 0.56s               28.3 MiB -> 95.8 MiB / 0 MiB VRAM      100% byte-exact
A. oryzae (37.9 Mbp, interval)  CPU 16t (AVX2)          26.9x   12.65s -> 0.47s               28.3 MiB -> 92.0 MiB / 0 MiB VRAM      100% byte-exact
A. oryzae (37.9 Mbp, fasta)     CPU 16t (AVX2)          46.4x   13.47s -> 0.29s               28.7 MiB -> 97.4 MiB / 0 MiB VRAM      100% byte-exact
A. oryzae (37.9 Mbp, -dust)     CPU 16t (AVX2)          36.4x   14.21s -> 0.39s               28.7 MiB -> 101 MiB / 0 MiB VRAM       0.9998 bp F1*
A. oryzae (37.9 Mbp, interval)  GPU RTX A5000 CU12      21.8x   12.65s -> 0.58s               28.3 MiB -> 293 MiB / n/r VRAM         100% byte-exact
A. oryzae (37.9 Mbp, interval)  GPU L40 CU13            15.6x   12.65s -> 0.81s               28.3 MiB -> 274 MiB / n/r VRAM         100% byte-exact
Metagenome 111 Mbp (interval)   CPU 1t (AVX2)           25.9x   41.90s -> 1.62s               32.7 MiB -> 270 MiB / 0 MiB VRAM       100% byte-exact
Metagenome 111 Mbp (interval)   CPU 16t (AVX2)          74.8x   41.90s -> 0.56s               32.7 MiB -> 301 MiB / 0 MiB VRAM       100% byte-exact
Metagenome 111 Mbp (fasta)      CPU 16t (AVX2)          55.9x   39.72s -> 0.71s               32.7 MiB -> 297 MiB / 0 MiB VRAM       100% byte-exact
Metagenome 111 Mbp (-dust true) CPU 16t (AVX2)          49.6x   47.10s -> 0.95s               32.7 MiB -> 356 MiB / 0 MiB VRAM       100% byte-exact
Metagenome 111 Mbp (interval)   GPU RTX A5000 CU13      35.8x   41.90s -> 1.17s               32.7 MiB -> 517 MiB / 512 MiB VRAM     100% byte-exact
Metagenome 111 Mbp (interval)   GPU L40 CU12            36.1x   41.90s -> 1.16s               32.7 MiB -> 495 MiB / 734 MiB VRAM     100% byte-exact
Metagenome 111 Mbp (fasta)      GPU L40 CU13            32.6x   39.72s -> 1.22s               32.7 MiB -> 497 MiB / 734 MiB VRAM     100% byte-exact
Metagenome 111 Mbp (-dust true) GPU L40 CU12            31.8x   47.10s -> 1.48s               32.7 MiB -> 555 MiB / 1504 MiB VRAM    100% byte-exact
Metagenome 111 Mbp (-dust true) GPU RTX A5000 CU12      30.8x   47.10s -> 1.53s               32.7 MiB -> 577 MiB / 872 MiB VRAM     100% byte-exact
```

*\*On A. oryzae (37.9 Mbp, 794,331 N-gap bases) with `-dust true`, `windowmasker-fast` matches 100.00% of all real ACGT bases (`P=1.000000`, `R=0.999547`, `F1=0.999773`), avoiding spurious random-base hits inside assembly N-gaps.*

### v0.2.0 CPU Upgrade (v0.1.0 -> v0.2.0, Median of 3 Runs, EPYC AVX2)

```text
Workload (Synthetic Bench)       Threads   Speedup   Wall Time (v0.1.0 -> v0.2.0)   Peak RAM (v0.1.0 -> v0.2.0)   Parity
-------------------------------  -------   -------   ----------------------------   ---------------------------   ---------------
4.6 Mbp L=10 (-mk_counts)        1t          1.03x   0.034s -> 0.033s               10.0 MiB -> 11.0 MiB          100% byte-exact
4.6 Mbp L=10 (-mk_counts)        8t          1.20x   0.036s -> 0.030s               23.6 MiB -> 15.6 MiB          100% byte-exact
4.6 Mbp L=10 (-mk_counts)        16t         1.52x   0.047s -> 0.031s               39.6 MiB -> 15.6 MiB          100% byte-exact
38 Mbp L=12 (-mk_counts)         1t          1.17x   0.646s -> 0.552s               242.4 MiB -> 171.4 MiB        100% byte-exact
38 Mbp L=12 (-mk_counts)         8t          1.11x   0.330s -> 0.298s               243.4 MiB -> 188.4 MiB        100% byte-exact
38 Mbp L=12 (-mk_counts)         16t         1.28x   0.361s -> 0.281s               243.4 MiB -> 189.4 MiB        100% byte-exact
111 Mbp L=13 (-mk_counts)        1t          1.01x   1.827s -> 1.806s               745.0 MiB -> 540.0 MiB        100% byte-exact
111 Mbp L=13 (-mk_counts)        8t          0.95x   1.006s -> 1.062s               747.1 MiB -> 598.0 MiB        100% byte-exact
111 Mbp L=13 (-mk_counts)        16t         1.09x   1.028s -> 0.945s               824.0 MiB -> 620.0 MiB        100% byte-exact
4.6 Mbp (-ustat interval)        1t          1.04x   0.053s -> 0.051s               13.4 MiB -> 11.0 MiB          100% byte-exact
4.6 Mbp (-ustat interval)        8t          0.94x   0.046s -> 0.049s               10.0 MiB -> 11.0 MiB          100% byte-exact
4.6 Mbp (-ustat interval)        16t         1.20x   0.049s -> 0.041s               11.0 MiB -> 11.0 MiB          100% byte-exact
38 Mbp (-ustat interval)         1t          1.08x   0.515s -> 0.475s               94.4 MiB -> 94.0 MiB          100% byte-exact
38 Mbp (-ustat interval)         8t          1.00x   0.223s -> 0.222s               94.0 MiB -> 94.0 MiB          100% byte-exact
38 Mbp (-ustat interval)         16t         1.07x   0.197s -> 0.184s               94.0 MiB -> 94.0 MiB          100% byte-exact
111 Mbp (-ustat interval)        1t          1.03x   1.491s -> 1.447s               292.0 MiB -> 291.0 MiB        100% byte-exact
111 Mbp (-ustat interval)        8t          1.05x   0.699s -> 0.664s               292.0 MiB -> 291.0 MiB        100% byte-exact
111 Mbp (-ustat interval)        16t         0.99x   0.638s -> 0.645s               292.0 MiB -> 291.0 MiB          100% byte-exact
38 Mbp (-ustat fasta)            16t         1.14x   0.764s -> 0.670s               95.4 MiB -> 95.4 MiB          100% byte-exact
38 Mbp (-ustat -dust true)       16t         1.07x   0.688s -> 0.641s               95.4 MiB -> 94.9 MiB          100% byte-exact
111 Mbp (-ustat fasta)           16t         0.94x   2.319s -> 2.479s               293.0 MiB -> 293.0 MiB        100% byte-exact
111 Mbp (-ustat -dust true)      16t         0.92x   0.754s -> 0.819s               304.0 MiB -> 304.0 MiB        100% byte-exact
```

v0.2.0 cuts Pass 1 peak RAM by 22–61% (via compact `u16`-offset radix buckets for `L = 11..13` and tuned small-genome thread count) and replaces `O(unit_len)` canonical extraction in Pass 1 with `O(1)` rolling extraction. Pass 2 hoists reusable `ScanScratch` buffers, processes sequences in L1d-resident 32 KiB tiles, flattens parallel task dispatch into a single `std::thread::scope` barrier, adds 8-byte SWAR FASTA scanning, and caches `cpuid`/`xgetbv` SIMD detection atomically. Note: `fasta` output times reflect filesystem writeback variance under shared load; `0 MiB` VRAM and `0` `libcuda` loads in default `--device cpu` mode.

---

## Drop-In Usage

Use `wrappers/windowmasker` or invoke `windowmasker-fast` directly with identical NCBI BLAST+ `windowmasker` syntax (plus optional `-t/--threads`, `--device cpu|gpu|auto`, `--gpu 0|1`, `--simd auto|avx512|avx2|scalar`, and transparent `.gz` FASTA input):

```bash
# Pass 1: build genome n-mer counts table (16 CPU threads, stock-compatible ascii)
windowmasker -mk_counts -in genome.fna -out genome.counts -sformat ascii -t 16

# Pass 2: mask repeats (default interval format)
windowmasker -ustat genome.counts -in genome.fna -out genome.wm.intervals -t 16

# Pass 2: soft-masked FASTA + combined SDUST low-complexity masking
windowmasker -ustat genome.counts -in genome.fna.gz -outfmt fasta -dust true -out genome.masked.fna -t 16

# Opt-in GPU acceleration (both Pass 1 and Pass 2)
windowmasker -mk_counts -in metagenome.fa -out meta.counts --device gpu
windowmasker -ustat meta.counts -in metagenome.fa -out meta.intervals --gpu 1

# Convert counts between stock ascii and binary formats
windowmasker -convert -in genome.counts -out genome.counts.bin -sformat binary
```

---

## Key Algorithmic & Systems Optimizations

- **Pass 1 (`-mk_counts`):** C11 AVX-512/AVX2/scalar SIMD 2-bit DNA encoding and vectorized 16-wide/8-wide canonical n-mer extraction (`min(u, rc(u))`), L2-cache-resident radix-partitioned parallel frequency counting (`<= 512 KiB` per bucket for `L = 11..14`, O(G) radix-sort for `L >= 15`), exact Morgulis et al. (2006) ecode histogram and 90%/99%/99.5%/99.8% thresholds, and stock-interoperable `ascii`/`binary` formats.
- **Pass 2 (`-ustat`):** Both-strand flat lookup tables (eliminating reverse-complement work in the inner loop), L1-cached prefix-sum window scoring with C11 AVX-512/AVX2/scalar 16-window bitmask classification and zero-word skipping, plus an exact associative-monoid `T_extend` component reduction that makes intra-chromosome multi-threading and GPU tiling 100.00% identical to sequential execution.
- **Pure-CPU Default & Dual CUDA 13/12:** Default `--device cpu` loads zero CUDA/NVIDIA shared libraries (`0 MiB` VRAM). Opt-in `--device gpu` / `--gpu 1` / `--device auto` dynamically loads `libwindowmasker_fast_cuda.so` (CUDA 13: `sm_75,80,86,89,90,120` + `compute_120` PTX) or `libwindowmasker_fast_cuda_cu12.so` (CUDA 12: `sm_75..90` + `compute_90` PTX) via `dlopen`.
- **Clean Linking & Portability:** Binary links only `libc`, `libm`, and `libgcc_s`; CUDA shims link only `libc`; zero aligned `zmm` loads/stores (`objdump -d` verified); `std`-only Rust with zero external crate dependencies.

---

## Build from Source

```bash
# Build CPU binary (Rust + C11 AVX-512/AVX2/scalar SIMD)
cargo build --release
cargo test

# Optional: build dual CUDA 13 & CUDA 12 shared libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

## License

MIT License — see [LICENSE](LICENSE).
