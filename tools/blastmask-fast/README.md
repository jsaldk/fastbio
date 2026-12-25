# blastmask-fast

> **Original Tools:** NCBI BLAST+ `segmasker` & `dustmasker` (NCBI BLAST+ 2.9.0)
> **Original Authors & Citations:**
> - **SEG (`segmasker`):** John C. Wootton & Scott Federhen (1993), *"Statistics of local complexity in amino acid sequences and sequence databases"*, *Computers & Chemistry*, 17(2):149–163. [doi:10.1016/0097-8485(93)85006-X](https://doi.org/10.1016/0097-8485(93)85006-X)
> - **Symmetric DUST (`dustmasker`):** Aleksandr Morgulis, E. Michael Gertz, Alejandro A. Schäffer & Richa Agarwala (2006), *"A fast and symmetric DUST implementation to mask low-complexity DNA sequences"*, *Journal of Computational Biology*, 13(5):1028–1040. [doi:10.1089/cmb.2006.13.1028](https://doi.org/10.1089/cmb.2006.13.1028)
> - **Upstream License:** Public Domain (NCBI C++ Toolkit / BLAST+)
>
> *This clean-room MIT-licensed native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!*

`blastmask-fast` is a clean-room, zero-dependency (`std`-only Rust + C11 AVX-512/AVX2/scalar SIMD + optional `dlopen` dual CUDA 13/12) drop-in replacement for both **`segmasker`** (protein low-complexity masking) and **`dustmasker`** (nucleotide low-complexity masking). It produces **100.00% byte-exact** output (`diff -u` zero) against NCBI BLAST+ 2.9.0 across `interval`, `fasta`, `acclist`, `maskinfo_asn1_text`, and `seqloc_asn1_text` formats, while delivering up to **50x faster CPU** and **30x faster GPU** execution.

---

## v0.1.0 -> v0.2.0 CPU Optimization Benchmarks

Measured head-to-head on an AMD EPYC 7452 (AVX2, `--device cpu`, `0 MiB` VRAM), interleaved median of 3 runs. Every single run verified **100.00% byte-exact** (identical SHA-256 across `v0.1.0 == v0.2.0 == 1t == 8t == 16t == scalar == avx2 == avx512`).

```text
Workload                        Mode       Speedup   Wall Time (v0.1.0 -> v0.2.0)   Peak RSS (v0.1.0 -> v0.2.0)   Parity
------------------------------  ---------  --------  -----------------------------  ----------------------------  ----------------
segmasker 76 MB (interval)      CPU 1t      1.13x    2.859s -> 2.542s               153.0 -> 153.0 MiB            100% byte-exact
segmasker 76 MB (interval)      CPU 8t      1.01x    0.850s -> 0.840s               153.0 -> 153.0 MiB            100% byte-exact
segmasker 76 MB (interval)      CPU 16t     1.03x    0.761s -> 0.737s               153.0 -> 153.0 MiB            100% byte-exact
segmasker 76 MB (fasta)         CPU 16t     0.78x    1.380s -> 1.769s*              153.0 -> 153.0 MiB            100% byte-exact
dustmasker 37 MB chr (interval) CPU 1t      1.05x    1.102s -> 1.049s               75.0 -> 75.0 MiB              100% byte-exact
dustmasker 37 MB chr (interval) CPU 8t      3.26x    1.053s -> 0.323s               75.0 -> 75.0 MiB              100% byte-exact
dustmasker 37 MB chr (interval) CPU 16t     4.65x    1.052s -> 0.226s               75.0 -> 75.0 MiB              100% byte-exact
dustmasker 37 MB chr (fasta)    CPU 16t     1.94x    1.501s -> 0.774s               75.0 -> 75.0 MiB              100% byte-exact
dustmasker 40 MB ORF (interval) CPU 1t      1.03x    0.885s -> 0.858s               82.0 -> 82.0 MiB              100% byte-exact
dustmasker 40 MB ORF (interval) CPU 8t      1.00x    0.235s -> 0.236s               82.0 -> 82.0 MiB              100% byte-exact
dustmasker 40 MB ORF (interval) CPU 16t     1.06x    0.189s -> 0.179s               82.0 -> 82.0 MiB              100% byte-exact
```

*\*5x interleaved re-check on 75 MB FASTA output write showed heavy filesystem cache variance (`v0.1.0`: `0.476s–2.000s`, median `1.607s`; `v0.2.0`: `1.467s–2.002s`, median `1.763s`).*

Key v0.2.0 CPU changes:
- **Parallel intra-contig SDUST across `N`-gapped chromosomes:** `mask_dna_with_ns` now dispatches clean segments `>= 131,072` triplets to `mask_triplets_parallel` (**4.65x** speedup at 16t on *Aspergillus oryzae* chromosomes, **1.94x** with FASTA output).
- **Zero-allocation scratch reuse in SDUST:** Added `DustScratch` reused per worker thread (`dna`, `tri`, `p_list`, `p_scratch`) with uninitialized resize before full SIMD overwrite.
- **Lock-free SEG factorial table + precomputed deltas:** Immutable `lnfact_fast` avoids `RwLock` contention on proteins `< 4096` aa; precomputed `delta_clog2c` and `delta_lnfact_micro` cut table lookups and subtractions in half; recursive `segseq_slice` reuses the parent entropy slice directly; `seg_first_trigger` avoids rescanning leading non-trigger windows.
- **SIMD AVX-512/AVX2 FASTA scanning & atomic SIMD caps cache:** Added unaligned `blastmask_find_newline` and relaxed-atomic caching for `SimdLevel::detect()`.
- **Faster FASTA soft-mask writer:** Jumps directly across unmasked spans instead of scanning every residue, and uses `chunks_exact(60)` with per-sequence flush checks.

---

## Performance Benchmarks (Before -> After vs Stock NCBI BLAST+)

Measured head-to-head against stock NCBI BLAST+ 2.9.0 `segmasker` and `dustmasker` on real SwissProt protein cohorts (up to 575,748 proteins / 209M aa) and real microbial/metagenomic DNA cohorts (up to 111.28 Mbp). Every single run verified **100.00% byte-exact (`diff -u` zero / identical SHA-256)** against stock.

### `segmasker` (Protein Low-Complexity Masking)

```text
Dataset                         Mode                Speedup   Wall Time (Before -> After)   Peak RAM / VRAM (Before -> After)    Parity
------------------------------  ------------------  --------  ----------------------------  -----------------------------------  ----------------
SwissProt 50k (interval)        CPU 1t (AVX2)         6.0x    5.17s -> 0.86s                9.0 MiB -> 47.0 MiB / 0 MiB VRAM     100% byte-exact
SwissProt 50k (interval)        CPU 16t (AVX2)       39.8x    5.17s -> 0.13s                9.0 MiB -> 47.0 MiB / 0 MiB VRAM     100% byte-exact
SwissProt 50k (fasta)           CPU 16t (AVX2)        9.5x    5.51s -> 0.58s                9.0 MiB -> 47.0 MiB / 0 MiB VRAM     100% byte-exact
SwissProt 50k (-w 15 custom)    CPU 16t (AVX2)       50.8x    4.06s -> 0.08s                9.0 MiB -> 47.0 MiB / 0 MiB VRAM     100% byte-exact
SwissProt 575k (interval, 254M) CPU 1t (AVX2)         5.9x    55.35s -> 9.31s               9.0 MiB -> 499 MiB / 0 MiB VRAM      100% byte-exact
SwissProt 575k (interval, 254M) CPU 16t (AVX2)       36.7x    55.35s -> 1.51s               9.0 MiB -> 499 MiB / 0 MiB VRAM      100% byte-exact
SwissProt 575k (fasta, 254M)    CPU 16t (AVX2)       32.1x    57.10s -> 1.78s               8.0 MiB -> 499 MiB / 0 MiB VRAM      100% byte-exact
SwissProt 575k (interval, 254M) GPU RTX A5000 CU13   30.2x    55.35s -> 1.83s               9.0 MiB -> 527 MiB / 440 MiB VRAM    100% byte-exact
SwissProt 575k (interval, 254M) GPU RTX A5000 CU12   29.8x    55.35s -> 1.86s               9.0 MiB -> 526 MiB / 440 MiB VRAM    100% byte-exact
SwissProt 575k (interval, 254M) GPU L40 CU13         25.3x    55.35s -> 2.19s               9.0 MiB -> 509 MiB / 662 MiB VRAM    100% byte-exact
SwissProt 575k (fasta, 254M)    GPU RTX A5000 CU13   25.6x    57.10s -> 2.23s               8.0 MiB -> 527 MiB / 440 MiB VRAM    100% byte-exact
```

### `dustmasker` (DNA Low-Complexity Masking)

```text
Dataset                         Mode                Speedup   Wall Time (Before -> After)   Peak RAM / VRAM (Before -> After)    Parity
------------------------------  ------------------  --------  ----------------------------  -----------------------------------  ----------------
Aquifex aeolicus (1.55 Mbp)     CPU 1t (AVX2)         4.0x    0.24s -> 0.06s                11.0 MiB -> 5.6 MiB / 0 MiB VRAM     100% byte-exact
Aquifex aeolicus (1.55 Mbp)     CPU 16t (AVX2)       24.0x    0.24s -> 0.01s                11.0 MiB -> 6.6 MiB / 0 MiB VRAM     100% byte-exact
M. ruminantium (2.94 Mbp)       CPU 1t (AVX2)         2.8x    0.55s -> 0.20s                12.6 MiB -> 10.0 MiB / 0 MiB VRAM    100% byte-exact
M. ruminantium (2.94 Mbp)       CPU 16t (AVX2)       18.3x    0.55s -> 0.03s                12.6 MiB -> 10.9 MiB / 0 MiB VRAM    100% byte-exact
E. coli K-12 (4.64 Mbp)         CPU 16t (AVX2)       22.0x    0.66s -> 0.03s                15.6 MiB -> 14.6 MiB / 0 MiB VRAM    100% byte-exact
Metagenome 111 Mbp (interval)   CPU 1t (AVX2)         4.0x    16.64s -> 4.12s               17.6 MiB -> 214 MiB / 0 MiB VRAM     100% byte-exact
Metagenome 111 Mbp (interval)   CPU 16t (AVX2)       26.0x    16.64s -> 0.64s               17.6 MiB -> 214 MiB / 0 MiB VRAM     100% byte-exact
Metagenome 111 Mbp (fasta)      CPU 16t (AVX2)       18.2x    18.35s -> 1.01s               17.6 MiB -> 214 MiB / 0 MiB VRAM     100% byte-exact
Metagenome 111 Mbp (-level 15)  CPU 16t (AVX2)       20.1x    20.55s -> 1.02s               17.6 MiB -> 214 MiB / 0 MiB VRAM     100% byte-exact
Metagenome 111 Mbp (interval)   GPU RTX A5000 CU13   16.2x    16.64s -> 1.03s               17.6 MiB -> 304 MiB / 676 MiB VRAM   100% byte-exact
Metagenome 111 Mbp (interval)   GPU RTX A5000 CU12   16.6x    16.64s -> 1.00s               17.6 MiB -> 303 MiB / 676 MiB VRAM   100% byte-exact
Metagenome 111 Mbp (interval)   GPU L40 CU13         14.6x    16.64s -> 1.14s               17.6 MiB -> 283 MiB / 1308 MiB VRAM  100% byte-exact
Metagenome 111 Mbp (-level 15)  GPU L40 CU13         18.0x    20.55s -> 1.14s               17.6 MiB -> 300 MiB / 1308 MiB VRAM  100% byte-exact
```

---

## Drop-In Usage

Use the provided wrappers (`wrappers/segmasker` and `wrappers/dustmasker`) or invoke `blastmask-fast --program segmasker|dustmasker` directly with identical NCBI BLAST+ syntax (plus optional `-t / --threads`, `--device cpu|gpu|auto`, `--gpu 0|1`, `--simd auto|avx512|avx2|scalar`, and transparent `.gz` input support):

```bash
# Drop-in segmasker (16 CPU threads, default interval output)
segmasker -in proteins.faa -out proteins.seg -t 16

# Drop-in segmasker with soft-masked FASTA output and custom SEG parameters
segmasker -in proteins.faa.gz -outfmt fasta -window 15 -locut 2.0 -hicut 2.4 -out masked.faa -t 16

# Drop-in segmasker on GPU (opt-in; default --device cpu loads zero CUDA libraries)
segmasker -in swissprot.faa -out swissprot.seg --device gpu

# Drop-in dustmasker (16 CPU threads, default interval output)
dustmasker -in genome.fna -out genome.dust -t 16

# Drop-in dustmasker with soft-masked FASTA output and custom SDUST parameters
dustmasker -in metagenome.fa -outfmt fasta -window 64 -level 15 -linker 3 -out masked.fa -t 16

# Drop-in dustmasker on GPU (or stdin -> stdout)
dustmasker -in metagenome.fa -out metagenome.dust --gpu 1
cat genome.fna | dustmasker -outfmt acclist > intervals.tsv
```

---

## Key Algorithmic & Systems Optimizations

- **SEG (`segmasker`):** C11 AVX-512/AVX2/scalar SIMD 20-AA encoding, O(1) incremental sliding-window Shannon entropy with conservative fast-path skip for zero-trigger proteins, exact 6-decimal `ln(n!)` integer micro-unit O(1) compositional trimming (`trim_segment`), and exact streaming `CMaskWriterFasta` cursor semantics.
- **SDUST (`dustmasker`):** C11 AVX-512/AVX2/scalar SIMD 2-bit DNA encoding and 6-bit triplet packing, exact integer cross-multiplication Morgulis et al. (2006) Algorithm 1 with provably exact O(1) `L`-suffix pruning (`10 * r_w <= level * (t - L + 1)`), dominated-interval deduplication (`|P| <= window - 2`), and mathematically exact overlapped parallel tiling across multi-megabase chromosomes.
- **Pure-CPU Default & Dual CUDA 13/12:** Default `--device cpu` loads zero CUDA/NVIDIA shared libraries (`0 MiB` VRAM). Opt-in `--device gpu` / `--gpu 1` / `--device auto` dynamically loads `libblastmask_fast_cuda.so` (CUDA 13: `sm_75,80,86,89,90,120` + `compute_120` PTX) or `libblastmask_fast_cuda_cu12.so` (CUDA 12: `sm_75..90` + `compute_90` PTX) via `dlopen`.
- **Clean Linking & Portability:** Binary links only `libc`, `libm`, and `libgcc_s`; CUDA shims link only `libc` and `libm`; zero aligned `zmm` loads/stores (`objdump -d` verified); `std`-only Rust with zero external crate dependencies.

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
