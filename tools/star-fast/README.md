# star-fast

> **Original Tool:** [STAR 2.7.1a](https://github.com/alexdobin/STAR) (Spliced Transcripts Alignment to a Reference)  
> **Original Authors:** Alexander Dobin, Carrie A. Davis, Felix Schlesinger, Jorg Drenkow, Chris Zaleski, Sonali Jha, Philippe Batut, Mark Chaisson, and Thomas R. Gingeras  
> **Original Paper:** Dobin A. et al., *"STAR: ultrafast universal RNA-seq aligner"*, *Bioinformatics* 29(1):15–21 (2013), [doi:10.1093/bioinformatics/bts635](https://doi.org/10.1093/bioinformatics/bts635)  
> **Upstream License:** MIT License  
>
> *This clean-room native implementation is provided purely for convenience, lower memory footprint, and runtime speed — all scientific credit belongs to the original authors. Please cite Dobin et al. (2013)!*

## Overview

`star-fast` v0.3.0 is a clean-room, zero-dependency pure-Rust (`std`-only) + C11 AVX-512/AVX2/scalar SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **STAR 2.7.1a**.

- **Pure CPU by default (`--device cpu`, `0 MiB` VRAM):** Never calls `dlopen` on any CUDA or NVIDIA library unless GPU execution is explicitly requested via `--device gpu`, `--gpu 1`, or `--device auto`.
- **Zero external runtime dependencies:** The `star-fast` binary links only `libc.so.6`, `libm.so.6`, and `libgcc_s.so.1` (includes built-in pure-Rust RFC 1952/1951 GZIP decompression and native BGZF BAM writer). Optional CUDA shared libraries (`libstar_fast_cuda.so` and `libstar_fast_cuda_cu12.so`) link only `libc.so.6`.
- **100% byte-exact determinism:** Identical `Aligned.out.sam` (body), `SJ.out.tab`, and `ReadsPerGene.out.tab` SHA-256 across 1t, 16t, scalar, AVX2, cgroup oversubscription (`taskset -c 0 -t 8`), CUDA 13, and CUDA 12 across multiple GPU architectures.
- **Full STAR 2.7.1a workflow compatibility:** `--runMode genomeGenerate`, `--runMode alignReads` (SE & PE, FASTQ/FASTA, plain & `.gz` & `--readFilesCommand`), GTF/GFF3 & `--sjdbFileChrStartEnd` splice-junction indexing, `--twopassMode Basic`, `--quantMode GeneCounts`, `--outSAMtype SAM|BAM Unsorted|SortedByCoordinate`, `--outSAMattributes NH HI AS nM NM MD jM jI XS`, `--outSAMstrandField intronMotif`, and standard STAR outputs (`Aligned*.sam/.bam`, `SJ.out.tab`, `ReadsPerGene.out.tab`, `Log.final.out`, `Log.out`, `Log.progress.out`).

## Benchmarks & Parity

Measured head-to-head against unmodified **STAR 2.7.1a** on a real 37.9 Mbp fungal reference genome (*Aspergillus oryzae* RIB40, 12 contigs, 11,597 multi-exon genes, 24,037 real biological introns) with 200,000 single-end (100 bp) and 100,000 paired-end (2x100 bp = 200,000 reads) RNA-seq reads containing spliced junctions, SNPs, indels, multi-mappers, and unmapped reads.

### CPU Mode v0.3.0 vs v0.2.0 vs Stock STAR 2.7.1a (Default, `0 MiB` VRAM)

Measured on a 36.0 Mbp 12-chromosome synthetic RNA-seq genome (6,000 multi-exon genes, 18,014 exons, canonical GT/AG and GC/AG introns, 200k SE 100 bp and 100k PE 2x100 bp reads with SNPs, indels, repeats, and unmapped reads, with `--quantMode GeneCounts`):

```text
Workload                        Threads   Stock STAR   v0.2.0   v0.3.0   v0.3.0 vs Stock   v0.3.0 vs v0.2.0   v0.3.0 Peak RAM
--------------------------------------------------------------------------------------------------------------------------------
genomeGenerate (36 Mbp+GTF)     16t       -            0.91s    0.90s    -                 1.01x              389 MiB
alignReads SE 200k (100 bp)     1t        ~43s         6.71s    3.13s    ~13.7x            2.14x              218 MiB
alignReads SE 200k (100 bp)     8t        ~31s         1.81s    0.81s    ~38.3x            2.23x              218 MiB
alignReads SE 200k (100 bp)     16t       ~31s         1.86s    0.61s    ~50.8x            3.05x              212 MiB
alignReads PE 100k pairs        1t        ~118s        3.72s    3.73s    ~31.6x            1.00x              242 MiB
alignReads PE 100k pairs        8t        ~117s        1.70s    0.85s    ~137.6x           2.00x              246 MiB
alignReads PE 100k pairs        16t       ~119s        1.49s    0.58s    ~205.2x           2.57x              243 MiB
alignReads SE 200k (.fq.gz)     16t       -            1.82s    0.77s    -                 2.36x              253 MiB
alignReads SE 200k (BAM)        16t       -            1.69s    0.86s    -                 1.97x              225 MiB
```

**What changed in v0.3.0:**
- Zero-copy direct SAM formatting with stack-buffered integer formatting (bypasses `AlignRecord` construction, cloning, and `std::fmt`).
- Reusable per-batch `ReadRecord` and chunk output buffers, plus reusable per-worker `AlignScratch` buffers across reads.
- Slicing-by-8 `const` CRC-32 table (accelerates both GZIP decompression and BGZF BAM output), 9-bit primary Huffman lookup table, cached fixed DEFLATE tables, and `extend_from_within` LZ77 copies.
- Inline short-slice scoring and prefix comparison to eliminate C FFI call overhead on short anchors and suffix-array binary search steps.
- Stack-buffered gene-overlap and splice-junction deduplication in `GeneCounts` / `SJ.out.tab` aggregation.
- Single-lookup `sj_map` query in splice-bridge evaluation.
- 100% byte-exact parity vs `v0.2.0` across SE/PE/gzip SAM bodies, BAM alignment payloads, `SJ.out.tab`, `ReadsPerGene.out.tab`, and 1t==8t==16t determinism.

### CPU Mode (Real *A. oryzae* RIB40 400k Reads, v0.2.0 baseline, `0 MiB` VRAM)

```text
Workload                        Mode       Speedup   Time (Before -> After)   Peak RAM (Before -> After)   Parity vs STAR 2.7.1a
-------------------------------------------------------------------------------------------------------------------------------------------
genomeGenerate (37.9 Mbp+GTF)   CPU 16t    13.4x     16.48s -> 1.23s          961 MiB -> 400 MiB (2.4x)    100% valid SA + SJDB + genes
alignReads SE 200k (100 bp)     CPU 16t    13.9x     16.10s -> 1.16s         2439 MiB -> 394 MiB (6.2x)    99.76% pos / 99.94% SJ / r=0.99999
alignReads SE 200k (100 bp)     CPU 1t      5.4x     21.61s -> 4.03s          581 MiB -> 394 MiB (1.5x)    100% byte-exact == CPU 16t
alignReads PE 100k pairs        CPU 16t    34.2x     34.59s -> 1.01s         2911 MiB -> 394 MiB (7.4x)    99.85% pos / 99.93% SJ / r=0.99997
alignReads PE 100k pairs        CPU 1t     13.6x     33.76s -> 2.49s          611 MiB -> 394 MiB (1.6x)    100% byte-exact == CPU 16t
```

### GPU Mode (Opt-In `--device gpu`, Dual CUDA 13 / CUDA 12)

```text
Workload                        Mode                  Speedup vs Stock   Time (Before -> After)   Peak Host RAM    Parity vs CPU
-----------------------------------------------------------------------------------------------------------------------------------------
alignReads SE 200k (100 bp)     GPU H100 + 16t CU13    7.9x              16.10s -> 2.03s          457 MiB          100% byte-exact sha256
alignReads SE 200k (100 bp)     GPU L40  + 16t CU13    6.3x              16.10s -> 2.54s          431 MiB          100% byte-exact sha256
alignReads SE 200k (100 bp)     GPU L40  + 1t  CU13    7.4x (vs 1t)      21.61s -> 2.94s          415 MiB          100% byte-exact sha256
alignReads SE 200k (100 bp)     GPU A5000+ 16t CU12    6.1x              16.10s -> 2.62s          435 MiB          100% byte-exact sha256
alignReads PE 100k pairs        GPU H100 + 16t CU13   19.9x              34.59s -> 1.74s          501 MiB          100% byte-exact sha256
alignReads PE 100k pairs        GPU L40  + 16t CU13   16.1x              34.59s -> 2.15s          474 MiB          100% byte-exact sha256
alignReads PE 100k pairs        GPU A5000+ 16t CU12   16.4x              34.59s -> 2.11s          475 MiB          100% byte-exact sha256
```

*Note:* For 200k-read runs on multi-core hosts, the default pure-CPU mode (`1.01s–1.16s`) is fastest because one-time CUDA context initialization and index upload (`~0.35s`) dominate short runs; opt-in GPU mode accelerates 1-thread hosts (`4.03s -> 2.94s` SE) and large multi-million-read batches while maintaining 100% byte-exact parity with CPU.

### Detailed Accuracy Summary (Real *A. oryzae* RIB40 400k Reads)

- **SE 200k:** `99.90%` mapped overlap, `99.76%` exact `chr+pos+strand`, `99.40%` exact `chr+pos+strand+CIGAR`, `99.94%` `SJ.out.tab` recall (`99.33%` precision), `r = 0.999987` `ReadsPerGene.out.tab` unstranded Pearson correlation.
- **PE 100k pairs (200k reads):** `99.79%` mapped overlap, `99.85%` exact `chr+pos+strand`, `99.59%` exact `chr+pos+strand+CIGAR`, `99.93%` `SJ.out.tab` recall (`99.93%` precision), `r = 0.999965` `ReadsPerGene.out.tab` unstranded Pearson correlation.

## Drop-In Usage

Use `star-fast` directly or via the drop-in `wrappers/STAR` symlink with exact STAR 2.7.1a flags:

```bash
# 1. Build genome index (pure CPU, 16 threads)
STAR --runMode genomeGenerate \
  --runThreadN 16 \
  --genomeDir ./genome_idx \
  --genomeFastaFiles ref.fa \
  --sjdbGTFfile genes.gtf \
  --sjdbOverhang 99

# 2. Align paired-end RNA-seq reads (default pure CPU, 0 MiB VRAM)
STAR --runMode alignReads \
  --runThreadN 16 \
  --genomeDir ./genome_idx \
  --readFilesIn R1.fq.gz R2.fq.gz \
  --readFilesCommand zcat \
  --outFileNamePrefix ./out/ \
  --outSAMtype BAM SortedByCoordinate \
  --outSAMattributes NH HI AS nM NM MD jM jI XS \
  --outSAMstrandField intronMotif \
  --quantMode GeneCounts

# 3. Opt-in GPU acceleration (or --device auto with transparent CPU fallback)
STAR --runMode alignReads \
  --device gpu \
  --runThreadN 16 \
  --genomeDir ./genome_idx \
  --readFilesIn R1.fq.gz R2.fq.gz \
  --outFileNamePrefix ./out_gpu/
```

### Environment Overrides

- `STAR_FAST_SIMD=scalar|avx2|avx512` — override runtime CPUID SIMD dispatch (safely bounded by host CPU capabilities).
- `STAR_FAST_CUDA_LIB=/path/to/libstar_fast_cuda.so` — explicit CUDA backend library path.
- `STAR_FAST_CUDA_DIR=/path/to/lib` — directory searched for `libstar_fast_cuda.so` (CUDA 13) and `libstar_fast_cuda_cu12.so` (CUDA 12).

## Building from Source

```bash
# Build pure-Rust + C11 SIMD binary (zero external crates)
cargo build --release
cargo test --release

# Build optional dual CUDA 13 + CUDA 12 shared libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12

# Stage self-contained dist/ bundle with SHA256SUMS
./scripts/stage_dist.sh target/release/star-fast ./lib ./dist
```

## License

MIT License (see `LICENSE`).
