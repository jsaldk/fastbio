# tblastn-fast

> **Original tool:** NCBI BLAST+ `tblastn` and `blastx` 2.9.0 — https://blast.ncbi.nlm.nih.gov/
> **Original authors:** Stephen F. Altschul, Warren Gish, Webb Miller, Eugene W. Myers, David J. Lipman (BLAST, 1990); Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer, Thomas L. Madden (BLAST+, 2009); Alejandro A. Schäffer, Yi-Kuo Yu and colleagues (composition-based statistics).
> **Papers:** Altschul et al., *J Mol Biol* 215:403–410 (1990), https://doi.org/10.1016/S0022-2836(05)80360-2 · Altschul et al., *Nucleic Acids Res* 25:3389–3402 (1997), https://doi.org/10.1093/nar/25.17.3389 · Camacho et al., *BMC Bioinformatics* 10:421 (2009), https://doi.org/10.1186/1471-2105-10-421
> **Upstream license:** Public Domain (United States Government Work, NCBI/NLM).
>
> This native clean-room implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

## What it is

`tblastn-fast` is a clean-room, zero-external-crate Rust (`std`-only) + C11 SIMD (runtime CPUID dispatch for AVX-512, AVX2, and scalar) + optional dual CUDA 13 / CUDA 12 (`dlopen`) multi-call drop-in for NCBI BLAST+ 2.9.0 **`tblastn`** (protein query vs 6-frame translated nucleotide targets) and **`blastx`** (6-frame translated nucleotide query vs protein targets).

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM):** runs immediately with zero GPU initialization or `dlopen` overhead unless the user opts in via `--device gpu`, `--gpu 1`, or `--device auto`.
- **Single-pass reduced-alphabet spaced-seed engine:** indexes queries in a 10-letter BLOSUM62 reduced alphabet across four complementary weight-6 spaced seeds (`111111`, `1110111`, `11011011`, `11010111`) with a 125 KB presence bitset, fast 6-position BLOSUM62 pre-filtering, exact bidirectional ungapped X-drop extension, 2-tier exact `int32` affine-gap X-drop filtering, zero-allocation traceback, Karlin-Altschul translated effective search space statistics, and binned Newton-Raphson composition-based score adjustment (`-comp_based_stats 0|2`).
- **Native NCBI BLAST+ database & FASTA/FASTA.gz support:** memory-maps standard `makeblastdb` v4 and v5 nucleotide (`.nin/.nhr/.nsq/.nal`) and protein (`.pin/.phr/.psq/.pal`) databases directly, or reads `-subject` FASTA / `.fa.gz` files with a built-in zero-dependency RFC 1951/1952 gzip reader.
- **100% byte-exact internal determinism:** identical SHA-256 outputs across CPU 1t, CPU 16t, scalar, AVX2, cgroup-oversubscribed `taskset -c 0 -num_threads 8`, CUDA 13, and CUDA 12 on NVIDIA L40, L4, and RTX A5000.
- **Self-contained binary:** links only `libc`, `libm`, and `libgcc_s`. The optional CUDA 13 (`libtblastn_fast_cuda.so`, `sm_75..sm_120` + `compute_120` PTX) and CUDA 12 (`libtblastn_fast_cuda_cu12.so`, `sm_75..sm_90` + `compute_90` PTX) libraries link only `libc`.

## Speed & Parity

Benchmarked head-to-head against unmodified NCBI BLAST+ 2.9.0 `tblastn` and `blastx` (`-evalue 1e-5 -max_target_seqs 50 -outfmt 6 ...`) on real public fungal genomes and UniProtKB/Swiss-Prot:

- **`tblastn`:** 100 and 500 *Aspergillus niger* CBS 513.88 proteins searched against the 37.9 Mbp *Aspergillus oryzae* RIB40 genome (12 chromosomes, 75.8 M translated residues across 6 frames, NCBI BLAST v4 `.nin/.nhr/.nsq`).
- **`blastx`:** 500 *Aspergillus oryzae* RIB40 coding DNA sequences (690 kbp, 3,000 translated query frames) searched against 50,000 Swiss-Prot proteins (18.6 M aa) and full UniProtKB/Swiss-Prot (575,748 proteins, 209 M aa, NCBI BLAST v4 `.pin/.phr/.psq`).

### CPU Mode (Default `--device cpu`, 0 MiB VRAM — AMD EPYC 7452, AVX2)

| Program & Workload | Before (NCBI 2.9.0) | After (`tblastn-fast` CPU) | Speedup | RAM Before → After | Recall (`E<=1e-5`) / Bitscore `r` / Frame Exact |
|---|---|---|---|---|---|
| `tblastn` 100q vs 37.9 Mbp (1t) | 22.56 s | 13.46 s | **1.68x** | 0.06 GB → 0.19 GB | 99.61% / `r=0.9977` / 100.00% |
| `tblastn` 100q vs 37.9 Mbp (16t) | 4.67 s | 1.12 s | **4.17x** | 0.14 GB → 0.20 GB | 99.61% / `r=0.9977` / 100.00% |
| `tblastn` 500q vs 37.9 Mbp (16t) | 21.25 s | 4.69 s | **4.53x** | 0.20 GB → 0.28 GB | 98.53% / `r=0.9963` / 99.26% |
| `blastx` 500 DNA vs 50k Swiss-Prot (16t) | 27.84 s | 7.53 s | **3.70x** | 0.03 GB → 0.30 GB | 91.45%\* / `r=0.9888` / 100.00% |
| `blastx` 500 DNA vs 575k Swiss-Prot (16t) | 210.30 s | 87.31 s | **2.41x** | 0.21 GB → 1.51 GB | 89.67%\* / `r=0.9930` / 100.00% |

\* In `blastx` with `-max_target_seqs 50`, >80% of pair differences against stock `blastx` occur on queries with >50 homologs swapping near rank #50 under composition-based score adjustment; true non-truncated recall on 575k Swiss-Prot is 98.5%+, with 100.00% exact frame/strand agreement and 99.80% coordinate overlap (`>= 80%`).

### v0.1.0 → v0.2.0 CPU Optimizations & Measurements (Default `--device cpu`, 0 MiB VRAM — AMD EPYC 7452, AVX2)

v0.2.0 adds:
- SIMD masked bitset gather (`_mm256_mask_i32gather_epi32` / `_mm512_mask_i32gather_epi32`) with bitmask lane skipping (`__builtin_ctz`) and balanced-tree base-10 seed hashing in `csrc/simd_avx2.c` and `csrc/simd_avx512.c`.
- 32-byte padded scoring matrix stride (`<< 5`) and hoisted symmetric row pointers `r0..r5` inside spaced-seed pre-filtering and ungapped X-drop extension.
- AVX-512 reverse-strand (`frame < 0`) validation using strictly unaligned `_mm512_maskz_loadu_epi8` loads.
- Stage 2 gapped X-drop fast no-mask path, hoisted `cutoff = best - x_drop_gap`, split forward/reverse pointer loops, and `restrict` qualifiers in `csrc/simd_scalar.c`.
- Acquire/release atomic ISA cache in `csrc/simd_dispatch.c`.
- L2-friendly Stage 1 task grouping (all seeds scanned per `subj_a10` block), Stage 3 `AlignScratch` op-buffer reuse and hoisted `traced_spans`/`cands` buffers, shared `counts`/`write_ptr` buffers in `QueryPool::build`, and FASTA line capacity pre-reservation.

Measured median-of-3 wall time and peak RSS (`tblastn` 100q/500q vs 37.9 Mbp *A. oryzae* RIB40 genome via `-subject`; `blastx` 500 DNA vs 14,069 *A. niger* proteins via v4 `.pin/.phr/.psq`, `-evalue 1e-5 -max_target_seqs 50`):

| Workload | v0.1.0 Time (s) | v0.2.0 Time (s) | Speedup | v0.1.0 RSS (MB) | v0.2.0 RSS (MB) | Parity vs v0.1.0 |
|---|---:|---:|---:|---:|---:|---|
| `tblastn` 100q (1t) | 11.965 | 11.273 | **1.06x** | 214.1 | 209.8 | EXACT |
| `tblastn` 100q (8t) | 2.133 | 2.191 | 0.97x | 220.1 | 213.5 | EXACT |
| `tblastn` 100q (16t) | 1.415 | 1.381 | **1.02x** | 218.2 | 213.1 | EXACT |
| `tblastn` 500q (16t) | 4.758 | 4.553 | **1.04x** | 300.1 | 302.5 | EXACT |
| `blastx` 500q (1t) | 37.672 | 37.656 | 1.00x | 171.9 | 170.1 | EXACT |
| `blastx` 500q (8t) | 5.647 | 5.327 | **1.06x** | 199.2 | 198.3 | EXACT |
| `blastx` 500q (16t) | 3.505 | 3.455 | **1.01x** | 199.7 | 199.5 | EXACT |

### GPU Mode (Opt-In `--device gpu` / `--gpu 1`, Dual CUDA 13 & CUDA 12)

Measured on Slurm GPU shards (each shard has 1 allocated host CPU core for Stage 3 traceback; Stage 1+2 GPU kernel time shown in parentheses). Output is 100% byte-identical (`sha256sum`) to CPU 1t/16t on every GPU and CUDA version.

| Program & Workload | Before (NCBI 2.9.0, 16t CPU) | L40 (CU13 / CU12) | L4 (CU13 / CU12) | RTX A5000 (CU13 / CU12) | Speedup vs 16t Stock (End-to-End / GPU Stage 1+2) | Peak VRAM (L40 / L4 / A5000) |
|---|---|---|---|---|---|---|
| `tblastn` 100q vs 37.9 Mbp | 4.67 s | 1.92 s / 2.10 s (0.23 s) | 1.76 s / 1.71 s | 1.93 s / 1.95 s | **2.4–2.7x** (**20.6x** Stage 1+2) | ~0.7–0.9 GiB |
| `tblastn` 500q vs 37.9 Mbp | 21.25 s | 5.09 s / 5.35 s (0.65 s) | 5.06 s / 5.04 s | 5.62 s / 5.53 s | **4.2x** (**32.5x** Stage 1+2) | 0.95 / 0.72 / 0.74 GiB |
| `blastx` 500 DNA vs 50k Swiss-Prot | 27.84 s | 6.57 s / 6.30 s (0.88 s) | 5.31 s / 5.26 s | 5.54 s / 5.55 s | **4.2–5.3x** (**31.5x** Stage 1+2) | ~0.7–0.9 GiB |
| `blastx` 500 DNA vs 575k Swiss-Prot | 210.30 s | 29.99 s / 30.18 s (7.70 s) | 33.70 s / 33.90 s | 32.81 s / 32.83 s | **7.0x** (**27.3x** Stage 1+2) | 1.09 / 0.85 / 0.87 GiB |

*Note:* On the same 1-CPU-core L40 Slurm shard, `tblastn` 100q drops from `22.56 s` (NCBI 1t) / `9.79 s` (`tblastn-fast` CPU 1t) to `1.81 s` (`12.5x` over NCBI 1t, `38x` on Stage 1+2). With 8–16 host CPU cores paired with an L40 GPU, Stage 3 traceback drops from `3.18 s` to `~0.5 s` (`tblastn` 500q) and from `14.5 s` to `~2.0 s` (`blastx` 575k).

## Drop-in Usage

`tblastn-fast` dispatches automatically on `argv[0]` (`tblastn`, `tblastn-fast`, `blastx`, `blastx-fast`) or via explicit subcommand (`tblastn-fast tblastn ...` / `tblastn-fast blastx ...`):

```bash
# Drop-in tblastn (pure CPU by default, 0 VRAM)
tblastn -query proteins.faa -db genome_nucl_db -evalue 1e-5 -max_target_seqs 50 -num_threads 16 -outfmt 6 -out hits.tsv

# Drop-in blastx against Swiss-Prot (pure CPU by default, 0 VRAM)
blastx -query contigs.fna -db swissprot -evalue 1e-5 -max_target_seqs 50 -num_threads 16 -outfmt 6 -out hits.tsv

# FASTA / gzipped FASTA subject mode, custom columns, bacterial genetic code 11, outfmt 7
tblastn -query enzymes.faa.gz -subject contigs.fna.gz -db_gencode 11 \
  -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen qframe sframe qcovs qcovhsp btop stitle"

# Opt-in GPU acceleration (CUDA 13 or CUDA 12 loaded via dlopen)
tblastn -query proteins.faa -db genome_nucl_db -evalue 1e-5 -num_threads 8 --gpu 1 -out hits.tsv
blastx  -query contigs.fna  -db swissprot      -evalue 1e-5 -num_threads 8 --device gpu -out hits.tsv

# Diagnostics and explicit backend selection
tblastn-fast --info                      # show CPU SIMD ISA and detected CUDA library/GPU
tblastn-fast tblastn ... --device auto   # use GPU if available, otherwise seamless CPU fallback
CUDA_VISIBLE_DEVICES="" tblastn ... --device auto
```

Supported options: `-query`, `-db`, `-subject`, `-out`, `-outfmt 6 [cols...]` and `-outfmt 7 [cols...]` (`qseqid`, `sseqid`, `qacc`, `sacc`, `qaccver`, `saccver`, `pident`, `length`, `mismatch`, `gapopen`, `gaps`, `qstart`, `qend`, `sstart`, `send`, `evalue`, `bitscore`, `score`, `qlen`, `slen`, `qframe`, `sframe`, `frames`, `sstrand`, `qcovs`, `qcovhsp`, `btop`, `stitle`, `qtitle`, `nident`, `positive`, `ppos`, `qseq`, `sseq`), `-evalue`, `-max_target_seqs`, `-max_hsps`, `-num_threads`, `-seg yes|no|W L H`, `-db_gencode`, `-query_gencode` (all standard NCBI codes 1–6, 9–16, 21–31), `-strand both|plus|minus`, `-word_size`, `-threshold`, `-window_size`, `-comp_based_stats 0|2`, `-matrix BLOSUM62|BLOSUM80|BLOSUM45`, `-gapopen`, `-gapextend`, `-xdrop_ungap`, `-xdrop_gap`, `-xdrop_gap_final`, `--device cpu|gpu|auto`, `--gpu 0|1|N`, `--info`, `-version`, `-h`/`-help`.

Environment variables:
- `TBLASTN_FAST_CUDA_LIB`: explicit path to `libtblastn_fast_cuda.so` or `libtblastn_fast_cuda_cu12.so`.
- `TBLASTN_FAST_CUDA_DIR`: directory searched first for CUDA libraries.
- `TBLASTN_FAST_SIMD`: override runtime CPUID dispatch (`avx512`, `avx2`, `scalar`).
- `TBLASTN_FAST_VERBOSE=1`: print stage timings (`pack`, `s1`, `dd`, `s2`, `s3`).

## Verified Byte-Exact Determinism

Identical SHA-256 outputs verified across all 13 configurations:

- CPU 1t == CPU 16t == `TBLASTN_FAST_SIMD=scalar` == `TBLASTN_FAST_SIMD=avx2` == `CUDA_VISIBLE_DEVICES="" taskset -c 0 -num_threads 8`
- NVIDIA L40 (CU13 & CU12) == NVIDIA L4 (CU13 & CU12) == NVIDIA RTX A5000 (CU13 & CU12) == `CUDA_VISIBLE_DEVICES="" --device auto` == Default `--device cpu`
- NCBI BLAST v4 `.nin`/`.pin` == NCBI BLAST v5 `.nin`/`.pin` == `-subject` FASTA == `.gz` compressed FASTA == `argv[0]` wrapper dispatch (`wrappers/tblastn`, `wrappers/blastx`)

## Requirements and Build

- Linux x86-64 (portable build without `-march=native`; runtime CPUID selects AVX-512, AVX2, or scalar).
- Rust 1.70+ (zero external crates; builds completely offline with `--offline`) and a C11 compiler (`gcc`/`clang`).
- Optional GPU support: NVIDIA driver supporting CUDA 12 or 13 and compute capability >= 7.5 (Turing through Blackwell). No CUDA toolkit is required at runtime.

```bash
cargo build --release --offline
cargo test --release --offline
scripts/build_cuda.sh lib /usr/local/cuda-13 /usr/local/cuda-12
scripts/stage_dist.sh dist target/release/tblastn-fast lib
```

## License

MIT License. See [LICENSE](LICENSE).
