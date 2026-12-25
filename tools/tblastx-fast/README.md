# tblastx-fast

> **Original tool:** NCBI BLAST+ `tblastx` 2.9.0 — https://blast.ncbi.nlm.nih.gov/
> **Original authors:** Stephen F. Altschul, Warren Gish, Webb Miller, Eugene W. Myers, David J. Lipman (BLAST, 1990); Stephen F. Altschul, Thomas L. Madden, Alejandro A. Schäffer, Jinghui Zhang, Zheng Zhang, Webb Miller, David J. Lipman (Two-Hit BLAST & Sum-Statistics, 1997); Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer, Thomas L. Madden (BLAST+, 2009); John C. Wootton, Scott Federhen (SEG, 1993).
> **Papers:** Altschul et al., *J Mol Biol* 215:403–410 (1990), https://doi.org/10.1016/S0022-2836(05)80360-2 · Karlin & Altschul, *PNAS* 90:5873–5877 (1993), https://doi.org/10.1073/pnas.90.12.5873 · Altschul et al., *Nucleic Acids Res* 25:3389–3402 (1997), https://doi.org/10.1093/nar/25.17.3389 · Camacho et al., *BMC Bioinformatics* 10:421 (2009), https://doi.org/10.1186/1471-2105-10-421
> **Upstream license:** Public Domain (United States Government Work, NCBI/NLM).
>
> This native clean-room implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!

## What it is

`tblastx-fast` is a clean-room, MIT-licensed, zero-external-crate Rust (`std`-only) + C11 SIMD (runtime CPUID dispatch for AVX-512, AVX2, and scalar) + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **NCBI BLAST+ 2.9.0 `tblastx`** (6-frame translated nucleotide query vs 6-frame translated nucleotide subject/database ungapped protein alignment).

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM):** opens zero CUDA/NVIDIA shared libraries (`LD_DEBUG=libs` verified) unless the user opts in via `--device gpu`, `--gpu 1`, or `--device auto`.
- **Single-pass L2-resident two-hit ungapped engine:** translates all 6 reading frames (`+1,+2,+3,-1,-2,-3`) with full NCBI genetic codes (`1–6, 9–16, 21–31`), optional Wootton & Federhen (1993) SEG low-complexity query masking with optimal `ln P_0` subsegment trimming, flat `20^3` (`8,000`-entry) neighborhood word CSR indexing across all query frames simultaneously, collision-free zero-`memset` 65,536-entry L2 diagonal ring buffer on CPU and 32 KB shared-memory warp-cooperative tiling on GPU, exact bidirectional ungapped X-drop extension on `BLOSUM62`, `BLOSUM45`, `BLOSUM80`, `PAM30`, and `PAM70`, and exact Karlin-Altschul ungapped length adjustment & sum-statistics (`-sum_stats true|false`).
- **Native NCBI BLAST+ database & FASTA/FASTA.gz support:** memory-maps standard `makeblastdb` v4 and v5 nucleotide (`.nin/.nhr/.nsq/.nal`) databases directly with 2-bit packed `.nsq` decoding + ambiguity tables, or reads `-subject` FASTA / `.fa.gz` files with a built-in zero-dependency RFC 1951/1952 gzip decoder.
- **100% byte-exact internal determinism:** identical SHA-256 outputs across CPU 1t, CPU 16t, scalar, AVX2, cgroup-oversubscribed `taskset -c 0 -num_threads 8`, `--device auto` CPU fallback, BLASTDB v4, BLASTDB v5, `-subject` FASTA, `.fa.gz`, and NVIDIA L40 & RTX A5000 across both CUDA 13 and CUDA 12.
- **Zero-bloat portable binaries:** `tblastx-fast` links only `libc`, `libm`, and `libgcc_s` (`0` aligned `zmm` loads/stores in AVX-512 paths). Both optional CUDA libraries (`libtblastx_fast_cuda.so` for CUDA 13 `sm_75..sm_120` + `compute_120` PTX, and `libtblastx_fast_cuda_cu12.so` for CUDA 12 `sm_75..sm_90` + `compute_90` PTX) link only `libc`.

## Speed & Parity

Benchmarked head-to-head against unmodified NCBI BLAST+ 2.9.0 `tblastx` (`-evalue 1e-5 -outfmt "6 qseqid sseqid qframe sframe qstart qend sstart send length pident mismatch score bitscore evalue"`) on real fungal coding DNA sequences and the 37.9 Mbp *Aspergillus oryzae* RIB40 genome:

- **`q50 vs s2000`:** 50 *A. oryzae* CDS queries (69.3 kbp, 300 translated query frames) vs 2,000 mixed fungal CDS targets (2.76 Mbp, 12,000 translated subject frames, BLASTDB v4/v5).
- **`q50 vs s4000`:** 50 *A. oryzae* CDS queries vs 4,000 mixed fungal CDS targets (5.52 Mbp, 24,000 translated subject frames, BLASTDB v4/v5).
- **`q20 / q50 vs 37.9 Mbp genome`:** 20 and 50 *A. oryzae* CDS queries vs the full 37.9 Mbp *A. oryzae* RIB40 genome (12 chromosomes, 75.8 M translated residues across 6 frames, BLASTDB v4).

### CPU Mode (Default `--device cpu`, 0 MiB VRAM — AMD EPYC 7452, AVX2)

| Workload & Mode | Before (NCBI 2.9.0) | After (`tblastx-fast` CPU) | Speedup | RAM Before → After | Pair Recall / HSP Recall / Exact Coords / Bitscore `r` |
|---|---|---|---|---|---|
| `q50 vs s2000` (1t, default) | 4.79 s | 3.45 s | **1.39x** | 19.4 MB → 8.2 MB | 100.00% / 94.87% / 96.17% / `r=0.9994` |
| `q50 vs s2000` (16t, default) | 1.03 s | 0.31 s | **3.32x** | 17.4 MB → 5.1 MB | 100.00% / 94.87% / 96.17% / `r=0.9994` |
| `q50 vs s4000` (1t, default) | 9.27 s | 6.73 s | **1.38x** | 20.8 MB → 8.2 MB | 100.00% / 94.88% / 96.17% / `r=0.9994` |
| `q50 vs s4000` (16t, default) | 1.61 s | 0.57 s | **2.82x** | 20.5 MB → 5.1 MB | 100.00% / 94.88% / 96.17% / `r=0.9994` |
| `q50 vs s4000` (16t, `-seg no`) | 1.71 s | 0.60 s | **2.85x** | 18.4 MB → 5.1 MB | 99.64% / 97.29% / 99.98% / `r=1.0000` |
| `q20 vs s500` (16t, `-seg no -sum_stats false`) | 0.19 s | 0.08 s | **2.38x** | 17.4 MB → 4.1 MB | 100.00% / 100.00% / 100.00% / `r=1.0000` |
| `q20 vs 37.9 Mbp genome` (1t, default) | 21.46 s | 15.90 s | **1.35x** | 60.2 MB → 41.0 MB | 98.21% / 91.44% / 97.32% / `r=0.9981` |
| `q20 vs 37.9 Mbp genome` (16t, default) | 4.31 s | 1.95 s | **2.21x** | 189.6 MB → 294.9 MB | 98.21% / 91.44% / 97.32% / `r=0.9981` |
| `q50 vs 37.9 Mbp genome` (16t, default) | 10.45 s | 4.24 s | **2.46x** | 219.7 MB → 356.4 MB | 98.18% / 89.17% / 97.41% / `r=0.9990` |

### CPU Mode v0.1.0 → v0.2.0 Upgrade (Default `--device cpu`, 0 MiB VRAM — x86-64 AVX2, Median of 3 Runs)

`v0.2.0` adds an atomic cached SIMD dispatch level (eliminating per-call `getenv` overhead), a single-compare algebraic window threshold fast path in the two-hit diagonal ring scan, a branchless `k + 12` write-intent prefetch loop (`T0`), AVX2/AVX-512 `word_size == 2` word encoding, and `min_raw` hoisting prior to HSP sequence materialization.

| Workload | Threads | v0.1.0 | v0.2.0 | Speedup (v0.1→v0.2) | Peak RSS (v0.1→v0.2) | Parity |
|---|---|---|---|---|---|---|
| `q50 vs s2000_v4` | 1t | 3.16 s | 2.83 s | **1.12x** (-10.4%) | 8.0 MB → 8.0 MB | byte-exact |
| `q50 vs s2000_v4` | 8t | 0.49 s | 0.45 s | **1.09x** (-8.2%) | 5.0 MB → 5.0 MB | byte-exact |
| `q50 vs s2000_v4` | 16t | 0.27 s | 0.25 s | **1.08x** (-7.4%) | 5.0 MB → 5.0 MB | byte-exact |
| `q50 vs s4000_v4` | 1t | 6.26 s | 5.62 s | **1.11x** (-10.2%) | 10.0 MB → 10.0 MB | byte-exact |
| `q50 vs s4000_v4` | 8t | 0.85 s | 0.77 s | **1.10x** (-9.4%) | 6.0 MB → 5.0 MB | byte-exact |
| `q50 vs s4000_v4` | 16t | 0.47 s | 0.43 s | **1.09x** (-8.5%) | 5.0 MB → 5.0 MB | byte-exact |

### GPU Mode (Opt-In `--device gpu` / `--gpu 1`, Dual CUDA 13 & CUDA 12)

Measured on single-CPU-core GPU shards (1 host CPU core for translation & post-processing). Output is **100% byte-identical (`sha256sum`)** to CPU 1t/16t across every GPU and CUDA toolkit version.

| Workload | Before (NCBI 2.9.0, 1t / 16t CPU) | NVIDIA L40 (CU13 / CU12) | NVIDIA RTX A5000 (CU13 / CU12) | Speedup vs Stock 1t (vs Stock 16t) | Peak VRAM (L40 / A5000) |
|---|---|---|---|---|---|
| `q50 vs s2000` | 4.79 s / 1.03 s | 0.86 s / 1.14 s | 0.98 s / 0.89 s | **5.57x** (**1.20x**) | 444 MiB / 222 MiB |
| `q50 vs s4000` | 9.27 s / 1.61 s | 2.49 s / 2.12 s | 2.03 s / 1.97 s | **4.71x** (0.82x on 1-core host) | 456 MiB / 234 MiB |
| `q20 vs 37.9 Mbp genome` | 21.46 s / 4.31 s | 2.29 s / 4.18 s | 2.53 s / 2.83 s | **9.37x** (**1.88x**) | 448 MiB / 226 MiB |
| `q50 vs 37.9 Mbp genome` | ~52 s / 10.45 s | 7.37 s / 7.46 s | 8.03 s / 8.20 s | **~7.1x** (**1.42x**) | 454 MiB / 232 MiB |

## Drop-in Usage

```bash
# Drop-in tblastx against NCBI BLAST+ v4/v5 nucleotide DB (pure CPU default, 0 VRAM)
tblastx -query queries.fna -db genome_nucl_db -evalue 1e-5 -num_threads 16 -outfmt 6 -out hits.tsv

# FASTA or gzipped FASTA subject mode, bacterial genetic code 11, custom columns
tblastx -query genes.fna.gz -subject contigs.fna.gz -query_gencode 11 -db_gencode 11 \
  -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qframe sframe score"

# Pairwise (-outfmt 0), tabular with comments (-outfmt 7), CSV (-outfmt 10)
tblastx -query queries.fna -db genome_nucl_db -evalue 1e-5 -outfmt 7 -out hits.tsv

# Opt-in GPU acceleration (CUDA 13 or CUDA 12 loaded dynamically via dlopen)
tblastx -query queries.fna -db genome_nucl_db -evalue 1e-5 --device gpu -outfmt 6 -out hits.tsv
tblastx -query queries.fna -db genome_nucl_db -evalue 1e-5 --gpu 1 -outfmt 6 -out hits.tsv

# Diagnostics & seamless GPU-to-CPU fallback
tblastx-fast --info
CUDA_VISIBLE_DEVICES="" tblastx -query queries.fna -db genome_nucl_db --device auto -outfmt 6
```

Supported CLI options:
- Input/output: `-query <file|->`, `-db <nucl_blastdb>`, `-subject <dna.fa[.gz]>`, `-out <file|->`, `-outfmt 0|6|7|10 [cols...]` (`qseqid`, `sseqid`, `qacc`, `sacc`, `qaccver`, `saccver`, `pident`, `length`, `mismatch`, `gapopen`, `gaps`, `qstart`, `qend`, `sstart`, `send`, `evalue`, `bitscore`, `score`, `qlen`, `slen`, `qframe`, `sframe`, `frames`, `qseq`, `sseq`, `nident`, `positive`, `ppos`, `qtitle`, `stitle`, `qcovhsp`, `qcovs`).
- Algorithm: `-matrix BLOSUM62|BLOSUM45|BLOSUM80|PAM30|PAM70`, `-word_size 2|3`, `-threshold`, `-window_size`, `-xdrop_ungap`, `-evalue`, `-sum_stats true|false`, `-max_intron_length`, `-query_gencode`, `-db_gencode` (all standard NCBI codes `1–6, 9–16, 21–31`), `-strand both|plus|minus`, `-seg yes|no|W L H`, `-soft_masking true|false`, `-max_target_seqs`, `-max_hsps`, `-num_descriptions`, `-num_alignments`, `-qcov_hsp_perc`, `-dbsize`, `-searchsp`, `-num_threads`.
- Runtime controls: `--device cpu|gpu|auto`, `--gpu 0|1|<id>`, `--simd auto|avx512|avx2|scalar`, `--info`, `-version`, `-h`/`-help`.

Environment variables:
- `TBLASTX_FAST_CUDA_LIB`: explicit path to `libtblastx_fast_cuda.so` or `libtblastx_fast_cuda_cu12.so`.
- `TBLASTX_FAST_CUDA_DIR`: directory searched first for CUDA libraries.
- `TBLASTX_FAST_SIMD`: override runtime CPUID dispatch (`avx512`, `avx2`, `scalar`).
- `TBLASTX_FAST_VERBOSE=1`: print backend and stage timing breakdown to stderr.

## Requirements and Build

- Linux x86-64 (portable build without `-march=native`; runtime CPUID dispatches AVX-512, AVX2, or scalar).
- Rust 1.70+ (zero external crates; builds fully offline with `--offline`) and a C11 compiler (`gcc`/`clang`).
- Optional GPU support: NVIDIA driver supporting CUDA 12 or 13 and compute capability >= 7.5 (Turing through Blackwell).

```bash
cargo build --release --offline
cargo test --release --offline
scripts/build_cuda.sh lib /usr/local/cuda-13 /usr/local/cuda-12
scripts/stage_dist.sh dist target/release/tblastx-fast lib
```

## License

MIT License. See [LICENSE](LICENSE).
