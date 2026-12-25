# psiblast-fast

**Clean-room pure-Rust (`std`-only, zero external crates) + C11 AVX-512/AVX2 SIMD + optional dual CUDA 13/12 GPU drop-in acceleration of NCBI BLAST+ 2.9.0 `psiblast`.**

- **Original Tool:** [NCBI BLAST+ `psiblast` (v2.9.0+)](https://blast.ncbi.nlm.nih.gov/)
- **Original Authors:** Stephen F. Altschul, Alejandro A. Schäffer, Christiam Camacho, Thomas L. Madden, et al. (NCBI / NLM / NIH)
- **Key References:**
  - Altschul et al., *Gapped BLAST and PSI-BLAST: a new generation of protein database search programs*, Nucleic Acids Research 25(17):3389–3402 (1997)
  - Schäffer et al., *Improving the accuracy of PSI-BLAST protein database searches with composition-based statistics and other refinements*, Nucleic Acids Research 29(14):2994–3005 (2001)
  - Camacho et al., *BLAST+: architecture and applications*, BMC Bioinformatics 10:421 (2009)
- **License:** MIT (clean-room implementation over public domain NCBI BLAST+)

---

## Highlights

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM, zero CUDA initialization):** Verified via `LD_DEBUG=libs` that no CUDA runtime or driver library is ever opened unless the user explicitly opts into GPU (`--device gpu`, `--gpu 1`, or `--device auto`).
- **100% Drop-In NCBI BLAST+ 2.9.0 CLI:** Preserves standard flags and defaults (`-num_iterations 1`, `-inclusion_ethresh 0.002`, `-pseudocount 0`, `-evalue 10.0`, `-max_target_seqs 500`, `-word_size 3`, `-threshold 11`, `-window_size 40`, `-gapopen 11`, `-gapextend 1`, `-matrix BLOSUM62`, `-comp_based_stats 2`, `-seg no`), reads standard `makeblastdb -dbtype prot` BLAST DB **v4 and v5** (`.pin`/`.phr`/`.psq`/`.pal`) and FASTA (plain & `.gz`), and supports `-outfmt 6`/`7`, `-out_ascii_pssm`, `-in_pssm`, `-in_msa`, `-save_pssm_after_last_round`, and `-save_each_pssm`.
- **Single Compact Dependency-Free Binary:** ~707 KB stripped ELF linking only `libc`, `libm`, and `libgcc_s` (zero external Rust crates, instant offline builds).
- **Optional Dual CUDA 13 & CUDA 12 GPU Engine (`dlopen`):** Uploads the full 575k-sequence Swiss-Prot target database into VRAM **once** across all queries and iterations; runs shared-memory direct-cell two-hit PSSM seeding, ungapped X-drop, and warp-cooperative banded gapped X-drop directly in VRAM.
- **100% Byte-Exact Determinism:** Identical byte-for-byte output across `CPU 1t == CPU 16t == scalar == AVX2 == oversubscribed (taskset -c 0) == BLAST DB v4 == v5 == CUDA 13 == CUDA 12 == CPU fallback`.

---

## Benchmarks

Benchmarked on real enzyme protein queries against 50k Swiss-Prot (18.4M residues) and full 575,748-sequence Swiss-Prot (209.0M residues), comparing stock NCBI BLAST+ 2.9.0 `psiblast` (`16` threads) against `psiblast-fast` in **Pure-CPU default mode (`16` threads, 0 MiB VRAM)** and **opt-in GPU mode (`--device gpu`)**.

### Pure-CPU v0.1.0 -> v0.2.0 (Default — 0 MiB VRAM, Median of 3 Runs)

Measured on a 30,484-sequence fungal/bacterial protein BLAST DB (12.6M residues) with 20 and 100 real protein queries (`-num_iterations 1` and `3`, `-outfmt 6`) on an x86-64 AVX2 CPU node:

| Workload (`30.5k` protein DB) | Threads | v0.1.0 | v0.2.0 | Speedup | Peak RSS (v0.1.0 -> v0.2.0) | Parity |
|---|---:|---:|---:|---:|---:|---:|
| 20 queries, 1 iter | 1t | 9.940s | **9.760s** | **1.02x** | 44.9 -> 43.9 MB | EXACT |
| 20 queries, 1 iter | 8t | 1.640s | **0.930s** | **1.76x** | 39.0 -> 38.0 MB | EXACT |
| 20 queries, 1 iter | 16t | 1.240s | **0.480s** | **2.58x** | 37.0 -> 39.0 MB | EXACT |
| 20 queries, 3 iters | 1t | 32.790s | **31.960s** | **1.03x** | 70.2 -> 72.0 MB | EXACT |
| 20 queries, 3 iters | 8t | 5.740s | **3.420s** | **1.68x** | 63.5 -> 65.6 MB | EXACT |
| 20 queries, 3 iters | 16t | 5.090s | **1.930s** | **2.64x** | 59.8 -> 62.5 MB | EXACT |
| 100 queries, 1 iter | 8t | 4.000s | **3.880s** | **1.03x** | 68.0 -> 74.0 MB | EXACT |
| 100 queries, 1 iter | 16t | 2.290s | **2.080s** | **1.10x** | 67.0 -> 67.0 MB | EXACT |
| 100 queries, 3 iters | 8t | 14.790s | **14.120s** | **1.05x** | 148.3 -> 165.2 MB | EXACT |
| 100 queries, 3 iters | 16t | 8.660s | **7.900s** | **1.10x** | 146.8 -> 158.4 MB | EXACT |

Key v0.2.0 CPU changes: flat cross-query LPT work-stealing for Stage 2 and Stage 3 (eliminates multi-query tail stragglers), zero-`memmove` traceback row offset indexing in C11, AVX2 lane-permute diagonal shift with hoisted loop constants and branchless split tail, AVX-512 register-only lane-15 extraction (removing 64-byte stack spill), and accurate `overflow_u16` capacity sizing in group Stage 1. All output is byte-identical across `v0.1.0 == v0.2.0 == 1t == 8t == 16t == scalar == avx2 == avx512`.

### Pure-CPU Mode vs Stock `psiblast 2.9.0` (0 MiB VRAM, 16 Threads)

| Workload (Swiss-Prot) | Stock `psiblast 2.9.0` (16t) | `psiblast-fast` CPU (16t) | Speedup | Peak RAM (Stock -> Fast) | VRAM |
|---|---:|---:|---:|---:|---:|
| 20 enzyme queries × 50k, 1 iter | 1.77s | **0.49s** | **3.61x** | 124 MB -> 40 MB | 0 MiB |
| 20 enzyme queries × 50k, 3 iters | 3.11s | **1.06s** | **2.93x** | 132 MB -> 41 MB | 0 MiB |
| 20 enzyme queries × 575k, 1 iter | 8.92s | **3.59s** | **2.48x** | 212 MB -> 432 MB | 0 MiB |
| 20 enzyme queries × 575k, 3 iters | 23.10s | **10.82s** | **2.13x** | 218 MB -> 454 MB | 0 MiB |
| 100 enzyme queries × 575k, 3 iters | 169.79s | **55.40s** | **3.06x** | 223 MB -> 846 MB | 0 MiB |

### Optional GPU Mode (`--device gpu`, Dual CUDA 13 / CUDA 12)

GPU runs execute Stage 1 (persistent-thread shared-memory direct-cell two-hit PSSM scan) and Stage 2 (warp-cooperative banded affine-gap X-drop) in VRAM with the target DB uploaded once across all queries and iterations. GPU benchmarks below were measured in a 1-core host cgroup (`2` hardware threads for CPU Stage 3 traceback):

| Workload (Full 575k Swiss-Prot) | Stock `psiblast 2.9.0` (16t CPU) | `psiblast-fast` GPU (NVIDIA L40, `sm_89`) | `psiblast-fast` GPU (NVIDIA L4, `sm_89`) | GPU Stage 1+2 / query (L40) | Peak RAM | Byte-Exact vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| 20 enzyme queries × 575k, 1 iter | 8.92s | **5.11s** (**1.75x** vs 16t CPU) | 6.21s (**1.44x**) | 78 ms | 652 MB | 100% (`cmp -s`) |
| 20 enzyme queries × 575k, 3 iters | 23.10s | **12.75s** (**1.81x** vs 16t CPU) | 17.17s (**1.35x**) | 105 ms | 677 MB | 100% (`cmp -s`) |
| 100 enzyme queries × 575k, 3 iters | 169.79s | **65.29s** (**2.60x** vs 16t CPU) | — | 105 ms | 743 MB | 100% (`cmp -s`) |

> **Note:** On multi-core GPU hosts (where Stage 3 traceback runs across 16 CPU threads instead of a 1-core container cgroup), Stage 3 drops from ~100 ms/query to ~10 ms/query, accelerating end-to-end GPU runtime even further. Both CUDA 13 (`libpsiblast_fast_cuda.so`, `sm_75..sm_120 + compute_120`) and CUDA 12 (`libpsiblast_fast_cuda_cu12.so`, `sm_75..sm_90 + compute_90`) are verified byte-identical on Ada (`L40`, `L4`) and Blackwell (`RTX PRO 6000`).

---

## Parity vs Stock NCBI BLAST+ 2.9.0 `psiblast`

Evaluated against black-box stock `psiblast 2.9.0` with default settings (`-evalue 10`, `-inclusion_ethresh 0.002`, `-max_target_seqs 500`, `-comp_based_stats 2`):

| Benchmark | Round | `E <= 0.002` Recall | `E <= 0.002` Precision | Bitscore Pearson `r` | Bitscore MAE |
|---|---|---:|---:|---:|---:|
| 20 enzyme queries × 50k Swiss-Prot | Round 1 | **99.73%** (365/366) | **99.73%** | **0.99865** (all: 0.99888) | 7.34 bits |
| 20 enzyme queries × 50k Swiss-Prot | Round 3 | **83.78%** (589/703)* | **99.33%** | **0.99030** (all: 0.99373) | 22.26 bits |
| 20 enzyme queries × 575k Swiss-Prot | Round 1 | **98.78%** (2023/2048) | **97.54%** | **0.99843** (all: 0.99855) | 5.87 bits |
| 20 enzyme queries × 575k Swiss-Prot | Round 3 | **88.53%** (3403/3844)** | **92.35%** | **0.98657** (all: 0.98899) | 19.92 bits |
| 100 enzyme queries × 575k Swiss-Prot | Round 1 | **98.58%** (22780/23109) | **97.85%** | **0.99788** (all: 0.99824) | 8.73 bits |
| 100 enzyme queries × 575k Swiss-Prot | Round 3 | **91.41%** (31987/34992) | **89.65%** | **0.97658** (all: 0.97890) | 25.09 bits |

*\*15/19 enzyme queries achieve 96–100% Round 3 recall; remaining differences come primarily from rank-500 tie boundary shuffling when `-max_target_seqs 500` caps large superfamilies.*

`-out_ascii_pssm` produces standard 44-column NCBI ASCII PSSM tables + Karlin-Altschul `K`/`Lambda` footers that round-trip cleanly into `-in_pssm`.

---

## Drop-In Usage

### Pure CPU (Default — 0 MiB VRAM)

```bash
# Standard 3-iteration PSI-BLAST against an NCBI BLAST DB (v4 or v5)
psiblast -query queries.faa -db swissprot -num_iterations 3 -outfmt 7 -num_threads 16 -out hits.tsv

# Save final ASCII PSSM checkpoint and restart from it later
psiblast -query enzyme.faa -db swissprot -num_iterations 3 \
  -out_ascii_pssm enzyme.pssm -save_pssm_after_last_round -outfmt 6 -out hits.tsv

psiblast -in_pssm enzyme.pssm -db swissprot -num_iterations 1 -outfmt 6 -out hits_from_pssm.tsv

# Direct FASTA subject search (plain or .gz) and MSA restart
psiblast -query queries.faa -subject targets.faa.gz -num_iterations 3 -outfmt "6 qseqid sseqid pident length qlen slen qcovs btop evalue bitscore"
psiblast -in_msa family.afa -db swissprot -num_iterations 2 -outfmt 7
```

### Optional GPU Acceleration (`--device gpu` / `--gpu 1` / `--device auto`)

```bash
# Opt-in GPU acceleration (automatically loads libpsiblast_fast_cuda.so or libpsiblast_fast_cuda_cu12.so)
psiblast --device gpu -query queries.faa -db swissprot -num_iterations 3 -outfmt 7 -num_threads 16 -out hits.tsv

# Auto-select GPU when available, silently fall back to byte-identical Pure CPU otherwise
psiblast --device auto -query queries.faa -db swissprot -num_iterations 3 -outfmt 7 -out hits.tsv

# Pin a specific CUDA library or GPU device ID
PSIBLAST_FAST_CUDA_LIB=/path/to/libpsiblast_fast_cuda_cu12.so psiblast --gpu 1 --gpu-id 0 -query queries.faa -db swissprot -num_iterations 3 -outfmt 7
```

---

## Architecture & Build

### Directory Layout

- `src/`: Pure-Rust (`std`-only) CLI, BLAST DB v4/v5 reader, gzip/FASTA parser, BLOSUM62/45/80 matrices, SEG masking, iterative PSSM builder & ASCII/ASN.1 parser, composition-based statistics (`PssmCompCache`), tabular formatter, and engine.
- `csrc/`: Runtime-dispatched C11 AVX-512 / AVX2 / scalar SIMD kernels (vectorized NCBIstdaa decoding, L1D-resident 32 KB direct-cell `cell_8000` + `uint16_t` two-hit scanner, banded affine-gap X-drop, and flat-buffer C11 traceback).
- `cuda/` & `include/`: Optional dual CUDA 13 / CUDA 12 `dlopen` GPU engine (persistent VRAM DB, L2-aware shared-memory `s_cell[8000]` + `uint16_t` two-hit scanner, warp-cooperative banded gapped X-drop).
- `wrappers/psiblast`: Symlink-safe drop-in POSIX wrapper using `readlink -f`.

### Building from Source

```bash
# Pure-CPU binary + unit & integration tests (offline, zero external crates)
cargo test --release --offline
cargo build --release --offline

# Optional dual CUDA 13 & CUDA 12 shared libraries
./scripts/build_cuda.sh dist/lib

# Stage self-contained release bundle with SHA256SUMS
./scripts/stage_dist.sh target/release/psiblast-fast dist/lib dist
```

### Supported Environment Variables

- `PSIBLAST_FAST_SIMD=scalar|avx2|avx512`: Force a specific CPU SIMD dispatch path (all produce byte-identical output).
- `PSIBLAST_FAST_CUDA_LIB=/path/to/libpsiblast_fast_cuda*.so`: Override the `dlopen` CUDA library path.
- `PSIBLAST_FAST_PROFILE=1`: Emit per-round Stage 1 / Stage 2 / Stage 3 timing diagnostics to stderr.
