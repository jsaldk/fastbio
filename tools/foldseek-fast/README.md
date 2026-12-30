# foldseek-fast

Clean-room pure-Rust + C SIMD (AVX-512 / AVX2) + Dual CUDA 13 / CUDA 12 drop-in acceleration of **Foldseek** for protein 3D structure encoding, database search, and clustering (`createdb`, `easy-search`, `search`, `convertalis`, `easy-cluster`, `cluster`).

Licensed under **GPL-3.0** (see `LICENSE`).

---

## Features & Drop-In CLI Compatibility

- **Zero-copy parallel structure ingestion & 3Di encoding (`createdb`)**: Native PDB and mmCIF (plain, `.gz`, `.tar`, `.tar.gz`, directories, or TSV file lists) parsed in parallel and encoded with a double-precision 3Di structural alphabet encoder (**100.00% exact 3Di letter identity** against stock Foldseek). Reads and writes native Foldseek databases (`db`, `db_ss`, `db_ca` mode 1 & mode 2, `db_h`, `.index`, `.dbtype`, `.lookup`, `.source`).
- **Dual-alphabet 3Di + AA structure search (`easy-search`, `search`, `convertalis`)**:
  - `--prefilter-mode 0`: Spaced 3Di k-mer prefilter (compact CSR inverted index, relative-to-self threshold for alpha-helical queries, diagonal scoring).
  - `--prefilter-mode 1`: Exhaustive striped 8-bit 3Di ungapped prefilter on AVX-512 (64-wide), AVX2 (32-wide), or warp-cooperative CUDA 13/12 GPU.
  - `--prefilter-mode 2` / `--exhaustive-search 1`: Exhaustive all-vs-all alignment.
  - `--alignment-type 2` (default 3Di+AA Gotoh SW), `0` (3Di-only), and `1` (iterative Kabsch TM-align), plus exact Kabsch TM-score (`alntmscore`, `qtmscore`, `ttmscore`), precomputed 15 A C-alpha LDDT, composition bias correction, E-value, bitscore, and homology probability.
  - Supports `--format-mode 0|4` and standard `--format-output` columns (`query`, `target`, `fident`, `pident`, `alnlen`, `mismatch`, `gapopen`, `qstart`, `qend`, `tstart`, `tend`, `evalue`, `raw`, `bits`, `alntmscore`, `qtmscore`, `ttmscore`, `lddt`, `qcov`, `tcov`, `qlen`, `tlen`, `cigar`, `qaln`, `taln`, `prob`, etc.). Note: `raw` reports `foldseek-fast`'s internal forward alignment raw score (`2.1*mat3di + 1.4*blosum62` with `go=20, ge=2` for `--alignment-type 2`, or `1.0*mat3di` with `go=10, ge=1` for `--alignment-type 0`, without stock Foldseek's reverse-query null subtraction); `search` preserves exact raw scores in an `<alnDB>.fsfast_raw` sidecar so `convertalis --format-output raw` is exact across all scoring flags and fails closed on external/stale alignment DBs lacking that metadata.
- **Full GPU Stage 2 structural alignment & rescoring (v0.2.0+)**: Warp-cooperative 4-rows/lane (128-row strip) exact `int32` dual-alphabet 3Di+AA Forward and Reverse Gotoh Smith-Waterman, 1-warp/pair anti-diagonal banded affine-gap Gotoh traceback (up to bandwidth 254), and exact IEEE-754 GPU C-alpha LDDT and Kabsch TM-score batch kernels on both CUDA 13 and CUDA 12.
- **Shared lazy 3-mer cache, Rank-Select compact k-mer CSR, and SIMD prefix-max traceback (v0.3.0+)**: Replaces the eager 204 MiB 3-mer `ExtMatrix` table with a shared lazy per-3-mer `OnceLock` cache (`EXT_MIN_SCORE = -6`), parallel MSD Rank-Select compact CSR for 6-mer indices, and AVX2 / AVX-512 prefix-max horizontal-gap banded traceback + single-pass 3Di unit-CA precomputation (algorithms adapted from `ravishar313/foldseek-golf`, GPL-3.0-only).
- **Structure clustering (`easy-cluster`, `cluster`)**: Greedy set-cover (`--cluster-mode 0`), connected component (`1`), and greedy length-sorted (`2`) clustering with `--tmscore-threshold`, `--lddt-threshold`, `-c`, `--cov-mode`, and `--min-seq-id`, accelerated on GPU (`--gpu 1` / `--device auto`) and CPU (compact hashed k-mer CSR + cached extended 3Di matrices), producing standard `<prefix>_cluster.tsv`, `<prefix>_rep_seq.fasta`, and `<prefix>_all_seqs.fasta`.
- **Lazy C-alpha loading & low memory footprint**: Parallel `.index` and sequence ingestion with on-demand C-alpha coordinate decoding cuts host RAM by `2x`–`4x` and clamps GPU prefilter buffers to `<= 0.8 GiB` VRAM.
- **Portable Dual CUDA 13 / CUDA 12 GPU acceleration**: Runtime `dlopen` of `libfoldseek_fast_cuda.so` (CUDA 13, `sm_75`..`sm_120` + `compute_120` PTX) or `libfoldseek_fast_cuda_cu12.so` (CUDA 12, `sm_75`..`sm_90` + `compute_90` PTX) via the NVIDIA driver API (`libcuda.so.1`) with automatic CPU fallback. Selectable via `--gpu 0|1` or `--device auto|cpu|gpu`.
- **Byte-exact determinism & fail-closed behavior**: Identical output across `1` to `N` CPU threads and across CPU, CUDA 13, CUDA 12, `auto`, and fallback backends. Unsupported Foldseek subcommands (e.g. `easy-multimersearch`, `multimersearch`, `easy-rbh`) and invalid flags exit immediately with `rc=1` and a clear error message.

---

## Quick Usage

```bash
# Build a native Foldseek structure database from PDB/mmCIF files
foldseek-fast createdb structures_dir/ targetDB --threads 16

# Structure search (CPU, default spaced k-mer prefilter + 3Di+AA SW)
foldseek-fast easy-search queries/ targetDB result.m8 tmp_dir --threads 16

# GPU-accelerated ungapped prefilter + dual-alphabet 3Di+AA SW (CUDA 13 or CUDA 12)
foldseek-fast easy-search queries/ targetDB result.m8 tmp_dir --prefilter-mode 1 --gpu 1 --threads 8

# Structure search with custom output columns (TM-score, LDDT, alignment strings)
foldseek-fast easy-search queries/ targetDB result.tsv tmp_dir \
  --format-mode 4 \
  --format-output query,target,fident,alnlen,evalue,bits,qtmscore,ttmscore,lddt

# Structure clustering
foldseek-fast easy-cluster structures_dir/ clu_out tmp_dir -c 0.8 --tmscore-threshold 0.5 --threads 16
```

---

## Benchmarks (v0.3.0)

### v0.2.0 -> v0.3.0 CPU Improvement (600 crystal PDB chains, 8t / 1t, x86-64 AVX2)

```text
Workload                                       Threads   Stock Time   v0.2.0 Time   v0.3.0 Time   vs Stock   vs v0.2.0   RAM (v0.2.0 -> v0.3.0)
-----------------------------------------------------------------------------------------------------------------------------------------------
createdb (600 crystal PDB chains)              8t        0.16s        0.07s         0.07s         2.29x      1.00x       13.0 -> 14.0 MiB
easy-search k-mer (12q x 600t)                 8t        1.21s        0.33s         0.16s         7.56x      2.06x       199.4 -> 12.7 MiB
easy-search ungapped (12q x 600t)              8t        0.32s        0.13s         0.13s         2.46x      1.00x       4.0 -> 4.0 MiB
easy-cluster (600 crystal PDB chains)          8t        3.43s        0.44s         0.28s         12.25x     1.57x       197.6 -> 17.5 MiB
cluster (600 crystal PDB chains)               8t        3.15s        0.37s         0.21s         15.00x     1.76x       199.0 -> 12.0 MiB
cluster (600 crystal PDB chains)               1t        10.19s       2.04s         1.37s         7.44x      1.49x       209.0 -> 15.0 MiB
```

All outputs are **100% byte-identical** (SHA-256) between `v0.2.0` and `v0.3.0` and across `1t == 8t == 16t`.

### Prior Full-Database Benchmarks (v0.2.0)

All timings are **median of 3 runs** against stock Foldseek (`24020d257933c362dd1c22fd64cf478f89d5efc6`) and `foldseek-fast v0.1.0` on public CATH50 (`195,223` domains) and SCOPe datasets.

### CPU Benchmarks (x86-64 AVX2)

```text
Workload                                       Threads   Stock Time   v0.1.0 Time   v0.2.0 Time   vs Stock   vs v0.1.0   RAM (Stock -> v0.2.0)
-----------------------------------------------------------------------------------------------------------------------------------------------
easy-search ungapped (100q x 195k CATH50)      16t       6.020s       3.960s        2.650s        2.27x      1.49x       477 -> 412 MiB
easy-search k-mer (100q x 195k CATH50)         16t       4.310s       8.050s        5.790s        0.74x      1.39x       1494 -> 1000 MiB
cluster (1,000 CATH50 domains, default)        1t        15.510s      5.570s        3.260s        4.76x      1.71x       861 -> 213 MiB
cluster (1,000 CATH50 domains, default)        16t       4.020s       1.520s        0.480s        8.38x      3.17x       863 -> 191 MiB
cluster (5,000 CATH50 domains, default)        16t       6.050s       4.720s        2.660s        2.27x      1.77x       871 -> 223 MiB
cluster (5,000 CATH50, --tmscore-threshold .5) 16t       5.780s       8.530s        6.480s        0.89x      1.32x       885 -> 227 MiB
```

### GPU Benchmarks (v0.1.0 -> v0.2.0 across Ada L40, Ada L4, and Ampere RTX A5000)

```text
Workload                                       GPU             Backend   v0.1.0 Time   v0.2.0 Time   Speedup   Host RAM (v0.1 -> v0.2)   Peak VRAM (v0.1 -> v0.2)
-----------------------------------------------------------------------------------------------------------------------------------------------------------------
easy-search ungapped (100q x 195k CATH50)      NVIDIA L4       CU13      15.160s       1.820s        8.33x     782 -> 627 MiB            4320 -> 520 MiB
easy-search ungapped (100q x 195k CATH50)      NVIDIA L4       CU12      15.160s       1.830s        8.28x     782 -> 627 MiB            4320 -> 520 MiB
easy-search ungapped (100q x 195k CATH50)      NVIDIA L40      CU13      14.930s       1.870s        7.98x     781 -> 607 MiB            4560 -> 760 MiB
easy-search ungapped (100q x 195k CATH50)      RTX A5000       CU13      19.730s       2.030s        9.72x     782 -> 628 MiB            4338 -> 538 MiB
easy-search fmt4 TM+LDDT+CIGAR (100q x 195k)   NVIDIA L4       CU13      15.530s       2.160s        7.19x     782 -> 627 MiB            4320 -> 536 MiB
easy-search fmt4 TM+LDDT+CIGAR (100q x 195k)   NVIDIA L40      CU13      15.020s       2.270s        6.62x     781 -> 607 MiB            4560 -> 776 MiB
easy-search fmt4 TM+LDDT+CIGAR (100q x 195k)   RTX A5000       CU13      19.990s       2.560s        7.81x     782 -> 628 MiB            4338 -> 554 MiB
cluster (1,000 CATH50 domains, --gpu 1)        NVIDIA L4       CU13      0.880s        0.550s        1.60x     197 -> 198 MiB            366 -> 222 MiB
cluster (1,000 CATH50 domains, --gpu 1)        RTX A5000       CU13      0.960s        0.660s        1.45x     197 -> 199 MiB            384 -> 244 MiB
cluster (5,000 CATH50 domains, --gpu 1)        NVIDIA L40      CU12      7.780s        2.940s        2.65x     352 -> 367 MiB            1064 -> 574 MiB
cluster (5,000 CATH50 domains, --gpu 1)        NVIDIA L4       CU13      9.940s        3.530s        2.82x     373 -> 387 MiB            824 -> 278 MiB
cluster (5,000 CATH50 domains, --gpu 1)        RTX A5000       CU13      10.290s       3.790s        2.72x     372 -> 388 MiB            842 -> 300 MiB
cluster (5,000 CATH50, --tmscore-threshold .5) NVIDIA L4       CU13      65.370s       6.740s        9.70x     373 -> 912 MiB            824 -> 724 MiB
cluster (5,000 CATH50, --tmscore-threshold .5) NVIDIA L40      CU13      64.560s       7.420s        8.70x     352 -> 891 MiB            1064 -> 960 MiB
cluster (5,000 CATH50, --tmscore-threshold .5) RTX A5000       CU13      84.810s       7.660s        11.07x    373 -> 913 MiB            842 -> 742 MiB
```

All CUDA 13, CUDA 12, `--device auto`, and CPU fallback runs produce **100% byte-identical** outputs across all three GPU architectures (including full `--format-mode 4` Kabsch TM-score, C-alpha LDDT, and CIGAR alignment strings).

---

## Parity & Determinism Verification

```text
Check                                           Metric                                      Result
-----------------------------------------------------------------------------------------------------------------
3Di encoding vs stock createdb (18 PDB chains)  AA & 3Di exact residue identity             2860 / 2860 (100.00%)
DB interoperability                             Stock search on foldseek-fast createdb      Pass (167 alignments)
easy-search (100x100 CATH50, --alignment-type 2) Sig-hit recall / bits r / qtm r / lddt r   100.0% / 0.994 / 0.982 / 0.989
easy-search (100x100 CATH50, --alignment-type 0) Sig-hit recall / bits r / qtm r / lddt r   100.0% / 0.978 / 0.969 / 0.979
easy-search k-mer (100q x 20k CATH50)           Top-1 sig recall / log10(E) r / qtm r / lddt 97.6% / 0.948 / 0.980 / 0.979
easy-search ungapped (50q x 20k CATH50)         Top-1 sig recall / qtm r / lddt r           97.9% / 0.976 / 0.980
easy-cluster (180 crystal PDB chains)           Clusters / ARI / NMI                        7 vs 7 / 1.000 / 1.000
cluster (1,000 CATH50 domains, default)         Clusters / NMI / ARI                        570 vs 538 / 0.938 / 0.448*
cluster (1,000 CATH50, --tmscore-threshold 0.5) NMI                                         0.961
Thread determinism                              taskset -c 0 == 1t == 16t MD5               100% byte-exact
Backend determinism (100q x 195k CATH50)        CPU == GPU (CU13) == GPU (CU12) MD5         100% byte-exact
```

### Known Limitations & Honest Caveats

- **Small / k-mer CPU speedups (`1.2x`–`3.3x`)**: Stock Foldseek's C++ k-mer prefilter and PDB reader are already heavily SIMD-tuned; `foldseek-fast` achieves `1.2x`–`3.3x` speedup on CPU (with `~1.7x`–`2.5x` lower RAM on k-mer search and clustering) and scales to `5.5x` on full-database GPU ungapped search (`195k` targets), where the warp-cooperative CUDA 3Di prefilter and GPU SW batch kernels dominate runtime.
- **Dense fold-cloud clustering (`*`)**: On `1,000` CATH50 domains under default `-e 10` without a TM-score threshold, greedy Set-Cover hub selection inside a dense ~130-member Ig-fold cloud (`2.60.40.10`) partitions hubs differently from stock Foldseek (`NMI = 0.938`, `ARI = 0.448`). Adding `--tmscore-threshold 0.5` raises `NMI` to `0.961`; on well-separated crystal structures (`180` chains), clustering achieves `ARI = 1.000`, `NMI = 1.000`.
- **E-value calibration on twilight hits**: `foldseek-fast` uses a Karlin-Altschul EVD calibration rather than Foldseek's per-query neural Gumbel predictor; top-1 significant hit recall (`E <= 1e-3`) is `97.6%`–`100%`, while marginal twilight hits (`E` near `1`–`10`) can differ in count.
- **Unsupported modules**: Multimer search (`easy-multimersearch`, `multimersearch`), reciprocal best hits (`easy-rbh`), and ProstT5 sequence-to-3Di prediction are not implemented in v0.1.0 and fail closed with `rc=1`.

---

## Building from Source

### CPU Binary (Pure Rust + C AVX-512 / AVX2)

```bash
cargo build --release --offline
cargo test --offline
```

The release binary links dynamically only against `libc`, `libm`, and `libgcc_s`.

### Optional Dual CUDA 13 / CUDA 12 Shims

```bash
./tools/build_cuda.sh target/cuda_libs
```

Place `libfoldseek_fast_cuda.so` and `libfoldseek_fast_cuda_cu12.so` alongside the binary in `../lib/` (or point `FOLDSEEK_FAST_CUDA_LIB` to either `.so`). Both shims dynamically open `libcuda.so.1` at runtime and link only against `libc.so.6`.
