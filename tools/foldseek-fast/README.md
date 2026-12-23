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
  - Supports `--format-mode 0|4` and standard `--format-output` columns (`query`, `target`, `fident`, `pident`, `alnlen`, `mismatch`, `gapopen`, `qstart`, `qend`, `tstart`, `tend`, `evalue`, `bits`, `alntmscore`, `qtmscore`, `ttmscore`, `lddt`, `qcov`, `tcov`, `qlen`, `tlen`, `cigar`, `qaln`, `taln`, `prob`, etc.).
- **Structure clustering (`easy-cluster`, `cluster`)**: Greedy set-cover (`--cluster-mode 0`), connected component (`1`), and greedy length-sorted (`2`) clustering with `--tmscore-threshold`, `--lddt-threshold`, `-c`, `--cov-mode`, and `--min-seq-id`, producing standard `<prefix>_cluster.tsv`, `<prefix>_rep_seq.fasta`, and `<prefix>_all_seqs.fasta`.
- **Portable Dual CUDA 13 / CUDA 12 GPU acceleration**: Runtime `dlopen` of `libfoldseek_fast_cuda.so` (CUDA 13, `sm_75`..`sm_120`) or `libfoldseek_fast_cuda_cu12.so` (CUDA 12, `sm_75`..`sm_90`) via the NVIDIA driver API (`libcuda.so.1`) with automatic CPU fallback. Selectable via `--gpu 0|1` or `--device auto|cpu|gpu`.
- **Byte-exact determinism & fail-closed behavior**: Identical output across `1` to `N` CPU threads and across CPU, CUDA 13, and CUDA 12 backends. Unsupported Foldseek subcommands (e.g. `easy-multimersearch`, `multimersearch`, `easy-rbh`) and invalid flags exit immediately with `rc=1` and a clear error message.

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

## Benchmarks

All timings are **median of 3 runs** against stock Foldseek (`24020d257933c362dd1c22fd64cf478f89d5efc6`) on public PDB / CATH50 domain datasets.

### CPU Benchmarks (AMD EPYC 7452, AVX2)

```text
Workload                                       Threads   Stock Time   Fast Time   Speedup   Stock RAM   Fast RAM
----------------------------------------------------------------------------------------------------------------
createdb (180 PDB/PDB.gz chains)               1t        0.260s       0.213s      1.22x     4 MiB       4 MiB
createdb (180 PDB/PDB.gz chains)               16t       0.087s       0.061s      1.43x     18 MiB      15 MiB
easy-search k-mer (100q x 20k CATH50)          1t        32.752s      12.987s     2.52x     894 MiB     526 MiB
easy-search k-mer (100q x 20k CATH50)          16t       4.772s       1.872s      2.55x     1036 MiB    519 MiB
easy-search ungapped (50q x 20k CATH50)        16t       3.238s       0.969s      3.34x     220 MiB     87 MiB
cluster (1,000 CATH50 domains, default)        1t        16.676s      8.972s      1.86x     860 MiB     456 MiB
cluster (1,000 CATH50 domains, default)        16t       4.018s       1.721s      2.33x     859 MiB     429 MiB
```

### GPU Benchmarks (NVIDIA RTX A5000 24 GiB, 8 host threads, `--prefilter-mode 1`)

```text
Workload                                       Backend           Stock CPU 8t   Fast Time   Speedup   Host RAM (S->F)   Peak VRAM
---------------------------------------------------------------------------------------------------------------------------------
easy-search ungapped (100q x 20k CATH50)       CPU 8t (AVX2)     13.260s        8.546s      1.55x     137 -> 88 MiB     -
easy-search ungapped (100q x 20k CATH50)       GPU CUDA 13       13.260s        6.672s      1.99x     137 -> 248 MiB    ~0.5 GiB
easy-search ungapped (100q x 20k CATH50)       GPU CUDA 12       13.260s        6.636s      2.00x     137 -> 249 MiB    ~0.5 GiB
easy-search ungapped (500q x 20k CATH50)       GPU CUDA 13       67.265s        35.277s     1.91x     159 -> 289 MiB    ~0.5 GiB
easy-search ungapped (100q x 195,223 CATH50)   CPU 8t (AVX2)     48.54s         22.32s      2.17x     359 -> 782 MiB    -
easy-search ungapped (100q x 195,223 CATH50)   GPU CUDA 13       48.54s         8.84s       5.49x     359 -> 782 MiB    4.24 GiB
easy-search ungapped (100q x 195,223 CATH50)   GPU CUDA 12       48.54s         8.77s       5.53x     359 -> 782 MiB    4.24 GiB
```

Note: On the RTX A5000 test system, the upstream CUDA 13.1 `foldseek-gpu` binary failed with `CUDA error: named symbol not found (libmarv/src/blosum.cu:114)`, so GPU comparisons above are reported against stock Foldseek CPU (8 threads) on the identical machine. Both `foldseek-fast` CUDA 13 and CUDA 12 shims ran cleanly with byte-exact CPU parity.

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
