# vsearch-fast

Clean-room pure-Rust, runtime-dispatched AVX-512 / AVX2 / SSE2 / scalar SIMD, Rayon multi-threaded, zero-dependency (`zlib-rs`) drop-in acceleration of **VSEARCH 2.21.1** (`Rognes et al., PeerJ 2016`). **Current version: `0.2.0`.**

## Highlights

- **Drop-in VSEARCH 2.21.1 CLI compatibility** across dereplication, sorting, FASTQ QC/filtering/merging/statistics/conversion, exact search, global alignment search, and greedy centroid clustering.
- **Zero external runtime dependencies**: single ~1.2 MB stripped binary linking only `libc`, `libm`, and `libgcc_s` (built-in `zlib-rs` gzip decompression with automatic `1f 8b` magic detection and stdin `-` support).
- **Deterministic multi-threading**: `1t == 16t` byte-exact MD5 output across every implemented mode.
- **Fail-closed safety**: unimplemented VSEARCH commands (such as `--uchime_denovo`, `--uchime_ref`, `--sff_convert`, `--orient`, `--sintax`, `--cluster_unoise`, `--allpairs_global`) and malformed/truncated FASTA/FASTQ inputs exit immediately with a clear error message and non-zero exit code.

## Implemented Subcommands

- **Dereplication, Rereplication & Sorting**: `--derep_fulllength`, `--derep_prefix`, `--fastx_uniques`, `--rereplicate`, `--sortbylength`, `--sortbysize`
- **FASTQ QC, Filtering, Merging & Conversion**: `--fastq_filter`, `--fastx_filter`, `--fastq_mergepairs` (`--reverse`), `--fastq_stats`, `--fastx_revcomp`, `--fastx_subsample`
- **K-mer Indexing, Global Search & Greedy Clustering**: `--search_exact`, `--usearch_global`, `--cluster_fast`, `--cluster_size`, `--cluster_smallmem` (`--usersort`)

## Key Engineering Techniques

- **Zero-copy `mmap` + parallel chunked FASTA/FASTQ parsing** using `memchr` record boundary scanning and zero per-record heap allocations.
- **Runtime-dispatched SIMD kernels** (AVX-512BW / AVX2 / SSE2 / scalar) for DNA uppercase+`U->T` normalization, IUPAC reverse complement, `N` counting, and early-exit bounded mismatch scoring.
- **Parallel sharded dereplication** (64 lock-free FxHash shards) and `O(U log U)` parallel lexicographical prefix-trie stack reduction for `--derep_prefix`.
- **L1-resident Bayesian posterior quality LUTs** (`64 x 64` precomputed Edgar & Flyvbjerg tables) with SIMD overlap mismatch filtering for `--fastq_mergepairs`.
- **CSR inverted k-mer index** (`wordlength` 3–15, default 8) with sparse-reset voting, exact-match hash fast-paths, ungapped optimality certificates, two-tier branchless adaptive banded affine-gap Needleman-Wunsch with full-DP fallback, division-free DUST masking, and deterministic fixed-batch parallel greedy clustering.

## What's New in v0.2.0

- **Zero compiler/clippy warnings**: clean `cargo clippy --all-targets -- -D warnings` (replaced uninitialized buffer `set_len` with safe `spare_capacity_mut` writes).
- **Two-tier branchless adaptive banded NW** (`tight_band` -> `wide_band` -> full DP fallback) with sentinel padding, reusable `ops_rev` traceback buffer, and no per-alignment traceback zero-fill.
- **Division-free DUST scoring** and **zero-copy normalized DNA equality** fast paths for `--derep_fulllength`.
- **1.7x–2.5x faster clustering and global search vs v0.1.0** on realistic 250 bp amplicon fixtures with **100% bit-exact SHA-256 parity** (`v0.1.0 == v0.2.0` and `1t == 16t`).

## CPU Benchmarks vs Stock VSEARCH 2.21.1 (v0.2.0)

Measured on an x86-64 AMD EPYC Linux workstation (`median of 3` runs via `/usr/bin/time -v`, matched `--threads 1` and `--threads 16`, 500,000 synthetic 250 bp amplicon reads for dereplication, 50,000 reads vs 1,000 OTUs at 97% identity for search and clustering):

| Workload | Stock 1t | Fast 1t | Speedup (1t) | Stock 16t | Fast 16t | Speedup (16t) | Peak RSS (Stock -> Fast) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `derep_fulllength` (500k FA) | 0.752s | 0.399s | **1.88x** | 0.747s | 0.222s | **3.36x** | 24.0 MB -> 154.0 MB |
| `cluster_fast` (50k @ 97%) | 12.978s | 9.103s | **1.43x** | 2.206s | 1.521s | **1.45x** | 71.0 MB -> 108.0 MB |
| `cluster_size` (50k @ 97%) | 15.552s | 9.085s | **1.71x** | 2.971s | 1.324s | **2.24x** | 72.0 MB -> 108.0 MB |
| `usearch_global` (50k vs 1k, 97%) | 11.235s | 1.924s | **5.84x** | 0.866s | 0.193s | **4.49x** | 6.0 MB -> 34.0 MB |

## Parity Verification

Verified head-to-head against stock VSEARCH 2.21.1 on synthetic 16S amplicon fixtures (1,000 sequences / 500 paired-end reads / 80 OTUs):

- **Byte-exact MD5 parity** with stock VSEARCH: `--derep_fulllength` (plus & both strands, plain & `.gz`), `--rereplicate`, `--sortbylength`, `--sortbysize`, `--fastq_filter` (passed FASTA/FASTQ & discarded FASTQ), `--fastq_mergepairs` (merged FASTA/FASTQ & unmerged fwd/rev FASTQ), `--fastx_revcomp`, `--search_exact` (`--strand both`), and `--usearch_global` (`--iddef 0..4`, `blast6out`, `uc`, `otutabout`, 13-field `userout`).
- **Exact sequence & abundance / near-exact cluster parity**: `--derep_prefix` (100% identical unique sequences and summed abundances), `--fastx_uniques` (byte-exact FASTA/UC; FASTQ consensus quality within +/-1 Phred), `--cluster_fast`, `--cluster_size`, `--cluster_smallmem` (99.4%–99.8% identical UC/centroid lines with identical cluster totals).
- **100% `1t == 16t` byte-exact determinism** verified across all implemented modes.

## Build from Source

```bash
cargo build --release
./target/release/vsearch-fast --help
cargo test --release
```

## License

Dual-licensed / GPL-3.0-or-later (see `LICENSE`).
