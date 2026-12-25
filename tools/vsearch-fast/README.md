# vsearch-fast

Clean-room pure-Rust, runtime-dispatched AVX-512 / AVX2 / SSE2 / scalar SIMD, Rayon multi-threaded, zero-dependency (`zlib-rs`) drop-in acceleration of **VSEARCH 2.21.1** (`Rognes et al., PeerJ 2016`). **Current version: `0.3.0`.**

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

## What's New in v0.3.0

- **Exact `rem_pairs` upper-bound DUST pruning** with sparse counter reset and reusable `DustWorkspace` (`--qmask dust` / `--dbmask dust` are VSEARCH defaults), cutting `usearch_global` CPU time by ~40% and `cluster_fast` CPU time by ~12% with 100% bit-exact output.
- **L2-resident intra-batch inverted list (`intra_head`)** for deterministic greedy clustering Phase B reconciliation (for `wordlength <= 10`) and pre-reserved `postings` buckets (`k <= 8`, `n >= 10,000`), removing shared-`postings` cache-line bouncing and allocator churn at 8t–16t.
- **Cached CPU SIMD feature dispatch** (`AtomicU8`), **first-32-byte early-exit mismatch check** in `count_mismatches_bounded`, **already-normalized DNA fast-hash path** and **intrusive hash-chain buckets** (zero per-unique `Vec` allocations) in `derep_fulllength`.
- **Lower FASTQ memory footprint & streaming batching** (`MACRO_BATCH = 8,192`, plain-header fast path, lazy reverse-quality indexing in `fastq_mergepairs`, zero-copy `db_norm` reuse in `usearch_global` when `--dbmask none`, batched 512 KiB `blast6out` writer).
- **100% bit-exact SHA-256 parity** (`v0.2.0 == v0.3.0` and `1t == 8t == 16t`).

## What's New in v0.2.0

- **Zero compiler/clippy warnings**: clean `cargo clippy --all-targets -- -D warnings` (replaced uninitialized buffer `set_len` with safe `spare_capacity_mut` writes).
- **Two-tier branchless adaptive banded NW** (`tight_band` -> `wide_band` -> full DP fallback) with sentinel padding, reusable `ops_rev` traceback buffer, and no per-alignment traceback zero-fill.
- **Division-free DUST scoring** and **zero-copy normalized DNA equality** fast paths for `--derep_fulllength`.
- **1.7x–2.5x faster clustering and global search vs v0.1.0** on realistic 250 bp amplicon fixtures with **100% bit-exact SHA-256 parity** (`v0.1.0 == v0.2.0` and `1t == 16t`).

## CPU Benchmarks vs Stock VSEARCH 2.21.1 (v0.3.0)

Measured on an x86-64 AMD EPYC Linux workstation (`median of 3` runs via `/usr/bin/time -v`, matched `--threads 1`, `8`, and `16`; synthetic 250 bp amplicon fixtures: 250k reads for `derep_fulllength`, 50k reads vs 1k OTUs at 97% identity for `cluster_fast` and `usearch_global`, 100k paired-end 2x180 bp FASTQ reads for `fastq_mergepairs` and `fastq_filter`):

| Workload | Stock 1t | v0.2.0 1t | v0.3.0 1t | Speedup (vs Stock) | Stock 8t | v0.2.0 8t | v0.3.0 8t | Stock 16t | v0.2.0 16t | v0.3.0 16t | Speedup 16t (vs Stock) | Peak RSS (Stock -> v0.3.0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `derep_fulllength` (250k FA) | 0.560s | 0.460s | 0.420s | **1.33x** | 0.670s | 0.350s | 0.270s | 0.730s | 0.280s | 0.290s | **2.52x** | 42.8 MB -> 85.0 MB |
| `cluster_fast` (50k @ 97%) | 11.780s | 6.510s | 5.730s | **2.06x** | 2.710s | 1.830s | 1.610s | 2.220s | 1.490s | 1.310s | **1.69x** | 70.0 MB -> 105.0 MB |
| `fastq_mergepairs` (100k PE) | 1.740s | 1.110s | 1.440s | **1.21x** | 1.050s | 0.760s | 0.690s | 1.040s | 1.030s | 0.850s | **1.22x** | 30.0 MB -> 81.4 MB |
| `fastq_filter` (100k SE) | 0.940s | 0.730s | 0.620s | **1.52x** | 1.130s | 0.550s | 0.650s | 1.010s | 0.540s | 0.720s | **1.40x** | 3.0 MB -> 37.0 MB |
| `usearch_global` (50k vs 1k) | 10.830s | 1.370s | 0.890s | **12.17x** | 1.470s | 0.210s | 0.160s | 0.790s | 0.150s | 0.110s | **7.18x** | 17.0 MB -> 27.0 MB |

Note: `derep_fulllength`, `fastq_filter`, and `fastq_mergepairs` wall times include local filesystem output writes (for example, `fastq_filter` user CPU time is ~0.01–0.06 s).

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
