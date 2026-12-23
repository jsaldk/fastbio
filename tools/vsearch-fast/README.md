# vsearch-fast

Clean-room pure-Rust, runtime-dispatched AVX-512 / AVX2 / SSE2 / scalar SIMD, Rayon multi-threaded, zero-dependency (`zlib-rs`) drop-in acceleration of **VSEARCH 2.21.1** (`Rognes et al., PeerJ 2016`).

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
- **CSR inverted k-mer index** (`wordlength` 3–15, default 8) with sparse-reset voting, exact-match hash fast-paths, ungapped optimality certificates, adaptive banded affine-gap Needleman-Wunsch with full-DP fallback, and deterministic fixed-batch parallel greedy clustering.

## CPU Benchmarks vs Stock VSEARCH 2.21.1

Measured on an x86-64 AMD EPYC 7452 Linux workstation (`median of 3` runs via `/usr/bin/time -v`, matched `--threads 1` and `--threads 16`, 500,000 synthetic 250 bp amplicon reads / read pairs for derep/sort/FASTQ workloads, 50,000 queries vs 1,000 OTUs for search and 97% clustering):

| Workload | Stock 1t | Fast 1t | Speedup (1t) | Stock 16t | Fast 16t | Speedup (16t) | Peak RSS (Stock -> Fast) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fastx_uniques` (500k FQ) | 6.123s | 0.581s | **10.5x** | 6.158s | 0.160s | **38.5x** | 4.0 MB -> 197.0 MB |
| `fastq_filter` (500k FQ, compute) | 2.073s* | — | — | 2.073s | 0.112s | **18.5x** | 3.0 MB -> 197.0 MB |
| `fastq_stats` (500k FQ) | 2.349s | 0.683s | **3.4x** | 2.232s | 0.133s | **16.8x** | 4.0 MB -> 178.0 MB |
| `derep_prefix` (500k FA) | 1.699s | 0.401s | **4.2x** | 1.853s | 0.138s | **13.4x** | 221.5 MB -> 149.0 MB |
| `sortbylength` (500k FA, compute) | 1.327s* | — | — | 1.327s | 0.155s | **8.6x** | 159.0 MB -> 161.0 MB |
| `sortbysize` (500k FA, compute) | 1.191s* | — | — | 1.191s | 0.138s | **8.6x** | 155.0 MB -> 167.0 MB |
| `search_exact` (50k vs 1k, both) | 5.140s | 0.082s | **62.8x** | 0.442s | 0.054s | **8.1x** | 3.0 MB -> 17.0 MB |
| `usearch_global` (50k vs 1k, 97%) | 9.964s | 0.572s | **17.4x** | 0.767s | 0.111s | **6.9x** | 16.0 MB -> 26.0 MB |
| `derep_fulllength` (500k FA) | 0.801s | 0.362s | **2.2x** | 0.773s | 0.130s | **6.0x** | 8.0 MB -> 147.0 MB |
| `fastx_revcomp` (500k FQ, compute) | 0.610s* | — | — | 0.610s | 0.105s | **5.8x** | 3.0 MB -> 197.0 MB |
| `cluster_fast` (50k @ 97%) | 9.758s | 1.455s | **6.7x** | 2.477s | 0.587s | **4.2x** | 68.0 MB -> 83.0 MB |
| `cluster_size` (50k @ 97%) | 11.066s | 1.563s | **7.1x** | 2.186s | 0.546s | **4.0x** | 77.0 MB -> 81.0 MB |
| `rereplicate` (500k out, compute) | 0.269s* | — | — | 0.269s | 0.067s | **4.0x** | 3.0 MB -> 50.0 MB |
| `fastq_mergepairs` (500k pairs, compute) | 1.042s* | — | — | 1.042s | 0.455s | **2.3x** | 27.0 MB -> 379.8 MB |
| `derep_fulllength` (500k `.fa.gz`) | 1.412s | 0.885s | **1.6x** | 1.395s | 0.655s | **2.1x** | 8.0 MB -> 171.0 MB |

*\*Compute-pure rows direct 135–300 MB output streams to `/dev/null` to isolate CPU throughput from disk writeback latency; full file-to-file runs on slow shared local storage remain 1.1x–1.4x faster due to the shared disk write ceiling.*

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
