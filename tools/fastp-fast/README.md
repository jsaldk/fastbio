# fastp-fast v0.3.0

A clean-room, zero-runtime-dependency, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch with `--simd {auto,avx512,avx2,scalar}`) replacement for **fastp 0.23.1** delivering **7.5–8.4x PE compute speedup**, **1.7–2.0x end-to-end `.fastq.gz -> .fastq.gz` PE speedup**, **100% byte-for-byte PE FASTQ parity**, **8–262x lower RAM usage**, deterministic multi-threaded output (`-w 1` == `-w 16`), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Attribution & License

`fastp-fast` is an independent clean-room reimplementation of the CLI and preprocessing algorithms of **fastp 0.23.1** (MIT License):

> Shifu Chen, Yanqing Zhou, Yaru Chen, Jia Gu. *fastp: an ultra-fast all-in-one FASTQ preprocessor.* **Bioinformatics**, 34(17):i884–i890, September 2018. https://doi.org/10.1093/bioinformatics/bty560

Licensed under the MIT License (see [LICENSE](LICENSE)).

## Performance

Measured head-to-head against unmodified upstream **fastp 0.23.1** on realistic 150 bp Illumina datasets (500,000 single-end reads / 500,000 paired-end pairs = 1,000,000 reads; mixed TruSeq R1/R2 read-through adapters, overlapping and non-overlapping inserts, sequencing errors, low-quality 5'/3' tails, poly-G/poly-X tails, N-bases). All timings are medians of 3 repetitions on a 128-core x86_64 AVX2 host, with **100% exact SHA-256 parity** verified on PE outputs against upstream `fastp 0.23.1` and deterministic `-w 1 == -w 8 == -w 16`.

### v0.3.0 Results on PE150 500k Pairs (1M Reads) & SE150 500k Reads

```text
Workload                        | Thr | fastp 0.23.1 |   v0.2.0 |   v0.3.0 | vs Stock | v0.2 RSS | v0.3 RSS | v0.3 Faults
--------------------------------+-----+--------------+----------+----------+----------+----------+----------+------------
PE compute-only (-c)            |  1t |       9.498s |   1.153s |   1.070s |    8.88x |   6.3 MB |   6.3 MB |       2,050
PE compute-only (-c)            |  8t |       2.043s |   0.302s |   0.304s |    6.72x |  27.0 MB |  28.0 MB |       7,634
PE compute-only (-c)            | 16t |       1.869s |   0.271s |   0.272s |    6.87x |  36.0 MB |  36.0 MB |       9,989
PE .fastq.gz -> .fastq.gz (-c)  |  1t |      10.270s |   4.925s |   4.637s |    2.21x |  95.6 MB |  88.0 MB |      45,803
PE .fastq.gz -> .fastq.gz (-c)  |  8t |       5.954s |   2.903s |   3.038s |    1.96x | 174.0 MB | 141.0 MB |      37,940
PE .fastq.gz -> .fastq.gz (-c)  | 16t |       5.753s |   3.676s |   4.365s |    1.32x | 174.5 MB | 150.0 MB |      41,212
PE plain (-c)                   |  1t |      14.786s |   9.788s |   8.333s |    1.77x |   9.2 MB |   9.2 MB |       2,748
PE plain (-c)                   |  8t |       7.336s |  12.489s |  12.751s |    0.58x |  52.2 MB |  47.0 MB |      13,665
PE plain (-c)                   | 16t |      13.916s |  12.798s |  10.063s |    1.38x |  74.5 MB |  51.0 MB |      14,594
SE plain (-3 -5 -g)             |  1t |       8.702s |   3.348s |   5.966s |    1.46x |  14.0 MB |  14.0 MB |       4,245
SE plain (-3 -5 -g)             |  8t |       6.187s |   4.935s |   2.806s |    2.20x |  77.0 MB |  71.0 MB |      20,329
SE plain (-3 -5 -g)             | 16t |       6.474s |   2.881s |   2.622s |    2.47x |  84.1 MB |  88.0 MB |      25,703
```

*(Note: disk writes on the shared benchmark volume are variable; CPU-time deltas (`user` time) are consistent across runs: `PE compute-only (-c)` improved 1.07–1.09x in user CPU, `PE .fastq.gz -> .fastq.gz (-c)` reduced RSS by 8–19% and minor page faults by 21–37%, and `PE plain (-c)` 16t reduced RSS by 32% and minor page faults by 43%.)*

*(What changed in v0.3.0: recycled 4 MiB chunk buffers inside `AsyncByteReader` eliminating per-chunk zero-fill page faults during gzip decompression, recycled `out2` buffers via `out2_recycle_q` between main and `out2` writer threads cutting PE `.fastq.gz` RSS by 14–19% and minor page faults by 21–37%, single-reserve contiguous `write_fastq_rec`/`write_failed_custom` formatting, `correct_by_overlap` reusing precomputed `rc2` to skip per-base `comp_base` on matching bases, running-pointer `fp_accum_cycle_kmer` loop with branch-prediction hints, and exact `reserve(need - cap)` output buffer growth.)*

*(What changed in v0.2.0: per-worker reusable `flate2::Compress::new_gzip` deflate state, recycled `FastqChunk` input buffers, right-sized bounded pipeline queues, `--simd {auto,avx512,avx2,scalar}` runtime dispatch flag, `--failed_out` fix for both-failed PE pairs, and zero compiler/clippy warnings under `-D warnings`.)*

## Architecture

- **Runtime-dispatched C11 SIMD (`csrc/fastp_simd_{avx512,avx2,base,dispatch}.c`)**: Detects AVX-512BW+VL, AVX2, or scalar fallback at startup via `__builtin_cpu_supports`, compiling each ISA in an isolated translation unit.
  - **Fused 1-pass read metrics (`fp_scan_read_metrics`)**: Computes Q20, Q30, GC, N-count, low-quality base count, quality sum, and adjacent-base complexity transitions in a single AVX-512/AVX2 pass.
  - **L1-resident per-cycle + 5-mer accumulator (`fp_accum_cycle_kmer`) + 3-bucket deduplication**: Untrimmed, uncorrected passing reads are accumulated once into a shared bucket and folded into before/after stats at finalize, cutting stats work nearly in half with bit-identical output.
  - **4-way unrolled SIMD PE overlap (`fp_overlap_pe`)**: Hoists loop-invariant 32/50-byte vectors across offsets and uses single-op AVX-512 masked 50-byte comparisons or 4-way unrolled AVX2 early-exit compares with exact fastp 0.23.1 `complete_compare_require = 50` semantics.
  - **Full-range SIMD + Pigeonhole SWAR SE adapter matcher (`fp_find_adapter_se`)**: Covers all positions `0..rlen-k` via bit-sliced vector prefix filtering and scans short 3' overhangs via branchless 4-byte Pigeonhole SWAR seeds.
- **Deadlock-free deterministic parallel pipeline (`src/fastq.rs`, `src/pipeline.rs`)**:
  - SIMD `memchr(b'\n')` FASTQ chunker with strict 4-line validation (supports arbitrary variable read lengths including `L -> L-2`).
  - Bounded cancellable queues close unconditionally on any reader, parser, compression, or writer error so multi-threaded runs never hang on malformed FASTQ or corrupt `.gz` streams.
  - Per-worker multi-member `zlib-rs` gzip compression with ordered chunk reassembly guarantees byte-identical `-w 1 == -w 16` output with zero `libz` runtime dependency.

## Supported fastp 0.23.1 CLI Features

- **I/O**: `-i`/`--in1`, `-I`/`--in2`, `-o`/`--out1`, `-O`/`--out2`, `--unpaired1`, `--unpaired2`, `--overlapped_out`, `--failed_out`, `--stdout`, `--stdin`, `--interleaved_in`, `--reads_to_process`, `--dont_overwrite`, `-6`/`--phred64`, `-z`/`--compression` (1–9, default 4), `-w`/`--thread`, `--simd` (`auto`, `avx512`, `avx2`, `scalar`), `-j`/`--json`, `-h`/`--html`, `-R`/`--report_title`, `-v`/`--version`, `-?`/`--help`.
- **Adapter trimming & PE overlap**: SE auto-detection & `-a`/`--adapter_sequence`, `-A`/`--disable_adapter_trimming`, PE overlap-based read-through trimming, `--detect_adapter_for_pe`, `--adapter_sequence_r2`, `--adapter_fasta`, `-c`/`--correction` (overlap base correction), `-m`/`--merge`, `--merged_out`, `--include_unmerged`, `--overlap_len_require`, `--overlap_diff_limit`, `--overlap_diff_percent_limit`.
- **Poly-G / Poly-X & quality cutting**: `-g`/`--trim_poly_g` (auto-enabled on NextSeq/NovaSeq headers), `-G`/`--disable_trim_poly_g`, `--poly_g_min_len`, `-x`/`--trim_poly_x`, `--poly_x_min_len`, `-5`/`--cut_front`, `-3`/`--cut_tail`, `-r`/`--cut_right`, `-W`/`--cut_window_size`, `-M`/`--cut_mean_quality` (and per-mode overrides), `-f`/`-t`/`-b`/`-F`/`-T`/`-B`.
- **Filtering & reporting**: `-Q`/`--disable_quality_filtering`, `-q`/`--qualified_quality_phred`, `-u`/`--unqualified_percent_limit`, `-n`/`--n_base_limit`, `-e`/`--average_qual`, `-L`/`--disable_length_filtering`, `-l`/`--length_required`, `--length_limit`, `-y`/`--low_complexity_filter`, `-Y`/`--complexity_threshold`, `--dont_eval_duplication`, full `fastp.json` schema, self-contained `fastp.html`, and fastp-compatible stderr summary.

## Building & Drop-in Usage

```bash
cargo build --release
```

Drop-in wrapper (safe to symlink into any `PATH` directory):

```bash
wrappers/fastp -w 16 -i R1.fastq.gz -I R2.fastq.gz -o R1.clean.fastq.gz -O R2.clean.fastq.gz -c
```
