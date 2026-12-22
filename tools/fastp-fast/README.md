# fastp-fast

A clean-room, zero-dependency, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) replacement for **fastp 0.23.1** delivering **5.2–8.0x matched-thread compute speedup** (**3.84x** end-to-end 16-thread `.fastq.gz -> .fastq.gz` PE speedup), **100% byte-for-byte FASTQ & JSON stats parity**, **6–216x lower RAM usage** (6–10 MB at 1t vs 1.3–1.6 GB upstream), deterministic multi-threaded output (`-w 1` == `-w 16`), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Attribution & License

`fastp-fast` is an independent clean-room reimplementation of the CLI and preprocessing algorithms of **fastp 0.23.1** (MIT License):

> Shifu Chen, Yanqing Zhou, Yaru Chen, Jia Gu. *fastp: an ultra-fast all-in-one FASTQ preprocessor.* **Bioinformatics**, 34(17):i884–i890, September 2018. https://doi.org/10.1093/bioinformatics/bty560

Licensed under the MIT License (see [LICENSE](LICENSE)).

## Performance

Measured head-to-head against unmodified upstream **fastp 0.23.1** on realistic 150 bp Illumina datasets (500,000 single-end reads / 500,000 paired-end pairs = 1,000,000 reads; mixed TruSeq R1/R2 read-through adapters, overlapping and non-overlapping inserts, sequencing errors, low-quality 5'/3' tails, poly-G/poly-X tails, N-bases, and low-complexity sequences). All timings are medians of 5 interleaved repetitions on a 128-core x86_64 AVX2 host, with **100% exact MD5 parity** verified on every workload and deterministic `-w 1 == -w 16`.

### Compute & QC Pipeline Throughput (500k SE / 1M PE reads)

```text
Workload                                | Thr | fastp 0.23.1 | fastp-fast | Speedup |  Orig RSS | Fast RSS | Parity
----------------------------------------+-----+--------------+------------+---------+-----------+----------+-------
SE compute-only (-a -3 -5 -g)           |  1t |       3.695s |     0.547s |   6.75x | 1297.1 MB |   6.0 MB | EXACT
SE compute-only (-a -3 -5 -g)           | 16t |       1.771s |     0.220s |   8.04x | 1135.1 MB |  25.4 MB | EXACT
PE compute-only (-c)                    |  1t |       6.606s |     1.275s |   5.18x | 1640.1 MB |   7.8 MB | EXACT
PE compute-only (-c)                    | 16t |       1.955s |     0.360s |   5.42x | 1275.2 MB |  41.9 MB | EXACT
```

At 16 threads, `fastp-fast` processes **2.78M paired-end reads/sec (167M reads/min)** and **2.27M single-end reads/sec** while using **30–216x less RAM** than upstream fastp 0.23.1.

### End-to-End File-to-File & Compressed `.fastq.gz` I/O (500k SE / 1M PE reads)

```text
Workload                                | Thr | fastp 0.23.1 | fastp-fast | Speedup |  Orig RSS | Fast RSS | Parity
----------------------------------------+-----+--------------+------------+---------+-----------+----------+-------
SE plain 500k (-a -3 -5 -g)             |  1t |       4.217s |     1.689s |   2.50x | 1300.1 MB |   8.0 MB | EXACT
SE plain 500k (-a -3 -5 -g)             | 16t |       2.922s |     1.773s |   1.65x | 1184.4 MB |  79.9 MB | EXACT
SE .fastq.gz -> .fastq.gz 500k (-a -g)  |  1t |       4.295s |     3.736s |   1.15x | 1289.1 MB |  64.5 MB | EXACT
SE .fastq.gz -> .fastq.gz 500k (-a -g)  | 16t |       3.386s |     1.453s |   2.33x | 1259.7 MB | 120.0 MB | EXACT
PE plain 500k pairs (-c)                |  1t |       9.189s |     2.767s |   3.32x | 1650.9 MB |  10.2 MB | EXACT
PE plain 500k pairs (-c)                | 16t |       5.404s |     4.949s |   1.09x | 1386.2 MB |  93.7 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k (-c)     |  1t |       8.193s |     3.975s |   2.06x | 1639.2 MB |  99.3 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k (-c)     | 16t |       4.170s |     1.085s |   3.84x | 1545.9 MB | 242.7 MB | EXACT
PE merge 500k pairs (-m -c)             | 16t |       5.053s |     3.299s |   1.53x | 1624.1 MB |  72.9 MB | EXACT
```

*(Note: plain-text 16t file-to-file runs are bounded by local disk writeback of 160–330 MB uncompressed FASTQ; `.fastq.gz` output uses parallel RFC 1952 multi-member gzip via pure-Rust `zlib-rs` at the requested `-z` compression level, scaling cleanly across cores with concurrent R1/R2 decompression and separate R1/R2 writer threads.)*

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

- **I/O**: `-i`/`--in1`, `-I`/`--in2`, `-o`/`--out1`, `-O`/`--out2`, `--unpaired1`, `--unpaired2`, `--overlapped_out`, `--failed_out`, `--stdout`, `--stdin`, `--interleaved_in`, `--reads_to_process`, `--dont_overwrite`, `-6`/`--phred64`, `-z`/`--compression` (1–9, default 4), `-w`/`--thread`, `-j`/`--json`, `-h`/`--html`, `-R`/`--report_title`, `-v`/`--version`, `-?`/`--help`.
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
