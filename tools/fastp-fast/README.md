# fastp-fast v0.2.0

A clean-room, zero-runtime-dependency, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch with `--simd {auto,avx512,avx2,scalar}`) replacement for **fastp 0.23.1** delivering **5.9–6.8x PE compute speedup** (**2.38x** end-to-end 16-thread `.fastq.gz -> .fastq.gz` PE speedup), **100% byte-for-byte FASTQ parity**, **8–262x lower RAM usage**, deterministic multi-threaded output (`-w 1` == `-w 16`), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Attribution & License

`fastp-fast` is an independent clean-room reimplementation of the CLI and preprocessing algorithms of **fastp 0.23.1** (MIT License):

> Shifu Chen, Yanqing Zhou, Yaru Chen, Jia Gu. *fastp: an ultra-fast all-in-one FASTQ preprocessor.* **Bioinformatics**, 34(17):i884–i890, September 2018. https://doi.org/10.1093/bioinformatics/bty560

Licensed under the MIT License (see [LICENSE](LICENSE)).

## Performance

Measured head-to-head against unmodified upstream **fastp 0.23.1** on realistic 150 bp Illumina datasets (500,000 single-end reads / 500,000 paired-end pairs = 1,000,000 reads; mixed TruSeq R1/R2 read-through adapters, overlapping and non-overlapping inserts, sequencing errors, low-quality 5'/3' tails, poly-G/poly-X tails, N-bases, and low-complexity sequences). All timings are medians of 5 interleaved repetitions on a 128-core x86_64 AVX2 host, with **100% exact MD5 parity** verified on every workload and deterministic `-w 1 == -w 16`.

### v0.2.0 Results on PE150 500k Pairs (1M Reads) & SE150 500k Reads

Measured on a 128-core x86_64 AVX2 host with TruSeq R1/R2 read-through adapters, overlapping and non-overlapping inserts, low-quality 5'/3' tails, poly-G tails, and N-bases. All outputs match upstream `fastp 0.23.1` with **100% exact SHA-256 parity**.

```text
Workload                                | Thr | fastp 0.23.1 |   v0.1.0 |   v0.2.0 | Speedup |  Orig RSS | v0.2 RSS | Parity
----------------------------------------+-----+--------------+----------+----------+---------+-----------+----------+-------
PE compute-only (-c)                    |  1t |       7.005s |   1.491s |   1.024s |   6.84x | 1652.4 MB |   6.3 MB | EXACT
PE compute-only (-c)                    | 16t |       1.859s |   0.521s |   0.317s |   5.87x | 1278.6 MB |  35.0 MB | EXACT
SE plain 500k (-3 -5 -g)                |  1t |       8.759s |   3.665s |   3.206s |   2.73x | 1802.1 MB |  14.0 MB | EXACT
SE plain 500k (-3 -5 -g)                | 16t |       7.412s |   5.063s |   5.926s |   1.25x | 1578.5 MB |  83.0 MB | EXACT
PE plain 500k pairs (-c)                |  1t |      17.015s |  14.768s |  11.809s |   1.44x | 1663.6 MB |   9.0 MB | EXACT
PE plain 500k pairs (-c)                | 16t |       6.534s |   8.184s |   6.919s |   0.94x | 1372.1 MB |  58.3 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k (-c)     |  1t |       8.921s |   6.402s |   5.524s |   1.61x | 1651.2 MB |  86.6 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k (-c)     | 16t |       6.331s |   3.269s |   2.659s |   2.38x | 1597.2 MB | 183.6 MB | EXACT
```

*(What changed in v0.2.0: per-worker reusable `flate2::Compress::new_gzip` deflate state eliminating per-batch allocator/window churn, recycled `FastqChunk` input buffers eliminating per-chunk 1.5–3 MiB zero-fill allocations, right-sized bounded pipeline queues cutting 16t `.fastq.gz` RSS by 37% from 290.7 MB to 183.6 MB, `--simd {auto,avx512,avx2,scalar}` runtime dispatch flag, `--failed_out` fix for both-failed PE pairs, and zero compiler/clippy warnings under `-D warnings`.)*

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
