# fastqc-fast (v0.3.0)

A clean-room, zero-dependency, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) replacement for **FastQC v0.11.2** delivering up to **72.3x matched-thread CPU speedup** and **11–32x lower peak memory** with **exact 12-module numerical & PASS/WARN/FAIL parity**, bit-exact multi-threaded determinism (`-t 1 == -t 8 == -t 16`), and zero external runtime dependencies beyond `libc`, `libm`, and `libgcc_s`.

## Original Tool & Attribution

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite FastQC:

- **Original Tool:** FastQC v0.11.2 (Babraham Bioinformatics)
- **Original Author:** Simon Andrews
- **Project Page:** https://www.bioinformatics.babraham.ac.uk/projects/fastqc/
- **License:** GPL-3.0-or-later (see [LICENSE](LICENSE))

## Performance

Measured head-to-head against unmodified upstream **FastQC v0.11.2** on realistic Illumina datasets (500k 150 bp SE reads plain & `.fastq.gz`, 200k variable-length 50–150 bp reads plain & `.fastq.gz` including `L -> L-2` transitions and `Q=10` `+` quality bytes, and 200k 150 bp SAM records). Timings are medians of 3 runs on a 128-core x86_64 AVX2 host.

```text
Mode | Workload              | Thr | FastQC 0.11.2 | v0.2.0 | v0.3.0 | vs v0.2.0 | vs Orig |  Orig RSS | Fast RSS | Parity
-----+-----------------------+-----+---------------+--------+--------+-----------+---------+-----------+----------+----------
CPU  | SE plain 500k         |  1t |        5.389s | 0.365s | 0.243s |     1.50x |   22.2x |  317.0 MB |  16.0 MB | BIT-EXACT
CPU  | SE plain 500k         |  8t |        5.341s | 0.113s | 0.092s |     1.23x |   58.1x |  381.9 MB |  24.0 MB | BIT-EXACT
CPU  | SE plain 500k         | 16t |        5.350s | 0.100s | 0.085s |     1.18x |   62.9x |  375.0 MB |  34.0 MB | BIT-EXACT
CPU  | SE .fastq.gz 500k     |  1t |        5.347s | 0.569s | 0.432s |     1.32x |   12.4x |  314.0 MB |  16.0 MB | BIT-EXACT
CPU  | SE .fastq.gz 500k     |  8t |        5.263s | 0.337s | 0.323s |     1.04x |   16.3x |  373.0 MB |  26.0 MB | BIT-EXACT
CPU  | SE .fastq.gz 500k     | 16t |        6.322s | 0.343s | 0.330s |     1.04x |   19.2x |  378.3 MB |  26.0 MB | BIT-EXACT
CPU  | Varlen plain 200k     |  1t |        3.248s | 0.142s | 0.095s |     1.49x |   34.2x |  251.0 MB |   8.0 MB | BIT-EXACT
CPU  | Varlen plain 200k     |  8t |        3.304s | 0.061s | 0.051s |     1.20x |   64.8x |  264.2 MB |  16.0 MB | BIT-EXACT
CPU  | Varlen plain 200k     | 16t |        3.291s | 0.058s | 0.052s |     1.12x |   63.3x |  287.0 MB |  22.0 MB | BIT-EXACT
CPU  | Varlen .fastq.gz 200k |  1t |        3.337s | 0.201s | 0.152s |     1.32x |   22.0x |  254.3 MB |   8.0 MB | BIT-EXACT
CPU  | Varlen .fastq.gz 200k |  8t |        3.322s | 0.133s | 0.126s |     1.06x |   26.4x |  274.3 MB |  17.0 MB | BIT-EXACT
CPU  | Varlen .fastq.gz 200k | 16t |        3.278s | 0.130s | 0.127s |     1.02x |   25.8x |  276.5 MB |  17.0 MB | BIT-EXACT
CPU  | SAM 200k              |  1t |        4.349s | 0.204s | 0.144s |     1.42x |   30.2x |  309.8 MB |  13.0 MB | BIT-EXACT
CPU  | SAM 200k              |  8t |        4.371s | 0.205s | 0.062s |     3.31x |   70.5x |  339.1 MB |  23.0 MB | BIT-EXACT
CPU  | SAM 200k              | 16t |        4.265s | 0.215s | 0.059s |     3.64x |   72.3x |  333.8 MB |  30.0 MB | BIT-EXACT
```

### What changed in v0.3.0

- Eliminated scalar tail bottlenecks in `fastqc_accum_seq_u8` (`78.7 ms -> 6.6 ms`, **11.9x** faster kernel via 16-byte SSE2 / masked AVX-512 tail, branchless remainder, and skipping `acc_n` writes when `eN == 0`) and `fastqc_scan_default_adapters` (spaced `(u0, u4, u8, u11)` single-movemask filter + 16-byte SSE2 tail + `u32` prefix check).
- Transposed the per-base quality histogram from `[pos * 128 + q]` to `[q * stride + pos]` (`75.9 ms -> 43.1 ms`, **1.76x** faster kernel by keeping hot Illumina quality rows inside L1d cache) with an SSE2/AVX-512 tail.
- Added two-phase parallel `pread` SAM processing (`-t 16` SAM 200k: **3.64x** faster than v0.2.0, **72.3x** faster than stock FastQC) and zero-copy slice borrowing for forward SAM records (`flag & 16 == 0`).
- Zero-copy buffer swap in `FastqChunkReader` (eliminates chunk `extend_from_slice` + `copy_within` overhead on `.fastq.gz`), flat `kmer_bytes`/`kmer_ranges` sample storage, flat `kmer_positions` array for `k <= 7` (preserving exact variable-length `pvec.len()` semantics), and unaligned word-at-a-time `hash_seq_upper`/`eq_upper` for `OverRepresentedSeqs`.
- Version output now reports `FastQC v0.11.2 (fastqc-fast 0.3.0)` while keeping `##FastQC\t0.11.2` in `fastqc_data.txt` for full compatibility.

### What changed in v0.2.0

- Byte-level SAM parser (`BufRead::read_until` + `memchr` tab splitting) eliminating per-line UTF-8 validation (**1.14x faster** than v0.1.0 on 200k SAM).
- Compact `u32` per-tile quality histograms (halves tile table memory footprint, improving RSS under multi-threaded runs).
- Fixed `skip_tile` ignore guard to check `tile` instead of `adapter`.
- Zero warnings / zero errors under `cargo clippy --all-targets -- -D warnings`.
- Version output now reports `FastQC v0.11.2 (fastqc-fast 0.2.0)` while keeping `##FastQC\t0.11.2` in `fastqc_data.txt` for full compatibility.

- **Within-file parallelism:** Unlike upstream FastQC (which only parallelizes across separate input files), `fastqc-fast` parallelizes both **across files** and **within each file** (`-t 16` achieves **28.6x** matched / **33.4x** vs 1t upstream on a single 500k plain FASTQ, and **26.8x** vs 1t upstream on 4 x 250k `.fastq.gz`), with **bit-exact** `-t 1 == -t 16` output.
- **Compressed single-file `.fastq.gz`:** At `1.08s` for 500k reads (75 MB compressed / 168 MB uncompressed), runtime is near the pure single-stream gzip decompression floor (~1.26s for system `gzip -dc`), using pure-Rust `zlib-rs` with zero dynamic `libz.so` link.
- **No multi-file race hang:** Replaces upstream Java's unsynchronized `filesRemaining--` counter with structured `std::thread::scope` + atomic dispatch, eliminating intermittent multi-file hangs and ensuring clean queue teardown on malformed inputs.

## Architecture

- **Runtime-dispatched C11 SIMD (`csrc/fastqc_simd_{avx512,avx2,base,dispatch}.c`):** Detects AVX-512F+BW+VL, AVX2, or scalar fallback at startup via `__builtin_cpu_supports`, compiling each ISA in an isolated translation unit.
  - Vertical `u8` SIMD ACGTN per-position accumulation (flushed every 255 reads) fused with truncated-length GC counting.
  - Vectorized quality `min`/`max`/`sum` (`_mm256_sad_epu8` / `_mm512_sad_epu8`) with L1-resident `u16` per-position histograms.
  - Fused 3-adapter 12-bp SIMD prefix scanner with O(1) first-hit marking and final prefix-sum cumulative conversion.
- **Two-phase deterministic parallel engine (`src/reader.rs`, `src/stats.rs`):**
  - **Phase A:** Processes the initial prefix until `OverRepresentedSeqs` reaches the exact 8,000-unique-sequence cutoff and locks the Illumina tile header column.
  - **Phase B:** Freezes a 64 KB 16-bit-tagged open-addressed lookup table (L1/L2-resident, zero allocation on misses) and distributes remaining reads across workers via zero-copy parallel `pread` (plain FASTQ) or recycled chunk buffers (`.fastq.gz`/stdin), preserving exact 1-based sequence indices for deterministic 1-in-10 tile and 1-in-50 k-mer sampling.
- **All 12 FastQC v0.11.2 Modules:** Basic Statistics, Per base sequence quality, Per tile sequence quality, Per sequence quality scores, Per base sequence content, Per sequence GC content (exact `GCModel` + normal model), Per base N content, Sequence Length Distribution, Sequence Duplication Levels (exact `O(min(L, d))` extrapolation identity), Overrepresented sequences (with embedded contaminant matcher), Adapter Content, and Kmer Content (exact binomial survival + `4^k` Bonferroni).
- **Zero-dependency outputs (`src/report.rs`):** Writes `<stem>_fastqc.html` (self-contained HTML with inline SVG plots), `<stem>_fastqc.zip` (valid PKZIP archive with `fastqc_data.txt`, `summary.txt`, `fastqc_report.html`, `Icons/`, `Images/`), and optionally extracts `<stem>_fastqc/` with `--extract`.

## Supported CLI Flags

Drop-in compatible with FastQC v0.11.2:

- Positional input files (`.fastq`, `.fq`, `.fastq.gz`, `.fq.gz`, `.txt`, `.txt.gz`, `.sam`, `.bam`, `stdin` / `-`)
- `-o`/`--outdir DIR`, `--extract`, `--noextract`
- `-f`/`--format fastq|sam|bam|sam_mapped|bam_mapped`
- `-t`/`--threads N`
- `-c`/`--contaminants FILE`, `-a`/`--adapters FILE`, `-l`/`--limits FILE`
- `-k`/`--kmers N` (2–10, default 7)
- `--nogroup`, `--expgroup`, `--casava`, `--nofilter`
- `-q`/`--quiet`, `-d`/`--dir DIR`, `-v`/`--version`, `-h`/`--help`

## Building & Drop-in Usage

```bash
cargo build --release
```

Drop-in wrapper (safe to symlink into any `PATH` directory):

```bash
wrappers/fastqc -t 16 -o results/ sample_R1.fastq.gz sample_R2.fastq.gz
```
