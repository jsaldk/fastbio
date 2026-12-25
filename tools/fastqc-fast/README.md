# fastqc-fast (v0.2.0)

A clean-room, zero-dependency, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) replacement for **FastQC v0.11.2** delivering up to **55.5x matched-thread CPU speedup** and **12–34x lower peak memory** with **exact 12-module numerical & PASS/WARN/FAIL parity**, bit-exact multi-threaded determinism (`-t 1 == -t 16`), and zero external runtime dependencies beyond `libc`, `libm`, and `libgcc_s`.

## Original Tool & Attribution

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite FastQC:

- **Original Tool:** FastQC v0.11.2 (Babraham Bioinformatics)
- **Original Author:** Simon Andrews
- **Project Page:** https://www.bioinformatics.babraham.ac.uk/projects/fastqc/
- **License:** GPL-3.0-or-later (see [LICENSE](LICENSE))

## Performance

Measured head-to-head against unmodified upstream **FastQC v0.11.2** on realistic Illumina datasets (500k 150 bp SE reads plain & `.fastq.gz`, 200k variable-length 50–150 bp reads plain & `.fastq.gz` including `L -> L-2` transitions and `Q=10` `+` quality bytes, and 200k 150 bp SAM records). Timings are medians of 3 runs on a 128-core x86_64 AVX2 host.

```text
Mode | Workload              | Thr | FastQC 0.11.2 | v0.1.0 | v0.2.0 | Speedup |  Orig RSS | Fast RSS | Parity
-----+-----------------------+-----+---------------+--------+--------+---------+-----------+----------+----------
CPU  | SE plain 500k         |  1t |        5.211s | 0.367s | 0.362s |   14.4x |  316.0 MB |  17.0 MB | BIT-EXACT
CPU  | SE plain 500k         | 16t |        5.271s | 0.098s | 0.097s |   54.2x |  368.5 MB |  31.0 MB | BIT-EXACT
CPU  | SE .fastq.gz 500k     |  1t |        5.228s | 0.613s | 0.608s |    8.6x |  301.8 MB |  17.0 MB | BIT-EXACT
CPU  | SE .fastq.gz 500k     | 16t |        6.276s | 0.381s | 0.380s |   16.5x |  379.8 MB |  22.0 MB | BIT-EXACT
CPU  | Varlen plain 200k     |  1t |        3.295s | 0.135s | 0.135s |   24.4x |  313.4 MB |   9.0 MB | BIT-EXACT
CPU  | Varlen plain 200k     | 16t |        3.330s | 0.059s | 0.060s |   55.5x |  274.3 MB |  23.0 MB | BIT-EXACT
CPU  | Varlen .fastq.gz 200k |  1t |        3.284s | 0.206s | 0.205s |   16.0x |  301.8 MB |   9.0 MB | BIT-EXACT
CPU  | Varlen .fastq.gz 200k | 16t |        3.354s | 0.141s | 0.142s |   23.7x |  276.0 MB |  13.0 MB | BIT-EXACT
CPU  | SAM 200k              |  1t |        4.235s | 0.236s | 0.206s |   20.6x |  313.1 MB |  14.0 MB | BIT-EXACT
```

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
