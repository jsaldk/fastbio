# fastqc-fast

A clean-room, zero-dependency, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) replacement for **FastQC v0.11.2** delivering up to **28.6x matched-thread CPU speedup** (**33–48x** vs single-threaded upstream) and **8–16x lower peak memory** with **exact 12-module numerical & PASS/WARN/FAIL parity**, bit-exact multi-threaded determinism (`-t 1 == -t 16`), and zero external runtime dependencies beyond `libc`, `libm`, and `libgcc_s`.

## Original Tool & Attribution

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite FastQC:

- **Original Tool:** FastQC v0.11.2 (Babraham Bioinformatics)
- **Original Author:** Simon Andrews
- **Project Page:** https://www.bioinformatics.babraham.ac.uk/projects/fastqc/
- **License:** GPL-3.0-or-later (see [LICENSE](LICENSE))

## Performance

Measured head-to-head against unmodified upstream **FastQC v0.11.2** on realistic 150 bp Illumina datasets (500,000 single-end reads plain & `.fastq.gz`, plus 4 x 250,000-read multi-file batches = 1,000,000 reads; realistic Phred quality decay, Illumina tile headers, TruSeq/Small-RNA/Nextera adapter read-through, N-bases, overrepresented sequences, and duplicates). All timings are medians of 3 interleaved runs on a 128-core x86_64 AVX2 host.

```text
Mode | Workload                  | Thr | FastQC 0.11.2 | fastqc-fast | Speedup |  Orig RSS |  Fast RSS | Parity
-----+---------------------------+-----+---------------+-------------+---------+-----------+-----------+-------
CPU  | SE plain 500k             |  1t |        7.340s |      0.600s |   12.2x |  315.0 MB |   23.0 MB | EXACT
CPU  | SE plain 500k             |  4t |        7.360s |      0.350s |   21.0x |  445.9 MB |   29.0 MB | EXACT
CPU  | SE plain 500k             | 16t |        6.300s |      0.220s |   28.6x |  410.1 MB |   48.0 MB | EXACT
CPU  | SE .fastq.gz 500k         |  1t |        7.240s |      1.170s |    6.2x |  312.4 MB |   23.0 MB | EXACT
CPU  | SE .fastq.gz 500k         | 16t |        7.330s |      1.080s |    6.8x |  407.6 MB |   26.7 MB | EXACT
CPU  | 4x250k .fastq.gz (1M)     |  1t |       16.620s |      2.320s |    7.2x |  366.8 MB |   22.0 MB | EXACT
CPU  | 4x250k .fastq.gz (1M)     |  4t |        7.450s |      0.830s |    9.0x |  859.7 MB |   63.3 MB | EXACT
CPU  | 4x250k .fastq.gz (1M)     | 16t |        7.520s |      0.620s |   12.1x |  951.7 MB |   80.6 MB | EXACT
CPU  | 4x250k plain (1M)         |  4t |        6.470s |      0.510s |   12.7x |  899.4 MB |   69.0 MB | EXACT
CPU  | 4x250k plain (1M)         | 16t |        6.600s |      0.340s |   19.4x | 1032.2 MB |  101.4 MB | EXACT
```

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
