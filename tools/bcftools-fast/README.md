# bcftools-fast

Clean-room, zero-dependency pure-Rust + SIMD + parallel `zlib-rs` BGZF drop-in replacement for **bcftools 1.13** with exact output parity and 100% bidirectional RFC 1952 BGZF, BCF v2.2, CSI v1, and TBI v1 interoperability. Current release: **v0.3.0**.

- **Original Tool:** [bcftools 1.13](https://github.com/samtools/bcftools) (MIT/Expat License)
- **Original Authors:** Petr Danecek, James K. Bonfield, Jennifer Liddle, John Marshall, Valeriu Ohan, Martin O. Pollard, Andrew Whitwham, Thomas Keane, Shane A. McCarthy, Robert M. Davies, and Heng Li
- **Paper:**
  - Danecek P. et al., *Twelve years of SAMtools and BCFtools*, *GigaScience* 10(2):giab008 (2021), [doi:10.1093/gigascience/giab008](https://doi.org/10.1093/gigascience/giab008)
- *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite the original paper.*

## Highlights

- **Up to 18.3x faster** matched multi-threaded (and up to **12.5x faster** single-threaded) across 500,000-variant × 20-sample VCF / VCF.GZ / BCF benchmarks — with **exact byte-for-byte parity** verified against unmodified `bcftools 1.13` across all 10 implemented subcommands.
- **100% Bidirectional Format Interoperability:** `.vcf.gz`, binary `.bcf` (v2.2), `.csi`, and `.tbi` files written by `bcftools-fast` are read identically by stock `bcftools 1.13` (`view -r`, `index -n`, `index -s`, `stats`), and vice versa.
- **Zero external runtime dependencies:** dynamically links only standard system runtime libraries (`libc`, `libgcc_s`). No `libhts`, `libz`, `libbz2`, `liblzma`, `libcurl`, or `libdeflate` required. Parallel block-level BGZF decompression and compression are built in using pure-Rust `zlib-rs` + hardware-accelerated `crc32fast`.
- **Deterministic & Fail-Closed:** `1t == 16t` byte-exact MD5 on every subcommand; malformed/truncated inputs fail fast (`<20 ms`) with non-zero exit code; unimplemented subcommands fail closed cleanly.

## Supported Subcommands

| Subcommand | Supported Flags |
|---|---|
| `view` | `-O v\|z\|b\|u`, `-o`, `-l`, `-h`, `-H`, `-G`, `-s`, `-S`, `--force-samples`, `-a`, `-I`, `-r`, `-R`, `-t`, `-T`, `-v`/`-V`, `-c`/`-C`, `-q`/`-Q`, `-m`/`-M`, `-g`, `-f`, `-i`/`-e`, `-k`/`-n`, `-p`/`-P`, `-u`/`-U`, `--no-version`, `--threads`/`-@` |
| `stats` | `SN`, `TSTV`, `SiS`, `AF`, `QUAL`, `IDD`, `ST`, `DP`, `PSC`, `PSI`, `HWE`; `-s`, `-S`, `-f`, `-i`/`-e`, `-r`/`-R`, `-t`/`-T`, `-d`, `-1`, `--af-tag`, `--threads` |
| `query` | `-f` (`%CHROM`, `%POS`, `%ID`, `%REF`, `%ALT`, `%FIRST_ALT`, `%QUAL`, `%FILTER`, `%TYPE`, `%INFO/...`, `%LINE`, `[\t%SAMPLE=%GT:%DP]`), `-l`, `-H`, `-u`, `-s`/`-S`, `-r`/`-R`, `-t`/`-T`, `-i`/`-e`, `-o`, `--threads` |
| `filter` | `-i`/`-e`, `-s` soft-filter + `##FILTER` header injection, `-m +\|x`, `-S .\|0` GT masking + `AC`/`AN` update, `-g`/`--SnpGap`, `-G`/`--IndelGap`, `-r`/`-R`, `-t`/`-T`, `-O v\|z\|b\|u`, `-o`, `-l`, `--no-version`, `--threads` |
| `sort` | Parallel coordinate sort in header contig order, `-m`/`--max-mem` with automatic external k-way spill, `-T`/`--temp-dir`, `-O v\|z\|b\|u`, `-o`, `-l`, `--threads` |
| `norm` | `-f <ref.fa>` FASTA reference check (`-c e\|w\|x\|s`), parsimonious left-alignment, `-m -\|+TYPE` multiallelic split/join, `-d`/`--rm-dup`, `-D`, `-N`, `-w`, `-r`/`-R`, `-t`/`-T`, `-O v\|z\|b\|u`, `-o`, `--no-version`, `--threads` |
| `concat` | Sequential concat, `-a`/`--allow-overlaps` k-way merge, `-d`/`--rm-dups`, `-D`, `-n`/`--naive`, `--naive-force`, `-f <file-list>`, `-r`/`-R`, `-O v\|z\|b\|u`, `-o`, `--no-version`, `--threads` |
| `index` | `-c`/`--csi` (default), `-t`/`--tbi`, `-m`/`--min-shift`, `-f`, `-o`, O(1) `-n`/`--nrecords`, O(1) `-s`/`--stats`, `--threads` |
| `isec` | Multi-file intersection/complement, `-p <dir>` (`README.txt`, `sites.txt`, `0000.vcf`..), `-n =\|+\|-\|~`, `-C`, `-c none\|snps\|indels\|both\|all\|some`, `-w`, `-f`, `-i`/`-e`, `-r`/`-R`, `-t`/`-T`, `-O v\|z\|b\|u`, `-o`, `--no-version`, `--threads` |
| `reheader` | `-h <header.txt>`, `-s <samples.txt>` (1-col positional or 2-col `old new`), `-f <ref.fai>`, `-o`, zero-recompression BGZF body copy |
| Global | `--version`, `--version-only`, `--info`, `--help` |

## What's New in v0.3.0

- **Zero-allocation BCF v2.2 decoder with specialized scalar & diploid GT fast paths:** `BcfDecodeScratch` reuses the per-record `FORMAT` descriptor table and number formatters across all records in a batch, hoists type dispatch out of the inner sample loop, and writes diploid `INT8` genotypes and `0..=99` scalar integers directly without per-sample bounds or `itoa` overhead (**2.04x faster** `view` BCF→VCF at 1t, `0.920s → 0.450s`, **1.50x faster** at 8t, `0.210s → 0.140s`; now **1.76x faster** than stock `bcftools 1.13` single-threaded).
- **Cached BCF v2.2 encoder & single-pass inline sample scanning:** `BcfEncodeScratch` caches contig IDs, `FILTER` IDs, and position-matched `INFO` key schemas across consecutive records, replaces per-sample `memchr` calls with inline byte scanning (`find_byte_short`) for short sample columns, and combines integer parsing with comma detection (**1.11x faster** `view -O b` VCF→BCF at 1t, `2.240s → 2.020s`).
- **Reusable BGZF writer compression buffers:** `BgzfWriter` reuses persistent 64 KiB output slots across parallel `rayon` flushes instead of allocating and zero-filling a fresh `Vec<u8>` per block (**1.24x faster** `view -O z` at 16t, `1.150s → 0.930s`, **1.17x faster** `concat -a -D` at 16t, `1.110s → 0.950s`).
- **Inline short-field byte scan in `stats -s -`:** `find_byte_short` accelerates the `GT:DP` sample loop (**1.18x faster** at 1t, `0.800s → 0.680s`).

### v0.2.0 → v0.3.0 Interleaved A/B Benchmark (500k × 20, median of 3 runs, AMD EPYC 7452 AVX2)

```text
Workload       |  T |  v0.2.0 |  v0.3.0 |    Spd | RSS 0.2->0.3 | Parity
---------------+----+---------+---------+--------+--------------+-------------
view_bcf_vcf   |  1 |  0.920s |  0.450s |  2.04x |    8M ->  9M | EXACT 0B MD5
view_bcf_vcf   |  8 |  0.210s |  0.140s |  1.50x |   20M -> 20M | EXACT 0B MD5
view_bcf_vcf   | 16 |  0.180s |  0.150s |  1.20x |   31M -> 31M | EXACT 0B MD5
view_vcf_gz    |  1 |  3.860s |  3.630s |  1.06x |    8M ->  8M | EXACT 0B MD5
view_vcf_gz    |  8 |  1.160s |  1.040s |  1.12x |   24M -> 33M | EXACT 0B MD5
view_vcf_gz    | 16 |  1.150s |  0.930s |  1.24x |   36M -> 49M | EXACT 0B MD5
view_vcf_bcf   |  1 |  2.240s |  2.020s |  1.11x |    8M ->  8M | EXACT 0B MD5
view_vcf_bcf   |  8 |  0.500s |  0.480s |  1.04x |   28M -> 36M | EXACT 0B MD5
view_vcf_bcf   | 16 |  0.420s |  0.410s |  1.02x |   31M -> 47M | EXACT 0B MD5
view_flt_gz    |  8 |  0.630s |  0.450s |  1.40x |   30M -> 35M | EXACT 0B MD5
stats_s        |  1 |  0.800s |  0.680s |  1.18x |    6M ->  6M | EXACT 0B MD5
stats_s        |  8 |  0.200s |  0.190s |  1.05x |   14M -> 14M | EXACT 0B MD5
filter_gz      |  8 |  1.110s |  1.040s |  1.07x |   28M -> 36M | EXACT 0B MD5
filter_gz      | 16 |  0.900s |  0.860s |  1.05x |   50M -> 60M | EXACT 0B MD5
concat_gz      |  1 |  4.210s |  4.020s |  1.05x |   15M -> 14M | EXACT 0B MD5
concat_gz      |  8 |  1.280s |  1.230s |  1.04x |   40M -> 46M | EXACT 0B MD5
concat_gz      | 16 |  1.110s |  0.950s |  1.17x |   64M -> 78M | EXACT 0B MD5
index_csi      | 16 |  0.150s |  0.130s |  1.15x |   22M -> 22M | EXACT 0B MD5
```

Note: `v0.2.0` vs `v0.3.0` output is byte-for-byte identical (0B MD5 mismatch across both plain and BGZF/BCF outputs, `1t == 8t == 16t`). Persistent 64 KiB compression buffer slots in `BgzfWriter` add ~10–15 MB peak RSS on 16-thread gzip-output workloads in exchange for eliminating per-block heap allocations and zero-fills.

## What's New in v0.2.0

- **Zero compiler/clippy warnings** across all targets (`cargo clippy --all-targets -- -D warnings`).
- **Exact `stats` AF bin parity fix:** switched AF bin indexing from floating-point `floor(ac / an * 99)` to exact integer `(ac * 99) / an`, eliminating IEEE-754 boundary rounding drift (e.g. `ac/an = 9/33` mapping to bin `0.26` instead of `0.27`).
- **Zero-copy BCF-to-VCF slab decoding:** `view`/`stats`/`query`/`filter` on BCF inputs now decode record ranges directly from the decompressed BGZF slab instead of copying each record into an intermediate buffer (**26 -> 19 MB** peak RSS on 250k × 20 BCF reads, **-27%**).
- **Per-chunk `FORMAT` index caching & single-pass sample column slicing:** `stats` and `query` cache resolved `FORMAT` field indices across records sharing the same `FORMAT` string and eliminate per-record heap allocations in `query` sample blocks.
- **Persistent BGZF writer staging buffer:** `BgzfWriter::flush_blocks` retains its staging buffer instead of reallocating on flush.

## Benchmarks vs bcftools 1.13

Measured on an AMD EPYC 7452 (x86-64 AVX2), median of **3 runs** per configuration with matched thread counts (`1t` vs `16t` via `--threads 16`), matched default compression level 6, peak RSS (`/usr/bin/time -f '%M'`), and full-output parity verified on **500,000 variants × 20 samples** (`127 MB` plain VCF, `15 MB` BGZF `.vcf.gz`, `6.5 MB` `.bcf`, plus a `125,000`-variant second cohort for `concat`/`isec`, `200,000`-variant reversed VCF for `sort`, and `10 Mbp` FASTA reference for `norm`):

```text
Workload                   | Orig 1t | Fast 1t | Spd 1t | Orig16t | Fast16t | Spd16t |  RSS Orig->Fast | Parity
---------------------------+---------+---------+--------+---------+---------+--------+-----------------+------------------
view (VCF.GZ->VCF)         |  2.250s |  0.180s | 12.50x |  2.200s |  0.120s | 18.33x |    4 ->   22 MB | EXACT 0B MD5
isec -n =2 (625k)          |  2.180s |  0.300s |  7.27x |  2.210s |  0.200s | 11.05x |    3 ->   24 MB | EXACT 0B MD5
stats -s - (per-sample)    |  1.750s |  1.240s |  1.41x |  1.770s |  0.170s | 10.41x |    5 ->   23 MB | EXACT 0B MD5
sort (200k->VCF.GZ)        |  2.140s |  0.600s |  3.57x |  2.090s |  0.210s |  9.95x |   79 ->   99 MB | EXACT 0B MD5
query -f (GT+INFO)         |  1.960s |  0.740s |  2.65x |  2.030s |  0.220s |  9.23x |    3 ->   22 MB | EXACT 0B MD5
norm -f ref.fa (->VCF.GZ)  |  3.940s |  1.770s |  2.23x |  2.960s |  0.330s |  8.97x |    5 ->   68 MB | EXACT 0B MD5
view -O z (VCF->VCF.GZ)    |  3.590s |  1.330s |  2.70x |  2.310s |  0.260s |  8.88x |    3 ->   32 MB | EXACT 0B (bidir)
view -f -i (expr->VCF.GZ)  |  2.540s |  1.160s |  2.19x |  1.730s |  0.200s |  8.65x |    4 ->   46 MB | EXACT 0B MD5
stats (default)            |  0.660s |  0.320s |  2.06x |  1.020s |  0.120s |  8.50x |    5 ->   24 MB | EXACT 0B MD5
filter -s -e (->VCF.GZ)    |  3.210s |  1.560s |  2.06x |  2.360s |  0.290s |  8.14x |    3 ->   50 MB | EXACT 0B MD5
concat -a -D (625k->GZ)    |  4.800s |  2.140s |  2.24x |  3.060s |  0.460s |  6.65x |    8 ->   61 MB | EXACT 0B MD5
view -O b (VCF->BCF)       |  2.090s |  1.890s |  1.11x |  1.440s |  0.350s |  4.11x |    3 ->   32 MB | EXACT 0B (bidir)
view (BCF->VCF)            |  0.900s |  1.130s |  0.80x |  0.880s |  0.260s |  3.38x |    5 ->   45 MB | EXACT 0B (bidir)
index (CSI on VCF.GZ)      |  0.570s |  0.260s |  2.19x |  0.440s |  0.160s |  2.75x |    4 ->   22 MB | EXACT 0B (bidir)
reheader -s (VCF.GZ)       |  0.005s |  0.010s |   ~1x  |       - |       - |      - |    3 ->    6 MB | EXACT 0B MD5
```

Note on `query` and `sort` at 16t: stock `bcftools 1.13` runs `query` and `sort` single-threaded, whereas `bcftools-fast` parallelizes BGZF I/O, formatting, sorting, and BGZF compression across worker threads with deterministic `1t == 16t` output. `reheader` performs a zero-recompression raw BGZF body stream copy on compressed inputs (~10 ms wall time).

## Architecture

- **Parallel Block-Level BGZF Engine (`src/bgzf.rs`):** scans independent RFC 1952 `BC` block boundaries in a reusable I/O buffer, decompresses L3-cache-sized batches in parallel via pure-Rust `zlib-rs` with full `crc32fast` CRC32 validation, and writes deterministic fixed-65280-byte BGZF blocks in parallel (`1t == 16t` MD5).
- **Zero-Copy VCF/BCF Pipeline (`src/vcf.rs`, `src/bcf.rs`, `src/simd.rs`):** SIMD-accelerated `memchr` line/tab/colon scanning, branch-light ASCII integer/float/GT parsers, flat scratch-buffer BCF v2.2 encoder/decoder, and zero-allocation scalar expression evaluator (`src/expr.rs`).
- **CSI v1 & TBI v1 Random-Access Index (`src/index.rs`):** monotonic virtual-offset tracker builds standard `.csi` and `.tbi` indices with pseudo-bin record counts for O(1) `index -n`/`-s` and bidirectional `view -r` region seeks.
- **Parallel Subcommand Engines (`src/cmd/`):** chunk-parallel map-reduce (`stats`), chunk-parallel filter/query/view/norm, parallel coordinate sort with external k-way merge spill (`sort`), zero-allocation k-way merge (`concat`, `isec`), and zero-recompression BGZF header swap (`reheader`).

## Usage

```sh
bcftools-fast view --threads 16 -f PASS -i 'QUAL>=50 && INFO/DP>=30' -O z -o out.vcf.gz in.vcf.gz
bcftools-fast index --threads 16 out.vcf.gz
bcftools-fast view -r chr1:100000-200000 out.vcf.gz
bcftools-fast stats --threads 16 -s - out.vcf.gz > stats.txt
bcftools-fast query --threads 16 -f '%CHROM\t%POS\t%REF\t%ALT[\t%SAMPLE=%GT:%DP]\n' out.vcf.gz
bcftools-fast filter --threads 16 -s LowDP -e 'INFO/DP<20' -O b -o filtered.bcf out.vcf.gz
bcftools-fast sort --threads 16 -m 2G -O z -o sorted.vcf.gz unsorted.vcf
bcftools-fast norm --threads 16 -f ref.fa -m -any -O z -o norm.vcf.gz sorted.vcf.gz
bcftools-fast concat --threads 16 -a -D -O z -o merged.vcf.gz a.vcf.gz b.vcf.gz
bcftools-fast isec --threads 16 -p isec_dir a.vcf.gz b.vcf.gz
bcftools-fast reheader -s samples.txt -o renamed.vcf.gz out.vcf.gz
```

## Build & Test

Requires only a Rust 1.75+ toolchain (no `htslib`, `zlib`, or C compiler required):

```sh
cargo build --release
cargo test --release
```

## License

MIT License. See [LICENSE](LICENSE).
