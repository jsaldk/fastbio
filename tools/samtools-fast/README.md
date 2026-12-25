# samtools-fast

Clean-room, zero-dependency Rust + C11 SIMD (`AVX-512` / `AVX2` / scalar runtime dispatch) drop-in replacement for **samtools 1.7** with exact byte-for-byte parity and 100% bidirectional RFC 1952 BGZF / SAMv1 BAM / BAI interoperability.

- **Original Tool:** [samtools 1.7](https://github.com/samtools/samtools) (MIT License)
- **Original Authors:** Heng Li, Bob Handsaker, Alec Wysoker, Tim Fennell, Jue Ruan, Nils Homer, Gabor Marth, Goncalo Abecasis, Richard Durbin, Petr Danecek, James K. Bonfield, Jennifer Liddle, John Marshall, Valeriu Ohan, Martin O. Pollard, Andrew Whitwham, Thomas Keane, Shane A. McCarthy, and Robert M. Davies
- **Papers:**
  - Li H. et al., *The Sequence Alignment/Map format and SAMtools*, *Bioinformatics* 25(16):2078–2079 (2009), [doi:10.1093/bioinformatics/btp352](https://doi.org/10.1093/bioinformatics/btp352)
  - Danecek P. et al., *Twelve years of SAMtools and BCFtools*, *GigaScience* 10(2):giab008 (2021), [doi:10.1093/gigascience/giab008](https://doi.org/10.1093/gigascience/giab008)
- *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers.*

## Highlights

- **Version:** `0.3.0` (pipelines `depth` BGZF decompression via `rayon::join` double-buffering, adds a single-CIGAR-op `DepthRing` fast path and pre-reserved direct buffer formatting in `depth`, adds zero-allocation `compress_bgzf_block_into` with reusable scratch buffers across `bgzf`/`sort`/`view`, and derives `--version`/`--info`/`--help` versions from `Cargo.toml`).
- **Up to 15.9x faster** matched multi-threaded (and up to **11.9x faster** single-threaded) across 800,400-read 150 bp paired-end BAM and 50 Mbp FASTA benchmarks — with **100% exact 0-byte MD5 parity** verified against unmodified `samtools 1.7` across all 11 subcommands.
- **100% Bidirectional BAM/BAI Interoperability:** BAM and `.bai` files written by `samtools-fast` pass `samtools quickcheck`, `samtools idxstats`, and `samtools view <region>` in stock `samtools 1.7` identically, and vice versa.
- **Zero external runtime dependencies:** dynamically links only standard C runtime libraries (`libc`, `libm`, `libgcc_s`). Parallel block-level BGZF decompression and compression are built in using pure-Rust `zlib-rs` + hardware-accelerated `crc32fast`.
- **Portable runtime-dispatched C11 SIMD:** separate translation units compiled for AVX-512BW+VL, AVX2, and scalar fallback, selected automatically via CPUID at startup (zero `-march=native` `SIGILL` risk).

## Supported Subcommands

| Subcommand | Supported Flags |
|---|---|
| `flagstat` | `-@` / `--threads`, BAM/SAM/stdin |
| `idxstats` | Direct O(1) `.bai` metadata lookup (`rname`, `length`, `mapped`, `unmapped`, `*`) |
| `view` | `-b`, `-S`, `-h`, `-H`, `-c`, `-u`, `-1`, `-f`, `-F`, `-G`, `-q`, `-L <bed>`, `-o`, `-O SAM\|BAM`, `-@`, BAI region queries (`chr`, `chr:start-end`, `*`) |
| `sort` | Coordinate sort & `-n` natural queryname sort, `-o`, `-O SAM\|BAM`, `-l`, `-m`, `-T`, `-@` (with automatic external merge spill) |
| `index` | `-b`, `-@`, `<in.bam> [out.bai]` (standard SAMv1 bins + linear index + pseudo-bin `37450` + `n_no_coor`) |
| `depth` | `-a`, `-aa`, `-d`/`-m`, `-q`, `-Q`, `-l`, `-r`, `-b`, `-f`, `-@`, single & multi-BAM |
| `fastq` / `bam2fq` | `-1`, `-2`, `-0`, `-s`, `-n`, `-N`, `-f`, `-F`, `-G`, `-v`, `-@` (SIMD 4-bit revcomp + qual reversal) |
| `fasta` | `-1`, `-2`, `-0`, `-s`, `-n`, `-N`, `-f`, `-F`, `-G`, `-@` |
| `faidx` | Fast `.fai` generation + O(1) random-access region extraction wrapped at 60 bp |
| `quickcheck` | `-v`, `-q`, validates BAM/SAM headers and trailing 28-byte BGZF EOF block |
| `merge` | `-f`, `-n`, `-u`, `-1`, `-l`, `-h`, `-b`, `-O SAM\|BAM`, `-@`, k-way sorted BAM merge |
| Global | `--version`, `--version-only`, `--info`, `--simd {auto,avx512,avx2,scalar}`, `--device cpu`, `--help` |

## Benchmarks vs samtools 1.7

Measured on an AMD EPYC 7452 (AVX2 backend selected via CPUID), median of **5 interleaved repetitions** per side with matched thread counts (`1t` = default `-@ 0`, `16t` = `-@ 15`), matched default compression level 6, peak RSS (`/usr/bin/time -f '%M'`), and full-output MD5 parity checks on an 800,400-read 150 bp paired-end BAM (`73 MB` sorted / `133 MB` unsorted / `297 MB` SAM across 16 chromosomes with indels, soft-clips, `N` skips, duplicates, secondary/supplementary, QC-fail, unmapped reads, and aux tags) and a 50 Mbp reference FASTA:

```text
Workload            | Orig 1t | Fast 1t | Spd 1t | Orig16t | Fast16t | Spd16t |  RSS Orig->Fast | Parity
--------------------+---------+---------+--------+---------+---------+--------+-----------------+------------------
depth (default)     | 11.418s |  1.136s | 10.05x | 11.091s |  0.698s | 15.90x |     2 ->   7 MB | EXACT 0B MD5
faidx (50 Mbp)      |  0.302s |  0.025s | 11.91x |       - |       - |      - |     2 ->  50 MB | EXACT 0B MD5
fastq (-1/-2)       |  7.159s |  1.878s |  3.81x |  7.342s |  0.880s |  8.34x |     5 ->  21 MB | EXACT 0B MD5
view -b (SAM->BAM)  | 13.198s |  5.221s |  2.53x |  4.552s |  0.682s |  6.68x |     6 -> 419 MB | EXACT 0B (bidir)
sort (coord)        |  9.375s |  4.086s |  2.29x |  3.234s |  0.624s |  5.18x |   277 -> 266 MB | EXACT 0B (1t==16t)
view (BAM->SAM)     |  1.550s |  0.661s |  2.35x |  0.778s |  0.272s |  2.87x |     5 ->  20 MB | EXACT 0B MD5
index (BAI)         |  1.052s |  0.547s |  1.92x |  0.206s |  0.101s |  2.04x |     3 ->  20 MB | EXACT 0B (bidir)
flagstat            |  0.886s |  0.529s |  1.67x |  0.097s |  0.090s |  1.08x |     4 ->  17 MB | EXACT 0B (1t==16t)
view -c (filtered)  |  0.885s |  0.529s |  1.67x |  0.103s |  0.105s |  0.98x |     3 ->  16 MB | EXACT 0B MD5
idxstats (BAI)      |  0.005s |  0.006s |  0.97x |       - |       - |      - |     2 ->   2 MB | EXACT 0B MD5
```

Note on `depth (default)` at 16t: upstream `samtools 1.7 depth` does not parallelize BGZF decoding, whereas `samtools-fast depth -@ 15` accelerates BGZF decompression in parallel while running an O(1)-span ring-buffer coverage sweep with an incremental ASCII decimal counter.

## v0.2.0 -> v0.3.0 Performance Delta

Measured on an AMD EPYC 7452 (AVX2 backend, pure CPU, 0 MiB VRAM), interleaved median of **5 runs** per side writing stdout/output to `/dev/null` on a 500,000-read 150 bp paired-end BAM (`22 MB` sorted / `65 MB` unsorted / `181 MB` SAM, 16 chromosomes), with 0-byte MD5 parity verified across `auto`, `scalar`, and `avx2` at `1t`, `8t`, and `16t`:

```text
Workload | Thr | v0.2.0 wall (cpu)   | v0.3.0 wall (cpu)   | Wall Spd | CPU Spd
---------+-----+---------------------+---------------------+----------+--------
depth    | 1t  | 0.650s (0.640s cpu) | 0.540s (0.530s cpu) |    1.20x |   1.21x
depth    | 8t  | 0.550s (0.780s cpu) | 0.380s (0.640s cpu) |    1.45x |   1.22x
depth    | 16t | 0.540s (0.810s cpu) | 0.380s (0.710s cpu) |    1.42x |   1.14x
view_s2b | 1t  | 2.650s (2.640s cpu) | 2.650s (2.640s cpu) |    1.00x |   1.00x
view_s2b | 8t  | 0.450s (2.740s cpu) | 0.460s (2.760s cpu) |    0.98x |   0.99x
view_s2b | 16t | 0.340s (3.450s cpu) | 0.340s (3.340s cpu) |    1.00x |   1.03x
sort     | 1t  | 1.630s (1.630s cpu) | 1.620s (1.610s cpu) |    1.01x |   1.01x
sort     | 8t  | 0.300s (1.810s cpu) | 0.300s (1.870s cpu) |    1.00x |   0.97x
sort     | 16t | 0.250s (2.180s cpu) | 0.250s (2.170s cpu) |    1.00x |   1.00x
flagstat | 16t | 0.040s (0.320s cpu) | 0.040s (0.310s cpu) |    1.00x |   1.03x
index    | 16t | 0.060s (0.350s cpu) | 0.050s (0.350s cpu) |    1.20x |   1.00x
view_b2s | 16t | 0.080s (0.550s cpu) | 0.090s (0.590s cpu) |    0.89x |   0.93x
fastq    | 16t | 0.130s (0.910s cpu) | 0.130s (0.890s cpu) |    1.00x |   1.02x
```

`view_s2b` and `sort` are bound by pure-Rust `zlib-rs` deflate (~85%+ of user CPU at level 6); `depth` improves **1.20x–1.45x** wall-clock (**1.14x–1.22x** CPU) from pipelined BGZF overlap, single-op CIGAR fast path, and direct pre-reserved buffer emission.

## Architecture

- **Zero-Allocation Parallel Block-Level BGZF Engine (`src/bgzf.rs`):** scans independent RFC 1952 `BC` block boundaries in a reusable compressed I/O buffer, decompresses L3-cache-sized batches in parallel via pure-Rust `zlib-rs` with full `crc32fast` CRC32 validation, and overlaps decompression of batch `k+1` with BAM scanning of batch `k` via deadlock-free `rayon::join` double-buffering.
- **Runtime-Dispatched C11 SIMD (`csrc/`):** vectorized `vpshufb` 4-bit BAM sequence decoding, fused reverse-complement decoding, and Phred `+33`/`-33` quality conversion across AVX-512BW+VL, AVX2, and scalar backends.
- **Zero-Copy BAM Scanning & Direct Parallel Compression (`src/bam.rs`, `src/cmd/`):**
  - `flagstat`, `view -c`, `index`, and `depth` scan binary BAM record headers directly in place without decoding sequences or qualities.
  - `depth` uses an O(1)-span rolling difference-array ring buffer (`< 8 MB` RSS on any genome size) with exact `D`/`N`/low-quality zero-depth semantics.
  - `sort` packs `(tid, pos, rev_strand)` into a single 64-bit sort key matching `samtools 1.7` tie-breaking, sorts in parallel, and compresses independent `65280`-byte BGZF blocks directly from the sorted record slab.

## Drop-In Usage

Use `samtools-fast` directly or place `wrappers/samtools` on your `PATH`:

```sh
samtools flagstat -@ 15 aligned.sorted.bam
samtools view -b -@ 15 -o out.bam input.sam
samtools sort -@ 15 -o aligned.sorted.bam aligned.bam
samtools index -@ 15 aligned.sorted.bam
samtools idxstats aligned.sorted.bam
samtools view aligned.sorted.bam chr1:100000-200000
samtools depth -@ 15 aligned.sorted.bam > depth.tsv
samtools fastq -@ 15 -1 r1.fq -2 r2.fq aligned.nsorted.bam
samtools faidx ref.fa chr1:1-1000
samtools quickcheck aligned.sorted.bam
samtools merge -f -@ 15 merged.bam part1.bam part2.bam
```

## Requirements & Build

- Rust toolchain (1.75+) and a C11 compiler (`cc` / `gcc` / `clang`). No `htslib`, `zlib`, `bzip2`, `lzma`, or `ncurses` headers or shared libraries are required.

```sh
cargo build --release
cargo test --release
```

## License

MIT License. See [LICENSE](LICENSE).
