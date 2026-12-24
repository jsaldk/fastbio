# bamtools-fast

> **Original Tool:** BamTools v2.3.0 (`https://github.com/pezmaster31/bamtools`)
> **Original Authors:** Derek Barnett, Erik Garrison, Michael Stromberg (Marth Lab, Biology Dept., Boston College)
> **Paper:** Barnett, D.W., Garrison, E.K., Quinlan, A.R., Strömberg, M.P. & Marth, G.T. (2011). *BamTools: a C++ API and toolkit for analyzing and managing BAM files.* Bioinformatics, 27(12), 1691–1692.
> **Upstream License:** MIT License
>
> This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!

A clean-room MIT-licensed **pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512/AVX2/PCLMULQDQ/scalar + optional dual CUDA 13/12** drop-in replacement for BamTools v2.3.0.

- **Zero external Rust crates:** `Cargo.toml` has an empty `[dependencies]` section.
- **Minimal dynamic links:** `ldd bamtools-fast` links only `libc.so.6` and `libgcc_s.so.1` (no `libz`, no `libstdc++`, no hard CUDA link).
- **Pure CPU default:** `--device cpu` uses `0 MiB` VRAM and zero `libcuda` loads (`LD_DEBUG=libs`).
- **AVX-512 safe:** C11 AVX-512 kernels use unaligned loads/stores (`aligned_zmm_mem_ops == 0`) with runtime CPUID/XGETBV dispatch (`auto`, `avx512`, `avx2`, `scalar`).
- **Hardware-accelerated CRC32:** Runtime CPUID-gated `PCLMULQDQ` + `SSE4.1` IEEE CRC32 with thread-safe `const` slicing-by-8 fallback.
- **Streaming bounded-window BGZF (v0.2.0):** Stack-allocated two-level 10-bit Huffman inflate with register-local bit-buffer loop, single-block streaming at `--threads 1`, persistent worker pool over bounded sliding batches at `--threads N`, and streaming BGZF output for `filter`.
- **Dual CUDA 13/12 plugins (opt-in):** `libbamtools_fast_cuda.so` (`sm_75`–`sm_120` + `compute_120` PTX) and `libbamtools_fast_cuda_cu12.so` (`sm_75`–`sm_90` + `compute_90` PTX), loaded dynamically via `dlopen("libcuda.so.1")` using the pure C CUDA Driver API (`ldd` links `libc.so.6` only).

## Benchmark Summary (v0.2.0)

Fixture: 500,000 paired-end reads (100 bp, mixed flags/CIGARs/tags, 3 references, 59 MB BGZF compressed, 111 MB uncompressed). Whole-command wall time including startup, I/O, and compression/decompression.

### CPU Benchmark (64-core AMD EPYC, AVX2 + PCLMULQDQ, warm cache)

`stats` and `count` are medians of 5 interleaved runs (range in parentheses). Other commands are single warm-cache runs.

```text
Command                  Stock 2.3.0    Fast 1t    Fast 16t    Speedup 1t    Speedup 16t    RSS (Stock -> 1t / 16t)      Parity
---------------------------------------------------------------------------------------------------------------------------------------------------
stats                    0.66 s         0.50 s     0.10 s      1.32x         6.60x          4 MB -> 2 MB / 8 MB          BYTE-EXACT (0ca79e2f011d)
count                    0.64 s         0.50 s     0.10 s      1.28x         6.40x          4 MB -> 2 MB / 7 MB          EXACT (500,000)
convert -format fastq    3.86 s         0.77 s     0.36 s      5.01x         10.72x         4 MB -> 2 MB / 9 MB          BYTE-EXACT (10k: f244385dff55)
convert -format sam      2.84 s         0.81 s     0.40 s      3.51x         7.10x          4 MB -> 2 MB / 7 MB          BYTE-EXACT (10k: 68c7cf075309)
filter                   5.57 s         1.20 s     0.33 s      4.64x         16.88x         3 MB -> 2 MB / 8 MB          BYTE-EXACT (10k: 2f3828d67495)
sort                     12.18 s        1.93 s     0.69 s      6.31x         17.65x         309 MB -> 281 MB / 278 MB    EXACT count (500,000)
coverage                 11.44 s        0.58 s     0.17 s      19.72x        67.29x         3 MB -> 3 MB / 9 MB          0-based pos match*
```

### Opt-In GPU Benchmark (v0.1.0 reference, NVIDIA RTX A5000, CUDA 13 plugin)

```text
Command    CPU 16t (same host)    GPU (RTX A5000)    Speedup vs CPU    RSS (CPU -> GPU)    GPU == CPU Parity
-------------------------------------------------------------------------------------------------------------------------
stats      0.91 s                 1.70 s             0.54x             175 MB -> 290 MB    BYTE-EXACT (0ca79e2f011d)
filter     1.78 s                 2.20 s             0.81x             213 MB -> 392 MB    BYTE-EXACT (bf6a7f9e51a4)
```

> **Note:** On simple flag/MAPQ scans, opt-in GPU mode is slower than CPU because CUDA context creation and HtoD/DtoH transfers dominate; keep `--device cpu` as default.

*On synthetic unsorted-within-tie inputs, stock `bamtools 2.3.0` emits `Pileup::Run() : Data not sorted correctly!` and reports 3 extra trailing zero-depth rows (`449,673` vs `449,670` lines on the 500k fixture). Stock `bamtools 2.3.0` also aborts with `std::out_of_range` on `convert -format bed`; `bamtools-fast` succeeds cleanly.

## Supported Commands & Options

```text
bamtools [--help] [--version] [--device cpu|gpu|cuda] [--simd auto|avx512|avx2|scalar] [--threads N] COMMAND [ARGS]
```

- `stats`: `-in`, `-list`, `-insert`
- `count`: `-in`, `-list`, `-region`
- `header`: `-in`, `-list`
- `convert`: `-format fasta|fastq|sam|bed|json|yaml|pileup`, `-in`, `-list`, `-out`, `-region`, `-noheader`, `-fasta`, `-mapqual`
- `filter`: `-mapQuality`, `-isMapped`, `-isMateMapped`, `-isPaired`, `-isProperPair`, `-isDuplicate`, `-isReverseStrand`, `-isMateReverseStrand`, `-isFailedQC`, `-isPrimaryAlignment`, `-isFirstMate`, `-isSecondMate`, `-isSingleton`, `-alignmentFlag`, `-length`, `-insertSize`, `-name`, `-tag`, `-region`, `-in`, `-list`, `-out`, `-forceCompression`
- `coverage`: `-in`, `-out`
- `sort`: `-in`, `-out`, `-byname`, `-n`, `-mem`
- `merge`: `-in`, `-list`, `-out`, `-region`, `-forceCompression`
- `split`: `-in`, `-stub`, `-mapped`, `-paired`, `-reference`, `-refPrefix`, `-tag`, `-tagPrefix`

Use `wrappers/bamtools` as a drop-in replacement for `bamtools`.

## Build

```bash
# Pure-std Rust + C11 SIMD binary (no external crates required)
cargo build --release --offline

# Optional dual CUDA 13 + CUDA 12 driver-API plugins
bash cuda/build_cuda.sh dist/lib build/cuda_tmp
```

## Changelog

### v0.2.0
- Replaced full-file/full-BAM buffering in `stats`, `count`, `convert`, `filter`, and `coverage` with bounded-memory streaming BGZF decompression (`169 MB` → `2 MB` 1t / `7–9 MB` 16t peak RSS).
- Added streaming BGZF writer (`BgzfStreamWriter`) for `filter`.
- Upgraded pure-`std` RFC 1951 inflate with stack-allocated two-level 10-bit Huffman lookup tables (zero heap allocations per block), `OnceLock` fixed Huffman tables, register-local bit-buffer loop, and fast back-reference copies.
- Replaced racy lazy-init CRC32 table with a thread-safe `const` slicing-by-8 table plus runtime CPUID-gated `PCLMULQDQ` + `SSE4.1` hardware CRC32.
- Added fast block-size record counting path for `count` without `-region`.
- Used a persistent worker pool across sliding block batches for multi-threaded streaming.

## Limitations (v0.2.0)

- `filter -script` (JSON filter script files) is not yet implemented.
- Subcommands `index`, `random`, `resolve`, and `revert` are not yet implemented.
- `header` emits the raw BAM header text without re-sorting `@RG` subtags (unlike BamTools 2.3.0).
- `sort`, `merge`, and `split` still buffer the full uncompressed BAM in memory.
