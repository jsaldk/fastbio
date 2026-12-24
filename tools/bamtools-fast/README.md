# bamtools-fast

> **Original Tool:** BamTools v2.3.0 (`https://github.com/pezmaster31/bamtools`)
> **Original Authors:** Derek Barnett, Erik Garrison, Michael Stromberg (Marth Lab, Biology Dept., Boston College)
> **Paper:** Barnett, D.W., Garrison, E.K., Quinlan, A.R., Strömberg, M.P. & Marth, G.T. (2011). *BamTools: a C++ API and toolkit for analyzing and managing BAM files.* Bioinformatics, 27(12), 1691–1692.
> **Upstream License:** MIT License
>
> This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!

A clean-room MIT-licensed **pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512/AVX2/scalar + optional dual CUDA 13/12** drop-in replacement for BamTools v2.3.0.

- **Zero external Rust crates:** `Cargo.toml` has an empty `[dependencies]` section.
- **Minimal dynamic links:** `ldd bamtools-fast` links only `libc.so.6` and `libgcc_s.so.1` (no `libz`, no `libstdc++`, no hard CUDA link).
- **Pure CPU default:** `--device cpu` uses `0 MiB` VRAM and zero `libcuda` loads (`LD_DEBUG=libs`).
- **AVX-512 safe:** C11 AVX-512 kernels use unaligned loads/stores (`aligned_zmm_mem_ops == 0`) with runtime CPUID/XGETBV dispatch (`auto`, `avx512`, `avx2`, `scalar`).
- **Dual CUDA 13/12 plugins (opt-in):** `libbamtools_fast_cuda.so` (`sm_75`–`sm_120` + `compute_120` PTX) and `libbamtools_fast_cuda_cu12.so` (`sm_75`–`sm_90` + `compute_90` PTX), loaded dynamically via `dlopen("libcuda.so.1")` using the pure C CUDA Driver API (`ldd` links `libc.so.6` only).
- **Multi-threaded BGZF:** Parallel block-boundary scanning (`BC` subfield `BSIZE`), RFC 1951 inflate/deflate, and CRC32 verification.

## Benchmark Summary

Fixture: 500,000 paired-end reads (100 bp, mixed flags/CIGARs/tags, 3 references, 59 MB BGZF compressed, 111 MB uncompressed). Whole-command wall time including startup, I/O, and compression/decompression.

### CPU Benchmark (64-core AMD EPYC, AVX2)

```text
Command                  Stock 2.3.0    Fast 1t    Fast 16t    Speedup 1t    Speedup 16t    RSS (Stock -> Fast 16t)    Parity
-------------------------------------------------------------------------------------------------------------------------------------------
stats                    0.85 s         1.51 s     0.35 s      0.56x         2.43x          3 MB -> 160 MB             BYTE-EXACT (0ca79e2f011d)
count                    0.77 s         1.37 s     0.31 s      0.56x         2.48x          3 MB -> 160 MB             EXACT
convert -format fastq    5.02 s         1.51 s     0.63 s      3.32x         7.97x          3 MB -> 161 MB             BYTE-EXACT (10k suite)
convert -format sam      3.74 s         1.76 s     0.79 s      2.13x         4.73x          3 MB -> 161 MB             BYTE-EXACT (-noheader)
filter                   6.14 s         2.03 s     0.55 s      3.02x         11.16x         3 MB -> 189 MB             EXACT count (215,892)
sort                     16.42 s        3.59 s     0.79 s      4.57x         20.78x         302 MB -> 288 MB           EXACT count
coverage                 15.51 s        1.34 s     0.44 s      11.57x        35.25x         3 MB -> 159 MB             0-based pos match*
```

### Opt-In GPU Benchmark (NVIDIA RTX A5000, CUDA 13 plugin)

```text
Command    CPU 16t (same host)    GPU (RTX A5000)    Speedup vs CPU    RSS (CPU -> GPU)    GPU == CPU Parity
-------------------------------------------------------------------------------------------------------------------------
stats      0.91 s                 1.70 s             0.54x             175 MB -> 290 MB    BYTE-EXACT (0ca79e2f011d)
filter     1.78 s                 2.20 s             0.81x             213 MB -> 392 MB    BYTE-EXACT (bf6a7f9e51a4)
```

> **Note:** On 500k reads, single-thread `stats`/`count` are slower than stock `bamtools 2.3.0` because v0.1.0 buffers uncompressed BAM data in memory (`~160 MB` RSS vs `3 MB` streaming C `zlib` in stock). Opt-in GPU mode is slower than CPU because CUDA context creation and HtoD/DtoH transfers dominate simple flag/MAPQ scans; keep `--device cpu` as default.

*On synthetic unsorted-within-tie inputs, stock `bamtools 2.3.0` emits `Pileup::Run() : Data not sorted correctly!` and reports 3 extra trailing zero-depth rows (`449,132` vs `449,129` lines on the 10k fixture). Stock `bamtools 2.3.0` also aborts with `std::out_of_range` on `convert -format bed`; `bamtools-fast` succeeds cleanly.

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

## Limitations (v0.1.0)

- `filter -script` (JSON filter script files) is not yet implemented.
- Subcommands `index`, `random`, `resolve`, and `revert` are not yet implemented.
- `header` emits the raw BAM header text without re-sorting `@RG` subtags (unlike BamTools 2.3.0).
- BGZF decompression buffers the full uncompressed BAM in memory (`~1.5x` uncompressed size) for parallel block dispatch; streaming chunked mode is planned for v0.2.0.
