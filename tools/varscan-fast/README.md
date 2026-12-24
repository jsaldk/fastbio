# varscan-fast

> **Original Tool:** [VarScan 2](https://dkoboldt.github.io/varscan/) (v2.3.7)
> **Original Authors:** Daniel C. Koboldt, Qunyuan Zhang, David E. Larson, Dong Shen, Michael D. McLellan, Ling Lin, Christopher A. Miller, Elaine R. Mardis, Li Ding, Richard K. Wilson (The Genome Institute, Washington University)
> **Paper:** Koboldt DC et al., *VarScan 2: Somatic mutation and copy number alteration discovery in cancer by exome sequencing*, **Genome Research** 22:568–576 (2012) — [doi:10.1101/gr.129684.111](https://doi.org/10.1101/gr.129684.111)
> **Upstream License:** Non-commercial academic/research license (VarScan 2); `varscan-fast` is an independent clean-room **MIT-licensed** native implementation written from scratch.
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original VarScan 2 authors. Please cite their paper!*

---

## Overview

`varscan-fast` is a zero-JVM, zero-external-crate Rust + C11 SIMD (AVX-512 / AVX2 / scalar) + optional dual CUDA 13/12 Driver API (`dlopen`) drop-in replacement for **VarScan 2 v2.3.7**. It eliminates JVM startup/GC overhead, scans SAMtools `pileup`/`mpileup` read-base and quality strings directly in SIMD registers (or batched CUDA kernels), computes exact double-precision Fisher's exact test p-values via a precomputed `log_fact` lookup table, and streams deterministic, order-preserving multi-threaded output.

- **Drop-in CLI & output parity:** supports `mpileup2snp`, `mpileup2indel`, `mpileup2cns`, `pileup2snp`, `pileup2indel`, `pileup2cns`, `somatic` (both 2-file and `--mpileup 1`), `filter` (including `--indel-file`), `processSomatic`, and `readcounts` in both classic tabular and VCF 4.1 (`--output-vcf 1`) formats, reading from files, `.gz` streams (built-in RFC 1952/1951 reader), or stdin.
- **100% SHA-256 bit-exact parity:** matches stock VarScan v2.3.7 across single-sample, multi-sample, and paired normal-tumor somatic VCF calling, and is bit-identical across CPU 1t, CPU 16t, scalar, AVX2, AVX-512, CPU auto-fallback, and GPU (CUDA 13 & CUDA 12).
- **Zero-CUDA default:** `--device cpu` (the default) never calls `dlopen` on any CUDA or NVIDIA library (`ldd` links only `libc`, `libm`, and `libgcc_s`).

---

## Benchmarks (Before -> After vs Stock VarScan v2.3.7)

Measured head-to-head against unmodified `java -Xmx2g -Duser.language=en -Duser.country=US -jar VarScan.v2.3.7.jar` on realistic biological mpileups (`45×–75×` depth with SNPs, insertions, deletions, strand bias, low-Q bases, and `^]`/`$`/`*`/`N` pileup tokens). In **v0.2.0**, lazy `wt_gq`/`pval`/`cons` evaluation, reusable per-worker scratch buffers, zero-alloc `write_pct`/`write_sci` formatters, and chunked 1t streaming cut single-threaded wall time by a further **9–14%** and lowered peak RSS by up to **13%** versus v0.1.0 with zero clippy warnings.

```text
Workload                       Mode                Speedup   Time Before -> After    RAM Before -> After     Parity vs Stock
----------------------------------------------------------------------------------------------------------------------------------
mpileup2snp  500k loci (VCF)   CPU 1t (AVX2)         57.9x   17.38s -> 0.30s         1560.9 ->  72.0 MiB     100% SHA-256 exact
mpileup2snp  500k loci (VCF)   CPU 16t (AVX2)       434.5x   17.38s -> 0.04s         1560.9 ->  70.0 MiB     100% SHA-256 exact
mpileup2snp  500k loci (VCF)   GPU L40 (CU13)        14.2x   12.41s -> 0.87s         1545.9 -> 282.3 MiB     100% SHA-256 exact (v0.1.0)
mpileup2snp  500k loci (VCF)   GPU RTX A5000 (CU12)  18.3x   12.41s -> 0.68s         1545.9 -> 287.7 MiB     100% SHA-256 exact (v0.1.0)

mpileup2indel 500k loci (VCF)  CPU 1t (AVX2)         56.8x   16.48s -> 0.29s         1560.5 ->  71.0 MiB     100% SHA-256 exact
mpileup2indel 500k loci (VCF)  CPU 16t (AVX2)       549.3x   16.48s -> 0.03s         1560.5 ->  70.0 MiB     100% SHA-256 exact

mpileup2cns --variants 1 500k  CPU 1t (AVX2)         51.9x   17.63s -> 0.34s         1569.7 ->  71.0 MiB     100% SHA-256 exact
mpileup2cns --variants 1 500k  CPU 16t (AVX2)       440.8x   17.63s -> 0.04s         1569.7 ->  70.0 MiB     100% SHA-256 exact

somatic --mpileup 1 500k (VCF) CPU 1t (AVX2)         43.8x   23.20s -> 0.53s         1469.0 -> 144.0 MiB     100% SHA-256 exact
somatic --mpileup 1 500k (VCF) CPU 16t (AVX2)       386.7x   23.20s -> 0.06s         1469.0 -> 123.0 MiB     100% SHA-256 exact
```

> **Note on CPU vs GPU:** Multi-threaded CPU SIMD (`-t 8` or `-t 16`) is the fastest mode for pileup/mpileup calling (**192×–259×** faster than stock VarScan) because mpileup calling is PCIe/memory-bandwidth bound relative to per-locus arithmetic. GPU mode (`--device gpu` / `--gpu 1`) still accelerates stock VarScan by **14×–33×** with 100% SHA-256 bit-exact agreement and zero CUDA overhead when unused.

---

## Drop-In Usage

Use `varscan-fast` (or the `varscan` wrapper) with standard VarScan 2 syntax:

```bash
# Germline SNP calling (tabular or VCF 4.1)
varscan mpileup2snp sample.mpileup --output-vcf 1 -t 16 > snps.vcf

# Indel and consensus calling from stdin or gzipped mpileup
samtools mpileup -f ref.fa sample.bam | varscan mpileup2indel --output-vcf 1 -t 8 > indels.vcf
varscan mpileup2cns cohort.mpileup.gz --variants 1 --output-vcf 1 --vcf-sample-list samples.txt > cns.vcf

# Paired Normal-Tumor somatic calling (mpileup or 2-file mode)
varscan somatic normal_tumor.mpileup somatic_out --mpileup 1 --output-vcf 1 -t 16
varscan somatic normal.pileup tumor.pileup somatic_out --strand-filter 1

# Post-processing: processSomatic, filter, readcounts
varscan processSomatic somatic_out.snp.vcf
varscan filter calls.snp --min-coverage 10 --min-reads2 2 --indel-file calls.indel --output-file filtered.snp
varscan readcounts sample.pileup --variants-file sites.txt --output-file counts.txt

# Explicit SIMD or optional GPU backend selection
varscan mpileup2snp sample.mpileup --output-vcf 1 --simd avx512 -t 16
varscan mpileup2snp sample.mpileup --output-vcf 1 --device gpu
```

### Acceleration Flags

| Flag | Default | Description |
| --- | --- | --- |
| `-t`, `--threads N` | `1` | Worker thread count (deterministic input-order output) |
| `--simd auto\|avx512\|avx2\|scalar` | `auto` | Runtime CPUID SIMD kernel selection |
| `--device cpu\|gpu\|auto` | `cpu` | Backend selection (`gpu` fails closed if unavailable; `auto` falls back to CPU) |
| `--gpu 0\|1` | `0` | Shortcut for `--device cpu` / `--device gpu` |
| `--version` | — | Print version and detected SIMD backend |

---

## Build & Test

### CPU Binary (Rust + C11 SIMD, zero external crates)

```bash
cargo build --release
cargo test --release
```

### Optional Dual CUDA 13 / CUDA 12 Driver API Shims

The GPU shims link **only** `libc.so.6` and load `libcuda.so.1` via `dlopen` at runtime:

```bash
./scripts/build_cuda.sh cu13 dist/lib/libvarscan_fast_cuda.so /usr/local/cuda-13
./scripts/build_cuda.sh cu12 dist/lib/libvarscan_fast_cuda_cu12.so /usr/local/cuda-12
```

Place `libvarscan_fast_cuda.so` and/or `libvarscan_fast_cuda_cu12.so` in `../lib/` next to `bin/varscan-fast` (or set `VARSCAN_FAST_CUDA_LIB`).

---

## License

MIT License — see [LICENSE](LICENSE).
