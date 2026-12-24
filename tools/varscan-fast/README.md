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

Measured head-to-head against unmodified `java -Xmx2g -jar VarScan.v2.3.7.jar` on realistic biological mpileups (`40×–80×` depth with SNPs, insertions, deletions, strand bias, low-Q bases, and `^]`/`$`/`*`/`N` pileup tokens). CPU runs measured on a 64-core AMD EPYC 7452 (AVX2); GPU runs measured on NVIDIA L40 (CUDA 13 & CUDA 12 shims) and NVIDIA RTX A5000 (CUDA 12 shim).

```text
Workload                       Mode                Speedup   Time Before -> After    RAM Before -> After     Parity vs Stock
----------------------------------------------------------------------------------------------------------------------------------
mpileup2snp  500k loci (VCF)   CPU 1t (AVX2)         28.2x   12.406s -> 0.439s       1545.9 ->  76.0 MiB     100% SHA-256 exact
mpileup2snp  500k loci (VCF)   CPU 16t (AVX2)       191.8x   12.406s -> 0.065s       1545.9 ->  66.0 MiB     100% SHA-256 exact
mpileup2snp  500k loci (VCF)   GPU L40 (CU13)        14.2x   12.406s -> 0.873s       1545.9 -> 282.3 MiB     100% SHA-256 exact
mpileup2snp  500k loci (VCF)   GPU RTX A5000 (CU12)  18.3x   12.406s -> 0.678s       1545.9 -> 287.7 MiB     100% SHA-256 exact

mpileup2indel 500k loci (VCF)  CPU 1t (AVX2)         32.4x   12.733s -> 0.393s       1548.6 ->  75.0 MiB     100% SHA-256 exact
mpileup2indel 500k loci (VCF)  CPU 16t (AVX2)       213.8x   12.733s -> 0.060s       1548.6 ->  66.0 MiB     100% SHA-256 exact

mpileup2cns --variants 1 500k  CPU 1t (AVX2)         30.6x   12.750s -> 0.417s       1488.1 ->  78.0 MiB     100% SHA-256 exact
mpileup2cns --variants 1 500k  CPU 16t (AVX2)       192.1x   12.750s -> 0.066s       1488.1 ->  65.0 MiB     100% SHA-256 exact

mpileup2snp  2M loci (VCF)     CPU 1t (AVX2)         25.8x   42.759s -> 1.656s       1554.0 -> 305.0 MiB     100% SHA-256 exact
mpileup2snp  2M loci (VCF)     CPU 16t (AVX2)       197.8x   42.759s -> 0.216s       1554.0 -> 289.0 MiB     100% SHA-256 exact
mpileup2snp  2M loci (VCF)     GPU L40 (CU13)        23.9x   42.759s -> 1.791s       1554.0 -> 502.9 MiB     100% SHA-256 exact
mpileup2snp  2M loci (VCF)     GPU RTX A5000 (CU12)  28.0x   42.759s -> 1.527s       1554.0 -> 506.7 MiB     100% SHA-256 exact

mpileup2snp  500k x 4-sample   CPU 1t (AVX2)         33.1x   34.717s -> 1.050s       1581.5 -> 191.0 MiB     100% SHA-256 exact
mpileup2snp  500k x 4-sample   CPU 16t (AVX2)       259.1x   34.717s -> 0.134s       1581.5 -> 178.0 MiB     100% SHA-256 exact
mpileup2snp  500k x 4-sample   GPU L40 (CU13)        25.9x   34.717s -> 1.341s       1581.5 -> 389.0 MiB     100% SHA-256 exact
mpileup2snp  500k x 4-sample   GPU RTX A5000 (CU12)  32.9x   34.717s -> 1.055s       1581.5 -> 392.3 MiB     100% SHA-256 exact

somatic --mpileup 1 500k (VCF) CPU 1t (AVX2)         32.7x   19.158s -> 0.586s       1443.7 -> 122.0 MiB     100% SHA-256 exact
somatic --mpileup 1 500k (VCF) CPU 16t (AVX2)       213.9x   19.158s -> 0.090s       1443.7 -> 114.0 MiB     100% SHA-256 exact
somatic --mpileup 1 500k (VCF) GPU L40 (CU13)        14.5x   19.158s -> 1.324s       1443.7 -> 350.6 MiB     100% SHA-256 exact
somatic --mpileup 1 500k (VCF) GPU RTX A5000 (CU12)  22.7x   19.158s -> 0.844s       1443.7 -> 353.8 MiB     100% SHA-256 exact

readcounts   500k loci         CPU 1t (AVX2)         20.1x   10.324s -> 0.513s       1381.7 ->  74.0 MiB     100% exact (SNP/ref)
filter       90k variants      CPU 1t                11.7x    1.049s -> 0.090s        251.0 ->   8.0 MiB     100% SHA-256 exact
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
