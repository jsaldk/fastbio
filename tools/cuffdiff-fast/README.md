# cuffdiff-fast

**Original Tool:** Cufflinks v2.2.1 (`cuffdiff`, `cuffquant`, `cuffnorm`) by Cole Trapnell, Brian A. Williams, Geo Pertea, Ali Mortazavi, Gordon Kwan, Marijke J. van Baren, Steven L. Salzberg, Barbara J. Wold, and Lior Pachter (*Nature Biotechnology* 2010; *Nature Biotechnology* 2013). Upstream license: Boost Software License 1.0.

This independent clean-room MIT implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original Cufflinks authors. Please cite their papers when using differential expression results in publications.

## Highlights

- **Pure-`std` Rust (zero external crates)** + C11 runtime-dispatched **AVX-512 / AVX2 / scalar** kernels (`_mm512_loadu_pd` / `_mm512_storeu_pd` unaligned-only, `aligned_zmm_mem_ops == 0`).
- **Pure-Rust RFC 1952/1951 BGZF BAM & plain SAM reader** (zero `libz`, zero `htslib`).
- **Multi-call drop-in binary** dispatching `cuffdiff`, `cuffquant`, and `cuffnorm` via `argv[0]` basename or subcommand.
- **Real statistical differential expression engine:** truncated-normal effective transcript length, EM isoform abundance estimation, deterministic bootstrap EM-assignment uncertainty variance, library normalization (`geometric`, `quartile`, `classic-fpkm`), overdispersion modeling (`pooled`, `per-condition`, `blind`, `poisson`), two-sided Wald test with `erfc` p-values, Benjamini-Hochberg FDR q-values, and Jensen-Shannon isoform switching (`splicing.diff`).
- **Optional dual CUDA 13 / CUDA 12 Driver API acceleration** (`libcuffdiff_fast_cuda.so` for `sm_75..120` + `compute_120` PTX; `libcuffdiff_fast_cuda_cu12.so` for `sm_75..90` + `compute_90` PTX) loaded dynamically via `dlopen("libcuda.so.1")` only when `--device gpu|cuda|auto` is passed (`libc.so.6` only; `0` `libcuda` hits in default `--device cpu` mode).
- **Tiny footprint:** 684 KB stripped binary (`libm`, `libgcc_s`, `libc` only) vs ~34 MB stock `cuffdiff`.

## CLI Usage

```sh
cuffdiff [options] <transcripts.gtf> <s1_r1.sam|bam|cxb[,...]> <s2_r1.sam|bam|cxb[,...]>
cuffquant [options] <transcripts.gtf> <sample_hits.sam|bam>
cuffnorm [options] <transcripts.gtf> <s1_r1.cxb[,...]> <s2_r1.cxb[,...]>
```

Supports standard Cufflinks v2.2.1 flags (`-o`, `-L`, `-p`, `--FDR`, `-c`, `--library-type`, `--dispersion-method`, `--library-norm-method`, `--compatible-hits-norm`, `--total-hits-norm`, `--no-diff`, `--no-js-tests`, `-T`, `-m`, `-s`, `--max-mle-iterations`, `--num-frag-count-draws`, `--seed`, `--no-effective-length-correction`, `--no-length-correction`, `-q`, `--no-update-check`, `-b`, `-u`, `-N`, `--version`, `-h`), plus:

- `--device cpu|gpu|cuda|auto` (default `cpu`)
- `--gpu 0|1`
- `--simd auto|avx512|avx2|scalar` (default `auto`)

## Benchmarks

Matched multi-exon eukaryotic RNA-seq fixture: 600 genes, 1,543 isoforms, 2 conditions x 3 replicates, 350,942 paired-end spliced fragments (701,884 alignments), planted up/down/null DE fold-changes and isoform switching. Whole-command wall time including startup and I/O.

### CPU (vs Stock Cufflinks v2.2.1)

| Workload | Threads | Stock v2.2.1 | cuffdiff-fast | Speedup | Peak RSS (Before -> After) |
|---|---:|---:|---:|---:|---:|
| `cuffdiff` (SAM) | 16 | 109.11 s | **0.21 s** | **519.6x** | 325.7 MB -> **44.8 MB** |
| `cuffdiff` (BAM) | 16 | 109.11 s | **0.20 s** | **545.6x** | 325.7 MB -> **49.2 MB** |
| `cuffdiff` (SAM) | 1 | 191.69 s | **1.10 s** | **174.3x** | 53.0 MB -> **19.4 MB** |
| `cuffquant` (per rep) | 4 | — | **0.09–0.13 s** | — | 8–14 MB |
| `cuffnorm` (from `.cxb`) | 4 | — | **0.02 s** | — | 3.1 MB |
| `cuffdiff` (from `.cxb`) | 4 | — | **0.05 s** | — | 5.1 MB |

### GPU (NVIDIA RTX A5000, `sm_86`, whole-command wall incl. CUDA init & transfers)

| Workload | Backend | Wall Time | Peak RSS | vs Stock 16t | Parity vs CPU |
|---|---|---:|---:|---:|---|
| `cuffdiff` (SAM, 16t IO) | CUDA 13 (`libcuffdiff_fast_cuda.so`) | 1.67 s | 210.3 MB | **65.3x** | **Bit-exact SHA-256** |
| `cuffdiff` (SAM, 16t IO) | CUDA 12 (`libcuffdiff_fast_cuda_cu12.so`) | 6.49 s | 199.2 MB | **16.8x** | **Bit-exact SHA-256** |

> Note: On small-to-medium cohorts (600 genes), CPU mode (`0.21 s`) is faster than GPU mode (`1.67 s` CU13 / `6.49 s` CU12) because CUDA context initialization dominates total runtime. GPU mode accelerates large batched EM + bootstrap resampling workloads once kernel runtime exceeds driver startup.

### Accuracy & Determinism

- **Gene DE vs planted truth:** stock ROC-AUC `0.9999` (`TP=180, FP=15, FN=0, F1=0.9600`) vs `cuffdiff-fast` ROC-AUC **`0.9999`** (`TP=180, FP=28, FN=0, F1=0.9278`).
- **Isoform DE vs planted truth:** stock ROC-AUC `0.9056` (`TP=233, FP=3, FN=228, F1=0.6686`) vs `cuffdiff-fast` ROC-AUC **`0.9447`** (`TP=361, FP=54, FN=100, F1=0.8242`).
- **Gene fast vs stock (`n = 600`):** FPKM c1 Pearson `r = 0.999736` (`rho = 0.999755`), FPKM c2 Pearson `r = 0.999934` (`rho = 0.999899`), `log2(fold_change)` Pearson `r = 0.999877` (`rho = 0.998982`), DE overlap `194 / 196`.
- **Isoform fast vs stock (`n = 1,543`):** FPKM c1 Pearson `r = 0.976945` (`rho = 0.969040`), FPKM c2 Pearson `r = 0.990605` (`rho = 0.983009`), `log2(fold_change)` Pearson `r = 0.880466` (`rho = 0.979628`), DE overlap `232 / 240`.
- **100% SHA-256 bit-exact parity** across CPU 1t, CPU 16t, `--simd avx2`, `--simd scalar`, BGZF BAM, `.cxb` workflow, CUDA 13, and CUDA 12.

## Building

```sh
cargo build --release
cargo test --release
```

Optional CUDA Driver API shims (links `libc.so.6` only):

```sh
./scripts/build_cuda.sh cu13 dist/lib/libcuffdiff_fast_cuda.so /usr/local/cuda-13
./scripts/build_cuda.sh cu12 dist/lib/libcuffdiff_fast_cuda_cu12.so /usr/local/cuda-12
```

## License

MIT. Independent clean-room implementation.
