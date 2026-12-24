# cufflinks-fast (v0.2.0)

Clean-room MIT, zero-dependency (std-only Rust + C11 AVX-512/AVX2/scalar + optional dual CUDA 13/12 Driver API via `dlopen`) drop-in replacement for **Cufflinks v2.2.1** RNA-seq transcript assembly and FPKM abundance estimation.

## Highlights

- **Pure-Rust RFC 1952/1951 BGZF BAM & SAM reader** (zero `libz`, zero `htslib`).
- **De novo & reference-guided overlap DAG + minimum path cover** (Kuhn bipartite matching with maximal compatible upstream/downstream extension through shared splice junctions).
- **C11 AVX-512 / AVX2 / scalar SIMD EM abundance estimator** using unaligned intrinsics only (`_mm512_loadu_pd` / `_mm512_storeu_pd`, `aligned_zmm_mem_ops == 0`).
- **Optional dual CUDA 13 / CUDA 12 Driver API acceleration** (`libcufflinks_fast_cuda.so` for `sm_75..120` + `sm_120` PTX, `libcufflinks_fast_cuda_cu12.so` for `sm_75..90` + `sm_90` PTX), loaded strictly via `dlopen("libcuda.so.1")` when `--device gpu` or `--gpu 1` is passed (`0` CUDA libraries opened in default `--device cpu` mode; `ldd` links `libc.so.6` only).
- **Exact Cufflinks v2.2.1 outputs:** `transcripts.gtf`, `isoforms.fpkm_tracking`, `genes.fpkm_tracking`.
- **Tiny static footprint:** ~625 KB binary vs ~38 MB stock Cufflinks v2.2.1 (61x smaller).

## CLI Usage

```sh
cufflinks [options] <hits.sam|hits.bam>
```

Standard Cufflinks flags: `-o/--output-dir`, `-p/--num-threads`, `-G/--GTF`, `-g/--GTF-guide`, `-L/--label`, `-m/--frag-len-mean`, `-s/--frag-len-std-dev`, `-F/--min-isoform-fraction`, `-j/--pre-mrna-fraction`, `-I/--max-intron-length`, `--min-intron-length`, `--min-frags-per-transfrag`, `--max-mle-iterations`, `--overlap-radius`, `--max-bundle-length`, `--max-bundle-frags`, `-u/--multi-read-correct` (2-pass multi-read rescue EM), `-b/--frag-bias-correct <fasta>` (validates FASTA path and warns; full Roberts et al. hexamer bias modeling is pending), `--no-effective-length-correction`, `--no-length-correction`, `-q/--quiet`, `--no-update-check`, `-v/--version`, `-h/--help`.

Additional flags:

- `--device cpu|gpu|auto` (default `cpu`)
- `--gpu 0|1`
- `--simd auto|avx512|avx2|scalar` (default `auto`)

## Benchmarks (600 genes, 1,736 isoforms, 200,000 paired-end spliced reads)

### CPU (vs Stock Cufflinks v2.2.1, 16 threads, 600 genes, 200,000 paired-end reads)

| Workload | Stock v2.2.1 | cufflinks-fast v0.1.0 | cufflinks-fast v0.2.0 (SAM) | cufflinks-fast v0.2.0 (BAM) | Speedup vs Stock | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `-G` Reference quant | 3.36 s | 0.25 s / 0.20 s | **0.17 s** | **0.19 s** | **17.7x – 19.8x** | 39.4 MB -> **19.5 MB** |
| De novo assembly | 2.55 s | 0.28 s / 0.22 s | **0.20 s** | **0.21 s** | **12.1x – 12.8x** | 45.7 MB -> **19.5 MB** |

v0.2.0 highlights: zero-copy byte-level SAM parser with 1-entry chrom cache, compact 32-byte `Alignment` struct (-20% alignment RAM, -32% peak RSS vs v0.1.0), reused equivalence-class scratch buffers, `-u/--multi-read-correct` 2-pass multi-read rescue EM, validated `-b/--frag-bias-correct` diagnostics, and 0 compiler warnings (`-D warnings` / `-Wall -Wextra -Werror`).

### GPU (NVIDIA L40, Driver API shim, whole-command wall incl. CUDA init)

| Workload | Backend | Wall Time | Peak RSS | Output Parity |
|---|---|---:|---:|---|
| `-G` Reference quant (SAM) | CUDA 13 (`sm_89`) | 1.02 s | 183 MB | Bit-exact SHA-256 vs CPU |
| `-G` Reference quant (BAM) | CUDA 13 (`sm_89`) | 0.88 s | 183 MB | Bit-exact SHA-256 vs CPU |
| De novo assembly (SAM) | CUDA 13 (`sm_89`) | 0.76 s | 183 MB | Identical transcript set |
| `-G` Reference quant (SAM) | CUDA 12 (`sm_89`) | 2.10 s | 183 MB | Bit-exact SHA-256 vs CPU |

### Accuracy & Determinism

- Reference-guided (`-G`) FPKM vs Stock Cufflinks v2.2.1 (`n = 1,736` isoforms):
  - **Pearson `r = 0.999905`**
  - **`log1p` Pearson `r = 0.998371`**
  - **Spearman `rho = 0.999585`**
- De novo intron-chain recovery:
  - vs Stock Cufflinks v2.2.1: **recall = 0.8944, precision = 0.8349, F1 = 0.8636**
  - vs simulated ground truth: stock **F1 = 0.8732** (`R=0.7892, P=0.9772`), cufflinks-fast **F1 = 0.8338** (`R=0.7776, P=0.8988`)
- **100% SHA-256 bit-exact determinism** across CPU 1t, CPU 16t, scalar, AVX2, `taskset -c 0 -p 8`, `CUDA_VISIBLE_DEVICES="" --device auto`, BGZF BAM, CUDA 13, and CUDA 12.

## Building

```sh
cargo build --release
cargo test --release
```

Optional CUDA Driver API shims:

```sh
./scripts/build_cuda.sh cu13 dist/lib/libcufflinks_fast_cuda.so /usr/local/cuda-13
./scripts/build_cuda.sh cu12 dist/lib/libcufflinks_fast_cuda_cu12.so /usr/local/cuda-12
```

## License

MIT. Independent clean-room implementation.
