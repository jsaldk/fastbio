# fimo-fast

> **Original tool:** MEME Suite `fimo` and `mast` 4.11.x — https://meme-suite.org/
> **Original authors:** Charles E. Grant, Timothy L. Bailey, William Stafford Noble (FIMO, 2011); Timothy L. Bailey, Michael Gribskov (MAST, 1998).
> **Papers:** Grant, Bailey & Noble, *Bioinformatics* 27(7):1017–1018 (2011), https://doi.org/10.1093/bioinformatics/btr064 · Bailey & Gribskov, *Bioinformatics* 14(1):48–54 (1998), https://doi.org/10.1093/bioinformatics/14.1.48
> **Upstream license:** MEME Suite License (non-commercial academic/research free; commercial license available). This repository is an independent clean-room MIT-licensed reimplementation built solely from published algorithms and black-box CLI behavior.
>
> This native clean-room implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their papers!

## What it is

`fimo-fast` is a clean-room, zero-external-crate Rust (`std`-only) + C11 SIMD (runtime CPUID dispatch for AVX-512, AVX2, and scalar) + optional dual CUDA 13 / CUDA 12 (`dlopen`) multi-call drop-in for MEME Suite **`fimo`** and **`mast`** (DNA and protein motif scanning with exact dynamic-programming p-values, Benjamini-Hochberg q-values, and Bailey-Gribskov combined sequence E-values).

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM):** runs immediately with zero GPU initialization or `dlopen` overhead unless the user explicitly opts in via `--device gpu`, `--gpu 1`, or `--device auto`.
- **Mathematically exact `vpshufb` upper-bound SIMD prefilter + exact `int16`/`int32` scoring:** quantizes each integer-scaled (`range = 1000`) log-odds PSSM column into a conservative `uint8` upper-bound table (`sum_j ceil(col_max_j / D) <= 254`, zero false negatives), scanning 32 (AVX2) or 64 (AVX-512) positions simultaneously across both DNA strands in a single fused pass (and two-LUT 20-letter `vpshufb` for proteins) with `O(H log H)` `BTreeMap` non-overlapping hit resolution in MAST.
- **Exact DP p-values, BH q-values, and log-space combined E-values:** exact integer-scaled DP PDF→CDF survival tables, per-motif Benjamini-Hochberg q-values, and underflow-free log-space Bailey-Gribskov product-of-p-values `Q_m(P) = P * sum_{k=0}^{m-1} (-ln P)^k / k!`.
- **Native plain and `.gz` FASTA + MEME v4/v5 support:** built-in zero-dependency RFC 1951/1952 gzip reader; supports DNA (`ACGT`, both strands or `--norc`/`-norc`/`-sep`) and Protein (`20` amino acids).
- **100% byte-exact internal determinism:** identical SHA-256 outputs across CPU 1t, CPU 16t, scalar, AVX2, gzipped input, cgroup-oversubscribed `taskset -c 0 -t 8`, CUDA 13, and CUDA 12 on NVIDIA L40, L4, and RTX A5000.
- **Self-contained binary:** links only `libc`, `libm`, and `libgcc_s`. Optional CUDA 13 (`libfimo_fast_cuda.so`, `sm_75..sm_120` + `compute_120` PTX) and CUDA 12 (`libfimo_fast_cuda_cu12.so`, `sm_75..sm_90` + `compute_90` PTX) libraries link only `libc`.

## Speed & Parity

Benchmarked head-to-head against unmodified MEME Suite 4.11.2 `fimo` and `mast` on real public biological datasets:

- **DNA genome:** 37.9 Mbp *Aspergillus oryzae* RIB40 genome (12 sequences, both `+`/`-` strands, 75.8 Mbp effective scan) × 20 and 50 JASPAR-style TFBS motifs (`--thresh 1e-4` / `-mt 1e-4 -ev 10`).
- **Protein database:** 50,000 UniProtKB/Swiss-Prot proteins (18.6 M aa) × 20 enzyme active-site / PROSITE-style protein motifs (`--thresh 1e-4` / `-mt 1e-4 -ev 10`; selenocysteine `U`/`O` normalized to `X` for stock MAST compatibility).

### CPU Mode (Default `--device cpu`, 0 MiB VRAM — AMD EPYC 7452, AVX2)

| Program & Workload | Stock MEME 4.11.2 (1t) | `fimo-fast` CPU (1t) | `fimo-fast` CPU (16t) | Speedup (1t / 16t) | RAM Before → After | Parity (Recall / Score `r` / `log10(p)` `r`) |
|---|---|---|---|---|---|---|
| `fimo` DNA 37.9 Mbp × 20 motifs | 186.35 s | 1.16 s | 0.75 s | **161x / 248x** | 5 MB → 113 MB | 99.90% / `r=0.99998` / `r=0.99994` |
| `fimo` DNA 37.9 Mbp × 50 motifs | 466.99 s | 1.67 s | 1.05 s | **280x / 445x** | 4 MB → 115 MB | 99.82% / `r=0.99998` / `r=0.99995` |
| `fimo` Protein 50k SP × 20 motifs | 38.04 s | 0.68 s | 0.31 s | **56x / 123x** | 14 MB → 98 MB | 99.84% / `r=0.99999` / `r=0.99999` |
| `mast` DNA 37.9 Mbp × 20 (`-hit_list`) | 58.88 s | 0.93 s | 0.68 s | **63x / 87x** | 83 MB → 113 MB | 99.24% / `r=0.9999`* / `r=0.99939` |
| `mast` Protein 50k SP × 20 (`-hit_list`) | 9.78 s | 1.10 s | 0.45 s | **8.9x / 21.7x** | 294 MB → 142 MB | 99.09% / `r=0.99982` / `r=0.99953` |
| `mast` Protein 50k SP × 20 (`-oc` E-vals) | 8.95 s | — | 0.40 s | **— / 22.4x** | 18 MB → 142 MB | 99.44% / `r_logE=0.99891` |

\* Median absolute score difference against stock `mast` on DNA is `0.032` bits (stock `mast 4.11.2` exhibits a negative-score overflow outlier on one `N`-adjacent site while preserving `p = 1.34e-6`). FIMO directory mode (`--oc` on 2 Mbp *A. oryzae*) matches `99.88%` recall with `r_logQ = 0.9967`.

### v0.2.0 CPU Optimizations (`v0.1.0` → `v0.2.0`, AMD EPYC 7452, AVX2)

Measured on synthetic 30 Mbp DNA (12 seqs × 50 motifs, both strands) and 40k protein (14 M aa × 20 motifs) benchmarks, 3-run median, pure CPU default (`--device cpu`, 0 MiB VRAM), 100% byte-exact SHA-256 parity vs `v0.1.0` and across `1t == 8t == 16t`:

| Program & Workload | `v0.1.0` | `v0.2.0` | Speedup | RSS Before → After | Parity |
|---|---|---|---|---|---|
| `fimo` DNA 30 Mbp × 50 (1t) | 1.513 s | 1.002 s | **1.51x** | 94.8 MB → 94.8 MB | EXACT |
| `fimo` DNA 30 Mbp × 50 (8t) | 0.923 s | 0.525 s | **1.76x** | 92.0 MB → 93.0 MB | EXACT |
| `fimo` DNA 30 Mbp × 50 (16t) | 0.873 s | 0.493 s | **1.77x** | 93.0 MB → 93.0 MB | EXACT |
| `fimo` Protein 40k × 20 (1t) | 0.695 s | 0.630 s | **1.10x** | 76.0 MB → 76.0 MB | EXACT |
| `fimo` Protein 40k × 20 (8t) | 0.446 s | 0.369 s | **1.21x** | 76.0 MB → 76.0 MB | EXACT |
| `fimo` Protein 40k × 20 (16t) | 0.424 s | 0.340 s | **1.25x** | 76.0 MB → 76.0 MB | EXACT |
| `mast` DNA 30 Mbp × 50 (1t) | 1.312 s | 0.894 s | **1.47x** | 94.0 MB → 94.0 MB | EXACT |
| `mast` DNA 30 Mbp × 50 (8t) | 0.740 s | 0.426 s | **1.74x** | 94.0 MB → 94.0 MB | EXACT |
| `mast` DNA 30 Mbp × 50 (16t) | 0.701 s | 0.394 s | **1.78x** | 94.0 MB → 94.0 MB | EXACT |
| `mast` Protein 40k × 20 (1t) | 0.970 s | 0.961 s | **1.01x** | 76.0 MB → 76.0 MB | EXACT |
| `mast` Protein 40k × 20 (8t) | 0.409 s | 0.365 s | **1.12x** | 88.0 MB → 76.0 MB | EXACT |
| `mast` Protein 40k × 20 (16t) | 0.379 s | 0.306 s | **1.24x** | 113.0 MB → 76.0 MB | EXACT |

Key `v0.2.0` changes:
- **2x-vector unrolled SIMD loops (AVX2 `pos += 64`, AVX-512 `pos += 128`, strictly unaligned loads):** reuses each column LUT across two independent sequence vectors, cutting L1 LUT loads in half and increasing ILP (`track_best == 0` guarded for short protein sequences so `probe` warms up at 32 lanes).
- **256-byte LUT FASTA parser with whitespace-free fast path:** cuts 30 Mbp DNA parse time from `0.444 s` to `0.150 s` (**2.96x**).
- **Zero-allocation output formatting & 256 KiB `BufWriter`:** streams numbers and matched subsequences directly without per-hit `String` allocations.
- **Hoisted per-worker protein split buffers, disjoint `SeqRange` best-score tracking, CSR hit grouping in MAST, and stack-buffered `combined_pvalue_product`:** eliminates 80k+ per-sequence allocations and drops `mast` Protein 16t peak RSS by **33%** (`113.0 MB` → `76.0 MB`).

### GPU Mode (Opt-In `--device gpu` / `--gpu 1`, Dual CUDA 13 & CUDA 12)

Measured on GPU shards (end-to-end wall time including single-threaded FASTA parsing & TSV output, with pure GPU scan kernel time in parentheses). Output is 100% byte-identical (`sha256sum`) to CPU 1t/16t on every GPU and CUDA version.

| Program & Workload | Stock MEME 4.11.2 | L40 (CU13 / CU12) | L4 (CU13 / CU12) | RTX A5000 (CU13 / CU12) | End-to-End / GPU-Scan Speedup (L40) | Peak VRAM (L40 / L4 / A5000) |
|---|---|---|---|---|---|---|
| `fimo` DNA 37.9 Mbp × 20 | 186.35 s | 1.33 s / 1.27 s (0.073 s) | 1.39 s / 1.48 s (0.155 s) | 1.32 s / 1.27 s (0.103 s) | **147x** (**2,553x** scan) | 478 / 238 / 256 MiB |
| `fimo` DNA 37.9 Mbp × 50 | 466.99 s | 1.58 s / 1.56 s (0.123 s) | 1.95 s / 1.95 s (0.323 s) | 1.70 s / 1.62 s (0.191 s) | **299x** (**3,797x** scan) | 478 / 238 / 256 MiB |
| `fimo` Protein 50k SP × 20 | 38.04 s | 0.97 s / 0.78 s (0.048 s) | 0.90 s / 0.76 s (0.069 s) | 0.81 s / 0.68 s (0.047 s) | **49x** (**793x** scan) | 478 / 238 / 256 MiB |
| `mast` DNA 37.9 Mbp × 20 | 58.88 s | 1.27 s / 1.27 s (0.077 s) | 1.40 s / 1.40 s (0.163 s) | 1.85 s / 1.15 s (0.084 s) | **46x** (**765x** scan) | 478 / 238 / 256 MiB |
| `mast` Protein 50k SP × 20 | 9.78 s | 1.18 s / 0.77 s (0.054 s) | 0.78 s / 0.96 s (0.053 s) | 0.79 s / 0.75 s (0.051 s) | **12.7x** (**181x** scan) | 478 / 238 / 256 MiB |

*Note:* Pure CPU mode (`--device cpu`, 0 MiB VRAM) is already I/O-bound at `0.3–1.0 s` end-to-end on 16 cores and is the recommended default; `--device gpu` shines on 1–2 CPU-core containers or very large multi-hundred-motif cohorts where the GPU kernel sustains `>3,700x` scanning throughput in `< 0.5 GiB` VRAM.

## Drop-in Usage

`fimo-fast` dispatches automatically on `argv[0]` (`fimo`, `fimo-fast`, `mast`, `mast-fast`) or via explicit subcommand (`fimo-fast fimo ...` / `fimo-fast mast ...`):

```bash
# Drop-in fimo (pure CPU by default, 0 MiB VRAM)
fimo --thresh 1e-4 --oc fimo_out motifs.meme genome.fna
fimo --text --thresh 1e-4 --bgfile motif-file motifs.meme genome.fna.gz > hits.tsv
fimo --qv-thresh --thresh 0.05 --parse-genomic-coord --oc fimo_out motifs.meme promoters.fa

# Drop-in mast (pure CPU by default, 0 MiB VRAM)
mast -ev 10.0 -mt 0.0001 -oc mast_out motifs.meme proteome.faa
mast -nostatus -hit_list -mt 1e-4 motifs.meme genome.fna > mast_hits.txt
mast -sep -comp -bfile bg.txt -oc mast_out motifs.meme genome.fna

# Opt-in GPU acceleration (dual CUDA 13 / CUDA 12 loaded via dlopen)
fimo --text --thresh 1e-4 --device gpu motifs.meme genome.fna > hits.tsv
mast -nostatus -hit_list -mt 1e-4 --gpu 1 motifs.meme genome.fna > mast_hits.txt

# Diagnostics and automatic CPU fallback
fimo-fast --info
CUDA_VISIBLE_DEVICES="" fimo --text --device auto motifs.meme genome.fna > hits.tsv
```

Supported upstream CLI flags:
- **`fimo`:** `--thresh`, `--qv-thresh`, `--max-stored-scores`, `--norc`, `--max-strand`, `--motif`, `--motif-pseudo`, `--bgfile` (`motif-file`, `uniform`, `nrdb`, or file), `--parse-genomic-coord`, `--no-qvalue`, `--skip-matched-sequence`, `--text`, `--o`, `--oc`, `--verbosity`, `--alpha`, `--version`, `-` stdin.
- **`mast`:** `-ev`, `-mt`, `-hit_list`, `-nostatus`, `-norc`, `-sep`, `-comp`, `-bfile`, `-m`, `-mi`, `-c`, `-mev`, `-best`, `-seqp`, `-w`, `-text`, `-notext`, `-nohtml`, `-remcorr`, `-minseqs`, `-mv`, `-df`, `-dl`, `-o`, `-oc`, `-version`.
- **Acceleration flags (both tools):** `-t`/`--threads`, `--device cpu|gpu|gpu:N|auto`, `--gpu 0|1|N`, `--info`.

Environment variables:
- `FIMO_FAST_CUDA_LIB`: explicit path to `libfimo_fast_cuda.so` or `libfimo_fast_cuda_cu12.so`.
- `FIMO_FAST_CUDA_DIR`: directory searched first for CUDA libraries.
- `FIMO_FAST_SIMD`: override runtime CPUID dispatch (`avx512`, `avx2`, `scalar`).
- `FIMO_FAST_VERBOSE=1`: print parse/scan/total stage timings to stderr.

## Verified Byte-Exact Determinism

Identical SHA-256 outputs verified across all 14 configurations:

- CPU 1t == CPU 16t == `FIMO_FAST_SIMD=scalar` == `FIMO_FAST_SIMD=avx2` == `.fna.gz` == `taskset -c 0 -t 8`
- NVIDIA L40 (CU13 & CU12) == NVIDIA L4 (CU13 & CU12) == NVIDIA RTX A5000 (CU13 & CU12) == `CUDA_VISIBLE_DEVICES="" --device auto` == Default `--device cpu` (0 MiB VRAM)

## Requirements and Build

- Linux x86-64 (portable build without `-march=native`; runtime CPUID selects AVX-512, AVX2, or scalar).
- Rust 1.70+ (zero external crates; builds completely offline with `--offline`) and a C11 compiler (`gcc`/`clang`).
- Optional GPU support: NVIDIA driver supporting CUDA 12 or 13 and compute capability >= 7.5 (Turing through Blackwell). No CUDA toolkit is required at runtime.

```bash
cargo build --release --offline
cargo test --release --offline
scripts/build_cuda.sh lib /usr/local/cuda-13 /usr/local/cuda-12
scripts/stage_dist.sh dist target/release/fimo-fast lib
```

## License

MIT License. See [LICENSE](LICENSE).
