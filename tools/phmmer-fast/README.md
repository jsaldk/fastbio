# phmmer-fast

Clean-room MIT-licensed pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512 / AVX2 / scalar + opt-in dual CUDA 13/12 native drop-in replacement for the remaining HMMER 3.4 suite:

- `phmmer` — protein sequence(s) vs protein FASTA database (single-sequence BLOSUM62 Plan-7 Farrar-striped register-resident MSV + fixed-point int32 local Viterbi + HMMER 3.4-style `null2` composition-bias correction, `--tblout`, `--domtblout`)
- `nhmmscan` — dual-strand (`+`/`-`) DNA/RNA sequence(s) vs `.hmm` profile database with `null2` composition-bias correction (`--tblout`)
- `hmmfetch` — `--index <hmmfile>` + fast indexed fetch by name/accession or `-f <keyfile>` (100% byte-exact)
- `hmmstat` — HMMER 3.4 profile summary statistics (`idx name accession nseq eff_nseq M relent compKL`)
- `makehmmerdb` — fast binary DNA database builder

## Design

- **Zero external Rust crates**: pure Rust `std` only.
- **Portable runtime-dispatched C11 SIMD**: baseline x86-64 binary dispatches register-resident Farrar striped AVX-512 (`Q = 1..8`, `_mm512_loadu_*` / `_mm512_storeu_*` only, zero aligned ZMM memory ops), AVX2 (`Q = 1..10`), or scalar via cached CPUID/XGETBV.
- **`null2` composition-bias correction (v0.3.0)**: runs exact local Viterbi traceback only on hits passing MSV and raw Viterbi thresholds, computes the HMMER 3.4 `null2` emission-odds ratio distribution over aligned match states, applies the `omega = 1/256` mixture prior, populates the `bias` column, and reports bias-adjusted bit scores, E-values, and exact local start coordinates. Disable with `--nobias` or `--nonull2`.
- **CPU-only default**: `--device cpu` uses 0 MiB VRAM and performs zero `libcuda` dynamic loads.
- **Opt-in dual CUDA 13/12 driver-API plugins**: `libphmmer_fast_cuda.so` (`sm_75..120` + `compute_120` PTX) and `libphmmer_fast_cuda_cu12.so` (`sm_75..90` + `compute_90` PTX) are loaded via `dlopen("libcuda.so.1")` only when `--device gpu` or `--device cuda` is passed. Both link against `libc.so.6` only.
- **Deterministic bit-exactness**: exact ungapped saturating `uint8_t` striped MSV (width-invariant across `W = 1, 32, 64` and CUDA), fixed-point `int32_t` local Viterbi, and deterministic `null2` traceback guarantee identical SHA-256 outputs across `--simd {auto,avx512,avx2,scalar}`, `1t == 16t`, and CPU vs GPU.

## Usage

```bash
phmmer-fast phmmer --cpu 16 --tblout out.tbl queries.fa db.fa
phmmer-fast phmmer --cpu 16 --nobias --tblout out.tbl queries.fa db.fa
phmmer-fast phmmer --device gpu --tblout out.tbl queries.fa db.fa
phmmer-fast nhmmscan --cpu 16 --tblout out.tbl profiles.hmm dna_queries.fa
phmmer-fast hmmfetch --index profiles.hmm
phmmer-fast hmmfetch -f profiles.hmm keys.txt > subset.hmm
phmmer-fast hmmstat profiles.hmm
phmmer-fast makehmmerdb dna_db.fa dna_db.hdb
```

Wrappers in `wrappers/{phmmer,nhmmscan,hmmfetch,hmmstat,makehmmerdb}` forward directly to the multi-call binary with unmodified CLI flags (`--cpu`, `-E`, `--domE`, `--tblout`, `--domtblout`, `-o`, `--noali`, `--max`, `--nobias`, `--nonull2`, `-f`, `--index`, `--dna`, `--rna`, `--amino`, `-h`, `-V`/`--version`, plus `--device {cpu,gpu,cuda}` and `--simd {auto,avx512,avx2,scalar}`).

## Build

```bash
cargo test
cargo build --release
# Optional dual CUDA 13/12 driver-API plugins:
./scripts/build_cuda.sh dist/lib build_cuda_tmp
```

## Benchmarks (v0.3.0, matched fixtures with composition-biased decoys)

Hardware: 128-core x86-64 AVX2 CPU server. Whole-command wall time (median of 3 runs) including startup and IO.

| Tool | Workload | Stock 1t | Stock 16t | v0.2.0 16t | v0.3.0 1t | v0.3.0 16t | Peak RSS (16t) | Biased FP | TP Recall / r |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `phmmer` | 25 q x 6k AA (100 hom, 900 biased, 5k rand) | 11.33 s | 11.20 s | 0.15 s | 0.65 s (17.4x) | 0.24 s (46.7x) | 6.0 MiB vs 28.7 MiB | 2553 -> 19 (-99.3%; stock: 29) | 100/100, score r=0.99970, bias r=0.80558 |
| `phmmer --nobias` | same | — | — | 0.15 s | — | 0.13 s | 6.0 MiB | 2553 (exact v0.2.0) | 100/100 |
| `nhmmscan` | 60 DNA q x 20 HMMs (incl. AT-biased) | 0.08 s | 0.20 s | 0.01 s | 0.07 s (1.1x) | 0.05 s (4.0x) | 2.0 MiB vs 4.0 MiB | 139 -> 40 (-71.2%; stock: 0) | 20/20, bias r=0.90035 |

### 10WH CPU Speed & Memory Upgrade (v0.3.0 -> Current, CPU AVX2)

Interleaved 3-repeat medians after warmup on real Swiss-Prot (100k proteins, 40 MiB), dbCAN (875 HMMs, 124 MiB), MADE1, and bacterial genome (5.4 Mbp) workloads (`100%` SHA-256 bit-exact across all 18 workloads, `0 MiB` VRAM, AMD EPYC AVX2 CPU). Adds lazy-D / parallel prefix-max AVX2/AVX-512 Viterbi and 1-byte/cell packed SIMD `null2` traceback with precomputed emission odds, sub-striped L1-resident register-tiled MSV + 2-target interleaved short-query AVX2 MSV, arena-backed parallel `pread` `CompactSeqDb`, `(model, strand)` LPT-scheduled parallel `nhmmscan`, streaming zero-matrix `hmmstat` and streaming `hmmfetch --index` / `makehmmerdb`:

```text
Workload                                      Mode              Speedup   Before -> After    RSS Before -> After        Mem Cut   Parity
---------------------------------------------------------------------------------------------------------------------------------------------
phmmer (8 q x 100k proteins)                  CPU 1t  (AVX2)      2.03x  17.314s -> 8.522s   110.2 -> 45.6 MiB (0 VRAM)  2.42x    100% SHA-256
phmmer (8 q x 100k proteins)                  CPU 8t  (AVX2)      3.03x   3.606s -> 1.191s   149.6 -> 53.2 MiB (0 VRAM)  2.81x    100% SHA-256
phmmer (8 q x 100k proteins)                  CPU 16t (AVX2)      3.33x   2.274s -> 0.682s   181.7 -> 62.6 MiB (0 VRAM)  2.90x    100% SHA-256
phmmer (32 q x 100k proteins)                 CPU 16t (AVX2)      3.58x   5.159s -> 1.442s   186.4 -> 62.1 MiB (0 VRAM)  3.00x    100% SHA-256
phmmer --max (8 q x 2k proteins)              CPU 1t  (AVX2)      2.39x   2.385s -> 0.997s     8.6 ->  4.6 MiB (0 VRAM)  1.87x    100% SHA-256
phmmer --max (8 q x 2k proteins)              CPU 16t (AVX2)      2.79x   0.327s -> 0.117s    14.7 ->  6.1 MiB (0 VRAM)  2.39x    100% SHA-256
phmmer --simd scalar (8 q x 2k proteins)      CPU 4t  (Scalar)    1.14x   2.739s -> 2.398s     6.9 ->  4.6 MiB (0 VRAM)  1.48x    100% SHA-256
nhmmscan (1 DNA HMM x 5.4 Mbp)                CPU 1t  (AVX2)      2.27x   1.463s -> 0.646s    24.1 -> 13.5 MiB (0 VRAM)  1.78x    100% SHA-256
nhmmscan (1 DNA HMM x 5.4 Mbp)                CPU 16t (AVX2)     19.38x   1.452s -> 0.075s    24.1 -> 15.2 MiB (0 VRAM)  1.59x    100% SHA-256
nhmmscan (4 DNA HMMs x 5.4 Mbp)               CPU 16t (AVX2)      7.83x   1.499s -> 0.192s    24.1 -> 15.1 MiB (0 VRAM)  1.60x    100% SHA-256
hmmstat (875 HMMs, 124 MiB)                   CPU 1t              2.20x   0.645s -> 0.293s    84.6 ->  3.1 MiB (0 VRAM) 26.91x    100% SHA-256
hmmfetch --index (875 HMMs, 124 MiB)          CPU 1t              3.21x   0.160s -> 0.050s   126.1 ->  2.6 MiB (0 VRAM) 48.18x    100% SHA-256
makehmmerdb (5.4 Mbp DNA)                     CPU 1t              3.04x   0.087s -> 0.029s    11.5 ->  7.6 MiB (0 VRAM)  1.51x    100% SHA-256
Gate-3 taskset -c 0 --cpu 8 (phmmer)          CPU 8t on 1 core    1.28x   0.838s -> 0.656s   108.6 -> 53.1 MiB (0 VRAM)  2.05x    100% SHA-256
Gate-3 taskset -c 0 --cpu 8 (nhmmscan)        CPU 8t on 1 core    2.19x   1.450s -> 0.663s    24.2 -> 15.9 MiB (0 VRAM)  1.52x    100% SHA-256
```

### Known Limitations (v0.3.0)

- GPU mode is retained for large-DB batch scans and verified bit-exact vs CPU; on small fixtures CPU striped AVX-512/AVX2 is faster due to CUDA context init overhead.
- `phmmer` and `nhmmscan` emit summary tables (`--tblout`/`--domtblout`) without full ASCII pairwise alignments.
- `phmmer` uses single-pass local Viterbi rather than full Forward-Backward summation, so `--nonull2` / `--nobias` score magnitudes differ on tandem repeats while true-homolog recall is 1.000 and score Pearson `r > 0.999`.
- `makehmmerdb` writes a clean-room 4-bit packed binary format (`PFHDB001`), not stock HMMER's suffix-array format.

## License

MIT — see [LICENSE](LICENSE).
