# rpsblast-fast

> **Original Tool:** NCBI BLAST+ (`rpsblast`, `rpstblastn`, `makeprofiledb`)
> **Original Authors:** Alejandro A. Schäffer, Aron Marchler-Bauer, Stephen F. Altschul, Thomas L. Madden, and the NCBI BLAST / CDD Team
> **Papers:**
> - Schäffer AA, Wolf YI, Ponting CP, Koonin EV, Aravind L, Altschul SF (1999). *IMPALA: matching a protein sequence against a collection of PSI-BLAST-constructed position-specific score matrices.* Bioinformatics 15(12):1000–1011. https://doi.org/10.1093/bioinformatics/15.12.1000
> - Marchler-Bauer A et al. (2002, 2015). *CDD: a database of conserved domain alignments with links to domain three-dimensional structure / NCBI's Conserved Domain Database.* Nucleic Acids Res. 30(1):281–283 & 43(D1):D222–D226. https://doi.org/10.1093/nar/gku1221
> **Upstream License:** Public Domain (US Government work / NCBI C++ Toolkit)
>
> *This clean-room MIT native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!*

`rpsblast-fast` is a clean-room, `std`-only Rust + C11 SIMD (AVX-512 / AVX2 / scalar) + opt-in dual CUDA 13 / CUDA 12 (`dlopen`) drop-in acceleration of **NCBI BLAST+ 2.9.0 `rpsblast`, `rpstblastn`, and `makeprofiledb`**.

- **Zero conversion required:** natively reads stock NCBI `makeprofiledb` binary RPS databases (`.pin` v4/v5, `.phr`, `.psq`, `.rps`, `.aux`, `.freq`) and writes stock-compatible RPS databases (`.pin`, `.phr`, `.psq`, `.rps`, `.aux`, `.loo`, `.freq`, `.psd`, `.psi`) that stock `rpsblast` queries with 100% byte-for-byte identical output.
- **Pure-CPU default:** `--device cpu` opens zero CUDA or NVIDIA libraries (`0 MiB` VRAM). Opt-in GPU acceleration (`--device gpu` / `--gpu 1` / `--device auto`) dynamically loads `librpsblast_fast_cuda.so` (CUDA 13) or `librpsblast_fast_cuda_cu12.so` (CUDA 12) beside the binary.
- **100% byte-exact determinism:** identical SHA-256 outputs across single-thread CPU, multi-thread CPU, scalar/AVX2/AVX-512 SIMD backends, single-core cgroup oversubscription, and NVIDIA GPU (Ada Lovelace & Ampere across both CUDA 13 and CUDA 12).

---

## Performance Summary (Before -> After vs NCBI BLAST+ 2.9.0)

Benchmarked on 200 real PSI-BLAST PSSM profiles (`57,449` profile columns) against 2,000 real proteins, 10,000 real proteins (`4.75M` aa), and 500 real DNA coding sequences (6-frame translated, both strands) at `-evalue 1e-5`, `-outfmt 6`.

```text
Workload                        Mode               Speedup   Before -> After    Memory / VRAM Before -> After   Parity (vs BLAST+ 2.9.0)
----------------------------------------------------------------------------------------------------------------------------------------
rpsblast (2k prot x 200 prof)   CPU 1t (EPYC)       1.18x    9.72s  ->  8.26s   58.4 MiB -> 38.4 MiB / 0 MiB    97.99% recall, r=0.9999 (c=0)
rpsblast (2k prot x 200 prof)   CPU 16t (AVX2)     15.77x    9.78s  ->  0.62s   56.7 MiB -> 50.4 MiB / 0 MiB    97.46% recall, r=0.9954 (c=1)
rpsblast (10k prot x 200 prof)  CPU 16t (EPYC)     15.62x   55.30s  ->  3.54s   55.8 MiB -> 82.4 MiB / 0 MiB    97.45% recall, r=0.9965 (c=1)
rpsblast (10k prot x 200 prof)  GPU L40 (CU13)      9.53x   55.30s  ->  5.80s   55.8 MiB -> 280 MiB / 576 MiB   100% SHA-256 == CPU
rpsblast (10k prot x 200 prof)  GPU A5000 (CU13)    8.63x   55.30s  ->  6.41s   55.8 MiB -> 285 MiB / 326 MiB   100% SHA-256 == CPU
rpstblastn (500 DNA x 200 prof) CPU 1t (EPYC)       2.35x   23.55s  -> 10.01s   56.9 MiB -> 37.4 MiB / 0 MiB    98.22% recall, r=0.999997 (c=0)
rpstblastn (500 DNA x 200 prof) CPU 16t (EPYC)     12.31x   11.08s  ->  0.90s   57.9 MiB -> 49.4 MiB / 0 MiB    99.15% recall, 100% frame (c=1)
rpstblastn (500 DNA x 200 prof) GPU L40 (CU12/13)   9.47x   11.08s  ->  1.17s   57.9 MiB -> 244 MiB / 576 MiB   100% SHA-256 == CPU
rpstblastn (500 DNA x 200 prof) GPU A5000 (CU12/13) 9.31x   11.08s  ->  1.19s   57.9 MiB -> 248 MiB / 326 MiB   100% SHA-256 == CPU
makeprofiledb (200 profiles)    CPU 16t (EPYC)      2.72x    0.87s  ->  0.32s   44.0 MiB -> 68.0 MiB / 0 MiB    100% byte-exact stock interop (726/726)
```

### v0.2.0 CPU Optimization Delta (v0.1.0 -> v0.2.0)

Measured on AMD EPYC 7452 (AVX2, pure CPU `--device cpu`, `0 MiB` VRAM, 0 `libcuda` loads), 200 real protein PSSM profiles (`51,409` columns) against 2,000 proteins (`817,070` aa), 5,000 proteins, and 500 DNA coding sequences (6-frame translated), `-evalue 1e-5`, `-outfmt 6`, median of 3 runs:

```text
Workload                        Threads   Speedup   v0.1.0 -> v0.2.0   Peak RSS (v0.1.0 -> v0.2.0)   Parity (SHA-256)
------------------------------------------------------------------------------------------------------------------------
rpsblast (2k prot x 200 prof)   1t         1.08x    6.799s -> 6.283s   34.7 MiB -> 34.7 MiB          EXACT (2c536cedcb0e9555)
rpsblast (2k prot x 200 prof)   8t         1.08x    1.037s -> 0.957s   42.7 MiB -> 42.7 MiB          EXACT (2c536cedcb0e9555)
rpsblast (2k prot x 200 prof)   16t        1.09x    0.571s -> 0.525s   44.7 MiB -> 44.7 MiB          EXACT (2c536cedcb0e9555)
rpsblast (5k prot x 200 prof)   16t        1.11x    1.241s -> 1.114s   46.7 MiB -> 46.7 MiB          EXACT (8dd157b1b3ce4903)
rpstblastn (500 DNA x 200 prof) 1t         1.12x    6.359s -> 5.695s   34.7 MiB -> 34.7 MiB          EXACT (328ecdf10c0b836d)
rpstblastn (500 DNA x 200 prof) 8t         1.17x    1.036s -> 0.889s   42.7 MiB -> 42.7 MiB          EXACT (328ecdf10c0b836d)
rpstblastn (500 DNA x 200 prof) 16t        1.17x    0.568s -> 0.486s   44.7 MiB -> 44.7 MiB          EXACT (328ecdf10c0b836d)
```

Key v0.2.0 changes: 8 KB `u16` diagonal ring buffer (halving L1d footprint vs `i32[4096]`), single-branch miss-path diagonal check, next-key L1 prefetching, flattened per-tile 3-mer key buffer with `TILE_SIZE = 32` for better 8–16t balance, hoisted per-worker `TraceScratch` eliminating per-row/per-HSP traceback allocations, dead-code removal in `best_seed_anchor`/`is_duplicate_hsp`, and single-atomic effective SIMD mode cache.

---

## Drop-In Usage

All three entrypoints (`rpsblast`, `rpstblastn`, `makeprofiledb`) dispatch automatically via wrapper scripts (`wrappers/`) or `argv[0]` symlink name, and accept `--program rpsblast|rpstblastn|makeprofiledb`.

```bash
# Protein queries against a stock NCBI CDD / makeprofiledb RPS database (CPU default)
./wrappers/rpsblast -query proteins.fa -db cdd_db -outfmt 6 -evalue 1e-5 -num_threads 16 -out hits.tsv

# Gzipped FASTA input + custom tabular columns + opt-in GPU acceleration
./wrappers/rpsblast -query proteins.fa.gz -db cdd_db \
  -outfmt "6 qseqid sseqid pident length qstart qend sstart send evalue bitscore score" \
  --device gpu -num_threads 16 -out hits_gpu.tsv

# 6-frame translated DNA queries (both strands, standard or alternative genetic code)
./wrappers/rpstblastn -query cds.fna -db cdd_db -query_gencode 11 -strand both \
  -outfmt "6 qseqid sseqid pident length qstart qend sstart send evalue bitscore qframe" \
  -num_threads 16 -out dna_hits.tsv

# Build a stock-compatible RPS database from .smp (ASN.1 text) or ASCII .pssm files
./wrappers/makeprofiledb -in profiles.pn -out my_cdd -dbtype rps -title "My Profiles" -num_threads 16
```

### Supported Flags

- **`rpsblast`:** `-query <fa[.gz]|->`, `-db <prefix>`, `-out <file|->`, `-outfmt 0|6 [cols]|7 [cols]|10 [cols]`, `-evalue`, `-max_target_seqs`, `-max_hsps`, `-qcov_hsp_perc`, `-seg yes|no|"W L H"`, `-soft_masking`, `-lcase_masking`, `-comp_based_stats 0|1`, `-window_size`, `-xdrop_ungap`, `-xdrop_gap`, `-xdrop_gap_final`, `-dbsize`, `-searchsp`, `-query_loc`, `-parse_deflines`, `-sorthits`, `-sorthsps`, `-num_descriptions`, `-num_alignments`, `-line_length`, `-num_threads`, `-version`
- **`rpstblastn`:** all `rpsblast` flags plus `-query_gencode <1-6,9-16,21-31>`, `-strand both|plus|minus`, `-ungapped`
- **`makeprofiledb`:** `-in <list.pn>`, `-out <prefix>`, `-dbtype rps|delta|cobalt`, `-title`, `-threshold`, `-scale`, `-gapopen`, `-gapextend`, `-matrix`, `-index`, `-num_threads`, `-version`
- **Acceleration flags:** `--device cpu|gpu|auto` (default: `cpu`), `--gpu 0|1`, `--simd auto|avx512|avx2|scalar`

---

## Requirements & Build

- Rust toolchain (`rustc` / `cargo`, `std`-only, zero external crate dependencies) + C11 compiler (`gcc` / `clang`)
- Optional for GPU acceleration: CUDA 13 and/or CUDA 12 toolkit (`nvcc`)

```bash
# Build CPU binary (links only libc, libm, libgcc_s)
cargo test
cargo build --release

# Build optional dual CUDA 13 + CUDA 12 dlopen shims (link only libc)
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12

# Stage self-contained release bundle with SHA256SUMS
./scripts/stage_dist.sh ./dist target/release/rpsblast-fast ./lib
```

## License

MIT License — see [LICENSE](LICENSE).
