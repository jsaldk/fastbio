# deltablast-fast

> **Original Tool:** NCBI BLAST+ `deltablast` (v2.9.0+)
> **Original Authors:** Grzegorz M. Boratyn, Alejandro A. Schäffer, Richa Agarwala, Stephen F. Altschul, David J. Lipman, and Thomas L. Madden (NCBI / NLM / NIH)
> **Key References:**
> - Boratyn GM, Schäffer AA, Agarwala R, Altschul SF, Lipman DJ, Madden TL (2012). *Domain enhanced lookup time accelerated BLAST.* Biology Direct 7:12. https://doi.org/10.1186/1745-6150-7-12
> - Altschul SF et al. (1997). *Gapped BLAST and PSI-BLAST: a new generation of protein database search programs.* Nucleic Acids Res. 25(17):3389–3402.
> - Schäffer AA et al. (2001). *Improving the accuracy of PSI-BLAST protein database searches with composition-based statistics and other refinements.* Nucleic Acids Res. 29(14):2994–3005.
> **Upstream License:** Public Domain (US Government work / NCBI C++ Toolkit)
>
> *This clean-room MIT native implementation is provided purely for convenience and runtime speed. All scientific credit belongs to the original authors. Please cite their papers.*

`deltablast-fast` is a clean-room, `std`-only Rust + C11 SIMD (AVX-512 / AVX2 / scalar) + opt-in dual CUDA 13 / CUDA 12 (`dlopen`) drop-in acceleration of **NCBI BLAST+ 2.9.0 `deltablast`** (Domain Enhanced Lookup Time Accelerated BLAST).

---

## Highlights

- **Zero conversion required:** Directly reads stock NCBI DELTA-BLAST & RPS databases (`.pin` v4/v5, `.phr`, `.psq`, `.rps`, `.aux`, `.wcounts`, `.obsr`, optional `.freq`) and stock NCBI BLAST protein databases v4/v5 (`.pin`, `.phr`, `.psq`, `.pal`) with `$BLASTDB` resolution, plus FASTA / `.fa.gz` queries and `-subject` files.
- **Two-stage DELTA-BLAST architecture:**
  1. **Stage 1 (Conserved Domain RPS-BLAST Lookup + Domain-Guided PSSM):** Parallel chunked 3-mer RPS lookup + C11 SIMD ungapped/gapped profile extension against `-rpsdb` (`-domain_inclusion_ethresh`, default `0.05`), merging aligned conserved domain frequencies with BLOSUM data-dependent pseudocounts and Newton-Raphson lambda rescaling (falling back cleanly to BLOSUM62 for queries without domain hits).
  2. **Stage 2 (PSSM-to-Protein DB Search + Multi-Iteration PSI-BLAST):** L1D-resident 32 KB direct-cell 8-query-grouped two-hit PSSM scanner + flattened work-stealing SIMD banded affine-gap X-drop + flat-buffer C11 traceback + composition-based statistics (`-comp_based_stats 0|1|2`), with optional multi-iteration PSI-BLAST (`-num_iterations >= 2` or `0` until convergence).
- **Pure-CPU default (`--device cpu`, 0 MiB VRAM):** Verified via `LD_DEBUG=libs` that zero CUDA or NVIDIA libraries are opened unless the user explicitly opts into GPU (`--device gpu`, `--gpu 1`, or `--device auto`).
- **Single compact dependency-free binary:** ~890 KB stripped ELF linking only `libc`, `libm`, and `libgcc_s`; dual CUDA 13 (`libdeltablast_fast_cuda.so`) and CUDA 12 (`libdeltablast_fast_cuda_cu12.so`) shims link only `libc.so.6`.
- **100% byte-exact determinism:** Identical SHA-256 outputs across CPU `1t`, CPU `16t`, `--simd scalar`, `--simd avx2`, single-core oversubscription (`taskset -c 0 -num_threads 8`), `--device auto` CPU fallback, and NVIDIA GPUs (Ada Lovelace L40 & Ampere RTX A5000 across both CUDA 13 and CUDA 12).

---

## Performance Summary

### Pure-CPU v0.1.0 -> v0.2.0 (Default — 0 MiB VRAM)

Measured on an x86-64 AVX2 CPU node (`200` CDD delta profiles, `57,449` profile columns, searched against Swiss-Prot `100k` at `-evalue 1e-5`, `-outfmt 6`; median of 3 runs, single run for `q50, 2 iters, 1t`):

```text
Workload (200 CDD profiles)             Threads   v0.1.0    v0.2.0   Speedup   Peak RSS (v0.1.0 -> v0.2.0)   Parity
--------------------------------------------------------------------------------------------------------------------
50 queries x 100k Swiss-Prot (1 iter)        1t   45.812s   44.567s    1.03x   160.4 MiB -> 159.9 MiB        EXACT
50 queries x 100k Swiss-Prot (1 iter)        8t    4.620s    4.631s    1.00x   161.4 MiB -> 163.3 MiB        EXACT
50 queries x 100k Swiss-Prot (1 iter)       16t    2.731s    2.850s    0.96x   166.4 MiB -> 167.4 MiB        EXACT
50 queries x 100k Swiss-Prot (2 iters)       1t   85.463s   82.120s    1.04x   179.5 MiB -> 178.0 MiB        EXACT
50 queries x 100k Swiss-Prot (2 iters)       8t   10.103s    8.312s    1.22x   183.0 MiB -> 188.6 MiB        EXACT
50 queries x 100k Swiss-Prot (2 iters)      16t    6.383s    4.472s    1.43x   185.9 MiB -> 189.6 MiB        EXACT
200 queries x 100k Swiss-Prot (1 iter)       8t   12.261s   11.902s    1.03x   266.4 MiB -> 263.4 MiB        EXACT
200 queries x 100k Swiss-Prot (1 iter)      16t    6.458s    6.379s    1.01x   264.4 MiB -> 261.4 MiB        EXACT
```

Key v0.2.0 CPU changes: parallel per-query multi-iteration PSSM updates (`process_iteration_state`), span-clipped exact early-exit redundancy pruning in `is_redundant_row` (cutting the 2-iteration PSSM update gap from `2.02s` to `0.16s`), LPT ordering for Stage 2C traceback candidates, accurate `overflow_u16` capacity sizing in Stage 2A group packing, zero-`memmove` traceback row offset indexing in C11, AVX2 lane-permute diagonal shift with hoisted loop invariants and split scalar tail, and AVX-512 register-only lane-15 extraction (removing a 64-byte stack spill). Output is byte-exact across `v0.1.0 == v0.2.0 == 1t == 8t == 16t == scalar == avx2 == avx512`.

### Before -> After vs NCBI BLAST+ 2.9.0 `deltablast`

Benchmarked on real mixed-domain protein cohorts (`50`, `200`, and `500` queries mixing queries with conserved domain hits and queries without domain hits) searched against a 200-profile DELTA-BLAST RPS database (`57,449` profile columns) and Swiss-Prot `100k` (`38.7M` aa) and `575k` (`209.0M` aa) protein BLAST databases at `-evalue 1e-5`, `-outfmt 6`.

### Pure-CPU Mode (Default — 0 MiB VRAM)

```text
Workload (200 CDD profiles)             Mode           Speedup   Before -> After    Peak RAM Before -> After   VRAM
----------------------------------------------------------------------------------------------------------------------
50 queries x 100k Swiss-Prot (1 iter)   CPU 16t vs 1t   14.07x   40.23s ->  2.86s   116 MiB -> 165 MiB         0 MiB
50 queries x 100k Swiss-Prot (1 iter)   CPU 16t vs 16t   2.84x    8.11s ->  2.86s    95 MiB -> 165 MiB         0 MiB
50 queries x 100k Swiss-Prot (2 iters)  CPU 16t vs 16t   3.16x   22.02s ->  6.96s    89 MiB -> 180 MiB         0 MiB
200 queries x 100k Swiss-Prot (1 iter)  CPU 16t vs 16t   3.33x   24.16s ->  7.26s    78 MiB -> 257 MiB         0 MiB
500 queries x 100k Swiss-Prot (1 iter)  CPU 16t vs 16t   3.46x   69.00s -> 19.95s    91 MiB -> 567 MiB         0 MiB
50 queries x 575k Swiss-Prot (1 iter)   CPU 16t vs 16t   2.19x   28.44s -> 12.97s   241 MiB -> 632 MiB         0 MiB
```

### Optional GPU Mode (`--device gpu`, Dual CUDA 13 / CUDA 12)

GPU runs upload the decoded protein target database to VRAM once across all queries and iterations and execute Stage-2 two-hit PSSM seeding, ungapped X-drop, and warp-cooperative banded affine-gap X-drop in VRAM. Benchmarks below were measured in a 1-CPU Slurm cgroup (where Stage-1 RPS and Stage-2C traceback run on 1 CPU core):

```text
Workload (200 CDD profiles)             GPU Backend (1-CPU host)   Speedup vs 1t CPU   Wall Time    Peak RAM / VRAM     Byte-Exact vs CPU
------------------------------------------------------------------------------------------------------------------------------------------
50 queries x 100k Swiss-Prot (1 iter)   NVIDIA L40 (sm_89, CU13)   2.79x (vs 40.23s)     14.44s     320 MiB / 406 MiB   100% (cmp -s)
50 queries x 100k Swiss-Prot (1 iter)   NVIDIA L40 (sm_89, CU12)   2.93x (vs 40.23s)     13.73s     321 MiB / 406 MiB   100% (cmp -s)
50 queries x 100k Swiss-Prot (1 iter)   RTX A5000 (sm_86, CU13)    2.78x (vs 40.23s)     14.45s     343 MiB / 406 MiB   100% (cmp -s)
50 queries x 100k Swiss-Prot (1 iter)   RTX A5000 (sm_86, CU12)    2.82x (vs 40.23s)     14.25s     342 MiB / 406 MiB   100% (cmp -s)
50 queries x 575k Swiss-Prot (1 iter)   NVIDIA L40 (sm_89, CU13)   —                     57.59s     708 MiB / 600 MiB   100% (cmp -s)
50 queries x 575k Swiss-Prot (1 iter)   NVIDIA L40 (sm_89, CU12)   —                     54.71s     710 MiB / 600 MiB   100% (cmp -s)
50 queries x 575k Swiss-Prot (1 iter)   RTX A5000 (sm_86, CU13)    —                     67.22s     731 MiB / 600 MiB   100% (cmp -s)
50 queries x 575k Swiss-Prot (1 iter)   RTX A5000 (sm_86, CU12)    —                     67.09s     733 MiB / 600 MiB   100% (cmp -s)
```

---

## Parity vs Stock NCBI BLAST+ 2.9.0 `deltablast`

Evaluated head-to-head against stock `deltablast 2.9.0+` (`-evalue 1e-5`, `-domain_inclusion_ethresh 0.05`, `-max_target_seqs 500`):

```text
Benchmark                               Pair Recall   Precision   Bitscore Pearson r   Bitscore MAE   Notes
----------------------------------------------------------------------------------------------------------------------------------
50 queries x 100k (default CBS)             96.75%      86.11%              0.99498      7.54 bits    18/23 exact top-1
50 queries x 100k (CBS=0)                   96.95%      88.00%              0.99385     12.63 bits    25/28 (89.3%) exact top-1
50 queries x 100k (2 iterations)            90.53%      92.29%              0.98615     32.63 bits    Multi-round PSI-BLAST
200 queries x 100k (default CBS)            95.90%      86.74%              0.99400      7.46 bits    140 dom + 60 no-dom queries
500 queries x 100k (default CBS)            95.34%      85.68%              0.99161      7.85 bits    300 dom + 200 no-dom queries
50 queries x 575k (default CBS)             94.08%      84.63%              0.99084     10.02 bits    29/31 (93.6%) exact top-1
Stage-1 Conserved Domain Hits (50 q)        98.08%      86.44%                    —              —    51/52 stock CDD hits
```

---

## Drop-In Usage

### Pure CPU (Default — 0 MiB VRAM)

```bash
# Standard DELTA-BLAST search against stock CDD delta DB + Swiss-Prot BLAST DB
./wrappers/deltablast -query queries.fa -rpsdb cdd_delta -db swissprot \
  -evalue 1e-5 -outfmt 6 -num_threads 16 -out hits.tsv

# Multi-iteration DELTA-BLAST with domain hits and ASCII/ASN.1 PSSM output
./wrappers/deltablast -query queries.fa.gz -rpsdb cdd_delta -db swissprot \
  -num_iterations 2 -domain_inclusion_ethresh 0.05 -inclusion_ethresh 0.002 \
  -show_domain_hits -outfmt 0 -out_ascii_pssm query.pssm -out_pssm query.smp \
  -num_threads 16 -out report.txt

# Custom tabular / CSV columns with custom delimiter and FASTA -subject
./wrappers/deltablast -query queries.fa -rpsdb cdd_delta -subject targets.fa.gz \
  -outfmt "6 delim=, qseqid sseqid pident length qstart qend sstart send evalue bitscore" \
  -num_threads 16 -out hits.csv
```

### Optional GPU Acceleration (`--device gpu` / `--gpu 1` / `--device auto`)

```bash
# Opt-in GPU acceleration (loads libdeltablast_fast_cuda.so or libdeltablast_fast_cuda_cu12.so)
./wrappers/deltablast --device gpu -query queries.fa -rpsdb cdd_delta -db swissprot \
  -evalue 1e-5 -outfmt 6 -num_threads 16 -out hits_gpu.tsv

# Auto-select GPU when available, silently fall back to byte-identical Pure CPU otherwise
./wrappers/deltablast --device auto -query queries.fa -rpsdb cdd_delta -db swissprot \
  -evalue 1e-5 -outfmt 6 -num_threads 16 -out hits_auto.tsv
```

### Supported CLI Flags

- **DELTA-BLAST:** `-rpsdb <prefix>` (default `cdd_delta`, resolves `$BLASTDB`), `-domain_inclusion_ethresh <real>` (default `0.05`), `-show_domain_hits`
- **Search & PSI-BLAST:** `-query <fa[.gz]|->`, `-query_loc <start-stop>`, `-db <prefix>`, `-subject <fa[.gz]>`, `-num_iterations <int>` (default `1`, `0` = until convergence), `-inclusion_ethresh <real>` (default `0.002`), `-pseudocount <int>` (default `0` / auto), `-evalue <real>` (default `10.0`), `-max_target_seqs <int>` (default `500`), `-max_hsps <int>`, `-qcov_hsp_perc <real>`, `-word_size 3`, `-threshold <real>`, `-window_size <int>`, `-matrix BLOSUM62|BLOSUM80|BLOSUM45`, `-gapopen <int>`, `-gapextend <int>`, `-comp_based_stats 0|1|2`, `-seg yes|no|"W L H"`, `-xdrop_ungap`, `-xdrop_gap`, `-xdrop_gap_final`, `-gap_trigger`, `-dbsize`, `-searchsp`, `-num_threads <int>`
- **Output & Checkpoints:** `-out <file|->`, `-outfmt 0|6 [cols] [delim=X]|7 [cols]|10 [cols]`, `-out_pssm <file>`, `-out_ascii_pssm <file>`, `-save_pssm_after_last_round`, `-save_each_pssm`, `-num_descriptions`, `-num_alignments`, `-line_length`, `-version`, `-h`/`-help`
- **Acceleration:** `--device cpu|gpu|auto` (default `cpu`), `--gpu 0|1`, `--gpu-id <int>`, `--simd auto|avx512|avx2|scalar`, `--info`

---

## Building from Source

```bash
# Pure-CPU binary + unit & integration tests (std-only Rust + C11, zero external crates)
cargo test --release --offline
cargo build --release --offline

# Optional dual CUDA 13 & CUDA 12 shared libraries (link only libc.so.6)
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12

# Stage self-contained release bundle with SHA256SUMS
./scripts/stage_dist.sh target/release/deltablast-fast ./lib ./dist
```

### Supported Environment Variables

- `BLASTDB`: Colon-separated database search path for relative `-rpsdb` and `-db` names.
- `DELTABLAST_FAST_SIMD=auto|avx512|avx2|scalar`: Override runtime CPU SIMD dispatch.
- `DELTABLAST_FAST_CUDA_LIB=/path/to/libdeltablast_fast_cuda*.so`: Pin a specific CUDA backend library.
- `DELTABLAST_FAST_PROFILE=1`: Emit per-stage timing diagnostics to stderr.

## License

MIT License — see [LICENSE](LICENSE).
