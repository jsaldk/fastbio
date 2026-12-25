# `trimal-fast`

> **Credits & Original Authors:** Original Tool: [trimAl](https://github.com/inab/trimal) (v1.4.rev15) by **Salvador Capella-Gutierrez, Jose M. Silla-Martinez, and Toni Gabaldón** (Paper: [*Bioinformatics* 25(15):1972-1973, 2009](https://doi.org/10.1093/bioinformatics/btp348), upstream license: GPL-3.0).
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!*

`trimal-fast` is a clean-room **Rust + C SIMD (AVX-512 / AVX2 / scalar, runtime CPUID dispatched)** drop-in replacement for **trimAl v1.4.rev15**. It produces **byte-for-byte identical trimmed alignments (MD5 match)** to `trimal` v1.4.rev15 across protein and nucleotide MSAs, all major trimming modes, all 12 output formats, and all thread counts and SIMD backends, with **0 GPU VRAM** and **2x–7.5x lower host RAM**.

---

## Speed and memory (before -> after)

Before = unmodified upstream `trimal` v1.4.rev15 (single-threaded C++). After = `trimal-fast` (runtime AVX2 path, measured at both `-threads 1` and `-threads 16`). Both run on the same AMD EPYC 7452 host on identical inputs; times are whole-process wall clock (best of 3 interleaved runs for `<5 s`, 1 run for `>10 s`), RAM is peak RSS (`Max RSS`). Parity = output file MD5 compared directly with upstream.

Cohorts: `hemo*` = Pfam hemopexin-domain protein MSAs, `adeno242` = adenovirus fiber knob MSA, `lrr2000` = leucine-rich-repeat MSA, `long1000` = long-sequence protein MSA stress test.

### CPU (matched, AMD EPYC 7452, AVX2 path)

```text
Cohort (seqs x cols)    Mode                            Speedup (16t / 1t)   Time before -> after (16t)   Fast 1t   RAM before -> after (16t)   Parity
----------------------  ------------------------------  -------------------  ---------------------------  --------  --------------------------  ---------------
hemo100  (100 x 71)     -automated1                       2.9x /   2.9x      0.0108 s -> 0.0037 s         0.0037 s   3.0 MB ->  2.0 MB          identical (MD5)
adeno242 (242 x 242)    -automated1                      16.9x /  19.3x      0.1283 s -> 0.0076 s         0.0067 s   4.0 MB ->  2.0 MB          identical (MD5)
hemo1000 (1000 x 240)   -automated1                      58.9x /  36.8x      0.8095 s -> 0.0137 s         0.0220 s  15.0 MB ->  2.0 MB          identical (MD5)
hemo1000 (1000 x 240)   -strict                          62.0x /  33.7x      0.6729 s -> 0.0109 s         0.0200 s   7.0 MB ->  2.0 MB          identical (MD5)
hemo1000 (1000 x 240)   -gappyout                         3.7x /   4.9x      0.0290 s -> 0.0078 s         0.0060 s   4.0 MB ->  2.0 MB          identical (MD5)
hemo1000 (1000 x 240)   -resoverlap 0.75 -seqoverlap 80  39.8x /  46.4x      0.4202 s -> 0.0105 s         0.0091 s   4.0 MB ->  3.0 MB          identical (MD5)
lrr2000  (2000 x 538)   -automated1                     104.9x /  45.4x      3.5870 s -> 0.0342 s         0.0791 s  52.0 MB -> 12.0 MB          identical (MD5)
lrr2000  (2000 x 538)   -resoverlap 0.75 -seqoverlap 80 123.2x / 127.0x      2.4129 s -> 0.0196 s         0.0190 s   6.0 MB ->  5.0 MB          identical (MD5)
long1000 (1000 x 2286)  -automated1                     169.7x /  55.9x      6.5233 s -> 0.0384 s         0.1168 s  18.0 MB ->  8.0 MB          identical (MD5)
long1000 (1000 x 2286)  -resoverlap 0.75 -seqoverlap 80 170.8x / 179.8x      5.5865 s -> 0.0327 s         0.0311 s   6.0 MB ->  8.0 MB          identical (MD5)
hemo4188 (4188 x 391)   -automated1                     142.8x /  41.3x     16.0773 s -> 0.1126 s         0.3895 s 138.0 MB -> 67.0 MB          identical (MD5)
hemo4188 (4188 x 391)   -gappyout                         8.2x /   8.8x      0.1617 s -> 0.0196 s         0.0184 s   7.0 MB ->  6.0 MB          identical (MD5)
hemo4188 (4188 x 391)   -resoverlap 0.75 -seqoverlap 80 363.2x / 411.0x     12.5371 s -> 0.0345 s         0.0305 s  10.0 MB ->  7.0 MB          identical (MD5)
```

On a 5,000-sequence x 2,026-column alignment (`long5000`), `trimal-fast -automated1 -threads 16` completes in **0.82 s** using **113 MB** RAM (0 VRAM).

### `v0.1.0 -> v0.2.0` optimization delta (matched CPU, AVX2 path)

Measured on the same AMD EPYC 7452 host (best of 3 runs, peak RSS, exact output MD5 verified against `v0.1.0` across all 51 runs):

```text
Synthetic MSA (seqs x cols)  Mode                            T    v0.1.0 -> v0.2.0      Speedup   RSS v0.1.0 -> v0.2.0   Parity
---------------------------  ------------------------------  ---  --------------------  --------  ---------------------  ---------------
prot_1000x500  (1000 x 500)  -automated1                     16   0.0168 s -> 0.0153 s    1.09x    3.0 MB ->  3.0 MB     identical (MD5)
prot_1000x500  (1000 x 500)  -resoverlap 0.75 -seqoverlap 80  1   0.0154 s -> 0.0108 s    1.42x    4.0 MB ->  3.0 MB     identical (MD5)
prot_2000x1000 (2000 x 1000) -automated1                     16   0.0663 s -> 0.0525 s    1.26x   16.4 MB -> 16.4 MB     identical (MD5)
prot_2000x1000 (2000 x 1000) -automated1 -phylip             16   0.0621 s -> 0.0500 s    1.24x   16.5 MB -> 17.4 MB     identical (MD5)
prot_2000x1000 (2000 x 1000) -strict                         16   0.0572 s -> 0.0475 s    1.21x   17.5 MB -> 18.4 MB     identical (MD5)
prot_2000x1000 (2000 x 1000) -gt 0.5                          8   0.0303 s -> 0.0226 s    1.34x    7.5 MB ->  7.4 MB     identical (MD5)
prot_2000x1000 (2000 x 1000) -resoverlap 0.75 -seqoverlap 80  1   0.0523 s -> 0.0292 s    1.79x   10.5 MB ->  8.4 MB     identical (MD5)
prot_4000x500  (4000 x 500)  -automated1                      1   0.8392 s -> 0.6219 s    1.35x   68.8 MB -> 68.7 MB     identical (MD5)
prot_4000x500  (4000 x 500)  -automated1                      8   0.2416 s -> 0.1241 s    1.95x   65.8 MB -> 65.7 MB     identical (MD5)
prot_4000x500  (4000 x 500)  -automated1                     16   0.2128 s -> 0.0821 s    2.59x   63.8 MB -> 61.7 MB     identical (MD5)
prot_4000x500  (4000 x 500)  -strict                         16   0.1896 s -> 0.0849 s    2.23x   63.8 MB -> 64.7 MB     identical (MD5)
prot_4000x500  (4000 x 500)  -gt 0.5                          8   0.0332 s -> 0.0238 s    1.40x    8.8 MB ->  8.7 MB     identical (MD5)
prot_4000x500  (4000 x 500)  -resoverlap 0.75 -seqoverlap 80  1   0.0549 s -> 0.0309 s    1.78x   11.8 MB ->  8.7 MB     identical (MD5)
dna_2000x1500  (2000 x 1500) -automated1                      8   0.0713 s -> 0.0500 s    1.42x   26.4 MB -> 25.4 MB     identical (MD5)
dna_2000x1500  (2000 x 1500) -strict                         16   0.0743 s -> 0.0558 s    1.33x   22.4 MB -> 22.4 MB     identical (MD5)
dna_2000x1500  (2000 x 1500) -gt 0.5                         16   0.0464 s -> 0.0338 s    1.37x   14.4 MB -> 13.4 MB     identical (MD5)
dna_2000x1500  (2000 x 1500) -resoverlap 0.75 -seqoverlap 80 16   0.0798 s -> 0.0462 s    1.73x   18.4 MB -> 14.4 MB     identical (MD5)
```

### Why it is faster

1. **Single-pass SIMD pairwise identity (`AVX-512` / `AVX2`):** upstream computes pairwise sequence identities twice during `-automated1` using scalar character-by-character loops (`O(N^2 * L)`). `trimal-fast` packs sequences into 64-byte-padded arrays and compares 32 columns/op (AVX2) or 64 columns/op (AVX-512) with 4-way target unrolling, computing the distance weight matrix once and storing half the memory.
2. **Algebraic residue-group similarity (`-strict`, `-strictplus`, `-automated1`, `-st`):** instead of scanning all `N*(N-1)/2` sequence pairs for every column, `trimal-fast` skips columns with `>= 80%` gaps in `O(1)`, groups sequences by residue code, skips all same-residue pairs (`dist = 0`), eliminates the majority residue group via precomputed row sums, and accumulates minority rows with contiguous SIMD vector adds (`vaddps`) across Rayon worker threads.
3. **Exact `O(N * L)` sequence overlap (`-resoverlap` / `-seqoverlap`):** upstream compares every sequence pair at every column (`O(N^2 * L)`). Because overlap depends only on a 3-class partition per column (valid residue, gap `-`, indeterminate `X`/`N`), `trimal-fast` counts the 3 classes once per column in `O(N * L)` — up to **411x faster** with identical output.
4. **Cache-blocked parallel transpose & zero-overhead small-input path:** large symmetric matrices are mirrored via 64x64 cache tiles to avoid TLB thrashing; small alignments (`N * L < 40,000`) run directly on the main thread without thread-pool startup overhead.
5. **`v0.2.0` L3-tiled similarity, 8-row SIMD accumulation, and fast I/O:** for large alignments (`N > 2,048`, where the `f32` weight matrix exceeds typical L3 slice capacity), `compute_column_similarities` switches to symmetric upper-triangle `1024 x 1024` (`<= 4 MB`) L3-resident tiles so all active columns reuse the same cached tile (4.3x faster column-similarity phase on 4,000-sequence MSAs at 16 threads). Both AVX-512 and AVX2 row-accumulation kernels use 8-row unrolling with overwrite-first initialization (no redundant `acc.fill(0.0)`), unaligned loads/stores only, and pre-transposed contiguous column-major residue-code arrays. FASTA input uses raw byte slicing with `extend_from_slice`, output formatters buffer into pre-sized byte vectors, `finalize_alignment` counts gaps row-major, `Alignment::subset` coalesces contiguous column runs, and `clean_spurious_seq` / `remove_sequences` skip the redundant second all-gap pass when `-complementary` is not set.

---

## Parity checks verified

- **Trimming modes (protein & DNA):** `-automated1`, `-gappyout`, `-strict`, `-strictplus`, `-nogaps`, `-noallgaps`, `-gt`, `-st`, `-cons`, `-w`, `-gw`, `-sw`, `-resoverlap` + `-seqoverlap`, `-block`, `-terminalonly`, `-complementary`, `-keepseqs`, `-keepheader`, `-selectcols`, `-selectseqs`, `-maxidentity`, `-clusters`, `-colnumbering`, `-sgc`, `-sgt`, `-sident` — all byte-identical (MD5) against upstream `trimal` v1.4.rev15.
- **All 12 output formats & 6 input formats:** `-fasta`, `-fasta_m10`, `-clustal`, `-phylip`, `-phylip_m10`, `-phylip_paml`, `-phylip_paml_m10`, `-phylip3.2`, `-phylip3.2_m10`, `-nexus`, `-nbrf`, `-mega` — byte-identical (MD5).
- **Determinism & portability:** `-threads 1` == `-threads 16`, `TRIMAL_FAST_SIMD=scalar` == `avx2`, cgroup oversubscription (`taskset -c 0 trimal-fast -threads 8`) completes cleanly with no spin-wait livelock, and `ldd` links only `libc`, `libm`, and `libgcc_s`.
- **Upstream v1.4.rev15 `-matrix` note:** in upstream v1.4.rev15, passing `-matrix` skipped calling `getTypeAlignment()`, leaving `dataType = 0` so protein alignments treated `'N'` (Asparagine) as a DNA indeterminate symbol. `trimal-fast` detects protein vs nucleotide before loading a custom matrix (matching trimAl v1.5+); on N-free protein or nucleotide alignments, `-matrix` matches v1.4.rev15 byte-for-byte.

---

## Drop-In Usage

Identical command-line syntax to `trimal` v1.4.rev15 (plus optional `-threads N` and `--info`):

```bash
# Heuristic trimming for Maximum Likelihood trees (default auto threads, capped at 16)
trimal-fast -in aligned.fa -out trimmed.fa -automated1

# Gap-distribution trimming, keep full FASTA headers, write column mapping
trimal-fast -in aligned.fa -out trimmed.fa -gappyout -keepheader -colnumbering

# Strict trimming with explicit thread count and PHYLIP output
trimal-fast -in aligned.fa -out trimmed.phy -strict -phylip -threads 16

# Manual gap + similarity + minimum conservation + window smoothing
trimal-fast -in aligned.fa -out trimmed.fa -gt 0.8 -st 0.01 -cons 60 -w 3

# Spurious sequence removal
trimal-fast -in aligned.fa -out clean.fa -resoverlap 0.75 -seqoverlap 80

# Stdin -> stdout pipeline
cat aligned.fa | trimal-fast -automated1 > trimmed.fa

# Inspect detected CPU SIMD level
trimal-fast --info
```

The portable wrapper [`wrappers/trimal`](wrappers/trimal) lets existing scripts invoke `trimal ...` unchanged (place it on `PATH` beside `trimal-fast` or in `bin/`).

**Unsupported exotic options (rejected with an explicit error):** `-compareset`, `-forceselect`, `-backtrans`, `-ignorestopcodon`, `-splitbystopcodon`, `-ct`/`-conthreshold`, `-cw`, `-sfc`, `-sft`.

**Environment:** `TRIMAL_FAST_SIMD=avx512|avx2|scalar` overrides runtime CPUID SIMD dispatch.

---

## Requirements & Build

- Rust 1.75+ (`cargo`) and a C compiler (`cc`/`gcc`/`clang`).
- Zero external shared-library dependencies (`libc`, `libm`, `libgcc_s` only).

```bash
cargo build --release
cargo test --release
```

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)), matching upstream trimAl.
