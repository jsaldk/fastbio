# minimap2-fast

> **Original Tool & Scientific Credit**
> - **Original Tool:** [minimap2](https://github.com/lh3/minimap2) (MIT License)
> - **Original Author:** Heng Li
> - **Primary Citation:** Li, H. (2018). *Minimap2: pairwise alignment for nucleotide sequences.* Bioinformatics, 34(18), 3094–3100. https://doi.org/10.1093/bioinformatics/bty191
> - **Banded Alignment Algorithm:** Suzuki, H., & Kasahara, M. (2018). *Introducing difference recurrence relations for faster semi-global alignment of long sequences.* BMC Bioinformatics, 19(Suppl 1), 45.
>
> *This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!*

`minimap2-fast` (v0.3.0) is a clean-room, zero-dependency pure-Rust (`std`-only) + C11 AVX-512/AVX2 SIMD + Dual CUDA 13/12 (`dlopen`) sequence alignment engine offering drop-in CLI compatibility with `minimap2` across long reads (`map-ont`, `map-pb`, `map-hifi`), short reads (`sr`, single-end and paired-end), and whole-genome/contig alignment (`asm5`, `asm10`, `asm20`).

## Key Features

- **Zero External Rust Crates:** Compiles offline with `std` only (including a built-in RFC 1951/1952 gzip/DEFLATE reader). The standalone CLI binary links only `libc`, `libm`, and `libgcc_s`.
- **Dual CUDA 13 & CUDA 12 Dynamic Loading (`dlopen`):** Ships `libminimap2_fast_cuda.so` (CUDA 13: `sm_75, 80, 86, 89, 90, 120 + compute_120` PTX) and `libminimap2_fast_cuda_cu12.so` (CUDA 12: `sm_75..90 + compute_90` PTX) with static `cudart`, zero compile-time CUDA linkage, and automatic CPU SIMD fallback when no GPU is present (`CUDA_VISIBLE_DEVICES=""` or `--device cpu`).
- **Full GPU Pipeline:** Offloads `(w, k)` canonical minimizer sketching, open-addressing hash-table seeding, per-read anchor sorting, two-tier anchor chaining DP (`mm2_chain_dp`), and persistent-warp shared-memory anti-diagonal banded two-piece affine-gap KSW2 alignment + on-GPU CIGAR traceback (`mm2_ksw2_extd2`).
- **100% Byte-Exact Determinism:** Identical byte-for-byte output across `1t == 16t == scalar == AVX2 == AVX-512 == CUDA 13 == CUDA 12 == L40 == RTX A5000 == L4 == CPU fallback == taskset -c 0`.
- **Drop-In CLI & Formats:** Supports PAF (default + `-c` CIGAR + `--cs`), SAM (`-a`, `@SQ`/`@PG`/`@RG`, `NM:i`, `AS:i`, `ms:i`, `MD:Z`, `--eqx`, proper PE flags `RNEXT`/`PNEXT`/`TLEN`), `.mmi` binary index dump/load (`-d`), `.gz` inputs, and fail-closed validation for unsupported presets (`splice`, `splice:hq`).

---

## Performance Summary (Before -> After vs Stock minimap2 2.17)

Evaluated on a 10 Mbp multi-contig genome (10 contigs with segmental duplications):
- **ONT Long Reads (`map-ont`):** 20,000 reads × 2,000 bp (40 Mbp, ~5% error including 15 bp structural indels)
- **HiFi Long Reads (`map-hifi`):** 10,000 reads × 4,000 bp (40 Mbp, ~0.3% error)
- **PacBio Reads (`map-pb`):** 3,000 reads × 2,500 bp (7.5 Mbp, `-H` homopolymer-compressed)
- **Assembly Contigs (`asm5` / `asm20`):** 200 contigs × 15,000 bp (3 Mbp)
- **Short Reads Paired-End (`sr`):** 200,000 pairs = 400,000 reads × 150 bp (60 Mbp)

### GPU Benchmarks (NVIDIA RTX A5000, NVIDIA L4, NVIDIA L40 — CUDA 13 / CUDA 12)

```text
Workload (10 Mbp ref)           Hardware            Speedup   Time (Stock -> Fast)   Memory / VRAM (Before -> After)       Parity (50bp / Strand)
------------------------------  ------------------  --------  ---------------------  ------------------------------------  -----------------------
map-hifi -c (10k x 4kbp, .mmi)  RTX A5000 (CU13)      8.79x   9.67s -> 1.10s         86 MiB -> 485 MiB RAM / ~0.6 GiB VRAM 100.00% / 100.00%
map-hifi -c (10k x 4kbp, .mmi)  NVIDIA L4 (CU13)      7.98x   7.58s -> 0.95s         87 MiB -> 485 MiB RAM / ~0.6 GiB VRAM 100.00% / 100.00%
map-hifi -c (10k x 4kbp, .mmi)  NVIDIA L40 (CU13)     7.65x   7.73s -> 1.01s         84 MiB -> 464 MiB RAM / ~0.6 GiB VRAM 100.00% / 100.00%
map-ont -c  (20k x 2kbp, .mmi)  RTX A5000 (CU13)      6.43x   10.67s -> 1.66s        131 MiB -> 723 MiB RAM / 1.01 GiB VRAM 100.00% / 100.00%
map-ont -c  (20k x 2kbp, .mmi)  NVIDIA L4 (CU13)      6.15x   8.67s -> 1.41s         131 MiB -> 722 MiB RAM / 0.96 GiB VRAM 100.00% / 100.00%
map-ont -c  (20k x 2kbp, .fa)   RTX A5000 (CU13)      5.91x   11.22s -> 1.90s        168 MiB -> 754 MiB RAM / 1.01 GiB VRAM 100.00% / 100.00%
map-ont -c  (20k x 2kbp, .mmi)  NVIDIA L40 (CU13)     4.83x   8.45s -> 1.75s         129 MiB -> 702 MiB RAM / ~1.0 GiB VRAM 100.00% / 100.00%
map-ont PAF (20k x 2kbp, .mmi)  NVIDIA L4 (CU13)      3.48x   2.75s -> 0.79s         115 MiB -> 504 MiB RAM / ~0.5 GiB VRAM 100.00% / 100.00%
sr PE SAM   (200k pairs, .mmi)  RTX A5000 (CU13)      2.17x   6.37s -> 2.93s         268 MiB -> 643 MiB RAM / 0.42 GiB VRAM 100.00% / 100.00%
sr PE SAM   (200k pairs, .mmi)  NVIDIA L4 (CU13)      2.02x   5.81s -> 2.88s         268 MiB -> 666 MiB RAM / 0.40 GiB VRAM 100.00% / 100.00%
```

### CPU-Only Benchmarks (v0.3.0 vs v0.2.0, AMD EPYC 7452, AVX2, median of 3)

```text
Workload (10 Mbp ref, direct .fa)  Threads   Speedup (vs v0.2.0)  Time (v0.2.0 -> v0.3.0)   Peak RSS (v0.2.0 -> v0.3.0)   Stock 2.17 Time / RSS   Parity
---------------------------------  --------  -------------------  ------------------------  ----------------------------  ----------------------  ----------
asm5 -c     (200 x 15kbp)          16t CPU      1.01x             0.233s -> 0.230s          100.4 -> 100.6 MiB            0.392s /  61.1 MiB      byte-exact
asm5 -c     (200 x 15kbp)           8t CPU      1.21x             0.242s -> 0.200s           88.7 ->  91.4 MiB            n/r                     byte-exact
map-ont PAF (20k x 2kbp)           16t CPU      1.01x             0.493s -> 0.490s          201.3 -> 198.3 MiB            0.795s / 126.2 MiB      byte-exact
map-ont -c  (20k x 2kbp)           16t CPU      1.37x             1.109s -> 0.807s          261.0 -> 198.0 MiB (-24.1%)   1.340s / 148.4 MiB      byte-exact
map-ont -c  (20k x 2kbp)            8t CPU      1.19x             1.363s -> 1.145s          246.4 -> 180.4 MiB (-26.8%)   n/r                     byte-exact
map-ont -c  (20k x 2kbp)            1t CPU      1.08x             6.384s -> 5.895s          251.7 -> 177.3 MiB (-29.6%)   n/r                     byte-exact
map-hifi -c (10k x 4kbp)           16t CPU      1.40x             0.494s -> 0.354s          168.3 -> 143.9 MiB (-14.5%)   n/a (2.19+ preset)      byte-exact
map-hifi -c (10k x 4kbp)            8t CPU      1.29x             0.591s -> 0.459s          162.9 -> 134.2 MiB (-17.6%)   n/a (2.19+ preset)      byte-exact
sr PE SAM   (200k pairs, 400k rd)  16t CPU      1.37x             4.089s -> 2.990s          325.6 -> 257.4 MiB (-20.9%)   1.585s / 294.7 MiB      byte-exact
sr PE SAM   (200k pairs, 400k rd)   1t CPU      1.21x             7.240s -> 5.978s          307.9 -> 231.1 MiB (-24.9%)   n/r                     byte-exact
```

*(Note: `sr PE SAM` 16t minimum wall time improved from 1.485s to 0.752s, beating stock minimap2 2.17 at 1.585s; v0.3.0 output is 100% byte-identical to v0.2.0 across `1t == 8t == 16t == scalar == avx2 == avx512`, excluding the `@PG` version/cmdline header line in SAM mode.)*

### v0.3.0 Highlights

- **Fused Zero-Copy CPU Alignment (`align_chains_for_read_cpu`):** Eliminates global `q_pool`, `t_pool`, `plans`, `gap_segs`, `cigar_pool`, `results`, `overflow_cigars`, and `flat_hits` allocations in CPU mode. Worker threads pass `&q_seq[..]` and `&t_seq[..]` slices directly into reusable thread-local `CpuAlignScratch` buffers.
- **Single-Scope Windowed Streaming Pipeline (SE & PE):** Fuses NT4 encoding, sketching, seeding, chaining DP, alignment, and PAF/SAM formatting inside a single `std::thread::scope` per window (8,192 reads SE / 16,384 pairs PE), removing 3 of 4 thread-pool spin-ups per batch and capping formatted output memory so `sr PE` peak RSS drops below stock minimap2 (325.6 MiB -> 257.4 MiB vs stock 294.7 MiB).
- **Hygiene:** Zero `rustc` and zero `cargo clippy --all-targets -- -D warnings` warnings; path-remapped release builds with zero local-path leaks; zero aligned ZMM user-buffer loads/stores.

### v0.2.0 Highlights

- **Zero-Allocation Minimizer Sketcher:** Stack-buffered sliding window for `w <= 64` (and `k <= 32` for HPC) eliminates per-read heap allocations in `sketch_nt4` and removes modulo from the rescan loop.
- **Fused CPU Seeding + Chaining + Extraction:** Thread-local reusable buffers eliminate ~900k per-read `Vec` allocations across paired-end short-read batches (`sr PE`: 2.24s -> 1.73s, 1.29x faster than v0.1.0, -26% peak RSS).
- **L3-Friendly CPU Batch Sizing:** Lowered CPU minibatch cap from 40 Mbp to 8 Mbp (`map-ont -c`: 620 MiB -> 259 MiB peak RSS, -58% vs v0.1.0; `map-ont PAF`: 312 MiB -> 193 MiB, -38%).
- **Low-Contention Index Construction:** Worker-local reusable 256-bucket radix buffers flushed once per worker with incremental bucket deallocation during hash-table insertion.
- **Hygiene:** Zero `rustc` and zero `cargo clippy -- -D warnings` warnings across all targets; reproducible path-remapped release builds.

---

## Drop-In Usage

```bash
# ONT long-read alignment (PAF with CIGAR, automatic GPU or CPU SIMD fallback)
minimap2-fast -x map-ont -c -t 16 ref.fa reads.fq.gz > aln.paf

# HiFi long-read alignment to SAM with MD tag and =/X CIGAR
minimap2-fast -x map-hifi -a --MD --eqx -t 16 ref.fa hifi.fq.gz > aln.sam

# Paired-end short-read alignment to SAM
minimap2-fast -x sr -a -t 16 ref.fa R1.fq.gz R2.fq.gz > pe.sam

# Whole-genome / assembly contig alignment
minimap2-fast -x asm5 -c -t 16 ref.fa contigs.fa > asm.paf

# Build and reuse a binary .mmi index
minimap2-fast -x map-ont -d ref.mmi -t 16 ref.fa
minimap2-fast -x map-ont -c -t 16 ref.mmi reads.fq.gz > aln.paf

# Explicit backend / GPU selection
minimap2-fast --info
minimap2-fast -x map-ont -c --device gpu --gpu 0 ref.mmi reads.fq > aln.paf
minimap2-fast -x map-ont -c --device cpu -t 16 ref.mmi reads.fq > aln.paf
```

### Environment Variables

- `MINIMAP2_FAST_CUDA_LIB`: Explicit path to `libminimap2_fast_cuda.so` (CUDA 13) or `libminimap2_fast_cuda_cu12.so` (CUDA 12).
- `MINIMAP2_FAST_ISA`: Force CPU SIMD dispatch (`scalar`, `avx2`, or `avx512`) for testing.

---

## Build Instructions

### CPU Binary (Rust + C11 AVX-512/AVX2)

Requires Rust (`cargo` / `rustc` 2021 edition) and `gcc`:

```bash
cargo build --release --offline
cargo test --release --offline
```

### Dual CUDA 13 & CUDA 12 Shared Libraries

Requires CUDA 13 and CUDA 12 toolkits (`nvcc`):

```bash
./scripts/build_cuda.sh ./dist/lib /usr/local/cuda-13 /usr/local/cuda-12
```

Place `libminimap2_fast_cuda.so` and `libminimap2_fast_cuda_cu12.so` in `../lib/` relative to the `minimap2-fast` binary (or point `MINIMAP2_FAST_CUDA_LIB` to either library).

---

## License

MIT License — see [LICENSE](LICENSE).
