# metabat2-fast

> **Original Tool:** MetaBAT 2 (v2.11.2) — Metagenome Binning based on Abundance and Tetranucleotide frequency  
> **Original Authors:** Dongwan D. Kang, Feng Li, Edward Kirton, Ashleigh Thomas, Rob Egan, Hong An, and Zhong Wang (Lawrence Berkeley National Laboratory / DOE Joint Genome Institute)  
> **Original Papers:**  
> - Kang DD et al. (2019). *MetaBAT 2: an adaptive binning algorithm for robust and efficient genome reconstruction from metagenome assemblies.* **PeerJ** 7:e7359. https://doi.org/10.7717/peerj.7359  
> - Kang DD et al. (2015). *MetaBAT, an efficient tool for accurately reconstructing single genomes from complex microbial communities.* **PeerJ** 3:e1165. https://doi.org/10.7717/peerj.1165  
> **Upstream License:** BSD-3-Clause-LBNL  
> **Note:** This clean-room native implementation (`MIT` license) is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers.

## What It Is

`metabat2-fast` (`v0.2.0`) is a clean-room, zero-external-crate pure-Rust + C11 AVX-512/AVX2+FMA/scalar SIMD + opt-in runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 metagenome binning engine that is drop-in CLI compatible with **MetaBAT 2 v2.11.2**.

Key properties:
- **Pure CPU by default (`--device cpu`):** `0 MiB` GPU VRAM and zero CUDA/NVIDIA library `dlopen` calls in default mode.
- **Opt-in Dual CUDA 13 / CUDA 12 GPU acceleration (`--device gpu`, `--gpu 1`, or `--device auto`):** dynamically `dlopen`s `libmetabat2_fast_cuda.so` (CUDA 13: `sm_75,80,86,89,90,120` + `compute_120` PTX) or `libmetabat2_fast_cuda_cu12.so` (CUDA 12: `sm_75,80,86,89,90` + `compute_90` PTX), overridable via `METABAT2_FAST_CUDA_LIB`.
- **100% Byte-Exact Determinism:** with fixed `--seed`, produces identical `sha256sum` across CPU 1t, CPU 16t, scalar, AVX2, AVX-512, cgroup oversubscription (`taskset -c 0 -t 8`), CPU auto-fallback, and across CUDA 13 & CUDA 12 GPUs (`sm_86`, `sm_89`).
- **Zero External Dependencies:** binary links only `libc.so.6`, `libm.so.6`, and `libgcc_s.so.1`; CUDA shared libraries link only `libc.so.6`. Built-in zero-dependency RFC 1952 gzip inflate for `.fa.gz` inputs.
- **Drop-In MetaBAT 2 CLI & Outputs:** supports `-i/--inFile`, `-o/--outFile`, `-a/--abdFile` (standard `jgi_summarize_bam_contig_depths` and `--cvExt`), TNF-only binning (without `-a`), `-m/--minContig`, `--maxP`, `--minS`, `--maxEdges`, `--pTNF`, `--noAdd`, `-x/--minCV`, `--minCVSum`, `-s/--minClsSize`, `-t/--numThreads`, `-l/--onlyLabel`, `--saveCls`, `--unbinned`, `--noBinOut`, `--seed`, `-d/--debug`, `-v/--verbose`, `-h/--help`, and `--version`.

## Performance & Parity (Head-to-Head vs MetaBAT 2 v2.11.2)

Benchmarked on multi-species microbial mock metagenomes (`5` samples, realistic codon-periodic Markov-2 genomes spanning `28%–72%` GC, `3–11 kbp` large contigs + small contigs):

```text
Dataset       Mode                            Speedup vs Stock   Wall Time (Stock -> Fast)   Host RAM (Stock -> Fast)   VRAM       ARI vs Truth (Stock -> Fast)
------------  ------------------------------  ----------------   -------------------------   ------------------------   ---------  ------------------------------
mock_2k       CPU default (1t, AVX2)          51.2x              13.370s -> 0.261s           25.0 -> 32.0 MiB           0 MiB      0.9567 -> 1.0000 (15/15 bins)
mock_2k       CPU default (16t, AVX2)         12.8x               1.768s -> 0.138s           25.0 -> 32.0 MiB           0 MiB      0.9567 -> 1.0000 (15/15 bins)
mock_2k       GPU opt-in (RTX A5000, CU12)     3.8x               1.768s -> 0.471s           25.0 -> 211.6 MiB          ~3 MiB*    0.9567 -> 1.0000 (15/15 bins)
mock_10k      CPU default (1t, AVX2)          65.8x             263.146s -> 3.999s          124.4 -> 158.0 MiB          0 MiB      0.9429 -> 1.0000 (25/25 bins)
mock_10k      CPU default (16t, AVX2)         43.0x              32.906s -> 0.766s          124.4 -> 158.0 MiB          0 MiB      0.9429 -> 1.0000 (25/25 bins)
mock_10k      GPU opt-in (RTX A5000, CU12)    32.1x              32.906s -> 1.025s          125.7 -> 337.6 MiB          ~22 MiB*   0.9429 -> 1.0000 (25/25 bins)
mock_25k      CPU default (16t, AVX2)         43.7x             130.513s -> 2.987s          318.1 -> 393.0 MiB          0 MiB      0.9433 -> 1.0000 (30/30 bins)
mock_25k      GPU opt-in (NVIDIA L40, CU12)   50.0x             130.513s -> 2.612s (2.06s**) 318.1 -> 553.8 MiB        ~109 MiB*   0.9433 -> 1.0000 (30/30 bins)
mock_25k      GPU opt-in (RTX A5000, CU13)    56.2x             130.513s -> 2.324s (2.25s**) 318.1 -> 572.8 MiB        ~109 MiB*   0.9433 -> 1.0000 (30/30 bins)
```

- `*` Device buffer footprint (excluding static CUDA runtime context); GPU k-NN graph build alone on `mock_25k` (626M contig pairs) completes in `0.49s` on L40 and `0.61s` on A5000.
- `**` Warm-cache end-to-end time (`2.06s` on L40 CU12 = `63.4x` vs stock 16t; `2.25s` on A5000 CU12 = `58.0x` vs stock 16t).
- All modes (`std`, `--cvExt`, `--noAdd`, TNF-only without `-a`, `.fa.gz`) achieve `100.00%` completeness and `100.00%` purity on ground-truth microbial species and `0.93–0.96` ARI against stock MetaBAT 2 (differences are solely unbinned contigs recovered at 100% purity).

## v0.2.0 Optimizations (Before -> After vs v0.1.0)

CPU-only upgrades preserving 100% byte-exact SHA-256 parity with `v0.1.0` (`1t == 8t == 16t`), zero external crates, pure CPU default (`0 MiB` VRAM, zero `libcuda` loads), and strictly unaligned SIMD loads/stores (`_mm512_loadu_si512` only):

- Exact integer dot-product kernel (`dist_sq = norm2[a] + norm2[b] - 2 * dot(a, b)`) eliminating 16-bit subtractions, zero-spill 4x2 AVX2 register tiling, integer upper-bound row prefiltering, and branch-free off-diagonal tiles.
- Single-label fast path in deterministic progressive label propagation (skips per-node sorting when all active neighbors agree).
- Streaming `BufReader` FASTA parser (avoids holding full raw file and parsed contigs simultaneously) and zero-allocation depth-table row parsing.
- 256-entry lookup-table CRC-32, non-overlapping deflate back-reference copies, and a 9-bit primary Huffman lookup table in the built-in RFC 1952/1951 gzip reader.

3-run median wall time and max RSS (x86-64 AVX2, `--seed 42 --saveCls`, byte-exact parity):

```text
Dataset       Mode                     Speedup vs v0.1.0   Wall Time (v0.1.0 -> v0.2.0)   Host RAM (v0.1.0 -> v0.2.0)   Parity
------------  -----------------------  -----------------   ----------------------------   ---------------------------   ------
mock_2k       CPU default (1t, AVX2)   1.06x               0.17s -> 0.16s                 23.0 -> 20.0 MiB              EXACT
mock_2k       CPU default (8t, AVX2)   1.33x               0.08s -> 0.06s                 23.0 -> 16.0 MiB              EXACT
mock_2k       CPU default (16t, AVX2)  1.40x               0.07s -> 0.05s                 23.0 -> 16.0 MiB              EXACT
mock_2k_gz    CPU default (8t, AVX2)   1.61x               0.29s -> 0.18s                 24.0 -> 24.0 MiB              EXACT
mock_2k_tnf   CPU default (8t, AVX2)   1.60x               0.08s -> 0.05s                 23.0 -> 15.0 MiB              EXACT
mock_10k      CPU default (1t, AVX2)   1.09x               2.36s -> 2.17s                 110.0 -> 104.0 MiB            EXACT
mock_10k      CPU default (8t, AVX2)   1.23x               0.76s -> 0.62s                 111.0 -> 96.0 MiB             EXACT
mock_10k      CPU default (16t, AVX2)  1.16x               0.59s -> 0.51s                 110.0 -> 97.4 MiB             EXACT
```

## Drop-In Usage

```bash
# Pure CPU (default, 0 MiB VRAM) — exact MetaBAT 2 command syntax
metabat2 -i contigs.fa.gz -a depth.txt -o bins/bin -t 16 --saveCls --unbinned --seed 42

# External coverage file (means only, no variance columns)
metabat2 -i contigs.fa -a mean_depths.tsv --cvExt -o bins/bin -t 16

# TNF-only binning (no abundance file)
metabat2 -i contigs.fa -o bins/bin -t 16

# Opt-in GPU acceleration (auto-loads CU13 or CU12 backend via dlopen)
metabat2-fast -i contigs.fa -a depth.txt -o bins/bin --device gpu -t 16 --seed 42
```

## Build From Source

```bash
# Pure-Rust + C11 AVX-512 / AVX2 / scalar CPU binary (zero external crates)
cargo build --release
cargo test --release

# Optional dual CUDA 13 + CUDA 12 runtime-loaded libraries
./scripts/build_cuda.sh ./dist/lib /usr/local/cuda-13 /usr/local/cuda-12
```
