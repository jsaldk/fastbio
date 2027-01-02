# nhmmer-fast

**Original tool:** [HMMER 3.4](http://hmmer.org/) (`nhmmer`, `hmmbuild`, `hmmalign`)
**Original authors:** Sean R. Eddy, Travis J. Wheeler, and the Eddy Lab (Harvard University / Howard Hughes Medical Institute)
**Original papers:**
- Wheeler, T. J. & Eddy, S. R. (2013). *nhmmer: DNA homology search with profile HMMs.* Bioinformatics 29(19):2487–2489. https://doi.org/10.1093/bioinformatics/btt403
- Eddy, S. R. (2011). *Accelerated Profile HMM Searches.* PLoS Computational Biology 7(10):e1002195. https://doi.org/10.1371/journal.pcbi.1002195

**License:** BSD-3-Clause (clean-room implementation; see [LICENSE](LICENSE))

---

`nhmmer-fast` v0.2.0 is a clean-room, `std`-only Rust + AVX-512/AVX2 SIMD + optional dual CUDA 13 / CUDA 12 (`dlopen`) multi-call drop-in acceleration of HMMER 3.4 **`nhmmer`**, **`hmmbuild`**, and **`hmmalign`**.

## What's New in v0.2.1

- **Direct `pread` parallel FASTA loader (`src/seqio.rs`):** eliminates the 3x full-file RAM spike (`fs::read` + per-record `Vec`s + `dsq`) by streaming `256 KiB` per-worker `pread` chunks on record-aligned boundaries (with single-chromosome parallel chunking and fail-closed truncation checks).
- **Zero-copy Watson strand & bounded `<= 16`-thread Crick construction (`src/nhmmer.rs`):** eliminates copying the Watson database on CPU and fixes per-sequence thread spawning on multi-thousand-contig metagenomes (`-46 MiB` Watson copy + `~10x` faster load/strand prep).
- **Decoupled 16-core Stage 2–5 pipeline & 2-matrix OA reuse (`src/nhmmer.rs`, `src/hmmalign.rs`):** replaces the fixed `128`-candidate chunking bottleneck with length-sorted SIMD `vit_batch` waves, 16-core 2-way `forward_parser_pair`, 16-core 2-row parser envelope extraction, and bounded-concurrency full-matrix envelope alignment reusing `oxf` in-place for `optimal_accuracy`/`oa_trace` (`-33%` Omx RAM).
- **Register-pressure-tuned AVX2 SSV (`max_nb = 10`, `src/msv.rs`)** and **flat sparse insert arena (`src/hmmalign.rs`):** cuts `hmmalign` 1t peak RSS `3.10x` (`20.7 -> 6.7 MiB`) and 16t wall time `1.45x`.

## v0.2.0 -> v0.2.1 CPU Benchmarks

Measured on a 16-core x86-64 AVX2 host (1 warmup + 3 interleaved repeats, `--device cpu`, `CUDA_VISIBLE_DEVICES=""`, `16/16` workloads 100% SHA-256 byte-exact):

```text
Workload                        Threads   v0.2.0 (Peak RSS)      v0.2.1 (Peak RSS)      Speedup  RSS Cut
------------------------------  -------  ----------------------  ----------------------  -------  -------
nhmmer bac (3 rRNA) x 46M meta   1t      11.47 s (390.6 MiB)     10.65 s (268.7 MiB)     1.08x    1.45x
nhmmer bac (3 rRNA) x 46M meta   8t       3.81 s (394.6 MiB)      1.91 s (391.5 MiB)     1.99x    1.01x
nhmmer bac (3 rRNA) x 46M meta  16t       3.35 s (399.7 MiB)      1.31 s (391.4 MiB)     2.55x    1.02x
nhmmer bac portable ISA          8t       6.66 s (392.4 MiB)      4.01 s (391.6 MiB)     1.66x    1.00x
nhmmer rrna_all (11 HMM) x 46M   8t      10.55 s (596.7 MiB)      9.75 s (304.5 MiB)     1.08x    1.96x
nhmmer rrna_all (11 HMM) x 46M  16t       8.51 s (516.4 MiB)      4.55 s (408.8 MiB)     1.87x    1.26x
nhmmer made20 (20 HMM) x 46M     1t       5.66 s (136.8 MiB)      4.71 s ( 98.9 MiB)     1.20x    1.38x
nhmmer made20 (20 HMM) x 46M     8t       1.65 s (156.4 MiB)      0.77 s (111.0 MiB)     2.13x    1.41x
nhmmer made20 (20 HMM) x 46M    16t       1.41 s (177.7 MiB)      0.55 s (122.9 MiB)     2.57x    1.45x
nhmmer bac x 5.4M single chr    16t       0.84 s (274.6 MiB)      0.60 s (187.3 MiB)     1.39x    1.47x
nhmmer bac x 5.4M .fna.gz       16t       0.88 s (275.4 MiB)      0.64 s (185.4 MiB)     1.38x    1.49x
hmmalign 2,000 Protein seqs      1t       0.26 s ( 20.7 MiB)      0.24 s (  6.7 MiB)     1.11x    3.10x
hmmalign 2,000 Protein seqs     16t       0.05 s ( 28.1 MiB)      0.03 s ( 17.7 MiB)     1.45x    1.59x
```

## What's New in v0.2.0

- **Zero-copy candidate window slicing:** `score_candidate_batch` slices candidate windows directly out of the unified strand buffer instead of copying every candidate window with synthetic sentinels.
- **AVX2 `lo16` Viterbi emission fast-path:** `vit_batch` skips the upper-16 `vpshufb`/`vbroadcasti128` lookup pair whenever all active lanes in a row hold codes `< 16` (almost all DNA/RNA rows), and caches per-lane sequence pointers outside the model loop.
- **Hoisted per-worker scratch & profile reuse:** `nhmmer` reuses `FbProfile` instances and batch scratch buffers across chunks/envelopes instead of cloning per batch; `hmmalign` hoists `FbProfile` outside the worker loop and batches work claiming.
- **Atomic ISA dispatch cache:** `simd::detect()` uses a relaxed `AtomicU8` fast path instead of `OnceLock`.
- **Branchless Crick reverse-complement:** replaces per-base bounds-checked helper calls with direct table lookup.
- **Hygiene & strict lint:** path-remapped release build (0 leaked build paths), 0 aligned ZMM user-buffer ops, `cargo clippy --all-targets -- -D warnings` clean.

## v0.1.0 -> v0.2.0 CPU Benchmarks

Measured on a shared 128-vCPU AVX2 host (AMD EPYC 7452, median of 3 runs, `--device cpu`, 0 MiB VRAM) with 100% byte-exact `.tbl` parity against v0.1.0 (`portable == avx2 == 1t == 8t == 16t`, `sha256=61de68e450613413`):

```text
Workload                        Threads  v0.1.0 (Peak RSS)      v0.2.0 (Peak RSS)      Speedup
------------------------------  -------  ---------------------  ---------------------  -------
nhmmer 40-HMM x 20 Mbp genome    1t      6.62 s  ( 66.8 MiB)    6.28 s  ( 65.8 MiB)    1.05x
nhmmer 40-HMM x 20 Mbp genome    8t      1.10 s  ( 76.3 MiB)    1.08 s  ( 79.3 MiB)    1.02x
nhmmer 40-HMM x 20 Mbp genome   16t      0.76 s  (101.4 MiB)    0.74 s  ( 98.3 MiB)    1.03x
nhmmer 5-FASTA x 20 Mbp genome   1t      0.60 s  ( 56.0 MiB)    0.60 s  ( 56.0 MiB)    1.00x
nhmmer 5-FASTA x 20 Mbp genome   8t      0.21 s  ( 55.6 MiB)    0.20 s  ( 54.8 MiB)    1.05x
nhmmer 5-FASTA x 20 Mbp genome  16t      0.23 s  ( 57.6 MiB)    0.19 s  ( 55.6 MiB)    1.21x
hmmalign 2,000 Protein seqs      1t      0.25 s  ( 16.0 MiB)    0.23 s  ( 16.0 MiB)    1.09x
hmmalign 2,000 Protein seqs      8t      0.05 s  ( 17.0 MiB)    0.05 s  ( 18.0 MiB)    1.00x
hmmalign 2,000 Protein seqs     16t      0.04 s  ( 19.0 MiB)    0.04 s  ( 19.0 MiB)    1.00x
hmmbuild 200 DNA MSAs            1t      1.28 s  (  9.0 MiB)    1.27 s  (  9.0 MiB)    1.01x
hmmbuild 200 DNA MSAs            8t      0.23 s  (  5.0 MiB)    0.21 s  (  5.0 MiB)    1.10x
hmmbuild 100 Protein MSAs        1t      0.95 s  (  7.0 MiB)    0.93 s  (  7.0 MiB)    1.02x
```

Per-model single-thread profiling showed the `post` stage (Viterbi + bias + Forward/Backward + OA alignment) improved by 10–13% across models (e.g., `M=179`: `0.132 s -> 0.118 s`; `M=128`: `0.089 s -> 0.080 s`; `M=60`: `0.064 s -> 0.057 s`), with zero `ssv` regression.

## Key Properties

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM, zero CUDA initialization):** never loads `libcuda.so.1` or touches any GPU unless you explicitly opt in with `--device gpu`, `--gpu 1`, or `--device auto`.
- **Single zero-dependency binary:** built with Rust `std` only (zero external crates, inline RFC 1952 gzip reader), dynamically linking only `libc`, `libm`, and `libgcc_s`.
- **Optional dual CUDA 13 & CUDA 12 GPU acceleration:** runtime `dlopen` of `libnhmmer_fast_cuda.so` (CUDA 13, `sm_75..sm_120` + PTX) or `libnhmmer_fast_cuda_cu12.so` (CUDA 12, `sm_75..sm_90` + PTX) with warp-cooperative sub-window SSV, register-resident warp-cooperative exact `int16` Viterbi, and GPU-resident coalesced Forward/Backward/Optimal-Accuracy alignment.
- **100% byte-exact determinism:** identical SHA-256 outputs across CPU thread counts (`1t`–`16t`), ISAs (`portable`, `AVX2`, `AVX-512`), core pinning (`taskset`), fallback (`--device auto` without GPU), CUDA 13, and CUDA 12 on L40, L4, and RTX A5000 GPUs.
- **Full HMMER 3.4 CLI compatibility & bidirectional `.hmm` interop:** multi-call dispatch via `argv[0]` (`nhmmer`, `hmmbuild`, `hmmalign`) or explicit subcommand (`nhmmer-fast nhmmer|hmmbuild|hmmalign`), symlink-safe wrappers, `.gz` streaming support, exact reverse-complement genomic coordinates (`alifrom > alito`, `envfrom > envto`), and bidirectional `.hmm` compatibility with stock HMMER 3.4.

---

## Performance Benchmarks

### Pure CPU Mode (Default, `--device cpu`, 0 MiB VRAM)

Measured on a 16-core AVX2 host (AMD EPYC 7452, `--cpu 16`) and single-core matched host (`nproc=1`) against stock HMMER 3.4:

```text
Subtool   Workload                             Stock HMMER 3.4       nhmmer-fast CPU (0 MiB VRAM)   Speedup
--------  -----------------------------------  --------------------  -----------------------------  -------
nhmmer    40 DNA HMMs x 37.9 Mbp genome (16t)  6.19 s  ( 70 MiB)     1.86 s  (190 MiB)              3.33x
nhmmer    5 DNA FASTA x 37.9 Mbp genome (16t)  1.37 s  (145 MiB)     0.49 s  (176 MiB)              2.80x
nhmmer    40 DNA HMMs x 37.9 Mbp genome ( 1t)  60.36 s (110 MiB)     17.09 s (199 MiB)              3.53x
hmmbuild  200 DNA MSAs (16t)                   0.44 s  (  3 MiB)     0.27 s  ( 14 MiB)              1.63x
hmmbuild  200 DNA MSAs ( 1t)                   4.55 s  (  3 MiB)     1.77 s  ( 14 MiB)              2.58x
hmmbuild  100 Protein MSAs (16t)               0.40 s  (  3 MiB)     0.16 s  (  4 MiB)              2.50x
hmmbuild  100 Protein MSAs ( 1t)               4.27 s  (  3 MiB)     0.84 s  (  4 MiB)              5.10x
hmmalign  4,000 Protein seqs (16t)             1.10 s  ( 49 MiB)     0.19 s  (155 MiB)              5.79x
hmmalign  2,000 DNA seqs, --trim afa (16t)     1.16 s  ( 21 MiB)     0.11 s  ( 70 MiB)              10.55x
```

### Opt-In GPU Mode (`--device gpu` / `--gpu 1`, Dual CUDA 13 & CUDA 12)

Measured on 40 DNA HMMs x 37.9 Mbp genome (75.8 Mbp searched across both strands; 3.03 Gbp-models) with 100% byte-exact output matching CPU:

```text
GPU Hardware            Stock (1-core)  CPU AVX2 (1-core)  GPU CUDA 13       GPU CUDA 12       GPU vs Stock / CPU
----------------------  --------------  -----------------  ----------------  ----------------  ------------------
NVIDIA L40 (46 GB)      60.36 s         17.09 s (3.53x)    3.95 s (340 MiB)  3.88 s (340 MiB)  15.55x / 4.40x
NVIDIA L4 (23 GB)       -               28.26 s            4.75 s            4.72 s            -      / 5.99x
NVIDIA RTX A5000 (24GB) -               28.47 s            5.16 s            5.23 s            -      / 5.52x
```

*Note:* For short `hmmalign` jobs (<5,000 sequences), default pure-CPU multi-threading (`0.11 s–0.19 s` at 16t) avoids CUDA context startup latency (~0.5 s–1.0 s) and is recommended; `--device gpu` is provided for GPU-resident pipelines and produces byte-identical alignments.

---

## Parity and Byte-Exact Determinism

### Parity vs Stock HMMER 3.4

```text
Check                                           Result
----------------------------------------------  --------------------------------------------------------
nhmmer 5-HMM x 37.9 Mbp genome                  100.00% sig recall (9/9, E<=1e-3), bitscore r = 0.999960
nhmmer 40-HMM x 37.9 Mbp genome                 100.00% sig recall (78/78, E<=1e-3), bitscore r = 0.999810
nhmmer minus-strand genomic coordinates         Exact reverse-complement match (alifrom > alito)
hmmalign Protein (2,000 seqs, Stockholm)        100.00% exact match columns (2,000/2,000)
hmmalign DNA (2,000 seqs, --trim afa)           100.00% exact match columns (2,000/2,000)
Interop: stock nhmmer on fast-built DNA HMM     100.00% sig recall (9/9), bitscore r = 0.999834
Interop: stock hmmsearch on fast-built Prot HMM 100.00% recall (30/30), bitscore r = 0.994815
```

### Byte-Exact Determinism Matrix

Verified byte-for-byte identical SHA-256 across all tested hardware and runtime modes:

- **`nhmmer` (5-HMM x 37.9 Mbp `.tbl`):** identical SHA-256 across CPU `1t`, CPU `16t`, `NHMMER_FAST_ISA=portable`, `NHMMER_FAST_ISA=avx2`, `taskset` single-core pinning, `--device auto` with `CUDA_VISIBLE_DEVICES=""` fallback, CUDA 13 GPU, and CUDA 12 GPU on L40, L4, and RTX A5000.
- **`nhmmer` (40-HMM x 37.9 Mbp `.tbl`):** `CPU == GPU CUDA 13 == GPU CUDA 12` byte-exact on L40, L4, and RTX A5000.
- **`hmmalign` (2,000 proteins `.sto`):** identical SHA-256 across CPU `1t`, CPU `16t`, `portable`, fallback, CUDA 13 GPU, and CUDA 12 GPU on L40, L4, and RTX A5000.
- **`hmmbuild` (multi-MSA `.hmm`):** identical SHA-256 across `1t` and `16t`.
- **Zero-CUDA default guarantee:** verified via `LD_DEBUG=libs` on GPU hosts that default `--device cpu` opens zero CUDA shared libraries (`0 MiB` VRAM).

---

## Usage

### Drop-In Invocation (Wrappers or Subcommands)

```bash
# Default pure-CPU mode (0 MiB VRAM, zero CUDA init):
nhmmer --cpu 16 --tblout hits.tbl --dfamtblout hits.dfam -A hits.sto query.hmm genome.fna.gz
hmmbuild --cpu 16 model.hmm alignment.sto
hmmalign --cpu 16 --trim --outformat afa -o aligned.afa model.hmm seqs.faa

# Opt-in GPU mode (CUDA 13 or CUDA 12, byte-identical to CPU):
nhmmer --device gpu --cpu 16 --tblout hits.tbl query.hmm genome.fna
nhmmer --gpu 1 --cpu 16 query.fna genome.fna
hmmalign --device gpu -o aligned.sto model.hmm seqs.faa

# Auto GPU with silent CPU fallback if no GPU is present:
nhmmer --device auto --cpu 16 query.hmm genome.fna

# Explicit multi-call binary form:
nhmmer-fast nhmmer [options] <query hmm|msa|fasta> <target seqdb>
nhmmer-fast hmmbuild [options] <hmmfile_out> <msafile>
nhmmer-fast hmmalign [options] <hmmfile> <seqfile>
```

### Environment Variables

- `NHMMER_FAST_CUDA_LIB`: explicit path to `libnhmmer_fast_cuda.so` or `libnhmmer_fast_cuda_cu12.so`.
- `NHMMER_FAST_CUDA_DIR`: directory searched for CUDA backend libraries before `<exe_dir>` and `<exe_dir>/../lib`.
- `NHMMER_FAST_ISA`: force CPU SIMD tier (`portable`, `avx2`, `avx512`) for testing or verification.

---

## Building From Source

```bash
# Pure-CPU binary (Rust std-only, zero external crates, offline):
cargo build --release --offline
cargo test --release --offline

# Optional dual CUDA 13 + CUDA 12 GPU libraries:
./scripts/build_cuda.sh dist/lib
```
