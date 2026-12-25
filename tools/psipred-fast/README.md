# psipred-fast

> **Original Tool:** [PSIPRED v4.0](http://bioinf.cs.ucl.ac.uk/psipred/)
> **Original Author:** David T. Jones (Bioinformatics Group, Department of Computer Science, University College London)
> **Original Papers:**
> - Jones, D. T. (1999). *Protein secondary structure prediction based on position-specific scoring matrices.* Journal of Molecular Biology, 292(2), 195–202. https://doi.org/10.1006/jmbi.1999.3091
> - Buchan, D. W. A., & Jones, D. T. (2019). *The PSIPRED Protein Analysis Workbench: 20 years on.* Nucleic Acids Research, 47(W1), W402–W407. https://doi.org/10.1093/nar/gkz297
>
> **License & Credit:** This clean-room MIT native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers when using PSIPRED predictions in published work. No upstream PSIPRED source code or trained weight files (`weights*.dat`) are bundled; pass your own PSIPRED v4.0 weight files on the command line exactly like upstream.

---

## Overview

`psipred-fast` is a clean-room, zero-dependency (`std`-only Rust + C11 AVX-512/AVX2/scalar + optional dual CUDA 13/12 pure Driver API shims via `dlopen`) drop-in replacement for **PSIPRED v4.0**:

- **`psipred`**: Stage-1 35-residue sliding-window locally-connected convolutional + MLP ensemble (`1435 -> 1215 -> 40 -> 3`) producing `.ss` output.
- **`psipass2`**: Stage-2 15-residue window iterative filter MLP (`64 -> 25 -> 3`) with singleton smoothing producing `.ss2` and `.horiz` outputs.
- **`seq2mtx`**: Single-sequence FASTA/EMBL/GCG/OWL BLOSUM62 `.mtx` generator.
- **`chkparse`**: BLAST+ ASN.1 `PssmWithParameters` checkpoint (and NCBI BLAST+ ASCII `.pssm`) to `.mtx` converter.
- **`predict`**: Native proteome-scale multi-FASTA / multi-`.mtx` batch pipeline that loads the ~18.4 MB weight ensemble once and evaluates thousands of proteins in a single pass with bounded RAM/VRAM.

### Why Stock PSIPRED v4.0 Is Slow — And How `psipred-fast` Accelerates It

1. **ASCII Weight Loading (`fscanf`):** Stock `psipred` parses ~18.4 MB (`1,494,939` floats) of ASCII weight files (`weights.dat`, `weights.dat2`, `weights.dat3`) sequentially with `fscanf("%lf")` on every protein invocation (~450 ms/protein). `psipred-fast` replaces this with a parallel exact decimal parser (plus optional `--weights-cache <dir>` binary caching) and amortizes weight loading across entire proteomes in `predict` / `--batch-dir` / `--fasta-batch` mode.
2. **Memory-Bound Scalar Triple Loops:** Stock `psipred` evaluates one residue at a time, streaming ~1.8 MB of Layer-1 weights per residue with 1 MAC per weight load. `psipred-fast` packs tiles of 16 residues into Structure-of-Arrays (SoA) L1/L2-resident tiles (`16x` weight reuse) and evaluates them with C11 AVX-512 / AVX2 / scalar kernels using exact non-FMA IEEE-754 arithmetic (`-ffp-contract=off`), plus multi-threaded tile scheduling.
3. **Optional Dual CUDA 13/12 GPU Offload:** With `--device gpu` (or `--gpu 1`), `psipred-fast` dynamically loads `libpsipred_fast_cuda.so` (CUDA 13, `sm_75..sm_120` + `sm_120` PTX) or `libpsipred_fast_cuda_cu12.so` (CUDA 12, `sm_75..sm_90` + `sm_90` PTX) via `dlopen` (pure Driver API, linking `libc.so.6` only). Default `--device cpu` opens **zero** CUDA/NVIDIA libraries.

---

## Performance & Numerical Parity (Real Biological Data)

Benchmarked head-to-head against unmodified **PSIPRED v4.01** on real SwissProt protein cohorts and PDB 1FX1 Flavodoxin (`example.fasta`), using real PSIPRED v4.0 weights (`weights_s.dat{,2,3}`, `weights.dat{,2,3}`, `weights_p2.dat`).

### Single-Protein Drop-In Parity & Speed (AMD EPYC 7452, CPU)

| Input | Length | Stock `psipred` | `psipred-fast` CPU 1t | `psipred-fast` CPU 16t | Speedup (1t / 16t) | RAM (Before -> After) | Parity vs Stock |
|---|---:|---:|---:|---:|---:|---:|---|
| 1FX1 Flavodoxin (single) | 147 aa | 0.55 s | 0.08 s | 0.02 s | **6.9x / 27.5x** | 15.0 MiB -> 13.0 / 19.0 MiB | 100.00% byte-exact (`.mtx`, `.ss`, `.ss2`, `.horiz`) |
| 1FX1 PSI-BLAST `.chk` (profile) | 147 aa | 0.62 s | — | 0.02 s | **31.0x** | 15.0 MiB -> 20.0 MiB | 100.00% byte-exact (`chkparse`, `.ss`, `.ss2`, `.horiz`) |
| Medium SwissProt protein | 458 aa | 0.97 s | 0.09 s | 0.02 s | **10.8x / 48.5x** | 15.0 MiB -> 13.0 / 19.0 MiB | 100.00% byte-exact (`.mtx`, `.ss`, `.ss2`, `.horiz`) |
| Long SwissProt protein | 2,432 aa | 3.72 s | 0.19 s | 0.03 s | **19.6x / 124.0x** | 15.0 MiB -> 13.1 / 20.0 MiB | 100.00% byte-exact (`.mtx`, `.ss`, `.ss2`, `.horiz`) |

### v0.2.0 CPU Kernel Upgrade (`v0.1.0 -> v0.2.0`, AMD EPYC 7452 AVX2, Median of 3 Runs)

v0.2.0 adds paired-tile (`2t x 2k` AVX2 / `2t x 4k` AVX-512) Stage-1 Layer-1 kernels that halve L3/DRAM weight traffic and scalar weight broadcasts, an atomic-cached SIMD capability detector, and hoisted per-worker Stage-2 scratch buffers (zero extra dependencies, 0 MiB VRAM, 100.00% byte-exact parity with v0.1.0 across `1t == 8t == 16t == scalar == avx2 == avx512`).

| Cohort | Threads | v0.1.0 | v0.2.0 | Speedup | Peak RSS (Before -> After) | Parity vs v0.1.0 |
|---|---:|---:|---:|---:|---:|---|
| 100 proteins (25,520 aa) | 1t | 1.7323 s | **1.2075 s** | **1.43x** | 15.94 -> 15.94 MiB | Byte-exact |
| 100 proteins (25,520 aa) | 8t | 0.2185 s | **0.1989 s** | **1.10x** | 22.00 -> 22.00 MiB | Byte-exact |
| 100 proteins (25,520 aa) | 16t | 0.1366 s | **0.1228 s** | **1.11x** | 21.00 -> 22.00 MiB | Byte-exact |
| 1,000 proteins (298,903 aa) | 1t | 16.4416 s | **13.9107 s** | **1.18x** | 44.33 -> 44.33 MiB | Byte-exact |
| 1,000 proteins (298,903 aa) | 8t | 2.3245 s | **2.0965 s** | **1.11x** | 41.00 -> 42.00 MiB | Byte-exact |
| 1,000 proteins (298,903 aa) | 16t | 1.2909 s | **1.1506 s** | **1.12x** | 42.00 -> 42.00 MiB | Byte-exact |

### Multi-Protein Cohort Benchmarks (CPU & GPU Separate Rows)

**100 Real SwissProt Proteins (24,389 residues) — Head-to-Head vs Stock PSIPRED v4.0 Loop:**

| Mode / Hardware | Speedup | Wall Time (Before -> After) | Host RAM / GPU VRAM | Q3 Parity / Max Prob Diff |
|---|---:|---:|---:|---|
| **CPU 1t** (AMD EPYC 7452, AVX2) | **43.3x** | 68.45 s -> **1.58 s** | 15.0 MiB -> 15.8 MiB RAM | 100.00% (100/100 byte-exact, 0.000 diff) |
| **CPU 16t** (AMD EPYC 7452, AVX2) | **526.5x** | 68.45 s -> **0.13 s** | 15.0 MiB -> 22.0 MiB RAM | 100.00% (100/100 byte-exact, 0.000 diff) |
| **GPU** (NVIDIA RTX A5000, CU13) | **152.1x** | 68.45 s -> **0.45 s** | 178 MiB RAM / 124.1 MiB VRAM | 100.00% Q3 (24,389/24,389), max diff 0.001 |
| **GPU** (NVIDIA RTX A5000, CU12) | **131.6x** | 68.45 s -> **0.52 s** | 178 MiB RAM / 124.1 MiB VRAM | 100.00% Q3 (24,389/24,389), max diff 0.001 |
| **GPU** (NVIDIA L40, CU13) | **83.5x** | 68.45 s -> **0.82 s** | 173 MiB RAM / 124.1 MiB VRAM | 100.00% Q3 (24,389/24,389), max diff 0.001 |
| **GPU** (NVIDIA L40, CU12) | **85.6x** | 68.45 s -> **0.80 s** | 175 MiB RAM / 124.1 MiB VRAM | 100.00% Q3 (24,389/24,389), max diff 0.001 |

**Large Proteome Scaling — 1,000 Proteins (301,583 aa) & 5,000 Proteins (1,897,433 aa):**

| Cohort | Mode / Hardware | Wall Time | Throughput | Host RAM / GPU VRAM | Q3 Parity vs CPU |
|---|---|---:|---:|---:|---|
| 1,000 proteins (301,583 aa) | **CPU 1t** (EPYC 7452, AVX2) | 16.38 s | 61 seq/s (18.4k aa/s) | 48.5 MiB RAM | Reference (bit-exact `1t == 16t`) |
| 1,000 proteins (301,583 aa) | **CPU 16t** (EPYC 7452, AVX2) | 1.40 s | 714 seq/s (215k aa/s) | 43.0 MiB RAM | 100.00% bit-exact |
| 1,000 proteins (301,583 aa) | **GPU** (RTX A5000, CU13 / CU12) | **1.03 s / 1.02 s** | 980 seq/s (296k aa/s) | 206 MiB RAM / 164.6 MiB VRAM | 100.00% Q3 (301,583/301,583), max diff 0.001 |
| 1,000 proteins (301,583 aa) | **GPU** (L40, CU13 / CU12) | **1.37 s / 1.95 s** | 730 seq/s (220k aa/s) | 204 MiB RAM / 164.6 MiB VRAM | 100.00% Q3 (301,583/301,583), max diff 0.001 |
| 5,000 proteins (1,897,433 aa) | **CPU 16t** (EPYC 7452, AVX2) | 7.71 s | 649 seq/s (246k aa/s) | 184 MiB RAM | Reference |
| 5,000 proteins (1,897,433 aa) | **GPU** (RTX A5000, CU13) | **3.26 s** | **1,534 seq/s (582k aa/s)** | 363 MiB RAM / 165.9 MiB VRAM | 100.00% `CU13 == CU12` bit-exact |
| 5,000 proteins (1,897,433 aa) | **GPU** (L40, CU12) | **5.49 s** | 911 seq/s (346k aa/s) | 361 MiB RAM / 165.9 MiB VRAM | 100.00% `CU13 == CU12` bit-exact |

*Notes:* GPU wall times include cold CUDA primary-context initialization (~0.35–0.70 s); GPU advantage scales with proteome size (`5,000+` proteins runs >2.3x faster than 16-core CPU at a fixed `165.9 MiB` VRAM cap). Single-core oversubscription stress (`CUDA_VISIBLE_DEVICES="" taskset -c 0 -t 8`) completes `cohort_100` in `1.46 s` with bit-exact output and zero livelock.

---

## Drop-In CLI Usage

Use the drop-in wrappers in `wrappers/` (or `psipred-fast <subcommand>`) with identical upstream PSIPRED v4.0 syntax:

```bash
# 1. Single-sequence pipeline (drop-in syntax)
seq2mtx example.fasta > example.mtx
psipred example.mtx /path/to/psipred/data/weights_s.dat \
        /path/to/psipred/data/weights_s.dat2 \
        /path/to/psipred/data/weights_s.dat3 > example.ss
psipass2 /path/to/psipred/data/weights_p2.dat 1 1.0 1.0 example.ss2 example.ss > example.horiz

# 2. PSI-BLAST checkpoint (.chk or ASCII .pssm) pipeline
chkparse query.chk > query.mtx
psipred query.mtx /path/to/psipred/data/weights.dat \
        /path/to/psipred/data/weights.dat2 \
        /path/to/psipred/data/weights.dat3 > query.ss
psipass2 /path/to/psipred/data/weights_p2.dat 1 1.0 1.0 query.ss2 query.ss > query.horiz

# 3. Native batch proteome prediction (loads weights once!)
psipred-fast predict --weights-dir /path/to/psipred/data --single \
    -i proteome.faa -o out_dir/ -t 16

# 4. GPU-accelerated proteome prediction (single combined TSV or .ss2 output)
psipred-fast predict --weights-dir /path/to/psipred/data --single \
    --device gpu -i proteome.faa -o predictions.tsv --format tsv

# 5. Batched profile prediction from a list of .mtx files
psipred-fast predict --weights-dir /path/to/psipred/data \
    --mtx-list mtx_files.txt -o out_dir/ --device auto
```

### Acceleration Flags

- `--device cpu|gpu|auto`: Execution backend (default: `cpu`; opens zero CUDA libraries).
- `--gpu 0|1`: Shorthand for `--device cpu` (`0`) or `--device gpu` (`1`).
- `--simd auto|avx512|avx2|scalar`: Select CPU SIMD dispatch target.
- `-t, --threads N`: Number of CPU worker threads (default: `min(cores, 16)`).
- `--weights-cache <dir>`: Optional directory for binary-cached parsed weights.
- `--batch-dir <dir>` / `--fasta-batch <file>` (on `psipred`): Batch Stage-1 inference across a directory of `.mtx` files or a multi-FASTA file.

---

## Building from Source

### CPU Binary (Zero Dependencies)

```bash
cargo test
cargo build --release
# Output: target/release/psipred-fast
```

### Optional Dual CUDA 13 / CUDA 12 Driver-API Shims

```bash
./scripts/build_cuda.sh cu13 dist/lib/libpsipred_fast_cuda.so /usr/local/cuda-13
./scripts/build_cuda.sh cu12 dist/lib/libpsipred_fast_cuda_cu12.so /usr/local/cuda-12
```

Both shared libraries use the pure CUDA Driver API (`dlopen("libcuda.so.1")`) and link only `libc.so.6`.

---

## License

MIT — see [LICENSE](LICENSE).
