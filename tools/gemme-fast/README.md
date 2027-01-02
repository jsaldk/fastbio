# gemme-fast

> **Original Tool:** [GEMME](http://www.lcqb.upmc.fr/GEMME/) (Global Epistatic Model for predicting Mutational Effects)  
> **Original Authors:** Elodie Laine, Yasaman Karami, Alessandra Carbone (LCQB, UMR 7238 CNRS, Sorbonne Université)  
> **Paper:** Laine E, Karami Y, Carbone A. *GEMME: A Simple and Fast Global Epistatic Model Predicting Mutational Effects*. *Molecular Biology and Evolution*, 2019;36(11):2604–2619. <https://doi.org/10.1093/molbev/msz179>  
> **Upstream License:** MIT License  
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

---

`gemme-fast` is a clean-room Rust reimplementation of the GEMME prediction stage
(`computePred.R` + `pred.R`) with a drop-in `gemme.py` wrapper that keeps the upstream command
line. It runs on the CPU (AVX-512 / AVX2 / scalar, picked at run time) or on an NVIDIA GPU
(CUDA 13 or CUDA 12, loaded with `dlopen`). The GPU and CPU give **byte-identical output files**.

## Speed (Before → After)

Before = unmodified upstream `Rscript computePred.R` (the stage `gemme-fast` replaces), full
single-mutant scan, wall time of the whole command, peak resident memory. Inputs: `aliBLAT.fasta`
from the GEMME distribution (14,783 sequences × 263 columns) with its JET trace, and a stress
alignment made from it (236,513 sequences × 263 columns: 16 copies of every homolog with 3 %
random substitutions, fixed seed). Median of 3–5 runs.

```text
GPU  (NVIDIA RTX PRO 6000 Blackwell, 1 host core; --device cuda)
Input             Upstream R          gemme-fast        Speedup   Throughput       RAM (R -> fast)      GPU memory
aliBLAT  14.8k    10.74 s             0.68 s            15.8x     21.7k seq/s      373 MB -> 107 MB     7.7 MiB buffers
stress   236.5k   91.55 s             0.72 s            127x      328k seq/s       3775 MB -> 164 MB    121 MiB buffers

CPU  (Intel Xeon Platinum 8480C, AVX-512, 32 threads; --device cpu, same machine as the R runs)
aliBLAT  14.8k    10.74 s             0.029 s           370x      510k seq/s       373 MB -> 5.5 MB     -
stress   236.5k   91.55 s             0.226 s           405x      1.05M seq/s      3775 MB -> 63 MB     -
```

* **Why the GPU row is slower than the CPU row.** The GPU kernels take 0.3–0.8 ms (aliBLAT) and
  1.0–3.0 ms (stress). Creating the CUDA context takes 0.4–0.6 s per process, which is longer
  than the whole CPU run. So `--device auto` (the default) uses the GPU only when a cost model
  predicts the CPU pass to take over 1 s (about 250 M alignment cells per CPU core). On these
  inputs `auto` runs on the CPU.
* GPU timings were taken on a GPU node that gave the job a single CPU core; the R baseline ran on
  the Xeon machine. The GPU end-to-end time is dominated by context creation either way.
* Single runs on shared nodes show the order of magnitude, not a tight confidence interval.

### v0.1.0 → v0.2.0 CPU Optimization

v0.2.0 replaces the two-pass CPU column statistics with a fused single-pass row-chunked loop
(eliminating `pid`, `dist_trace`, `is_cons`, and intermediate `cnt` allocations, sentinel-padding
`min2` to remove the gap branch, and caching CPU SIMD capabilities atomically), and switches FASTA
parsing to a streaming 1 MiB raw-byte single-pass 256-byte LUT scanner.

Measured on a 64-core AMD EPYC 7452 (AVX2, `--device cpu --verbose`, median of 5 runs; internal
stage timings avoid fork/exec noise on short runs; byte-exact SHA-256 parity across all 9 output
tables):

```text
Input               Threads   Total (v0.1.0 -> v0.2.0)     Read (v0.1.0 -> v0.2.0)      Stats (v0.1.0 -> v0.2.0)     Peak RSS
aliBLAT  14.8k      1         0.089 s -> 0.072 s (1.24x)   0.016 s -> 0.008 s (2.00x)   0.017 s -> 0.010 s (1.70x)   6.0 -> 6.0 MiB
aliBLAT  14.8k      8         0.067 s -> 0.060 s (1.12x)   0.016 s -> 0.007 s (2.29x)   0.006 s -> 0.004 s (1.50x)   6.0 -> 6.0 MiB
aliBLAT  14.8k      16        0.032 s -> 0.021 s (1.52x)   0.016 s -> 0.008 s (2.00x)   0.007 s -> 0.004 s (1.75x)   6.0 -> 6.0 MiB
stress   236.5k     1         0.517 s -> 0.307 s (1.68x)   0.187 s -> 0.098 s (1.91x)   0.261 s -> 0.162 s (1.61x)   65.0 -> 62.0 MiB
stress   236.5k     8         0.269 s -> 0.135 s (1.99x)   0.186 s -> 0.100 s (1.86x)   0.064 s -> 0.024 s (2.67x)   62.0 -> 62.0 MiB
stress   236.5k     16        0.262 s -> 0.124 s (2.11x)   0.187 s -> 0.098 s (1.91x)   0.060 s -> 0.014 s (4.29x)   62.0 -> 62.0 MiB
```

### v0.2.0 → 10WH Streaming & Batched SIMD CPU Optimization

Replaces whole-alignment materialization on the CPU path with a zero-materialization single-open
streaming FASTA parser (`pread` record-boundary parallel chunks on regular files, single-open
sequential streaming on pipes/FIFOs, `EINTR` retry, fail-closed on truncation or inconsistent
widths), adds register-only `vpshufb` AVX2/AVX-512 AA decoding (32B+16B and 64B runs), replaces
branchy per-row `tzcnt` distance loops with branchless 8-way SIMD `seq_diff` in exact ascending
column order + column-major L1-tiled accumulation across 16-sequence batches, adds
`GEMME_FAST_SIMD=scalar|avx2|avx512` dispatch override, and parallelizes multi-table output writes.

Measured on a 32-core AMD EPYC 7371 (AVX2, `--device cpu`, median of 3 interleaved repeats on
local NVMe; 100% SHA-256 byte-exact across all 9 output tables):

```text
Input                 Threads   Wall (before -> after)      Speedup   Peak RSS (before -> after)   RSS Cut
aliBLAT    14.8k×263  1         0.0278 s -> 0.0205 s        1.35x     6.99 -> 3.16 MiB             2.21x
aliBLAT    14.8k×263  8         0.0219 s -> 0.0113 s        1.94x     7.00 -> 3.60 MiB             1.94x
stress_x16 236.5k×263 1         0.3061 s -> 0.1493 s        2.05x     62.57 -> 3.18 MiB            19.7x
stress_x16 236.5k×263 8         0.1285 s -> 0.0368 s        3.49x     62.57 -> 3.18 MiB            19.7x
stress_x16 236.5k×263 16        0.1243 s -> 0.0288 s        4.31x     62.65 -> 5.23 MiB            12.0x
stress_x64 946.0k×263 1         1.2027 s -> 0.5435 s        2.21x     240.59 -> 3.14 MiB           76.7x
stress_x64 946.0k×263 8         0.4873 s -> 0.0829 s        5.88x     240.59 -> 3.57 MiB           67.3x
stress_x64 946.0k×263 16        0.4501 s -> 0.0688 s        6.55x     240.62 -> 5.20 MiB           46.3x
wide_50k   50.0k×1052 1         0.2895 s -> 0.1393 s        2.08x     55.00 -> 5.18 MiB            10.6x
wide_50k   50.0k×1052 8         0.1479 s -> 0.0392 s        3.78x     59.45 -> 8.37 MiB            7.10x
wide_50k   50.0k×1052 16        0.1375 s -> 0.0378 s        3.63x     63.54 -> 12.67 MiB           5.02x
```

## Parity

* **GPU == CPU, byte for byte.** All 9 output tables are identical (`cmp`) between the CPU path,
  the CUDA 13 library and the CUDA 12 library, for the full scan, the stress alignment and `-m`
  mutation mode, on NVIDIA RTX PRO 6000 Blackwell (sm_120), NVIDIA L40 (sm_89) and NVIDIA RTX
  A5000 (sm_86). The unit test `test_cuda_column_stats_equal_cpu_when_available` checks the
  GPU statistics against the CPU bit for bit (random alignments with duplicate rows).
* **CPU == CPU.** AVX-512, AVX2 and scalar code, and 1 to N threads, give bit-identical results
  (unit-tested).
* **vs upstream R.** All 9 tables match `computePred.R` within **max_abs 5.0e-14** on aliBLAT
  (`pssm80`; the prediction tables within 5.3e-15) and 7.1e-15 on the stress alignment, with
  identical `NA` positions. This is the precision R writes with `write.table` (15 digits).

How the GPU stays exact: the only expensive part of GEMME is a per-column pass over the
alignment (symbol counts in the full / >60 % / >80 % identity subsets, and the two smallest
evolutionary distances per column and amino acid). Each sequence's distance is summed by one
GPU thread over its mismatching columns in column order, which is the CPU's summation order
(built with `--fmad=false` and explicit round-to-nearest intrinsics). Counts are integers and
the two smallest distances are order-independent, so every later step sees the same numbers.

## Drop-In Usage

```bash
# Upstream syntax (gemme.py wrapper; runs JET via $JET_PATH when no trace file is given)
python3 gemme.py aliBLAT.fasta -r input -f aliBLAT.fasta

# Skip Java JET when the trace file already exists
python3 gemme.py aliBLAT.fasta --jet-res BLAT_jet.res -t 8 [--device auto|cuda|cpu]

# Native CLI
gemme-fast --ali aliBLAT.fasta --jet-res BLAT_jet.res --prot BLAT -t 8
gemme-fast --ali aliBLAT.fasta --jet-res BLAT_jet.res -m mutations.txt --device cuda --verbose

# Same arguments as Rscript computePred.R <prot> <ali> <TRUE|FALSE> <mutFile|none>
gemme-fast --compute-pred BLAT aliBLAT.fasta TRUE none
```

Device options: `--device auto|cuda|cpu` (default `auto`), `--gpu <index>`, `--verbose` (backend,
CUDA library, init / kernel time and device memory on stderr). `--device cuda` fails with a clear
message when no GPU is usable; `auto` falls back to the CPU (for example with
`CUDA_VISIBLE_DEVICES=""`).

The CUDA libraries are looked up in `$GEMME_FAST_CUDA_DIR`, next to the binary, and in `../lib`;
`libgemme_cuda.so` (CUDA 13) is tried first, then `libgemme_cuda_cu12.so` (CUDA 12).

## Requirements & Build

The binary has no crate dependencies and links only `libc`, `libm` and `libgcc_s`. The CUDA
libraries link the CUDA runtime statically and need only the NVIDIA driver at run time.

```bash
cargo build --release
cargo test --release
# optional GPU backends: CUDA 13 (sm_75..sm_120 + compute_120 PTX), CUDA 12 (sm_75..sm_90 + compute_90 PTX)
scripts/build_cuda.sh target/release [cuda13_root] [cuda12_root]
```
