# famsa-fast

Clean-room **Rust + C + CUDA** rewrite of **FAMSA 2 (v2.5.2)** multiple sequence alignment with **3-instruction PTX `LOP3` + hardware carry-chain bit-parallel LCS**, **exact `O(log N)` GPU Boruvka MST** in `O(N)` VRAM, **AVX-512 VPOPCNTDQ / AVX2** CPU SIMD fallback, **lazy top-down tree-op gap materialization**, and **100.00% bit-exact parity** on official FAMSA 2.5.2 test suites.

## Verified Gains and Parity

All benchmarks compare `famsa-fast` against upstream **FAMSA 2.5.2** (C++ SIMD) across official FAMSA test families (`adeno_fiber` 242 seqs, `hemopexin` 4,188 seqs, `LRR` 15,000 and 50,000 seqs) plus a 500-aa homologous family (`long500`, 5,000 and 15,000 seqs).

```text
Dataset (N seqs, mean L)  Backend                 End-to-End   Tree Build   Throughput      Speedup vs FAMSA 2.5.2       Peak VRAM  Parity
------------------------  ----------------------  -----------  -----------  --------------  ---------------------------  ---------  ---------------------------
LRR 50k (50,000, 21 aa)   H200 GPU (CU13)           1.61 s       0.109 s    30,972 seq/s    5.21x (16t) / 5.76x (32t)    0.28 GiB   Exact MST (55.7x tree 32t)
LRR 15k (15,000, 21 aa)   H200 GPU (CU13)           0.73 s       0.018 s    20,638 seq/s    8.95x (1t)  / 3.16x (32t)    0.26 GiB   Exact MST (355.6x tree 1t)
long500 (15,000, 500 aa)  H200 GPU (CU13)           9.83 s       2.579 s     1,525 seq/s    3.40x (16t) / 1.79x (32t)    0.35 GiB   Exact MST + GPU wave DP
long500 (5,000, 500 aa)   H200 GPU (CU13)           5.13 s       0.287 s       974 seq/s    12.5x (16t) / 7.06x (32t)tr  0.30 GiB   100% bit-exact GPU == CPU
hemopexin (4,188, 45 aa)  H200 GPU (CU13)           0.62 s       0.0067 s    6,775 seq/s    114.4x (1t) / 42.4x (32t)tr  0.25 GiB   100% bit-exact GPU == CPU
hemopexin (4,188, 45 aa)  CPU EPYC AVX2 (32t)       0.42 s       0.283 s     9,887 seq/s    2.21x (1t)  / 1.15x (32t)    0.00 GiB   100% bit-exact GPU == CPU
adeno_fiber (242, 171 aa) CPU EPYC AVX2 (16t)       0.17 s       0.012 s     1,426 seq/s    1.15x (1t)  / 1.27x (32t)    0.00 GiB   242/242 (100.00% bit-exact)
dist/pid CSV (242x242)    H200 GPU / CPU SIMD       0.01 s       0.01 s     58,564 pairs    100% exact                   0.25 GiB   max_abs_diff = 0.000e+00
```

- **Why:** Upstream FAMSA 2.5.2 is CPU-only, uses `N`-barrier sequential Prim MST (limiting scaling past 16–32 cores), mutates gapped sequences eagerly during progressive merges (`O(N^2)` on skewed trees), and crashes with `SIGILL` on AVX2-only CPUs when built with `-march=native`.
- **How:** `famsa-fast` v0.2.0 combines (1) **per-query length-bucketed `O(log N)` GPU Boruvka MST** using 3-instruction PTX `and.b32` + `add.cc`/`addc.cc` + `lop3.b32(..., 0xF2)` LCS, 4-query register tiling (`Q_TILE=4`), and precomputed `pow075` LUTs with FP32 pre-filtering + exact FP64 tie-breaking in `O(N)` VRAM; (2) **GPU wave-batched & wide-profile anti-diagonal affine-gap DP** with device-side traceback plus **CPU AVX-512/AVX2 SoA SIMD DP**; and (3) `O(N * W)` **lazy top-down column-map gap materialization**.
- **How I read this:** On 50,000 sequences (`LRR 50k`), H200 GPU Boruvka cuts guide-tree construction from `6.09 s` (32-core FAMSA 2.5.2) to `0.109 s` (`55.7x`), and lazy tree-op materialization cuts alignment from `2.73 s` to `0.90 s` (`3.0x`) and FASTA saving from `0.36 s` to `0.041 s` (`8.8x`), yielding `5.76x` end-to-end speedup (`30,972 seq/s`) in `0.28 GiB` VRAM. On 15,000 500-aa sequences (`long500 15k`), GPU wave-batched DP cuts alignment from `42.38 s` (v0.1 CPU) to `6.66 s` (`6.37x`) and end-to-end wall time to `9.83 s` (`3.40x` vs 16t / `1.79x` vs 32t FAMSA 2.5.2). On all 16 official/feature alignment runs and all 5 distance/PID CSV matrices, output is **100.00% bit-exact**.
- **Conclusion:** `famsa-fast` is a drop-in, portable, single-binary replacement for FAMSA 2.5.2 that scales cleanly from 242 to 50,000+ sequences with exact parity on GPU (CU13 & CU12) and CPU (AVX-512 & AVX2).
- **Recommendation:** Use `--device auto` (default) for automatic zero-overhead CPU execution on small families (`<3,000` seqs) and automatic GPU Boruvka acceleration on large families (`>=3,000` seqs).

## Requirements

- **OS / Arch:** Linux `x86_64` (runtime CPUID dispatch: `AVX-512 + VPOPCNTDQ -> AVX2 -> scalar`; never emits `SIGILL`).
- **Build:** Rust 1.75+, GCC/Clang; optional NVIDIA CUDA Toolkit 12.x or 13.x (`nvcc`) for GPU acceleration.
- **Runtime Dependencies:** `ldd` links **only** `libc`, `libm`, and `libgcc_s` (pure-Rust gzip via `miniz_oxide`; zero `libz`, zero hard CUDA link).
- **Memory / VRAM:** `O(N)` VRAM (`<0.3 GiB` even for 50,000 sequences); CPU RAM `O(N * L)`.
- **Weights / Databases:** None required (all published matrices `PFASUM43`, `PFASUM31`, `PFASUM60`, `MIQS` are compiled in).

## Standalone Build

```bash
# CPU + automatic dual CUDA (if nvcc is on PATH)
cargo build --release

# CPU-only build (skips nvcc)
FAMSA_SKIP_CUDA=1 cargo build --release
```

Outputs are placed in `target/release/`: `famsa-fast`, `libfamsa_fast.so`, and (when `nvcc` is present) `libfamsa_cuda.so` / `libfamsa_cuda_cu12.so`.

## Usage

```bash
# Inspect detected CPU SIMD ISA and CUDA backend
./target/release/famsa-fast --info

# Default single-linkage MSA (auto GPU/CPU dispatch)
./target/release/famsa-fast -v input.fasta output.aln

# Force GPU or CPU explicitly
./target/release/famsa-fast --device cuda -v input.fasta output.aln
./target/release/famsa-fast --device cpu -t 16 -v input.fasta output.aln

# Guide tree modes, distance/PID matrix export, profile-profile alignment, gzipped output
./target/release/famsa-fast -gt upgma -gz input.fasta output.aln.gz
./target/release/famsa-fast -gt nj -gt_export input.fasta guide.dnd
./target/release/famsa-fast -gt import guide.dnd input.fasta output.aln
./target/release/famsa-fast -medoidtree -gt sl input.fasta output.aln
./target/release/famsa-fast -dist_export -pid -square_matrix input.fasta pid.csv
./target/release/famsa-fast -refine_mode off profile1.fasta profile2.fasta merged.aln
```

## Verification

```bash
# Run unit & integration tests
cargo test

# Verify minimal dynamic linkage (only libc, libm, libgcc_s)
ldd target/release/famsa-fast
ldd target/release/libfamsa_fast.so
```
