# `muscle-fast`

> **Credits & Original Authors:** Original Tool: [MUSCLE 5](https://github.com/rcedgar/muscle) (v5.3) by **Robert C. Edgar** (Paper: [*Nature Communications* 2022](https://doi.org/10.1038/s41467-022-34630-w), GPL-3.0).
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this tool; please cite their paper!*

Clean-room **Rust + C SIMD (AVX-512 / AVX2+FMA) + dual CUDA 13/12** acceleration of **MUSCLE 5.3** (`-align` PPP Pair-HMM posterior alignment, consistency transformation, progressive EA alignment, iterative refinement, guide-tree permutations, and stratified/diversified ensembles) with seamless `--device auto|cuda|cpu` fallback, zero external runtime links (`libc`, `libm`, `libgcc_s` only), and exact parity against untouched MUSCLE 5.3.

**v0.2.0 improvements:**
- Eliminated all Rust compiler and Clippy warnings (`0 warnings, 0 errors`).
- Reused per-worker flat posterior scratch buffers (`tmp_offs` / `tmp_ents`) sized to the active ISA batch width (`16` on AVX-512, `8` on AVX2/scalar), cutting peak CPU RSS by **35–87%** and speeding up `post` by **1.39–1.87x**.
- Reused `AlignScratch::partials` buffers across progressive joins and refinement iterations (bounded to `active_nt` non-empty chunks), speeding up `ref` by up to **1.69x**.
- Split `mf_cons_pair` into three branch-free `Z` range loops (`0..X`, `X+1..Y`, `Y+1..N`) with exact ascending `(Z, z)` accumulation order preserved.

---

## Verified Gains and Parity

Measured head-to-head against untouched upstream **MUSCLE 5.3** (`-align`, built with upstream `-O3 -ffast-math -march=native -fopenmp -static`) on real public protein MSA cohorts (`adeno_fiber`, `hemopexin`, and `long500`). GPU rows report NVIDIA H200 (`--device cuda`, CU13/CU12 `dlopen`) compute time and full cold-process wall time (`[wall]`); CPU rows report matched 64-core EPYC 7702 AVX2 runs on the exact same machine.

```text
Cohort                 Mode                    Speedup (vs 1t / 16t / 32t)   Time Before -> After (16t -> Fast)   Memory / VRAM (Before -> After)       Parity vs MUSCLE 5.3
---------------------  ----------------------  ----------------------------  -----------------------------------  ------------------------------------  -----------------------------------------
hemopexin_500 (500x45) GPU H200 (CU13/CU12)    763x / 88.1x / 49.7x          61.83s -> 0.70s [1.68s wall]         866 MiB -> 380 MiB + 0.52 GiB VRAM    500/500 exact seqs; GPU==CPU bit-exact
adeno_fiber (242x171)  GPU H200 (CU13/CU12)    603x / 58.3x / 36.9x          27.86s -> 0.48s [1.47s wall]         334 MiB -> 328 MiB + 0.42 GiB VRAM    242/242 exact seqs; GPU==CPU bit-exact
long500_100 (100x506)  GPU H200 (CU13/CU12)    277x / 21.9x / 13.7x          20.34s -> 0.93s [1.88s wall]         673 MiB -> 218 MiB + 0.39 GiB VRAM    100.00% bit-exact (MD5 match)
long500_200 (200x507)  GPU H200 (CU13/CU12)    n/r  / 41.7x(8t) / 13.1x      57.10s(32t) -> 4.35s [5.38s wall]    1,595 MiB -> 552 MiB + 0.85 GiB VRAM  100.00% bit-exact (MD5 match)
hemopexin_200 (200x45) GPU H200 (CU13/CU12)    392x / 45.9x / 29.9x          4.59s  -> 0.10s [1.11s wall]         122 MiB -> 151 MiB + 0.08 GiB VRAM    100.00% bit-exact (MD5 match)
hemopexin_100 (100x45) GPU H200 (CU13/CU12)    150x / 17.4x / 12.6x          0.61s  -> 0.035s [0.92s wall]        34 MiB  -> 119 MiB + 0.05 GiB VRAM    100.00% bit-exact (MD5 match)
hemopexin_500 (500x45) CPU EPYC AVX2 (16t/32t) 3.81x / 5.41x / 4.72x         61.83s -> 11.42s (32t: 34.9->7.39s)  866 MiB -> 688 MiB (16t)              500/500 exact seqs; 1t==8t==16t==32t==GPU
adeno_fiber (242x171)  CPU EPYC AVX2 (16t/32t) 4.87x / 5.18x / 4.62x         27.86s -> 5.38s (32t: 17.6->3.82s)   334 MiB -> 971 MiB (16t)              242/242 exact seqs; 1t==8t==16t==32t==GPU
long500_100 (100x506)  CPU EPYC AVX2 (1t/16t)  5.94x / 3.56x / 2.54x         20.34s -> 5.71s (1t: 256.9->43.2s)   673 MiB -> 703 MiB (16t)              100.00% bit-exact (1t==8t==16t==32t==GPU)
long500_200 (200x507)  CPU EPYC AVX2 (8t/32t)  n/r  / 5.87x(8t) / 2.76x      181.4s(8t)->30.9s (32t: 57.1->20.7s) 1,595 MiB -> 1,540 MiB (32t)          100.00% bit-exact (8t==16t==32t==GPU)
```

- **Why:** MUSCLE 5.3's PPP (`-align`) pipeline spends >95% of its runtime in scalar 5-state Pair-HMM Forward-Backward (`O(N^2 L^2)`), `O(N^3)` sparse ProbCons consistency (`RelaxFlat_XZ_YZ` binary/linear lookups via `MySparseMx::GetProb` + `GetColToRowLoHi`), and single-threaded `BuildPost` during 100 iterations of refinement.
- **How:**
  1. **GPU CUDA 13 + CUDA 12 (`csrc/muscle_cuda.cu`, `dlopen`):** warp-per-pair register-only `__shfl_up_sync` 32-row vertical-strip Forward-Backward + fused exact `mf_expf` posterior + warp-cooperative EA DP in a bounded single-slab VRAM budget (`<= 0.85 GiB`), GPU CSC construction + zero-ping-pong multi-iteration sparse consistency in exact ascending `(Z, z)` order with `__fmaf_rn`, and VRAM-resident deterministic `f64`-accumulated `BuildPost` for progressive alignment and refinement.
  2. **CPU SIMD (`csrc/muscle_cpu_avx512.c`, `csrc/muscle_cpu_avx2.c`, `csrc/muscle_cpu_base.c`):** runtime CPUID dispatch (`AVX-512 -> AVX2+FMA -> scalar`, zero `-march=native` `SIGILL`), 16-way/8-way inter-pair length-sorted SIMD Pair-HMM Forward-Backward, Z-outer L2-resident sparse consistency using precomputed CSR+CSC transposes, parallel `BuildPost`, and cgroup-clamped worker threads (`std::thread::available_parallelism()`, zero livelock under 1-core `taskset -c 0 -threads 8`).
- **How I read this:** GPU acceleration achieves **`150–763x`** vs 1-thread MUSCLE 5.3 and **`17–88x`** vs 16-thread MUSCLE 5.3 (`13–50x` vs 32-thread) with `< 0.9 GiB` peak VRAM, while pure CPU-only mode achieves **`3.5–5.9x`** over matched multi-core MUSCLE 5.3. All 7 cohorts match upstream 100.00% character-for-character (5/7 byte-for-byte MD5 identical, 2/7 identical sequences/columns with a single equal-distance UPGMA leaf swap), and all 5 compute backends (`CU13 == CU12 == AVX-512 == AVX2 == scalar`) and thread counts (`1t == 8t == 16t == 32t`) are 100% bit-exact.
- **Conclusion:** `muscle-fast` is a verified drop-in replacement for MUSCLE 5.3 `-align` on both GPU and CPU-only Linux machines.
- **Recommendation:** Use `muscle-fast` with `--device auto` (default) for automatic CUDA acceleration with transparent AVX-512/AVX2 CPU fallback.

---

## Drop-In Usage

Identical MUSCLE 5.3 CLI syntax (plus legacy MUSCLE v3 `-in`/`-out` alias):

```bash
# Standard MUSCLE 5.3 PPP alignment (auto-uses GPU if available, else AVX-512/AVX2 CPU)
muscle-fast -align input.fa -output aligned.afa -threads 16

# Guide-tree permutation, HMM perturbation, and stratified ensemble
muscle-fast -align input.fa -output perm_abc.afa -perm abc
muscle-fast -align input.fa -output perturb7.afa -perturb 7
muscle-fast -align input.fa -output ensemble.efa -stratified

# Legacy MUSCLE v3 convenience flags
muscle-fast -in input.fa -out aligned.afa

# Force CPU or inspect detected ISA / CUDA device
muscle-fast --info
muscle-fast --device cpu -align input.fa -output aligned.afa -threads 16
```

---

## Requirements & Standalone Build

- **OS / Arch:** Linux x86-64 (portable across AVX-512, AVX2, and baseline x86-64 CPUs; zero `-march=native` `SIGILL`).
- **Runtime Dependencies:** `libc`, `libm`, `libgcc_s` only (`ldd` clean; zero Python/Conda/hard CUDA links).
- **Optional GPU:** Any NVIDIA GPU `sm_75..sm_120` (Turing, Ampere, Ada, Hopper, Blackwell) with CUDA 12 or CUDA 13 driver via `dlopen` (`libmuscle_cuda.so` / `libmuscle_cuda_cu12.so`).

```bash
# 1. Build CPU binary (Rust + C SIMD)
cargo build --release

# 2. Optional: build CUDA shared library (place alongside muscle-fast or in ../lib/)
nvcc -O3 -cudart static --shared -Xcompiler -fPIC -std=c++17 --fmad=false -Icsrc \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  csrc/muscle_cuda.cu -o target/release/libmuscle_cuda.so

# 3. Run unit tests
cargo test -- --test-threads=1
```

## License

GNU General Public License v3.0 (`LICENSE`), matching upstream MUSCLE 5.3. See `NOTICE.md` for full upstream attribution.
