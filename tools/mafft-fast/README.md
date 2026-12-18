# mafft-fast

> **Credits & Original Authors**
> - **Original Tool:** [MAFFT](https://mafft.cbrc.jp/alignment/software/) by **Kazutaka Katoh, Daron M. Standley et al.** — Paper: [*Mol. Biol. Evol.* 2013](https://doi.org/10.1093/molbev/mst010) (`BSD-3-Clause`).
> - **Rust Base:** [rust-MAFFT](https://github.com/luksgrin/rust-MAFFT) by **Lucas Goiriz (`luksgrin`)** (`MIT AND BSD-3-Clause`, commit `91903cc`).
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Thank you for creating and sharing this tool; please cite their paper!*

`mafft-fast` is a high-performance **Rust + C SIMD (AVX-512 / AVX2) + dual CUDA 13/12** drop-in acceleration of **MAFFT** multiple sequence alignment (`L-INS-i`, `G-INS-i`, `E-INS-i`, `FFT-NS-2`, `FFT-NS-i`, `--auto`, `--add --keeplength`).

- **100% bit-exact parity** with C MAFFT 7.526 across all 20 benchmark cases and all 5 compute backends (`CU13 == CU12 == AVX-512 == AVX2 == scalar == C MAFFT 7.526`), plus deterministic output across all thread counts (`1t == 8t == 16t == 32t`).
- **Zero external links:** the main binary links only `libc`, `libm`, and `libgcc_s`. Dual CUDA 13 (`sm_75,80,86,89,90,120` + `compute_120` PTX) and CUDA 12 (`sm_75..sm_90` + `compute_90` PTX) libraries are loaded via `dlopen`, with automatic runtime CPUID fallback (`AVX-512 -> AVX2 -> baseline x86-64`).
- **Cgroup-safe concurrency:** worker pools are clamped to `std::thread::available_parallelism()`, eliminating spin-barrier livelock under 1-core Slurm/Docker cgroups (`taskset -c 0 --thread 8`).

## Verified Performance (Before -> After vs C MAFFT 7.526)

All benchmarks compare unmodified **C MAFFT 7.526** directly against **`mafft-fast`** on identical public protein MSA cohorts (`adeno_fiber` 242 seqs ~171 aa; `hemopexin` 500 & 1000 seqs ~45 aa).

### GPU Mode (NVIDIA H200, CUDA 13/12 warp-per-pair `__shfl_up_sync` wavefront DP)

```text
Cohort / Mode              Stage                  Speedup   Time (C 7.526 -> mafft-fast)   Memory / VRAM (Before -> After)  Parity
-------------------------  ---------------------  --------  -----------------------------  -------------------------------  ---------
adeno_fiber (242 seqs)     L-INS-i pairwise DP    180x      7.88 s -> 0.044 s              n/a -> 0.51 GiB slab (140 MiB)   100% bit-exact
adeno_fiber (242 seqs)     G-INS-i pairwise DP    189x      9.09 s -> 0.048 s              n/a -> 0.51 GiB slab (142 MiB)   100% bit-exact
hemopexin_500 (500 seqs)   L-INS-i pairwise DP     55x      2.64 s -> 0.048 s              n/a -> 0.51 GiB slab (164 MiB)   100% bit-exact
hemopexin_1000 (1k seqs)   L-INS-i pairwise DP     77x     11.00 s -> 0.142 s              n/a -> 0.51 GiB slab (325 MiB)   100% bit-exact
adeno_fiber (242 seqs)     L-INS-i end-to-end 2c   4.62x   16.71 s -> 3.62 s (2c+H200)     28 MiB -> 137 MiB RAM + 0.51G    100% bit-exact
adeno_fiber (242 seqs)     G-INS-i end-to-end 2c   4.70x   16.95 s -> 3.61 s (2c+H200)     28 MiB -> 139 MiB RAM + 0.51G    100% bit-exact
```

*(GPU pairwise times measure the all-vs-all DP + device traceback kernel; end-to-end 2-core Slurm wall times include ~0.75 s cold CUDA driver initialization and CPU iterative refinement.)*

### CPU-Only Mode (AMD EPYC 7702, AVX2, `CUDA_VISIBLE_DEVICES=""`)

```text
Cohort / Mode              Threads   Speedup vs C 7.526   Time (C 7.526 -> mafft-fast)   Peak RSS (Before -> After)  Parity
-------------------------  --------  -------------------  -----------------------------  --------------------------  ---------
adeno_fiber L-INS-i        1t        4.19x                16.71 s -> 3.99 s              28.0 MiB -> 41.5 MiB        100% bit-exact
adeno_fiber L-INS-i        16t       4.09x                2.70 s  -> 0.66 s              56.0 MiB -> 55.9 MiB        100% bit-exact (EQ_1t)
adeno_fiber G-INS-i        1t        4.32x                16.95 s -> 3.92 s              28.0 MiB -> 35.7 MiB        100% bit-exact
adeno_fiber G-INS-i        16t       4.40x                3.08 s  -> 0.70 s              54.1 MiB -> 56.0 MiB        100% bit-exact (EQ_1t)
adeno_fiber FFT-NS-2       16t       5.33x                0.32 s  -> 0.06 s              287.4 MiB -> 2.0 MiB        100% bit-exact
hemopexin_500 L-INS-i      16t       2.79x (13.5x vs rs)  4.33 s  -> 1.55 s              70.0 MiB -> 60.0 MiB        100% bit-exact (EQ_1t)
hemopexin_500 L-INS-i      32t       2.83x (18.7x vs rs)  4.21 s  -> 1.49 s              70.0 MiB -> 69.4 MiB        100% bit-exact (EQ_1t)
hemopexin_1000 L-INS-i     16t       2.83x (6.4x vs rs)   25.06 s -> 8.84 s              310.1 MiB -> 273.2 MiB      100% bit-exact (EQ_1t)
hemopexin_1000 FFT-NS-2    16t       2.86x                0.40 s  -> 0.14 s              292.0 MiB -> 10.0 MiB       100% bit-exact
```

*(Note: vs scalar `rust-MAFFT` 0.2.0 `91903cc`, `mafft-fast` is `6.4x–18.7x` faster on multi-core L-INS-i by eliminating per-branch allocation/futex thrashing, cutting `SYS` time from 424–901 s down to 0.3–3.3 s.)*

## Drop-In Usage

`mafft-fast` accepts standard MAFFT CLI flags plus optional accelerator flags (`--device auto|cuda|cpu`, `--gpu-id <N>`, `--info`):

```bash
# Inspect detected CPU SIMD ISA and CUDA GPU
mafft-fast --info

# Standard MAFFT modes (exact drop-in syntax)
mafft-fast --localpair --maxiterate 1000 --thread 16 input.fa > aligned.fa   # L-INS-i
mafft-fast --globalpair --maxiterate 1000 --thread 16 input.fa > aligned.fa  # G-INS-i
mafft-fast --retree 2 --maxiterate 0 --thread 16 input.fa > aligned.fa       # FFT-NS-2
mafft-fast --auto --thread 16 input.fa > aligned.fa                          # --auto
mafft-fast --add new.fa --keeplength existing.aln.fa > combined.fa           # --add

# Force GPU or pure CPU mode
mafft-fast --device cuda --gpu-id 0 --localpair --maxiterate 1000 input.fa > aligned.fa
mafft-fast --device cpu --thread 16 --localpair --maxiterate 1000 input.fa > aligned.fa
```

## Build from Source

```bash
# Build CPU binary (portable AVX-512 + AVX2 + baseline with runtime CPUID dispatch)
cargo build --release -p mafft-rs --bin mafft-fast

# Optional: build dual CUDA 13 & CUDA 12 shared libraries (loaded via dlopen)
nvcc -O3 -std=c++17 -fmad=false --shared -Xcompiler -fPIC -cudart static -Icsrc \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  csrc/mafft_cuda.cu -o libmafft_cuda.so
```
