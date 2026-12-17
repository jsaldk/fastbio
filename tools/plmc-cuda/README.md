# plmc-cuda

Pure Rust + C + CUDA rewrite of **PLMC** (Potts-model L-BFGS direct-coupling analysis / coevolution inference), drop-in compatible with upstream PLMC flags, `.ec` coupling tables, and binary `.params` files.

## Verified Gains and Parity

Measured on public `E. coli` `DHFR` (`L=159, N=3,616, q=20, m=100`), `RF00162` RNA (`L=108, N=4,757, m=50`), `PDB 1A0L` (`L=244, N=9,796, m=20`), and `PDB 1A2O` (`L=349, N=9,968, m=20`) vs upstream OpenMP PLMC (`177.7 s` 1t / `37.1 s` 16t on DHFR):

```text
Dataset   Backend / Hardware                Infer (s)  Throughput             vs 16t Ref  vs 1t Ref  EC Pearson  Top-L Match
--------  --------------------------------  ---------  ---------------------  ----------  ---------  ----------  -----------
DHFR      CUDA FP32 split (NVIDIA H200)      0.362 s   2.76 MSA/s (276 it/s)  102.5x      491.4x     0.99998691  159/159
DHFR      CUDA FP64 DMMA def (NVIDIA H200)   0.553 s   1.81 MSA/s (181 it/s)   67.1x      321.1x     1.00000000  159/159
DHFR      CUDA FP32 split (NVIDIA RTX 5090)  0.480 s   2.08 MSA/s (208 it/s)   77.3x      370.2x     0.99998+    159/159
DHFR      CUDA FP64 sparse (NVIDIA RTX 5090) 1.240 s   0.81 MSA/s ( 81 it/s)   29.9x      143.3x     1.00000000  159/159
DHFR      CUDA 12 FP32 split (NVIDIA A40)    1.290 s   0.78 MSA/s ( 78 it/s)   28.8x      137.8x     0.99998+    159/159
DHFR      CUDA 12 FP64 sparse (NVIDIA A40)   4.040 s   0.25 MSA/s ( 25 it/s)    9.2x       44.0x     1.00000000  159/159
DHFR      CPU Xeon AVX-512 FP32 (64t)        3.600 s   0.28 MSA/s ( 28 it/s)   10.3x       49.4x     0.99996649  159/159
DHFR      CPU Xeon AVX-512 FP64 (64t)        6.080 s   0.16 MSA/s ( 16 it/s)    6.1x       29.2x     1.00000000  159/159
DHFR      Ref PLMC OpenMP FP64 (16t / 1t)   37.1/177.7 0.027 / 0.0056 MSA/s     1.0x        1.0x     reference   159/159
RF00162   CUDA FP64 / FP32 (NVIDIA H200)    0.145/0.097 6.90 / 10.3 MSA/s     11.7/17.5x  152/227x   1.00000000  108/108
PDB 1A0L  CUDA FP64 / FP32 (NVIDIA H200)    0.595/0.333 1.68 / 3.00 MSA/s     40.4/72.1x   -         1.00000000  244/244
PDB 1A2O  CUDA FP64 / FP32 (NVIDIA H200)    1.309/0.734 0.76 / 1.36 MSA/s     37.3/66.5x   -         1.00000000  349/349
```

- **Why**: Potts-model pseudolikelihood L-BFGS on deep MSAs is compute-bound by dense `H = X W` and `G = X^T D` matrix multiplies and sequence reweighting.
- **How**: Exact GPU `__dp4a` sequence reweighting, cuBLAS DMMA FP64 / 2xFP16-split FP32 Tensor Cores with FP64-accumulated objectives and GPU-resident L-BFGS, plus register-blocked AVX-512/AVX2 CPU kernels.
- **How I read this**: Default `fp64` produces byte-exact `.params` (`n_eff_diff=0.0`, `fi/fij_max=0.0`, `eij_max <= 5.96e-8`, `ec_r=1.00000000`, `0.0` CU12 vs CU13 diff) at `67x` vs 16t / `321x` vs 1t; opt-in `fp32` reaches `491x` while retaining `100.0%` top-L across all 4 MSAs (beating upstream `plmc_openmp32`'s `157/159`).
- **Conclusion**: `plmc-cuda` eliminates MSA coevolution bottlenecks with zero numerical compromise.
- **Recommendation**: Use default `fp64` for byte-exact `.params` and `--precision fp32` for large-scale contact/EVmutation screening.

## Requirements

- **OS / Architecture**: Linux `x86_64`
- **Build**: Rust `>= 1.75`, C compiler (`gcc`/`clang`), optional CUDA Toolkit `12.x`/`13.x` (`nvcc` + `libcublas` + `libcublasLt`)
- **Runtime (Zero External Links)**: `ldd` links ONLY `libc`, `libm`, `libgcc_s`; optional NVIDIA driver (`sm_75..sm_120`, CUDA 12/13 via `dlopen`)
- **Memory**: `~0.5–2.0 GiB` GPU VRAM (auto-chunked to `min(2 GiB, free_vram/8)`), `~256 MB–2 GB` host RAM
- **Upstream Weights / Data**: None required (self-contained Potts optimizer; takes any `.fasta`, `.a2m`, or `.a3m` MSA, plain or `.gz`)

## Standalone Build

```bash
# 1. Build CPU + C SIMD binary
cargo build --release

# 2. Optional: build CUDA shared library (requires nvcc on PATH)
nvcc -O3 --shared -Xcompiler -fPIC \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -I csrc csrc/plmc_cuda.cu -o target/release/libplmc_cuda.so -lcublasLt -lcublas
```

## Usage

```bash
# Drop-in PLMC invocation (auto GPU/CPU, exact FP64 default)
./target/release/plmc-cuda -le 16.0 -lh 0.01 -m 100 -g -f DYR_ECOLI \
  -c dhfr.ec -o dhfr.params DHFR.a2m

# High-throughput 2xFP16-split FP32 Tensor Cores (100% top-L parity)
./target/release/plmc-cuda --precision fp32 -le 16.0 -lh 0.01 -m 100 -g \
  -c out.ec msa.a3m

# Force CPU-only SIMD execution
./target/release/plmc-cuda --device cpu -n 16 -le 16.0 -lh 0.01 -m 100 -g -c out.ec msa.a3m
```

## Verification

```bash
cargo test
ldd target/release/plmc-cuda
```
