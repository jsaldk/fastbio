# plmc-cuda

Pure Rust + C + CUDA rewrite of **PLMC** (Potts-model L-BFGS direct-coupling analysis / coevolution inference), drop-in compatible with upstream PLMC flags, `.ec` coupling tables, and binary `.params` files.

## Highlights

- **100.0% exact FP64 default**: Matches upstream FP64 PLMC on RNA (`RF00162`), `E. coli` `DHFR`, and enzyme MSAs (`1A0L`, `1A2O`) with `ec_r = 1.00000000`, `ec_max <= 1.00e-6`, `100.0%` top-L contact overlap, and byte-exact `.params` (`n_eff_diff = 0.0`, `fij_max = 0.0`, `eij_max <= 5.96e-8`).
- **Opt-in `--precision fp32` (2xFP16-split Tensor Core path)**: Retains `100.0%` top-L across all 4 MSAs while accelerating further.
- **Verified speedups** (`DHFR.a2m`, 100 L-BFGS iterations):
  - NVIDIA H200 FP64 DMMA (default): `0.553 s` (`321x` vs 1t ref / `67.1x` vs 16t ref).
  - NVIDIA H200 FP32 split: `0.362 s` (`491x` vs 1t ref / `102.5x` vs 16t ref).
  - NVIDIA RTX 5090: `0.48 s` (`fp32`) / `1.24 s` (`fp64`).
  - NVIDIA A40 (CUDA 12): `1.29 s` (`fp32`) / `4.04 s` (`fp64`).
  - Intel Xeon AVX-512 64t CPU: `3.60 s` (`fp32`, `49.4x` 1t) / `6.08 s` (`fp64`).
- **Zero external runtime links**: `ldd` links only `libc`, `libm`, and `libgcc_s`; `--device auto` dispatches CUDA 12/13 or CPU AVX-512/AVX2 automatically.

## Build

```bash
cargo build --release
```

## Usage

```bash
# Drop-in PLMC invocation (auto GPU/CPU, exact FP64 default)
plmc-cuda -o model.params -c couplings.ec -le 16.0 -lh 0.01 -m 100 -g -f DYR_ECOLI DHFR.a2m

# Opt-in FP32 split mode
plmc-cuda --precision fp32 -o model.params -c couplings.ec -le 16.0 -lh 0.01 -m 100 -g -f DYR_ECOLI DHFR.a2m
```
