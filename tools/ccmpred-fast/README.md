# ccmpred-fast

> **Original Tool:** [CCMpred](https://github.com/soedinglab/CCMpred) (AGPL-3.0)
> **Original Authors:** Stefan Seemayer, Markus Gruber, and Johannes Söding (Max Planck Institute for Biophysical Chemistry / Gene Center Munich), building on the pseudolikelihood maximization Potts model of Magnus Ekeberg, Cecilia Lövkvist, Yueheng Lan, Martin Weigt, and Erik Aurell.
> **Papers:**
> - S. Seemayer, M. Gruber, J. Söding. *CCMpred — fast and precise prediction of protein residue-residue contacts from correlated mutations.* **Bioinformatics** 30(21), 3128–3130 (2014). https://doi.org/10.1093/bioinformatics/btu500
> - M. Ekeberg, C. Lövkvist, Y. Lan, M. Weigt, E. Aurell. *Improved contact prediction in proteins: using pseudolikelihoods to infer Potts models.* **Physical Review E** 87(1), 012707 (2013). https://doi.org/10.1103/PhysRevE.87.012707
>
> *This clean-room MIT-licensed native implementation is provided purely for convenience, portability, and runtime speed — all scientific credit belongs to the original authors. Please cite CCMpred when using results produced by this tool.*

---

## Summary

`ccmpred-fast` is a zero-dependency (`std`-only Rust + C11 AVX-512/AVX2/scalar SIMD + optional runtime-`dlopen` dual CUDA 13 / CUDA 12) drop-in acceleration of **CCMpred** for protein residue-residue contact prediction via L2-regularized symmetric pseudolikelihood maximization (Potts model).

- **Pure-CPU default (`0 MiB` VRAM, zero CUDA libraries loaded):** runs out of the box on any x86-64 Linux host with runtime CPUID dispatch (`AVX-512 -> AVX2 -> scalar`), zero `libstdc++` / `libcudart` / `libncurses.so.5` linkage, and bit-exact determinism across thread counts (`-t 1` == `-t 16` == `taskset -c 0 -t 8`) and SIMD tiers.
- **Opt-in dual CUDA 13 / CUDA 12 GPU backend (`-d 0`, `--device gpu`, `--device auto`, `--gpu 1`):** keeps the entire sequence reweighting, CSR backward accumulation, and conjugate-gradient optimization loop resident on GPU with zero per-iteration host transfers, producing 100% byte-exact output across CUDA 13, CUDA 12, and Ampere/Ada GPUs (`r = 1.0000000000` vs CPU).
- **Drop-in CLI & multi-format alignment support:** accepts every upstream CCMpred flag (`-d`, `-t`, `-n`, `-e`, `-k`, `-i`, `-r`, `-w`, `-l`, `-A`, `-R`, `-h`) and auto-detects `.aln` (PSICOV flat format), `.a3m`/`.a2m`, `.fa`/`.fas`/`.fasta`, and `.gz` compressed alignments.

---

## Benchmarks (Before -> After)

Measured head-to-head against stock CCMpred on real protein MSAs spanning `L = 75..320` residues and `N = 400..3,629` sequences (CPU on AMD EPYC 7452 AVX2; GPU on NVIDIA RTX A5000 and NVIDIA L40):

| Alignment (L x N) | Mode | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Parity vs Stock |
|---|---|---:|---|---|---|
| `1atzA` (75 x 3,068) | CPU (1 thread) | **2.8x** | `13.56s -> 4.89s` | `60 MiB -> 53 MiB` RAM (`0 MiB` VRAM) | `r = 0.99968`, `rho = 0.99953`, top-`L/5` `100.0%` |
| `1atzA` (75 x 3,068) | CPU (16 threads) | **19.2x** | `9.22s -> 0.48s` | `94 MiB -> 46 MiB` RAM (`0 MiB` VRAM) | `r = 0.99968`, `rho = 0.99953`, top-`L/5` `100.0%` |
| `1atzA` (75 x 3,068) | GPU (RTX A5000 vs Stock CPU 16t / GPU) | **18.4x / 2.8x** | `9.22s / 1.38s -> 0.50s` | `201 -> 188 MiB` RAM, `68 MiB` VRAM | `r = 0.99968` vs Stock, `r = 1.0000000000` vs CPU |
| `dhfr_small` (100 x 400) | CPU (16 threads) | **9.0x** | `2.07s -> 0.23s` | `108 MiB -> 82 MiB` RAM (`0 MiB` VRAM) | `r = 0.99979`, `rho = 0.99970`, top-`L/5` `100.0%` |
| `dhfr_small` (100 x 400) | GPU (RTX A5000 vs Stock CPU 16t / GPU) | **4.9x / 1.2x** | `2.07s / 0.49s -> 0.42s` | `212 -> 189 MiB` RAM, `84 MiB` VRAM | `r = 0.99979` vs Stock, `r = 1.0000000000` vs CPU |
| `dhfr` (171 x 3,629) | CPU (16 threads) | **13.9x** | `26.64s -> 1.92s` | `401 MiB -> 262 MiB` RAM (`0 MiB` VRAM) | `r = 0.99995`, `rho = 0.99987`, top-`L/5` `100.0%` |
| `dhfr` (171 x 3,629) | GPU (RTX A5000 vs Stock CPU 16t / GPU) | **21.0x / 1.6x** | `26.64s / 2.04s -> 1.27s` | `262 -> 211 MiB` RAM, `296 MiB` VRAM | `r = 0.99995` vs Stock, `r = 1.0000000000` vs CPU |
| `dhfr` (171 x 3,629) | GPU (L40 vs Stock GPU) | **3.4x** | `6.28s -> 1.87s` | `239 -> 191 MiB` RAM, `296 MiB` VRAM | `100%` byte-exact `L40 == A5000 == A40` (`CU13 == CU12`) |
| `2onk_chainA` (240 x 2,000) | CPU (16 threads) | **15.0x** | `36.65s -> 2.45s` | `663 MiB -> 511 MiB` RAM (`0 MiB` VRAM) | `r = 0.99613`, `rho = 0.99282`, top-`L/5` `95.8%` |
| `2onk_chainA` (240 x 2,000) | GPU (RTX A5000 vs Stock CPU 16t / GPU) | **30.3x / 2.2x** | `36.65s / 2.63s -> 1.21s` | `317 -> 234 MiB` RAM, `511 MiB` VRAM | `r = 0.99613` vs Stock, `r = 1.0000000000` vs CPU |
| `1b70_dom` (320 x 1,108) | CPU (16 threads) | **17.4x** | `40.35s -> 2.32s` | `1,104 MiB -> 908 MiB` RAM (`0 MiB` VRAM) | `r = 0.99657`, `rho = 0.99494`, top-`L/5` `95.3%` |
| `1b70_dom` (320 x 1,108) | GPU (RTX A5000 vs Stock CPU 16t / GPU) | **25.1x / 1.6x** | `40.35s / 2.53s -> 1.61s` | `432 -> 272 MiB` RAM, `860 MiB` VRAM | `r = 0.99657` vs Stock, `r = 1.0000000000` vs CPU |

### v0.1.0 -> v0.2.0 CPU Upgrade

Measured on AMD EPYC 7452 (AVX2) with synthetic protein MSAs (`-n 50/30/20`, pure CPU, `0 MiB` VRAM, zero CUDA loads):

| Alignment (L x N) | Threads | Speedup | Time (`v0.1.0 -> v0.2.0`) | Peak RSS (`v0.1.0 -> v0.2.0`) | Parity vs `v0.1.0` |
|---|---|---:|---|---|---|
| `100 x 400` (`n=50`) | 1t | **1.13x** | `1.404s -> 1.247s` | `90.0 -> 90.0 MiB` | `100%` byte-exact |
| `100 x 400` (`n=50`) | 16t | **1.23x** | `0.301s -> 0.244s` | `86.0 -> 81.0 MiB` | `100%` byte-exact (`1t == 16t`) |
| `150 x 1,500` (`n=30`) | 1t | **1.36x** | `7.292s -> 5.361s` | `202.0 -> 203.0 MiB` | `100%` byte-exact |
| `150 x 1,500` (`n=30`) | 8t | **1.20x** | `1.183s -> 0.982s` | `199.0 -> 199.0 MiB` | `100%` byte-exact (`1t == 16t`) |
| `200 x 2,000` (`n=20`) | 1t | **1.21x** | `9.571s -> 7.912s` | `359.0 -> 359.0 MiB` | `100%` byte-exact |
| `200 x 2,000` (`n=20`) | 8t | **1.23x** | `1.676s -> 1.362s` | `356.0 -> 357.0 MiB` | `100%` byte-exact |
| `200 x 2,000` (`n=20`) | 16t | **1.23x** | `1.148s -> 0.937s` | `356.0 -> 354.0 MiB` | `100%` byte-exact (`1t == 16t`) |

Key `v0.2.0` optimizations (strict IEEE-754 `-ffp-contract=off -fno-fast-math`, unaligned SIMD loads/stores only):
- Bit-identical vectorized `fast_exp_neg_pd8` (AVX-512) and `fast_exp_neg_pd4` (AVX2) in softmax (2.34x faster softmax microbenchmark).
- Forward `jtile=32` with 2-sequence register unrolling and branch-free `j != site` splitting.
- 4-way register-blocked sequence reweighting (loads each target row once per 4 query rows).
- Cached `g_norm_sq` across Fletcher-Reeves CG iterations (removes one full parallel dot product per iteration).
- Zero `cargo clippy --all-targets` warnings.

Notes:
- On modern Linux hosts without legacy `libncurses.so.5`, stock prebuilt CCMpred fails to launch (`rc = 127`), whereas `ccmpred-fast` links only `libc`, `libm`, and `libgcc_s` and runs cleanly on both CPU and GPU.
- Multi-flag parity on `1atzA`: default (`r = 0.99968`), `-A` no-APC (`r = 0.99988`), `-R` renorm (`r = 0.99968`), `-l 0.1` (`r = 0.99995`), `-w 0.62` (`r = 0.99993`), `-n 100` (`r = 0.99968`).

---

## Drop-In Usage

```bash
# Pure CPU (default: 0 MiB VRAM, zero CUDA libs loaded)
ccmpred-fast -t 16 input.aln output.mat

# Drop-in wrapper with upstream command name
./wrappers/ccmpred -t 16 input.aln output.mat

# Explicit opt-in GPU (CUDA 13 or CUDA 12 loaded via dlopen)
ccmpred-fast -d 0 input.aln output.mat
ccmpred-fast --device gpu input.aln output.mat

# Automatic GPU with seamless CPU fallback
ccmpred-fast --device auto -t 16 input.a3m.gz output.mat

# Save raw Potts parameters (-r), initialize from raw parameters (-i), disable APC (-A), renorm to [0,1] (-R)
ccmpred-fast -t 16 -w 0.8 -l 0.2 -n 50 -e 0.01 -k 5 -r raw.mat input.aln output.mat
ccmpred-fast -t 16 -i raw.mat -A -R input.aln output_renorm.mat

# Override CPU SIMD tier explicitly (byte-exact across all tiers)
ccmpred-fast --simd avx2 -t 8 input.aln output.mat
ccmpred-fast --simd scalar -t 8 input.aln output.mat
```

---

## Build

### CPU Binary (Zero Crates, Pure Rust + C11)

```bash
cargo build --release
cargo test --release
```

Produces `target/release/ccmpred-fast` linking only `libc`, `libm`, and `libgcc_s`.

### Optional Dual CUDA 13 / CUDA 12 Shims

```bash
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

Produces `lib/libccmpred_fast_cuda.so` (CUDA 13: `sm_75,80,86,89,90,120` + PTX `sm_120`) and `lib/libccmpred_fast_cuda_cu12.so` (CUDA 12: `sm_75,80,86,89,90` + PTX `sm_90`), linking only `libc` and `libm`. Place them in `../lib/` or `./lib/` beside `ccmpred-fast` (or set `CCMPRED_FAST_CUDA_LIB`).

---

## License

MIT License. See [LICENSE](LICENSE) for full license text and scientific attribution.
