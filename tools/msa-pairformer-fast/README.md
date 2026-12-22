# msa-pairformer-fast

> **Original Authors & License**
>
> Based on **MSA-Pairformer** by Yo Akiyama et al. (<https://github.com/yoakiyama/MSA_Pairformer>), licensed under the **Modified MIT License**.
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Standalone pure-Rust + C SIMD + dual CUDA 13/12 `dlopen` native rewrite of `MSA_Pairformer` (`depth=22`, `dim_msa=464`, `dim_pair=256`, `heads=8`, `dim_opm=16`, `dim_qk=128`, `contact_layer=15`, `confind_layer=18`).

## Highlights

- Zero Python and zero external runtime links on the main binary (`ldd` -> `libm`, `libgcc_s`, `libc` only).
- Dual CUDA helper libraries loaded at runtime via `libloading`:
  - `libmpf_cuda_cu13.so` (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`)
  - `libmpf_cuda_cu12.so` (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`)
- Single fixed-budget VRAM slab with in-place query `<mask>` patching on device (zero H2D MSA copies per position) and coalesced 32x32 shared-memory tiled triangle-multiplication transposes.
- Exact IEEE `fp32` mode (`CUBLAS_COMPUTE_32F_PEDANTIC` + `CUBLAS_PEDANTIC_MATH`) and fast `bf16` Tensor Core mode.
- Portable CPU fallback with runtime `dlopen` OpenBLAS + CPUID AVX2+FMA dispatch + scalar fallback + Rayon parallelism.
- `MPFW0001` memory-mapped weight pack: `msa_pairformer.mpf` (`212.54 MiB`, `1020` tensors: `1012` bf16 + `8` f32), resolved via `--weights`, `MSA_PAIRFORMER_MPF`, executable directory (or parent directory), or `./msa_pairformer.mpf`.

## GPU Benchmarks on NVIDIA L4

```text
Task                                  Upstream PyTorch         msa-pairformer-fast       Speedup        Peak VRAM
----------------------------------------------------------------------------------------------------------------------------------
CCDB S=64 fp32 unmasked forward       1.397 s (load 2.71 s)    0.356 s (load 0.59-1.09s) 3.92x          750 MiB
CCDB S=64 bf16 unmasked forward       0.335 s (load 1.54 s)    0.286 s (load 0.94 s)     1.17x          482 MiB
CCDB S=64 bf16 unmasked DMS (100 pos) --                       0.273 s (1 fwd pass)      --             482 MiB (Sp=0.862 vs masked)
CCDB S=64 bf16 masked 8 positions     1.027 s                  0.788 s                   1.30x          482 MiB
CCDB S=256 bf16 full DMS (100 pos)    38.37 s / 41.96 s total  21.47 s / 22.38 s total   1.79x/1.87x    11706 -> 1840 MiB (6.36x)
CASP3 [256,258] bf16 full DMS (257)   OOM (20.63/22.11 GiB)    203.88 s (B=1) / 207.07 s (B=32, 16G budget)  unblocked  738 MiB (B=1) / 10628 MiB (B=32)
CASP3 [256,258] bf16 unmasked DMS     --                       0.921 s (1 fwd pass)      221x vs masked 738 MiB (Sp=0.948 vs masked)
```

> Note: On NVIDIA L4 at `L=258, S=256`, masked scoring is already compute/L2-bandwidth saturated at `B=1` (`203.88 s`, `738 MiB`); raising `--vram-budget-mib 16000` cleanly auto-batches to `B=32` (`10628 MiB`, `207.07 s`, `r=0.999982` vs `B=1`), while `--mode unmasked` scores the full protein in a single forward pass (`0.921 s`, `738 MiB`).

## CPU Benchmarks on x86_64 CPU, 8 Threads, IEEE fp32

```text
Task                                  Upstream PyTorch CPU     msa-pairformer-fast CPU   Speedup    Peak RSS
------------------------------------------------------------------------------------------------------------------------
CCDB S=64 fp32 unmasked forward       8.51 s                   9.06 s                    0.94x      1.55 GiB -> 0.81 GiB (1.9x)
CCDB S=64 fp32 masked 4 positions     34.05 s                  35.19 s                   0.97x      1.55 GiB -> 0.81 GiB (1.9x)
```

## Parity

- GPU `fp32` (CU12 & CU13 bit-identical) vs PyTorch `fp32` on `CCDB S=64`:
  - `logits_unmasked`: `r=1.000000000000`, `max_abs=7.629e-06`, `mean_abs=8.685e-07`
  - `query_embeddings` (`[101, 464]`, after `final_msa_transition`, before `LMHead.init_ln`): `r=0.9999999999999`, `max_abs=4.578e-05`, `mean_abs=4.399e-06` (`CU13 == CU12` `max_abs=0.0`)
  - `cb_contacts`: `r=1.000000000000`, `max_abs=1.729e-06`, `mean_abs=2.727e-08`
  - `confind_contacts`: `r=1.000000000000`, `max_abs=1.252e-06`, `mean_abs=3.063e-08`
  - `masked_8pos_logits`: `r=1.000000000000`, `max_abs=3.815e-06`, `mean_abs=6.961e-07`
- GPU `bf16` vs PyTorch `bf16`:
  - `logits_unmasked`: `r=0.999986`
  - `cb_contacts`: `r=0.999959`
  - `confind_contacts`: `r=0.999933`
  - `masked_8pos_logits`: `r=0.999995`
  - Full `CCDB S=256` DMS (`n=1663`): `r=0.999940`, `n_nan=0`
- CPU `fp32` vs PyTorch `fp32` on `CCDB S=64`:
  - `logits_unmasked`: `r=1.000000000000`, `max_abs=1.192e-05`
  - `query_embeddings` (`[101, 464]`): `r=0.9999999999998`, `max_abs=1.526e-04`, `mean_abs=6.757e-06`
  - `cb_contacts`: `r=1.000000000000`, `max_abs=1.371e-06`
  - `confind_contacts`: `r=1.000000000000`, `max_abs=2.265e-06`
  - `masked_4pos_logits`: `r=1.000000000000`, `max_abs=6.676e-06`

## Usage

```bash
# Forward pass (optional contacts, query embeddings [L, 464], and masked query positions)
msa-pairformer-fast forward --tokens ccdb_s64_tokens.npy --out-dir out/ --device auto --precision fp32 --contacts --embeddings

# DMS scoring from tokenized MSA + mutation JSON or CSV (masked default, or fast single-pass unmasked WT-marginal)
msa-pairformer-fast score --tokens casp3_s256_tokens.npy --muts casp3_mut_positions.json -o casp3_scores.csv --precision bf16 --mode masked
msa-pairformer-fast score --tokens casp3_s256_tokens.npy --muts casp3_mut_positions.json -o casp3_unmasked.csv --precision bf16 --mode unmasked

# Drop-in DMS mode from A2M/A3M/FASTA MSA + DMS CSV (--mode masked|unmasked)
msa-pairformer-fast --msa input.a2m --csv dms.csv -o scores.csv --precision bf16 --mode unmasked --variant-column variant_id --mutant-column mutant
```

## Release Notes

- **v0.2.0**:
  - Added `--mode masked|unmasked` (default `masked`) on both `score` and top-level `--msa`/`--csv` DMS mode (`unmasked` runs a single forward pass for WT-marginal log-odds scoring in ~0.27 s on `CCDB S=64` and ~0.92 s on `CASP3 [256, 258]`).
  - Added `--embeddings` on `forward` to export `query_embeddings.npy` (`[L, 464]` float32, post-`final_msa_transition`, pre-`LMHead.init_ln`) on both CUDA (`mpf_cuda_forward_batch_ex`) and CPU backends.
  - Added GPU free-VRAM clamping and safe cuBLAS overhead scaling for higher `--vram-budget-mib` auto-batch ceilings (up to `B=32`) while keeping `B=1` / unmasked runs `< 1 GiB` VRAM.

## Build

```bash
# CPU-only Rust + C binary (offline with cached crates)
CARGO_TARGET_DIR=/var/tmp/msa-pairformer-fast/target MPF_SKIP_CUDA_BUILD=1 cargo build --release --offline

# CUDA helper libraries (requires nvcc for CUDA 13 and/or CUDA 12)
# Built and deployed alongside the binary
```
