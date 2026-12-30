# foldmason-fast

`foldmason-fast` is a clean-room Rust + C SIMD (AVX-512 / AVX2) + dual CUDA 13 / CUDA 12 (`dlopen`) multiple protein structure aligner with FoldMason-compatible CLI syntax for `easy-msa`, `structuremsa`, and `createdb`.

- **Zero external Rust dependencies** (`std` only; 711 KB stripped binary linking only `libc`, `libm`, and `libgcc_s`; zero link-time CUDA dependency).
- **Dual CUDA 13 / CUDA 12 `dlopen` GPU backend:** driver-API shims (`libfoldmason_fast_cuda.so` for `sm_75..sm_120 + compute_120` PTX, `libfoldmason_fast_cuda_cu12.so` for `sm_75..sm_90 + compute_90` PTX) accelerate all-vs-all dual-alphabet 3Di+AA Gotoh Smith-Waterman (`fmf_sw_allpairs`, 4-rows/lane warp-cooperative exact `int32` kernel reaching `337 GCUPS` on L40) and C-alpha MSA LDDT refinement (`fmf_msa_lddt`, exact IEEE-754 non-FMA kernel), with automatic CPU SIMD fallback when no GPU is present (`CUDA_VISIBLE_DEVICES=""` or CPU-only hosts).
- **Exact 3Di structural alphabet encoding** from PDB/mmCIF (including `.gz`) with parallel ingestion.
- **SIMD-accelerated pairwise and profile-profile scoring:** runtime CPUID dispatch selects AVX-512 (16-lane `i32` batched Smith-Waterman Gotoh + FMA profile rows), AVX2 (8-lane `i32` batched Smith-Waterman Gotoh + FMA profile rows), or scalar fallback.
- **Exact weighted sum-of-pairs (SP) progressive MSA:** cached-row-min UPGMA guide tree (or user-provided `--guide-tree`), parallel independent-subtree progressive alignment, Henikoff global sequence weighting (`--wg`), position-specific gap-open scaling, and optional C-alpha LDDT iterative refinement (`--refine-iters`).
- **Byte-exact determinism:** `CPU 1t == CPU 16t == CUDA 13 == CUDA 12 == CPU fallback` produce bit-identical `_aa.fa`, `_3di.fa`, and `.nw` outputs across GPUs (`L4`, `A5000`, `L40`) and CPUs.
- **Fail-closed CLI:** unsupported FoldMason commands, invalid device flags, unsupported report modes, and `--device gpu` / `--gpu 1` without a visible CUDA device exit cleanly with status `1`.

## Stock parity experiment

See [CPU stock parity results and regression commands](STOCK_PARITY.md). Both Cargo features are off by default. The experiment reproduces the tested guide trees. Final alignments still differ.

## Build

```bash
# CPU binary + unit tests
cargo test --release --offline
cargo build --release --offline

# Dual CUDA 13 / CUDA 12 dlopen shims (requires nvcc 13.x and/or 12.x)
./tools/build_cuda.sh target/release/lib
```

Outputs: `target/release/foldmason-fast`, `libfoldmason_fast_cuda.so` (CU13), and `libfoldmason_fast_cuda_cu12.so` (CU12).
Runtime shim lookup order: `FOLDMASON_FAST_CUDA_LIB` env override, then `<exe>/../lib/`, `<exe>/`, and `<exe>/lib/` (probing CU13 before CU12).

## Usage

```bash
# Align PDB / mmCIF[.gz] structures directly
foldmason-fast easy-msa struct1.pdb struct2.pdb.gz out_prefix tmp_dir --threads 16

# Align a pre-built Foldseek/FoldMason structure database (auto GPU above 400M DP cells)
foldmason-fast structuremsa queryDB out_prefix --device auto --threads 16

# Force GPU execution (fails closed if no CUDA device/shim is available)
foldmason-fast structuremsa queryDB out_prefix --device gpu --threads 16

# Force pure CPU SIMD execution
foldmason-fast structuremsa queryDB out_prefix --device cpu --threads 16

# Build a Foldseek/FoldMason-compatible structure database
foldmason-fast createdb struct1.pdb struct2.cif.gz outDB --threads 16
```

Each MSA command writes `<out_prefix>_aa.fa`, `<out_prefix>_3di.fa`, and `<out_prefix>.nw`.

Common options: `--gap-open` (`aa:25,nucl:25`), `--gap-extend` (`aa:2,nucl:2`), `--sw-gap-open` (`9`), `--sw-gap-extend` (`8`), `--wg` (`1`), `--comp-bias-corr` (`1`), `--bitfactor-aa` (`1.1`), `--bitfactor-3di` (`2.1`), `--score-bias` (`4.6`), `--score-bias-pssm` (`-0.6`), `--mask-bfactor-threshold` (`0.0`), `--guide-tree`, `--refine-iters` (`0`), `--refine-seed` (`0`), `--report-mode` (`0`), `--device` (`auto|cpu|gpu`), `--gpu` (`0|1`), `--threads`, `-v`.

## Benchmarks and Quality

Measured on a 32-core x86_64 CPU (AVX2) against FoldMason (`4bd8b8d8c20d439b52ff8a3fccc50a3aba2be286`), median of 3 runs. All quality scores are computed by `foldmason msa2lddt` on the same structure database.

### End-to-end `easy-msa`

```text
cohort       threads   orig_s   fast_s   speedup
globins_26         1    0.374    0.088      4.2x
globins_26        16    0.429    0.026     16.3x
```

### `structuremsa` across public SCOP/CATH50 cohorts

```text
cohort       threads   orig_s   fast_s   speedup   orig_len   fast_len   orig_lddt   fast_lddt   delta_lddt   det   roundtrip
globins_26         1    0.346    0.031     11.1x        218        194    0.547771    0.617989      +0.0702   n/a   26/26
globins_26        16    0.356    0.060      6.0x        218        194    0.547771    0.617989      +0.0702   OK    26/26
tim_20             1    0.537    0.080      6.7x        550        447    0.272555    0.337993      +0.0654   n/a   20/20
tim_20            16    0.511    0.067      7.6x        550        447    0.272555    0.337993      +0.0654   OK    20/20
tim_50             1    1.235    0.180      6.9x        464        645    0.303904    0.252603      -0.0513   n/a   50/50
tim_50            16    0.756    0.140      5.4x        464        645    0.303904    0.252603      -0.0513   OK    50/50
tim_100            1    3.140    0.633      5.0x        668        856    0.222154    0.205647      -0.0165   n/a   100/100
tim_100           16    1.804    0.272      6.6x        668        856    0.222154    0.205647      -0.0165   OK    100/100
tim_200            1    8.327    1.951      4.3x        862        916    0.192136    0.202195      +0.0101   n/a   200/200
tim_200           16    4.451    0.626      7.1x        862        916    0.192136    0.202195      +0.0101   OK    200/200
```

Notes:
- On `cath_50`–`cath_800` (homologous ~259 aa CATH50 domain cohorts), `foldmason-fast` v0.3.0 achieves higher `foldmason msa2lddt` than stock FoldMason (`+0.0035` to `+0.0273`), uses `~2–17 MiB` host RAM on CPU (`~175–195 MiB` host RAM + `186–428 MiB` VRAM on GPU) versus `~1.15–1.20 GiB` for stock FoldMason, and accelerates all-vs-all SW up to `262x` (`337 GCUPS` on L40) and `--refine-iters 5` up to `14.0x` on L40 / `13.6x` on L4 with 100% byte-exact parity across `CPU 1t == CPU 16t == CUDA 13 == CUDA 12 == CPU fallback`.

### v0.3.0 CPU Optimization Summary (x86_64 AVX-512, median of 3 runs)

v0.3.0 replaces scalar substitution lookups in the AVX-512 Smith-Waterman Gotoh loop with `_mm512_permutex2var_epi32` register-table gathers (and pre-widens/hoists row bias on AVX2), skips zero-frequency PSSM columns, splits terminal gap branches out of the profile-profile inner loop, converts traceback emission to row-major sequential writes, and hoists C-alpha 15 Å neighbor filtering and `sqrt` outside the pairwise partner loop in CPU LDDT refinement. All outputs remain 100% byte-exact with v0.2.0 (`1t == 16t`).

```text
benchmark              threads   stock_s   v0.2.0_s   v0.3.0_s   vs_v0.2.0   vs_stock   stock_rss   v0.3.0_rss   parity
easy5 (5 PDBs)              16     0.240      0.030      0.010        3.0x      24.0x   357.5 MiB      3.0 MiB   BYTE-EXACT
easy5 (5 PDBs)               1       n/a        n/a      0.020         n/a        n/a         n/a      3.0 MiB   BYTE-EXACT
homolog_200                  1       n/a      1.200      1.040       1.15x        n/a         n/a      4.0 MiB   BYTE-EXACT
homolog_200                 16     3.320      0.350      0.220       1.59x      15.1x  1123.7 MiB      5.0 MiB   BYTE-EXACT
homolog_400                 16     5.240      0.760      0.550       1.38x       9.5x  1135.2 MiB      7.4 MiB   BYTE-EXACT
homolog_200_ref3            16       n/a      0.710      0.280       2.54x        n/a         n/a      4.0 MiB   BYTE-EXACT
```

### Cross-GPU & CPU Benchmark Summary (v0.2.0, CATH50 homologous cluster cohorts)

```text
cohort         device/mode   stock_s   fast_s   speedup   ram_mib   vram_mib   orig_lddt   fast_lddt   parity
easy_globin26  CPU 16t         0.580    0.010     58.0x       2.0        0     0.547772    0.617990    BYTE-EXACT
cath_200       CPU 16t         0.960    0.230      4.2x       4.0        0     0.951997    0.955584    BYTE-EXACT
cath_200       L4  CU13        4.160    0.550      7.6x     164.0      186     0.951997    0.955584    BYTE-EXACT
cath_200       L40 CU13        3.460    0.680      5.1x     164.0      426     0.951997    0.955584    BYTE-EXACT
cath_500       CPU 16t         2.840    0.960      3.0x       8.0        0     0.950327    0.957350    BYTE-EXACT
cath_500       L4  CU13       12.330    1.200     10.3x     173.0      186     0.950327    0.957350    BYTE-EXACT
cath_500       A5000 CU13     13.560    1.580      8.6x     174.0      n/r     0.950328    0.957350    BYTE-EXACT
cath_500       L40 CU13       10.430    1.090      9.6x     171.0      426     0.950327    0.957350    BYTE-EXACT
cath_800       L4  CU13       24.010    1.750     13.7x     182.0      204     0.920486    0.947789    BYTE-EXACT
cath_800       A5000 CU12     25.040    2.230     11.2x     184.0      n/r     0.920486    0.947789    BYTE-EXACT
cath_800       L40 CU13       17.850    1.510     11.8x     182.0      426     0.920486    0.947789    BYTE-EXACT
cath_200_ref5  L4  CU13       16.200*   1.190     13.6x*    165.0      188     n/a         0.955584    BYTE-EXACT
cath_200_ref5  L40 CU13       12.300*   0.860     14.3x*    165.0      426     n/a         0.955584    BYTE-EXACT
```
`*` `cath_200_ref5` (`--refine-iters 5`) compares `foldmason-fast` GPU against `foldmason-fast` CPU `1t` on the same node. GPU rows compare same-node Slurm runs (`orig` vs `fast` on identical hardware).

## License

GPL-3.0-only (see `LICENSE`).
