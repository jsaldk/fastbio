# freesasa-fast

Clean-room, zero-dependency Rust + C11 SIMD (AVX-512F / AVX2+FMA / scalar) native drop-in replacement for **FreeSASA 2.2.1** for Solvent Accessible Surface Area (SASA) calculation.

## Upstream Attribution

`freesasa-fast` is an independent clean-room implementation compatible with **FreeSASA 2.2.1** (MIT License):

- Simon Mitternacht, *"FreeSASA: An open source C library for solvent accessible surface area calculations"*, **F1000Research** 2016, 5:189.

## Highlights

- **Exact drop-in algorithms & classifiers:**
  - **Lee & Richards** (`-L`, default `n_slices = 20`, `probe = 1.4 Å`) with 8/16-wide SIMD neighbor culling, turn-normalized zero-bias arc union, minimax SIMD `atan2`/`acos`, and exact 64-sector angular coverage early exit.
  - **Shrake & Rupley** (`-S`, default `n_points = 100`, `probe = 1.4 Å`) with exact Golden Section spiral points, 32-wide SIMD dot-product occlusion, and exact `f64` borderline verification (zero flipped points).
  - Standard **ProtOr** (default), **NACCESS**, and **OONS** atomic radii, polar/apolar & mainchain/sidechain classes, tripeptide RSA reference values, and 89-element VdW fallback radii.
- **Zero external dependencies:** Zero Cargo crate dependencies; stripped native binary (`~571 KB`) and C ABI shared library (`libfreesasa_fast.so`, `~462 KB`) link only against `libc`, `libm`, and `libgcc_s`.
- **Portable runtime CPUID dispatch:** Compiled for baseline x86-64 with per-function `avx2,fma` and `avx512f` targets (automatically falls back to scalar on any architecture).
- **Lock-free multi-threading:** Scales across atoms on single large structures (`-t N`) and across structures in batch mode (`-F <list>` or multiple PDB inputs).
- **Drop-in CLI + C ABI:** Supports `-L`, `-S`, `-p/--probe-radius`, `-n/--resolution`, `-t/--n-threads`, `-c/--classifier`, `--format=log|res|seq|pdb|rsa|json|tsv`, `-H/--hetatm`, `-Y/--hydrogen`, `-M/--join-models`, `-m/--separate-models`, `-C/--separate-chains`, `-g/--chain-groups`, `-o/--output`, `-F/--file-list`, `--info`, and `--version`.

## Build & Test

```bash
cargo build --release
cargo test --release
```

Produces `target/release/freesasa-fast` (CLI binary) and `target/release/libfreesasa_fast.so` (C ABI library). The shell wrapper `wrappers/freesasa` provides a direct drop-in `freesasa` entrypoint.

## Usage

```bash
# Default Lee & Richards (n=20, probe=1.4 A, ProtOr)
freesasa-fast protein.pdb

# Shrake & Rupley (n=100) with 8 threads, JSON output including per-atom areas
freesasa-fast -S -n 100 -t 8 --format=json --depth=atom protein.pdb

# NACCESS radii, RSA output, include HETATM records
freesasa-fast -L --classifier=naccess -H --format=rsa protein.pdb

# High-throughput multi-PDB batch mode (16 threads, TSV output)
freesasa-fast -L -F pdb_list.txt -t 16 -o sasa_summary.tsv

# Inspect detected SIMD ISA and defaults
freesasa-fast --info
```

### C ABI (`libfreesasa_fast.so`)

```c
const char *freesasa_fast_version(void);
const char *freesasa_fast_isa_name(void);

int freesasa_fast_calc_coord(
    size_t n_atoms, const double *xyz, const double *radii,
    int algorithm /* 0=LR, 1=SR */, double probe_radius,
    int resolution, int n_threads,
    double *out_atom_areas, double *out_total
);
```

## Numerical Parity vs FreeSASA 2.2.1

Verified across 10 public wwPDB crystal structures (`17,548` heavy atoms total, ProtOr, `probe = 1.4 Å`):

```text
Structure      Atoms   LR Ref (A^2)   LR Rel Err   LR Max Atom   SR Ref (A^2)   SR Rel Err   SR Max Atom
------------   -----   ------------   ----------   -----------   ------------   ----------   -----------
1tim           3,740     20,263.44     1.95e-08     3.93e-04       20,264.21     1.14e-11     4.97e-07
1brs           4,638     26,910.05     1.48e-08     3.07e-04       26,952.92     1.54e-11     4.97e-07
6mrr             551      4,750.15     3.10e-08     1.39e-04        4,708.03     6.45e-11     4.97e-07
1qys             677      5,145.67     2.24e-08     4.78e-05        5,165.38     8.75e-11     4.97e-07
5caj           4,116     25,824.50     1.01e-08     4.83e-04       25,801.13     1.72e-11     4.97e-07
1ROB             951      6,893.75     7.79e-09     8.08e-05        6,932.96     4.41e-11     4.97e-07
1UBQ             602      4,804.06     4.71e-08     1.92e-04        4,834.72     2.80e-11     4.97e-07
1fkj             832      5,961.41     2.67e-08     8.22e-05        5,986.98     5.69e-11     4.97e-07
2ins             770      5,670.41     5.03e-10     5.07e-05        5,669.34     2.55e-11     4.97e-07
1m20             671      5,672.38     1.95e-08     6.05e-05        5,687.71     3.73e-11     4.97e-07
------------   -----   ------------   ----------   -----------   ------------   ----------   -----------
Worst (10)    17,548                   4.71e-08     4.83e-04                     8.75e-11     4.97e-07
```

- All 10 structures also pass Polar/Apolar and per-residue SASA parity (`max_abs_err < 1e-3 Å²` for LR; `< 5e-7 Å²` JSON rounding floor / exact `f64` bit parity for SR).
- Additional parity verified for `--classifier=naccess`, `--classifier=oons`, `--hetatm`, and `--hydrogen`.

## Benchmarks (CPU, AMD EPYC 7452, AVX2+FMA, 0 VRAM)

Reference oracle: FreeSASA `2.2.1` (Python/C bindings). Because FreeSASA 2.2.1's `n-threads > 1` option segfaults on multi-threaded `calc()` in the reference build, multi-worker batch baselines use matched Python `ProcessPoolExecutor` workers running single-threaded FreeSASA.

```text
Workload                                 Threads   FreeSASA 2.2.1   freesasa-fast   Speedup   Peak RSS (Before -> After)
--------------------------------------   -------   --------------   -------------   -------   --------------------------
Single PDB 1brs (4,638 atoms), LR n=20   1t        170.5 ms (calc)   27.2 ms         6.3x     27.6 MB ->  2.0 MB
Single PDB 1brs (4,638 atoms), LR n=20   8t        170.5 ms (1t)*     4.15 ms       41.1x     -
Single PDB 1brs (4,638 atoms), LR n=20   16t       170.5 ms (1t)*     2.68 ms       63.6x     -
Single PDB 1brs (4,638 atoms), SR n=100  1t         31.9 ms (calc)    6.26 ms        5.1x     -
Single PDB 1brs (4,638 atoms), SR n=100  8t         31.9 ms (1t)*     1.32 ms       24.3x     -
Single PDB 1brs (4,638 atoms), SR n=100  16t        31.9 ms (1t)*     1.17 ms       27.4x     -
100-PDB batch (175,480 atoms), LR n=20   1t vs 1t    6.594 s          1.096 s        6.0x     28.7 MB ->  3.1 MB
100-PDB batch (175,480 atoms), LR n=20   8t vs 8w    1.027 s          0.164 s        6.3x     (40.3x vs 1t; 8.2 MB RSS)
100-PDB batch (175,480 atoms), LR n=20   16t vs 16w  0.658 s          0.103 s        6.4x     (64.2x vs 1t)
100-PDB batch (175,480 atoms), SR n=100  1t vs 1t    1.572 s          0.296 s        5.3x     -
100-PDB batch (175,480 atoms), SR n=100  8t vs 8w    0.288 s          0.045 s        6.4x     (34.7x vs 1t)
100-PDB batch (175,480 atoms), SR n=100  16t vs 16w  0.204 s          0.036 s        5.7x     (44.1x vs 1t)
```

`*` Single-PDB multi-thread speedup is reported relative to single-threaded FreeSASA 2.2.1 because upstream `n-threads > 1` segfaulted on this workload. End-to-end single-PDB parse+calc (`1brs`, `1t`) is `180.6 ms -> 28.2 ms` (`6.4x` LR) and `41.5 ms -> 7.28 ms` (`5.7x` SR); CLI wall time including process startup is `30.8 ms` (`1t`) / `6.69 ms` (`16t`) for LR and `10.7 ms` (`1t`) / `5.25 ms` (`8t`) for SR.

## License

MIT License. See [LICENSE](LICENSE).
