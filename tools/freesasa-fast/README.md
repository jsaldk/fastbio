# freesasa-fast

Clean-room, zero-dependency Rust + C11 SIMD (AVX-512F / AVX2+FMA / scalar) native drop-in replacement for **FreeSASA 2.2.1** for Solvent Accessible Surface Area (SASA) calculation.

## Upstream Attribution

`freesasa-fast` is an independent clean-room implementation compatible with **FreeSASA 2.2.1** (MIT License):

- Simon Mitternacht, *"FreeSASA: An open source C library for solvent accessible surface area calculations"*, **F1000Research** 2016, 5:189.

## Highlights

- **Exact drop-in algorithms & classifiers:**
  - **Lee & Richards** (`-L`, default `n_slices = 20`, `probe = 1.4 Å`) with 3-tier distance-ordered 8/16-wide SIMD neighbor culling, algebraic half-plane slice filtering, turn-normalized minimax SIMD `atan2`/`acos`, and an exact subtractive exposed-interval list for zero-sort burial early exit.
  - **Shrake & Rupley** (`-S`, default `n_points = 100`, `probe = 1.4 Å`) with exact Golden Section spiral points, 32-wide SIMD dot-product occlusion, and exact `f64` borderline verification (zero flipped points).
  - Standard **ProtOr** (default), **NACCESS**, and **OONS** atomic radii, polar/apolar & mainchain/sidechain classes, tripeptide RSA reference values, and 89-element VdW fallback radii.
- **Zero external dependencies:** Zero Cargo crate dependencies; stripped native binary (`~589 KB`) and C ABI shared library (`libfreesasa_fast.so`, `~469 KB`) link only against `libc`, `libm`, and `libgcc_s`.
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

## Benchmarks (v0.2.0, CPU, AMD EPYC 7452, AVX2+FMA, 0 VRAM)

Reference oracle: FreeSASA `2.2.1` (Python/C bindings, single-threaded baseline from the v0.1.0 benchmark suite). Because FreeSASA 2.2.1's `n-threads > 1` option segfaults on multi-threaded `calc()` in the reference build, multi-worker batch baselines use matched Python `ProcessPoolExecutor` workers running single-threaded FreeSASA.

```text
Workload (1brs, 4,638 atoms)            Threads   v0.1.0 (CLI)   v0.2.0 (CLI)   v0.2.0 (calc_pdb)   Speedup vs v0.1.0   Peak RSS
-------------------------------------   -------   ------------   ------------   -----------------   -----------------   --------
Single PDB 1brs, LR n=20                1t          31.61 ms       24.54 ms       20.74 ms            1.29x (1.34x lib)    2.0 MB
Single PDB 1brs, LR n=20                8t           9.08 ms        8.67 ms        4.27 ms            1.05x                2.0 MB
Single PDB 1brs, LR n=20                16t          8.16 ms        7.40 ms        3.27 ms            1.10x                2.0 MB
Single PDB 1brs, SR n=100               1t          10.96 ms       10.61 ms        7.13 ms            1.03x                2.0 MB
Single PDB 1brs, SR n=100               8t           6.59 ms        6.34 ms        2.36 ms            1.04x                2.0 MB
Single PDB 1brs, SR n=100               16t          6.82 ms        6.56 ms        2.38 ms            1.04x                2.0 MB
100-PDB batch (274,440 atoms), LR n=20  1t        1658.87 ms     1241.69 ms       -                   1.34x                3.0 MB
100-PDB batch (274,440 atoms), LR n=20  8t         228.11 ms      172.66 ms       -                   1.32x               10.0 MB
100-PDB batch (274,440 atoms), LR n=20  16t        129.07 ms       99.53 ms       -                   1.30x               14.0 MB
100-PDB batch (274,440 atoms), SR n=100 1t         438.26 ms      424.89 ms       -                   1.03x                3.0 MB
100-PDB batch (274,440 atoms), SR n=100 8t          66.43 ms       64.54 ms       -                   1.03x               10.0 MB
100-PDB batch (274,440 atoms), SR n=100 16t         45.35 ms       42.63 ms       -                   1.06x               15.0 MB
```

Relative to single-threaded FreeSASA `2.2.1` end-to-end parse+calc on `1brs` (`180.6 ms` LR, `41.5 ms` SR), `freesasa-fast v0.2.0` `calc_pdb` achieves **`8.7x` (LR, `1t`)** and **`55.2x` (LR, `16t`)**, and **`5.8x` (SR, `1t`)** and **`17.4x` (SR, `16t`)** with `2.0 MB` peak RSS (vs `27.6 MB` FreeSASA). All 100-PDB batch measurements above repeat five public wwPDB crystal structures (`1brs`, `1qys`, `1tim`, `5caj`, `6mrr`, `274,440` heavy atoms total).

## License

MIT License. See [LICENSE](LICENSE).
