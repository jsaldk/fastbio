# fieldtools-fast

> **Original Tool:** [FieldTools](https://github.com/bunzela/FieldTools)
> **Original Authors:** H. Jabeen, A. Bunzel, et al. (`bunzela`)
> **Paper:** H. Jabeen et al., *bioRxiv* (2023)
> **Upstream License:** MIT License
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Clean-room pure Rust + runtime-dispatched AVX2+FMA / scalar SIMD rewrite of `FieldTools.py` for electric field and electrostatic potential energy analysis along MD trajectories, with **zero Python and zero external crate dependencies**.

## Performance & Memory (CPU — AMD EPYC 7452)

| Workload | Mode | Speedup | Wall Time (Before -> After) | Peak RAM (Before -> After) | Numerical Parity |
|---|---|---:|---|---|---|
| KPC (`10 frames`, `43,647 atoms`, `2 targets`, `-energy_out`) | CPU (`fp64`) | **365x** | `14.20s -> 0.039s` | `108.5 MB -> 19.3 MB` | `r = 0.999999999990`, `max_abs = 2.19e-3` (upstream `TIP4P=False` accumulates in `f32`; Rust `fp64` eliminates `2.6e-3` MV/cm `f32` cancellation) |
| KPC (`10 frames`, `-TIP4P True`, `33,719 atoms`) | CPU (`fp64`) | **292x** | `12.26s -> 0.042s` | `193.4 MB -> 18.4 MB` | `r = 1.000000000000000`, `max_abs = 3.06e-12` (12-digit exact parity) |
| KPC (`10 frames`, custom `-exclude_atoms`) | CPU (`fp64`) | **271x** | `11.39s -> 0.042s` | `108.2 MB -> 19.3 MB` | `r = 0.999999999994`, `max_abs = 2.21e-3` |
| KPC stress (`100 frames`, `52.4 MB` NetCDF3) | CPU (`fp64`) | — | `0.150s` (`32t`) / `0.153s` (`1t`) | `111.5 MB` | `1t == Nt == oversub == 0.000e+00`; `DCD == NC == 0.000e+00` |

*Parity verified on the tested `KPC.nc`/`KPC.parm7` cases (default, `-energy_out`, `-TIP4P True`, custom `-exclude_atoms`, and DCD). `-use_qm_charges` is implemented with matching file parsing but was not benchmarked against an upstream QM-charge fixture.*

## Features

- **Zero external dependencies:** `ldd` links only `libc` and `libgcc_s`.
- **Native formats:** Amber NetCDF3 (`CDF\x01` / `CDF\x02`), CHARMM/NAMD/OpenMM DCD, PDB, PQR, and Amber `.parm7`/`.prmtop` (with early-exit section parsing).
- **Drop-in Pickle output:** writes standard Python Pickle v2 `.pkl` files (`dict[str, dict[str, list[float]]]`) directly from Rust with zero Python/NumPy dependency, plus optional `.json`, `.tsv`, `.csv`.
- **Portable SIMD & cgroup-safe threading:** runtime CPUID-dispatched AVX2+FMA with scalar fallback and lock-free `std::thread::scope` work queue (zero spin-barrier livelock under `taskset -c 0 -t 8`).

## Drop-In Usage

```bash
fieldtools-fast \
  -nc KPC.nc \
  -parm KPC.parm7 \
  -target field_target.dat \
  -exclude_atoms exclude_mask.dat \
  -out KPC_field.pkl \
  -energy_out KPC_energy.pkl
```

Optional flags: `-TIP4P True`, `-solvent WAT,Na+,Cl-`, `-t <threads>`, `--precision fp64|fp32`, `--format auto|pkl|json|tsv|csv`, `-verbose True`.

## Build

```bash
cargo build --release
cargo test --release
```
