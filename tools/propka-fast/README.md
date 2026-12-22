# propka-fast

Zero-Python native Rust reimplementation of **PROPKA 3.5.1** (`VersionA`) for empirical protein and protein-ligand pKa prediction. Produces byte-for-byte identical `.pka` output files (determinants, summary, folding profile, charge profile, and pI) while eliminating Python startup, interpreter overhead, and `O(N^2)` neighbor scans.

- **Single static-like native binary** (~796 KB stripped, zero external crate dependencies; links only `libc`, `libm`, `libgcc_s`).
- **Drop-in `propka3` CLI** (`wrappers/propka3`) supporting standard flags plus multi-file batch mode (`-F <list>`, multiple positional paths) and native multi-threading (`--threads N`).
- **Native PDB and mmCIF input** handling multi-model/altloc conformations, chains, N-/C-termini (`N+`, `C-`), disulfides, ions, and ligand SYBYL atom typing + VSEPR protonation.
- **CPU-only (0 MiB VRAM)** with spatial cell-list neighbor search and branchless SoA radial-volume desolvation.

## Benchmarks

Measured on a 128-core Linux x86_64 server against upstream `propka3` 3.5.1 (Python 3.11), using 5 interleaved repetitions per case after warmup with matched tmpfs I/O so both implementations see identical filesystem latency. Every `.pka` output matched upstream byte for byte (0.000 max absolute pKa difference across all 744 titratable groups).

### Summary (CPU / GPU)

| Mode | Hardware | Upstream 3.5.1 | `propka-fast` | Speedup | Peak RAM / VRAM |
|---|---|---:|---:|---:|---|
| Single PDB cold CLI (largest: `1brs`) | 1 CPU thread | 2.775 s | 0.027 s | **101.0x** | 32.0 MiB -> 6.8 MiB RAM / 0 VRAM |
| 10-PDB panel (10 cold CLI runs) | 1 CPU thread | 7.420 s | 0.106 s | **69.8x** | 32.0 MiB -> 6.8 MiB RAM / 0 VRAM |
| 10-PDB batch (single invocation) | 1 CPU thread | 6.651 s | 0.074 s | **90.5x** | 32.0 MiB -> 6.8 MiB RAM / 0 VRAM |
| 10-PDB batch (`-F`, `--threads 8`) | 8 CPU threads | 6.651 s | 0.031 s | **214.1x** | < 30 MiB RAM / 0 VRAM |
| 100-PDB batch (`-F`, `--threads 1`) | 1 CPU thread | 66.514 s* | 0.660 s | **100.8x** | < 15 MiB RAM / 0 VRAM |
| 100-PDB batch (`-F`, `--threads 8`) | 8 CPU threads | 66.514 s* | 0.107 s | **620.3x** | < 60 MiB RAM / 0 VRAM |
| 100-PDB batch (`-F`, `--threads 16`) | 16 CPU threads | 66.514 s* | 0.070 s | **956.3x** | < 100 MiB RAM / 0 VRAM |
| GPU mode | N/A | N/A | CPU-only | N/A | 0 MiB VRAM |

\* 100-PDB upstream baseline is `10 x` the measured 10-PDB single-invocation batch median (`6.651 s`).

### Per-Structure Cold CLI Timings and Parity (10 Public wwPDB Fixtures)

| Structure | Groups | Features | Upstream med (ms) | `propka-fast` 1t med (ms) | Range (ms) | Speedup | Max \|dpKa\| | Byte-Exact `.pka` |
|---|---:|---|---:|---:|---:|---:|---:|:---:|
| `1brs` | 184 | 6 chains, altlocs, coupled | 2774.97 | 27.48 | 26.70-28.70 | **101.0x** | 0.000 | Yes |
| `5caj` | 163 | 2 chains, altlocs, `BEN`/`CL`/`MSE` | 2358.99 | 25.80 | 25.14-26.65 | **91.4x** | 0.000 | Yes |
| `1tim` | 153 | 2 chains, coupled | 1041.27 | 13.97 | 13.78-14.17 | **74.5x** | 0.000 | Yes |
| `1ROB` | 47 | 8 disulfides, `C2P` ligand, coupled | 267.51 | 7.69 | 7.47-10.26 | **34.8x** | 0.000 | Yes |
| `1m20` | 40 | `HEM` ligand (`OCO` propionates) | 161.54 | 4.85 | 4.63-4.99 | **33.3x** | 0.000 | Yes |
| `2ins` | 43 | 12 disulfides, `ZN` ions, 4 chains, altlocs | 204.93 | 6.34 | 6.19-6.73 | **32.3x** | 0.000 | Yes |
| `1qys` | 24 | `MSE` residue | 137.10 | 4.33 | 4.18-5.02 | **31.7x** | 0.000 | Yes |
| `1fkj` | 36 | `FK5` macrocycle ligand | 168.96 | 5.47 | 5.17-5.71 | **30.9x** | 0.000 | Yes |
| `1UBQ` | 26 | Ubiquitin | 130.62 | 4.40 | 4.07-4.54 | **29.7x** | 0.000 | Yes |
| `6mrr` | 28 | Altlocs | 174.55 | 5.92 | 5.77-6.21 | **29.5x** | 0.000 | Yes |
| **Total (10 cold)** | **744** | **All 10 structures** | **7420.43** | **106.26** | | **69.8x** | **0.000** | **10/10** |

Note on storage I/O: on local disk partitions monitored by synchronous file-close scanners, writing many small `.pka` files can add several milliseconds per file and bound multi-threaded batch wall time.

## Build & Test

Requires Rust 1.78+ (`cargo`, `rustc`) with no external crates or internet access:

```bash
cargo build --release
cargo test --release
```

The compiled binary is at `target/release/propka-fast`, and `wrappers/propka3` provides a drop-in `propka3` entry point.

## Usage

```bash
# Single structure (writes 1UBQ.pka in the current directory, matching propka3)
propka-fast 1UBQ.pdb
./wrappers/propka3 -q 1UBQ.pdb

# Multiple structures or batch list with worker threads
propka-fast -q --threads 8 --out-dir pka_out/ 1UBQ.pdb 1ROB.pdb 2ins.pdb
propka-fast -q --threads 16 --out-dir pka_out/ -F pdb_paths.txt

# Upstream-compatible flags
propka-fast -f protein.pdb -o 7.4 -r neutral -c A -i A:21,A:52 -d -q
propka-fast --version
propka-fast --info
```

## Architecture

- `src/pdb.rs`: Byte-slice ASCII fixed-point PDB parser and native mmCIF `_atom_site` parser, altloc/MODEL conformation sorting, and index-based `top_up_conformations`.
- `src/spatial.rs`: Flat open-addressed 3D spatial hash grid preserving first-appearance cell ordering for deterministic bond and neighbor traversal.
- `src/bonds.rs`, `src/ligand.rs`, `src/protonate.rs`: Cell-list bond perception and disulfide detection, ring/planarity/aromaticity SYBYL atom typing, and VSEPR trigonal/tetrahedral 3D proton placement.
- `src/energy.rs`: Branchless Structure-of-Arrays (SoA) radial-volume desolvation with spatial cell pruning for large complexes, backbone reorganization, Coulombic interactions, and PROPKA sidechain H-bond exceptions.
- `src/determinants.rs`, `src/coupling.rs`: Spatial-accelerated backbone, ion, non-iterative, and iterative sidechain/Coulomb determinant solver, covalent coupling penalization, and `O(1)` delta-energy non-covalent coupling detection.
- `src/profile.rs`, `src/output.rs`: Precomputed `10^pKa` folding/charge profile evaluator, `pI` bisection, conformation averaging, and exact PROPKA 3.5.1 `.pka` formatter.

## Credits & License

This project is an original Rust implementation of the PROPKA 3.1/3.5 algorithm developed by Jan H. Jensen and coworkers. Please cite the original PROPKA papers:

- H. Li, A. D. Robertson, and J. H. Jensen, *Proteins: Struct., Funct., Bioinf.* 61, 704-721 (2005).
- D. C. Bas, D. M. Rogers, and J. H. Jensen, *Proteins: Struct., Funct., Bioinf.* 73, 765-783 (2008).
- M. H. M. Olsson, C. R. Søndergaard, M. Rostkowski, and J. H. Jensen, *J. Chem. Theory Comput.* 7(2), 525-537 (2011).
- C. R. Søndergaard, M. H. M. Olsson, M. Rostkowski, and J. H. Jensen, *J. Chem. Theory Comput.* 7(7), 2284-2295 (2011).

Licensed under the **LGPL-2.1** license (see [LICENSE](LICENSE)), matching upstream PROPKA.
