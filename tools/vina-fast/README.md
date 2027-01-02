# vina-fast

Clean-room AutoDock Vina scoring, PDBQT parser, spatial grid culling, and deterministic batch docking engine written in dependency-free standard-library Rust (`MIT` licensed).

## License

MIT License. See [LICENSE](LICENSE).

## Scoring Function

Implements the exact empirical terms and weights from Trott & Olson (2010), *J. Comput. Chem.* 31(2), 455–461, using surface distance `d = r - R_i - R_j` with cutoff `8.0 Å`:

- `gauss1(d) = exp(-(d / 0.5)^2)` (`w = -0.035579`)
- `gauss2(d) = exp(-((d - 3.0) / 2.0)^2)` (`w = -0.005156`)
- `repulsion(d) = d^2` if `d < 0` else `0` (`w = 0.840245`)
- `hydrophobic(d) = 1` (`d < 0.5`), `1.5 - d` (`0.5 <= d < 1.5`), `0` (`d >= 1.5`) (`w = -0.035069`)
- `hydrogen(d) = 1` (`d < -0.7`), `-d / 0.7` (`-0.7 <= d < 0`), `0` (`d >= 0`) (`w = -0.587439`)
- Rotatable-bond penalty: `affinity = inter / (1.0 + 0.05846 * n_rot)`

Exact analytical derivatives `dE/dd` are projected onto rigid-body translation, rotation, and torsion-angle coordinates for BFGS-lite local refinement.

## Usage

```text
vina-fast --receptor <file.pdbqt> (--ligand <file.pdbqt> | --ligand-dir <dir>) [OPTIONS]

OPTIONS:
  --receptor FILE       Receptor PDBQT file (required)
  --ligand FILE         Ligand PDBQT file (single or multi-MODEL)
  --ligand-dir DIR      Directory of ligand .pdbqt files for batch mode
  --score-only          Score input pose(s) without docking/moving
  --dock-batch          Run Monte-Carlo + BFGS-lite batch docking (default)
  --center-x F          Search box center X (Angstroms)
  --center-y F          Search box center Y (Angstroms)
  --center-z F          Search box center Z (Angstroms)
  --size-x F            Search box size X (default: 20.0)
  --size-y F            Search box size Y (default: 20.0)
  --size-z F            Search box size Z (default: 20.0)
  --exhaustiveness N    Independent MC runs per ligand (default: 8)
  --num-modes N         Max distinct output modes per ligand (default: 9)
  --threads N           Worker threads (default: 1)
  --seed N              Deterministic PRNG seed (default: 0)
  --device cpu|gpu|auto Compute device (default: cpu; gpu falls back to cpu)
  --format tsv|json     Output format (default: tsv)
  --out FILE            Write output to FILE instead of stdout
  --bench-repeats N     Run N timed repeats and report medians to stderr
  -V, --version         Print version and exit
  -h, --help            Print help and exit
```

### Device Support & Upstream Baseline Status

- **CPU-only build:** `--device cpu` is the default. Passing `--device gpu` emits an explicit warning on stderr and falls back safely to CPU; `--device auto` reports CPU selection on stderr.
- **Upstream baseline status:** Native `vina`, `smina`, and `gnina` binaries were not available in the build/test environment, so end-to-end parity against upstream C++ Vina redocking outputs remains a follow-up gate. Exact scoring-term parity was verified against an independent reference implementation (`max_diff = 4.911e-07` at 6-decimal TSV formatting precision) and against brute-force `O(N*M)` evaluation (`< 1e-12`).

## Build

```sh
cargo build --release --offline
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
```

For reproducible path-clean release builds, set `--remap-path-prefix` via `RUSTFLAGS` to replace the local source directory prefix with `/build`.

## Benchmark

Measured on a deterministic synthetic pocket receptor (600 heavy atoms) and 64 flexible ligands (12 heavy atoms, 2 rotatable bonds each), `--exhaustiveness 8`, `--num-modes 3`, `--seed 12345`, 3 repeats each:

```text
Threads   Median (ms)   Load (ms)   Grid (ms)   Ligands/s   Poses/s   Scaling
-----------------------------------------------------------------------------
1            7317.446       1.762       0.053         8.7      26.2     1.00x
8             967.784       1.689       0.065        66.1     198.4     7.56x
16            506.261       1.661       0.067       126.4     379.3    14.45x
```

All three thread counts produced byte-identical TSV output (`sha256: 51f8cd4b2d0beda18ba720512412a1541ede2f17da2cddab62d5fcb75b957fd0`).
