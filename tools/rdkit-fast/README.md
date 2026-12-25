# rdkit-fast

Zero-dependency standard-library Rust accelerator (`MIT` licensed) for bulk Morgan circular fingerprints, POPCNT Tanimoto similarity matrices, and deterministic top-k nearest-neighbor search over packed 1024-bit (`u64[16]`) and 2048-bit (`u64[32]`) bitsets.

## Scope

This crate targets high-throughput fingerprint generation and bitset similarity kernels only. It does **not** replace upstream RDKit for authoritative SMILES/chemistry standardization, stereochemistry perception, ETKDG conformer embedding, or MMFF optimization. Those stages remain upstream per [docs/proposals/next-fastbio-rdkit.md](../../docs/proposals/next-fastbio-rdkit.md).

- Clean-room SMILES parser and Morgan circular fingerprint generator (deterministic atom invariants + sorted-neighbor iterative hashing, folded to 1024 or 2048 bits).
- Hardware `POPCNT` runtime-dispatched x86_64 kernel (with 4-way unrolled accumulators and portable scalar fallback) over packed `u64[16]` and `u64[32]` bitsets.
- Empty-vs-empty Tanimoto returns `0.0` (matching RDKit convention).
- Deterministic top-k tie-break: higher `score` first, then smaller target index `idx` first.
- Byte-identical outputs and checksums across `--threads 1`, `8`, and `16`.
- Explicit `--device cpu|gpu|auto` with honest fallback: this std-only build runs on CPU, reports `gpu_fallback: true` when `--device gpu` is requested, and reports `hw_popcnt`.

## License

MIT License. See [LICENSE](LICENSE).

## Usage

```text
rdkit-fast morgan [OPTIONS]
rdkit-fast tanimoto [OPTIONS]
rdkit-fast knn [OPTIONS]
rdkit-fast smoke [OPTIONS]

COMMANDS:
  morgan      Generate folded Morgan circular fingerprints from SMILES
  tanimoto    Compute all-vs-all or query-vs-target Tanimoto similarity
  knn         Compute deterministic top-k nearest neighbors by Tanimoto
  smoke       Run built-in Morgan invariance and exact Tanimoto/kNN parity checks

OPTIONS:
  --input PATH            Input SMILES (.smi/.tsv) or hex fingerprint file
  --query PATH            Query file for query-vs-target tanimoto/knn
  --target PATH           Target file for query-vs-target tanimoto/knn
  --input-format FMT      auto|smi|hex (default: auto)
  --synthetic N           Generate N deterministic synthetic inputs
  --seed N                RNG seed for --synthetic (default: 42)
  --bits N                Fingerprint length: 1024 or 2048 (default: 2048)
  --radius N              Morgan circular radius (default: 2, ECFP4)
  --k N                   Neighbors per query for knn (default: 10)
  --threshold F           Minimum Tanimoto similarity threshold (default: 0.0)
  --threads N             Worker threads (default: min(ncpus, 8), max 64)
  --device cpu|gpu|auto   Execution device (default: cpu; GPU falls back to cpu)
  --include-self          Include (i, i) pairs in self-search
  --summary               Emit full-scan summary and checksum instead of all pairs
  --out PATH              Write output to PATH instead of stdout
  --json                  Emit structured JSON output
  -V, --version           Print version and exit
  -h, --help              Print help and exit
```

## Build and Test

```sh
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
cargo build --release --offline
```

For reproducible path-clean release binaries, pass `--remap-path-prefix` via `RUSTFLAGS`.

## Benchmarks

Measured on x86_64 Linux (`hw_popcnt=true`, `rustc 1.94.0`, 3 repetitions each, median reported). The `rdkit` Python package is not installed locally in this environment, so `numpy 1.26.4` serves as the comparator.

### All-vs-all Tanimoto (`4,096 × 4,096` = 16,777,216 pairs, 2048-bit)

```text
Method                               Median (ms)   M pairs/s   Peak RSS   vs NumPy BLAS
---------------------------------------------------------------------------------------
NumPy uint8 bitwise+LUT (512x512*)         178.3         1.5          -               -
NumPy float32 BLAS matmul                  293.9        57.1  403.3 MiB           1.00x
rdkit-fast tanimoto --threads 1            459.4        36.5    4.0 MiB           0.64x
rdkit-fast tanimoto --threads 8             60.0       279.7    4.0 MiB           4.90x
rdkit-fast tanimoto --threads 16            30.3       553.6    4.0 MiB           9.70x
```

`*` 512x512 slice measured (262,144 pairs) to avoid excessive runtime. All `rdkit-fast` thread counts produced identical checksum `15298538443350758698` and exact `score_sum = 2345520.06` (vs float32 BLAS `2345518.25`).

### Top-k Nearest Neighbors (`4,096 × 4,096`, `k=10`, 2048-bit)

```text
Method                               Median (ms)   M pairs/s   Peak RSS   vs 1 thread
-------------------------------------------------------------------------------------
rdkit-fast knn --threads 1                 360.6        46.5    4.0 MiB         1.00x
rdkit-fast knn --threads 8                  44.7       375.5    4.0 MiB         8.07x
rdkit-fast knn --threads 16                 23.9       703.3    4.0 MiB        15.12x
```

All thread counts produced identical checksum `1426445060605050046` and `total_hits = 40960`.

### Bulk Morgan Fingerprints (`10,000` synthetic SMILES, 2048-bit, `radius=2`)

```text
Method                               Median (ms)       Mol/s   Peak RSS   vs 1 thread
-------------------------------------------------------------------------------------
rdkit-fast morgan --threads 1               54.0     185,300    9.0 MiB         1.00x
rdkit-fast morgan --threads 8               14.0     713,000    6.0 MiB         3.85x
rdkit-fast morgan --threads 16              11.4     877,000    6.0 MiB         4.73x
```

All thread counts produced identical `mean_on_bits = 28.328`.
