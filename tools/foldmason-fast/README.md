# foldmason-fast

`foldmason-fast` is a clean-room Rust + C SIMD (AVX-512 / AVX2) multiple protein structure aligner with FoldMason-compatible CLI syntax for `easy-msa`, `structuremsa`, and `createdb`.

- **Zero external Rust dependencies** (`std` only; 642 KB stripped binary linking only `libc`, `libm`, and `libgcc_s`).
- **Exact 3Di structural alphabet encoding** from PDB/mmCIF (including `.gz`) with parallel ingestion.
- **SIMD-accelerated pairwise and profile-profile scoring:** runtime CPUID dispatch selects AVX-512 (16-lane `i32` batched Smith-Waterman Gotoh + FMA profile rows), AVX2 (8-lane `i32` batched Smith-Waterman Gotoh + FMA profile rows), or scalar fallback.
- **Exact weighted sum-of-pairs (SP) progressive MSA:** UPGMA guide tree (or user-provided `--guide-tree`), Henikoff global sequence weighting (`--wg`), position-specific gap-open scaling, and optional C-alpha LDDT iterative refinement (`--refine-iters`).
- **Byte-exact determinism:** `1t` and `16t` runs produce identical `_aa.fa`, `_3di.fa`, and `.nw` outputs.
- **Fail-closed CLI:** unsupported FoldMason commands and report modes exit cleanly with status `1`.

## Build

```bash
cargo test --offline
cargo build --release --offline
```

Output binary: `target/release/foldmason-fast`.

## Usage

```bash
# Align PDB / mmCIF[.gz] structures directly
foldmason-fast easy-msa struct1.pdb struct2.pdb.gz out_prefix tmp_dir --threads 16

# Align a pre-built Foldseek/FoldMason structure database
foldmason-fast structuremsa queryDB out_prefix --threads 16

# Build a Foldseek/FoldMason-compatible structure database
foldmason-fast createdb struct1.pdb struct2.cif.gz outDB --threads 16
```

Each MSA command writes `<out_prefix>_aa.fa`, `<out_prefix>_3di.fa`, and `<out_prefix>.nw`.

Common options: `--gap-open` (`aa:25,nucl:25`), `--gap-extend` (`aa:2,nucl:2`), `--sw-gap-open` (`9`), `--sw-gap-extend` (`8`), `--wg` (`1`), `--comp-bias-corr` (`1`), `--bitfactor-aa` (`1.1`), `--bitfactor-3di` (`2.1`), `--score-bias` (`4.6`), `--score-bias-pssm` (`-0.6`), `--mask-bfactor-threshold` (`0.0`), `--guide-tree`, `--refine-iters` (`0`), `--refine-seed` (`0`), `--report-mode` (`0`), `--device` (`auto|cpu|gpu`), `--threads`, `-v`.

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
- Single-threaded `tim_200` (`4.3x`) and `easy-msa globins_26` (`4.2x`) are below `5x`; at 16 threads every cohort runs `5.4x–16.3x` faster.
- On `globins_26`, `tim_20`, and `tim_200`, `foldmason-fast` achieves higher average MSA LDDT than reference FoldMason (`+0.0702`, `+0.0654`, and `+0.0101` respectively). On heterogeneous `tim_50` and `tim_100`, LDDT trails reference FoldMason by `-0.0513` and `-0.0165`.
- GPU (`--device gpu` / `--gpu 1`) is not compiled in v0.1.0; passing those flags prints a warning and runs the CPU SIMD backend.

## License

GPL-3.0-only (see `LICENSE`).
