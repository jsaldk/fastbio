# fastme-fast

Clean-room pure-Rust + AVX-512/AVX2 SIMD + Rayon drop-in replacement for **FastME 2.1.5** (Lefort, Desper & Gascuel, *Mol. Biol. Evol.* 2015) with identical CLI syntax, exact numerical parity, and 10x–650x+ wall-time speedups.

## Highlights

- **Zero external runtime dependencies**: single stripped ~760 KB static-logic binary linking only `libc`, `libm`, and `libgcc_s`.
- **Full CLI parity with FastME 2.1.5** (plus `-T` / `--nb_threads`, `-P` protein alias, `-pS` BLOSUM62 ScoreDist, and FASTA input auto-detection):
  - **Input formats**: PHYLIP distance matrices (square, lower-triangular, upper-triangular, multi-dataset `-D`), PHYLIP interleaved/sequential alignments, FASTA alignments, and optional Newick user trees (`-u`).
  - **DNA models (`-d` / `--dna`)**: `p`, `Y` (RY symmetric), `R` (RY), `J` (JC69), `K` (K2P), `1` (F81), `4` (F84, default), `T` (TN93), `L` (LogDet), plus `-g[alpha]` Gamma rate variation and `-r` complete gap deletion vs pairwise deletion.
  - **Protein models (`-p` / `-P` / `--protein`)**: `p`, `F` (F81-like), `L` (LG, default), `W` (WAG), `J` (JTT), `h` (Dayhoff), `D` (DCMut), `C` (CpREV), `M` (MtREV), `R` (RtREV), `b` (HIVb), `I` (HIVw), `U` (FLU), `S` (ScoreDist), plus `-g[alpha]` continuous Gamma, `-e` empirical frequencies, and `-r` complete deletion.
  - **Tree builders (`-m`)**: `I` (BioNJ, default), `N` (NJ), `U` (UNJ), `B` (TaxAdd_BalME), `O` (TaxAdd_OLSME).
  - **Topology search**: BalME/OLSME NNI (`-nB` / `-nO`) with exact incremental average-matrix updates, and exact $O(N^2)$ BalME SPR (`-s`) parallelized across pruned subtrees.
  - **Branch lengths (`-w`)**: `B` (BalLS), `O` (OLS), `n` (native).
  - **Parallel bootstrap (`-b`, `-z`, `-B`)**: deterministic per-replicate SplitMix64 seeding with exact canonical bipartition support mapping.
- **Byte-exact determinism**: `1t` and `16t` produce identical MD5 outputs across all distance models, tree builders, NNI, SPR, and fixed-seed bootstrap runs.

## Performance (CPU — AMD EPYC 7452, median of 3 runs)

### `v0.2.0` vs `v0.1.0` (exact byte-identical MD5 parity across all 21 workloads)

| Workload | `v0.1.0` | `v0.2.0` | Speedup | Peak RSS (`v0.1.0` -> `v0.2.0`) |
|---|---:|---:|---:|---:|
| 500 taxa NJ (1t) | 0.084 s | 0.068 s | **1.24x** | 7.0 -> 7.0 MB |
| 500 taxa BioNJ + NNI (1t) | 0.403 s | 0.121 s | **3.34x** | 20.4 -> 20.2 MB |
| 500 taxa BioNJ + SPR (1t) | 1.460 s | 1.391 s | 1.05x | 20.4 -> 20.4 MB |
| 1,000 taxa BioNJ (16t) | 0.136 s | 0.117 s | **1.16x** | 26.0 -> 26.0 MB |
| 1,000 taxa BioNJ + SPR (16t) | 4.712 s | 4.226 s | **1.11x** | 71.5 -> 68.2 MB |
| 2,000 taxa BioNJ (1t) | 1.216 s | 1.137 s | 1.07x | 128.0 -> 128.0 MB |
| 2,000 taxa BioNJ (16t) | 0.754 s | 0.428 s | **1.76x** | 120.0 -> 121.0 MB |
| DNA 500 x 1,000 bp F84 + BioNJ + SPR (16t) | 0.890 s | 0.765 s | **1.16x** | 15.4 -> 15.8 MB |
| DNA 500 x 1,000 bp F84 + Boot 100 (1t) | 3.982 s | 3.056 s | **1.30x** | 18.4 -> 13.7 MB |
| DNA 500 x 1,000 bp F84 + Boot 100 (8t) | 0.650 s | 0.553 s | **1.18x** | 65.3 -> 67.5 MB |
| Protein 300 x 300 aa LG+G + BioNJ + SPR (1t) | 2.498 s | 2.204 s | **1.13x** | 9.0 -> 8.0 MB |
| Protein 300 x 300 aa LG+G + BioNJ + SPR (16t) | 0.501 s | 0.447 s | **1.12x** | 4.7 -> 4.7 MB |
| Protein 300 x 300 aa WAG + Boot 50 (8t) | 10.705 s | 8.996 s | **1.19x** | 17.9 -> 21.0 MB |
| Protein 300 x 300 aa WAG + Boot 50 (16t) | 6.228 s | 5.189 s | **1.20x** | 31.6 -> 34.8 MB |

### `fastme-fast` vs Stock FastME 2.1.5 (initial release reference)

| Workload | Stock FastME 2.1.5 | `fastme-fast` (1t) | `fastme-fast` (16t) | Speedup (1t / 16t) | Peak RSS (Stock -> Fast 16t) |
|---|---:|---:|---:|---:|---:|
| 500 taxa BioNJ | 0.428 s | 0.103 s | 0.054 s | 4.1x / **7.9x** | 26.0 MB -> 7.0 MB |
| 500 taxa NJ | 0.444 s | 0.040 s | 0.054 s | **11.2x** / 8.2x | 26.0 MB -> 6.0 MB |
| 500 taxa BioNJ + NNI | 0.587 s | 0.132 s | 0.145 s | 4.4x / 4.1x | 26.0 MB -> 15.4 MB |
| 500 taxa BioNJ + SPR | 8.146 s | 1.707 s | 0.780 s | 4.8x / **10.4x** | 38.0 MB -> 15.3 MB |
| 1,000 taxa BioNJ | 3.256 s | 0.201 s | 0.185 s | 16.2x / **17.6x** | 96.0 MB -> 26.0 MB |
| 1,000 taxa TaxAdd_BalME | 0.824 s | 0.249 s | 0.245 s | 3.3x / 3.4x | 88.0 MB -> 88.0 MB |
| 1,000 taxa BioNJ + NNI | 3.788 s | 0.515 s | 0.541 s | **7.3x** / 7.0x | 95.0 MB -> 67.3 MB |
| 1,000 taxa BioNJ + SPR | 81.117 s | 16.502 s | 5.259 s | 4.9x / **15.4x** | 150.0 MB -> 69.7 MB |
| 2,000 taxa BioNJ | 32.335 s | 1.350 s | 0.612 s | 23.9x / **52.9x** | 373.0 MB -> 126.0 MB |
| DNA 500 x 1,000 bp F84 + BioNJ + SPR | 7.758 s | 1.170 s | 0.430 s | 6.6x / **18.0x** | 28.0 MB -> 15.7 MB |
| DNA 500 x 1,000 bp K2P + BioNJ + SPR | 7.896 s | 0.698 s | 0.353 s | 11.3x / **22.3x** | 26.8 MB -> 16.2 MB |
| DNA 500 x 1,000 bp TN93 + BioNJ + SPR | 7.807 s | 1.157 s | 0.414 s | 6.7x / **18.9x** | 27.8 MB -> 15.8 MB |
| DNA 500 x 1,000 bp F84 + Boot 100 | >360 s | 4.237 s | 0.552 s | >85x / **>652x** | — -> 154.5 MB |
| Protein 300 x 300 aa LG+G + BioNJ + SPR | 13.038 s | 2.420 s | 0.400 s | 5.4x / **32.6x** | 49.0 MB -> 4.7 MB |
| Protein 300 x 300 aa WAG+G + BioNJ + SPR | 13.659 s | 2.231 s | 0.425 s | 6.1x / **32.2x** | 49.0 MB -> 4.6 MB |
| Protein 300 x 300 aa JTT+G + BioNJ + SPR | 13.138 s | 2.504 s | 0.319 s | 5.2x / **41.2x** | 49.0 MB -> 4.7 MB |
| Protein 300 x 300 aa WAG + Boot 50 | >360 s | 98.385 s | 8.354 s | >4x / **>43x** | — -> 30.6 MB |

*(CPU-only tool; no GPU required.)*

## Usage

```bash
# Distance matrix -> BioNJ + SPR (16 threads)
fastme-fast -i distances.phy -m I -s -T 16 -o tree.nwk

# DNA alignment (F84 + Gamma) + BioNJ + SPR + 100 bootstrap replicates
fastme-fast -i alignment.phy -d4 -g0.5 -m I -s -b 100 -z 42 -T 16 -o tree.nwk -B boot.nwk

# Protein alignment (WAG + Gamma + empirical frequencies) -> distance matrix only
fastme-fast -i proteins.phy -pW -g0.5 -e -c -O matrix.phy
```

## Build from Source

```bash
cargo build --release
```

## Notes on Parity

- All 9 DNA models (`p`, `RYs`, `RY`, `JC69`, `K2P`, `F81`, `F84`, `TN93`, `LogDet`, plus `-g` Gamma and `-r` complete gap deletion) match FastME 2.1.5 to `<= 1e-12` on both gap-free and gapped alignments (with matching `5.0` saturation cap).
- All 5 tree builders (`BioNJ`, `NJ`, `UNJ`, `TaxAdd_BalME`, `TaxAdd_OLSME`), `BalLS`/`OLS` branch lengths, `NNI_BalME`, `NNI_OLSME`, and `SPR` match FastME 2.1.5 with `RF = 0` and `<= 1e-12` branch-length error.
- Protein `p`-distance (`-pp`), `F81`-like (`-pF`), and empirical ML models (`WAG`, `JTT`, `Dayhoff`, `DCMut`, `MtREV`, `RtREV`, `HIVb`, `HIVw`, `FLU`, `+G`, `+e`, `-r`) match FastME 2.1.5 to `<= 1e-5` (and `0.00e+00` for `-pp` / `-pF`) on both gap-free and gapped alignments. For `LG` (Le & Gascuel 2008) and `CpREV`, `fastme-fast` uses the canonical published PAML/IQ-TREE/FastTree exchangeability tables (which differ by ~0.5% from FastME 2.1.5's older LG matrix).

## License

GPL-3.0-or-later (see `LICENSE`).
