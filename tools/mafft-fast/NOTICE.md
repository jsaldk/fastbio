# Third-Party Notices & Attribution

`mafft-fast` is a high-performance Rust + C SIMD (AVX-512 / AVX2) + dual CUDA 13/12
acceleration of **MAFFT**, built on top of **rust-MAFFT**.

## Original Tool & Scientific Credit

- **MAFFT** (Multiple Alignment using Fast Fourier Transform)
  - Authors: Kazutaka Katoh, Daron M. Standley, Kazuharu Misawa, Kei-ichi Kuma, Takashi Miyata
  - Homepage: https://mafft.cbrc.jp/alignment/software/
  - License: BSD 3-Clause (`LICENSE-BSD`)
  - Citation: Katoh K, Standley DM (2013). *MAFFT Multiple Sequence Alignment Software Version 7: Improvements in Performance and Usability.* Molecular Biology and Evolution, 30(4):772–780. https://doi.org/10.1093/molbev/mst010

## Rust Implementation Base

- **rust-MAFFT** (`luksgrin/rust-MAFFT`, commit `91903cc`)
  - Author: Lucas Goiriz (`luksgrin`)
  - Repository: https://github.com/luksgrin/rust-MAFFT
  - License: `MIT AND BSD-3-Clause` (`LICENSE-MIT`, `LICENSE-BSD`)

## Exact Algorithmic & SIMD Optimizations Adapted

- **fast-mafft** v10 (`yih0nk/fast-mafft`, commit `3d962cf`)
  - Repository: https://github.com/yih0nk/fast-mafft
  - License: BSD 3-Clause (`LICENSE-BSD`, derived from MAFFT 7.526)
  - Adapted exact optimizations: single-slab anonymous `mmap` half-matrix with THP, parallel UPGMA v9 with dynamic top-16 lexicographic certificates, exact 6-mer distance Kinds 1–4 (`vpsadbw` DNA, sparse/element-bitmask protein + `lenfac` table), exact `msadistfast` (DNA 2-bit bit-planes + IUPAC exceptions, protein CSR + AVX2 `vpshufb` dense + 4-lane AVX2 carry-popcount gap runs + non-temporal stores), branchless zero-FMA AVX2 Hillis–Steele prefix-scan DP (`adp`/`gdp`/`mrowblk`/`fused4`), critical-path scheduler + idle-worker `DpHelpPool` + sticky wavefront-tiled band-major AVX2 DP, deferred gap insertion (`lazygap`), O(ncut²) `blockAlign2`, single-pass `getKouho`, cache-local radix-2 FFT, and `>20,000`-sequence parallel progressive alignment with exact `30,000`-column `memsave` fallback.
- **NuMAFFT** (`BioCode-Commons/NuMAFFT`, commit `e50616d`)
  - Repository: https://github.com/BioCode-Commons/NuMAFFT
  - License: BSD 3-Clause (`LICENSE-BSD`)

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite the MAFFT paper in any published work.
