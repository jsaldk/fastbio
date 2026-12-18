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

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite the MAFFT paper in any published work.
