# Upstream Notices & Third-Party Licenses (`megahit-fast`)

This directory contains a modified derivative of **MEGAHIT v1.2.9**, redistributed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE) for the verbatim GNU GPL v3.0 text.

This directory is intentionally isolated as a standalone GPL-3.0-or-later codebase separate from the MIT-licensed `fastbio` harness (`cli/`, `install.sh`). No GPLv3 code is linked into or mixed with the MIT harness.

## Upstream Project

- **Name:** MEGAHIT (ultra-fast single-node solution for large and complex metagenomics assembly via succinct de Bruijn graph)
- **Repository:** `https://github.com/voutcn/megahit`
- **Pinned Tag / Commit:** `v1.2.9` — commit `d729cca1e201ca16749b67f750b0bc5465c9a990`
- **Copyright:** Copyright (C) 2014–2015 The University of Hong Kong & L3 Bioinformatics Limited; Dinghua Li et al.
- **License:** GNU General Public License v3.0 or later (`GPL-3.0-or-later`)
- **Primary Citations:**
  - Li D., Liu C-M., Luo R., Sadakane K., Lam T-W. (2015). *MEGAHIT: An ultra-fast single-node solution for large and complex metagenomics assembly via succinct de Bruijn graph*. **Bioinformatics**, 31(10):1674–1676. `https://doi.org/10.1093/bioinformatics/btv033`
  - Li D., Luo R., Liu C-M., Leung C-M., Ting H-F., Sadakane K., Yamashita H., Lam T-W. (2016). *MEGAHIT v1.0: A fast and scalable metagenome assembler driven by advanced methodologies and community practices*. **Methods**, 102:3–11. `https://doi.org/10.1016/j.ymeth.2016.02.020`

## Bundled Third-Party Components

All third-party components inherited from `voutcn/megahit@v1.2.9` retain their original copyrights and licenses (all compatible with GPL-3.0-or-later):

| Path | Component | Copyright / Authors | License |
|---|---|---|---|
| `src/idba/` | IDBA local-assembly graph components | Copyright (C) 2009 Yu Peng; Copyright (C) 2015 Dinghua Li | GNU GPL v2.0 or later (`GPL-2.0-or-later`) |
| `src/parallel_hashmap/` | Parallel Hashmap (includes Abseil derivations) | Copyright (c) 2019 Gregory Popovitch; Copyright 2018 The Abseil Authors | Apache License 2.0 (`Apache-2.0`) |
| `src/xxhash/` | xxHash (`xxhash.h`, `xxh3.h`, `xxhash.c`, `xxhsum.c`) | Copyright (C) 2012–2016 Yann Collet | BSD 2-Clause (`BSD-2-Clause`) |
| `src/pprintpp/` | pprintpp formatting library | Copyright (c) 2016 Jacek Galowicz | MIT (`MIT`) |
| `src/sequence/io/kseq.h` | kseq FASTA/FASTQ parser | Copyright (c) 2008, 2009, 2011 Attractive Chaos | MIT (`MIT`) |
| `src/kmlib/` | kmlib bit-vector / radix-sort utilities | Copyright (C) 2018 Dinghua Li (MEGAHIT) | GNU GPL v3.0 or later (`GPL-3.0-or-later`) |

## Derivative Modifications & New Code

All modifications to upstream files and all newly added files (`cuda/*`, `src/utils/cuda_loader.*`, `scripts/build_*.sh`) are licensed under **GNU GPL v3.0 or later (`GPL-3.0-or-later`)**. See [CHANGES.md](CHANGES.md) for the complete GPLv3 Section 5(a) modification log and [CUDA_LICENSE_AUDIT.md](CUDA_LICENSE_AUDIT.md) for the GPLv3 + NVIDIA CUDA Toolkit compliance audit.
