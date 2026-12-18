# fastbio

> **All credit belongs to the original authors 🙏**
> `fastbio` is provided purely for **convenience and runtime speed**. Every algorithm, model architecture, trained checkpoint, database, and scientific breakthrough accelerated here was created by the amazing original authors and research groups credited below — **thank you** for building and sharing these open-science tools with the community! Please cite the original papers and follow each upstream project's license whenever you use these tools.

**AI-accelerated native Rust, C, and CUDA rewrites of widely used bioinformatics and protein ML tools.**

Every tool in `fastbio` replaces a slow Python, PyTorch, or legacy C++ pipeline with a single zero-dependency native binary (`ldd` links only `libc`, `libm`, and `libgcc_s`). Each tool automatically uses an NVIDIA GPU when available (`--device auto`, dynamically loading CUDA 13 or CUDA 12 via `dlopen`) and falls back seamlessly to multithreaded CPU SIMD (`AMX-BF16`, `AVX-512`, `AVX2`) on CPU-only machines.

---

## Overview of All 11 Tools (GPU and CPU Modes)

Every runtime, speedup, and memory figure below comes directly from head-to-head parity benchmarks against the unmodified upstream reference tool. GPU and CPU modes are listed on separate lines wherever both are benchmarked. (`n/r` = upstream host RAM not separately recorded in the benchmark receipt.)

| Tool | Original | Mode | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [**`slae-fast`**](tools/slae-fast/README.md) | [Code](https://github.com/ProteinDesignLab/SLAE) [Paper](https://www.biorxiv.org/content/10.1101/2025.10.03.680398v1) | **GPU** (H200 FP16/BF16) | **7.7–8.1x** vs GPU · **456–1,005x** vs CPU | `12.43 s` (3 PDB CPU) / `2.42 s` (10 PDB GPU) -> `1.27–1.33 s` (56 PDBs) | `32.4+ GB -> 0.64 GB` VRAM (**50x less**) | `37.4k–39.4k res/s` | `100.00%` `code64` (FP16) |
| [**`slae-fast`**](tools/slae-fast/README.md) | | **CPU** (Xeon AMX 64t) | **32–67x** vs CPU (`15.8x` FP32) | `12.43 s` (3 PDB) -> `18.94 s` (56 PDBs) / `2.00 s` (6 AFDB FP32) | `n/r -> ~256 MB` RAM (`0.00 GB` VRAM) | `2,639 res/s` (AMX) | `100.00%` `code64` (FP32) |
| [**`catapro-fast`**](tools/catapro-fast/README.md) | [Code](https://github.com/zchwang/CataPro) [Paper](https://doi.org/10.1038/s41467-025-58038-4) | **GPU** (H200 FP16) | **88.4x** vs GPU · **461–3,537x** vs CPU | `58.73 s` (256 pairs) -> `2.66 s` (1,024 pairs) / `0.84 s` (256 0-cache) | `5.10 GB -> 3.55 GB` VRAM (**-30%**) | `385.5 pairs/s` | `r = 0.99999996` (`r = 1.00000000` FP32) |
| [**`catapro-fast`**](tools/catapro-fast/README.md) | | **CPU** (Xeon AMX 32t) | **7.3–56x** vs CPU (**1.8x** vs Ref H200) | `5.97 s` (5 pairs) -> `10.52 s` (64 pairs) | `n/r -> ~4 GB` RAM (`0.00 GB` VRAM) | `6.1 pairs/s` | `r = 0.99999938` (`r = 1.00000000` FP32) |
| [**`enzymm-fast`**](tools/enzymm-fast/README.md) | [Code](https://github.com/RayHackett/enzymm) [Paper](https://doi.org/10.64898/2026.02.10.705182) | **GPU** (H200 CU13) | **655.6x** vs 1t · **44.9x** vs 64t | `392.49 s` (1t) / `26.81 s` (64t) -> `0.66 s` (165 str) / `2.99 s` (825 str) | `0 -> 1.56–3.64 GiB` VRAM | `276 struct/s` (`1.87M q/s`) | `411/411` (`0.000000` A/logE/deg) |
| [**`enzymm-fast`**](tools/enzymm-fast/README.md) | | **CPU** (EPYC AVX2 64t) | **299.7x** vs 1t · **20.5x** vs 64t | `392.49 s` (1t) / `26.81 s` (64t) -> `1.31 s` (165 str) | `n/r -> ~256 MB` RAM (`0.00 GiB` VRAM) | `126 struct/s` | `411/411` bit-exact |
| [**`plmc-cuda`**](tools/plmc-cuda/README.md) | [Code](https://github.com/debbiemarkslab/plmc) [Paper](https://www.nature.com/articles/nbt.3769) | **GPU** (H200 FP64 / FP32) | **321x / 491x** vs 1t · **67x / 102.5x** vs 16t | `177.7 s` (1t) / `37.1 s` (16t) -> `0.553 s` (FP64) / `0.362 s` (FP32) | `0 -> 0.5–2.0 GiB` VRAM (auto-chunked) | `1.81 / 2.76 MSA/s` | `159/159` top-L, byte-exact `.params` |
| [**`plmc-cuda`**](tools/plmc-cuda/README.md) | | **CPU** (Xeon AVX-512 64t) | **29.2x / 49.4x** vs 1t · **6.1x / 10.3x** vs 16t | `177.7 s` (1t) / `37.1 s` (16t) -> `6.08 s` (FP64) / `3.60 s` (FP32) | `n/r -> 0.25–2 GB` RAM (`0.00 GiB` VRAM) | `0.16 / 0.28 MSA/s` | `159/159` top-L, exact FP64 |
| [**`alphasurf-fast`**](tools/alphasurf-fast/README.md) | [Code](https://github.com/VictorGtn/AlphaSurf) [Paper](https://github.com/VictorGtn/AlphaSurf#readme) | **GPU** (H200 FP32, 163 cplx) | **32.6x** vs GPU · **36.4x** vs 12t CPU | `87.7 s` (GPU) / `97.9 s` (12t CPU) -> `2.69 s` (163 complexes) | `0.09 GiB` (6 mono) -> `2.86 GiB` VRAM (batched) | `60.7 cplx/s` | `23,423/23,423` (`100.00%` FP32) |
| [**`alphasurf-fast`**](tools/alphasurf-fast/README.md) | | **CPU** (Xeon AMX 32t / EPYC 64t) | **56.7–66.3x** (mono) · **27.5x** (cplx) | `97.9 s` -> `3.57 s` (163 cplx) · `0.81 s` (6 mono) -> `0.229 s` (96 mono) | `n/r -> 0.5–2 GB` RAM (`0.00 GiB` VRAM) | `419.3 mono/s` | `100.00%` `code64` (EPYC FP32) |
| [**`famsa-fast`**](tools/famsa-fast/README.md) | [Code](https://github.com/refresh-bio/FAMSA) [Paper](https://doi.org/10.1038/s41587-026-03095-3) | **GPU** (H200 CU13) | **6.89x** e2e · **42–348x** guide tree | `22.65 s` -> `3.29 s` (100k LRR, tree `15.84 s -> 0.376 s`) | `0 -> 0.28–0.35 GiB` VRAM (`O(N)`) | `30,421 seq/s` | `100.00%` bit-exact (`16/16` + `0.0` dist) |
| [**`famsa-fast`**](tools/famsa-fast/README.md) | | **CPU** (EPYC AVX2 32t) | **2.38–4.62x** e2e · **2.2–6.8x** tree | `22.65 s -> 9.54 s` (100k) · `9.29 s -> 2.56 s` (50k) · `2.29 s -> 0.50 s` (15k) | `O(N*L)` RAM (`0.00 GiB` VRAM) | `19.5k–30.2k seq/s` | `100.00%` bit-exact (`16/16` + `0.0` dist) |
| [**`ligandlift-fast`**](tools/ligandlift-fast/README.md) | [Code](https://github.com/kad-ecoli/mmCIF2BioLiP) [Paper](https://doi.org/10.1093/nar/gkad630) | **CPU** (`mmap` + 8t Kabsch) | **598.4x** batch · **167.1x** CLI · **46.1x** 3D | `2.47 s -> 4.13 ms` (100 q) · `344.5 ms -> 2.06 ms` (CLI) · `3.01 s -> 0.065 s` (120 3D) | DuckDB/Py -> `1.4 GB` zero-copy `mmap` (`0 GiB` VRAM) | `24,211 q/s` · `1,834 xfer/s` | `40/40` byte-exact + `6/6` `<4.4e-7` A |
| [**`grasp-fast`**](tools/grasp-fast/README.md) | [Code](https://github.com/tiwarylab/GrASP) [Paper](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698) | **GPU** (RTX 5090 CU13) | **140.3x** e2e · **391.7x** GNN | `88.12 s -> 0.63 s` (5 PDBs end-to-end) | `n/r -> 0.11 GiB` (`108 MiB`) VRAM | `7.96 pdb/s` · `701 graphs/s` | `r = 1.00000000` (`<=2.21e-6` GNN), `5/5` |
| [**`grasp-fast`**](tools/grasp-fast/README.md) | | **CPU** (AVX-512 4t) | **80.7x** e2e (`72.3x` 1t) | `88.12 s -> 1.09 s` (4t) / `1.22 s` (1t) (5 PDBs) | `n/r -> <256 MB` RAM (`0.00 GiB` VRAM) | `4.58 pdb/s` | `r = 1.00000000` (`<=2.33e-6` GNN), `5/5` |
| [**`allmetal3d-fast`**](tools/allmetal3d-fast/README.md) | [Code](https://lcbc-epfl.github.io/allmetal3d/) [Paper](https://doi.org/10.1101/2025.02.05.636627) | **GPU** (RTX 5090 FP32) | **13.9x** e2e | `168.98 s -> 12.14 s` (5 PDBs, 246 boxes) | `n/r -> 2.41 GiB` VRAM (zero cuFFT) | `30.1 boxes/s` | `r = 1.0000000` (`<2.4e-6` vox, `0.000` A) |
| [**`allmetal3d-fast`**](tools/allmetal3d-fast/README.md) | | **CPU** (AVX-512 8t FP32) | **56.6x** vs PyTorch CPU | Upstream CLI fails on CPU -> `1.19 boxes/s` native CPU | `n/r -> ~1 GB` RAM (`0.00 GiB` VRAM) | `1.19 boxes/s` | `r = 1.0000000` (`2.24e-7`) |
| [**`squidly-fast`**](tools/squidly-fast/README.md) | [Code](https://github.com/WRiegs/Squidly) [Paper](https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1) | **GPU** (RTX 5090 FP16) | **~53x** e2e · **4.1x** less VRAM | `132 s` (2 seqs A40) -> `4.79 s` (4 seqs, 1t heads) · `1.91 s` (100 seq ESM2) | `~25.0 GiB -> 6.16 GiB` VRAM (**-75%**) | `20,190 res/s` ESM2 · `431 res/s` e2e | `r = 0.99999985`, `4/4` exact calls |
| [**`squidly-fast`**](tools/squidly-fast/README.md) | | **CPU** (OpenBLAS 8t) | Runs on CPU-only nodes | `7.05 s` ESM2 + `0.059 s` 5-model heads (20-aa smoke) | `0.00 GiB` VRAM | CPU fallback | Exact FP32 path |
| [**`mafft-fast`**](tools/mafft-fast/README.md) | [Code](https://mafft.cbrc.jp/alignment/software/) [Paper](https://doi.org/10.1093/molbev/mst010) | **GPU** (H200 CU13/CU12) | **55–189x** pairwise DP · **4.6–4.7x** e2e (2c) | `7.88 s -> 0.044 s` (L-INS-i DP) · `9.09 s -> 0.048 s` (G-INS-i DP) · `11.0 s -> 0.142 s` (1k DP) | `0 -> 0.51 GiB` (`518 MiB`) VRAM | `663k pairs/s` DP | `100.00%` bit-exact (`25/25`) |
| [**`mafft-fast`**](tools/mafft-fast/README.md) | | **CPU** (EPYC AVX2 16t) | **2.8–5.3x** vs C 7.526 (**6.4–18.7x** vs rust-MAFFT) | `2.70 s -> 0.66 s` (adeno L-INS-i) · `3.08 s -> 0.70 s` (G-INS-i) · `0.32 s -> 0.06 s` (FFT-NS-2) | `287 MiB -> 2.0 MiB` (FFT-NS-2) · `56 MiB` (L-INS-i) | `367–4,033 seq/s` | `100.00%` bit-exact (`1t==32t`) |
| [**`muscle-fast`**](tools/muscle-fast/README.md) | [Code](https://github.com/rcedgar/muscle) [Paper](https://doi.org/10.1038/s41467-022-34630-w) | **GPU** (H200 CU13/CU12) | **150–763x** vs 1t · **17–88x** vs 16t | `61.83 s -> 0.70 s` (hemopexin_500) · `27.86 s -> 0.48 s` (adeno) · `57.10 s -> 4.35 s` (long500_200, 32t) | `866 MiB -> 380 MiB + 0.52 GiB` VRAM · `1.60 -> 0.55 GiB + 0.85 GiB` VRAM | `46–712 seq/s` | `100%` exact seqs (`5/7` MD5, `CU13==CU12==CPU`) |
| [**`muscle-fast`**](tools/muscle-fast/README.md) | | **CPU** (EPYC AVX2 16t) | **3.5–5.9x** vs MUSCLE 5.3 | `61.83 s -> 11.42 s` (hemopexin_500) · `27.86 s -> 5.38 s` (adeno) · `20.34 s -> 5.71 s` (long500_100) | `866 MiB -> 688 MiB` (hemopexin_500) · `1.60 -> 1.54 GiB` (long500_200) | `44–45 seq/s` | `100%` exact seqs (`1t==8t==16t==32t==GPU`) |

---

## Original Tools, Authors, and Papers

All scientific credit is due to the original authors of these tools 🙏 — please cite their papers and respect their upstream licenses:

| `fastbio` Tool | Original Tool & Repo | Original Authors | Paper / Citation | Upstream License |
| :--- | :--- | :--- | :--- | :--- |
| [**`slae-fast`**](tools/slae-fast/README.md) | [SLAE](https://github.com/ProteinDesignLab/SLAE) | Yilin Chen et al. (ProteinDesignLab) | [bioRxiv 2025 (`10.1101/2025.10.03.680398`)](https://www.biorxiv.org/content/10.1101/2025.10.03.680398v1) | Apache-2.0 |
| [**`catapro-fast`**](tools/catapro-fast/README.md) | [CataPro](https://github.com/zchwang/CataPro) + [ProtT5-XL](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc) + [MolT5](https://huggingface.co/laituan245/molt5-base-smiles2caption) | Zechen Wang et al. (Shandong Univ.); Elnaggar et al. (Rostlab); Edwards et al. | [*Nature Communications* 2025 (`10.1038/s41467-025-58038-4`)](https://doi.org/10.1038/s41467-025-58038-4) | Upstream |
| [**`enzymm-fast`**](tools/enzymm-fast/README.md) | [EnzyMM 0.3.1](https://github.com/RayHackett/enzymm) + [M-CSA](https://www.ebi.ac.uk/thornton-srv/m-csa/) | Raymund E. Hackett (LUMC) & M-CSA / Jess authors | [bioRxiv 2026 (`10.64898/2026.02.10.705182`)](https://doi.org/10.64898/2026.02.10.705182) | MIT |
| [**`plmc-cuda`**](tools/plmc-cuda/README.md) | [PLMC](https://github.com/debbiemarkslab/plmc) | Thomas A. Hopf, John B. Ingraham, Frank J. Poelwijk, Charlotta P. Schärfe, Michael Springer, Chris Sander & Debora S. Marks (Marks Lab) | [*Nature Biotechnology* 2017 (`nbt.3769`)](https://www.nature.com/articles/nbt.3769) | MIT |
| [**`alphasurf-fast`**](tools/alphasurf-fast/README.md) | [AlphaSurf](https://github.com/VictorGtn/AlphaSurf) (on [AtomSurf](https://github.com/Vincentx15/atomsurf)) | Victor Gertner, Frédéric Cazals & Vincent Mallet (AtomSurf: Mallet, Attaiki, Miao, Correia & Ovsjanikov) | [AlphaSurf (ICLR / OpenReview)](https://github.com/VictorGtn/AlphaSurf) | MIT |
| [**`famsa-fast`**](tools/famsa-fast/README.md) | [FAMSA 2 (v2.5.2)](https://github.com/refresh-bio/FAMSA) | Adam Gudyś, Andrzej Zieleziński, Cedric Notredame, Agnieszka Debudaj-Grabysz & Sebastian Deorowicz (REFRESH) | [*Nature Biotechnology* 2026](https://doi.org/10.1038/s41587-026-03095-3) · [*Sci. Rep.* 2016](https://www.nature.com/articles/srep33964) | GPL-3.0 |
| [**`ligandlift-fast`**](tools/ligandlift-fast/README.md) | [BioLiP2 / mmCIF2BioLiP](https://github.com/kad-ecoli/mmCIF2BioLiP) & LigandLift | Chengxin Zhang, Lydia Freddolino & Yang Zhang (Zhang-Freddolino Lab) & LigandLift authors | [*Nucleic Acids Research* 2024 (`gkad630`)](https://doi.org/10.1093/nar/gkad630) | BSD-2-Clause |
| [**`grasp-fast`**](tools/grasp-fast/README.md) | [GrASP](https://github.com/tiwarylab/GrASP) | Zachary Smith, Pratyush Tiwary et al. (Tiwary Research Group, UMD) | [*JCIM* 2024 (`10.1021/acs.jcim.3c01698`)](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698) | Upstream |
| [**`allmetal3d-fast`**](tools/allmetal3d-fast/README.md) | [AllMetal3D & Water3D](https://lcbc-epfl.github.io/allmetal3d/) | Simon L. Dürr & Ursula Rothlisberger (LCBC, EPFL) | [bioRxiv 2025 (`10.1101/2025.02.05.636627`)](https://doi.org/10.1101/2025.02.05.636627) | MIT |
| [**`squidly-fast`**](tools/squidly-fast/README.md) | [Squidly 3B](https://github.com/WRiegs/Squidly) + [ESM-2](https://github.com/facebookresearch/esm) | WRiegs et al. (Squidly) & Zeming Lin et al. (Meta FAIR, ESM-2) | [Squidly bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1) · [ESM-2 *Science* 2023](https://www.science.org/doi/10.1126/science.ade2574) | MIT |
| [**`mafft-fast`**](tools/mafft-fast/README.md) | [MAFFT 7.526](https://mafft.cbrc.jp/alignment/software/) + [rust-MAFFT](https://github.com/luksgrin/rust-MAFFT) | Kazutaka Katoh, Daron M. Standley et al. (MAFFT); Lucas Goiriz (`luksgrin`, rust-MAFFT) | [*Mol. Biol. Evol.* 2013 (`10.1093/molbev/mst010`)](https://doi.org/10.1093/molbev/mst010) | BSD-3-Clause & MIT |
| [**`muscle-fast`**](tools/muscle-fast/README.md) | [MUSCLE 5](https://github.com/rcedgar/muscle) (v5.3) | Robert C. Edgar | [*Nature Communications* 2022 (`10.1038/s41467-022-34630-w`)](https://doi.org/10.1038/s41467-022-34630-w) | GPL-3.0 |

---

## Quick Start

### 1. Build Everything (`fastbio` CLI + All 11 Tools)

```bash
./scripts/build_all.sh
```

Binaries and CUDA shared libraries are placed under `dist/bin/`. Each tool can also be built standalone inside `tools/<tool>/` with `cargo build --release`.

### 2. Inspect Hardware, Catalog, and Benchmarks

```bash
./dist/bin/fastbio list            # List all 11 tools
./dist/bin/fastbio bench           # Print full benchmark table
./dist/bin/fastbio info            # Show detected CPU SIMD ISAs and NVIDIA GPUs
./dist/bin/fastbio doctor          # Verify toolchain and shared library health
```

### 3. Run Directly or Use Drop-In Upstream CLI Wrappers

```bash
# Unified fastbio launcher (zero-overhead exec)
./dist/bin/fastbio enzymm -i protein.pdb -o matches.tsv
./dist/bin/fastbio plmc -le 16.0 -lh 0.01 -m 100 -g -c out.ec msa.a3m
./dist/bin/fastbio famsa -v input.fasta output.aln
./dist/bin/fastbio alphasurf encode --precision fp32 --out ./out structures/
```

Drop-in compatibility wrappers matching the **exact upstream command-line flags** of `catapro` (`-inp_fpath`/`-out_fpath`), `allmetal3d` (`-i`/`-a`/`-m`/`-o`), `squidly` (`squidly run <fasta> <model> [out] [name]`), `ligandlift` (`--db`), `enzymm`, `plmc`, `famsa`, `mafft`, and `muscle` live in [`wrappers/`](wrappers/README.md).

---

## Core Design Principles

1. **Zero-Python, Zero-External-Link Binaries:** Every CLI links only `libc`, `libm`, and `libgcc_s`. No Conda, PyTorch, SciPy, Qhull, RDKit, or DuckDB runtime required.
2. **Automatic GPU-to-CPU Fallback (`--device auto`):** Each GPU-enabled tool loads its CUDA 13 or CUDA 12 backend (`sm_75..sm_120`) at runtime via `dlopen` and falls back automatically to multithreaded CPU SIMD (`AMX-BF16 -> AVX-512 -> AVX2 -> scalar`) when no GPU is visible.
3. **Strict Numerical Parity First:** Every rewrite is verified against its unmodified upstream reference on public datasets, with a strict FP32/FP64 or bit-exact mode available on every tool.
4. **No Redistributed Weights:** Model checkpoints and databases are exported locally from their official upstream releases using each tool's `tools/export_weights.py` or `--build-pack`. See [NOTICE.md](NOTICE.md).

---

## Verification

```bash
# Run unit tests for the CLI and all 11 tools
(cd cli && cargo test)
for dir in tools/*; do
  (cd "$dir" && cargo test)
done

# Run zero-leak public hygiene gate
./scripts/check_public_hygiene.sh
```

## License

Rewrite code in this repository is licensed under the [MIT License](LICENSE). Upstream models, algorithms, datasets, and weights remain subject to their original licenses; see [NOTICE.md](NOTICE.md).
