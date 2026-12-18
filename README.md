# fastbio

> **All credit belongs to the original authors 🙏**
> `fastbio` is provided purely for **convenience and runtime speed**. Every algorithm, model architecture, trained checkpoint, database, and scientific breakthrough accelerated here was created by the amazing original authors and research groups credited below — **thank you** for building and sharing these open-science tools with the community! Please cite the original papers and follow each upstream project's license whenever you use these tools.

**AI-accelerated native Rust, C, and CUDA rewrites of widely used bioinformatics and protein ML tools.**

Every tool in `fastbio` compiles to a single zero-dependency native binary (`ldd` links only `libc`, `libm`, and `libgcc_s`). Each tool automatically uses an NVIDIA GPU when available (`--device auto`, dynamically loading CUDA 13 or CUDA 12 via `dlopen`) and falls back seamlessly to multithreaded CPU SIMD (`AMX-BF16`, `AVX-512`, `AVX2`) on CPU-only machines.

---

## Overview of All 14 Tools (GPU and CPU Modes)

<sub>All figures are head-to-head parity benchmarks against the unmodified upstream reference (`thr` = CPU threads; `n/r` = upstream host RAM not separately recorded). Click any tool name for full multi-hardware tables.</sub>

<table>
  <thead>
    <tr>
      <th><sub>Tool</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/slae-fast/README.md">slae-fast</a></b><br><sub><a href="https://github.com/ProteinDesignLab/SLAE">Code</a> · <a href="https://www.biorxiv.org/content/10.1101/2025.10.03.680398v1">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>7.7–8.1×</b> GPU · <b>456–1,005×</b> CPU</sub></td>
      <td><sub>2.42s → <b>1.27–1.33s</b> (56 PDB)</sub></td>
      <td><sub>32.4+G → <b>0.64G</b> VRAM (50× less)</sub></td>
      <td><sub>100% code64 (FP16)</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>32–67×</b> CPU (15.8× FP32)</sub></td>
      <td><sub>12.4s (3) → <b>2.00s</b> (6 AFDB)</sub></td>
      <td><sub>n/r → <b>~256M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100% code64 (FP32)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/catapro-fast/README.md">catapro-fast</a></b><br><sub><a href="https://github.com/zchwang/CataPro">Code</a> · <a href="https://doi.org/10.1038/s41467-025-58038-4">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>88.4×</b> GPU · <b>461–3,537×</b> CPU</sub></td>
      <td><sub>58.7s → <b>0.84s</b> (256 pairs)</sub></td>
      <td><sub>5.10G → <b>3.55G</b> VRAM (−30%)</sub></td>
      <td><sub>r = 0.99999996</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>7.3–56×</b> CPU (1.8× Ref GPU)</sub></td>
      <td><sub>5.97s (5) → <b>10.5s</b> (64 pairs)</sub></td>
      <td><sub>n/r → <b>~4G</b> RAM (0 VRAM)</sub></td>
      <td><sub>r = 1.000000 (FP32)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/enzymm-fast/README.md">enzymm-fast</a></b><br><sub><a href="https://github.com/RayHackett/enzymm">Code</a> · <a href="https://doi.org/10.64898/2026.02.10.705182">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>656×</b> (1 thr) · <b>44.9×</b> (64 thr)</sub></td>
      <td><sub>392s / 26.8s → <b>0.66s</b> (165 PDB)</sub></td>
      <td><sub>0 → <b>1.56G</b> VRAM</sub></td>
      <td><sub>411/411 bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>300×</b> (1 thr) · <b>20.5×</b> (64 thr)</sub></td>
      <td><sub>392s / 26.8s → <b>1.31s</b> (64 thr)</sub></td>
      <td><sub>n/r → <b>~256M</b> RAM (0 VRAM)</sub></td>
      <td><sub>411/411 bit-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/plmc-cuda/README.md">plmc-cuda</a></b><br><sub><a href="https://github.com/debbiemarkslab/plmc">Code</a> · <a href="https://www.nature.com/articles/nbt.3769">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>321–491×</b> (1 thr) · <b>67–102×</b> (16 thr)</sub></td>
      <td><sub>178s / 37.1s → <b>0.55s</b> (FP64)</sub></td>
      <td><sub>0 → <b>0.5–2.0G</b> VRAM</sub></td>
      <td><sub>159/159, byte-exact</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>29–49×</b> (1 thr) · <b>6.1–10.3×</b> (16 thr)</sub></td>
      <td><sub>178s / 37.1s → <b>6.08s</b> (64 thr)</sub></td>
      <td><sub>n/r → <b>0.25–2G</b> RAM (0 VRAM)</sub></td>
      <td><sub>159/159, exact FP64</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/alphasurf-fast/README.md">alphasurf-fast</a></b><br><sub><a href="https://github.com/VictorGtn/AlphaSurf">Code</a> · <a href="https://github.com/VictorGtn/AlphaSurf#readme">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>32.6×</b> GPU · <b>36.4×</b> (12 thr)</sub></td>
      <td><sub>87.7s → <b>2.69s</b> (163 cplx)</sub></td>
      <td><sub>0.09G → <b>2.86G</b> VRAM (batch)</sub></td>
      <td><sub>23,423/23,423 exact</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>57–66×</b> mono · <b>27.5×</b> cplx</sub></td>
      <td><sub>97.9s → <b>3.57s</b> (32 thr)</sub></td>
      <td><sub>n/r → <b>0.5–2G</b> RAM (0 VRAM)</sub></td>
      <td><sub>100% code64 (FP32)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/famsa-fast/README.md">famsa-fast</a></b><br><sub><a href="https://github.com/refresh-bio/FAMSA">Code</a> · <a href="https://doi.org/10.1038/s41587-026-03095-3">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>6.89×</b> e2e · <b>42–348×</b> tree</sub></td>
      <td><sub>22.7s → <b>3.29s</b> (100k LRR)</sub></td>
      <td><sub>0 → <b>0.34G</b> VRAM (O(N))</sub></td>
      <td><sub>16/16 bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>2.4–4.6×</b> e2e (32 thr)</sub></td>
      <td><sub>22.7s → <b>9.54s</b> (100k) · 2.29→<b>0.50s</b></sub></td>
      <td><sub>O(N·L) RAM (0 VRAM)</sub></td>
      <td><sub>16/16 bit-exact</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/ligandlift-fast/README.md">ligandlift-fast</a></b><br><sub><a href="https://github.com/kad-ecoli/mmCIF2BioLiP">Code</a> · <a href="https://doi.org/10.1093/nar/gkad630">Paper</a></sub></td>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>598×</b> batch · <b>167×</b> CLI · <b>46×</b> 3D</sub></td>
      <td><sub>2.47s → <b>4.13ms</b> (100 q)</sub></td>
      <td><sub>DuckDB → <b>1.4G</b> mmap (0 VRAM)</sub></td>
      <td><sub>40/40 byte-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/grasp-fast/README.md">grasp-fast</a></b><br><sub><a href="https://github.com/tiwarylab/GrASP">Code</a> · <a href="https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>140×</b> e2e · <b>392×</b> GNN</sub></td>
      <td><sub>88.1s → <b>0.63s</b> (5 PDB)</sub></td>
      <td><sub>n/r → <b>0.11G</b> VRAM (108M)</sub></td>
      <td><sub>r = 1.0000, 5/5</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>80.7×</b> (4 thr) · <b>72.3×</b> (1 thr)</sub></td>
      <td><sub>88.1s → <b>1.09s</b> (4 thr)</sub></td>
      <td><sub>n/r → <b>&lt;256M</b> RAM (0 VRAM)</sub></td>
      <td><sub>r = 1.0000, 5/5</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/allmetal3d-fast/README.md">allmetal3d-fast</a></b><br><sub><a href="https://lcbc-epfl.github.io/allmetal3d/">Code</a> · <a href="https://doi.org/10.1101/2025.02.05.636627">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>13.9×</b> e2e (RTX 5090)</sub></td>
      <td><sub>169s → <b>12.1s</b> (5 PDB, 246 box)</sub></td>
      <td><sub>n/r → <b>2.41G</b> VRAM (no cuFFT)</sub></td>
      <td><sub>r = 1.0000 (&lt;2.4e-6)</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>56.6×</b> vs PyTorch CPU</sub></td>
      <td><sub>Upstream fails → <b>1.19 box/s</b></sub></td>
      <td><sub>n/r → <b>~1G</b> RAM (0 VRAM)</sub></td>
      <td><sub>r = 1.0000 (2.2e-7)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/squidly-fast/README.md">squidly-fast</a></b><br><sub><a href="https://github.com/WRiegs/Squidly">Code</a> · <a href="https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>~53×</b> e2e · <b>4.1×</b> less VRAM</sub></td>
      <td><sub>132s (2) → <b>4.79s</b> (4 seq)</sub></td>
      <td><sub>~25G → <b>6.16G</b> VRAM (−75%)</sub></td>
      <td><sub>r = 0.99999985, 4/4</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub>CPU fallback (8 thr)</sub></td>
      <td><sub><b>7.05s</b> ESM2 + 0.06s heads</sub></td>
      <td><sub>0 VRAM (OpenBLAS)</sub></td>
      <td><sub>Exact FP32 path</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/mafft-fast/README.md">mafft-fast</a></b><br><sub><a href="https://mafft.cbrc.jp/alignment/software/">Code</a> · <a href="https://doi.org/10.1093/molbev/mst010">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>77–189×</b> DP · <b>4.6×</b> e2e</sub></td>
      <td><sub>7.88s → <b>0.044s</b> (L-INS-i DP)</sub></td>
      <td><sub>0 → <b>0.51G</b> VRAM (518M)</sub></td>
      <td><sub>25/25 bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>2.8–5.3×</b> vs C MAFFT (16 thr)</sub></td>
      <td><sub>2.70s → <b>0.66s</b> (adeno L)</sub></td>
      <td><sub>287M → <b>2.0M</b> (FFT-NS-2)</sub></td>
      <td><sub>25/25 bit-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/muscle-fast/README.md">muscle-fast</a></b><br><sub><a href="https://github.com/rcedgar/muscle">Code</a> · <a href="https://doi.org/10.1038/s41467-022-34630-w">Paper</a></sub></td>
      <td><sub><b>GPU</b></sub></td>
      <td><sub><b>150–763×</b> (1 thr) · <b>17–88×</b> (16 thr)</sub></td>
      <td><sub>61.8s → <b>0.70s</b> (hemo 500)</sub></td>
      <td><sub>866M → <b>380M</b> + 0.52G VRAM</sub></td>
      <td><sub>100% exact (5/7 MD5)</sub></td>
    </tr>
    <tr>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>3.5–5.9×</b> vs MUSCLE 5.3</sub></td>
      <td><sub>61.8s → <b>11.4s</b> (16 thr)</sub></td>
      <td><sub>866M → <b>688M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100% exact (1=32 thr)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/fieldtools-fast/README.md">fieldtools-fast</a></b><br><sub><a href="https://github.com/dali-lab/FieldTools">Code</a> · <a href="https://doi.org/10.1021/acs.jcim.4c02116">Paper</a></sub></td>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>285–365×</b> vs Python</sub></td>
      <td><sub>14.20s → <b>0.04s</b> (43.6k atoms, 10f)</sub></td>
      <td><sub>108–193M → <b>18–19M</b> RAM (0 VRAM)</sub></td>
      <td><sub>max_abs 3.06e-12 (FP64)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/gemme-fast/README.md">gemme-fast</a></b><br><sub><a href="http://www.lcqb.upmc.fr/GEMME/">Code</a> · <a href="https://doi.org/10.1093/molbev/msz179">Paper</a></sub></td>
      <td><sub><b>CPU</b></sub></td>
      <td><sub><b>186–798×</b> vs R/Python</sub></td>
      <td><sub>16.77s → <b>0.03–0.09s</b> (14.8k seq)</sub></td>
      <td><sub>367M → <b>6.0M</b> RAM (61× less)</sub></td>
      <td><sub>max_abs 5.33e-15 (FP64)</sub></td>
    </tr>
  </tbody>
</table>

---

## Install a Single Tool (One-Liner)

Install **any single tool** directly from the command line without cloning or building all of `fastbio`:

```bash
# Install one tool into ~/.local/bin (downloads prebuilt Linux x86_64 binary + CUDA libs + drop-in alias)
curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- famsa

# Install several tools at once or into a custom prefix
curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- --prefix /opt/fastbio mafft muscle enzymm

# Build a single tool from source (uses git sparse-checkout — downloads ONLY tools/<tool>/, not all of fastbio)
curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- --source famsa

# List all installable tool names
curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- --list
```

Every single-tool tarball includes the zero-dependency binary, dual CUDA 13/12 `.so` libraries (`dlopen`, automatic CPU fallback if no GPU), and the drop-in upstream CLI wrapper (e.g., `famsa`, `mafft`, `muscle`, `enzymm`, `plmc`). Pass `--no-wrapper` to skip installing the short upstream alias, or `--cpu-only` when building with `--source`.

---

## Original Tools, Authors, and Papers

All scientific credit is due to the original authors of these tools 🙏 — please cite their papers and respect their upstream licenses:

| Tool | Original Authors | Links & License |
| :--- | :--- | :--- |
| [**`slae-fast`**](tools/slae-fast/README.md) | Yilin Chen et al. (ProteinDesignLab) | [Code](https://github.com/ProteinDesignLab/SLAE) · [Paper](https://www.biorxiv.org/content/10.1101/2025.10.03.680398v1) · Apache-2.0 |
| [**`catapro-fast`**](tools/catapro-fast/README.md) | Zechen Wang et al. (Shandong Univ.); Elnaggar et al. (Rostlab); Edwards et al. | [Code](https://github.com/zchwang/CataPro) · [Paper](https://doi.org/10.1038/s41467-025-58038-4) · [ProtT5](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc) · [MolT5](https://huggingface.co/laituan245/molt5-base-smiles2caption) |
| [**`enzymm-fast`**](tools/enzymm-fast/README.md) | Raymund E. Hackett (LUMC) & M-CSA / Jess authors | [Code](https://github.com/RayHackett/enzymm) · [Paper](https://doi.org/10.64898/2026.02.10.705182) · [M-CSA](https://www.ebi.ac.uk/thornton-srv/m-csa/) · MIT |
| [**`plmc-cuda`**](tools/plmc-cuda/README.md) | T. Hopf, J. Ingraham, F. Poelwijk, C. Schärfe, M. Springer, C. Sander & D. Marks (Marks Lab) | [Code](https://github.com/debbiemarkslab/plmc) · [Paper](https://www.nature.com/articles/nbt.3769) · MIT |
| [**`alphasurf-fast`**](tools/alphasurf-fast/README.md) | Victor Gertner, Frédéric Cazals & Vincent Mallet (on AtomSurf: Mallet, Attaiki, Miao, Correia & Ovsjanikov) | [Code](https://github.com/VictorGtn/AlphaSurf) · [AtomSurf](https://github.com/Vincentx15/atomsurf) · MIT |
| [**`famsa-fast`**](tools/famsa-fast/README.md) | Adam Gudyś, Andrzej Zieleziński, Cedric Notredame, Agnieszka Debudaj-Grabysz & Sebastian Deorowicz (REFRESH) | [Code](https://github.com/refresh-bio/FAMSA) · [FAMSA 2](https://doi.org/10.1038/s41587-026-03095-3) · [FAMSA](https://www.nature.com/articles/srep33964) · GPL-3.0 |
| [**`ligandlift-fast`**](tools/ligandlift-fast/README.md) | Chengxin Zhang, Lydia Freddolino & Yang Zhang (Zhang-Freddolino Lab) & LigandLift authors | [Code](https://github.com/kad-ecoli/mmCIF2BioLiP) · [Paper](https://doi.org/10.1093/nar/gkad630) · BSD-2-Clause |
| [**`grasp-fast`**](tools/grasp-fast/README.md) | Zachary Smith, Pratyush Tiwary et al. (Tiwary Research Group, UMD) | [Code](https://github.com/tiwarylab/GrASP) · [Paper](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698) |
| [**`allmetal3d-fast`**](tools/allmetal3d-fast/README.md) | Simon L. Dürr & Ursula Rothlisberger (LCBC, EPFL) | [Code](https://lcbc-epfl.github.io/allmetal3d/) · [Paper](https://doi.org/10.1101/2025.02.05.636627) · MIT |
| [**`squidly-fast`**](tools/squidly-fast/README.md) | WRiegs et al. (Squidly) & Zeming Lin et al. (Meta FAIR, ESM-2) | [Code](https://github.com/WRiegs/Squidly) · [Paper](https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1) · [ESM-2](https://www.science.org/doi/10.1126/science.ade2574) · MIT |
| [**`mafft-fast`**](tools/mafft-fast/README.md) | Kazutaka Katoh, Daron M. Standley et al. (MAFFT); Lucas Goiriz (`luksgrin`, rust-MAFFT) | [MAFFT](https://mafft.cbrc.jp/alignment/software/) · [rust-MAFFT](https://github.com/luksgrin/rust-MAFFT) · [Paper](https://doi.org/10.1093/molbev/mst010) · BSD-3 & MIT |
| [**`muscle-fast`**](tools/muscle-fast/README.md) | Robert C. Edgar | [Code](https://github.com/rcedgar/muscle) · [Paper](https://doi.org/10.1038/s41467-022-34630-w) · GPL-3.0 |

---

## Build the Full Suite (`fastbio` CLI + All 12 Tools)

```bash
./scripts/build_all.sh
./dist/bin/fastbio list     # List all 12 tools
./dist/bin/fastbio bench    # Print benchmark table
./dist/bin/fastbio info     # Inspect local CPU SIMD ISAs & NVIDIA GPUs
./dist/bin/fastbio doctor   # Verify toolchain and shared library health
```

Drop-in compatibility wrappers matching the exact upstream flags live in [`wrappers/`](wrappers/README.md).

## Core Design Principles

1. **Zero-Python, Zero-External-Link Binaries:** Every CLI links only `libc`, `libm`, and `libgcc_s`.
2. **Automatic GPU-to-CPU Fallback (`--device auto`):** Loads CUDA 13 or CUDA 12 (`sm_75..sm_120`) via `dlopen` when a GPU is present and falls back to multithreaded CPU SIMD (`AMX-BF16 → AVX-512 → AVX2`) on CPU-only nodes.
3. **Strict Numerical Parity First:** Verified head-to-head against unmodified upstream references on public datasets.
4. **No Redistributed Weights:** Export checkpoints locally from upstream sources via each tool's `tools/export_weights.py` or `--build-pack`. See [NOTICE.md](NOTICE.md).

## Verification & License

```bash
(cd cli && cargo test)
for dir in tools/*; do (cd "$dir" && cargo test); done
./scripts/check_public_hygiene.sh
```

Rewrite code is licensed under the [MIT License](LICENSE) unless noted otherwise inside a tool directory (e.g., GPL-3.0 for `famsa-fast`/`muscle-fast`, MIT & BSD-3-Clause for `mafft-fast`). Upstream models, algorithms, and weights remain subject to their original licenses; see [NOTICE.md](NOTICE.md).
