# fastbio

**AI-accelerated native Rust, C, and CUDA rewrites of widely used bioinformatics and protein ML tools.**

Every tool in `fastbio` replaces a slow Python, PyTorch, or legacy C++ pipeline with a single zero-dependency native binary (`ldd` links only `libc`, `libm`, and `libgcc_s`). Each tool automatically uses an NVIDIA GPU when available (`--device auto`, dynamically loading CUDA 13 or CUDA 12 via `dlopen`) and falls back seamlessly to multithreaded CPU SIMD (`AMX-BF16`, `AVX-512`, `AVX2`) on CPU-only machines.

---

## Overview of All 10 Tools (GPU and CPU Modes)

Every runtime, speedup, and memory figure below comes directly from head-to-head parity benchmarks against the unmodified upstream reference tool. GPU and CPU modes are listed on separate lines wherever both are benchmarked. (`n/r` = upstream host RAM not separately recorded in the benchmark receipt.)

| Tool | Mode | Speedup | Time (Before -> After) | Memory / VRAM (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [**`slae-fast`**](tools/slae-fast/README.md) | **GPU** (H200 FP16/BF16) | **7.7–8.1x** vs GPU · **456–1,005x** vs CPU | `12.43 s` (3 PDB CPU) / `2.42 s` (10 PDB GPU) -> `1.27–1.33 s` (56 PDBs) | `32.4+ GB -> 0.64 GB` VRAM (**50x less**) | `37.4k–39.4k res/s` | `100.00%` `code64` (FP16) |
| [**`slae-fast`**](tools/slae-fast/README.md) | **CPU** (Xeon AMX 64t) | **32–67x** vs CPU (`15.8x` FP32) | `12.43 s` (3 PDB) -> `18.94 s` (56 PDBs) / `2.00 s` (6 AFDB FP32) | `n/r -> ~256 MB` RAM (`0.00 GB` VRAM) | `2,639 res/s` (AMX) | `100.00%` `code64` (FP32) |
| [**`catapro-fast`**](tools/catapro-fast/README.md) | **GPU** (H200 FP16) | **88.4x** vs GPU · **461–3,537x** vs CPU | `58.73 s` (256 pairs) -> `2.66 s` (1,024 pairs) / `0.84 s` (256 0-cache) | `5.10 GB -> 3.55 GB` VRAM (**-30%**) | `385.5 pairs/s` | `r = 0.99999996` (`r = 1.00000000` FP32) |
| [**`catapro-fast`**](tools/catapro-fast/README.md) | **CPU** (Xeon AMX 32t) | **7.3–56x** vs CPU (**1.8x** vs Ref H200) | `5.97 s` (5 pairs) -> `10.52 s` (64 pairs) | `n/r -> ~4 GB` RAM (`0.00 GB` VRAM) | `6.1 pairs/s` | `r = 0.99999938` (`r = 1.00000000` FP32) |
| [**`enzymm-fast`**](tools/enzymm-fast/README.md) | **GPU** (H200 CU13) | **655.6x** vs 1t · **44.9x** vs 64t | `392.49 s` (1t) / `26.81 s` (64t) -> `0.66 s` (165 str) / `2.99 s` (825 str) | `0 -> 1.56–3.64 GiB` VRAM | `276 struct/s` (`1.87M q/s`) | `411/411` (`0.000000` A/logE/deg) |
| [**`enzymm-fast`**](tools/enzymm-fast/README.md) | **CPU** (EPYC AVX2 64t) | **299.7x** vs 1t · **20.5x** vs 64t | `392.49 s` (1t) / `26.81 s` (64t) -> `1.31 s` (165 str) | `n/r -> ~256 MB` RAM (`0.00 GiB` VRAM) | `126 struct/s` | `411/411` bit-exact |
| [**`plmc-cuda`**](tools/plmc-cuda/README.md) | **GPU** (H200 FP64 / FP32) | **321x / 491x** vs 1t · **67x / 102.5x** vs 16t | `177.7 s` (1t) / `37.1 s` (16t) -> `0.553 s` (FP64) / `0.362 s` (FP32) | `0 -> 0.5–2.0 GiB` VRAM (auto-chunked) | `1.81 / 2.76 MSA/s` | `159/159` top-L, byte-exact `.params` |
| [**`plmc-cuda`**](tools/plmc-cuda/README.md) | **CPU** (Xeon AVX-512 64t) | **29.2x / 49.4x** vs 1t · **6.1x / 10.3x** vs 16t | `177.7 s` (1t) / `37.1 s` (16t) -> `6.08 s` (FP64) / `3.60 s` (FP32) | `n/r -> 0.25–2 GB` RAM (`0.00 GiB` VRAM) | `0.16 / 0.28 MSA/s` | `159/159` top-L, exact FP64 |
| [**`alphasurf-fast`**](tools/alphasurf-fast/README.md) | **GPU** (H200 FP32, 163 cplx) | **32.6x** vs GPU · **36.4x** vs 12t CPU | `87.7 s` (GPU) / `97.9 s` (12t CPU) -> `2.69 s` (163 complexes) | `0.09 GiB` (6 mono) -> `2.86 GiB` VRAM (batched) | `60.7 cplx/s` | `23,423/23,423` (`100.00%` FP32) |
| [**`alphasurf-fast`**](tools/alphasurf-fast/README.md) | **CPU** (Xeon AMX 32t / EPYC 64t) | **56.7–66.3x** (mono) · **27.5x** (cplx) | `97.9 s` -> `3.57 s` (163 cplx) · `0.81 s` (6 mono) -> `0.229 s` (96 mono) | `n/r -> 0.5–2 GB` RAM (`0.00 GiB` VRAM) | `419.3 mono/s` | `100.00%` `code64` (EPYC FP32) |
| [**`famsa-fast`**](tools/famsa-fast/README.md) | **GPU** (H200 CU13) | **6.89x** e2e · **42–348x** guide tree | `22.65 s` -> `3.29 s` (100k LRR, tree `15.84 s -> 0.376 s`) | `0 -> 0.28–0.35 GiB` VRAM (`O(N)`) | `30,421 seq/s` | `100.00%` bit-exact (`16/16` + `0.0` dist) |
| [**`famsa-fast`**](tools/famsa-fast/README.md) | **CPU** (EPYC AVX2 32t) | **2.38–4.62x** e2e · **2.2–6.8x** tree | `22.65 s -> 9.54 s` (100k) · `9.29 s -> 2.56 s` (50k) · `2.29 s -> 0.50 s` (15k) | `O(N*L)` RAM (`0.00 GiB` VRAM) | `19.5k–30.2k seq/s` | `100.00%` bit-exact (`16/16` + `0.0` dist) |
| [**`ligandlift-fast`**](tools/ligandlift-fast/README.md) | **CPU** (`mmap` + 8t Kabsch) | **598.4x** batch · **167.1x** CLI · **46.1x** 3D | `2.47 s -> 4.13 ms` (100 q) · `344.5 ms -> 2.06 ms` (CLI) · `3.01 s -> 0.065 s` (120 3D) | DuckDB/Py -> `1.4 GB` zero-copy `mmap` (`0 GiB` VRAM) | `24,211 q/s` · `1,834 xfer/s` | `40/40` byte-exact + `6/6` `<4.4e-7` A |
| [**`grasp-fast`**](tools/grasp-fast/README.md) | **GPU** (RTX 5090 CU13) | **140.3x** e2e · **391.7x** GNN | `88.12 s -> 0.63 s` (5 PDBs end-to-end) | `n/r -> 0.11 GiB` (`108 MiB`) VRAM | `7.96 pdb/s` · `701 graphs/s` | `r = 1.00000000` (`<=2.21e-6` GNN), `5/5` |
| [**`grasp-fast`**](tools/grasp-fast/README.md) | **CPU** (AVX-512 4t) | **80.7x** e2e (`72.3x` 1t) | `88.12 s -> 1.09 s` (4t) / `1.22 s` (1t) (5 PDBs) | `n/r -> <256 MB` RAM (`0.00 GiB` VRAM) | `4.58 pdb/s` | `r = 1.00000000` (`<=2.33e-6` GNN), `5/5` |
| [**`allmetal3d-fast`**](tools/allmetal3d-fast/README.md) | **GPU** (RTX 5090 FP32) | **13.9x** e2e | `168.98 s -> 12.14 s` (5 PDBs, 246 boxes) | `n/r -> 2.41 GiB` VRAM (zero cuFFT) | `30.1 boxes/s` | `r = 1.0000000` (`<2.4e-6` vox, `0.000` A) |
| [**`allmetal3d-fast`**](tools/allmetal3d-fast/README.md) | **CPU** (AVX-512 8t FP32) | **56.6x** vs PyTorch CPU | Upstream CLI fails on CPU -> `1.19 boxes/s` native CPU | `n/r -> ~1 GB` RAM (`0.00 GiB` VRAM) | `1.19 boxes/s` | `r = 1.0000000` (`2.24e-7`) |
| [**`squidly-fast`**](tools/squidly-fast/README.md) | **GPU** (RTX 5090 FP16) | **~53x** e2e · **4.1x** less VRAM | `132 s` (2 seqs A40) -> `4.79 s` (4 seqs, 1t heads) · `1.91 s` (100 seq ESM2) | `~25.0 GiB -> 6.16 GiB` VRAM (**-75%**) | `20,190 res/s` ESM2 · `431 res/s` e2e | `r = 0.99999985`, `4/4` exact calls |
| [**`squidly-fast`**](tools/squidly-fast/README.md) | **CPU** (OpenBLAS 8t) | Runs on CPU-only nodes | `7.05 s` ESM2 + `0.059 s` 5-model heads (20-aa smoke) | `0.00 GiB` VRAM | CPU fallback | Exact FP32 path |

---

## Quick Start

### 1. Build Everything (`fastbio` CLI + All 10 Tools)

```bash
./scripts/build_all.sh
```

Binaries and CUDA shared libraries are placed under `dist/bin/`. Each tool can also be built standalone inside `tools/<tool>/` with `cargo build --release`.

### 2. Inspect Hardware, Catalog, and Benchmarks

```bash
./dist/bin/fastbio list            # List all 10 tools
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

Drop-in compatibility wrappers matching the **exact upstream command-line flags** of `catapro` (`-inp_fpath`/`-out_fpath`), `allmetal3d` (`-i`/`-a`/`-m`/`-o`), `squidly` (`squidly run <fasta> <model> [out] [name]`), `ligandlift` (`--db`), `enzymm`, `plmc`, and `famsa` live in [`wrappers/`](wrappers/README.md).

---

## Core Design Principles

1. **Zero-Python, Zero-External-Link Binaries:** Every CLI links only `libc`, `libm`, and `libgcc_s`. No Conda, PyTorch, SciPy, Qhull, RDKit, or DuckDB runtime required.
2. **Automatic GPU-to-CPU Fallback (`--device auto`):** Each GPU-enabled tool loads its CUDA 13 or CUDA 12 backend (`sm_75..sm_120`) at runtime via `dlopen` and falls back automatically to multithreaded CPU SIMD (`AMX-BF16 -> AVX-512 -> AVX2 -> scalar`) when no GPU is visible.
3. **Strict Numerical Parity First:** Every rewrite is verified against its unmodified upstream reference on public datasets, with a strict FP32/FP64 or bit-exact mode available on every tool.
4. **No Redistributed Weights:** Model checkpoints and databases are exported locally from their official upstream releases using each tool's `tools/export_weights.py` or `--build-pack`. See [NOTICE.md](NOTICE.md).

---

## Verification

```bash
# Run unit tests for the CLI and all 10 tools
(cd cli && cargo test)
for dir in tools/*; do
  (cd "$dir" && cargo test)
done

# Run zero-leak public hygiene gate
./scripts/check_public_hygiene.sh
```

## License

Rewrite code in this repository is licensed under the [MIT License](LICENSE). Upstream models, algorithms, datasets, and weights remain subject to their original licenses; see [NOTICE.md](NOTICE.md).
