# fastbio

**AI accelerated evolution of AI tools for Bio (all CUDA, Rust, kernels)** — a collection of pure **Rust + C + CUDA** rewrites of widely used open-science bioinformatics and protein ML tools, engineered for **35x–656x speedups**, **exact numerical parity**, **zero external runtime dependencies**, and seamless **GPU-to-CPU auto-fallback**.

Every tool lives in its own **self-contained** folder under `tools/<tool>/` with full verified gains (`X/s` throughput + `Xx` speedup), exact requirements, standalone build steps, and usage.

## Tool Catalog

| Tool | Alias | Peak Throughput | Peak Speedup | Exact Parity (Strict) | Peak VRAM | Self-Contained Folder |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`slae-fast`** | `slae` | `39,382 res/s` (H200) / `2,639 res/s` (AMX) | `480–1,005x` CPU / `8.1x` GPU | `100.00%` `code64` (`fp16`/`fp32`) | `0.64 GB` | [tools/slae-fast](tools/slae-fast/README.md) |
| **`catapro-fast`** | `catapro` | `385.5 pairs/s` / `214.6 seq/s` ProtT5 | `88.4x` GPU / `461–3,537x` CPU | `r = 1.00000000` (`fp32`) | `3.55 GB` | [tools/catapro-fast](tools/catapro-fast/README.md) |
| **`enzymm-fast`** | `enzymm` | `276 struct/s` (`1.87M queries/s`) | `655.6x` 1t / `44.9x` 64t | `411/411` (`0.000000 A/logE/deg`) | `1.56–3.64 GiB` | [tools/enzymm-fast](tools/enzymm-fast/README.md) |
| **`plmc-cuda`** | `plmc` | `2.76 MSA/s` (`0.36 s` DHFR `fp32`) | `491.4x` 1t / `102.5x` 16t | `100.0%` top-L, byte-exact `.params` (`fp64`) | `0.5–2.0 GiB` | [tools/plmc-cuda](tools/plmc-cuda/README.md) |
| **`alphasurf-fast`** | `alphasurf` | `419.3 mono/s` (AMX) / `60.7 cplx/s` (H200) | `36.4x` cplx / `56.7–66.3x` mono | `23,423/23,423` (`100.00%` `fp32`) | `2.86 GiB` | [tools/alphasurf-fast](tools/alphasurf-fast/README.md) |
| **`famsa-fast`** | `famsa` | `30,421 seq/s` (`3.29 s` 100k LRR, H200) | `348x` tree / `6.89x` GPU / `4.52x` CPU | `100.00%` bit-exact (`16/16` + `0.0` dist) | `0.28–0.35 GiB` | [tools/famsa-fast](tools/famsa-fast/README.md) |

## Unified `fastbio` CLI

`fastbio` includes a zero-dependency pure-Rust launcher (`cli/`) that compiles in `<1 s` and provides hardware detection, benchmark tables, build orchestration, `ldd` checks, and zero-overhead `exec` dispatch to every tool:

```bash
# Build the CLI and all 6 tools into dist/bin/
./scripts/build_all.sh

# Inspect catalog, verified gains (X/s + Xx), local CPU/GPU hardware, and toolchain health
./dist/bin/fastbio list
./dist/bin/fastbio bench
./dist/bin/fastbio info
./dist/bin/fastbio info alphasurf
./dist/bin/fastbio doctor

# Run any tool directly via its short alias (zero-overhead exec)
./dist/bin/fastbio enzymm -i protein.pdb -o matches.tsv
./dist/bin/fastbio plmc -le 16.0 -lh 0.01 -m 100 -g -c out.ec msa.a3m
./dist/bin/fastbio alphasurf encode --precision fp32 --out ./out structures/
./dist/bin/fastbio famsa -v input.fasta output.aln
```

## Design Principles

1. **Zero-Python, Zero-External-Link Binaries**: Every CLI and shared library links only `libc`, `libm`, and `libgcc_s` (`ldd`). No Conda/PyTorch/SciPy/Qhull/RDKit runtime required.
2. **Seamless `--device auto` GPU-to-CPU Fallback**: Each tool dynamically loads its CUDA 13 or CUDA 12 backend (`sm_75..sm_120`) via `dlopen` when a compatible GPU is present, and automatically falls back to multithreaded CPU SIMD (`AMX-BF16 -> AVX-512-BF16 -> OpenBLAS/AVX-512F -> AVX2+FMA`) on CPU-only nodes.
3. **Numerical Parity First**: Every tool is validated against its upstream reference implementation across public PDB, AlphaFold DB, Rfam, OpenProteinSet, M-CSA, and BRENDA/SABIO-RK cohorts, with a strict `--precision fp32` (or default `fp64` / exact geometric) path for `100.00%` parity.
4. **No Redistributed Weights**: Model checkpoints and databases are exported locally from their original upstream sources using each tool's `tools/export_weights.py` or `--build-pack`. See [NOTICE.md](NOTICE.md).

## Verification

```bash
# Run unit tests for CLI and all 5 tools
(cd cli && cargo test)
for dir in tools/*; do
  (cd "$dir" && cargo test)
done

# Run zero-leak public hygiene gate
./scripts/check_public_hygiene.sh
```

## License and Attribution

The rewrite code in this repository is licensed under the [MIT License](LICENSE). Upstream models, algorithms, datasets, and weights remain subject to their original licenses; see [NOTICE.md](NOTICE.md).
