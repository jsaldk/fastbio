# enzymm-fast

Pure Rust + C + CUDA rewrite of **EnzyMM 0.3.1** (3D geometric M-CSA catalytic motif matching via Jess-style template search and Kabsch superposition).

## Highlights

- **100.0000% bit-exact parity**: `411/411` matched M-CSA catalytic motifs across 165 public PDB/AFDB structures (`1,118,370` structure-template pairs against `6,778` active templates) with `0.000000 A` max RMSD diff, `0.000000` max `log_evalue` diff, and `0.000000 deg` orientation diff — bit-exact across NVIDIA H200 (CUDA 13), NVIDIA A40 (CUDA 12), Intel AVX-512F, and AMD AVX2 CPUs.
- **Verified speedups** (165-825 public structures x 6,778 templates):
  - NVIDIA H200 GPU (CUDA 13): `276 struct/s` (`1.87M` queries/s, `656x` vs 1-thread reference).
  - NVIDIA A40 GPU (CUDA 12): `164 struct/s` (`389x` vs 1-thread reference).
  - AMD EPYC 64t CPU (AVX2): `126 struct/s` (`300x` vs 1-thread, `20.5x` vs 64-thread reference).
- **Zero external runtime links**: `ldd` links only `libc`, `libm`, and `libgcc_s`; `--device auto` dispatches GPU or CPU seamlessly.

## Build & Pack Templates

```bash
cargo build --release

# Pack upstream EnzyMM M-CSA templates into a single fast .ezm binary pack
enzymm-fast pack --template-dir /path/to/EnzyMM/enzymm/jess_templates_20230210 \
  --data-dir /path/to/EnzyMM/enzymm/data \
  --out ~/.cache/fastbio/enzymm-fast/mcsa_templates.ezm
```

## Usage

```bash
# Search PDB / mmCIF (.pdb, .pdb.gz, .cif, .cif.gz) with auto GPU/CPU
enzymm-fast search --pack ~/.cache/fastbio/enzymm-fast/mcsa_templates.ezm \
  --out hits.tsv structures/
```
