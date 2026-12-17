# catapro-fast

Pure Rust + C + CUDA rewrite combining **ProtT5-XL-UniRef50**, **MolT5-base**, a pure-Rust **MACCS-167** fingerprint engine, and the **10-fold CataPro** kinetic ensemble (`kcat`, `Km`, `kcat/Km`) in one native binary.

## Highlights

- **Single native binary**: Eliminates Python/PyTorch/HuggingFace/RDKit runtime overhead; `ldd` links only `libc`, `libm`, and `libgcc_s`.
- **Dual CUDA 12/13 + CPU fallback (`--device auto`)**: Loads `libcatapro_cuda.so` / `libcatapro_cuda_cu12.so` (`sm_75..sm_120`) via `dlopen`, falling back to multithreaded CPU (`AMX-BF16 -> AVX-512-BF16 -> OpenBLAS FP32 -> AVX-512F/AVX2 FP32`).
- **Standalone ProtT5-XL embeddings**: Also exposes `catapro-fast embed` for fast ProtT5-XL protein embeddings (`214.6 seq/s` on NVIDIA H200).
- **Verified parity & speed** (public BRENDA/SABIO-RK pairs):
  - NVIDIA H200 FP16 (cached substrates): `385.5 pairs/s` (`88.4x` vs PyTorch H200 GPU, `461-3,537x` vs CPU, `3.55 GB` VRAM), `r = 0.99999996` (`max_abs = 4.19e-4`).
  - NVIDIA H200 `--precision fp32`: `r = 1.00000000` (`max_abs = 2.50e-6`).
  - NVIDIA A40 (CUDA 12): `82.2 pairs/s` (`42.0x`).
  - Dual Intel Xeon Sapphire Rapids (AMX-BF16, 32t): `6.1 pairs/s` (`r = 0.99999938`).
  - Pure-Rust MACCS-167 vs RDKit: `99.9700%` bit agreement (`4,424/4,468` exact BRENDA/SABIO-RK SMILES; `100.0%` on benchmark sets).

## Build & Export Weights

```bash
cargo build --release

python3 tools/export_weights.py \
  --prott5-dir /path/to/prot_t5_xl_half_uniref50-enc \
  --molt5-dir /path/to/molt5-base-smiles2caption \
  --catapro-models /path/to/CataPro/models \
  --out-dir ~/.cache/fastbio/catapro-fast
```

## Usage

```bash
# Predict kcat / Km / kcat_Km (auto GPU/CPU)
catapro-fast predict --weights-dir ~/.cache/fastbio/catapro-fast \
  --input pairs.csv --output preds.csv

# Strict FP32
catapro-fast predict --weights-dir ~/.cache/fastbio/catapro-fast \
  --precision fp32 --input pairs.csv --output preds_fp32.csv

# Standalone ProtT5-XL embeddings
catapro-fast embed --weights-dir ~/.cache/fastbio/catapro-fast \
  --input seqs.fasta --output embeddings.npy
```
