# grasp-fast

Standalone native **Rust + C (AVX-512F / AVX2 / Scalar) + dual CUDA 13/12 `dlopen`** rewrite of the **GrASP** (Graph Attention Site Prediction) 1.6 MB GATv2 protein binding-site predictor.

- **Zero external runtime `ldd` dependencies** on `grasp-fast` (`linux-vdso`, `libm`, `libgcc_s`, `libc`, `ld-linux` only).
- **Dual CUDA 13/12 runtime `dlopen`**: loads `libgrasp_cuda_cu13.so` (`sm_75..sm_120`, compiled with CUDA 13.2) or `libgrasp_cuda_cu12.so` (`sm_75..sm_90`, compiled with CUDA 12.8) automatically when `--device auto|cuda` detects a compatible GPU, with seamless fallback to CPU SIMD (`AVX-512F+FMA` / `AVX2+FMA` / scalar).
- **Zero Python / OpenBabel / RDKit / MDAnalysis / MDTraj / PyTorch / PyG at runtime**: native PDB & mmCIF parser, united-atom Golden Section Spiral Shrake-Rupley SASA (`960` sphere points), 10 Å spatial cell-list RDF, exact RDKit BaseFeatures chemical lookup table for all 20 standard amino acids, 5 Å 1-hop surface subgraph builder, fused online-softmax GATv2 + `MultiAggregation(['mean','sum'], mode='proj')`, 13×64 JumpingKnowledge 6-layer ELU MLP decoder, and exact average-linkage (UPGMA) pocket clustering (`prob > 0.3`, `distance_threshold = 15.0 Å`, ranked by `sum(p^2)`).

## Usage

```bash
# End-to-end PDB or mmCIF directory -> JSON pockets + per-residue probabilities
grasp-fast predict /path/to/pdbs -o /path/to/out --device auto

# Force CPU SIMD with 4 worker threads
grasp-fast predict protein.pdb -o ./out --device cpu --threads 4 --format json

# Force CUDA GPU (RTX 5090 / A100 / L40S / etc.)
grasp-fast predict /path/to/pdbs -o ./out --device cuda

# Exact isolated GNN inference on pre-exported PyG .gbin graphs
grasp-fast predict-graph /path/to/graphs -o ./out --device auto
```

## Exporting Weights

```bash
python3 tools/export_weights.py \
  --checkpoint /path/to/grasp/trained_models/train_full/cv_0/epoch_49 \
  --out ~/.cache/fastbio/grasp-fast/grasp_full_cv0.grsp
```

## Verification Summary (5 Public PDBs: `184L`, `1AFL`, `1AHP`, `1CZS`, `1HI4`)

- **Isolated GNN Parity (CPU AVX-512F):** `max_abs_prob_diff <= 2.33e-6`, Pearson `r = 1.00000000` on 5/5 graphs.
- **Isolated GNN Parity (RTX 5090 `sm_120` CUDA 13.2):** `max_abs_prob_diff <= 2.21e-6`, Pearson `r = 1.00000000` on 5/5 graphs.
- **End-to-End PDB Parity vs Upstream GrASP:** mean per-residue `r = 0.9850` (`0.9742–0.9974`), mean MAE `0.0131`, exact pocket count match on 5/5 structures.
- **Performance:**
  - Upstream GrASP end-to-end (5 PDBs): **88.12 s** (79.87 s parse + 5.46 s dataset + 2.79 s 4-thread CPU infer).
  - `grasp-fast` CPU 4-thread end-to-end: **1.09 s** (**80.7×** speedup).
  - `grasp-fast` RTX 5090 end-to-end: **0.63 s** (**140.3×** speedup); steady-state GPU GNN throughput **701.1 graphs/s** (**391.7×** GNN speedup), peak VRAM **0.105 GiB** (`107.9 MiB`).

## License & Attribution

MIT License. See `NOTICE.md` for upstream GrASP (Tiwary Research Group, JCIM 2024) attribution.
