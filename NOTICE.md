# Upstream Notices & Attribution

`fastbio` provides clean-room Rust + C + CUDA inference and computation engines compatible with the following upstream open-science methods and models. No upstream model weights or proprietary datasets are distributed in this repository; users obtain and export weights directly from their original sources under their respective licenses.

1. **SLAE** (`tools/slae-fast`) — Structure-based Local Atomic Environment autoencoder. Obtain upstream checkpoints from the original SLAE release and convert with `tools/slae-fast/tools/export_weights.py`.
2. **CataPro / ProtT5-XL-UniRef50 / MolT5-base** (`tools/catapro-fast`) — Enzyme kinetic parameter prediction (`kcat`, `Km`, `kcat/Km`) combining ProtT5-XL (`Rostlab/prot_t5_xl_half_uniref50-enc`), MolT5-base (`laituan245/molt5-base-smiles2caption`), and CataPro 10-fold heads. Export local checkpoints with `tools/catapro-fast/tools/export_weights.py`.
3. **EnzyMM & M-CSA** (`tools/enzymm-fast`) — 3D catalytic motif matching against Mechanism and Catalytic Site Atlas (M-CSA) Jess templates (`EnzyMM 0.3.1`). Pack upstream template directories with `enzymm-fast pack`.
4. **PLMC** (`tools/plmc-cuda`) — Potts-model direct-coupling analysis / coevolution inference (Marks Lab, MIT License).
5. **AlphaSurf** (`tools/alphasurf-fast`) — Molecular surface geometric + spectral + DiffusionNet encoder. Obtain upstream checkpoints and export with `tools/alphasurf-fast/tools/export_weights.py`.
6. **FAMSA 2** (`tools/famsa-fast`) — Clean-room Rust + C + CUDA implementation of the published FAMSA 2 (v2.5.2) bit-parallel LCS, single-linkage/UPGMA/NJ/medoid guide tree, progressive profile-profile alignment, and iterative refinement algorithms (Deorowicz, Debudaj-Grabysz, Gudys). Uses standard published substitution matrices (PFASUM43/31/60, MIQS).
