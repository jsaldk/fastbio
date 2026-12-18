# Third-Party Notices & Citations

`squidly-fast` is a clean-room standalone Rust + C + CUDA inference engine that runs the pretrained weights of **ESM2-3B** and **Squidly**.

## Upstream Models & Licenses

1. **ESM2 (`esm2_t36_3B_UR50D`)**
   - Source: Meta AI / FAIR (`https://github.com/facebookresearch/esm`)
   - License: MIT License
   - Citation: Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., Smetanin, N., Verkuil, R., Kabeli, O., Shmueli, Y., dos Santos Costa, A., Fazel-Zarandi, M., Sercu, T., Candido, S., & Rives, A. (2023). *Evolutionary-scale prediction of atomic-level protein structure with a language model.* Science, 379(6637), 1123–1130.

2. **Squidly (3B 5-Model Contrastive + BiLSTM Catalytic Residue Ensemble)**
   - Source: `https://github.com/WRiegs/Squidly` (Ariane Mora, Will Rieger, et al.)
   - License: MIT (GitHub repository) / GPL-2.0 / GPL-3.0 (per model card & CLI header in upstream package)
   - Citation: Rieger, W., Mora, A., et al. (2025). *Squidly: Catalytic residue prediction with contrastive learning.* bioRxiv 10.1101/2025.06.13.659624.

Pretrained weight packs (`.esm2`, `.sqdy`) are not committed to this repository; they are exported locally from the upstream checkpoints using `tools/export_weights.py`.
