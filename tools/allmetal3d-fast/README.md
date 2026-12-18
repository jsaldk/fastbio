# allmetal3d-fast

Standalone native Rust + C SIMD + dual CUDA 13/12 (`dlopen`) rewrite of **AllMetal3D 0.7.3** (and **Water3D**).

## Key Engineering Highlights
- **Zero external runtime `ldd` dependencies** on the main binary (`linux-vdso`, `libm`, `libgcc_s`, `libc`, `ld-linux` only).
- **Dual CUDA 13/12 `dlopen` GPU backend** (`liballmetal3d_cuda_cu13.so` for `sm_75..sm_120`, `liballmetal3d_cuda_cu12.so` for `sm_75..sm_90`) with automatic fallback to runtime-CPUID-dispatched AVX-512F / AVX2+FMA CPU execution (`--device auto|cpu|cuda`).
- **Self-contained 64³ pruned radix-2 3D FFT for `conv5(32, 40, 32, 32, 32)`** (zero `libcufft` link dependency): reduces `conv5` from 2.75 TFLOP to 1.65 GFLOP per box (~1,666× FLOP reduction) while maintaining strict FP32 numerical parity (`r > 0.999999`, `max_abs_diff < 1e-4`).
- **Native Rust PDB/mmCIF parser & 8-channel 32³ voxelizer** matching upstream `moleculekit` `getVoxelDescriptors` (`max_abs_diff < 1e-6`), running ~50–100× faster than Python/joblib.
- **Exact `IdentityModel` + `WaterModel` + complete-linkage `find_unique_sites`** with O(N) spatial-hashed 3D probability grid aggregation.

## Usage
```bash
allmetal3d-fast predict protein.pdb -o out_dir/
allmetal3d-fast predict pdb_dir/ -o out_dir/ --device auto --batch-size 4 --threads 8
allmetal3d-fast predict protein.pdb -o out_dir/ --water --mode fast
```

## Weight Export
```bash
python3 tools/export_weights.py \
  --src-dir ~/.local/share/allmetal3d/weights \
  --out-dir ~/.cache/fastbio/allmetal3d-fast
```

## License & Attribution
MIT License (see `LICENSE` and `NOTICE.md`). Upstream AllMetal3D 0.7.3 by Simon L. Dürr et al. (LCBC, EPFL), MIT License.
