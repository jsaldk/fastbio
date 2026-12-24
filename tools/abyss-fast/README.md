# abyss-fast v0.1.0

Clean-room MIT drop-in replacement for **ABySS v1.5.2** (`ABYSS` single-end/paired-end unitig de Bruijn graph assembler).

- Zero Rust crate dependencies (`std`-only Rust + C11 AVX-512/AVX2/scalar SIMD).
- Pure-Rust RFC 1952/1951 multi-member gzip reader (zero `libz`).
- Optional dual CUDA 13 / CUDA 12 GPU acceleration via `dlopen("libcuda.so.1")` (`libabyss_fast_cuda.so`, `libabyss_fast_cuda_cu12.so`). Default `--device cpu` loads zero CUDA libraries.
- Deterministic 100% bit-exact SHA-256 identical unitig output across CPU 1t, CPU 16t, scalar, AVX2, AVX-512, and GPU (L40 + RTX A5000, CU13 + CU12).

## Usage

```bash
ABYSS -k 31 -o unitigs.fa R1.fq.gz R2.fq.gz
abyss-fast -k 31 --device cpu -j 16 --simd auto -o unitigs.fa R1.fq R2.fq
abyss-fast -k 31 --device gpu -o unitigs.fa R1.fq R2.fq
```

Supported `k`: odd `13..=31` (clean fail-closed exit for unsupported `k`).

### FastBio Flags

| Flag | Description |
|------|-------------|
| `--device cpu\|gpu\|auto` | Execution backend (default: `cpu`) |
| `--gpu 0\|1` | Shorthand for `--device cpu\|gpu` |
| `--simd auto\|avx512\|avx2\|scalar` | Runtime SIMD dispatch |
| `-j, --threads N` | Worker threads (default: auto, max 16) |

## Benchmarks vs Stock ABySS v1.5.2 (`k=31`)

| Dataset | Backend | Wall Time | Speedup | Unitigs | Total bp | N50 | 31-mer Jaccard | Recall | Precision |
|---------|---------|-----------|---------|---------|----------|-----|----------------|--------|-----------|
| *E. coli* PE 500k×50bp | Stock `ABYSS` | 103.72s | 1.00x | 24,417 | 4,724,388 | 245 | 1.00000 | 1.00000 | 1.00000 |
| *E. coli* PE 500k×50bp | `abyss-fast` CPU 16t | 37.87s | 2.74x | 28,027 | 4,760,498 | 202 | 0.97686 | 0.97936 | 0.99739 |
| *E. coli* PE 500k×50bp | `abyss-fast` L40 CU13 | 32.36s | 3.21x | 28,027 | 4,760,498 | 202 | 0.97686 | 0.97936 | 0.99739 |
| *E. coli* SE 1M×50bp | Stock `ABYSS` | 101.30s | 1.00x | 29,172 | 4,556,977 | 183 | 1.00000 | 1.00000 | 1.00000 |
| *E. coli* SE 1M×50bp | `abyss-fast` CPU 16t | 38.46s | 2.63x | 33,031 | 4,589,067 | 158 | 0.96347 | 0.97024 | 0.99281 |
| Illumina PE 50k×150bp (`.fq.gz`) | Stock `ABYSS` | 37.59s | 1.00x | 102 | 168,517 | 19,005 | 1.00000 | 1.00000 | 1.00000 |
| Illumina PE 50k×150bp (`.fq.gz`) | `abyss-fast` CPU 16t | 14.48s | 2.60x | 114 | 169,001 | 19,005 | 0.99925 | 1.00000 | 0.99925 |
| Illumina PE 50k×150bp (`.fq.gz`) | `abyss-fast` L40 CU13 | 13.67s | 2.75x | 114 | 169,001 | 19,005 | 0.99925 | 1.00000 | 0.99925 |

## License

MIT. Clean-room implementation; contains no upstream ABySS source code.
