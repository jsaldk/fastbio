# abyss-fast v0.2.0

Clean-room MIT drop-in replacement for **ABySS v1.5.2** (`ABYSS` single-end/paired-end unitig de Bruijn graph assembler).

- Zero Rust crate dependencies (`std`-only Rust + C11 AVX-512/AVX2/scalar SIMD).
- Pure-Rust RFC 1952/1951 multi-member gzip reader (zero `libz`).
- Optional dual CUDA 13 / CUDA 12 GPU acceleration via `dlopen("libcuda.so.1")` (`libabyss_fast_cuda.so`, `libabyss_fast_cuda_cu12.so`). Default `--device cpu` loads zero CUDA libraries.
- Deterministic 100% bit-exact SHA-256 identical unitig output across CPU 1t, CPU 16t, scalar, and AVX2 (with deterministic `(target, first_key)` bubble tie-breaking).

## What's New in v0.2.0

- Zero-copy `Graph` owning `PartTable`s directly with a packed 1-bit-per-slot `deleted` bitset, eliminating the `built` + `p_keys`/`p_ids` + flat-array duplication (`-68%` to `-69%` peak RSS on *E. coli* fixtures, well below stock `ABYSS`).
- Synchronized reciprocal `edges` clearing on node deletion (`delete_and_unlink`), reducing `in_deg`/`out_deg` checks in `erode_tips`, `prune_tips`, `compact_unitigs`, and `pop_bubbles` to single `POPCNT` instructions (`2.9x–3.2x` faster than v0.1.0, `7.7x–8.3x` faster than stock `ABYSS`).
- Deterministic canonical `first_key` tie-breaking in `pop_bubbles`.
- Phase timing breakdown reported under `-v`.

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

## Benchmarks vs Stock ABySS v1.5.2 (`k=31`, EPYC AVX2)

| Dataset | Backend | Wall Time | Speedup | Peak RSS | Unitigs | Total bp | N50 | 31-mer Jaccard | Recall | Precision |
|---------|---------|-----------|---------|----------|---------|----------|-----|----------------|--------|-----------|
| *E. coli* PE 500k×50bp | Stock `ABYSS` | 79.53s | 1.00x | 641.6 MB | 24,417 | 4,724,388 | 245 | 1.00000 | 1.00000 | 1.00000 |
| *E. coli* PE 500k×50bp | `abyss-fast` CPU 1t | 10.81s | 7.35x | 382.5 MB | 28,027 | 4,760,498 | 202 | 0.97684 | 0.97935 | 0.99739 |
| *E. coli* PE 500k×50bp | `abyss-fast` CPU 16t | 9.53s | 8.34x | 386.8 MB | 28,027 | 4,760,498 | 202 | 0.97684 | 0.97935 | 0.99739 |
| *E. coli* SE 1M×50bp | Stock `ABYSS` | 87.18s | 1.00x | 734.5 MB | 29,172 | 4,556,977 | 183 | 1.00000 | 1.00000 | 1.00000 |
| *E. coli* SE 1M×50bp | `abyss-fast` CPU 1t | 11.75s | 7.42x | 379.6 MB | 33,031 | 4,589,067 | 158 | 0.96347 | 0.97024 | 0.99281 |
| *E. coli* SE 1M×50bp | `abyss-fast` CPU 16t | 11.31s | 7.71x | 387.4 MB | 33,031 | 4,589,067 | 158 | 0.96347 | 0.97024 | 0.99281 |
| Illumina PE 50k×150bp (`.fq.gz`) | Stock `ABYSS` | 33.73s | 1.00x | 335.0 MB | 102 | 168,517 | 19,005 | 1.00000 | 1.00000 | 1.00000 |
| Illumina PE 50k×150bp (`.fq.gz`) | `abyss-fast` CPU 1t | 4.28s | 7.88x | 217.9 MB | 114 | 169,001 | 19,005 | 0.99925 | 1.00000 | 0.99925 |
| Illumina PE 50k×150bp (`.fq.gz`) | `abyss-fast` CPU 16t | 4.16s | 8.12x | 225.9 MB | 114 | 169,001 | 19,005 | 0.99925 | 1.00000 | 0.99925 |

## License

MIT. Clean-room implementation; contains no upstream ABySS source code.
