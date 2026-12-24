# soapdenovo2-fast

Clean-room MIT, zero-dependency Rust + C11 AVX-512/AVX2/scalar SIMD + optional dual CUDA 13/12 GPU drop-in replacement for **SOAPdenovo2 v2.04 (`SOAPdenovo-63mer`)**.

**Version:** `0.2.0`

## Features

- **Drop-in CLI parity:** `all`, `pregraph`, `sparse_pregraph`, `contig`, `map`, `scaff` with standard `[LIB]` config parsing (`.fq`, `.fa`, and multi-member `.gz` via a pure-Rust RFC 1952/1951 reader).
- **C11 SIMD DNA encoding & canonical edge extraction:** runtime-dispatched AVX-512 (unaligned `zmm` loads/stores only), AVX2, and scalar kernels.
- **Deterministic canonical de Bruijn graph:** cache-local AoS open-addressing hash tables with bounded batch-flushed sharded parallel counting (odd `K` in `13..=31`), yielding bit-exact identical output across thread counts, SIMD levels, and CPU/GPU backends with sharply reduced peak RSS.
- **Single-map error cleaning & scaffolding:** in-place visited-bit unitig compaction, tip clipping, bubble merging, reverse-strand-exact anchor read mapping, and orientation-aware greedy scaffold chaining with overlap stitching, emitting `<prefix>.contig`, `<prefix>.scafSeq`, and `<prefix>.scafStatistics`.
- **Optional dual CUDA 13/12 acceleration:** `libsoapdenovo2_fast_cuda.so` and `libsoapdenovo2_fast_cuda_cu12.so` loaded dynamically via `dlopen` only when `--device gpu`, `--gpu 1`, or `--device auto` is requested (`0` CUDA libraries opened in default `--device cpu` mode). Offloads canonical `(k+1)`-mer extraction, exact stable LSD 8-bit radix sort, and run-length edge compaction to GPU.

## Usage

```bash
SOAPdenovo-63mer all -s reads.cfg -o out_prefix -K 31 -R -p 8
soapdenovo2 all -s reads.cfg -o out_prefix -K 31 -R -p 8 --device auto
SOAPdenovo-63mer all -s reads.cfg -o out_prefix -K 31 -R -p 8 --device gpu
SOAPdenovo-63mer all -s reads.cfg -o out_prefix -K 31 -R -p 8 --simd avx2
```

Additional FastBio flags:

- `--device cpu|gpu|auto` (default `cpu`)
- `--gpu 0|1`
- `--simd auto|avx512|avx2|scalar` (default `auto`)
- `-V`, `--version`
- `-h`, `--help`

## Building

```bash
cargo test --release
cargo build --release
./scripts/build_cuda.sh dist/lib /usr/local/cuda-13 /usr/local/cuda-12
```

## License

MIT. Clean-room implementation; contains no upstream SOAPdenovo2 source code.
