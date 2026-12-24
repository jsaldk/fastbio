# velvet-fast

Clean-room MIT implementation of a de Bruijn graph short-read genome assembler drop-in compatible with Velvet v1.2.10 (`velveth` + `velvetg`). Built with zero external Rust crates (standard library only), C11 runtime-dispatched AVX-512/AVX2/scalar DNA encoding (`_mm512_loadu_*` / `_mm512_storeu_*` unaligned only), a pure-Rust RFC 1952/1951 gzip reader, a flat open-addressing k-mer index feeding a node-disjoint unitig graph, and optional dual CUDA 13 / CUDA 12 Driver API k-mer extraction shims loaded on demand via `dlopen("libcuda.so.1")`.

## Build

CPU binary (zero external dependencies):

```bash
cargo build --release
cargo test --release
```

Optional CUDA Driver API shims (`libc.so.6` only in `ldd`):

```bash
bash scripts/build_cuda.sh 13 libvelvet_fast_cuda.so
bash scripts/build_cuda.sh 12 libvelvet_fast_cuda_cu12.so
```

## Usage

Multi-call drop-in wrappers preserve Velvet CLI syntax:

```bash
velveth out_dir 25 -fastq -shortPaired -separate R1.fq R2.fq
velvetg out_dir -cov_cutoff auto -exp_cov auto -ins_length 300
```

Direct invocation with FastBio flags:

```bash
velvet-fast --program velveth --device cpu --simd auto -t 16 out_dir 25 -fastq -short reads.fq
velvet-fast --program velvetg -t 16 out_dir -cov_cutoff auto -exp_cov auto
```

Flags:

- `--program velveth|velvetg` (or invoke via symlink/wrapper basename `velveth` / `velvetg`)
- `--device cpu|gpu|auto` (default: `cpu`; zero CUDA libraries opened in CPU mode)
- `--gpu 0|1` (alias for `--device cpu|gpu`)
- `--simd auto|avx512|avx2|scalar`
- `-t, --threads N` (default: online CPUs)

## Performance (v0.2.0, 16-thread AVX2 CPU vs Stock Velvet v1.2.10)

| Dataset | Stock Wall | velvet-fast Wall | Speedup | Stock N50 / Max | velvet-fast N50 / Max | 31-mer Recall | 31-mer Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *E. coli* PE 500k×50bp (`k=25`) | 36.57 s | 13.96 s | 2.62× | 13,383 / 43,211 | 11,822 / 44,344 | 0.9909 | 0.9095 |
| `shovill` PE 50k×150bp (`k=31`) | 22.53 s | 8.11 s | 2.78× | 90 / 168 | 77 / 168 | 0.7926 | 0.1767 |
| *E. coli* SE 1M×50bp (`k=25`) | 35.08 s | 15.63 s | 2.24× | 427 / 2,499 | 380 / 1,938 | 0.9814 | 0.9121 |

## Determinism

Canonical k-mer counting uses commutative saturating addition over partitioned shards, and unitig compaction, tip clipping, Tour Bus bubble merging, coverage filtering, chained scaffolding, and contig sorting iterate in deterministic order. Output `contigs.fa` and `stats.txt` are SHA-256 bit-identical across thread counts, SIMD backends, `taskset` pinning, `--device auto` fallback, and CUDA 13 / CUDA 12 GPUs.

## License

MIT. Clean-room implementation; no upstream Velvet source code was copied.
