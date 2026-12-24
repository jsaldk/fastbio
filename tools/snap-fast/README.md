# snap-fast

Clean-room MIT-licensed pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512/AVX2/scalar + opt-in dual CUDA 13/12 driver-API drop-in replacement for SNAP (`snap index`, `snap single`, `snap paired`).

## Features

- **Drop-in SNAP CLI:** Compatible with `snap index`, `snap single`, and `snap paired` syntax, flags, and defaults (`-s`, `-t`, `-o`, `-d`, `-n`, `-sc`, `-h`, `-ms`, `-mrl`, `-M`/`-=`, `-F`, `-f`, `-fs`, `-H`, `-R`, `-B`, `-bSpace`, `-p`).
- **Compact zero-copy index (`SNAPFAST` v2):** 8-byte single-word hash slots with `fastrange` probing and `u32` overflow lists (~49 MB for a 4.5 Mb genome, smaller than stock SNAP's 50 MB index), opened via zero-copy `mmap(PROT_READ)`.
- **Pure-`std` Rust core:** Zero external crates and zero `libz` runtime dependency (includes a built-in pure-Rust RFC 1951/1952 streaming gzip decoder).
- **Parallel chunked FASTQ I/O:** Zero-copy `mmap` input with O(1) header-verified chunk partitioning, worker-local reusable buffers, and deterministic chunk-ordered SAM byte output.
- **Runtime-dispatched C11 SIMD:** CPUID/XGETBV dispatch with `--simd {auto,avx512,avx2,scalar}`. AVX-512 kernels strictly use unaligned loads/stores (`_mm512_loadu_*`).
- **Pure CPU default:** `--device cpu` loads zero CUDA libraries (`0` `libcuda` hits under `LD_DEBUG=libs`, `0 MiB` VRAM).
- **Opt-in dual CUDA 13/12 driver API:** `--device gpu` / `--device cuda` dynamically loads `libsnap_fast_cuda.so` (CUDA 13: `sm_75..120` + `compute_120` PTX) or `libsnap_fast_cuda_cu12.so` (CUDA 12: `sm_75..90` + `compute_90` PTX) via `dlopen("libcuda.so.1")` with zero `libstdc++`, zero `libcudart`, and zero `libcuda` `DT_NEEDED`.
- **Bit-exact determinism:** Identical SAM output across `-t 1` vs `-t 16`, `--simd {auto,avx512,avx2,scalar}`, plain vs `.gz` FASTQ, and CPU vs GPU.

## Usage

```bash
# Build a genome index
snap index ref.fa idx_dir -s 20 -t 16

# Single-end alignment (plain or .gz)
snap single idx_dir reads.fq -o out.sam -t 16
snap single idx_dir reads.fq.gz -o out.sam -t 16 --simd avx2

# Paired-end alignment
snap paired idx_dir r1.fq r2.fq -o paired.sam -t 16 -s 50 1000

# Opt-in GPU batch verification
snap single idx_dir reads.fq -o out.sam --device gpu
```

## Benchmarks

Measured on a 4.5 Mb synthetic bacterial genome with 100,000 150 bp reads (0.8% substitution + 0.1% indel rate), whole-command wall time including startup and I/O:

### CPU (AMD EPYC 7452, AVX2)

5x alternating median wall time (parentheses show min-max range):

| Workload | Stock SNAP 1.0beta.17 | `snap-fast` v0.2.0 | `snap-fast` v0.3.0 | Speedup vs stock | Peak RSS (stock -> v0.3.0) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `index` (16t) | 1.502 s | 0.763 s | 0.763 s | **1.97x** | 150.6 MiB -> 241.0 MiB |
| `single` (1t) | 0.897 s (0.700-1.016) | 1.100 s | 0.453 s (0.401-0.470) | **1.98x** | 128.0 MiB -> 80.0 MiB |
| `single` (16t) | 0.276 s (0.260-0.298) | 0.160 s | 0.104 s (0.096-0.114) | **2.65x** | 192.0 MiB -> 87.9 MiB |
| `single` `.gz` (16t) | — | 0.410 s | 0.171 s (0.165-0.175) | — | 104.1 MiB (2.40x vs v0.2.0) |
| `paired` (1t) | 2.039 s (1.750-2.386) | 2.569 s | 0.844 s (0.764-1.242) | **2.41x** | 178.0 MiB -> 143.3 MiB |
| `paired` (16t) | 0.382 s (0.351-0.405) | 0.290 s | 0.165 s (0.142-0.370) | **2.31x** | 147.0 MiB -> 136.8 MiB |

Key v0.3.0 optimizations (all bit-exact against v0.2.0):
- Exact single-word (`uint64_t`) banded semi-global Myers / Hyyrö (2003) edit-distance kernel with incremental sliding `peq[4]` bitmasks.
- 256-byte LUT sequence encoding, single-pass dual-strand seed extraction, hoisted index slice probing, and `_mm_prefetch` MLP batching.
- Pipelined ordered chunk writes via `Mutex` + `Condvar` overlapping disk I/O with alignment, direct `File` output (skipping redundant `BufWriter` copies), and libc AVX2 `memchr` newline scanning.
- SIMD Hamming check and LUT reverse-complement formatting in SAM emission.
- Two-level 10-bit canonical Huffman lookup table and `copy_nonoverlapping` back-reference copies in the pure-`std` gzip decoder.

### GPU (NVIDIA RTX A5000, opt-in `--device gpu`)

| Workload | `snap-fast` CPU (16t) | `snap-fast` GPU | Ratio | Peak RSS (CPU -> GPU) |
| --- | ---: | ---: | ---: | ---: |
| `single` (100k reads, v0.2.0) | 1.748 s | 1.668 s | **1.05x** | 116.8 MiB -> 277.0 MiB |

### Accuracy & Parity

- Single-end mapping rate: **100.00%** (stock: 100.00%), coordinate accuracy within 5 bp: **100.00%** (stock: 100.00%).
- Paired-end mapping rate: **100.00%** (stock: 100.00%), proper-pair rate: **100.00%** (stock: 100.00%).
- Bit-exact SAM SHA-256 (`1t == 16t`, `auto == scalar == avx2`, `plain == .gz`, `v0.2.0 == v0.3.0`): `2f0f94878c8eaf83845707f566ef04c9dfb280ba655ee3e2b98032baa7828250`.

## Known Limitations

- The `index` format (`SNAPFAST` v2) is self-contained and not binary-compatible with stock SNAP index files.
- On small 100k-read bacterial datasets, OS `mmap` page faults and file output flushing account for a large share of 16-thread wall time (~0.04-0.06 s).

## Building

```bash
# Pure-CPU release binary
cargo build --release --offline

# Optional dual CUDA 13 / CUDA 12 driver-API plugins
./scripts/build_cuda.sh dist/lib both
```

## License

MIT License. See `LICENSE`.
