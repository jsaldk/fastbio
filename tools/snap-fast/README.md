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

| Workload | Stock SNAP 1.0beta.17 | `snap-fast` v0.2.0 | Speedup | Peak RSS (stock -> fast) |
| --- | ---: | ---: | ---: | ---: |
| `index` (16t) | 1.502 s | 0.763 s | **1.97x** | 150.6 MiB -> 241.0 MiB |
| `single` (1t) | 1.395 s | 1.620 s | 0.86x | 129.0 MiB -> 112.0 MiB |
| `single` (16t) | 0.326 s | 0.243 s | **1.34x** | 193.0 MiB -> 94.0 MiB |
| `single` `.gz` (16t) | — | 0.513 s | — | 108.1 MiB |
| `paired` (1t) | 3.261 s | 2.569 s | **1.27x** | 178.0 MiB -> 178.0 MiB |
| `paired` (16t) | 0.557 s | 0.413 s | **1.35x** | 148.0 MiB -> 156.0 MiB |

### GPU (NVIDIA RTX A5000, opt-in `--device gpu`)

| Workload | `snap-fast` CPU (16t) | `snap-fast` GPU | Ratio | Peak RSS (CPU -> GPU) |
| --- | ---: | ---: | ---: | ---: |
| `single` (100k reads, v0.2.0) | 1.748 s | 1.668 s | **1.05x** | 116.8 MiB -> 277.0 MiB |

### Accuracy & Parity

- Single-end mapping rate: **100.00%** (stock: 100.00%), coordinate accuracy within 5 bp: **100.00%** (stock: 100.00%).
- Paired-end mapping rate: **100.00%** (stock: 100.00%), proper-pair rate: **100.00%** (stock: 100.00%).
- Bit-exact SAM SHA-256 (`1t == 16t`, `auto == scalar == avx2`, `plain == .gz`, `CPU == GPU`): `2f0f94878c8eaf83845707f566ef04c9dfb280ba655ee3e2b98032baa7828250`.

## Known Limitations

- The `index` format (`SNAPFAST` v2) is self-contained and not binary-compatible with stock SNAP index files.
- On small 100k-read bacterial datasets, OS `mmap` page faults and file output flushing account for a large share of 16-thread wall time (~0.10–0.15 s).
- Single-threaded `single` (`1.620 s` vs `1.395 s`) is slightly slower than stock SNAP on this fixture; `index` (1.97x), `single` 16t (1.34x), `paired` 1t (1.27x), and `paired` 16t (1.35x) are all faster than stock.

## Building

```bash
# Pure-CPU release binary
cargo build --release --offline

# Optional dual CUDA 13 / CUDA 12 driver-API plugins
./scripts/build_cuda.sh dist/lib both
```

## License

MIT License. See `LICENSE`.
