# bwamem-fast

> **Original tool:** [BWA](https://github.com/lh3/bwa) — `bwa mem` / `bwa index`, version 0.7.17-r1188
> **Original author:** Heng Li
> **Paper:** Li H. (2013) *Aligning sequence reads, clone sequences and assembly contigs with BWA-MEM.* [arXiv:1303.3997](https://arxiv.org/abs/1303.3997)
> **Upstream license:** GPL-3.0 (this port is GPL-3.0 as well, see `LICENSE`)
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

`bwamem-fast` is a from-scratch Rust port of BWA-MEM 0.7.17 that produces **the same SAM records,
byte for byte**, as `bwa mem`: same positions, CIGARs, MAPQ, flags, mate fields and `NM`/`MD`/`AS`/`XS`/`XA`/`SA` tags.
It reads the standard BWA index files (`.amb .ann .bwt .pac .sa`), so an index built by `bwa index` works
unchanged, and its own `index` command writes byte-identical index files.

The speed comes from:

- **CPU:** FM-index searches for 16 reads interleaved as coroutines with memory prefetch, so cache misses
  overlap instead of stalling. The index lives in transparent huge pages. Smith-Waterman extension and
  mate rescue run on exact AVX2 / AVX-512BW kernels, picked at runtime by CPUID, with a scalar fallback (`BWAMEM_FAST_SIMD=scalar|avx2` forces a level).
- **GPU (optional):** a `dlopen`-loaded CUDA engine does batched SMEM seeding and suffix-array lookups
  on the GPU, while the CPU threads extend and pair the previous batch. Without a GPU, or with
  `CUDA_VISIBLE_DEVICES=""`, it falls back to the CPU path and the output is unchanged.

## Performance

GRCh38 primary assembly (193 sequences, 3.1 Gbp). 500,000 simulated 150 bp read pairs
(`wgsim -S 11 -N 500000 -1 150 -2 150 -e 0.005 -r 0.001 -R 0.15`). Wall time is end to end,
including index loading. Upstream and `bwamem-fast` ran on the same machine with the same `-t`.

**GPU** — NVIDIA RTX A5000 (24 GiB) + Intel Xeon E5-2680 v4, `-t 16`, `--device cuda`

| Mode        | Speedup   | Time before → after | Throughput before → after       | Host RAM before → after | VRAM before → after | Parity vs `bwa mem`        |
|-------------|-----------|---------------------|---------------------------------|-------------------------|-------------|----------------------------|
| single-end  | **2.19x** | 21.08 s → 9.63 s    | 23.7k → 51.9k reads/s           | 5.68 → 6.20 GiB         | 0 → 8.0 GiB | 499,979 / 499,979 identical |
| paired-end  | **2.26x** | 44.67 s → 19.78 s   | 22.4k → 50.6k reads/s           | 6.30 → 6.99 GiB         | 0 → 8.0 GiB | 999,958 / 999,958 identical |

**CPU** — AMD EPYC 7702, `-t 24`, `--device cpu`

| Mode        | Speedup   | Time before → after | Throughput before → after       | Host RAM before → after | Parity vs `bwa mem`        |
|-------------|-----------|---------------------|---------------------------------|-------------------------|----------------------------|
| single-end  | **2.70x** | 16.64 s → 6.17 s    | 30.0k → 81.0k reads/s           | 5.64 → 5.81 GiB         | 499,979 / 499,979 identical |
| paired-end  | **2.47x** | 29.99 s → 12.13 s   | 33.3k → 82.4k reads/s           | 6.26 → 6.59 GiB         | 999,958 / 999,958 identical |

The output is also identical between GPU and CPU mode, between the CUDA 13 and CUDA 12 builds, and
between thread counts, and the AVX-512BW, AVX2 and scalar kernels agree. On the Xeon node, CPU-only
mode gives 1.46x (SE and PE) over upstream; with all GPUs hidden and 8 threads pinned to one core it
still completes promptly.

Only seeding runs on the GPU. Chaining, banded Smith-Waterman extension, pairing and SAM formatting
still run on the CPU, so GPU mode beats CPU mode only when the host CPU is weak. Moving extension
onto the GPU is the next step toward larger GPU gains.

## What's new in 0.2.0

- Zero compiler and Clippy warnings (`cargo clippy --all-targets -- -D warnings` clean).
- `bwt::occ4_2` computes same-block occurrence counts incrementally (`count4_range`) instead of recounting from block offset 0.
- `mem::aln2sam` borrows alignment records and reserves output capacity instead of cloning `cigar`/`md`/`xa` buffers per read; `mem::kputw` uses a stack buffer instead of allocating a `Vec<u8>` per integer; `mem::gen_cigar2` borrows forward-strand queries without copying.
- CPU is the default (`--device cpu`, 0 MiB VRAM, zero `libcuda` loads); CUDA is opt-in via `--device cuda` / `--device gpu` (or `BWAMEM_FAST_GPU=1`).
- Verified on a synthetic 10 Mbp multi-contig reference with 200k simulated PE150 read pairs (`-t 16 -K 10000000`, AMD EPYC 7452, CPU mode) vs BWA 0.7.17-r1188: `index` **1.94x** (7.42 s → 3.83 s, byte-identical `.amb .ann .bwt .pac .sa`), single-end **5.95x** (5.24 s → 0.88 s, 153 → 148 MiB RSS, bit-exact), paired-end **4.66x** (7.87 s → 1.69 s, 187 → 179 MiB RSS, bit-exact).

## Drop-in usage

The command line is the same as `bwa`. Use `wrappers/bwa` as a drop-in `bwa`.

```bash
# build an index (byte-identical to `bwa index`; an existing BWA index can be used as-is)
bwamem-fast index ref.fa

# single-end and paired-end mapping, exactly like `bwa mem`
bwamem-fast mem -t 16 ref.fa reads.fq > out.sam
bwamem-fast mem -t 16 -R '@RG\tID:s1\tSM:s1' ref.fa r1.fq.gz r2.fq.gz > out.sam

# extra options
bwamem-fast mem --device cpu|cuda|gpu|auto ...   # default cpu; pass cuda/gpu or BWAMEM_FAST_GPU=1 to opt into GPU
bwamem-fast --info                           # show CPU SIMD level and GPU/CUDA library found
CUDA_VISIBLE_DEVICES="" bwamem-fast mem ...  # force the CPU path
```

All `bwa mem` options from 0.7.17 are accepted (`-k -w -d -r -y -c -D -W -m -S -P -A -B -O -E -L -U -x -p
-R -H -o -j -5 -q -K -v -T -h -a -C -V -Y -M -I`). Like upstream, results depend on `-t` (through the
batch size used for insert-size estimation) unless `-K` is given.

Environment overrides: `BWAMEM_FAST_DEVICE=cpu|cuda|auto`, `BWAMEM_FAST_CUDA_LIB=/path/to/libbwamemfast_cuda*.so`.

## Requirements and build

- Linux x86-64. The binary links only `libc`, `libm` and `libgcc_s`. It targets the `x86-64-v2` baseline
  and selects AVX2 or AVX-512BW at runtime, so the same binary runs on any x86-64 server.
- GPU (optional): an NVIDIA driver supporting CUDA 13 (`libbwamemfast_cuda.so`: sm_75, 80, 86, 89, 90, 120
  + compute_120 PTX) or CUDA 12 (`libbwamemfast_cuda_cu12.so`: sm_75 to sm_90 + compute_90 PTX). The CUDA
  runtime is statically linked into these libraries, so only `libcuda.so.1` from the driver is needed.
  They are searched next to the binary and in `../lib`.

```bash
cargo build --release                                    # bwamem-fast binary
scripts/build_cuda.sh lib/ /usr/local/cuda-13 /usr/local/cuda-12   # both CUDA engines (optional)
scripts/build_dist.sh dist/                              # bin/ lib/ include/ wrappers/ + SHA256SUMS
cargo test --release
```

`include/bmf_cuda.h` documents the C ABI of the CUDA engine.
