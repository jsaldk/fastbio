# pear-fast

> **Original Tool:** PEAR v0.9.2 (Paired-End reAd mergeR)  
> **Original Authors:** Jiajie Zhang, Kassian Kobert, Tomáš Flouri, and Alexandros Stamatakis  
> **Paper:** *PEAR: a fast and accurate Illumina Paired-End reAd mergeR*, Bioinformatics 30(5):614–620 (2014) — [doi:10.1093/bioinformatics/btt593](https://doi.org/10.1093/bioinformatics/btt593)  
> **Upstream License:** CC BY-NC-SA 3.0 (this clean-room implementation is MIT-licensed)
>
> *This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite Zhang et al. (2014) when using `pear-fast` in published work.*

`pear-fast` is a clean-room, `std`-only Rust + C11 AVX-512/AVX2/scalar SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in replacement for PEAR paired-end Illumina read merging. It preserves the PEAR command-line interface, output filenames, consensus quality merging, short-insert read-through trimming, and OES statistical testing while adding transparent `.fastq.gz` input support, deterministic multi-threading (`-j 1 == -j N` byte-exact), and an opt-in GPU backend.

## Performance (Before -> After)

Measured head-to-head against stock PEAR v0.9.2 on realistic synthetic Illumina datasets (55% overlapping inserts, 15% short-insert read-through with 3' adapters, 20% non-overlapping pairs, 5% N-bearing reads, 5% low-quality 3' tails):

### CPU (AMD EPYC 7452, AVX2)

```text
Dataset            Mode                Speedup   Wall Time (Before -> After)   Peak RSS (Before -> After)   Parity vs Stock PEAR
-----------------  ------------------  --------  ----------------------------  ---------------------------  ----------------------------------------
200k PE 150bp      CPU 1 thread         22.4x    56.61s -> 2.53s               160 MiB -> 13 MiB            99.9995% calls, 100.00% seq/qual match
200k PE 150bp      CPU 16 threads        9.2x     4.06s -> 0.44s               160 MiB -> 73 MiB            99.9995% calls, 100.00% seq/qual match
100k PE 250bp      CPU 1 thread         30.3x    77.01s -> 2.54s               114 MiB -> 19 MiB            100.0000% byte-exact SHA256 match
100k PE 250bp      CPU 16 threads       14.6x     5.42s -> 0.37s               114 MiB -> 117 MiB           100.0000% byte-exact SHA256 match
```

### Opt-In GPU (`--device gpu`, Dual CUDA 13 & CUDA 12 `dlopen`)

Default mode (`--device cpu`) opens zero CUDA/NVIDIA shared libraries and uses `0 MiB` VRAM. Opt-in `--device gpu` (or `--gpu 1` / `--device auto`) dynamically loads `libpear_fast_cuda.so` (CUDA 13, `sm_75..120`) or `libpear_fast_cuda_cu12.so` (CUDA 12, `sm_75..90`) and produces **100% byte-identical outputs** to CPU (scalar / AVX2 / AVX-512):

```text
Dataset            GPU / Shim          Speedup vs Stock 1t   Wall Time (Before -> After)   Peak VRAM   Parity vs CPU & Stock
-----------------  ------------------  --------------------  ----------------------------  ----------  ----------------------------------------
200k PE 150bp      NVIDIA L40 (CU12)   33.3x                 56.61s -> 1.70s               478 MiB     100% byte-exact vs CPU (CU13 == CU12)
200k PE 150bp      RTX A5000 (CU12)    33.5x                 56.61s -> 1.69s               256 MiB     100% byte-exact vs CPU (CU13 == CU12)
100k PE 250bp      NVIDIA L40 (CU12)   50.3x                 77.01s -> 1.53s               478 MiB     100% byte-exact vs CPU & Stock PEAR
100k PE 250bp      RTX A5000 (CU13)    50.3x                 77.01s -> 1.53s               256 MiB     100% byte-exact vs CPU & Stock PEAR
```

*Note: On 16-core CPUs, the AVX2/AVX-512 branch-and-bound SIMD kernel finishes 200k PE 150bp pairs in `0.44s`, faster than end-to-end GPU process startup + CUDA context initialization (`~0.3s` + host packing). `--device gpu` shines on single-core host allocations (`-j 1`) or multi-million-read batches where GPU warp-level alignment amortizes context startup.*

## Drop-In Usage

`pear-fast` (and the `wrappers/pear` drop-in shim) accepts standard PEAR v0.9.2 flags, plus seamless `.fastq.gz` inputs, `-k` (keep original unassembled reverse orientation), `-z` (treat `N` as matching), and `-c` (quality cap):

```bash
# Exact drop-in PEAR command (uncompressed or .fastq.gz)
pear-fast -f R1.fastq.gz -r R2.fastq.gz -o merged -j 16

# Common options
pear-fast -f R1.fastq -r R2.fastq -o merged \
  -v 10 -p 0.01 -n 50 -m 0 -s 2 -g 1 -q 20 -t 50 -u 0.1 -b 33 -c 40 -j 16

# Keep original orientation of unassembled reverse reads
pear-fast -f R1.fastq -r R2.fastq -o merged -k -j 16

# Opt-in GPU acceleration (or auto fallback to CPU)
pear-fast --device gpu  -f R1.fastq -r R2.fastq -o merged -j 16
pear-fast --device auto -f R1.fastq -r R2.fastq -o merged -j 16

# Force a specific CPU SIMD dispatch level
pear-fast --simd avx512 -f R1.fastq -r R2.fastq -o merged -j 16
pear-fast --simd scalar -f R1.fastq -r R2.fastq -o merged -j 16
```

### Output Files

- `<output>.assembled.fastq` — Merged paired-end reads with consensus base calls and merged Phred quality scores.
- `<output>.unassembled.forward.fastq` — Unmerged forward reads.
- `<output>.unassembled.reverse.fastq` — Unmerged reverse reads (reverse-complemented by default to match PEAR v0.9.2, or original orientation with `-k`).
- `<output>.discarded.fastq` — Pairs discarded by quality trimming (`-q`/`-t`) or uncalled-base ratio (`-u`).

## Build from Source

### Pure-CPU Binary (Zero External Dependencies)

Requires Rust 1.70+ and a C11 compiler (`cc`/`gcc`/`clang`):

```bash
cargo test
cargo build --release
# Binary: target/release/pear-fast (links only libc, libm, libgcc_s)
```

### Optional Dual CUDA 13 / CUDA 12 Shims

Place `libpear_fast_cuda.so` and/or `libpear_fast_cuda_cu12.so` alongside the binary or in `../lib/`:

```bash
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

## License

MIT License — see [LICENSE](LICENSE).
