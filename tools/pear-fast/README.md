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
200k PE 150bp      CPU 1 thread         38.8x    56.61s -> 1.46s               160 MiB -> 13 MiB            99.9995% calls, 100.00% seq/qual match
200k PE 150bp      CPU 16 threads       11.3x     4.06s -> 0.36s               160 MiB -> 77 MiB            99.9995% calls, 100.00% seq/qual match
100k PE 250bp      CPU 1 thread         66.4x    77.01s -> 1.16s               114 MiB -> 19 MiB            100.0000% byte-exact SHA256 match
100k PE 250bp      CPU 16 threads       18.1x     5.42s -> 0.30s               114 MiB -> 124 MiB           100.0000% byte-exact SHA256 match
```

### v0.1.0 -> v0.2.0 Upgrade (Same CPU, Back-to-Back)

Inlined per-ISA alignment dispatch (removing ~280 indirect calls per pair), zero-`N` SIMD fast path (unaligned loads only), 256-byte encoding/complement LUTs, recycled worker scratch buffers, zero-copy FASTQ line scanning without double buffering, and slicing-by-8 CRC32 + bulk back-reference deflate decoding:

```text
Dataset               Threads   Speedup   Wall Time (v0.1.0 -> v0.2.0)   Peak RSS (v0.1.0 -> v0.2.0)   Parity vs v0.1.0
--------------------  --------  --------  -----------------------------  ----------------------------  ----------------
200k PE 150bp (.fq)      1       1.92x    2.80s -> 1.46s                 13.0 MiB -> 13.0 MiB          100% SHA256 exact
200k PE 150bp (.fq)      8       1.05x    0.58s -> 0.55s                 39.0 MiB -> 41.0 MiB          100% SHA256 exact
200k PE 150bp (.fq)     16       1.25x    0.45s -> 0.36s                 74.0 MiB -> 77.0 MiB          100% SHA256 exact
200k PE 150bp (.gz)      1       2.02x    6.05s -> 2.99s                 13.0 MiB -> 14.0 MiB          100% SHA256 exact
200k PE 150bp (.gz)      8       1.45x    1.73s -> 1.19s                 40.0 MiB -> 42.0 MiB          100% SHA256 exact
200k PE 150bp (.gz)     16       1.40x    1.60s -> 1.14s                 75.0 MiB -> 79.0 MiB          100% SHA256 exact
100k PE 250bp (.fq)      1       2.01x    2.33s -> 1.16s                 19.0 MiB -> 19.0 MiB          100% SHA256 exact
100k PE 250bp (.fq)      8       1.35x    0.46s -> 0.34s                 63.0 MiB -> 65.0 MiB          100% SHA256 exact
100k PE 250bp (.fq)     16       1.13x    0.34s -> 0.30s                121.0 MiB -> 124.0 MiB         100% SHA256 exact
100k PE 250bp (.gz)      1       1.76x    4.23s -> 2.40s                 20.0 MiB -> 19.0 MiB          100% SHA256 exact
100k PE 250bp (.gz)      8       1.44x    1.43s -> 0.99s                 64.0 MiB -> 69.0 MiB          100% SHA256 exact
100k PE 250bp (.gz)     16       1.40x    1.30s -> 0.93s                124.0 MiB -> 126.0 MiB         100% SHA256 exact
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
