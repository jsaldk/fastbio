# mash-fast

A clean-room, zero-dependency, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) replacement for **Mash v2.1** delivering **4.6x–13.8x matched-thread CPU speedup** (**52x–67x** vs single-threaded upstream) with **100% bidirectional `.msh` Cap'n Proto interoperability**, **byte-exact distance/p-value/screen/sketch parity**, deterministic multi-threading (`-p 1 == -p 16`), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Attribution & License

`mash-fast` is an independent clean-room reimplementation of the CLI, Cap'n Proto `.msh` format, and MinHash algorithms of **Mash v2.1** (BSD-3-Clause License). All scientific credit belongs to the original authors — please cite their paper:

> Brian D. Ondov, Todd J. Treangen, Páll Melsted, Adam B. Mallonee, Nicholas H. Bergman, Sergey Koren, and Adam M. Phillippy. *Mash: fast genome and metagenome distance estimation using MinHash.* **Genome Biology**, 17:132, June 2016. https://doi.org/10.1186/s13059-016-0997-x

Licensed under the BSD-3-Clause License (see [LICENSE](LICENSE)).

## Performance

Measured head-to-head against unmodified upstream **Mash v2.1** on realistic bacterial genome datasets (50 x 5 Mbp genomes = 250 Mbp plain `.fna` and gzipped `.fna.gz`, 500x500 and 1000x1000 `.msh` all-vs-all comparisons, 50-genome reference screening against 100,000 x 150 bp `.fastq.gz` reads, and 20,000 x 400 aa = 8 Maa protein sketching). All timings are medians of 5 interleaved repetitions on a 128-core x86_64 AVX2 host, with **100% byte-exact output parity** and **100% bidirectional `.msh` compatibility** verified on every workload.

```text
Workload                               | Thr | Mash 2.1  | mash-fast | Speedup | Orig RSS  | Fast RSS  | Parity
---------------------------------------+-----+-----------+-----------+---------+-----------+-----------+-------
sketch 50x5Mbp .fna (250 Mbp)          |  1t |   12.284s |    1.707s |   7.20x |   15.9 MB |   16.1 MB | EXACT
sketch 50x5Mbp .fna (250 Mbp)          | 16t |    1.323s |    0.235s |   5.64x |  149.0 MB |  158.8 MB | EXACT
sketch 50x5Mbp .fna.gz (250 Mbp)       |  1t |   12.721s |    2.418s |   5.26x |   16.1 MB |   33.0 MB | EXACT
sketch 50x5Mbp .fna.gz (250 Mbp)       | 16t |    1.239s |    0.235s |   5.26x |  148.0 MB |  157.7 MB | EXACT
dist 500x500 .msh (250k pairs)         |  1t |    4.540s |    0.548s |   8.29x |   14.2 MB |   13.0 MB | EXACT
dist 500x500 .msh (250k pairs)         | 16t |    0.894s |    0.068s |  13.23x |   14.0 MB |   20.0 MB | EXACT
dist 1000x1000 .msh (1M pairs)         | 16t |    3.332s |    0.242s |  13.76x |   25.0 MB |   75.0 MB | EXACT
triangle 500 .msh (125k pairs)         |  1t |    2.459s |    0.308s |   7.97x |    9.0 MB |    9.0 MB | EXACT
triangle 500 .msh (125k pairs)         | 16t |    0.272s |    0.039s |   6.94x |   10.0 MB |    9.0 MB | EXACT
screen 50 ref vs 100k .fastq.gz        |  1t |    1.368s |    0.161s |   8.49x |   14.5 MB |    5.0 MB | EXACT
screen 50 ref vs 100k .fastq.gz        | 16t |    0.438s |    0.096s |   4.57x |   24.5 MB |    6.0 MB | EXACT
sketch -a 20k proteins (8 Maa)         |  1t |    0.261s |    0.057s |   4.60x |    2.0 MB |    2.0 MB | EXACT
sketch -a 20k proteins (8 Maa)         | 16t |    0.260s |    0.050s |   5.21x |    2.0 MB |   10.0 MB | EXACT
```

At 16 threads, `mash-fast` sketches **1.06 Gbp/s** of bacterial genomes (**52x** faster than single-threaded Mash v2.1) and computes **4.1M pairwise genome distances/sec** (**67x** faster than single-threaded Mash v2.1 on 500x500 `.msh`), while screening 100k `.fastq.gz` reads in **96 ms** with **4x less RAM** (`24.5 MB -> 6.0 MB`).

### v0.2.0 Optimizations (vs v0.1.0)

Measured head-to-head against `mash-fast v0.1.0` (median of 5 interleaved runs on a 128-core x86_64 AVX2 host, synthetic 50 x 5 Mbp bacterial genomes, 500x500 `.msh` all-vs-all, 100k x 150 bp `.fastq.gz` screen, and 20k x 400 aa proteins). Every output is SHA-256 byte-exact vs `v0.1.0` and deterministic (`-p 1 == -p 16`).

```text
Workload                 | Thr | v0.1.0(s) | v0.2.0(s) | Speedup | v0.1.0 RSS | v0.2.0 RSS | Parity
-------------------------+-----+-----------+-----------+---------+------------+------------+-------
sketch 50x5Mbp .fna      |  1t |    1.5465 |    1.3117 |   1.18x |    16.1 MB |    16.1 MB | EXACT
sketch 50x5Mbp .fna      |  8t |    0.2444 |    0.2173 |   1.12x |    82.0 MB |    82.0 MB | EXACT
sketch 50x5Mbp .fna      | 16t |    0.1637 |    0.1518 |   1.08x |   162.0 MB |   161.0 MB | EXACT
sketch 50x5Mbp .fna.gz   |  1t |    2.2304 |    2.0010 |   1.11x |    23.1 MB |    27.9 MB | EXACT
sketch 50x5Mbp .fna.gz   | 16t |    0.2133 |    0.1993 |   1.07x |   162.0 MB |   162.0 MB | EXACT
dist 500x500 .msh        |  1t |    0.5940 |    0.5147 |   1.15x |    13.1 MB |    13.1 MB | EXACT
dist 500x500 .msh        |  8t |    0.1194 |    0.1052 |   1.13x |    38.1 MB |    38.1 MB | EXACT
dist 500x500 .msh        | 16t |    0.0722 |    0.0637 |   1.13x |    29.1 MB |    29.1 MB | EXACT
dist -t 500x500 .msh     | 16t |    0.0625 |    0.0541 |   1.16x |    13.1 MB |    13.1 MB | EXACT
triangle 500 .msh        |  1t |    0.2994 |    0.2610 |   1.15x |     9.0 MB |     9.0 MB | EXACT
triangle 500 .msh        |  8t |    0.0523 |    0.0440 |   1.19x |     9.0 MB |     9.0 MB | EXACT
triangle 500 .msh        | 16t |    0.0342 |    0.0305 |   1.12x |     9.0 MB |     9.0 MB | EXACT
screen 50 ref vs 100k gz |  1t |    0.1586 |    0.1519 |   1.04x |     4.0 MB |     4.0 MB | EXACT
screen 50 ref vs 100k gz | 16t |    0.0834 |    0.0827 |   1.01x |     5.0 MB |     5.0 MB | EXACT
```

Key changes in `v0.2.0`:
- **Hybrid AVX2 + scalar ILP MurmurHash3_x64_128 (`csrc/mash_simd_avx2.c`)**: processes 12 canonical `k=17..24` k-mers per iteration by running 8 AVX2 lanes (`vpmuludq` on FP ports) concurrently with 4 scalar lanes (`imul` on integer ALU ports), unlocking ~1.18x faster single-thread DNA sketching without AVX-512.
- **L1-resident `DistTables` and zero-allocation formatting (`src/commands.rs`, `src/math.rs`)**: precomputes `lgamma`, Mash distance floats, and formatted ASCII distance strings once per `max_size` sketch window; checks `max_distance` before computing binomial p-values; formats integers and floats directly into reusable byte buffers (`push_u32`, `fmt_cpp_g6_buf`).
- **Leaner `SeqReader` enum (`src/seqio.rs`)** and clippy cleanup across `src/capnp.rs`, `src/math.rs`, `src/seqio.rs`, `src/sketch.rs`, and `src/main.rs`.

### v0.2.1 Optimizations (Streaming Sketching + Compact Lock-Free Dist/Triangle Index)

Measured head-to-head against `mash-fast v0.2.0` (median of 3 interleaved runs after warmup on an x86-64 AVX2 host, real metagenomic/protein FASTA and bacterial genome sets: `32`-slice plain/gzip `.fna`, `46.8 Mbp` multi-contig metagenome, `40k` proteins, `1000`-sketch `-i` & `1000 x 1000` `dist`/`triangle`, `200`-clone dense stress test, `screen`, and single-core oversubscribed `taskset -c 0 -p 8`). Every workload (`36/36`) is **100% SHA-256 byte-exact** across thread counts and SIMD/scalar (`MASH_SIMD=scalar`) modes with **zero RSS regressions**.

```text
Workload                     | Thr | v0.2.0(s) | v0.2.1(s) | Speedup | v0.2.0 RSS | v0.2.1 RSS | Parity
-----------------------------+-----+-----------+-----------+---------+------------+------------+-------
sketch 32-slice .fna         |  1t |    0.3934 |    0.3815 |   1.03x |    3.6 MiB |    3.7 MiB | EXACT
sketch 32-slice .fna         | 16t |    0.0615 |    0.0610 |   1.01x |    9.1 MiB |    6.1 MiB | EXACT
sketch 32-slice .fna.gz      | 16t |    0.0813 |    0.0788 |   1.03x |   13.2 MiB |   11.1 MiB | EXACT
sketch 46.8Mbp multi-FASTA   |  1t |    0.3686 |    0.3648 |   1.01x |    3.6 MiB |    3.2 MiB | EXACT
sketch 46.8Mbp multi-FASTA   |  8t |    0.1223 |    0.0559 |   2.19x |   49.1 MiB |    3.6 MiB | EXACT
sketch 46.8Mbp multi-FASTA   | 16t |    0.1010 |    0.0464 |   2.18x |   48.8 MiB |    4.2 MiB | EXACT
sketch -a 40k proteins       |  1t |    0.0309 |    0.0282 |   1.10x |    2.6 MiB |    3.1 MiB | EXACT
sketch -a 40k proteins       |  8t |    0.0190 |    0.0111 |   1.70x |    5.7 MiB |    2.7 MiB | EXACT
sketch -i 1000 seqs          | 16t |    0.0516 |    0.0443 |   1.16x |   33.3 MiB |   19.1 MiB | EXACT
dist 1000x1000 default       |  1t |    1.7559 |    0.1457 |  12.05x |   25.6 MiB |   25.6 MiB | EXACT
dist 1000x1000 default       |  8t |    0.2968 |    0.0925 |   3.21x |   49.6 MiB |   26.1 MiB | EXACT
dist 1000x1000 default       | 16t |    0.1945 |    0.0975 |   2.00x |   49.6 MiB |   26.1 MiB | EXACT
dist -t 1000x1000 tabular    |  1t |    1.7179 |    0.0967 |  17.77x |   25.6 MiB |   25.5 MiB | EXACT
dist -t 1000x1000 tabular    | 16t |    0.1706 |    0.0780 |   2.19x |   26.1 MiB |   26.1 MiB | EXACT
dist -d 0.05 1000x1000       |  1t |    1.7011 |    0.0925 |  18.40x |   25.6 MiB |   25.6 MiB | EXACT
dist -d 0.05 1000x1000       |  8t |    0.2559 |    0.0796 |   3.22x |   29.1 MiB |   26.1 MiB | EXACT
dist -d 0.05 1000x1000       | 16t |    0.1628 |    0.0703 |   2.32x |   26.1 MiB |   26.1 MiB | EXACT
triangle 1000 default        |  1t |    0.8446 |    0.0781 |  10.81x |   17.6 MiB |   17.6 MiB | EXACT
triangle 1000 default        |  8t |    0.1314 |    0.0645 |   2.04x |   17.6 MiB |   17.6 MiB | EXACT
triangle 1000 default        | 16t |    0.0828 |    0.0539 |   1.54x |   17.6 MiB |   17.6 MiB | EXACT
triangle -E 1000 edge list   |  1t |    0.8679 |    0.1065 |   8.15x |   17.6 MiB |   17.6 MiB | EXACT
triangle -E 1000 edge list   | 16t |    0.0964 |    0.0608 |   1.59x |   19.6 MiB |   17.6 MiB | EXACT
dist 200x200 dense clones    |  8t |    0.0230 |    0.0213 |   1.08x |    7.3 MiB |    7.3 MiB | EXACT
triangle 200 dense clones    |  8t |    0.0119 |    0.0120 |   0.99x |    5.1 MiB |    5.1 MiB | EXACT
```

Key changes in `v0.2.1`:
- **Bounded 128 KiB streaming chunking & direct `pread` parallel FASTA sketching (`src/seqio.rs`, `src/sketch.rs`)**: eliminates full-contig/full-file buffering in both single-file and multi-file sketching (cutting single-file multi-FASTA 8t/16t RSS `11.6x–13.6x` from `49.1 -> 3.6 MiB` while speeding up 8t/16t sketching `2.18x–2.19x`), with FIFO-safe `metadata().is_file()` checks and bounded streaming queues for `.gz`/FASTQ/stdin.
- **Compact 2-pass lock-free `u32` inverted index & ring-buffer `OrderedRowWindow` (`src/commands.rs`)**: builds directly into a flat `Vec<AtomicU32>` (`4 bytes/hash`, zero intermediate partition buffers, staying strictly at or below `.msh` load RSS across all `dist`/`triangle` modes — cutting 8t/16t default `dist` RSS `1.90x` from `49.6 -> 26.1 MiB` and filtered `dist -d 0.05` 16t RSS from `38.8` back down to `26.1 MiB`) while skipping provably disjoint pairs (`8.15x–18.40x` at 1t, `1.54x–3.22x` at 8t–16t), with an `O(1)` dense-clone pre-check and per-bucket fallback keeping dense-clone workloads regression-free and 100% bit-exact.
- **12-way hybrid AVX2 + scalar ILP protein `k = 9..15` hashing (`csrc/mash_simd_avx2.c`)** and optional `MASH_SIMD=scalar|avx2|avx512` runtime dispatch override (`csrc/mash_simd_dispatch.c`).

## Architecture

- **Runtime-dispatched C11 SIMD (`csrc/mash_simd_{avx512,avx2,base,dispatch}.c`)**:
  - Detects AVX-512F/BW/VL/DQ, AVX2, or scalar fallback at startup via `__builtin_cpu_supports`, compiling each ISA in an isolated translation unit (no `-march=native` portability hazards).
  - **L1-resident tiled DNA preprocessing & 8-way interleaved MurmurHash3_x64_128**: 32/64-byte SIMD uppercase + validation + reverse-complement in 16 KiB L1-resident tiles feeding branchless 8-way canonical k-mer selection and vectorized `MurmurHash3_x64_128` with fused threshold pruning (rejecting >99.9% of k-mers inside SIMD registers before touching the heap).
  - **SIMD block-skipping sorted-array intersection**: 4x4 AVX2 and 8x8 AVX-512 vectorized intersection for `mash dist` and `mash triangle` with exact union-bounded Jaccard semantics.
- **Native pure-Rust Cap'n Proto `.msh` codec (`src/capnp.rs`)**:
  - Zero external `libcapnp` dependency; reads single-segment and multi-segment `.msh` files (including far and double-far pointers) and writes canonical Mash v2.1 `.msh` files readable by upstream Mash v2.1 (`32-bit` and `64-bit` hashes plus `counts32`).
- **Cache-friendly flat open-addressed `mash screen` index (`src/commands.rs`)**:
  - Combined `max(query_max_hash, pool_minhash_threshold)` SIMD pre-filter rejects >99.9% of read k-mers before hash table lookup, with exact winner-takes-all (`-w`) reallocation, 6-frame protein translation, and deadlock-free bounded worker queues.
- **Zero external runtime dependencies**: pure-Rust `flate2` (`zlib-rs` backend) eliminates dynamic `libz.so`; `ldd` reports only `libc`, `libm`, `libgcc_s`, and `ld-linux`.

## Supported Mash v2.1 Subcommands & Flags

- **`mash sketch`**: `-k` (1..=32, default 21), `-s` (default 1000), `-S` seed (default 42), `-i` individual sequences, `-r` reads mode, `-m` min copies, `-b` Bloom filter size, `-c` target coverage, `-g` genome size, `-p` threads, `-o` output prefix, `-l` list of files, `-a` amino acid alphabet (`-k 9`), `-n` preserve strand, `-z` custom alphabet, `-Z` preserve case, `-I` ID override, `-C` comment override, `-w` warning probability, stdin (`-`), plain & `.gz` FASTA/FASTQ.
- **`mash dist`**: `-p` threads, `-v` max p-value, `-d` max distance, `-t` tabular output, `-l` list input, plus sketching flags for `.msh` vs `.msh`, `.msh` vs FASTA/FASTQ, and FASTA vs FASTA.
- **`mash triangle`**: `-p` threads, `-l` list input, `-C` comments as labels, `-E` edge list, plus sketching flags.
- **`mash screen`**: `-p` threads, `-w` winner-takes-all, `-i` min identity, `-v` max p-value, 6-frame nucleotide-to-protein screening, plain & `.gz` pools.
- **`mash paste`**: `-l` list input, merge multiple `.msh` files into one `.msh`.
- **`mash info`**: default padded summary, `-H` header only, `-t` tabular, `-c` count histograms, `-d` JSON dump.
- **`mash bounds`**, `--version` (`2.1`), `--license`, `-h`/`--help`.

## Building & Drop-in Usage

```bash
cargo build --release
```

Drop-in wrapper (safe to symlink into any `PATH` directory):

```bash
wrappers/mash sketch -p 16 -o genomes genomes/*.fna.gz
wrappers/mash dist -p 16 genomes.msh genomes.msh
wrappers/mash triangle -p 16 genomes.msh
wrappers/mash screen -w -p 16 genomes.msh metagenome_reads.fastq.gz
wrappers/mash info -d genomes.msh
```
