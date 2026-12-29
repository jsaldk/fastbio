# LF offsets from decoded bytes

Opt-in experiment for sharing a line scan between readers. Feed plain or already
decompressed bytes. Each bit marks one LF. For byte position i read bit i % 8 of
output[i / 8] using integer division, least significant bit first. CR, NUL and
every other byte pass unmarked. There is no implicit LF at EOF. The final byte
has zero high padding. No header, sequence or file format interpretation occurs.

The CPU entry point is `int lf_bitmap(const uint8_t *src, size_t n, uint8_t *dst)`.
Pass disjoint readable input and writable output of ceil(n/8) bytes. Return zero
on success. Handle short reads by advancing the absolute base by the actual
input count. Expand each chunk separately if the count is unaligned to 8 bytes.
See `iter_lf_offsets` in check.py for a bounded streaming consumer. Its 64 KiB
input chunk uses 8 KiB of output space. The parity harness separately keeps the
entire input and oracle in memory for verification.

## Replay on Linux

Run in this directory with a local input. Python 3 and a C compiler are enough
for the control. Add any combination of the following optional switches.

```sh
python3 check.py /path/to/DB.fasta --asm
python3 check.py /path/to/DB.fasta --rust --blood --cuda
```

- `--asm` requires System V x86-64 AVX2. Four unaligned 32-byte loads feed
  four masks per bulk iteration, then full 32-byte words and a scalar tail.
- `--rust` requires rustc with edition 2021 support. Runtime AVX2 detection
  selects a 32-byte loop. The fallback handles any remaining bytes.
- `--blood` builds a separate CLI. It packs bits continuously across reads
  and writes one binary bitmap to stdout. Only parity is checked.
- `--cuda` requires nvcc and a compatible GPU. Launch the device kernel with
  256 threads per block over nonempty input and round up the block count.
  Every warp votes on 32 bytes. Only valid output bytes are stored. The opt-in
  host bridge stages up to 64 KiB solely for parity. It is excluded from timing.

The CPU and CUDA bridge checks use inaccessible pages immediately after
input and output to catch host overreads and overwrites. These pages cannot
check GPU memory. Use device sanitization before drawing conclusions about CUDA.
No switches change installed tools, dispatch policy or reader behavior.

## One public replay

[MMseqs2 DB.fasta](https://github.com/soedinglab/MMseqs2/blob/7a7ac874432c0cfead8e46ed43b76ce36347c3a5/examples/DB.fasta)
at blob `1689f24943ff3df1f949a232b17757d398205028` has 11,434,968 bytes
and 40,000 LFs. The memchr control and assembly matched the Python bytes.find
oracle on the complete packed output, all LF offsets with 65,535-byte chunks
and 258 guarded tail lengths from 0 through 257. Rust, Blood and CUDA have
source implementations awaiting toolchain checks.

The paired median AVX2 speedup over the memchr bitmap was **2.18×** on one
pinned logical CPU of a shared AMD EPYC 9V74, GCC 14.2, CPython 3.12.16.
Median wall times per scan were 1.348 ms for memchr and 0.643 ms for AVX2.
The median of paired ratios differs from the ratio of medians. All 20 wall
pairs favored AVX2. See [samples and hashes](replay.json).

Each arm scans the same resident bytes eight times in 64 KiB chunks, reusing
the destination. Alternate order, discard the first three pairs, retain twenty.
Timing includes Python call overhead and packed writes. It excludes disk,
decompression, offset expansion, downstream parsing and model execution.
The measurement applies only to this fixture and this byte-scanning primitive.
