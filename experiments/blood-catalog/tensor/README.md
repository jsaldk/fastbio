# One Tensor Core tile in assembly

For real encoder and attention measurements see the [matched CUDA comparison](compare/README.md).

[Device PTX](tile.ptx) · [Linux x86-64 host](launch.S) · [Test vectors](check.py)

The kernel computes a single 16 × 8 output tile with inner dimension 16.
Each of 32 lanes loads packed half-precision inputs from global memory and
participates in one `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
Each lane writes four FP32 values. One buffer holds A, B and the result.
The host supplies the PTX directly to the CUDA Driver API, which translates
the virtual instructions to device-specific SASS. The launcher needs
`libcuda.so.1` from the installed NVIDIA driver. It needs no CUDA C++,
CUDA runtime library, cuBLAS or Python at runtime.

Give the program a finite input stream of 768 little-endian bytes. The
first 512 bytes are A[16][16] as row-major FP16, followed by 256 bytes
of transposed B[8][16] as row-major FP16. On success stdout contains
512 bytes of row-major FP32. An input or output error exits 1. A driver
error exits 2. Use an allocated non-Puma GPU with compute capability 8.0
or newer and set D to an existing private scratch directory.

```bash
set -eu
as --64 launch.S -o "$D/launch.o"
cc -nostdlib -no-pie -Wl,-z,noexecstack -o "$D/tile" "$D/launch.o" -l:libcuda.so.1
python3 -B check.py "$D/tile"
```

Here `cc` only links the assembly object with the driver. The hardware test
requires byte equality for ten exactly representable integer tiles. It
does not measure performance or establish parity for arbitrary floating
point data. Real kernels need matched operand types, accumulation and
reduction order, followed by a byte comparison of the entire command.

The CPU workflow assembles the host, links [a driver test double](abi.c)
to exercise argument passing, error handling and I/O, and separately
assembles PTX with CUDA 12.6 for sm_80, sm_89 and sm_90. Disassembly must contain
`HMMA` on all three targets. The test double only copies a sentinel. It is
excluded from the actual executable and does not execute GPU arithmetic.
This tile is an isolated example, outside the count of published tools.
