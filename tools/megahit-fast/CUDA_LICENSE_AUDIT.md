# GPLv3 & NVIDIA CUDA License Audit (`megahit-fast`)

## 1. Repository License Isolation

- The parent repository harness (`cli/`, `install.sh`) is MIT-licensed.
- `tools/megahit-fast/` is a self-contained **GNU GPL v3.0 or later (`GPL-3.0-or-later`)** derivative of `voutcn/megahit@v1.2.9` (`d729cca1e201ca16749b67f750b0bc5465c9a990`).
- `tools/megahit-fast/` builds standalone executables (`megahit`, `megahit_core`, `megahit_core_popcnt`, `megahit_core_no_hw_accel`, `megahit_toolkit`) and an optional standalone shared library (`libmegahit_fast_cuda.so` / `libmegahit_fast_cuda_cu12.so`). No GPLv3 source or object file is linked into any MIT target.

## 2. Default CPU Build — Zero CUDA Dependency

- Default builds (`bash scripts/build_cpu.sh`) require only a standard C++11 compiler, CMake, OpenMP, zlib, and `libdl`.
- `megahit_core`, `megahit_core_popcnt`, and `megahit_core_no_hw_accel` link **zero** CUDA libraries (`ldd` shows only `libz`, `libgomp`, `libstdc++`, `libm`, `libgcc_s`, `libc`, `libdl`).
- Under the default `--device cpu` mode, `megahit_core` never calls `dlopen()` on `libmegahit_fast_cuda*.so` or `libcuda.so.1` (verified via `LD_DEBUG=libs`).

## 3. Optional CUDA Backend — GPLv3 + NVIDIA CUDA EULA Compliance

Linking proprietary static CUDA runtime archives (`libcudart_static.a`) or proprietary CUDA math libraries (`libcublas`, `libcufft`, etc.) into a GPLv3 binary creates a GPLv3 Section 1/6/7 licensing incompatibility because `libcudart_static.a` is not a "System Library" under GPLv3 Section 1 when statically bundled into the distributed binary, and the NVIDIA CUDA Toolkit EULA prohibits redistributing CUDA runtime code under GPLv3 terms.

`megahit-fast` avoids this conflict completely by design:

1. **Source-only repository distribution:** This PR and repository ship **source code and build scripts only** — zero compiled `.so`, `.o`, `.a`, `.cubin`, or `.fatbin` binaries are committed to git.
2. **Zero `libcudart_static.a` / zero CUDA Toolkit runtime linkage:**
   - `scripts/build_cuda.sh` compiles our own GPLv3 device kernels (`cuda/megahit_cuda_kernels.cu`) with `nvcc -O3 --fatbin` into a pure GPU machine-code/PTX fatbin containing only code compiled from our GPLv3 `.cu` source.
   - The host shared library `libmegahit_fast_cuda.so` (and `libmegahit_fast_cuda_cu12.so`) is compiled with plain `gcc -O3 -shared -fPIC cuda/megahit_cuda_driver.c -ldl`.
   - `cuda/megahit_cuda_driver.c` does **not** include `<cuda.h>` or `<cuda_runtime.h>`, does **not** link `-lcudart`, `-lcudart_static`, `-lcuda`, `-lcublas`, or any NVIDIA Toolkit library, and resolves CUDA Driver API entry points strictly at runtime via `dlopen("libcuda.so.1")` (the OS-installed NVIDIA graphics driver, a standard System Library provided by the host operating system / driver stack).
3. **Automated verification gate in `scripts/build_cuda.sh`:**
   - Every build runs `ldd` (confirming only `libc.so.6` / `libdl` / `ld-linux`) and checks `strings libmegahit_fast_cuda*.so | grep -i cudart` (must return 0 matches, failing the build otherwise).
4. **No NVIDIA proprietary headers redistributed:** Only the minimal public ABI typedefs and function-pointer prototypes required to invoke `dlsym` on `libcuda.so.1` appear in `cuda/megahit_cuda_driver.c`.
