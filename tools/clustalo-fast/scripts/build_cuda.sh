#!/usr/bin/env bash
# Build the two dlopen-able CUDA backends:
#   libclustalo_cuda.so       (CUDA 13: sm_75 sm_80 sm_86 sm_89 sm_90 sm_120 + compute_120 PTX)
#   libclustalo_cuda_cu12.so  (CUDA 12: sm_75 sm_80 sm_86 sm_89 sm_90 + compute_90 PTX)
# Usage: scripts/build_cuda.sh <out_dir>   (env: CUDA13_HOME, CUDA12_HOME)
# Static cudart + static libstdc++ so the libraries depend only on libc (and the driver at runtime).
# No -lineinfo / -G: the binaries carry no source paths.
set -euo pipefail
out=${1:?usage: build_cuda.sh <out_dir>}
here=$(cd "$(dirname "$0")/.." && pwd)
CUDA13_HOME=${CUDA13_HOME:-/usr/local/cuda-13}
CUDA12_HOME=${CUDA12_HOME:-/usr/local/cuda-12}
mkdir -p "$out"
work=$(mktemp -d "${TMPDIR:-/var/tmp}/clustalo-cuda-build.XXXXXX")
trap 'rm -rf "$work"' EXIT
cp "$here/csrc/clustalo_cuda.cu" "$here/include/clustalo_cuda.h" "$work/"
common=(-O3 -cudart static --shared -Xcompiler -fPIC -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc
        -std=c++17 --fmad=false -I.)
(
  cd "$work"
  "$CUDA13_HOME/bin/nvcc" "${common[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120 \
    clustalo_cuda.cu -o libclustalo_cuda.so
  "$CUDA12_HOME/bin/nvcc" "${common[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
    clustalo_cuda.cu -o libclustalo_cuda_cu12.so
  strip --strip-unneeded libclustalo_cuda.so libclustalo_cuda_cu12.so
)
cp "$work/libclustalo_cuda.so" "$work/libclustalo_cuda_cu12.so" "$out/"
echo "built: $out/libclustalo_cuda.so $out/libclustalo_cuda_cu12.so"
