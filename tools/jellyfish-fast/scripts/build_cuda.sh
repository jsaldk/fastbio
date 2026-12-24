#!/usr/bin/env bash
# Build dual CUDA 13 and CUDA 12 shared libraries loaded via dlopen at runtime:
#   libjellyfish_fast_cuda.so      : CUDA 13 (sm_75,80,86,89,90,120 + compute_120 PTX)
#   libjellyfish_fast_cuda_cu12.so : CUDA 12 (sm_75,80,86,89,90 + compute_90 PTX)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="$(mkdir -p "${1:?usage: build_cuda.sh <outdir> [cuda13_root] [cuda12_root]}" && cd "$1" && pwd)"
cu13="${2:-${CUDA13_HOME:-/usr/local/cuda-13}}"
cu12="${3:-${CUDA12_HOME:-/usr/local/cuda-12}}"
work="$(mktemp -d "${TMPDIR:-/var/tmp}/jellyfish-fast-cuda.XXXXXX")"
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/cuda" "$work/include" "$work/tmp"
cp "$here/cuda/jellyfish_fast_cuda.cu" "$work/cuda/jellyfish_fast_cuda.cu"
cp "$here/include/jellyfish_fast_cuda.h" "$work/include/jellyfish_fast_cuda.h"
export TMPDIR="$work/tmp"
cd "$work"

common=(-O3 --threads 4 -std=c++17 -Iinclude -cudart static
        -Xcompiler -fPIC,-fno-ident,-fvisibility=hidden
        -shared -Xlinker --exclude-libs,ALL
        -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc
        -Xptxas -O3)

"$cu13/bin/nvcc" "${common[@]}" \
  -DJF_CUDA_FLAVOR=\"cuda13\" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  -o "$out/libjellyfish_fast_cuda.so" cuda/jellyfish_fast_cuda.cu &
p13=$!

"$cu12/bin/nvcc" "${common[@]}" \
  -DJF_CUDA_FLAVOR=\"cuda12\" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
  -o "$out/libjellyfish_fast_cuda_cu12.so" cuda/jellyfish_fast_cuda.cu &
p12=$!

wait "$p13"
wait "$p12"
strip --strip-unneeded "$out/libjellyfish_fast_cuda.so" "$out/libjellyfish_fast_cuda_cu12.so"
echo "built: $out/libjellyfish_fast_cuda.so $out/libjellyfish_fast_cuda_cu12.so"
