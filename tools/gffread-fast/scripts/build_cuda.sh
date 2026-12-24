#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:?usage: build_cuda.sh <outdir> [cuda13_root] [cuda12_root]}"
cu13="${2:-${CUDA13_HOME:-/usr/local/cuda-13}}"
cu12="${3:-${CUDA12_HOME:-/usr/local/cuda-12}}"
mkdir -p "$out"
work="$(mktemp -d "${TMPDIR:-/var/tmp}/gffread-fast-cuda.XXXXXX")"
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/cuda" "$work/include"
cp "$here/cuda/gffread_fast_cuda.cu" "$work/cuda/gffread_fast_cuda.cu"
cp "$here/include/gffread_fast_cuda.h" "$work/include/gffread_fast_cuda.h"
cd "$work/cuda"

common=(-O3 -std=c++17 -cudart static -Xcompiler -fPIC,-fvisibility=hidden,-fno-ident,-g0 -shared
        -Xlinker --exclude-libs,ALL -Xcompiler -static-libstdc++,-static-libgcc
        -Xptxas -O3)

if [ -x "$cu13/bin/nvcc" ]; then
  "$cu13/bin/nvcc" "${common[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120 \
    -o "$out/libgffread_fast_cuda.so" gffread_fast_cuda.cu
  strip --strip-unneeded "$out/libgffread_fast_cuda.so"
  echo "built: $out/libgffread_fast_cuda.so"
fi

if [ -x "$cu12/bin/nvcc" ]; then
  "$cu12/bin/nvcc" "${common[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
    -o "$out/libgffread_fast_cuda_cu12.so" gffread_fast_cuda.cu
  strip --strip-unneeded "$out/libgffread_fast_cuda_cu12.so"
  echo "built: $out/libgffread_fast_cuda_cu12.so"
fi
