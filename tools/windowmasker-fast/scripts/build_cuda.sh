#!/usr/bin/env bash
# Build dual CUDA 13 and CUDA 12 shared libraries loaded via dlopen at runtime:
#   libwindowmasker_fast_cuda.so      : CUDA 13 (sm_75,80,86,89,90,120 + compute_120 PTX)
#   libwindowmasker_fast_cuda_cu12.so : CUDA 12 (sm_75,80,86,89,90 + compute_90 PTX)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:?usage: build_cuda.sh <outdir> [cuda13_root] [cuda12_root]}"
cu13="${2:-${CUDA13_HOME:-/usr/local/cuda-13}}"
cu12="${3:-${CUDA12_HOME:-/usr/local/cuda-12}}"
mkdir -p "$out"
work="$(mktemp -d "${TMPDIR:-/var/tmp}/windowmasker-fast-cuda.XXXXXX")"
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/cuda" "$work/include"
cp "$here/cuda/windowmasker_fast_cuda.cu" "$work/cuda/windowmasker_fast_cuda.cu"
cp "$here/include/windowmasker_fast_cuda.h" "$work/include/windowmasker_fast_cuda.h"
cd "$work/cuda"

common=(-O3 -std=c++17 --fmad=false -cudart static -Xcompiler -fPIC,-fvisibility=hidden,-fno-ident,-g0 -shared
        -Xlinker --exclude-libs,ALL -Xcompiler -static-libstdc++,-static-libgcc
        -Xptxas -O3)

"$cu13/bin/nvcc" "${common[@]}" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  -o "$out/libwindowmasker_fast_cuda.so" windowmasker_fast_cuda.cu

"$cu12/bin/nvcc" "${common[@]}" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
  -o "$out/libwindowmasker_fast_cuda_cu12.so" windowmasker_fast_cuda.cu

strip --strip-unneeded "$out/libwindowmasker_fast_cuda.so" "$out/libwindowmasker_fast_cuda_cu12.so"
echo "built: $out/libwindowmasker_fast_cuda.so $out/libwindowmasker_fast_cuda_cu12.so"
