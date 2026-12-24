#!/usr/bin/env bash
# Build dual CUDA 13 and CUDA 12 shared libraries loaded via dlopen at runtime:
#   libbowtie1_fast_cuda.so      : CUDA 13 (sm_75,80,86,89,90,120 + compute_120 PTX)
#   libbowtie1_fast_cuda_cu12.so : CUDA 12 (sm_75,80,86,89,90 + compute_90 PTX)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:?usage: build_cuda.sh <outdir> [cu13|cu12|both] [cuda_root]}"
target="${2:-both}"
cuda_root="${3:-}"

mkdir -p "$out"
work="$(mktemp -d "${TMPDIR:-/var/tmp}/bowtie1-fast-cuda.XXXXXX")"
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/cuda" "$work/include"
cp "$here/cuda/bowtie1_fast_cuda.cu" "$work/cuda/bowtie1_fast_cuda.cu"
cp "$here/include/bowtie1_fast_cuda.h" "$work/include/bowtie1_fast_cuda.h"
cd "$work/cuda"

common=(-O3 -std=c++17 -cudart static --threads 4
        -Xcompiler -fPIC,-fvisibility=hidden,-fno-ident,-g0 -shared
        -Xlinker --exclude-libs,ALL -Xcompiler -static-libstdc++,-static-libgcc
        -Xptxas -O3)

if [ "$target" = "cu13" ] || [ "$target" = "both" ]; then
    cu13="${cuda_root:-${CUDA13_HOME:-/usr/local/cuda-13}}"
    "$cu13/bin/nvcc" "${common[@]}" -DBWT1_CUDA_FLAVOR_STR=\"cu13\" \
      -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
      -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
      -gencode arch=compute_120,code=compute_120 \
      -o "$out/libbowtie1_fast_cuda.so" bowtie1_fast_cuda.cu
    strip --strip-unneeded "$out/libbowtie1_fast_cuda.so"
    echo "built: $out/libbowtie1_fast_cuda.so"
fi

if [ "$target" = "cu12" ] || [ "$target" = "both" ]; then
    cu12="${cuda_root:-${CUDA12_HOME:-/usr/local/cuda-12}}"
    "$cu12/bin/nvcc" "${common[@]}" -DBWT1_CUDA_FLAVOR_STR=\"cu12\" \
      -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
      -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
      -o "$out/libbowtie1_fast_cuda_cu12.so" bowtie1_fast_cuda.cu
    strip --strip-unneeded "$out/libbowtie1_fast_cuda_cu12.so"
    echo "built: $out/libbowtie1_fast_cuda_cu12.so"
fi
