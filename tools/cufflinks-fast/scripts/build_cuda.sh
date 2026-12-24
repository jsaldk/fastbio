#!/usr/bin/env bash
# Build pure CUDA Driver API shared libraries (links libc.so.6 ONLY, zero libcudart/libstdc++):
#   libcufflinks_fast_cuda.so      : CUDA 13 (sm_75,80,86,89,90,120 + compute_120 PTX)
#   libcufflinks_fast_cuda_cu12.so : CUDA 12 (sm_75,80,86,89,90 + compute_90 PTX)
#
# Usage:
#   build_cuda.sh cu13 <out_so> [cuda13_root]
#   build_cuda.sh cu12 <out_so> [cuda12_root]
set -euo pipefail

mode="${1:?usage: build_cuda.sh <cu13|cu12> <out_so> [cuda_root]}"
out_so="${2:?missing output .so path}"
here="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d "${TMPDIR:-/var/tmp}/cufflinks-fast-cuda.XXXXXX")"
trap 'rm -rf "$work"' EXIT

mkdir -p "$(dirname "$out_so")" "$work/cuda" "$work/include"
cp "$here/cuda/cufflinks_kernels.cu" "$work/cuda/cufflinks_kernels.cu"
cp "$here/cuda/cufflinks_cuda_driver.c" "$work/cuda/cufflinks_cuda_driver.c"
cp "$here/include/cufflinks_fast_cuda.h" "$work/include/cufflinks_fast_cuda.h"
cd "$work/cuda"

if [ "$mode" = "cu13" ]; then
  cuda_root="${3:-${CUDA13_HOME:-/usr/local/cuda-13}}"
  flavor="cu13"
  gencode=(
    -gencode arch=compute_75,code=sm_75
    -gencode arch=compute_80,code=sm_80
    -gencode arch=compute_86,code=sm_86
    -gencode arch=compute_89,code=sm_89
    -gencode arch=compute_90,code=sm_90
    -gencode arch=compute_120,code=sm_120
    -gencode arch=compute_120,code=compute_120
  )
elif [ "$mode" = "cu12" ]; then
  cuda_root="${3:-${CUDA12_HOME:-/usr/local/cuda-12}}"
  flavor="cu12"
  gencode=(
    -gencode arch=compute_75,code=sm_75
    -gencode arch=compute_80,code=sm_80
    -gencode arch=compute_86,code=sm_86
    -gencode arch=compute_89,code=sm_89
    -gencode arch=compute_90,code=sm_90
    -gencode arch=compute_90,code=compute_90
  )
else
  echo "error: unknown mode '$mode' (expected cu13 or cu12)" >&2
  exit 1
fi

"$cuda_root/bin/nvcc" -O3 --fmad=false -Xptxas -O3 --fatbin \
  "${gencode[@]}" \
  -o "$work/cuda/cufflinks_kernels.fatbin" "$work/cuda/cufflinks_kernels.cu"

cc -std=c11 -O3 -fPIC -shared -fvisibility=hidden -fno-ident -g0 \
  -Wall -Wextra \
  -I"$work/include" \
  -ffile-prefix-map="$work=/build" \
  -DCUFFLINKS_FATBIN_FILE="\"$work/cuda/cufflinks_kernels.fatbin\"" \
  -DCUFFLINKS_CUDA_FLAVOR="\"$flavor\"" \
  -Wl,--no-undefined -Wl,--as-needed \
  -o "$out_so" "$work/cuda/cufflinks_cuda_driver.c"

strip --strip-unneeded "$out_so"
echo "built: $out_so"
