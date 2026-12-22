#!/bin/bash
# Build the two dlopen-able CUDA backends.
#   CUDA13_HOME (default /usr/local/cuda-13) -> libfpocket_fast_cuda.so
#   CUDA12_HOME (default /usr/local/cuda-12) -> libfpocket_fast_cuda_cu12.so
# usage: scripts/build_cuda.sh <out_dir>
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: build_cuda.sh <out_dir>}
mkdir -p "$out"
c13=${CUDA13_HOME:-/usr/local/cuda-13}
c12=${CUDA12_HOME:-/usr/local/cuda-12}
common=(-O3 --fmad=false -Xcompiler -fPIC,-fvisibility=hidden,-ffp-contract=off -shared -cudart static
        -Xlinker --as-needed -Xlinker -s -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc)
tmp=$(mktemp -d "${TMPDIR:-/var/tmp}/fpf_cuda_XXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/csrc" "$tmp/cuda"; cp "$here/csrc/fpf_mc.h" "$tmp/csrc/"; cp "$here/cuda/fpf_cuda.cu" "$tmp/cuda/"
cd "$tmp"
"$c13/bin/nvcc" "${common[@]}" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  cuda/fpf_cuda.cu -o "$out/libfpocket_fast_cuda.so"
"$c12/bin/nvcc" "${common[@]}" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
  cuda/fpf_cuda.cu -o "$out/libfpocket_fast_cuda_cu12.so"
echo "built: $out/libfpocket_fast_cuda.so $out/libfpocket_fast_cuda_cu12.so"
