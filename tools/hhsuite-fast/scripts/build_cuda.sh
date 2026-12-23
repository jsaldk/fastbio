#!/bin/bash
# Build the two dlopen-able CUDA backends (no -lineinfo, static cudart, stripped).
#   CUDA13_HOME (default /usr/local/cuda-13) -> libhhsuite_fast_cuda.so      sm_75..sm_120 + compute_120 PTX
#   CUDA12_HOME (default /usr/local/cuda-12) -> libhhsuite_fast_cuda_cu12.so sm_75..sm_90  + compute_90 PTX
# usage: scripts/build_cuda.sh <out_dir>
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: build_cuda.sh <out_dir>}
mkdir -p "$out"
c13=${CUDA13_HOME:-/usr/local/cuda-13}
c12=${CUDA12_HOME:-/usr/local/cuda-12}
common=(-O3 --fmad=false -std=c++17 -Xcompiler -fPIC,-fvisibility=hidden,-ffp-contract=off -shared -cudart static
        -Xlinker --as-needed -Xlinker -s -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc)
# build from a scratch copy so no source path is embedded in the binaries
tmp=$(mktemp -d "${TMPDIR:-/var/tmp}/hhsf_cuda_XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cp "$here/cuda/"*.cu "$here/cuda/"*.h "$tmp/"
cd "$tmp"
"$c13/bin/nvcc" "${common[@]}" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  hhsf_cuda.cu -o "$out/libhhsuite_fast_cuda.so"
"$c12/bin/nvcc" "${common[@]}" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
  hhsf_cuda.cu -o "$out/libhhsuite_fast_cuda_cu12.so"
echo "built: $out/libhhsuite_fast_cuda.so $out/libhhsuite_fast_cuda_cu12.so"
