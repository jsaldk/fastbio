#!/bin/bash
# Builds the two runtime-loaded (dlopen) CUDA backends:
#   libusalign_fast_cuda.so      CUDA 13: sm_75 sm_80 sm_86 sm_89 sm_90 sm_120 + compute_120 PTX
#   libusalign_fast_cuda_cu12.so CUDA 12: sm_75 sm_80 sm_86 sm_89 sm_90 + compute_90 PTX
# cudart, libstdc++, and libgcc are linked statically so only libc + NVIDIA driver are needed.
# Strict IEEE-754 flags (--fmad=false -prec-div=true -prec-sqrt=true -ftz=false) ensure
# 100% bit-exact agreement with the CPU scalar / AVX2 / AVX-512 backends.
# Usage: scripts/build_cuda.sh OUTDIR [CUDA13_HOME] [CUDA12_HOME]
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=$(mkdir -p "${1:?output directory}" && cd "$1" && pwd)
cu13=${2:-${CUDA13_HOME:-/usr/local/cuda-13}}
cu12=${3:-${CUDA12_HOME:-/usr/local/cuda-12}}
work=$(mktemp -d "${SCRATCH:-/var/tmp}/usalign-fast-cuda.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/src/cuda" "$work/src/csrc" "$work/tmp"
cp "$here"/cuda/usa_cuda.cu "$here"/cuda/usa_cuda.h "$work/src/cuda/"
cp "$here"/csrc/usa_u3b.h "$here"/csrc/usa_crmath.h "$work/src/csrc/"
export TMPDIR="$work/tmp"
cd "$work/src"
common=(-O3 --threads 4 --fmad=false -prec-div=true -prec-sqrt=true -ftz=false -std=c++17
        -Xcompiler -fPIC,-fno-ident,-fvisibility=hidden -shared -cudart static
        -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -Xlinker --exclude-libs,ALL)

"$cu13/bin/nvcc" "${common[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120 \
    -o "$out/libusalign_fast_cuda.so" cuda/usa_cuda.cu &
p13=$!

"$cu12/bin/nvcc" "${common[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
    -o "$out/libusalign_fast_cuda_cu12.so" cuda/usa_cuda.cu &
p12=$!

wait $p13
wait $p12
strip --strip-unneeded "$out"/libusalign_fast_cuda.so "$out"/libusalign_fast_cuda_cu12.so
echo "built $out/libusalign_fast_cuda.so $out/libusalign_fast_cuda_cu12.so"
