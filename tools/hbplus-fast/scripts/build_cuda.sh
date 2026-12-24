#!/bin/bash
# Builds the two runtime-loaded (dlopen) CUDA backends:
#   libhbplus_fast_cuda.so      CUDA 13: sm_75 sm_80 sm_86 sm_89 sm_90 sm_120 + compute_120 PTX
#   libhbplus_fast_cuda_cu12.so CUDA 12: sm_75 sm_80 sm_86 sm_89 sm_90 + compute_90 PTX
# cudart, libstdc++, and libgcc are linked statically so only libc/libm + NVIDIA driver are needed.
# Strict IEEE-754 flags (--fmad=false -prec-div=true -prec-sqrt=true -ftz=false) ensure
# 100% bit-exact agreement with CPU scalar / AVX2 / AVX-512 backends.
# Usage: scripts/build_cuda.sh OUTDIR [CUDA13_HOME] [CUDA12_HOME]
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=$(mkdir -p "${1:?output directory}" && cd "$1" && pwd)
cu13=${2:-${CUDA13_HOME:-/usr/local/cuda-13}}
cu12=${3:-${CUDA12_HOME:-/usr/local/cuda-12}}
work=$(mktemp -d "${SCRATCH:-/var/tmp}/hbplus-fast-cuda.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/src/cuda" "$work/src/csrc" "$work/tmp"
cp "$here"/cuda/hb_cuda.cu "$here"/cuda/hb_cuda.h "$work/src/cuda/"
cp "$here"/csrc/hb_geom.h "$work/src/csrc/"
export TMPDIR="$work/tmp"
cd "$work/src"
common=(-O3 --threads 4 --fmad=false -prec-div=true -prec-sqrt=true -ftz=false -std=c++17
        -Icsrc -Icuda
        -Xcompiler -fPIC,-fno-ident,-fvisibility=hidden -shared -cudart static
        -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -Xlinker --exclude-libs,ALL)

"$cu13/bin/nvcc" "${common[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120 \
    -o "$out/libhbplus_fast_cuda.so" cuda/hb_cuda.cu &
p13=$!

"$cu12/bin/nvcc" "${common[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
    -o "$out/libhbplus_fast_cuda_cu12.so" cuda/hb_cuda.cu &
p12=$!

wait $p13
wait $p12
strip --strip-unneeded "$out"/libhbplus_fast_cuda.so "$out"/libhbplus_fast_cuda_cu12.so
echo "built $out/libhbplus_fast_cuda.so $out/libhbplus_fast_cuda_cu12.so"
