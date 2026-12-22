#!/usr/bin/env bash
# Build the two dlopen-able CUDA backends.
#   cuda/build.sh OUTDIR CUDA13_HOME CUDA12_HOME
# No -lineinfo / -G: the libraries carry no source paths.
set -euo pipefail
OUT=${1:?outdir}; C13=${2:?cuda13 home}; C12=${3:?cuda12 home}
cd "$(dirname "$0")"
mkdir -p "$OUT"
build() {
  local nvcc=$1/bin/nvcc lib=$1/targets/x86_64-linux/lib name=$2; shift 2
  local obj="$OUT/${name%.so}.o"
  "$nvcc" -O3 -std=c++17 -Xcompiler -fPIC,-fvisibility=hidden,-O3 -Xptxas -O3 "$@" -c cdhit_fast_cuda.cu -o "$obj"
  g++ -shared -o "$OUT/$name" "$obj" -L"$lib" -lcudart_static -ldl -lrt -lpthread \
      -static-libstdc++ -Wl,--exclude-libs,ALL -Wl,-z,noexecstack -s
  rm -f "$obj"
}
build "$C13" libcdhit_fast_cuda.so \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120
build "$C12" libcdhit_fast_cuda_cu12.so \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90
