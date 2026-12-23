#!/usr/bin/env bash
# Build the dlopen'd Dual CUDA 13 / CUDA 12 engine libraries:
#   libminimap2_fast_cuda.so      CUDA 13: sm_75,80,86,89,90,120 + compute_120 PTX
#   libminimap2_fast_cuda_cu12.so CUDA 12: sm_75,80,86,89,90 + compute_90 PTX
# Static cudart & libstdc++, hidden visibility, stripped, zero source paths.
# Usage: build_cuda.sh <out_dir> [cuda13_root] [cuda12_root]
set -euo pipefail
OUT=${1:?out dir}
CU13=${2:-${CUDA13_HOME:-/usr/local/cuda-13}}
CU12=${3:-${CUDA12_HOME:-/usr/local/cuda-12}}
[[ -n $CU13 ]] || CU13=/usr/local/cuda-13
[[ -n $CU12 ]] || CU12=/usr/local/cuda-12
SRCDIR=$(cd "$(dirname "$0")/../cuda" && pwd)
mkdir -p "$OUT"
OBJ=$(mktemp -d "${TMPDIR:-/var/tmp}/mm2_cuda.XXXXXX")
trap 'rm -rf "$OBJ"' EXIT
cp "$SRCDIR/mm2_cuda.cu" "$OBJ/mm2_cuda.cu"
cd "$OBJ"

build() {
  local root=$1 name=$2; shift 2
  "$root/bin/nvcc" -O3 -std=c++17 --threads 0 -Xcompiler -fPIC,-fvisibility=hidden \
    "$@" -c mm2_cuda.cu -o "$name.o"
  g++ -shared -o "$OUT/$name" "$name.o" -L"$root/lib64" -L"$root/targets/x86_64-linux/lib" \
    -Wl,-Bstatic -lcudart_static -Wl,-Bdynamic -static-libstdc++ -static-libgcc \
    -Wl,--exclude-libs,ALL -Wl,--as-needed -ldl -lpthread -lrt -Wl,-z,noexecstack -s
  echo "built $OUT/$name with $("$root/bin/nvcc" --version | tail -1)"
}

build "$CU13" libminimap2_fast_cuda.so \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120
build "$CU12" libminimap2_fast_cuda_cu12.so \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90
