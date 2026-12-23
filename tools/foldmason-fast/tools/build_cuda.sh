#!/usr/bin/env bash
# Builds the dual dlopen-able CUDA shims into <outdir>:
#   libfoldmason_fast_cuda.so       (CUDA 13 toolkit: sm_75..sm_120 + compute_120 PTX)
#   libfoldmason_fast_cuda_cu12.so  (CUDA 12 toolkit: sm_75..sm_90 + compute_90 PTX)
set -euo pipefail
[[ $# -eq 1 ]] || { echo "usage: $0 <outdir>" >&2; exit 2; }
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
SRC=$(cd "$(dirname "$0")/.." && pwd)
NVCC13=${NVCC13:-/usr/local/cuda-13.2/bin/nvcc}
NVCC12=${NVCC12:-/usr/local/cuda-12.8/bin/nvcc}
CC=${CC:-gcc}
JOBS=${JOBS:-8}
TMPBASE="${TMPDIR:-/var/tmp}"
mkdir -p "$TMPBASE"
TMP=$(mktemp -d "$TMPBASE/fmf_cuda_build.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

build() {
    local flavor=$1 nvcc=$2 lib=$3; shift 3
    local fb="$TMP/$flavor.fatbin"
    # Invoke nvcc from cuda/ with relative filename so zero build paths leak into PTX.
    (cd "$SRC/cuda" && "$nvcc" -fatbin -O3 -std=c++17 --threads "$JOBS" "$@" \
        -o "$fb" foldmason_kernels.cu)
    (cd "$TMP" && "$CC" -O2 -fPIC -shared -fvisibility=hidden -fno-ident \
        -ffile-prefix-map="$SRC"=. -ffile-prefix-map="$TMP"=. \
        -DSHIM_FLAVOR="\"$flavor\"" -DFATBIN_PATH="\"$flavor.fatbin\"" \
        -Wl,--as-needed -Wl,-z,noexecstack \
        -o "$OUT/$lib" "$SRC/cuda/shim.c" -ldl)
    strip --strip-unneeded "$OUT/$lib" 2>/dev/null || true
    echo "built $OUT/$lib ($(stat -c %s "$OUT/$lib") bytes)"
}

build cu13 "$NVCC13" libfoldmason_fast_cuda.so \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120

build cu12 "$NVCC12" libfoldmason_fast_cuda_cu12.so \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90
