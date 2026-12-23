#!/usr/bin/env bash
# Builds the two CUDA shims into <outdir>:
#   libmmseqs_fast_cuda.so       (CUDA 13 toolkit: sm_75..sm_120 + compute_120 PTX)
#   libmmseqs_fast_cuda_cu12.so  (CUDA 12 toolkit: sm_75..sm_90 + compute_90 PTX)
# Each shim embeds its fatbin and links only libc (the driver is dlopened at run time).
# Toolkits: NVCC13 / NVCC12 (defaults /usr/local/cuda-13.2/bin/nvcc, /usr/local/cuda-12.8/bin/nvcc).
set -euo pipefail
[[ $# -eq 1 ]] || { echo "usage: $0 <outdir>" >&2; exit 2; }
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
SRC=$(cd "$(dirname "$0")/.." && pwd)
NVCC13=${NVCC13:-/usr/local/cuda-13.2/bin/nvcc}
NVCC12=${NVCC12:-/usr/local/cuda-12.8/bin/nvcc}
CC=${CC:-gcc}
JOBS=${JOBS:-8}
TMP=$(mktemp -d "${TMPDIR:-/var/tmp}/mmsf_cuda.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

KERNELS=("$SRC"/cuda/*.cu)
COMBINED="$TMP/all_kernels.cu"
: > "$COMBINED"
for k in "${KERNELS[@]}"; do
    printf '#include "%s"\n' "$k" >> "$COMBINED"
done

build() {  # flavor nvcc libname arch-flags...
    local flavor=$1 nvcc=$2 lib=$3; shift 3
    local fb="$TMP/$flavor.fatbin"
    "$nvcc" -fatbin -O3 -std=c++17 --threads "$JOBS" "$@" -o "$fb" "$COMBINED"
    (cd "$TMP" && "$CC" -O2 -fPIC -shared -fvisibility=default -ffile-prefix-map="$SRC"=. -ffile-prefix-map="$TMP"=. \
        -DSHIM_FLAVOR="\"$flavor\"" -DFATBIN_PATH="\"$flavor.fatbin\"" -Wl,--as-needed -Wl,-z,noexecstack \
        -o "$OUT/$lib" "$SRC/cuda/shim.c" -ldl)
    echo "built $OUT/$lib ($(stat -c %s "$OUT/$lib") bytes)"
}

build cu13 "$NVCC13" libmmseqs_fast_cuda.so \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120
build cu12 "$NVCC12" libmmseqs_fast_cuda_cu12.so \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90
