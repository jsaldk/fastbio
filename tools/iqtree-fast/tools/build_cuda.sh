#!/usr/bin/env bash
# Builds dual dlopen-able CUDA 13 & CUDA 12 offload libraries for iqtree-fast:
#   libiqtree_fast_cuda.so       (CUDA 13: sm_75..sm_120 + compute_120 PTX)
#   libiqtree_fast_cuda_cu12.so  (CUDA 12: sm_75..sm_90 + compute_90 PTX)
set -euo pipefail
[[ $# -eq 1 ]] || { echo "usage: $0 <outdir>" >&2; exit 2; }
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
SRC=$(cd "$(dirname "$0")/.." && pwd)
NVCC13=${NVCC13:-/usr/local/cuda-13.2/bin/nvcc}
NVCC12=${NVCC12:-/usr/local/cuda-12.8/bin/nvcc}
JOBS=${JOBS:-8}

common=(
    -O3 -std=c++17 -shared -cudart static
    -prec-div=true -prec-sqrt=true -ftz=false
    --threads "$JOBS"
    -Xcompiler -fPIC,-fvisibility=hidden,-O2,-fno-ident,-ffile-prefix-map="$SRC"=.
    -Xlinker --as-needed,-z,defs,-z,noexecstack
    -Xcompiler -static-libstdc++,-static-libgcc
)

build() {
    local flavor="$1" nvcc="$2" lib="$3"; shift 3
    [[ -x "$nvcc" ]] || { echo "missing $nvcc" >&2; exit 1; }
    echo "== [$flavor] $("$nvcc" --version | tail -1) -> $OUT/$lib" >&2
    # Run from cuda/ with relative filename so zero build paths leak into PTX/ELF
    (cd "$SRC/cuda" && "$nvcc" "${common[@]}" -DIQ_CUDA_FLAVOR="\"$flavor\"" "$@" \
        -o "$OUT/$lib" iqtree_kernels.cu)
    strip --strip-unneeded "$OUT/$lib" 2>/dev/null || true
    echo "built $OUT/$lib ($(stat -c %s "$OUT/$lib") bytes)"
}

build cu13 "$NVCC13" libiqtree_fast_cuda.so \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120

build cu12 "$NVCC12" libiqtree_fast_cuda_cu12.so \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90

for f in "$OUT/libiqtree_fast_cuda.so" "$OUT/libiqtree_fast_cuda_cu12.so"; do
    echo "=== $f ==="
    ldd "$f"
    bad=$(ldd "$f" | grep -Ev 'linux-vdso|ld-linux|libc\.so|libm\.so|libgcc_s\.so|libdl\.so|libpthread\.so|librt\.so' || true)
    if [[ -n "$bad" ]]; then echo "unexpected deps in $f: $bad" >&2; exit 1; fi
done
