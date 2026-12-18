#!/usr/bin/env bash
# Build the dlopen-able CUDA offload libraries for fasttree-fast.
#   libfasttree_cuda.so       CUDA 13: sm_75,80,86,89,90,120 SASS + compute_120 PTX
#   libfasttree_cuda_cu12.so  CUDA 12: sm_75,80,86,89,90 SASS + compute_90 PTX
# Static cudart and static libstdc++/libgcc: ldd shows only libc/libm/libgcc_s (+ld-linux/vdso).
# -fmad=false keeps every double add/divide un-contracted (bit-identical with the CPU port).
# Usage: scripts/build_cuda.sh [outdir]   (default /var/tmp/fasttree-fast/dist/lib)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
src="$here/cuda/ft_cuda.cu"
out="${1:-/var/tmp/fasttree-fast/dist/lib}"
mkdir -p "$out"
NVCC13="${NVCC13:-/usr/local/cuda-13/bin/nvcc}"
NVCC12="${NVCC12:-/usr/local/cuda-12.8/bin/nvcc}"

common=(-O3 -fmad=false -prec-div=true -prec-sqrt=true -ftz=false -std=c++17 -shared -cudart static
        -Xcompiler -fPIC,-fvisibility=hidden,-ffp-contract=off,-O2
        -Xlinker --as-needed,-z,defs,-z,noexecstack
        -Xcompiler -static-libstdc++,-static-libgcc)

build() {
    local nvcc="$1" target="$2"; shift 2
    [[ -x "$nvcc" ]] || { echo "missing $nvcc" >&2; exit 1; }
    echo "== $("$nvcc" --version | tail -1) -> $target" >&2
    "$nvcc" "${common[@]}" "$@" -o "$target" "$src"
}

build "$NVCC13" "$out/libfasttree_cuda.so" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120

build "$NVCC12" "$out/libfasttree_cuda_cu12.so" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90

for f in "$out/libfasttree_cuda.so" "$out/libfasttree_cuda_cu12.so"; do
    echo "== $f"
    ldd "$f"
    bad=$(ldd "$f" | grep -Ev 'linux-vdso|ld-linux|libc\.so|libm\.so|libgcc_s\.so' || true)
    if [[ -n "$bad" ]]; then echo "unexpected dependencies in $f:" >&2; echo "$bad" >&2; exit 1; fi
done
