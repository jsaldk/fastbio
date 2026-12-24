#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${REPO_DIR}/dist/lib}"
mkdir -p "${OUT_DIR}"

SRC="${REPO_DIR}/cuda/canu_cuda.cu"
INC="-I${REPO_DIR}/include"

build_one() {
    local nvcc="$1"
    local out_so="$2"
    shift 2
    echo "[build_cuda] ${nvcc} -> ${out_so}"
    "${nvcc}" -O3 -shared -Xcompiler -fPIC,-fno-ident,-g0 \
        "${INC}" "$@" "${SRC}" -o "${out_so}"
}

if [[ -x /usr/local/cuda-13.2/bin/nvcc ]]; then
    NVCC13=/usr/local/cuda-13.2/bin/nvcc
elif [[ -x /usr/local/cuda-13/bin/nvcc ]]; then
    NVCC13=/usr/local/cuda-13/bin/nvcc
else
    NVCC13=""
fi

if [[ -n "${NVCC13}" ]]; then
    build_one "${NVCC13}" "${OUT_DIR}/libcanu_fast_cuda.so" \
        -gencode arch=compute_75,code=sm_75 \
        -gencode arch=compute_80,code=sm_80 \
        -gencode arch=compute_86,code=sm_86 \
        -gencode arch=compute_89,code=sm_89 \
        -gencode arch=compute_90,code=sm_90 \
        -gencode arch=compute_120,code=sm_120 \
        -gencode arch=compute_120,code=compute_120
else
    echo "[build_cuda] WARN: CUDA 13 nvcc not found, skipping libcanu_fast_cuda.so"
fi

if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    NVCC12=/usr/local/cuda-12.8/bin/nvcc
elif [[ -x /usr/local/cuda-12.4/bin/nvcc ]]; then
    NVCC12=/usr/local/cuda-12.4/bin/nvcc
elif [[ -x /usr/local/cuda-12/bin/nvcc ]]; then
    NVCC12=/usr/local/cuda-12/bin/nvcc
else
    NVCC12=""
fi

if [[ -n "${NVCC12}" ]]; then
    build_one "${NVCC12}" "${OUT_DIR}/libcanu_fast_cuda_cu12.so" \
        -gencode arch=compute_75,code=sm_75 \
        -gencode arch=compute_80,code=sm_80 \
        -gencode arch=compute_86,code=sm_86 \
        -gencode arch=compute_89,code=sm_89 \
        -gencode arch=compute_90,code=sm_90 \
        -gencode arch=compute_90,code=compute_90
else
    echo "[build_cuda] WARN: CUDA 12 nvcc not found, skipping libcanu_fast_cuda_cu12.so"
fi

ls -lh "${OUT_DIR}"/libcanu_fast_cuda*.so 2>/dev/null || true
