#!/usr/bin/env bash
set -euo pipefail

# Build dual CUDA 13 and CUDA 12 shared libraries using pure C driver API + dlopen("libcuda.so.1").
# Usage: bash cuda/build_cuda.sh <out_dir> [work_dir]
OUT_DIR="${1:?usage: build_cuda.sh <out_dir> [work_dir]}"
WORK_DIR="${2:-${OUT_DIR}/cuda_tmp}"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT_DIR" "$WORK_DIR"

embed_fatbin() {
    local fatbin="$1"
    local out_c="$2"
    python3 - "$fatbin" "$out_c" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
with open(dst, "w") as f:
    f.write("#include <stddef.h>\n")
    f.write(f"const unsigned int bt_cuda_fatbin_len = {len(data)}u;\n")
    f.write("const unsigned char bt_cuda_fatbin[] = {\n")
    for i in range(0, len(data), 16):
        chunk = data[i:i+16]
        f.write("  " + ",".join(f"0x{b:02x}" for b in chunk) + ",\n")
    f.write("};\n")
PY
}

build_variant() {
    local label="$1"
    local nvcc="$2"
    local so_name="$3"
    shift 3
    local gencodes=("$@")

    if [ ! -x "$nvcc" ]; then
        echo "SKIP $label: $nvcc not found"
        return 0
    fi
    local fatbin="${WORK_DIR}/${label}.fatbin"
    local embed_c="${WORK_DIR}/${label}_fatbin.c"
    local out_so="${OUT_DIR}/${so_name}"

    echo "Building $label ($nvcc) -> $out_so"
    "$nvcc" -O3 --fatbin "${gencodes[@]}" -o "$fatbin" "${SRC_DIR}/bamtools_cuda.cu"
    embed_fatbin "$fatbin" "$embed_c"
    gcc -std=c11 -O3 -fPIC -shared -Wall -Wextra \
        -Wl,--no-as-needed \
        "${SRC_DIR}/bamtools_cuda_host.c" "$embed_c" \
        -o "$out_so"
    ls -lh "$out_so"
    ldd "$out_so"
}

CUDA13_NVCC="${CUDA13_NVCC:-/usr/local/cuda-13/bin/nvcc}"
CUDA12_NVCC="${CUDA12_NVCC:-/usr/local/cuda-12/bin/nvcc}"

build_variant cu13 "$CUDA13_NVCC" libbamtools_fast_cuda.so \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120

build_variant cu12 "$CUDA12_NVCC" libbamtools_fast_cuda_cu12.so \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_90,code=compute_90
