#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-dist/lib}"
WORK_DIR="${2:-build_cuda_tmp}"
mkdir -p "$OUT_DIR" "$WORK_DIR"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CU_SRC="$REPO_DIR/cuda/hmmbuild_cuda.cu"
DL_SRC="$REPO_DIR/cuda/hmmbuild_cuda_dl.c"

emit_header() {
    local fatbin="$1"
    local hdr="$2"
    python3 - "$fatbin" "$hdr" << 'PY'
import sys
data = open(sys.argv[1], "rb").read()
with open(sys.argv[2], "w") as f:
    f.write("/* Auto-generated embedded CUDA fatbin */\n")
    f.write("#include <stdint.h>\n")
    f.write(f"static const unsigned int hmmbuild_fatbin_len = {len(data)}u;\n")
    f.write("static const unsigned char hmmbuild_fatbin_data[] = {\n")
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i+16])
        f.write(f"    {chunk},\n")
    f.write("};\n")
PY
}

build_one() {
    local label="$1"
    local nvcc="$2"
    local out_so="$3"
    shift 3
    if [[ ! -x "$nvcc" ]]; then
        echo "[skip] $label ($nvcc not found)"
        return 0
    fi
    echo "[build] $label via $nvcc -> $out_so"
    local fb="$WORK_DIR/${label}.fatbin"
    local hdr_dir="$WORK_DIR/hdr_${label}"
    mkdir -p "$hdr_dir"
    "$nvcc" -O3 --fatbin -Xcompiler -fPIC,-ffp-contract=off "$@" "$CU_SRC" -o "$fb"
    emit_header "$fb" "$hdr_dir/hmmbuild_fatbin.h"
    gcc -O3 -shared -fPIC -std=gnu11 -Wall -Wextra -I"$hdr_dir" "$DL_SRC" -o "$OUT_DIR/$out_so"
}

CUDA13_NVCC="${CUDA13_NVCC:-/usr/local/cuda-13/bin/nvcc}"
CUDA12_NVCC="${CUDA12_NVCC:-/usr/local/cuda-12/bin/nvcc}"

build_one "cu13" "$CUDA13_NVCC" "libhmmbuild_fast_cuda.so" \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120

build_one "cu12" "$CUDA12_NVCC" "libhmmbuild_fast_cuda_cu12.so" \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_90,code=compute_90

echo "[done] CUDA plugins in $OUT_DIR"
