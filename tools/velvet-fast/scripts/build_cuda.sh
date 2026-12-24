#!/usr/bin/env bash
set -euo pipefail

# Build optional pure-Driver-API CUDA shim (.so) embedding compiled fatbin.
# Usage: scripts/build_cuda.sh <13|12> <out_so_path>
MAJOR="${1:-13}"
OUT_SO="${2:-libvelvet_fast_cuda.so}"
NVCC="${NVCC:-nvcc}"
CC="${CC:-gcc}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$(mktemp -d)}"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT

if [[ "$MAJOR" == "13" ]]; then
    GENCODE=(
        -gencode arch=compute_75,code=sm_75
        -gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_89,code=sm_89
        -gencode arch=compute_90,code=sm_90
        -gencode arch=compute_120,code=sm_120
        -gencode arch=compute_120,code=compute_120
    )
else
    GENCODE=(
        -gencode arch=compute_75,code=sm_75
        -gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_89,code=sm_89
        -gencode arch=compute_90,code=sm_90
        -gencode arch=compute_90,code=compute_90
    )
fi

"$NVCC" -O3 -fatbin "${GENCODE[@]}" \
    -o "$WORK/velvet_fast_kernels.fatbin" \
    "$ROOT/cuda/velvet_fast_kernels.cu"

echo "=== cuobjdump CUDA $MAJOR ==="
cuobjdump --list-elf "$WORK/velvet_fast_kernels.fatbin" || true
cuobjdump --list-ptx "$WORK/velvet_fast_kernels.fatbin" || true

python3 - "$WORK/velvet_fast_kernels.fatbin" "$WORK/velvet_fast_fatbin.h" <<'PY'
import sys
data = open(sys.argv[1], "rb").read()
with open(sys.argv[2], "w") as out:
    out.write("#ifndef VELVET_FAST_FATBIN_H\n#define VELVET_FAST_FATBIN_H\n")
    out.write("static const unsigned char vf_cuda_fatbin[] = {\n")
    for i in range(0, len(data), 16):
        chunk = data[i:i+16]
        out.write("  " + ",".join(f"0x{b:02x}" for b in chunk) + ",\n")
    out.write("};\n")
    out.write(f"static const unsigned long vf_cuda_fatbin_len = {len(data)}UL;\n")
    out.write("#endif\n")
PY

"$CC" -std=c11 -O3 -shared -fPIC -fno-ident -g0 -fno-stack-protector \
    -DVF_CUDA_TOOLKIT_MAJOR="$MAJOR" \
    -ffile-prefix-map="$ROOT=/build" \
    -I"$ROOT/include" -I"$WORK" \
    -o "$OUT_SO" \
    "$ROOT/cuda/velvet_fast_cuda_driver.c" \
    -ldl
echo "Built $OUT_SO (CUDA $MAJOR)"
