#!/usr/bin/env bash
set -euo pipefail

TOOLKIT="${1:-cu13}"
OUT_DIR="${2:-cuda}"
mkdir -p "$OUT_DIR"

if [ "$TOOLKIT" = "cu13" ]; then
    SO_NAME="libsga_fast_cuda.so"
    for d in /usr/local/cuda-13*/bin /usr/local/cuda/bin /usr/local/cuda-13.0/bin /usr/local/cuda-13.1/bin /usr/local/cuda-13.2/bin; do
        if [ -x "$d/nvcc" ]; then export PATH="$d:$PATH"; break; fi
    done
    GENCODE=(
        -gencode arch=compute_75,code=sm_75
        -gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_89,code=sm_89
        -gencode arch=compute_90,code=sm_90
        -gencode arch=compute_120,code=sm_120
        -gencode arch=compute_120,code=compute_120
    )
elif [ "$TOOLKIT" = "cu12" ]; then
    SO_NAME="libsga_fast_cuda_cu12.so"
    for d in /usr/local/cuda-12*/bin /usr/local/cuda/bin; do
        if [ -x "$d/nvcc" ]; then export PATH="$d:$PATH"; break; fi
    done
    GENCODE=(
        -gencode arch=compute_75,code=sm_75
        -gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_89,code=sm_89
        -gencode arch=compute_90,code=sm_90
        -gencode arch=compute_90,code=compute_90
    )
else
    echo "usage: $0 cu13|cu12 [out_dir]" >&2
    exit 2
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK_TMP="/var/tmp/sga_cuda_build_${TOOLKIT}_$$"
rm -rf "$WORK_TMP"
mkdir -p "$WORK_TMP"
trap 'rm -rf "$WORK_TMP"' EXIT

echo "nvcc: $(command -v nvcc)"
nvcc --version | head -n 4

nvcc -O3 -fatbin "${GENCODE[@]}" \
    -Xcompiler -fPIC \
    "$REPO_ROOT/cuda/sga_fast_kernels.cu" \
    -o "$WORK_TMP/sga_fast.fatbin"

python3 - "$WORK_TMP/sga_fast.fatbin" "$WORK_TMP/sga_fast_fatbin.h" << 'PY'
import sys
data = open(sys.argv[1], "rb").read()
with open(sys.argv[2], "w") as f:
    f.write("#ifndef SGA_FAST_FATBIN_H\n#define SGA_FAST_FATBIN_H\n#include <stddef.h>\n#include <stdint.h>\n")
    f.write('__attribute__((section(".nv_fatbin"), aligned(8))) static const uint8_t sga_fast_fatbin[] = {\n')
    for i in range(0, len(data), 16):
        chunk = ",".join(f"0x{b:02x}" for b in data[i:i+16])
        f.write("    " + chunk + ",\n")
    f.write("};\n")
    f.write(f"static const size_t sga_fast_fatbin_len = {len(data)}u;\n")
    f.write("#endif\n")
PY

gcc -O3 -std=gnu11 -shared -fPIC \
    -fno-ident -fno-stack-protector -ffile-prefix-map=.=. \
    -I"$WORK_TMP" \
    "$REPO_ROOT/cuda/sga_fast_cuda_driver.c" \
    -o "$OUT_DIR/$SO_NAME" \
    -Wl,--no-as-needed -ldl

chmod a+rX "$OUT_DIR/$SO_NAME"
echo "=== Built $OUT_DIR/$SO_NAME ==="
ldd "$OUT_DIR/$SO_NAME"
if command -v cuobjdump >/dev/null 2>&1; then
    echo "=== cuobjdump --list-elf ==="
    cuobjdump --list-elf "$OUT_DIR/$SO_NAME" || true
    echo "=== cuobjdump --list-ptx ==="
    cuobjdump --list-ptx "$OUT_DIR/$SO_NAME" || true
fi
