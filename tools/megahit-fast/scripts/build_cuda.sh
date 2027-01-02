#!/usr/bin/env bash
set -euo pipefail

# Build optional GPLv3 CUDA Driver API shared library (libmegahit_fast_cuda.so
# and/or libmegahit_fast_cuda_cu12.so) with ZERO libcudart_static linking.
#
# Usage:
#   bash scripts/build_cuda.sh [OUT_DIR] [cu13|cu12|auto]
#
# Override nvcc path via NVCC=/path/to/nvcc.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$ROOT/build}"
TARGET="${2:-auto}"
NVCC_BIN="${NVCC:-$(command -v nvcc || true)}"

if [ -z "$NVCC_BIN" ] || [ ! -x "$NVCC_BIN" ]; then
  echo "ERROR: nvcc not found (set NVCC=/path/to/nvcc or add CUDA bin to PATH)" >&2
  exit 1
fi

NVCC_VER="$("$NVCC_BIN" --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -n 1)"
if [ "$TARGET" = "auto" ]; then
  if [ "${NVCC_VER:-12}" -ge 13 ]; then
    TARGET="cu13"
  else
    TARGET="cu12"
  fi
fi

if [ "$TARGET" = "cu13" ]; then
  OUT_SO="$OUT_DIR/libmegahit_fast_cuda.so"
  GENCODE_FLAGS="${MEGAHIT_CUDA_GENCODE:--gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120}"
elif [ "$TARGET" = "cu12" ]; then
  OUT_SO="$OUT_DIR/libmegahit_fast_cuda_cu12.so"
  GENCODE_FLAGS="${MEGAHIT_CUDA_GENCODE:--gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90}"
else
  echo "ERROR: invalid target '$TARGET' (expected cu13, cu12, or auto)" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
WORK_DIR="$(mktemp -d "${OUT_DIR}/cuda_build_XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "Compiling fatbin ($TARGET) with $NVCC_BIN (CUDA $NVCC_VER)..."
# shellcheck disable=SC2086
"$NVCC_BIN" -O3 --fatbin $GENCODE_FLAGS \
  "$ROOT/cuda/megahit_cuda_kernels.cu" \
  -o "$WORK_DIR/megahit_cuda_kernels.fatbin"

python3 - "$WORK_DIR/megahit_cuda_kernels.fatbin" "$WORK_DIR/megahit_cuda_fatbin.h" << 'PY'
import sys
data = open(sys.argv[1], "rb").read()
with open(sys.argv[2], "w") as out:
    out.write("#ifndef MEGAHIT_CUDA_FATBIN_H\n#define MEGAHIT_CUDA_FATBIN_H\n")
    out.write("#include <stddef.h>\n")
    out.write(f"static const size_t kMegahitCudaFatbinSize = {len(data)};\n")
    out.write("static const unsigned char kMegahitCudaFatbin[] __attribute__((aligned(16))) = {\n")
    for i in range(0, len(data), 16):
        chunk = data[i:i+16]
        out.write("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")
    out.write("};\n#endif\n")
PY

echo "Compiling pure Driver API shared library -> $OUT_SO"
gcc -O3 -shared -fPIC -Wall -Wextra \
  -I"$ROOT/cuda" -I"$WORK_DIR" \
  "$ROOT/cuda/megahit_cuda_driver.c" \
  -o "$OUT_SO" -ldl

echo "Verifying zero cudart linkage:"
ldd "$OUT_SO"
if strings "$OUT_SO" | grep -qi "cudart"; then
  echo "ERROR: cudart reference detected in $OUT_SO!" >&2
  exit 1
fi
echo "OK: $OUT_SO links ZERO cudart (Driver API dlopen(\"libcuda.so.1\") only)"
