#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_BIN="$ROOT/dist/bin"
mkdir -p "$DIST_BIN"

TOOLS=(slae-fast catapro-fast enzymm-fast plmc-cuda alphasurf-fast)

for tool in "${TOOLS[@]}"; do
  echo "=== Building $tool (Rust + C CPU backends) ==="
  (cd "$ROOT/tools/$tool" && cargo build --release)
  TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/tools/$tool/target}"
  cp "$TARGET_DIR/release/$tool" "$DIST_BIN/$tool"
  lib_so="$TARGET_DIR/release/lib${tool//-/_}.so"
  if [ -f "$lib_so" ]; then
    cp "$lib_so" "$DIST_BIN/"
  fi
done

if command -v nvcc >/dev/null 2>&1; then
  echo "=== nvcc detected: building optional CUDA shared libraries ==="
  ARCH_FLAGS="${FASTBIO_CUDA_ARCHS:--gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90}"
  build_cuda() {
    local tool="$1" cu="$2" out="$3" libs="$4"
    echo "  nvcc -> $out"
    # shellcheck disable=SC2086
    nvcc -O3 --shared -Xcompiler -fPIC $ARCH_FLAGS \
      -I "$ROOT/tools/$tool/csrc" "$ROOT/tools/$tool/csrc/$cu" \
      -o "$DIST_BIN/$out" $libs
  }
  build_cuda slae-fast      slae_cuda.cu      libslae_cuda.so      "-lcublasLt -lcublas"
  build_cuda catapro-fast   catapro_cuda.cu   libcatapro_cuda.so   "-lcublasLt -lcublas"
  build_cuda enzymm-fast    enzymm_cuda.cu    libenzymm_cuda.so    ""
  build_cuda plmc-cuda      plmc_cuda.cu      libplmc_cuda.so      "-lcublasLt -lcublas"
  build_cuda alphasurf-fast alphasurf_cuda.cu libalphasurf_cuda.so "-lcublasLt -lcublas"
else
  echo "=== nvcc not found on PATH: built CPU-only binaries (CUDA .so skipped) ==="
fi

echo "Done. Installed artifacts in $DIST_BIN:"
ls -lh "$DIST_BIN"
