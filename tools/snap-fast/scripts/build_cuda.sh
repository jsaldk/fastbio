#!/usr/bin/env bash
# Build pure C11 driver-API CUDA plugins (zero libstdc++, zero libcudart, zero libcuda DT_NEEDED):
#   libsnap_fast_cuda.so      : CUDA 13 (sm_75,80,86,89,90,120 + compute_120 PTX)
#   libsnap_fast_cuda_cu12.so : CUDA 12 (sm_75,80,86,89,90 + compute_90 PTX)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:?usage: build_cuda.sh <outdir> [cu13|cu12|both]}"
target="${2:-both}"

mkdir -p "$out"
work="$(mktemp -d "${TMPDIR:-/var/tmp}/snap-fast-cuda.XXXXXX")"
trap 'rm -rf "$work"' EXIT

cp "$here/cuda/snap_kernels.cu" "$work/snap_kernels.cu"
cp "$here/cuda/snap_cuda_drv.c" "$work/snap_cuda_drv.c"

bin2h() {
  python3 - "$1" "$2" <<'PY'
import sys
data = open(sys.argv[1], "rb").read()
with open(sys.argv[2], "w") as f:
    f.write("static const unsigned char g_snap_fatbin[] = {\n")
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i+16])
        f.write(f"  {chunk},\n")
    f.write("};\n")
PY
}

if [ "$target" = "cu13" ] || [ "$target" = "both" ]; then
    cu13="${CUDA13_HOME:-/usr/local/cuda-13}"
    "$cu13/bin/nvcc" -O3 -fatbin -Xptxas -O3 \
      -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
      -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
      -gencode arch=compute_120,code=compute_120 \
      -o "$work/snap_cu13.fatbin" "$work/snap_kernels.cu"
    bin2h "$work/snap_cu13.fatbin" "$work/snap_fatbin.h"
    gcc -O3 -std=c11 -shared -fPIC -fvisibility=hidden -fno-ident \
      -DSNAP_CU_FLAVOR='"cu13"' -I"$work" \
      "$work/snap_cuda_drv.c" -o "$out/libsnap_fast_cuda.so" -ldl
    strip --strip-unneeded "$out/libsnap_fast_cuda.so"
    echo "built: $out/libsnap_fast_cuda.so"
fi

if [ "$target" = "cu12" ] || [ "$target" = "both" ]; then
    cu12="${CUDA12_HOME:-/usr/local/cuda-12}"
    "$cu12/bin/nvcc" -O3 -fatbin -Xptxas -O3 \
      -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
      -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
      -o "$work/snap_cu12.fatbin" "$work/snap_kernels.cu"
    bin2h "$work/snap_cu12.fatbin" "$work/snap_fatbin.h"
    gcc -O3 -std=c11 -shared -fPIC -fvisibility=hidden -fno-ident \
      -DSNAP_CU_FLAVOR='"cu12"' -I"$work" \
      "$work/snap_cuda_drv.c" -o "$out/libsnap_fast_cuda_cu12.so" -ldl
    strip --strip-unneeded "$out/libsnap_fast_cuda_cu12.so"
    echo "built: $out/libsnap_fast_cuda_cu12.so"
fi
