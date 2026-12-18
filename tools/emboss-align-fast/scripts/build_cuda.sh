#!/usr/bin/env bash
# Builds the two dlopen-able CUDA backends:
#   libemboss_align_cuda.so      CUDA 13: sm_75,80,86,89,90,120 + compute_120 PTX
#   libemboss_align_cuda_cu12.so CUDA 12: sm_75,80,86,89,90     + compute_90 PTX
# Usage: scripts/build_cuda.sh <outdir>   (NVCC13 / NVCC12 override the compilers)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: build_cuda.sh <outdir>}
mkdir -p "$out"
NVCC13=${NVCC13:-/usr/local/cuda-13.2/bin/nvcc}
NVCC12=${NVCC12:-/usr/local/cuda-12.8/bin/nvcc}
src="$here/cuda/eaf_cuda.cu"
common=(-O3 -shared -Xcompiler -fPIC,-fvisibility=hidden -cudart static
        -Xcompiler -static-libstdc++,-static-libgcc -Xlinker --as-needed,-z,defs,--exclude-libs,ALL)

g13=()
for a in 75 80 86 89 90 120; do g13+=(-gencode "arch=compute_$a,code=sm_$a"); done
g13+=(-gencode arch=compute_120,code=compute_120)
g12=()
for a in 75 80 86 89 90; do g12+=(-gencode "arch=compute_$a,code=sm_$a"); done
g12+=(-gencode arch=compute_90,code=compute_90)

"$NVCC13" "${common[@]}" "${g13[@]}" -o "$out/libemboss_align_cuda.so" "$src" &
p13=$!
"$NVCC12" "${common[@]}" "${g12[@]}" -o "$out/libemboss_align_cuda_cu12.so" "$src" &
p12=$!
wait $p13
wait $p12
for f in "$out"/libemboss_align_cuda*.so; do
  echo "== $f"
  ldd "$f"
  nm -D --defined-only "$f" | grep ' T eaf_' || { echo "missing exports in $f" >&2; exit 1; }
done
