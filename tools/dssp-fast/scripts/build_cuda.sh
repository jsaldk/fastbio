#!/usr/bin/env bash
# Builds the two dlopen-able CUDA backends:
#   libdssp_fast_cuda.so       CUDA 13: sm_75,80,86,89,90,120 + compute_120 PTX
#   libdssp_fast_cuda_cu12.so  CUDA 12: sm_75,80,86,89,90     + compute_90 PTX
# -fmad=false keeps every double product/sum separately rounded (bit parity
# with the CPU path); no -lineinfo / -G so no source paths are embedded.
# Usage: scripts/build_cuda.sh <outdir>   (NVCC13 / NVCC12 override the compilers)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: build_cuda.sh <outdir>}
mkdir -p "$out"
NVCC13=${NVCC13:-/usr/local/cuda-13/bin/nvcc}
NVCC12=${NVCC12:-/usr/local/cuda-12/bin/nvcc}
tmp=$(mktemp -d "${TMPDIR:-/var/tmp}/dssp-cuda.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cp "$here/cuda/dssp_cuda.cu" "$tmp/dssp_cuda.cu"
common=(-O3 -fmad=false -shared -Xcompiler -fPIC,-fvisibility=hidden,-ffp-contract=off -cudart static
        -Xcompiler -static-libstdc++,-static-libgcc -Xlinker --as-needed,-z,defs,--exclude-libs,ALL)

g13=()
for a in 75 80 86 89 90 120; do g13+=(-gencode "arch=compute_$a,code=sm_$a"); done
g13+=(-gencode arch=compute_120,code=compute_120)
g12=()
for a in 75 80 86 89 90; do g12+=(-gencode "arch=compute_$a,code=sm_$a"); done
g12+=(-gencode arch=compute_90,code=compute_90)

# compile from a neutral directory so no checkout path ends up in the objects
(cd "$tmp" && "$NVCC13" "${common[@]}" "${g13[@]}" -o "$tmp/libdssp_fast_cuda.so" dssp_cuda.cu) &
p13=$!
(cd "$tmp" && "$NVCC12" "${common[@]}" "${g12[@]}" -o "$tmp/libdssp_fast_cuda_cu12.so" dssp_cuda.cu) &
p12=$!
wait $p13
wait $p12
strip --strip-unneeded "$tmp"/libdssp_fast_cuda*.so
cp "$tmp"/libdssp_fast_cuda*.so "$out/"
for f in "$out"/libdssp_fast_cuda.so "$out"/libdssp_fast_cuda_cu12.so; do
  echo "== $f"
  ldd "$f"
  nm -D --defined-only "$f" | grep ' T dssp_cuda_' || { echo "missing exports in $f" >&2; exit 1; }
done
