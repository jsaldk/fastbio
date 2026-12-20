#!/usr/bin/env bash
# Builds the two dlopen-able CUDA back ends of lolalign-fast:
#   liblolalign_cuda.so       CUDA 13: sm_75,80,86,89,90,120 + compute_120 PTX
#   liblolalign_cuda_cu12.so  CUDA 12: sm_75,80,86,89,90     + compute_90 PTX
# Usage: scripts/build_cuda.sh <outdir> [quick]   (NVCC13 / NVCC12 override the compilers;
#        "quick" builds only the CUDA 13 library for sm_86 with ptxas statistics, for development)
# No -lineinfo / -G: the libraries carry no source paths. -fmad=false keeps every multiply and add separately
# rounded (fused multiply-adds are explicit in the source), as required for bit-identical CPU/GPU results.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: build_cuda.sh <outdir> [quick]}
mkdir -p "$out"
NVCC13=${NVCC13:-/usr/local/cuda-13.2/bin/nvcc}
NVCC12=${NVCC12:-/usr/local/cuda-12.8/bin/nvcc}
cd "$here"
src="cuda/lol_cuda.cu"
common=(${NVCC_EXTRA:-} -O3 -std=c++17 -fmad=false -prec-div=true -prec-sqrt=true -ftz=false -shared
        -Xcompiler -fPIC,-fvisibility=hidden,-fno-ident -cudart static
        -Xcompiler -static-libstdc++,-static-libgcc -Xlinker --as-needed,-z,defs,--exclude-libs,ALL)
if [[ "${2:-}" == quick ]]; then
  "$NVCC13" "${common[@]}" -Xptxas -v -gencode arch=compute_86,code=sm_86 -o "$out/liblolalign_cuda.so" "$src"
  exit 0
fi
g13=()
for a in 75 80 86 89 90 120; do g13+=(-gencode "arch=compute_$a,code=sm_$a"); done
g13+=(-gencode arch=compute_120,code=compute_120)
g12=()
for a in 75 80 86 89 90; do g12+=(-gencode "arch=compute_$a,code=sm_$a"); done
g12+=(-gencode arch=compute_90,code=compute_90)
"$NVCC13" "${common[@]}" "${g13[@]}" -o "$out/liblolalign_cuda.so" "$src" &
p13=$!
"$NVCC12" "${common[@]}" "${g12[@]}" -o "$out/liblolalign_cuda_cu12.so" "$src" &
p12=$!
wait $p13
wait $p12
for f in "$out"/liblolalign_cuda*.so; do
  echo "== $f"
  ldd "$f"
  nm -D --defined-only "$f" | grep ' T lol_cuda_' || { echo "missing exports in $f" >&2; exit 1; }
done
