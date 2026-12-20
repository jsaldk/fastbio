#!/usr/bin/env bash
# Build everything and stage a relocatable distribution:
#   <dist>/bin/mkdssp-fast, lib/libdssp_fast.so (C ABI),
#   lib/libdssp_fast_cuda*.so (dlopen'ed from <bin>/../lib), include/dssp_fast.h,
#   wrappers/mkdssp, LICENSE, README.md, SHA256SUMS
# Usage: scripts/stage_dist.sh <dist_dir>   (CARGO_TARGET_DIR, NVCC13, NVCC12 honoured)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
dist=${1:?usage: stage_dist.sh <dist_dir>}
target=${CARGO_TARGET_DIR:-$here/target}
cuda_out="$target/cuda"

(cd "$here" && CARGO_TARGET_DIR="$target" cargo build --release --locked)
"$here/scripts/build_cuda.sh" "$cuda_out" > /dev/null

rm -rf "$dist"
mkdir -p "$dist/bin" "$dist/lib" "$dist/include" "$dist/wrappers"
install -m 755 "$target/release/mkdssp-fast" "$dist/bin/"
strip "$dist/bin/mkdssp-fast"
install -m 755 "$target/release/libdssp_fast.so" "$dist/lib/"
strip --strip-unneeded "$dist/lib/libdssp_fast.so"
for f in libdssp_fast_cuda.so libdssp_fast_cuda_cu12.so; do
  install -m 755 "$cuda_out/$f" "$dist/lib/"   # found via <bin>/../lib at run time
done
install -m 644 "$here/include/dssp_fast.h" "$dist/include/"
install -m 755 "$here/wrappers/mkdssp" "$dist/wrappers/"
install -m 644 "$here/LICENSE" "$here/README.md" "$dist/"
(cd "$dist" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)

echo "== ldd"
for f in "$dist/bin/mkdssp-fast" "$dist/lib/"*.so; do echo "-- $(basename "$f")"; ldd "$f" | awk '{print "   " $1}'; done
bad=$(for f in "$dist/bin/mkdssp-fast" "$dist/lib/"*.so; do ldd "$f"; done | awk '{print $1}' | grep -v -E '^(linux-vdso\.so\.1|libc\.so\.6|libm\.so\.6|libgcc_s\.so\.1|/lib64/ld-linux-x86-64\.so\.2)$' || true)
[ -z "$bad" ] || { echo "unexpected shared libraries: $bad" >&2; exit 1; }
echo "== strings (build paths)"
if strings -a "$dist"/bin/mkdssp-fast "$dist"/lib/*.so | grep -E '/(home|z|net|tmp|var/tmp)/' ; then
  echo "build paths found in binaries" >&2; exit 1
fi
echo "none"
echo "== cuobjdump (cubins beyond the six/five arches belong to the static CUDA runtime)"
for f in "$dist/lib/libdssp_fast_cuda.so" "$dist/lib/libdssp_fast_cuda_cu12.so"; do
  echo "-- $(basename "$f")"
  cuobjdump --list-elf "$f" | sed 's/^/   /'
  cuobjdump --list-ptx "$f" | sed 's/^/   /'
done
echo "staged $dist"
