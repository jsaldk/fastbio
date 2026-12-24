#!/usr/bin/env bash
set -euo pipefail
DIST_DIR="$(cd "$(dirname "$0")" && pwd)"
PREFIX="${1:-}"
if [ -z "$PREFIX" ]; then
    echo "usage: $0 <install_prefix>" >&2
    exit 2
fi
mkdir -p "$PREFIX/bin" "$PREFIX/lib" "$PREFIX/wrappers"
install -m 0755 "$DIST_DIR/bin/idba-fast" "$PREFIX/bin/idba-fast"
if [ -f "$DIST_DIR/lib/libidba_fast_cuda.so" ]; then
    install -m 0755 "$DIST_DIR/lib/libidba_fast_cuda.so" "$PREFIX/lib/libidba_fast_cuda.so"
fi
if [ -f "$DIST_DIR/lib/libidba_fast_cuda_cu12.so" ]; then
    install -m 0755 "$DIST_DIR/lib/libidba_fast_cuda_cu12.so" "$PREFIX/lib/libidba_fast_cuda_cu12.so"
fi
install -m 0755 "$DIST_DIR/wrappers/idba_ud" "$PREFIX/wrappers/idba_ud"
install -m 0755 "$DIST_DIR/wrappers/fq2fa" "$PREFIX/wrappers/fq2fa"
install -m 0644 "$DIST_DIR/LICENSE" "$PREFIX/LICENSE"
install -m 0644 "$DIST_DIR/README.md" "$PREFIX/README.md"
ln -sf ../wrappers/idba_ud "$PREFIX/bin/idba_ud"
ln -sf ../wrappers/fq2fa "$PREFIX/bin/fq2fa"
chmod -R a+rX "$PREFIX"
echo "Installed idba-fast to $PREFIX"
