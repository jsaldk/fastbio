#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${1:-$ROOT/build}"
JOBS="${JOBS:-8}"

mkdir -p "$BUILD_DIR"
cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j "$JOBS"

echo "Built megahit-fast CPU binaries in $BUILD_DIR:"
ls -lh "$BUILD_DIR/megahit" "$BUILD_DIR/megahit_core" "$BUILD_DIR/megahit_core_popcnt" "$BUILD_DIR/megahit_core_no_hw_accel"
