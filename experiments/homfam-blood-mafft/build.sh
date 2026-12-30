#!/usr/bin/env bash
set -euo pipefail

# Reproducible build script for the pure native Blood MAFFT FFT-NS-2 executable.
# Zero C/Rust/FFI aligners; links only standard libc.
#
# Environment overrides:
#   BLOOD_BIN       Path to blood compiler binary (default: blood in PATH)
#   BLOOD_CLANG     Path to clang-18 used by blood LLVM backend (optional)
#   BLOOD_TOOLCHAIN Blood toolchain mode (optional, e.g. local)
#   BLOOD_OPT       LLVM optimization level (default: 3)
#   BLOOD_LTO       LLVM LTO mode: thin|full|none (default: full)
#   BLOOD_CPU       Target CPU / ISA flags (default: x86-64-v3)
#   BLOOD_JOBS      Parallel compile jobs (default: 16)
#   BLOOD_DB        Optional compiler cache database directory
#   BLOOD_OUT       Output binary path (default: ./target/mafft-blood)
#   BLOOD_PGO_USE   Optional merged .profdata path for PGO-optimized build
#   SKIP_TESTS      Set to 1 to skip check/lint/test before building

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BLOOD_BIN="${BLOOD_BIN:-blood}"
BLOOD_OPT="${BLOOD_OPT:-3}"
BLOOD_LTO="${BLOOD_LTO:-full}"
BLOOD_CPU="${BLOOD_CPU:-x86-64-v3}"
BLOOD_JOBS="${BLOOD_JOBS:-16}"
BLOOD_OUT="${BLOOD_OUT:-${SCRIPT_DIR}/target/mafft-blood}"

export BLOOD_CPU
export BLOOD_JOBS
if [[ -n "${BLOOD_CLANG:-}" ]]; then
    export BLOOD_CLANG
fi
if [[ -n "${BLOOD_TOOLCHAIN:-}" ]]; then
    export BLOOD_TOOLCHAIN
fi

mkdir -p "$(dirname "${BLOOD_OUT}")"

DB_ARGS=()
if [[ -n "${BLOOD_DB:-}" ]]; then
    DB_ARGS=(--db "${BLOOD_DB}")
fi

PGO_ARGS=()
if [[ -n "${BLOOD_PGO_USE:-}" ]]; then
    PGO_ARGS=(--pgo="use=${BLOOD_PGO_USE}")
fi

cd "${SCRIPT_DIR}"
if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
    "${BLOOD_BIN}" "${DB_ARGS[@]}" check
    "${BLOOD_BIN}" "${DB_ARGS[@]}" lint
    "${BLOOD_BIN}" "${DB_ARGS[@]}" test --timeout 30
fi
"${BLOOD_BIN}" "${DB_ARGS[@]}" build --release --opt="${BLOOD_OPT}" --lto="${BLOOD_LTO}" "${PGO_ARGS[@]}" -o "${BLOOD_OUT}"
ls -lh "${BLOOD_OUT}"
