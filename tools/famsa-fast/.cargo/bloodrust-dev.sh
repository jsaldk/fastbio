#!/usr/bin/env bash
# Opt-in BloodRust dev/release helper for famsa-fast.
# Uses rust-lld for dev links and fat LTO + target-cpu=native (-fma) + unwind for BloodRust.
set -euo pipefail
MODE="${1:-bloodrust}"
shift || true
case "$MODE" in
  dev)
    RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-fuse-ld=lld" cargo build "$@"
    ;;
  bloodrust)
    FAMSA_SKIP_CUDA="${FAMSA_SKIP_CUDA:-1}" \
    RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native -C target-feature=-fma" \
      cargo build --profile bloodrust "$@"
    ;;
  *)
    echo "usage: $0 [dev|bloodrust] [cargo args...]" >&2
    exit 2
    ;;
esac
