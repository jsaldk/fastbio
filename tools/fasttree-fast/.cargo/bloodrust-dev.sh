#!/usr/bin/env bash
# Opt-in BloodRust dev/release helper for fasttree-fast.
# Uses rust-lld for dev links and target-cpu=native with strict -fma for BloodRust.
set -euo pipefail
MODE="${1:-bloodrust}"
shift || true
case "$MODE" in
  dev)
    RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-fuse-ld=lld" cargo build "$@"
    ;;
  bloodrust)
    RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native -C target-feature=-fma" \
      cargo build --profile bloodrust "$@"
    ;;
  *)
    echo "usage: $0 [dev|bloodrust] [cargo args...]" >&2
    exit 2
    ;;
esac
