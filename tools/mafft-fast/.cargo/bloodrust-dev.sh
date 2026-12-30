#!/usr/bin/env bash
# Opt-in BloodRust dev/release helper for mafft-fast.
# Uses rust-lld for fast dev links and target-cpu=native with -fma for bit-exact BloodRust builds.
set -euo pipefail
MODE="${1:-bloodrust}"
shift || true
case "$MODE" in
  dev)
    RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-fuse-ld=lld" cargo build --workspace "$@"
    ;;
  bloodrust)
    RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native -C target-feature=-fma" \
      cargo build --profile bloodrust --bin mafft-fast "$@"
    ;;
  *)
    echo "usage: $0 [dev|bloodrust] [cargo args...]" >&2
    exit 2
    ;;
esac
