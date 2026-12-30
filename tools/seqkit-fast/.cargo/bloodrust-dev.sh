#!/usr/bin/env bash
# Opt-in BloodRust dev/release helper for seqkit-fast.
# Uses rust-lld (bundled with rustc) when available without altering default Cargo builds.
set -euo pipefail
MODE="${1:-bloodrust}"
shift || true
case "$MODE" in
  dev)
    RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-fuse-ld=lld" cargo build "$@"
    ;;
  bloodrust)
    RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native -C target-feature=-fma,-bmi2" \
      cargo build --profile bloodrust "$@"
    ;;
  *)
    echo "usage: $0 [dev|bloodrust] [cargo args...]" >&2
    exit 2
    ;;
esac
