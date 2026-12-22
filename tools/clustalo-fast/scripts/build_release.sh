#!/usr/bin/env bash
# Release build of the CLI with build-machine paths (cargo registry, checkout, home) remapped out of
# the panic-location strings, so the shipped binary carries no local filesystem paths.
# Usage: scripts/build_release.sh [extra cargo args]
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
cargo_home=${CARGO_HOME:-$HOME/.cargo}
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$here=/clustalo-fast --remap-path-prefix=$HOME=/home"
cd "$here"
cargo build --release "$@"
