#!/usr/bin/env bash
# Fetch upstream HH-suite v3.3.0 context_data.crf into data/ (excluded from git to stay <= 500 KB).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST="$ROOT/data/context_data.crf"
mkdir -p "$ROOT/data"
if [ -s "$DST" ]; then
  exit 0
fi
if [ -n "${HHSUITE_UPSTREAM_DATA_DIR:-}" ] && [ -r "$HHSUITE_UPSTREAM_DATA_DIR/context_data.crf" ]; then
  cp "$HHSUITE_UPSTREAM_DATA_DIR/context_data.crf" "$DST"
  exit 0
fi
URL="https://raw.githubusercontent.com/soedinglab/hh-suite/v3.3.0/data/context_data.crf"
echo "Fetching $URL -> $DST"
curl -fsSL "$URL" -o "$DST"
