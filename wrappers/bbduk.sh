#!/bin/sh
# Drop-in replacement wrapper for BBDuk (BBTools 38.94).
# Resolves symlinks cleanly so it works from any symlinked bin directory.
self=$(readlink -f "$0" 2>/dev/null || printf '%s\n' "$0")
d=$(dirname "$self")

bin=""
for candidate in "$d/../bin/bbduk-fast" "$d/../bbduk-fast" "$d/bbduk-fast" "$d/../target/release/bbduk-fast"; do
  if [ -x "$candidate" ]; then
    bin="$candidate"
    break
  fi
done

if [ -z "$bin" ]; then
  bin="bbduk-fast"
fi

exec "$bin" "$@"
