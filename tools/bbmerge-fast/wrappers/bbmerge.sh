#!/bin/sh
# Drop-in wrapper for BBMerge (BBTools 38.94).
self=$(readlink -f "$0" 2>/dev/null || printf '%s\n' "$0")
d=$(dirname "$self")

bin=""
for candidate in "$d/../bin/bbmerge-fast" "$d/../bbmerge-fast" "$d/bbmerge-fast" "$d/../target/release/bbmerge-fast"; do
  if [ -x "$candidate" ]; then
    bin="$candidate"
    break
  fi
done

if [ -z "$bin" ]; then
  bin="bbmerge-fast"
fi

exec "$bin" "$@"
