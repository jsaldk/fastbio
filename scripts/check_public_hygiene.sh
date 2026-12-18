#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Forbidden internal paths, hostnames, proprietary names, and excluded tools
PATTERN='(/z/bio|/z/home|/net/ged|nzcorp|novonesis|nextzyme|nanoplm|elnatlas|signalp|dmasif|\bpuma\b|\bkoala\b|\bpika\b|hhb-gpu|green-clustering|\bsej\b|\bulv\b|\brhino|\bjrsx\b|bioinf_students|U:\\git)'

# Disallowed binary, weight, and internal report extensions
BAD_EXT='\.(so|o|a|dylib|slae|asurf|ezm|sp6|catasub|llpack|grsp|am3d|esm2|sqdy|pt|pth|safetensors|ckpt|pdf|pptx|png)$'
MAX_BYTES=512000

fail=0

mapfile -t FILES < <(git ls-files)
if [ "${#FILES[@]}" -eq 0 ]; then
  echo "ERROR: no tracked files found (stage files with git add first)." >&2
  exit 1
fi

for f in "${FILES[@]}"; do
  [ -f "$f" ] || continue
  # Skip this script itself when scanning for the forbidden regex literal
  if [ "$f" != "scripts/check_public_hygiene.sh" ]; then
    if grep -niE "$PATTERN" "$f"; then
      echo "LEAK_MATCH in $f" >&2
      fail=1
    fi
  fi
  if [[ "$f" =~ $BAD_EXT ]]; then
    echo "DISALLOWED_EXTENSION: $f" >&2
    fail=1
  fi
  sz=$(stat -c%s "$f")
  if [ "$sz" -gt "$MAX_BYTES" ]; then
    echo "OVERSIZED_FILE ($sz bytes > $MAX_BYTES): $f" >&2
    fail=1
  fi
done

if [ "$fail" -ne 0 ]; then
  echo "HYGIENE CHECK FAILED" >&2
  exit 1
fi

echo "HYGIENE CHECK PASSED (${#FILES[@]} tracked files, 0 leaks, 0 disallowed binaries, max <= 500 KB)"
