#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Generic leak patterns safe to keep in a public repository.
# Maintainers may supply an additional local regex file via
# FASTBIO_HYGIENE_EXTRA_PATTERN_FILE or ~/.config/fastbio/hygiene_extra.regex.
PATTERN='(BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY|/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/)'
EXTRA_FILE="${FASTBIO_HYGIENE_EXTRA_PATTERN_FILE:-$HOME/.config/fastbio/hygiene_extra.regex}"
EXTRA_PATTERN=""
if [ -f "$EXTRA_FILE" ]; then
  EXTRA_PATTERN="$(tr -d '\r\n' < "$EXTRA_FILE")"
fi

# Disallowed binary, weight, and report extensions
BAD_EXT='\.(so|o|a|dylib|ezm|sp6|catasub|grsp|am3d|esm2|sqdy|pt|pth|safetensors|ckpt|pdf|pptx|png)$'
MAX_BYTES=512000

fail=0

mapfile -t FILES < <(git ls-files)
if [ "${#FILES[@]}" -eq 0 ]; then
  echo "ERROR: no tracked files found (stage files with git add first)." >&2
  exit 1
fi

for f in "${FILES[@]}"; do
  [ -f "$f" ] || continue
  if [ "$f" != "scripts/check_public_hygiene.sh" ]; then
    if grep -niE "$PATTERN" "$f"; then
      echo "LEAK_MATCH in $f" >&2
      fail=1
    fi
    if [ -n "$EXTRA_PATTERN" ] && grep -niE "$EXTRA_PATTERN" "$f"; then
      echo "EXTRA_LEAK_MATCH in $f" >&2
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
