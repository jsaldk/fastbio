#!/usr/bin/env bash
# Build the two command profiles into an existing scratch directory.
set -euo pipefail
out=$(realpath -e -- "${1:?missing output directory}")
cd "$(dirname "$0")"
for mode in bed mask; do
    as --64 "$mode/command.S" -o "$out/$mode.o"
    ld -z noexecstack -o "$out/$mode-asm" "$out/$mode.o"
    if readelf -l "$out/$mode-asm" | grep -q INTERP; then
        echo "Unexpected interpreter" >&2
        exit 1
    fi
done
