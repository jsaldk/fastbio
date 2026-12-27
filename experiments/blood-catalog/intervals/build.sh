#!/usr/bin/env bash
# Build the two command profiles into an existing scratch directory.
set -euo pipefail
out=$(realpath -e -- "${1:?missing output directory}")
cd "$(dirname "$0")"
for mode in bed mask; do
    (cd "$mode"
     blood check
     blood lint
     blood test
     blood build -o "$out/$mode")
    rustc --edition 2021 -O -C lto=fat -C codegen-units=1 "$mode/port.rs" -o "$out/$mode-rust"
    as --64 "$mode/command.S" -o "$out/$mode.o"
    ld -z noexecstack -o "$out/$mode-asm" "$out/$mode.o"
    if readelf -l "$out/$mode-asm" | grep -q INTERP; then
        echo "Unexpected interpreter" >&2
        exit 1
    fi
done
