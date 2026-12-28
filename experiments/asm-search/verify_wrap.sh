#!/usr/bin/env bash
# Offline assembly build and fixture check, no repository checkout assumptions.
set -euo pipefail
cd "$(dirname "$0")"
make align OUT="$PWD/build/wrap/baseline"
make align OUT="$PWD/build/wrap/fast" ALIGN_FLAGS="--defsym FAST_WRAP=1"
make align OUT="$PWD/build/wrap/small" ALIGN_FLAGS="--defsym FAST_WRAP=1 --defsym READ_SIZE=37 --defsym WINDOW=1024 --defsym BATCH=3"
make align OUT="$PWD/build/wrap/off" ALIGN_FLAGS="--defsym FAST_WRAP=0"
for tool in mmseqs-align foldseek-align; do
  for mode in baseline off fast; do
    objcopy -O binary --only-section=.text "build/wrap/$mode/$tool" "build/wrap/$mode/$tool.text"
    test -s "build/wrap/$mode/$tool.text"
  done
  cmp "build/wrap/baseline/$tool.text" "build/wrap/off/$tool.text"
  if cmp -s "build/wrap/baseline/$tool.text" "build/wrap/fast/$tool.text"; then exit 1; fi
  sha256sum build/wrap/{baseline,off,fast}/"$tool.text"
done
if as --64 --defsym STREAM=1 --defsym FAST_WRAP=2 -o /dev/null search.s 2>build/invalid-flag.log; then exit 1; fi
grep -q "FAST_WRAP must be 0 or 1" build/invalid-flag.log
python3 -B check_fast_wrap.py --fixtures-only
