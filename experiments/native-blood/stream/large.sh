#!/usr/bin/env bash
# Candidate only. Use a sparse-capable filesystem. No multi-GiB Python buffer.
set -euo pipefail
input=$(mktemp)
trap 'rm -f -- "$input"' EXIT
printf '>one\n' > "$input"
truncate -s 4294967301 "$input"
printf '\n>two\nZ' >> "$input"
export LC_ALL=C
cap=16384
flags=(-Hi)
if [[ ${2:-} == --asm ]]; then
    cap=976
    flags=(-H -i)
fi
(ulimit -v "$cap"; exec "$1" -i "$input") | cmp - <(printf '4294967296 5 4294967302\n1 4294967307 4294967308\n')
(ulimit -v "$cap"; exec "$1" "${flags[@]}" "$input") | cmp - <(printf 'one 4294967296 5 4294967302\ntwo 1 4294967307 4294967308\n')
echo "Both sparse-file checks passed under a $cap KiB address-space cap."
