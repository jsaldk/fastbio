#!/usr/bin/env bash
# compare_md5.sh OUTDIR REF_MD5_FILE [SUFFIX_FROM SUFFIX_TO]
# REF_MD5_FILE: `md5sum` lines of reference outputs named <case>_T1 and <case>_T1.clstr.
# Outputs in OUTDIR are named <case>_T<threads>; prints PARITY/DIFF/MISSING per case.
set -uo pipefail
out=$1; ref=$2
fail=0
for f in $(awk '{print $2}' "$ref" | grep -v '\.clstr$'); do
  case=${f%_T1}
  got=$(ls "$out"/"${case}"_T* 2>/dev/null | grep -v -E '\.(clstr|log|time)$' | head -1)
  if [[ -z $got ]]; then echo "MISSING $case"; continue; fi
  a=$(md5sum < "$got" | cut -d' ' -f1); b=$(md5sum < "$got.clstr" | cut -d' ' -f1)
  ra=$(awk -v n="$f" '$2==n{print $1}' "$ref"); rb=$(awk -v n="$f.clstr" '$2==n{print $1}' "$ref")
  if [[ $a == "$ra" && $b == "$rb" ]]; then echo "PARITY  $case"; else echo "DIFF    $case"; fail=1; fi
done
exit $fail
