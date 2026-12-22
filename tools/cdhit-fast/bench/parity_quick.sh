#!/usr/bin/env bash
# parity_quick.sh FAST_BIN UPSTREAM_DIR WORKDIR THREADS
# Small-input parity sweep: byte-compares representative FASTA and .clstr with upstream.
# Env: FAST_EXTRA (extra cdhit-fast flags, e.g. "--device cuda"), FAST_TAG (output prefix).
# Inputs expected in WORKDIR: sp20k.fa s2k.fa g.fa (see bench/make_dataset.py).
set -uo pipefail
F=$1; U=$2; W=$3; T=${4:-8}
cd "$W" || exit 2
fail=0
run() {
  local name=$1 tool=$2; shift 2
  if [[ ! -s up_$name.clstr ]]; then "$U/$tool" "$@" -o "up_$name" > "up_$name.log" 2>&1; fi
  local o="f${FAST_TAG:-}_$name"
  # shellcheck disable=SC2086
  "$F" "$tool" "$@" -o "$o" -T "$T" ${FAST_EXTRA:-} > "$o.log" 2>&1
  if cmp -s "up_$name" "$o" && cmp -s "up_$name.clstr" "$o.clstr"; then
    echo "PARITY $name"
  else
    echo "DIFF   $name"; fail=1
  fi
}
run s20_c90    cd-hit -i sp20k.fa -c 0.9 -n 5 -d 0
run s20_c90g1  cd-hit -i sp20k.fa -c 0.9 -n 5 -g 1 -d 0
run s20_local  cd-hit -i sp20k.fa -c 0.9 -n 5 -G 0 -aS 0.8 -aL 0.8 -p 1
run s20_sc     cd-hit -i sp20k.fa -c 0.95 -n 5 -s 0.9 -g 1 -sc 1 -b 15 -l 30
run s20_M100   cd-hit -i sp20k.fa -c 0.9 -n 5 -M 100 -d 0
run s20_M95g1  cd-hit -i sp20k.fa -c 0.9 -n 5 -M 95 -g 1 -d 0
run s20_M100aL cd-hit -i sp20k.fa -c 0.9 -n 5 -M 100 -aL 0.9 -d 0
run s20_c80    cd-hit -i sp20k.fa -c 0.8 -n 5
run s20_c70    cd-hit -i sp20k.fa -c 0.7 -n 4 -bak 1
run s2k_c50n2  cd-hit -i s2k.fa -c 0.5 -n 2 -d 0
run s2k_c60g1  cd-hit -i s2k.fa -c 0.6 -n 3 -g 1 -d 0 -aS 0.5
run g_c95      cd-hit-est -i g.fa -c 0.95 -n 10 -d 0
run g_c90g1    cd-hit-est -i g.fa -c 0.9 -n 8 -g 1 -d 0
run g_c90r0    cd-hit-est -i g.fa -c 0.9 -n 8 -r 0 -p 1
run g_c85cov   cd-hit-est -i g.fa -c 0.85 -n 6 -aS 0.9 -G 0 -mask NX
run d2         cd-hit-2d -i s2k.fa -i2 sp20k.fa -c 0.9 -n 5 -d 0
run d2g1       cd-hit-2d -i s2k.fa -i2 sp20k.fa -c 0.8 -n 5 -g 1 -s2 0.8
run e2d        cd-hit-est-2d -i g.fa -i2 g.fa -c 0.95 -n 10
exit $fail
