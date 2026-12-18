#!/bin/bash
# Flag-matrix parity suite: runs upstream FastTree ($REF) and fasttree-fast ($NEW)
# with identical arguments and compares stdout byte-for-byte, plus the -log file
# and stderr with timing numbers masked.
# usage: REF=/path/FastTree NEW=/path/fasttree-fast DATA=dir OUT=dir [EXTRA="-threads 4"] parity_suite.sh
set -u
REF=${REF:?}; NEW=${NEW:?}; DATA=${DATA:?}; OUT=${OUT:-./parity_out}; EXTRA=${EXTRA:-}
mkdir -p "$OUT"; cd "$OUT"
mask() { sed -E 's/[0-9]+\.[0-9]+ seconds/T seconds/g; s/Time [0-9.]+/Time T/g; s/after [0-9.]+ sec/after T sec/g; s/in [0-9.]+ seconds/in T seconds/g; s/^ *[0-9]+\.[0-9]+ seconds: .*$//; s/,? OpenMP \([0-9]+ threads\)//; /^$/d' "$1"; }
pass=0; fail=0
t() {
  local name=$1; shift
  "$REF" "$@" > ref_$name.out 2> ref_$name.err; local rr=$?
  [ -f log.txt ] && mv log.txt ref_$name.log
  "$NEW" $EXTRA "$@" > new_$name.out 2> new_$name.err; local rn=$?
  [ -f log.txt ] && mv log.txt new_$name.log
  local ok=1 why=""
  [ $rr -eq $rn ] || { ok=0; why="$why exit($rr/$rn)"; }
  cmp -s ref_$name.out new_$name.out || { ok=0; why="$why stdout"; }
  if [ -f ref_$name.log ]; then
    diff -q <(mask ref_$name.log | grep -v '^Command:') <(mask new_$name.log | grep -v '^Command:') >/dev/null || { ok=0; why="$why log"; }
  fi
  diff -q <(mask ref_$name.err) <(mask new_$name.err) >/dev/null || why="$why (stderr-diff)"
  if [ $ok -eq 1 ]; then pass=$((pass+1)); echo "PASS $name$why"; else fail=$((fail+1)); echo "FAIL $name:$why"; fi
}
A=$DATA/aa53.fa; B=$DATA/aa155.fa; N=$DATA/nt120.fa
t default $A
t nosupport -nosupport $A
t fastest -fastest $B
t slow -slow $A
t bionj -bionj $B
t pseudo -pseudo $B
t pseudo05 -pseudo 0.5 $A
t gamma -gamma $B
t wag -wag $B
t nocat -nocat $A
t cat4 -cat 4 $B
t mlacc2 -mlacc 2 -slownni $A
t mlacc3 -mlacc 3 $A
t noml -noml $B
t nome -nome $B
t spr -spr 4 -sprlength 5 $B
t boot -boot 100 -seed 7 $B
t notop -notop $B
t 2nd -2nd $B
t topm -topm 2.0 -close 0.5 -refresh 0.6 $B
t nni0 -nni 0 -mlnni 3 $B
t approxml -approxml $B
t rawdist -rawdist -noml $B
t nomatrix -nomatrix $B
t nt -nt $N
t nt_gtr -nt -gtr $N
t nt_gtr_gamma -nt -gtr -gamma $N
t nt_gtrrates -nt -gtrrates 1 2 1 1 3 1 -gtrfreq 0.2 0.3 0.3 0.2 $N
t nt_noml -nt -noml $N
t nt_fastest -nt -fastest $N
t nt_pseudo_bionj -nt -pseudo -bionj $N
t log -log log.txt -gamma $B
t constraints -constraints $DATA/aa155.con $B
t makematrix -makematrix $A
t makematrix_nt -nt -makematrix $N
t multi -n 2 $DATA/aa53x2.phy
t quote -quote $DATA/aa53q.fa
ref_default=$(ls ref_default.out)
t intree -intree ref_default.out -nome -mllen $A
t intree_nni -intree ref_bionj.out $B
t intree1 -intree1 ref_default.out -n 1 $A
ts() { # stdin variant: t_stdin name file args...
  local name=$1 f=$2; shift 2
  "$REF" "$@" < "$f" > ref_$name.out 2> ref_$name.err; local rr=$?
  "$NEW" $EXTRA "$@" < "$f" > new_$name.out 2> new_$name.err; local rn=$?
  if [ $rr -eq $rn ] && cmp -s ref_$name.out new_$name.out; then pass=$((pass+1)); echo "PASS $name"; else fail=$((fail+1)); echo "FAIL $name"; fi
}
ts stdin_quiet $A -quiet
t out_file -out out.nwk $A
echo "PASSED $pass FAILED $fail"
