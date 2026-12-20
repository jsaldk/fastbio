#!/usr/bin/env bash
# Matched benchmark + parity run on one GPU node (runs inside a Slurm job).
# Every run is pinned to the CPUs of the allocation; the reference runs on
# the same CPUs at the same time slot.
# Usage: bench_job.sh <stage_dir>
#   <stage_dir>/bin/mkdssp-fast, <stage_dir>/lib/libdssp_fast_cuda*.so,
#   <stage_dir>/ref/mkdssp-ref (reference DSSP 2.0.4, static build),
#   <stage_dir>/cohort.tar.zst (pdb/*.pdb + c100.txt c1000.txt full.txt)
# Results: <stage_dir>/out/<job id>/{log.txt,times.tsv,vram.txt,outputs.tar.zst}
set -uo pipefail
S=$(cd "$1" && pwd)
J=${SLURM_JOB_ID:-local$$}
W=/var/tmp/dssp-fast/bench_$J
O=$S/out/bench_$J
mkdir -p "$W" "$O"
trap 'rm -rf "$W"' EXIT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec > >(tee "$O/log.txt") 2>&1

echo "== host"
uname -r; ldd --version | head -1
grep -m1 'model name' /proc/cpuinfo
CPUS=$(python3 -c "import os; print(','.join(map(str, sorted(os.sched_getaffinity(0)))))")
NT=$(python3 -c "import os; print(len(os.sched_getaffinity(0)))")
C0=${CPUS%%,*}
echo "allocated cpus ($NT): $CPUS"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,pci.bus_id,driver_version,memory.total --format=csv,noheader

cp -r "$S/bin" "$S/lib" "$S/ref" "$W/"
tar -C "$W" --zstd -xf "$S/cohort.tar.zst"
cat "$W"/pdb/*.pdb > /dev/null   # warm the page cache for every run
cd "$W"
BIN=$W/bin/mkdssp-fast
R=$W/ref/mkdssp-ref
T="taskset -c $CPUS"
CU12=$W/lib/libdssp_fast_cuda_cu12.so

$BIN --info
DSSP_FAST_CUDA_LIB=$CU12 $BIN --info

tm() { # label cmd... -> times.tsv: label, wall s, max RSS KiB, exit code
  local label=$1; shift
  local rc=0
  /usr/bin/time -f "%e %M" -o "$W/.t" "$@" > "$W/.o" 2>&1 || rc=$?
  echo -e "$label\t$(tail -1 "$W/.t" | tr ' ' '\t')\t$rc" | tee -a "$O/times.tsv"
  grep -v '^pdb/' "$W/.o" | tail -2
}

vram() { # label cmd...: peak used_memory of mkdssp-fast processes on the GPU
  local label=$1; shift
  ( while true; do nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null | grep mkdssp-fast; sleep 0.05; done ) > "$W/.vram" &
  local sp=$!
  "$@"
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  echo -e "$label\t$(awk -F', ' 'BEGIN{m=0} {if ($3+0>m) m=$3+0} END{print m}' "$W/.vram")\tMiB\t$(wc -l < "$W/.vram") samples" | tee -a "$O/vram.txt"
}

ref_seq() { # upstream usage: one process per structure
  mkdir -p "$W/rout"
  while read -r f; do
    "$R" -i "$f" -o "$W/rout/$(basename "$f" .pdb).dssp" 2>/dev/null
  done < "$1"
}
ref_par() { # upstream parallelised by hand over the same CPUs
  mkdir -p "$W/rpar"
  xargs -P "$NT" -I{} sh -c 'f={}; "$0" -i "$f" -o "$1/rpar/$(basename "$f" .pdb).dssp" 2>/dev/null' "$R" "$W" < "$1"
}
export -f ref_seq ref_par
export W R NT

for c in c100 c1000 full; do
  L=$W/$c.txt
  echo "== cohort $c ($(wc -l < "$L") files)"
  tm "$c ref_1proc_per_file" $T bash -c "ref_seq $L"
  tm "$c ref_xargs_P$NT" $T bash -c "ref_par $L"
  if [ "$c" = full ]; then tar -C "$W" --zstd -cf "$O/ref_node_outputs.tar.zst" rout; fi
  rm -rf "$W/rout" "$W/rpar"
  for rep in 1 2 3; do
    rm -rf o_cpu; tm "$c fast_cpu_t$NT r$rep" $T timeout 900 $BIN -i "$L" -o o_cpu --device cpu --threads "$NT" -v
  done
  for rep in 1 2 3; do
    rm -rf o_gpu; vram "$c cuda13 r$rep" tm "$c fast_cuda13_t$NT r$rep" $T timeout 900 $BIN -i "$L" -o o_gpu --device cuda --threads "$NT" -v
  done
  for rep in 1 2 3; do
    rm -rf o_g12; vram "$c cuda12 r$rep" tm "$c fast_cuda12_t$NT r$rep" env DSSP_FAST_CUDA_LIB=$CU12 $T timeout 900 $BIN -i "$L" -o o_g12 --device cuda --threads "$NT" -v
  done
done

echo "== one thread (full cohort): per-core comparison"
rm -rf o_t1; tm "full fast_cpu_t1" taskset -c "$C0" timeout 900 $BIN -i full.txt -o o_t1 --device cpu --threads 1 -v
echo "== stage profile (full cohort)"
rm -rf o_p; DSSP_FAST_PROFILE=1 $T $BIN -i full.txt -o o_p --device cpu --threads "$NT" -v 2>&1 | grep -v '^pdb/'
rm -rf o_p; DSSP_FAST_PROFILE=1 $T $BIN -i full.txt -o o_p --device cuda --threads "$NT" -v 2>&1 | grep -v '^pdb/'
echo "== CPU fallback + oversubscription: CUDA_VISIBLE_DEVICES='' taskset -c $C0 --threads 8"
CUDA_VISIBLE_DEVICES="" $BIN --info
rm -rf o_fb; CUDA_VISIBLE_DEVICES="" tm "full fallback_taskset1_t8" taskset -c "$C0" timeout 900 $BIN -i full.txt -o o_fb --threads 8 -v
echo "== SIMD levels (full cohort)"
for k in avx2 scalar; do rm -rf "o_$k"; DSSP_FAST_SIMD=$k tm "full fast_cpu_t${NT}_$k" $T timeout 900 $BIN -i full.txt -o "o_$k" --device cpu --threads "$NT" -v; done
echo "== single large structure, --device auto vs cuda vs cpu"
big=pdb/8cpz.pdb; [ -f "$big" ] || big=$(ls -S pdb/*.pdb | head -1); echo "$big"
for d in cpu cuda; do tm "single $(basename "$big" .pdb) $d" $T $BIN -i "$big" -o "single_$d.dssp" --device $d --threads "$NT"; done
tm "single $(basename "$big" .pdb) ref" $T "$R" -i "$big" -o single_ref.dssp
echo "== pack outputs"
tar -C "$W" --zstd -cf "$O/outputs.tar.zst" o_cpu o_gpu o_g12 o_t1 o_fb o_avx2 o_scalar single_cpu.dssp single_cuda.dssp single_ref.dssp
echo done
