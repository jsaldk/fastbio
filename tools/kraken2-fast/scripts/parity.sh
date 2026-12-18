#!/usr/bin/env bash
# Head-to-head parity matrix: upstream kraken2 vs kraken2-fast.
# Every output file (Kraken output, report, classified/unclassified reads) is
# compared byte for byte.
#
# Usage: parity.sh <upstream_kraken2> <kraken2-fast> <db_dir> <reads_dir> <work_dir> [device] [threads]
set -euo pipefail
UP=$1; FAST=$2; DB=$3; R=$4; W=$5; DEV=${6:-cpu}; T=${7:-4}
mkdir -p "$W"
pass=0; fail=0
declare -a FAILED=()

# FAST_ENV: extra environment for kraken2-fast only; STDIN_FILE: piped into both tools
FAST_ENV=(); STDIN_FILE=/dev/null
run_case() {  # name, then args shared by both tools (use @OUT@ for per-tool output prefix)
  local name=$1; shift
  local args=("$@")
  for tool in up fast; do
    local d="$W/$name/$tool"; rm -rf "$d"; mkdir -p "$d"
    local a=("${args[@]//@OUT@/$d}")
    if [[ $tool == up ]]; then
      cat "$STDIN_FILE" | "$UP" --db "$DB" --threads "$T" "${a[@]}" > "$d/stdout" 2> "$d/stderr" || echo "exit=$?" >> "$d/stderr"
    else
      cat "$STDIN_FILE" | env KRAKEN2_FAST_QUIET=1 "${FAST_ENV[@]}" "$FAST" --db "$DB" --threads "$T" --device "$DEV" "${a[@]}" \
        > "$d/stdout" 2> "$d/stderr" || echo "exit=$?" >> "$d/stderr"
    fi
  done
  local ok=1
  for f in $(cd "$W/$name/up" && ls); do
    [[ $f == stderr ]] && continue
    if ! cmp -s "$W/$name/up/$f" "$W/$name/fast/$f"; then ok=0; echo "  DIFF $name/$f"; fi
  done
  for f in $(cd "$W/$name/fast" && ls); do
    [[ -e $W/$name/up/$f ]] || { ok=0; echo "  EXTRA $name/$f"; }
  done
  # the summary lines (counts) must agree too
  if ! diff -q <(grep -E "sequences (classified|unclassified)" "$W/$name/up/stderr") \
               <(grep -E "sequences (classified|unclassified)" "$W/$name/fast/stderr") > /dev/null; then
    ok=0; echo "  DIFF $name/stderr-summary"
  fi
  local n; n=$(wc -l < "$W/$name/up/stdout")
  if (( ok )); then pass=$((pass+1)); printf 'PASS %-34s %8d lines\n' "$name" "$n";
  else fail=$((fail+1)); FAILED+=("$name"); printf 'FAIL %s\n' "$name"; fi
}

SE_FQ=$R/se_edge.fq; SE_FA=$R/se_edge.fa
P1=$R/pe_edge_1.fq; P2=$R/pe_edge_2.fq; PA1=$R/pe_edge_1.fa; PA2=$R/pe_edge_2.fa
LONG=$R/long.fa
GZ=$W/gz; mkdir -p "$GZ"
[[ -s $GZ/se_edge.fq.gz ]] || gzip -c "$SE_FQ" > "$GZ/se_edge.fq.gz"
[[ -s $GZ/pe_edge_1.fq.gz ]] || gzip -c "$P1" > "$GZ/pe_edge_1.fq.gz"
[[ -s $GZ/pe_edge_2.fq.gz ]] || gzip -c "$P2" > "$GZ/pe_edge_2.fq.gz"
[[ -s $GZ/se_edge.fa.bz2 ]] || bzip2 -c "$SE_FA" > "$GZ/se_edge.fa.bz2"
GEN=$W/gen; mkdir -p "$GEN"
# quality bytes >= 0x80 (signed char upstream) and one ~40 Mbp record (larger
# than one GPU call of 32 Mi bases: classified by the CPU engine inside a GPU run)
[[ -s $GEN/hibyte.fq ]] || head -n 4000 "$SE_FQ" | LC_ALL=C sed '4~4s/[I5]/\x90/g' > "$GEN/hibyte.fq"
[[ -s $GEN/contig.fa ]] || { echo ">contig1 all long reads joined twice"; { grep -v '^>' "$LONG"; grep -v '^>' "$LONG"; } | tr -d '\n' | fold -w 80; echo; head -n 40 "$SE_FA"; } > "$GEN/contig.fa"

run_case se_fq_default        --report @OUT@/report "$SE_FQ"
run_case se_fa_default        --report @OUT@/report "$SE_FA"
run_case se_fq_names_conf     --use-names --confidence 0.1 --report @OUT@/report "$SE_FQ"
run_case se_fq_conf05_mhg0    --confidence 0.5 --minimum-hit-groups 0 --report @OUT@/report "$SE_FQ"
run_case se_fq_conf1          --confidence 1 --report @OUT@/report "$SE_FQ"
run_case se_fq_mhg5           --minimum-hit-groups 5 --report @OUT@/report "$SE_FQ"
run_case se_fq_quick          --quick --report @OUT@/report "$SE_FQ"
run_case se_fq_quick_mhg1     --quick --minimum-hit-groups 1 "$SE_FQ"
run_case se_fq_quick_conf     --quick --confidence 0.3 "$SE_FQ"
run_case se_fq_minqual20      --minimum-base-quality 20 --classified-out @OUT@/c.fq --unclassified-out @OUT@/u.fq "$SE_FQ"
run_case se_fq_mpa            --report @OUT@/report --use-mpa-style "$SE_FQ"
run_case se_fq_mpa_zero       --report @OUT@/report --use-mpa-style --report-zero-counts "$SE_FQ"
run_case se_fq_zero           --report @OUT@/report --report-zero-counts "$SE_FQ"
run_case se_fq_outfile        --output @OUT@/kout --classified-out @OUT@/c.fq --unclassified-out @OUT@/u.fq "$SE_FQ"
run_case se_fq_silent         --output - --report @OUT@/report "$SE_FQ"
run_case se_fq_mmap           --memory-mapping --report @OUT@/report "$SE_FQ"
run_case se_fa_out            --classified-out @OUT@/c.fa --unclassified-out @OUT@/u.fa "$SE_FA"
run_case se_gz_auto           --report @OUT@/report "$GZ/se_edge.fq.gz"
run_case se_gz_flag           --gzip-compressed "$GZ/se_edge.fq.gz"
run_case se_bz2_auto          --report @OUT@/report "$GZ/se_edge.fa.bz2"
run_case se_multi_file        --report @OUT@/report "$SE_FQ" "$SE_FA" "$LONG"
run_case long_fa              --report @OUT@/report "$LONG"
run_case long_fa_conf         --confidence 0.2 --use-names "$LONG"
run_case pe_fq_default        --paired --report @OUT@/report "$P1" "$P2"
run_case pe_fq_out            --paired --classified-out @OUT@/c#.fq --unclassified-out @OUT@/u#.fq "$P1" "$P2"
run_case pe_fq_quick          --paired --quick "$P1" "$P2"
run_case pe_fq_quick_mhg1     --paired --quick --minimum-hit-groups 1 --confidence 0.2 "$P1" "$P2"
run_case pe_fq_conf_names     --paired --confidence 0.3 --use-names --report @OUT@/report "$P1" "$P2"
run_case pe_fq_minqual        --paired --minimum-base-quality 25 --classified-out @OUT@/c#.fq "$P1" "$P2"
run_case pe_fa_default        --paired --report @OUT@/report "$PA1" "$PA2"
run_case pe_fa_out            --paired --classified-out @OUT@/c#.fa --unclassified-out @OUT@/u#.fa "$PA1" "$PA2"
run_case pe_gz                --paired --report @OUT@/report "$GZ/pe_edge_1.fq.gz" "$GZ/pe_edge_2.fq.gz"
run_case pe_mismatched_files  --paired "$P1" "$SE_FQ"
run_case hibyte_minqual        --minimum-base-quality 5 "$GEN/hibyte.fq"
run_case bad_option_values    --confidence abc --minimum-hit-groups x --threads 2.5 "$SE_FA"
run_case contig_40mbp         --report @OUT@/report "$GEN/contig.fa"
run_case mixed_gz_plain       --report @OUT@/report "$GZ/se_edge.fq.gz" "$SE_FQ"
# the streamed reader (stdin, pipes, compressed input) on plain files and stdin
FAST_ENV=(KRAKEN2_FAST_NO_MMAP_INPUT=1)
run_case se_fq_streamed       --report @OUT@/report "$SE_FQ"
run_case se_fa_streamed       --report @OUT@/report "$SE_FA"
run_case pe_fq_streamed       --paired --report @OUT@/report "$P1" "$P2"
run_case pe_fa_streamed       --paired --report @OUT@/report "$PA1" "$PA2"
FAST_ENV=()
STDIN_FILE=$SE_FQ
run_case se_fq_stdin_pipe     --report @OUT@/report /dev/stdin
STDIN_FILE=$P1
run_case pe_fq_stdin_pipe     --paired /dev/stdin "$P2"
STDIN_FILE=/dev/null

echo "parity: $pass passed, $fail failed"
(( fail == 0 )) || { printf 'failed: %s\n' "${FAILED[@]}"; exit 1; }
