#!/usr/bin/env bash
# End-to-end Gate 3 & 4 verification: ldd, fail-closed CLI, direct FASTA, gzip, custom outfmt 6,
# oversubscription stress (taskset -c 0 --threads 8), and AVX2 == scalar bit-exactness.
set -euo pipefail

BIN="${1:?usage: verify_gates.sh <diamond-fast-bin> <sprot_q500.faa> <df_sprot.dmnd>}"
QFA="${2:?}"
DB="${3:?}"

WORK="$(mktemp -d "${TMPDIR:-/var/tmp}/diamond_gates.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

echo "=== 1. ldd check ==="
ldd "$BIN"
if ldd "$BIN" | grep -vE '(linux-vdso|libc\.so|libm\.so|libgcc_s\.so|ld-linux)'; then
  echo "FAIL: unexpected dynamic library dependency" >&2
  exit 1
fi
echo "LDD_CLEAN=OK"

echo "=== 2. Fail-closed unsupported subcommands & malformed inputs ==="
for sub in blastx cluster deepclust getseq view linclust; do
  if "$BIN" "$sub" >/dev/null 2>&1; then
    echo "FAIL: subcommand '$sub' should have failed closed" >&2
    exit 1
  fi
done
if "$BIN" blastp -q "$WORK/nonexistent.fa" -d "$DB" -o "$WORK/x.tsv" >/dev/null 2>&1; then
  echo "FAIL: missing query should fail closed" >&2
  exit 1
fi
printf "NOT_A_FASTA\nAAAA\n" > "$WORK/bad.fa"
if "$BIN" makedb --in "$WORK/bad.fa" -d "$WORK/bad_db" >/dev/null 2>&1; then
  echo "FAIL: malformed FASTA should fail closed" >&2
  exit 1
fi
printf "NOT_DMDF_MAGIC_123456" > "$WORK/bad.dmnd"
if "$BIN" blastp -q "$QFA" -d "$WORK/bad.dmnd" -o "$WORK/x.tsv" >/dev/null 2>&1; then
  echo "FAIL: bad .dmnd magic should fail closed" >&2
  exit 1
fi
echo "FAIL_CLOSED=OK"

echo "=== 3. Direct FASTA & .gz support + custom outfmt 6 columns ==="
head -n 40 "$QFA" > "$WORK/q20.faa"
head -n 100 "$QFA" > "$WORK/t50.faa"
gzip -c "$WORK/q20.faa" > "$WORK/q20.faa.gz"
gzip -c "$WORK/t50.faa" > "$WORK/t50.faa.gz"

"$BIN" makedb --in "$WORK/t50.faa.gz" -d "$WORK/t50_db" --quiet
"$BIN" blastp -q "$WORK/q20.faa" -d "$WORK/t50_db.dmnd" -o "$WORK/out_dmnd.tsv" --device cpu --threads 4 --quiet
"$BIN" blastp -q "$WORK/q20.faa.gz" -d "$WORK/t50.faa.gz" -o "$WORK/out_gz.tsv" --device cpu --threads 4 --quiet
cmp "$WORK/out_dmnd.tsv" "$WORK/out_gz.tsv"
echo "DIRECT_FASTA_AND_GZ_EXACT=OK"

"$BIN" blastp -q "$WORK/q20.faa" -d "$WORK/t50_db.dmnd" -o "$WORK/out_cols.tsv" \
  --outfmt 6 qseqid sseqid pident length qlen slen qcovhsp scovhsp cigar qtitle stitle evalue bitscore \
  --id 30 --query-cover 50 --subject-cover 50 --evalue 1e-5 --max-target-seqs 5 --device cpu --threads 4 --quiet
cols=$(head -n 1 "$WORK/out_cols.tsv" | awk -F'\t' '{print NF}')
if [ "$cols" -ne 13 ]; then
  echo "FAIL: expected 13 custom columns, got $cols" >&2
  exit 1
fi
echo "CUSTOM_OUTFMT6_AND_FILTERS=OK ($(wc -l < "$WORK/out_cols.tsv") rows, $cols cols)"

echo "=== 4. SIMD ISA parity (scalar == avx2) ==="
DIAMOND_FAST_SIMD=scalar "$BIN" blastp -q "$WORK/q20.faa" -d "$WORK/t50_db.dmnd" -o "$WORK/out_scalar.tsv" --device cpu --threads 4 --quiet
DIAMOND_FAST_SIMD=avx2   "$BIN" blastp -q "$WORK/q20.faa" -d "$WORK/t50_db.dmnd" -o "$WORK/out_avx2.tsv"   --device cpu --threads 4 --quiet
cmp "$WORK/out_scalar.tsv" "$WORK/out_avx2.tsv"
echo "SCALAR_EQ_AVX2=OK"

echo "=== 5. Cgroup oversubscription stress (taskset -c 0 --threads 8) ==="
CUDA_VISIBLE_DEVICES="" timeout 30s taskset -c 0 "$BIN" blastp -q "$WORK/q20.faa" -d "$WORK/t50_db.dmnd" -o "$WORK/out_oversub.tsv" --device auto --threads 8 --quiet
cmp "$WORK/out_dmnd.tsv" "$WORK/out_oversub.tsv"
echo "OVERSUBSCRIPTION_STRESS=OK"
