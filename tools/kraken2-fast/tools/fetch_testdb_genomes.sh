#!/usr/bin/env bash
# Fetch the public NCBI RefSeq genomes listed in testdb_genomes.tsv, tagging each
# FASTA header with "kraken:taxid|<taxid>" so kraken2-build needs no accession map.
# Usage: fetch_testdb_genomes.sh <genome_list.tsv> <out_dir>
set -euo pipefail
list=$1; out=$2
mkdir -p "$out/db" "$out/heldout"
eutils=https://eutils.ncbi.nlm.nih.gov/entrez/eutils
grep -v '^#' "$list" | while IFS=$'\t' read -r acc role label; do
  dest="$out/$role/$acc.fna"
  [[ -s $dest ]] && continue
  taxid=$(curl -sS "$eutils/esummary.fcgi?db=nuccore&id=$acc&retmode=json" \
    | grep -o '"taxid": *[0-9]*' | head -1 | grep -o '[0-9]*$')
  [[ -n $taxid ]] || { echo "no taxid for $acc" >&2; exit 1; }
  sleep 0.4
  curl -sS "$eutils/efetch.fcgi?db=nuccore&id=$acc&rettype=fasta&retmode=text" \
    | sed "1s/^>\([^ ]*\)/>\1|kraken:taxid|$taxid/" > "$dest.tmp"
  head -c1 "$dest.tmp" | grep -q '>' || { echo "bad fasta for $acc" >&2; exit 1; }
  mv "$dest.tmp" "$dest"
  printf '%s\t%s\t%s\t%s\n' "$acc" "$role" "$taxid" "$label"
  sleep 0.4
done
