#!/usr/bin/env bash
set -euo pipefail

# Fetch upstream Barrnap 0.9 rRNA profile HMM databases (GPL-3.0 / Rfam / SILVA).
# Databases are intentionally not tracked in this repository.

DEST="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/db}"
BASE_URL="https://raw.githubusercontent.com/tseemann/barrnap/master/db"

mkdir -p "$DEST"
for k in bac arc euk mito; do
  echo "Downloading ${k}.hmm -> ${DEST}/${k}.hmm"
  curl -fsSL "${BASE_URL}/${k}.hmm" -o "${DEST}/${k}.hmm.tmp"
  mv "${DEST}/${k}.hmm.tmp" "${DEST}/${k}.hmm"
done

echo "Done. Set BARRNAP_DB=${DEST} or pass --db ${DEST}."
