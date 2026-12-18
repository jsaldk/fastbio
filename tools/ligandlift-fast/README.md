# ligandlift-fast

Pure Rust, zero-dependency `mmap` rewrite of the LigandLift database query engine plus native 3D Kabsch superposition (Horn's quaternion method) and spatial-hash grid clash detection for holo-template ligand transfer.

## Features

- **Zero external runtime dependencies:** `ldd` shows only `linux-vdso`, `libgcc_s`, `libc`, and `ld-linux` (no DuckDB, Python, BLAS, or libtorch).
- **64-byte-aligned `mmap` binary pack (`ligandlift.llpack`):** Compiled offline from `biolip.duckdb` via `tools/export_pack.py` with sorted binary-search inverted indexes for `pdb`, `chain`, `ccd`, `uniprot`, `ec`, `pubmed`, `taxid`, and `go`, plus deduplicated receptor sequences, ligand/SMILES metadata, per-PDB zlib-compressed assembly sites, and structure blob offsets.
- **100% query parity with upstream LigandLift:** Drop-in subcommands `pdb`, `uniprot`, `ligand`, `ec`, `go`, `taxon`, `pubmed`, `ligname`, `site`, `ligand-info`, `chem`, `assembly`, and `fetch`, supporting `--nr`, `--order`, `--limit`, and `--format tsv|json`.
- **Native 3D Kabsch + spatial-hash clash transfer (`transfer`):** Supports PDB and mmCIF inputs, BioLiP `--donor-site` blob lookup or standalone `--donor-rec`/`--donor-lig` files, site+shell C-alpha fitting, transformed ligand PDB export, and multi-threaded `--batch` execution via Rayon.

## Usage

```bash
L=ligandlift-fast

$L info
$L uniprot P00533
$L pdb 101m --chain A
$L ligand ATP --nr --limit 50
$L ec 2.7.11.1 --limit 20
$L go GO:0005524 --limit 20
$L site 101m:A:BS01
$L ligand-info ATP
$L --format json assembly 101m
$L fetch receptor 101m:A --renumber -o 101mA.pdb

# 3D Kabsch + clash ligand transfer
$L transfer --query query.pdb --donor-site 101m:A:BS01 -o transferred.pdb
$L transfer --batch tasks.tsv --threads 8
```

## Building the Pack

```bash
python3 tools/export_pack.py \
    --db /path/to/ligandlift_db \
    --out ~/.cache/fastbio/ligandlift-fast/ligandlift.llpack
```

## Building from Source

```bash
CARGO_TARGET_DIR=/var/tmp/ligandlift-fast/target cargo build --release --offline
```
