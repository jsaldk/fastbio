# `orthofinder-fast`

Pure-Rust, zero-dependency (MIT-licensed) OrthoFinder pipeline orchestrator, FastBio backend qualification adapter, and parallel length-normalized RBH/orthogroup graph engine.

> **Upstream credits:** OrthoFinder by David M. Emms and Steven Kelly ([github.com/davidemms/OrthoFinder](https://github.com/davidemms/OrthoFinder), *Genome Biology* 16:157, 2015; *Genome Biology* 20:238, 2019). This clean-room tool accelerates the normalization, graph-building, and orchestration layers and delegates heavy stages to qualified FastBio or stock binaries.

## Status

- Pure-Rust std-only crate (`edition = "2021"`, MIT license, zero third-party crates).
- Implements deterministic proteome ingestion (`SpeciesIDs.txt`, `SequenceIDs.txt`), parallel species-pair gene-length bitscore normalization (Emms & Kelly 2015 top-5% binned `log10(L_q * L_t)` linear regression with safe fallback), Reciprocal Best Hit (RBH) cutoff filtering, self-hit paralog filtering, deterministic symmetric graph construction (`OrthoFinderGraph.abc`), pure-Rust sparse MCL fallback (`--builtin-mcl`), content-addressed SHA-256 stage checkpoint/resume, OrthoFinder-compatible outputs (`Orthogroups.tsv`, `Orthogroups.txt`, `Orthogroups_SingleCopyOrthologues.txt`, `Orthogroups_UnassignedGenes.tsv`, `Statistics_Overall.tsv`), and provenance manifest (`Comparative_Genomics_Statistics/orthofinder_fast_manifest.json`).
- Honest `--device cpu|gpu|auto` reporting: native stages are CPU-only; requesting `gpu` or `auto` logs and records an explicit CPU fallback.
- Encodes the `mcl-fast` large-graph guard (`DEFAULT_MCL_FAST_SAFE_EDGES = 500_000`, issue `#20`) requiring `--allow-unqualified-backends` or `--builtin-mcl` / `--mcl-bin` above that threshold.
- Upstream stock `orthofinder` was **not** installed locally on the build/benchmark hosts (`sej` / `puma`); parity was verified on planted synthetic multi-species proteomes and thread-determinism checks (`-t 1` == `-t 4` == `-t 8` == `-t 16` byte-identical).

## Usage

```bash
# Inspect detected FastBio / stock backends and device status
orthofinder-fast --info

# Run end-to-end using precomputed BLAST/DIAMOND outfmt-6 hits
orthofinder-fast -f proteomes/ --blast-hits all_vs_all.outfmt6 -o results/ -t 8

# Run using built-in k-mer search and built-in sparse MCL (zero external binaries)
orthofinder-fast -f proteomes/ -S builtin --builtin-mcl -o results/ -t 8

# Generate a deterministic synthetic multi-species benchmark dataset
orthofinder-fast --synthetic-gen /var/tmp/of_bench --species 16 --families 250 --seed 42
```

## Build

```bash
RUSTFLAGS="--remap-path-prefix=$HOME=/home/user --remap-path-prefix=$(pwd)=/src" \
  cargo build --release --offline
```
