# Assembly PDB to AA and 3Di

The x86-64 executable reads coordinate records directly and writes two FASTA files with matching names and record order. It uses Linux syscalls, GNU as and ld, AVX2, FMA and x87. It has no dynamic loader or external conversion stage.

```bash
cd experiments/asm-search/structure
make audit
build/pdb3di query.aa.fa query.3di.fa query.pdb
build/pdb3di targets.aa.fa targets.3di.fa target1.pdb target2.pdb
```

All input paths are positional and are processed in the given order. Choose unique stems. Both output paths must be new. A nonzero exit means discard both outputs, which may be incomplete. Never consume a partial pair. The program performs a bounded naming pass, rewinds, then consumes 64 KiB windows and buffers one chain's atoms and features. Chain encoding is single-threaded. Independent input shards can run on separate cores with distinct output paths. The downstream search has its own threading.

## Supported inputs

Use uncompressed, seekable, single-model fixed-column protein PDB or ENT files. Use ordinary path components without whitespace, printable chain IDs and numeric residue IDs from −999 through 9999. Atom records must be grouped by chain and residue, with each residue key contiguous. Atom coordinates use fixed-width decimal fields. The parser accepts ATOM and HETATM, insertion codes and the default alternate-coordinate overwrite order. A TER closes its chain to subsequent non-polymer records. The residue limit per chain is 65,536. Residues without a CA are skipped. The program skips chains shorter than four residues or entirely unknown and rejects files with no usable chains. It emits the default FastBio chain names, excluding TITLE descriptions. The default B-factor mask is off. Multiple models, compressed archives, mmCIF, alternate naming modes and structure-coordinate alignment are outside this command's scope.

## Calculation

The in-tree `tools/foldseek-fast/csrc/fs_3di.c`, `fs_weights.h` and `src/structure.rs` define the reference. The committed data in weights.inc contains their residue mapping, learned coefficients and centroids (van Kempen et al., Nature Biotechnology 2023, GPL-3.0). Encoding reconstructs absent CB coordinates, rotates the virtual center by 270 degrees, scans squared distances four candidates at a time with a strict first-minimum tie rule, and computes ten geometric descriptors. The hidden layers apply the 10×10 weights in input order with fused multiply-add, then add biases and apply ReLU. The final two-dimensional embedding selects the nearest of 20 centroids. Missing neighborhoods and terminal positions use D. Work is quadratic in chain length and workspace is linear up to the fixed limit.

## Exact comparison

```bash
make check
python3 -B check.py build query.pdb target1.pdb target2.pdb
```

The check target builds a separate reference executable against the repository's existing Foldseek library using Cargo in offline mode. It never links the reference into pdb3di. The generated inputs exercise residue numbers, insertion codes, missing atoms, glycine, odd tails, multiple chains, CRLF, a window split inside a record and unsupported records. The optional second command compares real user-selected structures. Both compare complete names and residue bytes in both files and fail on any discrepancy. Numerical differences around nearest-neighbor and centroid ties remain possible until checked against the selected native reference. A successful encoder comparison alone does not establish full search equivalence.
