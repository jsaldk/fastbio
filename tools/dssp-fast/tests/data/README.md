# Test data

* `*.pdb` — PDB entries 1FKJ, 2INS, 1M20 and 1AGL (wwPDB, CC0), converted
  from the PDBx/mmCIF archive with gemmi 0.6.4 (`gemmi convert --to=pdb`).
* `1fkj.cif` — the original PDBx/mmCIF file of 1FKJ.
* `*.ref.dssp` — output of the unmodified reference DSSP 2.0.4 (`mkdssp -i X.pdb -o X.ref.dssp`).
  The `DATE=` field in line 1 is the day the reference was run; tests ignore it.
* 1AGL has no complete residue; DSSP 2.0.4 fails with
  "empty protein, or no valid complete residues".
