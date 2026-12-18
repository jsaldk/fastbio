# Third-Party Notices

`ligandlift-fast` is a pure-Rust, zero-dependency `mmap` query engine and 3D Kabsch/clash ligand
transfer implementation compatible with the LigandLift database schema and CLI semantics.

## Upstream Credits & Citations

- **LigandLift**: Local offline ligand-binding-site database for the PDB
  (`github.com/jsaldk/ligandlift`, commit `8dc99c8`).
- **BioLiP2 / mmCIF2BioLiP** (BSD 2-Clause License, Zhang-Freddolino lab,
  `https://github.com/kad-ecoli/mmCIF2BioLiP`):
  > Zhang C, Zhang X, Freddolino PL, Zhang Y. BioLiP2: an updated structure database for
  > biologically relevant ligand-protein interactions. *Nucleic Acids Res.* 2024;52(D1):D404-D412.
- **Horn's Quaternion Method**:
  > Horn BKP. Closed-form solution of absolute orientation using unit quaternions.
  > *J. Opt. Soc. Am. A* 1987;4(4):629-642.

Data compiled into `.llpack` binary packs inherits the licenses of the upstream LigandLift / BioLiP2
snapshot (wwPDB/CCD CC0, SIFTS CC BY 4.0, GO CC BY 4.0, UniProtKB/Swiss-Prot CC BY 4.0, ENZYME
CC BY 4.0, M-CSA CC BY 4.0, Rhea CC BY 4.0, ChEBI CC BY 4.0, UniChem CC0, NCBI Taxonomy public
domain).
