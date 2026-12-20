Test structures are AlphaFold DB models (https://alphafold.ebi.ac.uk, CC-BY 4.0):
AF-A1W893, AF-A1WVA4, AF-A1WXD7, AF-A1WVS9 (CA traces of the deposited PDB files).

`expected_*.txt` were produced by the upstream TM-align executable (Fortran,
version 20190822) run in this directory:

    TMalign AF-A1W893.pdb AF-A1WXD7.pdb                                   > expected_pair.txt
    TMalign AF-A1WVA4.pdb AF-A1WVS9.pdb -a T -L 100 -d 3.5 -m expected_matrix.txt > expected_options.txt
    for each pair i<j of list.txt: TMalign i j                            >> expected_dir.txt
