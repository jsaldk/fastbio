`pdb/` holds the first 12, 16 or 20 residues of the example domains d1asha_, d1q1fa_, d2gdma_ and
d1tu9a_ (Foldseek example set, GPL-3.0). `expected_upstream_md1.m8` and `expected_upstream_md0.m8` are
the reference outputs of
`foldseek easy-search pdb pdb out.m8 tmp --alignment-type 3 --exhaustive-search 1 -e inf --lolalign-multidomain 1|0`.
Their self hits are not perfect: probability below 1, and with `--lolalign-multidomain 0` some self
alignments cover only 1-3 residues.
