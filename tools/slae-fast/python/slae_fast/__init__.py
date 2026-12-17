"""Fast, compatibility-gated structure loading and native Rust/C/CUDA SLAE encoding.

Drop-in Python package for ``slae-fast``,
extended with native ``NativeSLAEEncoder`` and ``FastSLAEEncoder`` bindings
supporting BF16 continuous outputs and discrete-only token outputs.
"""

from slae_fast.encoder import FastSLAEEncoder
from slae_fast.native import (
    DEFAULT_CODEBOOK_64,
    DEFAULT_CODEBOOK_512,
    DEFAULT_WEIGHTS,
    NativeSLAEEncoder,
    load_bf16_npy,
)
from slae_fast.pdb import (
    FILL,
    PROTEIN_ATOM_INDEX,
    PROTEIN_ATOMS,
    RESIDUE_TYPE,
    Atom37Arrays,
    Atom37LoadResult,
    PDBCompatibility,
    UnsupportedPDBError,
    atom37_arrays_to_graph,
    inspect_pdb_compatibility,
    load_pdb_atom37,
    parse_pdb_atom37_fixed,
    parse_pdb_atom37_gemmi,
)

__version__ = "0.2.0"

__all__ = [
    "FILL",
    "PROTEIN_ATOMS",
    "PROTEIN_ATOM_INDEX",
    "RESIDUE_TYPE",
    "Atom37Arrays",
    "Atom37LoadResult",
    "PDBCompatibility",
    "UnsupportedPDBError",
    "atom37_arrays_to_graph",
    "inspect_pdb_compatibility",
    "load_pdb_atom37",
    "parse_pdb_atom37_fixed",
    "parse_pdb_atom37_gemmi",
    "NativeSLAEEncoder",
    "FastSLAEEncoder",
    "load_bf16_npy",
    "DEFAULT_WEIGHTS",
    "DEFAULT_CODEBOOK_64",
    "DEFAULT_CODEBOOK_512",
]
