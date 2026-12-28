"""Shared local I/O for FastBio and standalone clients."""

from .fasta import read_fasta, write_fasta
from .pdb import PDBAtom, iter_pdb, iter_pdb_atoms, iter_pdb_records, read_pdb, read_pdb_many, write_pdb

__all__ = ["read_fasta", "write_fasta", "iter_pdb", "read_pdb", "read_pdb_many", "write_pdb",
           "PDBAtom", "iter_pdb_records", "iter_pdb_atoms"]
