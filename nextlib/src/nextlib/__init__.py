"""Shared local I/O for FastBio and standalone clients."""

from .fasta import read_fasta, write_fasta
from .pdb import iter_pdb, read_pdb, read_pdb_many, write_pdb

__all__ = ["read_fasta", "write_fasta", "iter_pdb", "read_pdb", "read_pdb_many", "write_pdb"]
