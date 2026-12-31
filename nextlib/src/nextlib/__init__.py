"""Shared local I/O for FastBio and standalone clients."""

from .fasta import read_fasta, write_fasta
from .pdb import PDBAtom, iter_pdb, iter_pdb_atoms, iter_pdb_records, read_pdb, read_pdb_many, write_pdb
from .pdb_batch import (
    DecompressionBudget,
    FastChain,
    FastPdbFallbackRequired,
    StructureSpec,
    discover_family_pdbs,
    iter_pdb_batch_bytes,
    load_family_chains,
    load_fastgz_handle,
    load_pdb_batch_bytes,
    parse_fast_single_chain_ca,
    read_pdb_bytes_bounded,
    read_pdb_bytes_leased,
)

__all__ = [
    "read_fasta", "write_fasta", "iter_pdb", "read_pdb", "read_pdb_many", "write_pdb",
    "PDBAtom", "iter_pdb_records", "iter_pdb_atoms",
    "DecompressionBudget", "FastChain", "FastPdbFallbackRequired", "StructureSpec",
    "discover_family_pdbs", "iter_pdb_batch_bytes", "load_family_chains", "load_fastgz_handle",
    "load_pdb_batch_bytes", "parse_fast_single_chain_ca", "read_pdb_bytes_bounded",
    "read_pdb_bytes_leased",
]
