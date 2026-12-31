"""Shared local I/O for FastBio and standalone clients."""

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
    "DecompressionBudget",
    "FastChain",
    "FastPdbFallbackRequired",
    "StructureSpec",
    "discover_family_pdbs",
    "iter_pdb_batch_bytes",
    "load_family_chains",
    "load_fastgz_handle",
    "load_pdb_batch_bytes",
    "parse_fast_single_chain_ca",
    "read_pdb_bytes_bounded",
    "read_pdb_bytes_leased",
]
