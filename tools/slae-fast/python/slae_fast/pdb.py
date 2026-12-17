from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


FILL = np.float32(1e-5)
PROTEIN_ATOMS = (
    "N", "CA", "C", "O", "CB", "OG", "CG", "CD1", "CD2", "CE1", "CE2",
    "CZ", "OD1", "ND2", "CG1", "CG2", "CD", "CE", "NZ", "OD2", "OE1",
    "NE2", "OE2", "OH", "NE", "NH1", "NH2", "OG1", "SD", "ND1", "SG",
    "NE1", "CE3", "CZ2", "CZ3", "CH2", "OXT",
)
PROTEIN_ATOM_INDEX = {name.encode("ascii"): index for index, name in enumerate(PROTEIN_ATOMS)}
RESIDUE_TYPE = {
    b"ALA": 0,
    b"CYS": 2,
    b"ASP": 3,
    b"GLU": 4,
    b"PHE": 5,
    b"GLY": 6,
    b"HIS": 7,
    b"ILE": 8,
    b"LYS": 10,
    b"LEU": 11,
    b"MET": 12,
    b"ASN": 13,
    b"PRO": 14,
    b"GLN": 15,
    b"ARG": 16,
    b"SER": 17,
    b"THR": 18,
    b"VAL": 19,
    b"TRP": 20,
    b"TYR": 22,
}


Atom37Arrays = tuple[np.ndarray, np.ndarray, list[str], np.ndarray]
FallbackLoader = Callable[[Path], Atom37Arrays]


@dataclass(frozen=True)
class PDBCompatibility:
    compatible: bool
    reasons: tuple[str, ...]
    atom_records: int
    residue_records: int


@dataclass(frozen=True)
class Atom37LoadResult:
    arrays: Atom37Arrays
    backend: str
    compatibility: PDBCompatibility


class UnsupportedPDBError(ValueError):
    def __init__(self, path: Path, compatibility: PDBCompatibility) -> None:
        self.path = path
        self.compatibility = compatibility
        reasons = ", ".join(compatibility.reasons) or "unknown incompatibility"
        super().__init__(f"PDB is outside the slae-fast compatibility subset: {path}: {reasons}")


def _is_hydrogen(line: bytes, atom_name: bytes) -> bool:
    element = line[76:78].strip().upper() if len(line) >= 78 else b""
    if element:
        return element in {b"H", b"D"}
    return atom_name.lstrip(b"123456789").startswith((b"H", b"D"))


def _inspect_lines(lines: list[bytes]) -> PDBCompatibility:
    reasons: set[str] = set()
    atom_records = 0
    residues: set[tuple[bytes, int]] = set()
    occupied_slots: set[tuple[bytes, int, bytes]] = set()
    for line in lines:
        if line.startswith((b"MODEL ", b"ENDMDL")):
            reasons.add("explicit_model_records")
            continue
        if line.startswith(b"HETATM"):
            reasons.add("hetero_atom_records")
            continue
        if not line.startswith(b"ATOM  "):
            continue
        atom_records += 1
        if len(line) < 54:
            reasons.add("short_atom_record")
            continue
        if line[16:17] not in {b"", b" "}:
            reasons.add("alternate_locations")
        if line[26:27] not in {b"", b" "}:
            reasons.add("insertion_codes")
        residue_name = line[17:20].strip().upper()
        if residue_name not in RESIDUE_TYPE:
            reasons.add("noncanonical_residues")
        try:
            residue_id = int(line[22:26])
            float(line[30:38])
            float(line[38:46])
            float(line[46:54])
        except ValueError:
            reasons.add("malformed_numeric_fields")
            continue
        chain = line[21:22].strip()
        residues.add((chain, residue_id))
        atom_name = line[12:16].strip().upper()
        if atom_name in PROTEIN_ATOM_INDEX and not _is_hydrogen(line, atom_name):
            slot = (chain, residue_id, atom_name)
            if slot in occupied_slots:
                reasons.add("duplicate_atom_slots")
            occupied_slots.add(slot)
    if atom_records == 0:
        reasons.add("no_atom_records")
    return PDBCompatibility(
        compatible=not reasons,
        reasons=tuple(sorted(reasons)),
        atom_records=atom_records,
        residue_records=len(residues),
    )


def inspect_pdb_compatibility(path: Path) -> PDBCompatibility:
    return _inspect_lines(Path(path).read_bytes().splitlines())


def _parse_fixed_lines(lines: list[bytes], path: Path) -> Atom37Arrays:
    residues: dict[tuple[bytes, int], tuple[bytes, np.ndarray]] = {}
    for line in lines:
        if not line.startswith(b"ATOM  ") or len(line) < 54:
            continue
        atom_name = line[12:16].strip().upper()
        atom_index = PROTEIN_ATOM_INDEX.get(atom_name)
        if atom_index is None or _is_hydrogen(line, atom_name):
            continue
        try:
            residue_id = int(line[22:26])
            coordinates = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        key = (line[21:22].strip(), residue_id)
        row = residues.get(key)
        if row is None:
            row = (
                line[17:20].strip().upper(),
                np.full((len(PROTEIN_ATOMS), 3), FILL, dtype=np.float32),
            )
            residues[key] = row
        row[1][atom_index] = coordinates
    if not residues:
        raise ValueError(f"no supported protein atoms found in {path}")
    keys = sorted(residues)
    coords = np.stack([residues[key][1] for key in keys])
    residue_type = np.fromiter(
        (RESIDUE_TYPE.get(residues[key][0], -1) for key in keys),
        dtype=np.int64,
        count=len(keys),
    )
    chains = [key[0].decode("ascii", errors="replace") for key in keys]
    residue_id = np.fromiter((key[1] for key in keys), dtype=np.int64, count=len(keys))
    return coords, residue_type, chains, residue_id


def parse_pdb_atom37_fixed(path: Path, *, strict: bool = True) -> Atom37Arrays:
    """Parse a compatibility-gated standard PDB directly into SLAE atom37 arrays."""
    path = Path(path)
    lines = path.read_bytes().splitlines()
    compatibility = _inspect_lines(lines)
    if strict and not compatibility.compatible:
        raise UnsupportedPDBError(path, compatibility)
    return _parse_fixed_lines(lines, path)


def load_pdb_atom37(
    path: Path,
    *,
    fallback: FallbackLoader | None = None,
    fallback_name: str = "fallback",
) -> Atom37LoadResult:
    """Use the fast parser for safe files and an explicit fallback otherwise."""
    path = Path(path)
    lines = path.read_bytes().splitlines()
    compatibility = _inspect_lines(lines)
    if compatibility.compatible:
        return Atom37LoadResult(
            arrays=_parse_fixed_lines(lines, path),
            backend="fixed",
            compatibility=compatibility,
        )
    if fallback is None:
        raise UnsupportedPDBError(path, compatibility)
    return Atom37LoadResult(
        arrays=fallback(path),
        backend=fallback_name,
        compatibility=compatibility,
    )


def parse_pdb_atom37_gemmi(path: Path) -> Atom37Arrays:
    """Parse PDB through Gemmi's C++ reader, then materialize SLAE atom37 arrays."""
    import gemmi

    structure = gemmi.read_structure(str(path), merge_chain_parts=False)
    if len(structure) == 0:
        raise ValueError(f"PDB contains no models: {path}")
    residues: dict[tuple[str, int], tuple[str, np.ndarray]] = {}
    for chain in structure[0]:
        chain_id = str(chain.name).strip()
        for residue in chain:
            key = (chain_id, int(residue.seqid.num))
            row = residues.get(key)
            if row is None:
                row = (
                    str(residue.name).strip().upper(),
                    np.full((len(PROTEIN_ATOMS), 3), FILL, dtype=np.float32),
                )
                residues[key] = row
            for atom in residue:
                atom_name = str(atom.name).strip().upper().encode("ascii", errors="ignore")
                atom_index = PROTEIN_ATOM_INDEX.get(atom_name)
                is_hydrogen = atom.element.is_hydrogen
                if callable(is_hydrogen):
                    is_hydrogen = is_hydrogen()
                if atom_index is None or bool(is_hydrogen):
                    continue
                row[1][atom_index] = (atom.pos.x, atom.pos.y, atom.pos.z)
    if not residues:
        raise ValueError(f"no supported protein atoms found in {path}")
    keys = sorted(residues)
    coords = np.stack([residues[key][1] for key in keys])
    residue_type = np.fromiter(
        (RESIDUE_TYPE.get(residues[key][0].encode("ascii"), -1) for key in keys),
        dtype=np.int64,
        count=len(keys),
    )
    chains = [key[0] for key in keys]
    residue_id = np.fromiter((key[1] for key in keys), dtype=np.int64, count=len(keys))
    return coords, residue_type, chains, residue_id


def atom37_arrays_to_graph(arrays: Atom37Arrays, record_id: str):
    import torch
    from torch_geometric.data import Data

    coords, residue_type, chains, residue_id = arrays
    return Data(
        coords=torch.from_numpy(coords),
        residue_type=torch.from_numpy(residue_type),
        chains=np.asarray(chains, dtype=object),
        residue_id=torch.from_numpy(residue_id),
        id=str(record_id),
        num_nodes=int(coords.shape[0]),
    )
