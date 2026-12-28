import io
import tempfile
import unittest
from pathlib import Path

from nextlib import PDBAtom, iter_pdb_atoms, iter_pdb_records, read_pdb, write_pdb


ATOM = b"ATOM  A0001  CA BALA C  -2A      0.000  -2.250   3.125  1.00 90.00           C  \n"
ION = b"HETATM    2 ZN    ZN A  20       1.000   2.000   3.000  0.75 80.00          ZN  \r\n"
PDB = (b"REMARK    raw\xff\nMODEL        1\r\n" + ATOM + ION + b"ENDMDL\nMODEL        2\n" +
       ION + b"CONECT    1    2\nENDMDL\nEND")


class PDBRecords(unittest.TestCase):
    def test_atom_view(self):
        source = io.BytesIO(PDB)
        a, b, c = iter_pdb_atoms(source)
        self.assertFalse(source.closed)
        self.assertEqual((a.kind, a.name, a.serial, a.resname, a.chain, a.resseq, a.altloc, a.icode),
                         ("ATOM", "CA", "A0001", "ALA", "C", "-2", "B", "A"))
        self.assertEqual(a.xyz, (0., -2.25, 3.125))
        self.assertEqual((a.model, b.model, c.model), ("1", "1", "2"))
        self.assertEqual((b.kind, b.element, b.occupancy, b.bfactor), ("HETATM", "ZN", .75, 80.))
        last = list(iter_pdb_atoms(io.BytesIO(PDB[:-3] + ATOM[:54])))[-1]
        self.assertEqual((last.model, last.element, last.occupancy, last.bfactor), (None, "", None, None))

    def test_stream_roundtrip_and_edit(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "copy.pdb.gz"
            self.assertEqual(write_pdb(path, iter_pdb_records(io.BytesIO(PDB))), len(PDB))
            self.assertEqual(read_pdb(path), PDB)
            def edit():
                for row in iter_pdb_records(path):
                    if isinstance(row, PDBAtom) and row.model == "2":
                        row = row.with_xyz(-1, 0.125, 10.501)
                    yield row
            result = io.BytesIO()
            write_pdb(result, edit())
            pos = PDB.rindex(ION) + 30
            self.assertEqual(result.getvalue(), PDB[:pos] + b"  -1.000   0.125  10.501" + PDB[pos+24:])

    def test_reject_invalid_fields_and_overflow(self):
        a = PDBAtom(ATOM)
        for value in (1e4, -1e3, 9999.9999, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                a.with_xyz(value, 0, 0)
        with self.assertRaisesRegex(ValueError, "line 2"):
            list(iter_pdb_records(io.BytesIO(b"HEADER\nHETATM 1\n")))
        with self.assertRaises(ValueError):
            _ = PDBAtom(ATOM[:30] + b"     nan" + ATOM[38:]).xyz
        with self.assertRaises(TypeError):
            list(iter_pdb_records(io.StringIO("invalid")))
