"""Compare both emitted files to the in-tree FMA pipeline including names."""
import hashlib
import math
from pathlib import Path
import subprocess as sp
import sys
import tempfile

base = Path(sys.argv[1]).resolve()
binary = base / "pdb3di"
ref = base / "ref-pdb3di"


def chain(count, name, missing=False):
    """Fixed-column test records with positive, zero and negative residue numbers."""
    rows = []
    for i in range(count):
        theta = 1.722 * i
        x = 2.45 * math.cos(theta)
        y = 2.45 * math.sin(theta)
        z = 1.47 * i - 68
        seq = ("ALA", "LEU", "TRP", "GLY", "SER", "MSE")[i % 6]
        num = i - 10
        code = chr(65 + i % 10) if i % 15 == 3 else " "
        atoms = [("N", -1.32, 0.18, 0.05), ("CA", 0, 0, 0),
                 ("C", 0.59, 1.22, -0.51), ("CB", 0.04, -0.82, 1.28)]
        for atom, dx, dy, dz in atoms:
            if atom == "CB" and (seq == "GLY" or i % 7 == 0):
                continue
            if missing and ((atom == "N" and i == 6) or
                            (atom == "C" and i == 13) or (atom == "CA" and i == 21)):
                continue
            kind = "HETATM" if seq == "MSE" else "ATOM  "
            rows.append(f"{kind}{len(rows)+1:5d}  {atom:<3} {seq:3} {name}{num:4d}{code}   "
                        f"{x+dx:8.3f}{y+dy:8.3f}{z+dz:8.3f}  1.00 80.00")
    return "\n".join(rows) + "\nTER\n"


def compare(paths, root):
    root.mkdir()
    aa, ss = root/"aa.fa", root/"ss.fa"
    ra, rs = root/"ref.aa", root/"ref.ss"
    sp.run([ref, ra, rs, *paths], check=True)
    sp.run([binary, aa, ss, *paths], check=True)
    for actual, expected in ((aa, ra), (ss, rs)):
        a, b = actual.read_bytes(), expected.read_bytes()
        if a != b:
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise ValueError(f"{actual.name}: byte {i}, assembly={a[i:i+32]!r}, expected={b[i:i+32]!r}")
        if not a:
            raise ValueError("empty positive control")
        print(actual.name, "records", a.count(b">"), "bytes", len(a),
              "sha256", hashlib.sha256(a).hexdigest())
    # Existing paths may never be clobbered.
    if sp.run([binary, aa, ss, *paths], capture_output=True).returncode != 2:
        raise ValueError("failed exclusive-create check")
    if aa.read_bytes() != ra.read_bytes() or ss.read_bytes() != rs.read_bytes():
        raise ValueError("existing file changed")


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    if len(sys.argv) > 2:
        compare([Path(p) for p in sys.argv[2:]], root/"real")
    else:
        fixtures = []
        for n in (4, 5, 6, 7, 8, 11, 33, 65, 92, 250):
            p = root/f"case{n}.pdb"
            p.write_text("TITLE     Example\n" + chain(n, "A") + "END")
            fixtures.append(p)
        p = root/"many.ent"
        p.write_bytes(("MODEL        1\n" + chain(43, "A", True) +
                       chain(77, "B") + "ENDMDL\nEND\n").replace("\n", "\r\n").encode())
        fixtures.append(p)
        p = root/"split.pdb"
        p.write_text("REMARK " + "x"*65512 + "\n" + chain(43, " ") + "END")
        fixtures.append(p)
        compare(fixtures, root/"test")
        for i, data in enumerate(("", "ATOM\n", "ATOM  " + " "*60, chain(3, "X"),
                                  "MODEL        1\n" + chain(4, "A") + "ENDMDL\nMODEL        2\n")):
            p = root/f"bad{i}.pdb"
            p.write_text(data)
            rc = sp.run([binary, root/f"a{i}", root/f"s{i}", p], capture_output=True).returncode
            if rc != 2:
                raise ValueError(f"unexpected status {rc} for {p.name}")
        print("PASS 13 encoded chains, paired AA/3Di, 5 rejected inputs, no clobber")
