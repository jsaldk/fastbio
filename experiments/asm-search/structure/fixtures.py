"""Shared synthetic PDB inputs for native executable tests."""
import math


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
