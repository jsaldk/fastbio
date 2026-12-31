"""Comprehensive tests for optional NextLib fast-PDB + verified in-process FastGZ batch API."""
from __future__ import annotations

import gzip
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from nextlib import (
    DecompressionBudget,
    FastChain,
    FastPdbFallbackRequired,
    discover_family_pdbs,
    iter_pdb_batch_bytes,
    load_family_chains,
    load_fastgz_handle,
    load_pdb_batch_bytes,
    parse_fast_single_chain_ca,
    read_pdb_bytes_bounded,
)


def _atom_line(serial: int, name: str, resname: str, chain: str, resseq: int, x: float, y: float, z: float, alt: str = " ") -> bytes:
    return (
        f"ATOM  {serial:5d} {name:4s}{alt:1s}{resname:3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C  \n"
    ).encode("ascii")


def _sample_pdb(n_res: int = 5, chain: str = "A") -> bytes:
    res = ["ALA", "GLY", "VAL", "LEU", "SER"]
    lines = [b"HEADER    TEST STRUCTURE\n", b"REMARK   1 SYNTHETIC\n"]
    for i in range(n_res):
        lines.append(_atom_line(i * 2 + 1, " N  ", res[i % 5], chain, i + 1, 1.0 + i, 2.0, 3.0))
        lines.append(_atom_line(i * 2 + 2, " CA ", res[i % 5], chain, i + 1, 1.5 + i, 2.5, 3.5))
    lines.append(b"TER\nEND\n")
    return b"".join(lines)


def _gz_with_fhcrc(payload: bytes, bad_fhcrc: bool = False) -> bytes:
    hdr = bytearray(b"\x1f\x8b\x08\x02\x00\x00\x00\x00\x00\xff")
    hcrc16 = zlib.crc32(hdr) & 0xFFFF
    if bad_fhcrc:
        hcrc16 ^= 0x0001
    hdr += struct.pack("<H", hcrc16)
    comp = zlib.compressobj(6, zlib.DEFLATED, -zlib.MAX_WBITS)
    body = comp.compress(payload) + comp.flush()
    trailer = struct.pack("<II", zlib.crc32(payload) & 0xFFFFFFFF, len(payload) & 0xFFFFFFFF)
    return bytes(hdr) + body + trailer


class PdbBatchTests(unittest.TestCase):
    def test_opt_in_gz_mixed_order_and_duplicate_stem_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_a = _sample_pdb(4)
            p_b = _sample_pdb(6)
            (d / "beta.pdb").write_bytes(p_b)
            (d / "alpha.pdb.gz").write_bytes(gzip.compress(p_a, mtime=0))

            # Plain default ignores .pdb.gz
            plain_only = discover_family_pdbs(d, allow_gz=False)
            self.assertEqual([s.stem for s in plain_only], ["beta"])

            # Opt-in mixed sorts deterministically by canonical stem
            mixed = discover_family_pdbs(d, allow_gz=True)
            self.assertEqual([(s.stem, s.is_gz) for s in mixed], [("alpha", True), ("beta", False)])

            # Duplicate canonical stem rejected
            (d / "alpha.pdb").write_bytes(p_a)
            with self.assertRaisesRegex(ValueError, "duplicate canonical stem"):
                discover_family_pdbs(d, allow_gz=True)

    def test_concatenated_multimember_fhcrc_and_corruption_fail_closed(self):
        p1 = _sample_pdb(3)
        p2 = _sample_pdb(4)
        p1_head = p1.split(b"END\n")[0]
        p2_tail = b"REMARK   2 PART 2\nEND\n"
        combined = p1_head + p2_tail
        concat_gz = gzip.compress(p1_head, mtime=0) + gzip.compress(p2_tail, mtime=0)

        for use_fastgz in (False, True):
            if use_fastgz and load_fastgz_handle() is None:
                continue
            with self.subTest(use_fastgz=use_fastgz):
                with tempfile.TemporaryDirectory() as td:
                    d = Path(td)
                    # Valid concatenated multi-member gzip -> exact byte match with stdlib gzip.decompress
                    f_cat = d / "cat.pdb.gz"
                    f_cat.write_bytes(concat_gz)
                    specs = discover_family_pdbs(d, allow_gz=True)
                    got = read_pdb_bytes_bounded(specs[0], use_fastgz=use_fastgz)
                    self.assertEqual(got, combined)
                    self.assertEqual(got, gzip.decompress(f_cat.read_bytes()))

                    # Valid FHCRC
                    f_hcrc = d / "hcrc.pdb.gz"
                    f_hcrc.write_bytes(_gz_with_fhcrc(p2, bad_fhcrc=False))
                    sp = discover_family_pdbs(d, allow_gz=True)[1]
                    self.assertEqual(read_pdb_bytes_bounded(sp, use_fastgz=use_fastgz), p2)

                    # Bad FHCRC (checked in FastGZ; stdlib gzip ignores FHCRC per CPython quirk)
                    if use_fastgz:
                        f_bad_hcrc = d / "bad_hcrc.pdb.gz"
                        f_bad_hcrc.write_bytes(_gz_with_fhcrc(p2, bad_fhcrc=True))
                        with self.assertRaises(ValueError):
                            read_pdb_bytes_bounded(
                                [s for s in discover_family_pdbs(d, allow_gz=True) if s.stem == "bad_hcrc"][0],
                                use_fastgz=True,
                            )

                # Bad CRC32, bad ISIZE, truncated tail, trailing garbage must fail closed on BOTH backends
                valid = bytearray(gzip.compress(p1, mtime=0))
                bad_crc = bytearray(valid)
                bad_crc[-8] ^= 0x01
                bad_isize = bytearray(valid)
                bad_isize[-1] ^= 0x01
                trunc = bytes(valid[:-5])
                trailing = bytes(valid) + b"GARBAGE_BYTES"
                bad_magic = b"NOT_A_GZIP_STREAM_AT_ALL"

                for label, payload in [
                    ("bad_crc", bytes(bad_crc)),
                    ("bad_isize", bytes(bad_isize)),
                    ("truncated", trunc),
                    ("trailing_garbage", trailing),
                    ("bad_magic", bad_magic),
                ]:
                    with tempfile.TemporaryDirectory() as td:
                        f = Path(td) / f"{label}.pdb.gz"
                        f.write_bytes(payload)
                        sp = discover_family_pdbs(Path(td), allow_gz=True)[0]
                        with self.assertRaises(ValueError, msg=f"{label} did not fail closed (fastgz={use_fastgz})"):
                            read_pdb_bytes_bounded(sp, use_fastgz=use_fastgz)

    def test_decompression_budget_bomb_cap_and_atomic_late_failure(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Highly compressible 128 KiB PDB exceeding max_file_bytes=32 KiB
            big_pdb = _sample_pdb(1500)
            self.assertGreater(len(big_pdb), 32768)
            (d / "bomb.pdb.gz").write_bytes(gzip.compress(big_pdb, mtime=0))
            sp = discover_family_pdbs(d, allow_gz=True)[0]
            for use_fastgz in (False, True):
                if use_fastgz and load_fastgz_handle() is None:
                    continue
                b = DecompressionBudget(max_file_bytes=32768, max_total_bytes=65536)
                with self.assertRaises(ValueError):
                    read_pdb_bytes_bounded(sp, budget=b, use_fastgz=use_fastgz)
                self.assertEqual(b.used, 0)

        # Late failure in multi-worker batch must raise atomically and release all budget
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for i in range(12):
                (d / f"p{i:02d}.pdb.gz").write_bytes(gzip.compress(_sample_pdb(6), mtime=0))
            # Corrupt last file in deterministic order
            (d / "z_corrupt.pdb.gz").write_bytes(gzip.compress(_sample_pdb(6), mtime=0) + b"TAIL")
            b = DecompressionBudget(max_file_bytes=65536, max_total_bytes=131072)
            with self.assertRaises(ValueError):
                load_family_chains(d, allow_gz=True, workers=4, budget=b)
            self.assertEqual(b.used, 0)

    def test_parser_strict_fallback_and_parallel_determinism(self):
        # Multi-model, multi-chain, altloc, noncanonical AA trigger FastPdbFallbackRequired
        base = _sample_pdb(4)
        multi_model = b"MODEL        1\n" + base + b"ENDMDL\nMODEL        2\n" + base + b"ENDMDL\n"
        multi_chain = _sample_pdb(2, chain="A").replace(b"END\n", b"") + _sample_pdb(2, chain="B")
        altloc = _atom_line(1, " CA ", "ALA", "A", 1, 1.0, 2.0, 3.0, alt="A")
        noncanon = _atom_line(1, " CA ", "MSE", "A", 1, 1.0, 2.0, 3.0)
        for case in (multi_model, multi_chain, altloc, noncanon):
            with self.assertRaises(FastPdbFallbackRequired):
                parse_fast_single_chain_ca("x", case)

        # Explicit fallback callback is invoked cleanly when provided
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a_plain.pdb").write_bytes(_sample_pdb(5))
            (d / "b_multi.pdb.gz").write_bytes(gzip.compress(multi_chain, mtime=0))
            fallback_called = []

            def fb(stem: str, raw: bytes) -> FastChain:
                fallback_called.append((stem, len(raw)))
                return FastChain(stem=stem, seq="FALLBACK", ca=[(0.0, 0.0, 0.0)])

            chains_1t = load_family_chains(d, allow_gz=True, workers=1, fallback_parser=fb)
            chains_4t = load_family_chains(d, allow_gz=True, workers=4, fallback_parser=fb)
            self.assertEqual(chains_1t, chains_4t)
            self.assertEqual([c.stem for c in chains_1t], ["a_plain", "b_multi"])
            self.assertEqual(chains_1t[0].seq, "AGVLS")
            self.assertEqual(chains_1t[1].seq, "FALLBACK")
            self.assertEqual(len(fallback_called), 2)

            # Byte-exact batch bytes match across 1t/4t, streaming iter, and stdlib vs fastgz
            b1 = load_pdb_batch_bytes(d, allow_gz=True, workers=1, use_fastgz=False)
            b4 = load_pdb_batch_bytes(d, allow_gz=True, workers=4, use_fastgz=True)
            b_iter = list(iter_pdb_batch_bytes(d, allow_gz=True, workers=4, use_fastgz=True))
            self.assertEqual(b1, b4)
            self.assertEqual(b1, b_iter)

            # Native Rust fused CA parser matches pure-Python parser identically (including fallback)
            c_py = load_family_chains(d, allow_gz=True, workers=2, use_fastgz=False, fallback_parser=fb)
            c_rs = load_family_chains(d, allow_gz=True, workers=2, use_fastgz=True, fallback_parser=fb)
            self.assertEqual(c_py, c_rs)


if __name__ == "__main__":
    unittest.main()
