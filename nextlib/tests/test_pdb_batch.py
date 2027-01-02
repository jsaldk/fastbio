"""Comprehensive tests for optional NextLib fast-PDB + verified in-process FastGZ batch API."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import struct
import tempfile
from threading import Event, Lock
import tracemalloc
import unittest
from unittest.mock import patch
import weakref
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
from nextlib import pdb_batch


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

                    # Bad FHCRC must fail closed on BOTH pure-Python and FastGZ (single & 2nd member)
                    f_bad_hcrc = d / "bad_hcrc.pdb.gz"
                    f_bad_hcrc.write_bytes(_gz_with_fhcrc(p2, bad_fhcrc=True))
                    with self.assertRaises(ValueError, msg=f"single bad FHCRC accepted (fastgz={use_fastgz})"):
                        read_pdb_bytes_bounded(
                            [s for s in discover_family_pdbs(d, allow_gz=True) if s.stem == "bad_hcrc"][0],
                            use_fastgz=use_fastgz,
                        )
                    f_bad_hcrc2 = d / "bad_hcrc2.pdb.gz"
                    f_bad_hcrc2.write_bytes(
                        _gz_with_fhcrc(p1_head, bad_fhcrc=False) + _gz_with_fhcrc(p2_tail, bad_fhcrc=True)
                    )
                    with self.assertRaises(ValueError, msg=f"member-2 bad FHCRC accepted (fastgz={use_fastgz})"):
                        read_pdb_bytes_bounded(
                            [s for s in discover_family_pdbs(d, allow_gz=True) if s.stem == "bad_hcrc2"][0],
                            use_fastgz=use_fastgz,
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

    def test_hetatm_triggers_fallback_on_both_backends(self):
        het_mse = (
            b"HETATM    2  CA  MSE A   2       2.500   2.500   3.500  1.00 20.00           C  \n"
        )
        pdb_mse = (
            b"HEADER    SELENOMETHIONINE TEST\n"
            + _atom_line(1, " CA ", "ALA", "A", 1, 1.5, 2.5, 3.5)
            + het_mse
            + _atom_line(3, " CA ", "GLY", "A", 3, 3.5, 2.5, 3.5)
            + b"TER\nEND\n"
        )
        with self.assertRaises(FastPdbFallbackRequired):
            parse_fast_single_chain_ca("mse", pdb_mse)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a_plain.pdb").write_bytes(pdb_mse)
            (d / "b_comp.pdb.gz").write_bytes(gzip.compress(pdb_mse, mtime=0))
            for use_fastgz in (False, True):
                if use_fastgz and load_fastgz_handle() is None:
                    continue
                with self.subTest(use_fastgz=use_fastgz):
                    with self.assertRaises(FastPdbFallbackRequired):
                        load_family_chains(d, allow_gz=True, workers=2, use_fastgz=use_fastgz)
                    seen: list[str] = []

                    def fb(stem: str, raw: bytes) -> FastChain:
                        seen.append(stem)
                        return FastChain(stem=stem, seq="AMG", ca=[(1.5, 2.5, 3.5), (2.5, 2.5, 3.5), (3.5, 2.5, 3.5)])

                    chains = load_family_chains(d, allow_gz=True, workers=2, use_fastgz=use_fastgz, fallback_parser=fb)
                    self.assertEqual([c.seq for c in chains], ["AMG", "AMG"])
                    self.assertEqual(sorted(seen), ["a_plain", "b_comp"])

    def test_plain_growth_must_not_exceed_the_reserved_bytes(self):
        # Grow after the stat used for admission, but stay below the global limit.
        # The reader must not allocate the difference without a reservation.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first = root / "a.pdb"
            (root / "b.pdb").write_bytes(b"b")
            first.write_bytes(b"a" * 64)
            spec = discover_family_pdbs(root)[0]

            class GrowOnAdmission(DecompressionBudget):
                def reserve(self, amount):
                    super().reserve(amount)
                    first.write_bytes(b"a" * 128)

            for mode in ("single", "stream", "atomic"):
                for workers in ((1,) if mode == "single" else (1, 4)):
                    with self.subTest(mode=mode, workers=workers):
                        first.write_bytes(b"a" * 64)
                        budget = GrowOnAdmission(max_file_bytes=512, max_total_bytes=1024)
                        with self.assertRaises(ValueError):
                            if mode == "single":
                                read_pdb_bytes_bounded(spec, budget=budget, use_fastgz=False)
                            elif mode == "stream":
                                list(iter_pdb_batch_bytes(root, workers=workers, budget=budget, use_fastgz=False))
                            else:
                                load_pdb_batch_bytes(root, workers=workers, budget=budget, use_fastgz=False)
                        self.assertEqual(budget.used, 0)
                        # The same bytes must still load when admitted at their actual size.
                        self.assertEqual(read_pdb_bytes_bounded(spec, budget=budget), b"a" * 128)
                        self.assertEqual(budget.used, 0)

    def test_budget_enforces_total_cap_and_live_streaming_lease(self):
        # 40,554 B file under max_total_bytes=16384, max_file_bytes=65536 must fail immediately.
        big_pdb = _sample_pdb(250)
        if len(big_pdb) < 40554:
            big_pdb = big_pdb[:-4] + (b"REMARK   1 " + b"X" * 68 + b"\n") * ((40554 - len(big_pdb)) // 80 + 1) + b"END\n"
        self.assertGreaterEqual(len(big_pdb), 40554)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "plain40k.pdb").write_bytes(big_pdb)
            (d / "gz40k.pdb.gz").write_bytes(gzip.compress(big_pdb, mtime=0))
            specs = discover_family_pdbs(d, allow_gz=True)
            for use_fastgz in (False, True):
                if use_fastgz and load_fastgz_handle() is None:
                    continue
                for sp in specs:
                    b = DecompressionBudget(max_file_bytes=65536, max_total_bytes=16384)
                    with self.assertRaises(ValueError, msg=f"{sp.stem} accepted above max_total_bytes (fastgz={use_fastgz})"):
                        read_pdb_bytes_bounded(sp, budget=b, use_fastgz=use_fastgz)
                    self.assertEqual(b.used, 0)
                b_iter = DecompressionBudget(max_file_bytes=65536, max_total_bytes=16384)
                with self.assertRaises(ValueError):
                    list(iter_pdb_batch_bytes(d, allow_gz=True, workers=2, budget=b_iter, use_fastgz=use_fastgz))
                self.assertEqual(b_iter.used, 0)
                b_chains = DecompressionBudget(max_file_bytes=65536, max_total_bytes=16384)
                with self.assertRaises(ValueError):
                    load_family_chains(d, allow_gz=True, workers=2, budget=b_chains, use_fastgz=use_fastgz)
                self.assertEqual(b_chains.used, 0)

        # 4-worker streaming under max_total_bytes=1 MiB must keep budget.used > 0 while live
        # and <= max_total_bytes at all times, without deadlocking when max_file_bytes == max_total_bytes.
        med_pdb = _sample_pdb(1600)
        self.assertGreater(len(med_pdb), 240 * 1024)
        self.assertLess(len(med_pdb), 320 * 1024)
        med_gz = gzip.compress(med_pdb, mtime=0)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for i in range(6):
                (d / f"m{i:02d}.pdb.gz").write_bytes(med_gz)
            for max_file in (350 * 1024, 1024 * 1024):
                for use_fastgz in (False, True):
                    if use_fastgz and load_fastgz_handle() is None:
                        continue
                    b = DecompressionBudget(max_file_bytes=max_file, max_total_bytes=1024 * 1024)
                    observed_used: list[int] = []
                    for _stem, raw in iter_pdb_batch_bytes(d, allow_gz=True, workers=4, budget=b, use_fastgz=use_fastgz):
                        u = b.used
                        observed_used.append(u)
                        self.assertGreaterEqual(u, len(raw), "live yielded item must be leased in budget.used")
                        self.assertLessEqual(u, b.max_total_bytes)
                    self.assertEqual(len(observed_used), 6)
                    self.assertEqual(b.used, 0)
                    self.assertLessEqual(b.peak_used, b.max_total_bytes)

            # Early break releases all buffered leases cleanly.
            b_early = DecompressionBudget(max_file_bytes=350 * 1024, max_total_bytes=1024 * 1024)
            gen = iter_pdb_batch_bytes(d, allow_gz=True, workers=4, budget=b_early, use_fastgz=True)
            first_stem, first_raw = next(gen)
            self.assertEqual(first_stem, "m00")
            self.assertGreaterEqual(b_early.used, len(first_raw))
            gen.close()
            self.assertEqual(b_early.used, 0)

            # Atomic load_pdb_batch_bytes rejects aggregate > max_total_bytes without deadlocking.
            b_atomic = DecompressionBudget(max_file_bytes=350 * 1024, max_total_bytes=1024 * 1024)
            with self.assertRaises(ValueError):
                load_pdb_batch_bytes(d, allow_gz=True, workers=4, budget=b_atomic, use_fastgz=True)
            self.assertEqual(b_atomic.used, 0)

    def test_atomic_interrupted_wait_releases_active_lease(self):
        result = Future.result

        def interrupt_after_success(future, *args, **kwargs):
            result(future, *args, **kwargs)
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as td:
            for name in ("a.pdb", "b.pdb"):
                (Path(td) / name).write_bytes(b"x" * 64)
            budget = DecompressionBudget(max_file_bytes=64, max_total_bytes=128)
            with patch.object(Future, "result", new=interrupt_after_success):
                with self.assertRaises(KeyboardInterrupt):
                    load_pdb_batch_bytes(td, workers=2, budget=budget, use_fastgz=False)
            self.assertEqual(budget.used, 0)

    def test_atomic_error_traceback_drops_staged_payload(self):
        class TrackedPayload(bytearray):
            pass

        with tempfile.TemporaryDirectory() as td:
            for name in ("a.pdb", "b.pdb"):
                (Path(td) / name).write_bytes(b"x" * 64)
            for workers in (1, 2):
                with self.subTest(workers=workers):
                    budget = DecompressionBudget(max_file_bytes=64, max_total_bytes=128)
                    ready = Event()
                    refs = []

                    def decode(spec, limit, handle):
                        if spec.stem == "a":
                            data = TrackedPayload(64)
                            refs.append(weakref.ref(data))
                            ready.set()
                            return data
                        self.assertTrue(ready.wait(5))
                        raise ValueError("late read failure")

                    with patch("nextlib.pdb_batch._decode_spec_bytes", new=decode):
                        try:
                            load_pdb_batch_bytes(td, workers=workers, budget=budget, use_fastgz=False)
                        except ValueError as exc:
                            # assertRaises would clear the traceback before the lifetime check.
                            self.assertEqual(str(exc), "late read failure")
                            self.assertEqual(budget.used, 0)
                            self.assertEqual(len(refs), 1)
                            self.assertIsNone(refs[0]())
                        else:
                            self.fail("expected the second read to fail")

        # Concurrent parser failures (e.g. HETATM fallback required) in load_family_chains
        # must also drop all decoded payloads before releasing leases, even when the caller
        # keeps the raised exception and its traceback alive.
        het_pdb = _sample_pdb(200)[:-4] + b"HETATM  999  CA  MSE A 201       1.000   2.000   3.000  1.00 20.00           C  \nEND\n"
        het_gz = gzip.compress(het_pdb, mtime=0)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "h1.pdb.gz").write_bytes(het_gz)
            (d / "h2.pdb.gz").write_bytes(het_gz)
            for workers in (1, 2):
                with self.subTest(chains_parser_fail_workers=workers):
                    cap = len(het_pdb)
                    budget = DecompressionBudget(max_file_bytes=cap, max_total_bytes=cap * workers)
                    refs = []
                    orig_decode = pdb_batch._decode_spec_bytes

                    def tracked_decode(spec, limit, handle):
                        raw = orig_decode(spec, limit, handle)
                        tracked = TrackedPayload(raw)
                        refs.append(weakref.ref(tracked))
                        return tracked

                    with patch("nextlib.pdb_batch._decode_spec_bytes", new=tracked_decode):
                        try:
                            load_family_chains(
                                d,
                                allow_gz=True,
                                workers=workers,
                                budget=budget,
                                use_fastgz=False,
                            )
                        except FastPdbFallbackRequired as exc:
                            # Retain exc + traceback in scope while checking live payloads.
                            self.assertEqual(budget.used, 0)
                            self.assertGreaterEqual(len(refs), 1)
                            live = [r() for r in refs if r() is not None]
                            self.assertEqual(
                                len(live),
                                0,
                                f"retained {sum(len(x) for x in live)} decoded bytes in traceback/futures while budget.used==0",
                            )
                            del exc
                        else:
                            self.fail("expected FastPdbFallbackRequired on HETATM gzip PDBs")

    def test_native_fastgz_handoff_avoids_double_payload_copy(self):
        handle = load_fastgz_handle()
        if handle is None:
            self.skipTest("libfastgz.so not available")
        # Native byte-returning path must stream chunks directly into Python without
        # allocating a full decoded Rust Vec concurrently with a Python copy.
        self.assertTrue(
            hasattr(handle._lib, "fastgz_stream_open")
            and hasattr(handle._lib, "fastgz_stream_read")
            and hasattr(handle._lib, "fastgz_stream_close"),
            "libfastgz.so must expose streaming chunk API to avoid 2x payload copy",
        )
        big_pdb = _sample_pdb(6000)
        self.assertGreater(len(big_pdb), 900 * 1024)
        self.assertLess(len(big_pdb), 1024 * 1024)
        big_gz = gzip.compress(big_pdb, mtime=0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.pdb.gz"
            p.write_bytes(big_gz)
            cap = 1024 * 1024
            budget = DecompressionBudget(max_file_bytes=cap, max_total_bytes=cap)
            # Ensure decompress_file never invokes the old 2x-copy full-Vec FFI entry point
            # and stays strictly near 1x payload peak in Python tracemalloc (no double copy).
            tracemalloc.start()
            try:
                with patch.object(
                    handle._lib,
                    "fastgz_decompress_file_bounded",
                    side_effect=AssertionError("must not use 2x-copy fastgz_decompress_file_bounded"),
                ):
                    out = read_pdb_bytes_bounded(
                        discover_family_pdbs(td, allow_gz=True)[0],
                        budget=budget,
                        use_fastgz=True,
                    )
                _cur, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(out, big_pdb)
            self.assertLess(
                peak,
                len(big_pdb) + 256 * 1024,
                f"native handoff peaked at {peak} B for {len(big_pdb)} B payload (>= 1x + 256 KiB)",
            )
            self.assertEqual(budget.used, 0)
            self.assertLessEqual(budget.peak_used, cap)

            # Streaming & atomic byte-batch APIs also work with exact parity via streaming handoff.
            b_iter = DecompressionBudget(max_file_bytes=cap, max_total_bytes=cap)
            streamed = list(iter_pdb_batch_bytes(td, allow_gz=True, workers=2, budget=b_iter, use_fastgz=True))
            self.assertEqual(streamed, [("big", big_pdb)])
            self.assertEqual(b_iter.used, 0)

            b_atom = DecompressionBudget(max_file_bytes=cap, max_total_bytes=cap)
            loaded = load_pdb_batch_bytes(td, allow_gz=True, workers=2, budget=b_atom, use_fastgz=True)
            self.assertEqual(loaded, [("big", big_pdb)])
            self.assertEqual(b_atom.used, 0)

    def test_running_worker_keeps_lease_until_joined(self):
        class Payload(bytearray):
            pass

        started = Event()
        shutdown = Event()
        payload_refs = []
        live_at_release = []

        class InspectBudget(DecompressionBudget):
            def release(self, amount):
                live_at_release.append(payload_refs[0]() is not None)
                super().release(amount)

        class ShutdownUnblocksDecoder(ThreadPoolExecutor):
            def shutdown(self, wait=True, *, cancel_futures=False):
                shutdown.set()
                super().shutdown(wait, cancel_futures=cancel_futures)

        def decode(spec, limit, handle):
            payload = Payload(limit)
            payload_refs.append(weakref.ref(payload))
            started.set()
            if not shutdown.wait(5):
                raise TimeoutError("test executor never shut down")
            return payload

        def interrupted_result(future):
            if not started.wait(5):
                raise TimeoutError("test decoder never started")
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as directory:
            for name in ("a.pdb", "b.pdb"):
                (Path(directory) / name).write_bytes(b"x" * 64)
            budget = InspectBudget(64, 64)
            with (
                patch.object(pdb_batch, "ThreadPoolExecutor", ShutdownUnblocksDecoder),
                patch.object(pdb_batch, "_decode_spec_bytes", decode),
                patch.object(Future, "result", interrupted_result),
            ):
                iterator = iter_pdb_batch_bytes(
                    directory, workers=4, budget=budget, use_fastgz=False
                )
                with self.assertRaises(KeyboardInterrupt):
                    next(iterator)
            self.assertEqual(live_at_release, [False])
            self.assertEqual(budget.used, 0)

    def test_shared_budget_admits_competing_atomic_batches_without_deadlock(self):
        timeout = 5
        budget = DecompressionBudget(max_file_bytes=10, max_total_bytes=10)
        first_read = Event()
        second_attempt = Event()
        finish_first = Event()
        batch_lock = getattr(budget, "_atomic_batch_lock", Lock())
        original_wait = budget._cv.wait
        original_decode = pdb_batch._decode_spec_bytes

        class ObservableBatchLock:
            def __enter__(self):
                if first_read.is_set():
                    second_attempt.set()
                if not batch_lock.acquire(timeout=timeout):
                    raise TimeoutError("atomic batch arbitration stalled")

            def __exit__(self, *_exc):
                batch_lock.release()

        def bounded_wait():
            if not original_wait(timeout=timeout):
                raise TimeoutError("atomic batch could not reserve more bytes")

        with tempfile.TemporaryDirectory() as td:
            left, right, single = (Path(td) / name for name in ("left", "right", "single"))
            for directory in (left, right, single):
                directory.mkdir()
            for directory in (left, right):
                (directory / "a.pdb").write_bytes(b"aaaa")
                (directory / "b.pdb").write_bytes(b"bbbb")
            (single / "only.pdb").write_bytes(b"xx")

            def decode(spec, limit, handle):
                if spec.path == left / "a.pdb":
                    first_read.set()
                    if not finish_first.wait(timeout):
                        raise TimeoutError("first batch was not released")
                elif spec.path == right / "a.pdb":
                    second_attempt.set()
                return original_decode(spec, limit, handle)

            with (
                patch.object(budget, "_atomic_batch_lock", ObservableBatchLock(), create=True),
                patch.object(budget._cv, "wait", bounded_wait),
                patch.object(pdb_batch, "_decode_spec_bytes", decode),
                ThreadPoolExecutor(max_workers=3) as pool,
            ):
                first = pool.submit(load_pdb_batch_bytes, left, budget=budget, use_fastgz=False)
                try:
                    self.assertTrue(first_read.wait(timeout))
                    second = pool.submit(load_pdb_batch_bytes, right, budget=budget, use_fastgz=False)
                    self.assertTrue(second_attempt.wait(timeout))
                    individual = pool.submit(load_pdb_batch_bytes, single, budget=budget, use_fastgz=False)
                    self.assertEqual(individual.result(timeout), [("only", b"xx")])
                finally:
                    finish_first.set()
                for future in (first, second):
                    self.assertEqual(future.result(timeout + 1), [("a", b"aaaa"), ("b", b"bbbb")])
        self.assertEqual(budget.used, 0)
        self.assertLessEqual(budget.peak_used, budget.max_total_bytes)

    def test_streaming_drops_payload_before_reusing_lease(self):
        class TrackedPayload(bytearray):
            pass

        cap = 1024 * 1024
        size = 1_016_000
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            for name in ("a.pdb", "b.pdb"):
                with (directory / name).open("wb") as stream:
                    stream.truncate(size)

            for workers in (1, 4):
                with self.subTest(workers=workers):
                    budget = DecompressionBudget(max_file_bytes=cap, max_total_bytes=cap)
                    payloads = []
                    observed = []

                    def decode(spec, limit, handle):
                        payload = TrackedPayload(size)
                        payloads.append(weakref.ref(payload))
                        live_bytes = sum(len(item) for ref in payloads if (item := ref()) is not None)
                        observed.append((live_bytes, budget.used))
                        return payload

                    with patch("nextlib.pdb_batch._decode_spec_bytes", new=decode):
                        iterator = iter_pdb_batch_bytes(directory, workers=workers, budget=budget, use_fastgz=False)
                        try:
                            self.assertEqual(len(next(iterator)[1]), size)
                            self.assertEqual(len(next(iterator)[1]), size)
                        finally:
                            iterator.close()

                    self.assertEqual(observed, [(size, size), (size, size)])
                    self.assertTrue(all(ref() is None for ref in payloads))
                    self.assertEqual(budget.used, 0)

    @unittest.skipUnless(os.name == "posix", "non-UTF-8 raw filesystem bytes are POSIX-specific")
    def test_non_utf8_unix_path_parity(self):
        sample = _sample_pdb(5)
        with tempfile.TemporaryDirectory() as td:
            td_b = os.fsencode(td)
            gz_path_b = os.path.join(td_b, b"x_\xe9.pdb.gz")
            plain_path_b = os.path.join(td_b, b"y_\xe9.pdb")
            with open(gz_path_b, "wb") as f:
                f.write(gzip.compress(sample, mtime=0))
            with open(plain_path_b, "wb") as f:
                f.write(sample)
            d = Path(os.fsdecode(td_b))
            specs = discover_family_pdbs(d, allow_gz=True)
            self.assertEqual(len(specs), 2)
            for use_fastgz in (False, True):
                if use_fastgz and load_fastgz_handle() is None:
                    continue
                with self.subTest(use_fastgz=use_fastgz):
                    for sp in specs:
                        self.assertEqual(read_pdb_bytes_bounded(sp, use_fastgz=use_fastgz), sample)
                    chains = load_family_chains(d, allow_gz=True, workers=2, use_fastgz=use_fastgz)
                    self.assertEqual([c.seq for c in chains], ["AGVLS", "AGVLS"])


if __name__ == "__main__":
    unittest.main()
