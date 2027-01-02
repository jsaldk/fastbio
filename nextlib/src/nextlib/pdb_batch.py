"""Optional reusable fast-PDB + verified in-process FastGZ batch reader for NextLib.

Composes with `nextlib.pdb` without altering existing defaults or requiring any global install:
  - Plain `.pdb` default; `.pdb.gz` and mixed batches are strictly opt-in (`allow_gz=True`).
  - Deterministic canonical stem order (`foo.pdb` and `foo.pdb.gz` -> stem `foo`).
  - Duplicate canonical stem rejection (`foo.pdb` + `foo.pdb.gz` -> `ValueError`).
  - Deadlock-free `DecompressionBudget` bounding both per-file (`max_file_bytes`) and overall
    in-flight decoded bytes across concurrent workers (`max_total_bytes`).
  - In-process GIL-free Rust `zlib-rs` FastGZ shared library (`libfastgz.so`) when available,
    with thread-local inflate reuse and fused single-chain CA parsing (`fastgz_load_pdb_ca_file_bounded`),
    plus strict pure-Python stdlib `gzip` fallback enforcing identical RFC 1952 multi-member,
    CRC32/ISIZE, truncated-stream, and trailing-non-gzip-garbage checks.
  - Streaming (`iter_pdb_batch_bytes`) and atomic batch (`load_pdb_batch_bytes`, `load_family_chains`)
    entry points: late failures cancel pending work and raise without partial atomic returns.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import ctypes
from dataclasses import dataclass
from io import BytesIO
from itertools import islice
import math
import os
from pathlib import Path
import struct
import threading
import traceback
from typing import Callable, Iterator
import zlib

AA3_CANON = {
    b"ALA": "A", b"ARG": "R", b"ASN": "N", b"ASP": "D", b"CYS": "C",
    b"GLN": "Q", b"GLU": "E", b"GLY": "G", b"HIS": "H", b"ILE": "I",
    b"LEU": "L", b"LYS": "K", b"MET": "M", b"PHE": "F", b"PRO": "P",
    b"SER": "S", b"THR": "T", b"TRP": "W", b"TYR": "Y", b"VAL": "V",
}

IGNORABLE_META = {
    b"HEAD", b"TITL", b"REMA", b"COMP", b"SOUR", b"KEYW", b"EXPD", b"AUTH",
    b"REVD", b"JRNL", b"DBRE", b"SEQR", b"HELI", b"SHEE", b"SSBO", b"CRYS",
    b"ORIG", b"SCAL", b"ANIS", b"CONE", b"MAST", b"OBSL", b"SPLI", b"CAVE",
    b"NUMM", b"MDLT", b"LINK", b"CISP", b"SITE", b"MTRI", b"FORM", b"HET ",
    b"HETN", b"HETS",
}

FASTGZ_OK = 0
FASTGZ_ERR_IO = -1
FASTGZ_ERR_TOO_LARGE = -2
FASTGZ_ERR_CORRUPT = -3
FASTGZ_ERR_ARG = -4
FASTGZ_ERR_FALLBACK = -5


@dataclass(frozen=True, slots=True)
class StructureSpec:
    stem: str
    path: Path
    is_gz: bool


@dataclass(frozen=True, slots=True)
class FastChain:
    stem: str
    seq: str
    ca: list[tuple[float, float, float]]


class FastPdbFallbackRequired(ValueError):
    """Raised when a PDB requires a full general parser (multi-model, multi-chain, altloc, etc.)."""


class DecompressionBudget:
    """Thread-safe, deadlock-free per-file and overall live decoded-byte budget.

    Defaults (`16 MiB` per file, `512 MiB` aggregate) can admit 32 full-sized
    reservations. This covers live payloads owned by the loader. Decoder scratch,
    allocator capacity and data retained by callers are outside the budget.
    """

    def __init__(self, max_file_bytes: int = 16 * 1024 * 1024, max_total_bytes: int = 512 * 1024 * 1024):
        if type(max_file_bytes) is not int or max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be a positive integer")
        if type(max_total_bytes) is not int or max_total_bytes <= 0:
            raise ValueError("max_total_bytes must be a positive integer")
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.effective_max_file_bytes = min(max_file_bytes, max_total_bytes)
        self._used = 0
        self._peak_used = 0
        self._waiters = 0
        self._cv = threading.Condition()
        self._atomic_batch_lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._cv:
            return self._used

    @property
    def peak_used(self) -> int:
        with self._cv:
            return self._peak_used

    def reserve(self, amount: int) -> None:
        if amount <= 0:
            return
        if amount > self.max_total_bytes:
            raise ValueError(f"requested {amount} bytes exceeds max_total_bytes {self.max_total_bytes}")
        with self._cv:
            if self._used + amount > self.max_total_bytes:
                self._waiters += 1
                try:
                    while self._used + amount > self.max_total_bytes:
                        self._cv.wait()
                finally:
                    self._waiters -= 1
            self._used += amount
            if self._used > self._peak_used:
                self._peak_used = self._used

    def try_reserve(self, amount: int) -> bool:
        if amount <= 0:
            return True
        if amount > self.max_total_bytes:
            raise ValueError(f"requested {amount} bytes exceeds max_total_bytes {self.max_total_bytes}")
        with self._cv:
            if self._used + amount > self.max_total_bytes:
                return False
            self._used += amount
            if self._used > self._peak_used:
                self._peak_used = self._used
            return True

    def shrink(self, reserved: int, exact: int) -> int:
        if exact < reserved:
            with self._cv:
                self._used = max(0, self._used - (reserved - exact))
                if self._waiters > 0:
                    self._cv.notify_all()
            return exact
        return reserved

    def release(self, amount: int) -> None:
        if amount <= 0:
            return
        with self._cv:
            self._used = max(0, self._used - amount)
            if self._waiters > 0:
                self._cv.notify_all()


class _BudgetLease:
    """Thread-safe idempotent lease tracking live decoded bytes against a DecompressionBudget."""

    __slots__ = ("budget", "amount", "_lock")

    def __init__(self, budget: DecompressionBudget, amount: int):
        self.budget = budget
        self.amount = amount
        self._lock = threading.Lock()

    def shrink(self, exact: int) -> None:
        with self._lock:
            if 0 <= exact < self.amount:
                self.amount = self.budget.shrink(self.amount, exact)

    def release(self) -> None:
        with self._lock:
            amt = self.amount
            self.amount = 0
        if amt > 0:
            self.budget.release(amt)


class _FastGzHandle:
    """In-process ctypes wrapper around `libfastgz.so` (releases GIL across C calls)."""

    def __init__(self, lib_path: Path):
        lib = ctypes.CDLL(str(lib_path))
        lib.fastgz_decompress_file_bounded.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.fastgz_decompress_file_bounded.restype = ctypes.c_int32
        lib.fastgz_free_vec.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.fastgz_free_vec.restype = None
        lib.fastgz_stream_open.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.fastgz_stream_open.restype = ctypes.c_int32
        lib.fastgz_stream_read.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.fastgz_stream_read.restype = ctypes.c_int32
        lib.fastgz_stream_close.argtypes = [ctypes.c_void_p]
        lib.fastgz_stream_close.restype = None
        lib.fastgz_load_pdb_ca_file_bounded.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.fastgz_load_pdb_ca_file_bounded.restype = ctypes.c_int32
        lib.fastgz_free_f64_vec.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.fastgz_free_f64_vec.restype = None
        self.lib_path = lib_path
        self._lib = lib

    def decompress_file(self, path: Path, max_bytes: int) -> bytes:
        path_b = os.fsencode(path)
        stream_ptr = ctypes.c_void_p()
        err_buf = ctypes.create_string_buffer(256)
        rc = self._lib.fastgz_stream_open(
            path_b,
            len(path_b),
            max_bytes,
            ctypes.byref(stream_ptr),
            err_buf,
            len(err_buf),
        )
        if rc != FASTGZ_OK:
            msg = err_buf.value.decode("utf-8", "replace") or f"fastgz rc={rc}"
            if rc == FASTGZ_ERR_IO:
                raise OSError(f"{path}: {msg}")
            raise ValueError(f"{path}: {msg}")
        chunk_len = min(max(1, max_bytes), 65536)
        chunk_buf = (ctypes.c_ubyte * chunk_len)()
        chunk_mv = memoryview(chunk_buf)
        written = ctypes.c_size_t(0)
        try:
            with BytesIO() as out:
                while True:
                    rc = self._lib.fastgz_stream_read(
                        stream_ptr.value,
                        ctypes.byref(chunk_buf),
                        chunk_len,
                        ctypes.byref(written),
                        err_buf,
                        len(err_buf),
                    )
                    if rc != FASTGZ_OK:
                        msg = err_buf.value.decode("utf-8", "replace") or f"fastgz rc={rc}"
                        if rc == FASTGZ_ERR_IO:
                            raise OSError(f"{path}: {msg}")
                        raise ValueError(f"{path}: {msg}")
                    n = written.value
                    if n == 0:
                        return out.getvalue()
                    out.write(chunk_mv[:n])
        finally:
            chunk_mv.release()
            if stream_ptr.value:
                self._lib.fastgz_stream_close(stream_ptr.value)

    def load_pdb_ca_file(self, stem: str, path: Path, is_gz: bool, max_bytes: int) -> tuple[FastChain, int]:
        path_b = os.fsencode(path)
        raw_len = ctypes.c_size_t(0)
        seq_ptr = ctypes.c_void_p()
        seq_len = ctypes.c_size_t(0)
        seq_cap = ctypes.c_size_t(0)
        xyz_ptr = ctypes.c_void_p()
        xyz_cap = ctypes.c_size_t(0)
        err_buf = ctypes.create_string_buffer(256)
        rc = self._lib.fastgz_load_pdb_ca_file_bounded(
            path_b,
            len(path_b),
            1 if is_gz else 0,
            max_bytes,
            ctypes.byref(raw_len),
            ctypes.byref(seq_ptr),
            ctypes.byref(seq_len),
            ctypes.byref(seq_cap),
            ctypes.byref(xyz_ptr),
            ctypes.byref(xyz_cap),
            err_buf,
            len(err_buf),
        )
        if rc != FASTGZ_OK:
            msg = err_buf.value.decode("utf-8", "replace") or f"fastgz rc={rc}"
            if rc == FASTGZ_ERR_FALLBACK:
                raise FastPdbFallbackRequired(f"{stem}: {msg}")
            if rc == FASTGZ_ERR_IO:
                raise OSError(f"{path}: {msg}")
            raise ValueError(f"{path}: {msg}")
        try:
            n = seq_len.value
            seq = ctypes.string_at(seq_ptr.value, n).decode("ascii")
            xyz_bytes = ctypes.string_at(xyz_ptr.value, n * 24)
            ca = list(struct.iter_unpack("<ddd", xyz_bytes))
            return FastChain(stem=stem, seq=seq, ca=ca), raw_len.value
        finally:
            if seq_ptr.value:
                self._lib.fastgz_free_vec(seq_ptr.value, seq_len.value, seq_cap.value)
            if xyz_ptr.value:
                self._lib.fastgz_free_f64_vec(xyz_ptr.value, seq_len.value * 3, xyz_cap.value)


_FASTGZ_LOCK = threading.Lock()
_FASTGZ_CACHE: dict[str, _FastGzHandle | None] = {}


def load_fastgz_handle(lib_path: Path | str | None = None) -> _FastGzHandle | None:
    """Resolve optional in-process `libfastgz.so` without any global installation."""
    candidates: list[Path] = []
    if lib_path is not None:
        candidates.append(Path(lib_path))
    else:
        env_p = os.environ.get("NEXTLIB_FASTGZ_LIB")
        if env_p:
            candidates.append(Path(env_p))
        repo_root = Path(__file__).resolve().parents[3]
        candidates.append(repo_root / "tools" / "fastgz" / "target" / "release" / "libfastgz.so")
        candidates.append(Path(__file__).resolve().parent / "libfastgz.so")

    for cand in candidates:
        key = str(cand)
        with _FASTGZ_LOCK:
            if key in _FASTGZ_CACHE:
                h = _FASTGZ_CACHE[key]
                if h is not None:
                    return h
                continue
        if cand.is_file():
            try:
                h = _FastGzHandle(cand)
            except OSError:
                with _FASTGZ_LOCK:
                    _FASTGZ_CACHE[key] = None
                continue
            with _FASTGZ_LOCK:
                _FASTGZ_CACHE[key] = h
            return h
    return None


def discover_family_pdbs(family_dir: Path | str, *, allow_gz: bool = False) -> list[StructureSpec]:
    """Discover `.pdb` (and opt-in `.pdb.gz`) files in deterministic canonical stem order.

    Rejects empty directories and duplicate canonical stems (e.g. `foo.pdb` + `foo.pdb.gz`).
    """
    root = Path(family_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    specs: list[StructureSpec] = []
    for p in root.iterdir():
        if not p.is_file():
            continue
        name = p.name
        if name.endswith(".pdb") and len(name) > 4:
            specs.append(StructureSpec(stem=name[:-4], path=p, is_gz=False))
        elif allow_gz and name.endswith(".pdb.gz") and len(name) > 7:
            specs.append(StructureSpec(stem=name[:-7], path=p, is_gz=True))
    if not specs:
        raise ValueError(f"empty input directory: {root}")
    specs.sort(key=lambda s: (s.stem, str(s.path)))
    for a, b in zip(specs, specs[1:]):
        if a.stem == b.stem:
            raise ValueError(f"duplicate canonical stem '{a.stem}': {a.path} vs {b.path}")
    return specs


def _decompress_gz_stdlib_bounded(path: Path, max_bytes: int) -> bytes:
    """Strict pure-Python RFC 1952 multi-member gzip decoder with FHCRC and trailing-garbage checks."""
    comp_size = path.stat().st_size
    if comp_size < 18:
        raise ValueError(f"{path}: truncated gzip stream")

    # Close the output buffer even when a caller keeps the exception traceback.
    # getvalue() also avoids an explicit full bytearray-to-bytes conversion.
    with path.open("rb", buffering=32768) as raw, BytesIO() as out:
        in_buf = b""
        pos = 0
        eof = False

        def _refill() -> bool:
            nonlocal in_buf, pos, eof
            if eof:
                return pos < len(in_buf)
            chunk = raw.read(32768)
            if not chunk:
                eof = True
                return pos < len(in_buf)
            in_buf = in_buf[pos:] + chunk if pos < len(in_buf) else chunk
            pos = 0
            return True

        def _read_exact(n: int, hcrc: int | None = None) -> tuple[bytes, int]:
            nonlocal pos
            chunks: list[bytes] = []
            rem = n
            while rem > 0:
                if pos >= len(in_buf) and not _refill():
                    raise ValueError(f"{path}: truncated gzip header or trailer")
                take = min(rem, len(in_buf) - pos)
                seg = in_buf[pos:pos + take]
                pos += take
                chunks.append(seg)
                if hcrc is not None:
                    hcrc = zlib.crc32(seg, hcrc)
                rem -= take
            data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
            return data, (hcrc if hcrc is not None else 0)

        def _skip_cstr(hcrc: int) -> int:
            nonlocal pos
            while True:
                if pos >= len(in_buf) and not _refill():
                    raise ValueError(f"{path}: unterminated gzip header string")
                z = in_buf.find(b"\x00", pos)
                if z >= 0:
                    hcrc = zlib.crc32(in_buf[pos:z + 1], hcrc)
                    pos = z + 1
                    return hcrc
                hcrc = zlib.crc32(in_buf[pos:], hcrc)
                pos = len(in_buf)

        members = 0
        while True:
            if pos >= len(in_buf) and not _refill():
                if members == 0:
                    raise ValueError(f"{path}: empty gzip file")
                return out.getvalue()

            hdr, hcrc = _read_exact(10, 0)
            if hdr[0] != 0x1F or hdr[1] != 0x8B or hdr[2] != 0x08:
                if members > 0:
                    raise ValueError(f"{path}: trailing non-gzip garbage")
                raise ValueError(f"{path}: bad gzip magic or method")
            flg = hdr[3]
            if (flg & 0xE0) != 0:
                raise ValueError(f"{path}: reserved gzip header flag bits set")
            if flg & 0x04:
                xl_bytes, hcrc = _read_exact(2, hcrc)
                xlen = struct.unpack("<H", xl_bytes)[0]
                if xlen:
                    _, hcrc = _read_exact(xlen, hcrc)
            if flg & 0x08:
                hcrc = _skip_cstr(hcrc)
            if flg & 0x10:
                hcrc = _skip_cstr(hcrc)
            if flg & 0x02:
                crc16_bytes, _ = _read_exact(2, None)
                expect_crc16 = hcrc & 0xFFFF
                if struct.unpack("<H", crc16_bytes)[0] != expect_crc16:
                    raise ValueError(f"{path}: gzip FHCRC mismatch")

            dec = zlib.decompressobj(-zlib.MAX_WBITS)
            crc = 0
            member_out = 0
            try:
                while not dec.eof:
                    src = dec.unconsumed_tail
                    if not src:
                        if pos >= len(in_buf) and not _refill():
                            raise ValueError(f"{path}: truncated deflate stream")
                        src = in_buf[pos:]
                        pos = len(in_buf)
                    remaining = max_bytes - out.tell()
                    limit = min(32768, remaining + 1)
                    piece = dec.decompress(src, limit)
                    if piece:
                        if out.tell() + len(piece) > max_bytes:
                            raise ValueError(f"{path}: decompressed gzip exceeds max_file_bytes {max_bytes}")
                        out.write(piece)
                        crc = zlib.crc32(piece, crc)
                        member_out = (member_out + len(piece)) & 0xFFFFFFFF
                        del piece
            except zlib.error as exc:
                raise ValueError(f"{path}: corrupt gzip stream: {exc}") from exc

            if dec.unused_data:
                in_buf = dec.unused_data + (in_buf[pos:] if pos < len(in_buf) else b"")
                pos = 0

            trailer, _ = _read_exact(8, None)
            expect_crc, expect_isize = struct.unpack("<II", trailer)
            if (crc & 0xFFFFFFFF) != expect_crc:
                raise ValueError(f"{path}: gzip CRC32 mismatch")
            if member_out != expect_isize:
                raise ValueError(f"{path}: gzip ISIZE mismatch")
            members += 1


def _decode_spec_bytes(
    spec: StructureSpec,
    max_bytes: int,
    handle: _FastGzHandle | None,
) -> bytes:
    if not spec.is_gz:
        # The path may have grown or been replaced since the reservation.
        # Read at most the bytes paid for, then check EOF on the same descriptor.
        try:
            with spec.path.open("rb") as stream:
                if os.fstat(stream.fileno()).st_size > max_bytes:
                    raise ValueError(f"{spec.path}: exceeds reserved byte limit {max_bytes}")
                data = stream.read(max_bytes)
                if stream.read(1):
                    raise ValueError(f"{spec.path}: file grew past reserved byte limit {max_bytes}")
        except BaseException:
            # A caller retaining an EOF or close error must not retain the payload.
            data = b""
            raise
        if not data:
            raise ValueError(f"{spec.path}: empty PDB")
        return data

    if handle is not None:
        data = handle.decompress_file(spec.path, max_bytes)
    else:
        data = _decompress_gz_stdlib_bounded(spec.path, max_bytes)
    if not data:
        raise ValueError(f"{spec.path}: empty decompressed gzip")
    return data


def _estimate_reserve_bytes(spec: StructureSpec, limit: int) -> int:
    if not spec.is_gz:
        size = spec.path.stat().st_size
        return min(max(1, size), limit)
    return limit


def read_pdb_bytes_bounded(
    spec: StructureSpec,
    *,
    budget: DecompressionBudget | None = None,
    use_fastgz: bool = True,
    fastgz_lib: Path | str | None = None,
) -> bytes:
    """Read one plain `.pdb` or `.pdb.gz` under a bounded live-byte lease."""
    b = budget or DecompressionBudget()
    limit = b.effective_max_file_bytes
    if not spec.is_gz:
        size = spec.path.stat().st_size
        if size > limit:
            raise ValueError(f"{spec.path}: exceeds max_file_bytes {limit}")
        held = max(1, size)
    else:
        held = limit
    b.reserve(held)
    try:
        handle = load_fastgz_handle(fastgz_lib) if (spec.is_gz and use_fastgz) else None
        data = _decode_spec_bytes(spec, held, handle)
        held = b.shrink(held, len(data))
        return data
    finally:
        b.release(held)


@contextmanager
def read_pdb_bytes_leased(
    spec: StructureSpec,
    *,
    budget: DecompressionBudget | None = None,
    use_fastgz: bool = True,
    fastgz_lib: Path | str | None = None,
) -> Iterator[bytes]:
    """Yield decoded bytes while holding the exact shrunk byte lease until caller exits."""
    b = budget or DecompressionBudget()
    limit = b.effective_max_file_bytes
    if not spec.is_gz:
        size = spec.path.stat().st_size
        if size > limit:
            raise ValueError(f"{spec.path}: exceeds max_file_bytes {limit}")
        held = max(1, size)
    else:
        held = limit
    b.reserve(held)
    try:
        handle = load_fastgz_handle(fastgz_lib) if (spec.is_gz and use_fastgz) else None
        data = _decode_spec_bytes(spec, held, handle)
        held = b.shrink(held, len(data))
        try:
            yield data
        finally:
            del data
    finally:
        b.release(held)


def parse_fast_single_chain_ca(stem: str, data: bytes | bytearray) -> FastChain:
    """Pure-Python single-chain CA parser matching the native Rust parser contract.

    Raises `FastPdbFallbackRequired` on multi-model, multi-chain, altloc, noncanonical AA,
    or unexpected record types; raises `ValueError` on truncated/nonfinite/empty PDBs.
    """
    seq: list[str] = []
    ca: list[tuple[float, float, float]] = []
    seen_res: set[bytes] = set()
    chain_id: int | None = None
    models = 0
    pos = 0
    n = len(data)

    while pos < n:
        nl = data.find(b"\n", pos)
        end = n if nl < 0 else nl
        if end > pos and data[end - 1] == 13:
            end -= 1
        line_len = end - pos
        if line_len >= 4:
            rec6 = bytes(data[pos:pos + min(6, line_len)])
            if rec6 == b"ATOM  ":
                if line_len < 54:
                    raise ValueError(f"{stem}: truncated ATOM record")
                alt = data[pos + 16]
                if alt != 32:  # ' '
                    raise FastPdbFallbackRequired(f"{stem}: altloc '{chr(alt)}' requires full parser")
                ch = data[pos + 21]
                if chain_id is None:
                    chain_id = ch
                elif ch != chain_id:
                    raise FastPdbFallbackRequired(f"{stem}: multiple chains require full parser")
                if data[pos + 12:pos + 16] == b" CA ":
                    res3 = bytes(data[pos + 17:pos + 20])
                    aa = AA3_CANON.get(res3)
                    if aa is None:
                        raise FastPdbFallbackRequired(f"{stem}: noncanonical residue {res3!r}")
                    res_key = bytes(data[pos + 22:pos + 27])
                    if res_key in seen_res:
                        raise FastPdbFallbackRequired(f"{stem}: duplicate CA residue key {res_key!r}")
                    seen_res.add(res_key)
                    try:
                        x = float(data[pos + 30:pos + 38])
                        y = float(data[pos + 38:pos + 46])
                        z = float(data[pos + 46:pos + 54])
                    except ValueError as exc:
                        raise ValueError(f"{stem}: malformed CA coordinates") from exc
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                        raise ValueError(f"{stem}: nonfinite CA coordinates")
                    seq.append(aa)
                    ca.append((x, y, z))
            elif rec6 == b"HETATM":
                raise FastPdbFallbackRequired(f"{stem}: HETATM record requires full parser")
            elif rec6.startswith(b"MODEL"):
                models += 1
                if models > 1:
                    raise FastPdbFallbackRequired(f"{stem}: multi-model PDB requires full parser")
            elif rec6.startswith(b"END") or rec6.startswith(b"TER"):
                pass
            else:
                tag4 = bytes(data[pos:pos + 4])
                if tag4 not in IGNORABLE_META:
                    raise FastPdbFallbackRequired(f"{stem}: unsupported record {tag4!r}")
        if nl < 0:
            break
        pos = nl + 1

    if not ca:
        raise ValueError(f"{stem}: empty structure (no CA atoms)")
    return FastChain(stem=stem, seq="".join(seq), ca=ca)


def iter_pdb_batch_bytes(
    family_dir: Path | str,
    *,
    allow_gz: bool = False,
    workers: int = 1,
    budget: DecompressionBudget | None = None,
    use_fastgz: bool = True,
    fastgz_lib: Path | str | None = None,
) -> Iterator[tuple[str, bytes]]:
    """Stream `(stem, raw_bytes)` in canonical stem order with `O(workers)` bounded memory.

    The budget covers iterator-owned payloads. Callers retaining yielded bytes after
    advancing or closing the iterator manage that memory themselves.

    Note: streaming yields earlier valid items as they arrive; use `load_pdb_batch_bytes`
    or `load_family_chains` for all-or-nothing atomic publication.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    specs = discover_family_pdbs(family_dir, allow_gz=allow_gz)
    b = budget or DecompressionBudget()
    handle = load_fastgz_handle(fastgz_lib) if use_fastgz else None

    if workers == 1 or len(specs) <= 1:
        for sp in specs:
            with read_pdb_bytes_leased(
                sp,
                budget=b,
                use_fastgz=(handle is not None),
                fastgz_lib=fastgz_lib,
            ) as data:
                try:
                    yield (sp.stem, data)
                finally:
                    del data
        return

    limit = b.effective_max_file_bytes
    cancel_evt = threading.Event()

    def _load_leased(sp: StructureSpec, lease: _BudgetLease, payload: list[tuple[str, bytes]]) -> None:
        if not cancel_evt.is_set():
            data = _decode_spec_bytes(sp, lease.amount, handle)
            lease.shrink(len(data))
            payload.append((sp.stem, data))

    it = iter(specs)
    next_spec: list[StructureSpec] = []
    pending: deque[tuple[Future[None], _BudgetLease, list[tuple[str, bytes]]]] = deque()

    def _fill_pending(pool: ThreadPoolExecutor) -> None:
        while len(pending) < workers:
            if not next_spec:
                try:
                    next_spec.append(next(it))
                except StopIteration:
                    return
            sp = next_spec[0]
            need = _estimate_reserve_bytes(sp, limit)
            if not pending:
                b.reserve(need)
            elif not b.try_reserve(need):
                return
            next_spec.pop()
            lease = _BudgetLease(b, need)
            # Keep bytes in a slot the iterator owns, independent of the Future's lifetime.
            payload: list[tuple[str, bytes]] = []
            try:
                fut = pool.submit(_load_leased, sp, lease, payload)
            except BaseException:
                lease.release()
                raise
            pending.append((fut, lease, payload))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            _fill_pending(pool)
            while pending:
                # Keep the active job in the cleanup queue until it finishes.
                # If result() is interrupted, join its worker before releasing.
                fut, lease, payload = pending[0]
                fut.result()
                yield payload.pop()
                lease.release()
                pending.popleft()
                _fill_pending(pool)
        finally:
            cancel_evt.set()
            for fut, _lease, _payload in pending:
                fut.cancel()
            pool.shutdown(wait=True)
            for _fut, lease, payload in pending:
                payload.clear()
                lease.release()


def _run_atomic_bounded(
    specs: list[StructureSpec],
    fn: Callable[[StructureSpec], object],
    workers: int,
) -> list:
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if workers == 1 or len(specs) <= 1:
        results_1: list = []
        try:
            for sp in specs:
                results_1.append(fn(sp))
            return results_1
        except BaseException as exc:
            results_1.clear()
            traceback.clear_frames(exc.__traceback__)
            raise
    results: list = [None] * len(specs)
    cancel_evt = threading.Event()

    def _guarded(idx_sp):
        idx, sp = idx_sp
        if cancel_evt.is_set():
            return idx, None
        try:
            return idx, fn(sp)
        except BaseException as exc:
            cancel_evt.set()
            traceback.clear_frames(exc.__traceback__)
            raise

    indexed = iter(enumerate(specs))
    window = max(workers, workers * 2)
    pending: deque = deque()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item in islice(indexed, window):
                pending.append(pool.submit(_guarded, item))
            try:
                while pending:
                    fut = pending.popleft()
                    idx, val = fut.result()
                    results[idx] = val
                    if not cancel_evt.is_set():
                        try:
                            nxt = next(indexed)
                        except StopIteration:
                            continue
                        pending.append(pool.submit(_guarded, nxt))
            except BaseException:
                cancel_evt.set()
                for fut in pending:
                    fut.cancel()
                raise
        return results
    except BaseException as exc:
        pending.clear()
        results.clear()
        traceback.clear_frames(exc.__traceback__)
        raise


def load_pdb_batch_bytes(
    family_dir: Path | str,
    *,
    allow_gz: bool = False,
    workers: int = 1,
    budget: DecompressionBudget | None = None,
    use_fastgz: bool = True,
    fastgz_lib: Path | str | None = None,
) -> list[tuple[str, bytes]]:
    """Load a directory of `.pdb` (and opt-in `.pdb.gz`) atomically in stem order.

    Multi-file atomic loads sharing one budget take turns. Each load can use
    multiple workers. Single-file and streaming reads still use the byte budget.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    specs = discover_family_pdbs(family_dir, allow_gz=allow_gz)
    b = budget or DecompressionBudget()
    handle = load_fastgz_handle(fastgz_lib) if use_fastgz else None
    # Two multi-file batches can each retain enough bytes to block the other.
    # Single reads and workers within a batch can still proceed concurrently.
    guard = b._atomic_batch_lock if len(specs) > 1 else nullcontext()
    with guard:
        return _load_atomic_bytes(specs, b, handle, workers)


def _load_atomic_bytes(
    specs: list[StructureSpec],
    b: DecompressionBudget,
    handle: _FastGzHandle | None,
    workers: int,
) -> list[tuple[str, bytes]]:
    limit = b.effective_max_file_bytes
    retained_leases: list[_BudgetLease] = []
    retained_bytes = 0
    # Workers write separate indices. Futures signal completion without holding
    # extra references to payloads when an exception keeps the traceback alive.
    results: list[tuple[str, bytes] | None] = [None] * len(specs)

    try:
        if workers == 1 or len(specs) <= 1:
            for idx, sp in enumerate(specs):
                rem = b.max_total_bytes - retained_bytes
                if rem <= 0:
                    raise ValueError(f"{sp.path}: batch exceeds max_total_bytes {b.max_total_bytes}")
                file_limit = min(limit, rem)
                need = _estimate_reserve_bytes(sp, file_limit)
                b.reserve(need)
                lease = _BudgetLease(b, need)
                try:
                    data = _decode_spec_bytes(sp, lease.amount, handle)
                    lease.shrink(len(data))
                except BaseException:
                    lease.release()
                    raise
                retained_leases.append(lease)
                retained_bytes += lease.amount
                results[idx] = (sp.stem, data)
                del data
            return results  # type: ignore[return-value]

        cancel_evt = threading.Event()
        indexed = iter(enumerate(specs))
        next_item: list[tuple[int, StructureSpec]] = []
        pending: deque[tuple[Future[None], _BudgetLease]] = deque()
        window = max(workers, workers * 2)

        def _load_atomic(idx: int, sp: StructureSpec, lease: _BudgetLease) -> None:
            if cancel_evt.is_set():
                return
            try:
                data = _decode_spec_bytes(sp, lease.amount, handle)
                lease.shrink(len(data))
                results[idx] = (sp.stem, data)
            except BaseException:
                cancel_evt.set()
                raise

        def _fill(pool: ThreadPoolExecutor) -> None:
            while len(pending) < window and not cancel_evt.is_set():
                if not next_item:
                    try:
                        next_item.append(next(indexed))
                    except StopIteration:
                        return
                idx, sp = next_item[0]
                rem = b.max_total_bytes - retained_bytes
                if rem <= 0:
                    raise ValueError(f"{sp.path}: batch exceeds max_total_bytes {b.max_total_bytes}")
                file_limit = min(limit, rem)
                need = _estimate_reserve_bytes(sp, file_limit)
                if not pending:
                    b.reserve(need)
                elif not b.try_reserve(need):
                    return
                next_item.pop()
                lease = _BudgetLease(b, need)
                try:
                    fut = pool.submit(_load_atomic, idx, sp, lease)
                except BaseException:
                    lease.release()
                    raise
                pending.append((fut, lease))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                _fill(pool)
                while pending:
                    fut, lease = pending[0]
                    fut.result()
                    retained_leases.append(lease)
                    pending.popleft()
                    retained_bytes += lease.amount
                    if not cancel_evt.is_set():
                        _fill(pool)
            finally:
                cancel_evt.set()
                for fut, _lease in pending:
                    fut.cancel()
                pool.shutdown(wait=True)
                if pending:
                    results.clear()
                for _fut, lease in pending:
                    lease.release()

        return results  # type: ignore[return-value]
    except BaseException:
        results.clear()
        raise
    finally:
        for lease in retained_leases:
            lease.release()


def load_family_chains(
    family_dir: Path | str,
    *,
    allow_gz: bool = False,
    workers: int = 1,
    budget: DecompressionBudget | None = None,
    use_fastgz: bool = True,
    fastgz_lib: Path | str | None = None,
    fallback_parser: Callable[[str, bytes], FastChain] | None = None,
) -> list[FastChain]:
    """Load and parse a family of `.pdb` (and opt-in `.pdb.gz`) atomically with bounded memory.

    When `use_fastgz=True` and `libfastgz.so` is available, uses the fused GIL-free Rust
    decoder + single-chain CA parser (`fastgz_load_pdb_ca_file_bounded`) with zero raw-bytes
    copy into Python. On `FastPdbFallbackRequired`, hands decoded bytes to `fallback_parser`
    if provided, or propagates `FastPdbFallbackRequired`.
    """
    specs = discover_family_pdbs(family_dir, allow_gz=allow_gz)
    b = budget or DecompressionBudget()
    limit = b.effective_max_file_bytes
    handle = load_fastgz_handle(fastgz_lib) if use_fastgz else None

    def _load(sp: StructureSpec) -> FastChain:
        if handle is not None:
            if not sp.is_gz:
                size = sp.path.stat().st_size
                if size > limit:
                    raise ValueError(f"{sp.path}: exceeds max_file_bytes {limit}")
                held = max(1, size)
            else:
                held = limit
            b.reserve(held)
            try:
                try:
                    chain, raw_len = handle.load_pdb_ca_file(sp.stem, sp.path, sp.is_gz, held)
                    held = b.shrink(held, raw_len)
                    return chain
                except FastPdbFallbackRequired:
                    if fallback_parser is None:
                        raise
            finally:
                b.release(held)
            # Fallback path: read decoded bytes under bounded lease and call fallback_parser.
            with read_pdb_bytes_leased(sp, budget=b, use_fastgz=True, fastgz_lib=fastgz_lib) as raw:
                try:
                    return fallback_parser(sp.stem, raw)
                except BaseException as exc:
                    raw = b""
                    traceback.clear_frames(exc.__traceback__)
                    raise

        with read_pdb_bytes_leased(sp, budget=b, use_fastgz=False, fastgz_lib=fastgz_lib) as raw:
            try:
                try:
                    return parse_fast_single_chain_ca(sp.stem, raw)
                except FastPdbFallbackRequired as fb_exc:
                    if fallback_parser is not None:
                        traceback.clear_frames(fb_exc.__traceback__)
                        return fallback_parser(sp.stem, raw)
                    raise
            except BaseException as exc:
                raw = b""
                traceback.clear_frames(exc.__traceback__)
                raise

    return _run_atomic_bounded(specs, _load, workers)
