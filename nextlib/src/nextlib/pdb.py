"""Lossless PDB byte streams, including records outside the coordinate section."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
import math
import os
from typing import BinaryIO

from ._files import PathLike, input_stream, output_stream


def _number(field: bytes) -> float:
    value = float(field)
    if not math.isfinite(value):
        raise ValueError("nonfinite PDB number")
    return value


@dataclass(frozen=True, slots=True)
class PDBAtom:
    """One ATOM or HETATM record with its original bytes and optional MODEL ID."""
    raw: bytes
    model: str | None = None

    def __post_init__(self):
        if self.raw[:6] not in (b"ATOM  ", b"HETATM") or len(self.raw.rstrip(b"\r\n")) < 54:
            raise ValueError("expected an ATOM or HETATM record with coordinate columns")

    def _text(self, start: int, stop: int) -> str:
        return self.raw[start:stop].strip().decode("ascii")

    @property
    def kind(self): return self._text(0, 6)

    @property
    def serial(self): return self._text(6, 11)

    @property
    def name(self): return self._text(12, 16)

    @property
    def altloc(self): return self._text(16, 17)

    @property
    def resname(self): return self._text(17, 20)

    @property
    def chain(self): return self._text(21, 22)

    @property
    def resseq(self): return self._text(22, 26)

    @property
    def icode(self): return self._text(26, 27)

    @property
    def element(self): return self._text(76, 78)

    @property
    def occupancy(self) -> float | None:
        field = self.raw[54:60].strip()
        return _number(field) if field else None

    @property
    def bfactor(self) -> float | None:
        field = self.raw[60:66].strip()
        return _number(field) if field else None

    @property
    def xyz(self) -> tuple[float, float, float]:
        return _number(self.raw[30:38]), _number(self.raw[38:46]), _number(self.raw[46:54])

    def with_xyz(self, x: float, y: float, z: float) -> PDBAtom:
        """Replace only the three F8.3 coordinates, retaining the remaining columns."""
        fields = []
        for value in (x, y, z):
            if not math.isfinite(value):
                raise ValueError("nonfinite PDB coordinate")
            field = f"{value:8.3f}".encode("ascii")
            if len(field) != 8:
                raise ValueError("PDB coordinate exceeds eight columns")
            fields.append(field)
        return PDBAtom(self.raw[:30] + b"".join(fields) + self.raw[54:], self.model)


def iter_pdb_records(source: PathLike | BinaryIO) -> Iterator[PDBAtom | bytes]:
    """Stream atom views and every other line as bytes. Preserve model and alternate IDs."""
    model = None
    with input_stream(source) as stream:
        for index, line in enumerate(stream, 1):
            if not isinstance(line, bytes):
                raise TypeError("expected a binary input stream")
            kind = line[:6]
            if kind in (b"ATOM  ", b"HETATM"):
                try:
                    atom = PDBAtom(line, model)
                except ValueError as exc:
                    raise ValueError(f"invalid coordinate record on line {index}") from exc
                yield atom
            else:
                if kind == b"MODEL ":
                    model = line[10:14].strip().decode("ascii") or None
                elif kind == b"ENDMDL":
                    model = None
                yield line


def iter_pdb_atoms(source: PathLike | BinaryIO) -> Iterator[PDBAtom]:
    """Select all atom records. Use iter_pdb_records to retain the entire file."""
    for row in iter_pdb_records(source):
        if isinstance(row, PDBAtom):
            yield row


def iter_pdb(source: PathLike | BinaryIO, *, block_size: int = 65536) -> Iterator[bytes]:
    """Yield the original decompressed file in bounded chunks without text decoding."""
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    with input_stream(source) as stream:
        while True:
            chunk = stream.read(block_size)
            if not isinstance(chunk, bytes):
                raise TypeError("expected a binary input stream")
            if not chunk:
                break
            yield chunk


def read_pdb(source: PathLike | BinaryIO) -> bytes:
    """Read a plain file, .gz path or open binary stream as one bytes object."""
    with input_stream(source) as stream:
        data = stream.read()
        if not isinstance(data, bytes):
            raise TypeError("expected a binary input stream")
        return data


def write_pdb(destination: PathLike | BinaryIO, data: bytes | Iterable[bytes | PDBAtom], *,
              overwrite: bool = False) -> int:
    """Write bytes or an iterable of chunks or records. Return the uncompressed byte count."""
    count = 0
    with output_stream(destination, overwrite=overwrite) as stream:
        for chunk in (data,) if isinstance(data, bytes) else data:
            if isinstance(chunk, PDBAtom):
                chunk = chunk.raw
            if not isinstance(chunk, bytes):
                raise TypeError("expected PDB bytes or a PDBAtom")
            if stream.write(chunk) != len(chunk):
                raise OSError("short binary write")
            count += len(chunk)
    return count


def _lookup(path: PathLike) -> bytes | None:
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("expected a path")
    try:
        return read_pdb(path)
    except FileNotFoundError:
        return None


def read_pdb_many(paths: Iterable[PathLike], *, workers: int = 1) -> Iterator[bytes | None]:
    """Read paths in request order. Keep duplicates and return None for each missing file."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if isinstance(paths, (str, bytes, os.PathLike)):
        raise TypeError("expected an iterable of paths")
    if workers == 1:
        yield from map(_lookup, paths)
        return
    # Executor.map eagerly consumes its input on Python 3.10–3.13.
    requests = iter(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(_lookup, p) for p in islice(requests, workers))
        while pending:
            yield pending.popleft().result()
            try:
                path = next(requests)
            except StopIteration:
                continue
            pending.append(pool.submit(_lookup, path))
