"""Lossless PDB byte streams, including records outside the coordinate section."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os
from typing import BinaryIO

from ._files import PathLike, input_stream, output_stream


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


def write_pdb(destination: PathLike | BinaryIO, data: bytes | Iterable[bytes], *,
              overwrite: bool = False) -> int:
    """Write bytes or an iterable of chunks. Return the uncompressed byte count."""
    count = 0
    with output_stream(destination, overwrite=overwrite) as stream:
        for chunk in (data,) if isinstance(data, bytes) else data:
            if not isinstance(chunk, bytes):
                raise TypeError("expected PDB bytes")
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
