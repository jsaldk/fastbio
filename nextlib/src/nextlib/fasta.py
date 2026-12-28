"""FASTA text streams. No input guessing, normalization of residues or deduplication."""
from __future__ import annotations

from collections.abc import Iterator
from typing import TextIO

try:
    from ._fasta import scan as _scan
except ModuleNotFoundError as e:
    if e.name != __package__ + "._fasta":
        raise
    _scan = None

BACKEND = "native" if _scan else "python"


def _portable(block, indented, splitlines, count):
    name, parts, size = None, [], 0
    lines = block.splitlines() if splitlines else block.split("\n")
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if (line if indented else raw).startswith(">"):
            if name is not None or size:
                yield name, size if count else "".join(parts)
            name, parts, size = line[1:], [], 0
        else:
            size += len(line)
            if not count:
                parts.append(line)
    if name is not None or size:
        yield name, size if count else "".join(parts)


def _records(source, indented, splitlines, count, preamble_error, block_size):
    if block_size < 1:
        raise ValueError("block_size must be positive")
    name, parts, size = None, [], 0
    while block := source.read(block_size):
        if not block.endswith("\n"):
            block += source.readline()
        rows = _scan(block, indented, splitlines, count) if _scan else None
        if rows is None:
            rows = _portable(block, indented, splitlines, count)
        for key, value in rows:
            if key is not None:
                if name is not None:
                    yield name, size if count else "".join(parts)
                name, parts, size = key, [], 0
            elif name is None:
                if preamble_error is not None:
                    raise ValueError(preamble_error)
                continue
            if count:
                size += value
            else:
                parts.append(value)
    if name is not None:
        yield name, size if count else "".join(parts)


def records(source: TextIO, *, header: str = "full", indented: bool = False,
            splitlines: bool = False, preamble_error: str | None = None,
            block_size: int = 65536) -> Iterator[tuple[str, str]]:
    """Read an open text stream with universal newlines. Preserve order and duplicates.

    full strips both ends, literal retains spaces after '>', id uses split()[0].
    Set indented to recognize headers after whitespace. splitlines additionally
    recognizes the extra separators in str.splitlines(). By default any data
    before the first header is ignored. Pass preamble_error to reject it instead.
    """
    if header not in ("full", "id", "literal"):
        raise ValueError("unknown header policy")
    for key, seq in _records(source, indented, splitlines, False, preamble_error, block_size):
        if header == "id":
            key = key.split(maxsplit=1)[0]
        elif header == "full":
            key = key.strip()
        yield key, seq


def lengths(source: TextIO, *, indented: bool = False, splitlines: bool = False,
            block_size: int = 65536) -> Iterator[int]:
    """Yield sequence lengths in file order, including empty records."""
    for _, size in _records(source, indented, splitlines, True, None, block_size):
        yield size
