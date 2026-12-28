"""FASTA text streams. No input guessing, normalization of residues or deduplication."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
import re
from typing import TextIO

from ._files import PathLike, input_stream, output_stream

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


def read_fasta(source: PathLike | TextIO, **options) -> Iterator[tuple[str, str]]:
    """Read a plain file, .gz path or open text stream with the options of records()."""
    with input_stream(source, text=True) as stream:
        yield from records(stream, **options)


_BREAK = re.compile(r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")


def write_fasta(destination: PathLike | TextIO, rows: Iterable[tuple[str, str]], *,
                width: int = 0, overwrite: bool = False) -> int:
    """Write ordered header/sequence pairs, returning the record count. Zero disables wrapping."""
    if type(width) is not int or width < 0:
        raise ValueError("width must be a non-negative integer")
    count = 0
    with output_stream(destination, text=True, overwrite=overwrite) as stream:
        for record in rows:
            if isinstance(record, str):
                raise TypeError("expected a header/sequence pair")
            header, sequence = record
            if not isinstance(header, str) or not isinstance(sequence, str):
                raise TypeError("expected header and sequence strings")
            if header != header.strip() or _BREAK.search(header) or _BREAK.search(sequence):
                raise ValueError("invalid FASTA line break or outer header whitespace")
            stream.write(">" + header + "\n")
            stride = width or len(sequence) or 1
            for offset in range(0, len(sequence), stride):
                line = sequence[offset:offset + stride]
                if line.startswith(">") or line.strip() != line:
                    raise ValueError("sequence line would change when read back")
                stream.write(line + "\n")
            count += 1
    return count
