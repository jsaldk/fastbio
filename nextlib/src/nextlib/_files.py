"""Path handling shared by the stream readers and writers."""
from contextlib import contextmanager, ExitStack
import gzip
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

PathLike = str | os.PathLike[str]


@contextmanager
def input_stream(source, *, text=False):
    if not isinstance(source, (str, os.PathLike)):
        yield source
        return
    path = Path(source)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt" if text else "rb", encoding="utf-8" if text else None) as stream:
        yield stream


@contextmanager
def output_stream(destination, *, text=False, overwrite=False):
    if not isinstance(destination, (str, os.PathLike)):
        yield destination
        return
    path = Path(destination)
    if not overwrite and path.exists():
        raise FileExistsError(path)
    stage = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with ExitStack() as stack:
            raw = stack.enter_context(stage)
            if path.suffix.lower() == ".gz":
                raw = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0))
            if text:
                raw = stack.enter_context(io.TextIOWrapper(raw, encoding="utf-8", newline="\n"))
            yield raw
        if overwrite:
            os.replace(stage.name, path)
        else:
            os.link(stage.name, path)
    finally:
        Path(stage.name).unlink(missing_ok=True)
