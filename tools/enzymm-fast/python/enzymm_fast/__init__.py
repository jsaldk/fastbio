"""Drop-in Python wrapper for enzymm-fast (C ABI + CLI)."""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

__all__ = ["find_binary", "find_library", "run_tsv", "run_cli"]

_DEVICE_MAP = {"auto": 0, "cuda": 1, "cpu": 2}


def find_binary() -> Path:
    env = os.environ.get("ENZYMM_FAST_BIN")
    if env and Path(env).is_file():
        return Path(env)
    here = Path(__file__).resolve().parent
    candidates = [
        here.parents[1] / "target" / "release" / "enzymm-fast",
        Path.home() / ".local" / "bin" / "enzymm-fast",
        Path.home() / ".local" / "share" / "fastbio" / "enzymm-fast" / "bin" / "enzymm-fast",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate enzymm-fast binary")


def find_library() -> Path:
    env = os.environ.get("ENZYMM_FAST_LIB")
    if env and Path(env).is_file():
        return Path(env)
    here = Path(__file__).resolve().parent
    candidates = [
        here / "libenzymm_fast.so",
        here.parents[1] / "target" / "release" / "libenzymm_fast.so",
        Path.home() / ".local" / "share" / "fastbio" / "enzymm-fast" / "lib" / "libenzymm_fast.so",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate libenzymm_fast.so")


def run_tsv(
    files: Sequence[Union[str, os.PathLike[str]]],
    output: Union[str, os.PathLike[str]],
    *,
    pack_or_template_dir: Optional[Union[str, os.PathLike[str]]] = None,
    device: str = "auto",
    threads: int = 0,
    conservation_cutoff: float = 0.0,
    unfiltered: bool = False,
) -> int:
    """Execute enzymm-fast directly via libenzymm_fast.so (zero subprocess overhead)."""
    lib = ctypes.CDLL(str(find_library()))
    fn = lib.enzymm_fast_run_tsv
    fn.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_int

    c_files = (ctypes.c_char_p * len(files))(*[os.fsencode(os.fspath(p)) for p in files])
    c_out = os.fsencode(os.fspath(output))
    c_pack = (
        os.fsencode(os.fspath(pack_or_template_dir))
        if pack_or_template_dir is not None
        else None
    )
    dev_id = _DEVICE_MAP.get(device.lower(), 0)
    rc = fn(
        len(files),
        c_files,
        c_out,
        c_pack,
        dev_id,
        int(threads),
        float(conservation_cutoff),
        1 if unfiltered else 0,
    )
    if rc < 0:
        raise RuntimeError(f"enzymm_fast_run_tsv failed (rc={rc})")
    return int(rc)


def run_cli(args: Iterable[str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = [str(find_binary()), *args]
    return subprocess.run(cmd, check=check, text=True, capture_output=True)
