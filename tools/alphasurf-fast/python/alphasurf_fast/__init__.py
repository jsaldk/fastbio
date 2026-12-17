"""Drop-in Python bindings for `alphasurf-fast` (ctypes C ABI + CLI wrapper)."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

__version__ = "0.1.0"

_HERE = Path(__file__).resolve().parent

DEFAULT_BIN_PATHS = (
    _HERE.parents[1] / "target" / "release" / "alphasurf-fast",
    Path.home() / ".local" / "bin" / "alphasurf-fast",
    Path.home() / ".local" / "share" / "fastbio" / "alphasurf-fast" / "bin" / "alphasurf-fast",
)

DEFAULT_LIB_PATHS = (
    _HERE / "libalphasurf_fast.so",
    _HERE.parents[1] / "target" / "release" / "libalphasurf_fast.so",
    Path.home() / ".local" / "share" / "fastbio" / "alphasurf-fast" / "lib" / "libalphasurf_fast.so",
)

DEFAULT_CODEBOOK_64 = Path(
    os.environ.get(
        "ALPHASURF_CODEBOOK_64",
        Path.home() / ".cache" / "fastbio" / "alphasurf-fast" / "codebooks_alphasurf_k64",
    )
)
DEFAULT_CODEBOOK_512 = Path(
    os.environ.get(
        "ALPHASURF_CODEBOOK_512",
        Path.home() / ".cache" / "fastbio" / "alphasurf-fast" / "alphasurf_k512_v1.npy",
    )
)


def find_binary() -> Path:
    env_p = os.environ.get("ALPHASURF_FAST_BIN")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for p in DEFAULT_BIN_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError("Could not locate alphasurf-fast binary")


def find_library() -> Path:
    env_p = os.environ.get("ALPHASURF_FAST_LIB")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for p in DEFAULT_LIB_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError("Could not locate libalphasurf_fast.so")


def load_bf16_npy(path: str | Path, as_torch: bool = False):
    """Load a BF16 .npy written by `--out-dtype bf16` (stored as `<u2`)."""
    raw = np.load(path)
    if as_torch:
        import torch

        return torch.from_numpy(raw.view(np.uint16)).view(torch.bfloat16)
    u32 = raw.astype(np.uint32) << 16
    return u32.view(np.float32)


class NativeAlphaSurfEncoder:
    """Native Rust + C + CUDA AlphaSurf encoder via libalphasurf_fast.so C ABI."""

    _DEV_MAP = {"auto": 0, "cuda": 1, "cpu": 2}
    _PREC_MAP = {"auto": 0, "fp16": 1, "bf16": 2, "tf32": 3, "fp32": 4}

    def __init__(
        self,
        weights: str | Path | None = None,
        codebook: str | Path | None = None,
        device: str = "auto",
        precision: str = "auto",
        device_id: int = 0,
    ) -> None:
        lib_path = find_library()
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.alphasurf_fast_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._lib.alphasurf_fast_create.restype = ctypes.c_void_p
        self._lib.alphasurf_fast_destroy.argtypes = [ctypes.c_void_p]
        self._lib.alphasurf_fast_destroy.restype = None
        self._lib.alphasurf_fast_encode_file_pooled.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.alphasurf_fast_encode_file_pooled.restype = ctypes.c_int

        wp = str(weights).encode() if weights is not None else None
        cp = str(codebook).encode() if codebook is not None else None
        dev = self._DEV_MAP[device.lower()]
        prec = self._PREC_MAP[precision.lower()]
        self._handle = self._lib.alphasurf_fast_create(wp, cp, dev, prec, int(device_id))
        if not self._handle:
            raise RuntimeError(f"alphasurf_fast_create failed (device={device}, precision={precision})")

    def encode_pooled(self, path: str | Path) -> tuple[np.ndarray, int]:
        out = np.empty(2048, dtype=np.float32)
        n_pts = ctypes.c_int32(0)
        rc = self._lib.alphasurf_fast_encode_file_pooled(
            self._handle,
            str(path).encode(),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(n_pts),
        )
        if rc != 0:
            raise RuntimeError(f"alphasurf_fast_encode_file_pooled failed (rc={rc}) for {path}")
        return out, int(n_pts.value)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.alphasurf_fast_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def encode_structures(
    paths: Sequence[str | Path],
    *,
    device: str = "auto",
    precision: str = "auto",
    output_mode: str = "both",
    out_dtype: str = "fp32",
    codebook: str | Path | None = None,
    threads: int | None = None,
    batch_size: int = 64,
) -> dict:
    """High-throughput batch encode via the native `alphasurf-fast` binary."""
    bin_path = find_binary()
    with tempfile.TemporaryDirectory(prefix="asurf_py_", dir="/var/tmp") as td:
        out_dir = Path(td) / "out"
        cmd = [
            str(bin_path),
            "encode",
            "--device",
            device,
            "--precision",
            precision,
            "--output-mode",
            output_mode,
            "--out-dtype",
            out_dtype,
            "--levels",
            "residue,protein",
            "--format",
            "npy",
            "--batch-size",
            str(batch_size),
            "--output",
            str(out_dir),
        ]
        if codebook is not None:
            cmd.extend(["--codebook", str(codebook)])
        if threads is not None:
            cmd.extend(["--threads", str(threads)])
        cmd.extend(str(p) for p in paths)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        res = {
            "summary": json.loads(proc.stdout),
            "index": json.loads((out_dir / "index.json").read_text()),
        }
        if (out_dir / "protein_embeddings.npy").exists():
            res["protein_embeddings"] = np.load(out_dir / "protein_embeddings.npy")
        if (out_dir / "residue_embeddings.npy").exists():
            res["residue_embeddings"] = np.load(out_dir / "residue_embeddings.npy")
        if (out_dir / "residue_codes.npy").exists():
            res["residue_codes"] = np.load(out_dir / "residue_codes.npy")
        return res
