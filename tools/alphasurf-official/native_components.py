"""Optional native triangle connectivity for the official AlphaSurf operator."""
import ctypes
from pathlib import Path

import numpy as np
from fast_ops import cluster_triangles_by_vertex_sharing as fallback


def load_components(path):
    """Load a trusted local shared object and return the component function."""
    lib = ctypes.CDLL(str(Path(path).resolve(strict=True)))
    kernel = lib.alphasurf_components
    src = np.ctypeslib.ndpointer(np.int64, ndim=2, flags="C_CONTIGUOUS,ALIGNED")
    dst = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS,ALIGNED,WRITEABLE")
    kernel.argtypes = [src, ctypes.c_int32, dst, dst]
    kernel.restype = ctypes.c_int32

    def components(faces):
        f = np.asarray(faces)
        if f.shape == (0,):
            f = np.empty((0, 3), dtype=np.int64)
        if f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu":
            raise ValueError("expected an integer array of triangular faces, shape (N, 3)")
        n = len(f)
        if n > np.iinfo(np.int32).max:
            raise OverflowError("component counts exceed int32 capacity")
        f = np.require(f, dtype=np.int64, requirements=["C", "A"])
        labels = np.empty(n, dtype=np.int32)
        counts = np.empty(n, dtype=np.int32)
        k = kernel(f, n, labels, counts)
        if k == -1:
            return fallback(f)
        if not (0 <= k <= n) or (n and k == 0):
            raise RuntimeError(f"native component failure ({k})")
        return labels, counts[:k].copy()

    return components
